"""LightRAG graph instance (v3, SDD §6.0) — the full PROVEN config from
experiments/lightrag_l0/run.py:

- Neo4j graph + Postgres KV/vector/doc_status backends
- research entity-type ontology (drops Person/Organization → author/journal/cite
  strings don't become nodes; the verified noise source)
- ALL THREE concurrency knobs that actually feed 24-way (§6.0/§7): llm_model_max_async
  (LLM ceiling) + max_parallel_insert (docs in flight; default 2 is the hidden
  bottleneck) + embedding_func_max_async (default 8 = hidden embedding bottleneck).
- enable_llm_cache_for_entity_extract (deletion-rebuild reuses cached extraction, §6.1)
- force_llm_summary_on_merge (shared-entity re-summary threshold)

Workspace isolation (SDD §6.0 prod-safety) is driven by the env vars
NEO4J_WORKSPACE + POSTGRES_WORKSPACE (NOT LightRAG(workspace=), which only names
the in-process pipeline_status). Each var independently governs its storage layer;
an empty NEO4J_WORKSPACE falls back to 'base' and an empty POSTGRES_WORKSPACE to
'default' — never 'l0'. Prod = 'l0'; dev/probe/test = 'l0_probe'.
⚠️ The repo .env currently DEFAULTS both vars to prod 'l0' (flipping it to 'l0_probe'
is a user-pending OPEN item, SDD §6.0 line 182) — so a bare run with no env override
points at PROD. assert_safe_workspace() turns that into an explicit refusal on guarded
paths instead of a silent prod write; dev/probe/test must set 'l0_probe' explicitly.

assert_safe_workspace() (called by get_graph before instance creation) sinks the
prod-safety guard into the data-mutable layer: it requires BOTH env vars equal and
non-empty, expects 'l0_probe' by default, and refuses to touch prod 'l0' unless
KS_ALLOW_PROD_WORKSPACE=1 is set explicitly. So distill_batch / remove_one / the S4
loop / the probe / tests all inherit ONE gate instead of re-copying the probe's `if`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from lightrag.utils import EmbeddingFunc

from papervault.domain import get_domain
from papervault.knowledge.config import CONFIG
from papervault.knowledge.ingest.chunking import chunking_by_sentence_boundary
from papervault.knowledge.store.build_pipeline import BuildAwareLightRAG as LightRAG
from papervault.knowledge.store.build_breaker import get_breaker, is_upstream_failure
from papervault.knowledge.store.extraction_prompt import apply_ks_extraction_prompt
from papervault.knowledge.store.lightrag_init import _bge_embed, _bge_rerank
from papervault.knowledge.store.llm import DEFAULT_LLM_TIMEOUT_S, mimo_complete
from papervault.llm_routing import route

log = logging.getLogger("ks.store.graph")

PROD_WORKSPACE = "l0"
DEV_WORKSPACE = "l0_probe"
_ALLOW_PROD_ENV = "KS_ALLOW_PROD_WORKSPACE"
_logged_workspaces: set[tuple[str, bool]] = set()


class UnsafeWorkspaceError(RuntimeError):
    """Raised when the resolved workspace would touch prod 'l0' without explicit opt-in,
    or when NEO4J_WORKSPACE / POSTGRES_WORKSPACE disagree / are empty (half-isolation)."""


def assert_safe_workspace() -> str:
    """Structural prod-safety gate (SDD §6.0/§6.5). Returns the resolved workspace.

    Isolation rests on TWO independent env vars (NEO4J_WORKSPACE drives Neo4j,
    POSTGRES_WORKSPACE drives the PG KV/vector/doc_status). Reject:
      - either empty (a missing var silently falls back to 'base'/'default' next to prod),
      - the two disagreeing (half the data lands in a different namespace),
      - prod 'l0' unless KS_ALLOW_PROD_WORKSPACE=1 is set on purpose.
    """
    neo = os.environ.get("NEO4J_WORKSPACE", "").strip()
    pg = os.environ.get("POSTGRES_WORKSPACE", "").strip()
    allow_prod = os.environ.get(_ALLOW_PROD_ENV, "").strip() == "1"

    if not neo or not pg:
        raise UnsafeWorkspaceError(
            f"workspace env incomplete: NEO4J_WORKSPACE={neo!r} POSTGRES_WORKSPACE={pg!r}. "
            "Both must be set (a missing one silently falls back to base/default next to prod)."
        )
    if neo != pg:
        raise UnsafeWorkspaceError(
            f"workspace env mismatch: NEO4J_WORKSPACE={neo!r} != POSTGRES_WORKSPACE={pg!r}. "
            "Graph and KV/vector/doc_status would split across namespaces."
        )
    if neo == PROD_WORKSPACE and not allow_prod:
        raise UnsafeWorkspaceError(
            f"refusing to open prod workspace {PROD_WORKSPACE!r}: set {_ALLOW_PROD_ENV}=1 to "
            f"opt in on purpose (dev/probe/test should use {DEV_WORKSPACE!r})."
        )
    workspace_key = (neo, allow_prod)
    if workspace_key not in _logged_workspaces:
        _logged_workspaces.add(workspace_key)
        log.info("workspace=%s (prod_opt_in=%s)", neo, allow_prod)
    else:
        log.debug("workspace=%s (prod_opt_in=%s)", neo, allow_prod)
    return neo

# 研究本体(SDD §6.0 / run.py:55):丢 Person/Organization,作者/期刊/引文串不进图。
# Externalized to the active domain pack (ADR-0003, papervault.domain); the bundled
# space_physics factory pack reproduces the 11-type list verbatim.
ENTITY_TYPES = get_domain().entity_types


def _execution_model(role):
    from papervault.knowledge.store.catalog_adapter import current_execution_recipe

    recipe = current_execution_recipe()
    return recipe["configured_models"][role] if recipe is not None else route(role)

# Graph extraction/merge use the 'build' route; query keyword extraction uses 'keyword'.
async def build_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    """LightRAG's ``llm_model_func``: route by role, and gate the BUILD role on the build-path
    breaker (#143) — while it is open a build call fails fast with ``BuildPausedError`` without
    contacting the gateway. The query-path keyword call never touches the breaker."""
    # In the pinned LightRAG text-mode config, only query keyword extraction
    # carries response_format. Override any inherited model with this role's route.
    role = "keyword" if kwargs.get("response_format") else "build"
    kwargs["model"] = _execution_model(role)
    if role != "build":
        return await mimo_complete(
            prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs
        )
    breaker = get_breaker()
    breaker.before_call()
    try:
        out = await mimo_complete(
            prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs
        )
    except Exception as e:  # CancelledError (BaseException) passes through uncounted
        if is_upstream_failure(e):
            breaker.record_failure()
        raise
    breaker.record_success()
    return out


_RAG: Optional[LightRAG] = None


async def get_graph() -> LightRAG:
    """Singleton LightRAG (v3 full config). Workspace via NEO4J_WORKSPACE/POSTGRES_WORKSPACE env;
    gated by assert_safe_workspace() (refuses prod 'l0' without KS_ALLOW_PROD_WORKSPACE=1)."""
    global _RAG
    from papervault.store.knowledge_runtime import assert_knowledge_authority

    assert_knowledge_authority("legacy")
    if _RAG is not None:
        return _RAG

    _RAG = await _initialize_graph()
    return _RAG


async def build_catalog_graph(repository, claim, *, working_dir=None, read_only=False):
    """Construct a private graph without process-global workspace mutation."""
    from papervault.knowledge.store.catalog_storage import (
        install_layered_storage, register_catalog_storages, storage_binding,
    )

    register_catalog_storages()
    with storage_binding(repository, claim, read_only=read_only):
        rag = await _initialize_graph(namespace=claim["namespace"],
                                      working_dir=working_dir, read_only=read_only)
    try:
        install_layered_storage(rag, repository, claim, read_only=read_only)
    except BaseException:
        await rag.finalize_storages()
        raise
    return rag


async def _initialize_graph(*, namespace=None, working_dir=None, read_only=False):
    from papervault.store.fencing import writer_lease

    root = Path(working_dir or CONFIG.lightrag.working_dir)
    lease = writer_lease(root, None)
    try:
        rag = await _construct_graph(namespace=namespace, working_dir=str(root), read_only=read_only)
    except BaseException:
        lease.close()
        raise
    original_finalize = rag.finalize_storages
    failures = set()
    guarded = {}

    async def finalize():
        # LightRAG logs and swallows individual finalizer exceptions. Observe
        # them at the storage boundary before allowing a coordinated snapshot.
        for name in ("full_docs", "text_chunks", "full_entities", "full_relations", "entity_chunks",
                     "relation_chunks", "entities_vdb", "relationships_vdb", "chunks_vdb",
                     "chunk_entity_relation_graph", "llm_response_cache", "doc_status"):
            storage = getattr(rag, name, None)
            if storage is None or name in guarded:
                continue
            original = storage.finalize

            async def checked_finalize(original=original, name=name):
                try:
                    await original()
                except BaseException:
                    failures.add(name)
                    raise

            storage.finalize = checked_finalize
            guarded[name] = storage
        await original_finalize()
        for name, storage in guarded.items():
            if getattr(storage, "_pending_vector_docs", None) or getattr(storage, "_pending_vector_deletes", None):
                failures.add(name)
        if failures:
            # Upstream marks failed stores finalized, so subsequent calls must
            # also fail closed. Process drain/operator recovery is required.
            raise RuntimeError("storage finalization failed or left pending writes: " + ", ".join(sorted(failures)))
        lease.close()

    rag.finalize_storages = finalize
    return rag


async def _construct_graph(*, namespace=None, working_dir=None, read_only=False):
    if namespace is None:
        assert_safe_workspace()  # Legacy environment-based guard.

    working_dir = working_dir or CONFIG.lightrag.working_dir
    if namespace is not None:
        from lightrag.utils import validate_workspace

        validate_workspace(namespace)
        working_dir = str(Path(working_dir) / namespace)
    Path(working_dir).mkdir(parents=True, exist_ok=True)

    # V2 (SDD §6.0/§6.9.2): mutate module-level lightrag.prompt.PROMPTS BEFORE the LightRAG
    # ctor — operate.py reads PROMPTS at EXTRACTION time, so the space-physics few-shot
    # examples + negative exclusions must be in place before any ainsert. Idempotent (own
    # sentinel) and build-time-only (takes effect only on the next BUILD, not queries).
    apply_ks_extraction_prompt(examples=True, exclusions=True)

    # 1.4.16-parity keyword-extraction prompt (issue #4 residual): restore the rich
    # 3-example few-shot set 1.5.x gutted. KS_KW_PROMPT_COMPAT=0 reverts to stock.
    from papervault.knowledge.store.kw_prompt_compat import apply_kw_prompt_compat

    apply_kw_prompt_compat()

    catalog_options = ({"workspace": namespace, "enable_llm_cache": not read_only}
                       if namespace is not None else {})
    embed_max_async = max(1, int(os.getenv("KS_EMBED_MAX_ASYNC", "16")))
    if os.getenv("KS_EMBED_OFFLOAD", "1").strip().lower() in ("1", "true", "yes"):
        # Keep queued work in LightRAG's priority queue until a GPU worker is
        # available, rather than starting timers while waiting on its semaphore.
        embed_max_async = min(embed_max_async, max(1, int(os.getenv("KS_EMBED_GPU_MAX_ASYNC", "1"))))
    from papervault.knowledge.store.bge_worker import is_cpu_device
    # On CPU, default to small 2-chunk LightRAG batches (~9s each) so LightRAG's
    # priority_limit_async_func_call(1) lets interactive `query` preempt ingest within
    # ~9s (and never hits default_embedding_timeout=120s); explicit KS_EMBED_BATCH_NUM overrides.
    default_embed_batch = (
        "2" if is_cpu_device(os.getenv("BGE_M3_DEVICE", CONFIG.bge_m3.device)) else "32"
    )
    rag = LightRAG(
        **catalog_options,
        working_dir=working_dir,
        llm_model_func=build_llm,
        llm_model_name=_execution_model("build"),
        llm_model_max_async=int(os.getenv("KS_LLM_MAX_ASYNC", "32")),        # 硬 LLM 天花板。默认 32(2026-06-04):6-key 时代 conc16 把 2400-chunk 抽取拖过 480s worker(59/100 error)→曾锁 8;补到 24 key 后 conc_probe 实测 conc12/24/36/48 全 0 error、max ≤83s«480s(争抢消失,~1.3 调用/key)。env 可调,应大致随活 key 数走(§7)
        max_parallel_insert=int(os.getenv("KS_MAX_PARALLEL_INSERT", "16")),  # 文档在飞数(默认 2 = 隐藏瓶颈)
        embedding_func_max_async=embed_max_async,
        embedding_batch_num=max(1, int(os.getenv("KS_EMBED_BATCH_NUM", default_embed_batch))),
        default_embedding_timeout=int(os.getenv("KS_EMBED_TIMEOUT", "120")),
        chunk_token_size=CONFIG.lightrag.chunk_token_size,
        chunk_overlap_token_size=CONFIG.lightrag.chunk_overlap_token_size,
        # Boundary-aware chunker (ingest.chunking): same token target as the default
        # token splitter (now 2400 via CONFIG.lightrag.chunk_token_size), but a chunk
        # never ends mid-sentence (pure hygiene — only the cut location moves, not the
        # size). Drop-in for LightRAG's default chunking_by_token_size; uses the
        # tokenizer LightRAG passes in.
        chunking_func=chunking_by_sentence_boundary,
        entity_extract_max_gleaning=1,
        # Per-LLM-call timeout. LightRAG derives the extraction-WORKER timeout from this as
        # 2× (utils.limit_async_func_call): worker kills a chunk's extraction task at 2×this.
        # At the 2400-token chunk size a reasoning-model extraction (initial + 1 gleaning) is
        # ~80-110s alone but balloons under concurrency contention, so the worker cap must
        # leave headroom — env-tunable (KS_LLM_TIMEOUT) so a build can raise it without a code
        # change. 240 → 480s worker (default); a high-concurrency build should raise both this
        # and lower KS_LLM_MAX_ASYNC. See experiments/retry_test100.py.
        default_llm_timeout=int(os.getenv("KS_LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT_S))),
        enable_llm_cache_for_entity_extract=True,
        force_llm_summary_on_merge=8,
        # LightRAG 1.5.x: 'entity_types' (a list) is DEAD — the ontology travels as ONE
        # guidance string ('entity_types_guidance') rendered into the ---Entity Types---
        # section. The domain pack renders the closed 11-type list + negative exclusions.
        addon_params={"language": "English",
                      "entity_types_guidance": get_domain().entity_types_guidance},
        graph_storage="CatalogNeo4JStorage" if namespace else "Neo4JStorage",
        kv_storage="CatalogPGKVStorage" if namespace else "PGKVStorage",
        vector_storage="CatalogPGVectorStorage" if namespace else "PGVectorStorage",
        doc_status_storage="CatalogPGDocStatusStorage" if namespace else "PGDocStatusStorage",
        embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=_bge_embed),
        # V1 (SDD §6.9.1): wire the bge-reranker-v2-m3 rerank path. Without rerank_model_func,
        # LightRAG's enable_rerank=True default (base.py:160) silently no-ops (F18). lazy-loaded.
        rerank_model_func=_bge_rerank,
        rerank_model_max_async=max(1, int(os.getenv("KS_RERANK_MAX_ASYNC", "1"))),
        # LightRAG 1.5.x wraps rerank_model_func in its own worker pool with a per-call
        # timeout (upstream default 30s, worker cap 2x=60s). On a co-rented GPU a facet
        # rerank of a 200-320-chunk pool under 5-way facet concurrency legitimately runs
        # 40-120s+ — at the upstream default 3/5 facets TIME OUT and LightRAG silently
        # fail-opens to UNRERANKED order ("using original chunks"), which cost -6.8pp
        # distinct-paper recall in the 2026-07-17 equivalence eval (issue #4 root cause).
        # 480s mirrors the extraction-worker patience; env-overridable via upstream's name.
        default_rerank_timeout=int(os.getenv("RERANK_TIMEOUT", "480")),
        # Pin 0.0 explicitly: rerank only REORDERS chunks, never drops by absolute score
        # (process_chunks_unified filters only when min_rerank_score > 0.0; F20). Default is
        # already 0.0 but the env MIN_RERANK_SCORE could drift it → kill niche-query chunks.
        min_rerank_score=0.0,
    )
    await rag.initialize_storages()
    from lightrag.kg.shared_storage import initialize_pipeline_status

    if namespace is None:
        await initialize_pipeline_status()
    else:
        await initialize_pipeline_status(workspace=namespace)
    return rag


async def close_graph() -> None:
    global _RAG
    if _RAG is not None:
        await _RAG.finalize_storages()
    _RAG = None
