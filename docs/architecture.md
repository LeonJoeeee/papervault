# papervault — Architecture

> Shared baseline for all parallel work. Read before any task.
> Changing anything here = touching the core: public merge + human approval + an ADR.

## Context

papervault is a self-hosted literature and knowledge layer exposing one MCP endpoint
with `search_papers`, `get_paper` and `query`. It connects coding agents to scholarly
sources, a retained paper vault and a cited graph-RAG knowledge base. One Python
server uses an operator-supplied OpenAI-compatible LLM endpoint, local GPU embedding
and reranking, an independently managed MinerU HTTP OCR service, PostgreSQL and
Neo4j. Linux/CUDA and one 24 GB-class NVIDIA GPU define the hardware floor. The
[ratified constitution and refactor plan](adr/0007-papervault-constitution.md) govern
collection integrity and useful retrieval as joint primary contracts.

## Structure

One package, one server process, with these ownership boundaries:

| Component | Responsibility and boundary |
| --- | --- |
| `mcp/` | The three-tool public interface, progress heartbeats and request admission. Agent plugins register the endpoint and contain no business logic. |
| `library/` | Search coordination, bibliographic identity, registration, acquisition and extraction. Library owns vault writes; registration is a separately admitted command. |
| `store/` | Transactional catalog authority, revisions, audit/outbox, publication lineage, recovery and derivative lifecycle/capacity. JSON exports are projections under PostgreSQL authority. |
| `knowledge/` | Immutable knowledge intake, distillation scheduling, LightRAG backend adapters, evidence retrieval and synthesis. Catalog commands accept verified outputs; backend computation alone grants no publication authority. |
| `domain/` | Configured search rubric, entity ontology, extraction examples and instructions; space physics, space computing, and AI4Science form the factory domain. |
| `eval/` | Gold workloads, scoring and shared response assembly; reference-machine retrieval evidence complements CI's deterministic scoring tests. |

Persistence has three logical roles: **Source** retains research/input bytes;
**Catalog** owns identity, policy, registration and processing/publication facts;
**Derived** holds extracts, vectors, graph data and indexes bound to exact inputs
and recipes. These are authority roles, not three required database engines.
Library and knowledge ship together; their internal interfaces are versioned as
one package. The MCP contract is the compatibility surface.

### Search, query and lifecycle contracts

**S1 — search and acquisition.** `SearchPipeline` separates intent, plan, retrieval,
fusion, return gate and serving using request-local snapshots and bounded traces.
The post-parse guard clears a lone `year_min` for canonical wording, or survey wording
without explicit recency, preserving foundational candidates. External adapters
(arXiv, ADS, Semantic Scholar, OpenAlex, INSPIRE and CORE) distinguish genuine zero
hits from structured `BackendDegraded` outcomes. Polite-v2 search admission/fetch
uses per-`(event_loop, backend)` locks for migrated arXiv/Semantic Scholar/OpenAlex
calls; politeness denials and executor queue waits do not spend backend-breaker
failures. Cancellation cannot establish that a synchronous executor has drained.

The `intent` LLM role emits short API/BM25 `search_terms` and separate canonical
scientific `kg_concepts` in one call; missing concepts default to normalized terms.
Dual-track local retrieval combines **BM25 + PGVector chunks/entities/relations +
Neo4j cross-facet topology + authority** (local BM25 uses a singleflight-deduplicated,
1-snapshot cached exact-Okapi inverted index). The full query and concepts are encoded
with the local BGE-M3 embedder (running in an on-demand embed worker subprocess by
default; see [ADR-0015](adr/0015-on-demand-bge-worker-subprocess.md)) off the event
loop. Chunks use the full query; entities and relations use query plus concept
vectors. Per-track paper ranks fuse with specificity-weighted RRF, augmented by
cross-facet edges between concept entity sets and `log(1 + weight)` hub evidence.
Split `<SEP>` paths resolve to canonical library keys within the request snapshot.
Exclusions, alias safety and year bounds apply before the 45-candidate local pool
cut; externally vouched supplementation remains separate. KG ranks participate
alongside local ranks in fusion without changing external API terms or their rank
evidence.

This optional S1 reader uses pooled read-only PostgreSQL transactions
(`default_transaction_read_only=on`, `SET LOCAL hnsw.ef_search=120`) and pooled
Neo4j read sessions over the configured knowledge workspace under a bounded timeout
(`PAPERVAULT_SEARCH_KG_TIMEOUT_S`, default `25`s, with DB queries capped at `5`s);
it does not initialize LightRAG stores or mutate derived data. Neo4j follows
LightRAG's `chunk-entity-relation` database default and read-only home-database
fallback on `DatabaseNotFound`. Encoding shares S2's serving-loop GPU semaphore and
retains its permit until the synchronous worker finishes even after caller
cancellation; DB reads hold no GPU permit. Explicit `PAPERVAULT_SEARCH_KG=0`
disables and `1` enables this arm; when unset, the runtime automatically enables it
when `PAPERVAULT_CATALOG_AUTHORITY=postgres` (or legacy
`PAPERVAULT_STORAGE_BACKEND=postgres`) is active and the knowledge PostgreSQL/Neo4j
credentials are present. Missing configuration or PG/Neo4j/BGE failure returns an
empty KG list, preserving BM25/external serving. This is candidate discovery, not
S2 evidence publication.

Fusion resolves aliases and compatible bibliographic duplicates while retaining
external rank evidence. Local BM25/KG/RRF selection and final `by_relevance` ordering
both receive the configured authority prior: citation velocity multiplied by a
domain-aware venue classifier combining venue names, DOI prefixes and fallback
evidence (1.5x / 1.2x / 1.0x / 0.5x). Explicit recency/importance bypasses it.
Authority cannot admit a gate reject; accepted named-entity witnesses receive
reserved result slots. Registration candidates are selected independently of the
served cap, and serving never waits for their command admission or acquisition.
The [operator reference](../README.md#search-and-catalog-quality) describes the
operational stages, pool limits, gates and knobs; [ADR-0008](adr/0008-search-authority-venue-and-garbage-fencing.md)
records the decision.

The two-way quality fence rejects new garbage through `registration_rejection`
and excludes bad retained rows through `serving_excluded` / positive
`deterministic_garbage_reason` evidence. Domain exclusions, policy and quarantine
also fence serving; missing legacy metadata alone does not. In background knowledge
distillation, `deterministic_garbage_reason` gates new distillation intake rather
than `PaperRecord.eligible`, preventing retroactive deletion of pre-fence historical
graph documents. Identity/alias rows and research assets remain retained. A `Paper`'s
acquisition eligibility is enforced by `state_v2.admission`: eligible retrieval,
canonical resolved identity, applicable policy, no quarantine and valid lease/budget
evidence. Scoped policy rulings cannot silently release quarantine. Campaign claims
reserve durable budgets before dispatch; generation/lease fences guard staged
publication. Expiry and cancellation never prove executor termination or refund
uncertain work. Merge intents stop admission and require drain before canonical/alias
consolidation. Persisted fences survive flag changes. Routine purge is refused.
Official ADS scans defer identity checking to a hash-bound post-OCR verdict before
extraction publication.

**S2 — knowledge and query.** The framework spine is exactly
`lightrag-hku==1.5.7`, with Neo4j graph and PostgreSQL KV/vector/doc-status stores.
Local BGE-M3 embedding and BGE reranking run in separate on-demand worker
subprocesses by default (`KS_BGE_WORKER_MODE=subprocess`;
[ADR-0015](adr/0015-on-demand-bge-worker-subprocess.md)), allowing independent CPU/GPU
placement and idle timeouts (`KS_BGE_EMBED_IDLE_TIMEOUT` /
`KS_BGE_RERANK_IDLE_TIMEOUT`), keeping PyTorch and CUDA out of `papervault-mcp`, and
releasing idle GPU VRAM to `0 MiB` under `KS_BGE_IDLE_UNLOAD=1`. [ADR-0005](adr/0005-track-latest-lightrag-line-gated.md)
requires exact-patch adapter guards, a port map, prompt-content gates, queue-deferral/
recovery tests, ontology probe and FAST recall evidence for upgrades. Adapters
preserve LightRAG reducers, ingress/owner arguments, deferred context, retirement
reports and extraction-cache contracts. Catalog status updates obey namespace
fences; raw-workspace repair is refused in favor of isolated rebuilds.

A catalog query pins one single-generation `serving_manifest` across retrieval,
traversal, caches, aggregation and synthesis. Reader pins protect that view; policy,
compatible inputs and fresh evidence are revalidated against it before return,
without switching to a newly promoted generation. Multiquery overlaps decomposition
with anchor retrieval, drains cancellation and gates fan-out on coverage. Evidence
prioritizes `(canon, fulltext)` ahead of `abstract_only`, applying a bounded
additive canon boost (`KS_MQ_CANON_BOOST`, default `0.10`) for textbooks/explicit
canon within the primary band and diversifying chunks per paper
(`KS_MQ_MAX_CHUNKS_PER_PAPER`, default `4`). Synthesis caps prompt input tokens
(`KS_SYNTH_MAX_PROMPT_TOKENS`, default `160000`) by trimming tail chunks gracefully.
Production and eval share synthesis and the pure response builder.
`retrieved_papers` identifies candidates; `cited_papers` contains only verified inline
`[paper_key]` citations grounded in chunks actually presented to synthesis, with
operator documents separate and any ungrounded inline citations recorded in
`query_receipt.unverified_citations`. Empty coverage skips synthesis; abstract-only
evidence is capped at `"weak"`. FAST `--no-synth` uses the retrieved-paper citation
fallback, not a synthesis-quality measurement.

### LLM stage routing

All text LLM stages resolve through these nine roles via `PAPERVAULT_LLM_<ROLE>`
as ordered `primary[,fallback...]` chains of concrete `ModelTarget` specs
(`<model>[@<effort>|@thinking|@nothinking]`) over pooled native `openai` SDK
streaming clients, validated per model family against
the transparent LLM Gateway catalog and omitting `max_tokens` on the wire unless
explicitly configured; see
[ADR-0012](adr/0012-direct-role-model-routing-and-glm-fallback.md),
[ADR-0013](adr/0013-effort-tiered-role-routing-and-omitted-max-tokens.md), and
[ADR-0014](adr/0014-three-tier-glm-relay-codex-routing-and-gpt62.md).
Production multi-target routes exhaust free subscriptions first — official GLM
subscription (`glm-5.4` / `glm-5.3-flash`) → Codex subscription (`gpt-6.1-terra`)
→ paid relay GPT (`relay-gpt-6.1-terra`) on three-tier background/helper roles
(`build`, `gate`, `verify`, `keyword`, `judge`, `decompose`), and Codex
subscription → same-model paid relay GPT (`relay-gpt-6.1-terra` /
`relay-gpt-6.3-astra`) on interactive roles (`intent`, `synth`) — failing over
immediately on transient upstream/transport errors (`429`, `408`, `5xx`, timeout,
connection errors, `StreamTruncated` including empty/thinking-only completions)
with a process-local cooldown (`PAPERVAULT_LLM_FALLBACK_COOLDOWN_S`, default
`120`s), and on quota/balance exhaustion (`402`, or quota-indicated
`400/403/429`), gateway-wrapped upstream OAuth `token_expired` (`400/401`,
excluding client/proxy key auth failures), or gateway/relay model-disabled
responses (`400/404` such as `已被网关禁用` / `model_not_found`) with a longer
cooldown (`PAPERVAULT_LLM_QUOTA_COOLDOWN_S`, default `600`s). Partial
`finish_reason="length"` outputs return `TruncatedResponse`, while `eval_judge`
defaults to single-target `glm-5.4@max` without cross-model GPT fallback so
benchmarks preserve a strict single-version ruler invariant. Search intent
selects its own handle; the ingest and return gates share the judge handle.

| Plane / LLM stage | Role | Default |
| --- | --- | --- |
| S1 intent parsing (API terms, local KG concepts, filters and ranking hints) | `intent` | `gpt-6.1-terra@high,relay-gpt-6.1-terra@high` |
| S1 ingest/domain and return relevance judgments; fuzzy paper resolution | `judge` | `glm-5.3-flash@high,gpt-6.1-terra@medium,relay-gpt-6.1-terra@medium` |
| S1 downloaded PDF identity verification | `verify` | `glm-5.3-flash@low,gpt-6.1-terra@low,relay-gpt-6.1-terra@low` |
| S1 extracted-chunk clarity review and whole-document completeness | `gate` | `glm-5.3-flash@high,gpt-6.1-terra@medium,relay-gpt-6.1-terra@medium` |
| S2 build entity/relation extraction and merge summaries | `build` | `glm-5.4@max,gpt-6.1-terra@high,relay-gpt-6.1-terra@high` |
| S2 query high/low-level keyword extraction when needed | `keyword` | `glm-5.3-flash@low,gpt-6.1-terra@low,relay-gpt-6.1-terra@low` |
| S2 multiquery decomposition and source-count/fan-out planning (production/eval) | `decompose` | `glm-5.3-flash@high,gpt-6.1-terra@high,relay-gpt-6.1-terra@high` |
| S2 evidence-grounded synthesis (production/eval) | `synth` | `gpt-6.3-astra@xhigh,relay-gpt-6.3-astra@xhigh` |
| Evaluation answer/refusal scoring | `eval_judge` | `glm-5.4@max` |

Planner, gate, verification and decomposition prompts include concrete calibration
examples. Local embedding/reranking and the MinerU OCR service remain outside text
LLM routing.

### Authority, publication and derivatives

**P2 — catalog authority.** PostgreSQL library saves commit revision-guarded record
deltas, audit and pending work atomically, with durable bytes before references.
Conflicts fail explicitly; record deletion is refused. Configuration defaults to
JSON, while deployment #1 explicitly selects `papervault_catalog` as authority.
Its hourly verified `index.json` export is a projection. PostgreSQL failures never
fall back to JSON. Authority handoff fences writers; recovery after writes resume
preserves accepted mutations and proceeds forward. See the
[persistence decision](adr/0010-catalog-persistence-cutover.md).

**P4/P5a — verified publication.** Knowledge implementation selection defaults to
`legacy`; `postgres` requires its own rehearsed, committed authority handoff, not
just a flag. Catalog intake captures immutable inputs and recipes; jobs, attempts,
submissions, inventories, receipts and selections have separate identities. Attempts
write private LightRAG deltas over one pinned aggregate, using latest-row replacement
and tombstones. Verified sealed receipts precede atomic lineage/publication/audit/
outbox acceptance. Candidates do not move production selection. Immutable extraction
input/output/receipt bundles precede registration; legacy pending bundles grant no
catalog coverage. Recovery delivers original evidence without re-execution or
fabricated provenance. Complete coverage requires compatible selected publications
and fresh positive output observations, not backend `processed` alone. See the
[publication decision](adr/0011-catalog-knowledge-publication.md).

**P5b/P5c — recovery and derivative lifecycle.** Coordinated sets bind catalog,
retained sources, inputs, receipts and physical PostgreSQL/Neo4j outputs to one
verified checkpoint under drained writer barriers. Isolated restore/replay creates
new fences; sample generations cannot promote. Retention protects source bytes,
receipts, selections and reader/job/recovery dependencies. Only explicitly disposable
extract outputs superseded for ninety days can enter fenced, resumable GC; permanent
deletion intents serialize with new references. Rebuilds fork unselected candidates
and promote only complete compatible freshly verified manifests with exact revisions.
Shared reservations and fresh external usage accounting stop unfunded new intake/
execution at the 2 TB derivative cap, with an 80% alert and no emergency asset
purge. Sealed-receipt recovery remains available. Applied maintenance uses bounded
monthly windows. Same-host recovery sets do not establish host-loss recovery or
full-system RPO/RTO. [Operator procedures](../README.md#coordinated-recovery) and
[dated baselines](baselines.md) carry commands, qualification limits and measurements.

## Key quality goals

1. **Collection integrity and useful retrieval** — preserve durable identity/evidence while measuring recall, precision and availability with separate rulers.
2. **One authority per fact** — atomic catalog mutations and verified publication prevent exports or derived computation from becoming competing authorities.
3. **Fail-closed, recoverable execution** — explicit degradation, durable fences and retained uncertainty prevent silent acceptance, duplicate dispatch and destructive repair.
4. **Single-GPU operation** — bounded admission, concurrency and capacity preserve the published hardware envelope.
5. **Stable agent interface** — one MCP surface and thin client shells keep behavior inside the shared package.

Decisions and their reasons: `docs/adr/`.
