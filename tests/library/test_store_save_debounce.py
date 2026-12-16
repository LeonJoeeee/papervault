"""Save-cost controls (issue #34): debounce, forced flush, O(1) rotation, crash recovery."""
import json

from papervault.library.models import Paper
from papervault.library.store import Library


def _lib(tmp_path, interval="5"):  # explicit opt-in; shipped default is 0/off
    import os
    prev = (os.environ.get("PAPERVAULT_SAVE_MIN_INTERVAL_S"),
            os.environ.get("PAPERVAULT_BIB_MIN_INTERVAL_S"))
    os.environ["PAPERVAULT_SAVE_MIN_INTERVAL_S"] = interval
    os.environ["PAPERVAULT_BIB_MIN_INTERVAL_S"] = "60"
    lib = Library(root=tmp_path)
    # restore the conftest session pins (review finding 5: del leaked 60s to later tests)
    os.environ["PAPERVAULT_SAVE_MIN_INTERVAL_S"] = prev[0] if prev[0] is not None else "0"
    os.environ["PAPERVAULT_BIB_MIN_INTERVAL_S"] = prev[1] if prev[1] is not None else "0"
    return lib


def _add(lib, key):
    lib._papers[key] = Paper(key=key, title=f"Paper {key}", authors=["A"], year=2020)
    lib._reindex(lib._papers[key])


def _index_keys(tmp_path):
    return set(json.loads((tmp_path / "index.json").read_text())["papers"].keys())


def test_debounce_skips_then_force_flushes(tmp_path):
    lib = _lib(tmp_path)
    _add(lib, "A1")
    lib.save()                       # first save: real (last_save was 0)
    assert _index_keys(tmp_path) == {"A1"}
    _add(lib, "A2")
    lib.save()                       # within interval: skipped, dirty
    assert _index_keys(tmp_path) == {"A1"}
    assert lib._index_dirty is True
    lib.save(force=True)             # drain flush
    assert _index_keys(tmp_path) == {"A1", "A2"}
    assert lib._index_dirty is False


def test_interval_elapsed_saves_again(tmp_path, monkeypatch):
    lib = _lib(tmp_path)
    _add(lib, "A1")
    lib.save()
    _add(lib, "A2")
    monkeypatch.setattr(lib, "_last_index_save", lib._last_index_save - 10)
    lib.save()                       # interval elapsed: real save
    assert _index_keys(tmp_path) == {"A1", "A2"}


def test_rotation_first_validates_then_renames(tmp_path):
    lib = _lib(tmp_path, interval="0")
    _add(lib, "A1")
    lib.save(force=True)             # rotation 1: parse-validated path
    assert lib._rotation_validated is True
    first = (tmp_path / "index.json").read_text()
    _add(lib, "A2")
    lib.save(force=True)             # rotation 2: O(1) rename path
    assert (tmp_path / "index.json.bak").read_text() == first  # bak == previous primary
    assert _index_keys(tmp_path) == {"A1", "A2"}


def test_missing_primary_recovers_from_bak(tmp_path):
    lib = _lib(tmp_path, interval="0")
    _add(lib, "A1")
    lib.save(force=True)
    _add(lib, "A2")
    lib.save(force=True)
    (tmp_path / "index.json").unlink()   # crash shape: rename happened, write didn't
    lib2 = Library(root=tmp_path)
    assert "A1" in lib2._papers          # recovered from .bak (previous primary)



def test_flush_if_dirty_writes_only_when_dirty(tmp_path):
    lib = _lib(tmp_path)
    _add(lib, "A1")
    lib.save()
    assert lib.flush_if_dirty() is False       # clean: no write
    _add(lib, "A2")
    lib.save()                                  # debounced -> dirty
    assert lib.flush_if_dirty() is True
    assert _index_keys(tmp_path) == {"A1", "A2"}


def test_dirty_flush_persists_index_while_respecting_bib_cadence(tmp_path):
    lib = _lib(tmp_path)
    _add(lib, "A1")
    lib.save(force=True)
    first_bib = lib.bib_path.read_bytes()
    first_bib_save = lib._last_bib_save
    _add(lib, "A2")
    lib.save()  # debounced
    assert lib.flush_if_dirty() is True
    assert _index_keys(tmp_path) == {"A1", "A2"}
    assert lib._index_dirty is False
    assert lib.bib_path.read_bytes() == first_bib
    assert lib._last_bib_save == first_bib_save
    lib._last_bib_save -= 61
    _add(lib, "A3")
    lib.save()
    assert lib.flush_if_dirty() is True
    assert "A3" in lib.bib_path.read_text()
    _add(lib, "A4")
    lib.save(force=True)  # explicit force retains its original BibTeX behavior
    assert "A4" in lib.bib_path.read_text()


def test_out_of_band_corruption_never_clobbers_bak(tmp_path):
    lib = _lib(tmp_path, interval="0")
    _add(lib, "A1")
    lib.save(force=True)                        # rotation validated
    _add(lib, "A2")
    lib.save(force=True)                        # bak now holds the A1 snapshot
    good_bak = (tmp_path / "index.json.bak").read_text()
    (tmp_path / "index.json").write_text('{"version": 1, "papers": {TRUNCATED')  # bit-rot
    _add(lib, "A3")
    lib.save(force=True)                        # sanity gate must PRESERVE .bak
    assert (tmp_path / "index.json.bak").read_text() == good_bak
    assert _index_keys(tmp_path) == {"A1", "A2", "A3"}  # primary rewritten good


def test_first_save_with_corrupt_primary_preserves_bak(tmp_path):
    lib = _lib(tmp_path, interval="0")
    _add(lib, "A1")
    lib.save(force=True)
    _add(lib, "A2")
    lib.save(force=True)
    good_bak = (tmp_path / "index.json.bak").read_text()
    (tmp_path / "index.json").write_text("NOT JSON")
    lib2 = Library(root=tmp_path)               # fresh process: recovers from bak
    assert "A1" in lib2._papers
    lib2.save(force=True)                       # first save, corrupt primary on entry
    assert (tmp_path / "index.json.bak").read_text() == good_bak  # bak untouched


def test_save_bib_scandir_is_byte_identical_to_uncached_to_bibtex(tmp_path):
    """Fast scandir-indexed _save_bib must match uncached Paper.to_bibtex byte-for-byte
    across regular files, symlinks, empty/sub-floor files, terminal txt, and merged rows."""
    from papervault.library.models import MIN_TXT_SERVE_BYTES

    lib = _lib(tmp_path, interval="0")

    # 1. Regular PDF + MD
    _add(lib, "RegBoth")
    (lib.pdfs_dir / "RegBoth.pdf").write_bytes(b"%PDF-1.4 content")
    (lib.md_dir / "RegBoth.md").write_text("# full markdown body\n", encoding="utf-8")

    # 2. Symlink PDF + dangling symlink MD
    ext_dir = tmp_path / "external_store"
    ext_dir.mkdir()
    real_pdf = ext_dir / "target.pdf"
    real_pdf.write_bytes(b"%PDF-1.4 symlink target")
    (lib.pdfs_dir / "SymPaper.pdf").symlink_to(real_pdf)
    (lib.md_dir / "SymPaper.md").symlink_to(ext_dir / "dangling.md")
    _add(lib, "SymPaper")

    # 3. Empty PDF + valid TXT (non-terminal, >= MIN_TXT_SERVE_BYTES)
    _add(lib, "TxtValid")
    (lib.pdfs_dir / "TxtValid.pdf").write_bytes(b"")
    (lib.txt_dir / "TxtValid.txt").write_text("x" * (MIN_TXT_SERVE_BYTES + 10), encoding="utf-8")

    # 4. Sub-floor TXT (must be omitted)
    _add(lib, "TxtSmall")
    (lib.txt_dir / "TxtSmall.txt").write_text("too short", encoding="utf-8")

    # 5. Terminal paper with large TXT (must be omitted)
    lib._papers["TxtTerm"] = Paper(
        key="TxtTerm", title="Terminal paper", authors=["A"], year=2020, download_status="extract_failed",
    )
    lib._reindex(lib._papers["TxtTerm"])
    (lib.txt_dir / "TxtTerm.txt").write_text("y" * (MIN_TXT_SERVE_BYTES + 10), encoding="utf-8")

    # 6. Merged row with absorbed PDF/MD stored under another key's path
    absorbed_pdf = lib.pdfs_dir / "OldTwin.pdf"
    absorbed_pdf.write_bytes(b"%PDF-1.4 absorbed")
    absorbed_md = lib.md_dir / "OldTwin.md"
    absorbed_md.write_text("# absorbed md\n", encoding="utf-8")
    lib._papers["MergedRow"] = Paper(
        key="MergedRow",
        title="Merged paper",
        authors=["B"],
        year=2021,
        pdf_path="pdfs/OldTwin.pdf",
        md_path="extracts/md/OldTwin.md",
        merge_budget={"merge_id": "m1", "generation": 1, "spent": 0, "budget": 3},
    )
    lib._reindex(lib._papers["MergedRow"])

    # 6b. Merged row with absorbed valid TXT (and no PDF/MD)
    absorbed_txt = lib.txt_dir / "OldTwinTxt.txt"
    absorbed_txt.write_text("z" * (MIN_TXT_SERVE_BYTES + 10), encoding="utf-8")
    lib._papers["MergedTxt"] = Paper(
        key="MergedTxt",
        title="Merged txt paper",
        authors=["B2"],
        year=2021,
        txt_path="extracts/txt/OldTwinTxt.txt",
        merge_budget={"merge_id": "m2", "generation": 1, "spent": 0, "budget": 3},
    )
    lib._reindex(lib._papers["MergedTxt"])

    # 7. Domain-quarantined paper (must be excluded from library.bib)
    lib._papers["OffDom"] = Paper(
        key="OffDom", title="Off domain", authors=["C"], year=2022, domain_status="off_domain",
    )
    lib._reindex(lib._papers["OffDom"])

    lib.save(force=True)
    actual_bib = lib.bib_path.read_text(encoding="utf-8")

    expected_entries = [
        p.to_bibtex(library=lib)
        for p in lib._papers.values()
        if p.domain_status is None
    ]
    expected_bib = "\n\n".join(expected_entries) + "\n"

    assert actual_bib == expected_bib
    assert str(real_pdf.resolve()) in actual_bib
    assert str(absorbed_pdf.resolve()) in actual_bib
    assert str(absorbed_md.resolve()) in actual_bib
    assert "TxtValid.txt" in actual_bib
    assert "TxtSmall.txt" not in actual_bib
    assert "TxtTerm.txt" not in actual_bib
    assert "OffDom" not in actual_bib


def test_flush_if_dirty_flushes_deferred_bib_once_interval_elapses(tmp_path):
    """A force=True, force_bib=False save leaves _index_dirty=False and _bib_dirty=True;
    flush_if_dirty() must wait for the BibTeX interval and then refresh library.bib."""
    lib = _lib(tmp_path, interval="5")
    _add(lib, "A1")
    lib.save(force=True)
    assert lib._index_dirty is False and lib._bib_dirty is False

    _add(lib, "A2")
    lib.save(force=True, force_bib=False)
    assert lib._index_dirty is False
    assert lib._bib_dirty is True
    assert "A2" not in lib.bib_path.read_text(encoding="utf-8")

    # Within the 60s cadence: no-op.
    assert lib.flush_if_dirty() is False
    assert lib._bib_dirty is True

    # Once the interval elapses: flush_if_dirty() refreshes library.bib cleanly.
    lib._last_bib_save -= 61
    assert lib.flush_if_dirty() is True
    assert lib._bib_dirty is False
    assert "A2" in lib.bib_path.read_text(encoding="utf-8")
    assert lib.flush_if_dirty() is False


def test_save_bib_scandir_io_error_aborts_and_preserves_existing_bib(tmp_path, monkeypatch):
    """Directory-level OSError (e.g. EIO) must NOT silently emit an attachment-free
    library.bib or clear _bib_dirty."""
    import errno
    import os

    lib = _lib(tmp_path, interval="0")
    _add(lib, "A1")
    (lib.pdfs_dir / "A1.pdf").write_bytes(b"%PDF-1.4 intact")
    lib.save(force=True)
    good_bib = lib.bib_path.read_text(encoding="utf-8")
    assert "A1.pdf" in good_bib

    _add(lib, "A2")
    lib._last_bib_save -= 61

    def failing_scandir(path):
        raise OSError(errno.EIO, "simulated disk read error", str(path))

    monkeypatch.setattr(os, "scandir", failing_scandir)
    lib.save(force=True, force_bib=False)
    # Existing library.bib must remain intact and _bib_dirty must stay True for retry.
    assert lib.bib_path.read_text(encoding="utf-8") == good_bib
    assert lib._bib_dirty is True
