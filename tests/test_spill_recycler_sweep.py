"""The spill recycler's read index and sweep after a pass that drops nothing.

``forget`` drops a superseded manifest at write time without touching its
files; those files stay named by nobody until a recycler pass reaches the
sweep at the end of ``recycle``. The same pass rebuilds the read index that
serves spilled boundaries to new prompts. The old gate (``if dropped or
freed``) skipped both the sweep and the reindex whenever the pass had nothing
to drop, which is the common case once the disk sits at its budget.
"""

import time

import pytest

pytest.importorskip("torch")
pytest.importorskip("numpy")


def _spill(tmp_path):
    from tensorfold.families.deepseek_v41.cuda import spill

    return spill.Spill(tmp_path / "root", engine="testengine", rank=0, pool=None, ratios={0: 4},
                       budget=1 << 40, max_age=3600.0, min_top=4096, device="cpu")


def _file(sp, name, body=b"x" * 64):
    sp._path(name).write_bytes(body)
    return name


def _manifest(sp, name):
    """A manifest whose files exist: one segment and one snapshot."""
    seg = {"file": _file(sp, f"seg-{name}-0.st"), "p0": 0, "from": 0, "to": 8192}
    snap = {"file": _file(sp, f"snap-{name}-4096.st"), "full": False}
    m = {"format": 1, "engine": sp.engine, "name": name, "top": 8192, "replay": True,
         "segments": [seg], "snaps": {"4096": snap}, "created": time.time()}
    sp._write_json(sp._entry(name), m)
    sp.manifests[name] = m
    return m


def test_a_pass_with_nothing_to_drop_still_rebuilds_the_read_index(tmp_path):
    sp = _spill(tmp_path)
    _manifest(sp, "keep")
    # A boundary whose manifest is gone: exactly what ``forget`` leaves behind.
    # No orphan file, nothing for age or size: the read index is the only thing
    # this pass can get wrong.
    sp.index["deadbeef"] = [("gone", 4096, False)]
    assert sp.manifests and "deadbeef" in sp.index, "precondition: stale index, nothing to drop"

    sp.recycle(pinned={"keep"})

    assert "deadbeef" not in sp.index, \
        "a pass that dropped nothing kept boundaries whose manifest is gone"
    assert set(sp.manifests) == {"keep"}, "the pinned entry must survive"


def test_a_pass_with_nothing_to_drop_still_sweeps_a_file_nobody_names(tmp_path):
    sp = _spill(tmp_path)
    _manifest(sp, "keep")
    # A file no manifest names: what ``forget`` leaves on disk. Nothing here
    # needs dropping for age or size, so the sweep is this pass's only job.
    orphan = _file(sp, "seg-forgotten-0.st", b"nothing names me")
    assert sp.manifests and sp._path(orphan).exists(), "precondition: unreferenced file"

    sp.recycle(pinned={"keep"})

    assert not sp._path(orphan).exists(), \
        "a pass that dropped nothing left a file nobody names on disk"
    left = {p.name for p in sp.dir.iterdir()}
    assert left == sp._referenced() | {"entry-keep.json"}, f"stray files left: {left - sp._referenced()}"
