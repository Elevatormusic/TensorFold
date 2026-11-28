"""DeepSeek-V4.1 --parallel reply extents (TF_DS_REPLY_RESERVE): admission holds a modest reply, the extent grows in
place or moves (rows byte for byte) as the reply nears its end, kept prompts give room back, and a full window ends the
reply at what its extent holds. CPU tensors through the real MultiDecoder paths (no GPU, kernels or checkpoint)."""

import sys
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from test_deepseek_v41_spill import CHUNK, RAW, _decoder, _prompt, _rows, _serve  # noqa: E402

RESERVE = 4096


@pytest.fixture
def mods(monkeypatch, tmp_path):
    monkeypatch.setenv("TF_DS_KEEP", "1")
    monkeypatch.setenv("TF_DS_REPLY_RESERVE", str(RESERVE))
    monkeypatch.setenv("TF_DS_MEM_FLOOR_GIB", "0")  # no host-memory gate: several streams are live here
    model = ModuleType("tensorfold.families.deepseek_v41.cuda.model")
    model.RAW = RAW
    engine = ModuleType("tensorfold.families.deepseek_v41.cuda.engine")
    engine.PREFILL_CHUNK, engine.REPLAY = CHUNK, False
    monkeypatch.setitem(sys.modules, model.__name__, model)
    monkeypatch.setitem(sys.modules, engine.__name__, engine)
    for name in ("tensorfold.families.deepseek_v41.cuda.multi", "tensorfold.families.deepseek_v41.cuda.spill"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import tensorfold.families.deepseek_v41.cuda.multi as multi
    import tensorfold.families.deepseek_v41.cuda.spill as spill

    return multi, spill, tmp_path / "spill"


def _live(multi, md, prompt, count):
    """Admit and fill one request that stays live, with ``count`` reply tokens."""

    s = multi.Stream(list(prompt), count, None, draft=False, stop_eos=False)
    s.emit = lambda new: None
    md.admit(s)
    while s in md.filling:
        md._fill(s)
    return s


def _near_end(md, s):
    """The stream's written positions where the round after next would not fit its extent."""

    s.st.sc.length = s.size - 2 * (md.max_rows + 12) + 1


def test_admission_holds_the_reserve_not_the_whole_reply(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    s = _live(multi, md, _prompt(3000, 1), 100000)
    assert s.size == md.extents.size(3000 + RESERVE + md.max_rows + 12)
    assert s.count == 100000


def test_a_reply_grows_in_place_then_moves_with_its_rows(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    a = _live(multi, md, _prompt(3000, 1), 100000)
    base, size = a.base, a.size
    _near_end(md, a)
    a.st.sc.host.set(len(a.st.sc.host), [5] * 10)
    md._grow(a)
    assert (a.base, md.keep_stats.get("grown")) == (base, 1) and a.size > size
    assert a.st.sc.size == a.size and a.st.sc.length == size - 2 * (md.max_rows + 12) + 1
    b = _live(multi, md, _prompt(2500, 2), 50)        # takes the positions right after a's extent
    assert b.base == a.base + a.size
    before, n = _rows(md.pool, a.base, a.size), a.size
    held = len(a.st.sc.host)
    _near_end(md, a)
    md._grow(a)
    assert md.keep_stats.get("moved") == 1 and a.base != base
    for x, y in zip(before, _rows(md.pool, a.base, n)):
        assert torch.equal(x, y)
    assert len(a.st.sc.host) == held
    gaps = sum(b_ - a_ for a_, b_ in md.extents.gaps)
    assert gaps == md.extents.total - a.size - b.size     # the old extent went back, nothing twice


def test_a_reply_takes_the_room_left_when_its_doubled_extent_does_not_fit(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    a = _live(multi, md, _prompt(3000, 7), 1000000)
    while md.extents.take(2048) is not None:         # every other position busy
        pass
    md.extents.give(a.base + a.size, 2048)           # but one aligned step right after a's extent
    base, size, count = a.base, a.size, a.count
    _near_end(md, a)
    md._grow(a)
    assert (a.base, a.size, md.keep_stats.get("grown")) == (base, size + 2048, 1)
    assert "window full" not in md.keep_stats and a.count == count


def test_kept_prompts_give_room_to_a_growing_reply(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root, budget=0)
    md.spill = None
    k = _serve(multi, md, _prompt(40000, 3))         # a kept prompt of 40,000 positions
    assert md.kept
    a = _live(multi, md, _prompt(3000, 4), 1000000)
    while md.extents.take(2048) is not None:         # every other position busy
        pass
    size = a.size
    _near_end(md, a)
    md._grow(a)
    assert a.size > size and "window full" not in md.keep_stats
    assert not md.kept or md.keep_stats.get("shrunk")
    del k


def test_a_full_window_ends_the_reply_at_its_extent(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    a = _live(multi, md, _prompt(3000, 5), 1000000)
    while md.extents.take(2048) is not None:
        pass
    size = a.size
    _near_end(md, a)
    assert md._make_room([a]) == [a]                 # alone: nothing would give room back
    assert (a.size, a.waiting, md.keep_stats.get("window full")) == (size, False, 1)
    assert a.count == size - 3000 - md.max_rows - 12 > len(a.out)


def test_a_reply_without_room_waits_while_others_run_then_goes_on(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    a = _live(multi, md, _prompt(3000, 8), 1000000)
    b = _live(multi, md, _prompt(2500, 9), 1000000)
    gaps = list(md.extents.gaps)
    while md.extents.take(2048) is not None:
        pass
    size, count = a.size, a.count
    _near_end(md, a)
    assert md._make_room([a, b]) == [b]              # a waits, its rows in place; b runs
    assert (a.waiting, a.size, a.count, "window full" in md.keep_stats) == (True, size, count, False)
    with pytest.raises(multi.NoRoom):                # a new request waits behind it
        md.admit(multi.Stream(_prompt(100, 10), 50, None, draft=False, stop_eos=False))
    md.extents.gaps = gaps                           # a stream ended: its room is back
    assert md._make_room([a, b]) == [a, b]
    assert a.size > size and not a.waiting and a.count == count


def test_when_every_reply_waits_the_newest_ends(mods):
    multi, spill, root = mods
    md, _ = _decoder(multi, spill, root)
    a = _live(multi, md, _prompt(3000, 11), 1000000)
    b = _live(multi, md, _prompt(2500, 12), 1000000)
    while md.extents.take(2048) is not None:
        pass
    count = a.count
    _near_end(md, a)
    _near_end(md, b)
    assert md._make_room([b, a]) == [b]              # oldest first, whatever order: b, the newest, ends
    assert (a.waiting, a.count, md.keep_stats.get("window full")) == (True, count, 1)
    assert b.count == b.size - 2500 - md.max_rows - 12


def test_reserve_zero_holds_the_whole_reply(mods, monkeypatch):
    multi, spill, root = mods
    monkeypatch.setattr(multi, "REPLY_RESERVE", 0)
    md, _ = _decoder(multi, spill, root)
    s = _live(multi, md, _prompt(3000, 6), 20000)
    assert s.size == md.extents.size(3000 + 20000 + md.max_rows + 12)
    _near_end(md, s)
    assert md._grow(s) and not md.keep_stats
