"""Режимы этапа 5 (src/variants.py): активность меток, счётчик движения, страты.

- при 100% у всех меток прогон побитно совпадает с engine / engine_fast;
- при активности < 100% эталон и близнец Numba совпадают попытка в попытку;
- счётчик движения сверен с подробной историей engine.run_seed;
- стратифицированное перемешивание: эталон и ядро, сохранение состава страт, краевые случаи.
"""

from __future__ import annotations

from collections import Counter

import numba
import numpy as np
import pytest

from src import variants as v
from src.aggregation import Grid, Ruler, profile, random_level, trajectory
from src.cells import LEFT, RIGHT, Action, Cell, Reason, Rule
from src.engine import Stop, run_seed
from src.engine_fast import run_seed_fast
from src.metrics import inversions
from src.rng import GOLDEN_GAMMA, SplitMix64

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION

COMPOSITIONS = {
    "B+S": ({0: 5, 1: 4}, {0: B, 1: S}),
    "B+I": ({0: 4, 1: 5}, {0: B, 1: I}),
    "I+S": ({0: 5, 1: 5}, {0: I, 1: S}),
    "B+I+S": ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}),
    "B|B": ({0: 5, 1: 5}, {0: B, 1: B}),
}
FULL = {0: 100, 1: 100, 2: 100}


def values_for(n: int, seed: int) -> list[int]:
    return list(range(n)) if seed % 2 == 0 else [x % 4 for x in range(n)]


# ---------------------------------------------------------------------------
# Активность 100% = базовый движок
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(COMPOSITIONS))
def test_full_activity_matches_base_engine_bitwise(name: str) -> None:
    counts, rules = COMPOSITIONS[name]
    n = sum(counts.values())
    for seed in range(6):
        values = values_for(n, seed)
        base = run_seed(seed, values, counts, rules, record_history=True)
        fast_base = run_seed_fast(seed, values, counts, rules)
        for fast in (False, True):
            got = v.run_seed_activity(seed, values, counts, rules, FULL, fast=fast, record_history=True)
            assert replace_history(got.result) == replace_history(base)
            assert got.result == fast_base
            assert len(got.history) == len(base.history)
            for mine, theirs in zip(got.history, base.history):
                assert mine.draw is None and not mine.skipped
                assert mine.rng_before == theirs.rng_before and mine.rng_after == theirs.rng_after
                assert mine.position == theirs.position and mine.side == theirs.side
                r = theirs.result
                assert (mine.action, mine.reason, mine.target, mine.partner) == (
                    r.action, r.reason, r.target, r.partner)
                assert (mine.pointer_before, mine.pointer_after) == (r.pointer_before, r.pointer_after)
                assert mine.initiator == r.initiator and mine.order == theirs.order


def replace_history(result):
    from dataclasses import replace

    return replace(result, history=None)


def test_full_activity_on_large_queue_matches_fast_engine() -> None:
    for counts, rules in [({0: 50, 1: 50}, {0: B, 1: S}), ({0: 33, 1: 33, 2: 33}, {0: B, 1: I, 2: S})]:
        n = sum(counts.values())
        got = v.run_seed_activity(0, list(range(n)), counts, rules, FULL)
        assert got.result == run_seed_fast(0, list(range(n)), counts, rules)


# ---------------------------------------------------------------------------
# Активность < 100%: эталон против близнеца
# ---------------------------------------------------------------------------

ACTIVITIES = [{0: 100, 1: 50, 2: 25}, {0: 75, 1: 10, 2: 100}, {0: 5, 1: 100, 2: 60}, {0: 1, 1: 1, 2: 1}]


@pytest.mark.parametrize("name", list(COMPOSITIONS))
@pytest.mark.parametrize("k", range(len(ACTIVITIES)))
def test_python_and_numba_match_attempt_by_attempt(name: str, k: int) -> None:
    counts, rules = COMPOSITIONS[name]
    n = sum(counts.values())
    activity = ACTIVITIES[k]
    for seed in range(4):
        values = values_for(n, seed)
        py = v.run_seed_activity(seed, values, counts, rules, activity, fast=False, record_history=True)
        nb = v.run_seed_activity(seed, values, counts, rules, activity, record_history=True,
                                 history_capacity=10**6)
        assert py.result == nb.result
        assert py.history == nb.history
        skipped = [s for s in py.history if s.skipped]
        drawn = [s for s in py.history if s.draw is not None]
        if min(activity[label] for label in counts) < 100:
            assert drawn  # число активности действительно тянется
        for s in skipped:
            assert s.side is None and s.action is None and s.draw >= activity[label_of(py, s)]
        # Обе реализации с одинаковым счётчиком движения.
        total = py.result.swaps
        py_m = v.run_seed_activity(seed, values, counts, rules, activity, fast=False, total_swaps=total)
        nb_m = v.run_seed_activity(seed, values, counts, rules, activity, total_swaps=total)
        assert np.array_equal(py_m.movement, nb_m.movement)
        assert py_m.result.swaps == total


def label_of(run, step) -> int:
    return {c.cell_id: c.label for c in run.result.start}[step.initiator]


def test_draws_only_for_labels_below_full_activity() -> None:
    counts, rules = COMPOSITIONS["B|B"]
    run = v.run_seed_activity(3, list(range(10)), counts, rules, {0: 100, 1: 40},
                              fast=False, record_history=True)
    labels = {c.cell_id: c.label for c in run.result.start}
    for s in run.history:
        assert (s.draw is None) == (labels[s.initiator] == 0)
        if s.skipped:
            # Пропуск: ни монетки, ни хода; потрачено ровно два числа (позиция и активность).
            rng = SplitMix64(0)
            rng.state = s.rng_before
            rng.rand_below(10)
            rng.rand_below(100)
            assert rng.state == s.rng_after


def test_numba_kernels_are_compiled_with_unsigned_state() -> None:
    assert not numba.config.DISABLE_JIT
    counts, rules = COMPOSITIONS["B+S"]
    v.run_seed_activity(0, list(range(9)), counts, rules, {0: 100, 1: 50}, total_swaps=10)
    v.stratified_pairs_fast([0, 1, 0, 1], [0, 0, 1, 1], 5, 3)
    for kernel, position in ((v._run_activity, 5), (v._stratified_pairs, 0)):
        assert isinstance(kernel, numba.core.registry.CPUDispatcher)
        assert kernel.signatures
        assert kernel.py_func.__code__.co_varnames[position] == "state"
        for signature in kernel.signatures:
            assert signature[position] == numba.types.uint64


def test_activity_input_checks() -> None:
    counts, rules = COMPOSITIONS["B|B"]
    for bad in ({0: 100}, {0: 100, 1: 0}, {0: 100, 1: 101}, {0: 100, 1: 50.0},
                {0: 100, 1: True}, [100, 100]):
        for fast in (False, True):
            with pytest.raises(ValueError):
                v.run_seed_activity(0, list(range(10)), counts, rules, bad, fast=fast)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        v.run_seed_activity(0, list(range(10)), counts, rules, FULL, total_swaps=-1)
    with pytest.raises(ValueError):
        v.run_activity_fast([Cell(0, 1, B, 0), Cell(0, 2, B, 0)], 1, FULL)
    with pytest.raises(ValueError):
        v.run_activity_fast([Cell(0, 1, B, 0), Cell(1, 2, B, 0)], -1, FULL)


# ---------------------------------------------------------------------------
# Медленный пузырёк: инварианты
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slow", [100, 75, 50, 25, 10, 5])
def test_slow_bubble_swaps_equal_inversions(slow: int) -> None:
    for seed in range(3):
        run = v.run_seed_activity(seed, list(range(100)), {0: 50, 1: 50}, {0: B, 1: B}, {0: 100, 1: slow})
        r = run.result
        assert r.stop.value == "sorted"
        assert r.swaps == inversions([c.value for c in r.start])


def test_slow_label_initiates_fewer_swaps() -> None:
    init = {}
    for slow in (100, 50):
        totals = np.zeros(2)
        for seed in range(5):
            run = v.run_seed_with_movement(seed, list(range(100)), {0: 50, 1: 50}, {0: B, 1: B},
                                           {0: 100, 1: slow})
            totals += run.movement[:, :, v.MV_SWAPS].sum(axis=0)
        init[slow] = totals
    fast, slow = init[50]
    assert slow < 0.8 * fast  # медленные начинают заметно меньше обменов
    a, b = init[100]
    assert abs(a - b) < 0.1 * (a + b)  # при равной активности — примерно поровну


# ---------------------------------------------------------------------------
# Счётчик движения против подробной истории engine.run_seed
# ---------------------------------------------------------------------------


def movement_from_engine_history(result) -> np.ndarray:
    """Независимый пересчёт счётчика из истории эталонного движка."""
    labels = sorted({c.label for c in result.start})
    code = {label: i for i, label in enumerate(labels)}
    label_of = {c.cell_id: c.label for c in result.start}
    out = np.zeros((4, len(labels), len(v.MV_FIELDS)), dtype=np.int64)
    total = result.swaps
    done = 0
    previous = [c.cell_id for c in result.start]
    for step in result.history:
        r = step.result
        q = 0 if total == 0 else min(3, 4 * done // total)
        c = code[label_of[r.initiator]]
        out[q, c, v.MV_ATTEMPTS] += 1
        if r.action is Action.SWAP:
            before = {cid: pos for pos, cid in enumerate(previous)}
            after = {cid: pos for pos, cid in enumerate(step.order)}
            shifts = {cid: after[cid] - before[cid] for cid in after}
            assert sum(shifts.values()) == 0  # сумма сдвигов со знаком в обмене — ноль
            moved = [cid for cid, d in shifts.items() if d != 0]
            assert sorted(moved) == sorted([r.initiator, r.partner])
            own = shifts[r.initiator]
            pc = code[label_of[r.partner]]
            out[q, c, v.MV_SWAPS] += 1
            out[q, c, v.MV_OWN_LEN] += abs(own)
            out[q, c, v.MV_OWN_SIGNED] += own
            out[q, pc, v.MV_MOVED] += 1
            out[q, pc, v.MV_MOVED_LEN] += abs(shifts[r.partner])
            out[q, pc, v.MV_MOVED_SIGNED] += shifts[r.partner]
            done += 1
        elif r.action is Action.POINTER:
            out[q, c, v.MV_POINTER] += 1
        else:
            out[q, c, v.MV_NO_ACTION] += 1
            if r.reason is Reason.PREFIX_UNSORTED:
                out[q, c, v.MV_BLOCKED] += 1
        previous = list(step.order)
    return out


@pytest.mark.parametrize("name", list(COMPOSITIONS))
def test_movement_counter_matches_engine_history(name: str) -> None:
    counts, rules = COMPOSITIONS[name]
    n = sum(counts.values())
    for seed in range(6):
        values = values_for(n, seed)
        base = run_seed(seed, values, counts, rules, record_history=True)
        expected = movement_from_engine_history(base)
        for fast in (False, True):
            got = v.run_seed_activity(seed, values, counts, rules, FULL, fast=fast, total_swaps=base.swaps)
            assert np.array_equal(got.movement, expected), (name, seed, fast)
        both = v.run_seed_with_movement(seed, values, counts, rules, FULL)
        assert np.array_equal(both.movement, expected)
        assert both.result == run_seed_fast(seed, values, counts, rules)
        # Сдвиги со знаком гасят друг друга, попытки сходятся с итогом прогона.
        m = expected
        assert m[:, :, v.MV_OWN_SIGNED].sum() + m[:, :, v.MV_MOVED_SIGNED].sum() == 0
        assert m[:, :, v.MV_SWAPS].sum() == m[:, :, v.MV_MOVED].sum() == base.swaps
        assert m[:, :, v.MV_ATTEMPTS].sum() == base.attempts
        assert m[:, :, v.MV_SKIPPED].sum() == 0


def test_movement_quarters_split_swaps_evenly() -> None:
    run = v.run_seed_with_movement(1, list(range(40)), {0: 20, 1: 20}, {0: B, 1: S}, FULL)
    per_quarter = run.movement[:, :, v.MV_SWAPS].sum(axis=1)
    s = run.result.swaps
    assert per_quarter.tolist() == [sum(1 for k in range(s) if min(3, 4 * k // s) == q) for q in range(4)]
    assert v.quarter(0, 0) == 0 and v.quarter(5, 8) == 2 and v.quarter(8, 8) == 3


# ---------------------------------------------------------------------------
# Страты, зоны и стратифицированное перемешивание
# ---------------------------------------------------------------------------


def test_strata_on_hand_examples() -> None:
    values = [0, 1, 3, 2, 4, 5, 9, 6, 7, 8]
    assert v.strata_in_place(values).tolist() == [0, 0, 1, 1, 0, 0, 1, 1, 1, 1]
    assert v.sorted_prefix_end(values) == 2  # 0 1 3 упорядочены, дальше 2 < 3
    assert v.final_prefix_end(values) == 1  # 0 1 на местах, 3 — нет
    assert v.strata_prefix(values).tolist() == [0, 0, 0] + [1] * 7
    assert v.strata_prefix(values, final=True).tolist() == [0, 0] + [1] * 8
    assert v.final_prefix_end([3, 0, 1, 2]) == -1
    assert v.strata_prefix([3, 0, 1, 2], final=True).tolist() == [1, 1, 1, 1]
    assert v.sorted_prefix_end([0, 1, 2]) == 2 and v.final_prefix_end([0, 1, 2]) == 2
    assert v.strata_zones(10).tolist() == list(range(10))
    assert v.strata_zones(99).tolist() == [p * 10 // 99 for p in range(99)]
    assert v.strata_zones(100)[:12].tolist() == [0] * 10 + [1, 1]


def test_zone_shares_and_strata_info() -> None:
    codes = [0] * 5 + [1] * 5 + [0, 1] * 5
    shares = v.zone_shares(codes, 2, zones=4)
    assert np.allclose(shares, [[1.0, 0.0], [0.0, 1.0], [0.6, 0.4], [0.4, 0.6]])
    assert np.allclose(shares.sum(axis=1), 1.0)
    info = v.strata_info([0, 0, 1, 1, 0], [0, 0, 1, 1, 2])
    assert (info.strata, info.nontrivial, info.nontrivial_cells) == (3, 0, 0)
    info = v.strata_info([0, 1, 1, 1, 0], [0, 0, 1, 1, 1])
    assert (info.strata, info.nontrivial, info.nontrivial_cells) == (2, 2, 5)
    assert info.nontrivial_share == 1.0 and info.mean_nontrivial_size == 2.5


def random_codes(seed: int, n: int, k: int) -> list[int]:
    rng = SplitMix64(seed)
    return [rng.rand_below(k) for _ in range(n)]


@pytest.mark.parametrize("seed", range(10))
def test_stratified_shuffle_keeps_counts_per_stratum(seed: int) -> None:
    n = 10 + 7 * seed
    codes = random_codes(seed, n, 2 + seed % 2)
    for strata in (v.strata_zones(n), v.strata_in_place(random_codes(seed + 50, n, 50)),
                   np.array(random_codes(seed + 99, n, 4))):
        rng = SplitMix64(seed)
        for _ in range(5):
            shuffled = v.stratified_shuffle(codes, strata, rng)
            for s in set(strata.tolist()):
                at = [p for p in range(n) if strata[p] == s]
                assert Counter(shuffled[p] for p in at) == Counter(codes[p] for p in at)


@pytest.mark.parametrize("seed", [0, 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64 - GOLDEN_GAMMA])
def test_stratified_kernel_matches_python(seed: int) -> None:
    for n, k, z in [(10, 2, 3), (37, 3, 10), (100, 2, 10), (99, 3, 7)]:
        codes = random_codes(n + k, n, k)
        for strata in (v.strata_zones(n, z), v.strata_prefix(random_codes(n, n, 100)),
                       np.zeros(n, dtype=np.int64)):
            rng = SplitMix64(seed)
            expected = v.stratified_pairs(codes, strata, rng, 20)
            state, got = v.stratified_pairs_fast(codes, strata, seed, 20)
            assert got.tolist() == expected.tolist() and state == rng.state


def test_one_stratum_is_the_ordinary_shuffle_and_random_level() -> None:
    codes = [0] * 50 + [1] * 50
    rng_a, rng_b = SplitMix64(7), SplitMix64(7)
    for _ in range(5):
        expected = list(codes)
        rng_b.shuffle(expected)
        assert v.stratified_shuffle(codes, np.zeros(100, dtype=np.int64), rng_a) == expected
    _, pairs = v.stratified_pairs_fast(codes, np.zeros(100, dtype=np.int64), 3, 20_000)
    level = float(random_level({0: 50, 1: 50}, Ruler.PAIRS))
    assert abs(pairs.mean() / 99 - level) < 0.002  # 49/99 при SD среднего около 0.0004


def test_singleton_strata_change_nothing() -> None:
    codes = random_codes(5, 30, 3)
    strata = np.arange(30)
    rng = SplitMix64(4)
    assert v.stratified_shuffle(codes, strata, rng) == codes
    assert rng.state == SplitMix64(4).state  # ни одного числа не потрачено
    state, pairs = v.stratified_pairs_fast(codes, strata, 4, 6)
    assert state == SplitMix64(4).state and set(pairs.tolist()) == {v._pairs(codes)}


def test_label_codes_of() -> None:
    assert v.label_codes_of([5, 3, 5, 9], [3, 5, 9]).tolist() == [1, 0, 1, 2]


# ---------------------------------------------------------------------------
# Режим «заходами»
# ---------------------------------------------------------------------------

BURST_COMPOSITIONS = {
    **COMPOSITIONS,
    "I|I": ({0: 5, 1: 5}, {0: I, 1: I}),
    "S|S": ({0: 5, 1: 5}, {0: S, 1: S}),
}
LIMITS = [5, 20, v.UNLIMITED_BURST]


@pytest.mark.parametrize("name", list(BURST_COMPOSITIONS))
def test_burst_limit_one_matches_base_engine_bitwise(name: str) -> None:
    counts, rules = BURST_COMPOSITIONS[name]
    n = sum(counts.values())
    for seed in range(6):
        values = values_for(n, seed)
        base = run_seed(seed, values, counts, rules, record_history=True)
        fast_base = run_seed_fast(seed, values, counts, rules)
        for fast in (False, True):
            got = v.run_seed_bursts(seed, values, counts, rules, 1, fast=fast, record_history=True)
            assert replace_history(got.result) == replace_history(base)
            assert got.result == fast_base
            for mine, theirs in zip(got.history, base.history, strict=True):
                assert mine.step == 1 and mine.burst == mine.index
                assert (mine.rng_before, mine.rng_after) == (theirs.rng_before, theirs.rng_after)
                assert mine.position == theirs.position and mine.side == theirs.side
                r = theirs.result
                assert (mine.action, mine.reason, mine.target, mine.partner) == (
                    r.action, r.reason, r.target, r.partner)
                assert (mine.pointer_before, mine.pointer_after) == (r.pointer_before, r.pointer_after)
                assert mine.order == theirs.order
            st = got.stats
            assert st[:, v.BS_BURSTS].sum() == base.attempts == st[:, v.BS_ATTEMPTS_SUM].sum()
            assert st[:, v.BS_ATTEMPTS_MAX].max() == 1


def test_burst_limit_one_on_large_queues() -> None:
    for counts, rules in [({0: 50, 1: 50}, {0: B, 1: S}), ({0: 50, 1: 50}, {0: I, 1: S}),
                          ({0: 33, 1: 33, 2: 33}, {0: B, 1: I, 2: S})]:
        n = sum(counts.values())
        for seed in (0, 1):
            got = v.run_seed_bursts(seed, list(range(n)), counts, rules, 1)
            assert got.result == run_seed_fast(seed, list(range(n)), counts, rules)


@pytest.mark.parametrize("name", list(BURST_COMPOSITIONS))
@pytest.mark.parametrize("limit", LIMITS)
def test_bursts_python_and_numba_match_attempt_by_attempt(name: str, limit: int) -> None:
    counts, rules = BURST_COMPOSITIONS[name]
    n = sum(counts.values())
    for seed in range(5):
        values = values_for(n, seed)
        py = v.run_seed_bursts(seed, values, counts, rules, limit, fast=False, record_history=True)
        nb = v.run_seed_bursts(seed, values, counts, rules, limit, record_history=True)
        assert py.result == nb.result
        assert py.history == nb.history
        assert np.array_equal(py.stats, nb.stats) and np.array_equal(py.swap_hist, nb.swap_hist)
        check_burst_history(py, limit)


def check_burst_history(run, limit: int) -> None:
    """Счётчик заходов против истории попыток; заход принадлежит одной клетке."""
    labels = {c.cell_id: c.label for c in run.result.start}
    code = {label: i for i, label in enumerate(run.label_order)}
    bursts: dict[int, list] = {}
    for s in run.history:
        bursts.setdefault(s.burst, []).append(s)
    expected = np.zeros_like(run.stats)
    hist = np.zeros_like(run.swap_hist)
    for steps in bursts.values():
        assert [s.step for s in steps] == list(range(1, len(steps) + 1))
        assert len({s.initiator for s in steps}) == 1  # заход принадлежит клетке
        assert len(steps) <= limit
        for prev, nxt in zip(steps, steps[1:]):  # позиция следует за клеткой
            assert nxt.position == (prev.target if prev.action is Action.SWAP else prev.position)
        c = code[labels[steps[0].initiator]]
        k = sum(s.action is Action.SWAP for s in steps)
        expected[c, v.BS_BURSTS] += 1
        expected[c, v.BS_WITH_SWAP] += k > 0
        expected[c, v.BS_ATTEMPTS_SUM] += len(steps)
        expected[c, v.BS_ATTEMPTS_MAX] = max(expected[c, v.BS_ATTEMPTS_MAX], len(steps))
        expected[c, v.BS_SWAPS_SUM] += k
        expected[c, v.BS_SWAPS_MAX] = max(expected[c, v.BS_SWAPS_MAX], k)
        hist[c, min(k, len(labels))] += 1
    expected[:, v.BS_CUT] = run.stats[:, v.BS_CUT]
    assert np.array_equal(expected, run.stats)
    assert np.array_equal(hist, run.swap_hist)
    assert run.stats[:, v.BS_SWAPS_SUM].sum() == run.result.swaps
    assert run.stats[:, v.BS_ATTEMPTS_SUM].sum() == run.result.attempts


def test_burst_input_checks() -> None:
    counts, rules = COMPOSITIONS["B|B"]
    for bad in (0, -1, 2.0, True, None):
        for fast in (False, True):
            with pytest.raises(ValueError):
                v.run_seed_bursts(0, list(range(10)), counts, rules, bad, fast=fast)  # type: ignore[arg-type]


def test_burst_kernel_is_compiled_with_unsigned_state() -> None:
    counts, rules = COMPOSITIONS["B+S"]
    v.run_seed_bursts(0, list(range(9)), counts, rules, 5)
    kernel = v._run_bursts
    assert isinstance(kernel, numba.core.registry.CPUDispatcher) and kernel.signatures
    assert kernel.py_func.__code__.co_varnames[5] == "state"
    for signature in kernel.signatures:
        assert signature[5] == numba.types.uint64


@pytest.mark.parametrize("limit", [1, 5, 20, 100, v.UNLIMITED_BURST])
def test_burst_swap_invariants(limit: int) -> None:
    n = 40
    for name, rules in [("B|B", {0: B, 1: B}), ("I|I", {0: I, 1: I}), ("B+I", {0: B, 1: I}),
                        ("S|S", {0: S, 1: S}), ("B+S", {0: B, 1: S}), ("I+S", {0: I, 1: S})]:
        for seed in range(3):
            run = v.run_seed_bursts(seed, list(range(n)), {0: 20, 1: 20}, rules, limit)
            r = run.result
            inv = inversions([c.value for c in r.start])
            assert r.stop is Stop.SORTED
            if S in rules.values():
                assert r.swaps <= inv
            else:
                assert r.swaps == inv
            assert run.stats[:, v.BS_SWAPS_SUM].sum() == r.swaps
            assert run.stats[:, v.BS_ATTEMPTS_SUM].sum() == r.attempts
            assert run.stats[:, v.BS_ATTEMPTS_MAX].max() <= limit
            assert run.swap_hist.sum() == run.stats[:, v.BS_BURSTS].sum()
            if limit == v.UNLIMITED_BURST:
                assert run.stats[:, v.BS_CUT].sum() == 0


# Ручные заходы на малых очередях. Клетки задаются явно, ГСЧ подбирается так, чтобы первая
# позиция попала на нужную клетку.


def rng_hitting(position: int, n: int, *, bits: list[int] | None = None) -> SplitMix64:
    """SplitMix64, у которого первое rand_below(n) — ``position`` (и, если задано, следующие
    rand_bit — ``bits``)."""
    for seed in range(100_000):
        probe = SplitMix64(seed)
        if probe.rand_below(n) != position:
            continue
        if bits is not None and [probe.rand_bit() for _ in bits] != bits:
            continue
        return SplitMix64(seed)
    raise AssertionError("не нашлось seed")


def queue(values: list[int], rules: list[Rule], pointers: list[int | None] | None = None) -> list[Cell]:
    pointers = pointers or [None] * len(values)
    return [Cell(i, values[i], rules[i], i % 2, pointers[i]) for i in range(len(values))]


def first_burst(run) -> list:
    return [s for s in run.history if s.burst == 1]


def test_insertion_with_sorted_prefix_slides_home_in_one_burst() -> None:
    values = [0, 2, 3, 4, 5, 1, 6]
    cells = queue(values, [B, B, B, B, B, I, B])
    run = v.run_bursts(cells, rng_hitting(5, 7), v.UNLIMITED_BURST, record_history=True)
    burst = first_burst(run)
    assert [s.action for s in burst] == [Action.SWAP] * 4
    assert [s.position for s in burst] == [5, 4, 3, 2]
    assert len(burst) == 4 and burst[-1].order[1] == 5  # клетка со значением 1 — на месте
    assert all(s.initiator == 5 for s in burst)
    assert run.result.stop is Stop.SORTED and run.stats[1, v.BS_BURSTS] == 1
    # С лимитом 2 тот же заход обрезается после двух обменов.
    cut = v.run_bursts(queue(values, [B, B, B, B, B, I, B]), rng_hitting(5, 7), 2, record_history=True)
    assert [s.action for s in first_burst(cut)] == [Action.SWAP] * 2
    assert cut.stats[1, v.BS_CUT] >= 1


def test_insertion_burst_ends_at_once_when_blocked() -> None:
    cells = queue([1, 0, 3, 2, 4], [B, B, B, I, B])
    run = v.run_bursts(cells, rng_hitting(3, 5), v.UNLIMITED_BURST, record_history=True, max_attempts=1)
    burst = first_burst(run)
    assert len(burst) == 1 and burst[0].reason is Reason.PREFIX_UNSORTED


def test_selection_scrolls_pointer_swaps_once_and_stops() -> None:
    # Клетка со значением 1 на позиции 4, указатель с 0: 0 <= 1 — сдвиг; 2 > 1 — обмен.
    values = [0, 2, 3, 4, 1, 5]
    cells = queue(values, [B, B, B, B, S, B], [None, None, None, None, 0, None])
    run = v.run_bursts(cells, rng_hitting(4, 6), v.UNLIMITED_BURST, record_history=True)
    burst = first_burst(run)
    assert [s.action for s in burst] == [Action.POINTER, Action.SWAP]
    assert burst[-1].target == 1 and burst[-1].order[1] == 4
    assert all(s.initiator == 4 for s in burst)
    # Если указатель уже на клетке, заход — одна попытка AT_POINTER.
    cells = queue([0, 1, 3, 2], [B, S, B, B], [None, 1, None, None])
    run = v.run_bursts(cells, rng_hitting(1, 4), v.UNLIMITED_BURST, record_history=True, max_attempts=1)
    assert first_burst(run)[0].reason is Reason.AT_POINTER


def test_bubble_keeps_going_after_empty_coin_while_other_side_is_bad() -> None:
    # Клетка 3 на позиции 1: слева 0 (в порядке), справа 2 (не в порядке).
    # Монетки: влево (пусто), влево (пусто), вправо (обмен) — заход не обрывается на пустых.
    values = [0, 3, 2, 4, 5]
    rng = rng_hitting(1, 5, bits=[0, 0, 1])
    run = v.run_bursts(queue(values, [B] * 5), rng, v.UNLIMITED_BURST, record_history=True)
    burst = first_burst(run)
    assert [s.side for s in burst] == [-1, -1, 1]
    assert [s.action for s in burst] == [Action.NONE, Action.NONE, Action.SWAP]
    # После обмена клетка 3 на позиции 2: слева 2, справа 4 — оба в порядке, заход окончен.
    assert len(burst) == 3 and run.result.stop is Stop.SORTED


def test_bubble_stops_when_both_neighbours_are_in_order() -> None:
    values = [1, 0, 2, 3, 5, 4]
    rng = rng_hitting(2, 6, bits=[1])
    run = v.run_bursts(queue(values, [B] * 6), rng, v.UNLIMITED_BURST, record_history=True)
    burst = first_burst(run)
    assert len(burst) == 1 and burst[0].action is Action.NONE  # 2: соседи 0 и 3 — в порядке


def test_bubble_rides_several_swaps_in_one_burst() -> None:
    values = [5, 0, 1, 2, 3, 4]
    rng = rng_hitting(0, 6, bits=[1] * 5)
    run = v.run_bursts(queue(values, [B] * 6), rng, v.UNLIMITED_BURST, record_history=True)
    burst = first_burst(run)
    assert [s.action for s in burst] == [Action.SWAP] * 5
    assert run.stats[:, v.BS_SWAPS_MAX].max() == 5 and run.result.attempts == 5


# ---------------------------------------------------------------------------
# Общий прогон этапа 5: обмен «выбора» с равными, лимит обменов, блоки, tie-break
# ---------------------------------------------------------------------------

DUP_COMPOSITIONS = {
    "B+S": ({0: 6, 1: 6}, {0: B, 1: S}),
    "I+S": ({0: 6, 1: 6}, {0: I, 1: S}),
    "B+I": ({0: 6, 1: 6}, {0: B, 1: I}),
    "S|S": ({0: 6, 1: 6}, {0: S, 1: S}),
    "B+I+S": ({0: 4, 1: 4, 2: 4}, {0: B, 1: I, 2: S}),
}
DUP_VALUES = [x % 4 for x in range(12)]  # 4 значения по 3 копии


@pytest.mark.parametrize("name", list(DUP_COMPOSITIONS))
def test_variant_without_swap_equal_is_base_engine_and_bursts(name: str) -> None:
    counts, rules = DUP_COMPOSITIONS[name]
    for seed in range(6):
        for values in (DUP_VALUES, list(range(12))):
            base = run_seed(seed, values, counts, rules)
            for fast in (False, True):
                got = v.run_seed_variant(seed, values, counts, rules, fast=fast, record_snapshots=True)
                assert got.result == base and got.stop_reason == "sorted"
                assert int(got.equal_swaps.sum()) == 0
                for limit in (5, v.UNLIMITED_BURST):
                    ref = v.run_seed_bursts(seed, values, counts, rules, limit, fast=False, record_history=True)
                    mine = v.run_seed_variant(seed, values, counts, rules, burst_limit=limit, fast=fast,
                                              record_snapshots=True, record_history=True)
                    assert mine.result == ref.result and mine.history == ref.history
                    assert np.array_equal(mine.stats, ref.stats) and np.array_equal(mine.swap_hist, ref.swap_hist)


@pytest.mark.parametrize("name", list(DUP_COMPOSITIONS))
@pytest.mark.parametrize("limit", [1, v.UNLIMITED_BURST])
def test_swap_equal_python_and_numba_match(name: str, limit: int) -> None:
    counts, rules = DUP_COMPOSITIONS[name]
    for seed in range(5):
        for max_swaps in (0, 7, 300):
            py = v.run_seed_variant(seed, DUP_VALUES, counts, rules, burst_limit=limit,
                                    selection_swap_equal=True, max_swaps=max_swaps, fast=False,
                                    record_snapshots=True, record_history=True)
            nb = v.run_seed_variant(seed, DUP_VALUES, counts, rules, burst_limit=limit,
                                    selection_swap_equal=True, max_swaps=max_swaps,
                                    record_snapshots=True, record_history=True, history_capacity=10**6)
            assert py.result == nb.result and py.history == nb.history
            assert py.stop_reason == nb.stop_reason
            assert np.array_equal(py.swap_positions, nb.swap_positions)
            assert np.array_equal(py.stats, nb.stats) and np.array_equal(py.equal_swaps, nb.equal_swaps)
            assert py.result.swaps <= max_swaps
            if py.stop_reason == "swap_limit":
                assert py.result.swaps == max_swaps
            if py.stop_reason == "sorted":
                vals = [c.value for c in py.result.final]
                assert vals == sorted(vals)


def test_swap_equal_swaps_with_an_equal_value_and_hits_the_swap_limit() -> None:
    # Клетка «выбора» со значением 1 на позиции 3, указатель 0; слева 0, 1 — равная.
    cells = queue([0, 1, 2, 1, 3], [B, B, B, S, B], [None, None, None, 0, None])
    run = v.run_variant(cells, rng_hitting(3, 5), burst_limit=v.UNLIMITED_BURST,
                        selection_swap_equal=True, max_swaps=1, record_history=True)
    burst = first_burst(run)
    assert [s.action for s in burst] == [Action.POINTER, Action.SWAP]
    assert burst[-1].target == 1 and int(run.equal_swaps.sum()) == 1
    assert run.stop_reason == "swap_limit" and run.result.swaps == 1
    # Базовое правило ту же равную проходит указателем и меняется только с большим (2).
    base = v.run_variant(queue([0, 1, 2, 1, 3], [B, B, B, S, B], [None, None, None, 0, None]),
                         rng_hitting(3, 5), burst_limit=v.UNLIMITED_BURST, record_history=True)
    assert [s.action for s in first_burst(base)] == [Action.POINTER, Action.POINTER, Action.SWAP]
    assert first_burst(base)[-1].target == 2
    # Обмен с равным не меняет инверсий: с лимитом снимков по инверсиям его не записать.
    with pytest.raises(ValueError):
        v.run_seed_variant(0, DUP_VALUES, *DUP_COMPOSITIONS["S|S"], selection_swap_equal=True)


def test_variant_kernel_is_compiled_with_unsigned_state() -> None:
    v.run_seed_variant(0, DUP_VALUES, *DUP_COMPOSITIONS["B+S"], selection_swap_equal=True, max_swaps=50)
    kernel = v._run_variant
    assert isinstance(kernel, numba.core.registry.CPUDispatcher) and kernel.signatures
    assert kernel.py_func.__code__.co_varnames[5] == "state"
    for signature in kernel.signatures:
        assert signature[5] == numba.types.uint64


def test_light_trajectory_and_frames_match_full_trajectory() -> None:
    for seed in range(4):
        run = v.run_seed_variant(seed, DUP_VALUES, *DUP_COMPOSITIONS["B+I+S"], record_snapshots=True)
        full = trajectory(run.result)
        light = v.light_trajectory(run)
        assert light.swap_positions == full.swap_positions and light.labels == full.labels
        ks = [run.result.swaps, 0, 3, 3, 1]
        assert np.array_equal(v.frames_at(12, run.swap_positions, ks), full.frames[ks])
        assert profile(light, Grid.MAIN) == profile(full, Grid.MAIN)


def test_first_sorted_frame() -> None:
    run = v.run_seed_variant(2, list(range(12)), {0: 6, 1: 6}, {0: B, 1: I})
    values = [c.value for c in run.result.start]
    coarse = [x // 3 for x in values]
    k = v.first_sorted_frame(coarse, run.swap_positions)
    frames = v.frames_at(12, run.swap_positions, range(run.result.swaps + 1))
    ok = [all(coarse[f[p]] <= coarse[f[p + 1]] for p in range(11)) for f in frames]
    assert k == ok.index(True)
    assert v.first_sorted_frame(values, run.swap_positions) == run.result.swaps
    assert v.first_sorted_frame([0, 1, 1], np.zeros((0, 2), dtype=np.int64)) == 0
    assert v.first_sorted_frame([1, 0], np.zeros((0, 2), dtype=np.int64)) is None


def test_tie_break_keys_and_same_coarse_start() -> None:
    cells = queue([2, 0, 2, 1, 0, 2], [B] * 6)
    keys = v.tie_break_values(cells, SplitMix64(5))
    assert [k // 3 for k in keys] == [2, 0, 2, 1, 0, 2] and len(set(keys)) == 6
    for value in (0, 2):
        ranks = sorted(k % 3 for k, c in zip(keys, cells) if c.value == value)
        assert ranks == list(range(len(ranks)))
    run = v.run_seed_variant(3, DUP_VALUES, *DUP_COMPOSITIONS["B+S"], tie_break_seed=77)
    plain = v.run_seed_variant(3, DUP_VALUES, *DUP_COMPOSITIONS["B+S"])
    assert [c.value // 3 for c in run.result.start] == [c.value for c in plain.result.start]
    assert [c.label for c in run.result.start] == [c.label for c in plain.result.start]
    assert sorted(c.value for c in run.result.start) == list(range(12))


def test_block_pairs_on_hand_example() -> None:
    values = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    codes = [0, 0, 1, 1, 1, 0, 0, 1, 0]
    bp = v.block_pairs(codes, values)
    assert (bp.inside_pairs, bp.boundary_pairs) == (6, 2)
    assert bp.inside_match == 2  # пары (0,1): 0-0 и (3,4): 1-1; остальные внутри — разные
    assert bp.boundary_match == 2  # 2|3: 1-1; 5|6: 0-0
    # По 2+1 клетки в каждом блоке из 3: k(k−1)/B = 2/3 на блок.
    assert bp.inside_expected == pytest.approx(3 * 2 / 3)
    assert v.block_index([0, 0, 5, 5, 7]).tolist() == [0, 0, 1, 1, 2]


def test_block_position_profile_and_checks() -> None:
    values = [0, 0, 0, 1, 1, 1]
    profile_ = v.block_position_profile([0, 1, 1, 1, 0, 0], values, 2)
    assert profile_.tolist() == [[1, 1], [1, 1], [1, 1]]
    profile_ = v.block_position_profile([0, 0, 1, 0, 0, 1], values, 2)
    assert profile_.tolist() == [[2, 0], [2, 0], [0, 2]]
    with pytest.raises(ValueError):
        v.block_position_profile([0, 0], [1, 0], 2)
    with pytest.raises(ValueError):
        v.block_position_profile([0, 0, 0], [0, 0, 1], 2)


def test_block_entry_on_hand_example() -> None:
    # Значения по стартовым позициям: [1, 0, 1, 0]; блоки: 0 → позиции 0–1, 1 → позиции 2–3.
    values = [1, 0, 1, 0]
    swaps = np.array([[0, 1], [1, 2], [1, 2], [2, 3]], dtype=np.int64)
    # Кадры (клетки по позициям): 0: [0,1,2,3]; 1: [1,0,2,3]; 2: [1,2,0,3]; 3: [1,0,2,3]; 4: [1,0,3,2]
    entry = v.block_entry(values, swaps)
    # Клетка 0 (знач. 1): поз 0 → 1 → 2 (вошла на кадре 2) → 1 (вышла на 3) → 1.
    # Клетка 1 (знач. 0): поз 1 (в блоке) → 0 → 0 → 0 → 0: ни разу не выходила.
    # Клетка 2 (знач. 1): поз 2 (в блоке) → 2 → 1 (вышла на 2) → 2 (вошла на 3) → 3.
    # Клетка 3 (знач. 0): поз 3 → 3 → 3 → 3 → 2 (не в блоке на финише).
    assert entry.first.tolist() == [2, 0, 0, -1]
    assert entry.last.tolist() == [-1, 0, 3, -1]
    assert entry.exits.tolist() == [1, 0, 1, 0]
    # Отсортированный финиш: у каждой клетки последний вход определён.
    run = v.run_seed_variant(1, DUP_VALUES, *DUP_COMPOSITIONS["B+S"])
    e = v.block_entry([c.value for c in run.result.start], run.swap_positions)
    assert (e.last >= 0).all() and (e.first <= e.last).all()
    assert (e.last <= run.result.swaps).all()


def test_value_changes() -> None:
    values = [0, 1, 1, 0]
    swaps = np.array([[1, 2], [0, 1], [2, 3], [2, 3]], dtype=np.int64)
    last, final = v.value_changes(values, swaps)
    # 1: равные (1,1); 2: 0↔1 — изменение; 3: 1↔0 — изменение; 4: обратно — изменение.
    assert last == 4 and final.tolist() == [1, 0, 1, 0]
    assert v.value_changes(values, np.array([[1, 2]], dtype=np.int64))[0] == 0
    run = v.run_seed_variant(1, DUP_VALUES, *DUP_COMPOSITIONS["S|S"], selection_swap_equal=True, max_swaps=200)
    last, final = v.value_changes([c.value for c in run.result.start], run.swap_positions)
    assert final.tolist() == [c.value for c in run.result.final]
    assert run.result.swaps - last <= int(run.equal_swaps.sum())


# ---------------------------------------------------------------------------
# Встречные цели (задание 10)
# ---------------------------------------------------------------------------

DIR_PAIRS = {
    "S↑+B↓": ({0: 6, 1: 6}, {0: S, 1: B}),
    "B↑+I↓": ({0: 6, 1: 6}, {0: B, 1: I}),
    "I↑+S↓": ({0: 6, 1: 6}, {0: I, 1: S}),
    "B↑+B↓": ({0: 6, 1: 6}, {0: B, 1: B}),
    "I↑+I↓": ({0: 6, 1: 6}, {0: I, 1: I}),
    "S↑+S↓": ({0: 6, 1: 6}, {0: S, 1: S}),
}
UP_DOWN = {0: False, 1: True}


def dqueue(values, rules, pointers=None):
    return queue(list(values), list(rules), pointers)


def test_reverse_bubble_rules_by_hand() -> None:
    cells = dqueue([3, 5, 1], [B, B, B])
    r = v.attempt_directional(cells, 1, RIGHT, True)  # 5 < 1? нет — в порядке убывания
    assert r.action is Action.NONE and r.reason is Reason.IN_ORDER and r.target == 2
    r = v.attempt_directional(cells, 1, LEFT, True)  # 5 > 3 — обмен влево
    assert r.action is Action.SWAP and [c.value for c in cells] == [5, 3, 1] and r.partner == 0
    r = v.attempt_directional(cells, 0, LEFT, True)
    assert r.action is Action.NONE and r.reason is Reason.EDGE and r.target is None
    cells = dqueue([1, 5], [B, B])
    assert v.should_move(cells, 0, True) and not v.should_move(cells, 0, False)
    r = v.attempt_directional(cells, 0, RIGHT, True)  # 1 < 5 — обмен вправо
    assert r.action is Action.SWAP and [c.value for c in cells] == [5, 1]
    assert not v.should_move(cells, 0, True) and not v.should_move(cells, 1, True)


def test_reverse_insertion_checks_left_non_increasing_prefix() -> None:
    cells = dqueue([9, 7, 7, 3, 8], [B, B, B, B, I])
    assert v.should_move(cells, 4, True) and not v.should_move(cells, 4, False)
    r = v.attempt_directional(cells, 4, None, True)
    assert r.action is Action.SWAP and r.target == 3 and [c.value for c in cells] == [9, 7, 7, 8, 3]
    r = v.attempt_directional(cells, 3, None, True)  # смотрит по-прежнему влево: 8 > 7
    assert r.action is Action.SWAP and r.target == 2 and [c.value for c in cells] == [9, 7, 8, 7, 3]
    # Префикс 1, 5 возрастает — у ↓ это беспорядок, ход заблокирован.
    cells = dqueue([1, 5, 3, 4], [B, B, B, I])
    r = v.attempt_directional(cells, 3, None, True)
    assert r.action is Action.NONE and r.reason is Reason.PREFIX_UNSORTED
    assert not v.should_move(cells, 3, True)
    # Равный левый сосед — в порядке; на позиции 0 — край.
    cells = dqueue([5, 4, 4], [B, B, I])
    assert v.attempt_directional(cells, 2, None, True).reason is Reason.IN_ORDER
    cells = dqueue([2, 9], [I, B])
    assert v.attempt_directional(cells, 0, None, True).reason is Reason.EDGE
    # Базовая вставка ↑ на той же очереди смотрит на неубывающий префикс.
    cells = dqueue([1, 5, 3, 4], [B, B, B, I])
    assert v.attempt_directional(cells, 3, None, False).reason is Reason.PREFIX_UNSORTED
    cells = dqueue([1, 5, 2], [B, B, I])
    assert v.attempt_directional(cells, 2, None, False).action is Action.SWAP


def test_reverse_selection_keeps_unreversed_comparison() -> None:
    # Выбор ↓ со значением 2 на позиции 1, указатель N − 1 = 3.
    cells = dqueue([5, 2, 7, 1], [B, S, B, B], [None, 3, None, None])
    r = v.attempt_directional(cells, 1, None, True)  # 2 >= 1 — указатель на −1
    assert r.action is Action.POINTER and r.reason is Reason.TARGET_NOT_BIGGER
    assert (r.pointer_before, r.pointer_after) == (3, 2)
    r = v.attempt_directional(cells, 1, None, True)  # 2 >= 7? нет — обмен, маленькое уходит вправо
    assert r.action is Action.SWAP and r.target == 2 and [c.value for c in cells] == [5, 7, 2, 1]
    assert cells[2].pointer == 2 and not v.should_move(cells, 2, True)
    assert v.attempt_directional(cells, 2, None, True).reason is Reason.AT_POINTER
    # Равное значение под указателем: сравнение «>=» не развёрнуто — указатель сдвигается.
    cells = dqueue([3, 3], [S, B], [1, None])
    r = v.attempt_directional(cells, 0, None, True)
    assert r.action is Action.POINTER and cells[0].pointer == 0
    # Указатель за левым краем — ничего, и клетка не хочет ходить.
    cells = dqueue([4, 1], [B, S], [None, -1])
    assert v.attempt_directional(cells, 1, None, True).reason is Reason.POINTER_OUTSIDE
    assert not v.should_move(cells, 1, True)
    assert v.start_pointer(10, True) == 9 and v.start_pointer(10, False) == 0


def test_selection_reverse_side_swaps_are_counted() -> None:
    # Выбор ↑ на позиции 0 с указателем 2 (такое бывает только при встречных целях): обмен
    # с большим справа уносит его вправо — «с обратной стороны».
    cells = dqueue([1, 0, 5, 9], [S, B, B, B], [2, None, None, None])
    run = v.run_directional(cells, [False] * 4, rng_hitting(0, 4), max_swaps=1, record_history=True)
    assert run.history[0].action is Action.SWAP and run.history[0].target == 2
    assert run.selection_stats[v.UP].tolist() == [1, 1, 0] and run.selection_stats[v.DOWN].sum() == 0
    assert run.stop_reason == "swap_limit"
    # Выбор ↓ на позиции 3 с указателем 1: обмен влево — тоже «с обратной стороны».
    cells = dqueue([7, 9, 8, 2], [B, B, B, S], [None, None, None, 1])
    run = v.run_directional(cells, [False, False, False, True], rng_hitting(3, 4), max_swaps=1,
                            record_history=True)
    assert run.history[0].target == 1 and run.selection_stats[v.DOWN].tolist() == [1, 1, 0]


def _mirror_attempts(n: int, seed: int, rule: Rule) -> None:
    """Попытка ↓ в очереди Q и соответствующая попытка ↑ в зеркальной очереди дают
    зеркальные состояния: пузырёк и вставка — значения с обратным знаком на тех же местах,
    выбор — те же значения в зеркальных позициях (указатель N − 1 − p)."""
    rng = SplitMix64(seed)
    values = list(range(n))
    rng.shuffle(values)
    down = [Cell(i, values[i], rule, 0, n - 1 if rule is S else None) for i in range(n)]
    if rule is S:
        up = [Cell(c.cell_id, c.value, S, 0, 0) for c in reversed(down)]
    else:
        up = [Cell(c.cell_id, -c.value, rule, 0, None) for c in down]
    for _ in range(400):
        p = rng.rand_below(n)
        side = (RIGHT if rng.rand_bit() else LEFT) if rule is B else None
        a = v.attempt_directional(down, p, side, True)
        q = n - 1 - p if rule is S else p
        b = v.attempt_directional(up, q, side, False)
        assert a.action is b.action and a.reason is b.reason
        if rule is S:
            assert [c.value for c in down] == [c.value for c in reversed(up)]
            assert [n - 1 - c.pointer for c in down] == [c.pointer for c in reversed(up)]
        else:
            assert [c.value for c in down] == [-c.value for c in up]


@pytest.mark.parametrize("rule", [B, I, S])
def test_pure_descending_rules_mirror_ascending(rule: Rule) -> None:
    for seed in range(3):
        _mirror_attempts(9, seed, rule)


@pytest.mark.parametrize("rules", [{0: B, 1: B}, {0: I, 1: I}, {0: S, 1: S}, {0: B, 1: S}, {0: B, 1: I}])
@pytest.mark.parametrize("limit", [1, v.UNLIMITED_BURST])
def test_pure_descending_queue_sorts_down_and_freezes(rules, limit: int) -> None:
    n = 16
    for seed in range(5):
        for fast in (False, True):
            run = v.run_seed_directional(seed, list(range(n)), {0: 8, 1: 8}, rules,
                                         reverse={0: True, 1: True}, burst_limit=limit,
                                         max_swaps=10**4, fast=fast)
            final = [c.value for c in run.result.final]
            assert final == sorted(final, reverse=True) and run.stop_reason == "frozen"
            start = [c.value for c in run.result.start]
            if S not in rules.values():
                assert run.result.swaps == n * (n - 1) // 2 - inversions(start)
            assert v.no_cells_should_move(run.result.final, run.directions_final)


@pytest.mark.parametrize("name", list(COMPOSITIONS))
def test_all_ascending_is_base_engine_and_bursts_bitwise(name: str) -> None:
    counts, rules = COMPOSITIONS[name]
    n = sum(counts.values())
    up = {label: False for label in counts}
    for seed in range(6):
        values = values_for(n, seed)
        base = run_seed(seed, values, counts, rules, record_snapshots=True)
        for fast in (False, True):
            got = v.run_seed_directional(seed, values, counts, rules, reverse=up, stop_when_sorted=True,
                                         fast=fast, record_snapshots=True)
            assert got.result == base and got.stop_reason == "sorted"
            for limit in (1, 5, v.UNLIMITED_BURST):
                ref = v.run_seed_bursts(seed, values, counts, rules, limit, fast=False, record_history=True)
                mine = v.run_seed_directional(seed, values, counts, rules, reverse=up, burst_limit=limit,
                                              stop_when_sorted=True, fast=fast, record_snapshots=True,
                                              record_history=True)
                assert mine.result == ref.result and mine.history == ref.history
                assert np.array_equal(mine.stats, ref.stats) and np.array_equal(mine.swap_hist, ref.swap_hist)
            # Без остановки по сортировке: те же обмены, потом «выборы» доводят указатели до
            # своих позиций, и очередь замерзает.
            free = v.run_seed_directional(seed, values, counts, rules, reverse=up, fast=fast)
            assert free.stop_reason == "frozen" and free.result.swaps == base.swaps
            assert [c.cell_id for c in free.result.final] == [c.cell_id for c in base.final]


@pytest.mark.parametrize("name", list(DIR_PAIRS))
@pytest.mark.parametrize("limit", [1, v.UNLIMITED_BURST])
def test_opposing_goals_python_and_numba_match(name: str, limit: int) -> None:
    counts, rules = DIR_PAIRS[name]
    for seed in range(4):
        for how in ({"reverse": UP_DOWN}, {"direction_seed": 100 + seed}):
            for max_swaps in (0, 7, 300):
                kw = dict(burst_limit=limit, max_swaps=max_swaps, record_snapshots=True, record_history=True,
                          max_attempts=30_000, **how)
                py = v.run_seed_directional(seed, list(range(12)), counts, rules, fast=False, **kw)
                nb = v.run_seed_directional(seed, list(range(12)), counts, rules, history_capacity=10**5, **kw)
                assert py.result == nb.result and py.history == nb.history
                assert py.stop_reason == nb.stop_reason
                assert np.array_equal(py.swap_positions, nb.swap_positions)
                assert np.array_equal(py.stats, nb.stats) and np.array_equal(py.swap_hist, nb.swap_hist)
                assert np.array_equal(py.selection_stats, nb.selection_stats)
                assert py.directions_start == nb.directions_start
                assert py.directions_final == nb.directions_final
                assert py.result.swaps <= max_swaps
                if py.stop_reason == "swap_limit":
                    assert py.result.swaps == max_swaps
                frozen = v.no_cells_should_move(py.result.final, py.directions_final)
                assert frozen == (py.stop_reason == "frozen")
                sel = py.selection_stats
                assert sel[:, v.SEL_SWAPS].sum() <= py.result.swaps
                assert (sel[:, v.SEL_REVERSE_SIDE] <= sel[:, v.SEL_SWAPS]).all()


def test_directions_move_with_cells_and_random_split_is_exact() -> None:
    run = v.run_seed_directional(3, list(range(20)), {0: 10, 1: 10}, {0: B, 1: S}, direction_seed=7,
                                 max_swaps=500)
    dir_of = {c.cell_id: d for c, d in zip(run.result.start, run.directions_start)}
    assert [dir_of[c.cell_id] for c in run.result.final] == list(run.directions_final)
    assert sum(run.directions_start) == 10
    assert list(run.directions_start) == v.random_directions(20, SplitMix64(7))
    for c, d in zip(run.result.start, run.directions_start):
        if c.rule is S:
            assert c.pointer == (19 if d else 0)
    # Поток прогона не трогается: старт по значениям и меткам тот же, что по метке.
    by_label = v.run_seed_directional(3, list(range(20)), {0: 10, 1: 10}, {0: B, 1: S}, reverse=UP_DOWN,
                                      max_swaps=0)
    assert [(c.value, c.label) for c in by_label.result.start] == [(c.value, c.label) for c in run.result.start]


def test_frozen_queue_really_cannot_move() -> None:
    for name, (counts, rules) in DIR_PAIRS.items():
        for seed in range(6):
            run = v.run_seed_directional(seed, list(range(12)), counts, rules, reverse=UP_DOWN,
                                         max_swaps=2_000, fast=False)
            cells, dirs = run.result.final, run.directions_final
            moving = set(v.moving_cells(cells, dirs))
            for p in range(len(cells)):
                sides = (LEFT, RIGHT) if cells[p].rule is B else (None,)
                changed = False
                for side in sides:
                    probe = [Cell(c.cell_id, c.value, c.rule, c.label, c.pointer) for c in cells]
                    r = v.attempt_directional(probe, p, side, dirs[p])
                    changed |= r.action is not Action.NONE
                    if r.action is Action.NONE:
                        assert [(c.cell_id, c.pointer) for c in probe] == [(c.cell_id, c.pointer) for c in cells]
                assert changed == (p in moving), (name, seed, p)
            if run.stop_reason == "frozen":
                assert not moving


def test_finish_activity_by_hand() -> None:
    # ↑: пузырёк 3 (сосед 1 справа не в порядке), вставка 1 (префикс 0 3 — по неубыванию, 1 < 3),
    # выбор ↓ 5 с указателем 4 (под ним 6 > 5 — обмен), пузырёк 6 в порядке, выбор ↑ 7
    # с указателем 9 (за краем).
    cells = dqueue([0, 3, 1, 5, 6, 7], [B, B, I, S, B, S], [None, None, None, 4, None, 9])
    dirs = [False, False, False, True, False, False]
    act = v.finish_activity(cells, dirs)
    assert act.moving.tolist() == [False, True, True, True, False, False]
    assert act.can_swap.tolist() == [False, True, True, True, False, False]
    assert act.pointer_only.tolist() == [False] * 6
    assert act.pointer_outside.tolist() == [False, False, False, False, False, True]
    # Выбор ↓ с меньшим значением под указателем может лишь сдвинуть указатель.
    cells = dqueue([5, 1], [S, B], [1, None])
    act = v.finish_activity(cells, [True, True])
    assert act.moving.tolist() == [True, False] and act.pointer_only.tolist() == [True, False]


def test_order_measures_and_authors_factor() -> None:
    assert v.monotonicity([0, 1, 2, 3]) == 3 and v.monotonicity([3, 2, 1, 0]) == 0
    assert v.monotonicity([1, 1, 0, 2]) == 2
    assert v.kendall_tau([0, 1, 2, 3]) == 1.0 and v.kendall_tau([3, 2, 1, 0]) == -1.0
    assert v.kendall_tau([1, 0, 2, 3]) == pytest.approx(1 - 2 / 6)
    from src.aggregation import grid_frames
    for s in (1, 2, 101, 1234):
        assert v.authors_frames(s) == grid_frames(s, Grid.AUTHORS)
        f = v.authors_frames(s, 1.25)
        assert f[80:] == (s,) * 21 and f[:80] == tuple(int((s - 1) * min(i * 1.25 / 100, 1)) + 1 for i in range(80))
    with pytest.raises(ValueError):
        v.authors_frames(0)


def test_tail_range_matches_brute_force() -> None:
    for seed in range(5):
        run = v.run_seed_directional(seed, list(range(14)), {0: 7, 1: 7}, {0: S, 1: B}, reverse=UP_DOWN,
                                     max_swaps=300, record_snapshots=True)
        start_vals = [c.value for c in run.result.start]
        codes = [c.label for c in run.result.start]
        by_id = {c.cell_id: (c.value, c.label) for c in run.result.start}
        frames = [tuple(c.cell_id for c in run.result.start)] + list(run.result.snapshots)
        mono = [v.monotonicity([by_id[i][0] for i in f]) for f in frames]
        pairs = [sum(by_id[a][1] == by_id[b][1] for a, b in zip(f, f[1:])) for f in frames]
        for k_from in (0, 1, len(frames) // 2, len(frames) - 1):
            got = v.tail_range(start_vals, codes, run.swap_positions, k_from)
            assert got == (min(mono[k_from:]), max(mono[k_from:]), min(pairs[k_from:]), max(pairs[k_from:]))


def test_directional_input_checks_and_kernel() -> None:
    counts, rules = DIR_PAIRS["S↑+B↓"]
    with pytest.raises(ValueError):
        v.run_seed_directional(0, list(range(12)), counts, rules, reverse=UP_DOWN)  # нет max_swaps
    with pytest.raises(ValueError):
        v.run_seed_directional(0, list(range(12)), counts, rules, max_swaps=5)  # нет направлений
    with pytest.raises(ValueError):
        v.run_seed_directional(0, list(range(12)), counts, rules, reverse=UP_DOWN, direction_seed=1, max_swaps=5)
    with pytest.raises(ValueError):
        v.run_seed_directional(0, list(range(12)), counts, rules, reverse={0: True}, max_swaps=5)
    with pytest.raises(ValueError):
        v.run_directional(dqueue([1, 0], [B, B]), [True], SplitMix64(0), max_swaps=1)
    with pytest.raises(ValueError):
        v.random_directions(4, SplitMix64(0), down=5)
    assert sum(v.random_directions(9, SplitMix64(1))) == 4
    # Указатель вне очереди допустим (при встречных целях он уходит за край).
    v.check_directional(dqueue([1, 0], [S, B], [-1, None]), [True, False])
    v.run_seed_directional(0, list(range(12)), counts, rules, reverse=UP_DOWN, max_swaps=50)
    kernel = v._run_directional
    assert isinstance(kernel, numba.core.registry.CPUDispatcher) and kernel.signatures
    assert kernel.py_func.__code__.co_varnames[6] == "state"
    for signature in kernel.signatures:
        assert signature[6] == numba.types.uint64
