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
from src.aggregation import Ruler, random_level
from src.cells import Action, Cell, Reason, Rule
from src.engine import run_seed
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
