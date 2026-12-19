"""Ядра Numba для прохода по кадрам и перекрашивания (src/aggregation_fast.py).

Каждое ядро сверяется с наивным эталоном на Python на тех же входах и seed; отдельно
проверяется, что ядра действительно скомпилированы и состояние ГСЧ в них — uint64.
"""

from __future__ import annotations

import numba
import numpy as np
import pytest

from src import aggregation_fast as af
from src.aggregation import (
    Grid,
    all_same_count,
    episode_array,
    frame_counts,
    frame_range,
    grid_frames,
    label_codes,
    matching_pairs,
    neighbour_episodes,
    summarize_neighbours,
    trajectory,
    trajectory_from,
)
from src.cells import Rule
from src.engine import run_seed
from src.rng import GOLDEN_GAMMA, SplitMix64
from src.stats import neighbour_counts, recolor_labels

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION

TOP_SEEDS = [0, 1, 7, 2**63 - 1, 2**63, 2**64 - 1, 2**64 - GOLDEN_GAMMA, 0x0123456789ABCDEF]


def random_swaps_trajectory(seed: int, n: int, swaps: int, labels: str) -> object:
    """Запись из случайных обменов любых двух позиций (рядом, через одного, далеко)."""
    rng = SplitMix64(seed)
    order = list(range(n))
    snapshots = []
    for _ in range(swaps):
        a = rng.rand_below(n)
        b = (a + 1 + rng.rand_below(n - 1)) % n
        order[a], order[b] = order[b], order[a]
        snapshots.append(tuple(order))
    cell_labels = [labels[rng.rand_below(len(labels))] for _ in range(n)]
    return trajectory_from(list(range(n)), cell_labels, snapshots)


def engine_trajectories():
    for counts, rules in [
        ({0: 5, 1: 5}, {0: B, 1: S}),
        ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}),
        ({0: 4, 1: 2, 2: 3, 3: 3}, {0: S, 1: B, 2: I, 3: S}),
    ]:
        n = sum(counts.values())
        for seed in range(6):
            yield trajectory(run_seed(seed, list(range(n)), counts, rules))


# ---------------------------------------------------------------------------
# Компиляция и беззнаковое состояние
# ---------------------------------------------------------------------------


def test_kernels_are_compiled_with_unsigned_state() -> None:
    assert not numba.config.DISABLE_JIT
    kernels = (af._shuffle, af._cell_ok, af._frame_counts, af._neighbour_counts, af._recolor_runs)
    for kernel in kernels:
        assert isinstance(kernel, numba.core.registry.CPUDispatcher)
    # Вызываем каждое ядро напрямую: вложенные ядра, загруженные из кэша, своих сигнатур
    # иначе не получают.
    traj = next(iter(engine_trajectories()))
    codes = label_codes(traj.labels)
    af.shuffle_fast(1, codes.copy())
    af.frame_counts_fast(codes, traj.swap_array())
    eps = episode_array(traj, neighbour_episodes(traj))
    out = np.zeros((2, af.NB_COLUMNS), dtype=np.int64)
    af._neighbour_counts(codes, eps[:, 0].copy(), eps[:, 1].copy(), eps[:, 2].copy(),
                         eps[:, 3].copy(), traj.swaps, out)
    eq = np.ones(3, dtype=np.bool_)
    af._cell_ok(eq, 1, 4)
    prepared = af.prepare([codes], [traj.swap_array()], [grid_frames(traj.swaps, Grid.MAIN)],
                          [0], [eps])
    af.recolor_chunk(prepared, 5, 2)
    for kernel in kernels:
        assert kernel.signatures, kernel
    # Состояние ГСЧ — первый аргумент и только uint64.
    for kernel in (af._shuffle, af._recolor_runs):
        assert kernel.py_func.__code__.co_varnames[0] == "state"
        for signature in kernel.signatures:
            assert signature[0] == numba.types.uint64, (kernel, signature)


# ---------------------------------------------------------------------------
# Перемешивание — побитно как SplitMix64.shuffle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", TOP_SEEDS)
def test_shuffle_matches_splitmix64_shuffle(seed: int) -> None:
    py = SplitMix64(seed)
    state = seed  # обычный int: обёртка сама передаёт np.uint64
    for n in list(range(1, 25)) + [99, 100]:
        items = list(range(n))
        codes = np.arange(n, dtype=np.int64)
        py.shuffle(items)
        state = af.shuffle_fast(state, codes)
        assert codes.tolist() == items and state == py.state, (seed, n)


def test_shuffle_of_labels_matches_recolor_labels() -> None:
    labels = ("К", "С", "С", "Ж", "К", "К", "С", "Ж", "Ж")
    rng = SplitMix64(42)
    state = SplitMix64(42).state
    for _ in range(20):
        expected = recolor_labels(labels, rng)
        codes = label_codes(labels)
        state = af.shuffle_fast(state, codes)
        inverse = dict(zip(label_codes(labels).tolist(), labels))
        assert tuple(inverse[c] for c in codes.tolist()) == expected
    assert state == rng.state


# ---------------------------------------------------------------------------
# Инкрементальный проход по кадрам
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
def test_incremental_counts_match_naive_on_random_swaps(seed: int) -> None:
    n = 2 + seed % 12
    traj = random_swaps_trajectory(seed, n, 3 * seed, ("КС", "КСЖ", "КСЖЗ", "К")[seed % 4])
    pairs, same = af.frame_counts_fast(label_codes(traj.labels), traj.swap_array())
    for k in range(traj.swaps + 1):
        labels = traj.frame_labels(k)
        assert pairs[k] == matching_pairs(labels) and same[k] == all_same_count(labels), k


def test_incremental_counts_match_naive_on_engine_runs() -> None:
    for traj in engine_trajectories():
        fast, naive = frame_counts(traj, fast=True), frame_counts(traj, fast=False)
        assert np.array_equal(fast[0], naive[0]) and np.array_equal(fast[1], naive[1])


# ---------------------------------------------------------------------------
# Ядро перекрашивания против наивного эталона
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid", list(Grid))
def test_recolor_chunk_matches_naive_python(grid: Grid) -> None:
    trajs = list(engine_trajectories())
    episodes = [neighbour_episodes(t) for t in trajs]
    prepared = af.prepare(
        codes=[label_codes(t.labels) for t in trajs],
        swaps=[t.swap_array() for t in trajs],
        grids=[grid_frames(t.swaps, grid) for t in trajs],
        lo=[frame_range(t.swaps, grid).start for t in trajs],
        episodes=[episode_array(t, e) for t, e in zip(trajs, episodes)],
    )
    repeats = 4
    state, chunk = af.recolor_chunk(prepared, 2**63 - 1, repeats)
    rng = SplitMix64(2**63 - 1)
    for r in range(repeats):
        for i, (traj, eps) in enumerate(zip(trajs, episodes)):
            recolored = traj.with_labels(recolor_labels(traj.labels, rng))
            pairs, same = frame_counts(recolored, fast=False)
            frames = grid_frames(traj.swaps, grid)
            span = frame_range(traj.swaps, grid)
            assert chunk.grid_pairs[r, i].tolist() == [int(pairs[k]) for k in frames]
            assert chunk.grid_same[r, i].tolist() == [int(same[k]) for k in frames]
            assert chunk.max_pairs[r, i] == max(pairs[k] for k in span)
            assert chunk.max_same[r, i] == max(same[k] for k in span)
            summary = summarize_neighbours(recolored, eps)
            assert np.array_equal(chunk.neighbours[r, i], neighbour_counts(summary))
    assert state == rng.state


def test_recolor_chunks_continue_one_stream() -> None:
    trajs = list(engine_trajectories())[:4]
    prepared = af.prepare(
        [label_codes(t.labels) for t in trajs], [t.swap_array() for t in trajs],
        [grid_frames(t.swaps, Grid.MAIN) for t in trajs], [0] * len(trajs),
        [episode_array(t, neighbour_episodes(t)) for t in trajs],
    )
    s5, whole = af.recolor_chunk(prepared, 9, 5)
    s2, first = af.recolor_chunk(prepared, 9, 2)
    s3, second = af.recolor_chunk(prepared, s2, 3)
    assert s5 == s3
    for name in ("grid_pairs", "grid_same", "max_pairs", "max_same", "neighbours"):
        joined = np.concatenate([getattr(first, name), getattr(second, name)])
        assert np.array_equal(getattr(whole, name), joined)
