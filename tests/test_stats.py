"""Перекрашивание, пики серии, парный бутстреп и сводка перекрашенных серий (src/stats.py).

Быстрые пути (NumPy) сверяются с наивным эталоном на Python на тех же входах и seed.
Массовых серий здесь нет: самые большие проверки — десятки малых прогонов.
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter

import numpy as np
import pytest

from src.aggregation import (
    GRID_POINTS,
    RULERS,
    Grid,
    Ruler,
    neighbour_episodes,
    neighbour_episodes_naive,
    profile,
    random_level,
    summarize_neighbours,
    trajectory,
)
from src.cells import Cell, Rule
from src.engine import run_queue, run_seed
from src.engine_fast import run_seed_fast
from src.rng import SplitMix64
from src.stats import (
    DEFAULT_BOOTSTRAP_REPEATS,
    INDICATORS,
    NEIGHBOUR_INDICATORS,
    _corridor,
    neighbour_counts,
    neighbour_indicators,
    Series,
    bootstrap_indices,
    mean_curve,
    paired_bootstrap,
    peaks,
    recolor,
    recolor_labels,
    recolor_run,
    recolor_series,
    series,
)

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION


def series_of(curves, frame_max=None, ruler=Ruler.PAIRS, grid=Grid.MAIN) -> Series:
    curves = np.asarray(curves, dtype=np.float64)
    if frame_max is None:
        frame_max = curves.max(axis=1)
    return Series(ruler, grid, curves, np.asarray(frame_max, dtype=np.float64))


def five_point_curves(rows: list[list[float]], floor: float = 0.30) -> np.ndarray:
    """Кривые из 101 точки: значения в 0%, 25%, 50%, 75% и 100% пути, между ними — ``floor``."""
    curves = np.full((len(rows), GRID_POINTS), floor)
    for i, row in enumerate(rows):
        curves[i, [0, 25, 50, 75, 100]] = row
    return curves


def engine_series(counts, rules, seeds, n_values=None, fast=False):
    n = sum(counts.values())
    values = list(range(n)) if n_values is None else n_values
    runner = run_seed_fast if fast else run_seed
    return [trajectory(runner(seed, values, counts, rules)) for seed in seeds]


# ---------------------------------------------------------------------------
# Перекрашивание
# ---------------------------------------------------------------------------


def test_recolor_is_a_seeded_shuffle_of_the_same_labels() -> None:
    traj = trajectory(run_seed(4, list(range(9)), {0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}))
    a, b = recolor(traj, 11), recolor(traj, 11)
    assert a.labels == b.labels  # детерминировано по seed
    assert Counter(a.labels) == Counter(traj.labels)  # тот же набор меток
    assert a.frames is traj.frames and a.swap_positions is traj.swap_positions
    assert a.cell_ids == traj.cell_ids
    expected = list(traj.labels)
    SplitMix64(11).shuffle(expected)
    assert a.labels == tuple(expected)
    assert len({recolor(traj, s).labels for s in range(30)}) > 10
    for bad in (-1, 2**64, 1.5, True):
        with pytest.raises(ValueError):
            recolor(traj, bad)  # type: ignore[arg-type]


def test_recolor_run_recomputes_everything_from_found_episodes() -> None:
    traj = trajectory(run_seed(2, list(range(10)), {0: 5, 1: 5}, {0: B, 1: S}))
    episodes = neighbour_episodes(traj)
    rng_a, rng_b = SplitMix64(9), SplitMix64(9)
    for _ in range(5):
        got = recolor_run(traj, episodes, rng_a)
        labels = recolor_labels(traj.labels, rng_b)
        assert got.trajectory.labels == labels
        recolored = traj.with_labels(labels)
        assert got.profile == profile(recolored, fast=False)
        # Эпизоды не ищутся заново: от меток они не зависят.
        assert got.neighbours == summarize_neighbours(recolored, neighbour_episodes_naive(recolored))


# ---------------------------------------------------------------------------
# Три показателя пика
# ---------------------------------------------------------------------------


def test_peaks_scenario_b_from_the_note() -> None:
    # 5_1_пояснение, сценарий Б: случайные всплески в разные моменты.
    rows = [[62, 45, 48, 46, 49], [47, 61, 46, 48, 48], [48, 47, 63, 45, 47],
            [46, 48, 47, 62, 47], [47, 49, 46, 47, 61]]
    s = series_of(five_point_curves([[v / 100 for v in r] for r in rows]))
    p = peaks(s)
    assert p.peak == pytest.approx(0.504) and p.peak_percent == 100
    assert p.mean_grid_max == pytest.approx(0.618)
    assert p.mean_frame_max == pytest.approx(0.618)


def test_peaks_scenario_a_from_the_note() -> None:
    rows = [[48, 58, 71, 59, 49], [52, 61, 69, 58, 51], [49, 57, 73, 62, 48],
            [51, 60, 70, 61, 52], [50, 59, 72, 60, 50]]
    p = peaks(series_of(five_point_curves([[v / 100 for v in r] for r in rows])))
    assert p.peak == pytest.approx(0.71) and p.peak_percent == 50
    assert p.mean_grid_max == pytest.approx(0.71)


def test_peak_point_is_the_first_maximum() -> None:
    curves = np.zeros((2, GRID_POINTS))
    curves[:, [30, 70]] = 1.0
    assert peaks(series_of(curves)).peak_percent == 30


@pytest.mark.parametrize("grid", list(Grid))
@pytest.mark.parametrize("ruler", RULERS)
def test_peak_inequalities_on_engine_runs(grid: Grid, ruler: Ruler) -> None:
    for counts, rules in [({0: 5, 1: 5}, {0: B, 1: S}), ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S})]:
        trajs = engine_series(counts, rules, range(12))
        p = peaks(series([profile(t, grid) for t in trajs], ruler))
        assert p.peak <= p.mean_grid_max + 1e-12
        assert p.mean_grid_max <= p.mean_frame_max + 1e-12
        assert 0 <= p.peak_percent <= 100


def test_series_and_peaks_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        series([])
    trajs = engine_series({0: 4, 1: 4}, {0: B, 1: S}, range(2))
    with pytest.raises(ValueError):
        series([profile(trajs[0], Grid.MAIN), profile(trajs[1], Grid.AUTHORS)])
    with pytest.raises(ValueError):
        peaks(series_of(np.zeros((3, 100))))
    with pytest.raises(ValueError):
        peaks(series_of(np.zeros((3, GRID_POINTS)), frame_max=np.zeros(2)))
    with pytest.raises(ValueError):
        peaks(series_of(np.zeros((0, GRID_POINTS)), frame_max=np.zeros(0)))


# ---------------------------------------------------------------------------
# Парный бутстреп
# ---------------------------------------------------------------------------


def random_series(seed: int, runs: int = 12, shift: float = 0.0) -> Series:
    rng = SplitMix64(seed)
    curves = np.array([[rng.rand_below(1000) / 1000 for _ in range(GRID_POINTS)] for _ in range(runs)])
    frame_max = curves.max(axis=1) + np.array([rng.rand_below(100) / 1000 for _ in range(runs)])
    return series_of(curves + shift, frame_max + shift)


def test_bootstrap_indices_come_from_splitmix64_in_fixed_order() -> None:
    idx = bootstrap_indices(5, 4, 7)
    rng = SplitMix64(5)
    assert idx.tolist() == [[rng.rand_below(7) for _ in range(7)] for _ in range(4)]
    assert DEFAULT_BOOTSTRAP_REPEATS == 10_000
    for bad in [(-1, 3, 3), (1, 0, 3), (1, 3, 0), (1, 2.0, 3), (True, 3, 3)]:
        with pytest.raises(ValueError):
            bootstrap_indices(*bad)  # type: ignore[arg-type]


def test_weighted_bootstrap_matches_naive_resampling() -> None:
    # Быстрый путь (W @ curves) против наивного: берём строки по номерам и усредняем.
    exp, ctrl = random_series(1), random_series(2)
    repeats, seed = 200, 17
    got = paired_bootstrap(exp, ctrl, seed=seed, repeats=repeats)
    idx = bootstrap_indices(seed, repeats, exp.runs)
    naive = {"exp": [], "ctrl": [], "diff": [], "curve": []}
    for row in idx:
        me, mc = exp.curves[row].mean(axis=0), ctrl.curves[row].mean(axis=0)
        naive["exp"].append(me.max())
        naive["ctrl"].append(mc.max())
        naive["diff"].append(me.max() - mc.max())
        naive["curve"].append(me)
    q = [0.025, 0.975]
    assert [got.peaks.peak.low, got.peaks.peak.high] == pytest.approx(np.quantile(naive["exp"], q))
    assert [got.control_peaks.peak.low, got.control_peaks.peak.high] == pytest.approx(
        np.quantile(naive["ctrl"], q)
    )
    assert [got.diff.peak.low, got.diff.peak.high] == pytest.approx(np.quantile(naive["diff"], q))
    band = np.quantile(np.array(naive["curve"]), q, axis=0)
    assert got.curve.low == pytest.approx(band[0]) and got.curve.high == pytest.approx(band[1])
    # Оценки на исходных данных — сами показатели серии.
    assert got.peaks.peak.estimate == pytest.approx(peaks(exp).peak)
    assert got.diff.peak.estimate == pytest.approx(peaks(exp).peak - peaks(ctrl).peak)
    assert got.diff.mean_frame_max.estimate == pytest.approx(
        exp.frame_max.mean() - ctrl.frame_max.mean()
    )


def test_bootstrap_is_deterministic_by_seed() -> None:
    exp, ctrl = random_series(3), random_series(4)
    a = paired_bootstrap(exp, ctrl, seed=8, repeats=300)
    assert a == paired_bootstrap(exp, ctrl, seed=8, repeats=300)
    assert a != paired_bootstrap(exp, ctrl, seed=9, repeats=300)


def test_bootstrap_identical_series_gives_zero_difference() -> None:
    exp = random_series(5)
    same = series_of(exp.curves.copy(), exp.frame_max.copy())
    got = paired_bootstrap(exp, same, seed=1, repeats=500)
    for name in ("peak", "peak_percent", "mean_grid_max", "mean_frame_max"):
        interval = getattr(got.diff, name)
        assert (interval.estimate, interval.low, interval.high) == (0, 0, 0)
    assert set(got.diff_curve.low) == set(got.diff_curve.high) == {0.0}


def test_bootstrap_constant_shift() -> None:
    ctrl = random_series(6)
    exp = random_series(6, shift=0.125)
    got = paired_bootstrap(exp, ctrl, seed=2, repeats=500)
    for name in ("peak", "mean_grid_max", "mean_frame_max"):
        interval = getattr(got.diff, name)
        assert (interval.estimate, interval.low, interval.high) == pytest.approx((0.125,) * 3)
        assert getattr(got.peaks, name).low == pytest.approx(getattr(got.control_peaks, name).low + 0.125)
    assert (got.diff.peak_percent.low, got.diff.peak_percent.high) == (0, 0)
    assert got.diff_curve.low == pytest.approx((0.125,) * GRID_POINTS)


def test_bootstrap_without_control_and_with_one_run() -> None:
    exp = random_series(7, runs=1)
    got = paired_bootstrap(exp, seed=3, repeats=50)
    assert got.control_curve is got.diff is got.diff_curve is got.control_peaks is None
    p = got.peaks.peak
    assert p.low == p.high == p.estimate == pytest.approx(exp.curves[0].max())


def test_bootstrap_rejects_bad_input() -> None:
    exp = random_series(1)
    with pytest.raises(ValueError):
        paired_bootstrap(exp, random_series(2, runs=11), seed=1, repeats=10)
    other_ruler = series_of(exp.curves, exp.frame_max, ruler=Ruler.AUTHORS)
    with pytest.raises(ValueError):
        paired_bootstrap(exp, other_ruler, seed=1, repeats=10)
    other_grid = series_of(exp.curves, exp.frame_max, grid=Grid.AUTHORS)
    with pytest.raises(ValueError):
        paired_bootstrap(exp, other_grid, seed=1, repeats=10)
    for kwargs in [dict(seed=-1), dict(seed=1, repeats=0), dict(seed=1, level=1.0),
                   dict(seed=1, level=0), dict(seed=1, level=True)]:
        with pytest.raises(ValueError):
            paired_bootstrap(exp, **{"repeats": 10, **kwargs})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Полные перекрашенные серии
# ---------------------------------------------------------------------------


def same(a, b) -> bool:
    """Точное равенство вложенных итогов, где NaN равен NaN."""
    if dataclasses.is_dataclass(a):
        return type(a) is type(b) and all(
            same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
        )
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b


def mixed_series():
    """Две, три метки, необычные номера клеток и прогон без обменов в одной серии."""
    trajs = engine_series({0: 5, 1: 5}, {0: B, 1: S}, range(3))
    trajs += engine_series({0: 3, 1: 3, 2: 4}, {0: B, 1: I, 2: S}, range(3))
    still = [Cell(90 + i, i, B, i % 2) for i in range(10)]
    odd = [Cell(7 * i + 3, (5 * i) % 10, (B, I, S)[i % 3], i % 3) for i in range(10)]
    trajs += [trajectory(run_queue(still, seed=0)), trajectory(run_queue(odd, seed=2))]
    return trajs


@pytest.mark.parametrize("grid", list(Grid))
def test_recolor_series_fast_matches_naive_reference(grid: Grid) -> None:
    trajs = mixed_series()
    if grid is Grid.AUTHORS:
        trajs = [t for t in trajs if t.swaps > 0]
    naive = recolor_series(trajs, seed=21, repeats=7, grid=grid, fast=False)
    for chunk in (1, 3, 64):
        fast = recolor_series(trajs, seed=21, repeats=7, grid=grid, chunk=chunk)
        assert same(fast, naive), chunk
    assert set(naive.rulers) == set(RULERS)
    assert set(naive.neighbours) == set(NEIGHBOUR_INDICATORS)


def test_recolor_series_summary() -> None:
    trajs = engine_series({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}, range(8))
    got = recolor_series(trajs, seed=4, repeats=40)
    assert same(got, recolor_series(trajs, seed=4, repeats=40))
    episodes = [neighbour_episodes(t) for t in trajs]
    assert same(got, recolor_series(trajs, seed=4, repeats=40, episodes=episodes))
    # Перекрашенная серия k — ручной расход одного генератора по порядку.
    rng = SplitMix64(4)
    for k in range(3):
        recolored = [t.with_labels(recolor_labels(t.labels, rng)) for t in trajs]
        profs = [profile(t) for t in recolored]
        for r in RULERS:
            assert got.rulers[r].recolored[k] == peaks(series(profs, r))
        manual = [summarize_neighbours(t, e) for t, e in zip(recolored, episodes)]
        value = np.mean([s.same.mean_frames for s in manual])
        assert got.recolored_neighbours["same_mean_frames"][k] == pytest.approx(value)
    for r in RULERS:
        summary = got.rulers[r]
        assert summary.real == peaks(series([profile(t) for t in trajs], r))
        assert len(summary.recolored) == 40 and len(summary.curve.estimate) == GRID_POINTS
        assert summary.real_curve == tuple(mean_curve(series([profile(t) for t in trajs], r)))
        for name in INDICATORS:
            c = summary.indicators[name]
            values = np.array([getattr(p, name) for p in summary.recolored])
            k = int(np.sum(values >= c.real))
            assert c.real == getattr(summary.real, name)
            assert c.mean == pytest.approx(values.mean()) and c.low <= c.mean <= c.high
            assert c.share_not_below == k / 40 and c.p_value == (k + 1) / 41 and c.valid == 40
        for p in summary.recolored:
            assert p.peak <= p.mean_grid_max + 1e-12 <= p.mean_frame_max + 2e-12
    real = [summarize_neighbours(t, e) for t, e in zip(trajs, episodes)]
    expected = {
        "same_mean_frames": [s.same.mean_frames for s in real],
        "same_mean_share": [s.same.mean_share for s in real],
        "same_minus_other_frames": [s.same.mean_frames - s.other.mean_frames for s in real],
        "same_minus_other_share": [s.same.mean_share - s.other.mean_share for s in real],
        "same_episode_share": [s.same.episodes / (s.same.episodes + s.other.episodes) for s in real],
        "same_to_finish_share": [s.same.to_finish / s.same.episodes for s in real],
        "same_minus_other_to_finish_share": [
            s.same.to_finish / s.same.episodes - s.other.to_finish / s.other.episodes for s in real
        ],
    }
    for name, values in expected.items():
        assert got.real_neighbours[name] == pytest.approx(np.mean(values)), name
        c = got.neighbours[name]
        assert c.real == got.real_neighbours[name] and c.valid == 40


def test_neighbour_indicators_match_duration_groups() -> None:
    for traj in mixed_series():
        summary = summarize_neighbours(traj, neighbour_episodes(traj))
        got = neighbour_indicators(neighbour_counts(summary)[None], np.array([traj.swaps]))
        for name, value in [
            ("same_mean_frames", summary.same.mean_frames),
            ("same_mean_share", summary.same.mean_share),
            ("same_inner_mean_frames", summary.same.inner_mean_frames),
            ("same_minus_other_inner_frames",
             summary.same.inner_mean_frames - summary.other.inner_mean_frames),
        ]:
            assert same(float(got[name][0]), value), name


def test_corridor_p_value_and_nan_handling() -> None:
    # Ни одна перекрашенная серия не дотянула до реальной: доля 0, но p = 1 / (R + 1).
    c = _corridor(0.9, [0.1, 0.2, 0.3, 0.4], 0.95)
    assert (c.share_not_below, c.p_value, c.valid) == (0.0, 1 / 5, 4)
    c = _corridor(0.25, [0.1, 0.2, 0.3, 0.4], 0.95)
    assert (c.share_not_below, c.p_value) == (0.5, 3 / 5)
    # Пропуски (NaN) не считаются: среднее, коридор, доля и p — по определённым сериям.
    c = _corridor(0.25, [0.1, math.nan, 0.3, math.nan], 0.95)
    assert (c.valid, c.mean, c.share_not_below, c.p_value) == (2, pytest.approx(0.2), 0.5, 2 / 3)
    c = _corridor(math.nan, [0.1, 0.3], 0.95)
    assert math.isnan(c.share_not_below) and math.isnan(c.p_value) and c.valid == 2
    c = _corridor(0.5, [math.nan, math.nan], 0.95)
    assert c.valid == 0 and all(math.isnan(x) for x in (c.mean, c.low, c.high, c.p_value))


def test_recolor_series_nan_when_no_inner_episodes() -> None:
    # Прогоны без обменов: внутренних эпизодов нет ни в реальной, ни в перекрашенных сериях.
    still = [trajectory(run_queue([Cell(i, i, B, i % 2) for i in range(6)], seed=s)) for s in range(3)]
    for fast in (True, False):
        got = recolor_series(still, seed=3, repeats=6, fast=fast)
        c = got.neighbours["same_inner_mean_frames"]
        assert math.isnan(c.real) and c.valid == 0
        assert all(math.isnan(x) for x in (c.mean, c.low, c.high, c.share_not_below, c.p_value))
        assert got.neighbours["same_episode_share"].valid == 6


def test_recolor_series_with_one_label_changes_nothing() -> None:
    trajs = engine_series({0: 6}, {0: B}, range(4))
    got = recolor_series(trajs, seed=1, repeats=5)
    for r in RULERS:
        c = got.rulers[r].indicators["peak"]
        assert c.real == c.mean == c.low == c.high
        assert c.share_not_below == 1.0 and c.p_value == 1.0
    assert got.rulers[Ruler.PAIRS].indicators["peak"].real == 1.0
    assert got.neighbours["same_episode_share"].real == 1.0
    # Чужих эпизодов нет: разности «свои − чужие» не определены.
    assert got.neighbours["same_minus_other_frames"].valid == 0


def test_recolor_series_rejects_bad_input() -> None:
    trajs = engine_series({0: 4, 1: 4}, {0: B, 1: S}, range(2))
    with pytest.raises(ValueError):
        recolor_series([], seed=1, repeats=3)
    for kwargs in [dict(seed=-1, repeats=3), dict(seed=1, repeats=0),
                   dict(seed=1, repeats=3, level=2), dict(seed=1, repeats=3, chunk=0),
                   dict(seed=1, repeats=3, episodes=[[]])]:
        with pytest.raises(ValueError):
            recolor_series(trajs, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Весь конвейер на малом прогоне близнеца на Numba (N = 9)
# ---------------------------------------------------------------------------


def test_small_numba_run_through_the_whole_pipeline() -> None:
    counts, rules = {0: 5, 1: 4}, {0: B, 1: S}
    fast_result = run_seed_fast(5, list(range(9)), counts, rules)
    assert fast_result == run_seed(5, list(range(9)), counts, rules)
    traj = trajectory(fast_result)
    assert traj.n == 9 and traj.swaps == fast_result.swaps > 0

    for grid in Grid:
        prof = profile(traj, grid)
        assert prof == profile(traj, grid, fast=False)
        for r in RULERS:
            assert prof.grid_max[r] <= prof.frame_max[r]

    episodes = neighbour_episodes(traj)
    assert episodes == neighbour_episodes_naive(traj)
    assert sum(e.frames for e in episodes) == 8 * (traj.swaps + 1)
    summary = summarize_neighbours(traj, episodes)
    assert summary.same.total_frames + summary.other.total_frames == 8 * (traj.swaps + 1)

    recolored = recolor_run(traj, episodes, SplitMix64(1))
    assert Counter(recolored.trajectory.labels) == Counter(traj.labels)

    exp = engine_series(counts, rules, range(6), fast=True)
    ctrl = engine_series(counts, {0: B, 1: B}, range(6), fast=True)
    # Опыт и контроль на одних seed стартуют одинаково.
    assert all(np.array_equal(e.frames[0], c.frames[0]) and e.labels == c.labels for e, c in zip(exp, ctrl))
    s_exp = series([profile(t) for t in exp])
    s_ctrl = series([profile(t) for t in ctrl])
    boot = paired_bootstrap(s_exp, s_ctrl, seed=0, repeats=200)
    assert boot.diff.peak.estimate == pytest.approx(peaks(s_exp).peak - peaks(s_ctrl).peak)
    assert boot.diff.peak.low <= boot.diff.peak.high
    summary = recolor_series(exp, seed=0, repeats=10)
    assert same(summary, recolor_series(exp, seed=0, repeats=10, fast=False))
    # Средний старт серии около случайного уровня (на 6 прогонах — грубо).
    start = float(np.mean([profile(t).curves[Ruler.PAIRS][0] for t in exp]))
    assert abs(start - float(random_level(counts, Ruler.PAIRS))) < 0.3


def test_pipeline_on_a_queue_without_swaps() -> None:
    cells = [Cell(10 + i, i, B if i % 2 else S, i % 2) for i in range(6)]
    result = run_queue(cells, seed=0)
    assert result.swaps == 0
    traj = trajectory(result)
    s = series([profile(traj), profile(traj)])
    p = peaks(s)
    assert p.peak == p.mean_grid_max == p.mean_frame_max == 0.0  # 0 1 0 1 0 1
    assert p.peak_percent == 0
    boot = paired_bootstrap(s, s, seed=1, repeats=20)
    assert boot.diff.peak.low == boot.diff.peak.high == 0
    with pytest.raises(ValueError):
        profile(traj, Grid.AUTHORS)
