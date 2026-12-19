"""Контроль перекрашиванием и статистика по серии прогонов.

- Контроль № 2 (перекрашивание): запись перемещений сохраняется, исходный набор меток
  случайно перераздаётся детям в начале, и каждый ребёнок носит новый цвет весь прогон.
- Три показателя пика серии (``peaks``): максимум средней кривой и его точка на пути;
  среднее личных максимумов по 101 точке; среднее личных максимумов по всем кадрам.
  Всегда пик средней кривой <= среднее личных по сетке <= среднее личных по всем кадрам.
- Парный бутстреп по целым прогонам (``paired_bootstrap``) и сводка по полным
  перекрашенным сериям (``recolor_series``): за один проход — три линейки и девять
  показателей продолжительности соседства, у каждого показателя буквальная доля
  k / R и перестановочное p = (k + 1) / (R + 1).

Вся случайность — только SplitMix64 с явным seed (src/rng.py, а в ядре перекрашивания —
побитный близнец src/rng_fast.py). Порядок расхода чисел:
- перекрашивание: ``rng.shuffle`` списка меток в стартовом порядке клеток;
- ``recolor_series``: один генератор ``SplitMix64(seed)``; повтор за повтором, внутри
  повтора прогоны по порядку, каждому прогону — одно перемешивание исходных меток.
  Быстрый путь (Numba) и наивный эталон расходуют числа одинаково и совпадают точно;
- бутстреп: один генератор ``SplitMix64(seed)``; повтор за повтором R чисел
  ``rand_below(R)`` — номера прогонов, взятых с возвращением; опыт и контроль получают
  одни и те же номера (пары по seed).

Интервалы — процентильные: квантили (1 − level) / 2 и (1 + level) / 2 распределения
повторов, ``numpy.quantile`` с линейной интерполяцией (по умолчанию). Средние кривые в
повторах считаются как W @ curves / R, где W[b, i] — сколько раз прогон i попал в повтор b;
оценка на исходных данных — тем же способом с W = 1.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from src.aggregation import (
    GRID_POINTS,
    RULERS,
    Episode,
    Grid,
    NeighbourSummary,
    Profile,
    Ruler,
    Trajectory,
    episode_array,
    frame_range,
    grid_frames,
    label_codes,
    neighbour_episodes,
    profile,
    summarize_neighbours,
)
from src.aggregation_fast import (
    NB_COLUMNS,
    NB_EPISODES,
    NB_INNER,
    NB_INNER_TOTAL,
    NB_TO_FINISH,
    NB_TOTAL,
    prepare,
    recolor_chunk,
)
from src.checks import check_seed
from src.rng import SplitMix64

DEFAULT_BOOTSTRAP_REPEATS = 10_000
DEFAULT_LEVEL = 0.95

INDICATORS = ("peak", "mean_grid_max", "mean_frame_max")


# ---------------------------------------------------------------------------
# Перекрашивание
# ---------------------------------------------------------------------------


def recolor_labels(labels: Sequence[Hashable], rng: SplitMix64) -> tuple[Hashable, ...]:
    """Тот же набор меток, перемешанный генератором ``rng`` (по Фишеру — Йетсу)."""
    shuffled = list(labels)
    rng.shuffle(shuffled)
    return tuple(shuffled)


def recolor(traj: Trajectory, seed: int) -> Trajectory:
    """Перекрашенная запись: перемещения те же, метки перераздаются с ``SplitMix64(seed)``."""
    check_seed(seed)
    return traj.with_labels(recolor_labels(traj.labels, SplitMix64(seed)))


@dataclass(frozen=True)
class Recolored:
    """Полный пересчёт одного перекрашенного прогона."""

    trajectory: Trajectory
    profile: Profile
    neighbours: NeighbourSummary


def recolor_run(
    traj: Trajectory,
    episodes: Sequence[Episode],
    rng: SplitMix64,
    grid: Grid = Grid.MAIN,
    *,
    fast: bool = True,
) -> Recolored:
    """Перекрасить прогон и пересчитать три линейки, кривую, личные максимумы и сводку
    соседства (по уже найденным эпизодам: от меток они не зависят)."""
    recolored = traj.with_labels(recolor_labels(traj.labels, rng))
    return Recolored(
        trajectory=recolored,
        profile=profile(recolored, grid, fast=fast),
        neighbours=summarize_neighbours(recolored, episodes),
    )


# ---------------------------------------------------------------------------
# Серия и три показателя пика
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Series:
    """Серия прогонов по одной линейке: кривые R × 101 и личные максимумы по всем кадрам."""

    ruler: Ruler
    grid: Grid
    curves: np.ndarray
    frame_max: np.ndarray

    @property
    def runs(self) -> int:
        return self.curves.shape[0]

    @property
    def grid_max(self) -> np.ndarray:
        return self.curves.max(axis=1)


def series(profiles: Sequence[Profile], ruler: Ruler = Ruler.PAIRS) -> Series:
    """Собрать серию из профилей прогонов (все в одном режиме сетки)."""
    if not profiles:
        raise ValueError("серия пуста")
    grids = {p.grid for p in profiles}
    if len(grids) != 1:
        raise ValueError("в серии смешаны режимы сетки")
    curves = np.array([p.curves[ruler] for p in profiles], dtype=np.float64)
    frame_max = np.array([p.frame_max[ruler] for p in profiles], dtype=np.float64)
    return Series(ruler, grids.pop(), curves, frame_max)


@dataclass(frozen=True)
class Peaks:
    """Три показателя пика серии.

    ``peak`` — максимум средней кривой, ``peak_percent`` — его точка на пути (первая, если
    максимум повторяется); ``mean_grid_max`` — среднее личных максимумов по 101 точке;
    ``mean_frame_max`` — среднее личных максимумов по всем кадрам.
    """

    peak: float
    peak_percent: int
    mean_grid_max: float
    mean_frame_max: float


def _check_series(s: Series) -> None:
    if s.curves.ndim != 2 or s.curves.shape[1] != GRID_POINTS or s.curves.shape[0] < 1:
        raise ValueError(f"кривые серии должны быть R × {GRID_POINTS}, R >= 1")
    if s.frame_max.shape != (s.curves.shape[0],):
        raise ValueError("число личных максимумов не совпадает с числом прогонов")


def _weighted(s: Series, weights: np.ndarray) -> tuple[np.ndarray, ...]:
    """Средняя кривая, её пик и точка, средние личные максимумы для строк весов."""
    r = s.runs
    mean_curves = weights @ s.curves / r
    return (
        mean_curves,
        mean_curves.max(axis=1),
        mean_curves.argmax(axis=1),
        weights @ s.grid_max / r,
        weights @ s.frame_max / r,
    )


def peaks(s: Series) -> Peaks:
    """Три показателя пика серии."""
    _check_series(s)
    _, peak, where, grid_max, frame_max = _weighted(s, np.ones((1, s.runs)))
    return Peaks(float(peak[0]), int(where[0]), float(grid_max[0]), float(frame_max[0]))


def mean_curve(s: Series) -> np.ndarray:
    """Средняя кривая серии (101 значение)."""
    _check_series(s)
    return _weighted(s, np.ones((1, s.runs)))[0][0]


# ---------------------------------------------------------------------------
# Парный бутстреп по целым прогонам
# ---------------------------------------------------------------------------


def _check_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
        raise ValueError(f"уровень доверия должен быть числом в (0, 1), получено {level!r}")
    return float(level)


def _check_repeats(repeats: object) -> int:
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"число повторов должно быть целым >= 1, получено {repeats!r}")
    return repeats


def bootstrap_indices(seed: int, repeats: int, runs: int) -> np.ndarray:
    """Номера прогонов для каждого повтора: ``repeats`` × ``runs``, с возвращением."""
    check_seed(seed)
    _check_repeats(repeats)
    _check_repeats(runs)
    rng = SplitMix64(seed)
    out = np.empty((repeats, runs), dtype=np.int64)
    for b in range(repeats):
        for k in range(runs):
            out[b, k] = rng.rand_below(runs)
    return out


def _weights(indices: np.ndarray, runs: int) -> np.ndarray:
    repeats = indices.shape[0]
    flat = (np.arange(repeats)[:, None] * runs + indices).ravel()
    return np.bincount(flat, minlength=repeats * runs).reshape(repeats, runs).astype(np.float64)


@dataclass(frozen=True)
class Interval:
    """Оценка на исходных данных и процентильный интервал по повторам."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class Band:
    """Поточечный интервал для кривой из 101 точки."""

    estimate: tuple[float, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]


@dataclass(frozen=True)
class PeakIntervals:
    peak: Interval
    peak_percent: Interval
    mean_grid_max: Interval
    mean_frame_max: Interval


@dataclass(frozen=True)
class BootstrapResult:
    """Итог парного бутстрепа. Поля ``control_*`` и ``diff*`` пусты без контроля;
    разность — всегда «опыт − контроль»."""

    seed: int
    repeats: int
    level: float
    runs: int
    curve: Band
    peaks: PeakIntervals
    control_curve: Band | None
    control_peaks: PeakIntervals | None
    diff_curve: Band | None
    diff: PeakIntervals | None


def _interval(estimate: float, values: np.ndarray, level: float) -> Interval:
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return Interval(float(estimate), float(low), float(high))


def _band(estimate: np.ndarray, values: np.ndarray, level: float) -> Band:
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return Band(tuple(map(float, estimate)), tuple(map(float, low)), tuple(map(float, high)))


def _peak_intervals(
    est: tuple[np.ndarray, ...], boot: tuple[np.ndarray, ...], level: float
) -> PeakIntervals:
    return PeakIntervals(
        peak=_interval(est[1][0], boot[1], level),
        peak_percent=_interval(est[2][0], boot[2], level),
        mean_grid_max=_interval(est[3][0], boot[3], level),
        mean_frame_max=_interval(est[4][0], boot[4], level),
    )


def paired_bootstrap(
    experiment: Series,
    control: Series | None = None,
    *,
    seed: int,
    repeats: int = DEFAULT_BOOTSTRAP_REPEATS,
    level: float = DEFAULT_LEVEL,
) -> BootstrapResult:
    """Парный бутстреп по целым прогонам.

    Прогон i опыта и прогон i контроля — пара (один seed раскладки); в каждом повторе обе
    серии берут одни и те же номера прогонов, и пики средних кривых ищутся заново.
    """
    _check_series(experiment)
    level = _check_level(level)
    runs = experiment.runs
    if control is not None:
        _check_series(control)
        if control.runs != runs:
            raise ValueError(f"в опыте {runs} прогонов, а в контроле {control.runs}: пар нет")
        if control.ruler is not experiment.ruler or control.grid is not experiment.grid:
            raise ValueError("опыт и контроль посчитаны разными линейками или сетками")

    w = _weights(bootstrap_indices(seed, repeats, runs), runs)
    ones = np.ones((1, runs))
    est_e, boot_e = _weighted(experiment, ones), _weighted(experiment, w)
    curve = _band(est_e[0][0], boot_e[0], level)
    own = _peak_intervals(est_e, boot_e, level)
    if control is None:
        return BootstrapResult(seed, repeats, level, runs, curve, own, None, None, None, None)

    est_c, boot_c = _weighted(control, ones), _weighted(control, w)
    est_d = tuple(a - b for a, b in zip(est_e, est_c))
    boot_d = tuple(a - b for a, b in zip(boot_e, boot_c))
    return BootstrapResult(
        seed, repeats, level, runs, curve, own,
        control_curve=_band(est_c[0][0], boot_c[0], level),
        control_peaks=_peak_intervals(est_c, boot_c, level),
        diff_curve=_band(est_d[0][0], boot_d[0], level),
        diff=_peak_intervals(est_d, boot_d, level),
    )


# ---------------------------------------------------------------------------
# Сводка по полным перекрашенным сериям
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Corridor:
    """Реальное значение показателя против R перекрашенных серий.

    ``valid`` — сколько перекрашенных серий дали показатель (NaN — не дали, например, когда
    ни в одном прогоне серии нет внутренних эпизодов «своих»); среднее и коридор — по ним.
    ``share_not_below`` = k / valid — буквальная доля серий с показателем не ниже реального;
    ``p_value`` = (k + 1) / (valid + 1) — перестановочное p, не бывает нулём.
    Если реальное значение NaN или ни одна серия показатель не дала, доля и p — NaN.
    """

    real: float
    mean: float
    low: float
    high: float
    share_not_below: float
    p_value: float
    valid: int


def _corridor(real: float, values: Sequence[float], level: float) -> Corridor:
    arr = np.asarray(values, dtype=np.float64)
    ok = arr[~np.isnan(arr)]
    valid = int(ok.size)
    nan = float("nan")
    if valid:
        low, high = np.quantile(ok, [(1 - level) / 2, (1 + level) / 2])
        mean, low, high = float(ok.mean()), float(low), float(high)
    else:
        mean = low = high = nan
    if valid and not np.isnan(real):
        k = int(np.count_nonzero(ok >= real))
        share, p_value = k / valid, (k + 1) / (valid + 1)
    else:
        share = p_value = nan
    return Corridor(float(real), mean, low, high, share, p_value, valid)


# Показатели продолжительности соседства. Для каждого прогона они считаются по счётчикам
# эпизодов «своих» (s) и «чужих» (o); показатель серии — среднее по прогонам, где он
# определён (NaN-прогоны пропускаются; если не определён нигде — NaN).
NEIGHBOUR_INDICATORS = (
    "same_mean_frames",  # средняя длительность эпизода своих, кадры
    "same_mean_share",  # она же в доле прогона
    "same_minus_other_frames",  # свои − чужие, кадры
    "same_minus_other_share",  # свои − чужие, доля прогона
    "same_inner_mean_frames",  # средняя длительность внутренних эпизодов своих
    "same_minus_other_inner_frames",  # то же, свои − чужие
    "same_episode_share",  # доля эпизодов своих среди всех эпизодов
    "same_to_finish_share",  # доля эпизодов своих, доживших до финиша
    "same_minus_other_to_finish_share",  # то же, свои − чужие
)


def neighbour_counts(summary: NeighbourSummary) -> np.ndarray:
    """Счётчики сводки соседства массивом 2 × 5 (свои, чужие) в столбцах NB_* ядра."""
    rows = []
    for g in (summary.same, summary.other):
        row = [0] * NB_COLUMNS
        row[NB_EPISODES] = g.episodes
        row[NB_TOTAL] = g.total_frames
        row[NB_TO_FINISH] = g.to_finish
        row[NB_INNER] = g.inner
        row[NB_INNER_TOTAL] = g.inner_total_frames
        rows.append(row)
    return np.array(rows, dtype=np.int64)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(np.shape(a), np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def neighbour_indicators(counts: np.ndarray, swaps: np.ndarray) -> dict[str, np.ndarray]:
    """Показатели соседства каждого прогона; ``counts`` — прогоны × 2 × 5, NaN где нет данных."""
    s, o = counts[:, 0, :], counts[:, 1, :]
    frames = swaps.astype(np.float64) + 1
    s_frames = _ratio(s[:, NB_TOTAL], s[:, NB_EPISODES])
    o_frames = _ratio(o[:, NB_TOTAL], o[:, NB_EPISODES])
    s_inner = _ratio(s[:, NB_INNER_TOTAL], s[:, NB_INNER])
    o_inner = _ratio(o[:, NB_INNER_TOTAL], o[:, NB_INNER])
    s_finish = _ratio(s[:, NB_TO_FINISH], s[:, NB_EPISODES])
    o_finish = _ratio(o[:, NB_TO_FINISH], o[:, NB_EPISODES])
    return {
        "same_mean_frames": s_frames,
        "same_mean_share": s_frames / frames,
        "same_minus_other_frames": s_frames - o_frames,
        "same_minus_other_share": s_frames / frames - o_frames / frames,
        "same_inner_mean_frames": s_inner,
        "same_minus_other_inner_frames": s_inner - o_inner,
        "same_episode_share": _ratio(s[:, NB_EPISODES], s[:, NB_EPISODES] + o[:, NB_EPISODES]),
        "same_to_finish_share": s_finish,
        "same_minus_other_to_finish_share": s_finish - o_finish,
    }


def _series_value(values: np.ndarray) -> float:
    ok = values[~np.isnan(values)]
    return float(ok.mean()) if ok.size else float("nan")


def series_neighbours(counts: np.ndarray, swaps: np.ndarray) -> dict[str, float]:
    """Показатели соседства серии: средние по прогонам, где показатель определён."""
    per_run = neighbour_indicators(counts, swaps)
    return {name: _series_value(per_run[name]) for name in NEIGHBOUR_INDICATORS}


@dataclass(frozen=True)
class RulerSummary:
    """Реальная серия против перекрашенных по одной линейке."""

    real: Peaks
    recolored: tuple[Peaks, ...]
    indicators: dict[str, Corridor]
    real_curve: tuple[float, ...]
    curve: Band  # поточечно по средним кривым перекрашенных серий (оценка — их среднее)


@dataclass(frozen=True)
class RecolorSummary:
    """Итог R перекрашенных серий: все три линейки и продолжительность соседства."""

    seed: int
    repeats: int
    level: float
    grid: Grid
    rulers: dict[Ruler, RulerSummary]
    real_neighbours: dict[str, float]
    recolored_neighbours: dict[str, tuple[float, ...]]
    neighbours: dict[str, Corridor]


def _rulers_from_counts(
    grid_pairs: np.ndarray, grid_same: np.ndarray, max_pairs: np.ndarray,
    max_same: np.ndarray, n: np.ndarray, grid: Grid,
) -> dict[Ruler, Series]:
    """Серии трёх линеек из целых счётчиков (прогоны × 101 и прогоны)."""
    n_col = n[:, None]
    return {
        Ruler.PAIRS: Series(Ruler.PAIRS, grid, grid_pairs / (n_col - 1), max_pairs / (n - 1)),
        Ruler.AUTHORS: Series(Ruler.AUTHORS, grid, grid_pairs / n_col, max_pairs / n),
        Ruler.ALL_SAME: Series(Ruler.ALL_SAME, grid, grid_same / n_col, max_same / n),
    }


def _naive_repeat(
    trajectories: Sequence[Trajectory], episodes: Sequence[Sequence[Episode]],
    rng: SplitMix64, grid: Grid,
) -> tuple[dict[Ruler, Series], np.ndarray]:
    """Наивный эталон одной перекрашенной серии: каждый кадр пересчитывается целиком."""
    profs, counts = [], []
    for traj, eps in zip(trajectories, episodes):
        recolored = traj.with_labels(recolor_labels(traj.labels, rng))
        profs.append(profile(recolored, grid, fast=False))
        counts.append(neighbour_counts(summarize_neighbours(recolored, eps)))
    return {r: series(profs, r) for r in RULERS}, np.array(counts)


def recolor_series(
    trajectories: Sequence[Trajectory],
    *,
    seed: int,
    repeats: int,
    grid: Grid = Grid.MAIN,
    level: float = DEFAULT_LEVEL,
    fast: bool = True,
    episodes: Sequence[Sequence[Episode]] | None = None,
    chunk: int = 64,
) -> RecolorSummary:
    """R полных перекрашенных серий против реальной — сразу по трём линейкам и соседству.

    Эпизоды соседства ищутся один раз на прогон (или передаются готовыми в ``episodes``)
    и при перекрашивании не ищутся заново. ``fast=True`` — цикл перекрашиваний в Numba
    (src/aggregation_fast.py), ``fast=False`` — наивный эталон на Python с тем же расходом
    случайных чисел. ``chunk`` — сколько серий ядро считает за один вызов (память).
    """
    check_seed(seed)
    _check_repeats(repeats)
    _check_repeats(chunk)
    level = _check_level(level)
    if not trajectories:
        raise ValueError("серия пуста")
    if episodes is None:
        episodes = [neighbour_episodes(t) for t in trajectories]
    if len(episodes) != len(trajectories):
        raise ValueError("эпизоды даны не для каждого прогона")

    swaps = np.array([t.swaps for t in trajectories], dtype=np.int64)
    real_profiles = [profile(t, grid, fast=fast) for t in trajectories]
    real_series = {r: series(real_profiles, r) for r in RULERS}
    real_counts = np.array(
        [neighbour_counts(summarize_neighbours(t, e)) for t, e in zip(trajectories, episodes)]
    )

    recolored: dict[Ruler, list[Peaks]] = {r: [] for r in RULERS}
    curves: dict[Ruler, list[np.ndarray]] = {r: [] for r in RULERS}
    neighbours: dict[str, list[float]] = {name: [] for name in NEIGHBOUR_INDICATORS}

    def collect(by_ruler: dict[Ruler, Series], counts: np.ndarray) -> None:
        for r in RULERS:
            recolored[r].append(peaks(by_ruler[r]))
            curves[r].append(mean_curve(by_ruler[r]))
        for name, value in series_neighbours(counts, swaps).items():
            neighbours[name].append(value)

    if fast:
        prepared = prepare(
            codes=[label_codes(t.labels) for t in trajectories],
            swaps=[t.swap_array() for t in trajectories],
            grids=[grid_frames(t.swaps, grid) for t in trajectories],
            lo=[frame_range(t.swaps, grid).start for t in trajectories],
            episodes=[episode_array(t, e) for t, e in zip(trajectories, episodes)],
        )
        state = SplitMix64(seed).state
        done = 0
        while done < repeats:
            size = min(chunk, repeats - done)
            state, part = recolor_chunk(prepared, state, size)
            for b in range(size):
                by_ruler = _rulers_from_counts(
                    part.grid_pairs[b], part.grid_same[b], part.max_pairs[b],
                    part.max_same[b], prepared.n, grid,
                )
                collect(by_ruler, part.neighbours[b])
            done += size
    else:
        rng = SplitMix64(seed)
        for _ in range(repeats):
            collect(*_naive_repeat(trajectories, episodes, rng, grid))

    rulers = {}
    for r in RULERS:
        real = peaks(real_series[r])
        indicators = {
            name: _corridor(getattr(real, name), [getattr(p, name) for p in recolored[r]], level)
            for name in INDICATORS
        }
        stacked = np.array(curves[r])
        rulers[r] = RulerSummary(
            real=real,
            recolored=tuple(recolored[r]),
            indicators=indicators,
            real_curve=tuple(map(float, mean_curve(real_series[r]))),
            curve=_band(stacked.mean(axis=0), stacked, level),
        )
    real_neighbours = series_neighbours(real_counts, swaps)
    return RecolorSummary(
        seed=seed,
        repeats=repeats,
        level=level,
        grid=grid,
        rulers=rulers,
        real_neighbours=real_neighbours,
        recolored_neighbours={k: tuple(v) for k, v in neighbours.items()},
        neighbours={
            name: _corridor(real_neighbours[name], neighbours[name], level)
            for name in NEIGHBOUR_INDICATORS
        },
    )
