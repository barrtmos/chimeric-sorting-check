"""Контроль перекрашиванием и статистика по серии прогонов.

- Контроль № 2 (перекрашивание): запись перемещений сохраняется, исходный набор меток
  случайно перераздаётся детям в начале, и каждый ребёнок носит новый цвет весь прогон.
- Три показателя пика серии (``peaks``): максимум средней кривой и его точка на пути;
  среднее личных максимумов по 101 точке; среднее личных максимумов по всем кадрам.
  Всегда пик средней кривой <= среднее личных по сетке <= среднее личных по всем кадрам.
- Парный бутстреп по целым прогонам (``paired_bootstrap``) и сводка по полным
  перекрашенным сериям (``recolor_series``).

Вся случайность — только SplitMix64 (src/rng.py) с явным seed. Порядок расхода чисел:
- перекрашивание: ``rng.shuffle`` списка меток в стартовом порядке клеток;
- ``recolor_series``: один генератор ``SplitMix64(seed)``; повтор за повтором, внутри
  повтора прогоны по порядку, каждому прогону — одно перемешивание;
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
    Episode,
    Grid,
    NeighbourSummary,
    Profile,
    Ruler,
    Trajectory,
    profile,
    summarize_neighbours,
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

    ``share_not_below`` — доля перекрашенных серий, у которых показатель не ниже реального.
    """

    real: float
    mean: float
    low: float
    high: float
    share_not_below: float


@dataclass(frozen=True)
class RecolorSummary:
    seed: int
    repeats: int
    level: float
    ruler: Ruler
    grid: Grid
    real: Peaks
    recolored: tuple[Peaks, ...]
    indicators: dict[str, Corridor]
    real_curve: tuple[float, ...]
    curve: Band  # поточечно по средним кривым перекрашенных серий (оценка — их среднее)


def recolor_series(
    trajectories: Sequence[Trajectory],
    *,
    seed: int,
    repeats: int,
    ruler: Ruler = Ruler.PAIRS,
    grid: Grid = Grid.MAIN,
    level: float = DEFAULT_LEVEL,
    fast: bool = True,
) -> RecolorSummary:
    """R полных перекрашенных серий против реальной.

    ``fast=False`` — наивный эталон: линейки на каждом кадре пересчитываются целиком.
    """
    check_seed(seed)
    _check_repeats(repeats)
    level = _check_level(level)
    if not trajectories:
        raise ValueError("серия пуста")

    real_series = series([profile(t, grid, fast=fast) for t in trajectories], ruler)
    real = peaks(real_series)
    rng = SplitMix64(seed)
    recolored: list[Peaks] = []
    curves: list[np.ndarray] = []
    for _ in range(repeats):
        profs = [
            profile(t.with_labels(recolor_labels(t.labels, rng)), grid, fast=fast)
            for t in trajectories
        ]
        s = series(profs, ruler)
        recolored.append(peaks(s))
        curves.append(mean_curve(s))

    indicators = {}
    for name in INDICATORS:
        real_value = getattr(real, name)
        values = np.array([getattr(p, name) for p in recolored])
        corridor = _interval(values.mean(), values, level)
        indicators[name] = Corridor(
            real=real_value,
            mean=corridor.estimate,
            low=corridor.low,
            high=corridor.high,
            share_not_below=float(np.mean(values >= real_value)),
        )
    stacked = np.array(curves)
    return RecolorSummary(
        seed=seed,
        repeats=repeats,
        level=level,
        ruler=ruler,
        grid=grid,
        real=real,
        recolored=tuple(recolored),
        indicators=indicators,
        real_curve=tuple(map(float, mean_curve(real_series))),
        curve=_band(stacked.mean(axis=0), stacked, level),
    )
