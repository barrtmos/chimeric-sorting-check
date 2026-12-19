"""Линейки кучек, однородные серии, профиль прогона и продолжительность соседства.

Всё здесь работает для любого числа меток (2, 3 и более). Метки — любые хешируемые
значения (в движке это целые числа; в тестах удобно писать строку вида "ККСС").

1. Три линейки агрегации одного снимка меток длины N >= 2:
   - ``pair_share`` — главная (рисунок 8C): доля совпадающих соседних пар из N − 1;
   - ``authors_share`` — как в коде авторов: совпадающие соседние пары, делённые на N
     (у авторов каждая клетка смотрит только направо, последняя всегда даёт 0);
   - ``all_same_share`` — буквально «Методы»: доля клеток, у которых все имеющиеся
     соседи своего цвета (у крайних один сосед, у внутренних два).
   ``random_level`` — точный случайный уровень каждой линейки для любого состава.

2. Однородные серии (непрерывные участки одного цвета): распределение длин, общее и по
   меткам, число серий R, самая длинная, одиночки, доля клеток в сериях длины >= k.
   Тождество: совпадающих соседних пар ровно N − R.

3. Профиль прогона по ``RunResult``:
   - ``trajectory`` — кадры 0..swaps (кадр 0 — старт, кадр k — после k-го обмена);
     номера клеток не обязаны быть 0..N−1;
   - сетка 101 точка пути по обменам в двух режимах (``Grid``);
   - ``profile`` — кривая по сетке, личные максимумы по сетке и по всем кадрам;
   - ``neighbour_episodes`` — эпизоды соседства пар детей и их сводка.

Быстрый путь (``frame_counts`` с ``fast=True``) — инкрементальное ядро Numba из
src/aggregation_fast.py; в тестах он сверяется с наивным эталоном на Python, который
пересчитывает каждый кадр целиком.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import numpy as np

from src.aggregation_fast import frame_counts_fast
from src.engine import RunResult

GRID_POINTS = 101  # 0%, 1%, ..., 100% пути


class Ruler(Enum):
    """Линейка агрегации снимка."""

    PAIRS = "pairs"  # главная: совпадающие соседние пары / (N − 1), рисунок 8C
    AUTHORS = "authors"  # код авторов: совпадающие соседние пары / N
    ALL_SAME = "all_same"  # «Методы»: клетки, у которых все имеющиеся соседи свои / N


RULERS = (Ruler.PAIRS, Ruler.AUTHORS, Ruler.ALL_SAME)


class Grid(Enum):
    """Как выбирать кадры для 101 точки пути."""

    MAIN = "main"  # наш: кадры 0..S со стартом, точка i -> кадр floor(S * i / 100)
    AUTHORS = "authors"  # код авторов: только снимки после обменов, их формула


# ---------------------------------------------------------------------------
# Проверки
# ---------------------------------------------------------------------------


def check_labels(labels: Sequence[Hashable]) -> None:
    """Снимок меток: последовательность длины не меньше 2."""
    if not isinstance(labels, Sequence):
        raise ValueError(f"снимок меток должен быть последовательностью, получено {labels!r}")
    if len(labels) < 2:
        raise ValueError(f"в снимке должно быть не меньше 2 клеток, получено {len(labels)}")


def _check_k(k: object) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"порог длины серии должен быть целым >= 1, получено {k!r}")
    return k


# ---------------------------------------------------------------------------
# 1. Три линейки снимка
# ---------------------------------------------------------------------------


def matching_pairs(labels: Sequence[Hashable]) -> int:
    """Сколько соседних пар (i, i + 1) одного цвета."""
    check_labels(labels)
    return sum(1 for i in range(len(labels) - 1) if labels[i] == labels[i + 1])


def all_same_count(labels: Sequence[Hashable]) -> int:
    """Сколько клеток, у которых все имеющиеся соседи своего цвета."""
    check_labels(labels)
    n = len(labels)
    count = 0
    for i in range(n):
        left_ok = i == 0 or labels[i - 1] == labels[i]
        right_ok = i == n - 1 or labels[i + 1] == labels[i]
        count += left_ok and right_ok
    return count


def pair_share(labels: Sequence[Hashable]) -> float:
    """Главная линейка (рисунок 8C): доля совпадающих соседних пар из N − 1."""
    return matching_pairs(labels) / (len(labels) - 1)


def authors_share(labels: Sequence[Hashable]) -> float:
    """Линейка кода авторов: у клетки свой правый сосед; среднее по всем N клеткам."""
    return matching_pairs(labels) / len(labels)


def all_same_share(labels: Sequence[Hashable]) -> float:
    """Буквально «Методы»: доля клеток, у которых все имеющиеся соседи своего цвета."""
    return all_same_count(labels) / len(labels)


def ruler_value(labels: Sequence[Hashable], ruler: Ruler) -> float:
    """Значение линейки ``ruler`` на снимке."""
    if ruler is Ruler.PAIRS:
        return pair_share(labels)
    if ruler is Ruler.AUTHORS:
        return authors_share(labels)
    if ruler is Ruler.ALL_SAME:
        return all_same_share(labels)
    raise ValueError(f"неизвестная линейка {ruler!r}")


def _counts(composition: Mapping[Hashable, int] | Sequence[int]) -> list[int]:
    counts = list(composition.values()) if isinstance(composition, Mapping) else list(composition)
    for c in counts:
        if isinstance(c, bool) or not isinstance(c, int) or c < 0:
            raise ValueError(f"число клеток с меткой должно быть целым >= 0, получено {c!r}")
    if sum(counts) < 2:
        raise ValueError(f"в составе должно быть не меньше 2 клеток, получено {sum(counts)}")
    return counts


def random_level(composition: Mapping[Hashable, int] | Sequence[int], ruler: Ruler) -> Fraction:
    """Точное среднее линейки по всем равновероятным раскладкам меток данного состава.

    ``composition`` — сколько клеток с каждой меткой (словарь или список чисел), N — сумма.
    Пусть p — вероятность, что две соседние клетки одного цвета, q — что три подряд:

        p = Σ n_i (n_i − 1) / (N (N − 1)),
        q = Σ n_i (n_i − 1) (n_i − 2) / (N (N − 1) (N − 2))   (при N >= 3).

    Тогда: главная линейка — p; линейка авторов — (N − 1) p / N; «все соседи свои» —
    (2 p + (N − 2) q) / N (две крайние клетки с одним соседом и N − 2 внутренних).
    """
    counts = _counts(composition)
    n = sum(counts)
    p = Fraction(sum(c * (c - 1) for c in counts), n * (n - 1))
    if ruler is Ruler.PAIRS:
        return p
    if ruler is Ruler.AUTHORS:
        return p * (n - 1) / n
    if ruler is Ruler.ALL_SAME:
        q = Fraction(0)
        if n >= 3:
            q = Fraction(sum(c * (c - 1) * (c - 2) for c in counts), n * (n - 1) * (n - 2))
        return (2 * p + (n - 2) * q) / n
    raise ValueError(f"неизвестная линейка {ruler!r}")


# ---------------------------------------------------------------------------
# 2. Однородные серии
# ---------------------------------------------------------------------------


def runs(labels: Sequence[Hashable]) -> list[tuple[Hashable, int]]:
    """Однородные серии слева направо: (метка, длина)."""
    check_labels(labels)
    result: list[tuple[Hashable, int]] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            result.append((labels[start], i - start))
            start = i
    return result


def _distribution(found: list[tuple[Hashable, int]], n: int) -> tuple[int, ...]:
    dist = [0] * n
    for _, length in found:
        dist[length - 1] += 1
    return tuple(dist)


def _distribution_by_label(
    found: list[tuple[Hashable, int]], n: int
) -> dict[Hashable, tuple[int, ...]]:
    dists: dict[Hashable, list[int]] = {}
    for label, length in found:
        dists.setdefault(label, [0] * n)[length - 1] += 1
    return {label: tuple(d) for label, d in dists.items()}


def length_distribution(labels: Sequence[Hashable]) -> tuple[int, ...]:
    """Распределение длин серий: элемент L − 1 — сколько серий длины L (L = 1..N)."""
    return _distribution(runs(labels), len(labels))


def length_distribution_by_label(labels: Sequence[Hashable]) -> dict[Hashable, tuple[int, ...]]:
    """То же отдельно по каждой метке снимка (ключи — метки в порядке первого появления)."""
    return _distribution_by_label(runs(labels), len(labels))


def share_in_runs_at_least(labels: Sequence[Hashable], k: int) -> float:
    """Доля клеток, стоящих в сериях длины не меньше ``k``."""
    k = _check_k(k)
    return sum(length for _, length in runs(labels) if length >= k) / len(labels)


@dataclass(frozen=True)
class RunStats:
    """Сводка по однородным сериям одного снимка.

    ``singleton_share`` — доля клеток-одиночек среди всех N клеток;
    ``with_own_neighbour_share`` — доля клеток, у которых есть хотя бы один свой сосед
    (это все клетки в сериях длины >= 2, то есть 1 − ``singleton_share``).
    """

    n: int
    runs: int
    max_length: int
    singletons: int
    singleton_share: float
    with_own_neighbour_share: float
    distribution: tuple[int, ...]
    by_label: dict[Hashable, tuple[int, ...]]


def run_stats(labels: Sequence[Hashable]) -> RunStats:
    """Число серий, самая длинная, одиночки и распределения длин."""
    found = runs(labels)
    n = len(labels)
    singletons = sum(1 for _, length in found if length == 1)
    return RunStats(
        n=n,
        runs=len(found),
        max_length=max(length for _, length in found),
        singletons=singletons,
        singleton_share=singletons / n,
        with_own_neighbour_share=(n - singletons) / n,
        distribution=_distribution(found, n),
        by_label=_distribution_by_label(found, n),
    )


# ---------------------------------------------------------------------------
# 3. Траектория прогона
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Последовательность кадров прогона.

    Клетки внутри пронумерованы по месту на старте: внутренний номер i — клетка, стоявшая
    на позиции i в кадре 0; её настоящий номер — ``cell_ids[i]``, метка — ``labels[i]``.
    ``frames`` — массив (swaps + 1) × N внутренних номеров: кадр 0 — старт, кадр k — после
    k-го обмена. ``swap_positions[k − 1]`` — какие две позиции (a < b) поменялись в обмене k.
    """

    cell_ids: tuple[int, ...]
    labels: tuple[Hashable, ...]
    frames: np.ndarray
    swap_positions: tuple[tuple[int, int], ...]

    @property
    def n(self) -> int:
        return len(self.cell_ids)

    @property
    def swaps(self) -> int:
        return len(self.swap_positions)

    def with_labels(self, labels: Sequence[Hashable]) -> Trajectory:
        """Та же запись перемещений, но клетка i носит метку ``labels[i]`` весь прогон."""
        if len(labels) != self.n:
            raise ValueError(f"нужно {self.n} меток, получено {len(labels)}")
        return Trajectory(self.cell_ids, tuple(labels), self.frames, self.swap_positions)

    def swap_array(self) -> np.ndarray:
        """Позиции обменов массивом S × 2 (int64)."""
        return np.array(self.swap_positions, dtype=np.int64).reshape(-1, 2)

    def frame_labels(self, k: int) -> tuple[Hashable, ...]:
        """Снимок меток кадра ``k``."""
        return tuple(self.labels[c] for c in self.frames[k])


def trajectory_from(start_ids: Sequence[int], start_labels: Sequence[Hashable],
                    snapshots: Sequence[Sequence[int]]) -> Trajectory:
    """Траектория из стартового порядка номеров, их меток и снимков после каждого обмена.

    Каждый снимок должен отличаться от предыдущего ровно одним обменом двух позиций.
    """
    ids = tuple(int(i) for i in start_ids)
    n = len(ids)
    if n < 2:
        raise ValueError(f"в очереди должно быть не меньше 2 клеток, получено {n}")
    if len(set(ids)) != n:
        raise ValueError("номера клеток на старте повторяются")
    if len(start_labels) != n:
        raise ValueError("число меток не совпадает с числом клеток")
    index = {cell_id: i for i, cell_id in enumerate(ids)}

    frames = np.empty((len(snapshots) + 1, n), dtype=np.int64)
    frames[0] = np.arange(n)
    swap_positions: list[tuple[int, int]] = []
    for k, snap in enumerate(snapshots, start=1):
        if len(snap) != n:
            raise ValueError(f"снимок {k}: длина {len(snap)} вместо {n}")
        try:
            row = [index[int(c)] for c in snap]
        except KeyError as exc:
            raise ValueError(f"снимок {k}: неизвестный номер клетки {exc.args[0]}") from None
        frames[k] = row
        changed = np.flatnonzero(frames[k] != frames[k - 1])
        if len(changed) != 2:
            raise ValueError(f"снимок {k}: изменилось {len(changed)} позиций, а не ровно две")
        a, b = int(changed[0]), int(changed[1])
        if frames[k, a] != frames[k - 1, b] or frames[k, b] != frames[k - 1, a]:
            raise ValueError(f"снимок {k}: позиции {a} и {b} не поменялись местами")
        swap_positions.append((a, b))
    frames.setflags(write=False)
    return Trajectory(ids, tuple(start_labels), frames, tuple(swap_positions))


def trajectory(result: RunResult) -> Trajectory:
    """Траектория прогона из ``start`` и ``snapshots`` итога движка."""
    if result.snapshots is None:
        raise ValueError("в итоге прогона нет снимков: запустите с record_snapshots=True")
    if len(result.snapshots) != result.swaps:
        raise ValueError(f"снимков {len(result.snapshots)}, а обменов {result.swaps}")
    return trajectory_from(
        [c.cell_id for c in result.start], [c.label for c in result.start], result.snapshots
    )


# ---------------------------------------------------------------------------
# Сетка 101 точка пути
# ---------------------------------------------------------------------------


def _check_swaps_and_grid(swaps: object, grid: object) -> None:
    if isinstance(swaps, bool) or not isinstance(swaps, int) or swaps < 0:
        raise ValueError(f"число обменов должно быть целым >= 0, получено {swaps!r}")
    if not isinstance(grid, Grid):
        raise ValueError(f"неизвестный режим сетки {grid!r}")


def grid_frames(swaps: int, grid: Grid) -> tuple[int, ...]:
    """Номера кадров (0 — старт, k — после k-го обмена) для точек 0%, 1%, ..., 100%.

    - ``Grid.MAIN``: кадры 0..S со стартом, точка i -> кадр floor(S * i / 100) в точной
      целой арифметике. При 0 обменов все точки — старт.
    - ``Grid.AUTHORS``: как ``get_step_at_pct`` авторов — список только снимков после
      обменов (их S), индекс ``int((S − 1) * p)`` при ``p = min(i / 100, 1)``, в дробной
      арифметике Python. Из-за округления этот индекс иногда на 1 меньше точного (например,
      при S − 1 = 100 на 29%, 57% и 58%); так и оставлено. Индекс i снимка — кадр i + 1.
      При 0 обменов у авторов снимков нет и кривая не определена: ``ValueError``.
    """
    _check_swaps_and_grid(swaps, grid)
    if grid is Grid.MAIN:
        return tuple(swaps * i // 100 for i in range(GRID_POINTS))
    if grid is Grid.AUTHORS:
        if swaps == 0:
            raise ValueError("режим авторов: прогон без обменов не даёт ни одного снимка")
        return tuple(int((swaps - 1) * min(i / 100, 1)) + 1 for i in range(GRID_POINTS))
    raise ValueError(f"неизвестный режим сетки {grid!r}")


def frame_range(swaps: int, grid: Grid) -> range:
    """Все кадры, среди которых ищется личный максимум: со стартом (MAIN) или без (AUTHORS)."""
    _check_swaps_and_grid(swaps, grid)
    if grid is Grid.AUTHORS:
        if swaps == 0:
            raise ValueError("режим авторов: прогон без обменов не даёт ни одного снимка")
        return range(1, swaps + 1)
    return range(0, swaps + 1)


# ---------------------------------------------------------------------------
# Линейки по всем кадрам
# ---------------------------------------------------------------------------


def label_codes(labels: Sequence[Hashable]) -> np.ndarray:
    """Метки, заменённые на числа 0, 1, 2, ... в порядке первого появления (int64)."""
    codes: dict[Hashable, int] = {}
    return np.array([codes.setdefault(label, len(codes)) for label in labels], dtype=np.int64)


def frame_counts(traj: Trajectory, *, fast: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Для каждого кадра 0..S: (совпадающие соседние пары, клетки со всеми своими соседями).

    ``fast=True`` — инкрементально в Numba за O(N + обменов) (src/aggregation_fast.py);
    ``fast=False`` — наивный эталон: каждый кадр пересчитывается целиком функциями снимка.
    """
    if not fast:
        pairs = np.array([matching_pairs(traj.frame_labels(k)) for k in range(traj.swaps + 1)])
        same = np.array([all_same_count(traj.frame_labels(k)) for k in range(traj.swaps + 1)])
        return pairs.astype(np.int64), same.astype(np.int64)
    return frame_counts_fast(label_codes(traj.labels), traj.swap_array())


def ruler_series(traj: Trajectory, *, fast: bool = True) -> dict[Ruler, np.ndarray]:
    """Значения всех трёх линеек на каждом кадре 0..S."""
    pairs, same = frame_counts(traj, fast=fast)
    n = traj.n
    return {
        Ruler.PAIRS: pairs / (n - 1),
        Ruler.AUTHORS: pairs / n,
        Ruler.ALL_SAME: same / n,
    }


@dataclass(frozen=True)
class Profile:
    """Профиль одного прогона при данной раскраске.

    ``curves[r]`` — 101 значение линейки r по сетке; ``grid_max[r]`` — личный максимум по
    этим 101 точкам; ``frame_max[r]`` — личный максимум по всем кадрам (со стартом в
    режиме MAIN, только снимки после обменов в режиме AUTHORS).
    """

    swaps: int
    grid: Grid
    frames: tuple[int, ...]
    curves: dict[Ruler, tuple[float, ...]]
    grid_max: dict[Ruler, float]
    frame_max: dict[Ruler, float]


def profile(traj: Trajectory, grid: Grid = Grid.MAIN, *, fast: bool = True) -> Profile:
    """Кривая по 101 точке и личные максимумы для всех трёх линеек."""
    frames = grid_frames(traj.swaps, grid)
    span = frame_range(traj.swaps, grid)
    series = ruler_series(traj, fast=fast)
    curves = {r: tuple(float(series[r][k]) for k in frames) for r in RULERS}
    return Profile(
        swaps=traj.swaps,
        grid=grid,
        frames=frames,
        curves=curves,
        grid_max={r: max(curves[r]) for r in RULERS},
        frame_max={r: float(series[r][span.start : span.stop].max()) for r in RULERS},
    )


# ---------------------------------------------------------------------------
# Продолжительность соседства
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Episode:
    """Пара детей {u, v} (настоящие номера, u < v) — соседи в кадрах t_start..t_end подряд."""

    u: int
    v: int
    t_start: int
    t_end: int

    @property
    def frames(self) -> int:
        return self.t_end - self.t_start + 1


def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _episodes_to_real(traj: Trajectory, raw: Iterable[tuple[int, int, int, int]]) -> list[Episode]:
    ids = traj.cell_ids
    return sorted(Episode(*_pair(ids[a], ids[b]), s, e) for a, b, s, e in raw)


def neighbour_episodes(traj: Trajectory) -> list[Episode]:
    """Эпизоды соседства за O(N + обменов): после обмена смотрим только задетые пары.

    Пара, соседняя и до, и после обмена, продолжает свой эпизод — в том числе когда
    поменялись местами сами эти два соседа.
    """
    n = traj.n
    order = list(range(n))
    open_since = {_pair(order[p], order[p + 1]): 0 for p in range(n - 1)}
    raw: list[tuple[int, int, int, int]] = []
    for k, (a, b) in enumerate(traj.swap_positions, start=1):
        touched = {p for p in (a - 1, a, b - 1, b) if 0 <= p < n - 1}
        before = {_pair(order[p], order[p + 1]) for p in touched}
        order[a], order[b] = order[b], order[a]
        after = {_pair(order[p], order[p + 1]) for p in touched}
        for pair in before - after:
            raw.append((*pair, open_since.pop(pair), k - 1))
        for pair in after - before:
            open_since[pair] = k
    s = traj.swaps
    raw.extend((*pair, t0, s) for pair, t0 in open_since.items())
    return _episodes_to_real(traj, raw)


def episode_array(traj: Trajectory, episodes: Sequence[Episode]) -> np.ndarray:
    """Эпизоды массивом E × 4 (u, v, t_start, t_end) во внутренних номерах клеток."""
    index = {cell_id: i for i, cell_id in enumerate(traj.cell_ids)}
    rows = [(index[e.u], index[e.v], e.t_start, e.t_end) for e in episodes]
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def neighbour_episodes_naive(traj: Trajectory) -> list[Episode]:
    """Наивный эталон: по каждому кадру все соседние пары, затем отрезки подряд."""
    seen: dict[tuple[int, int], list[int]] = {}
    for k in range(traj.swaps + 1):
        row = [int(x) for x in traj.frames[k]]
        for p in range(traj.n - 1):
            seen.setdefault(_pair(row[p], row[p + 1]), []).append(k)
    raw: list[tuple[int, int, int, int]] = []
    for pair, ks in seen.items():
        t0 = prev = ks[0]
        for k in ks[1:]:
            if k != prev + 1:
                raw.append((*pair, t0, prev))
                t0 = k
            prev = k
        raw.append((*pair, t0, prev))
    return _episodes_to_real(traj, raw)


@dataclass(frozen=True)
class DurationGroup:
    """Сводка эпизодов одной группы (свои, чужие или одна пара меток).

    ``mean_share`` — средняя длительность в доле прогона (кадры / (обмены + 1)).
    ``inner`` — эпизоды, начавшиеся после старта и закончившиеся до финиша: только у них
    длительность не обрезана краями прогона. Средние пустой группы — NaN.
    """

    episodes: int
    total_frames: int
    mean_frames: float
    mean_share: float
    from_start: int
    to_finish: int
    inner: int
    inner_total_frames: int
    inner_mean_frames: float


@dataclass(frozen=True)
class NeighbourSummary:
    """Сводка продолжительности соседства: свои, чужие и по парам меток."""

    swaps: int
    same: DurationGroup
    other: DurationGroup
    by_label_pair: dict[tuple[Hashable, Hashable], DurationGroup]


def _group(eps: list[Episode], swaps: int) -> DurationGroup:
    count = len(eps)
    total = sum(e.frames for e in eps)
    inner = [e for e in eps if e.t_start > 0 and e.t_end < swaps]
    return DurationGroup(
        episodes=count,
        total_frames=total,
        mean_frames=total / count if count else math.nan,
        mean_share=total / count / (swaps + 1) if count else math.nan,
        from_start=sum(1 for e in eps if e.t_start == 0),
        to_finish=sum(1 for e in eps if e.t_end == swaps),
        inner=len(inner),
        inner_total_frames=sum(e.frames for e in inner),
        inner_mean_frames=sum(e.frames for e in inner) / len(inner) if inner else math.nan,
    )


def _sort_key(label: Hashable) -> tuple[str, str]:
    return (type(label).__name__, repr(label))


def label_pair(a: Hashable, b: Hashable) -> tuple[Hashable, Hashable]:
    """Неупорядоченная пара меток в постоянном порядке."""
    return (a, b) if _sort_key(a) <= _sort_key(b) else (b, a)


def summarize_neighbours(traj: Trajectory, episodes: Sequence[Episode]) -> NeighbourSummary:
    """Сводка уже найденных эпизодов при раскраске ``traj.labels``.

    Сами эпизоды от меток не зависят, поэтому при перекрашивании их не ищут заново.
    """
    label_of = dict(zip(traj.cell_ids, traj.labels))
    same: list[Episode] = []
    other: list[Episode] = []
    by_pair: dict[tuple[Hashable, Hashable], list[Episode]] = {}
    for e in episodes:
        a, b = label_of[e.u], label_of[e.v]
        (same if a == b else other).append(e)
        by_pair.setdefault(label_pair(a, b), []).append(e)
    s = traj.swaps
    return NeighbourSummary(
        swaps=s,
        same=_group(same, s),
        other=_group(other, s),
        by_label_pair={
            key: _group(by_pair[key], s)
            for key in sorted(by_pair, key=lambda k: (_sort_key(k[0]), _sort_key(k[1])))
        },
    )
