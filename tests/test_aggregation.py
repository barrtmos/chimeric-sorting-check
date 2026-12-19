"""Линейки кучек, серии, сетка 101 точки, профиль и эпизоды соседства (src/aggregation.py).

Ручные примеры — из 5_1_пояснение и ответа на задание 01: три очереди рисунка 8C,
А А Б и Б А А Б, четыре очереди из 12 детей, пара очередей с одинаковой парной
агрегацией 72.7% и трёхцветные примеры. Снимки меток пишем строками: одна буква — одна
клетка. Случайные снимки и раскладки — только SplitMix64.
"""

from __future__ import annotations

import itertools
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from src.aggregation import (
    GRID_POINTS,
    RULERS,
    Episode,
    Grid,
    Ruler,
    all_same_count,
    all_same_share,
    authors_share,
    frame_counts,
    frame_range,
    grid_frames,
    length_distribution,
    length_distribution_by_label,
    matching_pairs,
    neighbour_episodes,
    neighbour_episodes_naive,
    pair_share,
    profile,
    random_level,
    ruler_series,
    ruler_value,
    run_stats,
    runs,
    share_in_runs_at_least,
    summarize_neighbours,
    trajectory,
    trajectory_from,
)
from src.cells import Cell, Rule
from src.engine import run_queue, run_seed
from src.rng import SplitMix64

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION


def approx(x: float) -> object:
    return pytest.approx(x, abs=1e-12)


def random_labels(seed: int, n: int, alphabet: str) -> str:
    rng = SplitMix64(seed)
    return "".join(alphabet[rng.rand_below(len(alphabet))] for _ in range(n))


# ---------------------------------------------------------------------------
# Ручные примеры: три линейки
# ---------------------------------------------------------------------------

# (снимок, совпадающих пар, главная из N − 1, код авторов из N, «все соседи свои»)
HAND = [
    ("КСККСС", 2, Fraction(2, 5), Fraction(2, 6), Fraction(1, 6)),  # рис. 8C: 40%
    ("ССЖЖЖС", 3, Fraction(3, 5), Fraction(3, 6), Fraction(2, 6)),  # рис. 8C: 60% / 50% / 33.33%
    ("КЖКЖКЖ", 0, Fraction(0), Fraction(0), Fraction(0)),  # рис. 8C: 0%
    ("ААБ", 1, Fraction(1, 2), Fraction(1, 3), Fraction(1, 3)),  # задание 01
    ("БААБ", 1, Fraction(1, 3), Fraction(1, 4), Fraction(0)),  # задание 01: 0.25 против 0
]


@pytest.mark.parametrize(("labels", "pairs", "main", "code", "literal"), HAND)
def test_hand_examples_three_rulers(labels, pairs, main, code, literal) -> None:
    assert matching_pairs(labels) == pairs
    assert pair_share(labels) == approx(main)
    assert authors_share(labels) == approx(code)
    assert all_same_share(labels) == approx(literal)
    assert ruler_value(labels, Ruler.PAIRS) == pair_share(labels)
    assert ruler_value(labels, Ruler.AUTHORS) == authors_share(labels)
    assert ruler_value(labels, Ruler.ALL_SAME) == all_same_share(labels)


def test_authors_ruler_looks_only_to_the_right() -> None:
    # Код авторов: клетка получает 1, если её правый сосед своего цвета; последняя — всегда 0.
    for seed in range(50):
        labels = random_labels(seed, 2 + seed % 9, "КС" if seed % 2 else "КСЖ")
        right = [int(i + 1 < len(labels) and labels[i + 1] == labels[i]) for i in range(len(labels))]
        assert right[-1] == 0
        assert authors_share(labels) == approx(sum(right) / len(labels))


# Четыре очереди из 12 детей (5_1_пояснение, разделы 3, 4 и 7).
TWELVE = {
    "через одного": ("КСКСКСКСКСКС", 0, 0, 0),
    "по двое": ("ККССККССККСС", 6, 2, 12),
    "по трое": ("КККСССКККССС", 8, 6, 12),
    "две группы": ("ККККККСССССС", 10, 10, 12),
}


@pytest.mark.parametrize("name", list(TWELVE))
def test_twelve_children(name: str) -> None:
    labels, pairs, all_same, with_own = TWELVE[name]
    assert len(labels) == 12 and Counter(labels) == {"К": 6, "С": 6}
    assert matching_pairs(labels) == pairs
    assert pair_share(labels) == approx(pairs / 11)
    assert all_same_count(labels) == all_same
    stats = run_stats(labels)
    assert round(stats.with_own_neighbour_share * 12) == with_own
    assert stats.with_own_neighbour_share + stats.singleton_share == approx(1)


def test_twelve_children_percentages_from_the_note() -> None:
    shares = [round(100 * pair_share(TWELVE[k][0]), 1) for k in TWELVE]
    assert shares == [0.0, 54.5, 72.7, 90.9]
    literal = [round(100 * all_same_share(TWELVE[k][0]), 1) for k in TWELVE]
    assert literal == [0.0, 16.7, 50.0, 83.3]


def test_same_pair_aggregation_different_runs() -> None:
    # Обе очереди дают 72.7% по рисунку и 66.7% по коду, но серии у них разные.
    a, b = "КККСССКККССС", "КККККСКССССС"
    for labels in (a, b):
        assert pair_share(labels) == approx(8 / 11)
        assert authors_share(labels) == approx(8 / 12)
    assert [length for _, length in runs(a)] == [3, 3, 3, 3]
    assert [length for _, length in runs(b)] == [5, 1, 1, 5]
    sa, sb = run_stats(a), run_stats(b)
    assert (sa.max_length, sb.max_length) == (3, 5)
    assert (sa.singletons, sb.singletons) == (0, 2)
    assert (share_in_runs_at_least(a, 3), share_in_runs_at_least(b, 3)) == (1.0, approx(10 / 12))
    # «Все соседи свои» их различает: 50% против 66.7%.
    assert all_same_share(a) == approx(0.5)
    assert all_same_share(b) == approx(8 / 12)


def test_three_colour_hand_example() -> None:
    labels = "ККЖСССЖК"  # серии К2 Ж1 С3 Ж1 К1
    assert runs(labels) == [("К", 2), ("Ж", 1), ("С", 3), ("Ж", 1), ("К", 1)]
    assert matching_pairs(labels) == 3  # КК, СС, СС
    assert pair_share(labels) == approx(3 / 7)
    assert authors_share(labels) == approx(3 / 8)
    assert all_same_count(labels) == 2  # первая К (один сосед, свой) и средняя С
    assert length_distribution(labels) == (3, 1, 1, 0, 0, 0, 0, 0)
    assert length_distribution_by_label(labels) == {
        "К": (1, 1, 0, 0, 0, 0, 0, 0),
        "Ж": (2, 0, 0, 0, 0, 0, 0, 0),
        "С": (0, 0, 1, 0, 0, 0, 0, 0),
    }
    stats = run_stats(labels)
    assert (stats.runs, stats.max_length, stats.singletons) == (5, 3, 3)
    assert stats.singleton_share == approx(3 / 8)
    assert share_in_runs_at_least(labels, 2) == approx(5 / 8)
    assert share_in_runs_at_least(labels, 1) == 1.0
    assert share_in_runs_at_least(labels, 4) == 0.0


def test_runs_example_from_the_note() -> None:
    labels = "КККССКССССКК"
    assert [length for _, length in runs(labels)] == [3, 2, 1, 4, 2]
    assert length_distribution(labels)[:4] == (1, 2, 1, 1)
    assert run_stats(labels).max_length == 4
    assert share_in_runs_at_least(labels, 3) == approx(7 / 12)


# ---------------------------------------------------------------------------
# Случайные уровни
# ---------------------------------------------------------------------------


def brute_force_level(composition: dict[str, int], ruler: Ruler) -> Fraction:
    cells = "".join(label * count for label, count in composition.items())
    arrangements = set(itertools.permutations(cells))
    n = len(cells)
    if ruler is Ruler.ALL_SAME:
        total = sum(all_same_count(a) for a in arrangements)
        return Fraction(total, len(arrangements) * n)
    total = sum(matching_pairs(a) for a in arrangements)
    return Fraction(total, len(arrangements) * (n - 1 if ruler is Ruler.PAIRS else n))


SMALL_COMPOSITIONS = [
    {"К": 1, "С": 1},
    {"К": 2, "С": 1},
    {"К": 3, "С": 3},
    {"К": 4, "С": 2},
    {"К": 5, "С": 1},
    {"К": 4},
    {"К": 2, "С": 2, "Ж": 2},
    {"К": 3, "С": 2, "Ж": 1},
    {"К": 1, "С": 1, "Ж": 1, "З": 1},
    {"К": 3, "С": 1, "Ж": 1, "З": 2},
]


@pytest.mark.parametrize("composition", SMALL_COMPOSITIONS)
@pytest.mark.parametrize("ruler", RULERS)
def test_random_level_matches_all_arrangements(composition, ruler) -> None:
    assert random_level(composition, ruler) == brute_force_level(composition, ruler)


def test_random_levels_50_50_and_33_33_33() -> None:
    half = {0: 50, 1: 50}
    assert random_level(half, Ruler.PAIRS) == Fraction(49, 99)
    assert random_level(half, Ruler.AUTHORS) == Fraction(49, 100)
    assert random_level(half, Ruler.ALL_SAME) == Fraction(49, 198)
    assert round(float(random_level(half, Ruler.ALL_SAME)), 4) == 0.2475
    third = [33, 33, 33]
    assert random_level(third, Ruler.PAIRS) == Fraction(16, 49)
    assert random_level(third, Ruler.AUTHORS) == Fraction(32, 99)
    assert random_level(third, Ruler.ALL_SAME) == Fraction(16, 147)


def test_random_level_ignores_label_names_and_order() -> None:
    for ruler in RULERS:
        assert random_level({"a": 3, "b": 5}, ruler) == random_level([5, 3], ruler)
        assert random_level([5, 0, 3], ruler) == random_level([3, 5], ruler)


def test_random_level_rejects_bad_composition() -> None:
    for bad in ([1], [0, 0], [-1, 5], [2.0, 3], [True, 3], {}):
        with pytest.raises(ValueError):
            random_level(bad, Ruler.PAIRS)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Серии: тождества и ошибки
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_run_identities(seed: int) -> None:
    alphabet = ("КС", "КСЖ", "КСЖЗ", "К")[seed % 4]
    labels = random_labels(seed, 2 + seed * 3 % 37, alphabet)
    n = len(labels)
    found = runs(labels)
    assert matching_pairs(labels) == n - len(found)
    dist = length_distribution(labels)
    assert len(dist) == n
    assert sum(length * count for length, count in enumerate(dist, start=1)) == n
    by_label = length_distribution_by_label(labels)
    for label, d in by_label.items():
        assert sum(length * count for length, count in enumerate(d, start=1)) == labels.count(label)
    assert [sum(col) for col in zip(*by_label.values())] == list(dist)
    stats = run_stats(labels)
    assert stats.runs == len(found) and stats.singletons == dist[0]
    assert stats.max_length == max(length for _, length in found)
    for k in range(1, n + 2):
        expected = sum(length for _, length in found if length >= k) / n
        assert share_in_runs_at_least(labels, k) == approx(expected)
    # «Есть хотя бы один свой сосед» — ровно клетки серий длины >= 2.
    with_own = sum(
        1 for i in range(n)
        if (i > 0 and labels[i - 1] == labels[i]) or (i < n - 1 and labels[i + 1] == labels[i])
    )
    assert stats.with_own_neighbour_share == approx(with_own / n)
    assert stats.with_own_neighbour_share == approx(share_in_runs_at_least(labels, 2))


def test_snapshot_functions_reject_short_or_bad_input() -> None:
    functions = [
        matching_pairs, all_same_count, pair_share, authors_share, all_same_share, runs,
        length_distribution, length_distribution_by_label, run_stats,
    ]
    for f in functions:
        for bad in ("", "К", [], [1]):
            with pytest.raises(ValueError):
                f(bad)
        with pytest.raises(ValueError):
            f({1, 2, 3})  # не последовательность
    for ruler in RULERS:
        with pytest.raises(ValueError):
            ruler_value("К", ruler)
    with pytest.raises(ValueError):
        ruler_value("КК", "pairs")  # type: ignore[arg-type]
    for k in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            share_in_runs_at_least("ККС", k)  # type: ignore[arg-type]


def test_integer_labels_work_like_letters() -> None:
    assert run_stats([0, 0, 1, 2, 2, 2]).by_label == {
        0: (0, 1, 0, 0, 0, 0), 1: (1, 0, 0, 0, 0, 0), 2: (0, 0, 1, 0, 0, 0)
    }
    assert pair_share((7, 7, 3)) == pair_share("ААБ")


# ---------------------------------------------------------------------------
# Траектория
# ---------------------------------------------------------------------------


def queue(spec: list[tuple[int, int, Rule, int]]) -> list[Cell]:
    return [Cell(cell_id, value, rule, label) for cell_id, value, rule, label in spec]


ODD_IDS = queue([
    (42, 5, S, 1), (7, 3, B, 0), (100, 8, I, 2), (3, 1, B, 0),
    (55, 7, S, 1), (9, 2, I, 2), (61, 6, B, 0), (18, 4, S, 1), (2, 0, I, 2),
])


def test_trajectory_does_not_assume_ids_0_to_n() -> None:
    result = run_queue(ODD_IDS, seed=3)
    traj = trajectory(result)
    label_of = {c.cell_id: c.label for c in ODD_IDS}
    assert traj.cell_ids == (42, 7, 100, 3, 55, 9, 61, 18, 2)
    assert traj.swaps == result.swaps > 0
    assert traj.frame_labels(0) == tuple(c.label for c in ODD_IDS)
    previous = tuple(c.cell_id for c in ODD_IDS)
    for k, snap in enumerate(result.snapshots, start=1):
        assert tuple(traj.cell_ids[i] for i in traj.frames[k]) == snap
        assert traj.frame_labels(k) == tuple(label_of[c] for c in snap)
        a, b = traj.swap_positions[k - 1]
        assert a < b and snap[a] == previous[b] and snap[b] == previous[a]
        assert [x for i, x in enumerate(snap) if i not in (a, b)] == [
            x for i, x in enumerate(previous) if i not in (a, b)
        ]
        previous = snap
    assert [traj.cell_ids[i] for i in traj.frames[-1]] == [c.cell_id for c in result.final]
    assert not traj.frames.flags.writeable


def test_trajectory_rejects_bad_records() -> None:
    no_snapshots = run_queue(ODD_IDS, seed=3, record_snapshots=False)
    with pytest.raises(ValueError):
        trajectory(no_snapshots)
    ids, labels = [1, 2, 3, 4], [0, 0, 1, 1]
    bad_records = [
        [(2, 1, 3)],  # короткий снимок
        [(2, 1, 3, 5)],  # неизвестный номер
        [(2, 1, 4, 3)],  # два обмена сразу
        [(2, 3, 1, 4)],  # сдвиг по кругу трёх клеток
        [(1, 2, 3, 4)],  # ничего не изменилось
    ]
    for snaps in bad_records:
        with pytest.raises(ValueError):
            trajectory_from(ids, labels, snaps)
    with pytest.raises(ValueError):
        trajectory_from([1], [0], [])
    with pytest.raises(ValueError):
        trajectory_from([1, 1], [0, 0], [])
    with pytest.raises(ValueError):
        trajectory_from([1, 2], [0], [])
    traj = trajectory_from(ids, labels, [(2, 1, 3, 4)])
    with pytest.raises(ValueError):
        traj.with_labels([0, 1])


# ---------------------------------------------------------------------------
# Сетка 101 точка
# ---------------------------------------------------------------------------


def test_main_grid_includes_start_and_handles_zero_swaps() -> None:
    assert grid_frames(100, Grid.MAIN) == tuple(range(101))
    assert grid_frames(0, Grid.MAIN) == (0,) * GRID_POINTS
    assert grid_frames(7, Grid.MAIN) == tuple(7 * i // 100 for i in range(101))
    assert grid_frames(7, Grid.MAIN)[0] == 0 and grid_frames(7, Grid.MAIN)[100] == 7
    assert frame_range(0, Grid.MAIN) == range(0, 1)


def test_authors_grid_formula_with_float_rounding() -> None:
    # get_step_at_pct авторов: moves — только снимки после обменов, idx = int((len − 1) * p),
    # p = min(i / 100, 1) в дробной арифметике. Снимок с индексом idx — наш кадр idx + 1.
    for swaps in (1, 2, 3, 50, 99, 100, 101, 137, 2442):
        moves = list(range(1, swaps + 1))
        expected = tuple(moves[int((len(moves) - 1) * min(i * 1 / 100, 1))] for i in range(101))
        assert grid_frames(swaps, Grid.AUTHORS) == expected
    frames = grid_frames(101, Grid.AUTHORS)
    assert frames[0] == 1 and frames[100] == 101  # первый снимок уже после первого обмена
    # Округление: при len − 1 = 100 на 29%, 57% и 58% берётся кадр на 1 раньше точного.
    exact = [100 * i // 100 + 1 for i in range(101)]
    assert [i for i in range(101) if frames[i] != exact[i]] == [29, 57, 58]
    assert all(frames[i] == exact[i] - 1 for i in (29, 57, 58))
    assert frame_range(5, Grid.AUTHORS) == range(1, 6)


def test_authors_grid_without_swaps_is_an_error() -> None:
    with pytest.raises(ValueError):
        grid_frames(0, Grid.AUTHORS)
    with pytest.raises(ValueError):
        frame_range(0, Grid.AUTHORS)
    # frame_range проверяет входы так же строго, как grid_frames.
    for f in (grid_frames, frame_range):
        for bad in (-1, 1.0, True, None):
            for grid in Grid:
                with pytest.raises(ValueError):
                    f(bad, grid)  # type: ignore[arg-type]
        for bad_grid in ("main", None, 0):
            with pytest.raises(ValueError):
                f(5, bad_grid)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Линейки по всем кадрам и профиль
# ---------------------------------------------------------------------------

COMPOSITIONS = {
    "П+Выб": ({0: 5, 1: 4}, {0: B, 1: S}),
    "Вст+Выб": ({0: 4, 1: 5}, {0: I, 1: S}),
    "три правила": ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}),
    "четыре метки": ({0: 2, 1: 3, 2: 2, 3: 3}, {0: B, 1: S, 2: I, 3: S}),
    "П|П": ({0: 5, 1: 5}, {0: B, 1: B}),
}


def runs_for_tests(seeds=range(8), sizes=(9, 10)):
    for name, (counts, rules) in COMPOSITIONS.items():
        n = sum(counts.values())
        for seed in seeds:
            values = list(range(n)) if seed % 2 else [v % 4 for v in range(n)]
            yield name, seed, run_seed(seed, values, counts, rules)


def test_fast_frame_counts_match_naive_reference() -> None:
    checked = 0
    for _, _, result in runs_for_tests():
        traj = trajectory(result)
        for t in (traj, traj.with_labels([str(x) + "x" for x in traj.labels])):
            fast = frame_counts(t, fast=True)
            naive = frame_counts(t, fast=False)
            assert np.array_equal(fast[0], naive[0]) and np.array_equal(fast[1], naive[1])
            for r in RULERS:
                assert np.array_equal(ruler_series(t, fast=True)[r], ruler_series(t, fast=False)[r])
            checked += 1
    assert checked == 2 * len(COMPOSITIONS) * 8


@pytest.mark.parametrize("grid", list(Grid))
def test_profile_matches_snapshot_rulers(grid: Grid) -> None:
    for _, _, result in runs_for_tests(seeds=range(4)):
        traj = trajectory(result)
        prof = profile(traj, grid)
        assert prof == profile(traj, grid, fast=False)
        assert prof.frames == grid_frames(traj.swaps, grid)
        for r in RULERS:
            assert len(prof.curves[r]) == GRID_POINTS
            for k, value in zip(prof.frames, prof.curves[r]):
                assert value == ruler_value(traj.frame_labels(k), r)
            every = [ruler_value(traj.frame_labels(k), r) for k in frame_range(traj.swaps, grid)]
            assert prof.frame_max[r] == max(every)
            assert prof.grid_max[r] == max(prof.curves[r]) <= prof.frame_max[r]


def test_profile_of_a_run_without_swaps() -> None:
    cells = queue([(5, 0, B, 0), (6, 1, S, 1), (7, 2, B, 0), (8, 3, S, 0)])
    result = run_queue(cells, seed=1)
    assert result.swaps == 0
    traj = trajectory(result)
    prof = profile(traj)
    for r in RULERS:
        start = ruler_value("КСКК", r)
        assert prof.curves[r] == (start,) * GRID_POINTS
        assert prof.grid_max[r] == prof.frame_max[r] == start
    with pytest.raises(ValueError):
        profile(traj, Grid.AUTHORS)


# ---------------------------------------------------------------------------
# Эпизоды соседства
# ---------------------------------------------------------------------------


def test_swap_of_two_neighbours_keeps_their_episode() -> None:
    # 1 2 3 -> 2 1 3: пара {1, 2} остаётся соседями, {2, 3} разрывается, {1, 3} начинается.
    traj = trajectory_from([1, 2, 3], ["К", "К", "С"], [(2, 1, 3)])
    assert neighbour_episodes(traj) == [Episode(1, 2, 0, 1), Episode(1, 3, 1, 1), Episode(2, 3, 0, 0)]
    # Обмен через одного: X Y Z -> Z Y X — обе пары остаются соседями.
    traj = trajectory_from([1, 2, 3], "КСК", [(3, 2, 1)])
    assert neighbour_episodes(traj) == [Episode(1, 2, 0, 1), Episode(2, 3, 0, 1)]


def test_episodes_hand_example_with_flags_and_summary() -> None:
    # Кадры: 1234 -> 2134 -> 2314 -> 2341 (клетка 1 уходит вправо пузырьком).
    traj = trajectory_from([1, 2, 3, 4], ["К", "К", "С", "С"], [(2, 1, 3, 4), (2, 3, 1, 4), (2, 3, 4, 1)])
    # Соседние пары по кадрам: 0: 12 23 34; 1: 21 13 34; 2: 23 31 14; 3: 23 34 41.
    episodes = neighbour_episodes(traj)
    assert episodes == [
        Episode(1, 2, 0, 1),  # со старта; обмен 1↔2 эпизод не рвёт
        Episode(1, 3, 1, 2),  # внутренний: начался после старта, кончился до финиша
        Episode(1, 4, 2, 3),  # дожил до финиша
        Episode(2, 3, 0, 0),
        Episode(2, 3, 2, 3),  # та же пара снова рядом — новый эпизод
        Episode(3, 4, 0, 1),
        Episode(3, 4, 3, 3),
    ]
    assert sum(e.frames for e in episodes) == (4 - 1) * (3 + 1)
    summary = summarize_neighbours(traj, episodes)
    # Свои: {1,2} К-К и {3,4} С-С — 3 эпизода, 2 + 2 + 1 = 5 кадров (совпадающих пар по
    # кадрам 2, 2, 0, 1). Чужие: {1,3}, {1,4}, {2,3} дважды — 4 эпизода, 7 кадров.
    assert (summary.same.episodes, summary.same.total_frames) == (3, 5)
    assert (summary.other.episodes, summary.other.total_frames) == (4, 7)
    assert summary.same.mean_frames == approx(5 / 3)
    assert summary.same.mean_share == approx(5 / 12)
    assert (summary.same.from_start, summary.same.to_finish, summary.same.inner) == (2, 1, 0)
    assert np.isnan(summary.same.inner_mean_frames)
    assert (summary.other.from_start, summary.other.to_finish, summary.other.inner) == (1, 2, 1)
    assert summary.other.inner_mean_frames == 2  # {1,3} в кадрах 1..2
    assert (summary.same.inner_total_frames, summary.other.inner_total_frames) == (0, 2)
    assert set(summary.by_label_pair) == {("К", "К"), ("К", "С"), ("С", "С")}
    assert summary.by_label_pair[("К", "С")].total_frames == 7
    assert summary.by_label_pair[("С", "С")].episodes == 2


def test_incremental_episodes_match_naive_reference() -> None:
    checked = 0
    for _, _, result in runs_for_tests():
        traj = trajectory(result)
        episodes = neighbour_episodes(traj)
        assert episodes == neighbour_episodes_naive(traj)
        s, n = traj.swaps, traj.n
        assert sum(e.frames for e in episodes) == (n - 1) * (s + 1)
        assert sum(1 for e in episodes if e.t_start == 0) == n - 1
        assert sum(1 for e in episodes if e.t_end == s) == n - 1
        assert len(episodes) <= (n - 1) + 4 * s
        # Сводка сходится с линейками: кадры «своих» эпизодов = сумма совпадающих пар.
        summary = summarize_neighbours(traj, episodes)
        pairs, _ = frame_counts(traj)
        assert summary.same.total_frames == int(pairs.sum())
        assert summary.same.total_frames + summary.other.total_frames == (n - 1) * (s + 1)
        assert sum(g.total_frames for g in summary.by_label_pair.values()) == (n - 1) * (s + 1)
        assert sum(g.episodes for g in summary.by_label_pair.values()) == len(episodes)
        checked += 1
    assert checked == len(COMPOSITIONS) * 8


def test_episodes_with_odd_ids_and_without_swaps() -> None:
    traj = trajectory(run_queue(ODD_IDS, seed=3))
    assert neighbour_episodes(traj) == neighbour_episodes_naive(traj)
    assert {e.u for e in neighbour_episodes(traj)} <= {c.cell_id for c in ODD_IDS}
    still = trajectory_from([9, 4, 6], "ККС", [])
    assert neighbour_episodes(still) == [Episode(4, 6, 0, 0), Episode(4, 9, 0, 0)]
    summary = summarize_neighbours(still, neighbour_episodes(still))
    assert summary.same.mean_share == 1.0 and summary.other.mean_share == 1.0
