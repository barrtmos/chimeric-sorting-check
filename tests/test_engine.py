"""Проверки движка химерной очереди на Python (этап 3).

Обозначения в строках очереди: Б — пузырёк, В — вставка, С — выбор; число перед буквой —
значение; номер клетки равен её стартовой позиции. Числа генератора для ручного разбора
взяты из SplitMix64, а ходы по ним выведены вручную по правилам из src/cells.py.

Свойства «каждый обмен уменьшает число инверсий», «обменов не больше начального числа
инверсий», «у чистого пузырька и чистой вставки обменов ровно столько, сколько было
инверсий» проверяются здесь, по снимкам, а не внутри расчётного цикла.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.cells import LEFT, RIGHT, Action, Cell, Reason, Rule, attempt
from src.engine import (
    DEFAULT_MAX_ATTEMPTS,
    RunResult,
    Step,
    Stop,
    layout,
    run,
    run_queue,
    run_seed,
)
from src.metrics import inversions
from src.rng import GOLDEN_GAMMA, MASK64, SplitMix64

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION
RULE_BY_LETTER = {"Б": B, "В": I, "С": S}
DEFAULT_LABEL = {B: 0, I: 1, S: 2}


def make(
    spec: str,
    labels: list[int] | None = None,
    pointers: dict[int, int] | None = None,
) -> list[Cell]:
    """Очередь из строки вида '3Б 2В 1С'; номер клетки = стартовая позиция."""
    cells = []
    for i, token in enumerate(spec.split()):
        rule = RULE_BY_LETTER[token[-1]]
        label = DEFAULT_LABEL[rule] if labels is None else labels[i]
        pointer = None if pointers is None else pointers.get(i)
        cells.append(Cell(i, int(token[:-1]), rule, label, pointer))
    return cells


def advanced(state: int, calls: int) -> int:
    """Состояние SplitMix64 после ``calls`` вызовов next_u64 (каждый прибавляет GOLDEN_GAMMA)."""
    return (state + calls * GOLDEN_GAMMA) & MASK64


def draws(step: Step) -> int:
    """Сколько чисел генератора потратила попытка."""
    for k in range(4):
        if advanced(step.rng_before, k) == step.rng_after:
            return k
    raise AssertionError("попытка потратила больше трёх чисел")


def value_of(result: RunResult) -> dict[int, int]:
    return {c.cell_id: c.value for c in result.start}


def snapshot_values(result: RunResult, order: tuple[int, ...]) -> list[int]:
    values = value_of(result)
    return [values[i] for i in order]


def moves(result: RunResult) -> list[tuple]:
    """Ходы без меток: всё, что должно совпасть при смене одних меток."""
    assert result.history is not None
    return [
        (
            s.index, s.rng_before, s.position, s.side, s.result.action, s.result.reason,
            s.result.initiator, s.result.partner, s.result.target, s.rng_after, s.order, s.pointers,
        )
        for s in result.history
    ]


# ---------------------------------------------------------------------------
# Ручная сверка первых попыток
# ---------------------------------------------------------------------------


def test_hand_check_first_attempts_seed_1() -> None:
    # Числа SplitMix64(1): позиция = число % 5, монетка пузырька = число & 1.
    # 0:(0) 1:(бит 1) 2:(0) 3:(0) 4:(1) 5:(бит 0) 6:(0) 7:(3) 8:(бит 0) 9:(0) 10:(2) 11:(0)
    result = run_queue(make("3Б 2В 1С 5Б 4В"), 1, max_attempts=9, record_history=True)
    assert result.history is not None
    got = [
        (s.position, s.side, s.result.action, s.result.reason, s.result.initiator, s.result.partner)
        for s in result.history
    ]
    assert got == [
        (0, RIGHT, Action.SWAP, Reason.OUT_OF_ORDER, 0, 1),     # 3Б вправо: 3 > 2
        (0, None, Action.NONE, Reason.EDGE, 1, None),           # 2В у левого края
        (0, None, Action.NONE, Reason.EDGE, 1, None),
        (1, LEFT, Action.NONE, Reason.IN_ORDER, 0, None),       # 3Б влево: 2 < 3, порядок
        (0, None, Action.NONE, Reason.EDGE, 1, None),
        (3, LEFT, Action.NONE, Reason.IN_ORDER, 3, None),       # 5Б влево: 1 < 5, порядок
        (0, None, Action.NONE, Reason.EDGE, 1, None),
        (2, None, Action.SWAP, Reason.TARGET_BIGGER, 2, 1),     # 1С: под указателем 2 > 1
        (0, None, Action.NONE, Reason.AT_POINTER, 2, None),     # 1С на своём указателе
    ]
    assert [draws(s) for s in result.history] == [2, 1, 1, 2, 1, 2, 1, 1, 1]
    assert result.history[0].order == (1, 0, 2, 3, 4)
    assert result.history[7].order == (2, 0, 1, 3, 4)
    assert result.history[8].pointers == (0, None, None, None, None)
    # Попытки без обмена прогон не останавливают.
    assert (result.attempts, result.swaps, result.stop) == (9, 2, Stop.ATTEMPT_LIMIT)
    assert result.snapshots == [(1, 0, 2, 3, 4), (2, 0, 1, 3, 4)]
    assert result.rng_start == 1
    assert result.rng_final == advanced(1, 12)


def test_sorting_finished_by_last_allowed_attempt() -> None:
    # SplitMix64(7): 0:(2) 1:(4). 1С меняется с 3Б, затем 4В с 5Б — и очередь упорядочена.
    cells = make("3Б 2В 1С 5Б 4В")
    full = run_queue(cells, 7, record_history=True)
    assert (full.attempts, full.swaps, full.stop) == (2, 2, Stop.SORTED)
    assert full.history is not None
    assert [s.position for s in full.history] == [2, 4]
    assert [c.value for c in full.final] == [1, 2, 3, 4, 5]

    on_limit = run_queue(cells, 7, max_attempts=2)
    assert (on_limit.attempts, on_limit.swaps, on_limit.stop) == (2, 2, Stop.SORTED)

    short = run_queue(cells, 7, max_attempts=1)
    assert (short.attempts, short.swaps, short.stop) == (1, 1, Stop.ATTEMPT_LIMIT)


def test_success_on_limit_boundary_in_a_mix() -> None:
    values = list(range(10))
    counts, rules = {0: 5, 1: 5}, {0: B, 1: S}
    full = run_seed(3, values, counts, rules, record_history=True)
    k = full.attempts
    assert full.stop is Stop.SORTED and k > 1

    exact = run_seed(3, values, counts, rules, max_attempts=k, record_history=True)
    assert (exact.attempts, exact.swaps, exact.stop) == (k, full.swaps, Stop.SORTED)
    assert moves(exact) == moves(full)

    cut = run_seed(3, values, counts, rules, max_attempts=k - 1, record_history=True)
    assert (cut.attempts, cut.stop) == (k - 1, Stop.ATTEMPT_LIMIT)
    assert moves(cut) == moves(full)[: k - 1]


# ---------------------------------------------------------------------------
# Воспроизводимость, номера, метки, старт опыта и контроля
# ---------------------------------------------------------------------------


def test_same_seed_same_run() -> None:
    args = (list(range(12)), {0: 4, 1: 4, 2: 4}, {0: B, 1: I, 2: S})
    a = run_seed(11, *args, record_history=True)
    b = run_seed(11, *args, record_history=True)
    assert moves(a) == moves(b)
    assert a.snapshots == b.snapshots
    assert (a.attempts, a.swaps, a.stop, a.rng_final) == (b.attempts, b.swaps, b.stop, b.rng_final)
    assert a.start == b.start and a.final == b.final

    c = run_seed(12, *args)
    assert [x.value for x in c.start] != [x.value for x in a.start]


def test_ids_values_rules_labels_travel_unchanged() -> None:
    result = run_seed(5, list(range(12)), {0: 6, 1: 6}, {0: I, 1: S})
    assert result.stop is Stop.SORTED
    fields = lambda cells: sorted((c.cell_id, c.value, c.rule, c.label) for c in cells)  # noqa: E731
    assert fields(result.final) == fields(result.start)
    assert [c.cell_id for c in result.start] == list(range(12))
    assert [c.value for c in result.final] == sorted(c.value for c in result.start)


def test_run_queue_does_not_touch_input_and_keeps_start_separate() -> None:
    cells = make("3Б 2В 1С 5Б 4В")
    before = [replace(c) for c in cells]
    result = run_queue(cells, 7)
    assert cells == before
    assert list(result.start) == before
    assert all(a is not b for a, b in zip(result.start, result.final))
    assert result.final != before


def test_label_change_does_not_change_moves() -> None:
    spec = "5Б 3С 8В 1Б 7С 2В 6Б 4С"
    reference = run_queue(make(spec), 21, record_history=True)
    for labels in ([0] * 8, [1, 0, 1, 0, 1, 0, 1, 0], [9, 9, 3, 3, 9, 3, 9, 3]):
        other = run_queue(make(spec, labels), 21, record_history=True)
        assert moves(other) == moves(reference)
        # Метки при этом действительно другие и едут со своими клетками.
        assert {c.cell_id: c.label for c in other.final} == dict(enumerate(labels))


def test_experiment_and_control_share_the_start() -> None:
    values, counts = list(range(20)), {0: 10, 1: 10}
    experiment = run_seed(42, values, counts, {0: B, 1: S}, max_attempts=0)
    control = run_seed(42, values, counts, {0: B, 1: B}, max_attempts=0)
    start = lambda r: [(c.cell_id, c.value, c.label) for c in r.start]  # noqa: E731
    assert start(experiment) == start(control)
    assert experiment.rng_start == control.rng_start
    assert {c.rule for c in control.start} == {B}
    assert {c.label: c.rule for c in experiment.start} == {0: B, 1: S}
    assert sorted(c.label for c in experiment.start) == [0] * 10 + [1] * 10


def test_layout_consumption_and_order() -> None:
    # Сначала перемешиваются значения, затем метки; каждое перемешивание тратит N − 1 чисел.
    rng = SplitMix64(9)
    cells = layout(rng, [10, 20, 30, 40], {0: 2, 1: 2}, {0: B, 1: I})
    assert rng.state == advanced(9, 6)

    expected = SplitMix64(9)
    values, labels = [10, 20, 30, 40], [0, 0, 1, 1]
    expected.shuffle(values)
    expected.shuffle(labels)
    assert [c.value for c in cells] == values
    assert [c.label for c in cells] == labels
    assert [c.rule for c in cells] == [{0: B, 1: I}[x] for x in labels]
    assert [c.cell_id for c in cells] == [0, 1, 2, 3]

    result = run_seed(9, [10, 20, 30, 40], {0: 2, 1: 2}, {0: B, 1: I}, max_attempts=0)
    assert result.rng_start == advanced(9, 6)


# ---------------------------------------------------------------------------
# Нулевые обмены, указатель, лимит, расход случайных чисел, снимки
# ---------------------------------------------------------------------------


def test_sorted_start_needs_no_attempts() -> None:
    for spec in ("1Б 2В 3С", "1С 1Б 2В 2С", "7Б"):
        result = run_queue(make(spec), 5, record_history=True)
        assert (result.attempts, result.swaps, result.stop) == (0, 0, Stop.SORTED)
        assert result.snapshots == [] and result.history == []
        assert result.rng_final == result.rng_start == 5


def test_zero_limit_on_unsorted_queue() -> None:
    result = run_queue(make("2Б 1Б"), 5, max_attempts=0)
    assert (result.attempts, result.swaps, result.stop) == (0, 0, Stop.ATTEMPT_LIMIT)
    assert result.rng_final == 5


def test_pointer_moves_are_attempts_not_swaps() -> None:
    pointer_steps = 0
    for seed in range(10):
        result = run_seed(seed, list(range(8)), {0: 4, 1: 4}, {0: B, 1: S}, record_history=True)
        assert result.history is not None and result.snapshots is not None
        assert result.swaps == sum(s.result.action is Action.SWAP for s in result.history)
        assert len(result.snapshots) == result.swaps
        previous = tuple(c.pointer for c in result.start)
        previous_order = tuple(c.cell_id for c in result.start)
        for step in result.history:
            if step.result.action is Action.POINTER:
                pointer_steps += 1
                pos = step.position
                # Сдвинулся только указатель инициатора, ровно на одну позицию; очередь на месте.
                assert step.pointers[pos] == previous[pos] + 1
                assert step.pointers[:pos] + step.pointers[pos + 1:] == previous[:pos] + previous[pos + 1:]
                assert step.order == previous_order
            previous, previous_order = step.pointers, step.order
    assert pointer_steps > 0


def test_random_numbers_per_attempt() -> None:
    edge_coins = 0
    for seed in range(20):
        result = run_seed(seed, list(range(6)), {0: 2, 1: 2, 2: 2}, {0: B, 1: I, 2: S},
                          record_history=True)
        assert result.history is not None
        for step in result.history:
            expected = 2 if step.result.rule is B else 1
            assert draws(step) == expected
            if step.result.reason is Reason.EDGE and step.result.rule is B:
                edge_coins += 1
        if result.history:
            assert result.history[0].rng_before == result.rng_start
            assert result.history[-1].rng_after == result.rng_final
    assert edge_coins > 0  # монетка тратится и при попытке за край


def test_snapshots_follow_swaps_and_flags_do_not_change_the_run() -> None:
    args = (8, list(range(10)), {0: 5, 1: 5}, {0: I, 1: S})
    full = run_seed(*args, record_history=True)
    assert full.history is not None
    assert full.snapshots == [s.order for s in full.history if s.result.action is Action.SWAP]
    assert full.snapshots[0] != tuple(c.cell_id for c in full.start)

    plain = run_seed(*args)
    assert plain.history is None and plain.snapshots == full.snapshots
    bare = run_seed(*args, record_snapshots=False)
    assert bare.snapshots is None and bare.history is None
    for r in (plain, bare):
        assert (r.attempts, r.swaps, r.stop, r.rng_final) == (full.attempts, full.swaps, full.stop, full.rng_final)
        assert r.final == full.final
    assert plain.max_attempts == DEFAULT_MAX_ATTEMPTS


# ---------------------------------------------------------------------------
# Чистые правила и смеси на малых примерах: инверсии
# ---------------------------------------------------------------------------

COMPOSITIONS = {
    "пузырёк": ({0: 9}, {0: B}),
    "вставка": ({0: 9}, {0: I}),
    "выбор": ({0: 9}, {0: S}),
    "пузырёк+вставка": ({0: 5, 1: 4}, {0: B, 1: I}),
    "пузырёк+выбор": ({0: 5, 1: 4}, {0: B, 1: S}),
    "вставка+выбор": ({0: 5, 1: 4}, {0: I, 1: S}),
    "все три": ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}),
    "контроль пузырёк|пузырёк": ({0: 5, 1: 4}, {0: B, 1: B}),
}
VALUE_SETS = {"без повторов": list(range(9)), "с повторами": [1, 1, 1, 2, 2, 2, 3, 3, 3]}


@pytest.mark.parametrize("values_name", VALUE_SETS)
@pytest.mark.parametrize("name", COMPOSITIONS)
def test_every_swap_reduces_inversions(name: str, values_name: str) -> None:
    counts, rules = COMPOSITIONS[name]
    pure_adjacent = set(rules.values()) in ({B}, {I})
    for seed in range(15):
        result = run_seed(seed, VALUE_SETS[values_name], counts, rules)
        assert result.stop is Stop.SORTED
        assert result.snapshots is not None
        start_values = [c.value for c in result.start]
        inv = [inversions(start_values)]
        inv += [inversions(snapshot_values(result, order)) for order in result.snapshots]
        assert all(after < before for before, after in zip(inv, inv[1:])), inv
        assert inv[-1] == 0
        assert result.swaps <= inv[0]
        if pure_adjacent:
            assert result.swaps == inv[0]
        final = [c.value for c in result.final]
        assert final == sorted(final)


# ---------------------------------------------------------------------------
# Проверка входных данных
# ---------------------------------------------------------------------------


def test_queue_input_is_checked() -> None:
    with pytest.raises(ValueError):
        run_queue([], 1)
    with pytest.raises(ValueError):
        run_queue([Cell(0, 1, B, 0), Cell(0, 2, B, 0)], 1)  # повтор номера
    with pytest.raises(ValueError):
        run_queue([Cell(0, 1.5, B, 0)], 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_queue([Cell(0, 1, S, 0, pointer=-1)], 1)
    bad_rule = make("2Б 1Б")
    bad_rule[0].rule = "bubble"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        run_queue(bad_rule, 1)
    stray_pointer = make("2Б 1Б")
    stray_pointer[0].pointer = 0
    with pytest.raises(ValueError):
        run_queue(stray_pointer, 1)
    with pytest.raises(ValueError):
        run_queue(["2Б"], 1)  # type: ignore[list-item]
    for seed in (-1, 2**64, True, 1.0):
        with pytest.raises(ValueError):
            run_queue(make("2Б 1Б"), seed)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_queue(make("2Б 1Б"), 1, max_attempts=-1)


def test_queue_input_requires_selection_invariant() -> None:
    # Указатель правее клетки.
    with pytest.raises(ValueError):
        run_queue(make("1С 5Б", pointers={0: 1}), 1)
    # Левее указателя стоит большее значение.
    with pytest.raises(ValueError):
        run_queue(make("5Б 1С", pointers={1: 1}), 1)
    with pytest.raises(ValueError):
        run_queue(make("1Б 4Б 3Б 2С", pointers={3: 2}), 1)
    # Корректный ненулевой указатель принимается: левее него 1 ≤ 2, и он не правее клетки.
    result = run_queue(make("1Б 3Б 2С", pointers={2: 1}), 1)
    assert result.stop is Stop.SORTED
    assert result.start[2].pointer == 1
    # Указатель ровно на своей позиции тоже корректен.
    assert run_queue(make("1Б 2С", pointers={1: 1}), 1).stop is Stop.SORTED


def test_artificial_states_stay_available_through_attempt() -> None:
    # То же состояние, что run_queue отклоняет, напрямую разбирается правилом клетки.
    cells = make("1С 5Б", pointers={0: 1})
    with pytest.raises(ValueError):
        run_queue(cells, 1)
    r = attempt(cells, 0)
    assert (r.action, r.reason, r.target) == (Action.SWAP, Reason.TARGET_BIGGER, 1)
    assert [c.value for c in cells] == [5, 1]


def test_seed_input_is_checked() -> None:
    with pytest.raises(ValueError):
        run_seed(1, [], {}, {})
    with pytest.raises(ValueError):
        run_seed(1, [1, 2, 3], {0: 2}, {0: B})  # клеток по меткам меньше, чем значений
    with pytest.raises(ValueError):
        run_seed(1, [1, 2], {0: 1, 1: 1}, {0: B})  # нет правила для метки 1
    with pytest.raises(ValueError):
        run_seed(1, [1, 2], {0: 3, 1: -1}, {0: B, 1: B})
    with pytest.raises(ValueError):
        run_seed(1, [1, 2], {0: 2}, {0: "bubble"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        run_seed(1, [1, 2.0], {0: 2}, {0: B})  # type: ignore[list-item]
    with pytest.raises(ValueError):
        run_seed(2**64, [1, 2], {0: 2}, {0: B})
    # Метка без клеток правила не требует.
    assert run_seed(1, [2, 1], {0: 2, 1: 0}, {0: B}).stop is Stop.SORTED


def test_low_level_run_checks_the_queue_too() -> None:
    with pytest.raises(ValueError):
        run(make("1С 5Б", pointers={0: 1}), SplitMix64(1))
    with pytest.raises(ValueError):
        run([Cell(0, 1, B, 0), Cell(0, 2, B, 0)], SplitMix64(1))
    with pytest.raises(ValueError):
        run(make("2Б 1Б"), SplitMix64(1), max_attempts=-1)


def test_run_accepts_prepared_queue_and_generator() -> None:
    # Низкоуровневый вход: очередь и генератор переданы явно, как при старте по seed.
    rng = SplitMix64(4)
    cells = layout(rng, list(range(6)), {0: 3, 1: 3}, {0: B, 1: I})
    direct = run(cells, rng, seed=4, record_history=True)
    via_seed = run_seed(4, list(range(6)), {0: 3, 1: 3}, {0: B, 1: I}, record_history=True)
    assert moves(direct) == moves(via_seed)
