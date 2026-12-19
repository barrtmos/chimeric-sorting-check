"""Проверки правил одной клетки (этап 2): пузырёк, вставка, выбор.

Ожидания заданы вручную. Обозначения в строках очереди: Б — пузырёк, В — вставка,
С — выбор; число перед буквой — значение. Номер клетки (cell_id) равен её стартовой
позиции. Позиции считаются с 0.

Отдельно проверяется инвариант указателя «выбора» (по возрастанию, без заморозок):
указатель не правее клетки, и все значения строго левее указателя не больше значения
клетки. Искусственные состояния (указатель задан вручную) отделены от достижимых.
"""

from __future__ import annotations

from itertools import permutations, product

import pytest

from src.cells import LEFT, RIGHT, Action, Attempt, Cell, Reason, Rule, attempt
from src.metrics import inversions

LETTER = {Rule.BUBBLE: "Б", Rule.INSERTION: "В", Rule.SELECTION: "С"}
RULE_BY_LETTER = {letter: rule for rule, letter in LETTER.items()}
DEFAULT_LABEL = {Rule.BUBBLE: 0, Rule.INSERTION: 1, Rule.SELECTION: 2}


def make(
    spec: str,
    labels: list[int] | None = None,
    pointers: dict[int, int] | None = None,
) -> list[Cell]:
    """Очередь из строки вида '3Б 2В 1С'. ``pointers`` — искусственные указатели по позициям."""
    cells = []
    for i, token in enumerate(spec.split()):
        rule = RULE_BY_LETTER[token[-1]]
        label = DEFAULT_LABEL[rule] if labels is None else labels[i]
        pointer = None if pointers is None else pointers.get(i)
        cells.append(Cell(i, int(token[:-1]), rule, label, pointer))
    return cells


def show(cells: list[Cell]) -> str:
    return " ".join(f"{c.value}{LETTER[c.rule]}" for c in cells)


def ids(cells: list[Cell]) -> list[int]:
    return [c.cell_id for c in cells]


def brief(r: Attempt) -> tuple:
    """Главное в отчёте о попытке: действие, причина, инициатор, партнёр, откуда, куда смотрел."""
    return (r.action, r.reason, r.initiator, r.partner, r.position, r.target)


def invariant_ok(cells: list[Cell]) -> bool:
    """Инвариант «выбора»: указатель ≤ позиции, левее указателя нет значений больше своего."""
    for position, cell in enumerate(cells):
        if cell.rule is not Rule.SELECTION:
            continue
        assert cell.pointer is not None
        if not 0 <= cell.pointer <= position:
            return False
        if any(cells[j].value > cell.value for j in range(cell.pointer)):
            return False
    return True


# ---------------------------------------------------------------------------
# Пример из задания 02 (сверен вручную до написания теста)
# ---------------------------------------------------------------------------


def test_hand_example() -> None:
    cells = make("3Б 2В 1С 5Б 4В")
    assert ids(cells) == [0, 1, 2, 3, 4]

    # 4В: слева есть беспорядок (3 > 2) — без обмена.
    r = attempt(cells, 4)
    assert brief(r) == (Action.NONE, Reason.PREFIX_UNSORTED, 4, None, 4, None)
    assert show(cells) == "3Б 2В 1С 5Б 4В"

    # 2В: префикс [3] упорядочен, сосед 3 > 2 — обмен.
    r = attempt(cells, 1)
    assert brief(r) == (Action.SWAP, Reason.OUT_OF_ORDER, 1, 0, 1, 0)
    assert show(cells) == "2В 3Б 1С 5Б 4В"

    # 1С: указатель 0, там 2 > 1 — обмен через очередь, указатель остаётся 0.
    r = attempt(cells, 2)
    assert brief(r) == (Action.SWAP, Reason.TARGET_BIGGER, 2, 1, 2, 0)
    assert (r.pointer_before, r.pointer_after) == (0, 0)
    assert show(cells) == "1С 3Б 2В 5Б 4В"

    # 3Б вправо: справа 2 < 3 — обмен.
    r = attempt(cells, 1, RIGHT)
    assert brief(r) == (Action.SWAP, Reason.OUT_OF_ORDER, 0, 1, 1, 2)
    assert show(cells) == "1С 2В 3Б 5Б 4В"

    # 4В: префикс [1, 2, 3, 5] упорядочен, сосед 5 > 4 — обмен.
    r = attempt(cells, 4)
    assert brief(r) == (Action.SWAP, Reason.OUT_OF_ORDER, 4, 3, 4, 3)
    assert show(cells) == "1С 2В 3Б 4В 5Б"
    assert ids(cells) == [2, 1, 0, 4, 3]

    # 1С стоит на своём указателе — ничего.
    r = attempt(cells, 0)
    assert brief(r) == (Action.NONE, Reason.AT_POINTER, 2, None, 0, 0)
    assert (r.pointer_before, r.pointer_after) == (0, 0)


# ---------------------------------------------------------------------------
# Пузырёк
# ---------------------------------------------------------------------------


def test_bubble_swaps_with_out_of_order_neighbour() -> None:
    cells = make("2Б 1Б")
    assert brief(attempt(cells, 0, RIGHT)) == (Action.SWAP, Reason.OUT_OF_ORDER, 0, 1, 0, 1)
    assert show(cells) == "1Б 2Б"

    cells = make("2Б 1Б")
    assert brief(attempt(cells, 1, LEFT)) == (Action.SWAP, Reason.OUT_OF_ORDER, 1, 0, 1, 0)
    assert show(cells) == "1Б 2Б"


def test_bubble_in_order_neighbour() -> None:
    cells = make("1Б 2Б")
    assert brief(attempt(cells, 0, RIGHT)) == (Action.NONE, Reason.IN_ORDER, 0, None, 0, 1)
    assert brief(attempt(cells, 1, LEFT)) == (Action.NONE, Reason.IN_ORDER, 1, None, 1, 0)
    assert show(cells) == "1Б 2Б"


def test_bubble_edge_has_no_second_try() -> None:
    # С другой стороны беспорядок, но попытка к краю просто пропадает.
    cells = make("2Б 1Б")
    assert brief(attempt(cells, 0, LEFT)) == (Action.NONE, Reason.EDGE, 0, None, 0, None)
    assert brief(attempt(cells, 1, RIGHT)) == (Action.NONE, Reason.EDGE, 1, None, 1, None)
    assert show(cells) == "2Б 1Б"


def test_side_argument_is_checked() -> None:
    with pytest.raises(ValueError):
        attempt(make("2Б 1Б"), 0)
    with pytest.raises(ValueError):
        attempt(make("2Б 1В"), 1, LEFT)
    with pytest.raises(ValueError):
        attempt(make("2Б 1С"), 1, RIGHT)
    with pytest.raises(IndexError):
        attempt(make("2Б 1Б"), 2, LEFT)


# ---------------------------------------------------------------------------
# Равные значения
# ---------------------------------------------------------------------------


def test_equal_values_are_not_swapped() -> None:
    cells = make("2Б 2Б")
    assert attempt(cells, 0, RIGHT).reason is Reason.IN_ORDER
    assert attempt(cells, 1, LEFT).reason is Reason.IN_ORDER
    assert ids(cells) == [0, 1]

    cells = make("2Б 2В")
    assert brief(attempt(cells, 1)) == (Action.NONE, Reason.IN_ORDER, 1, None, 1, 0)
    assert ids(cells) == [0, 1]


def test_selection_passes_foreign_equal_value() -> None:
    cells = make("2Б 2С")
    r = attempt(cells, 1)
    assert brief(r) == (Action.POINTER, Reason.TARGET_NOT_BIGGER, 1, None, 1, 0)
    assert (r.pointer_before, r.pointer_after) == (0, 1)
    assert attempt(cells, 1).reason is Reason.AT_POINTER
    assert show(cells) == "2Б 2С"


def test_insertion_prefix_with_ties_is_sorted() -> None:
    cells = make("1Б 1Б 3Б 2В")
    assert brief(attempt(cells, 3)) == (Action.SWAP, Reason.OUT_OF_ORDER, 3, 2, 3, 2)
    assert show(cells) == "1Б 1Б 2В 3Б"


# ---------------------------------------------------------------------------
# Вставка
# ---------------------------------------------------------------------------


def test_insertion_left_edge() -> None:
    cells = make("1В 2Б")
    assert brief(attempt(cells, 0)) == (Action.NONE, Reason.EDGE, 0, None, 0, None)


def test_insertion_blocked_by_distant_pair() -> None:
    # Сосед 4 > 0, но пара (2, 1) в самом начале блокирует вставку.
    cells = make("2Б 1Б 3Б 4Б 0В")
    assert brief(attempt(cells, 4)) == (Action.NONE, Reason.PREFIX_UNSORTED, 4, None, 4, None)
    assert show(cells) == "2Б 1Б 3Б 4Б 0В"

    # Та же очередь без далёкой пары — обмен.
    cells = make("1Б 2Б 3Б 4Б 0В")
    assert brief(attempt(cells, 4)) == (Action.SWAP, Reason.OUT_OF_ORDER, 4, 3, 4, 3)
    assert show(cells) == "1Б 2Б 3Б 0В 4Б"


# ---------------------------------------------------------------------------
# Выбор
# ---------------------------------------------------------------------------


def test_selection_pointer_stops_on_itself() -> None:
    cells = make("1Б 2С")
    r = attempt(cells, 1)
    assert brief(r) == (Action.POINTER, Reason.TARGET_NOT_BIGGER, 1, None, 1, 0)
    assert (r.pointer_before, r.pointer_after) == (0, 1)
    for _ in range(3):
        r = attempt(cells, 1)
        assert brief(r) == (Action.NONE, Reason.AT_POINTER, 1, None, 1, 1)
        assert (r.pointer_before, r.pointer_after) == (1, 1)
    assert show(cells) == "1Б 2С"


def test_selection_pointer_not_reset_after_foreign_swap() -> None:
    cells = make("1Б 2Б 5С 3Б")
    assert attempt(cells, 2).pointer_after == 1
    assert attempt(cells, 2).pointer_after == 2
    assert attempt(cells, 2).reason is Reason.AT_POINTER

    # Пузырёк 3 справа меняется с 5С: «выбор» уходит вправо, указатель остаётся 2.
    r = attempt(cells, 3, LEFT)
    assert brief(r) == (Action.SWAP, Reason.OUT_OF_ORDER, 3, 2, 3, 2)
    assert show(cells) == "1Б 2Б 3Б 5С"
    assert cells[3].cell_id == 2 and cells[3].pointer == 2

    # Дальше указатель идёт с того же места: 3 ≤ 5 — сдвиг, затем стоит на себе.
    r = attempt(cells, 3)
    assert brief(r) == (Action.POINTER, Reason.TARGET_NOT_BIGGER, 2, None, 3, 2)
    assert (r.pointer_before, r.pointer_after) == (2, 3)
    assert attempt(cells, 3).reason is Reason.AT_POINTER


def test_attributes_travel_with_cell() -> None:
    cells = make("3Б 1С", labels=[7, 9])
    bubble, selection = cells
    attempt(cells, 1)
    assert cells[0] is selection and cells[1] is bubble
    assert (selection.cell_id, selection.value, selection.rule, selection.label, selection.pointer) == (
        1, 1, Rule.SELECTION, 9, 0,
    )
    assert (bubble.cell_id, bubble.value, bubble.rule, bubble.label, bubble.pointer) == (
        0, 3, Rule.BUBBLE, 7, None,
    )


def test_displaced_selection_keeps_its_pointer() -> None:
    cells = make("5С 2С")
    first, second = cells
    r = attempt(cells, 1)
    assert brief(r) == (Action.SWAP, Reason.TARGET_BIGGER, 1, 0, 1, 0)
    assert cells == [second, first]
    assert first.pointer == 0 and second.pointer == 0


def test_only_selection_has_pointer() -> None:
    with pytest.raises(ValueError):
        Cell(0, 1, Rule.BUBBLE, 0, pointer=0)
    with pytest.raises(ValueError):
        Cell(0, 1, Rule.INSERTION, 0, pointer=0)
    assert Cell(0, 1, Rule.SELECTION, 0).pointer == 0


def test_unknown_algotype_is_rejected() -> None:
    for bad in ("bubble", "Б", 0, None):
        with pytest.raises(ValueError):
            Cell(0, 1, bad, 0)  # type: ignore[arg-type]
    # Подмена правила у уже созданной клетки тоже не проходит молча.
    cells = make("2Б 1Б")
    cells[0].rule = "bubble"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        attempt(cells, 0, RIGHT)
    cells = make("2В 1С")
    cells[1].rule = "selection"  # type: ignore[assignment]
    with pytest.raises(ValueError):
        attempt(cells, 1)


def test_invariant_check_rejects_negative_pointer() -> None:
    # Искусственный отрицательный указатель: проверка инварианта его не пропускает,
    # а правило не уходит в отрицательный индекс списка.
    cells = make("1Б 2С", pointers={1: -1})
    assert not invariant_ok(cells)
    r = attempt(cells, 1)
    assert brief(r) == (Action.NONE, Reason.POINTER_OUTSIDE, 1, None, 1, None)
    assert show(cells) == "1Б 2С"


# ---------------------------------------------------------------------------
# Метка цвета не влияет на решения
# ---------------------------------------------------------------------------


def _run_script(labels: list[int] | None) -> tuple[list[tuple], list[int]]:
    cells = make("3Б 2В 1С 5Б 4В", labels=labels)
    log = []
    for k in range(60):
        position = (7 * k + 3) % 5
        side = LEFT if k % 2 else RIGHT
        if cells[position].rule is not Rule.BUBBLE:
            side = None
        r = attempt(cells, position, side)
        log.append(brief(r) + (r.pointer_before, r.pointer_after))
    return log, ids(cells)


def test_label_does_not_affect_decisions() -> None:
    reference = _run_script(None)
    for labels in ([0, 0, 0, 0, 0], [1, 0, 1, 0, 1], [5, 5, 2, 9, 2], [2, 1, 0, 1, 0]):
        assert _run_script(labels) == reference


# ---------------------------------------------------------------------------
# Инвариант указателя «выбора»: искусственные состояния
# ---------------------------------------------------------------------------


def test_artificial_pointer_right_swaps_against_order() -> None:
    # Указатель правее клетки задан вручную. Логика авторов меняет 1С с большим 5 справа.
    cells = make("1С 5Б", pointers={0: 1})
    assert not invariant_ok(cells)
    assert inversions([c.value for c in cells]) == 0
    r = attempt(cells, 0)
    assert brief(r) == (Action.SWAP, Reason.TARGET_BIGGER, 0, 1, 0, 1)
    assert show(cells) == "5Б 1С"
    assert inversions([c.value for c in cells]) == 1


def test_artificial_pointer_right_runs_off_the_edge() -> None:
    cells = make("1С 0Б", pointers={0: 1})
    r = attempt(cells, 0)
    assert brief(r) == (Action.POINTER, Reason.TARGET_NOT_BIGGER, 0, None, 0, 1)
    assert (r.pointer_before, r.pointer_after) == (1, 2)
    r = attempt(cells, 0)
    assert brief(r) == (Action.NONE, Reason.POINTER_OUTSIDE, 0, None, 0, None)
    assert (r.pointer_before, r.pointer_after) == (2, 2)
    assert show(cells) == "1С 0Б"


def test_artificial_bigger_value_left_of_pointer_leads_to_backward_move() -> None:
    # Нарушена вторая часть инварианта: 5 > 1 стоит левее указателя 1С.
    cells = make("5Б 1С", pointers={1: 1})
    assert not invariant_ok(cells)
    # Пузырёк 5 меняется с 1С вправо — теперь указатель правее клетки.
    attempt(cells, 0, RIGHT)
    assert show(cells) == "1С 5Б" and cells[0].pointer == 1
    # И «выбор» делает ход против порядка.
    r = attempt(cells, 0)
    assert brief(r) == (Action.SWAP, Reason.TARGET_BIGGER, 1, 0, 0, 1)
    assert show(cells) == "5Б 1С"


# ---------------------------------------------------------------------------
# Инвариант указателя «выбора»: все достижимые состояния малых очередей
# ---------------------------------------------------------------------------


def _clone(cells: list[Cell]) -> list[Cell]:
    return [Cell(c.cell_id, c.value, c.rule, c.label, c.pointer) for c in cells]


def _key(cells: list[Cell]) -> tuple:
    # Номер и метка на решения не влияют, поэтому состояние — значение, правило, указатель.
    return tuple((c.value, c.rule, c.pointer) for c in cells)


def _all_attempts(cells: list[Cell]):
    for position, cell in enumerate(cells):
        if cell.rule is Rule.BUBBLE:
            yield position, LEFT
            yield position, RIGHT
        else:
            yield position, None


def _explore(starts: list[list[Cell]], seen: set) -> dict[str, int]:
    """Обходит все состояния, достижимые из стартов любой очерёдностью попыток.

    В каждом состоянии проверяет инвариант; у каждого обмена «выбора» — что он идёт
    влево и уменьшает число перепутанных пар.
    """
    stats = {"states": 0, "selection_swaps": 0, "pointer_moves": 0}
    stack = []
    for start in starts:
        assert invariant_ok(start), show(start)
        key = _key(start)
        if key not in seen:
            seen.add(key)
            stack.append(start)
    while stack:
        cells = stack.pop()
        stats["states"] += 1
        for position, side in _all_attempts(cells):
            nxt = _clone(cells)
            before = inversions([c.value for c in nxt])
            r = attempt(nxt, position, side)
            assert r.reason is not Reason.POINTER_OUTSIDE, (show(cells), position)
            if r.rule is Rule.SELECTION and r.action is Action.SWAP:
                stats["selection_swaps"] += 1
                assert r.target is not None and r.target < r.position, (show(cells), position)
                assert inversions([c.value for c in nxt]) < before, (show(cells), position)
            if r.action is Action.POINTER:
                stats["pointer_moves"] += 1
            assert invariant_ok(nxt), (show(cells), position, side, show(nxt))
            key = _key(nxt)
            if key not in seen:
                seen.add(key)
                stack.append(nxt)
    return stats


def _starts(values: list[int]) -> list[list[Cell]]:
    """Все корректные стартовые раскладки: любые перестановки значений и любые правила."""
    n = len(values)
    starts = []
    for order in sorted(set(permutations(values))):
        for rules in product(Rule, repeat=n):
            starts.append([Cell(i, order[i], rules[i], DEFAULT_LABEL[rules[i]]) for i in range(n)])
    return starts


@pytest.mark.parametrize(
    "values",
    [
        [1, 2],
        [1, 2, 3],
        [1, 2, 3, 4],
        [1, 1, 2],
        [1, 1, 2, 2],
        [1, 1, 1, 2],
        [2, 2, 2, 2],
    ],
)
def test_invariant_holds_in_every_reachable_state(values: list[int]) -> None:
    stats = _explore(_starts(values), set())
    # Проверка не пустая: были и сдвиги указателя, и обмены «выбора» (кроме очереди из равных).
    assert stats["states"] >= len(_starts(values))
    assert stats["pointer_moves"] > 0
    if len(set(values)) > 1:
        assert stats["selection_swaps"] > 0


def test_invariant_holds_from_hand_example_start() -> None:
    stats = _explore([make("3Б 2В 1С 5Б 4В")], set())
    assert stats["selection_swaps"] > 0


@pytest.mark.parametrize("letters", ["БВСБВ", "СБССВ"])
def test_invariant_holds_for_all_orders_of_five(letters: str) -> None:
    # N = 5: все 120 перестановок значений при фиксированном наборе правил
    # (правила примера и набор с тремя клетками «выбора»).
    starts = [
        make(" ".join(f"{v}{letter}" for v, letter in zip(order, letters)))
        for order in permutations([1, 2, 3, 4, 5])
    ]
    stats = _explore(starts, set())
    assert stats["selection_swaps"] > 0
    assert stats["pointer_moves"] > 0


def test_sorted_queue_is_never_broken() -> None:
    # Из упорядоченной очереди при любых правилах и любой очерёдности обменов нет.
    for rules in product(Rule, repeat=4):
        cells = [Cell(i, i + 1, rules[i], 0) for i in range(4)]
        seen: set = set()
        stack = [cells]
        seen.add(_key(cells))
        while stack:
            state = stack.pop()
            for position, side in _all_attempts(state):
                nxt = _clone(state)
                assert attempt(nxt, position, side).action is not Action.SWAP
                key = _key(nxt)
                if key not in seen:
                    seen.add(key)
                    stack.append(nxt)
