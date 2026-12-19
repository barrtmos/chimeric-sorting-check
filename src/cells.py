"""Правила трёх алготипов химерной очереди: одна попытка одной клетки.

Написано с нуля по поведению официального кода авторов (cell_research, коммит 1fd2bd5,
modules/multithread: BubbleSortCell, InsertionSortCell, SelectionSortCell). Логика авторов
воспроизводится как есть, без исправлений и упрощений. Пока только сортировка по
возрастанию, без заморозок, без планировщика.

Очередь — список ``cells``: индекс равен позиции, позиции считаются с 0. Обмен переставляет
сами объекты ``Cell``, поэтому постоянный номер, значение, правило, метка и указатель
«выбора» движутся вместе с клеткой.

Правило (``rule``) — настоящий алготип, только оно влияет на решения. Метка (``label``) —
цвет группы для подсчёта кучек; правила её не читают. Так контроль «одно правило под
двумя метками» строится без подмены алготипа.

Правила одной попытки:

* Пузырёк смотрит на одного соседа с заданной стороны. Слева — обмен, если сосед строго
  больше; справа — если строго меньше. На краю попытка пропадает, второй стороны нет.
* Вставка смотрит только влево. Сначала проверяет, что весь префикс слева от неё
  упорядочен (равные соседи порядок не нарушают); если нет — ничего не делает.
  Затем меняется с левым соседом, если он строго больше.
* Выбор проверяет одну позицию — свой указатель. Если указатель на её собственной
  позиции — ничего. Если под указателем меньшее или равное значение — указатель
  сдвигается вправо на одну позицию. Если строго большее — обмен с хозяином этой
  позиции (через всю очередь). Указатель стартует с левого края и никогда не
  сбрасывается, в том числе после чужого обмена.

Отличие от записи у авторов, на поведение не влияющее: проверка префикса у вставки
сравнивает соседние пары, а у авторов начинается с «предыдущего» значения −1. Для
неотрицательных значений результат одинаков.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Rule(Enum):
    """Алготип клетки."""

    BUBBLE = "bubble"
    INSERTION = "insertion"
    SELECTION = "selection"


LEFT = -1
"""Сторона попытки пузырька: левый сосед."""

RIGHT = 1
"""Сторона попытки пузырька: правый сосед."""


@dataclass(slots=True)
class Cell:
    """Клетка очереди.

    ``pointer`` есть только у «выбора»; по умолчанию 0 (левый край). Явно заданный
    указатель допускается для искусственных состояний в тестах.
    """

    cell_id: int
    value: int
    rule: Rule
    label: int
    pointer: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rule, Rule):
            raise ValueError(f"неизвестный алготип: {self.rule!r}")
        if self.rule is Rule.SELECTION:
            if self.pointer is None:
                self.pointer = 0
        elif self.pointer is not None:
            raise ValueError("указатель бывает только у клетки «выбора»")


class Action(Enum):
    """Что произошло за попытку."""

    SWAP = "swap"          # обмен двух клеток
    POINTER = "pointer"    # сдвиг указателя «выбора» без обмена
    NONE = "none"          # ничего


class Reason(Enum):
    """Почему клетка поступила именно так."""

    OUT_OF_ORDER = "out_of_order"            # пузырёк/вставка: сосед строго не в порядке → обмен
    TARGET_BIGGER = "target_bigger"          # выбор: под указателем строго большее → обмен
    TARGET_NOT_BIGGER = "target_not_bigger"  # выбор: под указателем меньшее или равное → указатель +1
    EDGE = "edge"                            # пузырёк/вставка: соседа с этой стороны нет
    IN_ORDER = "in_order"                    # пузырёк/вставка: сосед в порядке или равен
    PREFIX_UNSORTED = "prefix_unsorted"      # вставка: слева есть беспорядок
    AT_POINTER = "at_pointer"                # выбор: указатель на собственной позиции
    POINTER_OUTSIDE = "pointer_outside"      # выбор: указатель за пределами очереди


@dataclass(frozen=True, slots=True)
class Attempt:
    """Отчёт об одной попытке.

    ``position`` — позиция инициатора до попытки. ``target`` — позиция, которую клетка
    проверяла (сосед или указатель); ``None``, если проверять было нечего (край, вставка
    заблокирована, указатель за пределами очереди). ``partner`` — номер второго участника
    обмена. ``pointer_before`` и ``pointer_after`` заполнены только у «выбора».
    """

    initiator: int
    rule: Rule
    position: int
    target: int | None
    action: Action
    reason: Reason
    partner: int | None
    pointer_before: int | None
    pointer_after: int | None


def attempt(cells: list[Cell], position: int, side: int | None = None) -> Attempt:
    """Одна попытка клетки, стоящей на ``position``. Очередь меняется на месте.

    ``side`` (``LEFT`` или ``RIGHT``) обязателен для пузырька и запрещён для остальных.
    """
    if not 0 <= position < len(cells):
        raise IndexError(f"позиция {position} вне очереди длины {len(cells)}")
    cell = cells[position]
    if not isinstance(cell.rule, Rule):
        raise ValueError(f"неизвестный алготип: {cell.rule!r}")
    if cell.rule is Rule.BUBBLE:
        if side not in (LEFT, RIGHT):
            raise ValueError("для пузырька сторона задаётся явно: LEFT или RIGHT")
        return _bubble(cells, position, side)
    if side is not None:
        raise ValueError("сторона задаётся только для пузырька")
    if cell.rule is Rule.INSERTION:
        return _insertion(cells, position)
    return _selection(cells, position)


def _swap(cells: list[Cell], i: int, j: int) -> None:
    cells[i], cells[j] = cells[j], cells[i]


def _report(
    cell: Cell,
    position: int,
    target: int | None,
    action: Action,
    reason: Reason,
    partner: int | None = None,
    pointer_before: int | None = None,
) -> Attempt:
    return Attempt(
        initiator=cell.cell_id,
        rule=cell.rule,
        position=position,
        target=target,
        action=action,
        reason=reason,
        partner=partner,
        pointer_before=pointer_before,
        pointer_after=cell.pointer,
    )


def _bubble(cells: list[Cell], position: int, side: int) -> Attempt:
    cell = cells[position]
    target = position + side
    if not 0 <= target < len(cells):
        return _report(cell, position, None, Action.NONE, Reason.EDGE)
    other = cells[target]
    if side == RIGHT:
        out_of_order = cell.value > other.value
    else:
        out_of_order = cell.value < other.value
    if not out_of_order:
        return _report(cell, position, target, Action.NONE, Reason.IN_ORDER)
    _swap(cells, position, target)
    return _report(cell, position, target, Action.SWAP, Reason.OUT_OF_ORDER, partner=other.cell_id)


def _prefix_sorted(cells: list[Cell], end: int) -> bool:
    """Упорядочены ли по неубыванию позиции 0 … end−1."""
    for i in range(1, end):
        if cells[i].value < cells[i - 1].value:
            return False
    return True


def _insertion(cells: list[Cell], position: int) -> Attempt:
    cell = cells[position]
    if not _prefix_sorted(cells, position):
        return _report(cell, position, None, Action.NONE, Reason.PREFIX_UNSORTED)
    if position == 0:
        return _report(cell, position, None, Action.NONE, Reason.EDGE)
    target = position - 1
    other = cells[target]
    if not cell.value < other.value:
        return _report(cell, position, target, Action.NONE, Reason.IN_ORDER)
    _swap(cells, position, target)
    return _report(cell, position, target, Action.SWAP, Reason.OUT_OF_ORDER, partner=other.cell_id)


def _selection(cells: list[Cell], position: int) -> Attempt:
    cell = cells[position]
    pointer = cell.pointer
    assert pointer is not None
    if pointer == position:
        return _report(cell, position, pointer, Action.NONE, Reason.AT_POINTER, pointer_before=pointer)
    if not 0 <= pointer < len(cells):
        return _report(cell, position, None, Action.NONE, Reason.POINTER_OUTSIDE, pointer_before=pointer)
    other = cells[pointer]
    if cell.value >= other.value:
        cell.pointer = pointer + 1
        return _report(
            cell, position, pointer, Action.POINTER, Reason.TARGET_NOT_BIGGER, pointer_before=pointer
        )
    _swap(cells, position, pointer)
    return _report(
        cell,
        position,
        pointer,
        Action.SWAP,
        Reason.TARGET_BIGGER,
        partner=other.cell_id,
        pointer_before=pointer,
    )
