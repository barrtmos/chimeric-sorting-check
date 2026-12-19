"""Общие проверки входных данных для эталона (src/engine.py) и близнеца (src/engine_fast.py).

Здесь только проверки: правила клеток, цикл попыток и остановка в каждой реализации свои.
Все функции при ошибке бросают ``ValueError`` с понятным сообщением.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.cells import Cell, Rule
from src.rng import MASK64


def check_int(name: str, x: object) -> None:
    """Целое число Python (bool не считается)."""
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{name} должно быть целым числом, получено {x!r}")


def check_seed(seed: object) -> None:
    """Номер расклада: целое от 0 до 2**64 − 1."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MASK64:
        raise ValueError(f"seed должен быть целым от 0 до 2**64 - 1, получено {seed!r}")


def check_rng_state(state: object) -> None:
    """Состояние SplitMix64: целое от 0 до 2**64 − 1."""
    if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state <= MASK64:
        raise ValueError(f"состояние ГСЧ должно быть целым от 0 до 2**64 - 1, получено {state!r}")


def check_non_negative(name: str, x: object) -> None:
    """Неотрицательное целое (лимит попыток, ёмкость истории)."""
    check_int(name, x)
    assert isinstance(x, int)
    if x < 0:
        raise ValueError(f"{name} не может быть отрицательным, получено {x}")


def check_queue(cells: Sequence[Cell]) -> None:
    """Проверка очереди: непустая, номера различны, поля корректны.

    Для «выбора» проверяется инвариант корректного состояния: ``0 <= pointer <= позиция``,
    и все значения левее указателя не больше значения клетки. Обычный прогон из такого
    состояния его не нарушит (доказано в задании 02). Искусственные состояния для
    исследования механики разбираются напрямую через ``cells.attempt()``.
    """
    if len(cells) == 0:
        raise ValueError("очередь пуста")
    seen: set[int] = set()
    for cell in cells:
        if not isinstance(cell, Cell):
            raise ValueError(f"в очереди не клетка: {cell!r}")
        check_int("номер клетки", cell.cell_id)
        check_int("значение клетки", cell.value)
        check_int("метка клетки", cell.label)
        if not isinstance(cell.rule, Rule):
            raise ValueError(f"неизвестный алготип: {cell.rule!r}")
        if cell.cell_id in seen:
            raise ValueError(f"номер клетки {cell.cell_id} повторяется")
        seen.add(cell.cell_id)
        if cell.rule is Rule.SELECTION:
            check_int("указатель", cell.pointer)
            assert cell.pointer is not None
            if cell.pointer < 0:
                raise ValueError(f"указатель клетки {cell.cell_id} отрицательный")
        elif cell.pointer is not None:
            raise ValueError(f"у клетки {cell.cell_id} не «выбора» есть указатель")
    for position, cell in enumerate(cells):
        if cell.rule is not Rule.SELECTION:
            continue
        assert cell.pointer is not None
        if cell.pointer > position:
            raise ValueError(
                f"указатель клетки {cell.cell_id} ({cell.pointer}) правее её позиции {position}"
            )
        for j in range(cell.pointer):
            if cells[j].value > cell.value:
                raise ValueError(
                    f"левее указателя клетки {cell.cell_id} стоит большее значение "
                    f"{cells[j].value} > {cell.value} (позиция {j})"
                )
