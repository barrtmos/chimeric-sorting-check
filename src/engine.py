"""Движок химерной очереди на чистом Python: от одного хода к целому прогону.

Эталонная версия: правила клеток берутся из ``src/cells.py``, случайность — только из
``SplitMix64`` (``src/rng.py``). Любой прогон полностью восстанавливается по номеру
расклада (seed) или по явной очереди и seed.

Основной режим расписания: на каждой попытке равновероятно выбирается одна клетка, и она
делает одну попытку по своему правилу. Это модель очерёдности, а не воспроизведение потоков
авторов. Режим «серий» (клетка ходит, пока может) — для проверки гипотезы 1, позже.

Расход случайных чисел (фиксирован, от него зависит сверка с Numba):

* Старт по seed. Один генератор ``SplitMix64(seed)``. Сначала перемешивается список
  значений в том порядке, в каком он передан. Затем перемешивается список меток:
  метки по возрастанию, каждая повторена столько раз, сколько клеток с ней. Клетка на
  позиции i получает номер i, i-е значение, i-ю метку и правило этой метки. Раскладка не
  зависит от правил, поэтому опыт и контроль с одним seed стартуют одинаково.
* Ходы. Тот же генератор продолжает работу после раскладки (для явной очереди —
  ``SplitMix64(seed)`` с самого начала). Каждая попытка: ``rand_below(N)`` — позиция
  клетки (равновероятный выбор позиции равносилен выбору клетки). Если там пузырёк —
  ещё ``rand_bit()``: 1 — вправо, 0 — влево. Монетка тратится и тогда, когда сторона
  смотрит за край. Вставка и выбор других чисел не тратят.

Остановка: порядок (неубывание, равные допустимы) проверяется на старте и после каждого
обмена. Прогон заканчивается, как только очередь упорядочена, или когда исчерпан лимит
попыток. Если последний разрешённый ход завершает сортировку, причина — «упорядочена».
Попытка без обмена прогон не останавливает.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum

from src.cells import LEFT, RIGHT, Action, Attempt, Cell, Rule, attempt
from src.rng import MASK64, SplitMix64

DEFAULT_MAX_ATTEMPTS = 10_000_000
"""Лимит попыток по умолчанию (предложение из задания 01; для N = 100 с большим запасом)."""


class Stop(Enum):
    """Причина завершения прогона."""

    SORTED = "sorted"                # очередь упорядочена
    ATTEMPT_LIMIT = "attempt_limit"  # исчерпан лимит попыток


@dataclass(frozen=True, slots=True)
class Step:
    """Подробная запись одной попытки (только при ``record_history=True``)."""

    index: int                         # номер попытки, с 1
    rng_before: int                    # состояние ГСЧ перед выбором клетки
    position: int                      # выбранная позиция
    side: int | None                   # сторона пузырька, иначе None
    result: Attempt                    # отчёт правила о попытке
    rng_after: int                     # состояние ГСЧ после попытки
    order: tuple[int, ...]             # номера клеток по позициям после попытки
    pointers: tuple[int | None, ...]   # указатели по позициям после попытки


@dataclass(slots=True)
class RunResult:
    """Итог прогона.

    ``start`` — копия стартовой очереди, отдельно от снимков. ``snapshots`` — порядок
    номеров клеток после каждого обмена (старт туда не входит); значение, правило и метка
    клетки по номеру не меняются, их можно взять из ``start``.
    """

    seed: int | None
    start: tuple[Cell, ...]
    rng_start: int
    final: list[Cell]
    rng_final: int
    attempts: int
    swaps: int
    stop: Stop
    max_attempts: int
    snapshots: list[tuple[int, ...]] | None
    history: list[Step] | None


# ---------------------------------------------------------------------------
# Старт
# ---------------------------------------------------------------------------


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MASK64:
        raise ValueError(f"seed должен быть целым от 0 до 2**64 - 1, получено {seed!r}")


def _check_int(name: str, x: object) -> None:
    if isinstance(x, bool) or not isinstance(x, int):
        raise ValueError(f"{name} должно быть целым числом, получено {x!r}")


def check_queue(cells: Sequence[Cell]) -> None:
    """Проверка явной очереди: непустая, номера различны, поля корректны.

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
        _check_int("номер клетки", cell.cell_id)
        _check_int("значение клетки", cell.value)
        _check_int("метка клетки", cell.label)
        if not isinstance(cell.rule, Rule):
            raise ValueError(f"неизвестный алготип: {cell.rule!r}")
        if cell.cell_id in seen:
            raise ValueError(f"номер клетки {cell.cell_id} повторяется")
        seen.add(cell.cell_id)
        if cell.rule is Rule.SELECTION:
            _check_int("указатель", cell.pointer)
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


def layout(
    rng: SplitMix64,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
) -> list[Cell]:
    """Стартовая очередь по составу. Тратит числа генератора ``rng`` (см. шапку модуля)."""
    if len(values) == 0:
        raise ValueError("список значений пуст")
    for v in values:
        _check_int("значение", v)
    labels: list[int] = []
    for label in sorted(label_counts):
        _check_int("метка", label)
        count = label_counts[label]
        _check_int("число клеток с меткой", count)
        if count < 0:
            raise ValueError(f"отрицательное число клеток с меткой {label}")
        if count > 0:
            if label not in rules:
                raise ValueError(f"для метки {label} не задано правило")
            if not isinstance(rules[label], Rule):
                raise ValueError(f"неизвестный алготип для метки {label}: {rules[label]!r}")
        labels.extend([label] * count)
    if len(labels) != len(values):
        raise ValueError(f"клеток по меткам {len(labels)}, а значений {len(values)}")

    shuffled_values = list(values)
    rng.shuffle(shuffled_values)
    rng.shuffle(labels)
    return [
        Cell(i, shuffled_values[i], rules[labels[i]], labels[i]) for i in range(len(values))
    ]


# ---------------------------------------------------------------------------
# Прогон
# ---------------------------------------------------------------------------


def _copy(cells: Sequence[Cell]) -> list[Cell]:
    return [replace(c) for c in cells]


def run(
    cells: list[Cell],
    rng: SplitMix64,
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
) -> RunResult:
    """Цикл попыток над очередью ``cells`` (меняется на месте) с генератором ``rng``."""
    _check_int("лимит попыток", max_attempts)
    if max_attempts < 0:
        raise ValueError("лимит попыток не может быть отрицательным")

    n = len(cells)
    start = tuple(_copy(cells))
    rng_start = rng.state
    snapshots: list[tuple[int, ...]] | None = [] if record_snapshots else None
    history: list[Step] | None = [] if record_history else None

    # Беспорядок храним по соседним парам: после обмена пересчитываются только задетые.
    bad = [cells[i].value > cells[i + 1].value for i in range(n - 1)]
    unsorted_pairs = sum(bad)

    attempts = 0
    swaps = 0
    stop = Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT

    while unsorted_pairs > 0 and attempts < max_attempts:
        attempts += 1
        rng_before = rng.state
        position = rng.rand_below(n)
        side = None
        if cells[position].rule is Rule.BUBBLE:
            side = RIGHT if rng.rand_bit() else LEFT
        result = attempt(cells, position, side)

        if result.action is Action.SWAP:
            swaps += 1
            assert result.target is not None
            for k in {position - 1, position, result.target - 1, result.target}:
                if 0 <= k < n - 1:
                    now = cells[k].value > cells[k + 1].value
                    unsorted_pairs += now - bad[k]
                    bad[k] = now
            if snapshots is not None:
                snapshots.append(tuple(c.cell_id for c in cells))

        if history is not None:
            history.append(
                Step(
                    index=attempts,
                    rng_before=rng_before,
                    position=position,
                    side=side,
                    result=result,
                    rng_after=rng.state,
                    order=tuple(c.cell_id for c in cells),
                    pointers=tuple(c.pointer for c in cells),
                )
            )

        if unsorted_pairs == 0:
            stop = Stop.SORTED

    return RunResult(
        seed=seed,
        start=start,
        rng_start=rng_start,
        final=cells,
        rng_final=rng.state,
        attempts=attempts,
        swaps=swaps,
        stop=stop,
        max_attempts=max_attempts,
        snapshots=snapshots,
        history=history,
    )


def run_queue(
    cells: Sequence[Cell],
    seed: int,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
) -> RunResult:
    """Вход для разбора руками: явная очередь и seed ходов. Исходный список не меняется."""
    _check_seed(seed)
    check_queue(cells)
    return run(
        _copy(cells),
        SplitMix64(seed),
        seed=seed,
        max_attempts=max_attempts,
        record_snapshots=record_snapshots,
        record_history=record_history,
    )


def run_seed(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
) -> RunResult:
    """Вход для опытов: раскладка по seed и составу, затем ходы тем же генератором.

    Пример: опыт пузырёк + выбор — ``label_counts={0: 50, 1: 50}``,
    ``rules={0: Rule.BUBBLE, 1: Rule.SELECTION}``; контроль — те же ``values`` и
    ``label_counts`` с ``rules={0: Rule.BUBBLE, 1: Rule.BUBBLE}``.
    """
    _check_seed(seed)
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    return run(
        cells,
        rng,
        seed=seed,
        max_attempts=max_attempts,
        record_snapshots=record_snapshots,
        record_history=record_history,
    )
