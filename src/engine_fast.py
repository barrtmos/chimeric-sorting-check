"""Быстрый близнец движка на Numba: те же правила, тот же расход случайных чисел, та же остановка.

Эталон — ``src/engine.py`` (чистый Python). Эта версия должна совпадать с ним попытка в
попытку при одном seed; это проверяют тесты ``tests/test_parity.py``. Эталон не меняется
ради совпадения: при расхождении ошибка ищется здесь.

Где начинается сравнение. Подготовка старта общая и делается на Python: проверки входа
(``src/checks.py``), раскладка по seed (``layout`` из ``src/engine.py``). Отдельно от эталона
работает всё, что дальше: цикл попыток, выбор клетки, монетка пузырька, правила клеток,
обмены, учёт беспорядка, остановка, снимки и подробная история. Цикл и пошаговая сверка
используют одно и то же ядро шага ``_step``.

Очередь внутри ядра — пять массивов по позициям: номера, значения, правила, метки, указатели.
Обмен переставляет элементы всех пяти, поэтому всё движется вместе с клеткой. Указатель
у клеток не «выбора» хранится как −1 и не читается. Состояние генератора — ``np.uint64``,
функции генератора — из ``src/rng_fast.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from src.cells import LEFT, RIGHT, Action, Attempt, Cell, Reason, Rule
from src.checks import check_non_negative, check_queue, check_rng_state, check_seed
from src.engine import DEFAULT_MAX_ATTEMPTS, RunResult, Step, Stop, layout
from src.metrics import inversions
from src.rng import SplitMix64
from src.rng_fast import rng_rand_below, rng_rand_bit

# Коды внутри ядра. Порядок фиксирован и используется только при переводе туда и обратно.
BUBBLE, INSERTION, SELECTION = 0, 1, 2
RULE_CODES = {Rule.BUBBLE: BUBBLE, Rule.INSERTION: INSERTION, Rule.SELECTION: SELECTION}
RULES = (Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION)

SWAP, POINTER, NONE = 0, 1, 2
ACTIONS = (Action.SWAP, Action.POINTER, Action.NONE)

R_OUT_OF_ORDER, R_TARGET_BIGGER, R_TARGET_NOT_BIGGER, R_EDGE = 0, 1, 2, 3
R_IN_ORDER, R_PREFIX_UNSORTED, R_AT_POINTER, R_POINTER_OUTSIDE = 4, 5, 6, 7
REASONS = (
    Reason.OUT_OF_ORDER,
    Reason.TARGET_BIGGER,
    Reason.TARGET_NOT_BIGGER,
    Reason.EDGE,
    Reason.IN_ORDER,
    Reason.PREFIX_UNSORTED,
    Reason.AT_POINTER,
    Reason.POINTER_OUTSIDE,
)
NO_TARGET = {Reason.EDGE, Reason.PREFIX_UNSORTED, Reason.POINTER_OUTSIDE}

STOP_SORTED, STOP_LIMIT = 0, 1
STATUS_OK, STATUS_SNAPSHOTS_FULL, STATUS_HISTORY_FULL = 0, 1, 2

# Столбцы целочисленной истории.
H_POSITION, H_SIDE, H_ACTION, H_REASON, H_INITIATOR, H_RULE = 0, 1, 2, 3, 4, 5
H_TARGET, H_PARTNER, H_POINTER_BEFORE, H_POINTER_AFTER, H_SWAPS = 6, 7, 8, 9, 10
H_COLUMNS = 11

DEFAULT_HISTORY_CAPACITY = 20_000
"""Сколько попыток помещается в подробную историю (память — попытки × N × 5 чисел int64).

История нужна для пошаговой сверки на малых очередях; если её не хватит, прогон
завершится ошибкой, а не обрезанной историей."""

INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1


# ---------------------------------------------------------------------------
# Ядро
# ---------------------------------------------------------------------------


@njit(cache=True)
def _swap(ids, values, rules, labels, pointers, i, j):
    ids[i], ids[j] = ids[j], ids[i]
    values[i], values[j] = values[j], values[i]
    rules[i], rules[j] = rules[j], rules[i]
    labels[i], labels[j] = labels[j], labels[i]
    pointers[i], pointers[j] = pointers[j], pointers[i]


@njit(cache=True)
def _attempt(ids, values, rules, labels, pointers, position, side):
    """Одна попытка клетки на ``position`` — те же правила, что ``cells.attempt``.

    Возвращает (действие, причина, цель, партнёр, указатель до, указатель после);
    −1 там, где значения нет.
    """
    n = values.shape[0]
    rule = rules[position]
    value = values[position]

    if rule == BUBBLE:
        target = position + side
        if target < 0 or target >= n:
            return NONE, R_EDGE, -1, -1, -1, -1
        if side == RIGHT:
            out_of_order = value > values[target]
        else:
            out_of_order = value < values[target]
        if not out_of_order:
            return NONE, R_IN_ORDER, target, -1, -1, -1
        partner = ids[target]
        _swap(ids, values, rules, labels, pointers, position, target)
        return SWAP, R_OUT_OF_ORDER, target, partner, -1, -1

    if rule == INSERTION:
        for i in range(1, position):
            if values[i] < values[i - 1]:
                return NONE, R_PREFIX_UNSORTED, -1, -1, -1, -1
        if position == 0:
            return NONE, R_EDGE, -1, -1, -1, -1
        target = position - 1
        if not value < values[target]:
            return NONE, R_IN_ORDER, target, -1, -1, -1
        partner = ids[target]
        _swap(ids, values, rules, labels, pointers, position, target)
        return SWAP, R_OUT_OF_ORDER, target, partner, -1, -1

    # SELECTION
    pointer = pointers[position]
    if pointer == position:
        return NONE, R_AT_POINTER, pointer, -1, pointer, pointer
    if pointer < 0 or pointer >= n:
        return NONE, R_POINTER_OUTSIDE, -1, -1, pointer, pointer
    if value >= values[pointer]:
        pointers[position] = pointer + 1
        return POINTER, R_TARGET_NOT_BIGGER, pointer, -1, pointer, pointer + 1
    partner = ids[pointer]
    _swap(ids, values, rules, labels, pointers, position, pointer)
    return SWAP, R_TARGET_BIGGER, pointer, partner, pointer, pointer


@njit(cache=True)
def _step(ids, values, rules, labels, pointers, state):
    """Ядро шага: выбор клетки, монетка пузырька, одна попытка. Общее для цикла и сверки."""
    n = values.shape[0]
    state, position = rng_rand_below(state, n)
    side = 0
    if rules[position] == BUBBLE:
        state, bit = rng_rand_bit(state)
        side = RIGHT if bit == 1 else LEFT
    initiator = ids[position]
    rule = rules[position]
    action, reason, target, partner, p_before, p_after = _attempt(
        ids, values, rules, labels, pointers, position, side
    )
    return state, position, side, initiator, rule, action, reason, target, partner, p_before, p_after


@njit(cache=True)
def _run(
    ids, values, rules, labels, pointers, state, max_attempts,
    record_snapshots, snapshots,
    record_history, hist_int, hist_rng, hist_ids, hist_values, hist_rules, hist_labels, hist_pointers,
):
    """Цикл попыток. Возвращает (попытки, обмены, остановка, состояние ГСЧ, статус буферов)."""
    n = values.shape[0]
    bad = np.zeros(max(n - 1, 0), dtype=np.bool_)
    unsorted_pairs = 0
    for k in range(n - 1):
        if values[k] > values[k + 1]:
            bad[k] = True
            unsorted_pairs += 1

    attempts = 0
    swaps = 0
    status = STATUS_OK
    while unsorted_pairs > 0 and attempts < max_attempts:
        if record_history and attempts >= hist_int.shape[0]:
            status = STATUS_HISTORY_FULL
            break
        rng_before = state
        attempts += 1
        (state, position, side, initiator, rule, action, reason,
         target, partner, p_before, p_after) = _step(ids, values, rules, labels, pointers, state)

        if action == SWAP:
            swaps += 1
            # Задетые соседние пары; повтор индекса безвреден — второй пересчёт ничего не меняет.
            for k in (position - 1, position, target - 1, target):
                if 0 <= k < n - 1:
                    now = values[k] > values[k + 1]
                    if now != bad[k]:
                        unsorted_pairs += 1 if now else -1
                        bad[k] = now
            if record_snapshots:
                if swaps > snapshots.shape[0]:
                    status = STATUS_SNAPSHOTS_FULL
                    break
                snapshots[swaps - 1, :] = ids

        if record_history:
            row = attempts - 1
            hist_rng[row, 0] = rng_before
            hist_rng[row, 1] = state
            hist_int[row, H_POSITION] = position
            hist_int[row, H_SIDE] = side
            hist_int[row, H_ACTION] = action
            hist_int[row, H_REASON] = reason
            hist_int[row, H_INITIATOR] = initiator
            hist_int[row, H_RULE] = rule
            hist_int[row, H_TARGET] = target
            hist_int[row, H_PARTNER] = partner
            hist_int[row, H_POINTER_BEFORE] = p_before
            hist_int[row, H_POINTER_AFTER] = p_after
            hist_int[row, H_SWAPS] = swaps
            hist_ids[row, :] = ids
            hist_values[row, :] = values
            hist_rules[row, :] = rules
            hist_labels[row, :] = labels
            hist_pointers[row, :] = pointers

    stop = STOP_SORTED if unsorted_pairs == 0 else STOP_LIMIT
    return attempts, swaps, stop, state, status


# ---------------------------------------------------------------------------
# Перевод между клетками и массивами
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Queue:
    """Очередь в виде массивов по позициям (вход и выход ядра)."""

    ids: np.ndarray
    values: np.ndarray
    rules: np.ndarray
    labels: np.ndarray
    pointers: np.ndarray


@dataclass(slots=True)
class Trace:
    """Сырая подробная история быстрого прогона: всё, что ядро записало после каждой попытки."""

    rng_before: np.ndarray       # (попытки,) uint64
    rng_after: np.ndarray        # (попытки,) uint64
    ints: np.ndarray             # (попытки, H_COLUMNS) int64, столбцы H_*
    ids: np.ndarray              # (попытки, N) номера по позициям после попытки
    values: np.ndarray           # (попытки, N)
    rules: np.ndarray            # (попытки, N) коды правил
    labels: np.ndarray           # (попытки, N)
    pointers: np.ndarray         # (попытки, N), −1 у не «выбора»


def _fits_int64(name: str, x: int) -> None:
    if not INT64_MIN <= x <= INT64_MAX:
        raise ValueError(f"{name} {x} не помещается в int64")


def to_arrays(cells: Sequence[Cell]) -> Queue:
    for c in cells:
        _fits_int64("номер клетки", c.cell_id)
        _fits_int64("значение", c.value)
        _fits_int64("метка", c.label)
    return Queue(
        ids=np.array([c.cell_id for c in cells], dtype=np.int64),
        values=np.array([c.value for c in cells], dtype=np.int64),
        rules=np.array([RULE_CODES[c.rule] for c in cells], dtype=np.int64),
        labels=np.array([c.label for c in cells], dtype=np.int64),
        pointers=np.array(
            [c.pointer if c.rule is Rule.SELECTION else -1 for c in cells], dtype=np.int64
        ),
    )


def from_arrays(ids, values, rules, labels, pointers) -> list[Cell]:
    cells = []
    for i in range(len(ids)):
        rule = RULES[int(rules[i])]
        pointer = int(pointers[i]) if rule is Rule.SELECTION else None
        cells.append(Cell(int(ids[i]), int(values[i]), rule, int(labels[i]), pointer))
    return cells


def _decode_history(trace: Trace) -> list[Step]:
    steps = []
    for row in range(trace.ints.shape[0]):
        h = trace.ints[row]
        rule = RULES[int(h[H_RULE])]
        action = ACTIONS[int(h[H_ACTION])]
        reason = REASONS[int(h[H_REASON])]
        selection = rule is Rule.SELECTION
        side = int(h[H_SIDE])
        result = Attempt(
            initiator=int(h[H_INITIATOR]),
            rule=rule,
            position=int(h[H_POSITION]),
            target=None if reason in NO_TARGET else int(h[H_TARGET]),
            action=action,
            reason=reason,
            partner=int(h[H_PARTNER]) if action is Action.SWAP else None,
            pointer_before=int(h[H_POINTER_BEFORE]) if selection else None,
            pointer_after=int(h[H_POINTER_AFTER]) if selection else None,
        )
        rules_row = trace.rules[row]
        steps.append(
            Step(
                index=row + 1,
                rng_before=int(trace.rng_before[row]),
                position=int(h[H_POSITION]),
                side=side if rule is Rule.BUBBLE else None,
                result=result,
                rng_after=int(trace.rng_after[row]),
                order=tuple(int(x) for x in trace.ids[row]),
                pointers=tuple(
                    int(p) if RULES[int(r)] is Rule.SELECTION else None
                    for p, r in zip(trace.pointers[row], rules_row)
                ),
            )
        )
    return steps


# ---------------------------------------------------------------------------
# Входы (те же, что у эталона)
# ---------------------------------------------------------------------------


def run_fast_traced(
    cells: list[Cell],
    rng_state: int,
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> tuple[RunResult, Trace | None]:
    """Быстрый прогон готовой очереди с генератором в состоянии ``rng_state``.

    Прямой вход защищён так же, как остальные: очередь (``check_queue``), состояние ГСЧ,
    лимит и ёмкость истории проверяются. Возвращает итог в том же виде, что эталон, и
    (при ``record_history``) сырую историю ядра. Ёмкость истории ограничивает только
    прогон с ``record_history=True``; без истории она не используется.
    """
    check_queue(cells)
    check_rng_state(rng_state)
    check_non_negative("лимит попыток", max_attempts)
    check_non_negative("ёмкость истории", history_capacity)

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    q = to_arrays(cells)

    # Ёмкость снимков: обменов не больше, чем инверсий на старте (каждый обмен строго
    # уменьшает их число — задания 02 и 03). Если это вдруг нарушится, ядро сообщит.
    snap_rows = inversions([c.value for c in cells]) if record_snapshots else 0
    snapshots = np.zeros((snap_rows, n), dtype=np.int64)

    hist_rows = min(max_attempts, history_capacity) if record_history else 0
    hist_int = np.zeros((hist_rows, H_COLUMNS), dtype=np.int64)
    hist_rng = np.zeros((hist_rows, 2), dtype=np.uint64)
    hist_arrays = [np.zeros((hist_rows, n), dtype=np.int64) for _ in range(5)]

    attempts, swaps, stop, state, status = _run(
        q.ids, q.values, q.rules, q.labels, q.pointers, np.uint64(rng_state), max_attempts,
        record_snapshots, snapshots,
        record_history, hist_int, hist_rng, *hist_arrays,
    )
    if status == STATUS_SNAPSHOTS_FULL:
        raise RuntimeError("обменов больше, чем инверсий на старте: нарушено свойство движка")
    if status == STATUS_HISTORY_FULL:
        raise RuntimeError(
            f"подробная история не поместилась в {hist_rows} попыток; увеличьте history_capacity"
        )

    trace = None
    history = None
    if record_history:
        a = int(attempts)
        trace = Trace(
            rng_before=hist_rng[:a, 0].copy(),
            rng_after=hist_rng[:a, 1].copy(),
            ints=hist_int[:a].copy(),
            ids=hist_arrays[0][:a].copy(),
            values=hist_arrays[1][:a].copy(),
            rules=hist_arrays[2][:a].copy(),
            labels=hist_arrays[3][:a].copy(),
            pointers=hist_arrays[4][:a].copy(),
        )
        history = _decode_history(trace)

    result = RunResult(
        seed=seed,
        start=start,
        rng_start=int(rng_state),
        final=from_arrays(q.ids, q.values, q.rules, q.labels, q.pointers),
        rng_final=int(state),
        attempts=int(attempts),
        swaps=int(swaps),
        stop=Stop.SORTED if stop == STOP_SORTED else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=[tuple(int(x) for x in row) for row in snapshots[: int(swaps)]]
        if record_snapshots
        else None,
        history=history,
    )
    return result, trace


def run_queue_fast(
    cells: Sequence[Cell],
    seed: int,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> RunResult:
    """Как ``engine.run_queue``, но цикл попыток — в Numba."""
    check_seed(seed)
    check_queue(cells)
    result, _ = run_fast_traced(
        list(cells), SplitMix64(seed).state, seed=seed, max_attempts=max_attempts,
        record_snapshots=record_snapshots, record_history=record_history,
        history_capacity=history_capacity,
    )
    return result


def run_seed_fast(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> RunResult:
    """Как ``engine.run_seed``: раскладка общая (Python), цикл попыток — в Numba."""
    check_seed(seed)
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    result, _ = run_fast_traced(
        cells, rng.state, seed=seed, max_attempts=max_attempts,
        record_snapshots=record_snapshots, record_history=record_history,
        history_capacity=history_capacity,
    )
    return result
