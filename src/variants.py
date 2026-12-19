"""Расширенные режимы этапа 5: подвижность по меткам, счётчик движения, расслоение очереди.

Базовые модули этапов 2–4 не меняются: правила клеток берутся из ``src/cells.py``
(эталон) и ядра ``_attempt`` из ``src/engine_fast.py`` (близнец), цикл попыток — свой.

1. Активность метки p ∈ {1..100} (проценты). На каждой попытке:
   - позиция — ``rand_below(N)``;
   - если активность метки этой клетки < 100, тянется ``rand_below(100)``; результат >= p
     — попытка пропущена без действия (монетка пузырька не тратится);
   - если активность = 100, лишнее число не тянется. Поэтому при 100% у всех меток прогон
     побитно и попытка в попытку совпадает с ``engine.run_seed`` / ``engine_fast``.
   Эталон — ``run_activity`` (Python), близнец — ``run_activity_fast`` (Numba).

2. Счётчик движения по четвертям пути. Четверть попытки — по числу уже сделанных обменов:
   q = min(3, 4 · обменов_до / S), где S — всего обменов прогона (его даёт первый проход;
   при S = 0 всё в четверти 0). Для каждой четверти и метки (коды меток — по возрастанию
   самих меток) считаются поля ``MV_*``: попытки, пропуски по активности, обмены
   инициатором, чужие сдвиги (клетку подвинули), блокировки вставки (PREFIX_UNSORTED),
   сдвиги указателя выбора, попытки без действия, суммы длин и сдвигов со знаком для своих
   обменов и для чужих сдвигов (влево < 0, вправо > 0).

3. Стратифицированное перемешивание: метки перемешиваются только внутри страт, число
   клеток каждой метки в каждой страте сохраняется. Страты — «на месте / нет»,
   отсортированный префикс / хвост, финальный префикс / хвост, зоны по позициям.
   Эталон — ``stratified_pairs`` (Python), ядро — ``stratified_pairs_fast`` (Numba).
   Порядок расхода SplitMix64: повтор за повтором; внутри повтора страты по возрастанию
   номера; внутри страты — Фишер — Йетс по её позициям в порядке возрастания, как
   ``SplitMix64.shuffle``. Каждый повтор перемешивает реальные метки заново.

6. Встречные цели (задание 10): направление каждой клетки (reverse), правила ↓ буквально как
   у авторов, остановка no_cells_should_move («frozen»), лимит обменов; плюс активность на
   финише, monotonicity авторов, τ Кендалла и размах «хвоста». Подробности — в разделе ниже.

5. Общий прогон этапа 5 (задание 09): длина захода, вариант «выбора» с обменом с равными
   (``selection_swap_equal``), явный лимит обменов и причина остановки; вместо снимков
   пишутся позиции обменов, кадры восстанавливаются прокруткой. Плюс диагностика блоков
   равных значений и фиксированное разрешение ничьих (tie-break).

4. Режим «заходами» (задание 08): выбранная клетка делает серию попыток подряд, пока может
   действовать и пока не исчерпана длина захода ``burst_limit``; при burst_limit = 1 прогон
   побитно совпадает с базовым движком. Эталон — ``run_bursts``, близнец —
   ``run_bursts_fast``; правила продолжения — в разделе «Режим заходами» ниже.

Состояние ГСЧ передаётся в ядра только как ``np.uint64`` (первым аргументом у ядер
перемешивания, шестым — у цикла попыток, как в ``engine_fast._run``).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from src.cells import LEFT, RIGHT, Action, Attempt, Cell, Reason, Rule, attempt
from src.checks import check_int, check_non_negative, check_queue, check_rng_state, check_seed
from src.engine import DEFAULT_MAX_ATTEMPTS, RunResult, Stop, layout
from src.engine_fast import (
    ACTIONS,
    BUBBLE,
    INSERTION,
    NO_TARGET,
    NONE,
    R_AT_POINTER,
    R_EDGE,
    R_IN_ORDER,
    R_OUT_OF_ORDER,
    R_POINTER_OUTSIDE,
    R_PREFIX_UNSORTED,
    R_TARGET_BIGGER,
    R_TARGET_NOT_BIGGER,
    REASONS,
    RULE_CODES,
    SELECTION,
    SWAP,
    POINTER,
    _attempt,
    _swap,
)
from src.metrics import inversions
from src.rng import SplitMix64
from src.rng_fast import rng_rand_below, rng_rand_bit

FULL_ACTIVITY = 100
QUARTERS = 4

# Поля счётчика движения.
(MV_ATTEMPTS, MV_SKIPPED, MV_SWAPS, MV_MOVED, MV_BLOCKED, MV_POINTER, MV_NO_ACTION,
 MV_OWN_LEN, MV_OWN_SIGNED, MV_MOVED_LEN, MV_MOVED_SIGNED) = range(11)
MV_FIELDS = (
    "attempts", "skipped", "swaps_initiated", "moved_by_others", "blocked_prefix",
    "pointer_moves", "no_action", "own_len_sum", "own_signed_sum", "moved_len_sum",
    "moved_signed_sum",
)

# Столбцы целочисленной истории близнеца.
(VH_POSITION, VH_DRAW, VH_SKIPPED, VH_SIDE, VH_ACTION, VH_REASON, VH_INITIATOR,
 VH_TARGET, VH_PARTNER, VH_POINTER_BEFORE, VH_POINTER_AFTER, VH_SWAPS) = range(12)
VH_COLUMNS = 12

STATUS_OK, STATUS_SNAPSHOTS_FULL, STATUS_HISTORY_FULL = 0, 1, 2
DEFAULT_HISTORY_CAPACITY = 20_000


# ---------------------------------------------------------------------------
# Общее
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantStep:
    """Одна попытка в режиме активности (одинаковый вид у эталона и близнеца).

    ``draw`` — число ``rand_below(100)`` или None, если активность 100%; ``skipped`` —
    попытка пропущена; ``action`` / ``reason`` / ``target`` / ``partner`` / указатели —
    как у ``cells.Attempt`` (None, если попытка пропущена). ``order`` — номера клеток по
    позициям после попытки.
    """

    index: int
    rng_before: int
    position: int
    draw: int | None
    skipped: bool
    side: int | None
    initiator: int
    action: Action | None
    reason: Reason | None
    target: int | None
    partner: int | None
    pointer_before: int | None
    pointer_after: int | None
    swaps: int
    rng_after: int
    order: tuple[int, ...]


@dataclass(frozen=True)
class ActivityRun:
    """Итог прогона: как у движка, плюс подробная история и счётчик движения (по запросу)."""

    result: RunResult
    history: list[VariantStep] | None
    movement: np.ndarray | None  # QUARTERS × метки × len(MV_FIELDS), int64
    label_order: tuple[int, ...]  # метка с кодом i — label_order[i]


def check_activity(activity: Mapping[int, int], labels: Sequence[int]) -> dict[int, int]:
    """Активность задана для каждой метки очереди целым числом от 1 до 100."""
    if not isinstance(activity, Mapping):
        raise ValueError(f"активность должна быть словарём «метка → процент», получено {activity!r}")
    out = {}
    for label in sorted(set(labels)):
        if label not in activity:
            raise ValueError(f"для метки {label} не задана активность")
        p = activity[label]
        if isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= FULL_ACTIVITY:
            raise ValueError(f"активность метки {label} должна быть целым от 1 до 100, получено {p!r}")
        out[label] = p
    return out


def _check_total_swaps(total_swaps: object) -> None:
    if total_swaps is not None:
        check_non_negative("число обменов для четвертей", total_swaps)


def quarter(swaps_before: int, total_swaps: int) -> int:
    """Четверть пути по числу уже сделанных обменов."""
    if total_swaps <= 0:
        return 0
    return min(QUARTERS - 1, QUARTERS * swaps_before // total_swaps)


# ---------------------------------------------------------------------------
# Эталон на Python
# ---------------------------------------------------------------------------


def run_activity(
    cells: list[Cell],
    rng: SplitMix64,
    activity: Mapping[int, int],
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    total_swaps: int | None = None,
) -> ActivityRun:
    """Цикл попыток с активностью меток над ``cells`` (меняется на месте).

    ``total_swaps`` — если задано, ведётся счётчик движения по четвертям пути с этим S.
    """
    check_queue(cells)
    check_non_negative("лимит попыток", max_attempts)
    _check_total_swaps(total_swaps)
    act = check_activity(activity, [c.label for c in cells])
    label_order = tuple(sorted(act))
    code = {label: i for i, label in enumerate(label_order)}
    label_of = {c.cell_id: c.label for c in cells}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    rng_start = rng.state
    snapshots: list[tuple[int, ...]] | None = [] if record_snapshots else None
    history: list[VariantStep] | None = [] if record_history else None
    movement = (
        np.zeros((QUARTERS, len(label_order), len(MV_FIELDS)), dtype=np.int64)
        if total_swaps is not None else None
    )

    bad = [cells[i].value > cells[i + 1].value for i in range(n - 1)]
    unsorted_pairs = sum(bad)
    attempts = 0
    swaps = 0
    stop = Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT

    while unsorted_pairs > 0 and attempts < max_attempts:
        attempts += 1
        rng_before = rng.state
        position = rng.rand_below(n)
        cell = cells[position]
        initiator = cell.cell_id
        c = code[cell.label]
        q = quarter(swaps, total_swaps) if movement is not None else 0
        if movement is not None:
            movement[q, c, MV_ATTEMPTS] += 1

        draw = None
        skipped = False
        if act[cell.label] < FULL_ACTIVITY:
            draw = rng.rand_below(FULL_ACTIVITY)
            skipped = draw >= act[cell.label]

        side = None
        result = None
        if skipped:
            if movement is not None:
                movement[q, c, MV_SKIPPED] += 1
        else:
            if cell.rule is Rule.BUBBLE:
                side = RIGHT if rng.rand_bit() else LEFT
            result = attempt(cells, position, side)
            if result.action is Action.SWAP:
                swaps += 1
                assert result.target is not None and result.partner is not None
                for k in {position - 1, position, result.target - 1, result.target}:
                    if 0 <= k < n - 1:
                        now = cells[k].value > cells[k + 1].value
                        unsorted_pairs += now - bad[k]
                        bad[k] = now
                if snapshots is not None:
                    snapshots.append(tuple(x.cell_id for x in cells))
                if movement is not None:
                    shift = result.target - position
                    pc = code[label_of[result.partner]]
                    movement[q, c, MV_SWAPS] += 1
                    movement[q, c, MV_OWN_LEN] += abs(shift)
                    movement[q, c, MV_OWN_SIGNED] += shift
                    movement[q, pc, MV_MOVED] += 1
                    movement[q, pc, MV_MOVED_LEN] += abs(shift)
                    movement[q, pc, MV_MOVED_SIGNED] -= shift
            elif movement is not None:
                if result.action is Action.POINTER:
                    movement[q, c, MV_POINTER] += 1
                else:
                    movement[q, c, MV_NO_ACTION] += 1
                    if result.reason is Reason.PREFIX_UNSORTED:
                        movement[q, c, MV_BLOCKED] += 1

        if history is not None:
            history.append(VariantStep(
                index=attempts, rng_before=rng_before, position=position, draw=draw,
                skipped=skipped, side=side, initiator=initiator,
                action=None if result is None else result.action,
                reason=None if result is None else result.reason,
                target=None if result is None else result.target,
                partner=None if result is None else result.partner,
                pointer_before=None if result is None else result.pointer_before,
                pointer_after=None if result is None else result.pointer_after,
                swaps=swaps, rng_after=rng.state,
                order=tuple(x.cell_id for x in cells),
            ))
        if unsorted_pairs == 0:
            stop = Stop.SORTED

    result_run = RunResult(
        seed=seed, start=start, rng_start=rng_start, final=cells, rng_final=rng.state,
        attempts=attempts, swaps=swaps, stop=stop, max_attempts=max_attempts,
        snapshots=snapshots, history=None,
    )
    return ActivityRun(result_run, history, movement, label_order)


# ---------------------------------------------------------------------------
# Близнец на Numba
# ---------------------------------------------------------------------------


@njit(cache=True)
def _run_activity(
    ids, values, rules, codes, pointers, state, max_attempts, act,
    record_snapshots, snapshots, count_moves, total_swaps, moves,
    record_history, hist_int, hist_rng, hist_ids,
):
    """Цикл попыток с активностью. ``codes`` — код метки клетки (ездит вместе с клеткой),
    ``act[код]`` — активность в процентах. Возвращает (попытки, обмены, сортирована ли,
    состояние ГСЧ, статус буферов)."""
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
        state, position = rng_rand_below(state, n)
        c = codes[position]
        initiator = ids[position]
        q = 0
        if count_moves and total_swaps > 0:
            q = min(3, 4 * swaps // total_swaps)
        if count_moves:
            moves[q, c, 0] += 1

        draw = -1
        skipped = False
        if act[c] < 100:
            state, draw = rng_rand_below(state, 100)
            skipped = draw >= act[c]

        side = 0
        action = -1
        reason = -1
        target = -1
        partner = -1
        p_before = -1
        p_after = -1
        if skipped:
            if count_moves:
                moves[q, c, 1] += 1
        else:
            if rules[position] == BUBBLE:
                state, bit = rng_rand_bit(state)
                side = 1 if bit == 1 else -1
            action, reason, target, partner, p_before, p_after = _attempt(
                ids, values, rules, codes, pointers, position, side
            )
            if action == SWAP:
                swaps += 1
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
                if count_moves:
                    shift = target - position
                    pc = codes[position]  # после обмена партнёр стоит на месте инициатора
                    moves[q, c, 2] += 1
                    moves[q, c, 7] += abs(shift)
                    moves[q, c, 8] += shift
                    moves[q, pc, 3] += 1
                    moves[q, pc, 9] += abs(shift)
                    moves[q, pc, 10] -= shift
            elif count_moves:
                if action == POINTER:
                    moves[q, c, 5] += 1
                else:
                    moves[q, c, 6] += 1
                    if reason == R_PREFIX_UNSORTED:
                        moves[q, c, 4] += 1

        if record_history:
            row = attempts - 1
            hist_rng[row, 0] = rng_before
            hist_rng[row, 1] = state
            hist_int[row, 0] = position
            hist_int[row, 1] = draw
            hist_int[row, 2] = 1 if skipped else 0
            hist_int[row, 3] = side
            hist_int[row, 4] = action
            hist_int[row, 5] = reason
            hist_int[row, 6] = initiator
            hist_int[row, 7] = target
            hist_int[row, 8] = partner
            hist_int[row, 9] = p_before
            hist_int[row, 10] = p_after
            hist_int[row, 11] = swaps
            hist_ids[row, :] = ids

    return attempts, swaps, unsorted_pairs == 0, state, status


def _decode(hist_int: np.ndarray, hist_rng: np.ndarray, hist_ids: np.ndarray) -> list[VariantStep]:
    steps = []
    for row in range(hist_int.shape[0]):
        h = [int(x) for x in hist_int[row]]
        skipped = bool(h[VH_SKIPPED])
        reason = None if skipped else REASONS[h[VH_REASON]]
        has_target = not skipped and reason not in NO_TARGET
        has_pointer = not skipped and h[VH_POINTER_BEFORE] != -1
        steps.append(VariantStep(
            index=row + 1,
            rng_before=int(hist_rng[row, 0]),
            position=h[VH_POSITION],
            draw=None if h[VH_DRAW] == -1 else h[VH_DRAW],
            skipped=skipped,
            side=None if h[VH_SIDE] == 0 else h[VH_SIDE],
            initiator=h[VH_INITIATOR],
            action=None if skipped else ACTIONS[h[VH_ACTION]],
            reason=reason,
            target=h[VH_TARGET] if has_target else None,
            partner=None if skipped or h[VH_PARTNER] == -1 else h[VH_PARTNER],
            pointer_before=h[VH_POINTER_BEFORE] if has_pointer else None,
            pointer_after=h[VH_POINTER_AFTER] if has_pointer else None,
            swaps=h[VH_SWAPS],
            rng_after=int(hist_rng[row, 1]),
            order=tuple(int(x) for x in hist_ids[row]),
        ))
    return steps


def run_activity_fast(
    cells: list[Cell],
    rng_state: int,
    activity: Mapping[int, int],
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
    total_swaps: int | None = None,
) -> ActivityRun:
    """Как ``run_activity``, но цикл попыток — в Numba (очередь ``cells`` не меняется)."""
    check_queue(cells)
    check_rng_state(rng_state)
    check_non_negative("лимит попыток", max_attempts)
    check_non_negative("ёмкость истории", history_capacity)
    _check_total_swaps(total_swaps)
    act = check_activity(activity, [c.label for c in cells])
    label_order = tuple(sorted(act))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    ids = np.array([c.cell_id for c in cells], dtype=np.int64)
    values = np.array([c.value for c in cells], dtype=np.int64)
    rules = np.array([RULE_CODES[c.rule] for c in cells], dtype=np.int64)
    codes = np.array([code[c.label] for c in cells], dtype=np.int64)
    pointers = np.array([-1 if c.pointer is None else c.pointer for c in cells], dtype=np.int64)
    act_arr = np.array([act[label] for label in label_order], dtype=np.int64)

    snap_rows = inversions([c.value for c in cells]) if record_snapshots else 0
    snapshots = np.zeros((snap_rows, n), dtype=np.int64)
    count_moves = total_swaps is not None
    moves = np.zeros((QUARTERS, len(label_order), len(MV_FIELDS)), dtype=np.int64)
    hist_rows = min(max_attempts, history_capacity) if record_history else 0
    hist_int = np.zeros((hist_rows, VH_COLUMNS), dtype=np.int64)
    hist_rng = np.zeros((hist_rows, 2), dtype=np.uint64)
    hist_ids = np.zeros((hist_rows, n), dtype=np.int64)

    attempts, swaps, done, state, status = _run_activity(
        ids, values, rules, codes, pointers, np.uint64(rng_state), max_attempts, act_arr,
        record_snapshots, snapshots, count_moves, total_swaps if count_moves else 0, moves,
        record_history, hist_int, hist_rng, hist_ids,
    )
    if status == STATUS_SNAPSHOTS_FULL:
        raise RuntimeError("обменов больше, чем инверсий на старте: нарушено свойство движка")
    if status == STATUS_HISTORY_FULL:
        raise RuntimeError(f"история не поместилась в {hist_rows} попыток; увеличьте history_capacity")

    by_id = {c.cell_id: c for c in cells}
    final = []
    for k in range(n):
        base = by_id[int(ids[k])]
        pointer = int(pointers[k])
        final.append(replace(base, pointer=None if pointer == -1 else pointer))
    a = int(attempts)
    result = RunResult(
        seed=seed, start=start, rng_start=int(rng_state), final=final, rng_final=int(state),
        attempts=a, swaps=int(swaps), stop=Stop.SORTED if done else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=[tuple(int(x) for x in row) for row in snapshots[: int(swaps)]]
        if record_snapshots else None,
        history=None,
    )
    history = _decode(hist_int[:a], hist_rng[:a], hist_ids[:a]) if record_history else None
    return ActivityRun(result, history, moves if count_moves else None, label_order)


def run_seed_activity(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    activity: Mapping[int, int],
    *,
    fast: bool = True,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
    total_swaps: int | None = None,
) -> ActivityRun:
    """Раскладка как у ``engine.run_seed`` (общая, Python), затем прогон с активностью."""
    check_seed(seed)
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    if fast:
        return run_activity_fast(
            cells, rng.state, activity, seed=seed, max_attempts=max_attempts,
            record_snapshots=record_snapshots, record_history=record_history,
            history_capacity=history_capacity, total_swaps=total_swaps,
        )
    return run_activity(
        cells, rng, activity, seed=seed, max_attempts=max_attempts,
        record_snapshots=record_snapshots, record_history=record_history,
        total_swaps=total_swaps,
    )


def run_seed_with_movement(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    activity: Mapping[int, int],
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> ActivityRun:
    """Два прохода близнеца: первый даёт S и снимки, второй — счётчик движения по четвертям.

    Проходы детерминированы и обязаны совпасть по обменам, попыткам и ГСЧ.
    """
    first = run_seed_activity(seed, values, label_counts, rules, activity, max_attempts=max_attempts)
    second = run_seed_activity(
        seed, values, label_counts, rules, activity, max_attempts=max_attempts,
        record_snapshots=False, total_swaps=first.result.swaps,
    )
    r1, r2 = first.result, second.result
    if (r1.swaps, r1.attempts, r1.rng_final) != (r2.swaps, r2.attempts, r2.rng_final):
        raise RuntimeError("второй проход разошёлся с первым")
    return ActivityRun(r1, None, second.movement, first.label_order)


# ---------------------------------------------------------------------------
# Страты и пространственный профиль
# ---------------------------------------------------------------------------


def strata_in_place(values: Sequence[int]) -> np.ndarray:
    """0 — клетка уже на своей финальной позиции (значение равно отсортированному), 1 — нет."""
    vals = np.asarray(values)
    return np.where(vals == np.sort(vals), 0, 1).astype(np.int64)


def sorted_prefix_end(values: Sequence[int]) -> int:
    """Последний индекс k наибольшего левого префикса, упорядоченного по неубыванию."""
    k = 0
    while k + 1 < len(values) and values[k + 1] >= values[k]:
        k += 1
    return k


def final_prefix_end(values: Sequence[int]) -> int:
    """Последний индекс k, при котором все j <= k уже на финальных местах (−1, если нет)."""
    target = sorted(values)
    k = -1
    while k + 1 < len(values) and values[k + 1] == target[k + 1]:
        k += 1
    return k


def strata_prefix(values: Sequence[int], *, final: bool = False) -> np.ndarray:
    """0 — префикс (отсортированный или финальный), 1 — хвост."""
    end = final_prefix_end(values) if final else sorted_prefix_end(values)
    return np.where(np.arange(len(values)) <= end, 0, 1).astype(np.int64)


def strata_zones(n: int, zones: int = 10) -> np.ndarray:
    """Зона позиции: pos * zones // n."""
    return (np.arange(n) * zones // n).astype(np.int64)


def zone_shares(codes: Sequence[int], n_labels: int, zones: int = 10) -> np.ndarray:
    """Доля каждой метки (по коду) в каждой зоне: zones × n_labels."""
    codes = np.asarray(codes, dtype=np.int64)
    z = strata_zones(len(codes), zones)
    out = np.zeros((zones, n_labels))
    for zone in range(zones):
        inside = codes[z == zone]
        if inside.size:
            out[zone] = np.bincount(inside, minlength=n_labels) / inside.size
    return out


@dataclass(frozen=True)
class StrataInfo:
    """Сколько страт реально позволяют переставить метки (в них больше одного типа)."""

    strata: int
    nontrivial: int
    nontrivial_cells: int

    @property
    def nontrivial_share(self) -> float:
        return self.nontrivial / self.strata

    @property
    def mean_nontrivial_size(self) -> float:
        return self.nontrivial_cells / self.nontrivial if self.nontrivial else float("nan")


def strata_info(codes: Sequence[int], strata: Sequence[int]) -> StrataInfo:
    groups: dict[int, set[int]] = {}
    sizes: dict[int, int] = {}
    for c, s in zip(codes, strata):
        groups.setdefault(int(s), set()).add(int(c))
        sizes[int(s)] = sizes.get(int(s), 0) + 1
    nontrivial = [s for s, g in groups.items() if len(g) > 1]
    return StrataInfo(len(groups), len(nontrivial), sum(sizes[s] for s in nontrivial))


def _strata_layout(strata: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Позиции, сгруппированные по стратам (по возрастанию номера, внутри — по позиции)."""
    s = np.asarray(strata, dtype=np.int64)
    order = np.lexsort((np.arange(len(s)), s)).astype(np.int64)
    _, counts = np.unique(s, return_counts=True)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return order, starts


def stratified_shuffle(codes: Sequence[int], strata: Sequence[int], rng: SplitMix64) -> list[int]:
    """Эталон: одно перемешивание меток внутри страт (метки по позициям)."""
    work = [int(c) for c in codes]
    order, starts = _strata_layout(strata)
    for a, b in zip(starts[:-1], starts[1:]):
        positions = [int(p) for p in order[a:b]]
        sub = [work[p] for p in positions]
        rng.shuffle(sub)
        for p, label in zip(positions, sub):
            work[p] = label
    return work


def _pairs(codes: Sequence[int]) -> int:
    return sum(1 for i in range(len(codes) - 1) if codes[i] == codes[i + 1])


def stratified_pairs(codes: Sequence[int], strata: Sequence[int], rng: SplitMix64,
                     repeats: int) -> np.ndarray:
    """Эталон: число совпадающих соседних пар после каждого из ``repeats`` перемешиваний."""
    return np.array(
        [_pairs(stratified_shuffle(codes, strata, rng)) for _ in range(repeats)], dtype=np.int64
    )


@njit(cache=True)
def _stratified_pairs(state, codes, order, starts, repeats, out):
    n = codes.shape[0]
    work = codes.copy()
    for r in range(repeats):
        for i in range(n):
            work[i] = codes[i]
        for s in range(starts.shape[0] - 1):
            a = starts[s]
            m = starts[s + 1] - a
            for i in range(m - 1, 0, -1):
                state, j = rng_rand_below(state, i + 1)
                pi = order[a + i]
                pj = order[a + j]
                tmp = work[pi]
                work[pi] = work[pj]
                work[pj] = tmp
        count = 0
        for i in range(n - 1):
            if work[i] == work[i + 1]:
                count += 1
        out[r] = count
    return state


def stratified_pairs_fast(codes: Sequence[int], strata: Sequence[int], state: int,
                          repeats: int) -> tuple[int, np.ndarray]:
    """Ядро: то же, что ``stratified_pairs``, с тем же расходом SplitMix64.

    Возвращает (новое состояние ГСЧ, пары по повторам)."""
    check_rng_state(state)
    check_non_negative("число повторов", repeats)
    codes_arr = np.asarray(codes, dtype=np.int64)
    order, starts = _strata_layout(strata)
    out = np.zeros(repeats, dtype=np.int64)
    new_state = _stratified_pairs(np.uint64(state), codes_arr, order, starts, repeats, out)
    return int(new_state), out


def label_codes_of(labels: Sequence[Hashable], label_order: Sequence[Hashable]) -> np.ndarray:
    """Метки -> коды по заданному порядку меток."""
    index = {label: i for i, label in enumerate(label_order)}
    return np.array([index[label] for label in labels], dtype=np.int64)


# ---------------------------------------------------------------------------
# Режим «заходами» (задание 08, Гипотеза 1)
# ---------------------------------------------------------------------------
#
# Заход начинается с одной случайной позиции ``rand_below(N)`` и принадлежит КЛЕТКЕ: при
# обмене её позиция обновляется (pos = target). Первая попытка делается всегда, как в
# базовом движке (у пузырька — с монеткой). Дальше заход продолжается, пока очередь не
# упорядочена, не исчерпан общий лимит попыток, попыток в заходе меньше ``burst_limit`` и
# клетка ещё способна действовать (``can_act``, проверяется после каждой попытки):
#   пузырёк — хотя бы один из имеющихся соседей не в порядке; монетка бросается на каждой
#             попытке, пустая попытка в «хорошую» сторону заход не обрывает;
#   вставка — последняя попытка была обменом и pos > 0 и value < левого соседа (после
#             обмена влево префикс слева остаётся отсортированным; если попытка не была
#             обменом, заход окончен);
#   выбор   — 0 <= pointer < N и pointer != pos (после обмена pointer == pos — конец).
# При burst_limit = 1 продолжения нет совсем, и расход ГСЧ — тот же, что у базового
# движка: позиция, монетка (у пузырька), попытка. Поэтому прогон побитно совпадает с
# ``engine.run_seed`` / ``engine_fast.run_seed_fast``.

UNLIMITED_BURST = 10_000
"""«До насыщения»: безопасный потолок длины захода (упирание в него считается отдельно)."""

# Поля счётчика заходов по меткам.
(BS_BURSTS, BS_WITH_SWAP, BS_ATTEMPTS_SUM, BS_ATTEMPTS_MAX, BS_SWAPS_SUM, BS_SWAPS_MAX,
 BS_CUT) = range(7)
BS_FIELDS = (
    "bursts", "bursts_with_swap", "attempts_sum", "attempts_max", "swaps_sum", "swaps_max",
    "cut_by_limit",
)

# Столбцы целочисленной истории близнеца в режиме заходов.
(BH_BURST, BH_STEP, BH_POSITION, BH_SIDE, BH_ACTION, BH_REASON, BH_INITIATOR, BH_TARGET,
 BH_PARTNER, BH_POINTER_BEFORE, BH_POINTER_AFTER, BH_SWAPS) = range(12)
BH_COLUMNS = 12


@dataclass(frozen=True)
class BurstStep:
    """Одна попытка в режиме заходов (одинаковый вид у эталона и близнеца).

    ``burst`` — номер захода (с 1), ``step`` — номер попытки внутри захода (с 1),
    ``position`` — позиция клетки перед попыткой. ``rng_before`` первой попытки захода —
    состояние до выбора позиции (как в истории движка), у остальных — до монетки. Остальное — как у ``cells.Attempt``.
    """

    index: int
    burst: int
    step: int
    rng_before: int
    position: int
    side: int | None
    initiator: int
    action: Action
    reason: Reason
    target: int | None
    partner: int | None
    pointer_before: int | None
    pointer_after: int | None
    swaps: int
    rng_after: int
    order: tuple[int, ...]


@dataclass(frozen=True)
class BurstRun:
    """Итог прогона в режиме заходов.

    ``stats`` — метки × len(BS_FIELDS) (int64); ``swap_hist[c, k]`` — сколько заходов
    клеток метки с кодом c сделали ровно k обменов (k от 0 до N, больше N — в N).
    """

    result: RunResult
    history: list[BurstStep] | None
    stats: np.ndarray
    swap_hist: np.ndarray
    label_order: tuple[int, ...]


def check_burst_limit(burst_limit: object) -> None:
    if isinstance(burst_limit, bool) or not isinstance(burst_limit, int) or burst_limit < 1:
        raise ValueError(f"длина захода должна быть целым >= 1, получено {burst_limit!r}")


def can_act(cells: Sequence[Cell], position: int, last_swap: bool) -> bool:
    """Может ли клетка на ``position`` продолжать заход (правила — в описании выше)."""
    n = len(cells)
    cell = cells[position]
    value = cell.value
    if cell.rule is Rule.BUBBLE:
        return (position > 0 and value < cells[position - 1].value) or (
            position < n - 1 and value > cells[position + 1].value
        )
    if cell.rule is Rule.INSERTION:
        return last_swap and position > 0 and value < cells[position - 1].value
    pointer = cell.pointer
    return pointer is not None and 0 <= pointer < n and pointer != position


def run_bursts(
    cells: list[Cell],
    rng: SplitMix64,
    burst_limit: int,
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
) -> BurstRun:
    """Эталон на Python: цикл заходов над ``cells`` (меняется на месте)."""
    check_queue(cells)
    check_non_negative("лимит попыток", max_attempts)
    check_burst_limit(burst_limit)
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    rng_start = rng.state
    snapshots: list[tuple[int, ...]] | None = [] if record_snapshots else None
    history: list[BurstStep] | None = [] if record_history else None
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)

    bad = [cells[i].value > cells[i + 1].value for i in range(n - 1)]
    unsorted_pairs = sum(bad)
    attempts = 0
    swaps = 0
    bursts = 0

    while unsorted_pairs > 0 and attempts < max_attempts:
        bursts += 1
        rng_before = rng.state  # первая попытка захода — с выбора позиции, как в движке
        position = rng.rand_below(n)
        c = code[cells[position].label]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if step > 0:
                rng_before = rng.state
            attempts += 1
            step += 1
            side = None
            if cells[position].rule is Rule.BUBBLE:
                side = RIGHT if rng.rand_bit() else LEFT
            before = position
            result = attempt(cells, position, side)
            swapped = result.action is Action.SWAP
            if swapped:
                assert result.target is not None
                swaps += 1
                burst_swaps += 1
                for k in {position - 1, position, result.target - 1, result.target}:
                    if 0 <= k < n - 1:
                        now = cells[k].value > cells[k + 1].value
                        unsorted_pairs += now - bad[k]
                        bad[k] = now
                if snapshots is not None:
                    snapshots.append(tuple(x.cell_id for x in cells))
                position = result.target
            if history is not None:
                history.append(BurstStep(
                    index=attempts, burst=bursts, step=step, rng_before=rng_before,
                    position=before, side=side, initiator=result.initiator,
                    action=result.action, reason=result.reason, target=result.target,
                    partner=result.partner, pointer_before=result.pointer_before,
                    pointer_after=result.pointer_after, swaps=swaps, rng_after=rng.state,
                    order=tuple(x.cell_id for x in cells),
                ))
            if unsorted_pairs == 0 or attempts >= max_attempts:
                break
            if not can_act(cells, position, swapped):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, BS_BURSTS] += 1
        stats[c, BS_WITH_SWAP] += burst_swaps > 0
        stats[c, BS_ATTEMPTS_SUM] += step
        stats[c, BS_ATTEMPTS_MAX] = max(stats[c, BS_ATTEMPTS_MAX], step)
        stats[c, BS_SWAPS_SUM] += burst_swaps
        stats[c, BS_SWAPS_MAX] = max(stats[c, BS_SWAPS_MAX], burst_swaps)
        stats[c, BS_CUT] += cut
        swap_hist[c, min(burst_swaps, n)] += 1

    stop = Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT
    result_run = RunResult(
        seed=seed, start=start, rng_start=rng_start, final=cells, rng_final=rng.state,
        attempts=attempts, swaps=swaps, stop=stop, max_attempts=max_attempts,
        snapshots=snapshots, history=None,
    )
    return BurstRun(result_run, history, stats, swap_hist, label_order)


@njit(cache=True)
def _can_act(values, rules, pointers, position, last_swap):
    n = values.shape[0]
    value = values[position]
    rule = rules[position]
    if rule == BUBBLE:
        return (position > 0 and value < values[position - 1]) or (
            position < n - 1 and value > values[position + 1]
        )
    if rule == INSERTION:
        return last_swap and position > 0 and value < values[position - 1]
    pointer = pointers[position]
    return 0 <= pointer < n and pointer != position


@njit(cache=True)
def _run_bursts(
    ids, values, rules, codes, pointers, state, max_attempts, burst_limit,
    record_snapshots, snapshots, stats, swap_hist,
    record_history, hist_int, hist_rng, hist_ids,
):
    """Цикл заходов. Возвращает (попытки, обмены, сортирована ли, состояние ГСЧ, статус)."""
    n = values.shape[0]
    bad = np.zeros(max(n - 1, 0), dtype=np.bool_)
    unsorted_pairs = 0
    for k in range(n - 1):
        if values[k] > values[k + 1]:
            bad[k] = True
            unsorted_pairs += 1

    attempts = 0
    swaps = 0
    bursts = 0
    status = STATUS_OK
    while unsorted_pairs > 0 and attempts < max_attempts and status == STATUS_OK:
        bursts += 1
        rng_before = state  # первая попытка захода — с выбора позиции, как в движке
        state, position = rng_rand_below(state, n)
        c = codes[position]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if record_history and attempts >= hist_int.shape[0]:
                status = STATUS_HISTORY_FULL
                break
            if step > 0:
                rng_before = state
            attempts += 1
            step += 1
            side = 0
            if rules[position] == BUBBLE:
                state, bit = rng_rand_bit(state)
                side = 1 if bit == 1 else -1
            before = position
            initiator = ids[position]
            action, reason, target, partner, p_before, p_after = _attempt(
                ids, values, rules, codes, pointers, position, side
            )
            swapped = action == SWAP
            if swapped:
                swaps += 1
                burst_swaps += 1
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
                position = target
            if record_history:
                row = attempts - 1
                hist_rng[row, 0] = rng_before
                hist_rng[row, 1] = state
                hist_int[row, 0] = bursts
                hist_int[row, 1] = step
                hist_int[row, 2] = before
                hist_int[row, 3] = side
                hist_int[row, 4] = action
                hist_int[row, 5] = reason
                hist_int[row, 6] = initiator
                hist_int[row, 7] = target
                hist_int[row, 8] = partner
                hist_int[row, 9] = p_before
                hist_int[row, 10] = p_after
                hist_int[row, 11] = swaps
                hist_ids[row, :] = ids
            if unsorted_pairs == 0 or attempts >= max_attempts:
                break
            if not _can_act(values, rules, pointers, position, swapped):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, 0] += 1
        if burst_swaps > 0:
            stats[c, 1] += 1
        stats[c, 2] += step
        if step > stats[c, 3]:
            stats[c, 3] = step
        stats[c, 4] += burst_swaps
        if burst_swaps > stats[c, 5]:
            stats[c, 5] = burst_swaps
        if cut:
            stats[c, 6] += 1
        swap_hist[c, min(burst_swaps, n)] += 1

    return attempts, swaps, unsorted_pairs == 0, state, status


def _decode_bursts(hist_int: np.ndarray, hist_rng: np.ndarray, hist_ids: np.ndarray) -> list[BurstStep]:
    steps = []
    for row in range(hist_int.shape[0]):
        h = [int(x) for x in hist_int[row]]
        reason = REASONS[h[BH_REASON]]
        has_pointer = h[BH_POINTER_BEFORE] != -1
        steps.append(BurstStep(
            index=row + 1,
            burst=h[BH_BURST],
            step=h[BH_STEP],
            rng_before=int(hist_rng[row, 0]),
            position=h[BH_POSITION],
            side=None if h[BH_SIDE] == 0 else h[BH_SIDE],
            initiator=h[BH_INITIATOR],
            action=ACTIONS[h[BH_ACTION]],
            reason=reason,
            target=None if reason in NO_TARGET else h[BH_TARGET],
            partner=None if h[BH_PARTNER] == -1 else h[BH_PARTNER],
            pointer_before=h[BH_POINTER_BEFORE] if has_pointer else None,
            pointer_after=h[BH_POINTER_AFTER] if has_pointer else None,
            swaps=h[BH_SWAPS],
            rng_after=int(hist_rng[row, 1]),
            order=tuple(int(x) for x in hist_ids[row]),
        ))
    return steps


def run_bursts_fast(
    cells: list[Cell],
    rng_state: int,
    burst_limit: int,
    *,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> BurstRun:
    """Как ``run_bursts``, но цикл заходов — в Numba (очередь ``cells`` не меняется)."""
    check_queue(cells)
    check_rng_state(rng_state)
    check_non_negative("лимит попыток", max_attempts)
    check_non_negative("ёмкость истории", history_capacity)
    check_burst_limit(burst_limit)
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    ids = np.array([c.cell_id for c in cells], dtype=np.int64)
    values = np.array([c.value for c in cells], dtype=np.int64)
    rules = np.array([RULE_CODES[c.rule] for c in cells], dtype=np.int64)
    codes = np.array([code[c.label] for c in cells], dtype=np.int64)
    pointers = np.array([-1 if c.pointer is None else c.pointer for c in cells], dtype=np.int64)

    snap_rows = inversions([c.value for c in cells]) if record_snapshots else 0
    snapshots = np.zeros((snap_rows, n), dtype=np.int64)
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    hist_rows = min(max_attempts, history_capacity) if record_history else 0
    hist_int = np.zeros((hist_rows, BH_COLUMNS), dtype=np.int64)
    hist_rng = np.zeros((hist_rows, 2), dtype=np.uint64)
    hist_ids = np.zeros((hist_rows, n), dtype=np.int64)

    attempts, swaps, done, state, status = _run_bursts(
        ids, values, rules, codes, pointers, np.uint64(rng_state), max_attempts, burst_limit,
        record_snapshots, snapshots, stats, swap_hist,
        record_history, hist_int, hist_rng, hist_ids,
    )
    if status == STATUS_SNAPSHOTS_FULL:
        raise RuntimeError("обменов больше, чем инверсий на старте: нарушено свойство движка")
    if status == STATUS_HISTORY_FULL:
        raise RuntimeError(f"история не поместилась в {hist_rows} попыток; увеличьте history_capacity")

    by_id = {c.cell_id: c for c in cells}
    final = []
    for k in range(n):
        base = by_id[int(ids[k])]
        pointer = int(pointers[k])
        final.append(replace(base, pointer=None if pointer == -1 else pointer))
    a = int(attempts)
    result = RunResult(
        seed=seed, start=start, rng_start=int(rng_state), final=final, rng_final=int(state),
        attempts=a, swaps=int(swaps), stop=Stop.SORTED if done else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=[tuple(int(x) for x in row) for row in snapshots[: int(swaps)]]
        if record_snapshots else None,
        history=None,
    )
    history = _decode_bursts(hist_int[:a], hist_rng[:a], hist_ids[:a]) if record_history else None
    return BurstRun(result, history, stats, swap_hist, label_order)


def run_seed_bursts(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    burst_limit: int,
    *,
    fast: bool = True,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = True,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> BurstRun:
    """Раскладка как у ``engine.run_seed`` (общая, Python), затем прогон заходами."""
    check_seed(seed)
    check_burst_limit(burst_limit)
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    if fast:
        return run_bursts_fast(
            cells, rng.state, burst_limit, seed=seed, max_attempts=max_attempts,
            record_snapshots=record_snapshots, record_history=record_history,
            history_capacity=history_capacity,
        )
    return run_bursts(
        cells, rng, burst_limit, seed=seed, max_attempts=max_attempts,
        record_snapshots=record_snapshots, record_history=record_history,
    )


# ---------------------------------------------------------------------------
# Общий прогон этапа 5: заходы + обмен «выбора» с равными + лимит обменов (задание 09)
# ---------------------------------------------------------------------------
#
# Вариант правила «выбора» ``selection_swap_equal``: знак «>=» заменён на «>». Клетка двигает
# указатель, только если её значение строго больше значения под указателем, и меняется
# местами, если оно меньше ИЛИ РАВНО (кроме pointer == pos). Обмен с равным не меняет
# последовательность значений и не уменьшает число инверсий, поэтому число обменов не
# ограничено стартовыми инверсиями: прогон с этим вариантом требует явного ``max_swaps``,
# а буфер обменов берётся по этому лимиту. Остальные правила и порядок расхода ГСЧ — как у
# режима заходов; при selection_swap_equal = False и без лимита обменов прогон совпадает с
# ``run_bursts`` (а при burst_limit = 1 — с базовым движком).
#
# Причина остановки (``stop_reason``): «sorted» — значения упорядочены по неубыванию (первое
# достижение); «swap_limit» — достигнут лимит обменов; «attempt_limit» — лимит попыток.
# В ``RunResult.stop`` лимит обменов виден как ATTEMPT_LIMIT (перечень остановок движка
# не меняется), точная причина — в ``VariantRun.stop_reason``.

STOP_REASONS = ("sorted", "swap_limit", "attempt_limit")
NO_SWAP_LIMIT = 2**62


def attempt_variant(cells: list[Cell], position: int, side: int | None, swap_equal: bool) -> Attempt:
    """Попытка клетки по правилу; у «выбора» при ``swap_equal`` — вариант с обменом с равными."""
    cell = cells[position]
    if not swap_equal or cell.rule is not Rule.SELECTION:
        return attempt(cells, position, side)
    if not 0 <= position < len(cells):
        raise IndexError(f"позиция {position} вне очереди длины {len(cells)}")
    pointer = cell.pointer
    assert pointer is not None
    base = dict(initiator=cell.cell_id, rule=cell.rule, position=position, pointer_before=pointer)
    if pointer == position:
        return Attempt(target=pointer, action=Action.NONE, reason=Reason.AT_POINTER, partner=None,
                       pointer_after=pointer, **base)
    if not 0 <= pointer < len(cells):
        return Attempt(target=None, action=Action.NONE, reason=Reason.POINTER_OUTSIDE, partner=None,
                       pointer_after=pointer, **base)
    other = cells[pointer]
    if cell.value > other.value:
        cell.pointer = pointer + 1
        return Attempt(target=pointer, action=Action.POINTER, reason=Reason.TARGET_NOT_BIGGER,
                       partner=None, pointer_after=pointer + 1, **base)
    cells[position], cells[pointer] = cells[pointer], cells[position]
    return Attempt(target=pointer, action=Action.SWAP, reason=Reason.TARGET_BIGGER,
                   partner=other.cell_id, pointer_after=pointer, **base)


@dataclass(frozen=True)
class VariantRun:
    """Итог общего прогона.

    ``swap_positions`` — S × 2 (int64): какие две позиции (a < b) поменялись в каждом обмене;
    ``equal_swaps[c]`` — сколько обменов метки c были с равным значением; ``stats`` и
    ``swap_hist`` — счётчик заходов, как у ``BurstRun``.
    """

    result: RunResult
    stop_reason: str
    swap_positions: np.ndarray
    history: list[BurstStep] | None
    stats: np.ndarray
    swap_hist: np.ndarray
    equal_swaps: np.ndarray
    label_order: tuple[int, ...]


def _swap_capacity(cells: Sequence[Cell], swap_equal: bool, max_swaps: int | None) -> int:
    if max_swaps is not None:
        check_non_negative("лимит обменов", max_swaps)
        return max_swaps
    if swap_equal:
        raise ValueError("при selection_swap_equal = True нужен явный лимит обменов max_swaps")
    return inversions([c.value for c in cells])


def _stop_reason(unsorted_pairs: int, swaps: int, max_swaps: int) -> str:
    if unsorted_pairs == 0:
        return "sorted"
    if swaps >= max_swaps:
        return "swap_limit"
    return "attempt_limit"


def _snapshots_from(start_ids: Sequence[int], swap_positions: np.ndarray) -> list[tuple[int, ...]]:
    order = list(start_ids)
    out = []
    for a, b in swap_positions.tolist():
        order[a], order[b] = order[b], order[a]
        out.append(tuple(order))
    return out


def run_variant(
    cells: list[Cell],
    rng: SplitMix64,
    *,
    burst_limit: int = 1,
    selection_swap_equal: bool = False,
    max_swaps: int | None = None,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
) -> VariantRun:
    """Эталон на Python: общий прогон над ``cells`` (меняется на месте)."""
    check_queue(cells)
    check_non_negative("лимит попыток", max_attempts)
    check_burst_limit(burst_limit)
    capacity = _swap_capacity(cells, selection_swap_equal, max_swaps)
    limit = NO_SWAP_LIMIT if max_swaps is None else max_swaps
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    rng_start = rng.state
    history: list[BurstStep] | None = [] if record_history else None
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    equal_swaps = np.zeros(len(label_order), dtype=np.int64)
    positions: list[tuple[int, int]] = []

    bad = [cells[i].value > cells[i + 1].value for i in range(n - 1)]
    unsorted_pairs = sum(bad)
    attempts = 0
    swaps = 0
    bursts = 0

    while unsorted_pairs > 0 and attempts < max_attempts and swaps < limit:
        bursts += 1
        rng_before = rng.state
        position = rng.rand_below(n)
        c = code[cells[position].label]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if step > 0:
                rng_before = rng.state
            attempts += 1
            step += 1
            side = None
            if cells[position].rule is Rule.BUBBLE:
                side = RIGHT if rng.rand_bit() else LEFT
            before = position
            value = cells[position].value
            result = attempt_variant(cells, position, side, selection_swap_equal)
            swapped = result.action is Action.SWAP
            if swapped:
                assert result.target is not None
                if len(positions) >= capacity:
                    raise RuntimeError("обменов больше, чем вмещает буфер: нарушено свойство движка")
                swaps += 1
                burst_swaps += 1
                if cells[position].value == value:
                    equal_swaps[c] += 1
                for k in {position - 1, position, result.target - 1, result.target}:
                    if 0 <= k < n - 1:
                        now = cells[k].value > cells[k + 1].value
                        unsorted_pairs += now - bad[k]
                        bad[k] = now
                positions.append((min(position, result.target), max(position, result.target)))
                position = result.target
            if history is not None:
                history.append(BurstStep(
                    index=attempts, burst=bursts, step=step, rng_before=rng_before,
                    position=before, side=side, initiator=result.initiator,
                    action=result.action, reason=result.reason, target=result.target,
                    partner=result.partner, pointer_before=result.pointer_before,
                    pointer_after=result.pointer_after, swaps=swaps, rng_after=rng.state,
                    order=tuple(x.cell_id for x in cells),
                ))
            if unsorted_pairs == 0 or attempts >= max_attempts or swaps >= limit:
                break
            if not can_act(cells, position, swapped):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, BS_BURSTS] += 1
        stats[c, BS_WITH_SWAP] += burst_swaps > 0
        stats[c, BS_ATTEMPTS_SUM] += step
        stats[c, BS_ATTEMPTS_MAX] = max(stats[c, BS_ATTEMPTS_MAX], step)
        stats[c, BS_SWAPS_SUM] += burst_swaps
        stats[c, BS_SWAPS_MAX] = max(stats[c, BS_SWAPS_MAX], burst_swaps)
        stats[c, BS_CUT] += cut
        swap_hist[c, min(burst_swaps, n)] += 1

    swap_positions = np.array(positions, dtype=np.int64).reshape(-1, 2)
    result_run = RunResult(
        seed=seed, start=start, rng_start=rng_start, final=cells, rng_final=rng.state,
        attempts=attempts, swaps=swaps,
        stop=Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=_snapshots_from([c.cell_id for c in start], swap_positions) if record_snapshots else None,
        history=None,
    )
    return VariantRun(result_run, _stop_reason(unsorted_pairs, swaps, limit), swap_positions, history,
                      stats, swap_hist, equal_swaps, label_order)


@njit(cache=True)
def _attempt_variant(ids, values, rules, codes, pointers, position, side, swap_equal):
    """Как ``engine_fast._attempt``; у «выбора» при ``swap_equal`` — обмен с равными."""
    if not swap_equal or rules[position] != SELECTION:
        return _attempt(ids, values, rules, codes, pointers, position, side)
    n = values.shape[0]
    pointer = pointers[position]
    if pointer == position:
        return NONE, R_AT_POINTER, pointer, -1, pointer, pointer
    if pointer < 0 or pointer >= n:
        return NONE, R_POINTER_OUTSIDE, -1, -1, pointer, pointer
    if values[position] > values[pointer]:
        pointers[position] = pointer + 1
        return POINTER, R_TARGET_NOT_BIGGER, pointer, -1, pointer, pointer + 1
    partner = ids[pointer]
    _swap(ids, values, rules, codes, pointers, position, pointer)
    return SWAP, R_TARGET_BIGGER, pointer, partner, pointer, pointer


@njit(cache=True)
def _run_variant(
    ids, values, rules, codes, pointers, state, max_attempts, burst_limit, swap_equal, max_swaps,
    swap_buf, stats, swap_hist, equal_swaps,
    record_history, hist_int, hist_rng, hist_ids,
):
    """Общий цикл. Возвращает (попытки, обмены, неупорядоченных пар, состояние ГСЧ, статус)."""
    n = values.shape[0]
    bad = np.zeros(max(n - 1, 0), dtype=np.bool_)
    unsorted_pairs = 0
    for k in range(n - 1):
        if values[k] > values[k + 1]:
            bad[k] = True
            unsorted_pairs += 1

    attempts = 0
    swaps = 0
    bursts = 0
    status = STATUS_OK
    while unsorted_pairs > 0 and attempts < max_attempts and swaps < max_swaps and status == STATUS_OK:
        bursts += 1
        rng_before = state
        state, position = rng_rand_below(state, n)
        c = codes[position]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if record_history and attempts >= hist_int.shape[0]:
                status = STATUS_HISTORY_FULL
                break
            if step > 0:
                rng_before = state
            attempts += 1
            step += 1
            side = 0
            if rules[position] == BUBBLE:
                state, bit = rng_rand_bit(state)
                side = 1 if bit == 1 else -1
            before = position
            initiator = ids[position]
            value = values[position]
            action, reason, target, partner, p_before, p_after = _attempt_variant(
                ids, values, rules, codes, pointers, position, side, swap_equal
            )
            swapped = action == SWAP
            if swapped:
                if swaps >= swap_buf.shape[0]:
                    status = STATUS_SNAPSHOTS_FULL
                    break
                swap_buf[swaps, 0] = min(position, target)
                swap_buf[swaps, 1] = max(position, target)
                swaps += 1
                burst_swaps += 1
                if values[position] == value:
                    equal_swaps[c] += 1
                for k in (position - 1, position, target - 1, target):
                    if 0 <= k < n - 1:
                        now = values[k] > values[k + 1]
                        if now != bad[k]:
                            unsorted_pairs += 1 if now else -1
                            bad[k] = now
                position = target
            if record_history:
                row = attempts - 1
                hist_rng[row, 0] = rng_before
                hist_rng[row, 1] = state
                hist_int[row, 0] = bursts
                hist_int[row, 1] = step
                hist_int[row, 2] = before
                hist_int[row, 3] = side
                hist_int[row, 4] = action
                hist_int[row, 5] = reason
                hist_int[row, 6] = initiator
                hist_int[row, 7] = target
                hist_int[row, 8] = partner
                hist_int[row, 9] = p_before
                hist_int[row, 10] = p_after
                hist_int[row, 11] = swaps
                hist_ids[row, :] = ids
            if unsorted_pairs == 0 or attempts >= max_attempts or swaps >= max_swaps:
                break
            if not _can_act(values, rules, pointers, position, swapped):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, 0] += 1
        if burst_swaps > 0:
            stats[c, 1] += 1
        stats[c, 2] += step
        if step > stats[c, 3]:
            stats[c, 3] = step
        stats[c, 4] += burst_swaps
        if burst_swaps > stats[c, 5]:
            stats[c, 5] = burst_swaps
        if cut:
            stats[c, 6] += 1
        swap_hist[c, min(burst_swaps, n)] += 1

    return attempts, swaps, unsorted_pairs, state, status


def run_variant_fast(
    cells: list[Cell],
    rng_state: int,
    *,
    burst_limit: int = 1,
    selection_swap_equal: bool = False,
    max_swaps: int | None = None,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> VariantRun:
    """Как ``run_variant``, но цикл — в Numba (очередь ``cells`` не меняется)."""
    check_queue(cells)
    check_rng_state(rng_state)
    check_non_negative("лимит попыток", max_attempts)
    check_non_negative("ёмкость истории", history_capacity)
    check_burst_limit(burst_limit)
    if not isinstance(selection_swap_equal, bool):
        raise ValueError("selection_swap_equal должно быть bool")
    capacity = _swap_capacity(cells, selection_swap_equal, max_swaps)
    limit = NO_SWAP_LIMIT if max_swaps is None else max_swaps
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    ids = np.array([c.cell_id for c in cells], dtype=np.int64)
    values = np.array([c.value for c in cells], dtype=np.int64)
    rules = np.array([RULE_CODES[c.rule] for c in cells], dtype=np.int64)
    codes = np.array([code[c.label] for c in cells], dtype=np.int64)
    pointers = np.array([-1 if c.pointer is None else c.pointer for c in cells], dtype=np.int64)

    swap_buf = np.zeros((capacity, 2), dtype=np.int64)
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    equal_swaps = np.zeros(len(label_order), dtype=np.int64)
    hist_rows = min(max_attempts, history_capacity) if record_history else 0
    hist_int = np.zeros((hist_rows, BH_COLUMNS), dtype=np.int64)
    hist_rng = np.zeros((hist_rows, 2), dtype=np.uint64)
    hist_ids = np.zeros((hist_rows, n), dtype=np.int64)

    attempts, swaps, unsorted_pairs, state, status = _run_variant(
        ids, values, rules, codes, pointers, np.uint64(rng_state), max_attempts, burst_limit,
        selection_swap_equal, limit, swap_buf, stats, swap_hist, equal_swaps,
        record_history, hist_int, hist_rng, hist_ids,
    )
    if status == STATUS_SNAPSHOTS_FULL:
        raise RuntimeError("обменов больше, чем вмещает буфер: нарушено свойство движка")
    if status == STATUS_HISTORY_FULL:
        raise RuntimeError(f"история не поместилась в {hist_rows} попыток; увеличьте history_capacity")

    by_id = {c.cell_id: c for c in cells}
    final = []
    for k in range(n):
        base = by_id[int(ids[k])]
        pointer = int(pointers[k])
        final.append(replace(base, pointer=None if pointer == -1 else pointer))
    a, s = int(attempts), int(swaps)
    swap_positions = swap_buf[:s].copy()
    result = RunResult(
        seed=seed, start=start, rng_start=int(rng_state), final=final, rng_final=int(state),
        attempts=a, swaps=s, stop=Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=_snapshots_from([c.cell_id for c in start], swap_positions) if record_snapshots else None,
        history=None,
    )
    history = _decode_bursts(hist_int[:a], hist_rng[:a], hist_ids[:a]) if record_history else None
    return VariantRun(result, _stop_reason(int(unsorted_pairs), s, limit), swap_positions, history,
                      stats, swap_hist, equal_swaps, label_order)


def tie_break_values(cells: Sequence[Cell], rng: SplitMix64) -> list[int]:
    """Фиксированное разрешение ничьих: ключ = K·value + ранг (K — наибольшее число копий).

    Копиям каждого значения (по возрастанию значения; копии — слева направо в очереди)
    раздаются ранги 0..k−1, перемешанные ``rng.shuffle``. Ключи уникальны, ``key // K`` —
    исходное значение.
    """
    by_value: dict[int, list[int]] = {}
    for position, cell in enumerate(cells):
        by_value.setdefault(cell.value, []).append(position)
    k_max = max(len(p) for p in by_value.values())
    keys = [0] * len(cells)
    for value in sorted(by_value):
        positions = by_value[value]
        ranks = list(range(len(positions)))
        rng.shuffle(ranks)
        for position, rank in zip(positions, ranks):
            keys[position] = k_max * value + rank
    return keys


def run_seed_variant(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    *,
    burst_limit: int = 1,
    selection_swap_equal: bool = False,
    max_swaps: int | None = None,
    tie_break_seed: int | None = None,
    fast: bool = True,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> VariantRun:
    """Раскладка как у ``engine.run_seed``; при ``tie_break_seed`` значения заменяются ключами
    ``tie_break_values`` (их ГСЧ — отдельный ``SplitMix64(tie_break_seed)``, поток прогона
    не трогается: старт по значениям // K и по меткам тот же, что без разрешения ничьих)."""
    check_seed(seed)
    check_burst_limit(burst_limit)
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    if tie_break_seed is not None:
        check_seed(tie_break_seed)
        keys = tie_break_values(cells, SplitMix64(tie_break_seed))
        cells = [replace(c, value=key) for c, key in zip(cells, keys)]
    kwargs = dict(burst_limit=burst_limit, selection_swap_equal=selection_swap_equal,
                  max_swaps=max_swaps, seed=seed, max_attempts=max_attempts,
                  record_snapshots=record_snapshots, record_history=record_history)
    if fast:
        return run_variant_fast(cells, rng.state, history_capacity=history_capacity, **kwargs)
    return run_variant(cells, rng, **kwargs)


# ---------------------------------------------------------------------------
# Лёгкие траектории и кадры по позициям обменов
# ---------------------------------------------------------------------------


def light_trajectory(run: VariantRun) -> "Trajectory":
    """Траектория без кадров: ``frames`` — только старт (1 × N), всё остальное по обменам.

    Профили, эпизоды соседства и перекрашивание работают по позициям обменов; кадры
    нужны только ``frame_labels`` — их даёт ``frames_at`` прокруткой обменов. Вызов
    ``frame_labels(k)`` при k > 0 у такой траектории падает с IndexError.
    """
    from src.aggregation import Trajectory

    start = run.result.start
    n = len(start)
    frames = np.arange(n, dtype=np.int64).reshape(1, n)
    frames.setflags(write=False)
    pairs = tuple((int(a), int(b)) for a, b in run.swap_positions.tolist())
    return Trajectory(tuple(c.cell_id for c in start), tuple(c.label for c in start), frames, pairs)


@njit(cache=True)
def _frames_at(n, swaps, ks, out):
    order = np.arange(n)
    k = 0
    j = 0
    while j < ks.shape[0] and ks[j] == 0:
        out[j, :] = order
        j += 1
    while j < ks.shape[0]:
        a, b = swaps[k, 0], swaps[k, 1]
        order[a], order[b] = order[b], order[a]
        k += 1
        while j < ks.shape[0] and ks[j] == k:
            out[j, :] = order
            j += 1


def frames_at(n: int, swap_positions: np.ndarray, ks: Sequence[int]) -> np.ndarray:
    """Кадры (внутренние номера клеток по позициям) в моменты ``ks`` (0..S, любые, с повторами)."""
    ks_arr = np.asarray(ks, dtype=np.int64)
    s = swap_positions.shape[0]
    if ks_arr.size and (ks_arr.min() < 0 or ks_arr.max() > s):
        raise ValueError(f"кадр вне 0..{s}")
    order = np.argsort(ks_arr, kind="stable")
    out_sorted = np.zeros((ks_arr.size, n), dtype=np.int64)
    _frames_at(n, np.asarray(swap_positions, dtype=np.int64).reshape(-1, 2), ks_arr[order], out_sorted)
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def first_sorted_frame(values: Sequence[int], swap_positions: np.ndarray) -> int | None:
    """Первый кадр, на котором ``values`` (по стартовым позициям) упорядочены по неубыванию."""
    vals = list(values)
    n = len(vals)
    bad = [vals[i] > vals[i + 1] for i in range(n - 1)]
    unsorted_pairs = sum(bad)
    if unsorted_pairs == 0:
        return 0
    for k, (a, b) in enumerate(swap_positions.tolist(), start=1):
        vals[a], vals[b] = vals[b], vals[a]
        for p in {a - 1, a, b - 1, b}:
            if 0 <= p < n - 1:
                now = vals[p] > vals[p + 1]
                unsorted_pairs += now - bad[p]
                bad[p] = now
        if unsorted_pairs == 0:
            return k
    return None


# ---------------------------------------------------------------------------
# Диагностика блоков равных значений
# ---------------------------------------------------------------------------


def block_index(values: Sequence[int]) -> np.ndarray:
    """Номер блока позиции — ранг её значения среди различных значений (0, 1, ...)."""
    vals = np.asarray(values, dtype=np.int64)
    return np.searchsorted(np.unique(vals), vals).astype(np.int64)


@dataclass(frozen=True)
class BlockPairs:
    """Совпадающие соседние пары внутри блоков равных значений и на границах между ними."""

    inside_pairs: int
    inside_match: int
    boundary_pairs: int
    boundary_match: int
    inside_expected: float  # ожидание совпадений внутри при перемешивании внутри блоков

    @property
    def inside_share(self) -> float:
        return self.inside_match / self.inside_pairs if self.inside_pairs else float("nan")

    @property
    def boundary_share(self) -> float:
        return self.boundary_match / self.boundary_pairs if self.boundary_pairs else float("nan")


def block_pairs(codes: Sequence[int], values: Sequence[int]) -> BlockPairs:
    """Пара (p, p+1) — «внутри», если значения равны, иначе «граница».

    ``inside_expected`` = Σ по блокам Σ по меткам k(k − 1) / B: ожидаемое число совпадающих
    соседних пар внутри блоков, если перемешать метки внутри каждого блока (блок — участок
    подряд идущих равных значений длины B с k клетками метки).
    """
    c = np.asarray(codes, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    same_value = v[:-1] == v[1:]
    match = c[:-1] == c[1:]
    expected = 0.0
    start = 0
    n = len(v)
    for p in range(1, n + 1):
        if p == n or v[p] != v[start]:
            size = p - start
            if size > 1:
                counts = np.bincount(c[start:p])
                expected += float((counts * (counts - 1)).sum()) / size
            start = p
    return BlockPairs(int(same_value.sum()), int((match & same_value).sum()),
                      int((~same_value).sum()), int((match & ~same_value).sum()), expected)


def block_position_profile(codes: Sequence[int], values: Sequence[int], n_labels: int) -> np.ndarray:
    """B × n_labels: сколько клеток каждой метки стоит на j-м месте блока (j = 0..B−1 слева).

    Значения должны быть упорядочены, а блоки — одной длины B.
    """
    c = np.asarray(codes, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    if np.any(v[:-1] > v[1:]):
        raise ValueError("значения не упорядочены")
    _, sizes = np.unique(v, return_counts=True)
    if len(set(sizes.tolist())) != 1:
        raise ValueError("блоки разной длины")
    b = int(sizes[0])
    out = np.zeros((b, n_labels), dtype=np.int64)
    for p in range(len(v)):
        out[p % b, c[p]] += 1
    return out


@dataclass(frozen=True)
class BlockEntry:
    """Вход клеток в свой итоговый блок (по внутренним номерам — стартовым позициям).

    ``first[i]`` — первый кадр, на котором клетка i стоит в своём блоке (0, если стартовала
    в нём; −1, если не была ни разу); ``last[i]`` — кадр последнего входа, после которого
    она до конца прогона не выходила (−1, если на последнем кадре она вне блока);
    ``exits[i]`` — сколько раз клетка выходила из блока.
    """

    first: np.ndarray
    last: np.ndarray
    exits: np.ndarray


def block_entry(values: Sequence[int], swap_positions: np.ndarray) -> BlockEntry:
    """Итоговый блок клетки со значением v — позиции [#значений < v, #значений <= v)."""
    vals = np.asarray(values, dtype=np.int64)
    n = len(vals)
    sorted_vals = np.sort(vals)
    lo = np.searchsorted(sorted_vals, vals, side="left")
    hi = np.searchsorted(sorted_vals, vals, side="right")
    pos = np.arange(n)
    cell_at = np.arange(n)
    inside = (lo <= pos) & (pos < hi)
    first = np.where(inside, 0, -1).astype(np.int64)
    last = np.where(inside, 0, -1).astype(np.int64)
    exits = np.zeros(n, dtype=np.int64)
    for k, (a, b) in enumerate(swap_positions.tolist(), start=1):
        i, j = cell_at[a], cell_at[b]
        cell_at[a], cell_at[b] = j, i
        pos[i], pos[j] = b, a
        for cell in (i, j):
            now = bool(lo[cell] <= pos[cell] < hi[cell])
            if now and not inside[cell]:
                if first[cell] < 0:
                    first[cell] = k
                last[cell] = k
            elif inside[cell] and not now:
                exits[cell] += 1
                last[cell] = -1
            inside[cell] = now
    return BlockEntry(first, last, exits)


@njit(cache=True)
def _value_changes(values, swaps):
    last = 0
    for k in range(swaps.shape[0]):
        a, b = swaps[k, 0], swaps[k, 1]
        if values[a] != values[b]:
            last = k + 1
        values[a], values[b] = values[b], values[a]
    return last


def value_changes(values: Sequence[int], swap_positions: np.ndarray) -> tuple[int, np.ndarray]:
    """(номер последнего обмена неравных значений — 0, если таких не было; значения по
    позициям после всех обменов). После этого кадра последовательность значений не менялась."""
    vals = np.array(values, dtype=np.int64)
    last = _value_changes(vals, np.asarray(swap_positions, dtype=np.int64).reshape(-1, 2))
    return int(last), vals


# ---------------------------------------------------------------------------
# Встречные цели: направление каждой клетки (задание 10)
# ---------------------------------------------------------------------------
#
# У каждой клетки своё направление: reverse = False — по возрастанию (↑), True — по убыванию
# (↓). Направление движется вместе с клеткой. Правила при reverse = True — буквально как в
# коде авторов (BubbleSortCell, InsertionSortCell, SelectionSortCell):
#
# * Пузырёк ↓: справа — обмен, если сосед строго больше; слева — если строго меньше.
#   should_move: хотя бы один сосед нарушает убывание.
# * Вставка ↓: префикс 0..pos−1 упорядочен по НЕВОЗРАСТАНИЮ (иначе ничего); смотрит
#   по-прежнему влево, обмен, если её значение строго больше левого соседа.
#   should_move: префикс невозрастающий, pos > 0 и значение больше левого.
# * Выбор ↓: указатель стартует с N − 1. pointer == pos или указатель вне [0, N − 1] —
#   ничего. Сравнение то же, что у ↑: если значение >= значения под указателем, указатель
#   сдвигается на −1 (у ↑ на +1), иначе — обмен с хозяином позиции указателя.
#   should_move: 0 <= pointer < N и pointer != pos.
# При reverse = False правила — базовые (``cells.attempt`` / ``engine_fast._attempt``).
#
# Инвариант «указатель не правее своей клетки» при встречных целях не выполняется, поэтому
# очередь проверяется без него (указатель — любое целое). Обмены «выбора» считаются
# отдельно: всего, «с обратной стороны» (у ↑ при pointer > pos, у ↓ при pointer < pos) и
# сдвиги указателя.
#
# Остановка — по первому из событий:
#   «frozen» — ни одна клетка не хочет ходить (no_cells_should_move авторов); при таком
#              состоянии ни одна попытка не меняет ни очередь, ни указатели;
#   «sorted» — только при stop_when_sorted = True: значения упорядочены по неубыванию
#              (для сверки с базовым движком и режимом заходов);
#   «swap_limit» — достигнут max_swaps; «attempt_limit» — достигнут max_attempts.
# Состояние «замороженности» пересчитывается после каждой попытки, изменившей очередь или
# указатель (попытка без действия его не меняет), и проверяется до первой попытки.
# Расход ГСЧ — как в режиме заходов: при всех reverse = False и stop_when_sorted = True прогон
# побитно совпадает с ``run_bursts`` (а при burst_limit = 1 — с базовым движком), пока не
# встретится замороженное неотсортированное состояние (у базового движка его не бывает на
# проверенных раскладах).

DIR_STOP_REASONS = ("frozen", "sorted", "swap_limit", "attempt_limit")
UP, DOWN = 0, 1
NO_POINTER = -(2**62)
"""Метка «указателя нет» в истории близнеца: −1 при встречных целях — настоящий указатель."""
SEL_SWAPS, SEL_REVERSE_SIDE, SEL_POINTER_MOVES = range(3)
SEL_FIELDS = ("swaps", "reverse_side_swaps", "pointer_moves")


def start_pointer(n: int, reverse: bool) -> int:
    """Стартовый указатель «выбора»: 0 у ↑, N − 1 у ↓ (как ideal_position у авторов)."""
    return n - 1 if reverse else 0


def check_directional(cells: Sequence[Cell], directions: Sequence[bool]) -> None:
    """Очередь со встречными целями: поля как у ``check_queue``, но указатель — любое целое."""
    if len(directions) != len(cells):
        raise ValueError(f"направлений {len(directions)}, а клеток {len(cells)}")
    for d in directions:
        if not isinstance(d, (bool, np.bool_)):
            raise ValueError(f"направление должно быть bool, получено {d!r}")
    for cell in cells:
        if isinstance(cell, Cell) and cell.rule is Rule.SELECTION:
            check_int("указатель", cell.pointer)
    check_queue([replace(c, pointer=0) if isinstance(c, Cell) and c.rule is Rule.SELECTION else c
                 for c in cells])


def _mk_attempt(cell: Cell, position: int, target: int | None, action: Action, reason: Reason,
                partner: int | None = None, pointer_before: int | None = None) -> Attempt:
    return Attempt(initiator=cell.cell_id, rule=cell.rule, position=position, target=target,
                   action=action, reason=reason, partner=partner, pointer_before=pointer_before,
                   pointer_after=cell.pointer)


def attempt_directional(cells: list[Cell], position: int, side: int | None, reverse: bool) -> Attempt:
    """Одна попытка клетки с направлением ``reverse``; при False — базовое ``cells.attempt``."""
    if not reverse:
        return attempt(cells, position, side)
    n = len(cells)
    if not 0 <= position < n:
        raise IndexError(f"позиция {position} вне очереди длины {n}")
    cell = cells[position]
    if cell.rule is Rule.BUBBLE:
        if side not in (LEFT, RIGHT):
            raise ValueError("для пузырька сторона задаётся явно: LEFT или RIGHT")
        target = position + side
        if not 0 <= target < n:
            return _mk_attempt(cell, position, None, Action.NONE, Reason.EDGE)
        other = cells[target]
        out_of_order = cell.value < other.value if side == RIGHT else cell.value > other.value
        if not out_of_order:
            return _mk_attempt(cell, position, target, Action.NONE, Reason.IN_ORDER)
        cells[position], cells[target] = other, cell
        return _mk_attempt(cell, position, target, Action.SWAP, Reason.OUT_OF_ORDER, other.cell_id)
    if side is not None:
        raise ValueError("сторона задаётся только для пузырька")
    if cell.rule is Rule.INSERTION:
        for i in range(1, position):
            if cells[i].value > cells[i - 1].value:
                return _mk_attempt(cell, position, None, Action.NONE, Reason.PREFIX_UNSORTED)
        if position == 0:
            return _mk_attempt(cell, position, None, Action.NONE, Reason.EDGE)
        target = position - 1
        other = cells[target]
        if not cell.value > other.value:
            return _mk_attempt(cell, position, target, Action.NONE, Reason.IN_ORDER)
        cells[position], cells[target] = other, cell
        return _mk_attempt(cell, position, target, Action.SWAP, Reason.OUT_OF_ORDER, other.cell_id)
    pointer = cell.pointer
    assert pointer is not None
    if pointer == position:
        return _mk_attempt(cell, position, pointer, Action.NONE, Reason.AT_POINTER, pointer_before=pointer)
    if not 0 <= pointer < n:
        return _mk_attempt(cell, position, None, Action.NONE, Reason.POINTER_OUTSIDE, pointer_before=pointer)
    other = cells[pointer]
    if cell.value >= other.value:  # сравнение у авторов не развёрнуто
        cell.pointer = pointer - 1
        return _mk_attempt(cell, position, pointer, Action.POINTER, Reason.TARGET_NOT_BIGGER,
                           pointer_before=pointer)
    cells[position], cells[pointer] = other, cell
    return _mk_attempt(cell, position, pointer, Action.SWAP, Reason.TARGET_BIGGER, other.cell_id,
                       pointer_before=pointer)


def _prefix_ends(values: Sequence[int]) -> tuple[int, int]:
    """(up, down): префиксы 0..up−1 неубывающий и 0..down−1 невозрастающий — наибольшие."""
    n = len(values)
    up = down = min(n, 1)
    while up < n and values[up] >= values[up - 1]:
        up += 1
    while down < n and values[down] <= values[down - 1]:
        down += 1
    return up, down


def should_move(cells: Sequence[Cell], position: int, reverse: bool,
                prefix_ends: tuple[int, int] | None = None) -> bool:
    """``should_move`` авторов для клетки на ``position`` с направлением ``reverse``."""
    n = len(cells)
    cell = cells[position]
    v = cell.value
    if cell.rule is Rule.BUBBLE:
        if reverse:
            return (position > 0 and v > cells[position - 1].value) or (
                position < n - 1 and v < cells[position + 1].value)
        return (position > 0 and v < cells[position - 1].value) or (
            position < n - 1 and v > cells[position + 1].value)
    if cell.rule is Rule.INSERTION:
        if position == 0:
            return False
        up, down = prefix_ends if prefix_ends is not None else _prefix_ends([c.value for c in cells])
        left = cells[position - 1].value
        return (position <= down and v > left) if reverse else (position <= up and v < left)
    pointer = cell.pointer
    return pointer is not None and 0 <= pointer < n and pointer != position


def moving_cells(cells: Sequence[Cell], directions: Sequence[bool]) -> list[int]:
    """Позиции клеток, которые хотят ходить (``directions`` — по текущим позициям)."""
    ends = _prefix_ends([c.value for c in cells])
    return [p for p in range(len(cells)) if should_move(cells, p, bool(directions[p]), ends)]


def no_cells_should_move(cells: Sequence[Cell], directions: Sequence[bool]) -> bool:
    """Условие остановки авторов: ни одна клетка не хочет ходить."""
    return not moving_cells(cells, directions)


def can_act_directional(cells: Sequence[Cell], position: int, last_swap: bool, reverse: bool) -> bool:
    """Продолжение захода: как ``can_act``, но с направлением клетки.

    У вставки — «последняя попытка была обменом и левый сосед нарушает её порядок»: после
    обмена префикс слева остаётся упорядоченным, так что это и есть её should_move.
    """
    if cells[position].rule is Rule.INSERTION:
        if not last_swap or position == 0:
            return False
        v, left = cells[position].value, cells[position - 1].value
        return v > left if reverse else v < left
    return should_move(cells, position, reverse)


@dataclass(frozen=True)
class DirectionalRun:
    """Итог прогона со встречными целями.

    ``directions_start`` / ``directions_final`` — направления по позициям на старте и на
    финише; ``selection_stats[d]`` (d = 0 ↑, 1 ↓) — поля ``SEL_FIELDS`` для клеток «выбора».
    Остальное — как у ``VariantRun``.
    """

    result: RunResult
    stop_reason: str
    swap_positions: np.ndarray
    history: list[BurstStep] | None
    stats: np.ndarray
    swap_hist: np.ndarray
    selection_stats: np.ndarray
    directions_start: tuple[bool, ...]
    directions_final: tuple[bool, ...]
    label_order: tuple[int, ...]


def _dir_capacity(cells: Sequence[Cell], directions: Sequence[bool], max_swaps: int | None) -> int:
    if max_swaps is not None:
        check_non_negative("лимит обменов", max_swaps)
        return max_swaps
    if any(directions):
        raise ValueError("при встречных целях нужен явный лимит обменов max_swaps")
    return inversions([c.value for c in cells])


def _dir_stop_reason(frozen: bool, sorted_stop: bool, swaps: int, limit: int) -> str:
    if sorted_stop:
        return "sorted"
    if frozen:
        return "frozen"
    if swaps >= limit:
        return "swap_limit"
    return "attempt_limit"


def run_directional(
    cells: list[Cell],
    directions: Sequence[bool],
    rng: SplitMix64,
    *,
    burst_limit: int = 1,
    max_swaps: int | None = None,
    stop_when_sorted: bool = False,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
) -> DirectionalRun:
    """Эталон на Python: прогон со встречными целями над ``cells`` (меняется на месте).

    ``directions[p]`` — направление клетки на стартовой позиции p. Указатели «выбора»
    берутся как есть (стартовые 0 / N − 1 ставит ``run_seed_directional``).
    """
    check_directional(cells, directions)
    check_non_negative("лимит попыток", max_attempts)
    check_burst_limit(burst_limit)
    capacity = _dir_capacity(cells, directions, max_swaps)
    limit = NO_SWAP_LIMIT if max_swaps is None else max_swaps
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    rng_start = rng.state
    reverse_of = {c.cell_id: bool(d) for c, d in zip(cells, directions)}
    history: list[BurstStep] | None = [] if record_history else None
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    sel = np.zeros((2, len(SEL_FIELDS)), dtype=np.int64)
    positions: list[tuple[int, int]] = []

    def dirs_now() -> list[bool]:
        return [reverse_of[c.cell_id] for c in cells]

    bad = [cells[i].value > cells[i + 1].value for i in range(n - 1)]
    unsorted_pairs = sum(bad)
    frozen = no_cells_should_move(cells, dirs_now())
    attempts = swaps = bursts = 0

    def finished() -> bool:
        return (frozen or (stop_when_sorted and unsorted_pairs == 0) or attempts >= max_attempts
                or swaps >= limit)

    while not finished():
        bursts += 1
        rng_before = rng.state
        position = rng.rand_below(n)
        c = code[cells[position].label]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if step > 0:
                rng_before = rng.state
            attempts += 1
            step += 1
            side = None
            if cells[position].rule is Rule.BUBBLE:
                side = RIGHT if rng.rand_bit() else LEFT
            before = position
            reverse = reverse_of[cells[position].cell_id]
            result = attempt_directional(cells, position, side, reverse)
            swapped = result.action is Action.SWAP
            if result.rule is Rule.SELECTION:
                d = DOWN if reverse else UP
                if swapped:
                    sel[d, SEL_SWAPS] += 1
                    assert result.target is not None
                    if (result.target < position) if reverse else (result.target > position):
                        sel[d, SEL_REVERSE_SIDE] += 1
                elif result.action is Action.POINTER:
                    sel[d, SEL_POINTER_MOVES] += 1
            if swapped:
                assert result.target is not None
                if len(positions) >= capacity:
                    raise RuntimeError("обменов больше, чем вмещает буфер: нарушено свойство движка")
                swaps += 1
                burst_swaps += 1
                for k in {position - 1, position, result.target - 1, result.target}:
                    if 0 <= k < n - 1:
                        now = cells[k].value > cells[k + 1].value
                        unsorted_pairs += now - bad[k]
                        bad[k] = now
                positions.append((min(position, result.target), max(position, result.target)))
                position = result.target
            if result.action is not Action.NONE:
                frozen = no_cells_should_move(cells, dirs_now())
            if history is not None:
                history.append(BurstStep(
                    index=attempts, burst=bursts, step=step, rng_before=rng_before,
                    position=before, side=side, initiator=result.initiator,
                    action=result.action, reason=result.reason, target=result.target,
                    partner=result.partner, pointer_before=result.pointer_before,
                    pointer_after=result.pointer_after, swaps=swaps, rng_after=rng.state,
                    order=tuple(x.cell_id for x in cells),
                ))
            if finished():
                break
            if not can_act_directional(cells, position, swapped, reverse):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, BS_BURSTS] += 1
        stats[c, BS_WITH_SWAP] += burst_swaps > 0
        stats[c, BS_ATTEMPTS_SUM] += step
        stats[c, BS_ATTEMPTS_MAX] = max(stats[c, BS_ATTEMPTS_MAX], step)
        stats[c, BS_SWAPS_SUM] += burst_swaps
        stats[c, BS_SWAPS_MAX] = max(stats[c, BS_SWAPS_MAX], burst_swaps)
        stats[c, BS_CUT] += cut
        swap_hist[c, min(burst_swaps, n)] += 1

    sorted_stop = stop_when_sorted and unsorted_pairs == 0
    swap_positions = np.array(positions, dtype=np.int64).reshape(-1, 2)
    result_run = RunResult(
        seed=seed, start=start, rng_start=rng_start, final=cells, rng_final=rng.state,
        attempts=attempts, swaps=swaps,
        stop=Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=_snapshots_from([c.cell_id for c in start], swap_positions) if record_snapshots else None,
        history=None,
    )
    return DirectionalRun(result_run, _dir_stop_reason(frozen, sorted_stop, swaps, limit), swap_positions,
                          history, stats, swap_hist, sel, tuple(bool(d) for d in directions),
                          tuple(dirs_now()), label_order)


@njit(cache=True)
def _attempt_dir(ids, values, rules, codes, pointers, dirs, position, side):
    """Как ``attempt_directional``; при dirs[position] == 0 — ядро базового движка."""
    if dirs[position] == 0:
        action, reason, target, partner, p_before, p_after = _attempt(
            ids, values, rules, codes, pointers, position, side)
        if action == SWAP:
            dirs[position], dirs[target] = dirs[target], dirs[position]
        return action, reason, target, partner, p_before, p_after
    n = values.shape[0]
    rule = rules[position]
    value = values[position]
    if rule == BUBBLE:
        target = position + side
        if target < 0 or target >= n:
            return NONE, R_EDGE, -1, -1, -1, -1
        if side == 1:
            out_of_order = value < values[target]
        else:
            out_of_order = value > values[target]
        if not out_of_order:
            return NONE, R_IN_ORDER, target, -1, -1, -1
        partner = ids[target]
        _swap(ids, values, rules, codes, pointers, position, target)
        dirs[position], dirs[target] = dirs[target], dirs[position]
        return SWAP, R_OUT_OF_ORDER, target, partner, -1, -1
    if rule == INSERTION:
        for i in range(1, position):
            if values[i] > values[i - 1]:
                return NONE, R_PREFIX_UNSORTED, -1, -1, -1, -1
        if position == 0:
            return NONE, R_EDGE, -1, -1, -1, -1
        target = position - 1
        if not value > values[target]:
            return NONE, R_IN_ORDER, target, -1, -1, -1
        partner = ids[target]
        _swap(ids, values, rules, codes, pointers, position, target)
        dirs[position], dirs[target] = dirs[target], dirs[position]
        return SWAP, R_OUT_OF_ORDER, target, partner, -1, -1
    pointer = pointers[position]
    if pointer == position:
        return NONE, R_AT_POINTER, pointer, -1, pointer, pointer
    if pointer < 0 or pointer >= n:
        return NONE, R_POINTER_OUTSIDE, -1, -1, pointer, pointer
    if value >= values[pointer]:
        pointers[position] = pointer - 1
        return POINTER, R_TARGET_NOT_BIGGER, pointer, -1, pointer, pointer - 1
    partner = ids[pointer]
    _swap(ids, values, rules, codes, pointers, position, pointer)
    dirs[position], dirs[pointer] = dirs[pointer], dirs[position]
    return SWAP, R_TARGET_BIGGER, pointer, partner, pointer, pointer


@njit(cache=True)
def _should_move_dir(values, rules, pointers, dirs, position, up, down):
    n = values.shape[0]
    v = values[position]
    rule = rules[position]
    if rule == BUBBLE:
        if dirs[position] == 1:
            return (position > 0 and v > values[position - 1]) or (
                position < n - 1 and v < values[position + 1])
        return (position > 0 and v < values[position - 1]) or (
            position < n - 1 and v > values[position + 1])
    if rule == INSERTION:
        if position == 0:
            return False
        if dirs[position] == 1:
            return position <= down and v > values[position - 1]
        return position <= up and v < values[position - 1]
    pointer = pointers[position]
    return 0 <= pointer < n and pointer != position


@njit(cache=True)
def _prefix_ends_fast(values):
    n = values.shape[0]
    up = min(n, 1)
    while up < n and values[up] >= values[up - 1]:
        up += 1
    down = min(n, 1)
    while down < n and values[down] <= values[down - 1]:
        down += 1
    return up, down


@njit(cache=True)
def _frozen_dir(values, rules, pointers, dirs):
    up, down = _prefix_ends_fast(values)
    for p in range(values.shape[0]):
        if _should_move_dir(values, rules, pointers, dirs, p, up, down):
            return False
    return True


@njit(cache=True)
def _can_act_dir(values, rules, pointers, dirs, position, last_swap):
    if rules[position] == INSERTION:
        if not last_swap or position == 0:
            return False
        if dirs[position] == 1:
            return values[position] > values[position - 1]
        return values[position] < values[position - 1]
    return _should_move_dir(values, rules, pointers, dirs, position, 0, 0)


@njit(cache=True)
def _run_directional(
    ids, values, rules, codes, pointers, dirs, state, max_attempts, burst_limit, max_swaps,
    stop_when_sorted, swap_buf, stats, swap_hist, sel,
    record_history, hist_int, hist_rng, hist_ids,
):
    """Цикл со встречными целями. Возвращает (попытки, обмены, неупорядоченных пар,
    заморожена ли очередь, состояние ГСЧ, статус)."""
    n = values.shape[0]
    bad = np.zeros(max(n - 1, 0), dtype=np.bool_)
    unsorted_pairs = 0
    for k in range(n - 1):
        if values[k] > values[k + 1]:
            bad[k] = True
            unsorted_pairs += 1
    frozen = _frozen_dir(values, rules, pointers, dirs)

    attempts = 0
    swaps = 0
    bursts = 0
    status = STATUS_OK
    while (not frozen and not (stop_when_sorted and unsorted_pairs == 0) and attempts < max_attempts
           and swaps < max_swaps and status == STATUS_OK):
        bursts += 1
        rng_before = state
        state, position = rng_rand_below(state, n)
        c = codes[position]
        step = 0
        burst_swaps = 0
        cut = False
        while True:
            if record_history and attempts >= hist_int.shape[0]:
                status = STATUS_HISTORY_FULL
                break
            if step > 0:
                rng_before = state
            attempts += 1
            step += 1
            side = 0
            if rules[position] == BUBBLE:
                state, bit = rng_rand_bit(state)
                side = 1 if bit == 1 else -1
            before = position
            initiator = ids[position]
            rule = rules[position]
            reverse = dirs[position]
            action, reason, target, partner, p_before, p_after = _attempt_dir(
                ids, values, rules, codes, pointers, dirs, position, side
            )
            swapped = action == SWAP
            if rule != SELECTION:
                p_before = NO_POINTER
                p_after = NO_POINTER
            else:
                if swapped:
                    sel[reverse, 0] += 1
                    if (target < position) if reverse == 1 else (target > position):
                        sel[reverse, 1] += 1
                elif action == POINTER:
                    sel[reverse, 2] += 1
            if swapped:
                if swaps >= swap_buf.shape[0]:
                    status = STATUS_SNAPSHOTS_FULL
                    break
                swap_buf[swaps, 0] = min(position, target)
                swap_buf[swaps, 1] = max(position, target)
                swaps += 1
                burst_swaps += 1
                for k in (position - 1, position, target - 1, target):
                    if 0 <= k < n - 1:
                        now = values[k] > values[k + 1]
                        if now != bad[k]:
                            unsorted_pairs += 1 if now else -1
                            bad[k] = now
                position = target
            if action != NONE:
                frozen = _frozen_dir(values, rules, pointers, dirs)
            if record_history:
                row = attempts - 1
                hist_rng[row, 0] = rng_before
                hist_rng[row, 1] = state
                hist_int[row, 0] = bursts
                hist_int[row, 1] = step
                hist_int[row, 2] = before
                hist_int[row, 3] = side
                hist_int[row, 4] = action
                hist_int[row, 5] = reason
                hist_int[row, 6] = initiator
                hist_int[row, 7] = target
                hist_int[row, 8] = partner
                hist_int[row, 9] = p_before
                hist_int[row, 10] = p_after
                hist_int[row, 11] = swaps
                hist_ids[row, :] = ids
            if (frozen or (stop_when_sorted and unsorted_pairs == 0) or attempts >= max_attempts
                    or swaps >= max_swaps):
                break
            if not _can_act_dir(values, rules, pointers, dirs, position, swapped):
                break
            if step >= burst_limit:
                cut = True
                break
        stats[c, 0] += 1
        if burst_swaps > 0:
            stats[c, 1] += 1
        stats[c, 2] += step
        if step > stats[c, 3]:
            stats[c, 3] = step
        stats[c, 4] += burst_swaps
        if burst_swaps > stats[c, 5]:
            stats[c, 5] = burst_swaps
        if cut:
            stats[c, 6] += 1
        swap_hist[c, min(burst_swaps, n)] += 1

    return attempts, swaps, unsorted_pairs, frozen, state, status


def run_directional_fast(
    cells: list[Cell],
    directions: Sequence[bool],
    rng_state: int,
    *,
    burst_limit: int = 1,
    max_swaps: int | None = None,
    stop_when_sorted: bool = False,
    seed: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> DirectionalRun:
    """Как ``run_directional``, но цикл — в Numba (очередь ``cells`` не меняется)."""
    check_directional(cells, directions)
    check_rng_state(rng_state)
    check_non_negative("лимит попыток", max_attempts)
    check_non_negative("ёмкость истории", history_capacity)
    check_burst_limit(burst_limit)
    if not isinstance(stop_when_sorted, bool):
        raise ValueError("stop_when_sorted должно быть bool")
    capacity = _dir_capacity(cells, directions, max_swaps)
    limit = NO_SWAP_LIMIT if max_swaps is None else max_swaps
    label_order = tuple(sorted({c.label for c in cells}))
    code = {label: i for i, label in enumerate(label_order)}

    n = len(cells)
    start = tuple(replace(c) for c in cells)
    ids = np.array([c.cell_id for c in cells], dtype=np.int64)
    values = np.array([c.value for c in cells], dtype=np.int64)
    rules = np.array([RULE_CODES[c.rule] for c in cells], dtype=np.int64)
    codes = np.array([code[c.label] for c in cells], dtype=np.int64)
    pointers = np.array([-1 if c.pointer is None else c.pointer for c in cells], dtype=np.int64)
    dirs = np.array([1 if d else 0 for d in directions], dtype=np.int64)

    swap_buf = np.zeros((capacity, 2), dtype=np.int64)
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    swap_hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    sel = np.zeros((2, len(SEL_FIELDS)), dtype=np.int64)
    hist_rows = min(max_attempts, history_capacity) if record_history else 0
    hist_int = np.zeros((hist_rows, BH_COLUMNS), dtype=np.int64)
    hist_rng = np.zeros((hist_rows, 2), dtype=np.uint64)
    hist_ids = np.zeros((hist_rows, n), dtype=np.int64)

    attempts, swaps, unsorted_pairs, frozen, state, status = _run_directional(
        ids, values, rules, codes, pointers, dirs, np.uint64(rng_state), max_attempts, burst_limit,
        limit, stop_when_sorted, swap_buf, stats, swap_hist, sel,
        record_history, hist_int, hist_rng, hist_ids,
    )
    if status == STATUS_SNAPSHOTS_FULL:
        raise RuntimeError("обменов больше, чем вмещает буфер: нарушено свойство движка")
    if status == STATUS_HISTORY_FULL:
        raise RuntimeError(f"история не поместилась в {hist_rows} попыток; увеличьте history_capacity")

    by_id = {c.cell_id: c for c in cells}
    final = []
    for k in range(n):
        base = by_id[int(ids[k])]
        pointer = int(pointers[k])
        final.append(replace(base, pointer=None if base.pointer is None else pointer))
    a, s = int(attempts), int(swaps)
    swap_positions = swap_buf[:s].copy()
    sorted_stop = stop_when_sorted and int(unsorted_pairs) == 0
    result = RunResult(
        seed=seed, start=start, rng_start=int(rng_state), final=final, rng_final=int(state),
        attempts=a, swaps=s, stop=Stop.SORTED if unsorted_pairs == 0 else Stop.ATTEMPT_LIMIT,
        max_attempts=max_attempts,
        snapshots=_snapshots_from([c.cell_id for c in start], swap_positions) if record_snapshots else None,
        history=None,
    )
    history = _decode_directional(hist_int[:a], hist_rng[:a], hist_ids[:a]) if record_history else None
    return DirectionalRun(result, _dir_stop_reason(bool(frozen), sorted_stop, s, limit), swap_positions,
                          history, stats, swap_hist, sel, tuple(bool(d) for d in directions),
                          tuple(bool(d) for d in dirs), label_order)


def _decode_directional(hist_int: np.ndarray, hist_rng: np.ndarray, hist_ids: np.ndarray) -> list[BurstStep]:
    """Как ``_decode_bursts``, но «указателя нет» — ``NO_POINTER`` (−1 бывает настоящим)."""
    has = hist_int[:, BH_POINTER_BEFORE] != NO_POINTER
    steps = _decode_bursts(hist_int, hist_rng, hist_ids)
    out = []
    for step, row, ok in zip(steps, hist_int, has):
        if ok:
            step = replace(step, pointer_before=int(row[BH_POINTER_BEFORE]),
                           pointer_after=int(row[BH_POINTER_AFTER]))
        else:
            step = replace(step, pointer_before=None, pointer_after=None)
        out.append(step)
    return out


def random_directions(n: int, rng: SplitMix64, down: int | None = None) -> list[bool]:
    """Случайная раздача направлений без повторов: ровно ``down`` клеток ↓ (по умолчанию
    n // 2), список [False]·(n − down) + [True]·down перемешивается ``rng.shuffle``."""
    k = n // 2 if down is None else down
    if not 0 <= k <= n:
        raise ValueError(f"число клеток ↓ должно быть от 0 до {n}, получено {k}")
    dirs = [False] * (n - k) + [True] * k
    rng.shuffle(dirs)
    return dirs


def run_seed_directional(
    seed: int,
    values: Sequence[int],
    label_counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    *,
    reverse: Mapping[int, bool] | None = None,
    direction_seed: int | None = None,
    burst_limit: int = 1,
    max_swaps: int | None = None,
    stop_when_sorted: bool = False,
    fast: bool = True,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    record_snapshots: bool = False,
    record_history: bool = False,
    history_capacity: int = DEFAULT_HISTORY_CAPACITY,
) -> DirectionalRun:
    """Раскладка как у ``engine.run_seed``, затем направления и прогон.

    Направления — либо по метке (``reverse``: метка → bool), либо случайно (``direction_seed``:
    ``random_directions`` на отдельном ``SplitMix64(direction_seed)``, поток прогона не
    трогается). Указатели «выбора» ↓ ставятся на N − 1, у ↑ остаются 0.
    """
    check_seed(seed)
    check_burst_limit(burst_limit)
    if (reverse is None) == (direction_seed is None):
        raise ValueError("задайте ровно одно: reverse (по метке) или direction_seed (случайно)")
    rng = SplitMix64(seed)
    cells = layout(rng, values, label_counts, rules)
    n = len(cells)
    if reverse is not None:
        missing = {c.label for c in cells} - set(reverse)
        if missing:
            raise ValueError(f"не задано направление для меток {sorted(missing)}")
        directions = [bool(reverse[c.label]) for c in cells]
    else:
        assert direction_seed is not None
        check_seed(direction_seed)
        directions = random_directions(n, SplitMix64(direction_seed))
    cells = [replace(c, pointer=start_pointer(n, d)) if c.rule is Rule.SELECTION else c
             for c, d in zip(cells, directions)]
    kwargs = dict(burst_limit=burst_limit, max_swaps=max_swaps, stop_when_sorted=stop_when_sorted,
                  seed=seed, max_attempts=max_attempts, record_snapshots=record_snapshots,
                  record_history=record_history)
    if fast:
        return run_directional_fast(cells, directions, rng.state, history_capacity=history_capacity, **kwargs)
    return run_directional(cells, directions, rng, **kwargs)


# ---------------------------------------------------------------------------
# Диагностика встречных целей: активность на финише, порядок, хвост
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinishActivity:
    """Кто на финише ещё хочет ходить (массивы — по позициям финиша, bool).

    ``moving`` — should_move; ``can_swap`` — следующая попытка этой клетки даст обмен хотя бы
    при одной стороне монетки (пузырёк, вставка; у «выбора» — значение меньше значения под
    указателем); ``pointer_only`` — «выбор», который может лишь сдвинуть указатель;
    ``pointer_outside`` — «выбор» с указателем вне [0, N − 1].
    """

    moving: np.ndarray
    can_swap: np.ndarray
    pointer_only: np.ndarray
    pointer_outside: np.ndarray


def finish_activity(cells: Sequence[Cell], directions: Sequence[bool]) -> FinishActivity:
    n = len(cells)
    ends = _prefix_ends([c.value for c in cells])
    moving = np.zeros(n, dtype=bool)
    can_swap = np.zeros(n, dtype=bool)
    pointer_only = np.zeros(n, dtype=bool)
    outside = np.zeros(n, dtype=bool)
    for p, cell in enumerate(cells):
        moving[p] = should_move(cells, p, bool(directions[p]), ends)
        if cell.rule is Rule.SELECTION:
            assert cell.pointer is not None
            outside[p] = not 0 <= cell.pointer < n
            if moving[p]:
                if cell.value < cells[cell.pointer].value:
                    can_swap[p] = True
                else:
                    pointer_only[p] = True
        else:
            can_swap[p] = moving[p]
    return FinishActivity(moving, can_swap, pointer_only, outside)


def monotonicity(values: Sequence[int]) -> int:
    """Число соседних пар arr[i] >= arr[i − 1] (get_monotonicity_value авторов): от 0 до N − 1."""
    v = np.asarray(values)
    return int(np.count_nonzero(v[1:] >= v[:-1]))


def kendall_tau(values: Sequence[int]) -> float:
    """1 − 2·inv / (N(N − 1)/2): +1 — строго по возрастанию, −1 — строго по убыванию."""
    n = len(values)
    if n < 2:
        raise ValueError("нужно хотя бы 2 значения")
    return 1.0 - 2.0 * inversions(list(values)) / (n * (n - 1) / 2)


def authors_frames(swaps: int, factor: float = 1.0) -> tuple[int, ...]:
    """Кадры 101 точки по ``get_average_monotonicy_array`` авторов с множителем ``factor``:
    индекс снимка int((S − 1)·min(i·factor/100, 1)), кадр = индекс + 1. При factor = 1 —
    ``grid_frames(S, Grid.AUTHORS)``."""
    if swaps <= 0:
        raise ValueError("режим авторов: прогон без обменов не даёт ни одного снимка")
    return tuple(int((swaps - 1) * min((i * factor) / 100, 1)) + 1 for i in range(101))


@njit(cache=True)
def _tail_range(values, codes, swaps, k_from):
    """Прокрутка обменов с подсчётом monotonicity и пар «своих» после каждого обмена;
    возвращает (мин., макс. monotonicity, мин., макс. пар) по кадрам k_from..S."""
    n = values.shape[0]
    mono = 0
    pairs = 0
    for i in range(1, n):
        if values[i] >= values[i - 1]:
            mono += 1
        if codes[i] == codes[i - 1]:
            pairs += 1
    m_lo = m_hi = p_lo = p_hi = -1
    if k_from == 0:
        m_lo = m_hi = mono
        p_lo = p_hi = pairs
    for k in range(swaps.shape[0]):
        a, b = swaps[k, 0], swaps[k, 1]
        # пары (j−1, j) при j = a, a+1, b, b+1 — без повторов (при b = a+1 пара j = b та же)
        for sign in (-1, 1):
            if sign == 1:
                values[a], values[b] = values[b], values[a]
                codes[a], codes[b] = codes[b], codes[a]
            for idx in range(4):
                if idx == 0:
                    j = a
                elif idx == 1:
                    j = a + 1
                elif idx == 2:
                    if b == a + 1:
                        continue
                    j = b
                else:
                    j = b + 1
                if 1 <= j < n:
                    if values[j] >= values[j - 1]:
                        mono += sign
                    if codes[j] == codes[j - 1]:
                        pairs += sign
        if k + 1 >= k_from:
            if m_lo == -1:
                m_lo = m_hi = mono
                p_lo = p_hi = pairs
            else:
                m_lo = min(m_lo, mono)
                m_hi = max(m_hi, mono)
                p_lo = min(p_lo, pairs)
                p_hi = max(p_hi, pairs)
    return m_lo, m_hi, p_lo, p_hi


def tail_range(values: Sequence[int], codes: Sequence[int], swap_positions: np.ndarray,
               k_from: int) -> tuple[int, int, int, int]:
    """Размах monotonicity и пар «своих» (числом пар) по кадрам k_from..S.

    ``values`` и ``codes`` — по стартовым позициям; позиции обменов — как в ``VariantRun``
    (a < b)."""
    swaps = np.asarray(swap_positions, dtype=np.int64).reshape(-1, 2)
    if not 0 <= k_from <= swaps.shape[0]:
        raise ValueError(f"кадр {k_from} вне 0..{swaps.shape[0]}")
    out = _tail_range(np.array(values, dtype=np.int64), np.array(codes, dtype=np.int64), swaps, k_from)
    return tuple(int(x) for x in out)  # type: ignore[return-value]
