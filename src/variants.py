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

Состояние ГСЧ передаётся в ядра только как ``np.uint64`` (первым аргументом у ядер
перемешивания, шестым — у цикла попыток, как в ``engine_fast._run``).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from src.cells import LEFT, RIGHT, Action, Cell, Reason, Rule, attempt
from src.checks import check_non_negative, check_queue, check_rng_state, check_seed
from src.engine import DEFAULT_MAX_ATTEMPTS, RunResult, Stop, layout
from src.engine_fast import (
    ACTIONS,
    BUBBLE,
    NO_TARGET,
    R_PREFIX_UNSORTED,
    REASONS,
    RULE_CODES,
    SWAP,
    POINTER,
    _attempt,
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
