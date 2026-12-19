"""Совпадение эталона на Python и близнеца на Numba (этап 3, задание 04).

1. Генераторы: состояние и число после каждого вызова, монетка, выбор индекса,
   границы 1 и 2, seed 0 и 2**64 − 1.
2. Движки: попытка в попытку — инициатор, сторона или цель, действие и причина, порядок
   номеров, значения, правила, метки, указатели, состояние генератора и оба счётчика;
   в конце — причина остановки, снимки после обменов, финальная очередь.

Подготовка старта общая (Python: проверка входа и раскладка по seed); сравнение начинается
с цикла попыток. Эталон ради совпадения не меняется. При первом расхождении тест
показывает seed, вход, номер попытки, состояние до хода, ожидаемое и фактическое.
"""

from __future__ import annotations

from dataclasses import replace

import numba
import numpy as np
import pytest

from src import engine_fast
from src.cells import Action, Cell, Rule
from src.engine import RunResult, Stop, layout, run, run_queue, run_seed
from src.engine_fast import (
    H_SWAPS,
    RULES,
    Trace,
    run_fast_traced,
    run_queue_fast,
    run_seed_fast,
    to_arrays,
)
from src.rng import GOLDEN_GAMMA, MASK64, SplitMix64
from src.rng_fast import rng_next_u64, rng_rand_below, rng_rand_bit

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION
RULE_BY_LETTER = {"Б": B, "В": I, "С": S}
LETTER = {B: "Б", I: "В", S: "С"}
DEFAULT_LABEL = {B: 0, I: 1, S: 2}
SEEDS_EDGE = [0, 1, 7, 42, 2**32 - 1, 2**63, 2**64 - 1, 0x0123456789ABCDEF]


def make(spec: str, pointers: dict[int, int] | None = None) -> list[Cell]:
    cells = []
    for i, token in enumerate(spec.split()):
        rule = RULE_BY_LETTER[token[-1]]
        pointer = None if pointers is None else pointers.get(i)
        cells.append(Cell(i, int(token[:-1]), rule, DEFAULT_LABEL[rule], pointer))
    return cells


def show(cells) -> str:
    return " ".join(f"{c.value}{LETTER[c.rule]}" for c in cells)


# ---------------------------------------------------------------------------
# 1. Генераторы
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS_EDGE)
def test_next_u64_bit_exact(seed: int) -> None:
    py = SplitMix64(seed)
    state = np.uint64(seed)
    for call in range(2000):
        value = py.next_u64()
        state, fast_value = rng_next_u64(state)
        state = np.uint64(state)  # Numba возвращает обычный int; назад передаём как uint64
        assert (int(state), int(fast_value)) == (py.state, value), (seed, call)
        assert 0 <= int(fast_value) <= MASK64


@pytest.mark.parametrize("seed", SEEDS_EDGE)
def test_rand_bit_and_rand_below_bit_exact(seed: int) -> None:
    uppers = [1, 2, 3, 5, 100, 2**31, 2**62, 2**63 - 1]
    py = SplitMix64(seed)
    state = np.uint64(seed)
    for call in range(3000):
        if call % 3 == 0:
            expected = py.rand_bit()
            state, got = rng_rand_bit(state)
        else:
            upper = uppers[call % len(uppers)]
            expected = py.rand_below(upper)
            state, got = rng_rand_below(state, upper)
            assert 0 <= int(got) < upper
        state = np.uint64(state)
        assert (int(state), int(got)) == (py.state, expected), (seed, call)


def test_rand_below_bounds_one_and_two() -> None:
    for seed in SEEDS_EDGE:
        # Граница 1: результат 0, генератор не тратится ни в одной версии.
        py = SplitMix64(seed)
        assert py.rand_below(1) == 0 and py.state == seed
        state, got = rng_rand_below(np.uint64(seed), 1)
        assert (int(state), int(got)) == (seed, 0)
        # Граница 2: одно число, результат 0 или 1, совпадает с монеткой того же числа.
        py2 = SplitMix64(seed)
        coin = SplitMix64(seed).rand_bit()
        assert py2.rand_below(2) == coin
        state, got = rng_rand_below(np.uint64(seed), 2)
        assert (int(state), int(got)) == (py2.state, coin)


# Регрессия: Numba возвращает состояние обычным int, и раньше при передаче его обратно как
# есть числа меньше 2**63 компилировались как знаковые int64 — генератор расходился с эталоном.
# Теперь у функций генератора явные сигнатуры uint64; состояние передаётся без np.uint64.

TOP_SEEDS = [0, 1, 2**63 - 1, 2**63, 2**64 - 1, 2**64 - GOLDEN_GAMMA, 0x0123456789ABCDEF]


@pytest.mark.parametrize("seed", TOP_SEEDS)
def test_plain_int_state_chain_next_u64(seed: int) -> None:
    py = SplitMix64(seed)
    state = seed  # обычный int, без np.uint64
    crossings = wraps = 0
    for call in range(2000):
        before = state
        value = py.next_u64()
        state, fast_value = rng_next_u64(state)
        assert type(state) is int
        assert (state, fast_value) == (py.state, value), (seed, call)
        crossings += (before < 2**63) != (state < 2**63)
        wraps += state < before
    assert crossings > 0 and wraps > 0  # были переходы через 2**63 и переполнения 2**64


@pytest.mark.parametrize("seed", TOP_SEEDS)
def test_plain_int_state_chain_coin_and_index(seed: int) -> None:
    py = SplitMix64(seed)
    state = seed
    for call in range(3000):
        if call % 2:
            expected = py.rand_bit()
            state, got = rng_rand_bit(state)
        else:
            upper = (1, 2, 5, 100, 2**63 - 1)[call % 5]
            expected = py.rand_below(upper)
            state, got = rng_rand_below(state, upper)
        assert (state, got) == (py.state, expected), (seed, call)


def test_transitions_across_2_63_and_overflow_of_2_64() -> None:
    cases = {
        "снизу вверх через 2**63 без переполнения": 1,
        "сверху вниз через переполнение 2**64": 2**63,
        "ровно 2**63 − 1": 2**63 - 1,
        "переполнение ровно в 0": 2**64 - GOLDEN_GAMMA,
        "верхнее значение 2**64 − 1": 2**64 - 1,
    }
    for name, seed in cases.items():
        py = SplitMix64(seed)
        value = py.next_u64()
        state, fast_value = rng_next_u64(seed)
        assert (state, fast_value) == (py.state, value), name
    assert rng_next_u64(2**64 - GOLDEN_GAMMA)[0] == 0
    assert rng_next_u64(1)[0] >= 2**63
    assert rng_next_u64(2**63)[0] < 2**63


def test_rng_functions_have_only_unsigned_state_signatures() -> None:
    for function in (rng_next_u64, rng_rand_below, rng_rand_bit):
        assert len(function.signatures) == 1, function
        assert function.signatures[0][0] == numba.types.uint64, function
    assert rng_rand_below.signatures[0][1] == numba.types.int64
    # Недопустимое состояние не превращается молча в другое число.
    for bad in (-1, 2**64):
        with pytest.raises(OverflowError):
            rng_next_u64(bad)


def test_unsigned_wraparound_at_top_seed() -> None:
    # 2**64 − 1 + GOLDEN_GAMMA переполняет 64 бита: обе версии должны «завернуть» одинаково.
    py = SplitMix64(2**64 - 1)
    py.next_u64()
    state, _ = rng_next_u64(np.uint64(2**64 - 1))
    assert int(state) == py.state < 2**64 - 1


# ---------------------------------------------------------------------------
# 2. Движки: сверка попытка в попытку
# ---------------------------------------------------------------------------


def _attempt_fields_py(py: RunResult, k: int, swaps: int) -> dict:
    step = py.history[k]
    by_id = {c.cell_id: c for c in py.start}
    r = step.result
    return {
        "попытка": step.index,
        "ГСЧ до": step.rng_before,
        "позиция": step.position,
        "сторона": step.side,
        "инициатор": r.initiator,
        "правило инициатора": r.rule,
        "цель": r.target,
        "действие": r.action,
        "причина": r.reason,
        "партнёр": r.partner,
        "указатель до": r.pointer_before,
        "указатель после": r.pointer_after,
        "ГСЧ после": step.rng_after,
        "номера": step.order,
        "значения": tuple(by_id[i].value for i in step.order),
        "правила": tuple(by_id[i].rule for i in step.order),
        "метки": tuple(by_id[i].label for i in step.order),
        "указатели": step.pointers,
        "попыток": step.index,
        "обменов": swaps,
    }


def _attempt_fields_fast(fast: RunResult, trace: Trace, k: int) -> dict:
    step = fast.history[k]
    r = step.result
    return {
        "попытка": step.index,
        "ГСЧ до": step.rng_before,
        "позиция": step.position,
        "сторона": step.side,
        "инициатор": r.initiator,
        "правило инициатора": r.rule,
        "цель": r.target,
        "действие": r.action,
        "причина": r.reason,
        "партнёр": r.partner,
        "указатель до": r.pointer_before,
        "указатель после": r.pointer_after,
        "ГСЧ после": step.rng_after,
        "номера": tuple(int(x) for x in trace.ids[k]),
        "значения": tuple(int(x) for x in trace.values[k]),
        "правила": tuple(RULES[int(x)] for x in trace.rules[k]),
        "метки": tuple(int(x) for x in trace.labels[k]),
        "указатели": step.pointers,
        "попыток": k + 1,
        "обменов": int(trace.ints[k, H_SWAPS]),
    }


def assert_same_run(py: RunResult, fast: RunResult, trace: Trace | None, context: str) -> None:
    """Сверка двух прогонов; при первом расхождении — подробное сообщение."""
    assert fast.start == py.start, f"{context}: разный старт"
    assert fast.rng_start == py.rng_start, f"{context}: разное состояние ГСЧ на старте"

    if py.history is not None:
        assert fast.history is not None and trace is not None
        swaps = 0
        before = (tuple(c.cell_id for c in py.start), tuple(c.pointer for c in py.start))
        for k in range(min(len(py.history), len(fast.history))):
            if py.history[k].result.action is Action.SWAP:
                swaps += 1
            expected = _attempt_fields_py(py, k, swaps)
            got = _attempt_fields_fast(fast, trace, k)
            if expected != got:
                diff = {key: (expected[key], got[key]) for key in expected if expected[key] != got[key]}
                pytest.fail(
                    f"{context}\nпервое расхождение на попытке {k + 1}\n"
                    f"состояние до хода: номера {before[0]}, указатели {before[1]}\n"
                    f"расходится (ожидалось, получено): {diff}\n"
                    f"ожидалось: {expected}\nполучено:  {got}"
                )
            before = (py.history[k].order, py.history[k].pointers)
        assert len(fast.history) == len(py.history), f"{context}: разное число попыток в истории"
        assert fast.history == py.history, f"{context}: история совпала по полям, но не целиком"

    assert (fast.attempts, fast.swaps) == (py.attempts, py.swaps), f"{context}: счётчики"
    assert fast.stop is py.stop, f"{context}: причина остановки"
    assert fast.rng_final == py.rng_final, f"{context}: состояние ГСЧ в конце"
    assert fast.snapshots == py.snapshots, f"{context}: снимки после обменов"
    assert fast.final == py.final, f"{context}: финальная очередь"
    assert fast == py, f"{context}: итог отличается"


def compare_seed(seed, values, counts, rules, *, history=True, max_attempts=None, snapshots=True):
    kwargs = {"record_history": history, "record_snapshots": snapshots}
    if max_attempts is not None:
        kwargs["max_attempts"] = max_attempts
    py = run_seed(seed, values, counts, rules, **kwargs)
    rng = SplitMix64(seed)
    cells = layout(rng, values, counts, rules)
    fast, trace = run_fast_traced(cells, rng.state, seed=seed, **kwargs)
    context = f"seed={seed}, состав={counts}, правила={rules}, значения={list(values)}, вход: {show(cells)}"
    assert_same_run(py, fast, trace, context)
    # Публичный вход близнеца даёт то же самое.
    assert run_seed_fast(seed, values, counts, rules, **kwargs) == py
    return py


def compare_queue(cells, seed, *, max_attempts=None):
    kwargs = {"record_history": True}
    if max_attempts is not None:
        kwargs["max_attempts"] = max_attempts
    py = run_queue(cells, seed, **kwargs)
    fast, trace = run_fast_traced(list(cells), SplitMix64(seed).state, seed=seed, **kwargs)
    assert_same_run(py, fast, trace, f"seed={seed}, вход: {show(cells)}")
    assert run_queue_fast(cells, seed, **kwargs) == py
    return py


COMPOSITIONS = {
    "пузырёк": ({0: 9}, {0: B}),
    "вставка": ({0: 9}, {0: I}),
    "выбор": ({0: 9}, {0: S}),
    "пузырёк+вставка": ({0: 5, 1: 4}, {0: B, 1: I}),
    "пузырёк+выбор": ({0: 5, 1: 4}, {0: B, 1: S}),
    "вставка+выбор": ({0: 5, 1: 4}, {0: I, 1: S}),
    "все три": ({0: 3, 1: 3, 2: 3}, {0: B, 1: I, 2: S}),
    "контроль пузырёк|пузырёк": ({0: 5, 1: 4}, {0: B, 1: B}),
    "контроль вставка|вставка": ({0: 5, 1: 4}, {0: I, 1: I}),
    "контроль выбор|выбор": ({0: 5, 1: 4}, {0: S, 1: S}),
}
VALUE_SETS = {"без повторов": list(range(9)), "с повторами": [1, 1, 1, 2, 2, 2, 3, 3, 3]}


@pytest.mark.parametrize("values_name", VALUE_SETS)
@pytest.mark.parametrize("name", COMPOSITIONS)
def test_step_by_step_parity(name: str, values_name: str) -> None:
    counts, rules = COMPOSITIONS[name]
    for seed in range(12):
        py = compare_seed(seed, VALUE_SETS[values_name], counts, rules)
        assert py.stop is Stop.SORTED


def test_hand_example_parity() -> None:
    cells = make("3Б 2В 1С 5Б 4В")
    for seed in range(30):
        compare_queue(cells, seed)
    # Ручной разбор из задания 03 (seed 1, 9 попыток) — в обеих версиях.
    py = compare_queue(cells, 1, max_attempts=9)
    assert (py.attempts, py.swaps, py.stop) == (9, 2, Stop.ATTEMPT_LIMIT)


def test_parity_with_nonzero_valid_pointers() -> None:
    cells = make("1Б 3В 2С 6Б 5С 4В", pointers={2: 1, 4: 3})
    for seed in range(10):
        compare_queue(cells, seed)


def test_sorted_queue_parity() -> None:
    for spec in ("1Б 2В 3С", "1С 1Б 2В 2С", "7Б"):
        py = compare_queue(make(spec), 3)
        assert (py.attempts, py.swaps, py.stop) == (0, 0, Stop.SORTED)


@pytest.mark.parametrize("limit", [0, 1, 2, 5, 37])
def test_attempt_limit_parity(limit: int) -> None:
    counts, rules = COMPOSITIONS["все три"]
    for seed in range(6):
        py = compare_seed(seed, list(range(9)), counts, rules, max_attempts=limit)
        assert py.attempts <= limit


def test_success_exactly_at_limit_parity() -> None:
    counts, rules = COMPOSITIONS["пузырёк+выбор"]
    full = run_seed(3, list(range(9)), counts, rules)
    k = full.attempts
    on_limit = compare_seed(3, list(range(9)), counts, rules, max_attempts=k)
    assert (on_limit.attempts, on_limit.stop) == (k, Stop.SORTED)
    cut = compare_seed(3, list(range(9)), counts, rules, max_attempts=k - 1)
    assert (cut.attempts, cut.stop) == (k - 1, Stop.ATTEMPT_LIMIT)


@pytest.mark.parametrize(
    "counts, rules",
    [
        ({0: 50, 1: 50}, {0: B, 1: S}),
        ({0: 50, 1: 50}, {0: B, 1: I}),
        ({0: 50, 1: 50}, {0: I, 1: S}),
        ({0: 33, 1: 33, 2: 34}, {0: B, 1: I, 2: S}),
        ({0: 50, 1: 50}, {0: B, 1: B}),
    ],
)
def test_parity_without_history_n100(counts, rules) -> None:
    # Обычный режим: без подробной истории, со снимками и без них. N = 100, по три seed.
    for seed in range(3):
        compare_seed(seed, list(range(100)), counts, rules, history=False)
        compare_seed(seed, list(range(100)), counts, rules, history=False, snapshots=False)


def test_history_does_not_change_the_fast_run() -> None:
    counts, rules = COMPOSITIONS["все три"]
    with_history = run_seed_fast(5, list(range(9)), counts, rules, record_history=True)
    plain = run_seed_fast(5, list(range(9)), counts, rules)
    bare = run_seed_fast(5, list(range(9)), counts, rules, record_snapshots=False)
    for r in (plain, bare):
        assert (r.attempts, r.swaps, r.stop, r.rng_final, r.final) == (
            with_history.attempts, with_history.swaps, with_history.stop,
            with_history.rng_final, with_history.final,
        )
    assert plain.snapshots == with_history.snapshots and bare.snapshots is None


def test_step_kernel_alone_matches_reference() -> None:
    # То же ядро шага, что внутри цикла, вызывается по одной попытке из Python.
    counts, rules = COMPOSITIONS["все три"]
    for seed in range(5):
        py = run_seed(seed, list(range(9)), counts, rules, record_history=True)
        rng = SplitMix64(seed)
        q = to_arrays(layout(rng, list(range(9)), counts, rules))
        state = np.uint64(rng.state)
        for step in py.history:
            assert int(state) == step.rng_before
            out = engine_fast._step(q.ids, q.values, q.rules, q.labels, q.pointers, state)
            state, position, side = np.uint64(out[0]), int(out[1]), int(out[2])
            assert position == step.position
            assert (side if step.side is not None else None) == step.side
            assert int(state) == step.rng_after
            assert tuple(int(x) for x in q.ids) == step.order


def test_fast_input_is_checked_like_reference() -> None:
    with pytest.raises(ValueError):
        run_queue_fast(make("1С 5Б", pointers={0: 1}), 1)
    with pytest.raises(ValueError):
        run_queue_fast([], 1)
    with pytest.raises(ValueError):
        run_seed_fast(2**64, [1, 2], {0: 2}, {0: B})
    with pytest.raises(ValueError):
        run_seed_fast(1, [1, 2], {0: 2}, {0: B}, max_attempts=-1)
    with pytest.raises(ValueError):
        run_queue_fast([Cell(0, 2**63, B, 0), Cell(1, 1, B, 0)], 1)  # не помещается в int64


def test_numba_compilation_is_enabled() -> None:
    # Сверка имеет смысл, только если ядра действительно скомпилированы Numba.
    # Вложенные ядра (_attempt, _swap, а внутри цикла и _step) компилируются вместе с _run
    # и при загрузке из кэша своих сигнатур не получают, поэтому проверяем входные ядра.
    assert not numba.config.DISABLE_JIT
    for kernel in (engine_fast._run, engine_fast._step, engine_fast._attempt, engine_fast._swap):
        assert isinstance(kernel, numba.core.registry.CPUDispatcher)
    run_seed_fast(0, list(range(9)), {0: 5, 1: 4}, {0: B, 1: S}, record_history=True)
    assert engine_fast._run.signatures
    q = to_arrays(make("3Б 2В 1С"))
    engine_fast._step(q.ids, q.values, q.rules, q.labels, q.pointers, np.uint64(1))
    assert engine_fast._step.signatures
    # Состояние ГСЧ во всех скомпилированных версиях — беззнаковое, именно на месте state.
    state_position = {engine_fast._run: 5, engine_fast._step: 5}
    for kernel, position in state_position.items():
        names = kernel.py_func.__code__.co_varnames
        assert names[position] == "state", kernel
        for signature in kernel.signatures:
            assert signature[position] == numba.types.uint64, (kernel, signature)


# ---------------------------------------------------------------------------
# Ёмкость подробной истории и защита прямого входа
# ---------------------------------------------------------------------------


def _mix_start():
    counts, rules = COMPOSITIONS["все три"]
    rng = SplitMix64(3)
    return layout(rng, list(range(9)), counts, rules), rng.state, counts, rules


def test_history_capacity_default_and_exact_fill() -> None:
    assert engine_fast.DEFAULT_HISTORY_CAPACITY == 20_000
    cells, state, counts, rules = _mix_start()
    reference = run_seed(3, list(range(9)), counts, rules, record_history=True)
    k = reference.attempts
    assert reference.stop is Stop.SORTED and k > 2
    # Ёмкость ровно на все попытки: история заполнена полностью, прогон тот же.
    fast, trace = run_fast_traced(cells, state, seed=3, record_history=True, history_capacity=k)
    assert fast == reference and trace is not None and trace.ints.shape[0] == k


def test_history_capacity_overflow_is_an_error() -> None:
    cells, state, counts, rules = _mix_start()
    k = run_seed(3, list(range(9)), counts, rules).attempts
    with pytest.raises(RuntimeError):
        run_fast_traced(cells, state, record_history=True, history_capacity=k - 1)
    # Если лимит попыток не больше ёмкости, переполнения нет: прогон просто упирается в лимит.
    fast, trace = run_fast_traced(
        cells, state, record_history=True, max_attempts=k - 1, history_capacity=k - 1
    )
    assert fast.stop is Stop.ATTEMPT_LIMIT and trace is not None and trace.ints.shape[0] == k - 1


def test_history_capacity_does_not_limit_run_without_history() -> None:
    cells, state, counts, rules = _mix_start()
    reference = run_seed(3, list(range(9)), counts, rules)
    for capacity in (0, 1):
        fast, trace = run_fast_traced(cells, state, seed=3, history_capacity=capacity)
        assert trace is None and fast == reference and fast.attempts > capacity


def test_history_capacity_is_checked() -> None:
    cells, state, _, _ = _mix_start()
    for bad in (-1, 1.5, True, None):
        with pytest.raises(ValueError):
            run_fast_traced(cells, state, history_capacity=bad)  # type: ignore[arg-type]


def test_direct_fast_entry_is_protected() -> None:
    cells, state, _, _ = _mix_start()
    # Некорректная очередь.
    with pytest.raises(ValueError):
        run_fast_traced(make("1С 5Б", pointers={0: 1}), 1)
    with pytest.raises(ValueError):
        run_fast_traced([Cell(0, 1, B, 0), Cell(0, 2, B, 0)], 1)
    with pytest.raises(ValueError):
        run_fast_traced([], 1)
    # Некорректное состояние ГСЧ (только целое Python от 0 до 2**64 − 1).
    for bad in (-1, 2**64, True, 1.5, np.uint64(1), None):
        with pytest.raises(ValueError):
            run_fast_traced(cells, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_fast_traced(cells, state, max_attempts=-1)
    # Крайние допустимые состояния принимаются и совпадают с эталоном.
    for edge in (0, 2**64 - 1):
        py = run([replace(c) for c in cells], SplitMix64(edge))  # копии: эталон двигает указатели
        fast, _ = run_fast_traced(cells, edge)
        assert fast == py


def test_both_engines_use_the_shared_checks() -> None:
    from src import checks, engine

    assert engine.check_queue is checks.check_queue
    assert engine_fast.check_queue is checks.check_queue
    assert engine.check_seed is checks.check_seed is engine_fast.check_seed


def test_reference_low_level_run_is_untouched() -> None:
    # Эталон работает сам по себе, без близнеца: те же ходы через run() и run_seed().
    rng = SplitMix64(4)
    cells = layout(rng, list(range(6)), {0: 3, 1: 3}, {0: B, 1: I})
    assert run(cells, rng, seed=4) == run_seed(4, list(range(6)), {0: 3, 1: 3}, {0: B, 1: I})
