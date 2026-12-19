"""Генератор SplitMix64 для скомпилированных ядер Numba (@njit).

Перенесён без изменений логики из проекта morphogenesis-in-bubble-sort
(src/bubble_fast.py: _rng_next_u64, _rng_rand_below, _rng_rand_bit).

Побитно совпадает с src/rng.py: состояние генератора передаётся явно
и возвращается вместе с результатом, потому что внутри @njit нет объектов-классов.

Сигнатуры заданы явно, состояние — всегда беззнаковое uint64. Без этого Numba выбирала
тип по значению: обычное число Python меньше 2**63 (а именно так Numba возвращает
состояние в Python) компилировалось как знаковое int64, и генератор расходился с эталоном.
С явной сигнатурой любое допустимое состояние приводится к uint64, другие версии не
компилируются. Логика вычислений не менялась.
"""

from __future__ import annotations

import numpy as np
from numba import njit, types

GOLDEN_GAMMA_U64 = np.uint64(0x9E3779B97F4A7C15)
MUL1_U64 = np.uint64(0xBF58476D1CE4E5B9)
MUL2_U64 = np.uint64(0x94D049BB133111EB)
SHIFT30 = np.uint64(30)
SHIFT27 = np.uint64(27)
SHIFT31 = np.uint64(31)
ONE_U64 = np.uint64(1)

# Явные сигнатуры: (состояние uint64[, верхняя граница int64]) -> (новое состояние uint64, результат).
SIG_NEXT_U64 = types.UniTuple(types.uint64, 2)(types.uint64)
SIG_RAND_BELOW = types.Tuple((types.uint64, types.int64))(types.uint64, types.int64)
SIG_RAND_BIT = types.Tuple((types.uint64, types.int64))(types.uint64)


@njit(SIG_NEXT_U64, cache=True)
def rng_next_u64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Один шаг SplitMix64 в беззнаковой 64-битной арифметике: (новое состояние, число)."""
    state = state + GOLDEN_GAMMA_U64
    z = state
    z = (z ^ (z >> SHIFT30)) * MUL1_U64
    z = (z ^ (z >> SHIFT27)) * MUL2_U64
    val = z ^ (z >> SHIFT31)
    return state, val


@njit(SIG_RAND_BELOW, cache=True)
def rng_rand_below(state: np.uint64, upper: int) -> tuple[np.uint64, np.int64]:
    """Случайное целое от 0 до upper - 1 включительно (как SplitMix64.rand_below)."""
    if upper <= 1:
        return state, np.int64(0)
    state, raw = rng_next_u64(state)
    return state, np.int64(raw % np.uint64(upper))


@njit(SIG_RAND_BIT, cache=True)
def rng_rand_bit(state: np.uint64) -> tuple[np.uint64, np.int64]:
    """Честная монетка: 0 или 1 (как SplitMix64.rand_bit)."""
    state, raw = rng_next_u64(state)
    return state, np.int64(raw & ONE_U64)
