"""Компактный детерминированный генератор случайных чисел SplitMix64.

Перенесён без изменений логики из проекта morphogenesis-in-bubble-sort (src/rng.py).

Нужен для того, чтобы:
1) любой прогон движка 100% повторялся по «номеру расклада» (seed);
2) эталон на чистом Python и быстрый близнец на Numba (src/rng_fast.py)
   использовали побитно одну и ту же формулу случайности и совпадали шаг в шаг.
"""

from __future__ import annotations

MASK64 = 0xFFFFFFFFFFFFFFFF
GOLDEN_GAMMA = 0x9E3779B97F4A7C15
MUL1 = 0xBF58476D1CE4E5B9
MUL2 = 0x94D049BB133111EB


class SplitMix64:
    """Простой 64-битный генератор псевдослучайных чисел."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state: int = int(seed) & MASK64

    def next_u64(self) -> int:
        """Возвращает очередное 64-битное беззнаковое целое число."""
        self.state = (self.state + GOLDEN_GAMMA) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * MUL1) & MASK64
        z = ((z ^ (z >> 27)) * MUL2) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def rand_below(self, upper: int) -> int:
        """Возвращает случайное целое от 0 до upper - 1 включительно."""
        if upper <= 1:
            return 0
        return self.next_u64() % upper

    def rand_bit(self) -> int:
        """Подбрасывание честной монетки: возвращает 0 или 1."""
        return self.next_u64() & 1

    def shuffle(self, items: list[int]) -> None:
        """Перемешивает список на месте (классический алгоритм Фишера — Йетса)."""
        for i in range(len(items) - 1, 0, -1):
            j = self.rand_below(i + 1)
            items[i], items[j] = items[j], items[i]
