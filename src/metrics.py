"""Линейки беспорядка очереди.

Перенесены без изменений логики из проекта morphogenesis-in-bubble-sort (src/metrics.py):
- adj_errors: линейка авторов — сколько раз правый сосед строго меньше левого;
- inversions: общее число перепутанных пар во всей очереди;
- spearman_distance: суммарное отклонение очереди от отсортированного вида.

Все три линейки меряют порядок по возрастанию и допускают повторяющиеся значения
(сравнения строгие, равные соседи ошибкой не считаются). Для перестановки без повторов
spearman_distance равна сумме расстояний каждого числа до его законного места.

Линейки агрегации по алготипам и поддержка сортировки по убыванию — ещё не написаны.
"""

from __future__ import annotations


def adj_errors(values: list[int]) -> int:
    """Линейка авторов: сколько раз правый сосед оказался строго меньше левого."""
    err = 0
    for i in range(1, len(values)):
        if values[i] < values[i - 1]:
            err += 1
    return err


def inversions(values: list[int]) -> int:
    """Глобальное число перепутанных пар (i < j, но values[i] > values[j])."""
    n = len(values)
    inv = 0
    for i in range(n):
        vi = values[i]
        for j in range(i + 1, n):
            if vi > values[j]:
                inv += 1
    return inv


def spearman_distance(values: list[int]) -> int:
    """Суммарное отклонение очереди от её отсортированного вида.

    Для перестановки 1..N или 0..N-1 работает за O(N) и равна сумме расстояний каждого
    числа до его законного места. Для любых других чисел (в том числе с повторами)
    сравнивает очередь поэлементно с её отсортированной копией.
    """
    n = len(values)
    if n == 0:
        return 0
    lo = min(values)
    hi = max(values)
    if hi - lo == n - 1 and len(set(values)) == n:
        total = 0
        for i, v in enumerate(values):
            total += abs(v - (i + lo))
        return total

    target = sorted(values)
    return sum(abs(v - t) for v, t in zip(values, target))
