"""Ядра Numba для прохода по всем кадрам и для перекрашивания серий.

Вместо пересчёта всей матрицы кадров (обмены × N) — инкрементальный обход по позициям
обменов за O(N + обменов): после обмена позиций a и b пересчитываются только задетые
соседние пары (a − 1, a, b − 1, b) и клетки (a − 1 .. a + 1, b − 1 .. b + 1).

Цикл перекрашиваний тоже в Numba (``_recolor_runs``). Перемешивание меток — побитный
SplitMix64 из src/rng_fast.py с тем же порядком расхода, что ``SplitMix64.shuffle``
(i = N − 1 .. 1, j = rand_below(i + 1)): повтор за повтором, внутри повтора прогоны по
порядку, каждому прогону одно перемешивание исходных меток. Состояние ГСЧ передаётся в ядра
только как ``np.uint64`` и стоит первым аргументом.

Ядра отдают только целые числа (совпадающие пары, клетки со всеми своими соседями,
счётчики эпизодов соседства); доли и средние считаются потом на Python одним и тем же кодом
для быстрого пути и для наивного эталона. Поэтому сверка с эталоном точная.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit

from src.rng_fast import rng_rand_below

GRID_POINTS = 101

# Столбцы счётчиков эпизодов соседства; строка 0 — свои, строка 1 — чужие.
NB_EPISODES, NB_TOTAL, NB_TO_FINISH, NB_INNER, NB_INNER_TOTAL = range(5)
NB_COLUMNS = 5


@njit(cache=True)
def _shuffle(state, codes):
    """Фишер — Йетс на месте, как ``SplitMix64.shuffle``; возвращает новое состояние."""
    for i in range(codes.shape[0] - 1, 0, -1):
        state, j = rng_rand_below(state, i + 1)
        tmp = codes[i]
        codes[i] = codes[j]
        codes[j] = tmp
    return state


@njit(cache=True)
def _cell_ok(eq, c, n):
    return (c == 0 or eq[c - 1]) and (c == n - 1 or eq[c])


@njit(cache=True)
def _frame_counts(codes, swaps, pairs_out, same_out):
    """Совпадающие пары и клетки со всеми своими соседями на кадрах 0..S.

    ``codes`` — метка клетки по её месту на старте (кадр 0 — тождественный порядок),
    ``swaps`` — S × 2 позиций обменов. Пишет в ``pairs_out[0..S]`` и ``same_out[0..S]``.
    """
    n = codes.shape[0]
    lab = codes.copy()
    eq = np.empty(n - 1, dtype=np.bool_)
    m = 0
    for p in range(n - 1):
        eq[p] = lab[p] == lab[p + 1]
        if eq[p]:
            m += 1
    a = 0
    for c in range(n):
        if _cell_ok(eq, c, n):
            a += 1
    pairs_out[0] = m
    same_out[0] = a

    ps = np.empty(4, dtype=np.int64)
    cs = np.empty(6, dtype=np.int64)
    for k in range(swaps.shape[0]):
        x = swaps[k, 0]
        y = swaps[k, 1]
        n_ps = 0
        for p in (x - 1, x, y - 1, y):
            if 0 <= p < n - 1:
                seen = False
                for q in range(n_ps):
                    if ps[q] == p:
                        seen = True
                if not seen:
                    ps[n_ps] = p
                    n_ps += 1
        n_cs = 0
        for c in (x - 1, x, x + 1, y - 1, y, y + 1):
            if 0 <= c < n:
                seen = False
                for q in range(n_cs):
                    if cs[q] == c:
                        seen = True
                if not seen:
                    cs[n_cs] = c
                    n_cs += 1
        for q in range(n_ps):
            if eq[ps[q]]:
                m -= 1
        for q in range(n_cs):
            if _cell_ok(eq, cs[q], n):
                a -= 1
        tmp = lab[x]
        lab[x] = lab[y]
        lab[y] = tmp
        for q in range(n_ps):
            p = ps[q]
            eq[p] = lab[p] == lab[p + 1]
            if eq[p]:
                m += 1
        for q in range(n_cs):
            if _cell_ok(eq, cs[q], n):
                a += 1
        pairs_out[k + 1] = m
        same_out[k + 1] = a


@njit(cache=True)
def _neighbour_counts(codes, eu, ev, es, ee, swaps, out):
    """Счётчики эпизодов: строка 0 — свои, 1 — чужие; столбцы NB_* (``out`` обнулён)."""
    for e in range(eu.shape[0]):
        g = 0 if codes[eu[e]] == codes[ev[e]] else 1
        d = ee[e] - es[e] + 1
        out[g, 0] += 1
        out[g, 1] += d
        if ee[e] == swaps:
            out[g, 2] += 1
        if es[e] > 0 and ee[e] < swaps:
            out[g, 3] += 1
            out[g, 4] += d


@njit(cache=True)
def _recolor_runs(
    state, repeats, codes_all, code_off, swaps_all, swap_off, grids, lo,
    eu, ev, es, ee, ep_off, grid_pairs, grid_same, max_pairs, max_same, nb,
):
    """``repeats`` перекрашенных серий подряд; возвращает новое состояние ГСЧ."""
    runs = code_off.shape[0] - 1
    longest = 1
    for i in range(runs):
        longest = max(longest, swap_off[i + 1] - swap_off[i] + 1)
    pbuf = np.empty(longest, dtype=np.int64)
    sbuf = np.empty(longest, dtype=np.int64)
    for r in range(repeats):
        for i in range(runs):
            codes = codes_all[code_off[i] : code_off[i + 1]].copy()
            state = _shuffle(state, codes)
            sw = swaps_all[swap_off[i] : swap_off[i + 1]]
            s = sw.shape[0]
            _frame_counts(codes, sw, pbuf, sbuf)
            for g in range(grids.shape[1]):
                grid_pairs[r, i, g] = pbuf[grids[i, g]]
                grid_same[r, i, g] = sbuf[grids[i, g]]
            mp = pbuf[lo[i]]
            ms = sbuf[lo[i]]
            for k in range(lo[i] + 1, s + 1):
                mp = max(mp, pbuf[k])
                ms = max(ms, sbuf[k])
            max_pairs[r, i] = mp
            max_same[r, i] = ms
            a, b = ep_off[i], ep_off[i + 1]
            _neighbour_counts(codes, eu[a:b], ev[a:b], es[a:b], ee[a:b], s, nb[r, i])
    return state


# ---------------------------------------------------------------------------
# Python-обёртки
# ---------------------------------------------------------------------------


def shuffle_fast(state: int, codes: np.ndarray) -> int:
    """Перемешать ``codes`` (int64) на месте; вернуть новое состояние ГСЧ."""
    return int(_shuffle(np.uint64(state), codes))


def frame_counts_fast(codes: np.ndarray, swaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Совпадающие пары и клетки со всеми своими соседями на кадрах 0..S."""
    s = swaps.shape[0]
    pairs = np.empty(s + 1, dtype=np.int64)
    same = np.empty(s + 1, dtype=np.int64)
    _frame_counts(codes, swaps, pairs, same)
    return pairs, same


@dataclass(frozen=True, eq=False)
class Prepared:
    """Серия, упакованная для ядра: всё, что не зависит от раскраски, считается один раз."""

    n: np.ndarray  # число клеток каждого прогона
    swaps: np.ndarray  # число обменов каждого прогона
    codes_all: np.ndarray
    code_off: np.ndarray
    swaps_all: np.ndarray
    swap_off: np.ndarray
    grids: np.ndarray  # прогоны × 101 номеров кадров
    lo: np.ndarray  # первый кадр, с которого ищется личный максимум
    eu: np.ndarray
    ev: np.ndarray
    es: np.ndarray
    ee: np.ndarray
    ep_off: np.ndarray

    @property
    def runs(self) -> int:
        return len(self.n)


def _offsets(lengths: Sequence[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def prepare(
    codes: Sequence[np.ndarray],
    swaps: Sequence[np.ndarray],
    grids: Sequence[Sequence[int]],
    lo: Sequence[int],
    episodes: Sequence[np.ndarray],
) -> Prepared:
    """Упаковать серию. ``episodes[i]`` — массив E × 4 (u, v, t_start, t_end) во внутренних
    номерах клеток (по месту на старте)."""
    eps = [np.asarray(e, dtype=np.int64).reshape(-1, 4) for e in episodes]
    sw = [np.asarray(s, dtype=np.int64).reshape(-1, 2) for s in swaps]
    allep = np.concatenate(eps) if eps else np.zeros((0, 4), dtype=np.int64)
    return Prepared(
        n=np.array([len(c) for c in codes], dtype=np.int64),
        swaps=np.array([len(s) for s in sw], dtype=np.int64),
        codes_all=np.concatenate([np.asarray(c, dtype=np.int64) for c in codes]),
        code_off=_offsets([len(c) for c in codes]),
        swaps_all=np.concatenate(sw) if sw else np.zeros((0, 2), dtype=np.int64),
        swap_off=_offsets([len(s) for s in sw]),
        grids=np.array(grids, dtype=np.int64).reshape(len(codes), GRID_POINTS),
        lo=np.array(lo, dtype=np.int64),
        eu=np.ascontiguousarray(allep[:, 0]),
        ev=np.ascontiguousarray(allep[:, 1]),
        es=np.ascontiguousarray(allep[:, 2]),
        ee=np.ascontiguousarray(allep[:, 3]),
        ep_off=_offsets([len(e) for e in eps]),
    )


@dataclass(frozen=True, eq=False)
class Chunk:
    """Целые итоги ``repeats`` перекрашенных серий (повторы × прогоны × ...)."""

    grid_pairs: np.ndarray
    grid_same: np.ndarray
    max_pairs: np.ndarray
    max_same: np.ndarray
    neighbours: np.ndarray  # повторы × прогоны × 2 × NB_COLUMNS


def recolor_chunk(prepared: Prepared, state: int, repeats: int) -> tuple[int, Chunk]:
    """Перекрасить серию ``repeats`` раз подряд, начиная с состояния ГСЧ ``state``."""
    runs = prepared.runs
    chunk = Chunk(
        grid_pairs=np.empty((repeats, runs, GRID_POINTS), dtype=np.int64),
        grid_same=np.empty((repeats, runs, GRID_POINTS), dtype=np.int64),
        max_pairs=np.empty((repeats, runs), dtype=np.int64),
        max_same=np.empty((repeats, runs), dtype=np.int64),
        neighbours=np.zeros((repeats, runs, 2, NB_COLUMNS), dtype=np.int64),
    )
    p = prepared
    new_state = _recolor_runs(
        np.uint64(state), repeats, p.codes_all, p.code_off, p.swaps_all, p.swap_off,
        p.grids, p.lo, p.eu, p.ev, p.es, p.ee, p.ep_off,
        chunk.grid_pairs, chunk.grid_same, chunk.max_pairs, chunk.max_same, chunk.neighbours,
    )
    return int(new_state), chunk
