"""Этап 5, часть 4: встречные цели (задание 10, Утверждение 4 / Гипотеза 7).

Половина клеток сортирует по возрастанию (↑), половина — по убыванию (↓). Прогон —
``run_seed_directional`` из ``src/variants.py``: правила ↓ буквально как в коде авторов,
остановка как у авторов — «ни одна клетка не хочет ходить» (frozen) или потолок обменов;
плюс лимит попыток. Не сортировка по возрастанию останавливает прогон, а замирание.

Условия: N = 100, значения 0..99 без повторов, состав 50/50 (метка 0 — первый алготип
состава, метка 1 — второй), seed 0..99, лимит попыток 10^7, длина захода 1 и ∞ (10 000).

Блок A — направление по типу (как в статье, рис. 9), потолок 15 000 обменов:
    S↑+B↓, B↑+I↓, I↑+S↓ и однородные контроли B↑+B↓, I↑+I↓, S↑+S↓ (метка 0 — ↑, метка 1 — ↓).
Блок B — проверка потолка: те же три смеси при потолке 50 000. Прогоны Блока B — продолжение
    прогонов Блока A (те же seed, тот же поток), первые обмены совпадают; это проверяется.
Блок C — случайная раздача направлений: 50 случайных клеток ↓ независимо от типа
    (SplitMix64(dir_seed + seed), без повторов), потолок 15 000: B+S, B+I, I+S.

Что считается:
    stop        — доли причин остановки, обмены и попытки, «обратные» обмены «выбора»,
                  сдвиги указателя; на финише — кто ещё хочет ходить (всего и по алготипам),
                  кто может обменяться прямо сейчас, кто лишь сдвинет указатель, указатели за краем;
    order       — monotonicity авторов (0..99) и в долях, monotonicity по меткам и по
                  направлениям, τ Кендалла; кривые по 101 точке пути; «хвост» (изменения между
                  50%, 80% и 100% и размах на последних 20% обменов) для замёрзших и нет;
    factor      — кривые авторов (monotonicity и AUTHORS) при factor = 1.0 и 1.25;
    aggregation — PAIRS, AUTHORS, ALL_SAME на обеих сетках: пик @ %, финиш, личный максимум;
    zones       — карта 10 зон на финише: доля каждой метки, доля ↓, среднее значение;
    recolor     — перекрашивание (Grid.MAIN, 1 000 повторов) Блоков A и C: пик и финиш.

Запуск полного опыта (только по команде пользователя):
    .venv/bin/python -m experiments.stage5_disorder --out results/stage5_disorder.json
Сводка по готовому JSON:
    .venv/bin/python -m experiments.stage5_disorder --summary results/stage5_disorder.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from pathlib import Path

from experiments.stage4_baseline import _environment, _peaks_block, describe, to_json
from experiments.stage5_duplicates import _recolor
from src.aggregation import RULERS, Grid, Ruler, grid_frames, profile, random_level
from src.cells import Rule
from src.engine import DEFAULT_MAX_ATTEMPTS
from src.stats import mean_curve, series
from src.variants import (
    SEL_FIELDS,
    UNLIMITED_BURST,
    authors_frames,
    finish_activity,
    frames_at,
    kendall_tau,
    light_trajectory,
    monotonicity,
    run_seed_directional,
    strata_zones,
    tail_range,
    zone_shares,
)

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION
LETTER = {"B": B, "I": I, "S": S}
BURSTS = (1, UNLIMITED_BURST)
BY_TYPE = ("S↑+B↓", "B↑+I↓", "I↑+S↓", "B↑+B↓", "I↑+I↓", "S↑+S↓")
BY_TYPE_MIXES = BY_TYPE[:3]
RANDOM = ("B+S", "B+I", "I+S")
TAIL_POINTS = (50, 80, 100)


def burst_name(burst: int) -> str:
    return "inf" if burst == UNLIMITED_BURST else str(burst)


def _rules(comp: str) -> dict[int, Rule]:
    return {0: LETTER[comp[0]], 1: LETTER[comp[3] if "↑" in comp else comp[2]]}


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    block: str  # "A", "B", "C"
    comp: str
    n: int
    burst: int
    max_swaps: int
    random_dir: bool

    @property
    def name(self) -> str:
        return f"{self.block}:{self.comp}@{burst_name(self.burst)}"

    @property
    def kind(self) -> str:
        return "control" if self.comp in BY_TYPE[3:] else "mix"

    @property
    def values(self) -> tuple[int, ...]:
        return tuple(range(self.n))

    @property
    def counts(self) -> dict[int, int]:
        return {0: self.n // 2, 1: self.n - self.n // 2}

    @property
    def rules(self) -> dict[int, Rule]:
        return _rules(self.comp)

    @property
    def reverse(self) -> dict[int, bool] | None:
        return None if self.random_dir else {0: False, 1: True}


@dataclass(frozen=True)
class Config:
    n: int
    seeds: tuple[int, ...]
    max_attempts: int
    swaps_a: int
    swaps_b: int
    dir_seed: int
    recolor_seed: int
    recolor_repeats: int
    level: float
    zones: int = 10
    tail_from: int = 80
    recolor_blocks: tuple[str, ...] = ("A", "C")

    @property
    def setups(self) -> tuple[Setup, ...]:
        out = []
        for comp in BY_TYPE:
            for burst in BURSTS:
                out.append(Setup("A", comp, self.n, burst, self.swaps_a, False))
        for comp in BY_TYPE_MIXES:
            for burst in BURSTS:
                out.append(Setup("B", comp, self.n, burst, self.swaps_b, False))
        for comp in RANDOM:
            for burst in BURSTS:
                out.append(Setup("C", comp, self.n, burst, self.swaps_a, True))
        return tuple(out)


def default_config() -> Config:
    """Условия задания 10."""
    return Config(n=100, seeds=tuple(range(100)), max_attempts=DEFAULT_MAX_ATTEMPTS, swaps_a=15_000,
                  swaps_b=50_000, dir_seed=20_000, recolor_seed=1, recolor_repeats=1_000, level=0.95)


def smoke_config() -> Config:
    """Малая конфигурация для дымовых тестов."""
    return Config(n=20, seeds=tuple(range(4)), max_attempts=DEFAULT_MAX_ATTEMPTS, swaps_a=300,
                  swaps_b=1_000, dir_seed=20_000, recolor_seed=1, recolor_repeats=6, level=0.95)


# ---------------------------------------------------------------------------
# Один состав
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    run: object  # DirectionalRun (для лёгкой траектории и перекрашивания)
    start_values: np.ndarray
    codes: np.ndarray  # метки (коды) по стартовым позициям
    dirs: np.ndarray  # направления (0 ↑, 1 ↓) по стартовым позициям


@dataclass
class Collected:
    report: dict
    # (обменов, отпечаток всех обменов, отпечаток первых min(обменов, потолок Блока A))
    fingerprints: list[tuple[int, str, str]] = field(default_factory=list)


def fingerprint(swap_positions: np.ndarray, k: int | None = None) -> str:
    """Отпечаток первых k обменов (SHA-1): для сверки Блока B с Блоком A."""
    part = np.ascontiguousarray(swap_positions[: swap_positions.shape[0] if k is None else k], dtype=np.int64)
    return hashlib.sha1(part.tobytes()).hexdigest()[:16]


def _mono_by(values: np.ndarray, groups: np.ndarray, g: int) -> int:
    return monotonicity(values[groups == g]) if np.any(groups == g) else -1


def _activity(setup: Setup, run) -> dict:
    final = run.result.final
    act = finish_activity(final, run.directions_final)
    labels = np.array([c.label for c in final])
    rules = np.array([c.rule.value for c in final])
    dirs = np.array(run.directions_final)
    out = {
        "moving": int(act.moving.sum()),
        "can_swap": int(act.can_swap.sum()),
        "selection_pointer_only": int(act.pointer_only.sum()),
        "selection_pointer_outside": int(act.pointer_outside.sum()),
        "moving_by_label": [int(act.moving[labels == lab].sum()) for lab in (0, 1)],
        "moving_by_direction": [int(act.moving[dirs == d].sum()) for d in (False, True)],
        "moving_by_rule": {r.value: int(act.moving[rules == r.value].sum()) for r in (B, I, S)},
        "can_swap_by_rule": {r.value: int(act.can_swap[rules == r.value].sum()) for r in (B, I, S)},
    }
    return out


def _mean_dicts(items: list[dict]) -> dict:
    """Среднее по прогонам для словаря чисел (вложенные словари и списки — поэлементно)."""
    first = items[0]
    out = {}
    for key, val in first.items():
        if isinstance(val, dict):
            out[key] = _mean_dicts([it[key] for it in items])
        elif isinstance(val, list):
            out[key] = np.mean([it[key] for it in items], axis=0).tolist()
        else:
            out[key] = float(np.mean([it[key] for it in items]))
    return out


def process(setup: Setup, cfg: Config, log: Callable[[str], None]) -> Collected:
    started = time.perf_counter()
    n = setup.n
    data: list[RunData] = []
    runs: list[dict] = []
    profiles = {grid: [] for grid in Grid}
    collected = Collected(report={})
    for seed in cfg.seeds:
        run = run_seed_directional(
            seed, setup.values, setup.counts, setup.rules, reverse=setup.reverse,
            direction_seed=cfg.dir_seed + seed if setup.random_dir else None,
            burst_limit=setup.burst, max_swaps=setup.max_swaps, max_attempts=cfg.max_attempts,
        )
        r = run.result
        start_values = np.array([c.value for c in r.start], dtype=np.int64)
        codes = np.array([c.label for c in r.start], dtype=np.int64)
        dirs = np.array(run.directions_start, dtype=np.int64)
        final_values = np.array([c.value for c in r.final], dtype=np.int64)
        final_labels = np.array([c.label for c in r.final], dtype=np.int64)
        final_dirs = np.array(run.directions_final, dtype=np.int64)
        sel = run.selection_stats
        entry = {
            "seed": seed, "stop": run.stop_reason, "swaps": r.swaps, "attempts": r.attempts,
            "selection": {f"{d}_{f}": int(sel[i, j]) for i, d in enumerate(("up", "down"))
                          for j, f in enumerate(SEL_FIELDS)},
            "activity": _activity(setup, run),
            "monotonicity": monotonicity(final_values),
            "monotonicity_by_label": [_mono_by(final_values, final_labels, g) for g in (0, 1)],
            "monotonicity_by_direction": [_mono_by(final_values, final_dirs, g) for g in (0, 1)],
            "kendall_tau": kendall_tau(final_values.tolist()),
        }
        runs.append(entry)
        collected.fingerprints.append((r.swaps, fingerprint(run.swap_positions),
                                       fingerprint(run.swap_positions, min(r.swaps, cfg.swaps_a))))
        traj = light_trajectory(run)
        profiles[Grid.MAIN].append(profile(traj, Grid.MAIN))
        if r.swaps > 0:
            profiles[Grid.AUTHORS].append(profile(traj, Grid.AUTHORS))
        del traj
        data.append(RunData(run, start_values, codes, dirs))
    t_runs = time.perf_counter() - started

    # Кривые порядка по 101 точке: основная сетка, сетки авторов при factor 1.0 и 1.25.
    mono_main, tau_main, pairs_main = [], [], []
    mono_f = {1.0: [], 1.25: []}
    agg_f = {1.0: [], 1.25: []}
    tail_ranges = []
    final_orders = []
    zones_label, zones_down, zones_value = [], [], []
    for d, entry in zip(data, runs):
        s = d.run.result.swaps
        ks = list(grid_frames(s, Grid.MAIN))
        if s > 0:
            ks += list(authors_frames(s, 1.0)) + list(authors_frames(s, 1.25))
        orders = frames_at(n, d.run.swap_positions, ks)
        vals = d.start_values[orders]
        labs = d.codes[orders]
        mono_main.append([monotonicity(row) for row in vals[:101]])
        tau_main.append([kendall_tau(row.tolist()) for row in vals[:101]])
        pairs_main.append([int(np.count_nonzero(row[1:] == row[:-1])) / (n - 1) for row in labs[:101]])
        if s > 0:
            for j, f in enumerate((1.0, 1.25)):
                block = slice(101 * (j + 1), 101 * (j + 2))
                mono_f[f].append([monotonicity(row) for row in vals[block]])
                agg_f[f].append([int(np.count_nonzero(row[1:] == row[:-1])) / n for row in labs[block]])
        k_from = s * cfg.tail_from // 100
        m_lo, m_hi, p_lo, p_hi = tail_range(d.start_values, d.codes, d.run.swap_positions, k_from)
        tail_ranges.append((m_hi - m_lo, (p_hi - p_lo) / (n - 1)))
        final_orders.append(orders[100])
        zones_label.append(zone_shares(labs[100], 2, cfg.zones)[:, 0])
        zones_down.append(zone_shares(d.dirs[orders[100]], 2, cfg.zones)[:, 1])
        zone_of = strata_zones(n, cfg.zones)
        zones_value.append([float(vals[100][zone_of == z].mean()) for z in range(cfg.zones)])
    mono_main = np.array(mono_main, dtype=np.float64)
    tau_main = np.array(tau_main)
    pairs_main = np.array(pairs_main)

    def tail_block(mask: np.ndarray) -> dict | None:
        if not mask.any():
            return None
        idx = np.flatnonzero(mask)
        out = {"runs": int(idx.size)}
        for name, arr in (("monotonicity", mono_main), ("pairs", pairs_main), ("kendall_tau", tau_main)):
            out[name] = {f"at_{p}": float(arr[idx, p].mean()) for p in TAIL_POINTS}
            out[name]["change_50_80"] = float((arr[idx, 80] - arr[idx, 50]).mean())
            out[name]["change_80_100"] = float((arr[idx, 100] - arr[idx, 80]).mean())
        tr = np.array(tail_ranges)[idx]
        out["last_20_range"] = {"monotonicity": describe(tr[:, 0]), "pairs": describe(tr[:, 1])}
        return out

    frozen = np.array([e["stop"] == "frozen" for e in runs])
    order = {
        "final": {
            "monotonicity": describe([e["monotonicity"] for e in runs]),
            "monotonicity_share": float(np.mean([e["monotonicity"] for e in runs]) / (n - 1)),
            "monotonicity_by_label": [describe([e["monotonicity_by_label"][g] for e in runs]) for g in (0, 1)],
            "monotonicity_by_direction": [describe([e["monotonicity_by_direction"][g] for e in runs])
                                          for g in (0, 1)],
            "kendall_tau": describe([e["kendall_tau"] for e in runs]),
            "random_monotonicity": (n - 1) / 2,
        },
        "curves": {"monotonicity": mono_main.mean(axis=0), "kendall_tau": tau_main.mean(axis=0),
                   "pairs": pairs_main.mean(axis=0)},
        "tail": {"frozen": tail_block(frozen), "not_frozen": tail_block(~frozen)},
    }
    factor = None
    if mono_f[1.0] and len(mono_f[1.0]) == len(data):
        curves = {f: (np.mean(mono_f[f], axis=0), np.mean(agg_f[f], axis=0)) for f in (1.0, 1.25)}
        factor = {
            str(f): {"monotonicity": curves[f][0], "authors": curves[f][1],
                     "points_at_final_frame": float(np.mean([
                         sum(k == d.run.result.swaps for k in authors_frames(d.run.result.swaps, f))
                         for d in data]))}
            for f in (1.0, 1.25)
        }
        factor["max_abs_difference"] = {
            "monotonicity": float(np.abs(curves[1.25][0] - curves[1.0][0]).max()),
            "authors": float(np.abs(curves[1.25][1] - curves[1.0][1]).max()),
        }
        factor["max_point"] = {str(f): {"authors": float(curves[f][1].max()),
                                        "authors_percent": int(curves[f][1].argmax())} for f in (1.0, 1.25)}

    aggregation: dict = {"random_level": {r.value: float(random_level(setup.counts, r)) for r in RULERS},
                         "grids": {}}
    sers = {}
    for grid in Grid:
        block: dict = {"runs_used": len(profiles[grid])}
        if len(profiles[grid]) == len(data):
            for ruler in RULERS:
                s = series(profiles[grid], ruler)
                sers[(grid, ruler)] = s
                block[ruler.value] = {**_peaks_block(s), "final": float(mean_curve(s)[100]),
                                      "final_runs": describe(s.curves[:, 100])}
        aggregation["grids"][grid.value] = block
    zones = {
        "label0_share": np.mean(zones_label, axis=0),
        "down_share": np.mean(zones_down, axis=0),
        "mean_value": np.mean(zones_value, axis=0),
    }
    t_measure = time.perf_counter() - started - t_runs

    recolor = None
    if setup.block in cfg.recolor_blocks:
        real_final = {r: aggregation["grids"]["main"][r.value]["final"] for r in RULERS}
        recolor = _recolor(setup, cfg, data, final_orders, real_final)  # type: ignore[arg-type]
    t_recolor = time.perf_counter() - started - t_runs - t_measure

    stops = Counter(e["stop"] for e in runs)
    stop = {
        "runs": len(runs),
        "shares": {k: stops[k] / len(runs) for k in ("frozen", "swap_limit", "attempt_limit")},
        "swaps": describe([e["swaps"] for e in runs]),
        "attempts": describe([e["attempts"] for e in runs]),
        "selection": _mean_dicts([e["selection"] for e in runs]),
        "activity_mean": _mean_dicts([e["activity"] for e in runs]),
        "activity_mean_not_frozen": (_mean_dicts([e["activity"] for e, f in zip(runs, frozen) if not f])
                                     if (~frozen).any() else None),
        "frozen_have_no_moving": all(e["activity"]["moving"] == 0 for e in runs if e["stop"] == "frozen"),
        "limits_respected": all(e["swaps"] <= setup.max_swaps and e["attempts"] <= cfg.max_attempts
                                for e in runs),
    }
    collected.report = {
        "block": setup.block, "composition": setup.comp, "kind": setup.kind, "burst_limit": setup.burst,
        "max_swaps": setup.max_swaps, "directions": "random" if setup.random_dir else "by_type",
        "algotypes": {str(k): v.value for k, v in setup.rules.items()},
        "per_run": runs, "stop": stop, "order": order, "factor": factor, "aggregation": aggregation,
        "zones": zones, "recolor": recolor,
        "seconds": {"runs": t_runs, "measures": t_measure, "recolor": t_recolor,
                    "total": time.perf_counter() - started},
    }
    log(f"{setup.name}: {time.perf_counter() - started:.1f} с")
    return collected


# ---------------------------------------------------------------------------
# Весь опыт
# ---------------------------------------------------------------------------


def build_report(cfg: Config, log: Callable[[str], None] = lambda _: None) -> dict:
    started = time.perf_counter()
    collected: dict[str, Collected] = {}
    for s in cfg.setups:
        collected[s.name] = process(s, cfg, log)
    # Блок B продолжает прогоны Блока A: первые обмены совпадают (по отпечаткам), а прогоны,
    # остановленные в A не потолком, в B те же целиком.
    ceiling = {}
    for s in cfg.setups:
        if s.block != "B":
            continue
        a_name = f"A:{s.comp}@{burst_name(s.burst)}"
        a_stops = [e["stop"] for e in collected[a_name].report["per_run"]]
        ok = []
        for stop_a, (s_a, fp_a, _), (s_b, _, fp_b) in zip(a_stops, collected[a_name].fingerprints,
                                                          collected[s.name].fingerprints):
            same_len = s_b >= s_a if stop_a == "swap_limit" else s_b == s_a
            ok.append(same_len and fp_b == fp_a)
        ceiling[s.name] = {"prefix_matches_block_A": all(ok), "runs": len(ok),
                           "continued_runs": sum(st == "swap_limit" for st in a_stops)}
    t_setups = time.perf_counter() - started
    reports = {name: col.report for name, col in collected.items()}

    def ok(rep: dict) -> bool:
        st = rep["stop"]
        return bool(st["frozen_have_no_moving"] and st["limits_respected"])

    report = {
        "experiment": "stage5_disorder",
        "mode": "run_seed_directional (src/variants.py): правила ↓ как у авторов, остановка frozen / "
                "лимит обменов / лимит попыток; заход 1 или до насыщения",
        "config": {
            "n": cfg.n, "values": "0..N−1 без повторов", "bursts": list(BURSTS), "seeds": list(cfg.seeds),
            "max_attempts": cfg.max_attempts, "swaps_a": cfg.swaps_a, "swaps_b": cfg.swaps_b,
            "dir_seed": cfg.dir_seed, "dir_seed_rule": "SplitMix64(dir_seed + seed), random_directions",
            "recolor_seed": cfg.recolor_seed, "recolor_repeats": cfg.recolor_repeats,
            "recolor_blocks": list(cfg.recolor_blocks), "level": cfg.level, "zones": cfg.zones,
            "tail_from_percent": cfg.tail_from, "labels": "метка 0 — первый алготип (↑ в Блоках A, B), "
                                                          "метка 1 — второй (↓)",
        },
        "environment": _environment(),
        "setups": reports,
        "ceiling_check": ceiling,
        "invariants_ok": all(ok(r) for r in reports.values()) and all(
            c["prefix_matches_block_A"] for c in ceiling.values()),
        "timing_seconds": {"setups": t_setups, "total": time.perf_counter() - started},
    }
    return to_json(report)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Сводка в терминал
# ---------------------------------------------------------------------------


def _tag(burst: int) -> str:
    return "∞" if burst == UNLIMITED_BURST else str(burst)


def summary_text(report: dict) -> str:
    cfg = report["config"]
    setups = report["setups"]
    n = cfg["n"]
    lines: list[str] = []

    def names(block, comps):
        for burst in cfg["bursts"]:
            for comp in comps:
                name = f"{block}:{comp}@{burst_name(burst)}"
                if name in setups:
                    yield burst, comp, setups[name]

    lines.append("(а) ОСТАНОВКА: frozen / swap_limit / attempt_limit; обмены ср. [мин, макс]; попытки ср.; "
                 "на финише хотят ходить (из них могут обменяться; «выборов» только указатель)")
    for block, comps in (("A", BY_TYPE), ("B", BY_TYPE_MIXES), ("C", RANDOM)):
        lim = cfg["swaps_b"] if block == "B" else cfg["swaps_a"]
        lines.append(f"  Блок {block} (потолок {lim}{', направления случайно' if block == 'C' else ''}):")
        for burst, comp, s in names(block, comps):
            st = s["stop"]
            sh = st["shares"]
            act = st["activity_mean"]
            lines.append(
                f"    @{_tag(burst):<2} {comp:<6} {sh['frozen']:.2f}/{sh['swap_limit']:.2f}/{sh['attempt_limit']:.2f}  "
                f"обм. {st['swaps']['mean']:.0f} [{st['swaps']['min']:.0f}, {st['swaps']['max']:.0f}]  "
                f"поп. {st['attempts']['mean']:.0f}  хотят {act['moving']:.1f} (обмен {act['can_swap']:.1f}; "
                f"указ. {act['selection_pointer_only']:.1f})  по алгот. "
                + " ".join(f"{k[0].upper()}:{x:.1f}" for k, x in act["moving_by_rule"].items() if x))
    for name, c in report["ceiling_check"].items():
        lines.append(f"  {name}: первые обмены совпадают с Блоком A — {'да' if c['prefix_matches_block_A'] else 'НЕТ'}")

    lines.append("")
    lines.append(f"(б) ПОРЯДОК НА ФИНИШЕ: monotonicity (0..{n - 1}; случайно {(n - 1) / 2}) / τ Кендалла; "
                 "monotonicity по меткам (↑-группа, ↓-группа; 0..49); хвост незамёрзших")
    for block, comps in (("A", BY_TYPE), ("B", BY_TYPE_MIXES), ("C", RANDOM)):
        for burst, comp, s in names(block, comps):
            f = s["order"]["final"]
            by = f["monotonicity_by_label"] if block != "C" else f["monotonicity_by_direction"]
            tail = s["order"]["tail"]["not_frozen"]
            ttxt = ""
            if tail:
                m = tail["monotonicity"]
                ttxt = (f" | хвост ({tail['runs']}): mono 50→80 {m['change_50_80']:+.1f}, 80→100 {m['change_80_100']:+.1f}, "
                        f"размах посл.20% {tail['last_20_range']['monotonicity']['mean']:.1f}")
            grp = "по напр." if block == "C" else "по меткам"
            lines.append(
                f"  {block}@{_tag(burst):<2} {comp:<6} {f['monotonicity']['mean']:5.1f} / {f['kendall_tau']['mean']:+.3f}  "
                f"{grp} ↑ {by[0]['mean']:.1f}, ↓ {by[1]['mean']:.1f}" + ttxt)
    fa = setups.get(f"A:{BY_TYPE[0]}@1", {}).get("factor")
    if fa:
        lines.append(f"  factor 1.25 у авторов: точек на финальном кадре {fa['1.25']['points_at_final_frame']:.0f} из 101 "
                     f"(при 1.0 — {fa['1.0']['points_at_final_frame']:.0f}); наиб. расхождение кривых:")
        for burst, comp, s in names("A", BY_TYPE):
            fac = s["factor"]
            if fac:
                lines.append(f"    A@{_tag(burst):<2} {comp:<6} mono {fac['max_abs_difference']['monotonicity']:.1f}, "
                             f"AUTHORS {fac['max_abs_difference']['authors']:.3f}; макс. AUTHORS "
                             f"{fac['max_point']['1.0']['authors']:.3f}@{fac['max_point']['1.0']['authors_percent']} → "
                             f"{fac['max_point']['1.25']['authors']:.3f}@{fac['max_point']['1.25']['authors_percent']}")

    lines.append("")
    lines.append("(в) АГРЕГАЦИЯ (Grid.MAIN): PAIRS пик@% / финиш / ср.личн.макс.; AUTHORS пик / финиш; "
                 "перекрашивание p (пик, финиш) и уровень")
    for block, comps in (("A", BY_TYPE), ("B", BY_TYPE_MIXES), ("C", RANDOM)):
        for burst, comp, s in names(block, comps):
            g = s["aggregation"]["grids"]["main"]
            p, a = g["pairs"], g["authors"]
            rc = s["recolor"]
            rtxt = ""
            if rc:
                rp = rc["rulers"]["pairs"]
                rtxt = f" | p {rp['peak']['p_value']:.3f}, {rp['final']['p_value']:.3f} (ур. {rp['final']['mean']:.3f})"
            lines.append(
                f"  {block}@{_tag(burst):<2} {comp:<6} {p['peaks']['peak']:.3f}@{p['peaks']['peak_percent']:<3} "
                f"{p['final']:.3f} {p['peaks']['mean_grid_max']:.3f} | {a['peaks']['peak']:.3f} {a['final']:.3f}{rtxt}")
    lines.append("  карта 10 зон на финише (слева направо): доля метки 0 (↑-группы) / доля ↓ / среднее значение")
    for block, comps in (("A", BY_TYPE_MIXES), ("C", RANDOM)):
        for burst, comp, s in names(block, comps):
            z = s["zones"]
            lines.append(f"    {block}@{_tag(burst):<2} {comp:<6} " + " ".join(f"{x:.2f}" for x in z["label0_share"]))
            lines.append(f"    {'':<4}{'':<7}↓ " + " ".join(f"{x:.2f}" for x in z["down_share"]))
            lines.append(f"    {'':<4}{'':<7}v " + " ".join(f"{x:5.1f}" for x in z["mean_value"]))

    lines.append("")
    lines.append("(г) БЛОК C против БЛОКА A: см. строки C в (а)–(в); пары по составу:")
    pairs = {"B+S": "S↑+B↓", "B+I": "B↑+I↓", "I+S": "I↑+S↓"}
    for burst in cfg["bursts"]:
        for c_comp, a_comp in pairs.items():
            c = setups.get(f"C:{c_comp}@{burst_name(burst)}")
            a = setups.get(f"A:{a_comp}@{burst_name(burst)}")
            if not (a and c):
                continue
            lines.append(
                f"  @{_tag(burst):<2} {c_comp} случайно / {a_comp} по типу: frozen {c['stop']['shares']['frozen']:.2f} / "
                f"{a['stop']['shares']['frozen']:.2f}; mono {c['order']['final']['monotonicity']['mean']:.1f} / "
                f"{a['order']['final']['monotonicity']['mean']:.1f}; τ {c['order']['final']['kendall_tau']['mean']:+.3f} / "
                f"{a['order']['final']['kendall_tau']['mean']:+.3f}; PAIRS финиш "
                f"{c['aggregation']['grids']['main']['pairs']['final']:.3f} / {a['aggregation']['grids']['main']['pairs']['final']:.3f}")

    lines.append("")
    lines.append("(д) «ВЫБОР»: обменов ↑ / из них с обратной стороны / сдвигов указателя; то же ↓; указателей за краем на финише")
    for block, comps in (("A", BY_TYPE), ("B", BY_TYPE_MIXES), ("C", RANDOM)):
        for burst, comp, s in names(block, comps):
            if "S" not in comp:
                continue
            sel = s["stop"]["selection"]
            lines.append(
                f"  {block}@{_tag(burst):<2} {comp:<6} ↑ {sel['up_swaps']:.0f} / {sel['up_reverse_side_swaps']:.1f} / "
                f"{sel['up_pointer_moves']:.0f};  ↓ {sel['down_swaps']:.0f} / {sel['down_reverse_side_swaps']:.1f} / "
                f"{sel['down_pointer_moves']:.0f};  за краем {s['stop']['activity_mean']['selection_pointer_outside']:.1f}")

    lines.append("")
    lines.append(f"инварианты: {'в порядке' if report['invariants_ok'] else 'НАРУШЕНЫ'}; "
                 f"время: {report['timing_seconds']['total']:.1f} с")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/stage5_disorder.json"))
    parser.add_argument("--summary", type=Path, help="только напечатать сводку по готовому JSON")
    args = parser.parse_args(argv)

    if args.summary is not None:
        report = json.loads(args.summary.read_text(encoding="utf-8"))
        print(summary_text(report))
        return 0 if report["invariants_ok"] else 1

    report = build_report(default_config(), log=lambda msg: print(msg, file=sys.stderr, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    print(summary_text(report))
    print(f"записано: {args.out}", file=sys.stderr)
    return 0 if report["invariants_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
