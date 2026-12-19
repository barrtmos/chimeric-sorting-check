"""Этап 5, часть 1: подвижность и расслоение очереди (задание 07, Гипотеза 2).

Одношаговый режим без потоков. Прогоны — ``src/variants.py`` (при активности 100% у всех
меток он побитно совпадает с ``engine_fast``), каждый seed проходится дважды: первый проход
даёт снимки и число обменов S, второй — счётчик движения по четвертям пути.

Часть 1. Пузырёк против медленного пузырька (Контроль № 3):
    N = 100, значения 0..99, {0: 50, 1: 50}, обе метки — пузырёк; метка 0 («быстрые»)
    ходит всегда, метка 1 («медленные») — с активностью 100, 75, 50, 25, 10, 5%.
    Обмены и попытки с инвариантом «обмены == инверсии»; три линейки (Grid.MAIN), три
    показателя пика; парный бутстреп против 100%; перекрашивание по линейкам и соседству;
    серии в точке пика; соседство по парам «быстрый–быстрый», «медленный–медленный»,
    «быстрый–медленный».

Часть 2. Рентген смесей этапа 4 (B+S, B+I, I+S при N = 100; B+I+S при N = 99):
    zones     — средняя доля каждого алготипа в 10 зонах очереди на старте, 10%, в точке
                пика (PAIRS), 50% и на финише;
    strata    — стратифицированное перемешивание меток (A «на месте», B «отсортированный
                префикс» и «финальный префикс», C «10 зон») в 11 точках 0..100% и в точке
                пика: реальная агрегация против перемешанной внутри страт, доля
                объяснённого избытка, доля нетривиальных страт;
    movement  — анатомия движения каждого алготипа по четвертям пути.
Рентген (zones, strata, movement) считается и для уровней части 1 — это дёшево и
показывает, расслаивает ли очередь сама разница в скорости.

Случайность — только SplitMix64 с явными seed (пишутся в JSON). Перемешивание внутри страт:
для каждого состава и разбиения — свой поток SplitMix64(strata_seed), он идёт по точкам
пути в порядке возрастания, внутри точки — по прогонам в порядке seed, по ``repeats``
повторов на прогон.

Запуск полного опыта (только по команде пользователя):
    .venv/bin/python -m experiments.stage5_mobility --out results/stage5_mobility.json
Сводка по готовому JSON:
    .venv/bin/python -m experiments.stage5_mobility --summary results/stage5_mobility.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.stage4_baseline import (
    RULE_CODES,
    RUN_THRESHOLDS,
    _compositions,
    _environment,
    _group_fields,
    _peaks_block,
    _point_stats,
    _sorting,
    describe,
    to_json,
)
from src.aggregation import (
    RULERS,
    Grid,
    Ruler,
    grid_frames,
    label_pair,
    neighbour_episodes,
    profile,
    random_level,
    summarize_neighbours,
    trajectory,
)
from src.cells import Rule
from src.engine import DEFAULT_MAX_ATTEMPTS
from src.metrics import inversions
from src.stats import paired_bootstrap, peaks, recolor_series, series
from src.variants import (
    MV_ATTEMPTS,
    MV_BLOCKED,
    MV_FIELDS,
    MV_MOVED,
    MV_MOVED_LEN,
    MV_MOVED_SIGNED,
    MV_NO_ACTION,
    MV_OWN_LEN,
    MV_OWN_SIGNED,
    MV_POINTER,
    MV_SKIPPED,
    MV_SWAPS,
    QUARTERS,
    label_codes_of,
    run_seed_with_movement,
    strata_in_place,
    strata_info,
    strata_prefix,
    strata_zones,
    stratified_pairs_fast,
    zone_shares,
)

SLOW_LEVELS = (100, 75, 50, 25, 10, 5)
ZONE_POINTS = ("start", "p10", "peak", "p50", "final")
PARTITIONS = ("in_place", "sorted_prefix", "final_prefix", "zones")
PARTITION_NAMES = {
    "in_place": "A: на месте / нет",
    "sorted_prefix": "B: отсорт. префикс / хвост",
    "final_prefix": "B': финальный префикс / хвост",
    "zones": "C: 10 зон",
}


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Один состав опыта: правила и активность каждой метки, роли меток для отчёта."""

    name: str
    part: str  # "mobility" (часть 1) или "mix" (часть 2)
    values: tuple[int, ...]
    counts: dict[int, int]
    rules: dict[int, Rule]
    activity: dict[int, int]
    roles: dict[int, str]  # метка -> «fast»/«slow» или код алготипа


@dataclass(frozen=True)
class Config:
    setups: tuple[Setup, ...]
    seeds: tuple[int, ...]
    max_attempts: int
    bootstrap_seed: int
    bootstrap_repeats: int
    recolor_seed: int
    recolor_repeats: int
    strata_seed: int
    strata_repeats: int
    level: float
    zones: int
    min_excess: float  # ниже этого избытка над случайным долю объяснённого не считаем
    run_thresholds: tuple[int, ...] = RUN_THRESHOLDS


def mobility_setups(n: int) -> tuple[Setup, ...]:
    values = tuple(range(n))
    counts = {0: n // 2, 1: n - n // 2}
    rules = {0: Rule.BUBBLE, 1: Rule.BUBBLE}
    return tuple(
        Setup(f"B|B@{p}", "mobility", values, dict(counts), dict(rules), {0: 100, 1: p},
              {0: "fast", 1: "slow"})
        for p in SLOW_LEVELS
    )


def mix_setups(n_pair: int, n_triple: int) -> tuple[Setup, ...]:
    out = []
    for comp in _compositions(n_pair, n_triple):
        if comp.kind != "mix":
            continue
        out.append(Setup(
            comp.name, "mix", comp.values, dict(comp.counts), dict(comp.rules),
            {label: 100 for label in comp.counts},
            {label: RULE_CODES[rule] for label, rule in comp.rules.items()},
        ))
    return tuple(out)


def default_config() -> Config:
    """Условия задания 07."""
    return Config(
        setups=mobility_setups(100) + mix_setups(100, 99),
        seeds=tuple(range(100)),
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        bootstrap_seed=20240105,
        bootstrap_repeats=10_000,
        recolor_seed=1,
        recolor_repeats=1_000,
        strata_seed=7,
        strata_repeats=200,
        level=0.95,
        zones=10,
        min_excess=0.01,
    )


def smoke_config() -> Config:
    """Малая конфигурация для дымовых тестов."""
    return Config(
        setups=mobility_setups(12) + mix_setups(12, 12),
        seeds=tuple(range(4)),
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        bootstrap_seed=20240105,
        bootstrap_repeats=40,
        recolor_seed=1,
        recolor_repeats=6,
        strata_seed=7,
        strata_repeats=5,
        level=0.95,
        zones=10,
        min_excess=0.01,
    )


# ---------------------------------------------------------------------------
# Один состав
# ---------------------------------------------------------------------------


@dataclass
class Collected:
    report: dict
    series: dict[Ruler, object]


def _neighbours(setup: Setup, summaries: list) -> dict:
    labels = sorted(setup.counts)
    by_pair = {}
    for k, a in enumerate(labels):
        for b in labels[k:]:
            key = label_pair(a, b)
            groups = [s.by_label_pair[key] for s in summaries if key in s.by_label_pair]
            by_pair[f"{a}-{b}"] = {
                "roles": f"{setup.roles[a]}-{setup.roles[b]}",
                "runs_present": len(groups),
                **_group_fields(groups),
            }
    return {
        "same": _group_fields([s.same for s in summaries]),
        "other": _group_fields([s.other for s in summaries]),
        "by_label_pair": by_pair,
    }


def _movement(setup: Setup, total: np.ndarray, runs: int, label_order: tuple[int, ...]) -> dict:
    """Счётчик движения: суммы по прогонам и производные по четвертям и за весь путь."""
    def block(m: np.ndarray) -> dict:
        tried = m[MV_ATTEMPTS] - m[MV_SKIPPED]
        swaps, moved = m[MV_SWAPS], m[MV_MOVED]
        return {
            "totals": {name: int(m[i]) for i, name in enumerate(MV_FIELDS)},
            "per_run": {
                "attempts": m[MV_ATTEMPTS] / runs,
                "skipped": m[MV_SKIPPED] / runs,
                "swaps_initiated": swaps / runs,
                "moved_by_others": moved / runs,
                "pointer_moves": m[MV_POINTER] / runs,
                "no_action": m[MV_NO_ACTION] / runs,
            },
            "blocked_share": m[MV_BLOCKED] / tried if tried else float("nan"),
            "swap_share": swaps / tried if tried else float("nan"),
            "own_mean_length": m[MV_OWN_LEN] / swaps if swaps else float("nan"),
            "own_mean_shift": m[MV_OWN_SIGNED] / swaps if swaps else float("nan"),
            "moved_mean_length": m[MV_MOVED_LEN] / moved if moved else float("nan"),
            "moved_mean_shift": m[MV_MOVED_SIGNED] / moved if moved else float("nan"),
        }

    out = {}
    for c, label in enumerate(label_order):
        out[str(label)] = {
            "role": setup.roles[label],
            "algotype": setup.rules[label].value,
            "activity": setup.activity[label],
            "cells": setup.counts[label],
            "quarters": [block(total[q, c]) for q in range(QUARTERS)],
            "whole": block(total[:, c].sum(axis=0)),
        }
    return out


def _strata_of(partition: str, values: np.ndarray, zones: int) -> np.ndarray:
    if partition == "in_place":
        return strata_in_place(values)
    if partition == "sorted_prefix":
        return strata_prefix(values)
    if partition == "final_prefix":
        return strata_prefix(values, final=True)
    return strata_zones(len(values), zones)


def _strata(setup: Setup, cfg: Config, trajs, start_values, start_codes, peak_percent) -> dict:
    n = len(setup.values)
    denom = n - 1
    rand = float(random_level(setup.counts, Ruler.PAIRS))
    points = sorted(set(range(0, 101, 10)) | {peak_percent})
    grids = [grid_frames(t.swaps, Grid.MAIN) for t in trajs]
    out: dict = {"random_level": rand, "points": points, "peak_percent": peak_percent, "partitions": {}}
    for partition in PARTITIONS:
        state = cfg.strata_seed
        by_point = {}
        for point in points:
            real = np.zeros(len(trajs), dtype=np.int64)
            shuffled = np.zeros((len(trajs), cfg.strata_repeats), dtype=np.int64)
            infos = []
            for r, t in enumerate(trajs):
                frame = t.frames[grids[r][point]]
                codes = start_codes[r][frame]
                vals = start_values[r][frame]
                strata = _strata_of(partition, vals, cfg.zones)
                real[r] = int(np.count_nonzero(codes[:-1] == codes[1:]))
                state, shuffled[r] = stratified_pairs_fast(codes, strata, state, cfg.strata_repeats)
                infos.append(strata_info(codes, strata))
            real_sum = int(real.sum())
            per_repeat = shuffled.sum(axis=0)  # сумма пар по прогонам в каждом повторе
            k = int(np.count_nonzero(per_repeat >= real_sum))
            series_values = per_repeat / (len(trajs) * denom)
            real_mean = real_sum / (len(trajs) * denom)
            strat_mean = float(series_values.mean())
            low, high = np.quantile(series_values, [(1 - cfg.level) / 2, (1 + cfg.level) / 2])
            excess = real_mean - rand
            sizes = [i.mean_nontrivial_size for i in infos]
            by_point[str(point)] = {
                "real": real_mean,
                "stratified": strat_mean,
                "low": float(low),
                "high": float(high),
                "share_not_below": k / cfg.strata_repeats,
                "p_value": (k + 1) / (cfg.strata_repeats + 1),
                "excess": excess,
                "explained_share": (strat_mean - rand) / excess if excess >= cfg.min_excess else None,
                "strata_mean": float(np.mean([i.strata for i in infos])),
                "nontrivial_share": float(np.mean([i.nontrivial_share for i in infos])),
                "permutable_cell_share": float(np.mean([i.nontrivial_cells / n for i in infos])),
                "mean_nontrivial_size": float(np.nanmean(sizes)) if any(s == s for s in sizes)
                else float("nan"),
            }
        out["partitions"][partition] = by_point
    return out


def _zones(setup: Setup, cfg: Config, trajs, start_codes, peak_percent, label_order) -> dict:
    grids = [grid_frames(t.swaps, Grid.MAIN) for t in trajs]
    frames = {
        "start": [0] * len(trajs),
        "p10": [g[10] for g in grids],
        "peak": [g[peak_percent] for g in grids],
        "p50": [g[50] for g in grids],
        "final": [t.swaps for t in trajs],
    }
    out: dict = {"peak_percent": peak_percent, "zone_of_position": strata_zones(len(setup.values), cfg.zones),
                 "points": {}}
    for point in ZONE_POINTS:
        shares = np.mean([
            zone_shares(start_codes[r][t.frames[f]], len(label_order), cfg.zones)
            for r, (t, f) in enumerate(zip(trajs, frames[point]))
        ], axis=0)
        out["points"][point] = {
            str(label): {"role": setup.roles[label], "shares": shares[:, c]}
            for c, label in enumerate(label_order)
        }
    return out


def process(setup: Setup, cfg: Config, log: Callable[[str], None]) -> Collected:
    started = time.perf_counter()
    label_order = tuple(sorted(setup.counts))
    trajs, runs, start_values, start_codes = [], [], [], []
    movement = np.zeros((QUARTERS, len(label_order), len(MV_FIELDS)), dtype=np.int64)
    movement_ok = True
    for seed in cfg.seeds:
        run = run_seed_with_movement(seed, setup.values, setup.counts, setup.rules, setup.activity,
                                     max_attempts=cfg.max_attempts)
        r = run.result
        m = run.movement
        movement += m
        movement_ok &= bool(
            m[:, :, MV_SWAPS].sum() == r.swaps == m[:, :, MV_MOVED].sum()
            and m[:, :, MV_ATTEMPTS].sum() == r.attempts
            and m[:, :, MV_OWN_SIGNED].sum() + m[:, :, MV_MOVED_SIGNED].sum() == 0
        )
        values = np.array([c.value for c in r.start], dtype=np.int64)
        runs.append({
            "seed": seed, "swaps": r.swaps, "attempts": r.attempts,
            "inversions": inversions(values.tolist()), "stop": r.stop.value,
            "swaps_initiated": {str(lab): int(m[:, c, MV_SWAPS].sum()) for c, lab in enumerate(label_order)},
            "skipped": int(m[:, :, MV_SKIPPED].sum()),
        })
        trajs.append(trajectory(r))
        start_values.append(values)
        start_codes.append(label_codes_of([c.label for c in r.start], label_order))
    t_runs = time.perf_counter() - started

    profiles = [profile(t, Grid.MAIN) for t in trajs]
    ser = {ruler: series(profiles, ruler) for ruler in RULERS}
    aggregation = {
        "random_level": {ruler.value: float(random_level(setup.counts, ruler)) for ruler in RULERS},
        "grid": Grid.MAIN.value,
        **{ruler.value: _peaks_block(ser[ruler]) for ruler in RULERS},
    }
    for run, prof in zip(runs, profiles):
        run["grid_max_pairs"] = prof.grid_max[Ruler.PAIRS]
        run["frame_max_pairs"] = prof.frame_max[Ruler.PAIRS]
    peak_percent = peaks(ser[Ruler.PAIRS]).peak_percent

    frames = {
        "start": [0] * len(trajs),
        "peak": [grid_frames(t.swaps, Grid.MAIN)[peak_percent] for t in trajs],
        "final": [t.swaps for t in trajs],
    }
    run_section: dict = {"peak_percent": peak_percent}
    for point, fs in frames.items():
        stats = _point_stats([t.frame_labels(f) for t, f in zip(trajs, fs)], setup, cfg.run_thresholds)
        for label, block in stats["by_label"].items():
            block["role"] = setup.roles[int(label)]
        run_section[point] = stats

    episodes = [neighbour_episodes(t) for t in trajs]
    summaries = [summarize_neighbours(t, e) for t, e in zip(trajs, episodes)]

    recolor = None
    if setup.part == "mobility":
        summary = recolor_series(trajs, seed=cfg.recolor_seed, repeats=cfg.recolor_repeats,
                                 grid=Grid.MAIN, level=cfg.level, episodes=episodes)
        recolor = {
            "rulers": {
                ruler.value: {"real": s.real, "indicators": s.indicators}
                for ruler, s in summary.rulers.items()
            },
            "real_neighbours": summary.real_neighbours,
            "neighbours": summary.neighbours,
        }
    t_measure = time.perf_counter() - started - t_runs

    xray = {
        "zones": _zones(setup, cfg, trajs, start_codes, peak_percent, label_order),
        "strata": _strata(setup, cfg, trajs, start_values, start_codes, peak_percent),
        "movement": _movement(setup, movement, len(trajs), label_order),
    }
    t_xray = time.perf_counter() - started - t_runs - t_measure

    sorting = _sorting(setup, runs)  # type: ignore[arg-type]
    sorting["invariants"]["movement_consistent_all"] = movement_ok
    sorting["skipped"] = describe([r["skipped"] for r in runs])
    sorting["swaps_initiated"] = {
        str(lab): describe([r["swaps_initiated"][str(lab)] for r in runs]) for lab in label_order
    }
    report = {
        "part": setup.part,
        "n": len(setup.values),
        "counts": setup.counts,
        "algotypes": {str(k): v.value for k, v in setup.rules.items()},
        "activity": setup.activity,
        "roles": setup.roles,
        "per_run": runs,
        "sorting": sorting,
        "aggregation": aggregation,
        "runs": run_section,
        "neighbours": _neighbours(setup, summaries),
        "recolor": recolor,
        "xray": xray,
        "seconds": {"runs": t_runs, "measures": t_measure, "xray": t_xray},
    }
    log(f"{setup.name}: {time.perf_counter() - started:.1f} с")
    return Collected(report, ser)


# ---------------------------------------------------------------------------
# Весь опыт
# ---------------------------------------------------------------------------


def _bootstrap(cfg: Config, collected: dict[str, Collected]) -> list[dict]:
    control = "B|B@100"
    out = []
    if control not in collected:
        return out
    for setup in cfg.setups:
        if setup.part != "mobility" or setup.name == control:
            continue
        for ruler in RULERS:
            out.append({
                "experiment": setup.name, "control": control, "grid": Grid.MAIN.value,
                "ruler": ruler.value,
                "result": paired_bootstrap(collected[setup.name].series[ruler], collected[control].series[ruler],
                                           seed=cfg.bootstrap_seed, repeats=cfg.bootstrap_repeats,
                                           level=cfg.level),
            })
    return out


def build_report(cfg: Config, log: Callable[[str], None] = lambda _: None) -> dict:
    names = [s.name for s in cfg.setups]
    if len(set(names)) != len(names):
        raise ValueError("имена составов повторяются")
    started = time.perf_counter()
    collected = {s.name: process(s, cfg, log) for s in cfg.setups}
    t_setups = time.perf_counter() - started
    bootstrap = _bootstrap(cfg, collected)
    t_bootstrap = time.perf_counter() - started - t_setups
    log(f"бутстреп: {t_bootstrap:.1f} с")

    def ok(col: Collected) -> bool:
        inv = col.report["sorting"]["invariants"]
        return bool(inv["swaps_le_inversions_all"] and inv["swaps_eq_inversions_all"] is not False
                    and inv["movement_consistent_all"] and col.report["sorting"]["sorted_share"] == 1.0)

    report = {
        "experiment": "stage5_mobility",
        "mode": "одношаговый режим без потоков; активность метки — вероятность в процентах, "
                "что выбранная клетка этой метки делает ход (src/variants.py)",
        "config": {
            "seeds": list(cfg.seeds),
            "max_attempts": cfg.max_attempts,
            "bootstrap_seed": cfg.bootstrap_seed,
            "bootstrap_repeats": cfg.bootstrap_repeats,
            "recolor_seed": cfg.recolor_seed,
            "recolor_repeats": cfg.recolor_repeats,
            "strata_seed": cfg.strata_seed,
            "strata_repeats": cfg.strata_repeats,
            "level": cfg.level,
            "zones": cfg.zones,
            "min_excess": cfg.min_excess,
            "run_thresholds": list(cfg.run_thresholds),
            "setups": {
                s.name: {"part": s.part, "n": len(s.values), "counts": s.counts,
                         "algotypes": {str(k): v.value for k, v in s.rules.items()},
                         "activity": s.activity, "roles": s.roles}
                for s in cfg.setups
            },
        },
        "environment": _environment(),
        "setups": {name: col.report for name, col in collected.items()},
        "bootstrap": bootstrap,
        "invariants_ok": all(ok(col) for col in collected.values()),
        "timing_seconds": {"setups": t_setups, "bootstrap": t_bootstrap,
                           "total": time.perf_counter() - started},
    }
    return to_json(report)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Сводка в терминал
# ---------------------------------------------------------------------------


def _f(x, fmt: str = ".3f") -> str:
    return "—" if x is None else format(x, fmt)


def summary_text(report: dict) -> str:
    lines: list[str] = []
    setups = report["setups"]
    mobility = [name for name, s in setups.items() if s["part"] == "mobility"]
    mixes = [name for name, s in setups.items() if s["part"] == "mix"]
    boot = {(b["experiment"], b["ruler"]): b["result"] for b in report["bootstrap"]}

    lines.append("(а) ПУЗЫРЁК ПРОТИВ МЕДЛЕННОГО ПУЗЫРЬКА (N = 100, 50/50, Grid.MAIN, PAIRS; случайный 0.495)")
    lines.append(f"{'медл.':>6} {'обмены':>7} {'попытки':>9} {'обм=инв':>7} {'иниц. быстр/медл':>17} "
                 f"{'пик@%':>10} {'ср.инд.':>7} {'по кадрам':>9} {'пик−100% [95%]':>24} {'p перекр.':>9}")
    for name in mobility:
        s = setups[name]
        so = s["sorting"]
        pk = s["aggregation"]["pairs"]["peaks"]
        init = so["swaps_initiated"]
        b = boot.get((name, "pairs"))
        diff = "—" if b is None else (f"{b['diff']['peak']['estimate']:+.3f} "
                                       f"[{b['diff']['peak']['low']:+.3f}, {b['diff']['peak']['high']:+.3f}]")
        p = s["recolor"]["rulers"]["pairs"]["indicators"]["peak"]["p_value"] if s["recolor"] else None
        lines.append(
            f"{s['activity']['1']:>5}% {so['swaps']['mean']:>7.1f} {so['attempts']['mean']:>9.0f} "
            f"{str(so['invariants']['swaps_eq_inversions_all']):>7} "
            f"{init['0']['mean']:>8.0f}/{init['1']['mean']:<8.0f} "
            f"{pk['peak']:>6.3f}@{pk['peak_percent']:<3} {pk['mean_grid_max']:>7.3f} {pk['mean_frame_max']:>9.3f} "
            f"{diff:>24} {_f(p):>9}")
    lines.append("    в точке пика: серии (ср. макс. длина) и соседство (ср. длительность эпизода, кадры)")
    lines.append(f"{'медл.':>6} {'макс.серия':>10} {'быстр.':>7} {'медл.':>7} {'дол.в сериях>=5':>15} "
                 f"{'быстр–быстр':>11} {'медл–медл':>10} {'быстр–медл':>10} {'p соседства свои−чужие':>23}")
    for name in mobility:
        s = setups[name]
        pt = s["runs"]["peak"]
        nb = s["neighbours"]["by_label_pair"]
        p = s["recolor"]["neighbours"]["same_minus_other_frames"]["p_value"] if s["recolor"] else None
        lines.append(
            f"{s['activity']['1']:>5}% {pt['mean_max_length']:>10.2f} {pt['by_label']['0']['mean_max_length']:>7.2f} "
            f"{pt['by_label']['1']['mean_max_length']:>7.2f} {pt['share_in_runs_ge_5']:>15.3f} "
            f"{_f(nb['0-0']['mean_frames'], '.1f'):>11} {_f(nb['1-1']['mean_frames'], '.1f'):>10} "
            f"{_f(nb['0-1']['mean_frames'], '.1f'):>10} {_f(p):>23}")

    lines.append("")
    lines.append("(б) ДОЛЯ АЛГОТИПА ПО 10 ЗОНАМ (слева направо) В ТОЧКЕ ПИКА PAIRS, среднее по 100 прогонам")
    for name in mixes + [m for m in mobility if m in ("B|B@100", "B|B@5")]:
        z = setups[name]["xray"]["zones"]
        lines.append(f"  {name} (пик {z['peak_percent']}%):")
        for label, block in z["points"]["peak"].items():
            row = " ".join(f"{x:.2f}" for x in block["shares"])
            lines.append(f"    {block['role']:>5}: {row}")

    lines.append("")
    lines.append("(в) СТРАТИФИЦИРОВАННОЕ ПЕРЕМЕШИВАНИЕ В ТОЧКЕ ПИКА (PAIRS): сколько избытка над случайным объясняет разбиение")
    lines.append(f"  {'состав':<9} {'разбиение':<30} {'реал.':>6} {'страт.':>6} {'[95%]':>15} {'случ.':>6} "
                 f"{'объясн.':>8} {'нетрив.страт':>12} {'перестав.клеток':>15} {'ср.размер':>9}")
    for name in mixes + [m for m in mobility if m in ("B|B@25", "B|B@5")]:
        st = setups[name]["xray"]["strata"]
        peak = str(st["peak_percent"])
        for partition, by_point in st["partitions"].items():
            e = by_point[peak]
            ex = "—" if e["explained_share"] is None else f"{100 * e['explained_share']:.0f}%"
            lines.append(
                f"  {name:<9} {PARTITION_NAMES[partition]:<30} {e['real']:>6.3f} {e['stratified']:>6.3f} "
                f"[{e['low']:.3f}, {e['high']:.3f}] {st['random_level']:>6.3f} {ex:>8} "
                f"{e['nontrivial_share']:>12.2f} {e['permutable_cell_share']:>15.2f} "
                f"{_f(e['mean_nontrivial_size'], '.1f'):>9}")

    lines.append("")
    lines.append("(г) ДВИЖЕНИЕ ПО ЧЕТВЕРТЯМ ПУТИ (на прогон; длина и сдвиг — на один обмен; влево < 0)")
    lines.append(f"  {'состав':<9} {'тип':<5} {'чтв':>3} {'попытки':>9} {'свои обм.':>9} {'чужие':>7} "
                 f"{'блок.%':>7} {'указат.':>8} {'своя дл.':>8} {'свой сдв.':>9} {'чуж.дл.':>8} {'чуж.сдв.':>8}")
    for name in mixes + [m for m in mobility if m == "B|B@5"]:
        mv = setups[name]["xray"]["movement"]
        for label, block in mv.items():
            for q, qb in enumerate(block["quarters"]):
                pr = qb["per_run"]
                lines.append(
                    f"  {name:<9} {block['role']:<5} {q + 1:>3} {pr['attempts']:>9.0f} "
                    f"{pr['swaps_initiated']:>9.1f} {pr['moved_by_others']:>7.1f} "
                    f"{_f(None if qb['blocked_share'] is None else 100 * qb['blocked_share'], '.1f'):>7} "
                    f"{pr['pointer_moves']:>8.1f} {_f(qb['own_mean_length'], '.2f'):>8} "
                    f"{_f(qb['own_mean_shift'], '+.2f'):>9} {_f(qb['moved_mean_length'], '.2f'):>8} "
                    f"{_f(qb['moved_mean_shift'], '+.2f'):>8}")
    lines.append("")
    lines.append(f"инварианты: {'в порядке' if report['invariants_ok'] else 'НАРУШЕНЫ'}; "
                 f"время: {report['timing_seconds']['total']:.1f} с")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/stage5_mobility.json"))
    parser.add_argument("--summary", type=Path, help="только напечатать сводку по готовому JSON")
    args = parser.parse_args(argv)

    if args.summary is not None:
        report = json.loads(args.summary.read_text(encoding="utf-8"))
        print(summary_text(report))
        return 0 if report["invariants_ok"] else 1

    report = build_report(default_config(), log=lambda msg: print(msg, file=sys.stderr, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8"
    )
    print(summary_text(report))
    print(f"записано: {args.out}", file=sys.stderr)
    return 0 if report["invariants_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
