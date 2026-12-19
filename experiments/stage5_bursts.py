"""Этап 5, часть 2: режим «заходами» — модель потоков авторов (задание 08, Гипотеза 1).

Заход начинается со случайной клетки и принадлежит ей: клетка делает попытки подряд,
пока может действовать и пока попыток в заходе меньше burst_limit (``src/variants.py``,
``run_seed_bursts``). При burst_limit = 1 прогон побитно совпадает с базовым движком, то
есть с этапом 4.

Составы (seed = 0..99, значения без повторов, по возрастанию, лимит попыток 10^7):
    Блок A (N = 100, 50/50): смеси B+S, B+I, I+S; контроли B|B, I|I, S|S;
    Блок B (N = 99, 33/33/33): смесь B+I+S; контроль B|B|B.
Длины захода: 1, 5, 20, 100 и «до насыщения» (потолок 10 000, упирание считается).

Что считается (по каждому составу и длине захода):
    sorting      — доля завершённых, инварианты обменов, обмены, попытки, заходы;
    bursts       — по каждой метке: заходы, заходы с обменом, попытки и обмены в заходе
                   (среднее, максимум), гистограмма числа обменов за заход, обрезанные потолком;
    aggregation  — три линейки на обеих сетках, три показателя пика, срез первых 20 прогонов;
    runs         — однородные серии на старте, в точке пика и на финише (общее и по меткам);
    neighbours   — продолжительность соседства: свои, чужие и по парам меток;
    recolor      — Контроль № 2 (для длин 20 и «до насыщения»: 4 смеси, B|B, S|S);
    xray         — карта 10 зон и стратифицированное перемешивание (для длин 1 и «до
                   насыщения», 4 смеси) — прямое сравнение с одношаговым режимом из 07.
bootstrap — Контроль № 1: каждая смесь против своих контролей при той же длине захода,
Grid.MAIN / PAIRS и Grid.AUTHORS / AUTHORS.

Составы считаются по одному: от записей прогонов остаются только кривые и сводки.
Вся случайность — SplitMix64 с явными seed, они пишутся в JSON.

Запуск полного опыта (только по команде пользователя):
    .venv/bin/python -m experiments.stage5_bursts --out results/stage5_bursts.json
Сводка по готовому JSON:
    .venv/bin/python -m experiments.stage5_bursts --summary results/stage5_bursts.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments.stage4_baseline import (
    RULE_CODES,
    RUN_THRESHOLDS,
    Composition,
    _compositions,
    _environment,
    _neighbours,
    _peaks_block,
    _point_stats,
    _sorting,
    describe,
    to_json,
)
from experiments.stage5_mobility import _strata, _zones
from src.aggregation import (
    RULERS,
    Grid,
    Ruler,
    grid_frames,
    neighbour_episodes,
    profile,
    random_level,
    summarize_neighbours,
    trajectory,
)
from src.engine import DEFAULT_MAX_ATTEMPTS
from src.metrics import inversions
from src.stats import paired_bootstrap, peaks, recolor_series, series
from src.variants import (
    BS_ATTEMPTS_MAX,
    BS_ATTEMPTS_SUM,
    BS_BURSTS,
    BS_CUT,
    BS_FIELDS,
    BS_SWAPS_MAX,
    BS_SWAPS_SUM,
    BS_WITH_SWAP,
    UNLIMITED_BURST,
    label_codes_of,
    run_seed_bursts,
)

LIMITS = (1, 5, 20, 100, UNLIMITED_BURST)
COMPOSITION_NAMES = ("B+S", "B+I", "I+S", "B|B", "I|I", "S|S", "B+I+S", "B|B|B")
COMPARISONS = (
    ("B+S", "B|B"), ("B+S", "S|S"),
    ("B+I", "B|B"), ("B+I", "I|I"),
    ("I+S", "I|I"), ("I+S", "S|S"),
    ("B+I+S", "B|B|B"),
)
BOOTSTRAP_VIEWS = ((Grid.MAIN, Ruler.PAIRS), (Grid.AUTHORS, Ruler.AUTHORS))
RECOLOR_LIMITS = (20, UNLIMITED_BURST)
RECOLOR_TARGETS = ("B+S", "B+I", "I+S", "B+I+S", "B|B", "S|S")
XRAY_LIMITS = (1, UNLIMITED_BURST)
XRAY_TARGETS = ("B+S", "B+I", "I+S", "B+I+S")

# Цифры статьи (для сводки): обмены и пики смесей (сетка и линейка кода авторов).
PAPER_SWAPS = {"B|B": 2448.8, "I|I": 2482.8, "S|S": 1095.5, "B+I": 2476.02, "B+S": 1740.9,
               "I+S": 1534.77}
PAPER_PEAKS = {"B+S": (0.72, 42), "B+I": (0.65, 21), "I+S": (0.69, 19), "B+I+S": (0.62, 22)}
PAPER_CONTROL_TEXT = "0.57–0.65 (по тексту статьи)"


def limit_name(limit: int) -> str:
    return "inf" if limit == UNLIMITED_BURST else str(limit)


def setup_name(comp: str, limit: int) -> str:
    return f"{comp}@{limit_name(limit)}"


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    """Состав этапа 4 при данной длине захода (поля — как ждут сводки этапов 4 и 5)."""

    comp: Composition
    limit: int

    @property
    def name(self) -> str:
        return setup_name(self.comp.name, self.limit)

    @property
    def values(self) -> tuple[int, ...]:
        return self.comp.values

    @property
    def counts(self) -> dict[int, int]:
        return self.comp.counts

    @property
    def rules(self):
        return self.comp.rules

    @property
    def roles(self) -> dict[int, str]:
        return {label: RULE_CODES[rule] for label, rule in self.comp.rules.items()}


@dataclass(frozen=True)
class Config:
    compositions: tuple[Composition, ...]
    limits: tuple[int, ...]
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
    min_excess: float
    authors_slice: int
    comparisons: tuple[tuple[str, str], ...] = COMPARISONS
    recolor_limits: tuple[int, ...] = RECOLOR_LIMITS
    recolor_targets: tuple[str, ...] = RECOLOR_TARGETS
    xray_limits: tuple[int, ...] = XRAY_LIMITS
    xray_targets: tuple[str, ...] = XRAY_TARGETS
    run_thresholds: tuple[int, ...] = RUN_THRESHOLDS

    @property
    def setups(self) -> tuple[Setup, ...]:
        return tuple(Setup(c, limit) for c in self.compositions for limit in self.limits)


def _pick(n_pair: int, n_triple: int) -> tuple[Composition, ...]:
    by_name = {c.name: c for c in _compositions(n_pair, n_triple)}
    return tuple(by_name[name] for name in COMPOSITION_NAMES)


def default_config() -> Config:
    """Условия задания 08."""
    return Config(
        compositions=_pick(100, 99),
        limits=LIMITS,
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
        authors_slice=20,
    )


def smoke_config() -> Config:
    """Малая конфигурация для дымовых тестов."""
    return Config(
        compositions=_pick(12, 12),
        limits=LIMITS,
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
        authors_slice=2,
    )


# ---------------------------------------------------------------------------
# Один состав при одной длине захода
# ---------------------------------------------------------------------------


@dataclass
class Collected:
    report: dict
    series: dict[tuple[Grid, Ruler], object] = field(default_factory=dict)


def _bursts(setup: Setup, stats: np.ndarray, maxima: np.ndarray, hist: np.ndarray, runs: int,
            label_order: tuple[int, ...]) -> dict:
    """Счётчик заходов по меткам: суммы по прогонам, максимумы, средние, гистограмма."""
    out = {}
    for c, label in enumerate(label_order):
        s = stats[c]
        bursts, with_swap = int(s[BS_BURSTS]), int(s[BS_WITH_SWAP])
        out[str(label)] = {
            "algotype": setup.rules[label].value,
            # Суммы по прогонам; у полей-максимумов — максимум по прогонам.
            "totals": {
                name: int(maxima[c, 0] if i == BS_ATTEMPTS_MAX else maxima[c, 1] if i == BS_SWAPS_MAX else s[i])
                for i, name in enumerate(BS_FIELDS)
            },
            "bursts_per_run": bursts / runs,
            "with_swap_share": with_swap / bursts if bursts else float("nan"),
            "mean_attempts": s[BS_ATTEMPTS_SUM] / bursts if bursts else float("nan"),
            "max_attempts": int(maxima[c, 0]),
            "mean_swaps": s[BS_SWAPS_SUM] / bursts if bursts else float("nan"),
            "mean_swaps_when_swapping": s[BS_SWAPS_SUM] / with_swap if with_swap else float("nan"),
            "max_swaps": int(maxima[c, 1]),
            "cut_by_limit": int(s[BS_CUT]),
            # Доля обменов метки, сделанных в заходах с k обменами подряд (k = 1, 2–4, 5–9, 10+).
            "swap_share_by_burst_size": _swap_share(hist[c]),
            "swaps_per_burst_hist": hist[c],
        }
    return out


def _swap_share(hist: np.ndarray) -> dict[str, float]:
    k = np.arange(hist.size)
    swaps = hist * k
    total = swaps.sum()
    bins = {"1": (1, 2), "2-4": (2, 5), "5-9": (5, 10), "10+": (10, hist.size)}
    return {name: float(swaps[a:b].sum() / total) if total else float("nan")
            for name, (a, b) in bins.items()}


def process(setup: Setup, cfg: Config, log: Callable[[str], None]) -> Collected:
    started = time.perf_counter()
    label_order = tuple(sorted(setup.counts))
    n = len(setup.values)
    trajs, runs, start_values, start_codes = [], [], [], []
    stats = np.zeros((len(label_order), len(BS_FIELDS)), dtype=np.int64)
    maxima = np.zeros((len(label_order), 2), dtype=np.int64)
    hist = np.zeros((len(label_order), n + 1), dtype=np.int64)
    bursts_ok = True
    for seed in cfg.seeds:
        run = run_seed_bursts(seed, setup.values, setup.counts, setup.rules, setup.limit,
                              max_attempts=cfg.max_attempts)
        r = run.result
        stats += run.stats
        maxima[:, 0] = np.maximum(maxima[:, 0], run.stats[:, BS_ATTEMPTS_MAX])
        maxima[:, 1] = np.maximum(maxima[:, 1], run.stats[:, BS_SWAPS_MAX])
        hist += run.swap_hist
        bursts_ok &= bool(
            run.stats[:, BS_SWAPS_SUM].sum() == r.swaps
            and run.stats[:, BS_ATTEMPTS_SUM].sum() == r.attempts
            and run.swap_hist.sum() == run.stats[:, BS_BURSTS].sum()
            and run.stats[:, BS_ATTEMPTS_MAX].max() <= setup.limit
        )
        values = np.array([c.value for c in r.start], dtype=np.int64)
        runs.append({
            "seed": seed, "swaps": r.swaps, "attempts": r.attempts,
            "inversions": inversions(values.tolist()), "stop": r.stop.value,
            "bursts": int(run.stats[:, BS_BURSTS].sum()),
            "cut_by_limit": int(run.stats[:, BS_CUT].sum()),
        })
        trajs.append(trajectory(r))
        start_values.append(values)
        start_codes.append(label_codes_of([c.label for c in r.start], label_order))
    t_runs = time.perf_counter() - started

    profiles = {grid: [] for grid in Grid}
    for t in trajs:
        profiles[Grid.MAIN].append(profile(t, Grid.MAIN))
        if t.swaps > 0:
            profiles[Grid.AUTHORS].append(profile(t, Grid.AUTHORS))
    collected = Collected(report={})
    aggregation: dict = {
        "random_level": {ruler.value: float(random_level(setup.counts, ruler)) for ruler in RULERS},
        "grids": {},
    }
    for grid in Grid:
        block: dict = {"runs_used": len(profiles[grid])}
        if len(profiles[grid]) == len(trajs):
            for ruler in RULERS:
                s = series(profiles[grid], ruler)
                collected.series[(grid, ruler)] = s
                block[ruler.value] = _peaks_block(s)
        aggregation["grids"][grid.value] = block
    k = cfg.authors_slice
    if len(profiles[Grid.AUTHORS]) == len(trajs) and k <= len(trajs):
        aggregation["authors_first_runs"] = {
            "runs": k, "grid": Grid.AUTHORS.value, "ruler": Ruler.AUTHORS.value,
            **_peaks_block(series(profiles[Grid.AUTHORS][:k], Ruler.AUTHORS)),
        }
    for run, prof in zip(runs, profiles[Grid.MAIN]):
        run["grid_max_pairs"] = prof.grid_max[Ruler.PAIRS]
        run["frame_max_pairs"] = prof.frame_max[Ruler.PAIRS]
    peak_percent = peaks(collected.series[(Grid.MAIN, Ruler.PAIRS)]).peak_percent

    frames = {
        "start": [0] * len(trajs),
        "peak": [grid_frames(t.swaps, Grid.MAIN)[peak_percent] for t in trajs],
        "final": [t.swaps for t in trajs],
    }
    run_section: dict = {"peak_percent": peak_percent}
    for point, fs in frames.items():
        run_section[point] = _point_stats([t.frame_labels(f) for t, f in zip(trajs, fs)],
                                          setup, cfg.run_thresholds)  # type: ignore[arg-type]

    episodes = [neighbour_episodes(t) for t in trajs]
    summaries = [summarize_neighbours(t, e) for t, e in zip(trajs, episodes)]
    t_measure = time.perf_counter() - started - t_runs

    recolor = None
    if setup.limit in cfg.recolor_limits and setup.comp.name in cfg.recolor_targets:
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
    t_recolor = time.perf_counter() - started - t_runs - t_measure

    xray = None
    if setup.limit in cfg.xray_limits and setup.comp.name in cfg.xray_targets:
        xray = {
            "zones": _zones(setup, cfg, trajs, start_codes, peak_percent, label_order),  # type: ignore[arg-type]
            "strata": _strata(setup, cfg, trajs, start_values, start_codes, peak_percent),  # type: ignore[arg-type]
        }

    sorting = _sorting(setup, runs)  # type: ignore[arg-type]
    sorting["invariants"]["burst_counter_consistent_all"] = bursts_ok
    sorting["bursts"] = describe([r["bursts"] for r in runs])
    sorting["cut_by_limit_total"] = sum(r["cut_by_limit"] for r in runs)

    collected.report = {
        "composition": setup.comp.name,
        "burst_limit": setup.limit,
        "block": setup.comp.block,
        "kind": setup.comp.kind,
        "n": n,
        "counts": setup.counts,
        "algotypes": {str(k): v.value for k, v in setup.rules.items()},
        "per_run": runs,
        "sorting": sorting,
        "bursts": _bursts(setup, stats, maxima, hist, len(trajs), label_order),
        "aggregation": aggregation,
        "runs": run_section,
        "neighbours": _neighbours(setup, summaries),  # type: ignore[arg-type]
        "recolor": recolor,
        "xray": xray,
        "seconds": {"runs": t_runs, "measures": t_measure, "recolor": t_recolor,
                    "total": time.perf_counter() - started},
    }
    log(f"{setup.name}: {time.perf_counter() - started:.1f} с")
    return collected


# ---------------------------------------------------------------------------
# Весь опыт
# ---------------------------------------------------------------------------


def _bootstrap(cfg: Config, collected: dict[str, Collected]) -> list[dict]:
    out = []
    for limit in cfg.limits:
        for mix, control in cfg.comparisons:
            for grid, ruler in BOOTSTRAP_VIEWS:
                exp = collected[setup_name(mix, limit)].series.get((grid, ruler))
                ctrl = collected[setup_name(control, limit)].series.get((grid, ruler))
                entry = {"experiment": mix, "control": control, "burst_limit": limit,
                         "grid": grid.value, "ruler": ruler.value}
                entry["result"] = None if exp is None or ctrl is None else paired_bootstrap(
                    exp, ctrl, seed=cfg.bootstrap_seed, repeats=cfg.bootstrap_repeats, level=cfg.level,
                )
                out.append(entry)
    return out


def build_report(cfg: Config, log: Callable[[str], None] = lambda _: None) -> dict:
    names = [c.name for c in cfg.compositions]
    if len(set(names)) != len(names):
        raise ValueError("имена составов повторяются")
    for mix, control in cfg.comparisons:
        if mix not in names or control not in names:
            raise ValueError(f"сравнение {mix} против {control}: такого состава нет")

    started = time.perf_counter()
    collected = {s.name: process(s, cfg, log) for s in cfg.setups}
    t_setups = time.perf_counter() - started
    bootstrap = _bootstrap(cfg, collected)
    t_bootstrap = time.perf_counter() - started - t_setups
    log(f"бутстреп: {t_bootstrap:.1f} с")

    def ok(col: Collected) -> bool:
        so = col.report["sorting"]
        inv = so["invariants"]
        return bool(inv["swaps_le_inversions_all"] and inv["swaps_eq_inversions_all"] is not False
                    and inv["burst_counter_consistent_all"] and so["sorted_share"] == 1.0)

    report = {
        "experiment": "stage5_bursts",
        "mode": "режим «заходами»: случайная клетка делает попытки подряд, пока может действовать "
                "и пока попыток в заходе меньше burst_limit (src/variants.py, run_seed_bursts)",
        "config": {
            "limits": list(cfg.limits),
            "unlimited_burst": UNLIMITED_BURST,
            "seeds": list(cfg.seeds),
            "max_attempts": cfg.max_attempts,
            "bootstrap_seed": cfg.bootstrap_seed,
            "bootstrap_repeats": cfg.bootstrap_repeats,
            "bootstrap_views": [[g.value, r.value] for g, r in BOOTSTRAP_VIEWS],
            "recolor_seed": cfg.recolor_seed,
            "recolor_repeats": cfg.recolor_repeats,
            "recolor_limits": list(cfg.recolor_limits),
            "recolor_targets": list(cfg.recolor_targets),
            "strata_seed": cfg.strata_seed,
            "strata_repeats": cfg.strata_repeats,
            "xray_limits": list(cfg.xray_limits),
            "xray_targets": list(cfg.xray_targets),
            "level": cfg.level,
            "zones": cfg.zones,
            "min_excess": cfg.min_excess,
            "authors_slice": cfg.authors_slice,
            "comparisons": [list(c) for c in cfg.comparisons],
            "run_thresholds": list(cfg.run_thresholds),
            "compositions": {
                c.name: {"block": c.block, "kind": c.kind, "n": len(c.values), "counts": c.counts,
                         "algotypes": {str(k): v.value for k, v in c.rules.items()}}
                for c in cfg.compositions
            },
            "paper": {"swaps": PAPER_SWAPS, "peaks": {k: list(v) for k, v in PAPER_PEAKS.items()},
                      "control_text": PAPER_CONTROL_TEXT},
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
    cfg = report["config"]
    limits = cfg["limits"]
    comps = list(cfg["compositions"])
    mixes = [c for c in comps if cfg["compositions"][c]["kind"] == "mix"]
    setups = report["setups"]
    heads = " ".join(f"{('∞' if L == cfg['unlimited_burst'] else str(L)):>9}" for L in limits)

    def get(comp, limit):
        return setups[setup_name(comp, limit)]

    lines = ["(а) ОБМЕНЫ (среднее по прогонам) ПРИ ДЛИНЕ ЗАХОДА 1..∞ ПРОТИВ СТАТЬИ; вторая строка — попытки"]
    lines.append(f"  {'состав':<7} {heads}   {'статья':>8}")
    for c in comps:
        row = " ".join(f"{get(c, L)['sorting']['swaps']['mean']:>9.1f}" for L in limits)
        paper = cfg["paper"]["swaps"].get(c)
        lines.append(f"  {c:<7} {row}   {_f(paper, '.1f'):>8}")
        row = " ".join(f"{get(c, L)['sorting']['attempts']['mean']:>9.0f}" for L in limits)
        lines.append(f"  {'':<7} {row}")
    lines.append("  инварианты: " + ", ".join(
        f"{c}: {'да' if all(get(c, L)['sorting']['invariants']['swaps_le_inversions_all'] and get(c, L)['sorting']['invariants']['swaps_eq_inversions_all'] is not False for L in limits) else 'НЕТ'}"
        for c in comps))
    lines.append("  обрезано потолком 10 000: " + str(sum(get(c, cfg["unlimited_burst"])["sorting"]["cut_by_limit_total"]
                                                    for c in comps)))

    lines.append("")
    lines.append("(б) ПИКИ: пик средней кривой @ % и средний личный максимум по 101 точке")
    for title, grid, ruler in (("сетка и линейка авторов (Grid.AUTHORS / AUTHORS)", "authors", "authors"),
                               ("основная (Grid.MAIN / PAIRS)", "main", "pairs")):
        lines.append(f"  {title}")
        lines.append(f"  {'состав':<7} " + " ".join(f"{('∞' if L == cfg['unlimited_burst'] else str(L)):>14}" for L in limits)
                     + f"   {'статья':>10}")
        for c in comps:
            cells = []
            for L in limits:
                pk = get(c, L)["aggregation"]["grids"][grid][ruler]["peaks"]
                cells.append(f"{pk['peak']:.3f}@{pk['peak_percent']:<2}/{pk['mean_grid_max']:.3f}")
            paper = cfg["paper"]["peaks"].get(c)
            ptxt = f"{paper[0]:.2f}@{paper[1]}" if paper and grid == "authors" else ""
            lines.append(f"  {c:<7} " + " ".join(f"{x:>14}" for x in cells) + f"   {ptxt:>10}")
    lines.append(f"  контроль в статье: {cfg['paper']['control_text']}")
    lines.append("  бутстреп (Grid.MAIN / PAIRS): разность пиков смесь − контроль [95%]")
    boot = {(b["experiment"], b["control"], b["burst_limit"], b["grid"]): b["result"] for b in report["bootstrap"]}
    for mix, control in cfg["comparisons"]:
        cells = []
        for L in limits:
            r = boot.get((mix, control, L, "main"))
            d = r["diff"]["peak"] if r else None
            cells.append("—" if d is None else f"{d['estimate']:+.3f}[{d['low']:+.3f},{d['high']:+.3f}]")
        lines.append(f"  {mix + ' − ' + control:<16} " + " ".join(f"{x:>22}" for x in cells))
    lines.append("  перекрашивание (Grid.MAIN, пик PAIRS): реальный / средний перекрашенный, p")
    for c in cfg["recolor_targets"]:
        cells = []
        for L in cfg["recolor_limits"]:
            rc = get(c, L)["recolor"]
            ind = rc["rulers"]["pairs"]["indicators"]["peak"]
            cells.append(f"{('∞' if L == cfg['unlimited_burst'] else L)}: {ind['real']:.3f}/{ind['mean']:.3f} p={ind['p_value']:.3f}")
        lines.append(f"  {c:<7} " + "   ".join(cells))

    lines.append("")
    lines.append("(в) ЗАХОДЫ ПО АЛГОТИПАМ: попыток в заходе (ср./макс.), обменов подряд в заходе с обменом (ср./макс.),")
    lines.append("    доля обменов метки, сделанных сериями из 10+ подряд")
    for c in comps:
        for L in limits:
            b = get(c, L)["bursts"]
            seen = {}
            for label, blk in b.items():
                seen.setdefault(blk["algotype"], []).append(blk)
            cells = []
            for algotype, blks in seen.items():
                blk = blks[0] if len(blks) == 1 else None
                if blk is None:  # X|X — объединить метки
                    mean_att = sum(x["totals"]["attempts_sum"] for x in blks) / sum(x["totals"]["bursts"] for x in blks)
                    ws = sum(x["totals"]["bursts_with_swap"] for x in blks)
                    mean_sw = sum(x["totals"]["swaps_sum"] for x in blks) / ws if ws else float("nan")
                    max_att = max(x["max_attempts"] for x in blks)
                    max_sw = max(x["max_swaps"] for x in blks)
                    ten = np.nanmean([x["swap_share_by_burst_size"]["10+"] or 0.0 for x in blks])
                else:
                    mean_att, max_att = blk["mean_attempts"], blk["max_attempts"]
                    mean_sw, max_sw = blk["mean_swaps_when_swapping"], blk["max_swaps"]
                    ten = blk["swap_share_by_burst_size"]["10+"] or 0.0
                code = {"bubble": "B", "insertion": "I", "selection": "S"}.get(algotype, algotype)
                cells.append(f"{code}: {mean_att:6.2f}/{max_att:<5} {_f(mean_sw, '5.2f')}/{max_sw:<3} 10+:{ten:4.2f}")
            lines.append(f"  {c + '@' + ('∞' if L == cfg['unlimited_burst'] else str(L)):<11} " + "   ".join(cells))

    lines.append("")
    lines.append("(г) ПРИ ЗАХОДЕ ∞ ПРОТИВ ОДНОШАГОВОГО (захода 1 = этап 4 / задание 07)")
    for c in cfg["xray_targets"]:
        for L in cfg["xray_limits"]:
            s = get(c, L)
            z = s["xray"]["zones"]
            st = s["xray"]["strata"]
            peak = str(st["peak_percent"])
            cz = st["partitions"]["zones"][peak]
            ex = "—" if cz["explained_share"] is None else f"{100 * cz['explained_share']:.0f}%"
            nb = s["neighbours"]
            tag = "∞" if L == cfg["unlimited_burst"] else str(L)
            lines.append(f"  {c}@{tag}: пик {z['peak_percent']}%, реал. {cz['real']:.3f}, зоны C {cz['stratified']:.3f} "
                         f"(объясн. {ex}); соседство свои/чужие {nb['same']['mean_frames']:.1f}/{nb['other']['mean_frames']:.1f} кадра")
            for label, blk in z["points"]["peak"].items():
                lines.append(f"      {blk['role']}: " + " ".join(f"{x:.2f}" for x in blk["shares"]))
            pairs = ", ".join(f"{v['algotypes']} {_f(v['mean_frames'], '.1f')}" for v in nb["by_label_pair"].values())
            lines.append(f"      по парам: {pairs}")
    lines.append("")
    lines.append(f"инварианты: {'в порядке' if report['invariants_ok'] else 'НАРУШЕНЫ'}; "
                 f"время: {report['timing_seconds']['total']:.1f} с")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/stage5_bursts.json"))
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
