"""Этап 5, часть 3: повторяющиеся значения и правило равенства (задание 09, Гипотеза 3).

Прогоны — общий прогон ``src/variants.py`` (``run_seed_variant``): длина захода 1 или
«до насыщения» (10 000), вариант «выбора» с обменом с равными, фиксированное разрешение
ничьих. Вместо снимков хранятся позиции обменов, нужные кадры восстанавливаются прокруткой.

Блок A (как в статье): N = 100, значения 0..9 по 10, состав 50/50.
Блок B (как в коде авторов): N = 200, значения 0..9 по 20, состав 100/100.
    В обоих: смеси B+S, B+I, I+S и контроли B|B, I|I, S|S; заход 1 и ∞.
Блок C1: «выбор» с обменом с равными (selection_swap_equal), N = 100, 10×10: смеси B+S, I+S
    и контроль S|S; лимит обменов max_swaps. Контроли B|B и I|I для сравнения берутся из
    Блока A: «выбора» в них нет, вариант на них не действует, прогоны совпадают побитно.
Блок C2: фиксированное разрешение ничьих (tie-break), N = 100, 10×10: ключ = 10·v + ранг,
    ранги копий каждого значения — SplitMix64(tie_seed + seed); смеси B+S, B+I, I+S и
    контроли B|B, I|I, S|S. Старт по значениям и меткам — тот же, что в Блоке A.

Что считается:
    sorting      — доля завершённых, причины остановки, обмены, попытки, инварианты;
    aggregation  — три линейки на обеих сетках: пик средней кривой, средние личные
                   максимумы и ЗНАЧЕНИЕ НА ФИНИШЕ (100% пути); срез первых 20 прогонов;
    runs         — однородные серии в точке пика и на финише (и в особой точке C1/C2);
    finish       — рентген финиша: пары внутри блоков равных значений и на границах,
                   перемешивание меток внутри блоков (200 повторов), профиль позиций
                   внутри блока; для C2 то же в момент, когда выстроились сами значения;
    entry        — Блок A: вход клеток в итоговый блок (первый и последний вход, выходы);
    recolor      — перекрашивание (Grid.MAIN): пик и финальная точка, коридор и p;
    bootstrap    — парный бутстреп смеси против обоих своих контролей: пик и финиш.

Запуск полного опыта (только по команде пользователя):
    .venv/bin/python -m experiments.stage5_duplicates --out results/stage5_duplicates.json
Сводка по готовому JSON:
    .venv/bin/python -m experiments.stage5_duplicates --summary results/stage5_duplicates.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from experiments.stage4_baseline import (
    RULE_CODES,
    RUN_THRESHOLDS,
    _environment,
    _peaks_block,
    _point_stats,
    describe,
    to_json,
)
from src.aggregation import (
    RULERS,
    Grid,
    Ruler,
    grid_frames,
    label_codes,
    profile,
    random_level,
)
from src.aggregation_fast import shuffle_fast
from src.cells import Rule
from src.engine import DEFAULT_MAX_ATTEMPTS
from src.metrics import inversions
from src.rng import SplitMix64
from src.stats import _corridor, mean_curve, paired_bootstrap, peaks, recolor_series, series
from src.variants import (
    UNLIMITED_BURST,
    block_entry,
    block_index,
    block_pairs,
    block_position_profile,
    first_sorted_frame,
    frames_at,
    label_codes_of,
    light_trajectory,
    run_seed_variant,
    stratified_pairs_fast,
    value_changes,
)

B, I, S = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION
BURSTS = (1, UNLIMITED_BURST)
PAIR_COMPS = {
    "B+S": ("mix", (B, S)), "B+I": ("mix", (B, I)), "I+S": ("mix", (I, S)),
    "B|B": ("control", (B, B)), "I|I": ("control", (I, I)), "S|S": ("control", (S, S)),
}
CONTROLS = {"B+S": ("B|B", "S|S"), "B+I": ("B|B", "I|I"), "I+S": ("I|I", "S|S")}
C1_COMPS = ("B+S", "I+S", "S|S")
BOOTSTRAP_VIEWS = ((Grid.MAIN, Ruler.PAIRS), (Grid.AUTHORS, Ruler.AUTHORS))

# Цифры статьи (опыт с повторами, 100 клеток, значения по 10 копий).
PAPER_FINAL = {"B+S": 0.65, "I+S": 0.70}
PAPER_MAX = {"B+S": (0.69, 100), "B+I": (0.63, 13), "I+S": (0.71, 100)}


def burst_name(burst: int) -> str:
    return "inf" if burst == UNLIMITED_BURST else str(burst)


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Setup:
    block: str  # "A", "B", "C1", "C2"
    comp: str
    kind: str
    values: tuple[int, ...]
    counts: dict[int, int]
    rules: dict[int, Rule]
    burst: int
    swap_equal: bool = False
    tie_break: bool = False

    @property
    def name(self) -> str:
        return f"{self.block}:{self.comp}@{burst_name(self.burst)}"

    @property
    def copies(self) -> int:
        """Сколько копий у каждого значения (длина блока)."""
        return max(Counter(self.values).values())


@dataclass(frozen=True)
class Config:
    n_a: int
    n_b: int
    distinct: int
    seeds: tuple[int, ...]
    max_attempts: int
    max_swaps: int
    tie_seed: int
    bootstrap_seed: int
    bootstrap_repeats: int
    recolor_seed: int
    recolor_repeats: int
    strata_seed: int
    strata_repeats: int
    level: float
    authors_slice: int
    min_excess: float = 0.01
    run_thresholds: tuple[int, ...] = (3, 5, 10)
    recolor_targets: tuple[tuple[str, str], ...] = (
        ("A", "B+S"), ("A", "B+I"), ("A", "I+S"), ("A", "B|B"), ("A", "S|S"),
        ("B", "B+S"), ("B", "B+I"), ("B", "I+S"),
    )
    entry_blocks: tuple[str, ...] = ("A",)

    @property
    def setups(self) -> tuple[Setup, ...]:
        out = []

        def make(block, n, comp, burst, **kw):
            kind, (r0, r1) = PAIR_COMPS[comp]
            values = tuple(x * self.distinct // n for x in range(n))
            out.append(Setup(block, comp, kind, values, {0: n // 2, 1: n - n // 2}, {0: r0, 1: r1},
                             burst, **kw))

        for block, n in (("A", self.n_a), ("B", self.n_b)):
            for comp in PAIR_COMPS:
                for burst in BURSTS:
                    make(block, n, comp, burst)
        for comp in C1_COMPS:
            for burst in BURSTS:
                make("C1", self.n_a, comp, burst, swap_equal=True)
        for comp in PAIR_COMPS:
            for burst in BURSTS:
                make("C2", self.n_a, comp, burst, tie_break=True)
        return tuple(out)


def default_config() -> Config:
    """Условия задания 09."""
    return Config(
        n_a=100, n_b=200, distinct=10, seeds=tuple(range(100)), max_attempts=DEFAULT_MAX_ATTEMPTS,
        max_swaps=200_000, tie_seed=10_000, bootstrap_seed=20240105, bootstrap_repeats=10_000,
        recolor_seed=1, recolor_repeats=1_000, strata_seed=7, strata_repeats=200, level=0.95,
        authors_slice=20,
    )


def smoke_config() -> Config:
    """Малая конфигурация для дымовых тестов: N = 20 и 40 (10 значений по 2 и 4 копии)."""
    return Config(
        n_a=20, n_b=40, distinct=10, seeds=tuple(range(4)), max_attempts=DEFAULT_MAX_ATTEMPTS,
        max_swaps=2_000, tie_seed=10_000, bootstrap_seed=20240105, bootstrap_repeats=40,
        recolor_seed=1, recolor_repeats=6, strata_seed=7, strata_repeats=5, level=0.95,
        authors_slice=2,
    )


# ---------------------------------------------------------------------------
# Один состав
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    """Что хранится от одного прогона (без кадров)."""

    swaps: np.ndarray
    start_values: np.ndarray  # значения по стартовым позициям (у C2 — ключи)
    coarse: np.ndarray  # исходные значения 0..9 по стартовым позициям
    codes: np.ndarray  # коды меток по стартовым позициям
    run: object  # VariantRun без кадров (для перекрашивания и лёгкой траектории)


@dataclass
class Collected:
    report: dict
    series: dict[tuple[Grid, Ruler], object] = field(default_factory=dict)


def _random_level(counts) -> dict[str, float]:
    return {r.value: float(random_level(counts, r)) for r in RULERS}


def _finish_xray(setup: Setup, cfg: Config, orders: list[np.ndarray], data: list[RunData],
                 label_order: tuple[int, ...], rng_state: int) -> tuple[dict, int]:
    """Рентген кадра, где значения (исходные 0..9) уже упорядочены: блоки равных значений."""
    n = len(setup.values)
    rand = float(random_level(setup.counts, Ruler.PAIRS))
    inside = []
    real = np.zeros(len(data), dtype=np.int64)
    shuffled = np.zeros((len(data), cfg.strata_repeats), dtype=np.int64)
    profile_counts = np.zeros((setup.copies, len(label_order)), dtype=np.int64)
    state = rng_state
    for r, (order, d) in enumerate(zip(orders, data)):
        codes = d.codes[order]
        coarse = d.coarse[order]
        bp = block_pairs(codes, coarse)
        inside.append(bp)
        real[r] = int(np.count_nonzero(codes[:-1] == codes[1:]))
        state, shuffled[r] = stratified_pairs_fast(codes, block_index(coarse), state, cfg.strata_repeats)
        profile_counts += block_position_profile(codes, coarse, len(label_order))
    denom = len(data) * (n - 1)
    per_repeat = shuffled.sum(axis=0)
    real_mean = real.sum() / denom
    strat = per_repeat / denom
    low, high = np.quantile(strat, [(1 - cfg.level) / 2, (1 + cfg.level) / 2])
    k = int(np.count_nonzero(per_repeat >= real.sum()))
    excess = real_mean - rand
    blocks = n // setup.copies
    shares = profile_counts / (blocks * len(data))
    out = {
        "pairs_real": real_mean,
        "random_level": rand,
        "inside_share": float(np.mean([b.inside_share for b in inside])),
        "boundary_share": float(np.mean([b.boundary_share for b in inside])),
        "inside_expected_share": float(np.mean([b.inside_expected / b.inside_pairs for b in inside])),
        "inside_pairs": inside[0].inside_pairs,
        "boundary_pairs": inside[0].boundary_pairs,
        "in_block_shuffle": {
            "mean": float(strat.mean()), "low": float(low), "high": float(high),
            "share_not_below": k / cfg.strata_repeats, "p_value": (k + 1) / (cfg.strata_repeats + 1),
            "explained_share": float((strat.mean() - rand) / excess) if excess >= cfg.min_excess else None,
        },
        "position_profile": {
            str(label): {"algotype": setup.rules[label].value, "shares": shares[:, c]}
            for c, label in enumerate(label_order)
        },
    }
    return out, state


def _entry(setup: Setup, data: list[RunData], label_order: tuple[int, ...]) -> dict:
    first = {c: [] for c in range(len(label_order))}
    last = {c: [] for c in range(len(label_order))}
    exits = {c: [] for c in range(len(label_order))}
    in_start = {c: [] for c in range(len(label_order))}
    for d in data:
        s = d.swaps.shape[0]
        e = block_entry(d.coarse, d.swaps)
        for c in range(len(label_order)):
            mask = d.codes == c
            first[c].extend((100.0 * e.first[mask] / s).tolist())
            last[c].extend((100.0 * e.last[mask] / s).tolist())
            exits[c].extend(e.exits[mask].tolist())
            in_start[c].extend((e.first[mask] == 0).tolist())
    return {
        str(label): {
            "algotype": setup.rules[label].value,
            "first_entry_percent": float(np.mean(first[c])),
            "last_entry_percent": float(np.mean(last[c])),
            "exits_mean": float(np.mean(exits[c])),
            "exits_max": int(np.max(exits[c])),
            "started_inside_share": float(np.mean(in_start[c])),
            "never_left_share": float(np.mean([x == 0 for x in exits[c]])),
        }
        for c, label in enumerate(label_order)
    }


def _recolor(setup: Setup, cfg: Config, data: list[RunData], final_orders: list[np.ndarray],
             real_final: dict[Ruler, float]) -> dict:
    trajs = [light_trajectory(d.run) for d in data]
    summary = recolor_series(trajs, seed=cfg.recolor_seed, repeats=cfg.recolor_repeats,
                             grid=Grid.MAIN, level=cfg.level)
    # Финальная точка на тех же перекрашенных раскладах: тот же поток SplitMix64 и тот же
    # порядок (повтор за повтором, внутри — прогон за прогоном, коды меток в стартовом порядке).
    n = len(setup.values)
    state = SplitMix64(cfg.recolor_seed).state
    pairs = np.zeros((cfg.recolor_repeats, len(data)), dtype=np.int64)
    same = np.zeros((cfg.recolor_repeats, len(data)), dtype=np.int64)
    base_codes = [label_codes(t.labels) for t in trajs]
    for r in range(cfg.recolor_repeats):
        for i, order in enumerate(final_orders):
            codes = base_codes[i].copy()
            state = shuffle_fast(state, codes)
            row = codes[order]
            eq = row[:-1] == row[1:]
            pairs[r, i] = int(eq.sum())
            ok = np.ones(n, dtype=bool)
            ok[:-1] &= eq
            ok[1:] &= eq
            same[r, i] = int(ok.sum())
    final_values = {
        Ruler.PAIRS: pairs.mean(axis=1) / (n - 1),
        Ruler.AUTHORS: pairs.mean(axis=1) / n,
        Ruler.ALL_SAME: same.mean(axis=1) / n,
    }
    for ruler in RULERS:  # самопроверка: среднее совпадает с полосой перекрашивания на 100%
        expected = summary.rulers[ruler].curve.estimate[100]
        if abs(float(final_values[ruler].mean()) - expected) > 1e-9:
            raise RuntimeError(f"финальная точка перекрашивания разошлась ({ruler.value})")
    return {
        "rulers": {
            ruler.value: {
                "peak": s.indicators["peak"],
                "mean_grid_max": s.indicators["mean_grid_max"],
                "mean_frame_max": s.indicators["mean_frame_max"],
                "final": _corridor(real_final[ruler], final_values[ruler].tolist(), cfg.level),
            }
            for ruler, s in summary.rulers.items()
        },
        "neighbours": summary.neighbours,
    }


def process(setup: Setup, cfg: Config, log: Callable[[str], None]) -> Collected:
    started = time.perf_counter()
    n = len(setup.values)
    k_copies = setup.copies
    label_order = tuple(sorted(setup.counts))
    data: list[RunData] = []
    runs: list[dict] = []
    profiles = {grid: [] for grid in Grid}
    for seed in cfg.seeds:
        run = run_seed_variant(
            seed, setup.values, setup.counts, setup.rules, burst_limit=setup.burst,
            selection_swap_equal=setup.swap_equal,
            max_swaps=cfg.max_swaps if setup.swap_equal else None,
            tie_break_seed=cfg.tie_seed + seed if setup.tie_break else None,
            max_attempts=cfg.max_attempts,
        )
        r = run.result
        start_values = np.array([c.value for c in r.start], dtype=np.int64)
        coarse = start_values // k_copies if setup.tie_break else start_values.copy()
        codes = label_codes_of([c.label for c in r.start], label_order)
        entry = {
            "seed": seed, "swaps": r.swaps, "attempts": r.attempts, "stop": run.stop_reason,
            "inversions": inversions(start_values.tolist()),
            "equal_swaps": int(run.equal_swaps.sum()),
        }
        if setup.swap_equal:
            last, final_values = value_changes(start_values, run.swap_positions)
            entry["last_value_change"] = last
            entry["unsorted_pairs_left"] = int(np.count_nonzero(final_values[:-1] > final_values[1:]))
            entry["inversions_left"] = inversions(final_values.tolist())
        if setup.tie_break:
            entry["coarse_sorted_frame"] = first_sorted_frame(coarse.tolist(), run.swap_positions)
        runs.append(entry)
        traj = light_trajectory(run)
        profiles[Grid.MAIN].append(profile(traj, Grid.MAIN))
        if r.swaps > 0:
            profiles[Grid.AUTHORS].append(profile(traj, Grid.AUTHORS))
        del traj
        data.append(RunData(run.swap_positions, start_values, coarse, codes, run))
    t_runs = time.perf_counter() - started

    collected = Collected(report={})
    aggregation: dict = {"random_level": _random_level(setup.counts), "grids": {}}
    for grid in Grid:
        block: dict = {"runs_used": len(profiles[grid])}
        if len(profiles[grid]) == len(data):
            for ruler in RULERS:
                s = series(profiles[grid], ruler)
                collected.series[(grid, ruler)] = s
                curve = mean_curve(s)
                block[ruler.value] = {**_peaks_block(s), "final": float(curve[100]),
                                      "final_runs": describe(s.curves[:, 100])}
        aggregation["grids"][grid.value] = block
    k = cfg.authors_slice
    if len(profiles[Grid.AUTHORS]) == len(data) and k <= len(data):
        s = series(profiles[Grid.AUTHORS][:k], Ruler.AUTHORS)
        aggregation["authors_first_runs"] = {"runs": k, **_peaks_block(s),
                                             "final": float(mean_curve(s)[100])}
    peak_percent = peaks(collected.series[(Grid.MAIN, Ruler.PAIRS)]).peak_percent

    # Кадры: пик, финиш и особая точка (C1 — последний обмен неравных значений, C2 — первый
    # момент, когда выстроились исходные значения).
    special = None
    if setup.swap_equal:
        special = "value_stall"
    elif setup.tie_break:
        special = "coarse_sorted"
    frames = {"peak": [], "final": [], special: []} if special else {"peak": [], "final": []}
    for d, run_entry in zip(data, runs):
        s = d.swaps.shape[0]
        ks = [grid_frames(s, Grid.MAIN)[peak_percent], s]
        if special == "value_stall":
            ks.append(run_entry["last_value_change"])
        elif special == "coarse_sorted":
            ks.append(run_entry["coarse_sorted_frame"])
        orders = frames_at(n, d.swaps, ks)
        frames["peak"].append(orders[0])
        frames["final"].append(orders[1])
        if special:
            frames[special].append(orders[2])

    run_section: dict = {"peak_percent": peak_percent}
    for point, orders in frames.items():
        run_section[point] = _point_stats([tuple(d.codes[o].tolist()) for d, o in zip(data, orders)],
                                          setup, cfg.run_thresholds)  # type: ignore[arg-type]
    special_section = None
    if special:
        moments = [e["last_value_change" if special == "value_stall" else "coarse_sorted_frame"] for e in runs]
        pairs_at = [int(np.count_nonzero((d.codes[o])[:-1] == (d.codes[o])[1:]))
                    for d, o in zip(data, frames[special])]
        special_section = {
            "point": special,
            "moment_percent": describe([100.0 * m / max(e["swaps"], 1) for m, e in zip(moments, runs)]),
            "moment_swaps": describe(moments),
            "pairs": float(np.mean(pairs_at)) / (n - 1),
            "authors": float(np.mean(pairs_at)) / n,
        }

    finish = None
    state = cfg.strata_seed
    sorted_finish = all(e["stop"] == "sorted" for e in runs)
    if sorted_finish:
        finish = {}
        finish["final"], state = _finish_xray(setup, cfg, frames["final"], data, label_order, state)
        if special == "coarse_sorted":
            finish["coarse_sorted"], state = _finish_xray(setup, cfg, frames[special], data, label_order, state)

    entry_section = _entry(setup, data, label_order) if (setup.block in cfg.entry_blocks and sorted_finish) else None
    t_measure = time.perf_counter() - started - t_runs

    recolor = None
    if (setup.block, setup.comp) in cfg.recolor_targets:
        real_final = {r: aggregation["grids"]["main"][r.value]["final"] for r in RULERS}
        recolor = _recolor(setup, cfg, data, frames["final"], real_final)
    t_recolor = time.perf_counter() - started - t_runs - t_measure

    adjacent_only = all(rule in (B, I) for rule in setup.rules.values())
    stops = Counter(e["stop"] for e in runs)
    sorting = {
        "runs": len(runs),
        "sorted_share": stops["sorted"] / len(runs),
        "stop_reasons": dict(stops),
        "invariants": {
            "swaps_le_inversions_all": None if setup.swap_equal else all(e["swaps"] <= e["inversions"] for e in runs),
            "swaps_eq_inversions_all": (all(e["swaps"] == e["inversions"] for e in runs if e["stop"] == "sorted")
                                        if adjacent_only else None),
            "no_equal_swaps_without_variant": True if setup.swap_equal else all(e["equal_swaps"] == 0 for e in runs),
        },
        "swaps": describe([e["swaps"] for e in runs]),
        "attempts": describe([e["attempts"] for e in runs]),
        "inversions": describe([e["inversions"] for e in runs]),
        "equal_swaps": describe([e["equal_swaps"] for e in runs]),
    }
    if setup.swap_equal:
        sorting["last_value_change"] = describe([e["last_value_change"] for e in runs])
        sorting["unsorted_pairs_left"] = describe([e["unsorted_pairs_left"] for e in runs])
        sorting["inversions_left"] = describe([e["inversions_left"] for e in runs])

    collected.report = {
        "block": setup.block, "composition": setup.comp, "kind": setup.kind, "burst_limit": setup.burst,
        "selection_swap_equal": setup.swap_equal, "tie_break": setup.tie_break,
        "n": n, "copies": k_copies, "counts": setup.counts,
        "algotypes": {str(k): v.value for k, v in setup.rules.items()},
        "per_run": runs, "sorting": sorting, "aggregation": aggregation, "runs": run_section,
        "special": special_section, "finish": finish, "entry": entry_section, "recolor": recolor,
        "seconds": {"runs": t_runs, "measures": t_measure, "recolor": t_recolor,
                    "total": time.perf_counter() - started},
    }
    log(f"{setup.name}: {time.perf_counter() - started:.1f} с")
    return collected


# ---------------------------------------------------------------------------
# Весь опыт
# ---------------------------------------------------------------------------


def _control_name(setup_block: str, control: str, burst: int, names: set[str]) -> str:
    own = f"{setup_block}:{control}@{burst_name(burst)}"
    if own in names:
        return own
    return f"A:{control}@{burst_name(burst)}"  # C1: B|B и I|I без «выбора» — как в Блоке A


def _compact(result) -> dict:
    """Пики, их разность и значение на финише (точка 100% кривой) — опыт, контроль, разность."""
    def at100(band):
        return {"estimate": band.estimate[100], "low": band.low[100], "high": band.high[100]}

    return {
        "runs": result.runs,
        "peaks": result.peaks, "control_peaks": result.control_peaks, "diff": result.diff,
        "final": at100(result.curve), "control_final": at100(result.control_curve),
        "diff_final": at100(result.diff_curve),
    }


def _bootstrap(cfg: Config, collected: dict[str, Collected]) -> list[dict]:
    names = set(collected)
    out = []
    for setup in cfg.setups:
        if setup.kind != "mix":
            continue
        for control in CONTROLS[setup.comp]:
            ctrl_name = _control_name(setup.block, control, setup.burst, names)
            for grid, ruler in BOOTSTRAP_VIEWS:
                exp = collected[setup.name].series.get((grid, ruler))
                ctrl = collected[ctrl_name].series.get((grid, ruler))
                result = None
                if exp is not None and ctrl is not None:
                    result = _compact(paired_bootstrap(exp, ctrl, seed=cfg.bootstrap_seed,
                                                       repeats=cfg.bootstrap_repeats, level=cfg.level))
                out.append({"experiment": setup.name, "control": ctrl_name, "grid": grid.value,
                            "ruler": ruler.value, "result": result})
    return out


def build_report(cfg: Config, log: Callable[[str], None] = lambda _: None) -> dict:
    started = time.perf_counter()
    collected = {s.name: process(s, cfg, log) for s in cfg.setups}
    t_setups = time.perf_counter() - started
    bootstrap = _bootstrap(cfg, collected)
    t_bootstrap = time.perf_counter() - started - t_setups
    log(f"бутстреп: {t_bootstrap:.1f} с")

    def ok(col: Collected) -> bool:
        inv = col.report["sorting"]["invariants"]
        return bool(inv["swaps_le_inversions_all"] is not False and inv["swaps_eq_inversions_all"] is not False
                    and inv["no_equal_swaps_without_variant"]
                    and (col.report["selection_swap_equal"] or col.report["sorting"]["sorted_share"] == 1.0))

    report = {
        "experiment": "stage5_duplicates",
        "mode": "общий прогон src/variants.py (run_seed_variant): заход 1 или до насыщения, "
                "вариант «выбора» с обменом с равными, фиксированное разрешение ничьих",
        "config": {
            "n_a": cfg.n_a, "n_b": cfg.n_b, "distinct": cfg.distinct, "bursts": list(BURSTS),
            "seeds": list(cfg.seeds), "max_attempts": cfg.max_attempts, "max_swaps": cfg.max_swaps,
            "tie_seed": cfg.tie_seed, "tie_seed_rule": "SplitMix64(tie_seed + seed)",
            "bootstrap_seed": cfg.bootstrap_seed, "bootstrap_repeats": cfg.bootstrap_repeats,
            "bootstrap_views": [[g.value, r.value] for g, r in BOOTSTRAP_VIEWS],
            "recolor_seed": cfg.recolor_seed, "recolor_repeats": cfg.recolor_repeats,
            "recolor_targets": [list(t) for t in cfg.recolor_targets],
            "strata_seed": cfg.strata_seed, "strata_repeats": cfg.strata_repeats,
            "level": cfg.level, "authors_slice": cfg.authors_slice, "min_excess": cfg.min_excess,
            "run_thresholds": list(cfg.run_thresholds), "controls": {k: list(v) for k, v in CONTROLS.items()},
            "paper": {"final": PAPER_FINAL, "max": {k: list(v) for k, v in PAPER_MAX.items()}},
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
    setups = report["setups"]
    boot = {(b["experiment"], b["control"], b["grid"]): b["result"] for b in report["bootstrap"]}
    lines: list[str] = []

    def pk(s, grid, ruler):
        return s["aggregation"]["grids"][grid][ruler]

    lines.append("(а) ПИК И ФИНИШ: сетка/линейка авторов — пик@% / ср.личный макс. / ФИНИШ; основная PAIRS — пик / финиш")
    for block in ("A", "B"):
        n = cfg["n_a"] if block == "A" else cfg["n_b"]
        lines.append(f"  Блок {block} (N = {n}, 10 значений по {n // cfg['distinct']}):")
        for burst in cfg["bursts"]:
            tag = "∞" if burst == UNLIMITED_BURST else str(burst)
            for comp in PAIR_COMPS:
                s = setups.get(f"{block}:{comp}@{burst_name(burst)}")
                if s is None:
                    continue
                a = pk(s, "authors", "authors")
                m = pk(s, "main", "pairs")
                paper = ""
                if comp in PAPER_MAX:
                    paper = f"статья: макс {PAPER_MAX[comp][0]:.2f}@{PAPER_MAX[comp][1]}"
                    if comp in PAPER_FINAL:
                        paper += f", финиш {PAPER_FINAL[comp]:.2f}"
                rc = s["recolor"]
                rtxt = ""
                if rc:
                    rp = rc["rulers"]["pairs"]
                    rtxt = f" | перекр. p пик {rp['peak']['p_value']:.3f}, финиш {rp['final']['p_value']:.3f} (ур. {rp['final']['mean']:.3f})"
                lines.append(
                    f"    @{tag:<2} {comp:<4} {a['peaks']['peak']:.3f}@{a['peaks']['peak_percent']:<3} "
                    f"{a['peaks']['mean_grid_max']:.3f} {a['final']:.3f} | {m['peaks']['peak']:.3f} {m['final']:.3f}"
                    f"{rtxt}  {paper}")
            for comp, controls in CONTROLS.items():
                name = f"{block}:{comp}@{burst_name(burst)}"
                cells = []
                for control in controls:
                    cname = f"{block}:{control}@{burst_name(burst)}"
                    r = boot.get((name, cname, "main"))
                    if r:
                        d, f = r["diff"]["peak"], r["diff_final"]
                        cells.append(f"−{control}: пик {d['estimate']:+.3f}[{d['low']:+.3f},{d['high']:+.3f}] "
                                     f"финиш {f['estimate']:+.3f}[{f['low']:+.3f},{f['high']:+.3f}]")
                lines.append(f"      бутстреп {comp}@{tag}: " + "; ".join(cells))

    lines.append("")
    lines.append("(б) РЕНТГЕН ФИНИША: совпадения внутри блоков / на границах / ожидание внутри при перемешивании;")
    lines.append("    PAIRS реал. / после перемешивания внутри блоков [95%] / доля избытка, объяснённая составом блоков")
    for block in ("A", "B"):
        for burst in cfg["bursts"]:
            tag = "∞" if burst == UNLIMITED_BURST else str(burst)
            for comp in PAIR_COMPS:
                s = setups.get(f"{block}:{comp}@{burst_name(burst)}")
                if s is None or s["finish"] is None:
                    continue
                x = s["finish"]["final"]
                sh = x["in_block_shuffle"]
                ex = "—" if sh["explained_share"] is None else f"{100 * sh['explained_share']:.0f}%"
                lines.append(
                    f"  {block}@{tag:<2} {comp:<4} внутри {x['inside_share']:.3f} граница {x['boundary_share']:.3f} "
                    f"ожид. {x['inside_expected_share']:.3f} | {x['pairs_real']:.3f} / {sh['mean']:.3f} "
                    f"[{sh['low']:.3f},{sh['high']:.3f}] / {ex}")
    lines.append("  профиль позиций внутри блока (доля первого алготипа смеси, слева направо):")
    for block in ("A", "B"):
        for burst in cfg["bursts"]:
            tag = "∞" if burst == UNLIMITED_BURST else str(burst)
            for comp in ("B+S", "B+I", "I+S"):
                s = setups.get(f"{block}:{comp}@{burst_name(burst)}")
                if s is None or s["finish"] is None:
                    continue
                prof = s["finish"]["final"]["position_profile"]["0"]
                lines.append(f"    {block}@{tag:<2} {comp:<4} {prof['algotype'][0].upper()}: "
                             + " ".join(f"{x:.2f}" for x in prof["shares"]))

    lines.append("")
    lines.append("(в) ВХОД В СВОЙ БЛОК (Блок A): первый вход %, последний вход %, выходов в среднем (макс.), не выходили")
    for burst in cfg["bursts"]:
        tag = "∞" if burst == UNLIMITED_BURST else str(burst)
        for comp in PAIR_COMPS:
            s = setups.get(f"A:{comp}@{burst_name(burst)}")
            if s is None or s["entry"] is None:
                continue
            cells = []
            for blk in s["entry"].values():
                cells.append(f"{blk['algotype'][0].upper()}: {blk['first_entry_percent']:5.1f} "
                             f"{blk['last_entry_percent']:5.1f} {blk['exits_mean']:.2f}({blk['exits_max']}) "
                             f"{blk['never_left_share']:.2f}")
            lines.append(f"  @{tag:<2} {comp:<4} " + "   ".join(cells))

    lines.append("")
    lines.append("(г) БЛОК C")
    lines.append("  C1 — «выбор» с обменом с равными (лимит обменов {}):".format(cfg["max_swaps"]))
    for burst in cfg["bursts"]:
        tag = "∞" if burst == UNLIMITED_BURST else str(burst)
        for comp in C1_COMPS:
            s = setups.get(f"C1:{comp}@{burst_name(burst)}")
            if s is None:
                continue
            so = s["sorting"]
            sp = s["special"]
            m = pk(s, "main", "pairs")
            lines.append(
                f"    @{tag:<2} {comp:<4} завершено {so['sorted_share']:.2f} {so['stop_reasons']}; "
                f"обменов {so['swaps']['mean']:.0f}, из них с равным {so['equal_swaps']['mean']:.0f}; "
                f"значения меняются до обмена {so['last_value_change']['mean']:.0f} "
                f"({sp['moment_percent']['mean']:.2f}% пути); осталось неупоряд. пар {so['unsorted_pairs_left']['mean']:.1f}, "
                f"инверсий {so['inversions_left']['mean']:.0f}; PAIRS в момент застревания {sp['pairs']:.3f}, "
                f"пик {m['peaks']['peak']:.3f}@{m['peaks']['peak_percent']}, финиш {m['final']:.3f}")
    lines.append("  C2 — фиксированное разрешение ничьих: PAIRS / AUTHORS в момент, когда выстроились значения 0..9,")
    lines.append("       и на полном финише; для сравнения — финиш Блока A (без разрешения ничьих)")
    for burst in cfg["bursts"]:
        tag = "∞" if burst == UNLIMITED_BURST else str(burst)
        for comp in PAIR_COMPS:
            s = setups.get(f"C2:{comp}@{burst_name(burst)}")
            a = setups.get(f"A:{comp}@{burst_name(burst)}")
            if s is None:
                continue
            sp = s["special"]
            m = pk(s, "main", "pairs")
            am = pk(a, "main", "pairs") if a else None
            x = s["finish"]["coarse_sorted"] if s["finish"] else None
            xtxt = ""
            if x:
                ex = x["in_block_shuffle"]["explained_share"]
                xtxt = (f"; внутри/граница {x['inside_share']:.3f}/{x['boundary_share']:.3f}, "
                        f"объясн. составом {'—' if ex is None else f'{100 * ex:.0f}%'}")
            lines.append(
                f"    @{tag:<2} {comp:<4} момент {sp['moment_percent']['mean']:.1f}% пути: {sp['pairs']:.3f} / {sp['authors']:.3f}; "
                f"финиш {m['final']:.3f}; пик {m['peaks']['peak']:.3f}@{m['peaks']['peak_percent']}"
                f" | A: финиш {am['final']:.3f}" + xtxt if am else "")
    lines.append("")
    lines.append(f"инварианты: {'в порядке' if report['invariants_ok'] else 'НАРУШЕНЫ'}; "
                 f"время: {report['timing_seconds']['total']:.1f} с")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/stage5_duplicates.json"))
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
