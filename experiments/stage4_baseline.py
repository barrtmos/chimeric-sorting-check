"""Этап 4, базовая серия: чистые правила, смеси и оба вида контроля (задание 06).

Одношаговый режим без потоков («заходов»): на каждой попытке случайная клетка делает один
ход (src/engine_fast.py). Все прогоны — без повторов значений, по возрастанию.

Блок A (N = 100, значения 0..99, состав {0: 50, 1: 50}):
    смеси B+S, B+I, I+S; контроли B|B, I|I, S|S (они же чистые правила по обменам).
Блок B (N = 99, значения 0..98, состав {0: 33, 1: 33, 2: 33}):
    смесь B+I+S; контроли B|B|B, I|I|I, S|S|S.
Обозначения: B — пузырёк (bubble), I — вставка (insertion), S — выбор (selection);
«X+Y» — метки с разными правилами, «X|X» — одно правило под разными метками.

Что считается (разделы JSON):
    sorting      — доля завершённых, инварианты обменов, обмены и попытки;
    aggregation  — кривые и пики по трём линейкам на обеих сетках, срез первых прогонов;
    bootstrap    — Контроль № 1: парный бутстреп смеси против её контролей;
    recolor      — Контроль № 2: перекрашивание готовых записей;
    runs         — однородные серии на старте, в точке пика и на финише;
    neighbours   — продолжительность соседства: свои, чужие и по парам меток.

Составы считаются по одному: записи прогонов (кадры) занимают много памяти, поэтому от
них сохраняются только кривые и сводки. Вся случайность — SplitMix64 с явными seed,
которые пишутся в JSON вместе с версиями Python, NumPy и Numba.

Запуск полного опыта (только по команде пользователя):
    .venv/bin/python -m experiments.stage4_baseline --out results/stage4_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from pathlib import Path

import numba
import numpy as np

from src.aggregation import (
    RULERS,
    Grid,
    Ruler,
    Trajectory,
    grid_frames,
    label_pair,
    neighbour_episodes,
    profile,
    random_level,
    run_stats,
    summarize_neighbours,
    trajectory,
)
from src.cells import Rule
from src.engine import DEFAULT_MAX_ATTEMPTS, Stop
from src.engine_fast import run_seed_fast
from src.metrics import inversions
from src.stats import mean_curve, paired_bootstrap, peaks, recolor_series, series

RULE_CODES = {Rule.BUBBLE: "B", Rule.INSERTION: "I", Rule.SELECTION: "S"}
RUN_THRESHOLDS = (2, 3, 5, 10)
POINTS = ("start", "peak", "final")


# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Composition:
    """Один состав: значения, сколько клеток с каждой меткой и правило каждой метки."""

    name: str
    block: str
    kind: str  # "mix" или "control"
    values: tuple[int, ...]
    counts: dict[int, int]
    rules: dict[int, Rule]


@dataclass(frozen=True)
class Config:
    compositions: tuple[Composition, ...]
    seeds: tuple[int, ...]
    max_attempts: int
    bootstrap_seed: int
    bootstrap_repeats: int
    recolor_seed: int
    recolor_repeats: int
    level: float
    comparisons: tuple[tuple[str, str], ...]  # (смесь, контроль)
    recolor_targets: tuple[str, ...]
    authors_slice: int  # сколько первых прогонов брать для сверки с кодом авторов
    run_thresholds: tuple[int, ...] = RUN_THRESHOLDS


def _compositions(n_pair: int, n_triple: int) -> tuple[Composition, ...]:
    b, i, s = Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION
    pair_values = tuple(range(n_pair))
    pair_counts = {0: n_pair // 2, 1: n_pair - n_pair // 2}
    third = n_triple // 3
    triple_values = tuple(range(n_triple))
    triple_counts = {0: third, 1: third, 2: n_triple - 2 * third}
    pairs = [
        ("B+S", "mix", (b, s)), ("B+I", "mix", (b, i)), ("I+S", "mix", (i, s)),
        ("B|B", "control", (b, b)), ("I|I", "control", (i, i)), ("S|S", "control", (s, s)),
    ]
    triples = [
        ("B+I+S", "mix", (b, i, s)), ("B|B|B", "control", (b, b, b)),
        ("I|I|I", "control", (i, i, i)), ("S|S|S", "control", (s, s, s)),
    ]
    out = [
        Composition(name, "A", kind, pair_values, dict(pair_counts), dict(enumerate(rules)))
        for name, kind, rules in pairs
    ]
    out += [
        Composition(name, "B", kind, triple_values, dict(triple_counts), dict(enumerate(rules)))
        for name, kind, rules in triples
    ]
    return tuple(out)


COMPARISONS = (
    ("B+S", "B|B"), ("B+S", "S|S"),
    ("B+I", "B|B"), ("B+I", "I|I"),
    ("I+S", "I|I"), ("I+S", "S|S"), ("I+S", "B|B"),  # I+S против B|B — как на графике авторов
    ("B+I+S", "B|B|B"), ("B+I+S", "I|I|I"), ("B+I+S", "S|S|S"),
)
RECOLOR_TARGETS = ("B+S", "B+I", "I+S", "B+I+S", "B|B", "I|I", "S|S", "B|B|B")


def default_config() -> Config:
    """Условия задания 06."""
    return Config(
        compositions=_compositions(100, 99),
        seeds=tuple(range(100)),
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        bootstrap_seed=20240105,
        bootstrap_repeats=10_000,
        recolor_seed=1,
        recolor_repeats=1_000,
        level=0.95,
        comparisons=COMPARISONS,
        recolor_targets=RECOLOR_TARGETS,
        authors_slice=20,
    )


def smoke_config() -> Config:
    """Малая конфигурация для дымовых тестов: N = 8 и 9, 4 seed, мало повторов."""
    return Config(
        compositions=_compositions(8, 9),
        seeds=tuple(range(4)),
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        bootstrap_seed=20240105,
        bootstrap_repeats=50,
        recolor_seed=1,
        recolor_repeats=6,
        level=0.95,
        comparisons=COMPARISONS,
        recolor_targets=RECOLOR_TARGETS,
        authors_slice=2,
    )


# ---------------------------------------------------------------------------
# Перевод в JSON
# ---------------------------------------------------------------------------


def to_json(x: object) -> object:
    """Перевод итогов в JSON: NaN и бесконечности -> null, ключи -> строки."""
    if is_dataclass(x) and not isinstance(x, type):
        return {f.name: to_json(getattr(x, f.name)) for f in fields(x)}
    if isinstance(x, Enum):
        return x.value
    if isinstance(x, dict):
        return {_key(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return [to_json(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        value = float(x)
        return value if math.isfinite(value) else None
    if x is None or isinstance(x, str):
        return x
    raise TypeError(f"не умею перевести в JSON: {type(x)!r}")


def _key(k: object) -> str:
    if isinstance(k, Enum):
        return str(k.value)
    if isinstance(k, tuple):
        return "-".join(_key(v) for v in k)
    return str(k)


# ---------------------------------------------------------------------------
# Сводки
# ---------------------------------------------------------------------------


def describe(values: Sequence[float]) -> dict[str, float]:
    """Среднее, std (выборочное, ddof = 1), медиана, минимум, максимум."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def nan_mean(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    ok = arr[~np.isnan(arr)]
    return float(ok.mean()) if ok.size else float("nan")


def _algotypes(comp: Composition) -> dict[str, str]:
    return {str(label): rule.value for label, rule in comp.rules.items()}


@dataclass
class Collected:
    """Что остаётся от состава после того, как записи прогонов выброшены."""

    report: dict
    series: dict[tuple[Grid, Ruler], object] = field(default_factory=dict)


def _sorting(comp: Composition, runs: list[dict]) -> dict:
    adjacent_only = all(rule in (Rule.BUBBLE, Rule.INSERTION) for rule in comp.rules.values())
    swaps = [r["swaps"] for r in runs]
    attempts = [r["attempts"] for r in runs]
    sorted_runs = [r for r in runs if r["stop"] == Stop.SORTED.value]
    return {
        "runs": len(runs),
        "sorted_share": len(sorted_runs) / len(runs),
        "invariants": {
            "swaps_le_inversions_all": all(r["swaps"] <= r["inversions"] for r in runs),
            # Пузырёк и вставка меняют только соседей: каждый обмен снимает ровно одну
            # инверсию, поэтому у завершённого прогона обменов ровно столько, сколько инверсий.
            "adjacent_swaps_only": adjacent_only,
            "swaps_eq_inversions_all": (
                all(r["swaps"] == r["inversions"] for r in sorted_runs) if adjacent_only else None
            ),
        },
        "swaps": describe(swaps),
        "attempts": describe(attempts),
        "inversions": describe([r["inversions"] for r in runs]),
    }


def _peaks_block(s) -> dict:
    return {"peaks": peaks(s), "mean_curve": mean_curve(s)}


def _point_stats(labels_list: list[tuple], comp: Composition, thresholds: tuple[int, ...]) -> dict:
    """Средние по прогонам характеристики однородных серий в одной точке."""
    n = len(comp.values)
    stats = [run_stats(labels) for labels in labels_list]
    dist = np.array([st.distribution for st in stats], dtype=np.float64)
    lengths = np.arange(1, n + 1)
    shares = {
        f"share_in_runs_ge_{k}": float(np.mean((dist[:, k - 1 :] * lengths[k - 1 :]).sum(axis=1) / n))
        for k in thresholds
    }
    by_label = {}
    for label in comp.rules:
        d = np.array([st.by_label.get(label, (0,) * n) for st in stats], dtype=np.float64)
        by_label[str(label)] = {
            "algotype": comp.rules[label].value,
            "mean_runs": float(d.sum(axis=1).mean()),
            "mean_max_length": float(
                np.mean([max((L for L, c in zip(lengths, row) if c), default=0) for row in d])
            ),
            "mean_singletons": float(d[:, 0].mean()),
            "mean_distribution": d.mean(axis=0),
        }
    return {
        "mean_runs": float(np.mean([st.runs for st in stats])),
        "mean_max_length": float(np.mean([st.max_length for st in stats])),
        "mean_singleton_share": float(np.mean([st.singleton_share for st in stats])),
        **shares,
        "mean_distribution": dist.mean(axis=0),
        "by_label": by_label,
    }


def _group_fields(groups) -> dict:
    """Средние по прогонам поля сводки соседства одной группы (NaN-прогоны пропускаются)."""
    def share(g):
        return g.to_finish / g.episodes if g.episodes else float("nan")

    return {
        "runs_with_episodes": sum(1 for g in groups if g.episodes),
        "episodes": nan_mean([g.episodes for g in groups]),
        "mean_frames": nan_mean([g.mean_frames for g in groups]),
        "mean_share": nan_mean([g.mean_share for g in groups]),
        "from_start": nan_mean([g.from_start for g in groups]),
        "to_finish": nan_mean([g.to_finish for g in groups]),
        "to_finish_share": nan_mean([share(g) for g in groups]),
        "inner": nan_mean([g.inner for g in groups]),
        "inner_mean_frames": nan_mean([g.inner_mean_frames for g in groups]),
    }


def _neighbours(comp: Composition, summaries: list) -> dict:
    labels = sorted(comp.rules)
    pair_keys = [label_pair(a, b) for k, a in enumerate(labels) for b in labels[k:]]
    by_pair = {}
    for a, b in pair_keys:
        groups = [s.by_label_pair[(a, b)] for s in summaries if (a, b) in s.by_label_pair]
        by_pair[f"{a}-{b}"] = {
            "algotypes": f"{RULE_CODES[comp.rules[a]]}-{RULE_CODES[comp.rules[b]]}",
            "runs_present": len(groups),
            **_group_fields(groups),
        }
    return {
        "same": _group_fields([s.same for s in summaries]),
        "other": _group_fields([s.other for s in summaries]),
        "by_label_pair": by_pair,
    }


def process(comp: Composition, cfg: Config, log: Callable[[str], None]) -> Collected:
    """Все прогоны одного состава и всё, что по ним считается без других составов."""
    started = time.perf_counter()
    trajs: list[Trajectory] = []
    runs: list[dict] = []
    for seed in cfg.seeds:
        result = run_seed_fast(seed, comp.values, comp.counts, comp.rules, max_attempts=cfg.max_attempts)
        inv = inversions([c.value for c in result.start])
        runs.append({
            "seed": seed, "swaps": result.swaps, "attempts": result.attempts,
            "inversions": inv, "stop": result.stop.value,
        })
        trajs.append(trajectory(result))
        del result
    t_runs = time.perf_counter() - started

    profiles = {grid: [] for grid in Grid}
    for t in trajs:
        profiles[Grid.MAIN].append(profile(t, Grid.MAIN))
        if t.swaps > 0:
            profiles[Grid.AUTHORS].append(profile(t, Grid.AUTHORS))
    collected = Collected(report={})
    aggregation: dict = {"random_level": {}, "grids": {}}
    for ruler in RULERS:
        level = random_level(comp.counts, ruler)
        aggregation["random_level"][ruler.value] = {"value": float(level), "fraction": str(level)}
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

    # Однородные серии: старт, точка пика средней кривой (главная линейка, основная сетка), финиш.
    peak_percent = peaks(collected.series[(Grid.MAIN, Ruler.PAIRS)]).peak_percent
    frames = {
        "start": [0] * len(trajs),
        "peak": [grid_frames(t.swaps, Grid.MAIN)[peak_percent] for t in trajs],
        "final": [t.swaps for t in trajs],
    }
    run_section = {"peak_percent": peak_percent}
    for point in POINTS:
        labels_list = [t.frame_labels(f) for t, f in zip(trajs, frames[point])]
        run_section[point] = _point_stats(labels_list, comp, cfg.run_thresholds)

    episodes = [neighbour_episodes(t) for t in trajs]
    summaries = [summarize_neighbours(t, e) for t, e in zip(trajs, episodes)]
    t_measure = time.perf_counter() - started - t_runs

    recolor = None
    if comp.name in cfg.recolor_targets:
        summary = recolor_series(
            trajs, seed=cfg.recolor_seed, repeats=cfg.recolor_repeats, grid=Grid.MAIN,
            level=cfg.level, episodes=episodes,
        )
        recolor = {
            "rulers": {
                r.value: {
                    "real": s.real,
                    "indicators": s.indicators,
                    "real_curve": s.real_curve,
                    "curve": s.curve,
                    "recolored_peak": [p.peak for p in s.recolored],
                }
                for r, s in summary.rulers.items()
            },
            "real_neighbours": summary.real_neighbours,
            "neighbours": summary.neighbours,
        }
    t_recolor = time.perf_counter() - started - t_runs - t_measure

    collected.report = {
        "block": comp.block,
        "kind": comp.kind,
        "n": len(comp.values),
        "counts": comp.counts,
        "algotypes": _algotypes(comp),
        "per_run": runs,
        "sorting": _sorting(comp, runs),
        "aggregation": aggregation,
        "runs": run_section,
        "neighbours": _neighbours(comp, summaries),
        "recolor": recolor,
        "seconds": {"runs": t_runs, "measures": t_measure, "recolor": t_recolor},
    }
    log(f"{comp.name}: {time.perf_counter() - started:.1f} с")
    return collected


def _bootstrap(cfg: Config, collected: dict[str, Collected]) -> list[dict]:
    out = []
    for mix, control in cfg.comparisons:
        for grid in Grid:
            for ruler in RULERS:
                exp = collected[mix].series.get((grid, ruler))
                ctrl = collected[control].series.get((grid, ruler))
                entry = {"experiment": mix, "control": control, "grid": grid.value, "ruler": ruler.value}
                if exp is None or ctrl is None:
                    entry["result"] = None  # сетка авторов не определена (прогон без обменов)
                else:
                    entry["result"] = paired_bootstrap(
                        exp, ctrl, seed=cfg.bootstrap_seed, repeats=cfg.bootstrap_repeats,
                        level=cfg.level,
                    )
                out.append(entry)
    return out


def _environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": numba.__version__,
        "platform": platform.platform(),
    }


def build_report(cfg: Config, log: Callable[[str], None] = lambda _: None) -> dict:
    """Весь опыт по конфигурации; возвращает словарь, готовый к записи в JSON."""
    names = [c.name for c in cfg.compositions]
    if len(set(names)) != len(names):
        raise ValueError("имена составов повторяются")
    for mix, control in cfg.comparisons:
        if mix not in names or control not in names:
            raise ValueError(f"сравнение {mix} против {control}: такого состава нет")
    for name in cfg.recolor_targets:
        if name not in names:
            raise ValueError(f"перекрашивание: состава {name} нет")

    started = time.perf_counter()
    collected = {comp.name: process(comp, cfg, log) for comp in cfg.compositions}
    t_compositions = time.perf_counter() - started
    bootstrap = _bootstrap(cfg, collected)
    t_bootstrap = time.perf_counter() - started - t_compositions
    log(f"бутстреп: {t_bootstrap:.1f} с")

    report = {
        "experiment": "stage4_baseline",
        "mode": "одношаговый режим без потоков («заходов»): случайная клетка делает одну попытку",
        "config": {
            "seeds": list(cfg.seeds),
            "max_attempts": cfg.max_attempts,
            "bootstrap_seed": cfg.bootstrap_seed,
            "bootstrap_repeats": cfg.bootstrap_repeats,
            "recolor_seed": cfg.recolor_seed,
            "recolor_repeats": cfg.recolor_repeats,
            "level": cfg.level,
            "comparisons": [list(c) for c in cfg.comparisons],
            "recolor_targets": list(cfg.recolor_targets),
            "authors_slice": cfg.authors_slice,
            "run_thresholds": list(cfg.run_thresholds),
            "compositions": {
                c.name: {"block": c.block, "kind": c.kind, "n": len(c.values),
                         "counts": c.counts, "algotypes": _algotypes(c)}
                for c in cfg.compositions
            },
        },
        "environment": _environment(),
        "compositions": {name: col.report for name, col in collected.items()},
        "bootstrap": bootstrap,
        "invariants_ok": all(
            col.report["sorting"]["invariants"]["swaps_le_inversions_all"]
            and col.report["sorting"]["invariants"]["swaps_eq_inversions_all"] is not False
            for col in collected.values()
        ),
        "timing_seconds": {
            "compositions": t_compositions,
            "bootstrap": t_bootstrap,
            "total": time.perf_counter() - started,
        },
    }
    return to_json(report)  # type: ignore[return-value]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/stage4_baseline.json"))
    args = parser.parse_args(argv)

    report = build_report(default_config(), log=lambda msg: print(msg, file=sys.stderr, flush=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"записано: {args.out}; инварианты: {'в порядке' if report['invariants_ok'] else 'НАРУШЕНЫ'}; "
          f"время: {report['timing_seconds']['total']:.1f} с", file=sys.stderr)
    return 0 if report["invariants_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
