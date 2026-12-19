"""Дымовые тесты конвейера этапа 4 (experiments/stage4_baseline.py).

Полный опыт здесь не запускается: конвейер целиком проходит на малых очередях
(N = 8 и 9, 4 seed, мало повторов). Проверяются инварианты, детерминированность и
полнота структуры JSON.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.stage4_baseline import (
    COMPARISONS,
    POINTS,
    RECOLOR_TARGETS,
    default_config,
    build_report,
    smoke_config,
    to_json,
)
from src.aggregation import (
    Ruler,
    neighbour_episodes,
    profile,
    run_stats,
    summarize_neighbours,
    trajectory,
)
from src.cells import Rule
from src.engine import run_seed
from src.engine_fast import run_seed_fast
from src.stats import NEIGHBOUR_INDICATORS, peaks, series

RULES = (Rule.BUBBLE, Rule.INSERTION, Rule.SELECTION)


@pytest.fixture(scope="module")
def smoke() -> dict:
    return build_report(smoke_config())


def strip_timing(x: object) -> object:
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if k not in ("seconds", "timing_seconds")}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


# ---------------------------------------------------------------------------
# X|X против чистого X
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(("n", "counts"), [(9, {0: 4, 1: 5}), (100, {0: 50, 1: 50}),
                                           (99, {0: 33, 1: 33, 2: 33})])
def test_control_has_exactly_the_moves_of_the_pure_rule(rule, n, counts) -> None:
    seeds = range(4) if n < 50 else range(1)
    for seed in seeds:
        control = run_seed_fast(seed, list(range(n)), counts, {label: rule for label in counts})
        pure = run_seed_fast(seed, list(range(n)), {0: n}, {0: rule})
        assert (control.swaps, control.attempts) == (pure.swaps, pure.attempts)
        assert control.snapshots == pure.snapshots and control.rng_final == pure.rng_final
        assert [c.value for c in control.final] == [c.value for c in pure.final]


# ---------------------------------------------------------------------------
# Конфигурация полного опыта (без запуска)
# ---------------------------------------------------------------------------


def test_default_config_matches_the_task() -> None:
    cfg = default_config()
    assert cfg.seeds == tuple(range(100))
    assert cfg.max_attempts == 10_000_000
    assert (cfg.bootstrap_seed, cfg.bootstrap_repeats) == (20240105, 10_000)
    assert (cfg.recolor_seed, cfg.recolor_repeats, cfg.level) == (1, 1_000, 0.95)
    assert cfg.authors_slice == 20
    by_name = {c.name: c for c in cfg.compositions}
    assert list(by_name) == ["B+S", "B+I", "I+S", "B|B", "I|I", "S|S",
                             "B+I+S", "B|B|B", "I|I|I", "S|S|S"]
    for name, c in by_name.items():
        if c.block == "A":
            assert c.values == tuple(range(100)) and c.counts == {0: 50, 1: 50}
        else:
            assert c.values == tuple(range(99)) and c.counts == {0: 33, 1: 33, 2: 33}
        codes = {Rule.BUBBLE: "B", Rule.INSERTION: "I", Rule.SELECTION: "S"}
        sep = "|" if c.kind == "control" else "+"
        assert sep.join(codes[c.rules[label]] for label in sorted(c.rules)) == name
    assert cfg.comparisons == COMPARISONS and len(COMPARISONS) == 10
    assert ("I+S", "B|B") in COMPARISONS
    assert cfg.recolor_targets == RECOLOR_TARGETS


# ---------------------------------------------------------------------------
# Дымовой прогон конвейера
# ---------------------------------------------------------------------------


def test_smoke_report_is_valid_json(smoke) -> None:
    text = json.dumps(smoke, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == smoke


def test_smoke_report_is_deterministic(smoke) -> None:
    again = build_report(smoke_config())
    assert strip_timing(again) == strip_timing(smoke)


def test_smoke_invariants(smoke) -> None:
    assert smoke["invariants_ok"] is True
    for name, comp in smoke["compositions"].items():
        inv = comp["sorting"]["invariants"]
        assert inv["swaps_le_inversions_all"] is True
        for run in comp["per_run"]:
            assert run["swaps"] <= run["inversions"]
        rules = set(comp["algotypes"].values())
        if rules <= {"bubble", "insertion"}:
            assert inv["adjacent_swaps_only"] is True and inv["swaps_eq_inversions_all"] is True
            for run in comp["per_run"]:
                if run["stop"] == "sorted":
                    assert run["swaps"] == run["inversions"]
        else:
            assert inv["swaps_eq_inversions_all"] is None
        assert comp["sorting"]["sorted_share"] == 1.0


def test_smoke_controls_match_pure_rules_in_the_report(smoke) -> None:
    comps = smoke["compositions"]
    for a, b in [("B|B", "B|B|B"), ("I|I", "I|I|I"), ("S|S", "S|S|S")]:
        # Одно правило под разными метками: обмены и попытки — как у чистого правила.
        for name in (a, b):
            n = comps[name]["n"]
            rule = Rule(comps[name]["algotypes"]["0"])
            for run in comps[name]["per_run"]:
                pure = run_seed_fast(run["seed"], list(range(n)), {0: n}, {0: rule})
                assert (run["swaps"], run["attempts"]) == (pure.swaps, pure.attempts)


def test_smoke_report_structure_is_complete(smoke) -> None:
    cfg = smoke_config()
    assert set(smoke) >= {"experiment", "mode", "config", "environment", "compositions",
                          "bootstrap", "invariants_ok", "timing_seconds"}
    assert set(smoke["environment"]) >= {"python", "numpy", "numba"}
    conf = smoke["config"]
    assert conf["seeds"] == list(cfg.seeds)
    assert (conf["bootstrap_seed"], conf["recolor_seed"]) == (cfg.bootstrap_seed, cfg.recolor_seed)
    assert list(smoke["compositions"]) == [c.name for c in cfg.compositions]

    for name, comp in smoke["compositions"].items():
        assert len(comp["per_run"]) == len(cfg.seeds)
        for key in ("swaps", "attempts"):
            assert set(comp["sorting"][key]) == {"mean", "std", "median", "min", "max"}
        agg = comp["aggregation"]
        assert set(agg["random_level"]) == {"pairs", "authors", "all_same"}
        for grid in ("main", "authors"):
            block = agg["grids"][grid]
            assert block["runs_used"] == len(cfg.seeds)
            for ruler in ("pairs", "authors", "all_same"):
                p = block[ruler]["peaks"]
                assert set(p) == {"peak", "peak_percent", "mean_grid_max", "mean_frame_max"}
                assert p["peak"] <= p["mean_grid_max"] + 1e-12 <= p["mean_frame_max"] + 2e-12
                assert len(block[ruler]["mean_curve"]) == 101
        first = agg["authors_first_runs"]
        assert (first["runs"], first["grid"], first["ruler"]) == (cfg.authors_slice, "authors", "authors")

        runs = comp["runs"]
        assert 0 <= runs["peak_percent"] <= 100
        labels = set(comp["algotypes"])
        for point in POINTS:
            st = runs[point]
            for key in ("mean_runs", "mean_max_length", "mean_singleton_share",
                        "share_in_runs_ge_2", "share_in_runs_ge_3", "share_in_runs_ge_5",
                        "share_in_runs_ge_10", "mean_distribution", "by_label"):
                assert key in st, (name, point, key)
            assert len(st["mean_distribution"]) == comp["n"]
            # Средние распределения сходятся с числом клеток: Σ L · count(L) = N, и по меткам.
            total = sum((i + 1) * c for i, c in enumerate(st["mean_distribution"]))
            assert total == pytest.approx(comp["n"])
            assert set(st["by_label"]) == labels
            for label, lab in st["by_label"].items():
                cells = sum((i + 1) * c for i, c in enumerate(lab["mean_distribution"]))
                assert cells == pytest.approx(comp["counts"][label])
                assert lab["algotype"] == comp["algotypes"][label]
            assert st["share_in_runs_ge_2"] == pytest.approx(1 - st["mean_singleton_share"])

        nb = comp["neighbours"]
        k = len(labels)
        assert len(nb["by_label_pair"]) == k * (k + 1) // 2
        for key, pair in nb["by_label_pair"].items():
            assert set(pair) >= {"algotypes", "episodes", "mean_frames", "mean_share", "inner",
                                 "inner_mean_frames", "to_finish_share"}
        assert set(nb) == {"same", "other", "by_label_pair"}

        if name in cfg.recolor_targets:
            rec = comp["recolor"]
            assert set(rec["rulers"]) == {"pairs", "authors", "all_same"}
            for ruler in rec["rulers"].values():
                assert len(ruler["recolored_peak"]) == cfg.recolor_repeats
                for c in ruler["indicators"].values():
                    assert set(c) == {"real", "mean", "low", "high", "share_not_below",
                                      "p_value", "valid"}
            assert set(rec["neighbours"]) == set(NEIGHBOUR_INDICATORS)
        else:
            assert comp["recolor"] is None

    boot = smoke["bootstrap"]
    assert len(boot) == len(cfg.comparisons) * 2 * 3
    seen = {(b["experiment"], b["control"], b["grid"], b["ruler"]) for b in boot}
    assert len(seen) == len(boot)
    for b in boot:
        r = b["result"]
        assert r is not None and r["repeats"] == cfg.bootstrap_repeats
        assert r["seed"] == cfg.bootstrap_seed
        for part in ("curve", "control_curve", "diff_curve"):
            assert len(r[part]["low"]) == 101
        for part in ("peaks", "control_peaks", "diff"):
            assert set(r[part]) == {"peak", "peak_percent", "mean_grid_max", "mean_frame_max"}


@pytest.mark.parametrize("name", ["B+S", "B+I+S"])
def test_smoke_sections_match_an_independent_recount(smoke, name) -> None:
    cfg = smoke_config()
    comp = next(c for c in cfg.compositions if c.name == name)
    trajs = [trajectory(run_seed(seed, comp.values, comp.counts, comp.rules)) for seed in cfg.seeds]
    report = smoke["compositions"][name]
    # Пик средней кривой главной линейки на основной сетке и точка пика.
    s = series([profile(t) for t in trajs], Ruler.PAIRS)
    assert report["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"] == pytest.approx(peaks(s).peak)
    i = peaks(s).peak_percent
    assert report["runs"]["peak_percent"] == i
    # Серии в точке пика: кадр ⌊S·i/100⌋ каждого прогона.
    at_peak = [run_stats(t.frame_labels(t.swaps * i // 100)) for t in trajs]
    assert report["runs"]["peak"]["mean_runs"] == pytest.approx(np.mean([st.runs for st in at_peak]))
    assert report["runs"]["peak"]["mean_max_length"] == pytest.approx(
        np.mean([st.max_length for st in at_peak])
    )
    at_final = [run_stats(t.frame_labels(t.swaps)) for t in trajs]
    assert report["runs"]["final"]["mean_runs"] == pytest.approx(np.mean([st.runs for st in at_final]))
    # Соседство: свои и пара меток 0–1.
    summaries = [summarize_neighbours(t, neighbour_episodes(t)) for t in trajs]
    nb = report["neighbours"]
    assert nb["same"]["episodes"] == pytest.approx(np.mean([x.same.episodes for x in summaries]))
    assert nb["other"]["mean_frames"] == pytest.approx(np.mean([x.other.mean_frames for x in summaries]))
    pair = nb["by_label_pair"]["0-1"]
    assert pair["algotypes"] == {"B+S": "B-S", "B+I+S": "B-I"}[name]
    assert pair["episodes"] == pytest.approx(np.mean([x.by_label_pair[(0, 1)].episodes for x in summaries]))
    # Кадров соседства всего (N − 1)(S + 1) в каждом прогоне.
    for x, t in zip(summaries, trajs):
        assert x.same.total_frames + x.other.total_frames == (t.n - 1) * (t.swaps + 1)


def test_to_json_turns_nan_into_null() -> None:
    assert to_json({"a": float("nan"), (0, 1): [1.5, float("inf")]}) == {"a": None, "0-1": [1.5, None]}
    with pytest.raises(TypeError):
        to_json(object())
