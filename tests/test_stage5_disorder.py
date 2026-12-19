"""Опыт со встречными целями (experiments/stage5_disorder.py): дымовой прогон."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from experiments import stage5_disorder as sd
from src.cells import Rule
from src.variants import UNLIMITED_BURST, monotonicity, run_seed_directional


@pytest.fixture(scope="module")
def smoke() -> dict:
    return sd.build_report(sd.smoke_config())


def strip_timing(report: dict) -> dict:
    out = copy.deepcopy(report)
    out.pop("timing_seconds")
    for s in out["setups"].values():
        s.pop("seconds")
    return out


def test_default_config_matches_task() -> None:
    cfg = sd.default_config()
    assert cfg.n == 100 and cfg.seeds == tuple(range(100)) and cfg.max_attempts == 10**7
    assert (cfg.swaps_a, cfg.swaps_b) == (15_000, 50_000)
    assert cfg.recolor_repeats == 1_000 and set(cfg.recolor_blocks) == {"A", "C"}
    setups = {s.name: s for s in cfg.setups}
    expected = ({f"A:{c}@{b}" for c in sd.BY_TYPE for b in ("1", "inf")}
                | {f"B:{c}@{b}" for c in sd.BY_TYPE_MIXES for b in ("1", "inf")}
                | {f"C:{c}@{b}" for c in sd.RANDOM for b in ("1", "inf")})
    assert set(setups) == expected
    a = setups["A:S↑+B↓@1"]
    assert a.rules == {0: Rule.SELECTION, 1: Rule.BUBBLE} and a.reverse == {0: False, 1: True}
    assert a.values == tuple(range(100)) and a.counts == {0: 50, 1: 50} and a.max_swaps == 15_000
    assert setups["A:I↑+S↓@inf"].rules == {0: Rule.INSERTION, 1: Rule.SELECTION}
    assert setups["A:I↑+S↓@inf"].burst == UNLIMITED_BURST
    assert setups["A:B↑+B↓@1"].kind == "control" and setups["A:B↑+I↓@1"].kind == "mix"
    assert setups["B:B↑+I↓@1"].max_swaps == 50_000
    c = setups["C:I+S@1"]
    assert c.random_dir and c.reverse is None and c.rules == {0: Rule.INSERTION, 1: Rule.SELECTION}


def test_smoke_report_is_valid_json_and_deterministic(smoke: dict) -> None:
    text = json.dumps(smoke, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == smoke
    assert strip_timing(sd.build_report(sd.smoke_config())) == strip_timing(smoke)
    assert smoke["invariants_ok"] is True


def test_smoke_structure_is_complete(smoke: dict) -> None:
    cfg = sd.smoke_config()
    assert list(smoke["setups"]) == [s.name for s in cfg.setups]
    for name, s in smoke["setups"].items():
        st = s["stop"]
        assert sum(st["shares"].values()) == pytest.approx(1.0)
        assert st["frozen_have_no_moving"] and st["limits_respected"]
        assert set(st["selection"]) == {f"{d}_{f}" for d in ("up", "down")
                                        for f in ("swaps", "reverse_side_swaps", "pointer_moves")}
        no_swaps = any(r["swaps"] == 0 for r in s["per_run"])  # у авторов такой прогон без снимков
        for grid in ("main",) if no_swaps else ("main", "authors"):
            for ruler in ("pairs", "authors", "all_same"):
                block = s["aggregation"]["grids"][grid][ruler]
                assert block["final"] == pytest.approx(block["mean_curve"][100])
        order = s["order"]
        assert len(order["curves"]["monotonicity"]) == 101 and len(order["curves"]["kendall_tau"]) == 101
        assert order["curves"]["monotonicity"][100] == pytest.approx(order["final"]["monotonicity"]["mean"])
        assert order["curves"]["kendall_tau"][100] == pytest.approx(order["final"]["kendall_tau"]["mean"])
        assert (s["factor"] is None) == no_swaps
        if s["factor"]:
            assert set(s["factor"]) >= {"1.0", "1.25", "max_abs_difference"}
            assert s["factor"]["1.25"]["points_at_final_frame"] >= 21
        assert len(s["zones"]["label0_share"]) == 10 and len(s["zones"]["mean_value"]) == 10
        assert (s["recolor"] is not None) == (s["block"] in cfg.recolor_blocks)
        if s["recolor"]:
            assert set(s["recolor"]["rulers"]["pairs"]) == {"peak", "mean_grid_max", "mean_frame_max", "final"}
        for run in s["per_run"]:
            assert run["stop"] in ("frozen", "swap_limit", "attempt_limit")
            assert -1 <= run["kendall_tau"] <= 1 and 0 <= run["monotonicity"] <= cfg.n - 1
    assert set(smoke["ceiling_check"]) == {f"B:{c}@{b}" for c in sd.BY_TYPE_MIXES for b in ("1", "inf")}
    assert all(c["prefix_matches_block_A"] for c in smoke["ceiling_check"].values())
    text = sd.summary_text(smoke)
    for part in ("(а)", "(б)", "(в)", "(г)", "(д)"):
        assert part in text


def test_runs_follow_the_engine(smoke: dict) -> None:
    cfg = sd.smoke_config()
    setups = {s.name: s for s in cfg.setups}
    for name, s in smoke["setups"].items():
        setup = setups[name]
        for run, seed in zip(s["per_run"], cfg.seeds):
            ref = run_seed_directional(seed, setup.values, setup.counts, setup.rules, reverse=setup.reverse,
                                       direction_seed=cfg.dir_seed + seed if setup.random_dir else None,
                                       burst_limit=setup.burst, max_swaps=setup.max_swaps, fast=False)
            assert (run["swaps"], run["attempts"], run["stop"]) == (ref.result.swaps, ref.result.attempts,
                                                                     ref.stop_reason)
            assert run["monotonicity"] == monotonicity([c.value for c in ref.result.final])
            if setup.random_dir:
                assert sum(ref.directions_start) == cfg.n // 2


def test_fingerprint_is_a_prefix_check() -> None:
    a = np.array([[0, 1], [2, 3], [1, 2]])
    assert sd.fingerprint(a, 2) == sd.fingerprint(a[:2]) != sd.fingerprint(a)
