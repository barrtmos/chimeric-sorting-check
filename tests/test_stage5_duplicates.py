"""Опыт с повторами и правилом равенства (experiments/stage5_duplicates.py): дымовой прогон."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from experiments import stage5_duplicates as sd
from src.engine_fast import run_seed_fast
from src.variants import UNLIMITED_BURST, run_seed_bursts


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
    assert cfg.seeds == tuple(range(100)) and cfg.max_attempts == 10**7 and cfg.max_swaps == 200_000
    assert cfg.bootstrap_repeats == 10_000 and cfg.recolor_repeats == 1_000 and cfg.strata_repeats == 200
    setups = {s.name: s for s in cfg.setups}
    a = setups["A:B+S@1"]
    assert sorted(a.values) == [v for v in range(10) for _ in range(10)] and a.counts == {0: 50, 1: 50}
    b = setups["B:I+S@inf"]
    assert sorted(b.values) == [v for v in range(10) for _ in range(20)] and b.counts == {0: 100, 1: 100}
    assert b.burst == UNLIMITED_BURST and a.copies == 10 and b.copies == 20
    for block in ("A", "B", "C2"):
        for comp in ("B+S", "B+I", "I+S", "B|B", "I|I", "S|S"):
            for burst in ("1", "inf"):
                assert f"{block}:{comp}@{burst}" in setups
    assert {n for n in setups if n.startswith("C1:")} == {
        f"C1:{c}@{b}" for c in ("B+S", "I+S", "S|S") for b in ("1", "inf")}
    assert all(s.swap_equal for n, s in setups.items() if n.startswith("C1:"))
    assert all(s.tie_break for n, s in setups.items() if n.startswith("C2:"))
    assert set(cfg.recolor_targets) == {("A", c) for c in ("B+S", "B+I", "I+S", "B|B", "S|S")} | {
        ("B", c) for c in ("B+S", "B+I", "I+S")}


def test_smoke_report_is_valid_json_and_deterministic(smoke: dict) -> None:
    text = json.dumps(smoke, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == smoke
    assert strip_timing(sd.build_report(sd.smoke_config())) == strip_timing(smoke)
    assert smoke["invariants_ok"] is True


def test_smoke_structure_is_complete(smoke: dict) -> None:
    cfg = sd.smoke_config()
    assert list(smoke["setups"]) == [s.name for s in cfg.setups]
    for name, s in smoke["setups"].items():
        for grid in ("main", "authors"):
            for ruler in ("pairs", "authors", "all_same"):
                block = s["aggregation"]["grids"][grid][ruler]
                assert set(block["peaks"]) == {"peak", "peak_percent", "mean_grid_max", "mean_frame_max"}
                assert block["final"] == pytest.approx(block["mean_curve"][100])
        assert "final" in s["aggregation"]["authors_first_runs"]
        assert {"peak", "final"} <= set(s["runs"])
        if s["block"] in ("A", "B", "C2"):
            assert s["finish"] is not None and s["finish"]["final"]["inside_pairs"] == s["n"] - 10
            assert s["finish"]["final"]["boundary_pairs"] == 9
            prof = s["finish"]["final"]["position_profile"]
            assert np.allclose(sum(np.array(p["shares"]) for p in prof.values()), 1.0)
        assert (s["entry"] is not None) == (s["block"] == "A")
        assert (s["recolor"] is not None) == ((s["block"], s["composition"]) in set(cfg.recolor_targets))
        if s["recolor"]:
            for ruler in ("pairs", "authors", "all_same"):
                assert set(s["recolor"]["rulers"][ruler]) == {"peak", "mean_grid_max", "mean_frame_max", "final"}
        if s["block"] == "C2":
            assert s["special"]["point"] == "coarse_sorted" and "coarse_sorted" in s["finish"]
        if s["block"] == "C1":
            assert s["special"]["point"] == "value_stall"
    mixes = [s for s in cfg.setups if s.kind == "mix"]
    assert len(smoke["bootstrap"]) == len(mixes) * 2 * 2
    assert all(b["result"] is not None for b in smoke["bootstrap"])
    c1 = [b for b in smoke["bootstrap"] if b["experiment"].startswith("C1:")]
    assert {b["control"].split(":")[0] for b in c1} == {"A", "C1"}
    text = sd.summary_text(smoke)
    for part in ("(а)", "(б)", "(в)", "(г)"):
        assert part in text


def test_smoke_invariants(smoke: dict) -> None:
    for name, s in smoke["setups"].items():
        so = s["sorting"]
        if s["selection_swap_equal"]:
            assert set(so["stop_reasons"]) <= {"sorted", "swap_limit", "attempt_limit"}
            assert all(r["swaps"] <= sd.smoke_config().max_swaps for r in s["per_run"])
            continue
        assert so["sorted_share"] == 1.0 and so["invariants"]["swaps_le_inversions_all"]
        assert so["invariants"]["no_equal_swaps_without_variant"]
        if "selection" not in s["algotypes"].values():
            assert so["invariants"]["swaps_eq_inversions_all"] is True


def test_runs_follow_base_engine_bursts_and_tie_break_start(smoke: dict) -> None:
    cfg = sd.smoke_config()
    setups = {s.name: s for s in cfg.setups}
    for name, s in smoke["setups"].items():
        if s["block"] not in ("A", "B"):
            continue
        setup = setups[name]
        for run, seed in zip(s["per_run"], cfg.seeds):
            if setup.burst == 1:
                ref = run_seed_fast(seed, setup.values, setup.counts, setup.rules)
            else:
                ref = run_seed_bursts(seed, setup.values, setup.counts, setup.rules, setup.burst).result
            assert (run["swaps"], run["attempts"]) == (ref.swaps, ref.attempts)
    # C1 без «выбора» не бывает; B|B и I|I для сравнения берутся из Блока A.
    assert "C1:B|B@1" not in smoke["setups"]
