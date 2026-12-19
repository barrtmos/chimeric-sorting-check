"""Опыт режима «заходами» (experiments/stage5_bursts.py): дымовой прогон и связь с движком."""

from __future__ import annotations

import copy
import json

import pytest

from experiments import stage5_bursts as sb
from src.engine_fast import run_seed_fast
from src.metrics import inversions
from src.variants import UNLIMITED_BURST, run_seed_bursts


@pytest.fixture(scope="module")
def smoke() -> dict:
    return sb.build_report(sb.smoke_config())


def strip_timing(report: dict) -> dict:
    out = copy.deepcopy(report)
    out.pop("timing_seconds")
    for s in out["setups"].values():
        s.pop("seconds")
    return out


def test_default_config_matches_task() -> None:
    cfg = sb.default_config()
    assert cfg.limits == (1, 5, 20, 100, 10_000) and UNLIMITED_BURST == 10_000
    assert cfg.seeds == tuple(range(100)) and cfg.max_attempts == 10**7
    assert cfg.bootstrap_repeats == 10_000 and cfg.recolor_repeats == 1_000 and cfg.strata_repeats == 200
    names = [c.name for c in cfg.compositions]
    assert names == ["B+S", "B+I", "I+S", "B|B", "I|I", "S|S", "B+I+S", "B|B|B"]
    for c in cfg.compositions:
        if c.block == "A":
            assert c.values == tuple(range(100)) and c.counts == {0: 50, 1: 50}
        else:
            assert c.values == tuple(range(99)) and c.counts == {0: 33, 1: 33, 2: 33}
    assert set(cfg.recolor_limits) == {20, UNLIMITED_BURST}
    assert set(cfg.recolor_targets) == {"B+S", "B+I", "I+S", "B+I+S", "B|B", "S|S"}
    assert set(cfg.xray_targets) == {"B+S", "B+I", "I+S", "B+I+S"} and UNLIMITED_BURST in cfg.xray_limits
    assert len(cfg.setups) == 40


def test_smoke_report_is_valid_json_and_deterministic(smoke: dict) -> None:
    text = json.dumps(smoke, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == smoke
    assert strip_timing(sb.build_report(sb.smoke_config())) == strip_timing(smoke)
    assert smoke["invariants_ok"] is True


def test_smoke_structure_is_complete(smoke: dict) -> None:
    cfg = sb.smoke_config()
    assert list(smoke["setups"]) == [s.name for s in cfg.setups]
    for name, s in smoke["setups"].items():
        for key in ("sorting", "bursts", "aggregation", "runs", "neighbours", "per_run"):
            assert s[key] is not None, (name, key)
        for grid in ("main", "authors"):
            for ruler in ("pairs", "authors", "all_same"):
                assert set(s["aggregation"]["grids"][grid][ruler]["peaks"]) == {
                    "peak", "peak_percent", "mean_grid_max", "mean_frame_max"}
        assert s["aggregation"]["authors_first_runs"]["runs"] == cfg.authors_slice
        assert set(s["runs"]) == {"peak_percent", "start", "peak", "final"}
        assert set(s["bursts"]) == {str(label) for label in s["counts"]}
        has_recolor = s["burst_limit"] in cfg.recolor_limits and s["composition"] in cfg.recolor_targets
        assert (s["recolor"] is not None) == has_recolor
        has_xray = s["burst_limit"] in cfg.xray_limits and s["composition"] in cfg.xray_targets
        assert (s["xray"] is not None) == has_xray
        if has_xray:
            assert "zones" in s["xray"]["strata"]["partitions"]
    boot = smoke["bootstrap"]
    assert len(boot) == len(cfg.limits) * len(cfg.comparisons) * 2
    assert all(b["result"] is not None and b["result"]["diff"] is not None for b in boot)
    text = sb.summary_text(smoke)
    for part in ("(а)", "(б)", "(в)", "(г)"):
        assert part in text


def test_smoke_invariants(smoke: dict) -> None:
    for name, s in smoke["setups"].items():
        so = s["sorting"]
        assert so["sorted_share"] == 1.0
        assert so["invariants"]["swaps_le_inversions_all"]
        assert so["invariants"]["burst_counter_consistent_all"]
        if "selection" not in s["algotypes"].values():
            assert so["invariants"]["swaps_eq_inversions_all"] is True
        totals = [b["totals"] for b in s["bursts"].values()]
        assert sum(t["swaps_sum"] for t in totals) == sum(r["swaps"] for r in s["per_run"])
        assert sum(t["attempts_sum"] for t in totals) == sum(r["attempts"] for r in s["per_run"])
        assert sum(t["bursts"] for t in totals) == sum(r["bursts"] for r in s["per_run"])
        assert max(t["attempts_max"] for t in totals) <= s["burst_limit"]
        if s["burst_limit"] == 1:
            assert all(t["bursts"] == t["attempts_sum"] for t in totals)
        if s["burst_limit"] == UNLIMITED_BURST:
            assert so["cut_by_limit_total"] == 0


def test_limit_one_is_the_base_engine_and_others_follow_bursts(smoke: dict) -> None:
    cfg = sb.smoke_config()
    for setup in cfg.setups:
        for run, seed in zip(smoke["setups"][setup.name]["per_run"], cfg.seeds):
            if setup.limit == 1:
                base = run_seed_fast(seed, setup.values, setup.counts, setup.rules)
            else:
                base = run_seed_bursts(seed, setup.values, setup.counts, setup.rules, setup.limit,
                                       fast=False).result
            assert (run["swaps"], run["attempts"]) == (base.swaps, base.attempts)
            assert run["inversions"] == inversions([c.value for c in base.start])
