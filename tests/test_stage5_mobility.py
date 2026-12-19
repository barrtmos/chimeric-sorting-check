"""Опыт этапа 5, часть 1 (experiments/stage5_mobility.py): дымовой прогон и связь с движком."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from experiments import stage5_mobility as st5
from src.aggregation import Grid, Ruler, grid_frames, random_level, trajectory
from src.engine_fast import run_seed_fast
from src.metrics import inversions


@pytest.fixture(scope="module")
def smoke() -> dict:
    return st5.build_report(st5.smoke_config())


def strip_timing(report: dict) -> dict:
    out = copy.deepcopy(report)
    out.pop("timing_seconds")
    for s in out["setups"].values():
        s.pop("seconds")
    return out


def test_default_config_matches_task() -> None:
    cfg = st5.default_config()
    assert cfg.seeds == tuple(range(100)) and cfg.max_attempts == 10**7
    assert cfg.bootstrap_repeats == 10_000 and cfg.recolor_repeats == 1_000 and cfg.strata_repeats == 200
    assert cfg.zones == 10
    mobility = [s for s in cfg.setups if s.part == "mobility"]
    assert [s.activity for s in mobility] == [{0: 100, 1: p} for p in (100, 75, 50, 25, 10, 5)]
    for s in mobility:
        assert s.values == tuple(range(100)) and s.counts == {0: 50, 1: 50}
        assert set(s.rules.values()) == {st5.Rule.BUBBLE}
    mixes = {s.name: s for s in cfg.setups if s.part == "mix"}
    assert list(mixes) == ["B+S", "B+I", "I+S", "B+I+S"]
    assert mixes["B+I+S"].counts == {0: 33, 1: 33, 2: 33} and mixes["B+S"].counts == {0: 50, 1: 50}
    assert all(set(s.activity.values()) == {100} for s in mixes.values())


def test_smoke_report_is_valid_json_and_deterministic(smoke: dict) -> None:
    text = json.dumps(smoke, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == smoke
    again = st5.build_report(st5.smoke_config())
    assert strip_timing(again) == strip_timing(smoke)
    assert smoke["invariants_ok"] is True


def test_smoke_structure_is_complete(smoke: dict) -> None:
    cfg = st5.smoke_config()
    assert list(smoke["setups"]) == [s.name for s in cfg.setups]
    for name, s in smoke["setups"].items():
        for key in ("sorting", "aggregation", "runs", "neighbours", "xray", "per_run"):
            assert s[key] is not None, (name, key)
        assert len(s["per_run"]) == len(cfg.seeds)
        for ruler in ("pairs", "authors", "all_same"):
            assert set(s["aggregation"][ruler]["peaks"]) == {"peak", "peak_percent", "mean_grid_max",
                                                            "mean_frame_max"}
        assert set(s["runs"]) == {"peak_percent", "start", "peak", "final"}
        assert set(s["xray"]["zones"]["points"]) == set(st5.ZONE_POINTS)
        strata = s["xray"]["strata"]
        assert set(strata["partitions"]) == set(st5.PARTITIONS)
        assert strata["points"] == sorted(set(range(0, 101, 10)) | {strata["peak_percent"]})
        for by_point in strata["partitions"].values():
            assert set(by_point) == {str(p) for p in strata["points"]}
        mv = s["xray"]["movement"]
        assert set(mv) == {str(label) for label in s["counts"]}
        assert all(len(b["quarters"]) == 4 for b in mv.values())
        if s["part"] == "mobility":
            assert s["recolor"] is not None
            assert set(s["neighbours"]["by_label_pair"]) == {"0-0", "0-1", "1-1"}
        else:
            assert s["recolor"] is None
    boot = smoke["bootstrap"]
    assert len(boot) == 5 * 3  # пять медленных уровней против 100% по трём линейкам
    assert all(b["control"] == "B|B@100" and b["result"]["diff"] is not None for b in boot)
    assert "(а)" in st5.summary_text(smoke) and "(г)" in st5.summary_text(smoke)


def test_smoke_invariants_and_movement_totals(smoke: dict) -> None:
    for name, s in smoke["setups"].items():
        inv = s["sorting"]["invariants"]
        assert inv["movement_consistent_all"] and inv["swaps_le_inversions_all"]
        assert s["sorting"]["sorted_share"] == 1.0
        if s["part"] == "mobility":
            assert inv["swaps_eq_inversions_all"] is True
            for run in s["per_run"]:
                assert run["swaps"] == run["inversions"]
        mv = s["xray"]["movement"]
        swaps = sum(b["whole"]["totals"]["swaps_initiated"] for b in mv.values())
        moved = sum(b["whole"]["totals"]["moved_by_others"] for b in mv.values())
        attempts = sum(b["whole"]["totals"]["attempts"] for b in mv.values())
        assert swaps == moved == sum(r["swaps"] for r in s["per_run"])
        assert attempts == sum(r["attempts"] for r in s["per_run"])
        signed = sum(b["whole"]["totals"]["own_signed_sum"] + b["whole"]["totals"]["moved_signed_sum"]
                     for b in mv.values())
        assert signed == 0
        if s["part"] == "mix" or s["activity"]["1"] == 100:
            assert all(b["whole"]["totals"]["skipped"] == 0 for b in mv.values())


def test_full_activity_and_mixes_follow_the_base_engine(smoke: dict) -> None:
    cfg = st5.smoke_config()
    for setup in cfg.setups:
        if setup.part == "mobility" and setup.activity[1] != 100:
            continue
        for run, seed in zip(smoke["setups"][setup.name]["per_run"], cfg.seeds):
            base = run_seed_fast(seed, setup.values, setup.counts, setup.rules)
            assert (run["swaps"], run["attempts"]) == (base.swaps, base.attempts)
            assert run["inversions"] == inversions([c.value for c in base.start])


def test_zone_shares_and_strata_recount(smoke: dict) -> None:
    """Независимый пересчёт карты зон и реального уровня в точке пика для одного состава."""
    cfg = st5.smoke_config()
    setup = next(s for s in cfg.setups if s.name == "B+I+S")
    rep = smoke["setups"]["B+I+S"]
    peak = rep["xray"]["zones"]["peak_percent"]
    n = len(setup.values)
    zone = [p * 10 // n for p in range(n)]
    shares = np.zeros((10, 3))
    real_pairs = 0
    for seed in cfg.seeds:
        base = run_seed_fast(seed, setup.values, setup.counts, setup.rules)
        t = trajectory(base)
        labels = t.frame_labels(grid_frames(t.swaps, Grid.MAIN)[peak])
        real_pairs += sum(labels[i] == labels[i + 1] for i in range(n - 1))
        for z in range(10):
            inside = [labels[p] for p in range(n) if zone[p] == z]
            for c in range(3):
                shares[z, c] += inside.count(c) / len(inside) if inside else 0.0
    shares /= len(cfg.seeds)
    for c in range(3):
        assert np.allclose(rep["xray"]["zones"]["points"]["peak"][str(c)]["shares"], shares[:, c])
    strata = rep["xray"]["strata"]
    real = real_pairs / (len(cfg.seeds) * (n - 1))
    for by_point in strata["partitions"].values():
        assert by_point[str(peak)]["real"] == pytest.approx(real)
    assert strata["random_level"] == pytest.approx(float(random_level(setup.counts, Ruler.PAIRS)))
    # Зоны на финише: очередь отсортирована, в каждой зоне доли суммируются в 1.
    final = rep["xray"]["zones"]["points"]["final"]
    assert np.allclose(sum(np.array(b["shares"]) for b in final.values()), 1.0)
    # На финише все клетки на месте: в разбиениях A, B и B' одна страта со всеми клетками,
    # то есть перемешивание — обычное; в разбиении C — 10 зон.
    for partition in ("in_place", "sorted_prefix", "final_prefix"):
        last = strata["partitions"][partition]["100"]
        assert last["strata_mean"] == 1.0
        assert last["nontrivial_share"] == 1.0 and last["permutable_cell_share"] == 1.0
    assert strata["partitions"]["zones"]["100"]["strata_mean"] == 10.0
