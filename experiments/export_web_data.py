"""Deterministic export of precomputed run trajectories and summary metrics for ``web/``.

The interactive explainer in ``web/`` never runs sorting rules in JavaScript and never
hardcodes experiment numbers: every trajectory, exact per-swap clustering curve, and
summary statistic is exported here from our Python/Numba engine and all six JSON files
in ``results/`` into ``web/data.js`` (works offline via double-clicking ``web/index.html``
and on GitHub Pages without a server or network requests).

Usage:
    .venv/bin/python -m experiments.export_web_data
    .venv/bin/python -m experiments.export_web_data --results results --out web/data.js
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.aggregation import Ruler, frame_counts, random_level, trajectory
from src.cells import Rule
from src.engine_fast import run_seed_fast
from src.variants import (
    light_trajectory,
    run_seed_activity,
    run_seed_bursts,
    run_seed_directional,
    run_seed_variant,
)

# Okabe-Ito palette calibrated for dark editorial surface (colorblind-safe, same hues as report).
PALETTE = {
    "bubble": "#2E90D1",
    "insertion": "#18AD83",
    "selection": "#E67625",
}

# Screen 1 & Hero: representative deterministic seeds from stage4_baseline (0..99).
SCREEN1_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "I+S",
        "seed": 16,
        "counts": {0: 50, 1: 50},
        "rules": {0: Rule.INSERTION, 1: Rule.SELECTION},
    },
    {
        "id": "B+S",
        "seed": 16,
        "counts": {0: 50, 1: 50},
        "rules": {0: Rule.BUBBLE, 1: Rule.SELECTION},
    },
    {
        "id": "B+I",
        "seed": 16,
        "counts": {0: 50, 1: 50},
        "rules": {0: Rule.BUBBLE, 1: Rule.INSERTION},
    },
    {
        "id": "B+I+S",
        "seed": 20,
        "counts": {0: 33, 1: 33, 2: 33},
        "rules": {0: Rule.BUBBLE, 1: Rule.INSERTION, 2: Rule.SELECTION},
    },
)

# Screen 2: same-seed controls paired with Screen 1 mixes (seed=16).
SCREEN2_CONTROLS: tuple[dict[str, Any], ...] = (
    {
        "id": "I|I",
        "seed": 16,
        "counts": {0: 50, 1: 50},
        "rules": {0: Rule.INSERTION, 1: Rule.INSERTION},
    },
    {
        "id": "B|B",
        "seed": 16,
        "counts": {0: 50, 1: 50},
        "rules": {0: Rule.BUBBLE, 1: Rule.BUBBLE},
    },
)

SCREEN2_PAIRS: tuple[tuple[str, str], ...] = (
    ("I+S", "I|I"),
    ("B+S", "B|B"),
    ("B+I", "B|B"),
)

SCREEN3_BB5_SEED = 16
# Screen 4: the most typical B+S run across burst lengths — the seed with the smallest sum of
# |per-run peak − median peak| over burst lengths 1, 5, 20, ∞ (stage5_bursts.json, per_run,
# frame_max_pairs). Seed 15 sits exactly on the median at all four lengths.
SCREEN4_BURST_SEED = 15
SCREEN4_BURST_LIMITS: tuple[tuple[str, int], ...] = (
    ("1", 1),
    ("5", 5),
    ("20", 20),
    ("inf", 10_000),
)
SCREEN5_DUP_SEED = 3
SCREEN6_DISORDER_SEED = 1
SCREEN6_SB_HEAD_SWAPS = 600
SCREEN6_SB_TAIL_SWAPS = 300


def _pack_trajectory(
    comp_id: str,
    seed: int,
    start_cells: Sequence[Any],
    swaps_2d: Any,
    mp: Any,
    counts: Mapping[int, int],
    rules: Mapping[int, Rule],
) -> dict[str, Any]:
    n = sum(counts.values())
    swaps_total = int(len(swaps_2d))
    swaps_flat: list[int] = []
    for i, j in swaps_2d.tolist():
        swaps_flat.append(int(i))
        swaps_flat.append(int(j))

    matching_pairs = [int(x) for x in mp.tolist()]
    peak_step = int(mp.argmax())
    peak_value = float(mp[peak_step] / (n - 1))
    peak_percent = int(round(100.0 * peak_step / swaps_total)) if swaps_total > 0 else 0

    return {
        "id": comp_id,
        "seed": int(seed),
        "n": int(n),
        "swaps_total": swaps_total,
        "algotypes": {str(k): rules[k].value for k in sorted(rules)},
        "init_values": [int(c.value) for c in start_cells],
        "init_labels": [int(c.label) for c in start_cells],
        "swaps": swaps_flat,
        "matching_pairs": matching_pairs,
        "random_level": float(random_level(counts, Ruler.PAIRS)),
        "run_peak": {
            "value": peak_value,
            "step": peak_step,
            "percent": peak_percent,
        },
    }


def _export_stage4_run(
    comp_id: str,
    seed: int,
    counts: Mapping[int, int],
    rules: Mapping[int, Rule],
    stage4_comp: dict[str, Any],
) -> dict[str, Any]:
    n = sum(counts.values())
    res = run_seed_fast(seed, list(range(n)), counts, rules)
    traj = trajectory(res)
    mp, _ = frame_counts(traj)
    out = _pack_trajectory(comp_id, seed, res.start, traj.swap_array(), mp, counts, rules)

    s4_pairs = stage4_comp["aggregation"]["grids"]["main"]["pairs"]
    recolor_pairs = stage4_comp["recolor"]["rulers"]["pairs"]["indicators"]["peak"]
    out["series"] = {
        "runs": int(stage4_comp["sorting"]["runs"]),
        "peak": float(s4_pairs["peaks"]["peak"]),
        "peak_percent": int(s4_pairs["peaks"]["peak_percent"]),
        "mean_curve_101": [round(float(x), 4) for x in s4_pairs["mean_curve"]],
        "recolor_exceeded": int(round(recolor_pairs["share_not_below"] * recolor_pairs["valid"])),
        "recolor_repeats": int(recolor_pairs["valid"]),
    }
    return out


def _find_bootstrap(data: dict[str, Any], **match: Any) -> dict[str, Any]:
    for entry in data["bootstrap"]:
        if all(entry.get(k) == v for k, v in match.items()):
            return entry["result"]
    raise KeyError(f"bootstrap entry not found: {match}")


def _replay_to_step(init_vals: list[int], init_labs: list[int], swaps_2d: Any, step: int) -> tuple[list[int], list[int]]:
    vals = list(init_vals)
    labs = list(init_labs)
    for k in range(step):
        a, b = int(swaps_2d[k, 0]), int(swaps_2d[k, 1])
        vals[a], vals[b] = vals[b], vals[a]
        labs[a], labs[b] = labs[b], labs[a]
    return vals, labs


def build_web_payload(results_dir: Path = Path("results")) -> dict[str, Any]:
    """Assemble the complete deterministic data payload for Screens 0–7."""
    s4 = json.loads((results_dir / "stage4_baseline.json").read_text(encoding="utf-8"))
    s7 = json.loads((results_dir / "stage5_mobility.json").read_text(encoding="utf-8"))
    s8 = json.loads((results_dir / "stage5_bursts.json").read_text(encoding="utf-8"))
    s9 = json.loads((results_dir / "stage5_duplicates.json").read_text(encoding="utf-8"))
    s10 = json.loads((results_dir / "stage5_disorder.json").read_text(encoding="utf-8"))
    s12 = json.loads((results_dir / "authors_code_run.json").read_text(encoding="utf-8"))

    # --- Screen 1 (and Hero) ---
    screen1_mixes: dict[str, Any] = {}
    for spec in SCREEN1_SPECS:
        cid = spec["id"]
        screen1_mixes[cid] = _export_stage4_run(
            cid, spec["seed"], spec["counts"], spec["rules"], s4["compositions"][cid]
        )

    # --- Screen 2: Experiment vs Control (shared start) ---
    screen2_controls: dict[str, Any] = {}
    for spec in SCREEN2_CONTROLS:
        cid = spec["id"]
        screen2_controls[cid] = _export_stage4_run(
            cid, spec["seed"], spec["counts"], spec["rules"], s4["compositions"][cid]
        )
    screen2_pairs: list[dict[str, Any]] = []
    for mix_id, ctrl_id in SCREEN2_PAIRS:
        boot = _find_bootstrap(s4, experiment=mix_id, control=ctrl_id, grid="main", ruler="pairs")
        screen2_pairs.append({
            "id": f"{mix_id}_vs_{ctrl_id}",
            "mix_id": mix_id,
            "control_id": ctrl_id,
            "bootstrap_diff_peak": float(boot["diff"]["peak"]["estimate"]),
            "bootstrap_ci_low": float(boot["diff"]["peak"]["low"]),
            "bootstrap_ci_high": float(boot["diff"]["peak"]["high"]),
        })

    # --- Screen 3: Why it happens (I+S sorted left edge + B|B@5% slow bubble) ---
    bb5_counts = {0: 50, 1: 50}
    bb5_rules = {0: Rule.BUBBLE, 1: Rule.BUBBLE}
    bb5_run = run_seed_activity(
        SCREEN3_BB5_SEED, list(range(100)), bb5_counts, bb5_rules, {0: 100, 1: 5}
    )
    bb5_traj = trajectory(bb5_run.result)
    bb5_mp, _ = frame_counts(bb5_traj)
    bb5_packed = _pack_trajectory(
        "B|B@5", SCREEN3_BB5_SEED, bb5_run.result.start, bb5_traj.swap_array(), bb5_mp, bb5_counts, bb5_rules
    )
    is_xray = s7["setups"]["I+S"]["xray"]["strata"]
    is_pk_pct = str(is_xray["peak_percent"])
    bs_xray = s7["setups"]["B+S"]["xray"]["strata"]
    bs_pk_pct = str(bs_xray["peak_percent"])
    bb5_setup = s7["setups"]["B|B@5"]

    screen3 = {
        "mix_id": "I+S",
        "is_zones_explained": float(is_xray["partitions"]["zones"][is_pk_pct]["explained_share"]),
        "bs_zones_explained": float(bs_xray["partitions"]["zones"][bs_pk_pct]["explained_share"]),
        "bs_series_peak": float(s4["compositions"]["B+S"]["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"]),
        "bb5_run": bb5_packed,
        "bb5_series_peak": float(bb5_setup["aggregation"]["pairs"]["peaks"]["peak"]),
        "bb5_series_peak_percent": int(bb5_setup["aggregation"]["pairs"]["peaks"]["peak_percent"]),
        "bb5_boot_diff": float(
            _find_bootstrap(s7, experiment="B|B@5", control="B|B@100", ruler="pairs")["diff"]["peak"]["estimate"]
        ),
    }

    # --- Screen 4: Bursts & Authors' multithreaded code ---
    bs_counts = {0: 50, 1: 50}
    bs_rules = {0: Rule.BUBBLE, 1: Rule.SELECTION}
    screen4_bursts: dict[str, Any] = {}
    for key, bl in SCREEN4_BURST_LIMITS:
        br = run_seed_bursts(SCREEN4_BURST_SEED, list(range(100)), bs_counts, bs_rules, bl)
        btraj = trajectory(br.result)
        bmp, _ = frame_counts(btraj)
        packed = _pack_trajectory(
            f"B+S@{key}", SCREEN4_BURST_SEED, br.result.start, btraj.swap_array(), bmp, bs_counts, bs_rules
        )
        s8_bs = s8["setups"][f"B+S@{key}"]
        s8_ss = s8["setups"][f"S|S@{key}"]
        packed["series_pairs_peak"] = float(s8_bs["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"])
        packed["series_authors_peak"] = float(s8_bs["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"])
        packed["series_authors_peak_percent"] = int(s8_bs["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak_percent"])
        packed["series_mean_curve_101"] = [
            round(float(x), 4) for x in s8_bs["aggregation"]["grids"]["main"]["pairs"]["mean_curve"]
        ]
        packed["ss_swaps_mean"] = float(s8_ss["sorting"]["swaps"]["mean"])
        screen4_bursts[key] = packed

    authors_main = s12["series"]["main_0.005"]["compositions"]
    authors_seq = s12["series"]["seq_0.005"]["compositions"]
    screen4 = {
        "order": [k for k, _ in SCREEN4_BURST_LIMITS],
        "default_burst": "5",
        "bursts": screen4_bursts,
        "paper_ss_swaps": float(s8["config"]["paper"]["swaps"]["S|S"]),
        "paper_bs_peak": float(s8["config"]["paper"]["peaks"]["B+S"][0]),
        "authors_code": {
            "ss_swaps_parallel": float(authors_main["S|S"]["swaps"]["mean"]),
            "ss_swaps_sequential": float(authors_seq["S|S"]["swaps"]["mean"]),
            "bs_bubble_swaps_parallel": float(
                authors_main["B+S"]["thread_bursts"]["consecutive_swap_bursts"]["by_type"]["Bubble"]["mean"]
            ),
            "bs_bubble_swaps_sequential": float(
                authors_seq["B+S"]["thread_bursts"]["consecutive_swap_bursts"]["by_type"]["Bubble"]["mean"]
            ),
            "bs_b1_parallel": float(authors_main["B+S"]["authors_peaks"]["mean_curve_peak"]),
            "bs_b1_sequential": float(authors_seq["B+S"]["authors_peaks"]["mean_curve_peak"]),
            "bs_b2_parallel": float(authors_main["B+S"]["authors_peaks"]["mean_frame_max"]),
            "bb_b2_parallel": float(authors_main["B|B"]["authors_peaks"]["mean_frame_max"]),
            "runs_main": int(authors_main["B+S"]["runs_completed"]),
            "runs_seq": int(authors_seq["B+S"]["runs_completed"]),
        },
    }

    # --- Screen 5: Duplicate values (10x10, A:B+S@1 vs C2:B+S@1) ---
    dup_vals = [v for v in range(10) for _ in range(10)]
    dup_a = run_seed_variant(SCREEN5_DUP_SEED, dup_vals, bs_counts, bs_rules)
    dup_c2 = run_seed_variant(
        SCREEN5_DUP_SEED, dup_vals, bs_counts, bs_rules, tie_break_seed=10_000 + SCREEN5_DUP_SEED
    )
    traj_a = light_trajectory(dup_a)
    traj_c2 = light_trajectory(dup_c2)
    mp_a, _ = frame_counts(traj_a)
    mp_c2, _ = frame_counts(traj_c2)

    packed_a = _pack_trajectory(
        "A:B+S@1", SCREEN5_DUP_SEED, dup_a.result.start, traj_a.swap_array(), mp_a, bs_counts, bs_rules
    )
    packed_c2 = _pack_trajectory(
        "C2:B+S@1", SCREEN5_DUP_SEED, dup_c2.result.start, traj_c2.swap_array(), mp_c2, bs_counts, bs_rules
    )
    # run_seed_variant(..., tie_break_seed=...) encodes tie-broken keys as 10 * value + rank;
    # decode back to the underlying 0..9 plateau heights so both modes share the same 10-step staircase.
    packed_c2["init_values"] = [int(v) // 10 for v in packed_c2["init_values"]]
    s9_a = s9["setups"]["A:B+S@1"]
    s9_c2 = s9["setups"]["C2:B+S@1"]
    s9_s_profile = s9_a["finish"]["final"]["position_profile"]["1"]["shares"]
    s9_c2_s_profile = s9_c2["finish"]["final"]["position_profile"]["1"]["shares"]

    screen5 = {
        "default_mode": "equality",
        "modes": {
            "equality": {
                **packed_a,
                "series_final_pairs": float(s9_a["aggregation"]["grids"]["main"]["pairs"]["final"]),
                "series_final_authors": float(s9_a["aggregation"]["grids"]["authors"]["authors"]["final"]),
                "selection_left_share": float(s9_s_profile[0]),
                "selection_right_share": float(s9_s_profile[-1]),
            },
            "tie_break": {
                **packed_c2,
                "series_final_pairs": float(s9_c2["aggregation"]["grids"]["main"]["pairs"]["final"]),
                "series_final_authors": float(s9_c2["aggregation"]["grids"]["authors"]["authors"]["final"]),
                "selection_left_share": float(s9_c2_s_profile[0]),
                "selection_right_share": float(s9_c2_s_profile[-1]),
            },
        },
        "c1_sorted_runs": int(
            sum(
                round(v["sorting"]["sorted_share"] * v["sorting"]["runs"])
                for k, v in s9["setups"].items()
                if k.startswith("C1:")
            )
        ),
        "c1_total_runs": int(
            sum(v["sorting"]["runs"] for k, v in s9["setups"].items() if k.startswith("C1:"))
        ),
    }

    # --- Screen 6: Opposing goals (I↑+S↓ freezes vs S↑+B↓ oscillates) ---
    is_counts = {0: 50, 1: 50}
    is_rules = {0: Rule.INSERTION, 1: Rule.SELECTION}
    sb_counts = {0: 50, 1: 50}
    sb_rules = {0: Rule.SELECTION, 1: Rule.BUBBLE}

    r_is = run_seed_directional(
        SCREEN6_DISORDER_SEED,
        list(range(100)),
        is_counts,
        is_rules,
        reverse={0: False, 1: True},
        max_swaps=15_000,
    )
    r_sb = run_seed_directional(
        SCREEN6_DISORDER_SEED,
        list(range(100)),
        sb_counts,
        sb_rules,
        reverse={0: False, 1: True},
        max_swaps=15_000,
    )
    t_is = light_trajectory(r_is)
    mp_is, _ = frame_counts(t_is)
    packed_is = _pack_trajectory(
        "A:I↑+S↓@1", SCREEN6_DISORDER_SEED, r_is.result.start, t_is.swap_array(), mp_is, is_counts, is_rules
    )
    packed_is["stop_reason"] = str(r_is.stop_reason)

    t_sb = light_trajectory(r_sb)
    sb_swaps_2d = t_sb.swap_array()
    mp_sb, _ = frame_counts(t_sb)
    sb_init_vals = [int(c.value) for c in r_sb.result.start]
    sb_init_labs = [int(c.label) for c in r_sb.result.start]

    head_n = min(SCREEN6_SB_HEAD_SWAPS, len(sb_swaps_2d))
    tail_start = max(0, len(sb_swaps_2d) - SCREEN6_SB_TAIL_SWAPS)
    tail_vals, tail_labs = _replay_to_step(sb_init_vals, sb_init_labs, sb_swaps_2d, tail_start)

    sb_head_flat: list[int] = []
    for i, j in sb_swaps_2d[:head_n].tolist():
        sb_head_flat.append(int(i))
        sb_head_flat.append(int(j))
    sb_tail_flat: list[int] = []
    for i, j in sb_swaps_2d[tail_start:].tolist():
        sb_tail_flat.append(int(i))
        sb_tail_flat.append(int(j))

    s10_is = s10["setups"]["A:I↑+S↓@1"]
    s10_sb = s10["setups"]["A:S↑+B↓@1"]
    s10_sb50 = s10["setups"]["B:S↑+B↓@1"]

    screen6 = {
        "frozen_run": {
            **packed_is,
            "series_frozen_share": float(s10_is["stop"]["shares"]["frozen"]),
            "series_swaps_mean": float(s10_is["stop"]["swaps"]["mean"]),
            "series_final_pairs": float(s10_is["aggregation"]["grids"]["main"]["pairs"]["final"]),
        },
        "oscillating_run": {
            "id": "A:S↑+B↓@1",
            "seed": SCREEN6_DISORDER_SEED,
            "n": 100,
            "swaps_total_full": int(r_sb.result.swaps),
            "stop_reason": str(r_sb.stop_reason),
            "algotypes": {"0": Rule.SELECTION.value, "1": Rule.BUBBLE.value},
            "random_level": float(random_level(sb_counts, Ruler.PAIRS)),
            "head": {
                "init_values": sb_init_vals,
                "init_labels": sb_init_labs,
                "swaps": sb_head_flat,
                "matching_pairs": [int(x) for x in mp_sb[: head_n + 1].tolist()],
                "swaps_count": head_n,
            },
            "tail": {
                "start_step": tail_start,
                "init_values": tail_vals,
                "init_labels": tail_labs,
                "swaps": sb_tail_flat,
                "matching_pairs": [int(x) for x in mp_sb[tail_start:].tolist()],
                "swaps_count": len(sb_swaps_2d) - tail_start,
            },
            "series_limit_share": float(s10_sb["stop"]["shares"]["swap_limit"]),
            "series_limit_50k_share": float(s10_sb50["stop"]["shares"]["swap_limit"]),
            "series_moving_mean": float(s10_sb["stop"]["activity_mean"]["moving"]),
            "series_final_pairs": float(s10_sb["aggregation"]["grids"]["main"]["pairs"]["final"]),
        },
    }

    # --- Screen 7: Verdict summary numbers (all strictly from JSONs) ---
    s4_total_runs = sum(c["sorting"]["runs"] for c in s4["compositions"].values())
    s8_total_runs = sum(c["sorting"]["runs"] for c in s8["setups"].values())
    screen7 = {
        "sorted_total_runs": int(s4_total_runs + s8_total_runs),
        "ss_authors_parallel": float(authors_main["S|S"]["swaps"]["mean"]),
        "ss_authors_seq": float(authors_seq["S|S"]["swaps"]["mean"]),
        "ss_paper": float(s8["config"]["paper"]["swaps"]["S|S"]),
        "is_zones_explained": screen3["is_zones_explained"],
        "bb5_peak": screen3["bb5_series_peak"],
        "dup_eq_final": screen5["modes"]["equality"]["series_final_pairs"],
        "dup_tb_final": screen5["modes"]["tie_break"]["series_final_pairs"],
        "is_frozen_share": screen6["frozen_run"]["series_frozen_share"],
        "sb_limit_share": screen6["oscillating_run"]["series_limit_share"],
        "triple_peak_main": float(
            s4["compositions"]["B+I+S"]["aggregation"]["grids"]["main"]["pairs"]["peaks"]["peak"]
        ),
        "triple_peak_burst_auth": float(
            s8["setups"]["B+I+S@inf"]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
        ),
        "triple_paper": float(s8["config"]["paper"]["peaks"]["B+I+S"][0]),
    }

    return {
        "version": 2,
        "palette": PALETTE,
        "hero": {
            "mix_id": "I+S",
        },
        "screen1": {
            "order": [spec["id"] for spec in SCREEN1_SPECS],
            "default_mix": "I+S",
            "mixes": screen1_mixes,
        },
        "screen2": {
            "pairs": screen2_pairs,
            "default_pair": screen2_pairs[0]["id"],
            "controls": screen2_controls,
        },
        "screen3": screen3,
        "screen4": screen4,
        "screen5": screen5,
        "screen6": screen6,
        "screen7": screen7,
    }


def write_web_data(
    results_dir: Path = Path("results"),
    out_path: Path = Path("web/data.js"),
) -> Path:
    payload = build_web_payload(results_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(out_path.parent, 0o755)
    body = (
        "// Auto-generated by experiments/export_web_data.py — do not edit by hand.\n"
        "window.CHIMERIC_DATA = "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        + ";\n"
    )
    out_path.write_text(body, encoding="utf-8")
    os.chmod(out_path, 0o644)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("web/data.js"))
    args = parser.parse_args(argv)
    out = write_web_data(args.results, args.out)
    size_kb = out.stat().st_size / 1024.0
    print(f"Wrote {out} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
