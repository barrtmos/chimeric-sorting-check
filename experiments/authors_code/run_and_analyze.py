"""Orchestrator and exact analyzer for running the authors' multithreaded code.

The authors' repository (``Zhangtaining/cell_research``, commit ``1fd2bd5``) is NOT
included in this project; pass its local checkout via ``--authors-repo``.

Usage example:
    python -m experiments.authors_code.run_and_analyze \
        --authors-repo /tmp/cell_research \
        --work-dir /tmp/authors_code_work \
        --out results/authors_code_run.json \
        --verify --run --run-seq --analyze
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
WORKER_PATH = SCRIPT_DIR / "worker.py"

AUTHORS_REPO_URL = "https://github.com/Zhangtaining/cell_research"
AUTHORS_REPO_COMMIT = "1fd2bd5"

MAIN_COMPOSITIONS = ("B+S", "B+I", "I+S", "B|B", "I|I", "S|S")
SENS_COMPOSITIONS = ("B+S", "S|S")

PAPER = {
    "swaps": {
        "B|B": 2448.8,
        "I|I": 2482.8,
        "S|S": 1095.5,
        "B+I": 2476.02,
        "B+S": 1740.9,
        "I+S": 1534.77,
    },
    "mix_peaks": {
        "B+S": {"peak": 0.72, "percent": 42},
        "B+I": {"peak": 0.65, "percent": 21},
        "I+S": {"peak": 0.69, "percent": 19},
    },
    "control_peaks": {
        "B+I": {"peak": 0.61, "std": 0.04},
        "B+S": {"peak": 0.65, "std": 0.05},
        "I+S": {"peak": 0.57, "std": 0.04},
    },
}


def _comp_dirname(comp: str) -> str:
    return comp.replace("+", "_plus_").replace("|", "_pipe_")


def _series_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "main_0.005",
            "switch_interval": 0.005,
            "compositions": list(MAIN_COMPOSITIONS),
            "seeds": list(range(20)),
            "execution": "parallel_10",
        },
        {
            "name": "sens_0.0005",
            "switch_interval": 0.0005,
            "compositions": list(SENS_COMPOSITIONS),
            "seeds": list(range(10)),
            "execution": "parallel_10",
        },
        {
            "name": "sens_0.05",
            "switch_interval": 0.05,
            "compositions": list(SENS_COMPOSITIONS),
            "seeds": list(range(10)),
            "execution": "parallel_10",
        },
        {
            "name": "seq_0.005",
            "switch_interval": 0.005,
            "compositions": list(SENS_COMPOSITIONS),
            "seeds": list(range(10)),
            "execution": "sequential_1",
        },
    ]


def _get_cpu_info() -> dict[str, Any]:
    model = ""
    phys_cores: int | None = None
    try:
        core_ids: set[tuple[str, str]] = set()
        phys_id = "0"
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and not model:
                model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id"):
                phys_id = line.split(":", 1)[1].strip()
            elif line.startswith("core id"):
                core_ids.add((phys_id, line.split(":", 1)[1].strip()))
        if core_ids:
            phys_cores = len(core_ids)
    except OSError:
        pass
    return {
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "physical_cores": phys_cores,
    }


def _get_environment() -> dict[str, Any]:
    pkgs = {}
    for name in ("numpy", "pillow", "matplotlib", "scipy", "seaborn", "pandas"):
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = None
    try:
        import tkinter  # noqa: F401
        tk_present = True
    except ImportError:
        tk_present = False
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "default_switch_interval": sys.getswitchinterval(),
        "tkinter_present": tk_present,
        "tkinter_stubbed": not tk_present,
        "packages": pkgs,
        **_get_cpu_info(),
    }


def _load_authors_analysis_module(authors_repo: Path) -> types.ModuleType:
    """Load authors' ``analysis/cell_type_aggregation_analysis.py`` unmodified on disk.

    The file contains three top-level plotting calls that hardcode macOS paths.
    We parse the exact source file with ``ast`` and skip only top-level bare
    ``Expr(Call)`` statements so every function definition executes verbatim.
    """
    os.environ["MPLBACKEND"] = "Agg"
    src_path = authors_repo.resolve() / "analysis" / "cell_type_aggregation_analysis.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    filtered_body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call))
    ]
    new_tree = ast.Module(body=filtered_body, type_ignores=[])
    ast.fix_missing_locations(new_tree)

    mod = types.ModuleType("authors_cell_type_aggregation_analysis")
    mod.__file__ = str(src_path)
    exec(compile(new_tree, str(src_path), "exec"), mod.__dict__)
    return mod


def _spawn_worker(
    authors_repo: Path,
    composition: str,
    seed: int,
    switch_interval: float,
    out_dir: Path,
    timeout_sec: float,
    plain: bool = False,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(WORKER_PATH),
        "--authors-repo",
        str(authors_repo.resolve()),
        "--composition",
        composition,
        "--seed",
        str(seed),
        "--switch-interval",
        str(switch_interval),
        "--out-dir",
        str(out_dir),
    ]
    if plain:
        cmd.append("--plain")

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        wall = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        wall = time.perf_counter() - t0
        return {
            "status": "timed_out",
            "composition": composition,
            "seed": seed,
            "switch_interval": switch_interval,
            "wall_seconds": wall,
            "stderr": stderr[-500:] if stderr else "",
        }

    if proc.returncode != 0:
        return {
            "status": "error",
            "returncode": proc.returncode,
            "composition": composition,
            "seed": seed,
            "switch_interval": switch_interval,
            "wall_seconds": wall,
            "stdout": stdout[-500:] if stdout else "",
            "stderr": stderr[-500:] if stderr else "",
        }

    meta_path = out_dir / f"exp_{seed}_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "composition": composition,
        "seed": seed,
        "switch_interval": switch_interval,
        "wall_seconds": wall,
        "elapsed_seconds": meta["elapsed_seconds"],
        "peak_rss_kb": meta["peak_rss_kb"],
        "invariants": meta["invariants"],
    }


def run_verification(
    authors_repo: Path,
    work_dir: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Verify wrapper fidelity on single runs (mix + controls) and smoke-test analysis."""
    ver_dir = work_dir / "raw" / "_verify"
    cases = (
        (("B+S_wrapped", "B+S", False), ("B|B_control", "B|B", False))
        if quick
        else (
            ("B+S_wrapped", "B+S", False),
            ("B+S_plain", "B+S", True),
            ("B|B_control", "B|B", False),
            ("I|I_control", "I|I", False),
            ("S|S_control", "S|S", False),
        )
    )
    checks: dict[str, Any] = {}
    for label, comp, plain in cases:
        sub = ver_dir / label
        res = _spawn_worker(
            authors_repo,
            comp,
            seed=0,
            switch_interval=0.005,
            out_dir=sub,
            timeout_sec=120.0,
            plain=plain,
        )
        checks[label] = res
        inv = res.get("invariants", {})
        print(
            f"[verify] {label}: status={res['status']} wall={res['wall_seconds']:.2f}s "
            f"inv={inv.get('counts_match')}/{inv.get('is_sorted_ok')}/{inv.get('two_labels_50_50')} "
            f"swaps={inv.get('swap_count')}"
        )

    mod = _load_authors_analysis_module(authors_repo)
    arr = np.load(ver_dir / "B+S_wrapped" / "exp_0.npy")
    t_a0 = time.perf_counter()
    avg_arr, _, _ = mod.get_average_aggregation_array([arr])
    max_val = mod.get_max_aggregation_value(arr)
    t_a1 = time.perf_counter()
    checks["authors_analysis_smoke"] = {
        "loaded_shape": list(arr.shape),
        "avg_curve_len": len(avg_arr),
        "curve_peak": float(max(avg_arr)),
        "frame_max": float(max_val),
        "analysis_seconds_for_1_run": t_a1 - t_a0,
    }
    print(f"[verify] authors_analysis_smoke: {checks['authors_analysis_smoke']}")
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "verify.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return checks


def run_all_series(
    authors_repo: Path,
    work_dir: Path,
    max_workers: int = 10,
    per_run_timeout: float = 120.0,
    global_budget: float = 1200.0,
    series_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Execute selected series in isolated subprocesses."""
    raw_dir = work_dir / "raw"
    specs = _series_specs()
    if series_filter is not None:
        specs = [s for s in specs if s["name"] in series_filter]
    else:
        specs = [s for s in specs if s.get("execution", "parallel_10") != "sequential_1"]

    tasks: list[tuple[str, float, str, int, Path]] = []
    for spec in specs:
        for comp in spec["compositions"]:
            out_dir = raw_dir / spec["name"] / _comp_dirname(comp)
            for seed in spec["seeds"]:
                tasks.append((spec["name"], spec["switch_interval"], comp, seed, out_dir))

    t_global_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    skipped = 0
    timed_out = 0
    errors = 0

    task_iter = iter(tasks)
    in_flight: dict[concurrent.futures.Future[dict[str, Any]], tuple[str, float, str, int, Path]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        def submit_next() -> bool:
            nonlocal skipped
            while len(in_flight) < max_workers:
                elapsed_global = time.perf_counter() - t_global_start
                try:
                    item = next(task_iter)
                except StopIteration:
                    return False
                if elapsed_global >= global_budget:
                    series_name, sw, comp, seed, _ = item
                    records.append({
                        "series": series_name,
                        "status": "skipped_global_budget",
                        "composition": comp,
                        "seed": seed,
                        "switch_interval": sw,
                    })
                    skipped += 1
                    continue
                series_name, sw, comp, seed, out_dir = item
                rem_timeout = min(per_run_timeout, max(1.0, global_budget - elapsed_global))
                fut = pool.submit(
                    _spawn_worker, authors_repo, comp, seed, sw, out_dir, rem_timeout, False
                )
                in_flight[fut] = item
            return bool(in_flight)

        submit_next()
        done_count = 0
        total_tasks = len(tasks)
        while in_flight:
            done, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                series_name, sw, comp, seed, _ = in_flight.pop(fut)
                res = fut.result()
                res["series"] = series_name
                records.append(res)
                done_count += 1
                if res["status"] == "timed_out":
                    timed_out += 1
                elif res["status"] != "ok":
                    errors += 1
                if done_count % 10 == 0 or res["status"] != "ok" or done_count == total_tasks:
                    elapsed_now = time.perf_counter() - t_global_start
                    print(
                        f"[{done_count}/{total_tasks} | {elapsed_now:.1f}s] "
                        f"{series_name} {comp} seed={seed}: {res['status']} "
                        f"swaps={res.get('invariants', {}).get('swap_count')} "
                        f"wall={res.get('wall_seconds', 0):.2f}s",
                        flush=True,
                    )
            submit_next()

    total_wall = time.perf_counter() - t_global_start
    run_log = {
        "total_tasks": len(tasks),
        "completed_ok": sum(1 for r in records if r["status"] == "ok"),
        "timed_out": timed_out,
        "skipped_global_budget": skipped,
        "errors": errors,
        "total_wall_seconds": total_wall,
        "per_run_timeout_seconds": per_run_timeout,
        "global_budget_seconds": global_budget,
        "max_workers": max_workers,
        "records": records,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    log_name = "run_log_seq.json" if series_filter == {"seq_0.005"} else "run_log.json"
    (work_dir / log_name).write_text(json.dumps(run_log, indent=2), encoding="utf-8")
    return run_log


def _summarize_hist(hist: Counter[int], value_weight: bool = True) -> dict[str, Any]:
    """Exact summary statistics from a discrete frequency table ``{length: count}``."""
    total_bursts = sum(hist.values())
    if total_bursts == 0:
        return {
            "bursts": 0,
            "total_events": 0,
            "mean": None,
            "std": None,
            "median": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "share_events_in_ge10": None,
            "share_bursts_ge10": None,
            "event_share_buckets": {},
        }

    items = sorted(hist.items())
    vals = np.array([k for k, _ in items], dtype=np.float64)
    cnts = np.array([v for _, v in items], dtype=np.int64)
    total_events = int(np.sum(vals * cnts))
    mean = float(total_events / total_bursts)
    var = float(np.sum(cnts * (vals - mean) ** 2) / total_bursts)
    std = float(np.sqrt(var))

    cum = np.cumsum(cnts)

    def _quantile(q: float) -> float:
        pos = q * (total_bursts - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        v_lo = float(vals[int(np.searchsorted(cum, lo + 1, side="left"))])
        v_hi = float(vals[int(np.searchsorted(cum, hi + 1, side="left"))])
        return v_lo + (pos - lo) * (v_hi - v_lo)

    events_ge10 = int(sum(k * v for k, v in items if k >= 10))
    bursts_ge10 = int(sum(v for k, v in items if k >= 10))

    buckets = {
        "1": sum(k * v for k, v in items if k == 1),
        "2-4": sum(k * v for k, v in items if 2 <= k <= 4),
        "5-9": sum(k * v for k, v in items if 5 <= k <= 9),
        "10+": sum(k * v for k, v in items if k >= 10),
    }
    if value_weight and total_events > 0:
        event_share_buckets = {k: float(v / total_events) for k, v in buckets.items()}
        share_events_ge10 = float(events_ge10 / total_events)
    else:
        event_share_buckets = {k: 0.0 for k in buckets}
        share_events_ge10 = 0.0

    return {
        "bursts": int(total_bursts),
        "total_events": total_events,
        "mean": mean,
        "std": std,
        "median": _quantile(0.50),
        "p90": _quantile(0.90),
        "p95": _quantile(0.95),
        "p99": _quantile(0.99),
        "max": int(items[-1][0]),
        "share_events_in_ge10": share_events_ge10,
        "share_bursts_ge10": float(bursts_ge10 / total_bursts),
        "event_share_buckets": event_share_buckets,
    }


def _extract_our_json_comparison(project_results_dir: Path) -> dict[str, Any]:
    """Read comparison numbers directly from finished project JSONs (no recomputation)."""
    s4 = json.loads((project_results_dir / "stage4_baseline.json").read_text(encoding="utf-8"))
    s5b = json.loads((project_results_dir / "stage5_bursts.json").read_text(encoding="utf-8"))

    stage4_out: dict[str, Any] = {}
    for comp in MAIN_COMPOSITIONS:
        c = s4["compositions"][comp]
        first20 = c["aggregation"]["authors_first_runs"]
        all100 = c["aggregation"]["grids"]["authors"]["authors"]["peaks"]
        stage4_out[comp] = {
            "swaps_mean": c["sorting"]["swaps"]["mean"],
            "swaps_std": c["sorting"]["swaps"]["std"],
            "authors_first_20": {
                "runs": first20["runs"],
                "peak": first20["peaks"]["peak"],
                "peak_percent": first20["peaks"]["peak_percent"],
                "std_at_peak": None,
                "mean_frame_max": first20["peaks"]["mean_frame_max"],
                "mean_frame_max_std": None,
            },
            "authors_all_100": {
                "runs": c["sorting"]["runs"],
                "peak": all100["peak"],
                "peak_percent": all100["peak_percent"],
                "std_at_peak": None,
                "mean_frame_max": all100["mean_frame_max"],
                "mean_frame_max_std": None,
            },
        }

    stage5_bursts_out: dict[str, Any] = {}
    for comp in MAIN_COMPOSITIONS:
        stage5_bursts_out[comp] = {}
        for bl in ("1", "5", "20", "100", "inf"):
            key = f"{comp}@{bl}"
            if key not in s5b["setups"]:
                continue
            setup = s5b["setups"][key]
            first20 = setup["aggregation"]["authors_first_runs"]
            all100 = setup["aggregation"]["grids"]["authors"]["authors"]["peaks"]
            bursts_summary = {}
            for _, binfo in setup["bursts"].items():
                bursts_summary[binfo["algotype"]] = {
                    "mean_attempts": binfo["mean_attempts"],
                    "mean_swaps": binfo["mean_swaps"],
                    "mean_swaps_when_swapping": binfo["mean_swaps_when_swapping"],
                    "max_swaps": binfo["max_swaps"],
                    "with_swap_share": binfo["with_swap_share"],
                    "swap_share_by_burst_size": binfo["swap_share_by_burst_size"],
                }
            stage5_bursts_out[comp][bl] = {
                "swaps_mean": setup["sorting"]["swaps"]["mean"],
                "swaps_std": setup["sorting"]["swaps"]["std"],
                "authors_first_20": {
                    "runs": first20["runs"],
                    "peak": first20["peaks"]["peak"],
                    "peak_percent": first20["peaks"]["peak_percent"],
                    "std_at_peak": None,
                    "mean_frame_max": first20["peaks"]["mean_frame_max"],
                    "mean_frame_max_std": None,
                },
                "authors_all_100": {
                    "runs": setup["sorting"]["runs"],
                    "peak": all100["peak"],
                    "peak_percent": all100["peak_percent"],
                    "std_at_peak": None,
                    "mean_frame_max": all100["mean_frame_max"],
                    "mean_frame_max_std": None,
                },
                "bursts_by_algotype": bursts_summary,
            }

    return {
        "note": (
            "Extracted directly from results/stage4_baseline.json and "
            "results/stage5_bursts.json without recomputation. Fields marked null "
            "(std_at_peak, mean_frame_max_std) are not stored in those JSONs."
        ),
        "stage4_baseline": stage4_out,
        "stage5_bursts": stage5_bursts_out,
    }


def analyze_all(
    authors_repo: Path,
    work_dir: Path,
    project_results_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Compute summary JSON from raw outputs using the authors' own analysis functions."""
    t_an0 = time.perf_counter()
    raw_dir = work_dir / "raw"
    authors_mod = _load_authors_analysis_module(authors_repo)
    specs = _series_specs()

    run_log_path = work_dir / "run_log.json"
    run_log = json.loads(run_log_path.read_text(encoding="utf-8")) if run_log_path.is_file() else None
    run_log_seq_path = work_dir / "run_log_seq.json"
    run_log_seq = (
        json.loads(run_log_seq_path.read_text(encoding="utf-8"))
        if run_log_seq_path.is_file()
        else None
    )
    verify_path = work_dir / "verify.json"
    verification = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.is_file() else None

    series_results: dict[str, Any] = {}

    for spec in specs:
        sname = spec["name"]
        series_out: dict[str, Any] = {
            "switch_interval": spec["switch_interval"],
            "execution": spec.get("execution", "parallel_10"),
            "planned_seeds": spec["seeds"],
            "compositions": {},
        }
        for comp in spec["compositions"]:
            comp_dir = raw_dir / sname / _comp_dirname(comp)
            metas: list[dict[str, Any]] = []
            exps: list[np.ndarray] = []
            missing_seeds: list[int] = []
            for seed in spec["seeds"]:
                mpath = comp_dir / f"exp_{seed}_meta.json"
                npath = comp_dir / f"exp_{seed}.npy"
                if mpath.is_file() and npath.is_file():
                    meta = json.loads(mpath.read_text(encoding="utf-8"))
                    if meta["invariants"]["is_sorted_ok"] and meta["invariants"]["counts_match"]:
                        metas.append(meta)
                        exps.append(np.load(npath))
                    else:
                        missing_seeds.append(seed)
                else:
                    missing_seeds.append(seed)

            if not metas:
                series_out["compositions"][comp] = {
                    "runs_completed": 0,
                    "missing_or_failed_seeds": missing_seeds,
                }
                continue

            lock_acq_by_type: dict[str, Counter[int]] = {}
            lock_swp_by_type: dict[str, Counter[int]] = {}
            lock_swp_pos_by_type: dict[str, Counter[int]] = {}
            swap_burst_by_type: dict[str, Counter[int]] = {}

            lock_acq_all: Counter[int] = Counter()
            lock_swp_all: Counter[int] = Counter()
            lock_swp_pos_all: Counter[int] = Counter()
            swap_burst_all: Counter[int] = Counter()

            for meta in metas:
                for ctype, d in meta["lock_burst_acquires_by_type"].items():
                    c = lock_acq_by_type.setdefault(ctype, Counter())
                    for k_str, v in d.items():
                        k = int(k_str)
                        c[k] += v
                        lock_acq_all[k] += v
                for ctype, d in meta["lock_burst_swaps_by_type"].items():
                    c = lock_swp_by_type.setdefault(ctype, Counter())
                    cp = lock_swp_pos_by_type.setdefault(ctype, Counter())
                    for k_str, v in d.items():
                        k = int(k_str)
                        c[k] += v
                        lock_swp_all[k] += v
                        if k > 0:
                            cp[k] += v
                            lock_swp_pos_all[k] += v
                for ctype, d in meta["swap_bursts_by_type"].items():
                    c = swap_burst_by_type.setdefault(ctype, Counter())
                    for k_str, v in d.items():
                        k = int(k_str)
                        c[k] += v
                        swap_burst_all[k] += v

            bursts_section = {
                "lock_acquisitions": {
                    "overall": _summarize_hist(lock_acq_all, value_weight=True),
                    "by_type": {
                        t: _summarize_hist(c, value_weight=True)
                        for t, c in sorted(lock_acq_by_type.items())
                    },
                },
                "lock_burst_swaps_all": {
                    "overall": _summarize_hist(lock_swp_all, value_weight=True),
                    "by_type": {
                        t: _summarize_hist(c, value_weight=True)
                        for t, c in sorted(lock_swp_by_type.items())
                    },
                },
                "lock_burst_swaps_positive_only": {
                    "overall": _summarize_hist(lock_swp_pos_all, value_weight=True),
                    "by_type": {
                        t: _summarize_hist(c, value_weight=True)
                        for t, c in sorted(lock_swp_pos_by_type.items())
                    },
                },
                "consecutive_swap_bursts": {
                    "overall": _summarize_hist(swap_burst_all, value_weight=True),
                    "by_type": {
                        t: _summarize_hist(c, value_weight=True)
                        for t, c in sorted(swap_burst_by_type.items())
                    },
                },
            }

            swaps_list = [m["invariants"]["swap_count"] for m in metas]
            elapsed_list = [m["elapsed_seconds"] for m in metas]
            rss_list = [m["peak_rss_kb"] for m in metas]
            non_cell_list = [m["invariants"]["non_cell_lock_acquires"] for m in metas]
            retries_total = sum(m["invariants"]["unlocked_is_sorted_retries"] for m in metas)

            avg_curve, std_up, _ = authors_mod.get_average_aggregation_array(exps)
            peak_val = float(max(avg_curve))
            peak_idx = int(avg_curve.index(peak_val))
            std_at_peak = float(std_up[peak_idx] - peak_val)

            frame_maxes = [float(authors_mod.get_max_aggregation_value(m)) for m in exps]
            first_step_vals = [float(authors_mod.get_aggregation_value_avg(m[0])) for m in exps]
            last_step_vals = [float(authors_mod.get_aggregation_value_avg(m[-1])) for m in exps]

            first_10: dict[str, Any] | None = None
            if len(exps) > 10:
                avg10, up10, _ = authors_mod.get_average_aggregation_array(exps[:10])
                pk10 = float(max(avg10))
                idx10 = int(avg10.index(pk10))
                sd10 = float(up10[idx10] - pk10)
                first_10 = {
                    "runs": 10,
                    "seeds": [m["seed"] for m in metas[:10]],
                    "swaps_mean": float(np.mean(swaps_list[:10])),
                    "swaps_std": float(np.std(swaps_list[:10])),
                    "mean_curve_peak": pk10,
                    "mean_curve_peak_std": sd10,
                    "mean_curve_peak_percent": idx10,
                    "mean_frame_max": float(np.mean(frame_maxes[:10])),
                    "mean_frame_max_std": float(np.std(frame_maxes[:10])),
                }

            series_out["compositions"][comp] = {
                "runs_completed": len(metas),
                "seeds_completed": [m["seed"] for m in metas],
                "missing_or_failed_seeds": missing_seeds,
                "all_invariants_ok": all(
                    m["invariants"]["is_sorted_ok"]
                    and m["invariants"]["counts_match"]
                    and m["invariants"]["two_labels_50_50"]
                    for m in metas
                ),
                "unlocked_is_sorted_retries_total": int(retries_total),
                "non_cell_lock_acquires_mean": float(np.mean(non_cell_list)),
                "timing_and_memory": {
                    "run_elapsed_mean_s": float(np.mean(elapsed_list)),
                    "run_elapsed_std_s": float(np.std(elapsed_list)),
                    "run_elapsed_min_s": float(np.min(elapsed_list)),
                    "run_elapsed_max_s": float(np.max(elapsed_list)),
                    "worker_peak_rss_max_mb": float(np.max(rss_list) / 1024.0),
                    "worker_peak_rss_mean_mb": float(np.mean(rss_list) / 1024.0),
                },
                "swaps": {
                    "mean": float(np.mean(swaps_list)),
                    "std": float(np.std(swaps_list)),
                    "std_ddof1": float(np.std(swaps_list, ddof=1)) if len(swaps_list) > 1 else 0.0,
                    "median": float(np.median(swaps_list)),
                    "min": int(np.min(swaps_list)),
                    "max": int(np.max(swaps_list)),
                    "per_run": swaps_list,
                },
                "authors_peaks": {
                    "mean_curve_peak": peak_val,
                    "mean_curve_peak_std": std_at_peak,
                    "mean_curve_peak_percent": peak_idx,
                    "mean_curve": [float(x) for x in avg_curve],
                    "mean_frame_max": float(np.mean(frame_maxes)),
                    "mean_frame_max_std": float(np.std(frame_maxes)),
                    "mean_frame_max_std_ddof1": (
                        float(np.std(frame_maxes, ddof=1)) if len(frame_maxes) > 1 else 0.0
                    ),
                    "frame_max_per_run": frame_maxes,
                    "first_step_mean": float(np.mean(first_step_vals)),
                    "last_step_mean": float(np.mean(last_step_vals)),
                },
                "first_10": first_10,
                "thread_bursts": bursts_section,
            }
            print(
                f"[analyze] {sname} {comp} (n={len(metas)}): "
                f"swaps={np.mean(swaps_list):.1f}±{np.std(swaps_list):.1f}, "
                f"curve_peak={peak_val:.4f}±{std_at_peak:.4f}@{peak_idx}%, "
                f"frame_max={np.mean(frame_maxes):.4f}±{np.std(frame_maxes):.4f}",
                flush=True,
            )

        series_results[sname] = series_out

    results: dict[str, Any] = {
        "task": "authors_code_run",
        "authors_repo": {
            "url": AUTHORS_REPO_URL,
            "commit": AUTHORS_REPO_COMMIT,
        },
        "reproducibility_note": (
            "random.seed(seed) fixes the initial array layout and cell-type assignment "
            "(for mixes via create_cell_groups_based_on_value_list and for controls via "
            "a 50/50 label shuffle). Thread execution order is controlled by the CPython "
            "GIL and OS thread scheduler and is inherently non-deterministic."
        ),
        "environment": _get_environment(),
        "paper_reference": PAPER,
        "verification": verification,
        "run_summary": (
            {k: v for k, v in run_log.items() if k != "records"} if run_log is not None else None
        ),
        "run_summary_sequential": (
            {k: v for k, v in run_log_seq.items() if k != "records"}
            if run_log_seq is not None
            else None
        ),
        "series": series_results,
        "our_project_comparison": _extract_our_json_comparison(project_results_dir),
        "analysis_seconds": time.perf_counter() - t_an0,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run and analyze the authors' unmodified multithreaded code."
    )
    parser.add_argument(
        "--authors-repo",
        required=True,
        help="Path to local checkout of Zhangtaining/cell_research (commit 1fd2bd5).",
    )
    parser.add_argument(
        "--work-dir",
        default="/tmp/authors_code_work",
        help="Directory for temporary raw .npy snapshots and run logs (default: /tmp/authors_code_work).",
    )
    parser.add_argument(
        "--project-results",
        default=str(PROJECT_ROOT / "results"),
        help="Directory with stage4_baseline.json and stage5_bursts.json.",
    )
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "results" / "authors_code_run.json"),
        help="Output path for the aggregated summary JSON.",
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--quick-verify", action="store_true", help="Verify on B+S and B|B only.")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--run-seq", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--per-run-timeout", type=float, default=120.0)
    parser.add_argument("--global-budget", type=float, default=1200.0)
    args = parser.parse_args()

    authors_repo = Path(args.authors_repo)
    work_dir = Path(args.work_dir)

    if args.verify or args.quick_verify:
        run_verification(authors_repo, work_dir, quick=args.quick_verify)
    if args.run:
        run_all_series(
            authors_repo,
            work_dir,
            max_workers=args.workers,
            per_run_timeout=args.per_run_timeout,
            global_budget=args.global_budget,
        )
    if args.run_seq:
        run_all_series(
            authors_repo,
            work_dir,
            max_workers=1,
            per_run_timeout=args.per_run_timeout,
            global_budget=args.global_budget,
            series_filter={"seq_0.005"},
        )
    if args.analyze:
        analyze_all(
            authors_repo=authors_repo,
            work_dir=work_dir,
            project_results_dir=Path(args.project_results),
            out_json=Path(args.out),
        )


if __name__ == "__main__":
    main()
