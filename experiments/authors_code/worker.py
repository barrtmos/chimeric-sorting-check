"""Single-run isolated worker for running the authors' multithreaded code unmodified.

Imports modules directly from the external checkout passed via ``--authors-repo``
(``Zhangtaining/cell_research``, commit ``1fd2bd5``) without editing any file there.
Replaces the shared ``threading.Lock`` with a lightweight RLE-tracking lock wrapper
and monkey-patches ``MultiThreadCell.swap`` at runtime to record which cell initiated
each swap. Saves raw ``cell_types`` snapshots as ``exp_{seed}.npy`` and compact
lossless burst/invariant metadata as ``exp_{seed}_meta.json`` inside ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import threading
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any


def _ensure_tkinter_stub() -> bool:
    """Install a minimal stub for ``tkinter`` if it is absent in this Python build."""
    try:
        import tkinter  # noqa: F401
        return False
    except ImportError:
        stub = types.ModuleType("tkinter")
        stub.__all__ = []  # for `from tkinter import *`
        sys.modules["tkinter"] = stub
        return True


class TrackingLock:
    """Thin wrapper around ``threading.Lock`` that RLE-compresses lock bursts.

    Each lock burst is recorded as ``(cell_idx, acquisitions_in_burst, swaps_in_burst)``
    so millions of ``move()`` calls compress into a compact sequence with minimal
    overhead and zero changes to lock semantics.
    """

    __slots__ = (
        "_lock",
        "_active",
        "_tid_to_idx",
        "_cur_tid",
        "_cur_idx",
        "_cur_acquires",
        "_cur_swaps",
        "_non_cell_acquires",
        "_burst_cells",
        "_burst_acquires",
        "_burst_swaps",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._tid_to_idx: dict[int, int] = {}
        self._cur_tid: int | None = None
        self._cur_idx: int = -1
        self._cur_acquires: int = 0
        self._cur_swaps: int = 0
        self._non_cell_acquires: int = 0
        self._burst_cells: list[int] = []
        self._burst_acquires: list[int] = []
        self._burst_swaps: list[int] = []

    def register_cells(self, cells: list[Any]) -> None:
        self._tid_to_idx = {c.ident: c._track_idx for c in cells if c.ident is not None}

    def start_tracking(self) -> None:
        self._active = True

    def stop_tracking(self) -> None:
        if self._cur_idx >= 0:
            self._burst_cells.append(self._cur_idx)
            self._burst_acquires.append(self._cur_acquires)
            self._burst_swaps.append(self._cur_swaps)
            self._cur_tid = None
            self._cur_idx = -1
            self._cur_acquires = 0
            self._cur_swaps = 0
        self._active = False

    def record_swap(self) -> None:
        if self._active and self._cur_idx >= 0:
            self._cur_swaps += 1

    def acquire(self, *args: Any, **kwargs: Any) -> bool:
        acquired = self._lock.acquire(*args, **kwargs)
        if acquired and self._active:
            tid = threading.get_ident()
            if tid == self._cur_tid:
                self._cur_acquires += 1
            else:
                if self._cur_idx >= 0:
                    self._burst_cells.append(self._cur_idx)
                    self._burst_acquires.append(self._cur_acquires)
                    self._burst_swaps.append(self._cur_swaps)
                idx = self._tid_to_idx.get(tid, -1)
                if idx >= 0:
                    self._cur_tid = tid
                    self._cur_idx = idx
                    self._cur_acquires = 1
                    self._cur_swaps = 0
                else:
                    self._cur_tid = None
                    self._cur_idx = -1
                    self._cur_acquires = 0
                    self._cur_swaps = 0
                    self._non_cell_acquires += 1
        return acquired

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: Any) -> None:
        self.release()


def _create_control_cells(
    composition: str,
    value_list: list[int],
    thread_lock: Any,
    status_probe: Any,
    BubbleSortCell: Any,
    InsertionSortCell: Any,
    SelectionSortCell: Any,
    CellGroup: Any,
    GroupStatus: Any,
) -> tuple[list[Any], list[Any]]:
    """Build a 50/50 same-rule control using the authors' ``label`` parameter.

    Half the cells keep ``label=0`` (so ``take_snapshot`` writes the class code:
    0=Bubble, 1=Selection, 2=Insertion) and half get ``label=10`` (distinct from
    all class codes 0, 1, 2). Mirrors ``create_cell_groups_based_on_value_list``.
    """
    cls_map = {
        "B|B": BubbleSortCell,
        "I|I": InsertionSortCell,
        "S|S": SelectionSortCell,
    }
    cell_cls = cls_map[composition]
    n = len(value_list)
    half = n // 2
    labels = [0] * half + [10] * (n - half)
    random.shuffle(labels)

    left_boundary = (0, 1)
    right_boundary = (n - 1, 1)
    cells: list[Any] = []
    for i in range(n):
        cell = cell_cls(
            i + 1,
            value_list[i],
            thread_lock,
            (i, 1),
            cells,
            left_boundary,
            right_boundary,
            status_probe,
            disable_visualization=True,
            label=labels[i],
        )
        random.randint(100000, 200000000)
        random.randint(100000, 200000000)
        cells.append(cell)

    period = 1000000000
    start_count_down = 1000000000
    cell_group = CellGroup(
        cells,
        cells,
        0,
        left_boundary,
        right_boundary,
        GroupStatus.ACTIVE,
        thread_lock,
        start_count_down,
        period,
    )
    for cell in cells:
        cell.group = cell_group
    return cells, [cell_group]


def _rle_swap_bursts(
    swap_initiators: list[int], cell_types_by_idx: list[str]
) -> dict[str, dict[str, int]]:
    """Compute lossless frequency tables of consecutive-swap burst lengths per cell type."""
    counters: dict[str, Counter[int]] = {}
    if not swap_initiators:
        return {}
    cur = swap_initiators[0]
    run_len = 1
    for idx in swap_initiators[1:]:
        if idx == cur:
            run_len += 1
        else:
            ctype = cell_types_by_idx[cur]
            if ctype not in counters:
                counters[ctype] = Counter()
            counters[ctype][run_len] += 1
            cur = idx
            run_len = 1
    ctype = cell_types_by_idx[cur]
    if ctype not in counters:
        counters[ctype] = Counter()
    counters[ctype][run_len] += 1
    return {t: {str(k): int(v) for k, v in sorted(c.items())} for t, c in sorted(counters.items())}


def _lock_burst_hists(
    burst_cells: list[int],
    burst_acquires: list[int],
    burst_swaps: list[int],
    cell_types_by_idx: list[str],
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Compute lossless frequency tables of lock-acquisition and lock-swap burst lengths."""
    acq_counters: dict[str, Counter[int]] = {}
    swp_counters: dict[str, Counter[int]] = {}
    for idx, acq, swp in zip(burst_cells, burst_acquires, burst_swaps):
        ctype = cell_types_by_idx[idx]
        if ctype not in acq_counters:
            acq_counters[ctype] = Counter()
            swp_counters[ctype] = Counter()
        acq_counters[ctype][acq] += 1
        swp_counters[ctype][swp] += 1
    acq_out = {
        t: {str(k): int(v) for k, v in sorted(c.items())} for t, c in sorted(acq_counters.items())
    }
    swp_out = {
        t: {str(k): int(v) for k, v in sorted(c.items())} for t, c in sorted(swp_counters.items())
    }
    return acq_out, swp_out


def run_single(
    authors_repo: Path,
    composition: str,
    seed: int,
    switch_interval: float,
    out_dir: Path,
    plain: bool = False,
) -> dict[str, Any]:
    authors_repo = authors_repo.resolve()
    if not (authors_repo / "multithread_sorting_cell_aggregation_analysis.py").is_file():
        raise FileNotFoundError(
            f"Authors' repo not found or incomplete at {authors_repo}: "
            "expected multithread_sorting_cell_aggregation_analysis.py"
        )

    tkinter_stubbed = _ensure_tkinter_stub()
    sys.path.insert(0, str(authors_repo))

    import numpy as np
    import multithread_sorting_cell_aggregation_analysis as author_main
    from modules.multithread.BubbleSortCell import BubbleSortCell
    from modules.multithread.CellGroup import CellGroup, GroupStatus
    from modules.multithread.InsertionSortCell import InsertionSortCell
    from modules.multithread.MultiThreadCell import MultiThreadCell
    from modules.multithread.SelectionSortCell import SelectionSortCell
    from modules.multithread.StatusProbe import StatusProbe

    sys.setswitchinterval(switch_interval)
    actual_switch_interval = sys.getswitchinterval()

    random.seed(seed)
    value_list = list(range(100))
    random.shuffle(value_list)

    status_probe = StatusProbe()
    tracking_lock: Any = threading.Lock() if plain else TrackingLock()

    swap_initiators: list[int] = []
    orig_swap = MultiThreadCell.swap

    if not plain:
        def tracked_swap(self: Any, target_position: Any, skip_stats: bool = False) -> None:
            before = self.status_probe.swap_count
            orig_swap(self, target_position, skip_stats=skip_stats)
            if self.status_probe.swap_count > before:
                swap_initiators.append(self._track_idx)
                tracking_lock.record_swap()

        MultiThreadCell.swap = tracked_swap  # type: ignore[method-assign]

    mix_flags = {
        "B+S": (True, True, False),
        "B+I": (True, False, True),
        "I+S": (False, True, True),
    }

    if composition in mix_flags:
        gen_b, gen_s, gen_i = mix_flags[composition]
        cells, cell_groups = author_main.create_cell_groups_based_on_value_list(
            value_list,
            tracking_lock,
            status_probe,
            50,
            gen_b,
            gen_s,
            gen_i,
        )
    elif composition in ("B|B", "I|I", "S|S"):
        cells, cell_groups = _create_control_cells(
            composition,
            value_list,
            tracking_lock,
            status_probe,
            BubbleSortCell,
            InsertionSortCell,
            SelectionSortCell,
            CellGroup,
            GroupStatus,
        )
    else:
        raise ValueError(f"Unknown composition: {composition}")

    cell_types_by_idx: list[str] = []
    for idx, cell in enumerate(cells):
        cell._track_idx = idx
        cell_types_by_idx.append(cell.cell_type)

    _, init_ct_snapshot = cells[0].take_snapshot()
    start_label_counts = dict(sorted(Counter(int(row[1]) for row in init_ct_snapshot).items()))

    unlocked_retries = 0
    try:
        tracking_lock.acquire()
        author_main.activate(cells, cell_groups)
        if not plain:
            tracking_lock.register_cells(cells)
            tracking_lock.start_tracking()
        t0 = time.perf_counter()
        tracking_lock.release()

        while not author_main.is_sorted(cells):
            time.sleep(0.0001)

        tracking_lock.acquire()
        while not author_main.is_sorted(cells):
            unlocked_retries += 1
            tracking_lock.release()
            time.sleep(0.0001)
            tracking_lock.acquire()
        t1 = time.perf_counter()
        if not plain:
            tracking_lock.stop_tracking()
        author_main.kill_all_thread(cells, cell_groups)
        tracking_lock.release()
    finally:
        if not plain:
            MultiThreadCell.swap = orig_swap  # type: ignore[method-assign]

    for c in cells:
        c.join(timeout=2.0)
    for g in cell_groups:
        g.join(timeout=2.0)

    elapsed = t1 - t0
    final_values = [c.value for c in cells]
    is_sorted_ok = bool(author_main.is_sorted(cells)) and (final_values == list(range(100)))
    _, end_ct_snapshot = cells[0].take_snapshot()
    end_label_counts = dict(sorted(Counter(int(row[1]) for row in end_ct_snapshot).items()))

    out_dir.mkdir(parents=True, exist_ok=True)
    ct_arr = np.asarray(status_probe.cell_types, dtype=np.int16)
    npy_path = out_dir / f"exp_{seed}.npy"
    np.save(npy_path, ct_arr)

    first_snap_labels = (
        dict(sorted(Counter(int(x) for x in ct_arr[0, :, 1]).items())) if len(ct_arr) else {}
    )
    last_snap_labels = (
        dict(sorted(Counter(int(x) for x in ct_arr[-1, :, 1]).items())) if len(ct_arr) else {}
    )

    if not plain:
        lock_acq_hists, lock_swp_hists = _lock_burst_hists(
            tracking_lock._burst_cells,
            tracking_lock._burst_acquires,
            tracking_lock._burst_swaps,
            cell_types_by_idx,
        )
        swap_burst_hists = _rle_swap_bursts(swap_initiators, cell_types_by_idx)
        non_cell_acquires = int(tracking_lock._non_cell_acquires)
        total_lock_acquires = int(sum(tracking_lock._burst_acquires))
        total_lock_swaps = int(sum(tracking_lock._burst_swaps))
        n_swap_initiators = len(swap_initiators)
    else:
        lock_acq_hists = {}
        lock_swp_hists = {}
        swap_burst_hists = {}
        non_cell_acquires = 0
        total_lock_acquires = 0
        total_lock_swaps = 0
        n_swap_initiators = 0

    peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    meta: dict[str, Any] = {
        "composition": composition,
        "seed": seed,
        "switch_interval": actual_switch_interval,
        "plain_mode": plain,
        "tkinter_stubbed": tkinter_stubbed,
        "elapsed_seconds": elapsed,
        "peak_rss_kb": peak_rss_kb,
        "invariants": {
            "is_sorted_ok": is_sorted_ok,
            "swap_count": int(status_probe.swap_count),
            "compare_and_swap_count": int(status_probe.compare_and_swap_count),
            "n_cell_type_snapshots": len(status_probe.cell_types),
            "n_sorting_step_snapshots": len(status_probe.sorting_steps),
            "n_swap_initiators": n_swap_initiators,
            "total_lock_acquires": total_lock_acquires,
            "total_lock_swaps": total_lock_swaps,
            "non_cell_lock_acquires": non_cell_acquires,
            "unlocked_is_sorted_retries": unlocked_retries,
            "start_label_counts": start_label_counts,
            "end_label_counts": end_label_counts,
            "first_snap_labels": first_snap_labels,
            "last_snap_labels": last_snap_labels,
            "counts_match": (
                int(status_probe.swap_count)
                == len(status_probe.cell_types)
                == len(status_probe.sorting_steps)
                and (plain or int(status_probe.swap_count) == n_swap_initiators == total_lock_swaps)
            ),
            "two_labels_50_50": (
                len(start_label_counts) == 2
                and set(start_label_counts.values()) == {50}
                and first_snap_labels == start_label_counts
                and last_snap_labels == start_label_counts
            ),
        },
        "lock_burst_acquires_by_type": lock_acq_hists,
        "lock_burst_swaps_by_type": lock_swp_hists,
        "swap_bursts_by_type": swap_burst_hists,
    }

    meta_path = out_dir / f"exp_{seed}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one isolated sorting experiment using the authors' unmodified code."
    )
    parser.add_argument("--authors-repo", required=True, help="Path to Zhangtaining/cell_research checkout")
    parser.add_argument("--composition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--switch-interval", type=float, default=0.005)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()

    meta = run_single(
        authors_repo=Path(args.authors_repo),
        composition=args.composition,
        seed=args.seed,
        switch_interval=args.switch_interval,
        out_dir=Path(args.out_dir),
        plain=args.plain,
    )
    print(
        json.dumps(
            {
                "composition": meta["composition"],
                "seed": meta["seed"],
                "switch_interval": meta["switch_interval"],
                "elapsed_seconds": round(meta["elapsed_seconds"], 3),
                "swaps": meta["invariants"]["swap_count"],
                "counts_match": meta["invariants"]["counts_match"],
                "is_sorted_ok": meta["invariants"]["is_sorted_ok"],
                "two_labels_50_50": meta["invariants"]["two_labels_50_50"],
                "peak_rss_kb": meta["peak_rss_kb"],
            }
        )
    )


if __name__ == "__main__":
    main()
