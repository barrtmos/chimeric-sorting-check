> 🌐 **English** | [Русский](REPORT.ru.md)

# Independent Check of Chimeric Sorting Arrays: Technical Report

An independent, fully deterministic verification of the second part of Taining Zhang, Adam Goldstein, and Michael Levin, *"Classical Sorting Algorithms as a Model of Morphogenesis"* ([arXiv:2401.05375v1](https://arxiv.org/abs/2401.05375v1) — all page numbers below refer to v1; published in *Adaptive Behavior* 2025) — **chimeric arrays** (pp. 12–15, Figs. 8–9).

Every numerical value reported for our experiments comes directly from the six JSON output files in [`results/`](results/stage4_baseline.json): five produced by our deterministic engine (`SplitMix64`; Python `3.12.3`, NumPy `2.5.5`, Numba `0.68.1` are recorded in each JSON's `environment` block) plus [`results/authors_code_run.json`](results/authors_code_run.json) summarizing direct runs of the authors' unmodified multithreaded code (commit `1fd2bd5`, Linux, Python `3.12.3`). Matplotlib `3.11.2` and pytest `9.2.0` are pinned in [`requirements.txt`](requirements.txt). All figures are generated directly from those JSON files by [`experiments/make_figures.py`](experiments/make_figures.py) and cross-checked against both language versions of this report in [`tests/test_report.py`](tests/test_report.py).

> **Notation conventions used throughout this report:**
> - Algotypes: `B` = Bubble Sort, `I` = Insertion Sort, `S` = Selection Sort. `X+Y` denotes a chimeric mixture; `X|X` denotes a same-rule negative control with two (or three) distinct color labels.
> - Every aggregation value states its grid and ruler: **main** (`Grid.MAIN / PAIRS`, matching neighbor pairs divided by `N − 1`, Fig. 8C) or **authors'** (`Grid.AUTHORS / AUTHORS`, matching neighbor pairs divided by `N`, right-neighbor code). They differ by `~0.005–0.007` at `N = 100`.
> - Recoloring permutation `p = (k + 1) / (R + 1)` over `R = 1000` series cannot be smaller than `1/1001 ≈ 0.000999`. Whenever `k = 0`, we write **`p ≤ 0.001` (0 of 1000 series)**.

---

## 1. Executive Summary and Verdicts

Temporary same-algotype clustering during chimeric sorting **is real**: it reproduces cleanly in a deterministic single-step engine with zero threads, far above both same-rule controls (`X|X`) and label-recoloring controls (`p ≤ 0.001`, 0 of 1000 series) across all three rulers. However, the phenomenon does **not** require any hidden "kin attraction" or emergent self-recognition: our interventional checks trace both mid-sort clusters and persistent duplicate-value clusters to straightforward mechanical asymmetries of the rules and scheduling.

### 1.1 Verdicts on the Paper's Four Claims

| Paper claim | Verdict | Key evidence (from JSON) | Boundary / caveat |
|---|---|---|---|
| **1. Mixed arrays still sort; swap count lies between pure rules** (p. 13, Fig. 8B) | **Confirmed** | All `1000/1000` baseline runs (`stage4_baseline.json`) and `4000/4000` burst runs (`stage5_bursts.json`) reach `SORTED`. Single-step swaps: `B|B` & `I|I` = `2467.1`, `S|S` = `993.9`, `B+S` = `1727.2`, `I+S` = `1555.4`, `B+I` = `2467.1` (mixtures within 1.5% of paper). | Pure `S|S` takes 9% fewer swaps in single-step mode (`993.9` vs `1095.5`); under bursts it crosses `1095.5` between length `5` (`1064.3`) and `20` (`1175.8`). |
| **2. Same-algotype cells cluster mid-sort; no clustering in controls** (pp. 13–14, Fig. 8A) | **Effect confirmed; explanation is mechanical; control peaks in text are inflated** | Single-step peaks (`Grid.MAIN / PAIRS`): `B+S` `0.591 @ 33%`, `B+I` `0.618 @ 26%`, `I+S` `0.646 @ 23%`, `B+I+S` `0.523 @ 29%`; all `p ≤ 0.001` (0 of 1000 recolored series), bootstrap `Δ` vs controls `+0.078` to `+0.191`. Flat controls stay at `0.506–0.513` (`Grid.MAIN / PAIRS`). Direct runs of the authors' code on Linux (`Grid.AUTHORS / AUTHORS`, `n=20`) give `mean_curve_peak` `0.6275–0.6380` (`B+S` `0.6630` sequential) with flat controls `0.4925–0.5175`, and `mean_frame_max` `0.6660–0.6950` with `B\|B` `0.6060`. | Two mechanical drivers explain it without "attraction": spatial pumping by `S` (10 zones explain `94%` in `I+S`, `70%` in `B+S`, `54%` in `B+I+S`) and slow-pair sticking (`B\|B@5%` same-rule reaches `0.592`, matching `B+S`). On the authors' code, mixture peak heights agree with `mean_frame_max` (within `0.01–0.025`), while peak locations agree with `mean_curve_peak`; out of three control numbers in text (`0.61 / 0.65 / 0.57`), our single `B\|B` control gives one (`0.6060`, matching only `0.61`, leaving `0.65` and `0.57` unexplained). |
| **3. With duplicate values, clusters persist to finish as an unmasked "natural tendency"** (p. 14, Fig. 8D–E) | **Reproduces at 10×10, but caused by the equality rule, not "attraction"** | On `10×10` (`N = 100`, `Grid.AUTHORS / AUTHORS`, burst 1): final `B+S` = `0.676` (`0.646` at burst `∞`), `I+S` = `0.692` (`0.678` at `∞`) vs paper `0.65` and `0.70`; `B+I` returns to `0.497` (`Δ = 0.000`). On `10×20` (`N = 200`, code size): `0.762–0.771`. | Block composition explains `0–1%`; all excess is within-block ordering (`S` left `0.85 → 0.06`, `B`/`I` right `0.15 → 0.94`). Under fixed random tie-break (`C2`), final `PAIRS` collapses to `0.493`. Allowing `S` to swap equals (`C1`) sorts `0/600` runs. |
| **4. Opposing goals settle into a stable intermediate equilibrium** (p. 15, Fig. 9) | **Partially confirmed; strongly depends on pair and direction assignment** | By type (`15 000` swaps, burst 1): `I↑+S↓` truly freezes (`100%` `frozen`, `329` swaps), `B↑+I↓` mostly freezes (`82%`), but `S↑+B↓` hits the swap ceiling in `97%` of runs (`100%` at burst `∞`; at `50 000` swaps, still `97%` at burst 1 and `100%` at burst `∞`) with `3.8` cells still able to swap. | Macroscopic order and clustering plateau even in oscillating `S↑+B↓`, yet the flat tail in Fig. 9 is partly an artifact of `factor = 1.25` (repeating the final frame `21` of `101` times). Under random directions (`Block C`), directional dominance vanishes (`τ ≈ 0.000–0.007`) and final `PAIRS` collapses in `B+S` (`0.816 → 0.535`) and `B+I` (`0.672 → 0.515`). |

### 1.2 Verdicts on Our Seven Hypotheses

| Hypothesis | Verdict | Summary of findings |
|---|---|---|
| **H1. Burst scheduling (threads)** | **Partially confirmed directly on authors' code (Linux)** | Clustering already exists at `burst = 1`. Direct runs of the authors' code on Linux confirm that threads act in bursts closest to length `5` (`Bubble` `1.88–1.97` swaps/burst parallel, `2.27` sequential; `Insertion` `7.16–7.97` per lock burst, between `5` and `20`), agreeing with the paper's `S\|S` swaps (`1054.9–1093.2` depending on machine load vs `1095.5` and single-step `993.9`). However, `sys.setswitchinterval` (`0.0005–0.05`) barely changes Linux bursts (OS lock handoff dominates), CPU load shifts scheduling noticeably, and on `Grid.AUTHORS / AUTHORS` `mean_curve_peak` stays below the paper (`B+I` `0.610–0.629` vs `0.65`, `I+S` `0.638–0.651` vs `0.69`, `B+S` `0.6275–0.6630` on Linux vs `0.72`). |
| **H2. Mobility / stratification** | **Confirmed in refined two-mechanism form; literal "in-place" refuted** | Literal "already at final position vs not" (`Partition A`) explains only `0–1%` in mixes (`0–2%` for `final_prefix`). Instead, two mechanisms operate: (1) left-edge pumping by `S` (`Partition C`, 10 zones: `94%` in `I+S`, `70%` in `B+S`, `54%` in `B+I+S`) and (2) local sticking of slow pairs (`B|B@5%` same-rule reaches `0.592`, `p ≤ 0.001`, explaining `B+I` where zones explain only `18%`). |
| **H3. Equality rule on duplicates** | **Fully confirmed** | `S` enters its final value block earlier (`45.4–54.5%` vs `49.8–63.6%`) and occupies the left side; `B`/`I` never swap past an equal cell and pile up on the right. Replacing `>=` with `>` (`C1`) breaks sorting (`0/600` sorted); fixed tie-break (`C2`) eliminates final clustering (`0.493`). |
| **H4. Peak & significance inflation** | **Confirmed for controls; real mix effect survives** | Taking mean individual maxima raises flat controls from `0.502–0.508` to `0.558–0.616` in our engine (`Grid.AUTHORS / AUTHORS`), and on the authors' own code (`n=20`) from `0.4925–0.5175` to `0.6060` (`B\|B`), `0.6090` (`S\|S`), and `0.5465` (`I\|I`). Out of the paper's three control numbers (`0.61 / 0.65 / 0.57`), our single `B\|B` control gives one (`0.6060`), matching only `0.61` while the other two remain unexplained; simultaneously, `mean_frame_max` on the authors' code brings mixes to `0.6950 / 0.6810 / 0.6660`, matching `0.72 / 0.69 / 0.65` within `0.01–0.025`. Under the honest peak-of-mean-curve metric and paired bootstrap / recoloring, all four mixes still exceed controls with `p ≤ 0.001`. |
| **H5. Ruler artifacts** | **Confirmed quantitatively; does not create the effect** | `PAIRS` (`/ (N−1)`) and `AUTHORS` (`/ N`) differ by a constant factor `(N−1)/N` (`0.005–0.007` at `N=100`). Literal `ALL_SAME` has a lower random level (`0.2475` vs `0.495` for 50/50) and still shows strong excess (`+0.113` to `+0.209`, `p ≤ 0.001`). |
| **H6. Selection backward moves** | **Refuted for ascending ↑; confirmed under opposing goals** | In ascending sorting without frozen cells, the invariant `0 ≤ pointer ≤ pos` with `values[j] ≤ cell.value` for all `j < pointer` holds in every reachable state ([`tests/test_cells.py`](tests/test_cells.py)); `swaps ≤ inversions` holds in `100%` of ascending runs. Under opposing goals, the invariant breaks: `S` makes reverse-side swaps (`272.6` of `5709` in `A:S↑+B↓@1`, `1320.5` of `3621` in `C:B+S@1`) and pointers run off the edge (`17.1` cells in `A:S↑+B↓@1`). |
| **H7. Opposing goals: ceiling & assignment** | **Confirmed** | `S↑+B↓` does not freeze (`97%` hit `15 000` swap limit at `burst=1`, `100%` at `burst=∞`, unchanged at `50 000`). Direction assignment controls both the order winner and clustering: random assignment (`Block C`) gives `τ ≈ 0` and collapses `B+S` and `B+I` clustering. |

---

## 2. Methodology, Rules, and Discrepancies with the Authors' Code

### 2.1 Deterministic Engine and Scheduling

All simulation code was written from scratch in Python ([`src/cells.py`](src/cells.py), [`src/engine.py`](src/engine.py), [`src/variants.py`](src/variants.py)) with bit-exact Numba twins ([`src/engine_fast.py`](src/engine_fast.py), [`src/aggregation_fast.py`](src/aggregation_fast.py), [`src/rng_fast.py`](src/rng_fast.py)) verified attempt-by-attempt against the Python references (`530` existing unit tests). All randomness comes from 64-bit `SplitMix64` ([`src/rng.py`](src/rng.py)) with explicit seeds recorded in every JSON file.

Cell rules reproduce the exact behavior of the authors' multithreaded classes (`BubbleSortCell`, `InsertionSortCell`, `SelectionSortCell`, commit `1fd2bd5` of `cell_research`, read-only audit):

- **Bubble (`B`):** picks left or right via a fair coin (`rand_bit()`); swaps if strictly out of order; an edge attempt is wasted without trying the other side.
- **Insertion (`I`):** non-local — checks that the entire prefix `0..pos−1` is non-decreasing (`<=`); if any inversion exists anywhere to its left, the attempt does nothing (`PREFIX_UNSORTED`). Otherwise swaps with `pos − 1` if strictly smaller.
- **Selection (`S`):** maintains a persistent `pointer` starting at `0` (or `N − 1` when reversed `↓`), never reset even when displaced by other cells. If `pointer == pos` or outside `[0, N−1]`, does nothing; if `cell.value >= cells[pointer].value`, advances `pointer` by `+1` (`−1` when `↓`); else swaps directly with `pointer`.
- **Labels vs rules:** a cell's color label is stored separately from its `rule` and is never read by any decision rule. Thus experiment `X+Y` and control `X|X` with the same `seed` start from the exact same initial permutation of values and labels.
- **Scheduling:** baseline single-step mode picks one cell uniformly at random (`rand_below(N)`) for one attempt. Burst mode (`run_seed_bursts`, [`src/variants.py`](src/variants.py)) models a thread holding the global lock: the chosen cell continues acting from its updated position while `can_act` holds and attempts in the burst `< burst_limit` (`1, 5, 20, 100`, and `10 000` for "to saturation", denoted `∞`). At `burst_limit = 1`, the run is bit-for-bit identical to the base engine.

### 2.2 Rulers, Grids, Controls, and Statistics

Implemented in [`src/aggregation.py`](src/aggregation.py) and [`src/stats.py`](src/stats.py):

- **Three aggregation rulers** (with exact random-assignment expectations `random_level` for any composition):
  1. **`PAIRS` (main, Fig. 8C):** matching adjacent pairs `/ (N − 1)`. Random level: `49/99 ≈ 0.4949` (`50/50`, `N = 100`), `16/49 ≈ 0.3265` (`33/33/33`, `N = 99`).
  2. **`AUTHORS` (authors' code):** matching adjacent pairs `/ N` (right-neighbor check; last cell always scores `0`). Random level: `49/100 = 0.490` (`50/50`), `32/99 ≈ 0.3232` (`33/33/33`). Differs from `PAIRS` only by `(N − 1)/N`, so it is not an independent confirmation.
  3. **`ALL_SAME` (Methods literal, p. 10):** share of cells whose existing immediate neighbors all share their label. Random level: `49/198 ≈ 0.2475` (`50/50`), `16/147 ≈ 0.1088` (`33/33/33`).
- **Two 101-point progress grids** (`0%, 1%, …, 100%` of swaps):
  - **`Grid.MAIN`:** frames `0..S` including the starting configuration, frame `floor(S · i / 100)` in exact integer arithmetic.
  - **`Grid.AUTHORS`:** post-swap snapshots `1..S` only, reproducing Python float indexing `int((S − 1) · min(i / 100, 1)) + 1` as in `get_step_at_pct` (undefined when `S = 0`).
- **Structural diagnostics:** same-color runs (maximal contiguous stretches of one label; exact identity `matching_pairs = N − R`), neighbor duration episodes (consecutive frames a pair `{u, v}` stays adjacent; swapping with each other does not break an episode), spatial 10-zone maps, stratified shuffling inside strata (`A` in-place, `B` sorted prefix, `B'` final prefix, `C` 10 zones), per-quarter movement anatomy, and equal-value block diagnostics.
- **Three peak indicators:** (1) `peak` — maximum of the 101-point mean curve (primary), (2) `mean_grid_max` — mean of per-run maxima across 101 grid points, (3) `mean_frame_max` — mean of per-run maxima across all frames. Always `peak ≤ mean_grid_max ≤ mean_frame_max`.
- **Two statistical controls:**
  - **Control 1 (same-rule `X|X` + paired bootstrap):** `10 000` resamples (`seed = 20240105`, 95% percentile CI) resampling whole paired runs by seed and re-searching both peaks in every resample.
  - **Control 2 (label recoloring):** `1 000` full recolored series (`seed = 1`, `Grid.MAIN`), keeping the exact recorded swap sequence while randomly redealing the initial multiset of labels. Reports both literal share `k / R` and permutation `p = (k + 1) / (R + 1)`.

### 2.3 Discrepancies Found Between the Paper and the Authors' Code

Our read-only audit of the authors' repository (`cell_research`, commit `1fd2bd5`) against [arXiv:2401.05375v1](https://arxiv.org/abs/2401.05375v1) documented six concrete discrepancies:

1. **Three inconsistent definitions of aggregation:** Methods (p. 10) define `ALL_SAME`; Figure 8C (pp. 33–34) illustrates `PAIRS` (e.g., `3/5 = 60%`); the analysis script (`cell_type_aggregation_analysis.py`) computes `AUTHORS` (`3/6 = 50%`, right-neighbor only, last cell always `0`).
2. **Contradictory negative controls and statistical test:** Fig. 8 caption (p. 34) states the negative control shows *"no significant deviation from 50% chance"*, whereas text (p. 13) reports three different control peaks — `0.61 ± 0.04` (`B+I`), `0.65 ± 0.05` (`B+S`), `0.57 ± 0.04` (`I+S`). Yet the plotting script uses a single `bubble_bubble` dataset for all pair mixes, never passes `label` anywhere to generate controls, averages only `20` experiment runs (`exp_0..exp_19`) against `100` control runs, and runs a t-test comparing frame `0` to the per-run all-frame maximum rather than experiment vs control.
3. **Missing starting frame and float rounding in `get_step_at_pct`:** snapshots are written only after swaps (no frame `0`), and `int((S − 1) * (i / 100))` produces `175` off-by-one downward shifts for `S − 1 < 3000` (e.g., at `29%`, `57%`, `58%` when `S − 1 = 100`).
4. **Triple-mix baseline and crash:** text (p. 14) claims initial aggregation was `0.5` *"in all cases"*, whereas for 3 equal algotypes the random level is `~0.323–0.327`. Moreover, the published script fails with `"unmatch cell number"` when dividing `100` cells into 3 equal groups, leaving the authors' triple-mix `N` unknown.
5. **Duplicates array size, folder mismatch, and internal text contradiction:** text (p. 14) describes `100` cells (`10 × 10`), whereas `prepare_sorting_list` in code creates `200` cells (`10 × 20`) and saves an `I+S` mix into a folder named `200_tests_bubble_selection_dup`. Text also states that duplicate final values (`0.65`, `0.70`) are *"higher than the highest Aggregation Values ... with non-duplicate values"*, even though the same page gives `0.72` for non-duplicate `B+S`.
6. **Opposing goals (`Fig. 9`):** `plot_dis_order` multiplies progress by `factor = 1.25` and clamps to `1.0`, duplicating the final snapshot across the last `21` of `101` points (~20% artificial plateau). The stop rule in code is `no_cells_should_move` or `15 000` swaps (not *"Sortedness stopped changing for several time steps"*, p. 13). The last script state runs `B↑+I↑` (no opposing goals), while folder names (`random_disorder`) and commented `random.choices(cells, k=50)` (sampling with replacement) conflict with by-type assignment in text (p. 15).

---

## 3. Experimental Results

### 3.1 Baseline Single-Step Series (Stage 4 — `stage4_baseline.json`)

- **Data:** [`results/stage4_baseline.json`](results/stage4_baseline.json) (`10` compositions × `100` seeds = `1000` runs; `invariants_ok = true`; `218.8 s`).
- **Setup:** Single-step mode (`burst = 1`), ascending, no duplicates, `max_attempts = 10^7`, `seeds = 0..99`. Block A: `N = 100` (`0..99`, `50/50`); Block B: `N = 99` (`0..98`, `33/33/33`). Bootstrap: `seed = 20240105`, `10 000` repeats; Recoloring: `seed = 1`, `1000` repeats (`Grid.MAIN`).
- **Command:** `.venv/bin/python -m experiments.stage4_baseline --out results/stage4_baseline.json`

![Single-step chimeric sorting aggregation curves](results/figures/en/01_baseline_curves.png)

#### Swaps and Attempts vs Paper

All `1000/1000` runs reached `SORTED`. Initial inversions average `2467.1` (Block A) and `2421.0` (Block B). In every run, `swaps ≤ inversions`; for adjacent-only rules (`B|B`, `I|I`, `B+I`, `B|B|B`, `I|I|I`), `swaps == inversions` on every seed.

| Composition | `N` | Paper swaps (p. 13) | Our swaps: mean ± std [min, max] | Our attempts (mean) |
|---|---:|---:|---:|---:|
| `B\|B` | 100 | 2448.8 | 2467.1 ± 150.8 [2175, 2809] | 11 094 |
| `I\|I` | 100 | 2482.8 | 2467.1 ± 150.8 [2175, 2809] | 247 382 |
| `S\|S` | 100 | 1095.5 | **993.9** ± 65.8 [836, 1130] | 17 295 |
| `B+I` | 100 | 2476.02 | 2467.1 ± 150.8 [2175, 2809] | 127 725 |
| `B+S` | 100 | 1740.9 | 1727.2 ± 118.0 [1497, 2021] | 15 968 |
| `I+S` | 100 | 1534.77 | 1555.4 ± 134.7 [1234, 1967] | 130 483 |
| `B+I+S` | 99 | — | 1834.4 ± 166.0 [1439, 2264] | 101 812 |
| `B\|B\|B` / `I\|I\|I` / `S\|S\|S` | 99 | — | 2421.0 / 2421.0 / 989.8 | 10 805 / 239 926 / 16 760 |

#### Aggregation Peaks, Controls, and Bootstrap

**Main grid & ruler (`Grid.MAIN / PAIRS`; random level `0.495` for Block A, `0.327` for Block B):**

| Composition | Peak @ % [95% CI %] | 95% Boot CI (peak) | `Δ` vs own controls [95% Boot CI] | Recolored peak [95% corr.], `p` |
|---|---|---|---|---|
| `B+S` | **0.591** @ 33% [30, 43] | [0.583, 0.603] | `−B\|B`: +0.078 [+0.065, +0.087]; `−S\|S`: +0.084 [+0.070, +0.093] | 0.506 [0.500, 0.512], **`p ≤ 0.001`** (0/1000) |
| `B+I` | **0.618** @ 26% [17, 26] | [0.611, 0.628] | `−B\|B`: +0.105 [+0.093, +0.112]; `−I\|I`: +0.110 [+0.098, +0.119] | 0.504 [0.497, 0.511], **`p ≤ 0.001`** (0/1000) |
| `I+S` | **0.646** @ 23% [20, 27] | [0.635, 0.659] | `−I\|I`: +0.138 [+0.123, +0.150]; `−S\|S`: +0.140 [+0.123, +0.150]; `−B\|B`: +0.133 [+0.118, +0.144] | 0.503 [0.496, 0.510], **`p ≤ 0.001`** (0/1000) |
| `B+I+S` | **0.523** @ 29% [27, 30] | [0.515, 0.534] | `−B\|B\|B`: +0.188 [+0.173, +0.195]; `−I\|I\|I`: +0.191 [+0.179, +0.203]; `−S\|S\|S`: +0.182 [+0.168, +0.191] | 0.335 [0.329, 0.342], **`p ≤ 0.001`** (0/1000) |
| `B\|B` (null) | 0.513 @ 59% | [0.510, 0.523] | — | 0.506 [0.501, 0.513], `p = 0.020` |
| `I\|I` (null) | 0.508 @ 90% | [0.502, 0.519] | — | 0.502 [0.494, 0.510], `p = 0.069` |
| `S\|S` (null) | 0.506 @ 80% | [0.504, 0.518] | — | 0.505 [0.499, 0.512], `p = 0.349` |
| `B\|B\|B` (null) | 0.335 @ 55% | [0.335, 0.347] | — | 0.337 [0.333, 0.343], `p = 0.795` |

Under the literal Methods ruler (`Grid.MAIN / ALL_SAME`, random level `0.2475` / `0.1088`), all four mixes remain far above controls with `p ≤ 0.001` (0/1000): `B+S` `0.377` (`Δ +0.113` to `+0.116`), `B+I` `0.380` (`Δ +0.115` to `+0.118`), `I+S` `0.470` (`Δ +0.206` to `+0.209`), `B+I+S` `0.302` (`Δ +0.181` to `+0.187`).

**Authors' grid & ruler (`Grid.AUTHORS / AUTHORS`; random level `0.490` for Block A, `0.323` for Block B) — comparing the three peak indicators:**

| Composition | Paper peak @ % (pp. 13–14) | Peak of mean curve @ % [95% CI %] | First 20 runs (`AUTHORS`) | Mean ind. max (101 pts) | Mean ind. max (all frames) |
|---|---:|---:|---:|---:|---:|
| `B+S` | 0.72 @ 42% | 0.584 @ 33% [30, 44] | 0.577 @ 32% | 0.656 | 0.667 |
| `B+I` | 0.65 @ 21% | 0.610 @ 26% [17, 26] | 0.614 @ 17% | 0.658 | 0.667 |
| `I+S` | 0.69 @ 19% | 0.640 @ 23% [20, 27] | 0.621 @ 26% | 0.682 | 0.690 |
| `B+I+S` | 0.62 @ 22% | 0.517 @ 29% [27, 30] | 0.516 @ 28% | 0.563 | 0.574 |
| `B\|B` | 0.57–0.65 (text) | 0.508 @ 59% | 0.514 @ 79% | 0.603 | 0.616 |
| `I\|I` | — | 0.503 @ 90% | 0.505 @ 95% | 0.558 | 0.560 |
| `S\|S` | — | 0.502 @ 80% | 0.506 @ 16% | 0.592 | 0.605 |
| `B\|B\|B` | — | 0.332 @ 55% | 0.350 @ 55% | 0.430 | 0.444 |

![Peak of mean curve vs mean individual maxima](results/figures/en/02_peaks_and_rulers.png)

This is consistent with—and the most likely explanation for—the internal contradiction in the paper: on the flat negative controls (`B|B`, `I|I`, `S|S`), the peak of the mean curve stays at `0.502–0.508` (consistent with Fig. 8's caption *"no significant deviation from 50%"*), while the mean individual maximum rises to `0.558–0.616` (close to the `0.57–0.65` control peaks quoted on p. 13, although `I|I` at `0.558` falls below `0.57` and the authors' single control dataset produced three different reported values). Note also a statistical caveat on flat curves: bootstrap resampling of a noisy flat mean curve shifts its maximum slightly upward, so `B|B`'s point estimate (`0.513`) sits near the bottom of its 95% CI `[0.510, 0.523]`.

#### Same-Color Runs at Peak and Neighbor Durations

At the peak of the mean curve (`Grid.MAIN / PAIRS`), mixes form substantially fewer runs `R` and much longer clusters than starts (`R = 51.3`, max length `6.7`, singletons `26.2%`, `≥10`: `0.8%` for Block A; `R = 67.8`, max `4.5`, singletons `46.3%` for Block B):

- `B+S @ 33%`: `R = 41.5`, max `10.6`, singletons `19.1%`, `≥5`: `35.9%`, `≥10`: `9.7%`. Neighbor episodes: same `43.3` vs other `42.4` frames (`Δ = +0.96`, `p = 0.002`), driven mainly by more frequent same-type episodes (`0.538` vs `0.495`, `p ≤ 0.001`).
- `B+I @ 26%`: `R = 38.9`, max `8.7`, singletons `14.3%`, `≥5`: `34.0%`, `≥10`: `3.5%`. Episodes: same `51.9` vs other `44.9` (`Δ = +7.04`, `p ≤ 0.001`; `I-I` `52.8`, `B-B` `51.9`), episode share `0.525` (`p ≤ 0.001`).
- `I+S @ 23%`: `R = 36.0`, max `14.1`, singletons `17.5%`, `≥5`: `49.1%`, `≥10`: `22.1%`. Episodes: same `49.7` vs other `33.5` (`Δ = +16.21`, `p ≤ 0.001`; `I-I` **`68.2`** frames vs `S-S` `39.6`), while same-type episode share is *below* random (`0.481` vs `0.495`, `p = 1.000`).
- `B+I+S @ 29%`: `R = 47.7`, max `8.1`, singletons `25.3%`, `≥5`: `24.2%`, `≥10`: `3.2%`. `S` clusters most strongly (`14.3` runs, max `7.35`, singletons `6.9` vs `B` `16.6`/`5.83`/`9.0` and `I` `16.8`/`5.56`/`9.1`); `I-I` episodes last `68.0` frames vs `I-S` `36.3` (`same − other = +11.52`, `p ≤ 0.001`).

---

### 3.2 Mobility and Spatial Stratification — Two Mechanisms (Stage 5, Part 1 — `stage5_mobility.json`)

- **Data:** [`results/stage5_mobility.json`](results/stage5_mobility.json) (`10` setups × `100` seeds = `1000` runs; `invariants_ok = true`; `197.7 s`).
- **Setup:** Single-step mode, `Grid.MAIN` only. Part 1 (Control 3): `B|B@100`, `75`, `50`, `25`, `10`, `5%` (label `0` = 100% fast Bubble, label `1` = slow Bubble, `N = 100`, `50/50`). Part 2: X-ray (`zones`, `strata` with `200` repeats at `strata_seed = 7`, `movement` by swap quarters) on `B+S`, `B+I`, `I+S`, `B+I+S` and all 6 mobility levels. `B|B@100` and all 4 mixes match `stage4_baseline.json` bit-for-bit.
- **Command:** `.venv/bin/python -m experiments.stage5_mobility --out results/stage5_mobility.json`

![Mobility gap and spatial stratification at peak](results/figures/en/03_mobility_and_stratification.png)

#### Part 1: Bubble vs Slow Bubble (Same Rule, `Grid.MAIN / PAIRS`, random `0.495`)

Swaps equal initial inversions (`2467.1`) at every activity level. Slowing one label down monotonically creates same-label clustering without any rule difference:

| Slow activity | Attempts | Swaps initiated (fast / slow) | Peak @ % (`PAIRS`) | Peak `− 100%` [95% Boot CI] | Recolor `p` (peak) | Episode frames: fast–fast / slow–slow / mixed |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 11 094 | 1233 / 1234 | 0.513 @ 59% | — | `0.020` | 48.9 / 48.6 / 48.6 |
| 75% | 12 983 | 1325 / 1142 | 0.514 @ 88% | +0.001 [−0.008, +0.008] | `0.015` | 48.6 / 49.6 / 48.3 |
| 50% | 16 916 | 1443 / 1024 | 0.518 @ 36% | +0.005 [−0.003, +0.013] | **`p ≤ 0.001`** (0/1000) | 47.8 / 50.9 / 48.1 |
| 25% | 28 136 | 1608 / 859 | 0.533 @ 73% | +0.020 [+0.014, +0.029] | **`p ≤ 0.001`** (0/1000) | 47.2 / 54.5 / 46.8 |
| 10% | 62 164 | 1744 / 723 | 0.567 @ 33% | +0.054 [+0.045, +0.061] | **`p ≤ 0.001`** (0/1000) | 47.0 / 59.0 / 45.0 |
| **5%** | 116 284 | 1796 / 671 | **0.592** @ 30% | **+0.079** [+0.067, +0.088] | **`p ≤ 0.001`** (0/1000) | 47.0 / **61.4** / 44.0 |

At `5%` activity, two identical Bubble labels reach `0.592` (`Grid.MAIN / PAIRS`) — matching `B+S` (`0.591`). Its zone profile is nearly flat (`0.59` fast at edges, `0.46–0.49` inside): clusters grow locally because slow–slow pairs survive `61.4` frames vs `44.0` for mixed pairs, breaking only when hit by a fast neighbor.

#### Part 2: Spatial X-Ray and Stratified Shuffling at Peak (`Grid.MAIN / PAIRS`)

| Setup | Peak @ % (`PAIRS`) | `A` in-place (explained) | `B` sorted prefix (explained) | `B'` final prefix (explained) | `C` 10 zones: strat. [95% corr.] (explained) | Permutable cells (`C`) |
|---|---:|---:|---:|---:|---:|---:|
| `I+S` | 0.646 @ 23% | 0.496 (**1%**) | 0.559 (42%) | 0.497 (2%) | **0.637** [0.631, 0.643] (**94%**) | 0.90 |
| `B+S` | 0.591 @ 33% | 0.495 (**0%**) | 0.532 (39%) | 0.497 (2%) | **0.562** [0.554, 0.570] (**70%**) | 0.96 |
| `B+I+S` | 0.523 @ 29% | 0.328 (**1%**) | 0.362 (18%) | 0.328 (0%) | **0.432** [0.424, 0.441] (**54%**) | 1.00 |
| `B+I` | 0.618 @ 26% | 0.497 (**1%**) | 0.496 (1%) | 0.495 (0%) | 0.516 [0.507, 0.526] (**18%**) | 0.99 |
| `B\|B@5` | 0.592 @ 30% | 0.496 (**1%**) | 0.497 (2%) | 0.496 (1%) | 0.515 [0.505, 0.523] (**20%**) | 0.99 |

- **Two distinct mechanical mechanisms emerge:**
  1. **Left-edge pumping (mixtures with `S`):** in quarter 1, `S` leaps left by `37.0–44.5` positions per swap (`267.4` swaps in `I+S`, `91.1` in `B+S`, `113.3` in `B+I+S`), ejecting partners rightward (`I` in `I+S` is blocked on `91.3%` of attempts and displaced `+22.90` positions per foreign swap). By quarters 3–4, `S` initiates `0.0` swaps in `I+S` and `B+I+S`. At peak, `S` occupies `80%` of zones 1–2 in `B+S`, `75–82%` of zones 1–4 in `I+S` (while `I` fills `87%` of zone 10), and up to `65%` on the left vs `4%` on the right in `B+I+S`.
  2. **Local sticking of slow pairs (`B+I` and `B|B@5`):** `B+I` has a flat zone map (`0.46–0.49` interior, `0.58–0.60` edges), unit-length steps, and `I` blocked on `86.5%` (Q1) down to `42.9%` (Q4) of attempts. Partition `C` explains `18%` — right at the `20%` local-run background seen in `B|B@5` (`B|B@100` background is `6%`).

---

### 3.3 Burst Scheduling — Modeling the Authors' Threads (Stage 5, Part 2 — `stage5_bursts.json`)

- **Data:** [`results/stage5_bursts.json`](results/stage5_bursts.json) (`40` setups = `8` compositions × `5` burst limits × `100` seeds = `4000` runs; `invariants_ok = true`; `513.9 s`).
- **Setup:** Burst limits `1, 5, 20, 100, 10 000` (`∞`; `0` bursts ever hit `10 000`). Compositions: `B+S`, `B+I`, `I+S`, `B|B`, `I|I`, `S|S` (`N = 100`) and `B+I+S`, `B|B|B` (`N = 99`). All `burst = 1` setups match `stage4_baseline.json` bit-for-bit.
- **Command:** `.venv/bin/python -m experiments.stage5_bursts --out results/stage5_bursts.json`

![Burst scheduling: Selection swaps and mix peaks](results/figures/en/04_bursts_schedule.png)

#### Swaps and Peaks Across Burst Limits

| Setup | Metric | Burst 1 | Burst 5 | Burst 20 | Burst 100 | Burst `∞` | Paper |
|---|---|---:|---:|---:|---:|---:|---:|
| `S\|S` | Swaps (mean) | 993.9 | 1064.3 | 1175.8 | 1192.1 | 1192.1 | **1095.5** (p. 13) |
| `B+S` | Swaps (mean) | 1727.2 | 1734.4 | 1776.9 | 1813.7 | 1820.3 | 1740.9 (p. 13) |
| `I+S` | Swaps (mean) | 1555.4 | 1593.1 | 1642.2 | 1650.3 | 1650.3 | 1534.77 (p. 13) |
| `B+S` | Peak (`Grid.AUTHORS / AUTHORS`) | 0.584 @ 33% | 0.633 @ 47% | 0.691 @ 65% | 0.703 @ 54% | **0.700** @ 57% | **0.72 @ 42%** (p. 14) |
| `I+S` | Peak (`Grid.AUTHORS / AUTHORS`) | 0.640 @ 23% | 0.647 @ 24% | 0.651 @ 27% | 0.651 @ 27% | 0.651 @ 27% | 0.69 @ 19% (p. 14) |
| `B+I` | Peak (`Grid.AUTHORS / AUTHORS`) | 0.610 @ 26% | 0.619 @ 19% | 0.621 @ 20% | 0.616 @ 22% | 0.620 @ 20% | 0.65 @ 21% (p. 14) |
| `B+I+S` | Peak (`Grid.AUTHORS / AUTHORS`) | 0.517 @ 29% | 0.523 @ 26% | 0.525 @ 28% | 0.524 @ 28% | 0.527 @ 27% | 0.62 @ 22% (p. 14) |
| Controls (`B\|B, I\|I, S\|S`) | Peak (`Grid.AUTHORS / AUTHORS`) | 0.502–0.508 | 0.501–0.505 | 0.503–0.508 | 0.501–0.503 | 0.501–0.504 | 0.57–0.65 (text, p. 13) |
| `B+S` | Peak (`Grid.MAIN / PAIRS`) | 0.591 @ 33% | 0.640 @ 47% | 0.697 @ 65% | 0.710 @ 57% | **0.708** @ 57% | — |
| `B+S − B\|B` | Boot `Δ` (`Grid.MAIN / PAIRS`) | +0.078 [+0.065, +0.087] | +0.131 [+0.118, +0.141] | +0.187 [+0.176, +0.196] | +0.202 [+0.191, +0.211] | +0.199 [+0.185, +0.208] | — |

- **Why bursts lift only `B+S` substantially:** at `burst = ∞`, `I` travels in long "trains" (`23.8–26.1` swaps per active burst, `94–95%` in bursts of `10+`), `B` travels `10.0–14.2` swaps per active burst (`76–86%` in `10+`), while `S` always makes `1` swap per burst (only pointer scans run up to `99` attempts). In `B+S@∞`, spatial zones explain *less* (`46%` vs `70%` at `burst = 1`), while `B–B` neighbor episodes jump from `39.7` to `58.7` frames (and `B–S` drop from `42.4` to `35.1`): long Bubble trains stitch Bubbles together locally. By contrast, at **every** burst length (`1..∞`), the peaks of the mean curve (`Grid.AUTHORS / AUTHORS`) for `B+I` (`0.610–0.621` vs `0.65`) and `I+S` (`0.640–0.651` vs `0.69`) stay below the paper's values (and `B+I+S` stays at `0.517–0.527` vs `0.62`).
- **No single burst length matches every paper number at once:** `S|S` swaps (`1095.5`) and `B+S` peak position (`42%`, 95% CI `[28, 51]` at burst 5) favor medium bursts (`5–20`), while `B+S` peak height (`0.700` vs `0.72`) favors `≥ 20`, and `I+S` swaps move away from `1534.8` (`1555.4 → 1650.3`). All four mixes at `burst = 20` and `∞` remain `p ≤ 0.001` (0/1000 recolored series); null controls stay near `0.50` (`B|B@20` `p = 0.045`, `S|S@20` `p = 0.019`, `B|B@∞` `p = 0.089`, `S|S@∞` `p = 0.500`).

---

### 3.4 Repeated Values and the Equality Rule (Stage 5, Part 3 — `stage5_duplicates.json`)

- **Data:** [`results/stage5_duplicates.json`](results/stage5_duplicates.json) (`42` setups × `100` seeds = `4200` runs; `invariants_ok = true`; `634.9 s`).
- **Setup:** Values `0..9` repeated equally, ascending, `burst ∈ {1, ∞}` (`@1`, `@inf`).
  - **Block A** (`N = 100`, `10×10`, `50/50`, paper size): 6 setups × 2 = `12`.
  - **Block B** (`N = 200`, `10×20`, `100/100`, authors' code size): 6 × 2 = `12`.
  - **Block C1** (`N = 100`, `10×10`, `selection_swap_equal = True`, `max_swaps = 200 000`): `B+S`, `I+S`, `S|S` × 2 = `6`.
  - **Block C2** (`N = 100`, `10×10`, fixed random tie-break `key = 10·v + rank`, `tie_seed = 10 000`): 6 × 2 = `12`.
- **CI note:** Bootstrap in `stage5_duplicates.json` is stored in compact form (95% CIs for peaks and final `100%` point only; 101-point curve bands were not saved).
- **Command:** `.venv/bin/python -m experiments.stage5_duplicates --out results/stage5_duplicates.json`

![Duplicates: final clustering and within-block position profile](results/figures/en/05_duplicates_blocks.png)

#### Blocks A and B: Peak, Finish, and Within-Block X-Ray

| Setup | `Grid.AUTHORS / AUTHORS` peak @ % / final | `Grid.MAIN / PAIRS` final [95% Boot CI] | `Δ` final vs own control (`PAIRS`) | Recolor `p` (final, `PAIRS`) | Inside-block / boundary pairs | Explained by block composition |
|---|---:|---:|---:|---:|---:|---:|
| `A:B+S@1` | 0.676 @ 100% / **0.676** | **0.683** [0.675, 0.691] | `−B\|B`: +0.181 [+0.169, +0.193] | **`p ≤ 0.001`** (0/1000) | 0.735 / 0.164 | **1%** |
| `A:B+S@∞` | 0.682 @ 52% / **0.646** | **0.653** [0.643, 0.662] | `−B\|B`: +0.151 [+0.138, +0.163] | **`p ≤ 0.001`** (0/1000) | 0.701 / 0.172 | **1%** |
| `A:I+S@1` | 0.692 @ 100% / **0.692** | **0.699** [0.691, 0.706] | `−I\|I`: +0.197 [+0.185, +0.209] | **`p ≤ 0.001`** (0/1000) | 0.752 / 0.168 | **1%** |
| `A:I+S@∞` | 0.678 @ 100% / **0.678** | **0.684** [0.675, 0.693] | `−I\|I`: +0.183 [+0.171, +0.194] | **`p ≤ 0.001`** (0/1000) | 0.737 / 0.158 | **1%** |
| `A:B+I@1` | 0.613 @ 17% / **0.497** | **0.502** [0.492, 0.512] | `−B\|B`: **0.000** [0.000, 0.000] | `0.103` | 0.501 / 0.513 | — |
| `B:B+S@1` | 0.762 @ 100% / **0.762** | **0.766** [0.761, 0.772] | `−B\|B`: +0.266 [+0.258, +0.275] | **`p ≤ 0.001`** (0/1000) | 0.796 / 0.140 | **0%** |
| `B:I+S@1` | 0.771 @ 100% / **0.771** | **0.775** [0.770, 0.780] | `−I\|I`: +0.275 [+0.266, +0.284] | **`p ≤ 0.001`** (0/1000) | 0.804 / 0.163 | **0%** |

- **Paper match at `10×10`, overshoot at `10×20`:** Block A matches p. 14 closely (`B+S`: `0.676` at burst 1 and `0.646` at burst `∞` vs paper `0.65`; `I+S`: `0.692` / `0.678` vs `0.70`; `B+I` peak `0.613–0.619 @ 17%` vs `0.63 @ 13%`). Block B (`N = 200`, authors' code size) climbs to `0.762–0.771` (`AUTHORS`) / `0.766–0.775` (`PAIRS`).
- **Mechanism inside blocks:** each 10-cell equal-value block has random algotype composition (in-block shuffling yields `0.497`, explaining `0–1%` of the excess). All final clustering comes from **within-block segregation**: in `A:B+S@1` and `A:I+S@1`, the share of `B`/`I` rises left-to-right across positions `0..9` from `0.15–0.16` to `0.94` (while `S` falls from `0.85` to `0.06`), suppressing cross-boundary matches to `0.164–0.168`. Block-entry tracking (`entry`) confirms why: `S` enters its final value block earlier (`54.5%` vs `63.6%` for `B` in `B+S@1`; `45.4%` vs `49.8%` for `I` in `I+S@1`) and takes the left seats; `B` and `I` arrive from the right and stop dead at the first equal neighbor because they never swap equals. Without `S`, `B+I`, `B|B`, and `I|I` produce the exact same final array (`Δ = 0.000 [0.000, 0.000]`).

#### Block C: Intervening Directly on the Equality Rule

- **C1 (`selection_swap_equal = True`, `>` instead of `>=`):** **`0` of `600` runs sorted** (`100%` hit `max_swaps = 200 000`). Value changes stall after `60–2731` swaps (`0.03–1.37%` of the run), leaving `19.3–42.6` unsorted neighbor pairs and `1683–2036` inversions (out of `~2240` initial), followed by `199 630–199 987` endless swaps between equal `S` cells. The `>=` rule is a hard technical prerequisite for `S` to terminate on duplicates.
- **C2 (fixed random tie-break `10·v + rank`):** coarse values `0..9` finish sorting at `99.3–99.8%` of swaps (`PAIRS = 0.491–0.502`), and at full finish **all** 12 setups collapse to `0.493` (`Grid.MAIN / PAIRS`, `0.488` on `AUTHORS`) — pure random level. Mid-sort peaks (`B+S@1`: `0.591 @ 32%`, `B+S@∞`: `0.712 @ 55%`, `I+S@1`: `0.645 @ 24%`) simply reproduce the no-duplicate experiments. (Note: `inversions` in `C2` average `2466.7` because keys `0..99` are unique, vs `2240.4` in Block A where equal values have zero inversion.)

---

### 3.5 Opposing Goals — Freeze vs Oscillation and Direction Assignment (Stage 5, Part 4 — `stage5_disorder.json`)

- **Data:** [`results/stage5_disorder.json`](results/stage5_disorder.json) (`24` setups × `100` seeds = `2400` runs; `invariants_ok = true`; `955.6 s`).
- **Setup:** `N = 100`, `0..99` no duplicates, `50/50`, `burst ∈ {1, ∞}`. Block A: direction by type (label `0` = `↑`, label `1` = `↓`), `max_swaps = 15 000` (`S↑+B↓`, `B↑+I↓`, `I↑+S↓`, `B↑+B↓`, `I↑+I↓`, `S↑+S↓` × 2 = `12`). Block B: ceiling test at `max_swaps = 50 000` on the 3 mixes (`6` setups; `ceiling_check` confirms `100%` prefix match with Block A). Block C: random direction assignment (`50` cells `↓` without replacement, `SplitMix64(20 000 + seed)`), `max_swaps = 15 000` (`B+S`, `B+I`, `I+S` × 2 = `6`).
- **CI and edge-case notes:** No bootstrap was run in experiment 10; tables below report run dispersion (`mean ± std`, `[min, max]`) and recoloring `p` (`1000` repeats, `Grid.MAIN`). In `A:I↑+I↓@1` and `A:I↑+I↓@inf`, `27` of `100` runs froze immediately at `0` swaps (`runs_used = 73`), so `Grid.AUTHORS` curves and `factor` are `null` for `I↑+I↓` (and `Grid.MAIN` is used everywhere below). Label ordering differs between `A:S↑+B↓` (`0 = S, 1 = B`) and `C:B+S` (`0 = B, 1 = S`); all names below follow `algotypes`.
- **Command:** `.venv/bin/python -m experiments.stage5_disorder --out results/stage5_disorder.json`

![Opposing goals: stop reasons, final clustering and Kendall tau](results/figures/en/06_opposing_goals.png)

#### Stop Reasons, Order, and Final Aggregation (`Grid.MAIN / PAIRS`, `burst = 1` and `∞`)

| Setup | Frozen / Limit | Swaps mean [min, max] | Active at finish (`moving` = `can_swap`) | Monotonicity (0..99, paper) | Kendall `τ`: mean ± std | Final `PAIRS`: mean ± std (recolor `p`) |
|---|---:|---:|---:|---:|---:|---:|
| `A:S↑+B↓@1` | **0.03 / 0.97** | 14 609 [1677, 15 000] | 3.8 (`B`: 2.6, `S`: 1.2) | 36.9 ± 3.9 (paper: 42.5) | −0.173 ± 0.107 | **0.816** ± 0.054 (`p ≤ 0.001`) |
| `A:S↑+B↓@∞` | **0.00 / 1.00** | 15 000 [15 000, 15 000] | 3.1 (`B`: 2.1, `S`: 1.0) | 42.4 ± 2.6 (paper: 42.5) | −0.109 ± 0.064 | **0.922** ± 0.027 (`p ≤ 0.001`) |
| `A:B↑+I↓@1` | **0.82 / 0.18** | 3 098 [259, 15 000] | 0.3 (`B`: 0.1, `I`: 0.1) | 74.0 ± 2.2 (paper: 73.73) | +0.192 ± 0.071 | **0.672** ± 0.041 (`p ≤ 0.001`) |
| `A:B↑+I↓@∞` | **0.83 / 0.17** | 2 943 [261, 15 000] | 0.2 (`B`: 0.1, `I`: 0.1) | 74.2 ± 2.2 (paper: 73.73) | +0.192 ± 0.072 | **0.672** ± 0.040 (`p ≤ 0.001`) |
| `A:I↑+S↓@1` | **1.00 / 0.00** | 329 [197, 589] | 0.0 | 38.2 ± 3.2 (paper: 38.31) | −0.477 ± 0.056 | **0.661** ± 0.054 (`p ≤ 0.001`) |
| `A:I↑+S↓@∞` | **1.00 / 0.00** | 374 [216, 551] | 0.0 | 37.7 ± 3.3 (paper: 38.31) | −0.472 ± 0.056 | **0.659** ± 0.052 (`p ≤ 0.001`) |
| `A:B↑+B↓@1` / `@∞` | 0.00 / 1.00 | 15 000 / 15 000 | 49.9 / 16.7 | 49.5 / 49.5 | −0.003 / +0.002 | 0.494 (`0.568`) / 0.830 (`p ≤ 0.001`) |
| `A:I↑+I↓@1` / `@∞` | 0.89 / 0.11 (`@∞`: 0.90) | 1 654 / 1 503 [0, 15 000] | 0.1 / 0.1 | 49.4 / 49.4 | +0.003 / +0.003 | 0.495 (`0.518`) / 0.495 (`0.500`) |
| `A:S↑+S↓@1` / `@∞` | 1.00 / 0.00 | 580 / 645 | 0.0 / 0.0 | 49.5 / 49.5 | +0.011 / +0.008 | **0.960** / **0.956** (`p ≤ 0.001`) |
| `B:S↑+B↓@1` / `@∞` | 0.03 / 0.97 (`@∞`: 0.00) | 48 559 / 50 000 | 3.6 / 2.9 | 36.9 / 42.4 | −0.173 / −0.109 | 0.817 / 0.924 (no recolor) |
| `C:B+S@1` / `@∞` | 0.01 / 0.99 (`@∞`: 0.00) | 14 879 / 15 000 | 5.8 / 5.4 | 49.5 / 49.5 | +0.007 / +0.001 | **0.535** / **0.525** (`p ≤ 0.001`) |
| `C:B+I@1` / `@∞` | **0.10 / 0.90** (`@∞`: 0.12) | 13 555 / 13 247 | 2.5 / 2.3 | 49.5 / 49.5 | +0.004 / +0.003 | **0.515** / **0.519** (`p ≤ 0.001`) |
| `C:I+S@1` / `@∞` | 1.00 / 0.00 | 177 / 191 | 0.0 / 0.0 | 50.0 / 50.1 | +0.000 / −0.002 | **0.642** / **0.648** (`p ≤ 0.001`) |

- **Freeze vs oscillation:** in `A:S↑+B↓@1`, `97%` of runs hit the `15 000` ceiling (`100%` at `burst = ∞`), and raising the limit to `50 000` (Block B) keeps the exact same `97%`/`100%` ceiling rate (`48 559` / `50 000` swaps). Yet the tail is macroscopically stationary: on non-frozen `A:S↑+B↓@1` runs (`97` runs), monotonicity changes by `+0.0` (`50→80%`) and `+0.1` (`80→100%`) with mean oscillation range `2.4` pairs on the last 20% of swaps (`PAIRS` changes by `−0.0002`, range `0.046`). The authors' `factor = 1.25` additionally clamps `21` of `101` points onto the final frame (shifting `A:S↑+B↓@1` `AUTHORS` max from `92%` to `80%`, max curve discrepancy `5.3` monotonicity / `0.040` `AUTHORS`).
- **Why `A` matches paper Sortedness and why `C` changes everything:** at `burst = ∞`, Block A monotonicity (`42.4`, `74.2`, `37.7`) matches the paper's `42.5`, `73.73`, `38.31` (p. 15) within `0.6` pairs! Large clustering in `A:S↑+B↓` (`0.816`/`0.922`) and `A:I↑+S↓` (`0.661`) is primarily spatial separation by **direction** (`↑` moves left, `↓` moves right — the same directional-separation mechanism appears in same-algotype `A:S↑+S↓`, which reaches `0.960`). When directions are assigned independently of algotype (Block C), `τ` drops to `0.000–0.007` (a tie, `τ ≈ 0`), `B+I` freezing drops from `82%` to `10%`, and `PAIRS` collapses in `B+S` (`0.535`, early peak `0.656 @ 5%`) and `B+I` (`0.515`), surviving mainly in `C:I+S` (`0.642`, where `I` collects in central zones `4–7` and `S` moves to both edges).
- **Selection pointer breakdown under opposing goals:** in `A:S↑+B↓@1`, `S↑` makes `272.6` reverse-side swaps (`pointer > pos`) out of `5709` (`4.8%`), and `17.1` of `50` `S` pointers leave `[0, N−1]` by finish (`7.7` at `burst = ∞`). In `C:B+S@1`, reverse-side swaps reach `477.1 / 1567` (`30.4%`, `S↑`) and `843.4 / 2054` (`41.1%`, `S↓`).

---

### 3.6 Direct Runs of the Authors' Multithreaded Code (`authors_code_run.json`)

- **Data:** [`results/authors_code_run.json`](results/authors_code_run.json) (`180` completed runs across `4` series; `0` timeouts, `0` errors; all run invariants `is_sorted_ok`, `counts_match`, `two_labels_50_50` passed on `180/180` runs).
- **Setup & wrapper:** executed on Linux (`AMD Ryzen 5 3600`, `6` physical cores / `12` threads, Python `3.12.3`) against the authors' unmodified repository ([`Zhangtaining/cell_research`](https://github.com/Zhangtaining/cell_research), commit `1fd2bd5`). The external wrapper ([`experiments/authors_code/`](experiments/authors_code/run_and_analyze.py)) imports the authors' modules without editing them, stubs `tkinter` in `sys.modules` when absent, wraps `threading.Lock` with a compact RLE counter (`TrackingLock`) and monkey-patches `MultiThreadCell.swap` at runtime to log swap initiators, and isolates each run in a fresh subprocess (preventing state carried over between runs through mutable defaults `export_steps=[]` in `MultiThreadCell.__init__` and enforcing a `120 s` per-run limit). Because the authors' repository contains no control-generation code, we built `B|B`, `I|I`, and `S|S` controls using the authors' `label` attribute (`0` for half the cells, `10` for the other half; verified 50/50 two-label snapshots in `take_snapshot()`). `random.seed(seed)` fixes **only** the initial permutation of values and labels (`N = 100`, `0..99`, 50/50); thread scheduling is non-deterministic.
- **Series run:** (1) `main_0.005` — all `6` compositions (`B+S`, `B+I`, `I+S`, `B|B`, `I|I`, `S|S`), `20` runs each (`seed 0..19`, default `sys.getswitchinterval() = 0.005`, `10` parallel processes, matching the `20` runs averaged by the authors' `plot_average_data_from_experiment`); (2) `sens_0.0005` and `sens_0.05` — `B+S` and `S|S`, `10` runs each (`seed 0..9`, `10` parallel processes); (3) `seq_0.005` — `B+S` and `S|S`, `10` runs each (`seed 0..9`, strictly sequential `1` process, zero parallel CPU load). No bootstrap CI was computed (`mean ± std` reported, `ddof = 0` matching the authors' `np.std`).
- **Peak metrics computed directly by the authors' own functions** (`analysis/cell_type_aggregation_analysis.py`, loaded via AST filtering of only the three hardcoded top-level plotting calls; `Grid.AUTHORS / AUTHORS`):
  - **`B1` (`mean_curve_peak`):** maximum of the 101-point mean curve from `get_average_aggregation_array` and `std` at that point — exact output of `plot_average_data_from_experiment`.
  - **`B2` (`mean_frame_max`):** mean ± `std` of per-run all-frame maxima from `get_max_aggregation_value` — the exact statistic passed into `get_ttest_value_for_aggregation_v2`.

![Direct runs of the authors' multithreaded code: swaps and peaks](results/figures/en/07_authors_code_run.png)

#### Swaps and Peaks on Authors' Code (`Grid.AUTHORS / AUTHORS`, `mean ± std`, no CI)

| Series / Composition (`n`) | Swaps (`mean ± std`) | Paper swaps (p. 13) | `B1`: mean-curve peak (`Grid.AUTHORS / AUTHORS`) | `B2`: mean all-frame max (`Grid.AUTHORS / AUTHORS`) | Paper peaks (pp. 13–14) |
|---|---:|---:|---|---|---|
| `main_0.005` `B+S` (`20`) | `1790.5 ± 110.8` | `1740.9` | `0.6275 ± 0.0402 @ 42%` | **`0.6950 ± 0.0338`** | `0.72 @ 42%` |
| `main_0.005` `B+I` (`20`) | `2473.8 ± 165.6` | `2476.02` | `0.6285 ± 0.0417 @ 19%` | **`0.6660 ± 0.0394`** | `0.65 @ 21%` |
| `main_0.005` `I+S` (`20`) | `1633.2 ± 142.1` | `1534.77` | `0.6380 ± 0.0450 @ 24%` | **`0.6810 ± 0.0431`** | `0.69 @ 19%` |
| `main_0.005` `B\|B` (`20`) | `2473.8 ± 165.6` | `2448.8` | `0.5060 ± 0.0614 @ 12%` | **`0.6060 ± 0.0291`** | text: `0.61±0.04` / `0.65±0.05` / `0.57±0.04`; Fig. 8: `~0.50` |
| `main_0.005` `I\|I` (`20`) | `2473.8 ± 165.6` | `2482.8` | `0.4925 ± 0.0504 @ 25%` | `0.5465 ± 0.0413` | (same) |
| `main_0.005` `S\|S` (`20`) | **`1093.2 ± 80.3`** | `1095.5` | `0.5175 ± 0.0592 @ 30%` | **`0.6090 ± 0.0325`** | (same) |
| `seq_0.005` `B+S` (`10`, 1 proc) | `1885.5 ± 139.6` | `1740.9` | `0.6630 ± 0.0272 @ 42%` | `0.6990 ± 0.0217` | `0.72 @ 42%` |
| `seq_0.005` `S\|S` (`10`, 1 proc) | **`1054.9 ± 60.5`** | `1095.5` | `0.5230 ± 0.0355 @ 35%` | `0.6100 ± 0.0232` | (controls) |
| `sens_0.0005` `B+S` (`10`) | `1840.5 ± 195.5` | `1740.9` | `0.6490 ± 0.0413 @ 44%` | `0.7130 ± 0.0372` | `0.72 @ 42%` |
| `sens_0.0005` `S\|S` (`10`) | `1157.3 ± 104.0` | `1095.5` | `0.5210 ± 0.0416 @ 49%` | `0.6120 ± 0.0223` | (controls) |
| `sens_0.05` `B+S` (`10`) | `1828.3 ± 166.7` | `1740.9` | `0.6360 ± 0.0450 @ 48%` | `0.6950 ± 0.0301` | `0.72 @ 42%` |
| `sens_0.05` `S\|S` (`10`) | `1112.7 ± 45.9` | `1095.5` | `0.5220 ± 0.0379 @ 68%` | `0.6080 ± 0.0268` | (controls) |

#### Measured Thread Bursts vs Our Deterministic Burst Model (`stage5_bursts.json`)

| Series / Composition | Type | Lock bursts: mean / med / p95 / max / `≥10` share | Consecutive swaps: mean / med / max / `≥10` share | Swaps per lock burst (`>0`): mean / `≥10` | Closest `stage5_bursts` length |
|---|---|---:|---:|---:|---|
| `main_0.005` `B+S` | `Bubble` | `3.23 / 2.0 / 9.0 / 138 / 18.3%` | `1.97 / 1.0 / 40 / 5.3%` | `1.96 / 5.2%` | **`@5`** (`1.99`) |
| `main_0.005` `B+S` | `Selection` | `2.98 / 2.0 / 8.0 / 761 / 15.1%` | `1.00 / 1.0 / 1 / 0.0%` | `1.00 / 0.0%` | All (`1.00`) |
| `main_0.005` `B+I` | `Bubble` / `Insertion` | `B: 3.58 / 2.0 / 10 / 1604 / 29.9%`; `I: 8.00 / 3.0 / 32 / 697 / 71.2%` | `B: 2.28 / 14.0%`; `I: 12.56 / 84.1%` | `B: 2.03 / 7.4%`; `I: 7.73 / 71.3%` | `B` near **`@5`**; `I` between **`@5` and `@20`** |
| `main_0.005` `I+S` | `Insertion` / `Selection` | `I: 9.67 / 3.0 / 40 / 1234 / 76.9%`; `S: 4.73 / 2.0 / 14 / 2033 / 47.9%` | `I: 19.33 / 90.8%`; `S: 1.00 / 0.0%` | `I: 7.16 / 67.3%`; `S: 1.00 / 0.0%` | `I` between **`@5` and `@20`** |
| `main_0.005` `B\|B` | `Bubble` | `5.10 / 2.0 / 14.0 / 1714 / 48.6%` | `1.88 / 1.0 / 33 / 4.1%` | `1.87 / 4.0%` | **`@5`** (`1.90`) |
| `main_0.005` `I\|I` | `Insertion` | `9.90 / 3.0 / 41.0 / 1650 / 77.3%` | `26.32 / 20.0 / 97 / 95.0%` | `7.97 / 72.8%` | Lock: **`@5–@20`**; consec: **`@100`/`@∞`** |
| `main_0.005` `S\|S` | `Selection` | `4.85 / 2.0 / 14.0 / 2037 / 50.1%` | `1.00 / 1.0 / 1 / 0.0%` | `1.00 / 0.0%` | All (`1.00`) |
| `seq_0.005` `B+S` | `Bubble` | `3.66 / 3.0 / 8.0 / 95 / 11.0%` | **`2.27 / 1.0 / 37 / 9.3%`** | `2.26 / 9.2%` | Slightly above **`@5`** |
| `seq_0.005` `S\|S` | `Selection` | `3.30 / 3.0 / 6.0 / 89 / 1.4%` | `1.00 / 1.0 / 1 / 0.0%` | `1.00 / 0.0%` | **`@5`** (`1054.9` vs `1064.3`) |

- **Thread bursts and swaps:** the authors' threads genuinely execute in short bursts rather than single steps — closest overall to burst length `5` for `Bubble`/`Selection` (with a stochastic tail up to `33–40` swaps, absent in our hard-capped `@5`) and between `5` and `20` for `Insertion` per lock burst (`7.16–7.97`). This agrees with the paper's `S|S` excess swaps: `1054.9–1093.2` depending on machine load (`1054.9 ± 60.5` sequential, `1093.2 ± 80.3` parallel) vs `1095.5` in the paper and `993.9` in our single-step engine.
- **Two peak definitions on the authors' own runs:**
  - Under `B1` (`mean_curve_peak`, `Grid.AUTHORS / AUTHORS`), peak locations on 20 runs (`42%`, `19%`, `24%`) agree with the paper (`42%`, `21%`, `19%`) and control curves stay flat (`0.4925–0.5175`, agreeing with Fig. 8's *"no significant deviation from 50%"*), but mixture heights on Linux stay below the paper (`0.6275–0.6380` parallel, `0.6630` for sequential `B+S` vs `0.72 / 0.65 / 0.69`).
  - Under `B2` (`mean_frame_max`, `get_max_aggregation_value`), mixture heights agree with the paper within `0.01–0.025` in the exact same order `B+S > I+S > B+I` (`0.6950`, `0.6810`, `0.6660`; `0.6990` sequential and `0.7130` at `sw = 0.0005` for `B+S`). Out of the paper's three control numbers (`0.61`, `0.65`, `0.57`), our single `B|B` control gives one — `0.6060 ± 0.0291` — matching only `0.61`, while `0.65` and `0.57` remain unexplained (note `S|S` gives `0.6090` and `I|I` `0.5465`).
- **Sensitivity to switch interval vs machine load:** changing `sys.setswitchinterval` by `100×` (`0.0005 → 0.005 → 0.05`) barely alters `B+S` swap bursts (`Bubble` `1.96–1.97`, `≥10` `5.3–5.5%`) or peaks (`B1` `0.6275–0.6490`, `B2` `0.6950–0.7130`), because on Linux with 100 threads contending for one `threading.Lock`, OS `futex` lock handoff dominates over Python's bytecode timer. By contrast, **machine CPU load noticeably shifts thread scheduling**: an isolated `I|I` run (`verify`, 1 process) took `118.2 s` (`5.71M` lock acquisitions) vs `6.5 s` under 10-process load. Comparing `seq_0.005` against `main_0.005` on the **same `seeds 0..9`** (`n = 10` sequential vs `n = 10` parallel), extreme lock spikes vanish (`max` `761–2037 → 89–95`, `S|S` `≥10` `50.1% → 1.4%`), `B+S` `Bubble` swap bursts lengthen (`1.97 → 2.27`, `≥10` `5.3% → 9.3%`), lifting `B+S` swaps (`1824.7 → 1885.5`) and `B1` (`0.6290 → 0.6630 @ 42%`), while `S|S` swaps drop (`1103.3 → 1054.9`) and `B2` stays close (`B+S` `0.6900 → 0.6990`; `S|S` `0.6240 → 0.6100`).
- **Boundaries:** `n = 20` runs per main composition (`n = 10` in sensitivity/sequential), executed on Linux rather than the authors' macOS (where mutex reacquisition behavior can differ), with inherently non-deterministic thread scheduling.

---

## 4. Negative Results, Refuted Hypotheses, and Scope Limits

1. **Hypothesis 6 refuted for standard ascending sorting:** in ascending sorting without frozen cells, `Selection` never moves backward or increases inversions. The pointer invariant (`0 ≤ pointer ≤ pos` and no value `> cell.value` to the left of `pointer`) is checked exhaustively on all reachable states of small arrays in [`tests/test_cells.py`](tests/test_cells.py) and confirmed by `swaps ≤ inversions` across every ascending run in experiments 06–09. Reverse-side `S` swaps appear *only* when opposing goals (`↑` vs `↓`) break the invariant (experiment 10).
2. **Literal Hypothesis 2 ("in-place vs not") explains nothing (`0–2%`):** at the peak (`23–33%` of swaps), too few cells sit at their exact final indices and they are not homogeneous. Partition `A` (`in_place`) and Partition `B'` (`final_prefix`) explain `0–2%` across every mixture.
3. **Triple-mix gap remains open (`0.527` vs `0.62`):** neither single-step nor burst scheduling (`0.517 → 0.527` on `Grid.AUTHORS / AUTHORS`) reproduces the paper's `0.62 @ 22%`. Because the authors' script crashes on `100 / 3` and text erroneously cites a `0.5` starting level, the exact `N` and composition behind `0.62` cannot be determined from the repository.
4. **`B+I` does not retain duplicate clusters:** on both `10×10` and `10×20` duplicates, `B+I` returns to `0.502` (`Grid.MAIN / PAIRS`) / `0.497` (`Grid.AUTHORS / AUTHORS`), matching `B|B` and `I|I` to the exact cell (`Δ = 0.000 [0.000, 0.000]`).
5. **`selection_swap_equal = True` (`>`) breaks sorting completely:** `0` of `600` runs terminate (`100%` hit `max_swaps = 200 000`), stalling after `60–2731` swaps in infinite equal-value `S` ping-pong.
6. **Authors' multithreaded code — Linux execution & OS/load boundaries:** we ran the authors' unmodified multithreaded code (commit `1fd2bd5`, `180` runs, Section 3.6) and measured real lock/swap bursts directly on Linux (`AMD Ryzen 5 3600`, Python `3.12.3`). However, thread scheduling is non-deterministic and sensitive to machine load (`I|I` `118.2 s` isolated vs `6.5 s` under load; on `seeds 0..9`, `B+S` `B1` `0.6290` parallel vs `0.6630` sequential), and we ran on Linux rather than the authors' macOS, where lock-reacquisition bias could yield different burst lengths (`n = 20` main / `n = 10` sensitivity).
7. **Sample size (`100` seeds, not `1000`):** extended `1000`-seed series were not run. At `100` seeds, 95% bootstrap CI half-widths on peaks are `~0.01` against effects of `0.08–0.20`, and `0` of `1000` recolored series reached any chimeric mix peak (`p ≤ 0.001`).

---

## 5. Reproduction Commands

Environment used for all runs: Python `3.12.3`, NumPy `2.5.5`, Numba `0.68.1` (recorded in each JSON file's `environment` block); Matplotlib `3.11.2` and pytest `9.2.0` are pinned in [`requirements.txt`](requirements.txt).

```bash
# 1. Create environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Reproduce all five experiment JSON files (each takes ~3–16 min)
.venv/bin/python -m experiments.stage4_baseline   --out results/stage4_baseline.json
.venv/bin/python -m experiments.stage5_mobility   --out results/stage5_mobility.json
.venv/bin/python -m experiments.stage5_bursts     --out results/stage5_bursts.json
.venv/bin/python -m experiments.stage5_duplicates --out results/stage5_duplicates.json
.venv/bin/python -m experiments.stage5_disorder   --out results/stage5_disorder.json

# 3. Print compact text summaries from existing JSON files (instant)
.venv/bin/python -m experiments.stage5_mobility   --summary results/stage5_mobility.json
.venv/bin/python -m experiments.stage5_bursts     --summary results/stage5_bursts.json
.venv/bin/python -m experiments.stage5_duplicates --summary results/stage5_duplicates.json
.venv/bin/python -m experiments.stage5_disorder   --summary results/stage5_disorder.json

# 4. Regenerate all 14 figures (EN and RU) from JSON
.venv/bin/python -m experiments.make_figures

# 5. Run the full test suite (engine, metrics, stats, experiments, figures, report verification)
#    Note: tests never execute experiments/authors_code/ and do not require the authors' repository.
.venv/bin/python -m pytest -v

# 6. (Optional) Reproduce Section 3.6 by running the authors' unmodified code externally
#    The authors' repository is NOT bundled in this repo for licensing reasons.
git clone https://github.com/Zhangtaining/cell_research /tmp/cell_research
git -C /tmp/cell_research checkout 1fd2bd5
python3 -m venv /tmp/authors_venv
/tmp/authors_venv/bin/pip install numpy pillow matplotlib scipy seaborn pandas
/tmp/authors_venv/bin/python -m experiments.authors_code.run_and_analyze \
    --authors-repo /tmp/cell_research \
    --work-dir /tmp/authors_code_work \
    --out results/authors_code_run.json \
    --verify --run --run-seq --analyze
```

### Seed Registry

| Component | Seed / rule | Repeats |
|---|---|---:|
| All deterministic experiment runs (06–10) | `0..99` | 100 per setup |
| Paired bootstrap (06, 07, 08, 09) | `20240105` | 10 000 |
| Label recoloring (06, 07, 08, 09, 10) | `1` | 1 000 |
| Stratified / in-block shuffling (07, 08, 09) | `7` | 200 per run |
| Duplicate tie-break ranks (09, Block C2) | `SplitMix64(10 000 + seed)` | 1 per run |
| Random opposing directions (10, Block C) | `SplitMix64(20 000 + seed)` | 1 per run |
| Authors' multithreaded runs (Section 3.6, layout only) | `random.seed(0..19)` / `0..9` | 20 main / 10 sens & seq |
