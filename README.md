> 🌐 **English** | [Русский](README.ru.md)

# Michael Levin's Chimeric Arrays: An Independent Check

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25523581.svg)](https://doi.org/10.5281/zenodo.25523581)

An independent and deterministic check of the second part of *Taining Zhang, Adam Goldstein, Michael Levin — "Classical Sorting Algorithms as a Model of Morphogenesis"* ([arXiv:2401.05375](https://arxiv.org/abs/2401.05375), *Adaptive Behavior* 2025) — **chimeric arrays**. A follow-up to [morphogenesis-in-bubble-sort](https://github.com/barrtmos/morphogenesis-in-bubble-sort), which checked the first part of the paper on Bubble Sort.

> **The idea in 20 seconds:** the same line of 100 children sorting themselves by height, but now each child has its own "habit" — an **algotype**: some act like Bubble Sort, others like Insertion Sort, others like Selection Sort. A child knows neither its own habit nor its neighbors'; there is no "stick with your own kind" rule anywhere. The authors report that during sorting, children with the same habit temporarily cluster together, and they view this as behavior that is not written in the code.
>
> **What this project is about:** checking hands-on whether this picture reproduces, how sound the metric and the control behind it are, and whether it has a simple mechanical explanation.

> **[Open the interactive stand →](https://barrtmos.github.io/chimeric-sorting-check/)** — watch the colored line sort itself, compare it with the control and see where the clusters come from. English and Russian, runs in the browser, nothing to install.

All five experiments are done, and the authors' own multithreaded code has been run directly as well. The full technical report — figures, confidence intervals, p-values, the discrepancies we found between the paper and the authors' code, and the commands to reproduce every number — is in **[REPORT.md](REPORT.md)** ([Russian](REPORT.ru.md)). In short:

- **The clustering is real.** In every mix the share of same-algotype neighbours rises well above both controls midway (peaks 0.59–0.65 against about 0.51 in same-rule controls; none of 1000 recolored series reaches the real peak, p ≤ 0.001).
- **It is mechanical.** Selection's long jumps pump it to the left edge and push the others to the right; slow cells stick together in pairs. A same-rule control where one label simply moves 20 times less often clusters as much as Bubble + Selection.
- **Clusters that survive to the end with repeated values come from the equality rule,** not from a "natural tendency": with a fixed random tie-break they vanish (0.493, chance level).
- **Opposing goals:** one pair truly freezes, another oscillates forever and is only stopped by the swap ceiling; with directions assigned at random rather than by algotype, the large clusters mostly disappear.
- **The authors' own code, run directly:** their threads move in short series of about 5 steps, which agrees with the paper's extra swaps of pure Selection (1055–1093 depending on machine load, against 1095.5 in the paper). The paper's peak heights agree with averaging each run's own maximum rather than with the peak of the mean curve.

---

## What the paper claims

1. **A mixed array still gets sorted.** Its sorting time falls between those of its "pure" components.
2. **Main claim: same-algotype cells cluster together.** The share of same-algotype neighbors is about 50% at the start and at the end, but rises to 65–72% midway. According to the authors, there is no clustering in a control where both "algotypes" are the same rule under different labels.
3. **Left undisturbed, the clusters persist.** With 100 children of only 10 distinct heights, the clusters last until the end.
4. **Conflicting goals lead to a compromise.** If half sort ascending and half descending, the array settles into a stable intermediate state.

---

## What we check

* **Reproducibility:** whether the authors' numbers hold on a deterministic engine where every run can be restored from its seed.
* **Metric and control:** what exactly "share of same-algotype neighbors" measures, and how well the same-rule control separates the effect from chance.
* **Mechanical explanation:** fast algotypes (e.g. Selection) may take their final places earlier while slower ones are still mixed. That alone could raise the share of same-algotype neighbors without any "attraction".

---

<details>
<summary><b>Repository structure and environment setup</b></summary>

```text
.
├── README.md                  # Project description (English — primary, this file)
├── README.ru.md               # Project description (Russian)
├── .github/workflows/pages.yml # Publishes the stand (web/) to GitHub Pages
├── REPORT.md                  # Technical report: results, figures, discrepancies, reproduction (English)
├── REPORT.ru.md               # Technical report (Russian)
├── LICENSE                    # MIT license
├── CITATION.cff               # Citation metadata
├── requirements.txt           # Pinned Python package versions
│
├── src/
│   ├── rng.py                 # Deterministic 64-bit SplitMix64 RNG
│   ├── rng_fast.py            # Bit-exact RNG twin for Numba kernels (@njit, explicit uint64 state)
│   ├── metrics.py             # Disorder rulers: adjacent-neighbor, inversions, Spearman
│   ├── cells.py               # Algotype rules: one move of one cell (Bubble, Insertion, Selection)
│   ├── checks.py              # Input checks shared by both engines (queue, seed, RNG state, limits)
│   ├── engine.py              # Reference Python engine: a whole run from a seed or an explicit queue
│   ├── engine_fast.py         # Fast Numba twin of the engine: same rules, random numbers and stop
│   ├── aggregation.py         # Clustering rulers, same-color runs, 101-point run profile, neighbour episodes
│   ├── aggregation_fast.py    # Numba kernels: incremental pass over all frames and the recoloring loop
│   ├── stats.py               # Recoloring control, three peak indicators, paired bootstrap
│   └── variants.py            # Stage 5 modes: activity, bursts, Selection swapping equals, tie-break, block diagnostics, opposing goals
│
├── experiments/
│   ├── stage4_baseline.py     # Stage 4: pure rules, mixes, same-rule controls, bootstrap and recoloring
│   ├── stage5_mobility.py     # Stage 5, part 1: fast vs slow bubble and the spatial "x-ray" of the mixes
│   ├── stage5_bursts.py       # Stage 5, part 2: "burst" scheduling as a model of the authors' threads
│   ├── stage5_duplicates.py   # Stage 5, part 3: repeated values, blocks of equals and the equality rule
│   ├── stage5_disorder.py     # Stage 5, part 4: opposing goals (ascending vs descending), freeze vs swap ceiling
│   ├── authors_code/          # Wrapper that runs the authors' unmodified code from a separate checkout
│   ├── make_figures.py        # Report figures (English and Russian), drawn only from the JSON results
│   └── export_web_data.py     # Data for the stand: chosen runs replayed by our engine plus summary numbers
│
├── results/                   # JSON output of the full experiment runs (seeds and versions inside)
│   ├── authors_code_run.json  # Summary of the direct runs of the authors' code
│   └── figures/               # Report figures: en/ and ru/
│
├── web/                       # Interactive stand: page, styles, texts (EN/RU), code and exported data
│
└── tests/
    ├── test_cells.py          # Algotype rules: hand-checked moves and the Selection pointer invariant
    ├── test_engine.py         # Engine: reproducibility, start of experiment vs control, stop, inversions
    ├── test_parity.py         # Python vs Numba: bit-exact RNG and attempt-by-attempt equality of runs
    ├── test_aggregation.py    # Rulers on hand-made examples, exact random levels, runs, grid, episodes
    ├── test_aggregation_fast.py # Numba kernels vs naive Python: shuffle, frame counts, recoloring
    ├── test_stats.py          # Recoloring, peaks, bootstrap, and a small Numba run through the pipeline
    ├── test_variants.py       # Activity mode vs the base engine, Python vs Numba, movement counter, strata
    ├── test_stage4.py         # Stage 4 experiment: X|X equals pure X, smoke run, independent recount
    ├── test_stage5_mobility.py # Stage 5, part 1: smoke run, link to the base engine, recount of zones
    ├── test_stage5_bursts.py  # Stage 5, part 2: smoke run, burst length 1 equals the base engine
    ├── test_stage5_duplicates.py # Stage 5, part 3: smoke run, link to the base engine and burst mode
    ├── test_stage5_disorder.py # Stage 5, part 4: smoke run, determinism, completeness of the output
    ├── test_report.py         # Figures are generated, report links exist, key report numbers match the JSON
    └── test_web.py            # Stand data match the engine and the JSON, EN/RU texts complete, no network use
```

The RNG and the rulers are carried over from the previous project without changes to their logic; the Numba RNG functions now have explicit signatures with an unsigned 64-bit state, so a state handed back from Python as a plain integer can no longer be compiled as a signed one.

The algotype rules follow the behavior of the authors' code as is, without fixes (ascending and, for opposing goals, descending; no frozen cells); a cell's color label is stored separately from its rule and never affects its decisions. The tests also check, by exhaustively enumerating every reachable state of small arrays, that a Selection cell's pointer never ends up to the right of the cell.

The engine picks one cell uniformly at random and gives it one attempt; this models the order of moves but does not reproduce the authors' threads. Every run is restored from its seed together with the same experiment parameters: the values, the composition (how many cells carry each label), the rule of each label and the attempt limit. The same seed and composition give the same start for the experiment and its same-rule control, and the use of random numbers is fixed (see the docstring of `src/engine.py`). Attempts and swaps are counted separately; the start is kept apart from the snapshots taken after each swap; a detailed per-attempt history is recorded only on request.

The Numba twin (`src/engine_fast.py`) shares the start preparation with the reference and runs the attempt loop on its own; the tests compare every attempt of both versions — the chosen cell, side or target, action, order of cells, values, rules, labels, pointers, RNG state and both counters — and then the stop reason, the snapshots and the final array, with and without the detailed history.

The measuring tools (`src/aggregation.py`, `src/stats.py`) work for any number of labels. Three clustering rulers are computed side by side, each with its exact random level for any composition: the main one is the share of same-label neighbour pairs out of N − 1 (Figure 8C of the paper); the authors' code divides the same count by N; the literal reading of the Methods counts the cells whose existing neighbours all share their label. The first two differ only in the denominator, so they are not two independent confirmations. Same-color runs (continuous stretches of one label) give the full length distribution, overall and per label; the number of same-label pairs always equals N minus the number of runs. A run is profiled on 101 points of the way by swaps: our grid includes the start, while the authors' grid reproduces their snapshot formula as is, float rounding included. Neighbour episodes record how long each pair of children stays side by side; two neighbours swapping with each other do not break their episode. The recoloring control keeps the recorded moves and randomly redeals the same set of labels to the children at the start; R recolored series are summarized in one pass for all three rulers and for nine neighbour-duration indicators, each with the literal share k / R of recolored series not below the real one and the permutation p-value (k + 1) / (R + 1). The pass over all frames is incremental (only the pairs and cells touched by a swap are updated), and the recoloring loop runs in Numba with the bit-exact SplitMix64 twin and the same order of random draws, so it matches the naive Python reference exactly. A series is summarized by three peak indicators (the peak of the mean curve is the main one); the paired bootstrap resamples whole runs and searches both peaks again in every repeat. All randomness comes from SplitMix64 with an explicit seed; every shortcut (NumPy or Numba) is checked against a naive Python reference.

The stage 5 modes live in a separate module (`src/variants.py`), so the checked modules of stages 2–4 stay untouched. Each label gets an integer activity from 1 to 100 %: a cell of a label below 100 % draws one extra number and skips the attempt with the complementary probability; at 100 % no extra number is drawn, so a run with every label at 100 % is bit-for-bit the run of the base engine. A movement counter splits the run into quarters by completed swaps and counts, per label, attempts, swaps started, moves caused by others, blocked Insertion attempts, Selection pointer steps, and the length and signed direction of moves. Stratified shuffling redeals labels only inside strata (cells already in place vs the rest, the sorted left prefix vs the tail, ten position zones), keeping the exact number of each label in each stratum. Each mode has a Python reference and a Numba twin checked attempt by attempt.

The burst mode models a thread that holds the lock: a randomly chosen cell keeps making attempts while it can still act and while the burst is shorter than a limit; the burst belongs to the cell and follows it after each swap, and with a limit of 1 the run is bit-for-bit the base engine. A general stage 5 run adds a Selection variant that also swaps with equal values (it needs an explicit swap limit, since such swaps do not reduce inversions and can repeat forever), a fixed random tie-break for repeated values, and the exact stop reason. It records swap positions instead of full snapshots and restores any frame by replaying them, so long runs and N = 200 fit in memory. Block diagnostics for repeated values split same-label neighbours into pairs inside blocks of equal values and pairs on block boundaries, shuffle labels inside blocks, profile positions inside a block and track when each cell enters its final block. For opposing goals each cell also carries a sorting direction (the descending rules follow the authors' code literally, including Selection's unreversed comparison), and a run stops as in the authors' code: when no cell wants to move, or at a swap ceiling.

The experiment scripts write one JSON file each to `results/` and are run as `python -m experiments.<name> --out results/<name>.json`; the stage 5 scripts also print a compact summary, or rebuild it from a finished file with `--summary`. A full run takes from about 3 to 16 minutes on 100 seeds per composition. `python -m experiments.make_figures` redraws all report figures from the JSON files.

```bash
# Set up a virtual environment (Python 3.12+)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the tests
.venv/bin/python -m pytest -v

# Run a full experiment (a few minutes)
.venv/bin/python -m experiments.stage5_mobility --out results/stage5_mobility.json

# Redraw the report figures from the JSON results
.venv/bin/python -m experiments.make_figures

# Re-export the stand data, then open web/index.html in a browser
.venv/bin/python -m experiments.export_web_data
```

> **About the authors' original code:** all modules in this repository are written from scratch. The authors' official repository ([`Zhangtaining/cell_research`](https://github.com/Zhangtaining/cell_research)) is used for comparison only and is not included in this project for licensing reasons. To run it directly, the wrapper in `experiments/authors_code/` takes a path to your own checkout of the authors' repository (see Section 5 of the report).

</details>
