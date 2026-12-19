> 🌐 **English** | [Русский](README.ru.md)

# Michael Levin's Chimeric Arrays: An Independent Check

An independent and deterministic check of the second part of *Taining Zhang, Adam Goldstein, Michael Levin — "Classical Sorting Algorithms as a Model of Morphogenesis"* ([arXiv:2401.05375](https://arxiv.org/abs/2401.05375), *Adaptive Behavior* 2025) — **chimeric arrays**. A follow-up to [morphogenesis-in-bubble-sort](https://github.com/barrtmos/morphogenesis-in-bubble-sort), which checked the first part of the paper on Bubble Sort.

> **The idea in 20 seconds:** the same line of 100 children sorting themselves by height, but now each child has its own "habit" — an **algotype**: some act like Bubble Sort, others like Insertion Sort, others like Selection Sort. A child knows neither its own habit nor its neighbors'; there is no "stick with your own kind" rule anywhere. The authors report that during sorting, children with the same habit temporarily cluster together, and they view this as behavior that is not written in the code.
>
> **What this project is about:** checking hands-on whether this picture reproduces, how sound the metric and the control behind it are, and whether it has a simple mechanical explanation.

Work in progress: no experiment results yet. Done so far: the rules of the three algotypes, a reference Python engine that replays a whole run from its seed, its fast Numba twin that matches it attempt by attempt, and the measuring tools for the series (clustering rulers, same-color runs, neighbour durations, the recoloring control and the bootstrap); all covered by tests.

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
│   └── stats.py               # Recoloring control, three peak indicators, paired bootstrap
│
└── tests/
    ├── test_cells.py          # Algotype rules: hand-checked moves and the Selection pointer invariant
    ├── test_engine.py         # Engine: reproducibility, start of experiment vs control, stop, inversions
    ├── test_parity.py         # Python vs Numba: bit-exact RNG and attempt-by-attempt equality of runs
    ├── test_aggregation.py    # Rulers on hand-made examples, exact random levels, runs, grid, episodes
    ├── test_aggregation_fast.py # Numba kernels vs naive Python: shuffle, frame counts, recoloring
    └── test_stats.py          # Recoloring, peaks, bootstrap, and a small Numba run through the pipeline
```

The RNG and the rulers are carried over from the previous project without changes to their logic; the Numba RNG functions now have explicit signatures with an unsigned 64-bit state, so a state handed back from Python as a plain integer can no longer be compiled as a signed one.

The algotype rules follow the behavior of the authors' code as is, without fixes (ascending order, no frozen cells for now); a cell's color label is stored separately from its rule and never affects its decisions. The tests also check, by exhaustively enumerating every reachable state of small arrays, that a Selection cell's pointer never ends up to the right of the cell.

The engine picks one cell uniformly at random and gives it one attempt; this models the order of moves but does not reproduce the authors' threads. Every run is restored from its seed together with the same experiment parameters: the values, the composition (how many cells carry each label), the rule of each label and the attempt limit. The same seed and composition give the same start for the experiment and its same-rule control, and the use of random numbers is fixed (see the docstring of `src/engine.py`). Attempts and swaps are counted separately; the start is kept apart from the snapshots taken after each swap; a detailed per-attempt history is recorded only on request.

The Numba twin (`src/engine_fast.py`) shares the start preparation with the reference and runs the attempt loop on its own; the tests compare every attempt of both versions — the chosen cell, side or target, action, order of cells, values, rules, labels, pointers, RNG state and both counters — and then the stop reason, the snapshots and the final array, with and without the detailed history. The burst mode is not written yet.

The measuring tools (`src/aggregation.py`, `src/stats.py`) work for any number of labels. Three clustering rulers are computed side by side, each with its exact random level for any composition: the main one is the share of same-label neighbour pairs out of N − 1 (Figure 8C of the paper); the authors' code divides the same count by N; the literal reading of the Methods counts the cells whose existing neighbours all share their label. The first two differ only in the denominator, so they are not two independent confirmations. Same-color runs (continuous stretches of one label) give the full length distribution, overall and per label; the number of same-label pairs always equals N minus the number of runs. A run is profiled on 101 points of the way by swaps: our grid includes the start, while the authors' grid reproduces their snapshot formula as is, float rounding included. Neighbour episodes record how long each pair of children stays side by side; two neighbours swapping with each other do not break their episode. The recoloring control keeps the recorded moves and randomly redeals the same set of labels to the children at the start; R recolored series are summarized in one pass for all three rulers and for nine neighbour-duration indicators, each with the literal share k / R of recolored series not below the real one and the permutation p-value (k + 1) / (R + 1). The pass over all frames is incremental (only the pairs and cells touched by a swap are updated), and the recoloring loop runs in Numba with the bit-exact SplitMix64 twin and the same order of random draws, so it matches the naive Python reference exactly. A series is summarized by three peak indicators (the peak of the mean curve is the main one); the paired bootstrap resamples whole runs and searches both peaks again in every repeat. All randomness comes from SplitMix64 with an explicit seed; every shortcut (NumPy or Numba) is checked against a naive Python reference.

```bash
# Set up a virtual environment (Python 3.12+)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Run the tests
.venv/bin/python -m pytest -v
```

> **About the authors' original code:** all modules in this repository are being written from scratch. The authors' official repository ([`Zhangtaining/cell_research`](https://github.com/Zhangtaining/cell_research)) is used for comparison only and is not included in this project for licensing reasons.

</details>
