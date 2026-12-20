"""Генерация 7 пар графиков для технического отчёта (задания 11 и 13).

Все числа наших опытов и запуска кода авторов читаются строго из шести готовых JSON
в ``results/``. Цифры статьи Zhang, Goldstein, Levin (arXiv:2401.05375v1) собраны
в одном явном блоке ``PAPER`` с указанием страницы и рисунка. Те цифры ``PAPER``,
которые продублированы в ``config.paper`` файлов ``stage5_bursts.json`` и
``stage5_duplicates.json``, сверяются с ними в ``tests/test_report.py``.

Запуск:
    .venv/bin/python -m experiments.make_figures
    .venv/bin/python -m experiments.make_figures --results results --out results/figures
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Явный блок цифр статьи Zhang, Goldstein, Levin (arXiv:2401.05375v1)
# ---------------------------------------------------------------------------

PAPER = {
    "swaps": {  # p. 13, Fig. 8B (n=100 replicates)
        "B|B": {"value": 2448.8, "source": "p. 13, Fig. 8B"},
        "I|I": {"value": 2482.8, "source": "p. 13, Fig. 8B"},
        "S|S": {"value": 1095.5, "source": "p. 13, Fig. 8B"},
        "B+I": {"value": 2476.02, "source": "p. 13, Fig. 8B"},
        "B+S": {"value": 1740.9, "source": "p. 13, Fig. 8B"},
        "I+S": {"value": 1534.77, "source": "p. 13, Fig. 8B"},
    },
    "peaks": {  # p. 14, Fig. 8A (maximal levels and % of the way)
        "B+S": {"value": 0.72, "percent": 42, "source": "p. 14, Fig. 8A"},
        "B+I": {"value": 0.65, "percent": 21, "source": "p. 14, Fig. 8A"},
        "I+S": {"value": 0.69, "percent": 19, "source": "p. 14, Fig. 8A"},
        "B+I+S": {"value": 0.62, "percent": 22, "source": "p. 14, Fig. 8A"},
    },
    "control_peaks": {  # p. 13, Fig. 8A (negative control peaks, N=100)
        "B+I": {"value": 0.61, "std": 0.04, "source": "p. 13, Fig. 8A"},
        "B+S": {"value": 0.65, "std": 0.05, "source": "p. 13, Fig. 8A"},
        "I+S": {"value": 0.57, "std": 0.04, "source": "p. 13, Fig. 8A"},
    },
    "control_range": {"low": 0.57, "high": 0.65, "source": "p. 13, Fig. 8A"},
    "duplicates_final": {  # p. 14, Fig. 8E (100 cells, 10x10 duplicates, n=100)
        "B+S": {"value": 0.65, "source": "p. 14, Fig. 8E"},
        "I+S": {"value": 0.70, "source": "p. 14, Fig. 8E"},
    },
    "duplicates_max": {  # p. 14, Fig. 8D (maximal levels and % of the way)
        "B+S": {"value": 0.69, "percent": 100, "source": "p. 14, Fig. 8D"},
        "B+I": {"value": 0.63, "percent": 13, "source": "p. 14, Fig. 8D"},
        "I+S": {"value": 0.71, "percent": 100, "source": "p. 14, Fig. 8D"},
    },
    "disorder_sortedness": {  # p. 15, Fig. 9 (final Sortedness values)
        "S↑+B↓": {"value": 42.5, "source": "p. 15, Fig. 9"},
        "B↑+I↓": {"value": 73.73, "source": "p. 15, Fig. 9"},
        "I↑+S↓": {"value": 38.31, "source": "p. 15, Fig. 9"},
    },
}

FIGURE_FILES = (
    "01_baseline_curves.png",
    "02_peaks_and_rulers.png",
    "03_mobility_and_stratification.png",
    "04_bursts_schedule.png",
    "05_duplicates_blocks.png",
    "06_opposing_goals.png",
    "07_authors_code_run.png",
)

# Единая цветовая палитра (Okabe–Ito, читаемая при дальтонизме и на белом фоне).
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#555555"
C_LGRAY = "#B8B8B8"
C_RED = "#B2182B"

MIX_COLORS = {
    "B+S": C_BLUE,
    "B+I": C_TEAL,
    "I+S": C_ORANGE,
    "B+I+S": C_PURPLE,
}

RULE_SHORT = {
    "en": {"bubble": "B", "insertion": "I", "selection": "S"},
    "ru": {"bubble": "П", "insertion": "Вст", "selection": "Выб"},
}

RULE_FULL = {
    "en": {"bubble": "Bubble", "insertion": "Insertion", "selection": "Selection"},
    "ru": {"bubble": "Пузырёк", "insertion": "Вставка", "selection": "Выбор"},
}

COMP_LABEL = {
    "en": {
        "B+S": "B+S", "B+I": "B+I", "I+S": "I+S", "B+I+S": "B+I+S",
        "B|B": "B|B", "I|I": "I|I", "S|S": "S|S",
        "B|B|B": "B|B|B", "I|I|I": "I|I|I", "S|S|S": "S|S|S",
    },
    "ru": {
        "B+S": "П+Выб", "B+I": "П+Вст", "I+S": "Вст+Выб", "B+I+S": "П+Вст+Выб",
        "B|B": "П|П", "I|I": "Вст|Вст", "S|S": "Выб|Выб",
        "B|B|B": "П|П|П", "I|I|I": "Вст|Вст|Вст", "S|S|S": "Выб|Выб|Выб",
    },
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, out_path: Path, dpi: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for d in (out_path.parent.parent, out_path.parent):
        if d.exists():
            os.chmod(d, 0o755)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    os.chmod(out_path, 0o644)
    plt.close(fig)


def _boot_lookup(entries: list[dict], key_fn) -> dict:
    return {key_fn(e): e["result"] for e in entries}


def _p_label(p: float, repeats: int, lang: str) -> str:
    floor = 1.0 / (repeats + 1)
    if p <= floor + 1e-12:
        return "p ≤ 0.001" if lang == "en" else "p ≤ 0.001"
    return f"p = {p:.3f}"


def _setup_pair_label(algotypes: dict[str, str], directions: str, lang: str) -> str:
    """Подпись состава в опыте 10 строго по ``algotypes`` (а не по номеру метки)."""
    a0 = RULE_SHORT[lang][algotypes["0"]]
    a1 = RULE_SHORT[lang][algotypes["1"]]
    if directions == "by_type":
        return f"{a0}↑+{a1}↓"
    return f"{a0}+{a1}"


def _label_of_rule(algotypes: dict[str, str], rule: str) -> str:
    for lab, r in algotypes.items():
        if r == rule:
            return lab
    raise KeyError(f"правило {rule!r} не найдено в {algotypes!r}")


# ---------------------------------------------------------------------------
# График 1: Базовые кривые агрегации (stage4_baseline.json)
# ---------------------------------------------------------------------------


def plot_01_baseline(d4: dict, out_path: Path, lang: str, dpi: int) -> None:
    mixes = [
        ("B+S", ("B|B", "S|S")),
        ("B+I", ("B|B", "I|I")),
        ("I+S", ("I|I", "S|S")),
        ("B+I+S", ("B|B|B", "I|I|I", "S|S|S")),
    ]
    boot = _boot_lookup(
        d4["bootstrap"],
        lambda e: (e["experiment"], e["control"], e["grid"], e["ruler"]),
    )
    x = np.arange(101)
    recol_r = d4["config"]["recolor_repeats"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.4), sharex=True)
    ctrl_style_by_rule = {
        "bubble": ("#444444", "--", 1.35),
        "insertion": ("#7A7A7A", "-.", 1.35),
        "selection": ("#8C6D46", (0, (3, 1, 1, 1)), 1.35),
    }

    for ax, (mix, ctrls) in zip(axes.flat, mixes):
        comp = d4["compositions"][mix]
        main_p = comp["aggregation"]["grids"]["main"]["pairs"]
        pk = main_p["peaks"]
        curve = np.array(main_p["mean_curve"])
        rand = comp["aggregation"]["random_level"]["pairs"]["value"]

        # 95% полоса бутстрепа смеси (из первого сравнения).
        b_res = boot[(mix, ctrls[0], "main", "pairs")]
        lo = np.array(b_res["curve"]["low"])
        hi = np.array(b_res["curve"]["high"])

        # 95% коридор перекрашивания.
        rc_p = comp["recolor"]["rulers"]["pairs"]
        rc_lo = np.array(rc_p["curve"]["low"])
        rc_hi = np.array(rc_p["curve"]["high"])
        rc_p_val = rc_p["indicators"]["peak"]["p_value"]

        col = MIX_COLORS[mix]
        ax.fill_between(x, rc_lo, rc_hi, color=C_LGRAY, alpha=0.45)
        ax.axhline(rand, color="black", linestyle=":", linewidth=1.05, alpha=0.75)
        for ctrl in ctrls:
            rule = d4["compositions"][ctrl]["algotypes"]["0"]
            cc, ls, lw = ctrl_style_by_rule[rule]
            c_curve = np.array(d4["compositions"][ctrl]["aggregation"]["grids"]["main"]["pairs"]["mean_curve"])
            ax.plot(x, c_curve, color=cc, linestyle=ls, linewidth=lw)

        ax.fill_between(x, lo, hi, color=col, alpha=0.22)
        ax.plot(x, curve, color=col, linewidth=2.2)
        ax.scatter([pk["peak_percent"]], [pk["peak"]], color=col, s=36, zorder=5)

        paper_pk = PAPER["peaks"][mix]
        ax.scatter(
            [paper_pk["percent"]], [paper_pk["value"]],
            marker="D", s=46, facecolor="white", edgecolor=C_RED, linewidth=1.6, zorder=6,
        )

        p_txt = _p_label(rc_p_val, recol_r, lang)
        ann = (
            f"Peak: {pk['peak']:.3f} @ {pk['peak_percent']}% ({p_txt})\n"
            f"Paper: {paper_pk['value']:.2f} @ {paper_pk['percent']}% | rand: {rand:.3f}"
            if lang == "en"
            else f"Пик: {pk['peak']:.3f} @ {pk['peak_percent']}% ({p_txt})\n"
                 f"Статья: {paper_pk['value']:.2f} @ {paper_pk['percent']}% | случ.: {rand:.3f}"
        )
        ax.text(
            0.98, 0.96, ann, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
        )

        n_cells = comp["n"]
        ax.set_title(f"{COMP_LABEL[lang][mix]}  (N = {n_cells})")
        if mix == "B+I+S":
            ax.set_ylim(0.28, 0.66)
        else:
            ax.set_ylim(0.45, 0.76)
        ax.set_xlim(0, 100)

    for ax in axes[1, :]:
        ax.set_xlabel("Progress (% of swaps, Grid.MAIN)" if lang == "en" else "Ход сортировки (% обменов, Grid.MAIN)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Same-algotype neighbor share (PAIRS)" if lang == "en" else "Доля своих соседних пар (PAIRS)")

    # Единая общая легенда вынесена за пределы панелей (внизу), не закрывает контроли.
    handles = [
        Line2D([0], [0], color=C_BLUE, lw=2.2,
               label=("Chimeric mix mean (shaded: 95% boot CI)" if lang == "en" else "Смесь, средняя кривая (полоса: 95% ДИ бутстрепа)")),
        Patch(facecolor=C_LGRAY, alpha=0.55,
              label=("Recoloring 95% corridor" if lang == "en" else "Перекрашивание, 95% коридор")),
        Line2D([0], [0], color="black", ls=":", lw=1.1,
               label=("Theoretical random level" if lang == "en" else "Теоретический случайный уровень")),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=C_RED,
               markeredgewidth=1.6, markersize=6.5,
               label=("Paper peak (AUTHORS, p. 14)" if lang == "en" else "Пик статьи (AUTHORS, с. 14)")),
        Line2D([0], [0], color=ctrl_style_by_rule["bubble"][0], ls=ctrl_style_by_rule["bubble"][1], lw=1.35,
               label=("Control B|B / B|B|B" if lang == "en" else "Контроль П|П / П|П|П")),
        Line2D([0], [0], color=ctrl_style_by_rule["insertion"][0], ls=ctrl_style_by_rule["insertion"][1], lw=1.35,
               label=("Control I|I / I|I|I" if lang == "en" else "Контроль Вст|Вст / Вст|Вст|Вст")),
        Line2D([0], [0], color=ctrl_style_by_rule["selection"][0], ls=ctrl_style_by_rule["selection"][1], lw=1.35,
               label=("Control S|S / S|S|S" if lang == "en" else "Контроль Выб|Выб / Выб|Выб|Выб")),
    ]

    title = (
        "Single-step chimeric sorting: aggregation curves (Grid.MAIN / PAIRS, 100 seeds)"
        if lang == "en"
        else "Одношаговая химерная сортировка: кривые агрегации (Grid.MAIN / PAIRS, 100 раскладок)"
    )
    subtitle = (
        "Paper diamonds show published peaks (AUTHORS ruler, p. 14, Fig. 8A; differs from PAIRS by ~0.005–0.007)"
        if lang == "en"
        else "Ромбы — пики статьи (линейка AUTHORS, с. 14, рис. 8A; отличается от PAIRS на ~0.005–0.007)"
    )
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.938, subtitle, ha="center", fontsize=9, color=C_GRAY)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4 if lang == "en" else 3, frameon=True, framealpha=0.95, fontsize=8.3)
    fig.tight_layout(rect=(0, 0.09 if lang == "en" else 0.115, 1, 0.92))
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 2: Три показателя пика и диапазон контролей статьи (stage4_baseline.json)
# ---------------------------------------------------------------------------


def plot_02_peaks_and_rulers(d4: dict, out_path: Path, lang: str, dpi: int) -> None:
    order = ["B+S", "B+I", "I+S", "B|B", "I|I", "S|S", "B+I+S", "B|B|B"]
    x = np.arange(len(order))
    w = 0.26

    p_mean, p_grid, p_frame = [], [], []
    for name in order:
        pk = d4["compositions"][name]["aggregation"]["grids"]["authors"]["authors"]["peaks"]
        p_mean.append(pk["peak"])
        p_grid.append(pk["mean_grid_max"])
        p_frame.append(pk["mean_frame_max"])

    fig, ax = plt.subplots(figsize=(11.5, 5.4))

    # Полоса контрольных пиков из текста статьи (0.57–0.65) на области парных составов.
    c_lo = PAPER["control_range"]["low"]
    c_hi = PAPER["control_range"]["high"]
    ax.axhspan(
        c_lo, c_hi, xmin=0.0, xmax=0.75, color=C_RED, alpha=0.11, zorder=0,
        label=(
            f"Paper control peaks in text ({c_lo:.2f}–{c_hi:.2f}, p. 13)"
            if lang == "en"
            else f"Контрольные пики в тексте статьи ({c_lo:.2f}–{c_hi:.2f}, с. 13)"
        ),
    )

    b1 = ax.bar(
        x - w, p_mean, width=w, color=C_BLUE,
        label=("Peak of mean curve" if lang == "en" else "Пик средней кривой"),
    )
    b2 = ax.bar(
        x, p_grid, width=w, color=C_SKY,
        label=("Mean individual max (101 points)" if lang == "en" else "Средний личный макс. (101 точка)"),
    )
    b3 = ax.bar(
        x + w, p_frame, width=w, color=C_GOLD,
        label=("Mean individual max (all frames)" if lang == "en" else "Средний личный макс. (все кадры)"),
    )

    # Отметки пиков статьи для смесей (над столбцом пика средней кривой).
    paper_x, paper_y = [], []
    for idx, name in enumerate(order):
        if name in PAPER["peaks"]:
            paper_x.append(idx - w)
            paper_y.append(PAPER["peaks"][name]["value"])
    ax.scatter(
        paper_x, paper_y, marker="D", s=54, facecolor="white", edgecolor=C_RED,
        linewidth=1.6, zorder=6,
        label=("Paper mix peak (p. 14)" if lang == "en" else "Пик смеси в статье (с. 14)"),
    )

    # Случайные уровни (линейка AUTHORS): 0.490 для пар и 0.323 для тройных.
    rand_pair = d4["compositions"]["B+S"]["aggregation"]["random_level"]["authors"]["value"]
    rand_triple = d4["compositions"]["B+I+S"]["aggregation"]["random_level"]["authors"]["value"]
    ax.hlines(rand_pair, -0.5, 5.5, colors="black", linestyles=":", linewidth=1.1,
              label=(f"Random level (50/50: {rand_pair:.3f}; 33×3: {rand_triple:.3f})"
                     if lang == "en" else f"Случайный уровень (50/50: {rand_pair:.3f}; 33×3: {rand_triple:.3f})"))
    ax.hlines(rand_triple, 5.5, 7.5, colors="black", linestyles=":", linewidth=1.1)

    ax.axvline(2.5, color="#CCCCCC", linestyle="-", linewidth=1.0)
    ax.axvline(5.5, color="#888888", linestyle="--", linewidth=1.1)

    for bar in b1:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h - 0.008, f"{h:.3f}",
            ha="center", va="top", fontsize=7.2, rotation=90, color="white", fontweight="bold",
        )
    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}",
                ha="center", va="bottom", fontsize=7.1, rotation=90, color="#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([COMP_LABEL[lang][n] for n in order])
    ax.set_ylim(0.25, 0.80)
    ax.set_ylabel("Aggregation (Grid.AUTHORS / AUTHORS)" if lang == "en" else "Агрегация (Grid.AUTHORS / AUTHORS)")
    ctrl_g = [d4["compositions"][n]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["mean_grid_max"]
              for n in ("B|B", "I|I", "S|S")]
    ctrl_f = [d4["compositions"][n]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["mean_frame_max"]
              for n in ("B|B", "I|I", "S|S")]
    ax.set_title(
        f"Why flat controls look like {min(ctrl_g):.2f}–{max(ctrl_f):.2f}: peak of mean curve vs mean individual maxima"
        if lang == "en"
        else f"Почему плоские контроли дают {min(ctrl_g):.2f}–{max(ctrl_f):.2f}: пик средней кривой против личных максимумов",
        fontweight="bold",
    )

    # Подписи групп сверху.
    g_labels = (
        [("Pair mixes (N=100)", 1.0), ("Pair controls (N=100)", 4.0), ("Triple (N=99)", 6.5)]
        if lang == "en"
        else [("Парные смеси (N=100)", 1.0), ("Парные контроли (N=100)", 4.0), ("Тройные (N=99)", 6.5)]
    )
    for txt, xpos in g_labels:
        ax.text(xpos, 0.775, txt, ha="center", va="top", fontsize=9, fontweight="bold", color=C_GRAY)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=True, framealpha=0.92, ncol=3)
    fig.tight_layout()
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 3: Подвижность и расслоение по 10 зонам (stage5_mobility.json)
# ---------------------------------------------------------------------------


def plot_03_mobility(d7: dict, out_path: Path, lang: str, dpi: int) -> None:
    levels = [100, 75, 50, 25, 10, 5]
    boot = _boot_lookup(d7["bootstrap"], lambda e: (e["experiment"], e["ruler"]))
    recol_r = d7["config"]["recolor_repeats"]

    peaks_v, ci_lo, ci_hi, p_vals = [], [], [], []
    for p in levels:
        name = f"B|B@{p}"
        s = d7["setups"][name]
        est = s["aggregation"]["pairs"]["peaks"]["peak"]
        peaks_v.append(est)
        if p == 100:
            iv = boot[("B|B@75", "pairs")]["control_peaks"]["peak"]
        else:
            iv = boot[(name, "pairs")]["peaks"]["peak"]
        ci_lo.append(est - iv["low"])
        ci_hi.append(iv["high"] - est)
        p_vals.append(s["recolor"]["rulers"]["pairs"]["indicators"]["peak"]["p_value"])

    bs_peak = d7["setups"]["B+S"]["aggregation"]["pairs"]["peaks"]["peak"]
    rand_pair = d7["setups"]["B|B@100"]["aggregation"]["random_level"]["pairs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Левая панель: пузырёк против медленного пузырька.
    xi = np.arange(len(levels))
    ax1.errorbar(
        xi, peaks_v, yerr=[ci_lo, ci_hi], fmt="-o", color=C_BLUE, linewidth=2.0,
        markersize=6.5, capsize=4, zorder=4,
        label=("Slow-Bubble peak (PAIRS, 95% boot CI)" if lang == "en" else "Пик «медленного пузырька» (PAIRS, 95% ДИ)"),
    )
    ax1.axhline(
        bs_peak, color=C_ORANGE, linestyle="--", linewidth=1.6,
        label=(f"B+S mix peak ({bs_peak:.3f})" if lang == "en" else f"Пик смеси П+Выб ({bs_peak:.3f})"),
    )
    ax1.axhline(
        rand_pair, color="black", linestyle=":", linewidth=1.1,
        label=(f"Random level ({rand_pair:.3f})" if lang == "en" else f"Случайный уровень ({rand_pair:.3f})"),
    )
    for idx, (val, hi_e, pv) in enumerate(zip(peaks_v, ci_hi, p_vals)):
        star = "*" if pv <= 1.0 / (recol_r + 1) + 1e-12 else ""
        ax1.text(idx, val + hi_e + 0.004, f"{val:.3f}{star}", ha="center", va="bottom", fontsize=8.3)

    ax1.set_xticks(xi)
    ax1.set_xticklabels([f"{p}%" for p in levels])
    ax1.set_xlabel("Activity of slow Bubble label (label 0 = 100%)" if lang == "en" else "Активность медленной метки (метка 0 = 100%)")
    ax1.set_ylabel("Peak of mean curve (Grid.MAIN / PAIRS)" if lang == "en" else "Пик средней кривой (Grid.MAIN / PAIRS)")
    ax1.set_ylim(0.485, 0.625)
    ax1.set_title(
        "A. Mobility gap alone creates clusters (same rule)"
        if lang == "en"
        else "А. Разница в подвижности создаёт кучки (одно правило)",
        fontweight="bold",
    )
    note_star = "* p ≤ 0.001 (recoloring, 1000 repeats)" if lang == "en" else "* p ≤ 0.001 (перекрашивание, 1000 повторов)"
    ax1.text(0.02, 0.03, note_star, transform=ax1.transAxes, fontsize=8, color=C_GRAY)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Правая панель: карта 10 зон в точке пика.
    zones_x = np.arange(1, 11)
    curves_spec = [
        ("I+S", "selection", C_ORANGE, "-o"),
        ("B+S", "selection", C_BLUE, "-s"),
        ("B+I+S", "selection", C_PURPLE, "-^"),
        ("B+I", "bubble", C_TEAL, "--D"),
        ("B|B@5", "fast", C_GRAY, ":x"),
    ]
    explained_lines = []
    a_vals = []
    for setup_name, target, col, fmt in curves_spec:
        s = d7["setups"][setup_name]
        zblock = s["xray"]["zones"]
        pk_pct = zblock["peak_percent"]
        pts = zblock["points"]["peak"]
        if target == "fast":
            lab = next(k for k, v in pts.items() if v["role"] == "fast")
            role_txt = "fast B" if lang == "en" else "быстр. П"
            disp = "B|B@5" if lang == "en" else "П|П@5%"
        else:
            lab = _label_of_rule(s["algotypes"], target)
            role_txt = RULE_SHORT[lang][target]
            disp = COMP_LABEL[lang][setup_name]
        shares = pts[lab]["shares"]
        st = s["xray"]["strata"]
        ex_c = st["partitions"]["zones"][str(pk_pct)]["explained_share"]
        ex_a = st["partitions"]["in_place"][str(pk_pct)]["explained_share"]
        a_vals.append(ex_a)
        lbl = f"{disp} ({role_txt}, C={100 * ex_c:.0f}%)"
        ax2.plot(zones_x, shares, fmt, color=col, linewidth=1.9, markersize=5.2, label=lbl)
        explained_lines.append((disp, ex_c, ex_a))

    ax2.axhline(0.5, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax2.axhline(1 / 3, color=C_PURPLE, linestyle=":", linewidth=0.9, alpha=0.55)
    ax2.set_xticks(zones_x)
    ax2.set_xlabel("Array zone at peak (left → right)" if lang == "en" else "Зона очереди в точке пика (слева → направо)")
    ax2.set_ylabel("Algotype share in zone" if lang == "en" else "Доля алготипа в зоне")
    ax2.set_ylim(0.0, 0.95)
    ax2.set_title(
        "B. Spatial stratification at peak (10 zones, Grid.MAIN)"
        if lang == "en"
        else "Б. Пространственное расслоение в точке пика (10 зон, Grid.MAIN)",
        fontweight="bold",
    )
    a_lo = 100 * min(a_vals)
    a_hi = 100 * max(a_vals)
    bb5_pk = str(d7["setups"]["B|B@5"]["xray"]["zones"]["peak_percent"])
    bb5_c = 100 * d7["setups"]["B|B@5"]["xray"]["strata"]["partitions"]["zones"][bb5_pk]["explained_share"]
    box_txt = (
        f"Partition A (in-place): {a_lo:.0f}–{a_hi:.0f}% explained\n"
        f"Partition C (10 zones): shown in legend\n"
        f"(B|B@5 = {bb5_c:.0f}% local-run baseline)"
        if lang == "en"
        else f"Разбиение A («на месте»): {a_lo:.0f}–{a_hi:.0f}% объясн.\n"
             f"Разбиение C (10 зон): указано в легенде\n"
             f"(П|П@5% = {bb5_c:.0f}% — фон локальных серий)"
    )
    ax2.text(
        0.02, 0.03, box_txt, transform=ax2.transAxes, fontsize=7.9, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 4: Режим «заходами» — вклад планировщика (stage5_bursts.json)
# ---------------------------------------------------------------------------


def plot_04_bursts(d8: dict, out_path: Path, lang: str, dpi: int) -> None:
    limits = d8["config"]["limits"]
    unlim = d8["config"]["unlimited_burst"]
    tags = ["∞" if lim == unlim else str(lim) for lim in limits]
    keys_suffix = ["inf" if lim == unlim else str(lim) for lim in limits]
    xi = np.arange(len(limits))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.1))

    # Левая панель: обмены чистого Выбора (S|S).
    sw_mean = [d8["setups"][f"S|S@{suf}"]["sorting"]["swaps"]["mean"] for suf in keys_suffix]
    sw_std = [d8["setups"][f"S|S@{suf}"]["sorting"]["swaps"]["std"] for suf in keys_suffix]
    paper_ss = PAPER["swaps"]["S|S"]["value"]

    ax1.errorbar(
        xi, sw_mean, yerr=sw_std, fmt="-o", color=C_BLUE, linewidth=2.1,
        markersize=6.5, capsize=4,
        label=("Pure Selection S|S (mean ± std)" if lang == "en" else "Чистый Выбор Выб|Выб (среднее ± std)"),
    )
    ax1.axhline(
        paper_ss, color=C_RED, linestyle="--", linewidth=1.6,
        label=(f"Paper Selection swaps ({paper_ss:.1f}, p. 13)" if lang == "en" else f"Выбор в статье ({paper_ss:.1f}, с. 13)"),
    )
    for idx, (m, sd) in enumerate(zip(sw_mean, sw_std)):
        ax1.text(idx, m + sd + 10, f"{m:.1f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#222222")

    ax1.set_xticks(xi)
    ax1.set_xticklabels(tags)
    ax1.set_xlabel("Burst limit (attempts per turn)" if lang == "en" else "Длина захода (попыток подряд)")
    ax1.set_ylabel("Swaps to sort (N = 100, 100 seeds)" if lang == "en" else "Обмены до сортировки (N = 100, 100 раскладок)")
    ax1.set_ylim(880, 1325)
    ax1.set_title(
        "A. Pure Selection swaps cross paper value between burst 5 and 20"
        if lang == "en"
        else "А. Обмены чистого Выбора: статья между длиной захода 5 и 20",
        fontweight="bold", fontsize=10.3,
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Правая панель: пики средней кривой (Grid.AUTHORS / AUTHORS).
    mixes = ["B+S", "I+S", "B+I", "B+I+S"]
    markers = {"B+S": "o", "I+S": "s", "B+I": "D", "B+I+S": "^"}
    for mix in mixes:
        ys = [
            d8["setups"][f"{mix}@{suf}"]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
            for suf in keys_suffix
        ]
        col = MIX_COLORS[mix]
        ax2.plot(xi, ys, f"-{markers[mix]}", color=col, linewidth=2.1, markersize=6.0,
                 label=COMP_LABEL[lang][mix])
        p_val = PAPER["peaks"][mix]["value"]
        ax2.scatter([len(limits) - 0.55], [p_val], marker="D", s=46, facecolor="white",
                    edgecolor=col, linewidth=1.7, zorder=6)
        ax2.hlines(p_val, len(limits) - 0.85, len(limits) - 0.55, colors=col, linestyles=":", linewidth=1.3)
        ax2.text(len(limits) - 0.45, p_val, f"{p_val:.2f}", va="center", ha="left",
                 fontsize=8.2, color=col, fontweight="bold")
        # Подпись крайних точек (1 и ∞) для B+S и остальных.
        if mix == "B+S":
            ax2.text(0, ys[0] - 0.014, f"{ys[0]:.3f}", ha="center", va="top", fontsize=8, color=col, fontweight="bold")
            ax2.text(len(limits) - 1, ys[-1] + 0.008, f"{ys[-1]:.3f}", ha="center", va="bottom",
                     fontsize=8, color=col, fontweight="bold")
        elif mix == "I+S":
            ax2.text(0, ys[0] + 0.008, f"{ys[0]:.3f}", ha="center", va="bottom", fontsize=8, color=col)
            ax2.text(len(limits) - 1, ys[-1] + 0.007, f"{ys[-1]:.3f}", ha="center", va="bottom", fontsize=8, color=col)

    ax2.set_xticks(list(xi) + [len(limits) - 0.55])
    ax2.set_xticklabels(tags + ["Paper" if lang == "en" else "Статья"])
    ax2.set_xlim(-0.35, len(limits) + 0.05)
    ax2.set_ylim(0.45, 0.75)
    ax2.set_xlabel("Burst limit (attempts per turn)" if lang == "en" else "Длина захода (попыток подряд)")
    ax2.set_ylabel("Peak of mean curve (Grid.AUTHORS / AUTHORS)" if lang == "en" else "Пик средней кривой (Grid.AUTHORS / AUTHORS)")
    bs_1 = d8["setups"]["B+S@1"]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
    bs_inf = d8["setups"]["B+S@inf"]["aggregation"]["grids"]["authors"]["authors"]["peaks"]["peak"]
    ax2.set_title(
        f"B. Bursts lift B+S ({bs_1:.3f} → {bs_inf:.3f}) and restore paper ordering"
        if lang == "en"
        else f"Б. Заходы поднимают П+Выб ({bs_1:.3f} → {bs_inf:.3f}) и порядок статьи",
        fontweight="bold", fontsize=10.3,
    )
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2)

    fig.tight_layout()
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 5: Повторы и профиль позиций внутри блока (stage5_duplicates.json)
# ---------------------------------------------------------------------------


def plot_05_duplicates(d9: dict, out_path: Path, lang: str, dpi: int) -> None:
    mixes = ["B+S", "I+S", "B+I"]
    boot = _boot_lookup(d9["bootstrap"], lambda e: (e["experiment"], e["grid"], e["ruler"]))
    # В bootstrap у каждой смеси два контроля; финальный ДИ самой смеси одинаков у обоих.
    boot_first = {}
    for e in d9["bootstrap"]:
        k = (e["experiment"], e["grid"], e["ruler"])
        boot_first.setdefault(k, e["result"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Левая панель: финальная агрегация (PAIRS) при 10×10 (@1, @∞), 10×20 (@1) и C2 (@1).
    groups = [
        ("A", "1", C_BLUE, "10×10 (N=100, burst 1)" if lang == "en" else "10×10 (N=100, заход 1)"),
        ("A", "inf", C_SKY, "10×10 (N=100, burst ∞)" if lang == "en" else "10×10 (N=100, заход ∞)"),
        ("B", "1", C_ORANGE, "10×20 (N=200, burst 1)" if lang == "en" else "10×20 (N=200, заход 1)"),
        ("C2", "1", C_GRAY, "C2 tie-break (N=100, burst 1)" if lang == "en" else "C2 разр. ничьих (N=100, заход 1)"),
    ]
    xi = np.arange(len(mixes))
    w = 0.19
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(groups))

    for (blk, brst, col, lbl), off in zip(groups, offsets):
        vals, lo_e, hi_e = [], [], []
        for mix in mixes:
            sname = f"{blk}:{mix}@{brst}"
            est = d9["setups"][sname]["aggregation"]["grids"]["main"]["pairs"]["final"]
            iv = boot_first[(sname, "main", "pairs")]["final"]
            vals.append(est)
            lo_e.append(est - iv["low"])
            hi_e.append(iv["high"] - est)
        bars = ax1.bar(xi + off, vals, width=w, color=col, yerr=[lo_e, hi_e], capsize=2.5,
                       error_kw={"linewidth": 1.0}, label=lbl)
        for bar, v, he in zip(bars, vals, hi_e):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + he + 0.008, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=7.2, rotation=90)

    # Отметки финиша статьи для B+S (0.65) и I+S (0.70).
    for idx, mix in enumerate(mixes):
        if mix in PAPER["duplicates_final"]:
            pv = PAPER["duplicates_final"][mix]["value"]
            ax1.scatter([idx - 1.5 * w], [pv], marker="D", s=44, facecolor="white",
                        edgecolor=C_RED, linewidth=1.6, zorder=6,
                        label=("Paper final (AUTHORS, p. 14)" if lang == "en" else "Финиш статьи (AUTHORS, с. 14)")
                        if idx == 0 else None)

    rand_a = d9["setups"]["A:B+S@1"]["aggregation"]["random_level"]["pairs"]
    ax1.axhline(rand_a, color="black", linestyle=":", linewidth=1.1,
                label=(f"Random level ({rand_a:.3f})" if lang == "en" else f"Случайный уровень ({rand_a:.3f})"))

    ax1.set_xticks(xi)
    ax1.set_xticklabels([COMP_LABEL[lang][m] for m in mixes])
    ax1.set_ylim(0.44, 0.93)
    ax1.set_ylabel("Final aggregation at 100% (Grid.MAIN / PAIRS)" if lang == "en" else "Финальная агрегация на 100% (Grid.MAIN / PAIRS)")
    ax1.set_title(
        "A. Final clustering depends on block size and vanishes under tie-break"
        if lang == "en"
        else "А. Финишные кучки зависят от блока и исчезают при tie-break",
        fontweight="bold", fontsize=10.1,
    )
    c1_sorted = sum(
        int(round(d9["setups"][k]["sorting"]["sorted_share"] * d9["setups"][k]["sorting"]["runs"]))
        for k in d9["setups"] if k.startswith("C1:")
    )
    c1_total = sum(d9["setups"][k]["sorting"]["runs"] for k in d9["setups"] if k.startswith("C1:"))
    c1_note = (
        f"C1 (Selection swaps equals):\n{c1_sorted}/{c1_total} runs sorted"
        if lang == "en"
        else f"C1 (Выбор меняется с равными):\nзавершено {c1_sorted}/{c1_total}"
    )
    ax1.text(
        0.02, 0.97, c1_note, transform=ax1.transAxes, va="top", ha="left",
        fontsize=8.0, color=C_RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_RED, alpha=0.92),
    )
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Правая панель: профиль позиций внутри блока 0..9 (Блок A, burst 1).
    pos_x = np.arange(1, 11)
    prof_spec = [
        ("A:B+S@1", "bubble", C_BLUE, "-o"),
        ("A:I+S@1", "insertion", C_ORANGE, "-s"),
        ("A:B+I@1", "bubble", C_TEAL, "--D"),
    ]
    for sname, rule, col, fmt in prof_spec:
        s = d9["setups"][sname]
        lab = _label_of_rule(s["algotypes"], rule)
        shares = s["finish"]["final"]["position_profile"][lab]["shares"]
        comp_lbl = COMP_LABEL[lang][s["composition"]]
        r_lbl = RULE_FULL[lang][rule]
        ax2.plot(pos_x, shares, fmt, color=col, linewidth=2.1, markersize=5.8,
                 label=f"{comp_lbl}: {r_lbl}")

    ax2.axhline(0.5, color="black", linestyle=":", linewidth=1.0, alpha=0.7)
    ax2.set_xticks(pos_x)
    ax2.set_xticklabels([str(i) for i in range(10)])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("Position inside equal-value block (0 = left … 9 = right)" if lang == "en" else "Позиция внутри блока равных значений (0 = слева … 9 = справа)")
    ax2.set_ylabel("Share of non-Selection partner (B or I)" if lang == "en" else "Доля партнёра Выбора (П или Вст)")
    ax2.set_title(
        "B. Within-block ordering drives final clusters (Block A, burst 1)"
        if lang == "en"
        else "Б. Порядок внутри блока создаёт финишные кучки (Блок A, заход 1)",
        fontweight="bold", fontsize=10.1,
    )
    bs_s = d9["setups"]["A:B+S@1"]
    bs_b_lab = _label_of_rule(bs_s["algotypes"], "bubble")
    bs_s_lab = _label_of_rule(bs_s["algotypes"], "selection")
    b_prof = bs_s["finish"]["final"]["position_profile"][bs_b_lab]["shares"]
    s_prof = bs_s["finish"]["final"]["position_profile"][bs_s_lab]["shares"]
    ex_vals = [
        100 * d9["setups"][k]["finish"]["final"]["in_block_shuffle"]["explained_share"]
        for k in ("A:B+S@1", "A:I+S@1", "B:B+S@1", "B:I+S@1")
    ]
    ann_b = (
        f"In B+S and I+S, Selection fills left side ({s_prof[0]:.2f} → {s_prof[-1]:.2f});\n"
        f"Bubble/Insertion stop on right ({b_prof[0]:.2f} → {b_prof[-1]:.2f}).\n"
        f"Block composition alone explains {min(ex_vals):.0f}–{max(ex_vals):.0f}%."
        if lang == "en"
        else f"В П+Выб и Вст+Выб Выбор занимает левый край ({s_prof[0]:.2f} → {s_prof[-1]:.2f}),\n"
             f"а П/Вст упираются справа ({b_prof[0]:.2f} → {b_prof[-1]:.2f}).\n"
             f"Состав блоков объясняет лишь {min(ex_vals):.0f}–{max(ex_vals):.0f}%."
    )
    ax2.text(
        0.03, 0.95, ann_b, transform=ax2.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 6: Встречные цели — остановка и раздача направлений (stage5_disorder.json)
# ---------------------------------------------------------------------------


def plot_06_opposing_goals(d10: dict, out_path: Path, lang: str, dpi: int) -> None:
    # Соответствие пар Блока A (по типу) и Блока C (случайная раздача), burst = 1.
    pairs = [
        ("A:S↑+B↓@1", "C:B+S@1"),
        ("A:B↑+I↓@1", "C:B+I@1"),
        ("A:I↑+S↓@1", "C:I+S@1"),
    ]
    pair_labels = []
    for a_key, c_key in pairs:
        a_lbl = _setup_pair_label(d10["setups"][a_key]["algotypes"], d10["setups"][a_key]["directions"], lang)
        c_lbl = _setup_pair_label(d10["setups"][c_key]["algotypes"], d10["setups"][c_key]["directions"], lang)
        pair_labels.append(f"{a_lbl}\nvs {c_lbl}" if lang == "en" else f"{a_lbl}\nпротив {c_lbl}")

    fig = plt.figure(figsize=(12.4, 5.6))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.2], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.34)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, 1], sharex=ax_top)

    # Левая панель: доли frozen vs swap_limit для Блока A и Блока C (burst = 1).
    xi = np.arange(len(pairs))
    w = 0.34
    a_frozen = [d10["setups"][a]["stop"]["shares"]["frozen"] for a, _ in pairs]
    a_limit = [d10["setups"][a]["stop"]["shares"]["swap_limit"] for a, _ in pairs]
    c_frozen = [d10["setups"][c]["stop"]["shares"]["frozen"] for _, c in pairs]
    c_limit = [d10["setups"][c]["stop"]["shares"]["swap_limit"] for _, c in pairs]

    ax_left.bar(xi - w / 2, a_frozen, width=w, color=C_TEAL,
                label=("Frozen — by type (Block A)" if lang == "en" else "Замёрзла — по типу (Блок A)"))
    ax_left.bar(xi - w / 2, a_limit, width=w, bottom=a_frozen, color=C_ORANGE, alpha=0.85,
                label=("Swap limit 15k — by type (A)" if lang == "en" else "Потолок 15 000 — по типу (A)"))
    ax_left.bar(xi + w / 2, c_frozen, width=w, color=C_TEAL, alpha=0.45, hatch="//", edgecolor=C_TEAL,
                label=("Frozen — random dir (Block C)" if lang == "en" else "Замёрзла — случайно (Блок C)"))
    ax_left.bar(xi + w / 2, c_limit, width=w, bottom=c_frozen, color=C_ORANGE, alpha=0.38, hatch="//", edgecolor=C_ORANGE,
                label=("Swap limit 15k — random dir (C)" if lang == "en" else "Потолок 15 000 — случайно (C)"))

    for idx in range(len(pairs)):
        for xpos, frz in ((idx - w / 2, a_frozen[idx]), (idx + w / 2, c_frozen[idx])):
            ax_left.text(xpos, 1.02, f"{100 * frz:.0f}%", ha="center", va="bottom", fontsize=8.2,
                         color=C_TEAL, fontweight="bold")

    ax_left.set_xticks(xi)
    ax_left.set_xticklabels(pair_labels)
    ax_left.set_ylim(0, 1.15)
    ax_left.set_ylabel("Share of 100 runs (top label = % frozen)" if lang == "en" else "Доля из 100 прогонов (сверху — % замёрзших)")
    ax_left.set_title(
        "A. Stop reasons: true freeze vs 15k swap ceiling (burst 1)"
        if lang == "en"
        else "А. Причины остановки: замирание против потолка 15 000 (заход 1)",
        fontweight="bold", fontsize=10.0,
    )
    ax_left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True, framealpha=0.92,
                   ncol=2, fontsize=7.6)

    # Правая верхняя панель: финальная агрегация PAIRS (mean ± std, без ДИ — бутстрепа нет).
    a_pairs = [d10["setups"][a]["aggregation"]["grids"]["main"]["pairs"]["final"] for a, _ in pairs]
    a_pstd = [d10["setups"][a]["aggregation"]["grids"]["main"]["pairs"]["final_runs"]["std"] for a, _ in pairs]
    c_pairs = [d10["setups"][c]["aggregation"]["grids"]["main"]["pairs"]["final"] for _, c in pairs]
    c_pstd = [d10["setups"][c]["aggregation"]["grids"]["main"]["pairs"]["final_runs"]["std"] for _, c in pairs]

    b_a = ax_top.bar(xi - w / 2, a_pairs, width=w, yerr=a_pstd, capsize=3, color=C_BLUE,
                     label=("By type (Block A)" if lang == "en" else "По типу (Блок A)"))
    b_c = ax_top.bar(xi + w / 2, c_pairs, width=w, yerr=c_pstd, capsize=3, color=C_SKY,
                     label=("Random directions (Block C)" if lang == "en" else "Случайные направления (Блок C)"))
    rand_p = d10["setups"][pairs[0][0]]["aggregation"]["random_level"]["pairs"]
    ax_top.axhline(rand_p, color="black", linestyle=":", linewidth=1.0)

    for bars, stds in ((b_a, a_pstd), (b_c, c_pstd)):
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            ax_top.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.015, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=7.8)

    ax_top.set_ylim(0.40, 0.98)
    ax_top.set_ylabel("Final PAIRS\n(mean ± std)" if lang == "en" else "Финиш PAIRS\n(среднее ± std)")
    ax_top.set_title(
        "B. Final clustering (PAIRS) and order (τ): by type vs random (no bootstrap CI)"
        if lang == "en"
        else "Б. Финишные кучки (PAIRS) и порядок (τ): по типу против случайно (без ДИ)",
        fontweight="bold", fontsize=9.8,
    )
    ax_top.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    # Правая нижняя панель: τ Кендалла (mean ± std).
    a_tau = [d10["setups"][a]["order"]["final"]["kendall_tau"]["mean"] for a, _ in pairs]
    a_tstd = [d10["setups"][a]["order"]["final"]["kendall_tau"]["std"] for a, _ in pairs]
    c_tau = [d10["setups"][c]["order"]["final"]["kendall_tau"]["mean"] for _, c in pairs]
    c_tstd = [d10["setups"][c]["order"]["final"]["kendall_tau"]["std"] for _, c in pairs]

    ax_bot.bar(xi - w / 2, a_tau, width=w, yerr=a_tstd, capsize=3, color=C_BLUE)
    ax_bot.bar(xi + w / 2, c_tau, width=w, yerr=c_tstd, capsize=3, color=C_SKY)
    ax_bot.axhline(0.0, color="black", linewidth=0.9)

    for idx in range(len(pairs)):
        for xpos, val, sd in ((idx - w / 2, a_tau[idx], a_tstd[idx]), (idx + w / 2, c_tau[idx], c_tstd[idx])):
            y_pos = val + sd + 0.025 if val >= 0 else val - sd - 0.025
            va = "bottom" if val >= 0 else "top"
            ax_bot.text(xpos, y_pos, f"{val:+.3f}", ha="center", va=va, fontsize=7.6)

    ax_bot.set_xticks(xi)
    ax_bot.set_xticklabels(pair_labels)
    ax_bot.set_ylim(-0.68, 0.42)
    ax_bot.set_ylabel("Kendall τ\n(mean ± std)" if lang == "en" else "τ Кендалла\n(среднее ± std)")

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.12)
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# График 07: запуск многопоточного кода авторов (authors_code_run.json)
# ---------------------------------------------------------------------------


def plot_07_authors_code_run(d12: dict, out_path: Path, lang: str, dpi: int) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.25}
    )

    main_s = d12["series"]["main_0.005"]["compositions"]
    seq_s = d12["series"]["seq_0.005"]["compositions"]
    ours_s4 = d12["our_project_comparison"]["stage4_baseline"]
    ours_s5 = d12["our_project_comparison"]["stage5_bursts"]

    # --- Левая панель: обмены S|S, B+S, I+S (наш @1, наш @5, код авторов паралл./послед., статья) ---
    swap_comps = ("S|S", "B+S", "I+S")
    xi_l = np.arange(len(swap_comps))
    w = 0.20

    s4_m = [ours_s4[c]["swaps_mean"] for c in swap_comps]
    s4_e = [ours_s4[c]["swaps_std"] for c in swap_comps]
    s5_m = [ours_s5[c]["5"]["swaps_mean"] for c in swap_comps]
    s5_e = [ours_s5[c]["5"]["swaps_std"] for c in swap_comps]
    ap_m = [main_s[c]["swaps"]["mean"] for c in swap_comps]
    ap_e = [main_s[c]["swaps"]["std"] for c in swap_comps]

    ax_l.bar(xi_l - 1.5 * w, s4_m, width=w, yerr=s4_e, capsize=2.5, color=C_SKY,
             label=("Our engine @1 (n=100)" if lang == "en" else "Наш движок @1 (n=100)"))
    ax_l.bar(xi_l - 0.5 * w, s5_m, width=w, yerr=s5_e, capsize=2.5, color=C_TEAL,
             label=("Our burst @5 (n=100)" if lang == "en" else "Наш заход @5 (n=100)"))
    ax_l.bar(xi_l + 0.5 * w, ap_m, width=w, yerr=ap_e, capsize=2.5, color=C_BLUE,
             label=("Authors' code, parallel (n=20)" if lang == "en" else "Код авторов, паралл. (n=20)"))

    seq_x = [i + 1.5 * w for i, c in enumerate(swap_comps) if c in seq_s]
    seq_m = [seq_s[c]["swaps"]["mean"] for c in swap_comps if c in seq_s]
    seq_e = [seq_s[c]["swaps"]["std"] for c in swap_comps if c in seq_s]
    ax_l.bar(seq_x, seq_m, width=w, yerr=seq_e, capsize=2.5, color=C_GOLD, edgecolor="#8C5A00", linewidth=0.5,
             label=("Authors' code, sequential (n=10)" if lang == "en" else "Код авторов, послед. (n=10)"))

    paper_sw = [PAPER["swaps"][c]["value"] for c in swap_comps]
    ax_l.scatter(xi_l, paper_sw, marker="D", s=46, color=C_RED, zorder=6,
                 label=("Paper (Fig. 8B)" if lang == "en" else "Статья (рис. 8B)"))

    # Подписи для S|S и B+S (код авторов паралл./послед.)
    for i, c in enumerate(swap_comps):
        ax_l.text(i + 0.5 * w, ap_m[i] + ap_e[i] + 35, f"{ap_m[i]:.0f}", ha="center", va="bottom",
                  fontsize=7.6, color=C_BLUE, fontweight="bold")
        if c in seq_s:
            sm = seq_s[c]["swaps"]["mean"]
            se = seq_s[c]["swaps"]["std"]
            ax_l.text(i + 1.5 * w, sm + se + 35, f"{sm:.0f}", ha="center", va="bottom",
                      fontsize=7.6, color="#8C5A00", fontweight="bold")

    ax_l.set_xticks(xi_l)
    ax_l.set_xticklabels([COMP_LABEL[lang][c] for c in swap_comps])
    ax_l.set_ylim(0, 2250)
    ax_l.set_ylabel("Swaps to sort (mean ± std)" if lang == "en" else "Обмены до сортировки (среднее ± std)")
    ax_l.set_title(
        "A. Swaps: authors' threads vs burst model & paper"
        if lang == "en"
        else "А. Обмены: потоки авторов против заходов и статьи",
        fontweight="bold", fontsize=10.0,
    )
    ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True, framealpha=0.92,
                ncol=2, fontsize=7.6)

    # --- Правая панель: пики B1 (средняя кривая) vs B2 (личный максимум) на коде авторов ---
    all_comps = ("B+S", "B+I", "I+S", "B|B", "I|I", "S|S")
    xi_r = np.arange(len(all_comps))
    wr = 0.34

    b1_m = [main_s[c]["authors_peaks"]["mean_curve_peak"] for c in all_comps]
    b1_e = [main_s[c]["authors_peaks"]["mean_curve_peak_std"] for c in all_comps]
    b2_m = [main_s[c]["authors_peaks"]["mean_frame_max"] for c in all_comps]
    b2_e = [main_s[c]["authors_peaks"]["mean_frame_max_std"] for c in all_comps]

    # Диапазон контрольных пиков статьи (0.57–0.65)
    ctrl_lo = PAPER["control_range"]["low"]
    ctrl_hi = PAPER["control_range"]["high"]
    ax_r.axhspan(
        ctrl_lo, ctrl_hi, color=C_RED, alpha=0.10, zorder=1,
        label=(f"Paper text controls ({ctrl_lo:.2f}–{ctrl_hi:.2f})" if lang == "en"
               else f"Контроли в тексте статьи ({ctrl_lo:.2f}–{ctrl_hi:.2f})"),
    )
    ax_r.axhline(0.49, color="black", linestyle=":", linewidth=1.0, zorder=2,
                 label=("Random level AUTHORS (0.49)" if lang == "en" else "Случайный уровень AUTHORS (0.49)"))

    bars1 = ax_r.bar(
        xi_r - wr / 2, b1_m, width=wr, yerr=b1_e, capsize=2.5, color=C_BLUE, zorder=3,
        label=("B1: mean-curve peak (n=20)" if lang == "en" else "B1: пик средней кривой (n=20)"),
    )
    bars2 = ax_r.bar(
        xi_r + wr / 2, b2_m, width=wr, yerr=b2_e, capsize=2.5, color=C_ORANGE, zorder=3,
        label=("B2: mean all-frame max (n=20)" if lang == "en" else "B2: средний личный макс. (n=20)"),
    )

    # Маркер последовательного B+S (B1)
    bs_seq_b1 = seq_s["B+S"]["authors_peaks"]["mean_curve_peak"]
    ax_r.scatter(
        [0 - wr / 2], [bs_seq_b1], marker="^", s=54, color=C_GOLD, edgecolor="black", linewidth=0.7, zorder=6,
        label=("B1 sequential B+S (n=10)" if lang == "en" else "B1 последоват. П+Выб (n=10)"),
    )
    ax_r.text(0 - wr / 2, bs_seq_b1 + 0.010, f"{bs_seq_b1:.3f}", ha="center", va="bottom",
              fontsize=7.2, color="#8C5A00", fontweight="bold", zorder=7)

    # Отметки пиков смесей статьи
    mix_px = [0, 1, 2]
    mix_py = [PAPER["peaks"][c]["value"] for c in ("B+S", "B+I", "I+S")]
    ax_r.scatter(
        mix_px, mix_py, marker="D", s=46, color=C_RED, zorder=6,
        label=("Paper mix peaks (p. 14)" if lang == "en" else "Пики смесей статьи (с. 14)"),
    )

    for idx, (bar1, e1, bar2, e2) in enumerate(zip(bars1, b1_e, bars2, b2_e)):
        h1 = bar1.get_height()
        h2 = bar2.get_height()
        ax_r.text(
            bar1.get_x() + bar1.get_width() / 2, h1 - 0.014, f"{h1:.3f}",
            ha="center", va="top", fontsize=7.0, color="white", fontweight="bold",
            bbox=dict(facecolor=C_BLUE, edgecolor="none", pad=0.9), zorder=5,
        )
        ax_r.text(
            bar2.get_x() + bar2.get_width() / 2, h2 + e2 + 0.008, f"{h2:.3f}",
            ha="center", va="bottom", fontsize=7.2, color="#7A3300", fontweight="bold", zorder=5,
        )

    ax_r.axvline(2.5, color=C_GRAY, linestyle="--", linewidth=0.9, alpha=0.6)
    ax_r.set_xticks(xi_r)
    ax_r.set_xticklabels([COMP_LABEL[lang][c] for c in all_comps])
    ax_r.set_ylim(0.42, 0.785)
    ax_r.set_ylabel("Aggregation (Grid.AUTHORS / AUTHORS)" if lang == "en" else "Агрегация (Grid.AUTHORS / AUTHORS)")
    ax_r.set_title(
        "B. Authors' own peak functions on authors' runs (mean ± std, no CI)"
        if lang == "en"
        else "Б. Функции пика авторов на их же прогонах (среднее ± std, без ДИ)",
        fontweight="bold", fontsize=9.8,
    )
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=True, framealpha=0.92,
                ncol=2, fontsize=7.4)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.26)
    _save(fig, out_path, dpi)


# ---------------------------------------------------------------------------
# Главная точка входа
# ---------------------------------------------------------------------------


def generate_all(
    results_dir: Path = Path("results"),
    out_dir: Path = Path("results/figures"),
    *,
    dpi: int = 200,
    langs: Sequence[str] = ("en", "ru"),
) -> list[Path]:
    """Создать все 7 пар графиков в ``out_dir/<lang>/`` из шести JSON в ``results_dir``."""
    _apply_style()
    d4 = _load_json(results_dir / "stage4_baseline.json")
    d7 = _load_json(results_dir / "stage5_mobility.json")
    d8 = _load_json(results_dir / "stage5_bursts.json")
    d9 = _load_json(results_dir / "stage5_duplicates.json")
    d10 = _load_json(results_dir / "stage5_disorder.json")
    d12 = _load_json(results_dir / "authors_code_run.json")

    builders = (
        ("01_baseline_curves.png", plot_01_baseline, d4),
        ("02_peaks_and_rulers.png", plot_02_peaks_and_rulers, d4),
        ("03_mobility_and_stratification.png", plot_03_mobility, d7),
        ("04_bursts_schedule.png", plot_04_bursts, d8),
        ("05_duplicates_blocks.png", plot_05_duplicates, d9),
        ("06_opposing_goals.png", plot_06_opposing_goals, d10),
        ("07_authors_code_run.png", plot_07_authors_code_run, d12),
    )

    created: list[Path] = []
    for lang in langs:
        if lang not in ("en", "ru"):
            raise ValueError(f"неизвестный язык {lang!r}")
        for filename, fn, data in builders:
            target = out_dir / lang / filename
            fn(data, target, lang, dpi)
            created.append(target)
    return created


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--lang", choices=("both", "en", "ru"), default="both")
    args = parser.parse_args(argv)

    langs = ("en", "ru") if args.lang == "both" else (args.lang,)
    created = generate_all(args.results, args.out, dpi=args.dpi, langs=langs)
    for path in created:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
