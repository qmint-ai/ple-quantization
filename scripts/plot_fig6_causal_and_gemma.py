#!/usr/bin/env python3
"""Paper 4 v2 — Camera-Ready Figure 6:
  Panel (a): Causal Selective Row Restoration on PopQA-600 (Test-500, 0.0248% Entity Rows vs Controls)
  Panel (b): Cross-Family Functional Dissociation (Qwen4-35B-A3B vs Gemma-4-E4B, 1-bit Q1_0 & Signed Q2_0-opt vs IQ4_NL)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_B7 = ROOT / "results/p4v2_b7_causal_restore.json"
RES_B1 = ROOT / "results/p4v2_b1_b3_gemma_math4k.json"
RES_BC = ROOT / "results/p4v2_blockC_factual_math500_code.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig6() -> None:
    b7 = json.loads(RES_B7.read_text())
    b1 = json.loads(RES_B1.read_text())
    bc = json.loads(RES_BC.read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.3,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.75), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.25, left=0.06, right=0.985, top=0.85, bottom=0.19)

    # ================= PANEL (a): Causal Selective Row Restoration (Test-500) =================
    arms = b7["arms"]
    rand_vals = [arms[f"rand_matched_s{s}"]["test_500"]["acc_pct"] for s in range(3)]
    rand_mean = float(np.mean(rand_vals))
    rand_std = float(np.std(rand_vals, ddof=1))

    labels_a = [
        "All-Q1_0\n(0 rows)",
        "Non-Entity\n(1.2K rows)",
        "Freq-Matched\nRand (39.7K,\n3 seeds)",
        "Entity-Only\nRestored\n(39.7K = 0.025%)",
        "All-Q8_0\n(160M rows,\n100%)",
    ]
    vals_a = [
        arms["all_q1_0"]["test_500"]["acc_pct"],
        arms["non_entity_restored"]["test_500"]["acc_pct"],
        rand_mean,
        arms["entity_restored"]["test_500"]["acc_pct"],
        arms["all_q8_0"]["test_500"]["acc_pct"],
    ]
    cols_a = ["#90A4AE", "#B0BEC5", "#78909C", "#1565C0", "#2E7D32"]
    x_a = np.arange(len(labels_a))

    bars_a = ax1.bar(x_a, vals_a, width=0.58, color=cols_a, edgecolor="#212121", linewidth=0.75, zorder=3)
    # Error bar on 3-seed random control
    ax1.errorbar(2, rand_mean, yerr=rand_std, fmt="none", ecolor="#212121", elinewidth=1.2, capsize=3.5, zorder=5)
    # Plot individual 3 seeds as tiny dots
    for rv in rand_vals:
        ax1.scatter(2, rv, s=16, color="#263238", zorder=6)

    ax1.axhline(vals_a[0], color="#607D8B", linestyle=":", linewidth=0.9, zorder=2)
    ax1.axhline(vals_a[-1], color="#2E7D32", linestyle="--", linewidth=0.9, alpha=0.7, zorder=2)

    ann_a = [
        f"{vals_a[0]:.1f}%",
        f"{vals_a[1]:.1f}%\n(p=1.00)",
        f"{rand_mean:.1f}%\n(p$\\geq$.146)",
        f"{vals_a[3]:.1f}%\n(+6.8pp, p=5e-6\n77.3% of gap)",
        f"{vals_a[4]:.1f}%\n(upper)",
    ]
    for idx, (b, txt) in enumerate(zip(bars_a, ann_a)):
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2.0, h + (0.65 if idx != 2 else 1.05), txt,
            ha="center", va="bottom",
            fontsize=6.9 if idx == 3 else 6.8,
            fontweight="bold" if idx in (3, 4) else "normal",
            color="#0D47A1" if idx == 3 else ("#1B5E20" if idx == 4 else "#212121"),
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90) if idx == 3 else None,
            zorder=7,
        )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a, fontsize=6.9)
    ax1.set_ylim(20.0, 41.8)
    ax1.set_ylabel("PopQA Test-500 Accuracy (%)")
    ax1.set_title("(a) Causal Selective Row Restoration (Qwen4 PLE)", fontweight="bold", pad=8)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)

    # ================= PANEL (b): Cross-Family Downstream Dissociation (Delta vs IQ4_NL) =================
    # 4 benchmarks for Qwen4-35B (MATH@4K, HE-164, PopQA-600, TQA-300) and 4 for Gemma-4-E4B (GSM8K-300, HE-164, PopQA-600, TQA-300)
    q_math_b = b1["b3_math500_4096"]["ud2_iq4nl_4k"]["acc_pct"]
    q_math_q1 = b1["b3_math500_4096"]["ud2_q1_4k"]["acc_pct"] - q_math_b
    q_math_q2 = b1["b3_math500_4096"]["ud2_q2opt_4k"]["acc_pct"] - q_math_b

    q_he_q1 = bc["paired_significance"]["humaneval"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_he_q2 = bc["paired_significance"]["humaneval"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_pop_q1 = bc["paired_significance"]["popqa"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_pop_q2 = bc["paired_significance"]["popqa"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_tqa_q1 = bc["paired_significance"]["triviaqa"]["ud2_q1_14gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]
    q_tqa_q2 = bc["paired_significance"]["triviaqa"]["ud2_q2opt_17gb_vs_ud2_iq4nl_stock_23gb"]["delta_pct"]

    g4 = b1["paired_stats"]["gemma4"]
    g_gsm_q1 = g4["gsm8k"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_gsm_q2 = g4["gsm8k"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_he_q1 = g4["humaneval"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_he_q2 = g4["humaneval"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_pop_q1 = g4["popqa"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_pop_q2 = g4["popqa"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]
    g_tqa_q1 = g4["triviaqa"]["q1_0_vs_IQ4_NL"]["delta_pct"]
    g_tqa_q2 = g4["triviaqa"]["q2_0_opt_vs_IQ4_NL"]["delta_pct"]

    cats = [
        "Qwen4\nMATH@4K", "Qwen4\nHE-164", "Gemma-4\nGSM8K", "Gemma-4\nHE-164",
        "Qwen4\nPopQA", "Qwen4\nTriviaQA", "Gemma-4\nPopQA", "Gemma-4\nTriviaQA",
    ]
    d_q1 = [q_math_q1, q_he_q1, g_gsm_q1, g_he_q1, q_pop_q1, q_tqa_q1, g_pop_q1, g_tqa_q1]
    d_q2 = [q_math_q2, q_he_q2, g_gsm_q2, g_he_q2, q_pop_q2, q_tqa_q2, g_pop_q2, g_tqa_q2]

    xb = np.arange(len(cats))
    w = 0.36
    b_q1 = ax2.bar(xb - w / 2, d_q1, width=w, color="#C62828", edgecolor="#212121", linewidth=0.65, label="1-bit Q1_0 vs IQ4_NL", zorder=3)
    b_q2 = ax2.bar(xb + w / 2, d_q2, width=w, color="#1565C0", edgecolor="#212121", linewidth=0.65, label="Signed Q2_0-opt vs IQ4_NL", zorder=3)

    ax2.axhline(0.0, color="#212121", linewidth=0.9, zorder=4)
    ax2.axvline(3.5, color="#455A64", linestyle="--", linewidth=1.0, zorder=2)

    # Shaded group headers
    ax2.text(1.5, 4.4, "Reasoning & Code\n(all p $\\geq$ 0.34, n.s.)", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#1B5E20",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#81C784", lw=0.7))
    ax2.text(5.5, 4.4, "Closed-Book Entity Recall\n(Q1_0 collapses, all p $\\leq$ .0015)", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#B71C1C",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFEBEE", edgecolor="#E57373", lw=0.7))

    # Label key big drops cleanly below bars
    for idx in (4, 5, 6, 7):
        v = d_q1[idx]
        ax2.text(xb[idx] - w / 2, v - 0.35, f"{v:.1f}", ha="center", va="top", fontsize=6.5, fontweight="bold", color="#B71C1C")
        v2 = d_q2[idx]
        ax2.text(xb[idx] + w / 2, v2 - 0.35, f"{v2:.1f}", ha="center", va="top", fontsize=6.4, color="#0D47A1")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.7)
    ax2.set_ylim(-13.2, 5.2)
    ax2.set_ylabel("$\\Delta$ Accuracy vs. IQ4_NL Baseline (pp)")
    ax2.set_title("(b) Cross-Family Functional Dissociation (Qwen4 & Gemma-4)", fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#B0BEC5")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)

    out_pdf = FIG_DIR / "fig6_causal_and_gemma_dissoc.pdf"
    out_png = FIG_DIR / "fig6_causal_and_gemma_dissoc.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_fig6()
