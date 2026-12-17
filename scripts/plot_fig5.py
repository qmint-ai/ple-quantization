#!/usr/bin/env python3
"""Paper 4 v2 — Camera-Ready Figure 5:
  Panel (a): Cross-Family Real CUDA Wiki KLD (Qwen4, Gemma-4-E4B, Gemma-3n-E4B) showing
             Q2_0-opt 3.7x-4.7x KLD win on Qwen4/Gemma-4 AND Gemma-3n AltUp boundary condition!
  Panel (b): Functional Dissociation on 100% Public UD-IQ2_XXS Trunk:
             Reasoning/Code (MATH-500, HumanEval-164) invariant to 1-bit PLE, while
             Closed-Book Entity Recall (PopQA-600, TriviaQA-300) selectively requires Q2_0-opt!
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def make_fig5() -> None:
    b_data = json.loads((ROOT / "results/p4v2_blockB_gemma_ple.json").read_text())["models"]
    c_data = json.loads((ROOT / "results/p4v2_blockC_factual_math500_code.json").read_text())["models"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.labelsize": 8.4,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.27, left=0.065, right=0.985, top=0.86, bottom=0.17)

    # ================= PANEL (a): Cross-Family PLE KLD Penalty vs IQ4_NL =================
    # Plot ΔWiki KLD relative to IQ4_NL baseline (log scale!) across 3 families
    fams = ["Qwen4-35B\n(N-gram + RMSNorm)", "Gemma-4-E4B\n(Unigram PLE)", "Gemma-3n-E4B\n(AltUp 35L Gate)"]
    x = np.arange(len(fams))
    w = 0.24

    # Exact ΔWiki KLD over IQ4_NL (or direct KLD on Gemma where Q8->IQ4 is ~0.006)
    # Use direct PLE-induced Wiki KLD = KLD(format) - KLD(IQ4_NL) for apples-to-apples!
    q2opt_vals = [
        0.22217 - 0.20768,  # Qwen4: +0.01449
        b_data["gemma4_e4b"]["variants"]["q2_0_opt"]["kld"]["wiki"]["kld"] - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q2_0_opt"]["kld"]["wiki"]["kld"] - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]
    q1_vals = [
        0.25312 - 0.20768,  # Qwen4: +0.04544
        b_data["gemma4_e4b"]["variants"]["q1_0"]["kld"]["wiki"]["kld"] - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q1_0"]["kld"]["wiki"]["kld"] - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]
    q2stk_vals = [
        0.26190 - 0.20768,  # Qwen4: +0.05422
        b_data["gemma4_e4b"]["variants"]["q2_0_stk"]["kld"]["wiki"]["kld"] - b_data["gemma4_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
        b_data["gemma3n_e4b"]["variants"]["q2_0_stk"]["kld"]["wiki"]["kld"] - b_data["gemma3n_e4b"]["variants"]["IQ4_NL"]["kld"]["wiki"]["kld"],
    ]

    b1 = ax1.bar(x - w, q2opt_vals, w, label="Signed Q2_0-opt (2.25 bpw, 8-start)", color="#1565C0", edgecolor="#1A1A1A", lw=0.7, zorder=3)
    b2 = ax1.bar(x,     q1_vals,    w, label="1-Bit Q1_0 (1.13 bpw, native)",      color="#00897B", edgecolor="#1A1A1A", lw=0.7, zorder=3)
    b3 = ax1.bar(x + w, q2stk_vals, w, label="Ref. Q2_0-stk (2.25 bpw, d=max|x|)", color="#C62828", edgecolor="#1A1A1A", lw=0.7, zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.008, 6.5)

    for bars, col in [(b1, "#0D47A1"), (b2, "#00695C"), (b3, "#B71C1C")]:
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.3f}" if h < 1.0 else f"{h:.2f}"
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h * 1.14, lbl, ha="center", va="bottom", fontsize=6.7, color=col, fontweight="bold")

    # Callout for Gemma-3n architectural boundary condition & Q2_0-VP fix!
    ax1.scatter(2 - w, 0.07626 - 0.00592, s=75, marker="*", color="#F9A825", edgecolor="#1A1A1A", lw=0.7, zorder=7)
    ax1.annotate(
        "Q2_0-VP (norm-matched):\n0.070 (3.85$\\times$ lower KLD)",
        xy=(2 - w, 0.0703), xytext=(1.36, 0.017),
        fontsize=6.5, color="#1A1A1A", fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8E1", edgecolor="#F57F17", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#E65100", lw=0.9),
        zorder=7
    )
    ax1.annotate(
        "AltUp 35L boundary\n(no pre-RMSNorm;\nQ1_0-VP: 0.87)",
        xy=(1.95, q1_vals[2]), xytext=(1.36, 1.55),
        fontsize=6.5, color="#37474F", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECEFF1", edgecolor="#607D8B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#455A64", lw=0.9),
        zorder=6
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(fams, fontsize=7.6)
    ax1.set_ylabel("Added Wiki KLD vs. IQ4_NL ($\\Delta$KLD $\\downarrow$, log)")
    ax1.set_title("(a) Cross-Family PLE Transfer & Boundary Condition", fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.95)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)

    # ================= PANEL (b): Functional Dissociation on Public UD-IQ2_XXS =================
    benches = ["MATH-500\n(2K tok)", "HumanEval-164\n(Exec. Code)", "TriviaQA-300\n(Open Facts)", "PopQA-600\n(Entity Recall)"]
    xb = np.arange(len(benches))
    wb = 0.20

    def _vals(tag: str) -> list[float]:
        m = c_data[tag]
        return [m["math500"]["acc_pct"], m["humaneval_164"]["pass1_pct"], m["triviaqa_300"]["acc_pct"], m["popqa_600"]["acc_pct"]]

    v_stk = _vals("ud2_iq4nl_stock_23gb")
    v_q2 = _vals("ud2_q2opt_17gb")
    v_q1 = _vals("ud2_q1_14gb")
    v_s4 = _vals("s4h1_q2opt_18gb")

    r1 = ax2.bar(xb - 1.5 * wb, v_stk, wb, label="Stock UD-IQ2 + IQ4_NL (23.4 GB)", color="#78909C", edgecolor="#1A1A1A", lw=0.6, zorder=3)
    r2 = ax2.bar(xb - 0.5 * wb, v_q2,  wb, label="UD-IQ2 + Q2_0-opt (17.6 GB)",     color="#1565C0", edgecolor="#1A1A1A", lw=0.6, zorder=3)
    r3 = ax2.bar(xb + 0.5 * wb, v_q1,  wb, label="UD-IQ2 + Q1_0 1-Bit (14.8 GB)",   color="#00897B", edgecolor="#1A1A1A", lw=0.6, zorder=3)
    r4 = ax2.bar(xb + 1.5 * wb, v_s4,  wb, label="S4-H1 + Q2_0-opt (18.5 GB, 1-file)", color="#6A1B9A", edgecolor="#1A1A1A", lw=0.6, zorder=3)

    for bars in (r1, r2, r3, r4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1, rotation=90)

    # Vertical separator between Reasoning/Code and Factual Recall
    ax2.axvline(1.5, color="#546E7A", linestyle="--", linewidth=0.9, alpha=0.8, zorder=2)
    ax2.text(0.5, 102.5, "UD-IQ2 PLE vs. stock ($p > 0.54$)", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#1B5E20")
    ax2.text(2.5, 102.5, "PLE-Sensitive ($p \\leq 0.029$;\nQ2_0-opt recovers 55–66%)", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#B71C1C")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(benches, fontsize=7.6)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Accuracy / Pass@1 (%) $\\uparrow$")
    ax2.set_title("(b) Functional Dissociation on Public UD-IQ2_XXS", fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.95)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=0)

    out_pdf = FIG_DIR / "fig5_v2_crossfamily_and_dissociation.pdf"
    out_png = FIG_DIR / "fig5_v2_crossfamily_and_dissociation.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    make_fig5()
