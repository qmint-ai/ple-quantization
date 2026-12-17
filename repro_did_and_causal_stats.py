#!/usr/bin/env python3
"""Verify all paired McNemar p-values, 200K-resample Difference-in-Effects (DiD) 95% CIs,
and Causal Selective Row Restoration flip counts directly from the bundled per-item JSONL predictions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"


def load_ok(p: Path) -> np.ndarray:
    return np.array([int(json.loads(l)["ok"]) for l in p.read_text().splitlines() if l.strip()], dtype=np.float64)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    w2r = int(((a == 0) & (b == 1)).sum())
    r2w = int(((a == 1) & (b == 0)).sum())
    n = w2r + r2w
    if n == 0:
        return w2r, r2w, 1.0
    k = min(w2r, r2w)
    p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1)))
    return w2r, r2w, p


def did_bootstrap(base_f: np.ndarray, arm_f: np.ndarray, base_r: np.ndarray, arm_r: np.ndarray, B: int = 200_000) -> dict:
    rng = np.random.default_rng(20261216)
    df = (arm_f - base_f) * 100.0
    dr = (arm_r - base_r) * 100.0
    diff_obs = float(df.mean() - dr.mean())
    nf, nr = len(df), len(dr)
    diffs = np.empty(B, dtype=np.float64)
    bs = 20_000
    for s in range(0, B, bs):
        e = min(s + bs, B)
        k = e - s
        bf = df[rng.integers(0, nf, size=(k, nf))].mean(axis=1)
        br = dr[rng.integers(0, nr, size=(k, nr))].mean(axis=1)
        diffs[s:e] = bf - br
    lo, hi = [round(float(x), 2) for x in np.percentile(diffs, [2.5, 97.5])]
    se = math.sqrt(df.var(ddof=1) / nf + dr.var(ddof=1) / nr)
    z = diff_obs / se
    p_wald = math.erfc(abs(z) / math.sqrt(2.0))
    return dict(f_pp=round(float(df.mean()), 2), r_pp=round(float(dr.mean()), 2),
                did_pp=round(diff_obs, 2), ci95=[lo, hi], p_wald=p_wald)


def main() -> None:
    bc = RES / "blockC"
    b1 = RES / "b1_b3"
    b7 = RES / "b7_causal"

    print("=== 1. Difference-in-Effects (200K Paired Per-Item Bootstrap) ===")
    pairs = [
        ("Qwen4 PopQA-600 vs MATH-500@4K", bc / "popqa_ud2_iq4nl_stock_23gb.jsonl", bc / "popqa_ud2_q1_14gb.jsonl", b1 / "preds_v2/math_ud2_iq4nl_4k.jsonl", b1 / "preds_v2/math_ud2_q1_4k.jsonl"),
        ("Qwen4 TQA-300   vs MATH-500@4K", bc / "triviaqa_ud2_iq4nl_stock_23gb.jsonl", bc / "triviaqa_ud2_q1_14gb.jsonl", b1 / "preds_v2/math_ud2_iq4nl_4k.jsonl", b1 / "preds_v2/math_ud2_q1_4k.jsonl"),
        ("Qwen4 PopQA-600 vs HE-164     ", bc / "popqa_ud2_iq4nl_stock_23gb.jsonl", bc / "popqa_ud2_q1_14gb.jsonl", bc / "humaneval_ud2_iq4nl_stock_23gb.jsonl", bc / "humaneval_ud2_q1_14gb.jsonl"),
        ("Qwen4 TQA-300   vs HE-164     ", bc / "triviaqa_ud2_iq4nl_stock_23gb.jsonl", bc / "triviaqa_ud2_q1_14gb.jsonl", bc / "humaneval_ud2_iq4nl_stock_23gb.jsonl", bc / "humaneval_ud2_q1_14gb.jsonl"),
        ("Gemma4 TQA-300  vs GSM8K-300  ", b1 / "triviaqa_gemma4_IQ4_NL.jsonl", b1 / "triviaqa_gemma4_q1_0.jsonl", b1 / "gsm8k_gemma4_IQ4_NL.jsonl", b1 / "gsm8k_gemma4_q1_0.jsonl"),
        ("Gemma4 TQA-300  vs HE-164     ", b1 / "triviaqa_gemma4_IQ4_NL.jsonl", b1 / "triviaqa_gemma4_q1_0.jsonl", b1 / "humaneval_gemma4_IQ4_NL.jsonl", b1 / "humaneval_gemma4_q1_0.jsonl"),
        ("Gemma4 PopQA-600 vs GSM8K-300 ", b1 / "popqa_gemma4_IQ4_NL.jsonl", b1 / "popqa_gemma4_q1_0.jsonl", b1 / "gsm8k_gemma4_IQ4_NL.jsonl", b1 / "gsm8k_gemma4_q1_0.jsonl"),
        ("Gemma4 PopQA-600 vs HE-164    ", b1 / "popqa_gemma4_IQ4_NL.jsonl", b1 / "popqa_gemma4_q1_0.jsonl", b1 / "humaneval_gemma4_IQ4_NL.jsonl", b1 / "humaneval_gemma4_q1_0.jsonl"),
    ]
    results = []
    for name, bf, af, br, ar in pairs:
        r = did_bootstrap(load_ok(bf), load_ok(af), load_ok(br), load_ok(ar))
        results.append((name, r))
    # Holm-Bonferroni adjustment across all 8 contrasts
    m = len(results)
    order = sorted(range(m), key=lambda i: results[i][1]["p_wald"])
    p_holm = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * results[idx][1]["p_wald"])
        running_max = max(running_max, val)
        p_holm[idx] = running_max
    for idx, (name, r) in enumerate(results):
        print(f"  {name}: fact={r['f_pp']:+6.2f}pp vs reas={r['r_pp']:+6.2f}pp -> DiD={r['did_pp']:+6.2f}pp, 95%CI={r['ci95']}, p={r['p_wald']:.2e}, p_Holm={p_holm[idx]:.4f}")

    # Native Q1_0 vs Emulated All-Q1_0 agreement on PopQA-600
    nat_q1 = load_ok(bc / "popqa_ud2_q1_14gb.jsonl")
    emu_q1 = load_ok(b7 / "popqa_all_q1_0.jsonl")
    w2r_e, r2w_e, pe = mcnemar_exact(nat_q1, emu_q1)
    print(f"\n=== 1b. Native Q1_0 vs Emulated Q1_0 Item Agreement (PopQA-600) ===")
    print(f"  Agree: {(nat_q1 == emu_q1).mean()*100:.2f}% ({int((nat_q1 == emu_q1).sum())}/600), flips={w2r_e}/{r2w_e}, p={pe:.4f}")

    print("\n=== 2. Causal Selective Row Restoration (Table 7, Test-500 & Full-600) ===")
    base_recs = [json.loads(l) for l in (b7 / "popqa_all_q1_0.jsonl").read_text().splitlines()]
    base_t = np.array([int(x["ok"]) for x in base_recs if x["is_test"]])
    base_f = np.array([int(x["ok"]) for x in base_recs])
    for arm in ["non_entity_restored", "rand_matched_s0", "rand_matched_s1", "rand_matched_s2", "entity_restored", "all_q8_0"]:
        recs = [json.loads(l) for l in (b7 / f"popqa_{arm}.jsonl").read_text().splitlines()]
        at = np.array([int(x["ok"]) for x in recs if x["is_test"]])
        af = np.array([int(x["ok"]) for x in recs])
        w2r_t, r2w_t, pt = mcnemar_exact(base_t, at)
        w2r_f, r2w_f, pf = mcnemar_exact(base_f, af)
        print(f"  {arm:20s} | Test-500: {at.mean()*100:5.2f}% ({w2r_t:2d}/{r2w_t:2d}, p={pt:.3e}) | Full-600: {af.mean()*100:5.2f}% ({w2r_f:2d}/{r2w_f:2d}, p={pf:.3e})")

    print("\n=== 3. Table 6 — Qwen4-35B-A3B Public-Trunk Accuracies & Paired McNemar vs. Stock ===")
    t6_specs = [
        ("PopQA-600",   bc / "popqa_ud2_iq4nl_stock_23gb.jsonl", [
            ("Q2_0-opt", bc / "popqa_ud2_q2opt_17gb.jsonl"),
            ("Q1_0",     bc / "popqa_ud2_q1_14gb.jsonl"),
            ("Joint-Q1", bc / "popqa_joint_q1_14gb.jsonl"),
            ("S4H1-Q2",  bc / "popqa_s4h1_q2opt_18gb.jsonl"),
        ]),
        ("TriviaQA-300", bc / "triviaqa_ud2_iq4nl_stock_23gb.jsonl", [
            ("Q2_0-opt", bc / "triviaqa_ud2_q2opt_17gb.jsonl"),
            ("Q1_0",     bc / "triviaqa_ud2_q1_14gb.jsonl"),
            ("Joint-Q1", bc / "triviaqa_joint_q1_14gb.jsonl"),
            ("S4H1-Q2",  bc / "triviaqa_s4h1_q2opt_18gb.jsonl"),
        ]),
        ("MATH-500@4K", b1 / "preds_v2/math_ud2_iq4nl_4k.jsonl", [
            ("Q2_0-opt", b1 / "preds_v2/math_ud2_q2opt_4k.jsonl"),
            ("Q1_0",     b1 / "preds_v2/math_ud2_q1_4k.jsonl"),
        ]),
        ("HumanEval-164", bc / "humaneval_ud2_iq4nl_stock_23gb.jsonl", [
            ("Q2_0-opt", bc / "humaneval_ud2_q2opt_17gb.jsonl"),
            ("Q1_0",     bc / "humaneval_ud2_q1_14gb.jsonl"),
            ("S4H1-Q2",  bc / "humaneval_s4h1_q2opt_18gb.jsonl"),
        ]),
    ]
    for bench, base_p, arms in t6_specs:
        base_a = load_ok(base_p)
        print(f"  {bench:<14s} | Stock IQ4_NL: {base_a.mean()*100:5.2f}% ({int(base_a.sum())}/{len(base_a)})")
        for label, ap in arms:
            a = load_ok(ap)
            w2r, r2w, pval = mcnemar_exact(base_a, a)
            diff = (a.mean() - base_a.mean()) * 100.0
            print(f"    -> {label:<10s}: {a.mean()*100:5.2f}% ({diff:+6.2f}pp, flips={w2r:2d}/{r2w:2d}, p={pval:.3e})")

    print("\n=== 4. Table 8 — Cross-Family Gemma-4-E4B & Gemma-3n-E4B Accuracies & Paired McNemar ===")
    t8_families = [
        ("Gemma-4-E4B",  "gemma4",  ["q2_0_opt", "q1_0"]),
        ("Gemma-3n-E4B", "gemma3n", ["q2_0_opt", "q2_0_vp"]),
    ]
    for fam_name, tag, variants in t8_families:
        print(f"  {fam_name}:")
        for bench, prefix in [("PopQA-600", "popqa"), ("TriviaQA-300", "triviaqa"), ("GSM8K-300", "gsm8k"), ("HumanEval-164", "humaneval")]:
            base_a = load_ok(b1 / f"{prefix}_{tag}_IQ4_NL.jsonl")
            parts = [f"IQ4_NL={base_a.mean()*100:5.2f}%"]
            for v in variants:
                a = load_ok(b1 / f"{prefix}_{tag}_{v}.jsonl")
                w2r, r2w, pval = mcnemar_exact(base_a, a)
                parts.append(f"{v}={a.mean()*100:5.2f}% ({(a.mean()-base_a.mean())*100:+.2f}pp, {w2r}/{r2w}, p={pval:.2e})")
            print(f"    {bench:<14s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
