#!/usr/bin/env python3
"""Minimal standalone reproducer for Paper 4 (DOI: 10.5281/zenodo.25284115):
1. Reproduces upstream llama.cpp `quantize_row_q2_0_ref` bug (q=3 occurs 0.00%, q=1 collapses 79.57%).
2. Verifies Proposition 1 (Proposition 2 in v3): Signed Q2_0-opt achieves MSE 0.1231 (4.18x lower than stock, +4.76% vs 2-bit Lloyd-Max).
3. Verifies Variance-Preserving Q2_0-VP (exact block L2 norm preservation for un-normalized AltUp gates).
"""
from __future__ import annotations

import numpy as np


def quantize_q2_0_stock(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact upstream llama.cpp ggml-quants.c:71-107 `quantize_row_q2_0_ref`."""
    amax = np.max(np.abs(G), axis=1, keepdims=True)
    d = amax.astype(np.float16).astype(np.float32)
    id_ = np.where(amax > 0.0, 1.0 / amax, 0.0)
    q = np.clip(np.trunc(G * id_ + np.where(G * id_ >= 0, 0.5, -0.5)) + 1, 0, 3).astype(np.int32)
    rec = (q - 1).astype(np.float32) * d
    return q, rec


def quantize_q2_0_signed_opt(G: np.ndarray, vp: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Signed Q2_0-opt (Proposition 1; Proposition 2 in v3) or Variance-Preserving Q2_0-VP (0 runtime/ABI changes)."""
    std = np.sqrt(np.mean(G**2, axis=1, keepdims=True)).clip(min=1e-8)
    best_err = np.full((len(G), 1), np.inf, dtype=np.float32)
    d_best = np.zeros((len(G), 1), dtype=np.float32)
    q_best = np.ones_like(G, dtype=np.int32)

    for sign in (1.0, -1.0):
        for mult in (0.90, 1.05, 1.20, 1.35):
            d_c = sign * mult * std
            for _ in range(2):
                q_c = np.clip(np.round(G / d_c) + 1.0, 0.0, 3.0)
                v = q_c - 1.0
                v2 = np.maximum(np.sum(v**2, axis=1, keepdims=True), 1.0)
                d_c = np.sum(G * v, axis=1, keepdims=True) / v2
                d_c = np.where(np.abs(d_c) < 1e-8, sign * 1e-8, d_c)
            q_c = np.clip(np.round(G / d_c) + 1.0, 0.0, 3.0)
            v = q_c - 1.0
            d_f16 = d_c.astype(np.float16).astype(np.float32)
            err = np.sum((G - v * d_f16) ** 2, axis=1, keepdims=True)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            d_best = np.where(mask, d_f16, d_best)
            q_best = np.where(mask, q_c.astype(np.int32), q_best)

    v_best = (q_best - 1).astype(np.float32)
    if vp:
        g_norm = np.linalg.norm(G, axis=1, keepdims=True)
        v_norm = np.linalg.norm(v_best, axis=1, keepdims=True)
        d_vp = np.where(v_norm > 0.0, np.sign(d_best) * (g_norm / np.maximum(v_norm, 1e-12)), 0.0)
        d_best = d_vp.astype(np.float16).astype(np.float32)
    return q_best, v_best * d_best


def main() -> None:
    rng = np.random.default_rng(42)
    G = rng.standard_normal((250_000, 64)).astype(np.float32)

    q_stk, rec_stk = quantize_q2_0_stock(G)
    q_opt, rec_opt = quantize_q2_0_signed_opt(G, vp=False)
    q_vp, rec_vp = quantize_q2_0_signed_opt(G, vp=True)

    mse_stk = float(np.mean((G - rec_stk) ** 2))
    mse_opt = float(np.mean((G - rec_opt) ** 2))
    mse_vp = float(np.mean((G - rec_vp) ** 2))
    mse_lm = 0.11748

    print("=== Upstream llama.cpp Q2_0 Stock Bug (250K Gaussian B=64 blocks) ===")
    for lvl in range(4):
        print(f"  P(q = {lvl}) = {np.mean(q_stk == lvl) * 100:6.2f}%")
    print(f"  Stock Q2_0-stk MSE = {mse_stk:.5f}  ({mse_stk / mse_lm:.2f}x asymptotic 2-bit Lloyd-Max)")
    print(f"  Stock norm ratio   = {np.mean(np.linalg.norm(rec_stk, axis=1) / np.linalg.norm(G, axis=1)):.4f}")

    print("\n=== Proposition 1 (v3: Prop. 2): Signed Q2_0-opt (0 extra bits, 0 runtime changes) ===")
    for lvl in range(4):
        print(f"  P(q = {lvl}) = {np.mean(q_opt == lvl) * 100:6.2f}%")
    print(f"  Signed Q2_0-opt MSE = {mse_opt:.5f}  (+{(mse_opt / mse_lm - 1) * 100:.2f}% vs 2b LM; {mse_stk / mse_opt:.2f}x lower than stock!)")
    print(f"  Signed norm ratio   = {np.mean(np.linalg.norm(rec_opt, axis=1) / np.linalg.norm(G, axis=1)):.4f}")

    print("\n=== Variance-Preserving Q2_0-VP (for un-normalized AltUp gates) ===")
    print(f"  Signed Q2_0-VP MSE  = {mse_vp:.5f}")
    print(f"  VP norm ratio       = {np.mean(np.linalg.norm(rec_vp, axis=1) / np.linalg.norm(G, axis=1)):.5f}")


if __name__ == "__main__":
    main()
