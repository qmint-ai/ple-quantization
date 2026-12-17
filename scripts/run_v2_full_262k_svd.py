#!/usr/bin/env python3
"""Paper 4 v2 — Track B2 (0% GPU, CPU-only):
Exact Streaming Full-Row SVD (X^T X / N in float64) across ALL 262,144 rows of Gemma-4-E4B and Gemma-3n-E4B
PLE & token_embd (and 100K/248K rows of Qwen4), eliminating the 2,048-row Marchenko-Pastur bias in Table 1!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
EXP_ROOT = Path(os.environ.get("QUANT_EXP_DIR", "."))

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

sys.path.insert(0, str(EXP_ROOT / "src/llama.cpp-p3/gguf-py"))
sys.path.insert(0, str(EXP_ROOT / "repo/src"))
import gguf
from moeq.recovery.ggml_dequant import dequant_cpu_np

V2_DIR = (EXP_ROOT / "paper4/v2")
OUT_JSON = V2_DIR / "results/p4v2_full_262k_svd.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

GEMMA4_Q8 = V2_DIR / "models/gemma-4-E4B-it-Q8_0.gguf"
GEMMA3N_Q8 = V2_DIR / "models/gemma-3n-E4B-it-Q8_0.gguf"
QWEN4_Q8 = (EXP_ROOT / "mac/q8own/Qwen4-35B-A3B-Q8_0.gguf")


def streaming_exact_svd(
    gguf_path: Path,
    tensor_name: str,
    col_slice: tuple[int, int] | None = None,
    max_rows: int | None = None,
    chunk_rows: int = 16384,
) -> dict:
    t0 = time.time()
    r = gguf.GGUFReader(str(gguf_path), "r")
    t = [x for x in r.tensors if x.name == tensor_name][0]
    dim_full, n_total = int(t.shape[0]), int(t.shape[1])
    qt = t.tensor_type.name
    rb = int(t.n_bytes // n_total)
    raw = t.data.view(np.uint8).reshape(n_total, rb)

    if max_rows is not None and max_rows < n_total:
        rng = np.random.default_rng(42)
        row_idx = np.sort(rng.choice(n_total, size=max_rows, replace=False))
    else:
        row_idx = np.arange(n_total)

    n = len(row_idx)
    c0, c1 = col_slice if col_slice is not None else (0, dim_full)
    d = c1 - c0

    # Pass 1: exact mean & sum_xx (C = E[x x^T] - mu mu^T) in float64 using float32 matmul + float64 accumulation
    sum_x = np.zeros(d, dtype=np.float64)
    gram = np.zeros((d, d), dtype=np.float64)
    for s in range(0, n, chunk_rows):
        idx = row_idx[s : min(s + chunk_rows, n)]
        raw_c = np.ascontiguousarray(raw[idx])
        xf = dequant_cpu_np(qt, raw_c, (len(idx), dim_full))[:, c0:c1]  # float32 [cnt, d]
        sum_x += xf.sum(axis=0, dtype=np.float64)
        gram += (xf.T @ xf).astype(np.float64)

    mu = sum_x / n
    cov = (gram / n) - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    p = eig / max(float(np.sum(eig)), 1e-18)
    r_eff = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-18)))))
    cum = np.cumsum(p)
    top25 = float(cum[max(1, int(round(d * 0.25))) - 1] * 100.0)
    top125 = float(cum[max(1, int(round(d * 0.125))) - 1] * 100.0)
    top50 = float(cum[max(1, int(round(d * 0.50))) - 1] * 100.0)

    res = {
        "file": gguf_path.name,
        "tensor": tensor_name,
        "rows_used": int(n),
        "total_rows": int(n_total),
        "dim": int(d),
        "aspect_gamma_d_over_n": round(d / n, 5),
        "r_eff": round(r_eff, 2),
        "r_eff_over_d": round(r_eff / d, 4),
        "top_12_5pct_energy": round(top125, 2),
        "top_25pct_energy": round(top25, 2),
        "top_50pct_energy": round(top50, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [SVD] {gguf_path.name:28s} {tensor_name:28s} N={n:7d} d={d:5d} (gamma={d/n:.4f}) -> "
        f"r_eff/d={res['r_eff_over_d']:.4f} top25%={res['top_25pct_energy']:.2f}% ({res['elapsed_s']}s)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    out = {"exact_streaming_svd": {}}
    jobs = [
        ("qwen4_ple_100k", QWEN4_Q8, "per_layer_token_embd.weight", None, 100_000),
        ("qwen4_token_embd_full", QWEN4_Q8, "token_embd.weight", None, None),
        ("gemma4_ple_L21_full262k", GEMMA4_Q8, "per_layer_token_embd.weight", (21 * 256, 22 * 256), None),
        ("gemma3n_ple_L17_full262k", GEMMA3N_Q8, "per_layer_token_embd.weight", (17 * 256, 18 * 256), None),
        ("gemma4_token_embd_full262k", GEMMA4_Q8, "token_embd.weight", None, None),
        ("gemma3n_token_embd_full262k", GEMMA3N_Q8, "token_embd.weight", None, None),
        ("gemma3n_ple_full35L_full262k", GEMMA3N_Q8, "per_layer_token_embd.weight", None, None),
        ("gemma4_ple_full42L_full262k", GEMMA4_Q8, "per_layer_token_embd.weight", None, None),
    ]
    for key, p, tname, cslice, mr in jobs:
        if not p.exists():
            print(f"SKIP missing {p}", flush=True)
            continue
        out["exact_streaming_svd"][key] = streaming_exact_svd(p, tname, cslice, mr)
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    out["total_elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[FULL 262K SVD COMPLETE in {out['total_elapsed_s']}s -> {OUT_JSON}]", flush=True)


if __name__ == "__main__":
    main()
