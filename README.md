# Quantizing Per-Layer Embeddings to 1 and 2 Bits

Official reproducibility package, 48 per-item benchmark JSONLs, and UBSan/ASan-verified upstream `llama.cpp` `Q2_0-opt` patch for:

> **Thuat Nguyen (2026).** *Quantizing Per-Layer Embeddings to 1 and 2 Bits: Geometry, Signed Scaling, and Factual Recall.*  
> **Preprint (Zenodo Concept DOI):** [`10.5281/zenodo.25284115`](https://doi.org/10.5281/zenodo.25284115) · **PDF:** [`paper/`](paper/Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits_v3.pdf)

### Key Findings
- **Upstream `llama.cpp` `Q2_0` Bug & Signed `Q2_0-opt`:** Stock `d = max|x|` leaves `q = 3` at `0.00%` and collapses `79.54%` of Gaussian weights to zero. Flipping the existing signed `fp16` scale (`0` extra bits, `0` runtime/ABI changes) cuts block MSE **`4.18×`** (`0.5148 → 0.1231`, within `+4.76%` of asymptotic 2-bit Lloyd–Max) and slashes Wiki/Code KLD **`3.7–5.6×`** on `Qwen4-35B-A3B` and `Gemma-4-E4B`.
- **Variance-Preserving `Q2_0-VP`:** Fixes un-normalized 35-layer AltUp multiplicative gating on `Gemma-3n-E4B` (`3.85–3.89×` lower Wiki/Code KLD).
- **Functional Dissociation & Causal Verification:** Reasoning/code (`MATH-500`, `GSM8K`, `HumanEval`) are robust to 1-bit `Q1_0` PLE, whereas entity recall (`PopQA`, `TriviaQA`) selectively degrades (`6/8` DiD contrasts survive Holm–Bonferroni) and is causally restored (`+6.60 pp`, `p = 5.38e-6`) by restoring only entity-linked PLE rows.

---

## Quickstart (CPU-Only, ~15 s)

```bash
pip install -r requirements.txt

# 1. Verify Proposition 2, stock Q2_0 bug (0.00% q=3), Signed Q2_0-opt (4.18x MSE), & Q2_0-VP
python3 repro_q2_0_and_proposition2.py

# 2. Verify all 8 DiD bootstraps (200K resamples) + Tables 6, 7, 8 McNemar p-values from 48 JSONLs
python3 repro_did_and_causal_stats.py

# 3. Regenerate publication figures (PDF + PNG) into figures/
python3 scripts/plot_paper4_v2_figures.py
python3 scripts/plot_fig5.py
python3 scripts/plot_fig6_causal_and_gemma.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `repro_q2_0_and_proposition2.py` | Standalone Proposition 2, stock `Q2_0` bug, Signed `Q2_0-opt`, and `Q2_0-VP` reproducer (`numpy`) |
| `repro_did_and_causal_stats.py` | Full per-item verifier for all 8 DiD contrasts and Tables 6, 7, 8 directly from 48 bundled JSONLs |
| `upstream_llamacpp_q2_0_opt.patch` | Drop-in C99 patch for `ggml/src/ggml-quants.c` (`e3d45162`); 0 warnings/errors under ASan+UBSan (see [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md)) |
| `results/` | Verified JSON logs + **48** per-item JSONL prediction files (`blockC/`: Qwen4 PopQA/TriviaQA/HumanEval + MATH@2K summaries; `b1_b3/`: Gemma-4/3n + `preds_v2/` MATH@4K; `b7_causal/`: PopQA-600 causal restoration) |
| `scripts/` | Figure scripts (`plot_*.py`) and reference GPU/Metal runners (`run_v2_*.py`, `run_metal_*.py`) documenting exact experiment logic *(runners require local checkpoints/`gguf-py`/harness helpers; all outputs are in `results/`)* |
| `paper/` | Frozen Zenodo v3 archival PDF *(note: `plot_paper4_v2_figures.py` includes separated Gemma-3n/4 full-layer labels for the upcoming arXiv update)* |

---

## Provenance

- **Runtime (zero inference patches):** Apple Metal `llama.cpp` `e3d45162e5dbb80442fcf2f6e4c5e51a3526c33e`; RTX 5090 CUDA unmodified `1.1.1-dev` (`build 0`, GNU 13.3.0 Linux `x86_64`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`).
- **Checkpoints:** `Qwen/Qwen4-35B-A3B` (Unsloth `UD-IQ2_XXS` `23.40 GB` & `Q8_0` `56 GB`), `unsloth/gemma-4-E4B-it-GGUF` (`Q8_0`, `8.19 GB`), `unsloth/gemma-3n-E4B-it-GGUF` (`Q8_0`, `7.35 GB`).
- **Eval Protocol:** KLD on WikiText-2 + `llama.cpp` C/C++ chunks (`6 × 2,048` tokens, `-fa 1`); greedy (`T=0.0`, `enable_thinking=false`) on PopQA-600 (200 H/M/T), TriviaQA-300 (`rc.nocontext`), MATH-500 (`2K`/`4K`), HumanEval-164, and GSM8K-300.

---

## Citation

```bibtex
@misc{nguyen2026ple,
  title     = {Quantizing Per-Layer Embeddings to 1 and 2 Bits: Geometry, Signed Scaling, and Factual Recall},
  author    = {Nguyen, Thuat},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25284115},
  url       = {https://doi.org/10.5281/zenodo.25284115}
}
```
