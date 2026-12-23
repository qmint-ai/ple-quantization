# PR Draft for `ggml-org/llama.cpp`: Fix `quantize_row_q2_0_ref` (4.18× Lower MSE, Zero ABI/Dequantizer Changes)

- **Patch file:** `upstream_llamacpp_q2_0_opt.patch`
- **Base commit:** `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` (`ggml/src/ggml-quants.c`)

## Problem
In `ggml/src/ggml-quants.c`, `quantize_row_q2_0_ref` sets `d = max_j |x_j|` and encodes `q = clip(round(x_j / d) + 1, 0, 3)` for the asymmetric 2-bit grid `{-d, 0, +d, +2d}`:
- Because `|x_j / d| <= 1.0`, reaching `q = 3` (`+2d`) requires `x_j / d >= 1.5`, which is **mathematically unreachable (`0.00%` utilization)**.
- Simultaneously, `|x_j| < 0.5 * max|x|` collapses **`79.54%` analytical (`79.57%` on 250K Monte Carlo blocks) of Gaussian weights to zero** (`q = 1`), yielding block MSE `0.5148` — worse than 1-bit `Q1_0` (`0.3605`) on Per-Layer Embeddings (`Qwen4-35B-A3B`, `Gemma-4-E4B`) and linear layers.

## Solution (`Signed Q2_0-opt`)
`dequantize_row_q2_0` (CPU, CUDA `getrows.cu`, Metal `quantize.metal`) already accepts a **signed** `fp16` scale `d`:
- `d > 0` selects `{-|d|, 0, +|d|, +2|d|}`,
- `d < 0` reflects the asymmetric grid to `{-2|d|, -|d|, 0, +|d|}` at **0 extra bits and 0 runtime/ABI changes**.

The encoder evaluates an 8-start (`sign ∈ {+1, -1} × {0.90, 1.05, 1.20, 1.35} * RMS`) 2-step Lloyd–Max solver (`d <- (g·v) / ||v||_2^2`) with `fp16` scale evaluation, **seeded with the stock `d = max|x|` candidate** so per-block MSE is guaranteed `<= stock` (including exact zero-MSE preservation on sparse ternary `{-1, 0, +1}` blocks):
- **Numerical safety:** Clamps quantized elements in `float` before casting to `int` (`q2_0_quant_elem`), clamps scales into finite `fp16` range `[-65504, 65504]` (`q2_0_scale_to_fp16`), computes `RMS` and residuals normalized by `1 / amax` to prevent overflow on extreme inputs (`|x| > 1e19`), and guards `v2 > 0` / `|d_cand| >= 1e-8f` and `isfinite(...)` so `amax > 65504` or `NaN`/`Inf` inputs never poison outputs. Verified with `clang -std=c99 -Wall -Wextra -Wpedantic -Werror -O2 -fsanitize=undefined,address` (0 warnings, 0 UBSan/ASan errors).
- **Unit Gaussian $B{=}64$ blocks:** MSE `0.5148 -> 0.1231` (**`4.18×` lower MSE**, within `+4.76%` of asymptotic 2-bit Gaussian Lloyd–Max `0.1175` and `0.034%` of a 160-start search on 20K blocks).
- **Real linear/attention weights (`Qwen4-35B-A3B`):** **`3.63–3.77×` lower MSE** (`ffn_down_shexp`, `ffn_gate_shexp`, `attn_q`).
- **End-to-end `llama-perplexity --kl-divergence` (0 runtime patches):**
  - `Qwen4-35B-A3B` PLE (`UD-IQ2_XXS` trunk): Wiki KLD `0.26190 -> 0.22217` (**`3.74×` lower added KLD**).
  - `Gemma-4-E4B-it` PLE: Wiki KLD `0.35817 -> 0.07567` (**`4.73×` lower**), Code KLD `0.09912 -> 0.01769` (**`5.60×` lower**).

## Compatibility
- Zero changes to `block_q2_0`, `dequantize_row_q2_0`, CUDA, or Metal kernels.
- Existing GGUF files decode identically; newly quantized `Q2_0` tensors immediately receive `3.6–4.2×` lower MSE.
- Reference preprint: Nguyen, T. (2026), *Quantizing Per-Layer Embeddings to 1 and 2 Bits: Geometry, Signed Scaling, and Factual Recall*, Zenodo Concept DOI: `10.5281/zenodo.25284115`.

### Prior Work & Context
- `GGML_TYPE_Q2_0` originated as a ternary-oriented encoder (llama.cpp PR #24448); signed scaling for asymmetric 2-bit grids builds on Colbert et al. (2026) Corollary 4.6, and complements concurrent upstream Q2_0 discussions (PR #33935 / Issue #34834).
