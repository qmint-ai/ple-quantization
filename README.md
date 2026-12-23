# Quantizing Per-Layer Embeddings to 1 and 2 Bits

Official reproducibility package, 48 per-item benchmark JSONLs, unified figure scripts, and UBSan/ASan-verified upstream `llama.cpp` `Q2_0-opt` patch for:

> **Thuat Nguyen (2026).** *Quantizing Per-Layer Embeddings to 1 and 2 Bits: Geometry, Signed Scaling, and Factual Recall.*  
> **Preprint (Zenodo Concept DOI):** [`10.5281/zenodo.25284115`](https://doi.org/10.5281/zenodo.25284115) · **PDF:** [`paper/Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits.pdf`](paper/Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits.pdf)

### Key Findings
- **Reference `llama.cpp` `Q2_0` Distortion & Signed `Q2_0-opt` (Proposition 1):** Reference `δ = max|x|` (`ggml` scale field `d`) leaves `q = 3` at `0.00%` and collapses `79.54%` of Gaussian coordinates to zero. Using an 8-start signed `fp16` scale (`0` extra bits, `0` runtime/ABI changes) cuts block MSE **`4.18×`** (`0.5148 → 0.1231`, within `+4.76%` of asymptotic 2-bit Lloyd–Max), reducing added Wiki KLD **`3.74×`** on `Qwen4-35B-A3B` and total Wiki/Code KLD **`4.73–5.60×`** on `Gemma-4-E4B`.
- **Variance-Preserving `Q2_0-VP`:** Fixes un-normalized 35-layer AltUp multiplicative gating on `Gemma-3n-E4B` (`3.85–3.89×` lower Wiki/Code KLD vs. non-VP `Q2_0-opt`, `0.2938 → 0.0763`).
- **Native Scalar vs. Custom Codebooks:** From an identical `Q8_0` source, native 1-bit `Q1_0` (`2.88 GB`) stays within `0.0017–0.0037` WikiText-2 KLD of 1-bit Product Quantization and Hot-1% Zipf tiering (`0.0065` for 2-bit `Q2_0-opt` vs. 2-bit PQ).
- **Functional Dissociation & Causal Verification:** Reasoning/code (`MATH-500`, `GSM8K`, `HumanEval`) show no statistically significant drop under 1-bit `Q1_0` PLE (`p ≥ 0.34`), whereas closed-book factual recall (`PopQA`, `TriviaQA`) degrades selectively (`6/8` DiD contrasts survive Holm–Bonferroni, `p_Holm ≤ 0.021`). Restoring only `0.0248%` entity-linked rows (`39,700` rows) recovers `77.3%` of the PopQA Test-500 gap to `Q8_0` (`27.0% → 33.8%`, **`+6.80 pp`**, `p = 5.4e-6`).
- **Serving & Memory:** On M5 Pro (24 GB) and RTX 5090, 1-bit `Q1_0` (`2.68 GiB`) drops below `llama.cpp`'s `4 GiB` `--lazy-mode auto` threshold, enabling GPU/Metal residency via `-ot` (cutting M5 Pro compressed memory `1.6–1.7 GiB` and raising raw step speed `5.7–7.0%`, while `Q2_0-opt` achieves peak 16K warm MTP throughput at `80.8 tok/s`) and lowering RTX 5090 cold TTFT `6.1–11.7%` (`176.0 ms`).

---

## Quickstart (CPU-Only, ~15 s)

```bash
pip install -r requirements.txt

# 1. Verify Proposition 1 (Proposition 2 in v3), reference Q2_0 distortion (0.00% q=3), Signed Q2_0-opt (4.18x MSE), & Q2_0-VP
python3 repro_q2_0_and_proposition2.py

# 2. Verify all 8 DiD bootstraps (200K resamples) + Tables 6, 7, 8 McNemar p-values from 48 JSONLs
python3 repro_did_and_causal_stats.py

# 3. Regenerate all 5 unified publication figures (PDF + PNG) into figures/
python3 scripts/plot_all_v5_figures.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `repro_q2_0_and_proposition2.py` | Standalone Proposition 1 (Proposition 2 in v3), reference `Q2_0` distortion, Signed `Q2_0-opt`, and `Q2_0-VP` reproducer (`numpy`) |
| `repro_did_and_causal_stats.py` | Full per-item verifier for all 8 DiD contrasts and Tables 6, 7, 8 directly from 48 bundled JSONLs |
| `upstream_llamacpp_q2_0_opt.patch` | Drop-in C99 patch for `ggml/src/ggml-quants.c` (`e3d45162`); 0 warnings/errors under ASan+UBSan (see [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md)) |
| `results/` | Verified JSON logs (including Table 1–13 sources) + **48** per-item JSONL prediction files (`blockC/`: Qwen4 PopQA/TriviaQA/HumanEval + MATH@2K summaries; `b1_b3/`: Gemma-4/3n + `preds_v2/` MATH@4K; `b7_causal/`: PopQA-600 causal restoration) |
| `scripts/` | Unified publication figure generator (`plot_all_v5_figures.py`), archival v3 plotters (`plot_*.py`), and reference GPU/Metal runners (`run_v2_*.py`, `run_metal_*.py`) documenting exact experiment logic *(runners require local checkpoints/`gguf-py`/harness helpers; all outputs are in `results/`)* |
| `paper/` | Latest publication PDF (`Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits.pdf`, matching Zenodo v4) |

---

## Artifact Identifier Mapping (Paper Table 12)

To keep the main paper free of internal experiment shorthand, the paper uses clean descriptive names mapped below to the identifiers in `scripts/` and `results/`:

| Paper Label | Internal Code / Log Identifier | Definition |
|---|---|---|
| `Hessian-2B` | `S4-H1` / `s4h1` | 27 `down_proj` (`IQ3_S`) + 80 `hc_*_up` (`Q6_K`) + Stage-2 recovery (`12.73 GB` Shard 1) |
| `Hessian-2B` (`η=0.60`) | `S4-H1-g060` | Interpolation `θ(0.60) = θ_0 + 0.60(θ_rec - θ_0)` between Stage 1 and Stage 2 |
| `MTP-2B` | `Fast2B` / `fast2b` | `UD-IQ2_XXS` experts with 2-bit quantized MTP draft head (`11.66 GB`) |
| `+Rec` | `Rec` / `joint_*` | 62-step `+0 B` Forward-KL recovery on 369 lossless/`Q8_0` non-expert tensors |
| `Q1_0` (from `IQ4_NL`) | `fromIQ4` / `q1_fromIQ4` | Direct re-quantization of public `IQ4_NL` PLE shard to `Q1_0` |
| `UD-IQ2_XXS` | `ud2` | Public Unsloth dynamic 2-bit MoE backbone (`11.88 GB` Shard 1) |
| AdamW (FP32 master) | `FP32MasterAdamW` | AdamW optimizer with FP32 master copies for `BF16`/`F16`/`Q8_0` tensors |
| `--load-mode none` | `iq4nl_cpu_nommap_n0` | Sequential `--load-mode none` run (without `--lazy-mode off`; warm OS cache) |

---

## Provenance

- **Runtime (zero patches to `ggml-quants.c`, `llama-server`, or `llama-perplexity`):**
  - Apple Metal: upstream `llama.cpp` commit `e3d45162e5dbb80442fcf2f6e4c5e51a3526c33e`.
  - RTX 5090 CUDA: `llama.cpp` from upstream commit `2ed8d0971bdc7b488dd58d21fd6ce1a0dc2b5737` (Dec. 6, 2026; built from a detached `git archive`, so `--version` reports `build 0, commit unknown`; GNU 13.3.0 Linux `x86_64`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `sm_120a`), with five unrelated local grouped-expert/tooling changes inactive on all standard GGUF checkpoints evaluated.
- **Checkpoints:** `Qwen/Qwen4-35B-A3B` (Unsloth `UD-IQ2_XXS` `23.40 GB` & `Q8_0` `56 GB`), `unsloth/gemma-4-E4B-it-GGUF` (`Q8_0`, `8.19 GB`), `unsloth/gemma-3n-E4B-it-GGUF` (`Q8_0`, `7.35 GB`).
- **Eval Protocol:** KLD & PPL on `6 × 2,048`-token splits of both WikiText-2 and upstream `llama.cpp` C/C++ source files (`-c 2048 --chunks 6 -fa 1`); greedy (`T=0.0`, `enable_thinking=false`) on PopQA-600 (200 H/M/T), TriviaQA-300 (`rc.nocontext`), MATH-500 (`2K`/`4K`), HumanEval-164, and GSM8K-300.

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
