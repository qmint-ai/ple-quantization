# Reproducibility Package: *Quantizing Per-Layer Embeddings to 1 and 2 Bits*

Official reproducibility scripts, verified result logs, per-item benchmark predictions, and upstream `llama.cpp` `Q2_0-opt` patch for:

> **Thuat Nguyen (2026).** *Quantizing Per-Layer Embeddings to 1 and 2 Bits: Geometry, Signed Scaling, and Factual Recall.*  
> Zenodo Preprint Concept DOI: [`10.5281/zenodo.25284115`](https://doi.org/10.5281/zenodo.25284115) (live Zenodo v3 archival PDF bundled in `paper/`)

---

## 1. Quick CPU-Only Reproducers

Install lightweight Python dependencies:

```bash
pip install -r requirements.txt
```

1. **Proposition 2 & `Q2_0` encoder reproducer (`numpy` only, ~5 seconds):** reproduces the upstream `llama.cpp` `Q2_0` `q=3` zero-occurrence behavior (`0.00%` utilization; `79.54%` exact analytical / `79.57%` on 250K Monte Carlo blocks in the paper / `79.59%` on this 50K fast reproducer), **Proposition 2** (`Signed Q2_0-opt`, `4.18×` lower MSE than stock), and Variance-Preserving `Q2_0-VP`:

```bash
python3 repro_q2_0_and_proposition2.py
```

2. **Per-item statistical & benchmark verifier (`numpy` only, ~5 seconds):** verifies all 8 Difference-in-Effects (`DiD`) 200,000-resample 95% CIs + Holm–Bonferroni $p$-values, native-vs-emulated `Q1_0` agreement (`97.83%`), Causal Selective Row Restoration flip counts (Table 7), and every Table 6 (`Qwen4-35B-A3B`) & Table 8 (`Gemma-4-E4B`, `Gemma-3n-E4B`) accuracy and paired McNemar $p$-value directly from the 37 bundled per-item JSONL prediction files:

```bash
python3 repro_did_and_causal_stats.py
```

3. **Regenerate publication figures (`numpy` + `matplotlib`) into `figures/`:**

```bash
python3 scripts/plot_paper4_v2_figures.py
python3 scripts/plot_fig5.py
python3 scripts/plot_fig6_causal_and_gemma.py
```

*(Note: `paper/Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits_v3.pdf` matches the frozen Zenodo v3 archive verbatim; `scripts/plot_paper4_v2_figures.py` incorporates separated Gemma-3n/Gemma-4 full-layer labels for the upcoming arXiv figure update.)*

---

## 2. Exact Software & Model Provenance

- **Upstream `llama.cpp` runtime (zero inference patches):**
  - Apple Silicon Metal build commit: `e3d45162e5dbb80442fcf2f6e4c5e51a3526c33e`
  - CUDA RTX 5090 build: unmodified `llama.cpp` `1.1.1-dev` from a detached source tree (`build 0, commit unknown`, GNU 13.3.0 Linux `x86_64`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`) with native `GGML_TYPE_Q1_0` (`QK1_0=128`) and `GGML_TYPE_Q2_0` (`QK2_0=64`)
- **Public Model Checkpoints:**
  - `Qwen/Qwen4-35B-A3B`: Unsloth `UD-IQ2_XXS` (`23.40 GB`, 2 shards) & `Q8_0` (`56 GB` reference)
  - `Gemma-4-E4B-it`: `unsloth/gemma-4-E4B-it-GGUF` (`gemma-4-E4B-it-Q8_0.gguf`, `8.19 GB`)
  - `Gemma-3n-E4B-it`: `unsloth/gemma-3n-E4B-it-GGUF` (`gemma-3n-E4B-it-Q8_0.gguf`, `7.35 GB`)
- **Evaluation Corpora & Prompts:**
  - KLD: WikiText-2 test + Code corpus (`6 × 2,048` tokens from upstream `llama.cpp` C/C++ source files) via `llama-perplexity --kl-divergence --kl-divergence-base <ref.kld> -c 2048 --chunks 6 -ngl 99 -fa 1`
  - Downstream greedy (`temperature=0.0, top_p=1.0`, `enable_thinking=false`):
    - PopQA-600 (deterministic stratified 200 Head / 200 Mid / 200 Tail from `akariasai/PopQA`)
    - TriviaQA-300 (`mandarjoshi/trivia_qa`, `rc.nocontext`)
    - Full MATH-500 (`HuggingFaceH4/MATH-500`, `max_tokens=2048` & `4096`)
    - HumanEval-164 (`openai/openai_humaneval`, executable pass@1)
    - GSM8K-300 (`openai/gsm8k`, Gemma cross-family suite)

---

## 3. Repository Layout

- `repro_q2_0_and_proposition2.py` — Standalone Proposition 2 & `Q2_0` encoder reproducer
- `repro_did_and_causal_stats.py` — Standalone per-item verifier for Tables 6, 7, 8 and all 8 DiD contrasts
- `upstream_llamacpp_q2_0_opt.patch` & `PR_DESCRIPTION.md` — UBSan/ASan-verified drop-in C99 patch for `ggml/src/ggml-quants.c` (against `e3d45162e5dbb80442fcf2f6e4c5e51a3526c33e`)
- `paper/Nguyen2026_Quantizing_PerLayer_Embeddings_1_2_Bits_v3.pdf` — Zenodo v3 preprint PDF
- `requirements.txt`, `CITATION.cff`, `LICENSE` — Dependencies, CFF 1.2.0 metadata, and MIT license
- `scripts/` — Figure regeneration scripts (`plot_paper4_v2_figures.py`, `plot_fig5.py`, `plot_fig6_causal_and_gemma.py`) and reference GPU/Metal experiment runners (`run_v2_full_262k_svd.py` [Table 1], `run_v2_b8_q8_pq_hotcold.py` [Table 5], `run_v2_b7_causal_restore.py` [Table 7], `run_v2_b1_b3_gemma_math4k.py` [Table 8], `run_metal_sys_profiling_v3.py` [Table 10]). *Note:* The `run_v2_*.py` runners document exact experiment logic and depend on local model checkpoints, `gguf-py`, and harness helpers; all verified JSON/JSONL outputs produced by those runs are bundled directly under `results/`.
- `results/` — Verified JSON logs and 37 per-item JSONL prediction files (`blockC/` contains Qwen4 PopQA/TriviaQA/HumanEval JSONLs and MATH-500@2K summaries; `b1_b3/` contains Gemma-4/3n JSONLs and `b1_b3/preds_v2/` contains full per-item Qwen4 MATH-500@4K JSONLs; `b7_causal/` contains PopQA-600 causal restoration JSONLs).

---

## 4. Citation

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
