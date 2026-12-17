#!/usr/bin/env python3
"""Paper 4 v2 — Track B3 (Full MATH-500 at max_tokens=4,096 + thinking:true MATH-100)
+ Track B1 (Cross-Family Functional Dissociation on Gemma-4-E4B & Gemma-3n-E4B:
PopQA-600, TriviaQA-300, GSM8K-300, HumanEval-164).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
EXP_ROOT = Path(os.environ.get("QUANT_EXP_DIR", "."))

import numpy as np
import torch
from datasets import load_dataset

sys.path.insert(0, str(EXP_ROOT / "src/llama.cpp-p3/gguf-py"))
sys.path.insert(0, str(EXP_ROOT / "repo/src"))
sys.path.insert(0, str(EXP_ROOT / "paper4"))
sys.path.insert(0, str(EXP_ROOT / "paper4/v2"))

import gguf
from build_qwen4_compressed_ple import pack_q1_0_gpu, pack_q2_0_gpu
from eval_p4_phase3_all import start_server, stop_server
from moeq.recovery.ggml_dequant import dequant_cpu_np, quantize_cpu_np, row_bytes
from run_blockC_factual_math500_code import check_humaneval_pass, match_any_answer, mcnemar_exact_p

V2_DIR = (EXP_ROOT / "paper4/v2")
DATA_DIR = V2_DIR / "data"
MOD_DIR = V2_DIR / "models"
TMP_DIR = V2_DIR / "tmp_b1_gemma"
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = V2_DIR / "results/b1_b3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = V2_DIR / "results/p4v2_b1_b3_gemma_math4k.json"
PY = str(EXP_ROOT / "venv/bin/python")
EVAL_V2 = str(EXP_ROOT / "recovery/v2_bench/eval_hard_bench_v2.py")
PLE_NAME = "per_layer_token_embd.weight"


def pack_q2_0_vp_gpu(x: torch.Tensor) -> np.ndarray:
    """Exact Signed Q2_0-VP packer [N, 128] float32 -> [N, 36] uint8:
    First finds 8-start 2-step Lloyd-Max optimal grid `v` and sign, then replaces d with
    Variance-Preserving scale d_vp = sign(d_opt) * ||g||_2 / ||v||_2 (0 if ||v||_2 == 0).
    """
    N = x.shape[0]
    g = x.view(N * 2, 64)
    std = g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    best_err = torch.full((N * 2, 1), float("inf"), device=x.device, dtype=torch.float32)
    d_best = torch.zeros((N * 2, 1), device=x.device, dtype=torch.float32)
    q_best = torch.ones((N * 2, 64), device=x.device, dtype=torch.uint8)

    for sign in (1.0, -1.0):
        for mult in (0.90, 1.05, 1.20, 1.35):
            d_cand = sign * mult * std
            for _ in range(2):
                q_c = torch.clamp(torch.round(g / d_cand) + 1.0, 0.0, 3.0)
                v = q_c - 1.0
                v2 = v.pow(2).sum(dim=-1, keepdim=True).clamp_min(1.0)
                d_cand = (g * v).sum(dim=-1, keepdim=True) / v2
                d_cand = torch.where(d_cand.abs() < 1e-8, torch.full_like(d_cand, sign * 1e-8), d_cand)
            q_c = torch.clamp(torch.round(g / d_cand) + 1.0, 0.0, 3.0)
            v = q_c - 1.0
            d_f16 = d_cand.to(torch.float16).to(torch.float32)
            err = (g - v * d_f16).pow(2).sum(dim=-1, keepdim=True)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            d_best = torch.where(mask, d_cand, d_best)
            q_best = torch.where(mask, q_c.to(torch.uint8), q_best)

    # Apply exact Variance-Preserving scale d_vp = sign(d_best) * ||g||_2 / ||v||_2 (0 if ||v||_2 == 0)
    v_best = q_best.to(torch.float32) - 1.0
    g_norm = g.pow(2).sum(dim=-1, keepdim=True).sqrt()
    v_norm = v_best.pow(2).sum(dim=-1, keepdim=True).sqrt()
    d_vp = torch.where(v_norm > 0.0, torch.sign(d_best) * (g_norm / v_norm.clamp_min(1e-12)), torch.zeros_like(d_best))

    # Pack exact GGML block_q2_0 (2B fp16 d + 16B packed 2-bit qs)
    q = q_best.view(N * 2, 16, 4)
    packed = q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)  # [N*2, 16] uint8
    d_u8 = d_vp.to(torch.float16).contiguous().view(torch.uint8)  # [N*2, 2]
    return torch.cat([d_u8, packed], dim=1).reshape(N, 36).cpu().numpy()


def build_gemma_ple_variant_v2(src_gguf: Path, out_gguf: Path, mode: str, device: torch.device) -> Path:
    r = gguf.GGUFReader(str(src_gguf), "r")
    t_ple = [t for t in r.tensors if t.name == PLE_NAME][0]
    dim, n_rows = int(t_ple.shape[0]), int(t_ple.shape[1])
    src_qt = t_ple.tensor_type.name
    src_rb = int(t_ple.n_bytes // n_rows)
    src_u8 = t_ple.data.view(np.uint8).reshape(n_rows, src_rb)

    if mode == "q1_0":
        dst_enum = gguf.GGMLQuantizationType.Q1_0
        dst_rb = (dim // 128) * 18
    elif mode in ("q2_0_opt", "q2_0_vp"):
        dst_enum = gguf.GGMLQuantizationType.Q2_0
        dst_rb = (dim // 64) * 18
    else:
        dst_enum = getattr(gguf.GGMLQuantizationType, mode)
        dst_rb = row_bytes(mode, dim)

    chunk = 8192
    dst_buf = np.empty((n_rows, dst_rb), dtype=np.uint8)
    for s in range(0, n_rows, chunk):
        e = min(s + chunk, n_rows)
        raw_c = np.ascontiguousarray(src_u8[s:e])
        xf_np = dequant_cpu_np(src_qt, raw_c, (e - s, dim))
        if mode == "q1_0":
            xt = torch.from_numpy(xf_np).to(device).reshape(-1, 128)
            dst_buf[s:e] = pack_q1_0_gpu(xt).reshape(e - s, dst_rb)
        elif mode == "q2_0_opt":
            xt = torch.from_numpy(xf_np).to(device).reshape(-1, 128)
            dst_buf[s:e] = pack_q2_0_gpu(xt, optimal=True).reshape(e - s, dst_rb)
        elif mode == "q2_0_vp":
            xt = torch.from_numpy(xf_np).to(device).reshape(-1, 128)
            dst_buf[s:e] = pack_q2_0_vp_gpu(xt).reshape(e - s, dst_rb)
        else:
            im_flat = np.ones(dim, dtype=np.float32) if mode.startswith("IQ") else None
            dst_buf[s:e] = quantize_cpu_np(mode, xf_np, im_flat)

    tmp_p = out_gguf.with_name(out_gguf.name + ".tmp")
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(tmp_p), arch=arch, endianess=r.endianess, use_temp_file=False)
    for k, field in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        val = field.contents()
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[-1] if len(field.types) > 1 else None
            w.add_key_value(k, val, gguf.GGUFValueType.ARRAY, sub_type=sub_type)
        elif vtype == gguf.GGUFValueType.STRING:
            w.add_string(k, val)
        elif vtype == gguf.GGUFValueType.UINT32:
            w.add_uint32(k, int(val))
        elif vtype == gguf.GGUFValueType.INT32:
            w.add_int32(k, int(val))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            w.add_float32(k, float(val))
        elif vtype == gguf.GGUFValueType.BOOL:
            w.add_bool(k, bool(val))
        elif vtype == gguf.GGUFValueType.UINT64:
            w.add_uint64(k, int(val))
        elif vtype == gguf.GGUFValueType.INT64:
            w.add_int64(k, int(val))
        elif vtype == gguf.GGUFValueType.FLOAT64:
            w.add_float64(k, float(val))
        elif vtype == gguf.GGUFValueType.UINT16:
            w.add_uint16(k, int(val))
        elif vtype == gguf.GGUFValueType.INT16:
            w.add_int16(k, int(val))

    for t in r.tensors:
        if t.name == PLE_NAME:
            w.add_tensor_info(t.name, (n_rows, dst_rb), np.dtype(np.uint8), int(dst_buf.nbytes), dst_enum)
        else:
            w.add_tensor_info(t.name, t.data.shape, np.dtype(t.data.dtype), int(t.data.nbytes), t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    fout = w.fout[0]
    w.write_padding(fout, fout.tell())
    for t in r.tensors:
        if t.name == PLE_NAME:
            dst_buf.tofile(fout)
            w.write_padding(fout, int(dst_buf.nbytes))
        else:
            np.asarray(t.data).tofile(fout)
            w.write_padding(fout, int(t.n_bytes))
        w.tensors[0].pop(t.name)
    w.state = gguf.gguf_writer.WriterState.WEIGHTS
    w.close()
    tmp_p.replace(out_gguf)
    return out_gguf


def chat_generic(url: str, prompt: str, max_tokens: int = 128, system: str | None = None, thinking: bool = False) -> str:
    msgs = []
    if system:
        # Gemma-3n/4 templates work reliably even when system is prepended to user if needed,
        # but llama-server Jinja templates support system role cleanly.
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    body = {
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def eval_factual(url: str, ds_path: Path, tag: str, kind: str, workers: int = 4) -> dict:
    rows = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
    t0 = time.time()
    sys_msg = "Answer the factual question concisely with only the entity name or short answer. Do not explain."

    def _one(i: int, r: dict):
        pred = chat_generic(url, r["question"], max_tokens=64, system=sys_msg)
        ok = match_any_answer(pred, r["answers"])
        return i, {"id": r.get("id", i), "tier": r.get("tier", "all"), "ok": ok, "pred": pred[:120]}

    preds = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_one, i, r) for i, r in enumerate(rows)]):
            i, rec = f.result()
            preds[i] = rec
    (OUT_DIR / f"{kind}_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")
    ok_c = sum(int(x["ok"]) for x in preds)
    res = {"n": len(preds), "correct": ok_c, "acc_pct": round(ok_c / len(preds) * 100.0, 2), "sec": round(time.time() - t0, 1)}
    print(f"  [{tag:24s}] {kind.upper():8s}: {ok_c}/{len(preds)} ({res['acc_pct']}%) in {res['sec']}s", flush=True)
    return res


def extract_gsm8k_num(text: str) -> str | None:
    m = re.search(r"####\s*([-\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    m2 = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m2:
        cand = re.sub(r"[^-\d.]", "", m2[-1])
        if cand:
            return cand.rstrip(".")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def eval_gsm8k_300(url: str, gsm_rows: list[dict], tag: str, workers: int = 4) -> dict:
    t0 = time.time()
    sys_msg = "Solve the math word problem step by step. Put your final numeric answer after #### on the last line."

    def _one(i: int, r: dict):
        out = chat_generic(url, r["question"], max_tokens=1024, system=sys_msg)
        pred_n = extract_gsm8k_num(out)
        gold_n = extract_gsm8k_num(r["answer"])
        try:
            ok = (pred_n is not None and gold_n is not None and abs(float(pred_n) - float(gold_n)) < 1e-4)
        except Exception:
            ok = (pred_n == gold_n)
        return i, {"id": i, "ok": ok, "pred_n": pred_n, "gold_n": gold_n}

    preds = [None] * len(gsm_rows)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_one, i, r) for i, r in enumerate(gsm_rows)]):
            i, rec = f.result()
            preds[i] = rec
    (OUT_DIR / f"gsm8k_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")
    ok_c = sum(int(x["ok"]) for x in preds)
    res = {"n": len(preds), "correct": ok_c, "acc_pct": round(ok_c / len(preds) * 100.0, 2), "sec": round(time.time() - t0, 1)}
    print(f"  [{tag:24s}] GSM8K-300: {ok_c}/{len(preds)} ({res['acc_pct']}%) in {res['sec']}s", flush=True)
    return res


def eval_he164(url: str, ds_path: Path, tag: str, workers: int = 4) -> dict:
    rows = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
    t0 = time.time()

    def _one(i: int, r: dict):
        p_txt = "Complete the following Python function. Output ONLY the complete valid Python function inside a ```python code block.\n\n" + r["prompt"]
        comp = chat_generic(url, p_txt, max_tokens=512)
        ok = check_humaneval_pass(r["prompt"], comp, r["test"], r["entry_point"])
        return i, {"task_id": r["task_id"], "ok": ok}

    preds = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_one, i, r) for i, r in enumerate(rows)]):
            i, rec = f.result()
            preds[i] = rec
    (OUT_DIR / f"humaneval_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")
    ok_c = sum(int(x["ok"]) for x in preds)
    res = {"n": len(preds), "passed": ok_c, "pass1_pct": round(ok_c / len(preds) * 100.0, 2), "sec": round(time.time() - t0, 1)}
    print(f"  [{tag:24s}] HE-164  : {ok_c}/{len(preds)} ({res['pass1_pct']}%) in {res['sec']}s", flush=True)
    return res


def verify_q2_vp_codec(device: torch.device) -> None:
    """Verify pack_q2_0_vp_gpu matches exact ggml dequantize_row_q2_0 layout and preserves block L2 norm."""
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((16, 128)).astype(np.float32) * 0.25
    b_vp = pack_q2_0_vp_gpu(torch.from_numpy(x_np).to(device))
    # Exact ggml-quants.c dequantize_row_q2_0: byte_index = j // 4, bit_offset = (j % 4) * 2, ((int)q - 1) * d
    b2 = b_vp.reshape(-1, 18)
    d = np.frombuffer(b2[:, :2].tobytes(), dtype=np.float16).astype(np.float32).reshape(-1, 1)
    qs = b2[:, 2:]
    q = np.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], axis=-1).reshape(-1, 64)
    rec_vp = ((q.astype(np.float32) - 1.0) * d).reshape(16, 128)
    norm_orig = np.linalg.norm(x_np.reshape(-1, 64), axis=1)
    norm_vp = np.linalg.norm(rec_vp.reshape(-1, 64), axis=1)
    ratio = float(np.mean(norm_vp / norm_orig))
    cos_v = float(np.mean(np.sum(x_np * rec_vp, axis=1) / (np.linalg.norm(x_np, axis=1) * np.linalg.norm(rec_vp, axis=1))))
    assert 0.99 < ratio < 1.01, f"Q2_0-VP norm preservation failed: ratio={ratio:.4f}"
    assert cos_v > 0.92, f"Q2_0-VP cosine too low: {cos_v:.4f}"
    # Also verify Q8_0 dequant and IQ4_NL quantize paths exist in ggml_dequant
    _ = quantize_cpu_np("IQ4_NL", x_np[:2], np.ones(128, dtype=np.float32))
    print(f"[CODEC SELF-TEST OK] Q2_0-VP norm_ratio={ratio:.5f}, cos={cos_v:.5f}, IQ4_NL OK", flush=True)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    verify_q2_vp_codec(device)
    port = 8096
    report = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"b3_math500_4096": {}, "b1_gemma_dissoc": {}, "paired_stats": {}}

    # ==================== PART 1 (B3): Qwen4 UD-IQ2_XXS Full MATH-500 @ max_tokens=4096 ====================
    print("\n================ [TRACK B3] Qwen4 UD-IQ2_XXS Full MATH-500 (max_tokens=4096) ================", flush=True)
    qwen_models = [
        ("ud2_iq4nl_4k", (EXP_ROOT / "mac/unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"), True),
        ("ud2_q2opt_4k", (EXP_ROOT / "paper4/ple_models/link_iq2_ple_q2_opt/iq2_ple_q2_opt-00001-of-00002.gguf"), False),
        ("ud2_q1_4k", (EXP_ROOT / "paper4/ple_models/link_iq2_ple_q1_fromQ8/iq2_ple_q1_fromQ8-00001-of-00002.gguf"), False),
    ]
    for tag, mp, ple_cpu in qwen_models:
        if tag in report["b3_math500_4096"]:
            print(f"[SKIP DONE] {tag}", flush=True)
            continue
        ot = ["-ot", "per_layer_token_embd=CPU"] if ple_cpu else []
        proc, lf, _, _ = start_server(f"b3_{tag}", mp, ctx=32768, slots=4, extra_args=ot + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], port=port)
        try:
            url = f"http://127.0.0.1:{port}"
            m_json = OUT_DIR / f"math500_{tag}.json"
            subprocess.run([
                PY, "-u", EVAL_V2,
                "--url", url, "--tag", tag,
                "--math-n", "500", "--math-max-tokens", "4096",
                "--skip-mmlu", "--skip-niah", "--workers", "4",
                "--out-json", str(m_json),
            ], check=True)
            report["b3_math500_4096"][tag] = json.loads(m_json.read_text())["math"]
            OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
        finally:
            stop_server(proc, lf)

    # Paired McNemar on B3 MATH-500 @ 4096
    try:
        pred_root = (EXP_ROOT / "paper4/v2/results/blockC/preds_v2")
        # Check where eval_hard_bench_v2 saves preds (it writes next to out_json or cwd)
        def _find_math_pred(tag: str) -> list[bool]:
            for cand in [
                OUT_DIR / f"preds_v2/math_{tag}.jsonl",
                OUT_DIR / f"math_{tag}.jsonl",
                pred_root / f"math_{tag}.jsonl",
            ]:
                if cand.exists():
                    return [json.loads(l)["ok"] for l in cand.read_text().splitlines()]
            raise FileNotFoundError(tag)
        base_m = _find_math_pred("ud2_iq4nl_4k")
        report["paired_stats"]["b3_math500_4096"] = {
            "q2opt_vs_iq4nl": mcnemar_exact_p(base_m, _find_math_pred("ud2_q2opt_4k")),
            "q1_vs_iq4nl": mcnemar_exact_p(base_m, _find_math_pred("ud2_q1_4k")),
        }
    except Exception as e:
        report["paired_stats"]["b3_math500_4096_note"] = str(e)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    # ==================== PART 2 (B1): Gemma-4-E4B & Gemma-3n-E4B Downstream Dissociation ====================
    print("\n================ [TRACK B1] Cross-Family Downstream Dissociation (Gemma-4-E4B & Gemma-3n-E4B) ================", flush=True)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_rows = [{"question": gsm_ds[i]["question"], "answer": gsm_ds[i]["answer"]} for i in range(300)]

    gemma_specs = [
        ("gemma4", MOD_DIR / "gemma-4-E4B-it-Q8_0.gguf", ["IQ4_NL", "q2_0_opt", "q1_0"]),
        ("gemma3n", MOD_DIR / "gemma-3n-E4B-it-Q8_0.gguf", ["IQ4_NL", "q2_0_opt", "q2_0_vp"]),
    ]
    for fam, src_p, modes in gemma_specs:
        if not src_p.exists():
            print(f"[SKIP MISSING] {src_p}", flush=True)
            continue
        report["b1_gemma_dissoc"].setdefault(fam, {})
        for m in modes:
            tag = f"{fam}_{m}"
            if m in report["b1_gemma_dissoc"][fam]:
                print(f"[SKIP DONE] {tag}", flush=True)
                continue
            print(f"\n--- [B1 {tag}] Building GGUF & evaluating PopQA-600, TriviaQA-300, GSM8K-300, HE-164 ---", flush=True)
            out_gguf = TMP_DIR / f"{tag}.gguf"
            build_gemma_ple_variant_v2(src_p, out_gguf, m, device)
            try:
                proc, lf, _, _ = start_server(f"b1_{tag}", out_gguf, ctx=16384, slots=4, extra_args=[], port=port)
                try:
                    url = f"http://127.0.0.1:{port}"
                    r_pop = eval_factual(url, DATA_DIR / "popqa_600_stratified.jsonl", tag, "popqa", workers=4)
                    r_triv = eval_factual(url, DATA_DIR / "triviaqa_300.jsonl", tag, "triviaqa", workers=4)
                    r_gsm = eval_gsm8k_300(url, gsm_rows, tag, workers=4)
                    r_he = eval_he164(url, DATA_DIR / "humaneval_164.jsonl", tag, workers=4)
                    report["b1_gemma_dissoc"][fam][m] = {
                        "popqa_600": r_pop,
                        "triviaqa_300": r_triv,
                        "gsm8k_300": r_gsm,
                        "humaneval_164": r_he,
                    }
                    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
                finally:
                    stop_server(proc, lf)
            finally:
                if out_gguf.exists():
                    out_gguf.unlink()

        # Paired McNemar stats for this Gemma family vs IQ4_NL (and Q2_0-VP vs Q2_0-opt for Gemma-3n!)
        ps_fam = {}
        for kind in ("popqa", "triviaqa", "gsm8k", "humaneval"):
            base_ok = [json.loads(l)["ok"] for l in (OUT_DIR / f"{kind}_{fam}_IQ4_NL.jsonl").read_text().splitlines()]
            ps_fam[kind] = {}
            for m in modes:
                if m == "IQ4_NL":
                    continue
                cur_ok = [json.loads(l)["ok"] for l in (OUT_DIR / f"{kind}_{fam}_{m}.jsonl").read_text().splitlines()]
                ps_fam[kind][f"{m}_vs_IQ4_NL"] = mcnemar_exact_p(base_ok, cur_ok)
            if fam == "gemma3n":
                opt_ok = [json.loads(l)["ok"] for l in (OUT_DIR / f"{kind}_gemma3n_q2_0_opt.jsonl").read_text().splitlines()]
                vp_ok = [json.loads(l)["ok"] for l in (OUT_DIR / f"{kind}_gemma3n_q2_0_vp.jsonl").read_text().splitlines()]
                ps_fam[kind]["q2_0_vp_vs_q2_0_opt"] = mcnemar_exact_p(opt_ok, vp_ok)
        report["paired_stats"][fam] = ps_fam
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[B1 + B3 COMPLETE in {report['elapsed_s']}s -> {OUT_JSON}]", flush=True)


if __name__ == "__main__":
    main()
