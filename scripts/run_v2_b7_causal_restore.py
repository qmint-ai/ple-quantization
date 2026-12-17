#!/usr/bin/env python3
"""Paper 4 v2 — Track B7:
Selective Row Restoration on PopQA-600 (Stratified Design-100 / Test-500 + Full-600).

Starting from a BIT-EXACT 1-bit `Q1_0` PLE table stored inside a `Q8_0` container
(qs = +/-127, d_blk = fp16(d_row / 127), 0 runtime patches):
  Arm 0: `all_q1_0`                  — 0 rows restored (baseline 1-bit)
  Arm 1: `entity_restored`           — Restore to exact Q8_0 ONLY N-gram rows overlapping each question's ground-truth entity `subj` (<0.04% of 160M table!)
  Arm 2: `non_entity_restored`       — Control 1: Restore ONLY non-entity prompt/template N-gram rows (outside `subj` span)
  Arm 3a/b/c: `rand_matched_s{0,1,2}`— Control 2 (3 seeds): Restore EXACT SAME count |S_ent| of Zipf-frequency-matched random rows disjoint from prompt rows
  Arm 4: `all_q8_0`                  — Upper bound (100% exact Q8_0 PLE)

Reports Test-500 & Full-600 accuracy, Head/Mid/Tail breakdown, exact wrong->right / right->wrong flips,
two-sided McNemar p-values, and paired 95% bootstrap CIs!
"""
from __future__ import annotations

import json
import math
import os
import re
import string
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
EXP_ROOT = Path(os.environ.get("QUANT_EXP_DIR", "."))

import numpy as np
import torch
from datasets import load_dataset

sys.path.insert(0, str(EXP_ROOT / "src/llama.cpp-p3/gguf-py"))
sys.path.insert(0, str(EXP_ROOT / "paper4"))
sys.path.insert(0, str(EXP_ROOT / "paper4/v2"))

import gguf
from eval_p4_phase3_all import start_server, stop_server
from run_v2_b8_q8_pq_hotcold import dequant_q8_0_gpu, pack_q1_0_as_q8_0_gpu, stream_write_ple_shard2

V2_DIR = (EXP_ROOT / "paper4/v2")
DATA_DIR = V2_DIR / "data"
TMP_DIR = V2_DIR / "tmp_b7_causal"
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = V2_DIR / "results/b7_causal"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = V2_DIR / "results/p4v2_b7_causal_restore.json"

UD2_S1 = (EXP_ROOT / "mac/unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
QWEN4_Q8 = (EXP_ROOT / "mac/q8own/Qwen4-35B-A3B-Q8_0.gguf")
SYS_MSG = "Answer the factual question concisely with only the entity name or short answer. Do not explain."


def post_json(url: str, path: str, payload: dict, timeout: int = 120) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{url}{path}", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_call(url: str, question: str) -> str:
    data = post_json(url, "/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": SYS_MSG},
            {"role": "user", "content": question},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=240)
    msg = data["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning_content") or "").strip()


def _norm_ans(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()


def match_any_answer(pred: str, golds: list[str]) -> bool:
    np_ = _norm_ans(pred)
    if not np_:
        return False
    for g in golds:
        ng = _norm_ans(g)
        if ng and (ng == np_ or f" {ng} " in f" {np_} "):
            return True
    return False


def get_hash_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r1 = gguf.GGUFReader(str(UD2_S1), "r")
    mults = np.array(r1.fields["qwen4exp.ple.layer_multipliers"].contents(), dtype=np.uint64)
    vsizes = np.array(r1.fields["qwen4exp.ple.head_vocab_sizes"].contents(), dtype=np.uint64)
    offsets = np.array(r1.fields["qwen4exp.ple.head_offsets"].contents(), dtype=np.uint64)
    return mults, vsizes, offsets


def hash_tokens_by_position(
    toks: list[int],
    ent_positions: set[int],
    mults: np.ndarray,
    vsizes: np.ndarray,
    offsets: np.ndarray,
) -> tuple[set[int], set[int]]:
    """Exact `qwen4exp.cpp:1368-1376` 64-bit XOR rolling hash split into entity-overlapping vs non-entity rows."""
    t_arr = np.array(toks, dtype=np.uint64)
    n_gram, n_heads = len(mults), len(vsizes)
    per_gram = n_heads // (n_gram - 1)
    ent_rows: set[int] = set()
    non_ent_rows: set[int] = set()
    L = len(t_arr)
    for pos in range(1, L):
        for n in range(2, n_gram + 1):
            if pos < n - 1:
                continue
            window_positions = range(pos - n + 1, pos + 1)
            is_ent = any(p in ent_positions for p in window_positions)
            mixed = np.uint64(t_arr[pos]) * mults[0]
            for j in range(1, n):
                mixed ^= np.uint64(t_arr[pos - j]) * mults[j]
            base_h = (n - 2) * per_gram
            target = ent_rows if is_ent else non_ent_rows
            for g in range(per_gram):
                h_i = base_h + g
                row_idx = int((mixed % vsizes[h_i]) + offsets[h_i])
                target.add(row_idx)
    return ent_rows, non_ent_rows


def locate_entity_token_positions(url: str, question: str, subj: str) -> tuple[list[int], set[int], bool]:
    """Tokenize full chat-formatted prompt via llama-server and locate exact token indices overlapping `subj`."""
    # Use /apply-template so special tokens match live serving bit-exactly
    try:
        tpl = post_json(url, "/apply-template", {
            "messages": [
                {"role": "system", "content": SYS_MSG},
                {"role": "user", "content": question},
            ],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        prompt_str = tpl["prompt"]
    except Exception:
        prompt_str = (
            f"<|im_start|>system\n{SYS_MSG}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    tok_full = post_json(url, "/tokenize", {"content": prompt_str, "add_special": False, "parse_special": True})["tokens"]

    # Locate exact character span of `subj` inside `prompt_str` (last occurrence = inside user question)
    c_start = prompt_str.rfind(subj)
    if c_start == -1:
        c_start = prompt_str.lower().rfind(subj.lower())
    if c_start != -1:
        c_end = c_start + len(subj)
        prefix_toks = post_json(url, "/tokenize", {"content": prompt_str[:c_start], "add_special": False, "parse_special": True})["tokens"]
        upto_end_toks = post_json(url, "/tokenize", {"content": prompt_str[:c_end], "add_special": False, "parse_special": True})["tokens"]
        # Find common prefix divergence
        t0 = 0
        while t0 < len(prefix_toks) and t0 < len(tok_full) and prefix_toks[t0] == tok_full[t0]:
            t0 += 1
        t1 = min(len(tok_full), len(upto_end_toks))
        # Expand by 1 token if boundary merged BPE token at t0-1
        if t0 > 0 and t0 == len(prefix_toks) and t0 < t1:
            pass
        elif t0 > 0 and t0 < len(prefix_toks):
            t0 = max(0, t0 - 1)
        ent_pos = set(range(max(0, t0), max(t0 + 1, t1)))
        return tok_full, ent_pos, True

    # Fallback: direct subsequence match on tokenized subj
    for variant in (f" {subj}", subj):
        sub_toks = post_json(url, "/tokenize", {"content": variant, "add_special": False, "parse_special": False})["tokens"]
        if not sub_toks:
            continue
        for i in range(len(tok_full) - len(sub_toks), -1, -1):
            if tok_full[i : i + len(sub_toks)] == sub_toks:
                return tok_full, set(range(i, i + len(sub_toks))), True
    return tok_full, set(), False


def compute_calib_row_freq(mults: np.ndarray, vsizes: np.ndarray, offsets: np.ndarray) -> dict[int, int]:
    """Empirical Zipf counts on disjoint 800K calibration token stream for frequency-matched random controls."""
    toks_mm = np.memmap(str(EXP_ROOT / "recovery/cache/teacher_top128_1m.toks.i32"), dtype=np.int32, mode="r")
    toks = np.array(toks_mm[:800_000], dtype=np.uint64)
    n_gram, n_heads = len(mults), len(vsizes)
    per_gram = n_heads // (n_gram - 1)
    base_pos = n_gram - 1
    parts = []
    for n in range(2, n_gram + 1):
        mixed = toks[base_pos:] * mults[0]
        for j in range(1, n):
            mixed ^= toks[base_pos - j : len(toks) - j] * mults[j]
        base_h = (n - 2) * per_gram
        for g in range(per_gram):
            h_i = base_h + g
            parts.append((mixed % vsizes[h_i] + offsets[h_i]).astype(np.int64))
    u, c = np.unique(np.concatenate(parts), return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def sample_freq_matched_random(
    ent_rows: np.ndarray,
    exclude: set[int],
    calib_freq: dict[int, int],
    n_rows: int,
    seed: int,
) -> np.ndarray:
    """Sample |ent_rows| disjoint rows matched to ent_rows' empirical frequency bins (0, 1-2, 3-10, 11+)."""
    rng = np.random.default_rng(seed)

    def _bin(cnt: int) -> int:
        if cnt == 0:
            return 0
        if cnt <= 2:
            return 1
        if cnt <= 10:
            return 2
        return 3

    target_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for r in ent_rows.tolist():
        target_counts[_bin(calib_freq.get(r, 0))] += 1

    pools = {1: [], 2: [], 3: []}
    for r, c in calib_freq.items():
        if r not in exclude:
            pools[_bin(c)].append(r)

    chosen: list[int] = []
    used = set(exclude)
    for b in (1, 2, 3):
        need = target_counts[b]
        if need == 0:
            continue
        arr = np.array(pools[b], dtype=np.int64)
        pick = rng.choice(arr, size=min(need, len(arr)), replace=False)
        chosen.extend(pick.tolist())
        used.update(pick.tolist())

    # Remaining (bin 0 = unseen in 800K calib)
    need0 = len(ent_rows) - len(chosen)
    while need0 > 0:
        cand = rng.integers(0, n_rows, size=need0 * 2 + 1024, dtype=np.int64)
        for r in cand.tolist():
            if r not in used and r not in calib_freq:
                used.add(r)
                chosen.append(r)
                need0 -= 1
                if need0 == 0:
                    break
    return np.sort(np.array(chosen, dtype=np.int64))


def eval_popqa_arm(url: str, rows: list[dict], tag: str, test_mask: np.ndarray, workers: int = 4) -> dict:
    t0 = time.time()

    def _one(i: int, r: dict):
        pred = chat_call(url, r["question"])
        ok = match_any_answer(pred, r["answers"])
        return i, {
            "id": r["id"],
            "tier": r["tier"],
            "is_test": bool(test_mask[i]),
            "subj": r["subj"],
            "ok": ok,
            "pred": pred[:120],
            "gold0": r["answers"][0] if r["answers"] else "",
        }

    preds = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i, r) for i, r in enumerate(rows)]
        for f in as_completed(futs):
            i, rec = f.result()
            preds[i] = rec

    (OUT_DIR / f"popqa_{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n")

    def _summ(sub: list[dict]) -> dict:
        c = sum(int(x["ok"]) for x in sub)
        by_t = {}
        for tier in ("head", "mid", "tail"):
            ts = [x for x in sub if x["tier"] == tier]
            tc = sum(int(x["ok"]) for x in ts)
            by_t[tier] = {"correct": tc, "n": len(ts), "acc_pct": round(tc / max(1, len(ts)) * 100.0, 2)}
        return {"correct": c, "n": len(sub), "acc_pct": round(c / max(1, len(sub)) * 100.0, 2), "by_tier": by_t}

    res = {
        "full_600": _summ(preds),
        "test_500": _summ([p for p in preds if p["is_test"]]),
        "design_100": _summ([p for p in preds if not p["is_test"]]),
        "sec": round(time.time() - t0, 1),
    }
    print(
        f"  [B7 {tag:22s}] Test-500: {res['test_500']['correct']}/500 ({res['test_500']['acc_pct']}%) | "
        f"Full-600: {res['full_600']['correct']}/600 ({res['full_600']['acc_pct']}%) in {res['sec']}s",
        flush=True,
    )
    return res


def paired_flip_stats(base_ok: list[bool], arm_ok: list[bool]) -> dict:
    w2r = sum(1 for a, b in zip(base_ok, arm_ok) if (not a) and b)
    r2w = sum(1 for a, b in zip(base_ok, arm_ok) if a and (not b))
    n = w2r + r2w
    if n == 0:
        p = 1.0
    else:
        k = min(w2r, r2w)
        p = min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    rng = np.random.default_rng(42)
    diff = np.array([int(b) - int(a) for a, b in zip(base_ok, arm_ok)], dtype=np.float64)
    boots = rng.choice(diff, size=(5000, len(diff)), replace=True).mean(axis=1) * 100.0
    lo, hi = [round(float(v), 2) for v in np.percentile(boots, [2.5, 97.5])]
    return {
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "net_gain": w2r - r2w,
        "delta_pct": round(float(diff.mean() * 100.0), 2),
        "ci95_pct": [lo, hi],
        "mcnemar_p": round(p, 6),
    }


def patch_rows_inplace_save(shard_path: Path, data_offset: int, row_indices: np.ndarray, src_bytes_u8: np.ndarray) -> np.ndarray:
    """Save original 136B rows (tiny <7 MB) and patch specific Q8_0 PLE rows in-place in <0.5s!"""
    saved = np.empty((len(row_indices), 136), dtype=np.uint8)
    with open(shard_path, "r+b") as f:
        for k, r in enumerate(row_indices.tolist()):
            pos = data_offset + r * 136
            f.seek(pos)
            saved[k] = np.frombuffer(f.read(136), dtype=np.uint8)
            f.seek(pos)
            f.write(src_bytes_u8[r].tobytes())
    return saved


def restore_rows_inplace(shard_path: Path, data_offset: int, row_indices: np.ndarray, saved_u8: np.ndarray) -> None:
    """Restore saved 136B Q1_0 rows back into shard_path in-place."""
    with open(shard_path, "r+b") as f:
        for k, r in enumerate(row_indices.tolist()):
            f.seek(data_offset + r * 136)
            f.write(saved_u8[k].tobytes())


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")

    # 1. Load PopQA-600 + attach exact ground-truth HF subject `subj` + Design-100/Test-500 split
    ds = load_dataset("akariasai/PopQA", split="test")
    by_id = {int(r["id"]): r for r in ds}
    rows = [json.loads(l) for l in (DATA_DIR / "popqa_600_stratified.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        hf = by_id[int(r["id"])]
        r["subj"] = hf["subj"]
        r["prop"] = hf["prop"]

    # Deterministic stratified split: 33/33/34 design (100) vs 167/167/166 test (500)
    rng = np.random.default_rng(42)
    test_mask = np.ones(len(rows), dtype=bool)
    for tier, n_des in [("head", 33), ("mid", 33), ("tail", 34)]:
        idxs = [i for i, r in enumerate(rows) if r["tier"] == tier]
        des = rng.choice(idxs, size=n_des, replace=False)
        test_mask[des] = False
    assert int(test_mask.sum()) == 500

    # 2. Load Q8_0 PLE source + build base BIT-EXACT All-Q1_0 shard in Q8_0 container
    r_q8 = gguf.GGUFReader(str(QWEN4_Q8), "r")
    t_ple = [t for t in r_q8.tensors if t.name == "per_layer_token_embd.weight"][0]
    dim, n_rows = int(t_ple.shape[0]), int(t_ple.shape[1])
    src_q8_u8 = t_ple.data.view(np.uint8).reshape(n_rows, 136)

    print("=== [B7] Stream-building base bit-exact Q1_0-in-Q8_0 shard (21.76 GB, <100 MB RAM) ===", flush=True)
    chunk = 262_144
    shard2_path = TMP_DIR / "b7_active-00002-of-00002.gguf"
    link_dir = TMP_DIR / "link_b7"
    link_dir.mkdir(parents=True, exist_ok=True)
    p1 = link_dir / "b7_active-00001-of-00002.gguf"
    p2 = link_dir / "b7_active-00002-of-00002.gguf"
    for p in (p1, p2):
        if p.exists() or p.is_symlink():
            p.unlink()
    os.symlink(UD2_S1, p1)
    os.symlink(shard2_path, p2)

    def _gen_base_q1():
        for s in range(0, n_rows, chunk):
            e = min(s + chunk, n_rows)
            x = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[s:e])).to(device))
            yield pack_q1_0_as_q8_0_gpu(x)

    stream_write_ple_shard2(shard2_path, n_rows, 136, gguf.GGMLQuantizationType.Q8_0, _gen_base_q1())
    # Find exact byte offset of tensor data in shard2_path
    r_tmp = gguf.GGUFReader(str(shard2_path), "r")
    data_offset = int(r_tmp.tensors[0].data_offset)
    del r_tmp
    print(f"  Base shard written -> data_offset={data_offset}", flush=True)

    mults, vsizes, offsets = get_hash_params()
    port = 8095
    report: dict = {"n_rows_total": n_rows, "arms": {}, "row_counts": {}, "paired_stats": {}}

    try:
        # ARM 0: All-Q1_0 baseline + exact tokenization & entity N-gram row extraction
        proc, lf, _, _ = start_server("b7_all_q1", p1, ctx=8192, slots=4, extra_args=["-ot", "per_layer_token_embd=CPU"], port=port)
        try:
            url = f"http://127.0.0.1:{port}"
            print("\n=== [B7] Extracting exact GGUF token IDs & entity N-gram rows for all 600 PopQA items ===", flush=True)
            ent_rows_all: set[int] = set()
            non_ent_rows_all: set[int] = set()
            ent_rows_test: set[int] = set()
            matched_cnt = 0
            for i, r in enumerate(rows):
                toks, epos, ok_m = locate_entity_token_positions(url, r["question"], r["subj"])
                matched_cnt += int(ok_m)
                er, ner = hash_tokens_by_position(toks, epos, mults, vsizes, offsets)
                ent_rows_all.update(er)
                non_ent_rows_all.update(ner)
                if test_mask[i]:
                    ent_rows_test.update(er)
            # Ensure strict disjointness: non_ent = non_ent \ ent
            non_ent_rows_strict = non_ent_rows_all - ent_rows_all
            ent_arr = np.sort(np.array(list(ent_rows_all), dtype=np.int64))
            non_ent_arr = np.sort(np.array(list(non_ent_rows_strict), dtype=np.int64))
            print(
                f"  Entity match={matched_cnt}/600 | |S_ent|={len(ent_arr):,} ({len(ent_arr)/n_rows*100:.4f}% of 160M, "
                f"test500={len(ent_rows_test):,}) | |S_non_ent|={len(non_ent_arr):,} ({len(non_ent_arr)/n_rows*100:.4f}%)",
                flush=True,
            )
            report["row_counts"] = {
                "entity_matched_questions": matched_cnt,
                "n_ent_rows_full600": int(len(ent_arr)),
                "n_ent_rows_test500": int(len(ent_rows_test)),
                "ent_pct_of_160m": round(len(ent_arr) / n_rows * 100.0, 5),
                "n_non_ent_rows_strict": int(len(non_ent_arr)),
                "non_ent_pct_of_160m": round(len(non_ent_arr) / n_rows * 100.0, 5),
            }
            report["arms"]["all_q1_0"] = eval_popqa_arm(url, rows, "all_q1_0", test_mask, workers=4)
        finally:
            stop_server(proc, lf)

        # Compute empirical Zipf frequencies on 800K calibration cache for frequency-matched random controls
        print("\n=== [B7] Computing frequency-matched random controls (3 seeds) ===", flush=True)
        calib_freq = compute_calib_row_freq(mults, vsizes, offsets)
        exclude_all = ent_rows_all | non_ent_rows_all
        rand_arrays = [sample_freq_matched_random(ent_arr, exclude_all, calib_freq, n_rows, seed=100 + s) for s in range(3)]
        del calib_freq

        # Evaluate Arms 1, 2, 3a, 3b, 3c via instant in-place row patching (<0.5s per arm!)
        arm_specs = [
            ("entity_restored", ent_arr),
            ("non_entity_restored", non_ent_arr),
            ("rand_matched_s0", rand_arrays[0]),
            ("rand_matched_s1", rand_arrays[1]),
            ("rand_matched_s2", rand_arrays[2]),
        ]
        for arm_name, idx_arr in arm_specs:
            print(f"\n=== [B7 ARM: {arm_name}] Patching {len(idx_arr):,} rows -> exact Q8_0 ===", flush=True)
            saved_q1 = patch_rows_inplace_save(shard2_path, data_offset, idx_arr, src_q8_u8)
            proc, lf, _, _ = start_server(f"b7_{arm_name}", p1, ctx=8192, slots=4, extra_args=["-ot", "per_layer_token_embd=CPU"], port=port)
            try:
                report["arms"][arm_name] = eval_popqa_arm(f"http://127.0.0.1:{port}", rows, arm_name, test_mask, workers=4)
            finally:
                stop_server(proc, lf)
                # Restore base Q1_0 bytes on patched rows immediately!
                restore_rows_inplace(shard2_path, data_offset, idx_arr, saved_q1)
            OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

        # ARM 4: All-Q8_0 upper bound (stream-write full exact Q8_0 shard)
        print("\n=== [B7 ARM: all_q8_0] Stream-writing full exact Q8_0 upper-bound shard ===", flush=True)
        def _gen_all_q8():
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                yield src_q8_u8[s:e]
        stream_write_ple_shard2(shard2_path, n_rows, 136, gguf.GGMLQuantizationType.Q8_0, _gen_all_q8())
        proc, lf, _, _ = start_server("b7_all_q8", p1, ctx=8192, slots=4, extra_args=["-ot", "per_layer_token_embd=CPU"], port=port)
        try:
            report["arms"]["all_q8_0"] = eval_popqa_arm(f"http://127.0.0.1:{port}", rows, "all_q8_0", test_mask, workers=4)
        finally:
            stop_server(proc, lf)

        # Compute exact paired statistics (Test-500 & Full-600) vs all_q1_0 AND entity_restored vs controls!
        def _load_ok(tag: str, test_only: bool) -> list[bool]:
            recs = [json.loads(l) for l in (OUT_DIR / f"popqa_{tag}.jsonl").read_text().splitlines()]
            return [r["ok"] for r in recs if (not test_only or r["is_test"])]

        for split_name, test_only in [("test_500", True), ("full_600", False)]:
            base_ok = _load_ok("all_q1_0", test_only)
            ent_ok = _load_ok("entity_restored", test_only)
            ps = {}
            for arm in ("entity_restored", "non_entity_restored", "rand_matched_s0", "rand_matched_s1", "rand_matched_s2", "all_q8_0"):
                ps[f"{arm}_vs_all_q1_0"] = paired_flip_stats(base_ok, _load_ok(arm, test_only))
            for ctrl in ("non_entity_restored", "rand_matched_s0", "rand_matched_s1", "rand_matched_s2"):
                ps[f"entity_restored_vs_{ctrl}"] = paired_flip_stats(_load_ok(ctrl, test_only), ent_ok)
            report["paired_stats"][split_name] = ps

        report["elapsed_s"] = round(time.time() - t0, 1)
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n[B7 CAUSAL SELECTIVE RESTORATION COMPLETE in {report['elapsed_s']}s -> {OUT_JSON}]", flush=True)
    finally:
        if shard2_path.exists():
            shard2_path.unlink()


if __name__ == "__main__":
    main()
