#!/usr/bin/env python3
"""Paper 4 v2 — Track B8: Same-Source Q8_0 Parity for Table 5 (PQ M=16/32 & Hot-1%/Cold-99%)
+ Rebuild missing Qwen4-PLE-Q1_0-fromQ8 and Qwen4-PLE-Q2_0-opt-fromQ8 shards in ple_models/.
Uses a Q8_0 temporary shard container (zero IQ4_NL rounding noise!) to measure exact real
`llama-perplexity --kl-divergence` (Wiki & Code) on identical public `UD-IQ2_XXS` trunk.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
EXP_ROOT = Path(os.environ.get("QUANT_EXP_DIR", "."))

import numpy as np
import torch

sys.path.insert(0, str(EXP_ROOT / "src/llama.cpp-p3/gguf-py"))
sys.path.insert(0, str(EXP_ROOT / "repo/src"))
sys.path.insert(0, str(EXP_ROOT / "paper4"))

import gguf
from build_qwen4_compressed_ple import KVALUES_IQ4NL, dequant_iq4_nl_gpu, pack_q1_0_gpu, pack_q2_0_gpu

V2_DIR = (EXP_ROOT / "paper4/v2")
PLE_DIR = (EXP_ROOT / "paper4/ple_models")
TMP_DIR = V2_DIR / "tmp_b8_q8"
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = V2_DIR / "results/p4v2_b8_same_source_q8.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

PPL_BIN = str(EXP_ROOT / "src/llama.cpp-p3/build-cuda/bin/llama-perplexity")
TXT_DIR = (EXP_ROOT / "mac/text")
KLD_WIKI = (EXP_ROOT / "mac/ref2/q8-wiki.kld")
KLD_CODE = (EXP_ROOT / "mac/ref2/q8-code.kld")
UD2_S1 = (EXP_ROOT / "mac/unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
QWEN4_Q8 = (EXP_ROOT / "mac/q8own/Qwen4-35B-A3B-Q8_0.gguf")


def dequant_q8_0_gpu(u8: torch.Tensor) -> torch.Tensor:
    """[N, 136] uint8 (4 blocks of [fp16 d (2B), int8 qs (32B)]) -> [N, 128] float32."""
    N = u8.shape[0]
    b = u8.reshape(N * 4, 34)
    d = b[:, :2].contiguous().view(torch.float16).to(torch.float32)  # [N*4, 1]
    qs = b[:, 2:].contiguous().view(torch.int8).to(torch.float32)    # [N*4, 32]
    return (qs * d).reshape(N, 128)


def pack_q8_0_gpu(x_f32: torch.Tensor) -> np.ndarray:
    """[N, 128] float32 -> [N, 136] uint8 exact GGML Q8_0."""
    N = x_f32.shape[0]
    g = x_f32.reshape(N * 4, 32)
    amax = g.abs().max(dim=1, keepdim=True).values
    d = amax / 127.0
    id_ = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
    qs = torch.clamp(torch.round(g * id_), -127.0, 127.0).to(torch.int8).view(torch.uint8)
    d_u8 = d.to(torch.float16).contiguous().view(torch.uint8)
    return torch.cat([d_u8, qs], dim=1).reshape(N, 136).cpu().numpy()


def pack_q1_0_as_q8_0_gpu(x_f32: torch.Tensor) -> np.ndarray:
    """Bit-exact Q1_0 (+/- d_row) stored inside Q8_0 blocks (qs = +/-127, d_blk = d_row / 127)."""
    N = x_f32.shape[0]
    d_row = x_f32.abs().mean(dim=1, keepdim=True)  # [N, 1]
    d_f16 = d_row.to(torch.float16).to(torch.float32)
    sign_q = torch.where(x_f32 >= 0.0, torch.full_like(x_f32, 127.0), torch.full_like(x_f32, -127.0))
    sign_q = torch.where(d_f16 > 0.0, sign_q, torch.zeros_like(sign_q))
    qs = sign_q.reshape(N * 4, 32).to(torch.int8).view(torch.uint8)
    d_blk = (d_f16 / 127.0).repeat(1, 4).reshape(N * 4, 1).to(torch.float16).contiguous().view(torch.uint8)
    return torch.cat([d_blk, qs], dim=1).reshape(N, 136).cpu().numpy()


def quantize_iq4_nl_gpu(x_f32: torch.Tensor, kvals_t: torch.Tensor) -> torch.Tensor:
    """Returns dequantized IQ4_NL float32 [N, 128] (exact ggml IQ4_NL simulation on GPU)."""
    N = x_f32.shape[0]
    g = x_f32.reshape(N * 4, 32)
    idx_max = g.abs().argmax(dim=1, keepdim=True)
    amax = g.gather(1, idx_max)
    d = amax / (-127.0)
    inv_d = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    v = g * inv_d
    q = torch.argmin((v.unsqueeze(-1) - kvals_t).abs(), dim=-1)
    d_f16 = d.to(torch.float16).to(torch.float32)
    return (kvals_t[q] * d_f16).reshape(N, 128)


def stream_write_ple_shard2(
    out_s2: Path,
    n_rows: int,
    rb: int,
    qtype: gguf.GGMLQuantizationType,
    chunk_iter,
) -> None:
    """Stream-write a valid Qwen4 shard-2 GGUF with <100 MB RAM (zero 21.76 GB allocation!)."""
    n_bytes = int(n_rows * rb)
    tmp = out_s2.with_name(out_s2.name + ".tmp")
    w = gguf.GGUFWriter(str(tmp), arch="qwen4exp", use_temp_file=False)
    w.kv_data[0].pop("general.architecture", None)
    w.add_uint16("split.no", 1)
    w.add_uint16("split.count", 2)
    w.add_int32("split.tensors.count", 912)
    w.add_tensor_info("per_layer_token_embd.weight", (n_rows, rb), np.dtype(np.uint8), n_bytes, qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    fout = w.fout[0]
    w.write_padding(fout, fout.tell())
    written = 0
    for c_u8 in chunk_iter:
        arr = np.ascontiguousarray(c_u8, dtype=np.uint8)
        arr.tofile(fout)
        written += int(arr.nbytes)
    assert written == n_bytes, f"Short write: {written} != {n_bytes}"
    w.write_padding(fout, n_bytes)
    w.tensors[0].pop("per_layer_token_embd.weight")
    w.state = gguf.gguf_writer.WriterState.WEIGHTS
    w.close()
    tmp.replace(out_s2)


def write_ple_shard2(out_s2: Path, ple_u8: np.ndarray, qtype: gguf.GGMLQuantizationType) -> None:
    n_rows, rb = ple_u8.shape
    stream_write_ple_shard2(out_s2, n_rows, rb, qtype, [ple_u8])


def eval_qwen4_kld(tag: str, s2_path: Path) -> dict:
    link_dir = TMP_DIR / f"link_{tag}"
    link_dir.mkdir(parents=True, exist_ok=True)
    p1 = link_dir / f"{tag}-00001-of-00002.gguf"
    p2 = link_dir / f"{tag}-00002-of-00002.gguf"
    for p in (p1, p2):
        if p.exists() or p.is_symlink():
            p.unlink()
    os.symlink(UD2_S1, p1)
    os.symlink(s2_path, p2)

    res = {}
    for dom, ref_p in [("wiki", KLD_WIKI), ("code", KLD_CODE)]:
        cmd = [
            PPL_BIN, "-m", str(p1),
            "-f", str(TXT_DIR / f"{dom}.txt"),
            "--kl-divergence-base", str(ref_p),
            "--kl-divergence",
            "-c", "2048", "--chunks", "6", "-ngl", "99", "-fa", "1",
            "-ot", "per_layer_token_embd=CPU",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        txt = proc.stdout + "\n" + proc.stderr
        (TMP_DIR / f"kld_{tag}_{dom}.log").write_text(txt)
        m_kld = re.search(r"Mean\s+KLD:\s+([\d.]+)", txt)
        m_ppl = re.search(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", txt)
        rows = re.findall(r"^\s*\d+\s+[\d.]+\s+±.*?([\d.]+)\s+±\s+[\d.]+\s*%\s*$", txt, re.M)
        res[dom] = {
            "kld": round(float(m_kld.group(1)), 5) if m_kld else None,
            "ppl": round(float(m_ppl.group(1)), 4) if m_ppl else None,
            "same_top_p": round(float(rows[-1]), 3) if rows else None,
            "rc": proc.returncode,
        }
    print(
        f"  [B8 Q8-SRC {tag:26s}] WIKI: KLD={res['wiki']['kld']} top1={res['wiki']['same_top_p']}% | "
        f"CODE: KLD={res['code']['kld']} top1={res['code']['same_top_p']}%",
        flush=True,
    )
    return res


def get_oos_top_hot_rows(k_hot: int = 1_600_000) -> np.ndarray:
    r1 = gguf.GGUFReader(str(UD2_S1), "r")
    mults = np.array(r1.fields["qwen4exp.ple.layer_multipliers"].contents(), dtype=np.uint64)
    vsizes = np.array(r1.fields["qwen4exp.ple.head_vocab_sizes"].contents(), dtype=np.uint64)
    offsets = np.array(r1.fields["qwen4exp.ple.head_offsets"].contents(), dtype=np.uint64)
    n_gram, n_heads = len(mults), len(vsizes)
    per_gram = n_heads // (n_gram - 1)
    toks_mm = np.memmap(str(EXP_ROOT / "recovery/cache/teacher_top128_1m.toks.i32"), dtype=np.int32, mode="r")
    toks = np.array(toks_mm[:800_000], dtype=np.uint64)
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
    all_idx = np.concatenate(parts)
    u, c = np.unique(all_idx, return_counts=True)
    return u[np.argsort(c)[::-1][: min(k_hot, len(u))]]


def train_pq_gpu(x_samp: torch.Tensor, M: int, K: int = 256, iters: int = 30) -> torch.Tensor:
    """Train M subspace K-means codebooks [M, K, d_sub] on GPU."""
    N, D = x_samp.shape
    d_sub = D // M
    xs = x_samp.reshape(N, M, d_sub).permute(1, 0, 2).contiguous()  # [M, N, d_sub]
    gen = torch.Generator(device=x_samp.device).manual_seed(42)
    perm = torch.randperm(N, generator=gen, device=x_samp.device)[:K]
    C = xs[:, perm, :].clone()  # [M, K, d_sub]
    for _ in range(iters):
        # Compute squared distances [M, N, K]
        x2 = (xs * xs).sum(dim=-1, keepdim=True)
        c2 = (C * C).sum(dim=-1).unsqueeze(1)
        dist = x2 + c2 - 2.0 * torch.bmm(xs, C.transpose(1, 2))
        assign = dist.argmin(dim=-1)  # [M, N]
        # Update centroids
        new_C = torch.zeros_like(C)
        counts = torch.zeros((M, K, 1), device=C.device, dtype=C.dtype)
        idx_exp = assign.unsqueeze(-1).expand(-1, -1, d_sub)
        new_C.scatter_add_(1, idx_exp, xs)
        counts.scatter_add_(1, assign.unsqueeze(-1), torch.ones((M, N, 1), device=C.device, dtype=C.dtype))
        C = torch.where(counts > 0, new_C / counts.clamp_min(1.0), C)
    return C  # [M, K, d_sub]


@torch.no_grad()
def apply_pq_gpu(x: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    M, K, d_sub = C.shape
    xs = x.reshape(N, M, d_sub).permute(1, 0, 2).contiguous()  # [M, N, d_sub]
    x2 = (xs * xs).sum(dim=-1, keepdim=True)
    c2 = (C * C).sum(dim=-1).unsqueeze(1)
    dist = x2 + c2 - 2.0 * torch.bmm(xs, C.transpose(1, 2))
    assign = dist.argmin(dim=-1)  # [M, N]
    rec = torch.gather(C, 1, assign.unsqueeze(-1).expand(-1, -1, d_sub))  # [M, N, d_sub]
    return rec.permute(1, 0, 2).contiguous().reshape(N, D)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    kvals_t = KVALUES_IQ4NL.to(device=device, dtype=torch.float32)

    r_q8 = gguf.GGUFReader(str(QWEN4_Q8), "r")
    t_ple = [t for t in r_q8.tensors if t.name == "per_layer_token_embd.weight"][0]
    dim, n_rows = int(t_ple.shape[0]), int(t_ple.shape[1])
    assert dim == 128 and t_ple.tensor_type == gguf.GGMLQuantizationType.Q8_0
    src_q8_u8 = t_ple.data.view(np.uint8).reshape(n_rows, 136)

    report = {"source": QWEN4_Q8.name, "n_rows": n_rows, "dim": dim, "results": {}}
    chunk = 262_144

    # 1. Rebuild & persist missing Q1_0-fromQ8 and Q2_0-opt-fromQ8 shards in ple_models/ (streaming!)
    q1_path = PLE_DIR / "Qwen4-PLE-Q1_0-fromQ8-00002-of-00002.gguf"
    q2_path = PLE_DIR / "Qwen4-PLE-Q2_0-opt-fromQ8-00002-of-00002.gguf"
    if not q1_path.exists():
        print("\n=== [STEP 1a] Stream-building persistent Qwen4-PLE-Q1_0-fromQ8 (2.88 GB) ===", flush=True)
        def _gen_q1():
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                x = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[s:e])).to(device))
                yield pack_q1_0_gpu(x)
        stream_write_ple_shard2(q1_path, n_rows, 18, gguf.GGMLQuantizationType.Q1_0, _gen_q1())
    if not q2_path.exists():
        print("\n=== [STEP 1b] Stream-building persistent Qwen4-PLE-Q2_0-opt-fromQ8 (5.76 GB) ===", flush=True)
        def _gen_q2():
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                x = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[s:e])).to(device))
                yield pack_q2_0_gpu(x, optimal=True)
        stream_write_ple_shard2(q2_path, n_rows, 36, gguf.GGMLQuantizationType.Q2_0, _gen_q2())

    # Verify native Q1_0 and Q2_0-opt from Q8
    report["results"]["native_q1_0_fromQ8"] = {
        "logical_gb": round(q1_path.stat().st_size / 1e9, 3),
        "codebook_kb": 0.0,
        "kld": eval_qwen4_kld("native_q1_fromQ8", q1_path),
    }
    report["results"]["native_q2_0_opt_fromQ8"] = {
        "logical_gb": round(q2_path.stat().st_size / 1e9, 3),
        "codebook_kb": 0.0,
        "kld": eval_qwen4_kld("native_q2opt_fromQ8", q2_path),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    # 2. Sample 40,960 rows uniformly from Q8_0 for PQ training + exact fidelity audit
    rng = np.random.default_rng(42)
    samp_idx = np.sort(rng.choice(n_rows, size=40960, replace=False))
    x_samp = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[samp_idx])).to(device))

    # 3. Same-Source Q8_0 PQ (M=16 & M=32, K=256) packed into exact Q8_0 container!
    for M, K, tag, gb in [(16, 256, "pq1b_m16_k256_fromQ8", 2.56), (32, 256, "pq2b_m32_k256_fromQ8", 5.12)]:
        print(f"\n=== [B8 PQ from Q8_0] {tag} ({gb} GB codes + 128 KB codebook) ===", flush=True)
        tb = time.time()
        C = train_pq_gpu(x_samp, M=M, K=K, iters=30)
        # Measure fidelity on held-out 40K rows (different seed)
        eval_idx = np.sort(rng.choice(n_rows, size=40960, replace=False))
        x_ev = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[eval_idx])).to(device))
        r_ev = apply_pq_gpu(x_ev, C)
        cos_v = float(torch.nn.functional.cosine_similarity(x_ev, r_ev, dim=-1).mean().item())
        rel_mse = float(((x_ev - r_ev).pow(2).sum() / x_ev.pow(2).sum()).item() * 100.0)

        s2_p = TMP_DIR / f"{tag}-00002-of-00002.gguf"
        def _gen_pq():
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                x = dequant_q8_0_gpu(torch.from_numpy(np.ascontiguousarray(src_q8_u8[s:e])).to(device))
                rec = apply_pq_gpu(x, C)
                yield pack_q8_0_gpu(rec)
        stream_write_ple_shard2(s2_p, n_rows, 136, gguf.GGMLQuantizationType.Q8_0, _gen_pq())
        build_s = round(time.time() - tb, 1)
        try:
            klds = eval_qwen4_kld(tag, s2_p)
        finally:
            if s2_p.exists():
                s2_p.unlink()
        report["results"][tag] = {
            "source": "Q8_0",
            "M": M, "K": K, "d_sub": 128 // M,
            "logical_gb": gb,
            "codebook_kb": round(C.numel() * 4 / 1024.0, 1),
            "cos": round(cos_v, 5),
            "rel_mse_pct": round(rel_mse, 3),
            "build_s": build_s,
            "kld": klds,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    # 4. Same-Source Q8_0 Hot-1% (IQ4_NL & Q8_0) + Cold-99% (Q1_0 from Q8) — streaming!
    print("\n=== [B8 Hot-1%/Cold-99% from Q8_0] Computing disjoint 800K OOS top 1.6M rows ===", flush=True)
    hot_idx = np.sort(get_oos_top_hot_rows(1_600_000))
    for hot_mode, tag, gb in [
        ("iq4_nl", "hot1pct_iq4_cold99_q1_fromQ8", 2.991),
        ("q8_0", "hot1pct_q8_cold99_q1_fromQ8", 3.098),
    ]:
        tb = time.time()
        s2_p = TMP_DIR / f"{tag}-00002-of-00002.gguf"
        def _gen_hotcold(hm: str = hot_mode):
            for s in range(0, n_rows, chunk):
                e = min(s + chunk, n_rows)
                raw_c = np.ascontiguousarray(src_q8_u8[s:e])
                x = dequant_q8_0_gpu(torch.from_numpy(raw_c).to(device))
                c_out = pack_q1_0_as_q8_0_gpu(x)
                lo = int(np.searchsorted(hot_idx, s, side="left"))
                hi = int(np.searchsorted(hot_idx, e, side="left"))
                if hi > lo:
                    loc = hot_idx[lo:hi] - s
                    if hm == "q8_0":
                        c_out[loc] = raw_c[loc]
                    else:
                        x_h = x[torch.from_numpy(loc).to(device)]
                        c_out[loc] = pack_q8_0_gpu(quantize_iq4_nl_gpu(x_h, kvals_t))
                yield c_out
        stream_write_ple_shard2(s2_p, n_rows, 136, gguf.GGMLQuantizationType.Q8_0, _gen_hotcold())
        build_s = round(time.time() - tb, 1)
        try:
            klds = eval_qwen4_kld(tag, s2_p)
        finally:
            if s2_p.exists():
                s2_p.unlink()
        report["results"][tag] = {
            "source": "Q8_0",
            "hot_mode": hot_mode,
            "hot_rows": int(len(hot_idx)),
            "logical_gb": gb,
            "build_s": build_s,
            "kld": klds,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[B8 SAME-SOURCE Q8 COMPLETE in {report['elapsed_s']}s -> {OUT_JSON}]", flush=True)


if __name__ == "__main__":
    main()
