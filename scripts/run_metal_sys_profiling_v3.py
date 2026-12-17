#!/usr/bin/env python3
"""Paper 4 v2 — Track B2: Apple M5 Pro (24 GB Unified Memory) Multi-Prompt 16K Systems Suite (N=10 warm prompts).
Fixes the N=1 single-prompt limitation of v2, adds the missing `Q1_0 (CPU mmap)` 16K control row,
and records `-fit off` buffer allocation to explain `-fit on` vs `-fit off` throughput differences.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.request
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PLE_REPO_ROOT", Path(__file__).resolve().parent.parent))
SERVER_BIN = ROOT / "third_party/llama.cpp-mtp/build/bin/llama-server"
if not SERVER_BIN.exists():
    SERVER_BIN = Path(os.environ.get("LLAMA_SERVER_BIN", "llama-server"))
PAIR_DIR = Path(os.environ.get("PLE_MODEL_DIR", "./models/qwen4-ple-p4"))
OUT_JSON = ROOT / "results/p4v2_metal_sys_profiling_v3.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def get_proc_mem_mac(pid: int) -> dict:
    try:
        out = subprocess.check_output(
            ["top", "-l", "1", "-pid", str(pid), "-stats", "pid,mem,purg,cmprs,faults,pageins"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for ln in out.splitlines():
            parts = ln.strip().split()
            if parts and parts[0] == str(pid):
                return {
                    "mem": parts[1] if len(parts) > 1 else "",
                    "purg": parts[2] if len(parts) > 2 else "",
                    "cmprs": parts[3] if len(parts) > 3 else "",
                    "faults": parts[4] if len(parts) > 4 else "",
                    "pageins": parts[5] if len(parts) > 5 else "",
                }
    except Exception as e:
        return {"err": str(e)}
    return {}


def get_mac_vm() -> dict:
    txt = subprocess.check_output(["vm_stat"], text=True)
    m_pg = re.search(r"page size of (\d+) bytes", txt)
    pg = int(m_pg.group(1)) if m_pg else 16384

    def _raw(key: str) -> int:
        m = re.search(rf"{re.escape(key)}:\s+(\d+)\.", txt)
        return int(m.group(1)) if m else 0

    sw = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m_sw = re.search(r"used = ([\d.]+)M", sw)
    return {
        "pageins": _raw("Pageins"),
        "pageouts": _raw("Pageouts"),
        "wired_gb": round(_raw("Pages wired down") * pg / (1024 ** 3), 3),
        "compressed_gb": round(_raw("Pages occupied by compressor") * pg / (1024 ** 3), 3),
        "swap_mb": float(m_sw.group(1)) if m_sw else 0.0,
    }


def parse_buffers_from_log(log_path: Path) -> dict:
    txt = log_path.read_text(errors="ignore")
    bufs = {}
    for m in re.finditer(r"(\S+)\s+model buffer size\s*=\s*([\d.]+)\s+MiB", txt):
        bufs[m.group(1)] = round(float(m.group(2)), 1)
    kv = {}
    for m in re.finditer(r"(\S+)\s+KV buffer size\s*=\s*([\d.]+)\s+MiB", txt):
        kv[m.group(1)] = round(float(m.group(2)), 1)
    compute = {}
    for m in re.finditer(r"(\S+)\s+compute buffer size\s*=\s*([\d.]+)\s+MiB", txt):
        compute[m.group(1)] = round(float(m.group(2)), 1)
    fit_lines = [ln.strip() for ln in txt.splitlines() if "fit_params" in ln or "offload" in ln.lower() or "target_free" in ln][:12]
    return {"model_mib": bufs, "kv_mib": kv, "compute_mib": compute, "fit_notes": fit_lines}


def streaming_req(url: str, prompt: str, max_tokens: int = 96) -> dict:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    times = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                ev = json.loads(line[6:])
                d = ev["choices"][0].get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    times.append(time.perf_counter())
            except Exception:
                pass
    if not times:
        return {"ttft_ms": -1.0, "itls": [], "toks": 0, "tok_s": 0.0}
    ttft_ms = (times[0] - t0) * 1000.0
    itls = [(times[i] - times[i - 1]) * 1000.0 for i in range(1, len(times))]
    gen_s = max(times[-1] - times[0], 1e-6)
    tok_s = (len(times) - 1) / gen_s if len(times) > 1 else 0.0
    return {"ttft_ms": round(ttft_ms, 2), "itls": itls, "toks": len(times), "tok_s": round(tok_s, 2)}


def make_long_prompts(n_total: int = 11) -> list[str]:
    topics = [
        ("memory bandwidth", "cache-line contention", "TLB reach"),
        ("sparse MoE routing", "expert load imbalance", "all-to-all dispatch"),
        ("quantization noise", "Lloyd-Max centroids", "fp16 block scaling"),
        ("paged KV cache", "flash-attention tiling", "grouped-query reuse"),
        ("unified memory wiring", "macOS compressor pressure", "page-fault bursts"),
        ("N-gram XOR hashing", "Zipf long-tail misses", "working-set inflation"),
        ("speculative decoding", "MTP draft acceptance", "verification latency"),
        ("per-layer embeddings", "isotropic spherical shells", "effective rank"),
        ("CUDA warp occupancy", "coalesced global loads", "L2 cache thrashing"),
        ("variance preservation", "multiplicative gating", "Pythagorean shrinkage"),
        ("edge deployment", "thermal throttling", "sustained decode jitter"),
    ]
    prompts = []
    for idx in range(n_total):
        a, b, c = topics[idx % len(topics)]
        lines = []
        for k in range(88):
            seed = idx * 1000 + k
            lines.append(
                f"Document {idx}.{k}: Empirical analysis of {a}, {b}, and {c} in 35B sparse MoE inference "
                f"under sub-2.5-bit quantization. Telemetry sample alpha_{seed}={(seed * 37 + 11) % 997}, "
                f"stride beta_{seed}={(seed * 53 + 7) % 4096}, residual gamma_{seed}={round(((seed * 19) % 89) * 0.011, 3)}, "
                f"and lookup bucket delta_{seed}={(seed * 101 + 29) % 160003}. Comparing IQ4_NL mmap against "
                f"Signed Q2_0-opt and 1-bit Q1_0 reveals distinct virtual-memory footprints."
            )
        lines.append(f"\nSummarize the key systems trade-off between {a}, {b}, and {c} in 4 concise bullet points.")
        prompts.append("\n".join(lines))
    return prompts


def run_profile(
    tag: str,
    model_p1: Path,
    extra_args: list[str],
    ctx: int,
    prompts: list[str],
    max_tokens: int,
    port: int = 8099,
) -> dict:
    cmd = [
        str(SERVER_BIN), "-m", str(model_p1),
        "--port", str(port), "-ngl", "99", "-c", str(ctx), "-np", "1", "-fa", "on",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--no-warmup", "-lv", "4",
        *extra_args,
    ]
    log_p = PAIR_DIR / f"profv3_{tag}.log"
    lf = open(log_p, "w")
    vm0 = get_mac_vm()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(360):
            if proc.poll() is not None:
                raise RuntimeError(f"Server {tag} died rc={proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.25)
        assert ready, f"Timeout {tag}"
        load_s = round(time.perf_counter() - t0, 2)
        vm_load = get_mac_vm()
        mem_load = get_proc_mem_mac(proc.pid)

        url = f"http://127.0.0.1:{port}"
        cold = streaming_req(url, prompts[0], max_tokens=max_tokens)
        warm_ttfts, warm_itls, warm_tps = [], [], []
        for p in prompts[1:]:
            m = streaming_req(url, p, max_tokens=max_tokens)
            warm_ttfts.append(m["ttft_ms"])
            warm_itls.extend(m["itls"])
            warm_tps.append(m["tok_s"])

        mem_after = get_proc_mem_mac(proc.pid)
        vm1 = get_mac_vm()
        lf.flush()
        bufs = parse_buffers_from_log(log_p)
        itls_arr = np.array(warm_itls if warm_itls else cold["itls"], dtype=np.float64)
        tps_arr = np.array(warm_tps, dtype=np.float64)
        res = {
            "tag": tag,
            "ctx": ctx,
            "n_warm_prompts": len(warm_tps),
            "load_s": load_s,
            "buffers": bufs,
            "proc_mem_loaded": mem_load,
            "proc_mem_after": mem_after,
            "cold_ttft_ms": cold["ttft_ms"],
            "cold_tok_s": cold["tok_s"],
            "warm_ttft_p50_ms": round(float(np.percentile(warm_ttfts, 50)), 2),
            "warm_ttft_p95_ms": round(float(np.percentile(warm_ttfts, 95)), 2),
            "warm_tok_s_mean": round(float(np.mean(tps_arr)), 2),
            "warm_tok_s_std": round(float(np.std(tps_arr, ddof=1)), 2),
            "warm_tok_s_median": round(float(np.median(tps_arr)), 2),
            "warm_tok_s_per_prompt": [round(float(x), 2) for x in warm_tps],
            "itl_p50_ms": round(float(np.percentile(itls_arr, 50)), 2),
            "itl_p95_ms": round(float(np.percentile(itls_arr, 95)), 2),
            "itl_p99_ms": round(float(np.percentile(itls_arr, 99)), 2),
            "sys_pageins_run": vm1["pageins"] - vm_load["pageins"],
            "sys_pageouts_total": vm1["pageouts"] - vm0["pageouts"],
            "wired_after_gb": vm1["wired_gb"],
            "compressed_after_gb": vm1["compressed_gb"],
            "swap_after_mb": vm1["swap_mb"],
            "swap_delta_mb": round(vm1["swap_mb"] - vm0["swap_mb"], 1),
        }
        print(
            f"[M5v3 {tag:24s}] N={res['n_warm_prompts']} load={load_s:4.2f}s "
            f"tok/s={res['warm_tok_s_mean']:5.2f}±{res['warm_tok_s_std']:.2f} "
            f"ITL p50/p95/p99={res['itl_p50_ms']:.2f}/{res['itl_p95_ms']:.2f}/{res['itl_p99_ms']:.2f}ms "
            f"wired={res['wired_after_gb']:.2f}GiB comp={res['compressed_after_gb']:.2f}GiB "
            f"buf={bufs['model_mib']}",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        lf.close()
        time.sleep(3)


def main() -> None:
    p_iq4 = PAIR_DIR / "pair_g060_iq4/g060_iq4-00001-of-00002.gguf"
    p_q2 = PAIR_DIR / "pair_g060_q2opt/g060_q2opt-00001-of-00002.gguf"
    p_q1 = PAIR_DIR / "pair_g060_q1/g060_q1-00001-of-00002.gguf"
    prompts = make_long_prompts(11)  # 1 cold + 10 warm diverse ~6.5K-token prompts

    report = {
        "hardware": "Apple M5 Pro (24 GB Unified Memory)",
        "server_bin": str(SERVER_BIN),
        "longctx_16k_n2_multi": {},
    }
    configs = [
        ("iq4nl_cpu_mmap_16k", p_iq4, ["-ot", "per_layer_token_embd=CPU", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ("q2opt_fiton_16k", p_q2, ["-ot", "per_layer_token_embd=MTL0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ("q1_mtl0_fiton_16k", p_q1, ["-ot", "per_layer_token_embd=MTL0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ("q1_cpu_mmap_16k", p_q1, ["-ot", "per_layer_token_embd=CPU", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ("q1_mtl0_fitoff_16k", p_q1, ["-fit", "off", "-ot", "per_layer_token_embd=MTL0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
    ]
    for tag, mp, extra in configs:
        report["longctx_16k_n2_multi"][tag] = run_profile(tag, mp, extra, ctx=16384, prompts=prompts, max_tokens=96)
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n[M5 PRO v3 MULTI-PROMPT 16K COMPLETE -> {OUT_JSON}]", flush=True)


if __name__ == "__main__":
    main()
