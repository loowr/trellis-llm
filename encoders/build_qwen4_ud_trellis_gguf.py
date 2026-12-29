#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Streaming Qwen4-35B-A3B Q8_0 -> UD-TRELLIS GGUF encoder (< 1 GiB host RAM).

  - ffn_gate_exps & ffn_up_exps (K=2048, 22B params): TRELLIS25 (type 49, QK=256, 2.5625 bpw)
  - ffn_down_exps               (K=512,  11B params): TRELLIS35 (type 47, QK=128, 3.625 bpw)
  - Major 2D dense projections: TRELLIS35_256 (type 50, QK=256, 3.5625 bpw) when K>=1024 and
    K%256==0, else TRELLIS35 (type 47) when K%128==0.
  - output.weight, token_embd, routers, norms, indexers/PLE, ssm_*, conv1d kept untouched.

Uses imatrix col_w (in_sum2, per-expert for 3D experts) + 1.18x loading + analytical FP16
block scales.  Shares the existing Shard 2 via symlink.
"""

import argparse
import math
import os
import resource
import subprocess
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/home/loowr/qwen4-trellis")
from triton_viterbi_trellis256 import (
    BLOCK_PARAMS,
    GGML_TYPE_Q8_0,
    ImatrixReader,
    NUM_WARPS,
    REFINE_ALPHA_DEFAULT,
    encode_matrix,
    parse_gguf,
    prepare_ctx,
    ref_decode,
)

DEFAULT_IN = "/home/loowr/qwen4-trellis/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
DEFAULT_OUT = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-UD-TRELLIS-00001-of-00002.gguf"
DEFAULT_OUT_SHARD2 = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-UD-TRELLIS-00002-of-00002.gguf"
DEFAULT_SHARD2_TARGET = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-TRELLIS35-00002-of-00002.gguf"
DEFAULT_IMATRIX = "/home/loowr/qwen4-trellis/qwen4_imatrix.gguf"

DENSE_SUFFIXES = (
    ".attn_qkv_gate.weight",
    ".ssm_out.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_down_shexp.weight",
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".hc_attn_down_inject.weight",
    ".hc_ffn_down_inject.weight",
    ".hc_attn_up.weight",
    ".hc_ffn_up.weight",
)
MOE_SUFFIXES = (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")
GATE_UP_SUFFIXES = (".ffn_gate_exps.weight", ".ffn_up_exps.weight")


def align_up(n, a):
    return ((n + a - 1) // a) * a


def classify_tensor(t) -> str:
    """Returns kind ('t25', 't35_128', 't35_256') or 'keep'."""
    name = t["name"]
    dims = t["dims"]
    if t["type"] != GGML_TYPE_Q8_0:
        return "keep"
    K = dims[0]
    if K % 128 != 0:
        return "keep"
    if len(dims) == 3 and name.endswith(MOE_SUFFIXES):
        if name.endswith(GATE_UP_SUFFIXES):
            if K % 256 == 0:
                return "t25"
            return "t35_128"
        return "t35_128"
    if len(dims) == 2 and name.endswith(DENSE_SUFFIXES):
        if K >= 1024 and K % 256 == 0:
            return "t35_256"
        if K % 128 == 0:
            return "t35_128"
    return "keep"


@torch.no_grad()
def dequant_q8_0_gpu(raw_u8: np.ndarray, R: int, K: int, device: torch.device) -> torch.Tensor:
    nb32 = K // 32
    raw = torch.from_numpy(raw_u8.reshape(R, nb32, 34).copy()).to(device, non_blocking=True)
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = raw[:, :, 2:34].view(torch.int8).float()
    return (qs * d).reshape(R, K)


class NullSink:
    def __init__(self):
        self.n = 0

    def write(self, b):
        self.n += len(b)
        return len(b)


@torch.no_grad()
def encode_q8_tensor(fin, fout, src_off, dims, kind, ctx, imat, name,
                     refine_alpha=0.0, verify=False, device=None):
    """Streams rows of a Q8_0 tensor -> encoded trellis bytes. Returns (rmse, elapsed, params, max_diff)."""
    device = device or ctx["device"]
    p = BLOCK_PARAMS[kind]
    qk, nbytes = p["qk"], p["nbytes"]
    K = dims[0]
    nb = K // qk
    q8_row_bytes = (K // 32) * 34
    if len(dims) == 3:
        rows_per_expert = dims[1]
        E = dims[2]
    else:
        rows_per_expert = dims[1]
        E = 1
    total_rows = rows_per_expert * E
    assert total_rows * nb * nbytes > 0

    cw_arr = imat.get_colw(name)
    if E == 1 and cw_arr is not None and len(cw_arr.shape) == 2:
        # imatrix might have per-expert rows only for 3D; for 2D take mean if shaped (E,K)
        cw_arr = cw_arr.mean(axis=0)

    # 2M weights per GPU chunk (~8 MB fp32; keeps total host RSS < 1 GiB incl. CUDA runtime)
    max_rows = max(1, (2 * 1024 * 1024) // K)
    if E > 1:
        experts_per_chunk = max(1, min(E, max_rows // rows_per_expert))
    else:
        experts_per_chunk = 1

    fin.seek(src_off)
    sse = 0.0
    snorm = 0.0
    params = 0
    max_diff = 0.0
    verified = False
    t0 = time.time()

    if E == 1:
        rows_per_chunk = min(rows_per_expert, max_rows)
        if cw_arr is None or float(cw_arr.mean()) <= 0:
            cw_t = torch.ones(K, device=device, dtype=torch.float32)
        else:
            cw_t = torch.from_numpy(np.ascontiguousarray(cw_arr, dtype=np.float32)).to(device)
        for r0 in range(0, rows_per_expert, rows_per_chunk):
            R = min(rows_per_chunk, rows_per_expert - r0)
            raw = np.frombuffer(fin.read(R * q8_row_bytes), dtype=np.uint8)
            W = dequant_q8_0_gpu(raw, R, K, device)
            if verify and not verified:
                out_u8, rmse, cap = encode_matrix(W, cw_t, kind, ctx, refine_alpha=refine_alpha, capture=True)
                q_ref, _, _ = ref_decode(out_u8, kind)
                max_diff = float(np.max(np.abs(cap["q"].cpu().numpy() - q_ref.astype(np.float32))))
                verified = True
            else:
                out_u8, rmse = encode_matrix(W, cw_t, kind, ctx, refine_alpha=refine_alpha)
            fout.write(out_u8.tobytes())
            norm = (W * W).sum().item()
            sse += ((rmse / 100.0) ** 2) * norm
            snorm += norm
            params += R * K
            del W
    else:
        for e0 in range(0, E, experts_per_chunk):
            e1 = min(E, e0 + experts_per_chunk)
            Ec = e1 - e0
            R = Ec * rows_per_expert
            raw = np.frombuffer(fin.read(R * q8_row_bytes), dtype=np.uint8)
            W = dequant_q8_0_gpu(raw, R, K, device)
            if cw_arr is not None and cw_arr.ndim == 2:
                cw_exp = torch.from_numpy(np.ascontiguousarray(cw_arr[e0:e1], dtype=np.float32)).to(device)
                zero_exp = cw_exp.mean(dim=1) <= 0
                if zero_exp.any():
                    cw_exp[zero_exp] = 1.0
                cw_t = cw_exp.repeat_interleave(rows_per_expert, dim=0)
                del cw_exp
            else:
                cw_t = torch.ones(K, device=device, dtype=torch.float32)
            if verify and not verified:
                out_u8, rmse, cap = encode_matrix(W, cw_t, kind, ctx, refine_alpha=refine_alpha, capture=True)
                q_ref, _, _ = ref_decode(out_u8, kind)
                max_diff = float(np.max(np.abs(cap["q"].cpu().numpy() - q_ref.astype(np.float32))))
                verified = True
            else:
                out_u8, rmse = encode_matrix(W, cw_t, kind, ctx, refine_alpha=refine_alpha)
            fout.write(out_u8.tobytes())
            norm = (W * W).sum().item()
            sse += ((rmse / 100.0) ** 2) * norm
            snorm += norm
            params += R * K
            del W

    dt = time.time() - t0
    rmse = 100.0 * math.sqrt(sse / max(1e-12, snorm))
    return rmse, dt, params, max_diff


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_gguf", default=DEFAULT_IN)
    ap.add_argument("--out_gguf", default=DEFAULT_OUT)
    ap.add_argument("--out_shard2", default=DEFAULT_OUT_SHARD2)
    ap.add_argument("--shard2_target", default=DEFAULT_SHARD2_TARGET)
    ap.add_argument("--imatrix", default=DEFAULT_IMATRIX)
    ap.add_argument("--refine_alpha", type=float, default=REFINE_ALPHA_DEFAULT)
    ap.add_argument("--dry_run_layer", type=int, default=None,
                    help="Encode only blk.<N>.* tensors, report speed/RMSE/bit-exactness, write nothing")
    args = ap.parse_args()

    device = torch.device("cuda")
    ctx = prepare_ctx(device)
    print(f"Device: {torch.cuda.get_device_name(0)} | NUM_WARPS={NUM_WARPS} | "
          f"std_cb={ctx['std_cb']:.6f} | loading=1.18 | refine_alpha={args.refine_alpha}", flush=True)
    # Run the bit-exact self-test in a child process so its Triton/cuBLAS JIT memory
    # does not count against the < 1 GiB host-RAM streaming encoder process.
    subprocess.run([
        sys.executable, "-c",
        "import sys, torch; sys.path.insert(0, '/home/loowr/qwen4-trellis'); "
        "import triton_viterbi_trellis256 as m; m.self_test(torch.device('cuda'), full=False)",
    ], check=True)

    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)
    imat = ImatrixReader(args.imatrix)

    plan = []
    cur_off = 0
    counts = {}
    params_by_kind = {}
    bytes_by_kind = {}
    for t in tensors:
        kind = classify_tensor(t)
        if kind != "keep":
            K = t["dims"][0]
            rows = 1
            for d in t["dims"][1:]:
                rows *= d
            qk = BLOCK_PARAMS[kind]["qk"]
            nbytes = BLOCK_PARAMS[kind]["nbytes"]
            out_bytes = rows * (K // qk) * nbytes
            new_type = BLOCK_PARAMS[kind]["type"]
            counts[kind] = counts.get(kind, 0) + 1
            params_by_kind[kind] = params_by_kind.get(kind, 0) + rows * K
            bytes_by_kind[kind] = bytes_by_kind.get(kind, 0) + out_bytes
        else:
            out_bytes = t["exact_bytes"]
            new_type = t["type"]
            counts["keep"] = counts.get("keep", 0) + 1
        plan.append((t, kind, new_type, cur_off, out_bytes))
        cur_off += align_up(out_bytes, alignment)

    enc_params = sum(params_by_kind.values())
    print("Plan:", flush=True)
    for k in ("t25", "t35_256", "t35_128"):
        if k in counts:
            print(f"  {k:8s}: {counts[k]:4d} tensors | {params_by_kind[k]/1e9:7.3f}B params | "
                  f"{bytes_by_kind[k]/1024**3:6.2f} GiB", flush=True)
    print(f"  keep    : {counts.get('keep', 0):4d} tensors | total projected = {cur_off/1024**3:.2f} GiB", flush=True)

    if args.dry_run_layer is not None:
        prefix = f"blk.{args.dry_run_layer}."
        print(f"=== DRY RUN blk.{args.dry_run_layer} only (no output file) ===", flush=True)
        with open(args.in_gguf, "rb") as fin:
            sink = NullSink()
            tot_params = 0
            tot_time = 0.0
            for t, kind, new_type, off, out_bytes in plan:
                if not t["name"].startswith(prefix) or kind == "keep":
                    continue
                sink.n = 0
                rmse, dt, params, max_diff = encode_q8_tensor(
                    fin, sink, data_start + t["offset"], t["dims"], kind, ctx, imat,
                    t["name"], refine_alpha=args.refine_alpha, verify=True, device=device,
                )
                tot_params += params
                tot_time += dt
                assert sink.n == out_bytes, f"{t['name']}: wrote {sink.n} != {out_bytes}"
                print(f"  {t['name']:34s} {str(t['dims']):18s} {kind:8s} | {params/1e6:7.1f}M params | "
                      f"{dt:6.2f}s | {params/1e6/max(dt,1e-9):6.1f} M/s | RMSE={rmse:5.2f}% | "
                      f"bytes={sink.n:,} OK | bit-exact max_diff={max_diff}", flush=True)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(f"DRY RUN TOTAL: {tot_params/1e6:.1f}M params in {tot_time:.2f}s "
              f"({tot_params/1e6/max(tot_time,1e-9):.1f} M params/s) | peak host RSS={rss_mb:.1f} MiB", flush=True)
        return

    tmp_out = args.out_gguf + ".tmp"
    t0 = time.time()
    n_enc = sum(counts.get(k, 0) for k in ("t25", "t35_256", "t35_128"))
    done_enc = 0
    done_params = 0
    stats = {k: {"n": 0, "params": 0, "sse": 0.0, "snorm": 0.0, "time": 0.0, "rmse_sum": 0.0}
             for k in ("t25", "t35_256", "t35_128")}
    COPY_CHUNK = 32 * 1024 * 1024

    with open(args.in_gguf, "rb") as fin, open(tmp_out, "wb", buffering=16 * 1024 * 1024) as fout:
        fout.write(header_kv)
        for t, kind, new_type, off, out_bytes in plan:
            nb = t["name"].encode("utf-8")
            dims = t["dims"]
            fout.write(len(nb).to_bytes(8, "little") + nb)
            fout.write(len(dims).to_bytes(4, "little") + b"".join(d.to_bytes(8, "little") for d in dims))
            fout.write(new_type.to_bytes(4, "little") + off.to_bytes(8, "little"))
        pos = fout.tell()
        pad = align_up(pos, alignment) - pos
        if pad:
            fout.write(b"\x00" * pad)
        out_ds = fout.tell()

        for t, kind, new_type, off, out_bytes in plan:
            assert fout.tell() == out_ds + off, f"Offset drift at {t['name']}"
            src_off = data_start + t["offset"]
            if kind != "keep":
                rmse, dt, params, max_diff = encode_q8_tensor(
                    fin, fout, src_off, t["dims"], kind, ctx, imat, t["name"],
                    refine_alpha=args.refine_alpha, verify=(done_enc == 0), device=device,
                )
                st = stats[kind]
                st["n"] += 1
                st["params"] += params
                st["rmse_sum"] += rmse
                st["time"] += dt
                done_enc += 1
                done_params += params
                if done_enc <= 3 or done_enc % 5 == 0 or done_enc == n_enc:
                    el = time.time() - t0
                    mps = done_params / 1e6 / max(el, 1e-9)
                    eta = (enc_params - done_params) / 1e6 / max(mps, 1e-9) / 60.0
                    print(f"  [{done_enc:3d}/{n_enc}] {t['name']:32s} {str(t['dims']):16s} {kind:8s} | "
                          f"RMSE={rmse:5.2f}% | {params/1e6/max(dt,1e-9):6.1f} M/s | "
                          f"elapsed={el/60:4.1f}m | ETA={eta:4.1f}m", flush=True)
            else:
                fin.seek(src_off)
                rem = out_bytes
                while rem > 0:
                    buf = fin.read(min(COPY_CHUNK, rem))
                    assert buf, f"Unexpected EOF reading {t['name']}"
                    fout.write(buf)
                    rem -= len(buf)
            pad = align_up(out_bytes, alignment) - out_bytes
            if pad:
                fout.write(b"\x00" * pad)

    os.replace(tmp_out, args.out_gguf)
    if os.path.islink(args.out_shard2) or os.path.exists(args.out_shard2):
        os.remove(args.out_shard2)
    os.symlink(args.shard2_target, args.out_shard2)

    dt_tot = time.time() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    sz = os.path.getsize(args.out_gguf)
    print(f"SUCCESS! {args.out_gguf} ({sz/1024**3:.2f} GiB) in {dt_tot/60:.1f} min | "
          f"peak host RSS={rss_mb:.1f} MiB | shard2 -> {args.shard2_target}", flush=True)
    for k in ("t25", "t35_256", "t35_128"):
        st = stats[k]
        if st["n"]:
            print(f"  {k:8s}: {st['n']:3d} tensors | {st['params']/1e9:.3f}B params | "
                  f"{st['params']/1e6/max(st['time'],1e-9):.1f} M/s | "
                  f"mean RMSE={st['rmse_sum']/st['n']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
