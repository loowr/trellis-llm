#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Builds LFM3-1.7B TRELLIS35_256 (GGML type 50, 3.5625 bpw) and TRELLIS25 (GGML type 49,
2.5625 bpw) GGUFs from LFM3-1.7B-F16.gguf using Triton CUDA Viterbi + imatrix col_w
weights + 1.18x loading + analytical FP16 block scales.

Kept tensors are byte-identical to LFM3-1.7B-TRELLIS35.gguf (token_embd.weight Q6_K
copied from it; norms/conv/attn_gate copied raw from the F16 source), so sizes and
quality are apples-to-apples with the existing type-47 build.
"""

import argparse
import hashlib
import math
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/home/loowr/qwen4-trellis")
from triton_viterbi_trellis256 import (
    BLOCK_PARAMS,
    ImatrixReader,
    NUM_WARPS,
    REFINE_ALPHA_DEFAULT,
    encode_matrix,
    parse_gguf,
    prepare_ctx,
    self_test,
)

BASE = "/home/loowr/lfm3-loop-exp"
DEFAULT_IN_F16 = f"{BASE}/gguf/LFM3-1.7B-F16.gguf"
DEFAULT_REF_T35 = f"{BASE}/gguf/LFM3-1.7B-TRELLIS35.gguf"
DEFAULT_IMATRIX = f"{BASE}/lfm3_imatrix.gguf"
DEFAULT_OUT_T35_256 = f"{BASE}/gguf/LFM3-1.7B-TRELLIS35-256.gguf"
DEFAULT_OUT_T25 = f"{BASE}/gguf/LFM3-1.7B-TRELLIS25.gguf"


def align_up(n, a):
    return ((n + a - 1) // a) * a


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_f16", default=DEFAULT_IN_F16)
    ap.add_argument("--ref_t35", default=DEFAULT_REF_T35)
    ap.add_argument("--imatrix", default=DEFAULT_IMATRIX)
    ap.add_argument("--out_t35_256", default=DEFAULT_OUT_T35_256)
    ap.add_argument("--out_t25", default=DEFAULT_OUT_T25)
    ap.add_argument("--refine_alpha", type=float, default=REFINE_ALPHA_DEFAULT)
    args = ap.parse_args()

    device = torch.device("cuda")
    ctx = prepare_ctx(device)
    print(f"Device: {torch.cuda.get_device_name(0)} | NUM_WARPS={NUM_WARPS} | "
          f"std_cb={ctx['std_cb']:.6f} | loading=1.18 | refine_alpha={args.refine_alpha}", flush=True)
    self_test(device, ctx, full=False)

    header_kv, alignment, f16_tensors, f16_ds = parse_gguf(args.in_f16)
    _, _, ref_tensors, ref_ds = parse_gguf(args.ref_t35)
    ref_map = {t["name"]: t for t in ref_tensors}
    ref_quant_names = [t["name"] for t in ref_tensors if t["type"] == 47]
    quant_set = set(ref_quant_names)
    print(f"F16 tensors={len(f16_tensors)} | reference TRELLIS35 quantized={len(ref_quant_names)}", flush=True)

    imat = ImatrixReader(args.imatrix)
    missing_im = [n for n in ref_quant_names if not imat.has(n)]
    if missing_im:
        print(f"WARNING: {len(missing_im)} quantized tensors lack imatrix (using ones): {missing_im[:5]}", flush=True)

    # Build plans for both outputs
    out_kinds = [("t35_256", args.out_t35_256), ("t25", args.out_t25)]
    plans = {k: [] for k, _ in out_kinds}
    for kind, _ in out_kinds:
        cur = 0
        for t in f16_tensors:
            name = t["name"]
            if name == "token_embd.weight":
                rt = ref_map[name]
                new_type = rt["type"]
                out_bytes = rt["exact_bytes"]
            elif name in quant_set:
                K = t["dims"][0]
                assert K % 256 == 0, f"{name}: K={K} not divisible by 256"
                rows = 1
                for d in t["dims"][1:]:
                    rows *= d
                out_bytes = rows * (K // 256) * BLOCK_PARAMS[kind]["nbytes"]
                new_type = BLOCK_PARAMS[kind]["type"]
            else:
                out_bytes = t["exact_bytes"]
                new_type = t["type"]
            plans[kind].append((t, new_type, cur, out_bytes))
            cur += align_up(out_bytes, alignment)

    for kind, path in out_kinds:
        print(f"Plan {kind:8s}: {path} -> {plans[kind][-1][2] + plans[kind][-1][3]:,} bytes "
              f"({(plans[kind][-1][2] + plans[kind][-1][3]) / 1024**3:.3f} GiB)", flush=True)

    tmp_paths = {kind: path + ".tmp" for kind, path in out_kinds}
    files = {}
    try:
        for kind, _ in out_kinds:
            f = open(tmp_paths[kind], "wb", buffering=16 * 1024 * 1024)
            files[kind] = f
            f.write(header_kv)
            for t, new_type, off, out_bytes in plans[kind]:
                nb = t["name"].encode("utf-8")
                dims = t["dims"]
                f.write(len(nb).to_bytes(8, "little") + nb)
                f.write(len(dims).to_bytes(4, "little") + b"".join(d.to_bytes(8, "little") for d in dims))
                f.write(new_type.to_bytes(4, "little") + off.to_bytes(8, "little"))
            pos = f.tell()
            pad = align_up(pos, alignment) - pos
            if pad:
                f.write(b"\x00" * pad)
            files[kind + "_ds"] = f.tell()

        stats = {k: {"n": 0, "params": 0, "rmse_sum": 0.0, "sse": 0.0, "snorm": 0.0, "time": 0.0} for k, _ in out_kinds}
        t_start = time.time()
        n_done = 0
        n_quant = len(ref_quant_names)

        with open(args.in_f16, "rb") as fin, open(args.ref_t35, "rb") as fref:
            for idx, t in enumerate(f16_tensors):
                name = t["name"]
                # position check for both outputs
                for kind, _ in out_kinds:
                    _, _, off, _ = plans[kind][idx]
                    assert files[kind].tell() == files[kind + "_ds"] + off, f"Offset drift {kind} {name}"

                if name == "token_embd.weight":
                    rt = ref_map[name]
                    fref.seek(ref_ds + rt["offset"])
                    rem = rt["exact_bytes"]
                    while rem > 0:
                        buf = fref.read(min(32 * 1024 * 1024, rem))
                        assert buf
                        for kind, _ in out_kinds:
                            files[kind].write(buf)
                        rem -= len(buf)
                elif name in quant_set:
                    K = t["dims"][0]
                    rows = 1
                    for d in t["dims"][1:]:
                        rows *= d
                    fin.seek(f16_ds + t["offset"])
                    W_np = np.frombuffer(fin.read(rows * K * 2), dtype=np.float16).reshape(rows, K).astype(np.float32)
                    W = torch.from_numpy(W_np).to(device)
                    cw_np = imat.get_colw(name)
                    if cw_np is None or float(cw_np.mean()) <= 0:
                        cw_np = np.ones(K, dtype=np.float32)
                    cw = torch.from_numpy(cw_np.astype(np.float32)).to(device)
                    del W_np
                    for kind, _ in out_kinds:
                        t0 = time.time()
                        out_u8, rmse = encode_matrix(W, cw, kind, ctx, refine_alpha=args.refine_alpha)
                        dt = time.time() - t0
                        assert out_u8.nbytes == plans[kind][idx][3], f"{name} {kind}: {out_u8.nbytes} != {plans[kind][idx][3]}"
                        files[kind].write(out_u8.tobytes())
                        st = stats[kind]
                        st["n"] += 1
                        st["params"] += rows * K
                        st["rmse_sum"] += rmse
                        st["sse"] += ((rmse / 100.0) ** 2) * (W * W).sum().item()
                        st["snorm"] += (W * W).sum().item()
                        st["time"] += dt
                    del W
                    n_done += 1
                    if n_done % 20 == 0 or n_done == 1 or n_done == n_quant:
                        parts = []
                        for kind, _ in out_kinds:
                            st = stats[kind]
                            parts.append(f"{kind}: {st['params']/1e6/max(st['time'],1e-9):.1f} M/s rmse={st['rmse_sum']/st['n']:.2f}%")
                        print(f"  [{n_done:3d}/{n_quant}] {name:32s} {rows}x{K} | " + " | ".join(parts) +
                              f" | elapsed={time.time()-t_start:.1f}s", flush=True)
                else:
                    fin.seek(f16_ds + t["offset"])
                    rem = t["exact_bytes"]
                    while rem > 0:
                        buf = fin.read(min(32 * 1024 * 1024, rem))
                        assert buf, f"EOF reading {name}"
                        for kind, _ in out_kinds:
                            files[kind].write(buf)
                        rem -= len(buf)

                # padding per tensor
                for kind, _ in out_kinds:
                    _, _, _, out_bytes = plans[kind][idx]
                    pad = align_up(out_bytes, alignment) - out_bytes
                    if pad:
                        files[kind].write(b"\x00" * pad)

        for kind, _ in out_kinds:
            files[kind].close()
            files.pop(kind, None)
            os.replace(tmp_paths[kind], dict(out_kinds)[kind])
    except Exception:
        for f in files.values():
            try:
                f.close()
            except Exception:
                pass
        for kind, _ in out_kinds:
            if os.path.exists(tmp_paths[kind]):
                os.remove(tmp_paths[kind])
        raise

    # Verify: token_embd Q6_K bytes identical to reference TRELLIS35, and sizes
    ref_tok = ref_map["token_embd.weight"]
    with open(args.ref_t35, "rb") as f:
        f.seek(ref_ds + ref_tok["offset"])
        h_ref = hashlib.sha256(f.read(ref_tok["exact_bytes"])).hexdigest()
    print(f"Reference TRELLIS35 token_embd sha256={h_ref[:16]} ({ref_tok['exact_bytes']:,} B)", flush=True)
    for kind, path in out_kinds:
        tok_plan = next(p for p in plans[kind] if p[0]["name"] == "token_embd.weight")
        with open(path, "rb") as f:
            f.seek(files[kind + "_ds"] + tok_plan[2])
            h_out = hashlib.sha256(f.read(tok_plan[3])).hexdigest()
        assert h_out == h_ref, f"token_embd mismatch in {path}"
        st = stats[kind]
        sz = os.path.getsize(path)
        w_rmse = 100.0 * math.sqrt(st["sse"] / max(1e-12, st["snorm"]))
        print(f"SUCCESS {kind:8s}: {path} | {sz/1024**3:.3f} GiB ({sz:,} B) | "
              f"{st['n']} tensors {st['params']/1e9:.3f}B params | "
              f"{st['params']/1e6/max(st['time'],1e-9):.1f} M params/s (encode {st['time']:.1f}s) | "
              f"mean tensor RMSE={st['rmse_sum']/st['n']:.3f}% | param-weighted RMSE={w_rmse:.3f}% | "
              f"token_embd sha256 match", flush=True)


if __name__ == "__main__":
    main()
