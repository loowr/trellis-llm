#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Streaming Qwen4-35B-A3B Q8_0 -> TRELLIS35 (3.625 bpw, 2D) GGUF Encoder (RTX 2080 SUPER + Triton CUDA)!

Encodes BOTH:
  1. All 123 3D MoE expert tensors (33.018B params, 92.0% of Shard 1)
  2. All 400 major 2D dense transformer projections (1.782B params, ~86% of active decode
     bandwidth in the previous Q8_0-dense run!):
       - attn_qkv_gate, ssm_out (Gated DeltaNet linear-RNN layers)
       - attn_q, attn_k, attn_v, attn_output (full attention layers)
       - ffn_{down,gate,up}_shexp (shared experts)
       - hc_{attn,ffn}_{down_inject,up} (hyper-connections)
Preserves in original Q8_0 / F32 / BF16:
  - token_embd.weight & output.weight (lm_head) -> lossless Q8_0 for maximum logit fidelity
  - ffn_gate_inp.weight (routers, F32), ssm_beta_alpha (Q8_0), ple_* / indexer.* / nextn.* / norms / conv1d

Total encoded: 34.80B params -> ~14.69 GiB TRELLIS35 + ~1.18 GiB preserved = ~15.87 GiB Shard 1!
Shares the exact same Shard 2 (10.73 GiB Q4_0 per_layer_token_embd.weight).
"""

import argparse
import math
import os
import struct
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from triton_viterbi_trellis35 import (
    TRELLIS35_INIT_STATE,
    TRELLIS35_STATE_MASK,
    build_2d_int8_luts,
    triton_encode_rows_trellis35,
)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_TRELLIS35 = 47
QK_TRELLIS35 = 128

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

MOE_SUFFIXES = (
    ".ffn_gate_exps.weight",
    ".ffn_up_exps.weight",
    ".ffn_down_exps.weight",
)


def make_hadamard_128(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < 128:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(128.0)


def trellis3_signs_128() -> np.ndarray:
    i = np.arange(128, dtype=np.uint64)
    bits = (((i + 1) * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)) >> np.uint64(31)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_val(f, vtype: int):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sz:
        f.read(sz[vtype])
    elif vtype == 8:
        _read_str(f)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in sz:
            f.read(sz[et] * ln)
        else:
            for _ in range(ln):
                _skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF vtype {vtype}")


def parse_gguf(path: str):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Bad GGUF: {magic}, v{ver}"
        alignment = 32
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        kv_end = f.tell()

        tensors = []
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
        ti_end = f.tell()
        data_start = ((ti_end + alignment - 1) // alignment) * alignment

        f.seek(0)
        header_kv_bytes = f.read(kv_end)

    file_size = os.path.getsize(path)
    by_off = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for idx_pos, ti in enumerate(by_off):
        t = tensors[ti]
        if idx_pos + 1 < len(by_off):
            nbytes = tensors[by_off[idx_pos + 1]]["offset"] - t["offset"]
        else:
            nbytes = file_size - (data_start + t["offset"])
        t["span_bytes"] = nbytes
        ne = 1
        for d in t["dims"]:
            ne *= d
        if t["type"] == GGML_TYPE_F32:
            t["exact_bytes"] = ne * 4
        elif t["type"] in (GGML_TYPE_F16, GGML_TYPE_BF16):
            t["exact_bytes"] = ne * 2
        elif t["type"] == GGML_TYPE_Q8_0:
            t["exact_bytes"] = (ne // 32) * 34
        else:
            t["exact_bytes"] = nbytes
    return header_kv_bytes, alignment, tensors, data_start


def classify_tensor(t: dict, encode_dense: bool = True, encode_output: bool = False) -> str:
    """Returns 'moe', 'dense', or 'keep'."""
    name = t["name"]
    dims = t["dims"]
    if t["type"] != GGML_TYPE_Q8_0 or dims[0] % QK_TRELLIS35 != 0:
        return "keep"
    if len(dims) == 3 and name.endswith(MOE_SUFFIXES):
        return "moe"
    if encode_dense and len(dims) == 2 and name.endswith(DENSE_SUFFIXES):
        return "dense"
    if encode_output and len(dims) == 2 and name == "output.weight":
        return "dense"
    return "keep"


@torch.no_grad()
def dequantize_q8_0_gpu(raw_u8: np.ndarray, R: int, K: int, device: torch.device) -> torch.Tensor:
    nb32 = K // 32
    raw = torch.from_numpy(raw_u8.reshape(R, nb32, 34)).to(device, non_blocking=True)
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = raw[:, :, 2:34].view(torch.int8).float()
    return (qs * d).reshape(R, K)


@torch.no_grad()
def encode_q8_0_tensor_streaming(
    fin,
    fout,
    src_offset: int,
    dims: tuple,
    H_128: torch.Tensor,
    signs_128: torch.Tensor,
    luta_i8: torch.Tensor,
    lutb_i8: torch.Tensor,
    device: torch.device,
) -> float:
    """Streams any 2D (K, M) or 3D (K, M, E) Q8_0 tensor -> TRELLIS35 bytes directly to fout."""
    K = dims[0]
    total_rows = 1
    for d in dims[1:]:
        total_rows *= d

    nb32 = K // 32
    nb128 = K // 128
    q8_row_bytes = nb32 * 34
    signs_full = signs_128.repeat(nb128).unsqueeze(0)
    col_w = torch.ones(K, device=device, dtype=torch.float32)

    # Target ~128 MB FP32 per host/GPU chunk
    rows_per_chunk = max(256, min(total_rows, (32 * 1024 * 1024) // K))
    viterbi_chunk_rows = max(256, min(rows_per_chunk, (4 * 1024 * 1024) // K))

    fin.seek(src_offset)
    sq_err_sum = 0.0
    sq_norm_sum = 0.0

    for r0 in range(0, total_rows, rows_per_chunk):
        r1 = min(total_rows, r0 + rows_per_chunk)
        R = r1 - r0
        raw_bytes = fin.read(R * q8_row_bytes)
        raw_np = np.frombuffer(raw_bytes, dtype=np.uint8)

        W = dequantize_q8_0_gpu(raw_np, R, K, device)
        W_rot = ((W * signs_full).view(R, nb128, 128) @ H_128).reshape(R, K)
        norm_sq = (W_rot * W_rot).sum().item()
        del W

        out_u8, chunk_rmse = triton_encode_rows_trellis35(
            W_rot, col_w, luta_i8, lutb_i8, chunk_rows=viterbi_chunk_rows
        )
        del W_rot
        sq_norm_sum += norm_sq
        sq_err_sum += ((chunk_rmse / 100.0) ** 2) * norm_sq
        fout.write(out_u8.tobytes())

    return 100.0 * math.sqrt(sq_err_sum / max(1e-12, sq_norm_sum))


def self_test_q8_to_trellis35(H_128, signs_128, luta_i8, lutb_i8, device):
    rng = np.random.default_rng(2026)
    R, K = 8, 512
    W = rng.standard_normal((R, K)).astype(np.float32) * 0.04
    W_blk = W.reshape(R, K // 32, 32)
    d = (np.max(np.abs(W_blk), axis=2, keepdims=True) / 127.0).astype(np.float16)
    qs = np.clip(np.round(W_blk / np.maximum(d.astype(np.float32), 1e-12)), -127, 127).astype(np.int8)
    raw = np.empty((R, K // 32, 34), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8)
    raw[:, :, 2:34] = qs.view(np.uint8)

    W_deq = dequantize_q8_0_gpu(raw.reshape(-1), R, K, device)
    nb128 = K // 128
    signs_full = signs_128.repeat(nb128).unsqueeze(0)
    W_rot = ((W_deq * signs_full).view(R, nb128, 128) @ H_128).reshape(R, K)
    out_u8, rmse = triton_encode_rows_trellis35(W_rot, torch.ones(K, device=device), luta_i8, lutb_i8, chunk_rows=R)

    wa_np, wb_np = build_2d_int8_luts()
    signs_np = trellis3_signs_128()
    H_np = H_128.cpu().numpy()
    st = np.full(16, TRELLIS35_INIT_STATE, dtype=np.uint32)
    y = np.zeros(K, dtype=np.float32)
    for b in range(nb128):
        db = float(out_u8[0, b, 0:2].view(np.float16)[0])
        qsb = out_u8[0, b, 2:58]
        buf = np.zeros(128, dtype=np.float32)
        for l in range(16):
            lo = int(qsb[2 * l]) | (int(qsb[2 * l + 1]) << 8)
            b2 = int(qsb[32 + l])
            hi4 = (int(qsb[48 + l]) & 0x0F) if l < 8 else (int(qsb[48 + l - 8]) >> 4)
            syms = [lo & 0x7F, (lo >> 7) & 0x7F, ((lo >> 14) | (b2 << 2)) & 0x7F, ((b2 >> 5) | (hi4 << 3)) & 0x7F]
            for s in range(4):
                st[l] = ((st[l] << 7) | syms[s]) & TRELLIS35_STATE_MASK
                buf[s * 32 + 0 + l] = float(wa_np[st[l]]) * db
                buf[s * 32 + 16 + l] = float(wb_np[st[l]]) * db
        y[b * 128 : (b + 1) * 128] = (buf @ H_np.T) * signs_np

    err0 = 100.0 * np.linalg.norm(y - W[0]) / np.linalg.norm(W[0])
    assert err0 < 13.5, f"Roundtrip RMSE too high: {err0:.2f}%"
    print(f"Self-test PASSED! TRELLIS35 row0 RMSE={err0:.2f}%, batch={rmse:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_gguf", type=str, required=True)
    parser.add_argument("--out_gguf", type=str, required=True)
    parser.add_argument("--no_dense", action="store_true", help="Only encode 3D MoE experts (skip 2D dense projections)")
    parser.add_argument("--encode_output", action="store_true", help="Also encode output.weight (lm_head)")
    args = parser.parse_args()

    device = torch.device("cuda")
    H_128 = make_hadamard_128(device)
    signs_128 = torch.from_numpy(trellis3_signs_128()).to(device)
    wa_np, wb_np = build_2d_int8_luts()
    luta_i8 = torch.from_numpy(wa_np).to(device)
    lutb_i8 = torch.from_numpy(wb_np).to(device)
    self_test_q8_to_trellis35(H_128, signs_128, luta_i8, lutb_i8, device)

    print(f"Parsing {args.in_gguf} ...", flush=True)
    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)

    plan = []
    cur_off = 0
    n_moe = n_dense = 0
    moe_params = dense_params = 0
    t35_bytes = keep_bytes = 0

    for t in tensors:
        kind = classify_tensor(t, encode_dense=not args.no_dense, encode_output=args.encode_output)
        if kind != "keep":
            K = t["dims"][0]
            rows = 1
            for d in t["dims"][1:]:
                rows *= d
            out_bytes = rows * (K // QK_TRELLIS35) * 58
            new_type = GGML_TYPE_TRELLIS35
            if kind == "moe":
                n_moe += 1
                moe_params += K * rows
            else:
                n_dense += 1
                dense_params += K * rows
            t35_bytes += out_bytes
        else:
            out_bytes = t["exact_bytes"]
            new_type = t["type"]
            keep_bytes += out_bytes
        plan.append((t, kind, new_type, cur_off, out_bytes))
        cur_off += ((out_bytes + alignment - 1) // alignment) * alignment

    n_enc = n_moe + n_dense
    enc_params = moe_params + dense_params
    print(
        f"Plan: {n_moe} MoE ({moe_params/1e9:.3f}B) + {n_dense} dense ({dense_params/1e9:.3f}B) "
        f"= {enc_params/1e9:.3f}B -> {t35_bytes/1024**3:.2f} GiB TRELLIS35 "
        f"+ {len(tensors)-n_enc} preserved ({keep_bytes/1024**3:.2f} GiB) "
        f"= total ~{cur_off/1024**3:.2f} GiB!",
        flush=True,
    )

    tmp_out = args.out_gguf + ".tmp"
    t0 = time.time()
    done_enc = done_moe = done_dense = 0
    done_params = 0
    moe_rmse_sum = dense_rmse_sum = 0.0

    with open(args.in_gguf, "rb") as fin, open(tmp_out, "wb", buffering=16 * 1024 * 1024) as fout:
        fout.write(header_kv)
        for t, kind, new_type, off, out_bytes in plan:
            nb = t["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)) + nb)
            dims = t["dims"]
            fout.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_type, off))
        pos = fout.tell()
        pad = ((pos + alignment - 1) // alignment) * alignment - pos
        if pad:
            fout.write(b"\x00" * pad)
        out_data_start = fout.tell()

        COPY_CHUNK = 32 * 1024 * 1024
        for t, kind, new_type, off, out_bytes in plan:
            assert fout.tell() == out_data_start + off, f"Offset drift at {t['name']}"
            src_off = data_start + t["offset"]

            if kind != "keep":
                rmse = encode_q8_0_tensor_streaming(
                    fin, fout, src_off, t["dims"], H_128, signs_128, luta_i8, lutb_i8, device
                )
                done_enc += 1
                nel = 1
                for d in t["dims"]:
                    nel *= d
                done_params += nel
                if kind == "moe":
                    done_moe += 1
                    moe_rmse_sum += rmse
                else:
                    done_dense += 1
                    dense_rmse_sum += rmse

                if kind == "moe" and (done_moe % 6 == 0 or done_moe == 1 or done_moe == n_moe) or done_enc == n_enc:
                    dt = time.time() - t0
                    mps = (done_params / 1e6) / max(dt, 1e-6)
                    rem_s = ((enc_params - done_params) / 1e6) / max(mps, 1e-6)
                    print(
                        f"  [{done_enc:3d}/{n_enc}] ({kind:5s}) {t['name']:32s} {str(t['dims']):16s} | "
                        f"RMSE={rmse:5.2f}% | {mps:5.1f} M/s | elapsed={dt/60:4.1f}m | ETA={rem_s/60:4.1f}m",
                        flush=True,
                    )
            else:
                fin.seek(src_off)
                rem_copy = out_bytes
                while rem_copy > 0:
                    buf = fin.read(min(COPY_CHUNK, rem_copy))
                    assert buf, f"Unexpected EOF reading {t['name']}"
                    fout.write(buf)
                    rem_copy -= len(buf)

            rem = out_bytes % alignment
            if rem:
                fout.write(b"\x00" * (alignment - rem))

    os.replace(tmp_out, args.out_gguf)
    sz_gib = os.path.getsize(args.out_gguf) / (1024 ** 3)
    dt = time.time() - t0
    print(
        f"SUCCESS! Wrote {args.out_gguf} ({sz_gib:.2f} GiB) in {dt/60:.1f} min | "
        f"mean MoE RMSE={moe_rmse_sum/max(1,done_moe):.2f}% | mean dense RMSE={dense_rmse_sum/max(1,done_dense):.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
