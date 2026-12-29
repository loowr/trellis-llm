#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Streaming Qwen4-35B-A3B Q8_0 -> TRELLIS3 v3 GGUF Encoder (RTX 2080 SUPER + Triton CUDA)!

- Streams all 911 tensors from Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (35.61 GiB)
  with < 1 GiB RAM and < 2 GiB VRAM!
- Encodes ALL 123 3D MoE expert tensors (41 layers x {gate, up, down} x 256 experts =
  33.018B params, 92.0% of Shard 1!) into GGML_TYPE_TRELLIS3 (3.125 bpw, row-continuous
  10-bit state, analytical optimal FP16 block scales) using our 37M params/sec fused
  Triton CUDA Viterbi kernel (~15 minutes total!).
- Preserves all 788 non-MoE tensors (2.88B params: attention, Gated DeltaNet, routers,
  shared experts, hyper-connections, token_embd, output.weight) in lossless Q8_0 / F32!
- Output Shard 1 size: ~15.95 GiB (6.1 GiB smaller than UD-Q4_K_M, 2.1 GiB smaller
  than UD-Q3_K_XL, while keeping lossless Q8_0 attention & lm_head!).
- Shares the exact same Shard 2 (10.73 GiB Q4_0 per_layer_token_embd.weight).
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
from triton_viterbi_trellis3 import (
    TRELLIS3_INIT_STATE,
    TRELLIS3_STATE_MASK,
    build_int_lut,
    triton_encode_rows_trellis3,
)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_TRELLIS3 = 44
QK_TRELLIS3 = 128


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
        # Exact unpadded byte length for Q8_0 / F32 / F16; padded span is safe for raw copy
        t["span_bytes"] = nbytes
        ne = 1
        for d in t["dims"]:
            ne *= d
        if t["type"] == GGML_TYPE_F32:
            t["exact_bytes"] = ne * 4
        elif t["type"] == GGML_TYPE_F16:
            t["exact_bytes"] = ne * 2
        elif t["type"] == GGML_TYPE_Q8_0:
            t["exact_bytes"] = (ne // 32) * 34
        else:
            t["exact_bytes"] = nbytes
    return header_kv_bytes, alignment, tensors, data_start


def should_trellis_encode(t: dict) -> bool:
    """Encode all 123 3D MoE expert tensors (ffn_{gate,up,down}_exps.weight, 33.02B params = 92% of Shard 1)."""
    name = t["name"]
    dims = t["dims"]
    return (
        t["type"] == GGML_TYPE_Q8_0
        and len(dims) == 3
        and dims[0] % QK_TRELLIS3 == 0
        and (
            name.endswith(".ffn_gate_exps.weight")
            or name.endswith(".ffn_up_exps.weight")
            or name.endswith(".ffn_down_exps.weight")
        )
    )


@torch.no_grad()
def dequantize_q8_0_gpu(raw_u8: np.ndarray, R: int, K: int, device: torch.device) -> torch.Tensor:
    """Exact GPU dequantization of (R, K//32, 34) Q8_0 bytes -> (R, K) float32."""
    nb32 = K // 32
    raw = torch.from_numpy(raw_u8.reshape(R, nb32, 34)).to(device, non_blocking=True)
    # First 2 bytes of each 34-byte block: ggml_half scale d
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()  # (R, nb32, 1)
    qs = raw[:, :, 2:34].view(torch.int8).float()                # (R, nb32, 32)
    return (qs * d).reshape(R, K)


@torch.no_grad()
def encode_q8_0_tensor_streaming(
    fin,
    fout,
    src_offset: int,
    dims: tuple,
    H_128: torch.Tensor,
    signs_128: torch.Tensor,
    lut_gpu: torch.Tensor,
    device: torch.device,
) -> float:
    """
    Streams one 3D Q8_0 MoE tensor (K, M, E) -> TRELLIS3 bytes written directly to fout.
    Processes 32 experts at a time (~35 MB Q8_0 -> ~130 MB FP32 on GPU).
    Returns overall relative RMSE (%) vs Q8_0 weights.
    """
    K, M, E = dims
    nb32 = K // 32
    nb128 = K // 128
    q8_row_bytes = nb32 * 34
    signs_full = signs_128.repeat(nb128).unsqueeze(0)  # (1, K)
    col_w = torch.ones(K, device=device, dtype=torch.float32)

    # Choose expert batch size so chunk FP32 size is ~128 MB
    experts_per_chunk = 32 if K == 2048 else 64
    viterbi_chunk_rows = 2048 if K == 2048 else 8192

    fin.seek(src_offset)
    sq_err_sum = 0.0
    sq_norm_sum = 0.0

    for e0 in range(0, E, experts_per_chunk):
        e1 = min(E, e0 + experts_per_chunk)
        R = (e1 - e0) * M
        raw_bytes = fin.read(R * q8_row_bytes)
        raw_np = np.frombuffer(raw_bytes, dtype=np.uint8)

        # Dequantize Q8_0 -> FP32 on GPU and apply Block-128 Hadamard rotation
        W = dequantize_q8_0_gpu(raw_np, R, K, device)
        W_rot = ((W * signs_full).view(R, nb128, 128) @ H_128).reshape(R, K)
        norm_sq = (W_rot * W_rot).sum().item()
        del W

        out_u8, chunk_rmse = triton_encode_rows_trellis3(
            W_rot, col_w, lut_gpu, chunk_rows=viterbi_chunk_rows
        )
        del W_rot
        sq_norm_sum += norm_sq
        sq_err_sum += ((chunk_rmse / 100.0) ** 2) * norm_sq

        fout.write(out_u8.tobytes())

    return 100.0 * math.sqrt(sq_err_sum / max(1e-12, sq_norm_sum))


def self_test_q8_to_trellis3(H_128: torch.Tensor, signs_128: torch.Tensor, lut_gpu: torch.Tensor, device: torch.device):
    """Verify Q8_0 dequant -> Block-128 Hadamard -> Triton TRELLIS3 -> C-exact decode."""
    rng = np.random.default_rng(2026)
    R, K = 8, 512
    W = rng.standard_normal((R, K)).astype(np.float32) * 0.04
    # Pack W into exact Q8_0 bytes
    W_blk = W.reshape(R, K // 32, 32)
    d = (np.max(np.abs(W_blk), axis=2, keepdims=True) / 127.0).astype(np.float16)
    qs = np.clip(np.round(W_blk / np.maximum(d.astype(np.float32), 1e-12)), -127, 127).astype(np.int8)
    raw = np.empty((R, K // 32, 34), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8)
    raw[:, :, 2:34] = qs.view(np.uint8)

    W_deq = dequantize_q8_0_gpu(raw.reshape(-1), R, K, device)
    q8_err = 100.0 * (W_deq.cpu().numpy() - W).std() / W.std()
    assert q8_err < 1.0, f"Q8_0 dequant mismatch: {q8_err:.3f}%"

    nb128 = K // 128
    signs_full = signs_128.repeat(nb128).unsqueeze(0)
    W_rot = ((W_deq * signs_full).view(R, nb128, 128) @ H_128).reshape(R, K)
    out_u8, rmse = triton_encode_rows_trellis3(W_rot, torch.ones(K, device=device), lut_gpu, chunk_rows=R)

    # Decode row 0 with exact C dequantize_row_trellis3 logic
    lut_np = build_int_lut()
    signs_np = trellis3_signs_128()
    H_np = H_128.cpu().numpy()
    st = np.full(16, TRELLIS3_INIT_STATE, dtype=np.uint32)
    y = np.zeros(K, dtype=np.float32)
    for b in range(nb128):
        db = float(out_u8[0, b, 0:2].view(np.float16)[0])
        qsb = out_u8[0, b, 2:50]
        buf = np.zeros(128, dtype=np.float32)
        for lane in range(16):
            b24 = int(qsb[lane]) | (int(qsb[16 + lane]) << 8) | (int(qsb[32 + lane]) << 16)
            for s in range(8):
                sym = (b24 >> (3 * s)) & 7
                st[lane] = ((st[lane] << 3) | sym) & TRELLIS3_STATE_MASK
                buf[s * 16 + lane] = float(lut_np[st[lane]]) * db
        y[b * 128 : (b + 1) * 128] = (buf @ H_np.T) * signs_np

    err0 = 100.0 * np.linalg.norm(y - W[0]) / np.linalg.norm(W[0])
    assert err0 < 18.0, f"Roundtrip RMSE too high: {err0:.2f}%"
    print(f"Self-test PASSED! Q8_0 dequant err={q8_err:.3f}%, TRELLIS3 row0 RMSE={err0:.2f}%, batch={rmse:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_gguf", type=str, required=True)
    parser.add_argument("--out_gguf", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    H_128 = make_hadamard_128(device)
    signs_128 = torch.from_numpy(trellis3_signs_128()).to(device)
    lut_gpu = torch.from_numpy(build_int_lut()).to(device).float()
    self_test_q8_to_trellis3(H_128, signs_128, lut_gpu, device)

    print(f"Parsing {args.in_gguf} ...", flush=True)
    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)

    # Pre-compute exact output layout (offsets & types) so we can stream directly to disk!
    plan = []
    cur_off = 0
    n_t3 = 0
    t3_params = 0
    keep_bytes = 0
    t3_bytes = 0

    for t in tensors:
        if should_trellis_encode(t):
            K, M, E = t["dims"]
            out_bytes = E * M * (K // QK_TRELLIS3) * 50
            new_type = GGML_TYPE_TRELLIS3
            encode = True
            n_t3 += 1
            t3_params += K * M * E
            t3_bytes += out_bytes
        else:
            out_bytes = t["exact_bytes"]
            new_type = t["type"]
            encode = False
            keep_bytes += out_bytes
        plan.append((t, encode, new_type, cur_off, out_bytes))
        cur_off += ((out_bytes + alignment - 1) // alignment) * alignment

    print(
        f"Plan: {n_t3} MoE expert tensors ({t3_params/1e9:.3f}B params -> {t3_bytes/1024**3:.2f} GiB TRELLIS3) "
        f"+ {len(tensors)-n_t3} preserved tensors ({keep_bytes/1024**3:.2f} GiB Q8_0/F32) "
        f"= total ~{cur_off/1024**3:.2f} GiB!",
        flush=True,
    )

    tmp_out = args.out_gguf + ".tmp"
    t0 = time.time()
    done_t3 = 0
    done_params = 0
    rmse_sum = 0.0

    with open(args.in_gguf, "rb") as fin, open(tmp_out, "wb", buffering=16 * 1024 * 1024) as fout:
        # 1. Write GGUF v3 header + KV + complete tensor info table
        fout.write(header_kv)
        for t, encode, new_type, off, out_bytes in plan:
            nb = t["name"].encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            dims = t["dims"]
            fout.write(struct.pack("<I", len(dims)))
            fout.write(struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_type, off))
        pos = fout.tell()
        pad = ((pos + alignment - 1) // alignment) * alignment - pos
        if pad:
            fout.write(b"\x00" * pad)
        out_data_start = fout.tell()

        # 2. Stream every tensor payload in order
        COPY_CHUNK = 32 * 1024 * 1024
        for t, encode, new_type, off, out_bytes in plan:
            assert fout.tell() == out_data_start + off, f"Offset drift at {t['name']}: {fout.tell()} != {out_data_start + off}"
            src_off = data_start + t["offset"]

            if encode:
                rmse = encode_q8_0_tensor_streaming(fin, fout, src_off, t["dims"], H_128, signs_128, lut_gpu, device)
                done_t3 += 1
                K, M, E = t["dims"]
                done_params += K * M * E
                rmse_sum += rmse
                if done_t3 % 6 == 0 or done_t3 == 1 or done_t3 == n_t3:
                    dt = time.time() - t0
                    mps = (done_params / 1e6) / max(dt, 1e-6)
                    rem_s = ((t3_params - done_params) / 1e6) / max(mps, 1e-6)
                    print(
                        f"  [{done_t3:3d}/{n_t3}] {t['name']:32s} {str(t['dims']):16s} | "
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
        f"mean MoE RMSE={rmse_sum/done_t3:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
