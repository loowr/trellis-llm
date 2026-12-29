#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Generic Streaming GGUF -> TRELLIS35 (3.625 bpw, 2D) GPU Encoder (Triton CUDA).

Streams any F16 or Q8_0 GGUF shard (< 1 GiB host RAM, < 2 GiB VRAM) and encodes
all eligible 2D dense projections and 3D MoE expert tensors (K % 128 == 0) into
GGML_TYPE_TRELLIS35 (type 47, 58 B / 128 weights, row-continuous 12-bit 2D state)
at ~35-39M params/sec on consumer CUDA GPUs.

Safely preserves sensitive / tiny / non-aligned tensors in their original format:
  - token_embd.weight (row lookup; zero decode bandwidth impact)
  - output.weight (lm_head; preserved by default, pass --encode-output to encode)
  - MoE routers (ffn_gate_inp), norms, biases, conv1d, tiny SSM gates, PLE/indexers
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

SKIP_SUBSTRINGS = (
    "token_embd",
    "norm",
    "bias",
    "ffn_gate_inp",
    "ssm_conv1d",
    "ssm_a",
    "ssm_dt",
    "ssm_beta_alpha",
    "ple_",
    "indexer.",
    "nextn.",
    "output_hc_",
    "rope_freqs",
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
        assert magic == b"GGUF" and ver == 3, f"Unsupported GGUF header: {magic}, v{ver}"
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


def should_encode(t: dict, only_moe: bool = False, encode_output: bool = False, min_elements: int = 65536) -> bool:
    name = t["name"]
    dims = t["dims"]
    if t["type"] not in (GGML_TYPE_F16, GGML_TYPE_Q8_0):
        return False
    if len(dims) not in (2, 3) or dims[0] % QK_TRELLIS35 != 0:
        return False
    if name == "output.weight":
        return encode_output and not only_moe
    if any(s in name for s in SKIP_SUBSTRINGS):
        return False
    if only_moe and len(dims) != 3:
        return False
    nel = 1
    for d in dims:
        nel *= d
    return nel >= min_elements


@torch.no_grad()
def read_rows_fp32_gpu(fin, ttype: int, R: int, K: int, device: torch.device) -> torch.Tensor:
    if ttype == GGML_TYPE_F16:
        raw_np = np.frombuffer(fin.read(R * K * 2), dtype=np.float16).copy()
        return torch.from_numpy(raw_np.reshape(R, K)).to(device, non_blocking=True).float()
    if ttype == GGML_TYPE_Q8_0:
        nb32 = K // 32
        raw_np = np.frombuffer(fin.read(R * nb32 * 34), dtype=np.uint8).copy()
        raw = torch.from_numpy(raw_np.reshape(R, nb32, 34)).to(device, non_blocking=True)
        d = raw[:, :, 0:2].contiguous().view(torch.float16).float()
        qs = raw[:, :, 2:34].view(torch.int8).float()
        return (qs * d).reshape(R, K)
    raise ValueError(f"Unsupported source tensor type {ttype}")


@torch.no_grad()
def encode_tensor_streaming(
    fin,
    fout,
    src_offset: int,
    ttype: int,
    dims: tuple,
    H_128: torch.Tensor,
    signs_128: torch.Tensor,
    luta_i8: torch.Tensor,
    lutb_i8: torch.Tensor,
    device: torch.device,
) -> float:
    K = dims[0]
    total_rows = 1
    for d in dims[1:]:
        total_rows *= d

    nb128 = K // 128
    signs_full = signs_128.repeat(nb128).unsqueeze(0)
    col_w = torch.ones(K, device=device, dtype=torch.float32)

    rows_per_chunk = max(256, min(total_rows, (32 * 1024 * 1024) // K))
    viterbi_chunk_rows = max(256, min(rows_per_chunk, (4 * 1024 * 1024) // K))

    fin.seek(src_offset)
    sq_err_sum = 0.0
    sq_norm_sum = 0.0

    for r0 in range(0, total_rows, rows_per_chunk):
        r1 = min(total_rows, r0 + rows_per_chunk)
        R = r1 - r0
        W = read_rows_fp32_gpu(fin, ttype, R, K, device)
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


def main():
    parser = argparse.ArgumentParser(description="Stream-encode any F16 or Q8_0 GGUF model to TRELLIS35 (3.625 bpw).")
    parser.add_argument("--in-gguf", required=True, help="Input F16 or Q8_0 GGUF file")
    parser.add_argument("--out-gguf", required=True, help="Output TRELLIS35 GGUF file")
    parser.add_argument("--only-moe", action="store_true", help="Only encode 3D MoE expert tensors")
    parser.add_argument("--encode-output", action="store_true", help="Also encode output.weight (lm_head)")
    parser.add_argument("--min-elements", type=int, default=65536, help="Skip tensors smaller than this element count")
    args = parser.parse_args()

    device = torch.device("cuda")
    H_128 = make_hadamard_128(device)
    signs_128 = torch.from_numpy(trellis3_signs_128()).to(device)
    wa_np, wb_np = build_2d_int8_luts()
    luta_i8 = torch.from_numpy(wa_np).to(device)
    lutb_i8 = torch.from_numpy(wb_np).to(device)

    print(f"Parsing {args.in_gguf} ...", flush=True)
    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)

    plan = []
    cur_off = 0
    n_enc = enc_params = enc_bytes = keep_bytes = 0

    for t in tensors:
        enc = should_encode(t, only_moe=args.only_moe, encode_output=args.encode_output, min_elements=args.min_elements)
        if enc:
            K = t["dims"][0]
            rows = 1
            for d in t["dims"][1:]:
                rows *= d
            out_bytes = rows * (K // QK_TRELLIS35) * 58
            new_type = GGML_TYPE_TRELLIS35
            n_enc += 1
            enc_params += K * rows
            enc_bytes += out_bytes
        else:
            out_bytes = t["exact_bytes"]
            new_type = t["type"]
            keep_bytes += out_bytes
        plan.append((t, enc, new_type, cur_off, out_bytes))
        cur_off += ((out_bytes + alignment - 1) // alignment) * alignment

    print(
        f"Plan: {n_enc} encoded tensors ({enc_params/1e9:.3f}B params -> {enc_bytes/1024**3:.2f} GiB TRELLIS35) "
        f"+ {len(tensors)-n_enc} preserved ({keep_bytes/1024**3:.2f} GiB) "
        f"= total ~{cur_off/1024**3:.2f} GiB",
        flush=True,
    )

    tmp_out = args.out_gguf + ".tmp"
    t0 = time.time()
    done_enc = done_params = 0
    rmse_sum = 0.0

    with open(args.in_gguf, "rb") as fin, open(tmp_out, "wb", buffering=16 * 1024 * 1024) as fout:
        fout.write(header_kv)
        for t, enc, new_type, off, out_bytes in plan:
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
        for t, enc, new_type, off, out_bytes in plan:
            assert fout.tell() == out_data_start + off, f"Offset drift at {t['name']}"
            src_off = data_start + t["offset"]

            if enc:
                rmse = encode_tensor_streaming(
                    fin, fout, src_off, t["type"], t["dims"], H_128, signs_128, luta_i8, lutb_i8, device
                )
                done_enc += 1
                nel = 1
                for d in t["dims"]:
                    nel *= d
                done_params += nel
                rmse_sum += rmse
                if done_enc == 1 or done_enc % 10 == 0 or done_enc == n_enc:
                    dt = time.time() - t0
                    mps = (done_params / 1e6) / max(dt, 1e-6)
                    rem_s = ((enc_params - done_params) / 1e6) / max(mps, 1e-6)
                    print(
                        f"  [{done_enc:3d}/{n_enc}] {t['name']:36s} {str(t['dims']):16s} | "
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
    dt = time.time() - t0
    sz_gib = os.path.getsize(args.out_gguf) / (1024 ** 3)
    print(
        f"SUCCESS! Wrote {args.out_gguf} ({sz_gib:.2f} GiB) in {dt/60:.1f} min | "
        f"mean RMSE={rmse_sum/max(1, done_enc):.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
