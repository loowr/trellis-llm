#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Builds a REAL binary-exact LFM3-1.7B-TRELLIS35.gguf (GGML_TYPE_TRELLIS35 = 47, 3.625 bpw,
58 B / 128 weights, 12-bit 2D Vector Trellis, 7 bits -> 2 weights/step, 0-byte LUT!)
using 65,536-token FULL-RANK Hessian-GPTQ + Row-Continuous Lookahead Viterbi.
"""

import argparse
import math
import os
import struct
import sys
import time
import warnings
from typing import Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lfm3_trellis_eval import MODEL_ID, get_quantizable_linears, make_hadamard_matrix
from build_trellis3_v2_gguf import (
    GGML_TYPE_F16,
    GAUSS_Q16,
    GAUSS16_INV_STD,
    collect_fullrank_hessians,
    map_gguf_to_pt_hessian,
    parse_gguf,
    trellis3_signs_128,
)
from build_trellis2_gguf import build_2d_int_luts

GGML_TYPE_TRELLIS35 = 47
QK_TRELLIS35 = 128
TRELLIS35_STATE_BITS = 12
TRELLIS35_STATE_MASK = 0x0FFF
TRELLIS35_INIT_STATE = 55
TRELLIS35_MULT16 = 0x9E37


@torch.no_grad()
def viterbi_2d_7bit_12bit_lookahead(
    tgt_lanes: torch.Tensor,     # (M*16, total_steps, 2)
    cw_lanes: torch.Tensor,      # (16, total_steps, 2)
    init_states: torch.Tensor,   # (M*16,) long
    commit_steps: int,
    luta_f: torch.Tensor,        # (4096,) float32
    lutb_f: torch.Tensor,        # (4096,) float32
    batch_lanes: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """12-bit 2D Vector Trellis Viterbi (7 bits -> 2 weights/step, S=4096, fanin=128, n_base=32)."""
    device = tgt_lanes.device
    N, L, _ = tgt_lanes.shape
    S = 1 << TRELLIS35_STATE_BITS  # 4096
    fanin = 128
    n_base = S // fanin            # 32

    syms_out = torch.empty((N, commit_steps), device=device, dtype=torch.uint8)
    q_out = torch.empty((N, commit_steps, 2), device=device, dtype=torch.float32)
    end_st = torch.empty((N,), device=device, dtype=torch.long)
    la2 = luta_f.unsqueeze(0)
    lb2 = lutb_f.unsqueeze(0)

    for s0 in range(0, N, batch_lanes):
        s1 = min(N, s0 + batch_lanes)
        B = s1 - s0
        lane_ids = torch.arange(s0, s1, device=device) & 15
        b_idx = torch.arange(B, device=device)

        dp = torch.full((B, S), 1e18, device=device, dtype=torch.float32)
        dp[b_idx, init_states[s0:s1]] = 0.0
        back_hi = torch.empty((L, B, n_base), device=device, dtype=torch.uint8)

        for t in range(L):
            best_prev, best_hi = dp.view(B, fanin, n_base).min(dim=1)
            back_hi[t] = best_hi.to(torch.uint8)
            da = tgt_lanes[s0:s1, t, 0:1] - la2
            db = tgt_lanes[s0:s1, t, 1:2] - lb2
            wa_w = cw_lanes[lane_ids, t, 0:1]
            wb_w = cw_lanes[lane_ids, t, 1:2]
            dp = best_prev.repeat_interleave(fanin, dim=1) + wa_w * (da * da) + wb_w * (db * db)

        cur_s = dp.argmin(dim=1)
        for t in range(L - 1, -1, -1):
            if t == commit_steps - 1:
                end_st[s0:s1] = cur_s
            if t < commit_steps:
                syms_out[s0:s1, t] = (cur_s & 0x7F).to(torch.uint8)
                q_out[s0:s1, t, 0] = luta_f[cur_s]
                q_out[s0:s1, t, 1] = lutb_f[cur_s]
            base = cur_s >> 7
            hi = back_hi[t, b_idx, base].long()
            cur_s = (hi << (TRELLIS35_STATE_BITS - 7)) | base

    return syms_out, q_out, end_st


def pack_7bit_4steps(syms_np: np.ndarray) -> np.ndarray:
    """
    Pack syms_np (M, cb, 16, 4) uint8 (each in 0..127) into exact qs (M, cb, 56) uint8:
      - qs[ 0..31]: uint16 lo[16] = s0 | (s1 << 7) | ((s2 & 3) << 14)
      - qs[32..47]: uint8  b2[16] = (s2 >> 2) | ((s3 & 7) << 5)
      - qs[48..55]: uint8  hi4[8] = (s3[0..7] >> 3) | ((s3[8..15] >> 3) << 4)
    """
    M, cb, _, _ = syms_np.shape
    s0 = syms_np[:, :, :, 0].astype(np.uint16)
    s1 = syms_np[:, :, :, 1].astype(np.uint16)
    s2 = syms_np[:, :, :, 2].astype(np.uint16)
    s3 = syms_np[:, :, :, 3].astype(np.uint16)

    lo = np.ascontiguousarray((s0 | (s1 << 7) | ((s2 & 3) << 14)).astype(np.uint16))
    b2 = ((s2 >> 2) | ((s3 & 7) << 5)).astype(np.uint8)
    hi4_lo = (s3[:, :, 0:8] >> 3).astype(np.uint8)
    hi4_hi = (s3[:, :, 8:16] >> 3).astype(np.uint8)
    hi4 = (hi4_lo | (hi4_hi << 4)).astype(np.uint8)

    qs = np.empty((M, cb, 56), dtype=np.uint8)
    qs[:, :, 0:32]  = lo.view(np.uint8).reshape(M, cb, 32)
    qs[:, :, 32:48] = b2
    qs[:, :, 48:56] = hi4
    return qs


@torch.no_grad()
def quantize_tensor_t35_bytes(
    W_np: np.ndarray,
    H_cpu: torch.Tensor,
    H_128: torch.Tensor,
    signs_128: torch.Tensor,
    luta_f: torch.Tensor,
    lutb_f: torch.Tensor,
    device: torch.device,
    gptq_blocks: int = 2,
    lookahead_blocks: int = 1,
    damp_ratio: float = 0.02,
) -> Tuple[bytes, float, float]:
    M, K = W_np.shape
    assert K % 128 == 0
    nb = K // 128

    W_orig = torch.from_numpy(W_np.astype(np.float32)).to(device)
    signs_full = signs_128.repeat(nb)

    W_rot0 = ((W_orig * signs_full.unsqueeze(0)).view(M, nb, 128) @ H_128).reshape(M, K)
    W_rot = W_rot0.clone()

    H = H_cpu.to(device, dtype=torch.float32)
    H = H * (signs_full.unsqueeze(1) * signs_full.unsqueeze(0))
    H = (H.view(K, nb, 128) @ H_128).reshape(K, K)
    H = (H_128 @ H.view(nb, 128, K)).reshape(K, K)
    H_eval = H.clone()

    diag_mean = torch.diag(H).mean().clamp(min=1e-6)
    dead = torch.diag(H) == 0
    if dead.any():
        H[dead, dead] = 1.0
        W_rot[:, dead] = 0.0
    H.diagonal().add_(damp_ratio * diag_mean)

    for mult in (1.0, 5.0, 25.0):
        try:
            H_inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
            break
        except RuntimeError:
            H.diagonal().add_(mult * damp_ratio * diag_mean)
    else:
        H_inv = torch.eye(K, device=device)

    out_buf = np.empty((M, nb, 58), dtype=np.uint8)
    W_hat_rot = torch.empty_like(W_rot)
    cur_st = torch.full((M * 16,), TRELLIS35_INIT_STATE, device=device, dtype=torch.long)

    b = 0
    while b < nb:
        cb = min(gptq_blocks, nb - b)
        lb = min(lookahead_blocks, nb - (b + cb))
        tb = cb + lb
        b0, b1, b2 = b * 128, (b + cb) * 128, (b + tb) * 128

        H_bb = H_inv[b0:b1, b0:b1]
        cw_full = 1.0 / torch.diag(H_inv[b0:b2, b0:b2]).clamp(min=1e-8)
        cw_blk = cw_full.view(tb, 128)
        cw_blk = cw_blk / (cw_blk.mean(dim=1, keepdim=True) + 1e-12)

        W_win = W_rot[:, b0:b2].view(M, tb, 128)
        rms = torch.sqrt(((W_win * W_win) * cw_blk.unsqueeze(0)).mean(dim=2, keepdim=True) + 1e-10)
        d_init = (rms * GAUSS16_INV_STD).to(torch.float16).float().clamp(min=1e-8)

        tgt_lanes = (W_win / d_init).view(M, tb, 4, 2, 16).permute(0, 4, 1, 2, 3).reshape(M * 16, tb * 4, 2)
        cw_lanes = cw_blk.view(tb, 4, 2, 16).permute(3, 0, 1, 2).reshape(16, tb * 4, 2)

        syms_c, q_c, cur_st = viterbi_2d_7bit_12bit_lookahead(
            tgt_lanes, cw_lanes, cur_st, commit_steps=cb * 4, luta_f=luta_f, lutb_f=lutb_f
        )

        q_blk = q_c.view(M, 16, cb, 4, 2).permute(0, 2, 3, 4, 1).reshape(M, cb, 128)
        W_c = W_rot[:, b0:b1].view(M, cb, 128)
        cw_c = cw_blk[:cb].unsqueeze(0)

        d_opt = (cw_c * W_c * q_blk).sum(dim=2, keepdim=True) / (cw_c * q_blk * q_blk).sum(dim=2, keepdim=True).clamp(min=1e-8)
        d_opt_fp16 = d_opt.squeeze(2).to(torch.float16)
        d_opt_exact = d_opt_fp16.float().unsqueeze(2)

        W_c_hat = (q_blk * d_opt_exact).reshape(M, cb * 128)
        W_hat_rot[:, b0:b1] = W_c_hat

        syms_np = syms_c.view(M, 16, cb, 4).permute(0, 2, 1, 3).cpu().numpy()
        out_buf[:, b : b + cb, 0:2]  = np.ascontiguousarray(d_opt_fp16.cpu().numpy()).view(np.uint8).reshape(M, cb, 2)
        out_buf[:, b : b + cb, 2:58] = pack_7bit_4steps(syms_np)

        if b1 < K:
            E_b = W_c_hat - W_rot[:, b0:b1]
            H_br = H_inv[b0:b1, b1:K]
            try:
                X = torch.cholesky_solve(H_br, torch.linalg.cholesky(H_bb))
            except RuntimeError:
                X = torch.linalg.lstsq(H_bb, H_br).solution
            W_rot[:, b1:K].addmm_(E_b, X)
            H_inv[b1:K, b1:K].addmm_(H_br.T, X, beta=1.0, alpha=-1.0)

        b += cb

    E = W_hat_rot - W_rot0
    w_rmse = 100.0 * E.norm().item() / W_rot0.norm().clamp(min=1e-12).item()
    num = ((E @ H_eval) * E).sum().item()
    den = ((W_rot0 @ H_eval) * W_rot0).sum().item()
    h_rmse = 100.0 * math.sqrt(max(0.0, num) / max(1e-12, den))
    return out_buf.tobytes(), w_rmse, h_rmse


def self_test_t35(H_128, signs_128, luta_f, lutb_f, device):
    rng = np.random.default_rng(77)
    W = rng.standard_normal((4, 512)).astype(np.float32) * 0.05
    H = torch.eye(512, dtype=torch.float32)
    raw, w_rmse, _ = quantize_tensor_t35_bytes(W, H, H_128, signs_128, luta_f, lutb_f, device)
    assert len(raw) == 4 * 4 * 58
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(4, 4, 58)
    wa_lut, wb_lut = build_2d_int_luts()
    signs = trellis3_signs_128()
    H_np = H_128.cpu().numpy()
    y = np.zeros(512, dtype=np.float32)
    st = np.full(16, TRELLIS35_INIT_STATE, dtype=np.uint32)
    for b in range(4):
        d = float(arr[0, b, 0:2].view(np.float16)[0])
        qs = arr[0, b, 2:58]
        buf = np.zeros(128, dtype=np.float32)
        for l in range(16):
            lo = int(qs[2 * l]) | (int(qs[2 * l + 1]) << 8)
            b2 = int(qs[32 + l])
            hi4 = (int(qs[48 + l]) & 0x0F) if l < 8 else (int(qs[48 + l - 8]) >> 4)
            syms = [lo & 0x7F, (lo >> 7) & 0x7F, ((lo >> 14) | (b2 << 2)) & 0x7F, ((b2 >> 5) | (hi4 << 3)) & 0x7F]
            for s in range(4):
                st[l] = ((st[l] << 7) | syms[s]) & TRELLIS35_STATE_MASK
                buf[s * 32 + 0 + l] = float(wa_lut[st[l]]) * d
                buf[s * 32 + 16 + l] = float(wb_lut[st[l]]) * d
        y[b * 128 : (b + 1) * 128] = (buf @ H_np.T) * signs
    err = 100.0 * np.linalg.norm(y - W[0]) / np.linalg.norm(W[0])
    assert err < 13.5, f"Self-test RMSE too high: {err:.2f}%"
    print(f"TRELLIS35 12-bit 2D self-test PASSED! row0 RMSE={err:.2f}%, batch={w_rmse:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_gguf", type=str, required=True)
    parser.add_argument("--out_gguf", type=str, required=True)
    parser.add_argument("--wt_train", type=str, required=True)
    parser.add_argument("--n_seq", type=int, default=128)
    parser.add_argument("--damp", type=float, default=0.02)
    args = parser.parse_args()

    device = torch.device("cuda")
    H_128 = make_hadamard_matrix(128, device)
    signs_128 = torch.from_numpy(trellis3_signs_128()).to(device)
    wa_np, wb_np = build_2d_int_luts()
    luta_f = torch.from_numpy(wa_np).to(device).float()
    lutb_f = torch.from_numpy(wb_np).to(device).float()
    self_test_t35(H_128, signs_128, luta_f, lutb_f, device)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map={"": 0}, trust_remote_code=True,
        local_files_only=True, use_kernels=False,
    )
    linears = get_quantizable_linears(model)
    hessians = collect_fullrank_hessians(model, tok, linears, args.wt_train, n_seq=args.n_seq, seq_len=512)
    del model
    torch.cuda.empty_cache()

    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)
    new_infos, payloads = [], []
    cur_off, n_quant, sum_w, sum_h = 0, 0, 0.0, 0.0
    t0 = time.time()

    with open(args.in_gguf, "rb") as fin:
        for t in tensors:
            name, dims, ttype = t["name"], t["dims"], t["type"]
            pt_name = map_gguf_to_pt_hessian(name)
            if pt_name and pt_name in hessians and ttype == GGML_TYPE_F16 and len(dims) == 2 and dims[0] % 128 == 0:
                K, M = dims[0], dims[1]
                fin.seek(data_start + t["offset"])
                w_f16 = np.frombuffer(fin.read(M * K * 2), dtype=np.float16).reshape(M, K)
                raw, wr, hr = quantize_tensor_t35_bytes(
                    w_f16, hessians[pt_name], H_128, signs_128, luta_f, lutb_f, device,
                    gptq_blocks=2, lookahead_blocks=1, damp_ratio=args.damp,
                )
                new_type = GGML_TYPE_TRELLIS35
                n_quant += 1
                sum_w += wr
                sum_h += hr
                if n_quant % 20 == 0 or n_quant == 1 or n_quant == 142:
                    print(f"  [{n_quant:3d}/142] {name:30s} ({M:4d}x{K:4d}) | W-RMSE={wr:5.2f}% | Out-H-RMSE={hr:5.2f}% ({time.time()-t0:5.1f}s)", flush=True)
            else:
                fin.seek(data_start + t["offset"])
                raw = fin.read(t["nbytes"])
                new_type = ttype
            new_infos.append((name, dims, new_type, cur_off))
            payloads.append(raw)
            cur_off += ((len(raw) + alignment - 1) // alignment) * alignment

    print(f"Encoded {n_quant} tensors in {time.time()-t0:.1f}s | mean W-RMSE={sum_w/n_quant:.2f}% | mean Out-H-RMSE={sum_h/n_quant:.2f}%", flush=True)
    with open(args.out_gguf, "wb") as fout:
        fout.write(header_kv)
        for name, dims, new_type, off in new_infos:
            nb = name.encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)) + nb)
            fout.write(struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_type, off))
        pos = fout.tell()
        pad = ((pos + alignment - 1) // alignment) * alignment - pos
        if pad: fout.write(b"\x00" * pad)
        for raw in payloads:
            fout.write(raw)
            rem = len(raw) % alignment
            if rem: fout.write(b"\x00" * (alignment - rem))
    print(f"SUCCESS! Wrote {args.out_gguf} ({os.path.getsize(args.out_gguf)/1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
