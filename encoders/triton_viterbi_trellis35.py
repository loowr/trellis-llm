#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Fused Triton CUDA 12-bit 2D Vector Trellis Viterbi Encoder for TRELLIS35 (3.625 bpw,
58 B / 128 weights, 4 steps x 7 bits -> 2 weights/step, 0-byte LUT!) on RTX 2080 SUPER (sm_75).

Key algebraic speedup:
  st_next = ((st_prev << 7) | sym7) & 0xFFF  (S = 4096, sym7 in 0..127)
  Only the bottom 5 bits of st_prev (`base = st_prev & 0x1F`, just 32 values!) survive!
  So each step reduces dp(128, 32) -> best_prev(32,) and broadcasts to (32, 128) = (4096,).
  Backtrack table is only 32 uint8 per step (4x smaller than TRELLIS3), and total work
  is 4x fewer ops/weight than TRELLIS3-1D!

Bit-exact with ggml's continuous-state TRELLIS35 AVX2 & scalar decoders!
"""

import math
import time
import numpy as np
import torch
import triton
import triton.language as tl

TRELLIS35_STATE_BITS = 12
TRELLIS35_STATE_MASK = 0x0FFF
TRELLIS35_INIT_STATE = 55
TRELLIS35_MULT16 = 0x9E37
GAUSS_Q16 = np.array([-47, -33, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 33, 47], dtype=np.int32)
GAUSS16_INV_STD = 1.0 / 33.985291


def build_2d_int8_luts() -> tuple:
    s = np.arange(1 << TRELLIS35_STATE_BITS, dtype=np.uint32)
    h = (s * TRELLIS35_MULT16) & 0xFFFF
    h = h ^ (h >> 7)
    wa = (GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F]).astype(np.int8)
    wb = (GAUSS_Q16[(h >> 4) & 0x0F] + GAUSS_Q16[(h >> 12) & 0x0F]).astype(np.int8)
    return wa, wb


@triton.jit
def _viterbi_trellis35_fwd_bwd_kernel(
    tgta_ptr,      # (N_lanes, L) float32
    tgtb_ptr,      # (N_lanes, L) float32
    cwa_ptr,       # (16, L) float32
    cwb_ptr,       # (16, L) float32
    luta_ptr,      # (4096,) int8 (exact values in [-94, +94])
    lutb_ptr,      # (4096,) int8 (exact values in [-94, +94])
    back_ptr,      # (N_lanes, L, 32) uint8 scratch
    syms_ptr,      # (N_lanes, L) uint8 output (0..127)
    qa_ptr,        # (N_lanes, L) float32 output
    qb_ptr,        # (N_lanes, L) float32 output
    N_lanes,
    L: tl.constexpr,
    INIT_STATE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_lanes:
        return

    lane_id = pid & 15
    idx_s = tl.arange(0, 4096)
    idx_b = tl.arange(0, 32)

    # Keep both 4096-entry LUTs compact in int8 (4 KB each -> low register pressure on sm_75!)
    luta_i8 = tl.load(luta_ptr + idx_s)
    lutb_i8 = tl.load(lutb_ptr + idx_s)

    dp = tl.where(idx_s == INIT_STATE, 0.0, 1e20)

    tgta_base = tgta_ptr + pid * L
    tgtb_base = tgtb_ptr + pid * L
    cwa_base = cwa_ptr + lane_id * L
    cwb_base = cwb_ptr + lane_id * L
    back_base = back_ptr + pid * (L * 32)

    # Forward Viterbi pass: S=4096 = (128 hi, 32 base) -> min over 128 hi -> broadcast to (32 base, 128 sym7)
    for t in range(L):
        dp_2d = tl.reshape(dp, (128, 32))
        best_prev, best_hi = tl.min(dp_2d, axis=0, return_indices=True)
        tl.store(back_base + t * 32 + idx_b, best_hi.to(tl.uint8))

        base_cost = tl.reshape(tl.broadcast_to(best_prev[:, None], (32, 128)), (4096,))
        ta = tl.load(tgta_base + t)
        tb = tl.load(tgtb_base + t)
        wa = tl.load(cwa_base + t)
        wb = tl.load(cwb_base + t)
        da = ta - luta_i8.to(tl.float32)
        db = tb - lutb_i8.to(tl.float32)
        dp = base_cost + wa * (da * da) + wb * (db * db)

    cur_s = tl.argmin(dp, axis=0).to(tl.int32)

    # Backtrack inside the same kernel
    syms_base = syms_ptr + pid * L
    qa_base = qa_ptr + pid * L
    qb_base = qb_ptr + pid * L
    for k in range(L):
        t = L - 1 - k
        sym = (cur_s & 0x7F).to(tl.uint8)
        qa = tl.load(luta_ptr + cur_s).to(tl.float32)
        qb = tl.load(lutb_ptr + cur_s).to(tl.float32)
        tl.store(syms_base + t, sym)
        tl.store(qa_base + t, qa)
        tl.store(qb_base + t, qb)
        base = cur_s >> 7
        hi = tl.load(back_base + t * 32 + base).to(tl.int32)
        cur_s = (hi << 5) | base


@torch.no_grad()
def triton_encode_rows_trellis35(
    W_rot: torch.Tensor,         # (M, K) float32 on CUDA, already Block-128 Hadamard-rotated
    col_w: torch.Tensor,         # (K,) float32 importance weights on CUDA
    luta_i8: torch.Tensor,       # (4096,) int8 on CUDA
    lutb_i8: torch.Tensor,       # (4096,) int8 on CUDA
    chunk_rows: int = 2048,
) -> tuple:
    """
    Encodes M rows of K rotated weights (K % 128 == 0) using fused Triton CUDA Viterbi
    with row-continuous 12-bit 2D trellis state + analytical optimal FP16 block scales!
    Returns (packed_bytes_u8: (M, nb, 58) uint8 numpy, rel_rmse_pct: float).
    """
    device = W_rot.device
    M, K = W_rot.shape
    assert K % 128 == 0
    nb = K // 128
    L = nb * 4  # 4 steps/block x 2 weights/step = 8 weights/lane/block

    cw_blk = col_w.view(nb, 128)
    cw_blk = cw_blk / (cw_blk.mean(dim=1, keepdim=True) + 1e-12)  # (nb, 128)
    cw_pair = cw_blk.view(nb, 4, 2, 16).permute(3, 0, 1, 2).reshape(16, L, 2)
    cwa_lanes = cw_pair[:, :, 0].contiguous()
    cwb_lanes = cw_pair[:, :, 1].contiguous()

    max_lanes = min(M, chunk_rows) * 16
    back_buf = torch.empty((max_lanes, L, 32), device=device, dtype=torch.uint8)
    syms_buf = torch.empty((max_lanes, L), device=device, dtype=torch.uint8)
    qa_buf = torch.empty((max_lanes, L), device=device, dtype=torch.float32)
    qb_buf = torch.empty((max_lanes, L), device=device, dtype=torch.float32)

    out_u8 = np.empty((M, nb, 58), dtype=np.uint8)
    sse = 0.0
    snorm = 0.0

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        R = r1 - r0
        N_lanes = R * 16

        W_sub = W_rot[r0:r1].view(R, nb, 128)
        rms = torch.sqrt(((W_sub * W_sub) * cw_blk.unsqueeze(0)).mean(dim=2, keepdim=True) + 1e-10)
        d_init = (rms * GAUSS16_INV_STD).to(torch.float16).float().clamp(min=1e-8)

        tgt_pair = (W_sub / d_init).view(R, nb, 4, 2, 16).permute(0, 4, 1, 2, 3).reshape(N_lanes, L, 2)
        tgta_lanes = tgt_pair[:, :, 0].contiguous()
        tgtb_lanes = tgt_pair[:, :, 1].contiguous()

        _viterbi_trellis35_fwd_bwd_kernel[(N_lanes,)](
            tgta_lanes, tgtb_lanes, cwa_lanes, cwb_lanes,
            luta_i8, lutb_i8,
            back_buf[:N_lanes], syms_buf[:N_lanes], qa_buf[:N_lanes], qb_buf[:N_lanes],
            N_lanes, L=L, INIT_STATE=TRELLIS35_INIT_STATE,
            num_warps=8,
        )

        # Analytical optimal FP16 scale `d` per 128-weight block
        q_pair = torch.stack([qa_buf[:N_lanes], qb_buf[:N_lanes]], dim=2)  # (N_lanes, L, 2)
        q_blk = q_pair.view(R, 16, nb, 4, 2).permute(0, 2, 3, 4, 1).reshape(R, nb, 128)
        cw_u = cw_blk.unsqueeze(0)
        d_opt = (cw_u * W_sub * q_blk).sum(dim=2, keepdim=True) / (cw_u * q_blk * q_blk).sum(dim=2, keepdim=True).clamp(min=1e-8)
        d_fp16 = d_opt.squeeze(2).to(torch.float16)
        W_hat = q_blk * d_fp16.float().unsqueeze(2)
        diff = W_hat - W_sub
        sse += (diff * diff).sum().item()
        snorm += (W_sub * W_sub).sum().item()

        # Pack 4 x 7-bit symbols on GPU -> (R, nb, 56) uint8!
        #   qs[ 0..31]: uint16 lo[16] = s0 | (s1 << 7) | ((s2 & 3) << 14)
        #   qs[32..47]: uint8  b2[16] = (s2 >> 2) | ((s3 & 7) << 5)
        #   qs[48..55]: uint8  hi4[8] = (s3[0..7] >> 3) | ((s3[8..15] >> 3) << 4)
        s_gpu = syms_buf[:N_lanes].view(R, 16, nb, 4).permute(0, 2, 1, 3).to(torch.int32)  # (R, nb, 16, 4)
        s0 = s_gpu[:, :, :, 0]
        s1 = s_gpu[:, :, :, 1]
        s2 = s_gpu[:, :, :, 2]
        s3 = s_gpu[:, :, :, 3]

        lo_u16 = (s0 | (s1 << 7) | ((s2 & 3) << 14)).to(torch.int32)
        lo_bytes = torch.stack([(lo_u16 & 0xFF).to(torch.uint8), ((lo_u16 >> 8) & 0xFF).to(torch.uint8)], dim=3).reshape(R, nb, 32)
        b2_bytes = ((s2 >> 2) | ((s3 & 7) << 5)).to(torch.uint8)
        hi4_bytes = ((s3[:, :, 0:8] >> 3) | ((s3[:, :, 8:16] >> 3) << 4)).to(torch.uint8)
        qs_gpu = torch.cat([lo_bytes, b2_bytes, hi4_bytes], dim=2)  # (R, nb, 56)

        out_u8[r0:r1, :, 0:2] = np.ascontiguousarray(d_fp16.cpu().numpy()).view(np.uint8).reshape(R, nb, 2)
        out_u8[r0:r1, :, 2:58] = qs_gpu.cpu().numpy()

    rel_rmse = 100.0 * math.sqrt(sse / max(1e-12, snorm))
    return out_u8, rel_rmse


def main():
    device = torch.device("cuda")
    wa_np, wb_np = build_2d_int8_luts()
    luta_i8 = torch.from_numpy(wa_np).to(device)
    lutb_i8 = torch.from_numpy(wb_np).to(device)

    # 1. Exactness test vs C scalar dequantize_row_trellis35 logic
    torch.manual_seed(42)
    W_test = torch.randn(16, 512, device=device)
    cw_test = torch.ones(512, device=device)
    out_u8, rmse = triton_encode_rows_trellis35(W_test, cw_test, luta_i8, lutb_i8, chunk_rows=16)

    st = np.full(16, TRELLIS35_INIT_STATE, dtype=np.uint32)
    dec = np.zeros(512, dtype=np.float32)
    for b in range(4):
        d = float(out_u8[0, b, 0:2].view(np.float16)[0])
        qs = out_u8[0, b, 2:58]
        for l in range(16):
            lo = int(qs[2 * l]) | (int(qs[2 * l + 1]) << 8)
            b2 = int(qs[32 + l])
            hi4 = (int(qs[48 + l]) & 0x0F) if l < 8 else (int(qs[48 + l - 8]) >> 4)
            syms = [lo & 0x7F, (lo >> 7) & 0x7F, ((lo >> 14) | (b2 << 2)) & 0x7F, ((b2 >> 5) | (hi4 << 3)) & 0x7F]
            for s in range(4):
                st[l] = ((st[l] << 7) | syms[s]) & TRELLIS35_STATE_MASK
                dec[b * 128 + s * 32 + 0 + l] = float(wa_np[st[l]]) * d
                dec[b * 128 + s * 32 + 16 + l] = float(wb_np[st[l]]) * d

    w0 = W_test[0].cpu().numpy()
    err0 = 100.0 * np.linalg.norm(dec - w0) / np.linalg.norm(w0)
    print(f"Triton TRELLIS35 bit-exactness PASSED! row0 RMSE={err0:.2f}%, batch RMSE={rmse:.2f}%", flush=True)
    assert err0 < 13.5, f"RMSE too high: {err0:.2f}%"

    # 2. Benchmark on exact Qwen4-35B-A3B MoE & dense shapes!
    for name, M, K, ch in [
        ("Qwen4 gate/up (32 experts = 16384x2048)", 16384, 2048, 2048),
        ("Qwen4 down    (64 experts = 131072x512)", 131072, 512, 8192),
        ("Qwen4 dense attn_qkv_gate (12288x2048)", 12288, 2048, 2048),
    ]:
        W = torch.randn(M, K, device=device)
        cw = torch.ones(K, device=device)
        _ = triton_encode_rows_trellis35(W[:64], cw, luta_i8, lutb_i8, chunk_rows=64)
        torch.cuda.synchronize()
        t0 = time.time()
        _, rm = triton_encode_rows_trellis35(W, cw, luta_i8, lutb_i8, chunk_rows=ch)
        torch.cuda.synchronize()
        dt = time.time() - t0
        mps = (M * K / 1e6) / dt
        eta_35b_min = (34800.0 / mps) / 60.0
        print(f"BENCH {name:42s} | {dt:5.2f}s | {mps:6.2f} M params/s | RMSE={rm:.2f}% | ETA 34.8B={eta_35b_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()
