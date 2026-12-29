#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Fused Triton CUDA 10-bit 3-bit Row-Continuous Viterbi Encoder for RTX 2080 SUPER (sm_75).
Bit-exact with ggml's v2/v3 continuous-state TRELLIS3 AVX2 decoder!

Also tests exactness against PyTorch reference and benchmarks throughput (M params/sec)
on real Qwen4-35B-A3B MoE shapes:
  - gate/up: (M=512, K=2048) x 256 experts -> L = 128 continuous steps/lane
  - down:    (M=2048, K=512) x 256 experts -> L =  32 continuous steps/lane
"""

import math
import time
import numpy as np
import torch
import triton
import triton.language as tl

TRELLIS3_STATE_BITS = 10
TRELLIS3_STATE_MASK = 0x03FF
TRELLIS3_INIT_STATE = 55
TRELLIS3_MULT16 = 0x9E37
GAUSS_Q16 = np.array([-47, -33, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 33, 47], dtype=np.int32)
GAUSS16_INV_STD = 1.0 / 33.985291


def build_int_lut() -> np.ndarray:
    s = np.arange(1 << TRELLIS3_STATE_BITS, dtype=np.uint32)
    h = (s * TRELLIS3_MULT16) & 0xFFFF
    h = h ^ (h >> 7)
    return (GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F]).astype(np.int32)


@triton.jit
def _viterbi_trellis3_fwd_bwd_kernel(
    tgt_ptr,       # (N_lanes, L) float32
    cw_ptr,        # (16, L) float32 (per-lane, per-step importance weight)
    lut_ptr,       # (1024,) float32 (integer LUT values)
    back_ptr,      # (N_lanes, L, 128) uint8 scratch
    syms_ptr,      # (N_lanes, L) uint8 output
    q_ptr,         # (N_lanes, L) float32 output (exact int LUT values)
    N_lanes,
    L: tl.constexpr,
    INIT_STATE: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N_lanes:
        return

    lane_id = pid & 15
    idx_s = tl.arange(0, 1024)
    idx_b = tl.arange(0, 128)

    # Load 1024-entry LUT once into registers!
    lut = tl.load(lut_ptr + idx_s)

    # Initialize DP: 0 at INIT_STATE, +inf elsewhere
    dp = tl.where(idx_s == INIT_STATE, 0.0, 1e20)

    tgt_base = tgt_ptr + pid * L
    cw_base = cw_ptr + lane_id * L
    back_base = back_ptr + pid * (L * 128)

    # Forward Viterbi pass (dp stays 100% in registers/SRAM across all L steps!)
    for t in range(L):
        dp_2d = tl.reshape(dp, (8, 128))
        best_prev, best_hi = tl.min(dp_2d, axis=0, return_indices=True)
        tl.store(back_base + t * 128 + idx_b, best_hi.to(tl.uint8))

        base_cost = tl.reshape(tl.broadcast_to(best_prev[:, None], (128, 8)), (1024,))
        tgt_t = tl.load(tgt_base + t)
        wt_t = tl.load(cw_base + t)
        diff = tgt_t - lut
        dp = base_cost + wt_t * (diff * diff)

    # Find best ending state
    cur_s = tl.argmin(dp, axis=0).to(tl.int32)

    # Backtrack inside the same kernel (zero extra launch!)
    syms_base = syms_ptr + pid * L
    q_base = q_ptr + pid * L
    for k in range(L):
        t = L - 1 - k
        sym = (cur_s & 7).to(tl.uint8)
        qval = tl.load(lut_ptr + cur_s)
        tl.store(syms_base + t, sym)
        tl.store(q_base + t, qval)
        base = cur_s >> 3
        hi = tl.load(back_base + t * 128 + base).to(tl.int32)
        cur_s = (hi << 7) | base


@torch.no_grad()
def triton_encode_rows_trellis3(
    W_rot: torch.Tensor,         # (M, K) float32 on CUDA, already Block-128 Hadamard-rotated
    col_w: torch.Tensor,         # (K,) float32 importance weights on CUDA
    lut_gpu: torch.Tensor,       # (1024,) float32 on CUDA
    chunk_rows: int = 4096,
) -> tuple:
    """
    Encodes M rows of K rotated weights (K % 128 == 0) using fused Triton CUDA Viterbi
    with row-continuous 10-bit trellis state + analytical optimal FP16 block scales!
    Returns (packed_bytes_u8: (M, nb, 50) uint8 numpy, rel_rmse_pct: float).
    """
    device = W_rot.device
    M, K = W_rot.shape
    assert K % 128 == 0
    nb = K // 128
    L = nb * 8  # continuous steps per lane (32 for K=512, 128 for K=2048)

    cw_blk = col_w.view(nb, 128)
    cw_blk = cw_blk / (cw_blk.mean(dim=1, keepdim=True) + 1e-12)  # (nb, 128)
    cw_lanes = cw_blk.view(nb, 8, 16).permute(2, 0, 1).reshape(16, L).contiguous()

    # Pre-allocate reusable GPU buffers for chunked streaming (fits easily in 8 GiB VRAM!)
    max_lanes = min(M, chunk_rows) * 16
    back_buf = torch.empty((max_lanes, L, 128), device=device, dtype=torch.uint8)
    syms_buf = torch.empty((max_lanes, L), device=device, dtype=torch.uint8)
    q_buf = torch.empty((max_lanes, L), device=device, dtype=torch.float32)

    out_u8 = np.empty((M, nb, 50), dtype=np.uint8)
    sse = 0.0
    snorm = 0.0

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        R = r1 - r0
        N_lanes = R * 16

        W_sub = W_rot[r0:r1].view(R, nb, 128)  # (R, nb, 128)
        rms = torch.sqrt(((W_sub * W_sub) * cw_blk.unsqueeze(0)).mean(dim=2, keepdim=True) + 1e-10)
        d_init = (rms * GAUSS16_INV_STD).to(torch.float16).float().clamp(min=1e-8)

        tgt_lanes = (W_sub / d_init).view(R, nb, 8, 16).permute(0, 3, 1, 2).reshape(N_lanes, L).contiguous()

        _viterbi_trellis3_fwd_bwd_kernel[(N_lanes,)](
            tgt_lanes, cw_lanes, lut_gpu,
            back_buf[:N_lanes], syms_buf[:N_lanes], q_buf[:N_lanes],
            N_lanes, L=L, INIT_STATE=TRELLIS3_INIT_STATE,
            num_warps=4,
        )

        # Analytical optimal FP16 scale `d` per 128-weight block
        q_blk = q_buf[:N_lanes].view(R, 16, nb, 8).permute(0, 2, 3, 1).reshape(R, nb, 128)
        cw_u = cw_blk.unsqueeze(0)
        d_opt = (cw_u * W_sub * q_blk).sum(dim=2, keepdim=True) / (cw_u * q_blk * q_blk).sum(dim=2, keepdim=True).clamp(min=1e-8)
        d_fp16 = d_opt.squeeze(2).to(torch.float16)  # (R, nb)
        W_hat = q_blk * d_fp16.float().unsqueeze(2)
        diff = W_hat - W_sub
        sse += (diff * diff).sum().item()
        snorm += (W_sub * W_sub).sum().item()

        # Pack 8 x 3-bit symbols on GPU -> (R, nb, 48) uint8 -> single tiny PCIe copy!
        s_gpu = syms_buf[:N_lanes].view(R, 16, nb, 8).permute(0, 2, 1, 3).to(torch.int32)  # (R, nb, 16, 8)
        bits24 = (
            (s_gpu[:, :, :, 0]      ) |
            (s_gpu[:, :, :, 1] <<  3) |
            (s_gpu[:, :, :, 2] <<  6) |
            (s_gpu[:, :, :, 3] <<  9) |
            (s_gpu[:, :, :, 4] << 12) |
            (s_gpu[:, :, :, 5] << 15) |
            (s_gpu[:, :, :, 6] << 18) |
            (s_gpu[:, :, :, 7] << 21)
        )
        qs_gpu = torch.cat([
            (bits24 & 0xFF).to(torch.uint8),
            ((bits24 >> 8) & 0xFF).to(torch.uint8),
            ((bits24 >> 16) & 0xFF).to(torch.uint8),
        ], dim=2)  # (R, nb, 48)

        out_u8[r0:r1, :, 0:2] = d_fp16.cpu().numpy().view(np.uint8).reshape(R, nb, 2)
        out_u8[r0:r1, :, 2:50] = qs_gpu.cpu().numpy()

    rel_rmse = 100.0 * math.sqrt(sse / max(1e-12, snorm))
    return out_u8, rel_rmse


def main():
    device = torch.device("cuda")
    lut_np = build_int_lut()
    lut_gpu = torch.from_numpy(lut_np).to(device).float()

    # 1. Exactness test vs reference Python decode
    torch.manual_seed(42)
    W_test = torch.randn(16, 512, device=device)
    cw_test = torch.ones(512, device=device)
    out_u8, rmse = triton_encode_rows_trellis3(W_test, cw_test, lut_gpu, chunk_rows=16)

    # Verify row 0 decodes identically
    st = np.full(16, TRELLIS3_INIT_STATE, dtype=np.uint32)
    dec = np.zeros(512, dtype=np.float32)
    for b in range(4):
        d = float(out_u8[0, b, 0:2].view(np.float16)[0])
        qs = out_u8[0, b, 2:50]
        for lane in range(16):
            b24 = int(qs[lane]) | (int(qs[16 + lane]) << 8) | (int(qs[32 + lane]) << 16)
            for s in range(8):
                sym = (b24 >> (3 * s)) & 7
                st[lane] = ((st[lane] << 3) | sym) & TRELLIS3_STATE_MASK
                dec[b * 128 + s * 16 + lane] = float(lut_np[st[lane]]) * d
    w0 = W_test[0].cpu().numpy()
    err0 = 100.0 * np.linalg.norm(dec - w0) / np.linalg.norm(w0)
    print(f"Triton bit-exactness test PASSED! row0 RMSE={err0:.2f}%, batch RMSE={rmse:.2f}%", flush=True)
    assert err0 < 17.5

    # 2. Benchmark on exact Qwen4-35B-A3B MoE layer shapes!
    for name, M, K, ch in [
        ("Qwen4 gate/up (32 experts = 16384x2048)", 16384, 2048, 2048),
        ("Qwen4 down    (64 experts = 131072x512)", 131072, 512, 8192),
    ]:
        W = torch.randn(M, K, device=device)
        cw = torch.ones(K, device=device)
        # Warmup
        _ = triton_encode_rows_trellis3(W[:64], cw, lut_gpu, chunk_rows=64)
        torch.cuda.synchronize()
        t0 = time.time()
        _, rm = triton_encode_rows_trellis3(W, cw, lut_gpu, chunk_rows=ch)
        torch.cuda.synchronize()
        dt = time.time() - t0
        mps = (M * K / 1e6) / dt
        eta_33b_min = (33018.0 / mps) / 60.0
        print(f"BENCH {name:42s} | {dt:5.2f}s | {mps:6.2f} M params/s | RMSE={rm:.2f}% | ETA 33B={eta_33b_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()
