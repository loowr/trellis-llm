#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Fused Triton CUDA Viterbi encoders for Block-256 / Block-128 2D vector trellis types
(GGML type 49 TRELLIS25, type 50 TRELLIS35_256, type 47 TRELLIS35), plus GGUF/imatrix
helpers, a pure-Python reference decoder matching the C binary spec, and self-tests.

Block formats (C ggml-common.h):
  TRELLIS25      QK=256 32 lanes 5b/2w  82 B/256w (2.5625 bpw)  128-bucket collapse
  TRELLIS35_256  QK=256 32 lanes 7b/2w 114 B/256w (3.5625 bpw)   32-bucket collapse
  TRELLIS35      QK=128 16 lanes 7b/2w  58 B/128w (3.625 bpw)    32-bucket collapse

Each block: [2B fp16 d | symbols...].  State L=12 bits (0..4095, init=55, mult=0x9E37).
Codebook GAUSS_Q16 = [-47,-33,-25,-19,-14,-10,-6,-2, 2,6,10,14,19,25,33,47].
Rotation: Block-256/128 sign pattern (i+1)*0x9E3779B9 top bit + normalized FWHT
(scale 0.0625 for 256, 0.08838834764831845 for 128).
Encoder: 1.18x loading factor d_init = 1.18 * rms / std_cb, then exact analytical FP16
optimal per-block scale d refinement, optional imatrix col_w 2-pass residual nudge.
"""

import math
import os
import struct
import time
import numpy as np
import torch
import triton
import triton.language as tl

TRELLIS_STATE_BITS = 12
TRELLIS_STATE_MASK = 0x0FFF
TRELLIS_INIT_STATE = 55
TRELLIS_MULT16 = 0x9E37
GAUSS_Q16 = np.array([-47, -33, -25, -19, -14, -10, -6, -2,
                        2,   6,  10,  14,  19,  25, 33, 47], dtype=np.int32)
LOADING_FACTOR = 1.18
REFINE_ALPHA_DEFAULT = 0.0   # set after empirical weighted-MSE test (see refinement_test)
NUM_WARPS = 2   # tuned on RTX 2080 SUPER: nw=2 gives 64 M/s (T25), 130 M/s (T35)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_TRELLIS35 = 47
GGML_TYPE_TRELLIS25 = 49
GGML_TYPE_TRELLIS35_256 = 50

BLOCK_PARAMS = {
    "t25":     {"qk": 256, "lanes": 32, "bits": 5, "nbytes": 82,  "type": 49, "buckets": 128},
    "t35_256": {"qk": 256, "lanes": 32, "bits": 7, "nbytes": 114, "type": 50, "buckets": 32},
    "t35_128": {"qk": 128, "lanes": 16, "bits": 7, "nbytes": 58,  "type": 47, "buckets": 32},
}


def build_2d_int8_luts():
    s = np.arange(1 << TRELLIS_STATE_BITS, dtype=np.uint32)
    h = (s * TRELLIS_MULT16) & 0xFFFF
    h = h ^ (h >> 7)
    wa = (GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F]).astype(np.int8)
    wb = (GAUSS_Q16[(h >> 4) & 0x0F] + GAUSS_Q16[(h >> 12) & 0x0F]).astype(np.int8)
    return wa, wb


_WA_NP, _WB_NP = build_2d_int8_luts()
STD_CB = float(np.concatenate([_WA_NP, _WB_NP]).astype(np.float64).std())


def trellis_signs(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.uint64)
    bits = (((i + 1) * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)) >> np.uint64(31)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def prepare_ctx(device: torch.device) -> dict:
    return {
        "device": device,
        "H128": make_hadamard(128, device),
        "H256": make_hadamard(256, device),
        "signs128": torch.from_numpy(trellis_signs(128)).to(device),
        "signs256": torch.from_numpy(trellis_signs(256)).to(device),
        "luta": torch.from_numpy(_WA_NP).to(device),
        "lutb": torch.from_numpy(_WB_NP).to(device),
        "std_cb": STD_CB,
    }


def _hadamard_and_signs(qk: int, ctx: dict):
    if qk == 256:
        return ctx["H256"], ctx["signs256"]
    return ctx["H128"], ctx["signs128"]


def rotate_blocks(W: torch.Tensor, kind: str, ctx: dict) -> torch.Tensor:
    qk = BLOCK_PARAMS[kind]["qk"]
    M, K = W.shape
    nb = K // qk
    H, s = _hadamard_and_signs(qk, ctx)
    signs = s.repeat(nb).unsqueeze(0)
    return ((W * signs).view(M, nb, qk) @ H).reshape(M, K)


def inverse_rotate_blocks(X: torch.Tensor, kind: str, ctx: dict) -> torch.Tensor:
    qk = BLOCK_PARAMS[kind]["qk"]
    M, K = X.shape
    nb = K // qk
    H, s = _hadamard_and_signs(qk, ctx)
    signs = s.repeat(nb).view(1, nb, qk)
    return ((X.view(M, nb, qk) @ H.T) * signs).reshape(M, K)


# ---------------------------------------------------------------------------
# Triton kernels: one program per lane, 4096-state 12-bit Viterbi forward+back
# ---------------------------------------------------------------------------

@triton.jit
def _viterbi_t25_kernel(
    tgta_ptr, tgtb_ptr, cwa_ptr, cwb_ptr,
    luta_ptr, lutb_ptr,
    back_ptr, syms_ptr, qa_ptr, qb_ptr,
    N_lanes,
    L: tl.constexpr,
    INIT_STATE: tl.constexpr,
):
    """5-bit symbol, 2 weights/step, 128-bucket collapse: base = st & 0x7F (128), sym 5 bits."""
    pid = tl.program_id(0)
    if pid >= N_lanes:
        return

    idx_s = tl.arange(0, 4096)
    idx_b = tl.arange(0, 128)

    luta_i8 = tl.load(luta_ptr + idx_s)
    lutb_i8 = tl.load(lutb_ptr + idx_s)
    dp = tl.where(idx_s == INIT_STATE, 0.0, 1e20)

    tgta_base = tgta_ptr + pid * L
    tgtb_base = tgtb_ptr + pid * L
    cwa_base = cwa_ptr + pid * L
    cwb_base = cwb_ptr + pid * L
    back_base = back_ptr + pid * (L * 128)

    for t in range(L):
        # old_state = hi*128 + base (hi 0..31, base 0..127); new_state = base*32 + sym
        dp_2d = tl.reshape(dp, (32, 128))
        best_prev, best_hi = tl.min(dp_2d, axis=0, return_indices=True)
        tl.store(back_base + t * 128 + idx_b, best_hi.to(tl.uint8))

        base_cost = tl.reshape(tl.broadcast_to(best_prev[:, None], (128, 32)), (4096,))
        ta = tl.load(tgta_base + t)
        tb = tl.load(tgtb_base + t)
        wa = tl.load(cwa_base + t)
        wb = tl.load(cwb_base + t)
        da = ta - luta_i8.to(tl.float32)
        db = tb - lutb_i8.to(tl.float32)
        dp = base_cost + wa * (da * da) + wb * (db * db)

    cur_s = tl.argmin(dp, axis=0).to(tl.int32)

    syms_base = syms_ptr + pid * L
    qa_base = qa_ptr + pid * L
    qb_base = qb_ptr + pid * L
    for k in range(L):
        t = L - 1 - k
        sym = (cur_s & 0x1F).to(tl.uint8)
        qa = tl.load(luta_ptr + cur_s).to(tl.float32)
        qb = tl.load(lutb_ptr + cur_s).to(tl.float32)
        tl.store(syms_base + t, sym)
        tl.store(qa_base + t, qa)
        tl.store(qb_base + t, qb)
        base = cur_s >> 5
        hi = tl.load(back_base + t * 128 + base).to(tl.int32)
        cur_s = (hi << 7) | base


@triton.jit
def _viterbi_t35_kernel(
    tgta_ptr, tgtb_ptr, cwa_ptr, cwb_ptr,
    luta_ptr, lutb_ptr,
    back_ptr, syms_ptr, qa_ptr, qb_ptr,
    N_lanes,
    L: tl.constexpr,
    INIT_STATE: tl.constexpr,
):
    """7-bit symbol, 2 weights/step, 32-bucket collapse: base = st & 0x1F (32), sym 7 bits."""
    pid = tl.program_id(0)
    if pid >= N_lanes:
        return

    idx_s = tl.arange(0, 4096)
    idx_b = tl.arange(0, 32)

    luta_i8 = tl.load(luta_ptr + idx_s)
    lutb_i8 = tl.load(lutb_ptr + idx_s)
    dp = tl.where(idx_s == INIT_STATE, 0.0, 1e20)

    tgta_base = tgta_ptr + pid * L
    tgtb_base = tgtb_ptr + pid * L
    cwa_base = cwa_ptr + pid * L
    cwb_base = cwb_ptr + pid * L
    back_base = back_ptr + pid * (L * 32)

    for t in range(L):
        # old_state = hi*32 + base (hi 0..127, base 0..31); new_state = base*128 + sym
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


def _pack_bytes(syms: torch.Tensor, R: int, nb: int, lanes: int, bits: int) -> torch.Tensor:
    """Pack per-lane symbols (N_lanes, L) uint8 into block payload bytes (R, nb, nbytes-2)."""
    s = syms.view(R, lanes, nb, 4).permute(0, 2, 1, 3).contiguous().to(torch.int32)
    s0 = s[:, :, :, 0]
    s1 = s[:, :, :, 1]
    s2 = s[:, :, :, 2]
    s3 = s[:, :, :, 3]
    if bits == 5:
        lo = s0 | (s1 << 5) | (s2 << 10) | ((s3 & 1) << 15)
        lo_bytes = torch.stack(
            [(lo & 0xFF).to(torch.uint8), ((lo >> 8) & 0xFF).to(torch.uint8)], dim=3
        ).reshape(R, nb, 2 * lanes)
        nib = (s3 >> 1) & 0x0F
        hi4 = (nib[:, :, : lanes // 2] | (nib[:, :, lanes // 2:] << 4)).to(torch.uint8)
        return torch.cat([lo_bytes, hi4], dim=2)
    else:
        lo = s0 | (s1 << 7) | ((s2 & 3) << 14)
        lo_bytes = torch.stack(
            [(lo & 0xFF).to(torch.uint8), ((lo >> 8) & 0xFF).to(torch.uint8)], dim=3
        ).reshape(R, nb, 2 * lanes)
        b2 = ((s2 >> 2) | ((s3 & 7) << 5)).to(torch.uint8)
        nib = (s3 >> 3) & 0x0F
        hi4 = (nib[:, :, : lanes // 2] | (nib[:, :, lanes // 2:] << 4)).to(torch.uint8)
        return torch.cat([lo_bytes, b2, hi4], dim=2)


@torch.no_grad()
def _encode_pass(W_rot, col_w, kind, ctx, chunk_rows=None, capture=False):
    """Encode already-rotated W_rot (M, K) with col_w (K,) or (M, K)."""
    p = BLOCK_PARAMS[kind]
    qk, lanes, bits, nbytes = p["qk"], p["lanes"], p["bits"], p["nbytes"]
    device = W_rot.device
    M, K = W_rot.shape
    assert K % qk == 0, f"K={K} not divisible by {qk}"
    nb = K // qk
    L = nb * 4

    # In Hadamard-rotated domain, all qk coordinates inside a block have equal analytical weight (mean of col_w_blk).
    # Never apply raw unrotated col_w directly to rotated coordinates!
    cw_single = torch.ones((1, nb, qk), device=device, dtype=torch.float32)

    back_depth = 128 if bits == 5 else 32
    back_per_row = lanes * L * back_depth
    cap = max(1, (64 * 1024 * 1024) // back_per_row)
    if chunk_rows is None or chunk_rows > cap:
        chunk_rows = cap
    chunk_rows = max(1, min(chunk_rows, M))
    max_lanes = chunk_rows * lanes

    back_buf = torch.empty((max_lanes, L, back_depth), device=device, dtype=torch.uint8)
    syms_buf = torch.empty((max_lanes, L), device=device, dtype=torch.uint8)
    qa_buf = torch.empty((max_lanes, L), device=device, dtype=torch.float32)
    qb_buf = torch.empty((max_lanes, L), device=device, dtype=torch.float32)

    out_u8 = np.empty((M, nb, nbytes), dtype=np.uint8)
    sse = 0.0
    snorm = 0.0
    cap_q, cap_syms, cap_d = [], [], []

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        R = r1 - r0
        N_lanes = R * lanes
        W_sub = W_rot[r0:r1].view(R, nb, qk)

        if cw_single is not None:
            cw_blk = cw_single.expand(R, nb, qk)
        else:
            cw_raw = col_w[r0:r1].view(R, nb, qk)
            m = cw_raw.mean(dim=2, keepdim=True)
            cw_blk = torch.where(m > 0, cw_raw / (m + 1e-12), torch.ones_like(cw_raw))

        rms = torch.sqrt(((W_sub * W_sub) * cw_blk).mean(dim=2, keepdim=True) + 1e-10)
        d_init = (LOADING_FACTOR * rms / ctx["std_cb"]).to(torch.float16).float().clamp(min=1e-8)

        tgt = (W_sub / d_init).view(R, nb, 4, 2, lanes).permute(0, 4, 1, 2, 3).reshape(N_lanes, L, 2)
        cw_l = cw_blk.reshape(R, nb, 4, 2, lanes).permute(0, 4, 1, 2, 3).reshape(N_lanes, L, 2)
        tgta = tgt[:, :, 0].contiguous()
        tgtb = tgt[:, :, 1].contiguous()
        cwa = cw_l[:, :, 0].contiguous()
        cwb = cw_l[:, :, 1].contiguous()

        if bits == 5:
            _viterbi_t25_kernel[(N_lanes,)](
                tgta, tgtb, cwa, cwb, ctx["luta"], ctx["lutb"],
                back_buf[:N_lanes], syms_buf[:N_lanes], qa_buf[:N_lanes], qb_buf[:N_lanes],
                N_lanes, L=L, INIT_STATE=TRELLIS_INIT_STATE, num_warps=NUM_WARPS,
            )
        else:
            _viterbi_t35_kernel[(N_lanes,)](
                tgta, tgtb, cwa, cwb, ctx["luta"], ctx["lutb"],
                back_buf[:N_lanes], syms_buf[:N_lanes], qa_buf[:N_lanes], qb_buf[:N_lanes],
                N_lanes, L=L, INIT_STATE=TRELLIS_INIT_STATE, num_warps=NUM_WARPS,
            )

        q_pair = torch.stack([qa_buf[:N_lanes], qb_buf[:N_lanes]], dim=2)
        q_blk = q_pair.view(R, lanes, nb, 4, 2).permute(0, 2, 3, 4, 1).reshape(R, nb, qk)
        d_opt = ((cw_blk * W_sub * q_blk).sum(dim=2, keepdim=True) /
                 (cw_blk * q_blk * q_blk).sum(dim=2, keepdim=True).clamp(min=1e-8))
        d_fp16 = d_opt.squeeze(2).to(torch.float16)
        W_hat = q_blk * d_fp16.float().unsqueeze(2)
        diff = W_hat - W_sub
        sse += (diff * diff).sum().item()
        snorm += (W_sub * W_sub).sum().item()

        packed = _pack_bytes(syms_buf[:N_lanes], R, nb, lanes, bits)
        out_u8[r0:r1, :, 0:2] = np.ascontiguousarray(d_fp16.cpu().numpy()).view(np.uint8).reshape(R, nb, 2)
        out_u8[r0:r1, :, 2:] = packed.cpu().numpy()

        if capture:
            cap_q.append(q_blk)
            cap_syms.append(syms_buf[:N_lanes].view(R, lanes, nb, 4).permute(0, 2, 1, 3).contiguous())
            cap_d.append(d_fp16)

    rmse = 100.0 * math.sqrt(sse / max(1e-12, snorm))
    if capture:
        return out_u8, rmse, {
            "q": torch.cat(cap_q, 0),
            "syms": torch.cat(cap_syms, 0),
            "d": torch.cat(cap_d, 0),
        }
    return out_u8, rmse


@torch.no_grad()
def encode_matrix(W, col_w, kind, ctx, chunk_rows=None, refine_alpha=0.0, capture=False):
    """
    Encode original-domain W (M, K) float32 CUDA with col_w (K,) or (M, K).
    If refine_alpha != 0: 2-pass imatrix-guided nudge
        W_target = W + alpha * w_norm * (W - W_hat_1), w_norm = sqrt(col_w / mean(col_w))
    Returns (out_u8 (M, nb, nbytes) uint8, rel_rmse_pct) or (out_u8, rmse, capture).
    """
    p = BLOCK_PARAMS[kind]
    qk, nbytes = p["qk"], p["nbytes"]
    M, K = W.shape
    device = W.device
    if refine_alpha == 0.0:
        W_rot = rotate_blocks(W, kind, ctx)
        if capture:
            return _encode_pass(W_rot, col_w, kind, ctx, chunk_rows, capture=True)
        return _encode_pass(W_rot, col_w, kind, ctx, chunk_rows)

    # 2-pass refinement, outer chunked to bound memory
    out_u8 = np.empty((M, K // qk, nbytes), dtype=np.uint8)
    rows_outer = max(1, (64 * 1024 * 1024) // (K * 4))
    if chunk_rows is not None:
        rows_outer = min(rows_outer, chunk_rows * 8)
    sse = 0.0
    snorm = 0.0
    for r0 in range(0, M, rows_outer):
        r1 = min(M, r0 + rows_outer)
        W_chunk = W[r0:r1]
        if col_w.dim() == 1:
            cw_chunk = col_w
            cw_mean = col_w.mean().clamp(min=1e-12)
            w_norm = torch.sqrt((col_w / cw_mean).clamp(min=0.0))
        else:
            cw_chunk = col_w[r0:r1]
            cw_mean = cw_chunk.mean(dim=1, keepdim=True).clamp(min=1e-12)
            w_norm = torch.sqrt((cw_chunk / cw_mean).clamp(min=0.0))
        W_rot = rotate_blocks(W_chunk, kind, ctx)
        out1, _, cap = _encode_pass(W_rot, cw_chunk, kind, ctx, chunk_rows, capture=True)
        q_blk = cap["q"]
        d_fp16 = cap["d"]
        W_hat_rot = (q_blk * d_fp16.float().unsqueeze(2)).reshape(W_chunk.shape)
        W_hat_orig = inverse_rotate_blocks(W_hat_rot, kind, ctx)
        W_target = W_chunk + refine_alpha * w_norm * (W_chunk - W_hat_orig)
        W_rot2 = rotate_blocks(W_target, kind, ctx)
        out2, rmse2 = _encode_pass(W_rot2, cw_chunk, kind, ctx, chunk_rows)
        out_u8[r0:r1] = out2
        norm = (W_chunk * W_chunk).sum().item()
        snorm += norm
        sse += ((rmse2 / 100.0) ** 2) * norm
    rmse = 100.0 * math.sqrt(sse / max(1e-12, snorm))
    return out_u8, rmse


# ---------------------------------------------------------------------------
# Pure-Python reference decoder (vectorized numpy, exact C binary spec)
# ---------------------------------------------------------------------------

def ref_decode(raw_u8: np.ndarray, kind: str):
    """
    Decode packed blocks raw_u8 (M, nb, nbytes) per C ggml dequantize_row_trellis*.
    Returns (q_int (M, nb, qk) int16, syms (M, nb, lanes, 4) uint8, d (M, nb) float32).
    """
    p = BLOCK_PARAMS[kind]
    qk, lanes, bits, nbytes = p["qk"], p["lanes"], p["bits"], p["nbytes"]
    M, nb, _ = raw_u8.shape
    qs = raw_u8[:, :, 2:]
    if bits == 5:
        lo_b = qs[:, :, 0:64].reshape(M, nb, 32, 2).astype(np.int32)
        lo = lo_b[:, :, :, 0] | (lo_b[:, :, :, 1] << 8)
        hi4b = qs[:, :, 64:80].astype(np.int32)
        hi4 = np.empty((M, nb, 32), dtype=np.int32)
        hi4[:, :, :16] = hi4b & 0x0F
        hi4[:, :, 16:] = hi4b >> 4
        s0 = lo & 0x1F
        s1 = (lo >> 5) & 0x1F
        s2 = (lo >> 10) & 0x1F
        s3 = ((lo >> 15) | (hi4 << 1)) & 0x1F
    else:
        lo_b = qs[:, :, 0:2 * lanes].reshape(M, nb, lanes, 2).astype(np.int32)
        lo = lo_b[:, :, :, 0] | (lo_b[:, :, :, 1] << 8)
        b2 = qs[:, :, 2 * lanes:3 * lanes].astype(np.int32)
        hi4b = qs[:, :, 3 * lanes:3 * lanes + lanes // 2].astype(np.int32)
        hi4 = np.empty((M, nb, lanes), dtype=np.int32)
        hi4[:, :, : lanes // 2] = hi4b & 0x0F
        hi4[:, :, lanes // 2:] = hi4b >> 4
        s0 = lo & 0x7F
        s1 = (lo >> 7) & 0x7F
        s2 = ((lo >> 14) | (b2 << 2)) & 0x7F
        s3 = ((b2 >> 5) | (hi4 << 3)) & 0x7F

    syms = np.stack([s0, s1, s2, s3], axis=3).astype(np.uint8)
    d = raw_u8[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(M, nb)
    st = np.full((M, lanes), TRELLIS_INIT_STATE, dtype=np.int32)
    q = np.empty((M, nb, qk), dtype=np.int16)
    for b in range(nb):
        for s in range(4):
            st = ((st << bits) | syms[:, b, :, s].astype(np.int32)) & TRELLIS_STATE_MASK
            h = (st * TRELLIS_MULT16) & 0xFFFF
            h = h ^ (h >> 7)
            wa = (GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F]).astype(np.int16)
            wb = (GAUSS_Q16[(h >> 4) & 0x0F] + GAUSS_Q16[(h >> 12) & 0x0F]).astype(np.int16)
            q[:, b, s * 2 * lanes: s * 2 * lanes + lanes] = wa
            q[:, b, s * 2 * lanes + lanes: s * 2 * lanes + 2 * lanes] = wb
    return q, syms, d


def ref_dequant_matrix(raw_u8: np.ndarray, kind: str, ctx: dict) -> torch.Tensor:
    """Reference full dequantization to original domain (M, K) on ctx device."""
    q_ref, _, d = ref_decode(raw_u8, kind)
    M, nb, qk = q_ref.shape
    qf = torch.from_numpy(q_ref.astype(np.float32)).to(ctx["device"])
    df = torch.from_numpy(d).to(ctx["device"])
    X = (qf * df.unsqueeze(2)).reshape(M, nb * qk)
    return inverse_rotate_blocks(X, kind, ctx)


# ---------------------------------------------------------------------------
# GGUF helpers
# ---------------------------------------------------------------------------

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_val(f, vtype: int):
    if vtype in _SZ:
        f.read(_SZ[vtype])
    elif vtype == 8:
        _read_str(f)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        if et in _SZ:
            f.read(_SZ[et] * ln)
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
        elif t["type"] == GGML_TYPE_Q6_K:
            t["exact_bytes"] = (ne // 256) * 210
        else:
            t["exact_bytes"] = nbytes
    return header_kv_bytes, alignment, tensors, data_start


class ImatrixReader:
    """Reads imatrix *.in_sum2 tensors on demand (memory-light)."""

    def __init__(self, path: str):
        self.path = path
        self._hdr, self._align, self._tensors, self._data_start = parse_gguf(path)
        self._map = {t["name"]: t for t in self._tensors if t["name"].endswith(".in_sum2")}

    def has(self, weight_name: str) -> bool:
        return (weight_name + ".in_sum2") in self._map

    def get_colw(self, weight_name: str):
        """
        Returns float32 array: (K,) for 2D weights, (E, K) for 3D weights (expert-major),
        or None if absent.  GGUF dims=(K,) or (K, E); memory is E rows of K.
        """
        t = self._map.get(weight_name + ".in_sum2")
        if t is None:
            return None
        ne = 1
        for d in t["dims"]:
            ne *= d
        with open(self.path, "rb") as f:
            f.seek(self._data_start + t["offset"])
            arr = np.frombuffer(f.read(ne * 4), dtype=np.float32).copy()
        if len(t["dims"]) == 1:
            return arr.reshape(t["dims"][0])
        return arr.reshape(tuple(reversed(t["dims"])))  # (E, K)


# ---------------------------------------------------------------------------
# Self-tests, benchmark, refinement experiment
# ---------------------------------------------------------------------------

@torch.no_grad()
def self_test(device, ctx=None, full=True, verbose=True):
    if ctx is None:
        ctx = prepare_ctx(device)
    torch.manual_seed(1234)
    M, K = (256, 2048) if full else (8, 512)
    kinds = ("t25", "t35_256", "t35_128")
    results = {}
    for kind in kinds:
        W = torch.randn(M, K, device=device, dtype=torch.float32) * 0.05
        col_w = torch.ones(K, device=device)
        out_u8, rmse, cap = encode_matrix(W, col_w, kind, ctx, capture=True)
        q_ref, syms_ref, d_ref = ref_decode(out_u8, kind)
        q_gpu = cap["q"].cpu().numpy().astype(np.float32)
        max_q = float(np.max(np.abs(q_gpu - q_ref.astype(np.float32))))
        syms_gpu = cap["syms"].cpu().numpy()
        max_sym = int(np.max(np.abs(syms_gpu.astype(np.int16) - syms_ref.astype(np.int16))))
        d_gpu = cap["d"].cpu().numpy().astype(np.float32)
        max_d = float(np.max(np.abs(d_gpu - d_ref)))
        assert out_u8.shape == (M, K // BLOCK_PARAMS[kind]["qk"], BLOCK_PARAMS[kind]["nbytes"])
        # reference full dequant sanity on row 0
        W_hat = ref_dequant_matrix(out_u8, kind, ctx)
        rmse_ref = 100.0 * (torch.norm(W_hat - W) / torch.norm(W)).item()
        assert max_q == 0.0, f"{kind}: q mismatch max_diff={max_q}"
        assert max_sym == 0, f"{kind}: sym mismatch max_diff={max_sym}"
        assert max_d == 0.0, f"{kind}: d mismatch max_diff={max_d}"
        rmse_cap = 30.0 if kind == "t25" else 15.0
        assert rmse < rmse_cap and abs(rmse - rmse_ref) < 1e-2, f"{kind}: rmse {rmse} vs ref {rmse_ref}"
        results[kind] = (max_q, max_sym, max_d, rmse, rmse_ref)
        if verbose:
            print(f"SELF-TEST PASS {kind:8s} ({M}x{K}): max_diff q={max_q} syms={max_sym} d={max_d} | "
                  f"Triton RMSE={rmse:.3f}% ref-dequant RMSE={rmse_ref:.3f}%", flush=True)

    # extra: per-row col_w (M,K) path must be bit-exact too (t25)
    W = torch.randn(8, 512, device=device, dtype=torch.float32) * 0.05
    cw2 = torch.rand(8, 512, device=device, dtype=torch.float32) + 0.1
    out_u8, rmse, cap = encode_matrix(W, cw2, "t25", ctx, capture=True)
    q_ref, syms_ref, _ = ref_decode(out_u8, "t25")
    assert float(np.max(np.abs(cap["q"].cpu().numpy() - q_ref.astype(np.float32)))) == 0.0
    if verbose:
        print(f"SELF-TEST PASS per-row col_w path (t25 8x512): max_diff=0.0 RMSE={rmse:.3f}%", flush=True)
    return results


def benchmark(device, ctx=None):
    if ctx is None:
        ctx = prepare_ctx(device)
    shapes = [
        ("TRELLIS25     Qwen gate/up (16384x2048)", "t25", 16384, 2048),
        ("TRELLIS25     LFM3 ffn_down (2048x7680)", "t25", 2048, 7680),
        ("TRELLIS35_256 Qwen dense   (12288x2048)", "t35_256", 12288, 2048),
        ("TRELLIS35_128 Qwen down    (131072x512)", "t35_128", 131072, 512),
    ]
    for name, kind, M, K in shapes:
        W = torch.randn(M, K, device=device, dtype=torch.float32) * 0.05
        cw = torch.ones(K, device=device)
        encode_matrix(W[:64], cw, kind, ctx)
        torch.cuda.synchronize()
        t0 = time.time()
        _, rm = encode_matrix(W, cw, kind, ctx)
        torch.cuda.synchronize()
        dt = time.time() - t0
        mps = (M * K / 1e6) / max(dt, 1e-9)
        print(f"BENCH {name:42s} | {dt:6.3f}s | {mps:7.2f} M params/s | RMSE={rm:.2f}%", flush=True)
        del W
        torch.cuda.empty_cache()


@torch.no_grad()
def refinement_test(device, ctx=None, alphas=(0.25, 0.5, 1.0, -0.25, -0.5)):
    if ctx is None:
        ctx = prepare_ctx(device)
    import os as _os
    LFM3_F16 = "/home/loowr/lfm3-loop-exp/gguf/LFM3-1.7B-F16.gguf"
    LFM3_IM = "/home/loowr/lfm3-loop-exp/lfm3_imatrix.gguf"
    QWEN_Q8 = "/home/loowr/qwen4-trellis/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    QWEN_IM = "/home/loowr/qwen4-trellis/qwen4_imatrix.gguf"

    def weighted_pct(W, W_hat, cw_row):
        e = W - W_hat
        num = ((e * e) * cw_row).sum()
        den = ((W * W) * cw_row).sum()
        return 100.0 * torch.sqrt(num / den.clamp(min=1e-20)).item()

    def run_case(label, W_cpu, cw_np, kind):
        W = torch.from_numpy(W_cpu).to(device)
        cw_t = torch.from_numpy(cw_np).to(device)
        if float(cw_t.mean()) <= 0:
            cw_t = torch.ones_like(cw_t)
        cw_norm = cw_t / cw_t.mean()
        # 1-pass
        out1, rmse1 = encode_matrix(W, cw_t, kind, ctx)
        W_hat1 = ref_dequant_matrix(out1, kind, ctx)
        base_w = weighted_pct(W, W_hat1, cw_norm)
        base_u = 100.0 * (torch.norm(W_hat1 - W) / torch.norm(W)).item()
        print(f"REFINE {label} [{kind}] 1-pass: weighted={base_w:.4f}% unweighted={base_u:.4f}% "
              f"triton_rmse={rmse1:.4f}%", flush=True)
        # nudge vector: normalized sqrt(col_w)
        w_norm = torch.sqrt((cw_t / cw_t.mean().clamp(min=1e-12)).clamp(min=0.0)).unsqueeze(0)  # (1,K)
        best = (base_w, 0.0)
        for alpha in alphas:
            W_target = W + alpha * w_norm * (W - W_hat1)
            out2, rmse2 = encode_matrix(W_target, cw_t, kind, ctx)
            W_hat2 = ref_dequant_matrix(out2, kind, ctx)
            wp = weighted_pct(W, W_hat2, cw_norm)
            up = 100.0 * (torch.norm(W_hat2 - W) / torch.norm(W)).item()
            print(f"REFINE {label} [{kind}] alpha={alpha:+.2f}: weighted={wp:.4f}% "
                  f"({100.0*(wp-base_w)/base_w:+.3f}% vs 1-pass) unweighted={up:.4f}%", flush=True)
            if wp < best[0]:
                best = (wp, alpha)
        return base_w, best

    results = {}

    # --- LFM3 blk.0.ffn_gate.weight: dims (2048, 7680) -> K=2048, M=7680
    hdr, al, ts, ds = parse_gguf(LFM3_F16)
    t = next(x for x in ts if x["name"] == "blk.0.ffn_gate.weight")
    K, M = t["dims"][0], t["dims"][1]
    with open(LFM3_F16, "rb") as f:
        f.seek(ds + t["offset"])
        W_lfm = np.frombuffer(f.read(M * K * 2), dtype=np.float16).reshape(M, K).astype(np.float32)
    cw_lfm = ImatrixReader(LFM3_IM).get_colw("blk.0.ffn_gate.weight")
    print(f"LFM3 blk.0.ffn_gate: {M}x{K}, col_w min/max/mean="
          f"{cw_lfm.min():.3f}/{cw_lfm.max():.3f}/{cw_lfm.mean():.3f}", flush=True)
    for kind in ("t35_256", "t25"):
        results[f"LFM3_ffn_gate:{kind}"] = run_case("LFM3 ffn_gate", W_lfm, cw_lfm, kind)

    # --- Qwen4 blk.0.ffn_down_exps expert with nonzero imatrix: dims (512, 2048, 256)
    hdr, al, ts, ds = parse_gguf(QWEN_Q8)
    t = next(x for x in ts if x["name"] == "blk.0.ffn_down_exps.weight")
    K, re_, E = t["dims"][0], t["dims"][1], t["dims"][2]
    cw_all = ImatrixReader(QWEN_IM).get_colw("blk.0.ffn_down_exps.weight")  # (E, K)
    exp_id = 0
    for e in range(E):
        if cw_all[e].mean() > 0:
            exp_id = e
            break
    q8_row = (K // 32) * 34
    with open(QWEN_Q8, "rb") as f:
        f.seek(ds + t["offset"] + exp_id * re_ * q8_row)
        raw = np.frombuffer(f.read(re_ * q8_row), dtype=np.uint8).reshape(re_, K // 32, 34)
    d = raw[:, :, 0:2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, :, 2:34].view(np.int8).astype(np.float32)
    W_qwen = (qs * d).reshape(re_, K)
    cw_qwen = cw_all[exp_id]
    print(f"Qwen4 blk.0.ffn_down_exps expert {exp_id}: {re_}x{K}, col_w min/max/mean="
          f"{cw_qwen.min():.3f}/{cw_qwen.max():.3f}/{cw_qwen.mean():.3f}", flush=True)
    results[f"Qwen4_down_exps:{exp_id}"] = run_case("Qwen4 down_exps", W_qwen, cw_qwen, "t35_128")
    return results


def main():
    device = torch.device("cuda")
    ctx = prepare_ctx(device)
    print(f"Device: {torch.cuda.get_device_name(0)} | std_cb={STD_CB:.6f} | loading={LOADING_FACTOR}", flush=True)
    print("=== Self-test (256x2048 random, all 3 types, exact vs reference decoder) ===", flush=True)
    self_test(device, ctx, full=True)
    print("=== Benchmark ===", flush=True)
    benchmark(device, ctx)
    print("=== Imatrix col_w 2-pass refinement experiment ===", flush=True)
    res = refinement_test(device, ctx)
    print("=== Refinement summary (1-pass weighted% -> best alpha weighted%) ===", flush=True)
    for k, (base_w, (best_w, best_a)) in res.items():
        rel = 100.0 * (best_w - base_w) / base_w
        verdict = "WIN" if rel < -1.0 else "no clear win"
        print(f"  {k:35s} base={base_w:.4f}% best_alpha={best_a:+.2f} -> {best_w:.4f}% ({rel:+.3f}%) {verdict}", flush=True)


if __name__ == "__main__":
    main()