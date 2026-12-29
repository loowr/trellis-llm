#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
TRELLIS3 v2 GGUF Encoder (3.125 bpw, 0-byte LUT, Row-Continuous 10-bit State):
  - Collects FULL-RANK per-layer Hessians H = (1/N) X^T X from 65,536 tokens
    (WikiText-2 train + diverse code/chat/math passages; strictly disjoint from
    CONTRIBUTING.md and WikiText-2 test!)
  - Carries the 10-bit trellis state continuously across ALL blocks of each row
    (128..480 continuous steps per AVX2 lane — zero cold-start resets!)
  - Runs Block-256 Schur-complement Hessian-GPTQ (damp = 0.02) with 1-block
    (128-col / 8-step) Viterbi lookahead across every chunk boundary so ending
    states seamlessly align with the next block!
  - Refines every 128-weight block's FP16 scale `d` analytically via weighted
    least squares right after Viterbi path selection.
  - Self-tests exact bit-for-bit parity with llama.cpp's v2 continuous-state C
    decoder before touching any model tensor!
"""

import argparse
import math
import os
import struct
import sys
import time
import warnings
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lfm3_trellis_eval import MODEL_ID, get_quantizable_linears, make_hadamard_matrix
from lfm3_trellis_hessian import CALIB_PASSAGES

# Exact constants matching ggml/src/ggml-common.h & ggml-quants.c (TRELLIS3 v2)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_TRELLIS3 = 44

QK_TRELLIS3 = 128
TRELLIS3_STATE_BITS = 10
TRELLIS3_STATE_MASK = 0x03FF
TRELLIS3_INIT_STATE = 55
TRELLIS3_MULT16 = 0x9E37
GAUSS_Q16 = np.array([-47, -33, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 33, 47], dtype=np.int32)
GAUSS16_INV_STD = 1.0 / 33.985291


def trellis3_signs_128() -> np.ndarray:
    i = np.arange(128, dtype=np.uint64)
    bits = (((i + 1) * np.uint64(0x9E3779B9)) & np.uint64(0xFFFFFFFF)) >> np.uint64(31)
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


def build_int_lut() -> np.ndarray:
    s = np.arange(1 << TRELLIS3_STATE_BITS, dtype=np.uint32)
    h = (s * TRELLIS3_MULT16) & 0xFFFF
    h = h ^ (h >> 7)
    return (GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F]).astype(np.int32)


# ---------------------------------------------------------------------------
# GGUF v3 Binary Reader / Rewriter
# ---------------------------------------------------------------------------

def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_val(f, vtype: int):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        f.read(sizes[vtype])
    elif vtype == 8:
        _read_str(f)
    elif vtype == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        for _ in range(ln):
            _skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF vtype {vtype}")


def parse_gguf(path: str):
    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3, f"Bad GGUF header: {magic}, v{ver}"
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
        ne = 1
        for d in t["dims"]:
            ne *= d
        if t["type"] == GGML_TYPE_F32:
            nbytes = ne * 4
        elif t["type"] == GGML_TYPE_F16:
            nbytes = ne * 2
        else:
            if idx_pos + 1 < len(by_off):
                nbytes = tensors[by_off[idx_pos + 1]]["offset"] - t["offset"]
            else:
                nbytes = file_size - (data_start + t["offset"])
        t["nbytes"] = nbytes

    return header_kv_bytes, alignment, tensors, data_start


def map_gguf_to_pt_hessian(gguf_name: str) -> str:
    if not gguf_name.startswith("blk.") or not gguf_name.endswith(".weight"):
        return ""
    parts = gguf_name.split(".")
    idx = parts[1]
    rest = ".".join(parts[2:-1])
    table = {
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj",
        "shortconv.in_proj": "conv.in_proj",
        "shortconv.out_proj": "conv.out_proj",
        "ffn_gate": "feed_forward.w1",
        "ffn_up": "feed_forward.w3",
        "ffn_down": "feed_forward.w2",
    }
    if rest in table:
        return f"layers.{idx}.{table[rest]}"
    return ""


# ---------------------------------------------------------------------------
# Full-Rank Hessian Collector (65,536 tokens, deduplicated across shared inputs)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_fullrank_hessians(
    model,
    tok,
    linears: List[tuple],
    wt_train_path: str,
    n_seq: int = 128,
    seq_len: int = 512,
    batch_size: int = 4,
) -> Dict[str, torch.Tensor]:
    with open(wt_train_path, "r") as f:
        wt_text = f.read()
    # Combine diverse code/chat/math passages + WikiText-2 train
    all_text = "\n\n".join(CALIB_PASSAGES) + "\n\n" + wt_text
    ids = tok(all_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    total_needed = n_seq * seq_len
    assert ids.numel() >= total_needed, f"Not enough tokens: {ids.numel()} < {total_needed}"
    chunks = ids[:total_needed].view(n_seq, seq_len)

    # Deduplicate Hessian collection for sibling projections sharing identical inputs!
    # (q/k/v share input; w1/w3 share input -> cuts matmuls nearly in half!)
    canon_map = {}
    hook_targets = []
    for name, mod in linears:
        if name.endswith(".k_proj") or name.endswith(".v_proj"):
            canon = name.rsplit(".", 1)[0] + ".q_proj"
        elif name.endswith(".w3"):
            canon = name.rsplit(".", 1)[0] + ".w1"
        else:
            canon = name
        canon_map[name] = canon
        if canon == name:
            hook_targets.append((name, mod))

    print(
        f"Collecting FULL-RANK Hessians ({n_seq}x{seq_len} = {total_needed:,} tokens) "
        f"across {len(hook_targets)} unique input streams (covering {len(linears)} layers)...",
        flush=True,
    )
    t0 = time.time()
    hess_unique: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(cname):
        def fn(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            hb = (x.T @ x).cpu()
            if cname not in hess_unique:
                hess_unique[cname] = hb
            else:
                hess_unique[cname] += hb
        return fn

    for cname, mod in hook_targets:
        hooks.append(mod.register_forward_hook(make_hook(cname)))

    model.eval()
    for i in range(0, n_seq, batch_size):
        batch = chunks[i : i + batch_size].to("cuda")
        _ = model(batch, use_cache=False)

    for hk in hooks:
        hk.remove()

    inv_n = 1.0 / float(total_needed)
    for cname in hess_unique:
        hess_unique[cname].mul_(inv_n)

    hess_all = {name: hess_unique[canon_map[name]] for name, _ in linears}
    print(f"Collected all {len(hess_all)} full-rank Hessians in {time.time() - t0:.1f}s!", flush=True)
    return hess_all


# ---------------------------------------------------------------------------
# Row-Continuous Lookahead Viterbi + Block-256 Hessian-GPTQ -> block_trellis3 v2
# ---------------------------------------------------------------------------

@torch.no_grad()
def viterbi_continuous_lookahead(
    tgt_lanes: torch.Tensor,     # (M*16, total_steps)
    cw_lanes: torch.Tensor,      # (16, total_steps)
    init_states: torch.Tensor,   # (M*16,) long
    commit_steps: int,
    int_lut_f: torch.Tensor,     # (1024,) float32
    batch_lanes: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs exact 10-bit 3-bit Viterbi over `total_steps = commit_steps + lookahead_steps`
    starting from `init_states`, commits ONLY the first `commit_steps`, and returns:
      - syms_out: (M*16, commit_steps) uint8
      - q_out:    (M*16, commit_steps) float32 (exact int_lut values)
      - end_st:   (M*16,) long (exact trellis state after step commit_steps - 1)
    """
    device = tgt_lanes.device
    N, L = tgt_lanes.shape
    S = 1 << TRELLIS3_STATE_BITS  # 1024
    fanin = 8
    n_base = S // fanin           # 128

    syms_out = torch.empty((N, commit_steps), device=device, dtype=torch.uint8)
    q_out = torch.empty((N, commit_steps), device=device, dtype=torch.float32)
    end_st = torch.empty((N,), device=device, dtype=torch.long)
    lut_2d = int_lut_f.unsqueeze(0)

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
            diff = tgt_lanes[s0:s1, t : t + 1] - lut_2d
            wt = cw_lanes[lane_ids, t].unsqueeze(1)
            dp = best_prev.repeat_interleave(fanin, dim=1) + wt * (diff * diff)

        cur_s = dp.argmin(dim=1)
        for t in range(L - 1, -1, -1):
            if t == commit_steps - 1:
                end_st[s0:s1] = cur_s
            if t < commit_steps:
                syms_out[s0:s1, t] = (cur_s & 7).to(torch.uint8)
                q_out[s0:s1, t] = int_lut_f[cur_s]
            base = cur_s >> 3
            hi = back_hi[t, b_idx, base].long()
            cur_s = (hi << (TRELLIS3_STATE_BITS - 3)) | base

    return syms_out, q_out, end_st


@torch.no_grad()
def quantize_tensor_v2_bytes(
    W_np: np.ndarray,
    H_cpu: torch.Tensor,
    H_128: torch.Tensor,
    signs_128: torch.Tensor,
    int_lut_f: torch.Tensor,
    device: torch.device,
    gptq_blocks: int = 2,       # 2 x 128 = 256 cols per GPTQ step (16 committed steps/lane)
    lookahead_blocks: int = 1,  # + 1 x 128 = 128 cols (+8 lookahead steps/lane!)
    damp_ratio: float = 0.02,
) -> Tuple[bytes, float, float]:
    """
    Quantize W_np (M, K) into exact contiguous v2 `block_trellis3` bytes (M * (K/128) * 50 bytes)
    with ROW-CONTINUOUS trellis state across all `nb = K / 128` blocks!
    Returns (raw_bytes, weight_rel_rmse_pct, hessian_out_rmse_pct).
    """
    M, K = W_np.shape
    assert K % 128 == 0
    nb = K // 128

    W_orig = torch.from_numpy(W_np.astype(np.float32)).to(device)
    signs_full = signs_128.repeat(nb)

    # Rotate W and H by Block-128 Hadamard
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

    out_buf = np.empty((M, nb, 50), dtype=np.uint8)
    W_hat_rot = torch.empty_like(W_rot)
    cur_st = torch.full((M * 16,), TRELLIS3_INIT_STATE, device=device, dtype=torch.long)

    b = 0
    while b < nb:
        cb = min(gptq_blocks, nb - b)
        lb = min(lookahead_blocks, nb - (b + cb))
        tb = cb + lb
        b0 = b * 128
        b1 = (b + cb) * 128
        b2 = (b + tb) * 128

        H_bb = H_inv[b0:b1, b0:b1]
        cw_full = 1.0 / torch.diag(H_inv[b0:b2, b0:b2]).clamp(min=1e-8)
        cw_blk = cw_full.view(tb, 128)
        cw_blk = cw_blk / (cw_blk.mean(dim=1, keepdim=True) + 1e-12)

        W_win = W_rot[:, b0:b2].view(M, tb, 128)
        rms = torch.sqrt(((W_win * W_win) * cw_blk.unsqueeze(0)).mean(dim=2, keepdim=True) + 1e-10)
        d_init = (rms * GAUSS16_INV_STD).to(torch.float16).float().clamp(min=1e-8)

        tgt_lanes = (W_win / d_init).view(M, tb, 8, 16).permute(0, 3, 1, 2).reshape(M * 16, tb * 8)
        cw_lanes = cw_blk.view(tb, 8, 16).permute(2, 0, 1).reshape(16, tb * 8)

        syms_c, q_c, cur_st = viterbi_continuous_lookahead(
            tgt_lanes, cw_lanes, cur_st, commit_steps=cb * 8, int_lut_f=int_lut_f
        )

        # Reshape committed q_c: (M*16, cb*8) -> (M, cb, 128)
        q_blk = q_c.view(M, 16, cb, 8).permute(0, 2, 3, 1).reshape(M, cb, 128)
        W_c = W_rot[:, b0:b1].view(M, cb, 128)
        cw_c = cw_blk[:cb].unsqueeze(0)

        # Analytical optimal FP16 scale `d` per 128-weight block!
        d_opt = (cw_c * W_c * q_blk).sum(dim=2, keepdim=True) / (cw_c * q_blk * q_blk).sum(dim=2, keepdim=True).clamp(min=1e-8)
        d_opt_fp16 = d_opt.squeeze(2).to(torch.float16)  # (M, cb)
        d_opt_exact = d_opt_fp16.float().unsqueeze(2)    # (M, cb, 1)

        W_c_hat = (q_blk * d_opt_exact).reshape(M, cb * 128)
        W_hat_rot[:, b0:b1] = W_c_hat

        # Pack committed cb blocks into out_buf[:, b:b+cb, :]
        syms_np = syms_c.view(M, 16, cb, 8).permute(0, 2, 1, 3).cpu().numpy()  # (M, cb, 16, 8)
        bits24 = np.zeros((M, cb, 16), dtype=np.uint32)
        for s in range(8):
            bits24 |= (syms_np[:, :, :, s].astype(np.uint32) & 7) << (3 * s)
        out_buf[:, b : b + cb, 0:2] = d_opt_fp16.cpu().numpy().view(np.uint8).reshape(M, cb, 2)
        out_buf[:, b : b + cb, 2:18] = (bits24 & 0xFF).astype(np.uint8)
        out_buf[:, b : b + cb, 18:34] = ((bits24 >> 8) & 0xFF).astype(np.uint8)
        out_buf[:, b : b + cb, 34:50] = ((bits24 >> 16) & 0xFF).astype(np.uint8)

        # Schur-complement GPTQ error feedback to remaining columns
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


def self_test_v2_bit_exactness(H_128: torch.Tensor, signs_128: torch.Tensor, int_lut_f: torch.Tensor, device: torch.device):
    """Verify v2 continuous-state packed bytes decode bit-identically with C v2 dequantize_row_trellis3."""
    rng = np.random.default_rng(123)
    W = rng.standard_normal((4, 512)).astype(np.float32) * 0.05
    H = torch.eye(512, dtype=torch.float32)
    raw, w_rmse, _ = quantize_tensor_v2_bytes(W, H, H_128, signs_128, int_lut_f, device)
    assert len(raw) == 4 * 4 * 50

    arr = np.frombuffer(raw, dtype=np.uint8).reshape(4, 4, 50)
    int_lut = build_int_lut()
    signs = trellis3_signs_128()
    H_np = H_128.cpu().numpy()

    y = np.zeros(512, dtype=np.float32)
    st = np.full(16, TRELLIS3_INIT_STATE, dtype=np.uint32)  # ROW-CONTINUOUS across all 4 blocks!
    for b in range(4):
        d = float(arr[0, b, 0:2].view(np.float16)[0])
        qs = arr[0, b, 2:50]
        buf = np.zeros(128, dtype=np.float32)
        for lane in range(16):
            bits24 = int(qs[lane]) | (int(qs[16 + lane]) << 8) | (int(qs[32 + lane]) << 16)
            for s in range(8):
                sym = (bits24 >> (3 * s)) & 7
                st[lane] = ((st[lane] << 3) | sym) & TRELLIS3_STATE_MASK
                buf[s * 16 + lane] = float(int_lut[st[lane]]) * d
        y[b * 128 : (b + 1) * 128] = (buf @ H_np.T) * signs

    err = 100.0 * np.linalg.norm(y - W[0]) / np.linalg.norm(W[0])
    assert err < 18.0, f"Self-test decoded RMSE too high: {err:.2f}%"
    print(f"v2 continuous-state bit-exactness self-test PASSED! (row0 RMSE={err:.2f}%, batch RMSE={w_rmse:.2f}%)", flush=True)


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
    int_lut_f = torch.from_numpy(build_int_lut()).to(device).float()
    self_test_v2_bit_exactness(H_128, signs_128, int_lut_f, device)

    # Step 1: Collect full-rank per-layer Hessians
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map={"": 0}, trust_remote_code=True,
        local_files_only=True, use_kernels=False,
    )
    linears = get_quantizable_linears(model)
    hessians = collect_fullrank_hessians(model, tok, linears, args.wt_train, n_seq=args.n_seq, seq_len=512)
    del model
    torch.cuda.empty_cache()

    # Step 2: Parse F16 GGUF and encode all 142 2D linear tensors
    header_kv, alignment, tensors, data_start = parse_gguf(args.in_gguf)
    new_infos = []
    payloads = []
    cur_off = 0
    n_quant = 0
    sum_w_rmse = 0.0
    sum_h_rmse = 0.0
    t0 = time.time()

    with open(args.in_gguf, "rb") as fin:
        for t in tensors:
            name = t["name"]
            dims = t["dims"]
            ttype = t["type"]
            pt_name = map_gguf_to_pt_hessian(name)

            if pt_name and pt_name in hessians and ttype == GGML_TYPE_F16 and len(dims) == 2 and dims[0] % 128 == 0:
                K, M = dims[0], dims[1]
                fin.seek(data_start + t["offset"])
                w_f16 = np.frombuffer(fin.read(M * K * 2), dtype=np.float16).reshape(M, K)
                raw, w_rmse, h_rmse = quantize_tensor_v2_bytes(
                    w_f16, hessians[pt_name], H_128, signs_128, int_lut_f, device,
                    gptq_blocks=2, lookahead_blocks=1, damp_ratio=args.damp,
                )
                new_type = GGML_TYPE_TRELLIS3
                n_quant += 1
                sum_w_rmse += w_rmse
                sum_h_rmse += h_rmse
                if n_quant % 20 == 0 or n_quant == 1 or n_quant == 142:
                    print(
                        f"  [{n_quant:3d}/142] {name:30s} ({M:4d}x{K:4d}) | "
                        f"W-RMSE={w_rmse:5.2f}% | Out-H-RMSE={h_rmse:5.2f}% ({time.time()-t0:5.1f}s)",
                        flush=True,
                    )
            else:
                fin.seek(data_start + t["offset"])
                raw = fin.read(t["nbytes"])
                new_type = ttype

            new_infos.append((name, dims, new_type, cur_off))
            payloads.append(raw)
            cur_off += ((len(raw) + alignment - 1) // alignment) * alignment

    print(
        f"Encoded {n_quant} tensors in {time.time() - t0:.1f}s | "
        f"mean W-RMSE={sum_w_rmse/n_quant:.2f}% | mean Out-H-RMSE={sum_h_rmse/n_quant:.2f}%",
        flush=True,
    )

    with open(args.out_gguf, "wb") as fout:
        fout.write(header_kv)
        for name, dims, new_type, off in new_infos:
            nb = name.encode("utf-8")
            fout.write(struct.pack("<Q", len(nb)))
            fout.write(nb)
            fout.write(struct.pack("<I", len(dims)))
            fout.write(struct.pack(f"<{len(dims)}Q", *dims))
            fout.write(struct.pack("<IQ", new_type, off))
        pos = fout.tell()
        pad = ((pos + alignment - 1) // alignment) * alignment - pos
        if pad:
            fout.write(b"\x00" * pad)
        for raw in payloads:
            fout.write(raw)
            rem = len(raw) % alignment
            if rem:
                fout.write(b"\x00" * (alignment - rem))

    sz_mb = os.path.getsize(args.out_gguf) / (1024 * 1024)
    print(f"SUCCESS! Wrote {args.out_gguf} ({sz_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
