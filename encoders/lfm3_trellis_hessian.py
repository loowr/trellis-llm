#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
Hessian-Calibrated QTIP-style Trellis Quantization on LiquidAI/LFM3-1.7B:
  - Collects exact per-layer input Hessians H = X^T X from diverse calibration text
    (strictly disjoint from evaluation PPL_PASSAGES and CHAT_PROMPTS!)
  - Applies Block-512 Random Hadamard rotation to BOTH W and H
  - Runs exact Block-128 GPTQ (Schur-complement error feedback) paired with
    Hessian-weighted GPU Viterbi Trellis (10-bit state, bit-identical VPSHUFB decoder!)
  - Compares:
      * FP16 (16.0 bpw)
      * Standard Q4_0 (4.5 bpw) & GPTQ-Q4_0 (4.5 bpw)
      * Hessian-GPTQ Trellis 2-bit (2.125 bpw, block-128 scale)
      * Hessian-GPTQ Trellis 3-bit (3.125 bpw, block-128 scale)
"""

import argparse
import json
import math
import os
import time
import warnings
from typing import Dict, List

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lfm3_trellis_eval import (
    MODEL_ID,
    build_trellis_lut,
    get_quantizable_linears,
    make_hadamard_matrix,
    measure_ppl,
    run_chat,
)

# Diverse calibration passages (strictly disjoint from PPL_PASSAGES & CHAT_PROMPTS!)
CALIB_PASSAGES = [
    """During the Renaissance, Florence emerged as a focal point of European banking, sculpture, and architectural innovation. Patronage from merchant families funded workshops where apprentices learned perspective geometry alongside metallurgy and fresco chemistry. Filippo Brunelleschi's double-shell dome for Santa Maria del Fiore solved structural tension problems without timber centering by laying bricks in interlocking herringbone patterns.""",
    """In cellular biology, mitochondria generate adenosine triphosphate through oxidative phosphorylation across the inner membrane. Electrons harvested from the citric acid cycle travel through protein complexes I through IV, pumping protons into the intermembrane space to establish an electrochemical gradient. ATP synthase then harnesses the return flow of protons down this gradient to drive rotary mechanical catalysis.""",
    """#include <stdint.h>
#include <stddef.h>
uint64_t fnv1a_hash(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}
/* FNV-1a distributes sequential byte keys quickly for hash tables with power-of-two capacity. */""",
    """SELECT d.department_name, COUNT(e.employee_id) AS headcount, ROUND(AVG(e.salary), 2) AS avg_salary
FROM departments d
LEFT JOIN employees e ON e.department_id = d.department_id
WHERE e.hire_date >= '2022-01-01'
GROUP BY d.department_name
HAVING COUNT(e.employee_id) >= 5
ORDER BY avg_salary DESC;""",
    """Oceanic thermohaline circulation redistributes thermal energy across hemispheres on timescales of centuries. Cold, saline water formed near Greenland and Antarctica sinks to the abyssal plain, flowing equatorward while warmer surface currents such as the Gulf Stream carry heat poleward. Variations in freshwater input from melting ice sheets alter surface density and can modulate the strength of deep-water formation.""",
    """In relational database engines, write-ahead logging guarantees durability and atomicity without forcing random page flushes on every commit. Before any modified B-tree page is written back to data files, a sequential log record describing the redo and undo operations is appended and fsynced to stable storage. After an unexpected power loss, crash recovery replays committed transactions forward and rolls back incomplete ones.""",
    """fn merge_sort<T: Ord + Clone>(slice: &mut [T]) {
    let n = slice.len();
    if n <= 1 { return; }
    let mid = n / 2;
    merge_sort(&mut slice[..mid]);
    merge_sort(&mut slice[mid..]);
    let mut merged = Vec::with_capacity(n);
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        if slice[i] <= slice[j] { merged.push(slice[i].clone()); i += 1; }
        else { merged.push(slice[j].clone()); j += 1; }
    }
    merged.extend_from_slice(&slice[i..mid]);
    merged.extend_from_slice(&slice[j..n]);
    slice.clone_from_slice(&merged);
}""",
    """Acoustic waves in solids propagate as both longitudinal compressional modes and transverse shear modes, whereas ideal inviscid fluids support only longitudinal waves because they lack shear rigidity. Seismologists exploit this distinction to infer Earth's internal structure: the shadow zone created when shear S-waves fail to traverse the outer core provided decisive evidence that the outer core is liquid metal.""",
    """Macroeconomic central banks balance price stability against employment by adjusting short-term nominal interest rates and reserve requirements. When inflation expectations drift upward, raising policy rates increases the opportunity cost of borrowing, cooling investment and aggregate demand. Conversely, during liquidity traps near the zero lower bound, unconventional measures such as asset purchases and forward guidance attempt to lower long-term yields.""",
    """User: How do I find the 10 largest files in a directory on Linux?
Assistant: You can use `du` combined with `sort` and `head`:
```bash
du -ah /path/to/dir | sort -rh | head -n 10
```
The `-a` flag includes files as well as directories, `-h` formats sizes in human-readable units, and `sort -rh` sorts them in reverse numerical order.""",
    """User: Convert 72 degrees Fahrenheit to Celsius.
Assistant: Subtract 32 and multiply by 5/9:
(72 - 32) * 5 / 9 = 40 * 5 / 9 = 200 / 9 ≈ 22.22 °C.""",
    """User: What causes seasons on Earth?
Assistant: Seasons are caused by Earth's axial tilt of approximately 23.4 degrees relative to its orbital plane around the Sun, not by changes in Earth's distance from the Sun. As Earth orbits, the Northern and Southern Hemispheres alternately tilt toward and away from the Sun, changing both day length and the angle at which sunlight strikes the surface.""",
    """In digital signal processing, the Nyquist-Shannon sampling theorem states that a band-limited continuous signal containing no frequencies above B hertz can be reconstructed exactly from uniform samples taken at a rate exceeding 2B samples per second. Sampling below this threshold causes high-frequency components to fold back into lower frequencies as aliasing artifacts, which anti-aliasing low-pass filters suppress prior to digitization.""",
    """Plate tectonics explains how Earth's rigid lithosphere is divided into moving plates floating atop the ductile asthenosphere. Along divergent mid-ocean ridges, upwelling magma solidifies into new basaltic crust. Along convergent subduction zones, denser oceanic lithosphere descends into the mantle, triggering partial melting that feeds volcanic arcs and generating the deepest and most powerful earthquakes on Earth.""",
    """class LRUCache {
  constructor(capacity) {
    this.capacity = capacity;
    this.map = new Map();
  }
  get(key) {
    if (!this.map.has(key)) return -1;
    const val = this.map.get(key);
    this.map.delete(key);
    this.map.set(key, val);
    return val;
  }
  put(key, value) {
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    if (this.map.size > this.capacity) {
      const oldest = this.map.keys().next().value;
      this.map.delete(oldest);
    }
  }
}""",
    """Fermentation converts sugars into organic acids, gases, or alcohol in the absence of oxygen. In baking, Saccharomyces cerevisiae metabolizes maltose and glucose into carbon dioxide bubbles trapped within an elastic gluten network, causing dough to rise while producing trace ethanol and esters that develop flavor during oven spring and Maillard browning of the crust.""",
    """In cryptography, public-key elliptic curve schemes such as X25519 allow two parties to derive a shared secret over an insecure channel without transmitting the key itself. Security rests on the computational hardness of the elliptic curve discrete logarithm problem: multiplying a base point by a secret scalar is fast, whereas recovering the scalar from the resulting point is infeasible for classical computers.""",
    """A rectangle has a perimeter of 54 centimeters and its length is twice its width. Let w denote the width. Then length is 2w, and perimeter is 2(w + 2w) = 6w = 54, giving w = 9 cm and length = 18 cm. Its area is 9 * 18 = 162 square centimeters.""",
    """User: Give a concise explanation of HTTP status codes 401 vs 403.
Assistant: 401 Unauthorized means the client has not provided valid authentication credentials (who you are is unknown or invalid). 403 Forbidden means the server understood your identity, but you do not have permission to access the requested resource.""",
    """User: Why do airplanes fly at cruising altitudes around 35,000 feet?
Assistant: At higher altitudes the air is much thinner, which dramatically reduces aerodynamic drag and improves jet engine fuel efficiency. Cruising above most tropospheric weather also provides a smoother ride while staying within the aircraft's structural and engine-thrust limits.""",
]


@torch.no_grad()
def collect_hessians(model, tok, linears: List[tuple]) -> Dict[str, torch.Tensor]:
    """
    Collect empirical input Hessians H = (1/N) X^T X (stored in CPU float32) for all
    quantizable linear layers in ONE clean forward pass over CALIB_PASSAGES (~5 seconds!).
    Layers that share identical inputs (e.g. q/k/v or w1/w3) accumulate cleanly.
    """
    print(f"Collecting per-layer Hessians across {len(CALIB_PASSAGES)} calibration passages...", flush=True)
    t0 = time.time()
    hess = {}
    counts = {}
    hooks = []

    def make_hook(name):
        def hook_fn(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])  # (T, K)
            h_batch = (x.T @ x).cpu()
            if name not in hess:
                hess[name] = h_batch
                counts[name] = x.shape[0]
            else:
                hess[name] += h_batch
                counts[name] += x.shape[0]
        return hook_fn

    for name, mod in linears:
        hooks.append(mod.register_forward_hook(make_hook(name)))

    model.eval()
    total_toks = 0
    for text in CALIB_PASSAGES:
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        total_toks += ids.shape[1]
        _ = model(ids, use_cache=False)

    for hk in hooks:
        hk.remove()

    for name in hess:
        hess[name] /= float(max(1, counts[name]))
    print(f"Collected {len(hess)} Hessians from {total_toks:,} calibration tokens in {time.time() - t0:.1f}s", flush=True)
    return hess


@torch.no_grad()
def viterbi_block_weighted_gpu(
    W_blk: torch.Tensor,
    col_weights: torch.Tensor,
    bits: int,
    state_bits: int,
    val_lut: torch.Tensor,
    batch_rows: int = 1024,
) -> torch.Tensor:
    """
    Exact GPU-batched Hessian-weighted Viterbi DP on one block W_blk (M, bs).
    Minimizes sum_t col_weights[t] * (W_blk[r, t] - recon[r, t])^2 per row r!
    Uses per-row block RMS scale (1 FP16 scale per 128 weights = 0.125 bpw).
    """
    device = W_blk.device
    M, bs = W_blk.shape
    S = 1 << state_bits
    fanin = 1 << bits
    n_base = S // fanin

    # Importance-weighted RMS scale for each row in this 128-wide block
    cw = col_weights / (col_weights.mean() + 1e-12)  # normalized around 1.0, shape (bs,)
    rms = torch.sqrt(((W_blk * W_blk) * cw.unsqueeze(0)).mean(dim=1, keepdim=True) + 1e-10)
    target_all = W_blk / rms  # (M, bs)

    recon_all = torch.empty_like(target_all)
    val_lut_2d = val_lut.unsqueeze(0)  # (1, S)

    for start in range(0, M, batch_rows):
        end = min(M, start + batch_rows)
        B = end - start
        tgt = target_all[start:end]  # (B, bs)

        dp = torch.full((B, S), 1e12, device=device, dtype=torch.float32)
        dp[:, 1] = 0.0
        back_hi = torch.empty((bs, B, n_base), device=device, dtype=torch.uint8)

        for t in range(bs):
            dp_view = dp.view(B, fanin, n_base)
            best_prev, best_hi = dp_view.min(dim=1)
            back_hi[t] = best_hi.to(torch.uint8)
            base_cost = best_prev.repeat_interleave(fanin, dim=1)
            diff = tgt[:, t : t + 1] - val_lut_2d
            dp = base_cost + cw[t] * (diff * diff)

        cur_s = dp.argmin(dim=1)
        b_idx = torch.arange(B, device=device)
        for t in range(bs - 1, -1, -1):
            recon_all[start:end, t] = val_lut[cur_s]
            base = cur_s >> bits
            hi = back_hi[t, b_idx, base].long()
            cur_s = (hi << (state_bits - bits)) | base

    return recon_all * rms


@torch.no_grad()
def gptq_trellis_quantize_layer(
    W: torch.Tensor,
    H_cpu: torch.Tensor,
    bits: int,
    state_bits: int,
    H_512: torch.Tensor,
    val_lut: torch.Tensor,
    block_size: int = 128,
    damp_ratio: float = 0.01,
    seed: int = 1234,
) -> torch.Tensor:
    """
    Exact QTIP-style Block-GPTQ + Hadamard + Hessian-Weighted Viterbi Trellis!
      1. Rotate W and H by orthogonal Block-512 Random Hadamard Q = D @ blkdiag(H_512).
      2. Compute exact damped H_inv = (Q^T H Q + damp*I)^{-1}.
      3. Loop over blocks B of `block_size` (128) columns:
         a) Quantize W_rot[:, B] with Hessian-weighted Viterbi (saliency = 1 / diag(H_inv[B, B])).
         b) Propagate exact Schur-complement GPTQ error feedback to remaining columns R:
              W_rot[:, R] += (W_hat[:, B] - W_rot[:, B]) @ (H_inv[B, B])^{-1} @ H_inv[B, R]
         c) Update H_inv[R, R] via Schur complement so subsequent blocks stay exact!
      4. Inverse-rotate W_hat back to original basis.
    """
    device = W.device
    M, K = W.shape
    n512 = K // 512

    gen = torch.Generator(device=device).manual_seed(seed)
    signs = (torch.randint(0, 2, (K,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0)

    # Rotate W: (M, K) -> W_rot = (W * signs) @ blkdiag(H_512)
    W_rot = ((W.float() * signs.unsqueeze(0)).view(M, n512, 512) @ H_512).reshape(M, K).clone()

    # Rotate H: H_rot = Q^T H Q
    H = H_cpu.to(device, dtype=torch.float32)
    # Apply signs on both sides: D H D
    H = H * (signs.unsqueeze(1) * signs.unsqueeze(0))
    # Apply blkdiag(H_512) on left and right: (n512, 512, n512, 512)
    # Right multiply: H @ blkdiag(H_512)
    H = (H.view(K, n512, 512) @ H_512).reshape(K, K)
    # Left multiply: blkdiag(H_512)^T @ H  (H_512 is symmetric!)
    H = (H_512 @ H.view(n512, 512, K)).reshape(K, K)

    # Damp diagonal for numerical stability (standard GPTQ 1% damping)
    diag_mean = torch.diag(H).mean().clamp(min=1e-6)
    dead = torch.diag(H) == 0
    if dead.any():
        H[dead, dead] = 1.0
        W_rot[:, dead] = 0.0
    H.diagonal().add_(damp_ratio * diag_mean)

    # Exact inverse via Cholesky (fallback to higher damping if needed)
    for mult in (1.0, 5.0, 25.0):
        try:
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            break
        except RuntimeError:
            H.diagonal().add_(mult * damp_ratio * diag_mean)
    else:
        H_inv = torch.eye(K, device=device)

    W_hat = torch.empty_like(W_rot)

    for b0 in range(0, K, block_size):
        b1 = min(K, b0 + block_size)
        H_bb = H_inv[b0:b1, b0:b1]
        # Per-column OBS saliency weight = 1 / diag(H_inv[B, B])
        col_w = 1.0 / torch.diag(H_bb).clamp(min=1e-8)

        # Quantize current block with Hessian-weighted Viterbi!
        W_blk = W_rot[:, b0:b1]
        W_blk_hat = viterbi_block_weighted_gpu(W_blk, col_w, bits=bits, state_bits=state_bits, val_lut=val_lut)
        W_hat[:, b0:b1] = W_blk_hat

        # Exact Block-GPTQ Schur-complement error feedback to remaining columns
        if b1 < K:
            E_b = W_blk_hat - W_blk  # (M, bs)
            H_br = H_inv[b0:b1, b1:K]  # (bs, K-b1)
            # Solve H_bb @ X = H_br -> X = (H_bb)^{-1} @ H_br
            try:
                L_bb = torch.linalg.cholesky(H_bb)
                X = torch.cholesky_solve(H_br, L_bb)
            except RuntimeError:
                X = torch.linalg.lstsq(H_bb, H_br).solution
            W_rot[:, b1:K].addmm_(E_b, X)
            # Schur complement update of H_inv[R, R]
            H_inv[b1:K, b1:K].addmm_(H_br.T, X, beta=1.0, alpha=-1.0)

    # Inverse Hadamard rotation back to original weight basis
    W_out = (W_hat.view(M, n512, 512) @ H_512.T).reshape(M, K) * signs.unsqueeze(0)
    return W_out.to(W.dtype)


@torch.no_grad()
def gptq_q4_0_layer(W: torch.Tensor, H_cpu: torch.Tensor, block_size: int = 32, damp_ratio: float = 0.01) -> torch.Tensor:
    """Block-32 GPTQ Q4_0 reference (same Hessian error feedback, no Hadamard needed)."""
    device = W.device
    M, K = W.shape
    Wf = W.float().clone()
    H = H_cpu.to(device, dtype=torch.float32).clone()
    diag_mean = torch.diag(H).mean().clamp(min=1e-6)
    H.diagonal().add_(damp_ratio * diag_mean)
    try:
        H_inv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    except RuntimeError:
        H.diagonal().add_(5.0 * damp_ratio * diag_mean)
        H_inv = torch.cholesky_inverse(torch.linalg.cholesky(H))

    W_hat = torch.empty_like(Wf)
    for b0 in range(0, K, block_size):
        b1 = min(K, b0 + block_size)
        W_blk = Wf[:, b0:b1]
        amax = W_blk.abs().amax(dim=-1, keepdim=True)
        d = amax / 7.5 + 1e-10
        W_blk_hat = torch.clamp(torch.round(W_blk / d), -8, 7) * d
        W_hat[:, b0:b1] = W_blk_hat
        if b1 < K:
            E_b = W_blk_hat - W_blk
            H_bb = H_inv[b0:b1, b0:b1]
            H_br = H_inv[b0:b1, b1:K]
            try:
                X = torch.cholesky_solve(H_br, torch.linalg.cholesky(H_bb))
            except RuntimeError:
                X = torch.linalg.lstsq(H_bb, H_br).solution
            Wf[:, b1:K].addmm_(E_b, X)
            H_inv[b1:K, b1:K].addmm_(H_br.T, X, beta=1.0, alpha=-1.0)
    return W_hat.to(W.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state_bits", type=int, default=10)
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--out_dir", type=str, default="./trellis_eval")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)

    print(f"Loading {MODEL_ID} in FP16 onto RTX 2080 SUPER...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, device_map={"": 0}, trust_remote_code=True,
        local_files_only=True, use_kernels=False,
    )
    model.eval()
    linears = get_quantizable_linears(model)
    fp16_backup = {name: mod.weight.detach().cpu().clone() for name, mod in linears}

    # Collect calibration Hessians ONCE on pristine FP16 model
    hessians = collect_hessians(model, tok, linears)

    H_512 = make_hadamard_matrix(512, device)
    val_lut = build_trellis_lut(args.state_bits, device)

    results = {}

    def eval_method(method_name: str, quant_fn):
        t0 = time.time()
        mse_sum = 0.0
        norm_sum = 0.0
        for idx, (name, mod) in enumerate(linears):
            w_orig = fp16_backup[name].to(device)
            w_q = quant_fn(name, w_orig, idx)
            diff = w_q.float() - w_orig.float()
            mse_sum += (diff * diff).sum().item()
            norm_sum += (w_orig.float() * w_orig.float()).sum().item()
            mod.weight.data.copy_(w_q)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(linears):
                print(f"    [{method_name}] layer {idx+1:3d}/{len(linears)} ({time.time()-t0:5.1f}s)", flush=True)
        q_time = time.time() - t0
        rel_rmse = 100.0 * math.sqrt(mse_sum / max(1e-12, norm_sum))
        ppl = measure_ppl(model, tok)
        chats = run_chat(model, tok)
        print(f"\n=== [{method_name}] | encode={q_time:.1f}s | W-RMSE={rel_rmse:.2f}% | PPL={ppl:.3f} ===", flush=True)
        for c in chats:
            print(f"  Q: {c['prompt']}\n  A: {c['reply'][:230]}", flush=True)
        results[method_name] = {"encode_s": q_time, "weight_rel_rmse_pct": rel_rmse, "ppl": ppl, "chats": chats}

    # 1. Hessian-GPTQ Trellis 2-bit (2.125 bpw)
    eval_method(
        f"Hessian-GPTQ Trellis 2-bit (bs={args.block_size}, 2.125 bpw)",
        lambda name, w, idx: gptq_trellis_quantize_layer(
            w, hessians[name], bits=2, state_bits=args.state_bits, H_512=H_512, val_lut=val_lut,
            block_size=args.block_size, seed=1000 + idx,
        ),
    )

    # 2. Hessian-GPTQ Trellis 3-bit (3.125 bpw)
    eval_method(
        f"Hessian-GPTQ Trellis 3-bit (bs={args.block_size}, 3.125 bpw)",
        lambda name, w, idx: gptq_trellis_quantize_layer(
            w, hessians[name], bits=3, state_bits=args.state_bits, H_512=H_512, val_lut=val_lut,
            block_size=args.block_size, seed=1000 + idx,
        ),
    )

    # 3. Hessian-GPTQ Q4_0 (4.5 bpw reference)
    eval_method(
        "Hessian-GPTQ Q4_0 (4.5 bpw)",
        lambda name, w, idx: gptq_q4_0_layer(w, hessians[name]),
    )

    # Load previous data-free results to print complete comparison table
    prev_path = os.path.join(args.out_dir, "lfm3_trellis_results.json")
    prev = json.load(open(prev_path)) if os.path.exists(prev_path) else {}

    print("\n================ COMPLETE COMPARISON (LiquidAI/LFM3-1.7B) ================", flush=True)
    for k, v in prev.items():
        print(f"  [Data-Free] {k:46s} | W-RMSE={v['weight_rel_rmse_pct']:5.2f}% | PPL={v['ppl']:7.3f}", flush=True)
    for k, v in results.items():
        print(f"  [Hessian  ] {k:46s} | W-RMSE={v['weight_rel_rmse_pct']:5.2f}% | PPL={v['ppl']:7.3f}", flush=True)

    with open(os.path.join(args.out_dir, "lfm3_trellis_hessian_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {os.path.join(args.out_dir, 'lfm3_trellis_hessian_results.json')}", flush=True)


if __name__ == "__main__":
    main()
