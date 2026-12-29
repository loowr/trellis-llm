#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""
End-to-End Real LLM Quality Test on LiquidAI/LFM3-1.7B (RTX 2080 SUPER):
Compares exact perplexity and live chat generations of:
  1. FP16 (16.0 bpw) — reference
  2. Standard Q4_0 (4.5 bpw, block-32) — reference
  3. Hadamard + Scalar 2-bit (2.0 bpw) — no-trellis baseline
  4. Hadamard + Viterbi Trellis-2bit (2.0 bpw) — bit-identical VPSHUFB AVX2 decoder!
  5. Hadamard + Viterbi Trellis-3bit (3.0 bpw) — bit-identical VPSHUFB AVX2 decoder!

Quantizes ALL 24 layers' linear weights (attention, short-conv, FFN = ~1.48B weights),
keeping embeddings, norms, conv1d kernels, and lm_head in FP16 (standard GGUF/QTIP practice).
Uses a vectorized GPU exact Viterbi DP (10-bit or 12-bit trellis) + Block-512 Random Hadamard.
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

MODEL_ID = "LiquidAI/LFM3-1.7B"

# Exact bit-identical decoder table & multiplier from trellis_bench.c!
TRELLIS_MULT16 = 0x9E37
GAUSS_Q16 = np.array([-47, -33, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 33, 47], dtype=np.int32)
GAUSS16_INV_STD = 1.0 / 33.985291


def build_trellis_lut(state_bits: int, device: torch.device) -> torch.Tensor:
    S = 1 << state_bits
    s = np.arange(S, dtype=np.uint32)
    h = (s * TRELLIS_MULT16) & 0xFFFF
    h = h ^ (h >> 7)
    g0 = GAUSS_Q16[h & 0x0F]
    g1 = GAUSS_Q16[(h >> 8) & 0x0F]
    vals = (g0 + g1).astype(np.float32) * GAUSS16_INV_STD
    return torch.from_numpy(vals).to(device)


def make_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H_n (n x n), H @ H.T = I."""
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


@torch.no_grad()
def viterbi_quantize_matrix_gpu(
    W: torch.Tensor,
    bits: int,
    state_bits: int,
    H_blk: torch.Tensor,
    val_lut: torch.Tensor,
    batch_rows: int = 256,
    blk_size: int = 512,
    seed: int = 1234,
) -> torch.Tensor:
    """
    Quantize W (M, K) with Block-512 Random Hadamard + exact GPU-batched Viterbi DP.
    Returns reconstructed W_hat (M, K) in original basis (mathematically identical to
    running FWHT on x and multiplying by Trellis-decoded W_rot!).
    """
    device = W.device
    M, K = W.shape
    assert K % blk_size == 0, f"K={K} must be multiple of {blk_size}"
    n_blks = K // blk_size
    S = 1 << state_bits
    fanin = 1 << bits
    n_base = S // fanin

    # Deterministic random signs per input column (per layer)
    gen = torch.Generator(device=device).manual_seed(seed)
    signs = (torch.randint(0, 2, (K,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0)

    # Rotate W -> W_rot = (W * signs) @ blkdiag(H_512)
    Wf = W.float()
    W_rot = (Wf * signs.unsqueeze(0)).view(M, n_blks, blk_size) @ H_blk  # (M, n_blks, blk_size)
    W_rot_flat = W_rot.reshape(M * n_blks, blk_size)  # quantize each 512-len block with its own scale!

    # Per-512-block RMS scale (adds only 16 bits / 512 weights = 0.03 bpw!)
    rms = torch.sqrt((W_rot_flat * W_rot_flat).mean(dim=1, keepdim=True) + 1e-10)
    target_all = W_rot_flat / rms  # ~N(0, 1)

    total_rows = M * n_blks
    recon_all = torch.empty_like(target_all)
    val_lut_2d = val_lut.unsqueeze(0)  # (1, S)

    # Exact vectorized Viterbi DP across `batch_rows` blocks in parallel
    for start in range(0, total_rows, batch_rows):
        end = min(total_rows, start + batch_rows)
        B = end - start
        tgt = target_all[start:end]  # (B, blk_size)

        dp = torch.full((B, S), 1e12, device=device, dtype=torch.float32)
        dp[:, 1] = 0.0  # fixed initial state
        # Store only the winning `hi` index (0..fanin-1, uint8!) per (t, base) -> tiny VRAM!
        back_hi = torch.empty((blk_size, B, n_base), device=device, dtype=torch.uint8)

        for t in range(blk_size):
            # Best predecessor for every base = ns >> bits (all `fanin` children share same min!)
            dp_view = dp.view(B, fanin, n_base)
            best_prev, best_hi = dp_view.min(dim=1)  # (B, n_base)
            back_hi[t] = best_hi.to(torch.uint8)

            # Expand to all S next states ns = (base << bits) | sym
            base_cost = best_prev.repeat_interleave(fanin, dim=1)  # (B, S)
            diff = tgt[:, t : t + 1] - val_lut_2d
            dp = base_cost + diff * diff

        # Backtrack best path
        cur_s = dp.argmin(dim=1)  # (B,)
        b_idx = torch.arange(B, device=device)
        for t in range(blk_size - 1, -1, -1):
            recon_all[start:end, t] = val_lut[cur_s]
            base = cur_s >> bits
            hi = back_hi[t, b_idx, base].long()
            cur_s = (hi << (state_bits - bits)) | base

    # Unscale and inverse-rotate back to original weight basis
    W_rot_hat = (recon_all * rms).view(M, n_blks, blk_size)
    W_hat = (W_rot_hat @ H_blk.T).reshape(M, K) * signs.unsqueeze(0)
    return W_hat.to(W.dtype)


@torch.no_grad()
def scalar2_hadamard_quantize_matrix_gpu(
    W: torch.Tensor, H_blk: torch.Tensor, blk_size: int = 512, seed: int = 1234
) -> torch.Tensor:
    """Block-512 Random Hadamard + optimal Lloyd-Max 2-bit scalar quantizer (no Trellis)."""
    device = W.device
    M, K = W.shape
    n_blks = K // blk_size
    gen = torch.Generator(device=device).manual_seed(seed)
    signs = (torch.randint(0, 2, (K,), generator=gen, device=device, dtype=torch.float32) * 2.0 - 1.0)

    W_rot = (W.float() * signs.unsqueeze(0)).view(M, n_blks, blk_size) @ H_blk
    W_flat = W_rot.reshape(M * n_blks, blk_size)
    rms = torch.sqrt((W_flat * W_flat).mean(dim=1, keepdim=True) + 1e-10)
    z = W_flat / rms

    levels = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], device=device)
    idx = (z.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    W_rot_hat = (levels[idx] * rms).view(M, n_blks, blk_size)
    W_hat = (W_rot_hat @ H_blk.T).reshape(M, K) * signs.unsqueeze(0)
    return W_hat.to(W.dtype)


@torch.no_grad()
def q4_0_quantize_matrix_gpu(W: torch.Tensor) -> torch.Tensor:
    """Exact block-32 Q4_0 quantizer (4.5 bpw reference)."""
    M, K = W.shape
    Wf = W.float().view(M, K // 32, 32)
    amax = Wf.abs().amax(dim=-1, keepdim=True)
    d = amax / 7.5 + 1e-10
    q = torch.clamp(torch.round(Wf / d), -8, 7)
    return (q * d).view(M, K).to(W.dtype)


# ---------------------------------------------------------------------------
# Evaluation: Diverse English / Technical / Code / Math Perplexity + Chat
# ---------------------------------------------------------------------------

PPL_PASSAGES = [
    """The history of computer architecture has been defined by a recurring tension between processing speed and memory bandwidth. In the early 1980s, microprocessors and DRAM operated at comparable clock rates, meaning a single instruction could fetch an operand from main memory in just one or two cycles. Over the next four decades, transistor scaling increased processor arithmetic throughput by orders of magnitude, while the electrical and physical constraints of off-chip copper traces allowed DRAM bandwidth to grow far more slowly. This widening divergence became known as the Memory Wall. Modern neural network inference, particularly autoregressive token generation with batch size one, sits squarely on the wrong side of this wall: reading billions of parameters from memory just to perform two floating-point operations per weight leaves the vast majority of arithmetic units idle.""",
    """In information theory, rate-distortion theory establishes the fundamental minimum number of bits per symbol required to represent a random source within a given distortion tolerance. For an independent identically distributed Gaussian source with unit variance, the Shannon lower bound on mean squared error at R bits per sample is 2^(-2R). Scalar quantization—rounding each coordinate independently—suffers a permanent 1.53 dB shaping and packing gap relative to this theoretical optimum. Vector quantization closes the packing gap by grouping coordinates into high-dimensional spheres, while trellis-coded quantization achieves nearly the same coding gain using a compact sliding-window finite-state machine decoded via a tiny shift register and encoded offline via the Viterbi dynamic programming algorithm.""",
    """def binary_search(arr: list[int], target: int) -> int:
    '''Return the index of target in sorted list arr, or -1 if absent.'''
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1

# Complexity: O(log n) time, O(1) auxiliary space.
# Using lo + (hi - lo) // 2 prevents integer overflow in fixed-width languages like C and Rust.""",
    """A submarine starts at a depth of 120 meters below sea level. It ascends 35 meters, then dives 50 meters to inspect a hydrothermal vent, and finally ascends half of its current depth toward the surface. Let us calculate its final depth step by step: starting at 120 meters, ascending 35 meters brings it to 85 meters below sea level. Diving 50 meters brings it to 135 meters below sea level. Ascending half of 135 meters reduces the depth by 67.5 meters, leaving the submarine at 67.5 meters below sea level.""",
    """NixOS takes a declarative, functional approach to Linux system configuration. Rather than mutating /etc and /usr in place through imperative package managers, every package, library, kernel module, and systemd service is built into an immutable content-addressed path under /nix/store. The entire operating system state is described by a pure expression in flake.nix and configuration.nix, making atomic rollbacks trivial: switching generations simply updates a symlink and reloads active services, while previous generations remain bootable in the bootloader menu.""",
    """When light from the Sun enters Earth's atmosphere, it encounters nitrogen and oxygen molecules whose diameters are far smaller than the wavelengths of visible light. Because the scattering cross-section in the Rayleigh regime scales inversely with the fourth power of wavelength, shorter blue wavelengths around 450 nanometers are scattered roughly five to six times more strongly than longer red wavelengths around 680 nanometers. Consequently, looking away from the solar disk during midday reveals a bright blue dome, whereas at sunset the longer optical path through the lower atmosphere depletes blue light and leaves warm amber and crimson tones.""",
]

CHAT_PROMPTS = [
    "Explain why the sky is blue in two clear sentences.",
    "Write a concise Python function to check if a number is prime.",
    "A train travels 60 km/h for 1.5 hours, then 90 km/h for 2 hours. What is the total distance? Show brief steps.",
    "What is the difference between a process and a thread in Linux? Answer in 2-3 sentences.",
]


@torch.no_grad()
def measure_ppl(model, tok) -> float:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for text in PPL_PASSAGES:
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        logits = model(ids[:, :-1], use_cache=False).logits
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += ids.shape[1] - 1
    return math.exp(total_nll / total_toks)


@torch.no_grad()
def run_chat(model, tok) -> List[Dict[str, str]]:
    model.eval()
    outs = []
    for q in CHAT_PROMPTS:
        prompt = f"<|startoftext|><|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        inp = tok(prompt, return_tensors="pt").to("cuda")
        gen = model.generate(**inp, max_new_tokens=70, do_sample=False, use_cache=False)
        ans = tok.decode(gen[0, inp.input_ids.shape[1] :], skip_special_tokens=True).strip()
        outs.append({"prompt": q, "reply": ans})
    return outs


def get_quantizable_linears(model) -> List[tuple]:
    """All 24-layer linear weights whose in_features is divisible by 512 (~1.48B params)."""
    targets = []
    for i, layer in enumerate(model.model.layers):
        for name, mod in layer.named_modules():
            if isinstance(mod, nn.Linear) and (mod.in_features % 512 == 0):
                targets.append((f"layers.{i}.{name}", mod))
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state_bits", type=int, default=10, help="Trellis state bits (10=1024 states, 12=4096 states)")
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
    print(f"Loaded FP16! VRAM={torch.cuda.memory_allocated()/1024**2:.0f} MiB", flush=True)

    linears = get_quantizable_linears(model)
    total_q_params = sum(m.weight.numel() for _, m in linears)
    total_all_params = sum(p.numel() for p in model.parameters())
    print(f"Quantizable linear layers: {len(linears)} ({total_q_params/1e9:.3f}B / {total_all_params/1e9:.3f}B params = {100*total_q_params/total_all_params:.1f}%)", flush=True)

    # Save pristine FP16 copies in CPU RAM (~2.9 GB)
    fp16_backup = {name: mod.weight.detach().cpu().clone() for name, mod in linears}

    H_512 = make_hadamard_matrix(512, device)
    val_lut = build_trellis_lut(args.state_bits, device)

    results = {}

    def eval_method(method_name: str, quant_fn=None):
        t0 = time.time()
        mse_sum = 0.0
        norm_sum = 0.0
        if quant_fn is not None:
            for idx, (name, mod) in enumerate(linears):
                w_orig = fp16_backup[name].to(device)
                w_q = quant_fn(w_orig, idx)
                diff = (w_q.float() - w_orig.float())
                mse_sum += (diff * diff).sum().item()
                norm_sum += (w_orig.float() * w_orig.float()).sum().item()
                mod.weight.data.copy_(w_q)
        else:
            for name, mod in linears:
                mod.weight.data.copy_(fp16_backup[name].to(device))
        q_time = time.time() - t0
        rel_rmse = 100.0 * math.sqrt(mse_sum / max(1e-12, norm_sum)) if quant_fn is not None else 0.0
        ppl = measure_ppl(model, tok)
        chats = run_chat(model, tok)
        print(f"\n=== [{method_name}] | encode={q_time:.1f}s | Weight Rel.RMSE={rel_rmse:.2f}% | PPL={ppl:.3f} ===", flush=True)
        for c in chats:
            print(f"  Q: {c['prompt']}\n  A: {c['reply'][:220]}", flush=True)
        results[method_name] = {"encode_s": q_time, "weight_rel_rmse_pct": rel_rmse, "ppl": ppl, "chats": chats}

    # 1. FP16 Reference
    eval_method("FP16 (16.0 bpw)", None)

    # 2. Standard Q4_0 (4.5 bpw)
    eval_method("Q4_0 (4.5 bpw)", lambda w, idx: q4_0_quantize_matrix_gpu(w))

    # 3. Hadamard + Scalar 2-bit (2.0 bpw, no Trellis)
    eval_method("Hadamard + Scalar 2-bit (2.0 bpw)", lambda w, idx: scalar2_hadamard_quantize_matrix_gpu(w, H_512, seed=1000 + idx))

    # 4. Hadamard + Viterbi Trellis-2bit (2.0 bpw)
    eval_method(
        f"Hadamard + Trellis 2-bit ({args.state_bits}b-state, 2.0 bpw)",
        lambda w, idx: viterbi_quantize_matrix_gpu(w, bits=2, state_bits=args.state_bits, H_blk=H_512, val_lut=val_lut, batch_rows=256, seed=1000 + idx),
    )

    # 5. Hadamard + Viterbi Trellis-3bit (3.0 bpw)
    eval_method(
        f"Hadamard + Trellis 3-bit ({args.state_bits}b-state, 3.0 bpw)",
        lambda w, idx: viterbi_quantize_matrix_gpu(w, bits=3, state_bits=args.state_bits, H_blk=H_512, val_lut=val_lut, batch_rows=256, seed=1000 + idx),
    )

    print("\n==================== SUMMARY TABLE (LiquidAI/LFM3-1.7B) ====================", flush=True)
    for k, v in results.items():
        print(f"  {k:46s} | W-RMSE={v['weight_rel_rmse_pct']:5.2f}% | PPL={v['ppl']:7.3f} | encode={v['encode_s']:5.1f}s", flush=True)

    with open(os.path.join(args.out_dir, "lfm3_trellis_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {os.path.join(args.out_dir, 'lfm3_trellis_results.json')}", flush=True)


if __name__ == "__main__":
    main()
