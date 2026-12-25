# Architecture, Design Journey & Technical Reference

This document records **why** `trellis-llm` exists, **how we reasoned through every design decision and dead end**, the **exact binary and mathematical specification** of the formats we built, the **testbench hardware**, and **what remains for future work**.

---

## Part 1: The Engineering Journey (How We Thought Through It)

### 1. The Starting Hypothesis: Beating the DDR4 Memory Wall

This project started from a concrete hardware observation on a desktop CPU (**Intel Core i7-9700KF**, 64 GiB dual-channel DDR4):
- The CPU itself is not slow — it has 8 cores with full 256-bit AVX2 + FMA pipelines.
- Yet LLM token generation (`tg`) runs at ~31 tok/s on a 1.7B `Q4_0` model and ~9 tok/s on a 35B-A3B MoE model because **DDR4 delivers only `37.53 GB/s`**.
- The original brainstorm was:
  > *"Could we compress weights — preferably losslessly, or with a Fourier transform / compact mathematical generator function `f(index) -> weight` — so RAM ships far fewer bytes, and the CPU spends its idle cycles reconstructing weights in cache faster than RAM could deliver them?"*

### 2. The Shannon Entropy Reality Check (Why Lossless Cannot Win)

Before writing a single line of C, we tested the lossless hypothesis directly on real `LFM3-1.7B` weights:

| Source Format | Raw Size | Exact Shannon Entropy Floor | `zlib` Achieved | Hard Theoretical Max Speedup (even at 0 CPU cycles) |
|---|---:|---:|---:|---:|
| `LFM3-1.7B-Q4_0` | `4.500 bpw` | **`4.016 bpw`** (`3.755b` nibbles + `0.261b` scales) | `4.279 bpw` | **`1.120×`** |
| `LFM3-1.7B-F16` | `16.000 bpw` | **`10.544 bpw`** (`1.000` sign + `2.554` exp + `6.990` mant) | — | **`1.517×`** (still `2.34×` bigger than `Q4_0`) |

**Conclusion #1:** Trained neural network weights are already high-entropy pseudo-Gaussian noise. No lossless codec (Huffman, ANS, zstd, Fourier) can shrink `Q4_0` below `4.016 bpw` — a hard `1.12×` ceiling before even paying decompression CPU cycles. To beat `Q4_0` meaningfully while preserving `>= Q4` quality, we needed **structured lossy vector/trellis quantization** where a *tiny* per-weight bitstream drives a *deterministic mathematical generator* inside CPU registers.

That is literally what the original "compact function `f(index) -> weight`" intuition was aiming for — and in information theory, it has a name: **LUT-free Trellis Coded Quantization (QTIP)**.

### 3. Zero-Byte-LUT Trellis Quantization (QTIP on AVX2)

Standard scalar quantization (`Q4_0`, `Q3_K`) quantizes each weight independently, losing up to 1.53 dB (the "shaping loss" of scalar hypercubes vs high-dimensional spheres). **Trellis Coded Quantization** uses a finite-state shift register (`st`) where every `b`-bit symbol shifts into `st` and indexes a high-dimensional Gaussian-shaped codebook.

To avoid killing L1/L2 cache with megabyte lookup tables (which would defeat the entire point of saving memory bandwidth!), we use a **0-byte-LUT compute-based codebook**:
1. **Incoherence Processing (Block-128 Hadamard):** Multiply every 128-element weight block by a deterministic pseudo-random `±1` diagonal sign vector and apply an orthonormal Fast Walsh-Hadamard Transform (`FWHT_128`). Because `H` is orthogonal (`H^T H = I`), applying the *same* cheap sign+`FWHT_128` once to the input activation vector `x` (`O(K log 128)`, amortized over thousands of rows!) preserves the exact inner product:
   $$(H S w) \cdot (H S x) = w \cdot x$$
   Hadamard rotation turns outlier-heavy LLM weights into smooth, i.i.d. Gaussian coordinates — which is why a single tiny Gaussian codebook works across every layer.
2. **4-Instruction AVX2 Hash + 16-Byte `VPSHUFB`:** Given the 16-bit trellis state `st`, compute:
   ```c
   uint16_t h = (uint16_t)(st * MULT16);
   h ^= (uint16_t)(h >> 7);
   int16_t w = GAUSS_Q16[h & 0x0F] + GAUSS_Q16[(h >> 8) & 0x0F];
   ```
   Summing two independent 4-bit Gaussian quantiles (`GAUSS_Q16[16]`, fitting in **one** 16-byte XMM/YMM register via `VPSHUFB`) produces a smooth, zero-mean Gaussian-shaped integer weight in **`[-94, +94]`** with **zero RAM table lookups**.
3. **16-Lane SIMD Parallelism:** Inside each 128-weight block, 16 independent trellis lanes run side-by-side in the 16 `int16` lanes of a single 256-bit AVX2 YMM register.

### 4. Prototype v1 (`TRELLIS3`, `3.125 bpw`) — And the 3 Bugs That Taught Us Everything

Our first end-to-end `TRELLIS3` build on `LFM3-1.7B` worked on the first try — and immediately exposed three major problems:

1. **Register Spilling in AVX2 GEMV (`27.5 → 32.1 tok/s`):**
   - Inspecting GCC disassembly (`objdump`) revealed **35 YMM stack spills** inside the inner loop because too many constants and accumulators were live simultaneously.
   - Refactoring the loop into a clean 1-row, lean-register macro dropped stack refs to **4** and jumped decode speed from `27.5` to `32.1 tok/s`.
2. **8-Step State Reset Penalty (`20.3% → 15.0%` W-RMSE):**
   - In v1, we reset the 10-bit shift register `st = INIT_STATE` at the start of every 128-weight block (every 8 steps). The first 3 steps of every block had restricted state reachability.
   - Switching to **row-continuous trellis state** (initializing `st` once per matrix row, carrying `st` seamlessly across all `K/128` blocks) cut weight reconstruction RMSE from `20.3%` down to `15.0%` at **zero extra bits and zero runtime cost**.
3. **The Rank-Deficient GPTQ Catastrophe (`37.63 → 20.55` PPL):**
   - Shockingly, v1 `TRELLIS3` scored `37.63` PPL on `CONTRIBUTING.md` — *worse* than data-free encoding!
   - Forensics uncovered why: we had collected only **1,726 calibration tokens** for `K = 7,680` FFN down-projections. A Hessian $H = X^T X$ of size `7680 × 7680` estimated from 1,726 tokens has **rank ≤ 1,726** (over 77% nullspace!). GPTQ happily pushed huge quantization errors into the nullspace directions (`32%` weight RMSE!), completely overfitting the tiny calibration text.
   - **Fix (v2):** Collect **65,536 full-rank calibration tokens** (WikiText-2 + diverse technical/code text), use **1-block lookahead GPTQ** (`H_inv` block Cholesky updates), and compute **analytical optimal FP16 block scales** `d` per 128-weight block. Result: `CONTRIBUTING.md` PPL plunged from `37.63` to **`20.55`** (`29.75` on WikiText-2, beating `Q3_K_S`'s `33.13`).

### 5. Cracking Prompt Processing (`pp128`: `58 → 132 → 188 → 256 tok/s`)

Initially, `TRELLIS3` was fast at token generation (`tg128`) but terrible at prompt processing (`pp128 = 58 tok/s` vs `Q4_0`'s `234 tok/s`). Why? During prefill (`B = 128` tokens), `llama.cpp` runs GEMM (matrix-matrix multiply), where weights are reused across many tokens — whereas our kernel was calling 1-token GEMV 128 times, re-decoding the trellis hash 128× redundantly!

We hit two instructive dead ends before finding the winning kernel:
- **Dead End A — 2-row GEMV:** Decoding 2 weight rows simultaneously caused **32 YMM stack spills** and *regressed* `tg128` from `34.33` to `31.64 tok/s`. Reverted.
- **Dead End B — `416 B` dual `qs8 + qs16` activation block:** Storing both `int8` and `int16` copies of activations in `block_q16_h128` pushed a single `K=7680` activation vector (`60 × 416 = 25 KB`) + 4 weight tiles over the 32 KB L1d cache, dropping `tg128` to `27.64 tok/s`. Reverted to a lean **`160 B`** 32-byte-aligned `block_q16_h128` (`int8_t qs[128]` only; GEMV widens on the fly with zero-cost `vpmovsxbw`).
- **The Breakthrough — Zero-Overflow `u = w + 96` `int8` `4×3` L1-Tiled SGEMM:**
  - Notice that every decoded Trellis weight lies strictly in `w ∈ [-94, +94]`.
  - Shifting by `+96` produces an unsigned byte **`u = w + 96 ∈ [2, 190]`**.
  - Quantizing each Hadamard activation block to `q ∈ [-84, +84]` guarantees:
    $$2 \times \max(u) \times \max(|q|) = 2 \times 190 \times 84 = 31{,}920 \le 32{,}767$$
    So AVX2's 32-way-per-cycle **`_mm256_maddubs_epi16(u, q)` (`vpmaddubsw`)** is **mathematically guaranteed never to saturate `int16`**!
  - Subtracting the precomputed bias `96 * sum(q)` (stored once per block as `int32_t sum_q96` inside `block_q16_h128`) recovers the **bit-exact** signed dot product:
    $$\sum u_i q_i - 96 \sum q_i = \sum w_i q_i$$
  - Decoding `K_TILE_BLKS = 16` blocks (2,048 weights) of 4 rows into an L1-resident `uint8` tile (`8 KB`), then multiplying against 3 token columns at a time (`4×3` microkernel with 12 YMM accumulators, zero spills!), jumped `pp128` from **`58 → 256.4 tok/s`** on `LFM3-1.7B` — beating `Q4_0` (`234.5`)!
  - Adding a scattered-pointer variant (`ggml_trellis3_sgemm_tile_ptrs`) hooked directly into GGML's `GGML_OP_MUL_MAT_ID` brought the exact same `4×3` `int8` SGEMM to MoE models (`Qwen4-35B-A3B` `pp128 = 68.56 tok/s`, beating `UD-Q4_K_M`'s `65.14`).

### 6. Scaling to 35B MoE (`Qwen4-35B-A3B`)

Encoding 33.02 billion MoE expert parameters with a pure PyTorch Viterbi loop would have taken hours. On an **RTX 2080 SUPER** (Turing `sm_75`, 8 GiB VRAM), we wrote:
- **`triton_viterbi_trellis3.py`**: a fused Triton CUDA Viterbi dynamic programming kernel running at **~35 million parameters/sec** on the RTX 2080 SUPER.
- **`build_qwen4_trellis3_gguf.py`**: a streaming GGUF-to-GGUF encoder that reads `Q8_0` expert tensors one at a time, encodes them on GPU, and streams out `TRELLIS3` blocks using **`< 1 GiB` host RAM**.
- Total wall-clock time for all **33.02B MoE expert weights** (92% of Shard 1): **15.7 minutes**.
- Patched `qwen4` pre-tokenizer support into `src/llama-vocab.cpp`, and ran end-to-end benchmarks + WikiText-2 perplexity (`7.67` PPL completely data-free vs `7.41` for Unsloth's imatrix `UD-Q4_K_M`, saving `7.09 GiB`!).

### 7. PMU Forensics (`perf stat`) & The Hardware Roofline Discovery

At this point we asked a deeper question:
> *"How much time does our CPU still spend idle, even with Trellis? And can we derive a formula that tells any user the optimal compression for their exact hardware?"*

Running Linux hardware performance counters (`perf stat`) revealed **two critical insights**:

1. **On `Qwen4-35B-A3B`**, `TRELLIS3` only reduced memory stalls from `64.0%` (`UD-Q4_K_M`) to `57.5%` (still 80.3% idle slots!). Counting active bytes per token explained why immediately: `Qwen4-35B-A3B` activates only 8 of 128 experts per token, so **86% of active RAM reads per token were the untouched `Q8_0` dense attention/router layers**!
2. **On `LFM3-1.7B`**, `TRELLIS3-1D` had slashed memory stalls from `67.8%` (`Q4_0`) down to **`25.1%`** (IPC jumped from `0.65` → **`1.60`**!). Why wasn't it even faster? We had hit a **serial compute ceiling**!
   - `TRELLIS3-1D` executes **8 sequential dependent trellis steps per 128-weight block** (`st = ((st << 3) | sym) & 0x3FF`).
   - On Coffee Lake (`i7-9700KF`), that 8-step serial dependency chain capped L2-resident decode throughput at **`83.8 Gweights/s`**.
   - Plugging the i7-9700KF's measured DDR4 bandwidth (`37.53 GB/s`) into the roofline crossover formula:
     $$\text{bpw}^* = \frac{8 \cdot B_{\text{mem}}}{C_{\text{decode}}} = \frac{8 \times 37.53}{83.8} = 3.58\text{ bpw}$$
   - `TRELLIS3-1D` (`3.125 bpw`) had actually crossed slightly *below* `3.58 bpw` into the compute-bound region!

We packaged this exact benchmark into [`tools/trellis_advisor.c`](../tools/trellis_advisor.c) and ran it on both the DDR4 desktop (i7-9700KF) and a DDR5 mini-PC (Ryzen 7 8845HS), immediately predicting why Trellis wins on DDR4 and becomes compute-bound on DDR5 (see chart in [`README.md`](../README.md)).

### 8. The 2D Dual-Weight Breakthrough (`TRELLIS2` → `TRELLIS35`)

Look closely at the 1D hash:
```c
uint16_t h = (uint16_t)(st * MULT16);
h ^= (uint16_t)(h >> 7);
```
`h` is a **16-bit integer containing four 4-bit nibbles** — yet `TRELLIS3-1D` only used nibbles 0 and 2 to emit **1 weight**, throwing nibbles 1 and 3 in the trash!

**2D Dual-Weight Emission** uses all four nibbles of `h` to emit **2 weights `(wa, wb)` per trellis step**:
```c
int16_t wa = GAUSS_Q16[ h        & 0x0F] + GAUSS_Q16[(h >>  8) & 0x0F];
int16_t wb = GAUSS_Q16[(h >>  4) & 0x0F] + GAUSS_Q16[(h >> 12) & 0x0F];
```
- **Half the serial steps** (4 steps instead of 8 per 128-weight block)!
- **+40% higher L2 compute ceiling** on the i7-9700KF (`83.8 → 117.0 Gw/s`), dropping the compute-bound wall from `3.58 bpw` all the way down to **`2.57 bpw`**!

We built two 2D formats on this engine:
1. **`TRELLIS2` (`2.125 bpw`, 4 bits → 2 weights, 34 B / 128 w):**
   - Entire 128-weight block fits in **one single 32-byte AVX2 load** (`_mm256_loadu_si256`) + 2-byte FP16 scale!
   - Became the **#1 fastest quant on DDR4**: `40.08 tok/s` (`tg256`) and `280.47 tok/s` (`pp128`), beating `Q2_K` on speed, size (`578.6 MiB` vs `707.5 MiB`), and WikiText-2 PPL (`53.21` vs `53.85`).
   - *Reality check:* At 2 bits on a 1.7B model, `53.2` PPL is still too degraded for reliable everyday use.
2. **`TRELLIS35` (`3.625 bpw`, 7 bits → 2 weights, 58 B / 128 w) — The Culmination:**
   - Guided directly by the reliability requirement (*"Q4 quality is the floor — trade idle CPU cycles for speed without giving up reliability"*), we built `TRELLIS35` with **7 bits per 2D step** (128 transitions per state in a 12-bit 4,096-state trellis, `3.5 bpw` payload + `0.125 bpw` FP16 scale = **`3.625 bpw`**).
   - Because `3.625 bpw` sits cleanly above `TRELLIS-2D`'s `2.57 bpw` compute wall on DDR4, it stays comfortably memory-paced (`36.5%` mem stalls, `1.38` IPC) while packing **16× more transitions per step** than `TRELLIS3-1D` and **8× more** than `TRELLIS2`.
   - **Result on `LFM3-1.7B`:** `TRELLIS35` **strictly Pareto-dominates `Q4_0` on every single metric** (size, `pp128`, `tg128`, `tg256`, WikiText-2 PPL, `CONTRIBUTING.md` PPL) and beats `Q4_K_M` on both speed (`+10.6%` `tg128`) and size (`-19.5%`)!

### 9. Closing the Loop: `TRELLIS35` on `Qwen4-35B-A3B` (MoE + Dense)

With `TRELLIS35` proven on `LFM3-1.7B`, we brought the two big lessons together on `Qwen4-35B-A3B`:
1. **32-Bucket State Collapse in Triton CUDA (`triton_viterbi_trellis35.py`):** Because `st_next = ((st_prev << 7) | sym7) & 0xFFF`, only the bottom 5 bits of `st_prev` (`32` values!) survive each shift. That shrinks the backtrack buffer 4× and cuts Viterbi work 4× vs `TRELLIS3-1D` — running at **`38.3–39.5M params/sec`** on the RTX 2080 SUPER (`11.48%` mean MoE RMSE, `11.53%` mean dense RMSE) and encoding **all 34.80B params (123 MoE + 391 dense projections) in 16.3 minutes**!
2. **Eliminating the `Q8_0` Dense Bottleneck:** By encoding both the 33.02B MoE experts and the 1.782B dense transformer projections (`attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_*_shexp`, `hc_*`) while preserving `output.weight`, `token_embd`, `F32` routers, and `BF16` indexers/PLE — plus adding `ggml_trellis35_sgemm_tile_ptrs` for scattered-pointer MoE `mul_mat_id` — active DDR4 traffic dropped from `~3.05 GB/tok` down to `~1.96 GB/tok`.
3. **Result on i7-9700KF / DDR4 (`Qwen4-35B-A3B-TRELLIS35`, completely data-free):**
   - **`tg128`:** **`12.56 tok/s`** (`+36.8%` faster than Unsloth `UD-Q4_K_M`'s `9.18`, `+33.5%` faster than `TRELLIS3`'s `9.41`)
   - **`pp128`:** **`74.96 tok/s`** (`+15.1%` faster than `UD-Q4_K_M`'s `65.14`)
   - **Size:** **`15.86 GiB` Shard 1 / `26.58 GiB` total** (`6.18 GiB` smaller than `UD-Q4_K_M`)
   - **WikiText-2 PPL (4,096 tok):** **`7.22 ± 0.42`** (beats Unsloth's imatrix `UD-Q4_K_M` at `7.41 ± 0.44` completely data-free!)
   - **`perf stat`:** Memory stalls dropped from `64.0% → 38.6%`, IPC nearly doubled from `0.56 → 1.08`!

### 10. Breaking the DDR5 & Laptop Ceiling: Native `ggml-vulkan` for UMA iGPUs

Benchmarking four CPUs across DDR4 and DDR5 exposed a second roofline truth:
- **8-core desktop/APU CPUs** (`i7-9700KF` DDR4, `Ryzen 7 8845HS` DDR5 with AVX-512 VNNI) are heavily memory-stalled on `Q4_0` (`68–81%` stalls), so `TRELLIS35` beats `Q4_0` on both.
- **4-core thin-and-light laptops** (`i5-1135G7` 15W Tiger Lake, `i5-7300HQ` Kaby Lake) lack enough CPU cores to outrun 30–38 GB/s DDR4 (`17%` stalls on `Q4_0` for `i5-1135G7` → `TRELLIS35` dropped `-35.5%` on CPU).
- **Yet every modern laptop and mini-PC APU already has a massively parallel integrated GPU bolted directly to that exact same slow DDR4/DDR5 RAM!**

Building a fast `ggml-vulkan` backend for Trellis went through six measured iterations on AMD Radeon 780M (RDNA 3, `wave64`), NVIDIA RTX 2080 SUPER (Turing, `warp32`), and Intel Iris Xe (Tiger Lake GT2, Mesa ANV):

1. **v1 (`46.83 tok/s` `tg128`, `230 tok/s` `pp128` on 780M):** Direct port of 16-lane hash + 16-entry `g_lut` in LDS. Profiling (`GGML_VK_PERF_LOGGER=1`) showed even `TRELLIS2` stalled at `203 us` (`~21 GB/s`) due to 4 bank-conflicting LDS lookups/step and long serial `nb`-block chains.
2. **Dead End — Pure-ALU polynomial/ternary `gauss_q16()` & in-loop fused `FWHT_128`:** Fused in-loop `FWHT_128` (15 barriers/block) halved `tg128` (`46.8 → 22.7 tok/s`), and branchy pure-ALU `gauss_q16()` hurt RDNA 3 by `-33%`. Reverted.
3. **Breakthrough #1 — Random-Access K-Parallelism:** Even though the trellis state carries across block boundaries, the 12-bit state window only spans **2 symbols** (`TRELLIS35`) or **3 symbols** (`TRELLIS2`) — strictly less than one 4-step block! Therefore any thread jumping into block `b_start > 0` reconstructs its **exact** entering state in 2 cycles from block `b_start - 1`. Splitting `K` across `by = 0..1` (`2` K-chunks) cuts serial depth in half with only 1 extra block read per row.
4. **Breakthrough #2 — Exact `16,384` B Pinned On-Chip LDS LUT (`st_lut[4096]` in `f16vec2`) + Persistent Workgroups:**
   - Every decoded `(wa, wb)` pair is an exact integer in `[-94, +94]` — 100% bit-exact in `f16vec2` (`4,096 × 4 B = 16,384 B` = exact `16.00 KB`).
   - Reading `st_lut[4096]` from global VRAM (v4) thrashed RDNA 3's 32 KB L1D (`64.3 → 48.7 tok/s`); recomputing it per workgroup (v3) wasted `~29 us` on `m=7680` (480 WGs).
   - **Solution (v5/v6):** Precompute the 18 KB LUT (`4096 × f16vec2` + `1024 × f16`) once in a device buffer (`device->trellis_lut_buf`), launch CU-aligned persistent workgroups (`48/64` on UMA, `128/144` on dGPU), copy `st_lut[4096]` into LDS **once** via 8 coalesced `f16vec4` loads/thread, and stream across all `M` tiles with zero L1D contention and `< 0.5 us` total LUT overhead!
   - Eliminating the 256-byte fallback reduction buffer via compile-time `#if USE_SHUFFLE` kept LDS at **exactly `16,384 B`** (`4` WGs/CU on RDNA 3's 64 KB LDS, `3` WGs/SM on Turing's 48 KB SMEM) — lifting Radeon 780M `TRELLIS35` to **`67.81 tok/s`** (beating `Q4_0` `66.05` and `Q4_K_M` `63.62`) and `TRELLIS2` to **`81.69 tok/s`** (`+23.7%` vs `Q4_0`, `+28.4%` vs `Q4_K_M`)!
5. **Breakthrough #3 — Matrix Core (`KHR_coopmat` / `NV_coopmat2`) Prefill + `prealloc_y` FWHT Caching:**
   - For `N >= 16`, `dequant_trellis_f16.comp` decodes rotated weights `W_rot` directly to FP16 (no inverse FWHT!) while `trellis_fwht128_f16` rotates `B` to FP16 (cached in `ctx->prealloc_y` across `Q/K/V` and `gate/up`), then dispatches `ggml-vulkan`'s native `F16 × F16` Matrix Core GEMM — jumping `pp128` **`3.2×`** on Radeon 780M (`230 → 753 tok/s`) and **`6.4×`** on RTX 2080 SUPER (`567 → 3,600–3,838 tok/s`).
6. **Intel Mesa ANV Portability Fix (`0889c2f`):** Testing on Tiger Lake Iris Xe caught a classic Intel ANV subgroup bug (dynamic SIMD16/32 subgroup selection miscompiling `subgroupShuffleXor(v, 16u)` without explicit subgroup-size control). Switching to a **1D workgroup (`local_size_x = 256`)** and selecting the `USE_SHUFFLE=0` shared-memory reduction variant on `VK_VENDOR_ID_INTEL` made Intel Iris Xe **100% token-for-token identical to CPU**, lifting `TRELLIS35` `+11.8%` over the 15W CPU (`13.75 → 15.37 tok/s`) and putting `TRELLIS2` (`17.80 tok/s`) `+12.8%` ahead of `Q4_K_M` (`15.78 tok/s`).
7. **35B MoE on an Integrated GPU:** On `loowr-nix` (32 GiB RAM), `Qwen4-35B-A3B-UD-Q4_K_M` (~34 GiB) cannot fit in memory, whereas `Qwen4-35B-A3B-TRELLIS35` (`26.58 GiB`) offloads all 40 layers (`-ngl 99`) to the Radeon 780M iGPU and runs at **`23.13 tok/s` `tg64` / `102.25 tok/s` `pp128`** (`1.59×` decode / `2.64×` prefill over the 8c Zen 4 AVX-512 CPU), verified token-for-token exact against CPU!

---

## Part 2: Exact Binary & Mathematical Specification

All Trellis formats operate on **`QK = 128`** weights per block, divided into **16 parallel SIMD lanes** (`lane = 0..15`), using the same shared 16-entry Gaussian quantile table and Block-128 Hadamard sign sequence:

```c
// Shared 16-entry Gaussian codebook (sums of two entries live strictly in [-94, +94])
static const int8_t TRELLIS3_GAUSS_Q16[16] = {
    -47, -33, -25, -19, -14, -10, -6, -2,
      2,   6,  10,  14,  19,  25, 33, 47
};

// Deterministic ±1 diagonal sign vector for i in 0..127 (applied before FWHT_128)
static inline float trellis3_sign_128(int i) {
    return (((uint32_t)(i + 1) * 0x9E3779B9u) >> 31) ? -1.0f : 1.0f;
}
```
The orthonormal `FWHT_128` scales by `1 / sqrt(128)` (`0.08838834764831845f`).

### GGML Type Registry (`ggml/include/ggml.h` & `ggml/src/ggml-common.h`)

| Enum Name | ID | `QK` | Block Size | Bits/Weight | Trellis Topology | State Bits / Init / Mult | Step Update |
|---|---:|---:|---:|---:|---|---|---|
| `GGML_TYPE_TRELLIS3` | `44` | 128 | **50 B** (`2B d + 48B qs`) | **3.125** | 1D: 8 steps × 3b → 1 w/step | 10b (`0x3FF`), `55`, `0x9E37` | `st = ((st << 3) \| sym3) & 0x3FF` |
| `GGML_TYPE_Q16_H128` | `45` | 128 | **160 B** (`4B d + 4B sum_q96 + 128B qs + 24B pad`) | 10.0 *(runtime act)* | Paired activation block | N/A | `qs[j] = round(x_rot[j] / d) ∈ [-84, +84]` |
| `GGML_TYPE_TRELLIS2` | `46` | 128 | **34 B** (`2B d + 32B qs`) | **2.125** | 2D: 4 steps × 4b → 2 w/step | 12b (`0xFFF`), `55`, `0x9E37` | `st = ((st << 4) \| sym4) & 0xFFF` |
| `GGML_TYPE_TRELLIS35` | `47` | 128 | **58 B** (`2B d + 56B qs`) | **3.625** | 2D: 4 steps × 7b → 2 w/step | 12b (`0xFFF`), `55`, `0x9E37` | `st = ((st << 7) \| sym7) & 0xFFF` |

### Bit Packing Layouts (`block_*.qs`)

1. **`block_trellis3` (`qs[48]`, 3 bytes per lane = 24 bits = 8 steps × 3 bits):**
   - Planar across the 16 lanes for direct AVX2 loads: `qs[0..15]` = byte 0 of each lane, `qs[16..31]` = byte 1, `qs[32..47]` = byte 2.
   - For lane `l`, `bits24 = qs[l] | (qs[16+l] << 8) | (qs[32+l] << 16)`. Step `s ∈ 0..7` uses `(bits24 >> (3*s)) & 7`, writing weight index `s * 16 + l`.
2. **`block_trellis2` (`qs[32]`, 2 bytes per lane = 16 bits = 4 steps × 4 bits):**
   - Interleaved `uint16_t[16]` directly loadable with a single `_mm256_loadu_si256(qs)`.
   - For lane `l`, `bits16 = qs[2*l] | (qs[2*l+1] << 8)`. Step `s ∈ 0..3` uses `(bits16 >> (4*s)) & 0xF`, writing `wa` at `s*32 + l` and `wb` at `s*32 + 16 + l`.
3. **`block_trellis35` (`qs[56]`, 28 bits per lane = 4 steps × 7 bits):**
   - `qs[0..31]`: `uint16_t lo[16]` (bits 0..15 of each lane — loaded in 1 AVX2 load).
   - `qs[32..47]`: `uint8_t b2[16]` (bits 16..23 of each lane — 1 `vpmovzxbw` load).
   - `qs[48..55]`: 8 packed bytes holding the top 4 bits (bits 24..27) of all 16 lanes (`lane 0..7` in low nibbles, `lane 8..15` in high nibbles).
   - Symbols: `s0 = lo & 0x7F`, `s1 = (lo >> 7) & 0x7F`, `s2 = ((lo >> 14) | (b2 << 2)) & 0x7F`, `s3 = ((b2 >> 5) | (hi4 << 3)) & 0x7F`.
   - Step `s ∈ 0..3` writes `wa` at `s*32 + l` and `wb` at `s*32 + 16 + l`.
4. **Row-Continuous State:** In all three formats, `st[0..15]` is initialized **once at the start of every matrix row** (`i = 0`) and carried across all `nb = K / 128` blocks in that row.

### Modified Files in `llama.cpp` (`patches/llama-trellis.patch`)

17 files total (commit `0889c2f` on branch `trellis-v1` over `372dc5c`):
- `ggml/include/ggml.h` — adds enum values `44..47` (`TRELLIS3`, `Q16_H128`, `TRELLIS2`, `TRELLIS35`).
- `ggml/src/ggml-common.h` — struct definitions (`block_trellis3`, `block_q16_h128`, `block_trellis2`, `block_trellis35`) + shared constants.
- `ggml/src/ggml-quants.h`, `ggml/src/ggml-quants.c` — scalar `dequantize_row_*`, `quantize_row_q16_h128_ref`, Hadamard helpers.
- `ggml/src/ggml.c` — `type_traits` table registration.
- `ggml/src/ggml-cpu/quants.h`, `ggml/src/ggml-cpu/arch/x86/quants.c` — AVX2 `FWHT_128` activation quantizer, zero-spill AVX2 + **AVX-512 BW+VL+VNNI** GEMV kernels (`2`-row `TRELLIS35`, `4`-row `TRELLIS2`, `vpdpwssd`, plus portable scalar `#else` fallbacks for all 3 formats!), `u = w + 96` L1-tiled `int8` SGEMM kernels (`4×3` `vpmaddubsw` AVX2 / `4×6` `vpdpbusd` AVX-512 VNNI), and scattered-pointer MoE `ggml_trellis3_sgemm_tile_ptrs` + `ggml_trellis35_sgemm_tile_ptrs`.
- `ggml/src/ggml-cpu/ggml-cpu.c` — `type_traits_cpu` wiring + `ggml_compute_forward_mul_mat` / `mul_mat_id` SGEMM dispatch.
- `ggml/src/ggml-cpu/ops.cpp` — exhaustive `switch` entries for the 4 new types (zero `-Wswitch` warnings).
- `ggml/src/ggml-vulkan/ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `vulkan-shaders/vulkan-shaders-gen.cpp`, `vulkan-shaders/{trellis_fwht128,mul_mat_trellis,dequant_trellis_f16}.comp` — native Vulkan compute backend (`USE_SHUFFLE=1` exact 16 KB LDS for AMD/NVIDIA + `USE_SHUFFLE=0` portable shared reduction for Intel Mesa ANV, persistent CU-aligned WGs, `MUL_MAT_ID` MoE, `prealloc_y` FWHT caching, and `dequant_trellis_f16` + `KHR_coopmat`/`NV_coopmat2` prefill).
- `src/llama-model-loader.cpp` — allow loading Trellis tensor types.
- `src/llama-vocab.cpp` — upstream-compatible `qwen4` pre-tokenizer support (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `ignore_merges = true`, `clean_spaces = false`).

---

## Part 3: Testbench Hardware & Verification Suite

### Benchmark Systems
| Role | Hardware | Key Specs |
|---|---|---|
| **Primary CPU Inference Testbench** | Intel Core i7-9700KF (Coffee Lake) | 8c/8t, AVX2 + FMA + F16C, 12 MiB L3, 64 GiB dual-channel DDR4 (`37.53 GB/s` sustained) |
| **APU DDR5 CPU + iGPU Testbench** | AMD Ryzen 7 8845HS + Radeon 780M (Zen 4 / RDNA 3) | 8c AVX-512 VNNI + 12-CU RDNA 3 iGPU (`KHR_coopmat`, 26 GiB UMA), 32 GiB DDR5 (`51.90 GB/s` CPU / `~73 GB/s` GPU) |
| **15W Laptop CPU + iGPU Testbench** | Intel Core i5-1135G7 + Iris Xe (Tiger Lake GT2) | 4c AVX-512 VNNI + 80-EU Iris Xe (`Mesa ANV`, 15W TDP), DDR4 (`37.7 GB/s`) |
| **GPU Encoder + dGPU Contrast** | NVIDIA RTX 2080 SUPER (Turing `sm_75`) | 8 GiB GDDR6 (`496 GB/s`), PyTorch `2.6.0+cu124`, Triton `3.2.0` |

### Verification Suite (`tests/`)
Run `./tests/run_tests.sh /path/to/llama-trellis` after building `llama-trellis` to verify all 5 C unit tests:
- `test_t3_v3.c`: bit-exact AVX2 `Q16_H128` (`max_int8_diff=0`, `max_sum_q96_diff=0`), `TRELLIS3` GEMV vs scalar dequant (`rel_err < 1e-6`), and `4×3` SGEMM vs GEMV across non-multiple shapes (`9×11`, `K=2560`).
- `test_t3_moe.c`: `TRELLIS3` scattered-pointer MoE `4×3` SGEMM vs GEMV (`13×7`, `K=2048`).
- `test_t2.c`: `TRELLIS2` GEMV vs scalar dequant & `4×3` SGEMM vs GEMV.
- `test_t35.c`: `TRELLIS35` GEMV vs scalar dequant & `4×3` SGEMM vs GEMV.
- `test_t35_moe.c`: `TRELLIS35` scattered-pointer MoE `4×3` SGEMM vs GEMV (`13×7`, `K=2048`, `max_abs_diff = 2.86e-6`).

---

## Part 4: Future Roadmap & Open Opportunities

1. **Importance-weighted (`imatrix`) `TRELLIS35` on `Qwen4-35B-A3B`:**
   - Even completely data-free, `TRELLIS35` already hit `7.22` WikiText-2 PPL (beating `UD-Q4_K_M`'s `7.41`). Passing column importance weights (`col_w`) from a quick calibration pass into `triton_encode_rows_trellis35` (the `cwa`/`cwb` hook is already built into the Triton kernel!) should push PPL below `7.0` at zero runtime cost.
2. **Optional `output.weight` (`lm_head`) `TRELLIS35` experiment:**
   - Currently `output.weight` stays `Q8_0` (`0.54 GB/tok` = ~27% of remaining active decode traffic). Testing `--encode-output` would drop active bytes to `~1.65 GB/tok` (~`14+ tok/s`) if the PPL delta is acceptable.
3. **Proper `LLAMA_FTYPE` enum + native `llama-quantize` support:**
   - Register `LLAMA_FTYPE_MOSTLY_TRELLIS35`, `TRELLIS3`, `TRELLIS2` so `llama-bench` reports accurate format names instead of inheriting `F16`/`Q8_0` from the source GGUF header.
4. **ARM NEON / Apple Silicon ports:**
   - AVX-512 BW+VL+VNNI is now implemented (`+25.8%` `pp128` on `TRELLIS35` and `+28.4%` `pp128` / `+5.2%` `tg128` on `TRELLIS2` on Zen 4 DDR5).
   - ARM NEON (`vtbl` + `sdot`/`udot`) would bring `TRELLIS35` to Raspberry Pi / SBCs / ARM servers.

---

## 10. Trellis v2: `QK = 256` (32-Lane), `1.18×` Loading, `TRELLIS25`, and `UD-TRELLIS` Mixed Precision

To push Trellis beyond v1 (`QK=128`) on both AVX-512 / Vulkan hardware and MoE memory footprints, we ran a systematic 3-prong ablation study before writing any runtime C++/GLSL code.

### 10.1 What Ablations Disproved (Skipped!)
1. **2-sided `FWHT_256`:** `+0.000 dB` over 1-sided right Hadamard on real LLM weight matrices (no benefit for 2× transform cost).
2. **2-table / 3-term finer Gaussian codebooks:** `+0.000 dB` (the 2-term sum of 16-entry `GAUSS_Q16` already matches a 2D Gaussian tightly).
3. **`L = 14` state bits (16,384 states):** Only `+0.16 dB` for 4× Viterbi cost and breaking the exact `16,384 B` Vulkan LDS pin.
4. **Rank-16 SVD residual:** Actually costs `+0.25–1.00 bpw` on real tensors — strictly worse than spending bits directly on trellis symbols.
5. **Applying raw `imatrix` `col_w` in the Hadamard-rotated domain:** A critical mathematical trap we caught and verified — because `FWHT_256` mixes all 256 columns orthogonally, raw original-domain `col_w` spikes (up to `483×`) weight random rotated coordinates and blow up RMSE from `11% → 35%`. In rotated space all coordinates inside a block have equal analytical weight; `imatrix` should be used for **tensor-level `UD-TRELLIS` mixed-precision allocation** (or full Hessian-GPTQ in rotated space).

### 10.2 What Ablations Proved (Shipped in v2, commit `1c6045e`)
1. **`1.18×` Optimal Encoder Loading (`d_init = 1.18 * rms / std_cb`):** Free **`+0.32 to +0.36 dB`** SNR across every trellis format with zero decode changes (`TRELLIS35-128` drops `11.25% → 10.84%` RMSE, beating `Q4_0`'s `11.03%`; `TRELLIS35-256` drops `11.54% → 11.07%`).
2. **3 New Backward-Compatible GGML Types (`QK = 256`, 32 independent lanes):**
   - `GGML_TYPE_Q16_H256` (ID `48`, `320 B/256w`): Block-256 sign+FWHT (`scale = 1/16 = 0.0625`), `int8 qs[256] ∈ [-84, 84]`, `float d`, `int32_t sum_q96`, 56 B zero padding.
   - `GGML_TYPE_TRELLIS25` (ID `49`, `82 B/256w`, **`2.5625 bpw`**): 32 lanes × 4 steps × 5b/2w (128-bucket Viterbi collapse), `~21%` RMSE (`+3.1 dB` cleaner than `TRELLIS2`).
   - `GGML_TYPE_TRELLIS35_256` (ID `50`, `114 B/256w`, **`3.5625 bpw`**): 32 lanes × 4 steps × 7b/2w (32-bucket Viterbi collapse), `~10.95–11.04%` RMSE.
3. **Why 32 Lanes Fit Hardware Naturally:**
   - **AVX-512 BW+VL+VNNI (`loowr-nix` Zen 4):** All 32 lanes fit inside **one single 512-bit ZMM register** (`32 × int16`), eliminating cross-row `inserti64x4` packing (`+17–19%` L2 compute ceiling → `LFM3-1.7B` `TRELLIS35-256` jumps `+7.1%` over `TRELLIS35-128` to **`50.77 tok/s`** `tg128` and **`403.64`** `pp128`; `TRELLIS25` hits **`54.67`** `tg128` / **`512.12`** `pp128`!).
   - **AVX2 (`dpx` i7-9700KF):** Holding both 16-lane halves simultaneously initially spilled 22 YMM registers to the stack (`28.35 tok/s`). Rewriting the AVX2 GEMV loops (`trellis256_x86.inc`) to share one `acc` + one `sum`, defer `hi` loads to step 3, reload `b2` at steps 2–3, and prevent GCC `vpaddd` reassociation cut disassembly from **22 stack vmovs → 0 stack vmovs (zero stack frame)**, lifting `LFM3-1.7B` to **`34.37 tok/s`** (`TRELLIS35-256`) and **`39.76 tok/s`** (`TRELLIS25`).
   - **Vulkan (`mul_mat_trellis256.comp`):** 1D 256-thread workgroup = 32 lanes × 8 row-groups with **zero K-splitting**, exact `16,384 B` LDS for AMD/NVIDIA (`USE_SHUFFLE=1`) + `_shmem` for Intel ANV. On AMD Radeon 780M, `LFM3-1.7B` `TRELLIS35-256` jumps `+4.8%` over `TRELLIS35-128` to **`70.67 tok/s`** (`+6.7%` vs `Q4_0`, `+11.1%` vs `Q4_K_M`) and `TRELLIS25` hits **`80.99 tok/s`** (`+22.3%` vs `Q4_0`).
4. **`Qwen4-35B-A3B-UD-TRELLIS` (`13.12 GiB` Shard 1 / `23.84 GiB` Total):**
   - `imatrix` sensitivity analysis (16 chunks × 512 tok, 88.5% expert coverage) showed `ffn_down_exps` (`120×` top-1%/med) and `ffn_down_shexp` (`162×`) are 10× more outlier-sensitive than `ffn_gate_exps`/`ffn_up_exps` (`12.1×`, `22.01B` params = 66.7% of MoE). Moreover, on short `K=512` (`ffn_down_exps`), `QK=128` (`11.45%` RMSE) beats `QK=256` (`12.79%`).
   - Encoding `ffn_gate_exps` + `ffn_up_exps` in `TRELLIS25`, `ffn_down_exps` + `ffn_down_shexp` + `hc_*_up` in `TRELLIS35-128`, and major `K >= 1024` 2D dense layers in `TRELLIS35-256` took **9.2 minutes** on an RTX 2080 SUPER (`1,001.7 MiB` peak host RSS):
     - **Size:** **`13.12 GiB`** Shard 1 / **`23.84 GiB`** total (`-2.74 GiB` vs `TRELLIS35`, **`-8.92 GiB` / `-40.5%` vs `UD-Q4_K_M`**).
     - **WikiText-2 PPL (4,096 tok):** **`7.55 ± 0.45`** (within `0.14` of `UD-Q4_K_M`'s `7.41 ± 0.44`, beating `TRELLIS3`'s `7.67 ± 0.45`).
     - **Speed:** **`23.70 tok/s` `tg64` / `113.28 tok/s` `pp128`** on AMD Radeon 780M (`+2.5%` / `+10.8%` over `TRELLIS35`); **`15.47` / `48.21`** on Ryzen 7 8845HS AVX-512 (`+6.6%` / `+24.6%`); **`11.41` / `76.32`** on `dpx` i7-9700KF DDR4 AVX2 (`+24.3%` tg / `+17.2%` pp over `UD-Q4_K_M`).

### 10.3 Pre-Hadamard Diagonal AWQ Folding vs. Full 65K Hessian-GPTQ + `1.18×` Loading
To test whether diagonal `imatrix` importance can help *before* Hadamard rotation (zero extra runtime instructions by folding $1/s$ into preceding RMSNorms and SwiGLU `ffn_up` rows), we compared 11-second pre-Hadamard AWQ (`s_j = in_sum2_j^{0.35}`) against full 65K Hessian-GPTQ + `1.18×` loading on `LFM3-1.7B` (24,576-token / 48-chunk WikiText-2 PPL):
- `F16`: `17.18 ± 0.47` | `Q4_K_M`: `17.62 ± 0.49` | `Q4_0`: `19.81 ± 0.56`
- `TRELLIS35-256` (data-free `1.18×`): `20.77 ± 0.60` → **`TRELLIS35-256-AWQ` (`11s`):** **`19.53 ± 0.55`** (`-1.24` PPL, beats `Q4_0` with zero Hessians!)
- `TRELLIS25` (data-free `1.18×`): `49.70 ± 1.64` → **`TRELLIS25` (`cauchy 0.35`):** **`39.08 ± 1.24`** (`-10.63` PPL, still too degraded for 1.7B daily use)
- **`TRELLIS35-256-GPTQ118` (65K GPTQ + `1.18×`):** **`18.64 ± 0.52`** (`-0.89` vs AWQ, `-1.17` vs `Q4_0`, beats v1 `TRELLIS35-128` `18.81`)
- **`TRELLIS35-128-GPTQ118` (65K GPTQ + `1.18×`):** **`18.34 ± 0.51`** (`-1.47` vs `Q4_0`, closest to `Q4_K_M` `17.62`)
- On `Qwen4-35B-A3B-UD-TRELLIS`, exact Hyper-Connections (`build_hc_mix`) + per-expert SwiGLU folding (verified `< 4.5e-7` relative error in FP32) eliminated the P1/P3 greedy repetition loops and enabled a complete `merge_intervals` on P4, but left 8-chunk WikiText-2 PPL flat (`7.59` vs `7.56`) due to 16-chunk `imatrix` sparsity across 256 experts and shared `hc_mix` compromise scales. `TRELLIS35` (`7.22` PPL) remains the recommended `Qwen4` daily driver.

### 10.4 `TRELLIS35-Q6D` (`Q6_K` Dense + `TRELLIS35` MoE) & Native MTP Speculative Decoding
Testing higher bitrates (`TRELLIS4` @ `4.0625 bpw` = `21.6 dB` ≈ `Q4_K_M`; `TRELLIS45` @ `4.5625 bpw` = `24.0–24.6 dB` vs `Q6_K`'s `34.0 dB`) confirmed Shannon's rate-distortion limit: uniform `~4 bpw` cannot match `Q6_K` uniformly, and real LLM weights have negligible neighbor (`0.0018` bits) or cross-expert (`0.001` cosine sim) correlation for lossless bit-level compression.

However, keeping the 33B MoE bulk in `TRELLIS35` while upgrading only the 391 2D dense projections (`1.78B`) + `output.weight` (`0.51B`) to `Q6_K` (`imatrix`) via `encoders/build_qwen4_trellis35_q6d.py` (`+0.49 GiB` → `16.35 GiB` Shard 1 / `27.07 GiB` total) produced our best `Qwen4-35B-A3B` build:
- **WikiText-2 PPL (4,096 tok):** **`6.93 ± 0.40`** (beating `UD-Q4_K_M` `7.41`, `TRELLIS35` `7.22`, and `UD-Q3_K_XL` `7.01`), and the only model to cleanly solve P2 train math (`1:30 PM`) with top-tier prose on P5.
- **Speed:** `10.74` `tg128` / `76.09` `pp128` on `dpx` DDR4 (`+17%` faster and `25.8%` smaller than `UD-Q4_K_M`), and `21.16` `tg64` / `103.66` `pp128` on AMD Radeon 780M (`-ngl 99`, fits in 32 GiB RAM).
- **Native MTP (`--spec-type draft-mtp`, embedded `blk.40.*`):** On `dpx`, `TRELLIS35-Q6D + MTP` hit **`87.5%` acceptance / `16.01 tok/s`** at `n=3` on Python code (`+49%`, `1.74×` over `UD-Q4_K_M` without MTP) and **`59.8%` acceptance / `11.94 tok/s`** at `n=2` on open-ended prose (`+11.2%` over no-MTP, aided by the smaller `415 MB` `Q6_K` `output.weight`). `TRELLIS35 + MTP` reached `17.01 tok/s` (`86.3%` acceptance) on code vs `UD-Q4_K_M + MTP`'s `13.53 tok/s` (`79.3%`).
