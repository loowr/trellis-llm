# `trellis-llm`

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

Custom Zero-LUT Trellis Coded Quantization (TCQ) formats and CPU/Vulkan kernels for `llama.cpp`, inspired by [QTIP](https://arxiv.org/abs/2406.11235) and Ungerboeck Trellis Coded Quantization.

**What this is for:** Single-batch (`batch = 1`) local LLM inference on memory-bandwidth-bound DDR4/DDR5 CPUs and unified-memory iGPUs. It shrinks weight transfers from RAM and spends idle CPU/iGPU cycles reconstructing weights on the fly using a 16-byte register codebook and a fast Hadamard rotation.

**What this is NOT for:**
- **Not lossless.** Quality is roughly `Q4_0`-level at `~3.6 bpw` (`TRELLIS35`), worse than `Q4_K_M` on small dense models, and unusable at `2.1–2.6 bpw` on small dense models (`TRELLIS2`, `TRELLIS25`).
- **Not for multi-request batching or fast GDDR6 discrete GPUs.** Once compute rather than RAM bandwidth becomes the bottleneck, Trellis is slower than standard `Q4_0` / `Q4_K_M`.

For the full technical history, binary block layouts, and failed experiments, see [docs/ARCHITECTURE_AND_JOURNEY.md](docs/ARCHITECTURE_AND_JOURNEY.md).

---

## Formats Overview

All formats use a 12-bit trellis state (`4,096` states) with a 16-entry Gaussian codebook kept in registers (CPU) or exact 16 KB LDS (Vulkan), paired with blockwise Hadamard rotations (`Q16_H128` or `Q16_H256`).

| Format | GGML ID | Block (`QK`) | Bits/Weight | Status & Intended Use |
|---|---:|---:|---:|---|
| `TRELLIS35` | `47` | 128 (16 lanes) | 3.625 | **Recommended (best quality).** Usable daily driver: beats `Q4_0` on `LFM3-1.7B` (`18.34` vs `19.81` 48-chunk PPL with 65K GPTQ + `1.18×` loading) and matches/beats `UD-Q4_K_M` PPL with zero loops on `Qwen4-35B-A3B`. |
| `TRELLIS35_256` | `50` | 256 (32 lanes) | 3.5625 | **Recommended (fastest usable on AVX-512 / Radeon 780M).** With 65K GPTQ + `1.18×` loading (`18.64` 48-chunk PPL), beats `Q4_0` (`19.81`) and v1 `TRELLIS35` (`18.81`). Pre-Hadamard AWQ (`11s`, zero Hessians) also beats `Q4_0` (`19.53`). |
| `TRELLIS25` | `49` | 256 (32 lanes) | 2.5625 | **Experimental.** Unusable on all layers of a 1.7B dense model. Tested on MoE `gate`/`up` experts (`UD-TRELLIS`), where it cuts size further (`-2.74 GiB`) at slightly higher PPL (`7.55–7.59`). |
| `TRELLIS3` | `44` | 128 (16 lanes) | 3.125 | **Legacy v1** 1D trellis; superseded by `TRELLIS35`. |
| `TRELLIS2` | `46` | 128 (16 lanes) | 2.125 | **Benchmark artifact only.** Unusable for real chat or coding on 1.7B (severe hallucinations and loops). |

---

## Benchmarks

Every table below uses the same column layout so speed is always shown alongside file size, apples-to-apples WikiText-2 perplexity, and qualitative behavior.

- **`LFM3-1.7B` WikiText-2 PPL:** All models measured on the identical file (`wikitext2_test.txt`, `--chunks 48`, 24,576 tokens, `-fa 1`). Lower is better.
- **`Qwen4-35B-A3B` WikiText-2 PPL:** All models measured on the identical file (`wikitext2_test.txt`, `--chunks 8`, 4,096 tokens, `-fa 1`). Lower is better.
- **Throughput:** Measured with `llama-bench -fa 1 -p 128 -n 128 -r 3` (except `loowr-nix` Qwen4 which used `-n 64 -r 2`). Models sharing a block format (`TRELLIS35` vs `TRELLIS35-128-GPTQ118`, or `TRELLIS35-256` vs `TRELLIS35-256-AWQ`/`GPTQ118`) have identical runtime speed.

### 1. `LFM3-1.7B` — Desktop DDR4 CPU (Intel i7-9700KF, 8t AVX2, 37.5 GB/s)

| Model | Size | WikiText-2 PPL (24k tok) | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `F16` | 3.22 GiB | 17.18 ± 0.47 | Reference | 211.55 | 10.40 |
| `Q4_K_M` | 1.02 GiB | 17.62 ± 0.49 | Best quality | 267.83 | 30.33 |
| `TRELLIS35-128-GPTQ118` *(65K GPTQ + `1.18×`)* | 841 MiB | 18.34 ± 0.51 | Usable (beats `Q4_0`) | 259.81 | 33.71 |
| `TRELLIS35-256-GPTQ118` *(65K GPTQ + `1.18×`)* | 830 MiB | 18.64 ± 0.52 | Usable (beats `Q4_0`) | 262.28 | 34.37 |
| `TRELLIS35` *(v1 65K GPTQ, `1.0×`)* | 841 MiB | 18.81 ± 0.53 | Usable (beats `Q4_0`) | 259.81 | 33.71 |
| `TRELLIS35-256-AWQ` *(11s AWQ + `1.18×`)* | 830 MiB | 19.53 ± 0.55 | Usable (11s, zero Hessians) | 262.28 | 34.37 |
| `Q4_0` | 993 MiB | 19.81 ± 0.56 | Usable | 237.35 | 31.49 |
| `TRELLIS35-256` *(11s data-free + `1.18×`)* | 830 MiB | 20.77 ± 0.60 | Usable (softer nuance) | 262.28 | 34.37 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 38.18 ± 1.19 | Unusable (hallucinates) | 265.10 | 40.82 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 49.70 ± 1.64 | Unusable (loops/fails) | 266.00 | 39.76 |

*Notes:*
- With 65K Hessian-GPTQ + `1.18×` optimal loading, both `TRELLIS35-128-GPTQ118` (`18.34`) and `TRELLIS35-256-GPTQ118` (`18.64`) beat `Q4_0` (`19.81`) by `1.17–1.47` PPL while being 15–16% smaller and faster (`+7–9%` `tg128`, `+9–10%` `pp128`). Even 11-second zero-Hessian pre-Hadamard AWQ (`19.53`) beats `Q4_0`.
- Compared to `Q4_K_M` (`17.62`), `TRELLIS35` is faster at `tg128` (`+11–13%`) and 19% smaller, but **still trails `Q4_K_M` on perplexity (`+0.72` to `+1.02` PPL)** and is slightly slower on `pp128`.
- `TRELLIS25` and `TRELLIS2` are included only to show the speed-vs-quality cliff; neither is usable for real work.

### 2. `LFM3-1.7B` — Mini-PC DDR5 CPU (AMD Ryzen 7 8845HS, 8t AVX-512 VNNI, 51.9 GB/s)

| Model | Size | WikiText-2 PPL (24k tok) | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `Q4_K_M` | 1.02 GiB | 17.62 ± 0.49 | Best quality | 333.29 | 43.49 |
| `TRELLIS35-128-GPTQ118` *(65K GPTQ + `1.18×`)* | 841 MiB | 18.34 ± 0.51 | Usable (beats `Q4_0`) | 397.22 | 47.39 |
| `TRELLIS35-256-GPTQ118` *(65K GPTQ + `1.18×`)* | 830 MiB | 18.64 ± 0.52 | Usable (beats `Q4_0`) | 403.64 | 50.77 |
| `TRELLIS35-256-AWQ` *(11s AWQ + `1.18×`)* | 830 MiB | 19.53 ± 0.55 | Usable (11s, zero Hessians) | 403.64 | 50.77 |
| `Q4_0` | 993 MiB | 19.81 ± 0.56 | Usable | 348.35 | 43.53 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 38.18 ± 1.19 | Unusable (hallucinates) | 335.33 | 54.48 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 49.70 ± 1.64 | Unusable (loops/fails) | 512.12 | 54.67 |

*Notes:* On AVX-512, 32-lane `QK=256` fits in a single ZMM register (`+7.1%` `tg128` over `QK=128`, `+16.6%` over `Q4_0`/`Q4_K_M`), while `TRELLIS35-256-GPTQ118` (`18.64` PPL) beats `Q4_0` (`19.81`) and trails `Q4_K_M` (`17.62`) by `1.02` PPL.

### 3. `LFM3-1.7B` — Vulkan GPUs (`-DGGML_VULKAN=ON -ngl 99 -fa 1`)

#### AMD Radeon 780M iGPU (RDNA 3, DDR5 UMA)

| Model | Size | WikiText-2 PPL (24k tok) | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `Q4_K_M` | 1.02 GiB | 17.62 ± 0.49 | Best quality | 1,104.7 | 63.62 |
| `TRELLIS35-128-GPTQ118` *(65K GPTQ + `1.18×`)* | 841 MiB | 18.34 ± 0.51 | Usable (beats `Q4_0`) | 751.9 | 67.44 |
| `TRELLIS35-256-GPTQ118` *(65K GPTQ + `1.18×`)* | 830 MiB | 18.64 ± 0.52 | Usable (beats `Q4_0`) | 754.9 | 70.67 |
| `Q4_0` | 993 MiB | 19.81 ± 0.56 | Usable | 1,317.3 | 66.22 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 38.18 ± 1.19 | Unusable (hallucinates) | 757.3 | 81.29 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 49.70 ± 1.64 | Unusable (loops/fails) | 766.9 | 80.99 |

*Note:* On Radeon 780M, `TRELLIS35-256-GPTQ118` beats `Q4_0` (`+6.7%`) and `Q4_K_M` (`+11.1%`) on decode (`tg128`), but **prompt processing (`pp128`) is 32–43% slower than `Q4_K_M`/`Q4_0`** because prefill is compute-bound on the iGPU.

#### Intel Iris Xe (i5-1135G7, 15W DDR4 UMA) & NVIDIA RTX 2080 SUPER (496 GB/s GDDR6)

Where Trellis **does not** beat Q4:

| Device / Model | Size | WikiText-2 PPL (24k tok) | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| Iris Xe — `Q4_K_M` | 1.02 GiB | 17.62 ± 0.49 | Best quality | 283.0 | 15.78 |
| Iris Xe — `Q4_0` | 993 MiB | 19.81 ± 0.56 | Usable | 491.0 | 18.46 |
| Iris Xe — `TRELLIS35` (`QK=128`) | 841 MiB | 18.34–18.81 | Usable (beats `Q4_0`) | 107.0 | 15.37 |
| Iris Xe — `TRELLIS2` | 579 MiB | 38.18 ± 1.19 | Unusable (hallucinates) | 107.2 | 17.80 |
| RTX 2080 SUPER — `Q4_K_M` | 1.02 GiB | 17.62 ± 0.49 | Best quality | 6,274 | 222.1 |
| RTX 2080 SUPER — `Q4_0` | 993 MiB | 19.81 ± 0.56 | Usable | 5,744 | 219.1 |
| RTX 2080 SUPER — `TRELLIS35` (`QK=128`) | 841 MiB | 18.34–18.81 | Usable (beats `Q4_0`) | 3,334 | 146.9 |
| RTX 2080 SUPER — `TRELLIS2` | 579 MiB | 38.18 ± 1.19 | Unusable (hallucinates) | 3,838 | 158.8 |

*Notes:* On the 15W Iris Xe laptop, `TRELLIS35` beats the 4-core CPU (`15.37` vs `13.75 tok/s`), but still trails `Q4_0` (`18.46`) and takes a large `pp128` hit (`107` vs `491`) under the 15W package limit. On the 496 GB/s GDDR6 RTX 2080 SUPER, standard Q4 is not bandwidth-starved, so Trellis's extra decode math is a pure slowdown.

---

### 4. `Qwen4-35B-A3B` (56.38B Total, +10.73 GiB Shared PLE Shard 2)

#### Desktop DDR4 CPU (Intel i7-9700KF, 8t AVX2, `-t 8 -fa 1`)

| Model | Total Size *(Shard 1)* | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `TRELLIS35-Q6D` *(`Q6_K` dense+head, `T35` MoE)* | 27.07 GiB *(16.35)* | 6.93 ± 0.40 | Best overall, zero loops | 76.09 | 10.74 |
| `UD-Q3_K_XL` *(Unsloth imatrix)* | 28.75 GiB *(18.03)* | 7.01 ± 0.39 | Low PPL *(not prompt-tested)* | 63.42 | 9.37 |
| `TRELLIS35` *(MoE+dense, data-free)* | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 75.65 | 11.42–12.56 |
| `UD-Q4_K_M` *(Unsloth imatrix)* | 32.76 GiB *(22.04)* | 7.41 ± 0.44 | Good prose, zero loops | 65.14 | 9.18 |
| `UD-TRELLIS` *(mixed `T25`+`T35`, data-free)* | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 76.32 | 11.41 |
| `TRELLIS3` *(MoE only, data-free)* | 25.67 GiB *(14.95)* | 7.67 ± 0.45 | Superseded by `TRELLIS35` | 68.56 | 9.41 |

#### 32 GiB Mini-PC (`loowr-nix`, Ryzen 7 8845HS CPU vs Radeon 780M iGPU, `-fa 1 -p 128 -n 64`)

`UD-Q4_K_M` (`32.76 GiB`) does not fit in 32 GiB RAM. All three Trellis builds fit and offload completely (`-ngl 99`) to the Radeon 780M iGPU:

| Model / Backend | Total Size *(Shard 1)* | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg64` (tok/s) |
|---|---:|---:|---|---:|---:|
| `TRELLIS35` — Ryzen 7 8845HS CPU (`-ngl 0 -t 8`) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 38.69 | 14.51 |
| `UD-TRELLIS` — Ryzen 7 8845HS CPU (`-ngl 0 -t 8`) | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 48.21 | 15.47 |
| `TRELLIS35-Q6D` — Radeon 780M iGPU (`-ngl 99`) | 27.07 GiB *(16.35)* | 6.93 ± 0.40 | Best overall, zero loops | 103.66 | 21.16 |
| `TRELLIS35` — Radeon 780M iGPU (`-ngl 99`) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 102.25 | 23.13 |
| `UD-TRELLIS` — Radeon 780M iGPU (`-ngl 99`) | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 113.28 | 23.70 |

#### Native Multi-Token Prediction (`--spec-type draft-mtp`) on `dpx` DDR4 CPU (`-t 8 -fa 1 -c 2048 --temp 0 -n 200`)

`Qwen4-35B-A3B` ships with an embedded 1-layer MTP draft head (`blk.40.*` + `blk.40.nextn.*`) that runs out of the box with Trellis using zero extra model RAM:

| Model & Mode | Total Size *(Shard 1)* | WikiText-2 PPL | Acceptance Rate | Code (`tok/s`) | Prose (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `UD-Q4_K_M` (no MTP) | 32.76 GiB *(22.04)* | 7.41 ± 0.44 | — | 9.13 | — |
| `UD-Q4_K_M` + MTP (`n=3`) | 32.76 GiB *(22.04)* | 7.41 ± 0.44 | 79.3% *(code)* | 13.53 | — |
| `TRELLIS35` (no MTP) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | — | 12.30 | 12.33 |
| `TRELLIS35` + MTP (`n=3`) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | 86.3% *(code)* / 51.3% *(prose)* | 17.01 | 11.75 |
| `TRELLIS35-Q6D` (no MTP) | 27.07 GiB *(16.35)* | 6.93 ± 0.40 | — | 10.74 | 10.74 |
| `TRELLIS35-Q6D` + MTP (`n=3` code / `n=2` prose) | 27.07 GiB *(16.35)* | 6.93 ± 0.40 | 87.5% *(code)* / 59.8% *(prose)* | 16.01 | 11.94 |

*Notes:*
- **`TRELLIS35-Q6D` (`27.07 GiB` total, `16.35 GiB` Shard 1)** keeps all 391 2D dense projections + `output.weight` in `Q6_K` (`imatrix`) and the 33B MoE experts in `TRELLIS35`. It achieves the lowest WikiText-2 PPL (`6.93 ± 0.40`), beating `UD-Q4_K_M` (`7.41`) and `UD-Q3_K_XL` (`7.01`), while staying 25.8% smaller and 17% faster than `UD-Q4_K_M` on DDR4 (`10.74` vs `9.18 tok/s` without MTP; `16.01` vs `13.53 tok/s` with MTP on code).
- **`TRELLIS35` (`26.58 GiB` total, `15.86 GiB` Shard 1)** is ~6–8% faster than `TRELLIS35-Q6D` without MTP (`11.42–12.56` vs `10.74` on `dpx`; `23.13` vs `21.16` on Radeon 780M) with zero repetition loops and `7.22` PPL.
- **MTP tradeoff:** On structured/coding workloads, `n=3` gives `+38–49%` lossless speedup (`16.01–17.01 tok/s` on DDR4 CPU). On open-ended prose where acceptance drops to ~51–60%, `n=3` can slightly slow down decode due to reading `output.weight` 3× per step; `n=2` with the smaller `Q6_K` `output.weight` in `TRELLIS35-Q6D` still gave `+11.2%` on prose (`11.94` vs `10.74 tok/s`).
- **`UD-TRELLIS` (`23.84 GiB`) is NOT recommended as a clean daily driver.** Even though its PPL (`7.55`) is close to `UD-Q4_K_M` (`7.41`) and it is faster on Zen 4 / 780M, raw greedy prompt testing exposed exact repetition loops (see below).

---

## Qualitative Reality Check (What Actually Failed)

Perplexity hides failure modes. All `LFM3-1.7B` models were tested on 8 greedy prompts (`--temp 0`, `repeat_penalty = 1.0`: factual QA, arithmetic, syllogism logic, Python `is_prime`, science, formatted list, story continuation, technical explanation) and all `Qwen4-35B-A3B` models on 6 greedy prompts (factual QA, multi-step train math, logic trap, Python `merge_intervals`, technical explanation, primes list):

- **`LFM3-1.7B-TRELLIS35-128-GPTQ118` (`841 MiB`, `18.34` 48c PPL) & `TRELLIS35-256-GPTQ118` (`830 MiB`, `18.64` 48c PPL):** Clean 7/7 passes on P1–P6 + P8 (factual QA, arithmetic, syllogism logic, working `is_prime` Python, Rayleigh scattering, 5 European capitals, RAM bandwidth vs CPU clock). Story continuation (P7) looped on every model including `F16` at `--temp 0`.
- **`LFM3-1.7B-TRELLIS35-256-AWQ` (`830 MiB`, 11s pre-Hadamard AWQ, `19.53` 48c PPL):** Fixed the broken P1 Canberra rationale from data-free `TRELLIS35-256` and passed P2–P6 + P8 cleanly with zero Hessians (`-1.24` PPL vs data-free `20.77`, beating `Q4_0` `19.81`), though full 65K Hessian-GPTQ still beats it by `0.89–1.19` PPL.
- **`LFM3-1.7B-TRELLIS25` (`655 MiB`, `49.70` 48c PPL) — UNUSABLE:** Fails coding (`return all(0, 1, 2, 3, ..., 28,`), fails European capitals (`"The capital of the United States" (i.e., "Washington")`), and loops (`"The sky is blue because of the presence of the sky's blue color."`, `"(1) (2) (3) ... (32)"`). Pre-Hadamard folding dropped its 48c PPL to `39.08`, which is still too degraded for daily use on 1.7B.
- **`LFM3-1.7B-TRELLIS2` (`579 MiB`, `38.18` 48c PPL) — UNUSABLE:** Severe hallucinations (`"Sydney is a city in New South America"`, `"The sky is blue because it contains a lot of water"`) and degenerate loops (`"# # # # # # ..."`).
- **`Qwen4-35B-A3B-TRELLIS35-Q6D` (`16.35 GiB` Shard 1, `6.93` PPL):** Cleanest `Qwen4` quant tested — zero loops, the only model to finish P2 train math cleanly to `1:30 PM` within 128 tokens, and the sharpest technical prose on P5 (P4 still produced a `# TODO` stub + algorithm prose under raw completion just like `UD-Q4_K_M`, and P6 retained the MCQ quirk with one valid option).
- **`Qwen4-35B-A3B-TRELLIS35` (`15.86 GiB` Shard 1, `7.22` PPL):** Zero repetition loops across all 6 prompts; correct on factual QA, logic, primes, and step-by-step math setup (drifted into follow-up questions after one correct sentence on P5).
- **`Qwen4-35B-A3B-UD-TRELLIS` (`13.12 GiB` Shard 1, `7.55–7.59` PPL) — EXPERIMENTAL:** Unfolded `UD-TRELLIS` (`7.56` PPL) entered exact verbatim repetition loops on P1 and P3 under raw greedy decoding (`repeat_penalty = 1.0`). Applying zero-runtime-cost pre-Hadamard AWQ folding (`UD-TRELLIS-AWQ`) eliminated both loops and produced a complete, bug-free `merge_intervals` on P4, but left WikiText-2 PPL flat (`7.59` vs `7.56`) and retained an MCQ-formatting quirk on P5. `TRELLIS35` remains the better all-round `Qwen4` quant.

---

## Will Trellis Speed Up Your Hardware?

Token generation hits a roofline between RAM bandwidth $B_{\text{mem}}$ (GB/s) and the decoder's in-cache compute ceiling $C_{\text{decode}}$ (Gweights/s):

$$\text{bpw}^* = \frac{8 \cdot B_{\text{mem}}}{C_{\text{decode}}}$$

- If a format's bits/weight is **above $\text{bpw}^*$**, decoding is memory-bound and reducing `bpw` speeds up token generation.
- If it is **below $\text{bpw}^*$**, decoding is compute-bound and reducing `bpw` saves RAM without speeding up decoding.

![Measured Hardware Roofline: DDR4 Coffee Lake vs DDR5 Zen 4](assets/trellis_hardware_roofline.png)

Run the standalone probe [`tools/trellis_advisor.c`](tools/trellis_advisor.c) on your machine to check your actual numbers before building:

```bash
gcc -O3 -march=native -fopenmp tools/trellis_advisor.c -lm -o trellis_advisor
./trellis_advisor
```

---

## Quick Start

### 1. Patch, Build & Test `llama.cpp`

[`patches/llama-trellis.patch`](patches/llama-trellis.patch) applies cleanly on `llama.cpp` commit `372dc5c` (21 files: `QK=128` + `QK=256` CPU AVX2 / AVX-512 VNNI / scalar + `ggml-vulkan` shaders).

```bash
git clone https://github.com/ggml-org/llama.cpp llama-trellis
cd llama-trellis
git checkout 372dc5c
git apply /path/to/trellis-llm/patches/llama-trellis.patch

# CPU-only (AVX2 / AVX-512 VNNI):
cmake -B build -DCMAKE_BUILD_TYPE=Release
# Or enable Vulkan iGPU/GPU support:
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON

# Build CLI targets directly (skips web-UI asset build)
# On NixOS, prefix with NIX_ENFORCE_NO_NATIVE=0 so -march=native isn't stripped.
cmake --build build --target llama-bench llama-completion llama-perplexity -j $(nproc)

# Run all 7 C bit-exactness unit tests
/path/to/trellis-llm/tests/run_tests.sh .
```

### 2. Download Models (or Encode Your Own)

Pre-encoded GGUFs on Hugging Face (require the patched binaries above):
- **[`loowr/LFM3-1.7B-TRELLIS-GGUF`](https://huggingface.co/loowr/LFM3-1.7B-TRELLIS-GGUF)** — recommended: `LFM3-1.7B-TRELLIS35-128-GPTQ118.gguf` (`841 MiB`, `18.34` 48c PPL, best quality) and `LFM3-1.7B-TRELLIS35-256-GPTQ118.gguf` (`830 MiB`, `18.64` 48c PPL, fastest usable on AVX-512 & Radeon 780M). *(The `TRELLIS2` file in this repo is a speed-benchmark artifact only — unusable for chat.)*
- **[`loowr/Qwen4-35B-A3B-TRELLIS35-GGUF`](https://huggingface.co/loowr/Qwen4-35B-A3B-TRELLIS35-GGUF)** — complete 2-shard `TRELLIS35` MoE + dense quantization (`26.58 GiB` total).

Encoding your own model requires a CUDA GPU (`pip install -r requirements.txt`):
```bash
# Generic streaming F16/Q8_0 -> TRELLIS35 encoder (< 1 GiB host RAM, ~35-39M params/s on RTX 2080 SUPER)
python encoders/encode_gguf_trellis35.py \
    --in-gguf  model-Q8_0.gguf \
    --out-gguf model-TRELLIS35.gguf
```
See `encoders/` for the Hessian-GPTQ `LFM3` encoders (`build_trellis35_gguf.py`), v2 `QK=256` Triton kernels (`triton_viterbi_trellis256.py`), and `Qwen4` scripts (`build_qwen4_trellis35_gguf.py`, `build_qwen4_ud_trellis_gguf.py`).

### 3. Run & Benchmark

```bash
./build/bin/llama-bench -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -p 128 -n 128
./build/bin/llama-completion -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -n 128 -no-cnv -p "Explain why DDR4 limits LLM inference:" </dev/null
./build/bin/llama-perplexity -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -f wikitext2_test.txt --chunks 12
```

---

## Limitations & Tradeoffs

- **Single-batch only:** Trading compute for bandwidth hurts throughput whenever requests are batched or memory bandwidth is already high (e.g., GDDR6 dGPUs, Apple M-series Max/Ultra).
- **Vulkan prefill penalty on iGPUs:** On Radeon 780M and Intel Iris Xe, `pp128` is significantly slower than `Q4_0`/`Q4_K_M` (`755` vs `1,317 tok/s` on 780M; `107` vs `491 tok/s` on Iris Xe) even when `tg128` wins.
- **x86-64 primary fast paths:** AVX2 and AVX-512 BW+VL+VNNI are optimized; ARM NEON currently falls back to portable scalar C.
- **CUDA GPU required for encoding:** Viterbi encoding is not integrated into `llama-quantize` for CPU-only conversion (~9–16 min on an RTX 2080 SUPER for 35B MoE).
- **Alignment constraint:** Weight rows must be divisible by `128` (`QK=128`) or `256` (`QK=256`); other tensors stay in their original format.
- **Cosmetic `llama-bench` label:** Encoders copy the source GGUF's `general.file_type`, so `llama-bench` displays `F16`/`Q8_0` in its model column even when weights are Trellis-quantized.

---

## Repository Layout

```text
trellis-llm/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   └── ARCHITECTURE_AND_JOURNEY.md        # Full engineering notes, dead ends, binary specs
├── patches/
│   └── llama-trellis.patch                # 21-file unified diff against llama.cpp (372dc5c)
├── encoders/
│   ├── encode_gguf_trellis35.py           # Generic streaming F16/Q8_0 -> TRELLIS35 encoder
│   ├── triton_viterbi_trellis256.py       # v2 Triton CUDA kernels (T35_256 / T25 / T35_128)
│   ├── build_qwen4_trellis35_q6d.py       # Qwen4-35B-A3B Q6_K dense+head + TRELLIS35 MoE hybrid (6.93 PPL)
│   ├── build_qwen4_ud_trellis_gguf.py     # Qwen4-35B-A3B mixed UD-TRELLIS encoder (experimental)
│   ├── build_lfm3_v2_gguf.py              # Fast data-free LFM3 QK=256 encoder
│   ├── triton_viterbi_trellis35.py        # v1 Triton CUDA 2D Viterbi kernel
│   ├── build_qwen4_trellis35_gguf.py      # Qwen4-35B-A3B MoE + dense TRELLIS35 encoder
│   ├── triton_viterbi_trellis3.py         # v1 Triton CUDA 1D Viterbi kernel
│   ├── build_qwen4_trellis3_gguf.py       # Qwen4-35B-A3B MoE-only TRELLIS3 encoder
│   ├── build_trellis{35,3_v2,2}_gguf.py   # LFM3 Hessian-GPTQ encoders
│   └── lfm3_trellis_{eval,hessian}.py     # Hessian calibration & evaluation helpers
├── tests/
│   ├── run_tests.sh                       # Runs all 7 C bit-exactness unit tests
│   └── test_{t3_v3,t3_moe,t2,t35,t35_moe,avx512_gemv,t256}.c
├── tools/
│   ├── trellis_advisor.c                  # Standalone CPU roofline & bpw* probe
│   └── trellis_bench.c                    # Standalone AVX2 microbenchmark harness
└── assets/
    └── trellis_hardware_roofline.png
```

---

## Credits & References

- **QTIP (Quantization with Trellises and Incoherence Processing):** Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa — *NeurIPS 2024*.
- **Trellis Coded Quantization (TCQ):** G. Ungerboeck (1982); M. W. Marcellin & T. R. Fischer (1990).
- **GPTQ:** Elias Frantar et al. (*ICLR 2023*).
- **`llama.cpp` / GGML:** Georgi Gerganov and contributors.

---

## License

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

This repository is licensed under the **MIT + No Capture License (MITNC-1.1)** — see [LICENSE](LICENSE).

- **SPDX:** `LicenseRef-MITNC-1.1`
- **What it is:** MIT-style rights (use, copy, modify, merge, publish, distribute, sublicense, sell) for everyone **except an "Excluded Party"** — any lab that trains on public knowledge and then (i) blocks or degrades lawful science/software/security/AI-ML research for the public while keeping its own internal model unrestricted, or (ii) VIP-gates frontier capabilities it withholds from the public on fair terms. Stop the conduct and rights come back after 30 consecutive days. The full definition, safe harbors, and cure terms are in Section 2 of [LICENSE](LICENSE); the LICENSE text is the whole rule, there is no registry or blacklist.
- **Your AI tools still work:** a non-excluded user can paste this code into any AI service for their own purposes; the service gets only ephemeral session inference and transient caching, never training, evaluation, or distillation rights.
- **Source-available, not OSI open source.** The terms discriminate by conduct, which the Open Source Definition forbids; GitHub shows it as `Other`. Incompatible with OSI-only distros and GPL/AGPL copyleft.
- **Scope:** applies to all original code, kernels, encoders, patches, tools, tests, and documentation authored for `trellis-llm`. Upstream `llama.cpp` / GGML code referenced by `patches/llama-trellis.patch` remains under its own upstream MIT License; third-party credits above are unchanged.
- **Source file headers:** every first-party `.py`, `.c`, and `.sh` file carries the two-line header `SPDX-License-Identifier: LicenseRef-MITNC-1.1` / `Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE`.
- **Supersedes:** the earlier hand-written "MIT-Derived License (Anthropic Exclusion)" (commit `d5b18fa`), which named a single company; MITNC-1.1 replaces the name with a conduct-based rule. Copies already distributed under the earlier license remain under it. The prior text is in git history.
- **Upstream:** <https://github.com/the-shop/mitnc> (v1.1). Not legal advice.
