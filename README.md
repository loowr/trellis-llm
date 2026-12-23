# `trellis-llm`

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
| `TRELLIS35` | `47` | 128 (16 lanes) | 3.625 | **Recommended.** Usable daily driver (~`Q4_0` quality on `LFM3-1.7B`; matches/beats `UD-Q4_K_M` PPL with zero loops on `Qwen4-35B-A3B`). |
| `TRELLIS35_256` | `50` | 256 (32 lanes) | 3.5625 | **Usable (2nd tier data-free).** Faster than `TRELLIS35` on AVX-512 and Radeon 780M; slightly softer nuance than Hessian-GPTQ `TRELLIS35` on 1.7B. |
| `TRELLIS25` | `49` | 256 (32 lanes) | 2.5625 | **Experimental.** Unusable on all layers of a 1.7B dense model. Tested on MoE `gate`/`up` experts (`UD-TRELLIS`), where it cuts size further but introduces greedy repetition loops. |
| `TRELLIS3` | `44` | 128 (16 lanes) | 3.125 | **Legacy v1** 1D trellis; superseded by `TRELLIS35`. |
| `TRELLIS2` | `46` | 128 (16 lanes) | 2.125 | **Benchmark artifact only.** Unusable for real chat or coding on 1.7B (severe hallucinations and loops). |

---

## Benchmarks

Every table below uses the same column layout so speed is always shown alongside file size, apples-to-apples WikiText-2 perplexity, and qualitative behavior.

- **`LFM3-1.7B` WikiText-2 PPL:** All 7 models measured on the identical file (`wikitext2_test.txt`, `--chunks 12`, 6,144 tokens, `-fa 1`). Lower is better.
- **`Qwen4-35B-A3B` WikiText-2 PPL:** All 5 models measured on the identical file (`wikitext2_test.txt`, `--chunks 8`, 4,096 tokens, `-fa 1`). Lower is better.
- **Throughput:** Measured with `llama-bench -fa 1 -p 128 -n 128 -r 3` (except `loowr-nix` Qwen4 which used `-n 64 -r 2`).

### 1. `LFM3-1.7B` — Desktop DDR4 CPU (Intel i7-9700KF, 8t AVX2, 37.5 GB/s)

| Model | Size | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `F16` | 3.22 GiB | 17.76 ± 0.98 | Reference | 211.55 | 10.40 |
| `Q4_K_M` | 1.02 GiB | 17.53 ± 0.96 | Best quality | 267.83 | 30.33 |
| `Q4_0` | 993 MiB | 18.60 ± 1.03 | Usable | 237.35 | 31.49 |
| `TRELLIS35` *(65K GPTQ)* | 841 MiB | 18.58 ± 1.04 | Usable (~`Q4_0`) | 259.81 | 33.71 |
| `TRELLIS35-256` *(11s data-free)* | 830 MiB | 19.44 ± 1.10 | Usable (softer nuance) | 262.28 | 34.37 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 46.12 ± 2.98 | Unusable (loops/fails) | 266.00 | 39.76 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 35.26 ± 2.14 | Unusable (hallucinates) | 265.10 | 40.82 |

*Notes:*
- `Q4_K_M` (`17.53`) vs `F16` (`17.76`) is within the `±0.96` standard error on 12 chunks.
- `TRELLIS35` matches `Q4_0` on perplexity (`18.58` vs `18.60`) while being 15% smaller and faster (`+7%` `tg128`, `+9%` `pp128`). Compared to `Q4_K_M`, it is faster at `tg128` (`+11%`) and 19% smaller, but **worse on perplexity (`18.58` vs `17.53`)** and slightly slower on `pp128`.
- `TRELLIS25` and `TRELLIS2` are included only to show the speed-vs-quality cliff; neither is usable for real work.

### 2. `LFM3-1.7B` — Mini-PC DDR5 CPU (AMD Ryzen 7 8845HS, 8t AVX-512 VNNI, 51.9 GB/s)

| Model | Size | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `Q4_K_M` | 1.02 GiB | 17.53 ± 0.96 | Best quality | 333.29 | 43.49 |
| `Q4_0` | 993 MiB | 18.60 ± 1.03 | Usable | 348.35 | 43.53 |
| `TRELLIS35` *(65K GPTQ)* | 841 MiB | 18.58 ± 1.04 | Usable (~`Q4_0`) | 397.22 | 47.39 |
| `TRELLIS35-256` *(11s data-free)* | 830 MiB | 19.44 ± 1.10 | Usable (softer nuance) | 403.64 | 50.77 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 46.12 ± 2.98 | Unusable (loops/fails) | 512.12 | 54.67 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 35.26 ± 2.14 | Unusable (hallucinates) | 335.33 | 54.48 |

*Notes:* On AVX-512, 32-lane `QK=256` fits in a single ZMM register (`+7.1%` `tg128` over `TRELLIS35-128`, `+16.6%` over `Q4_0`), though the data-free `TRELLIS35-256` build trades `+0.86` PPL vs Hessian-GPTQ `TRELLIS35` (`+1.91` vs `Q4_K_M`).

### 3. `LFM3-1.7B` — Vulkan GPUs (`-DGGML_VULKAN=ON -ngl 99 -fa 1`)

#### AMD Radeon 780M iGPU (RDNA 3, DDR5 UMA)

| Model | Size | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `Q4_K_M` | 1.02 GiB | 17.53 ± 0.96 | Best quality | 1,104.7 | 63.62 |
| `Q4_0` | 993 MiB | 18.60 ± 1.03 | Usable | 1,317.3 | 66.22 |
| `TRELLIS35` *(65K GPTQ)* | 841 MiB | 18.58 ± 1.04 | Usable (~`Q4_0`) | 751.9 | 67.44 |
| `TRELLIS35-256` *(11s data-free)* | 830 MiB | 19.44 ± 1.10 | Usable (softer nuance) | 754.9 | 70.67 |
| `TRELLIS25` *(11s data-free)* | 655 MiB | 46.12 ± 2.98 | Unusable (loops/fails) | 766.9 | 80.99 |
| `TRELLIS2` *(65K GPTQ)* | 579 MiB | 35.26 ± 2.14 | Unusable (hallucinates) | 757.3 | 81.29 |

*Note:* On Radeon 780M, `TRELLIS35-256` beats `Q4_0` (`+6.7%`) and `Q4_K_M` (`+11.1%`) on decode (`tg128`), but **prompt processing (`pp128`) is 32–43% slower than `Q4_K_M`/`Q4_0`** because prefill is compute-bound on the iGPU.

#### Intel Iris Xe (i5-1135G7, 15W DDR4 UMA) & NVIDIA RTX 2080 SUPER (496 GB/s GDDR6)

Where Trellis **does not** beat Q4:

| Device / Model | Size | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| Iris Xe — `Q4_K_M` | 1.02 GiB | 17.53 ± 0.96 | Best quality | 283.0 | 15.78 |
| Iris Xe — `Q4_0` | 993 MiB | 18.60 ± 1.03 | Usable | 491.0 | 18.46 |
| Iris Xe — `TRELLIS35` | 841 MiB | 18.58 ± 1.04 | Usable (~`Q4_0`) | 107.0 | 15.37 |
| Iris Xe — `TRELLIS2` | 579 MiB | 35.26 ± 2.14 | Unusable (hallucinates) | 107.2 | 17.80 |
| RTX 2080 SUPER — `Q4_K_M` | 1.02 GiB | 17.53 ± 0.96 | Best quality | 6,274 | 222.1 |
| RTX 2080 SUPER — `Q4_0` | 993 MiB | 18.60 ± 1.03 | Usable | 5,744 | 219.1 |
| RTX 2080 SUPER — `TRELLIS35` | 841 MiB | 18.58 ± 1.04 | Usable (~`Q4_0`) | 3,334 | 146.9 |
| RTX 2080 SUPER — `TRELLIS2` | 579 MiB | 35.26 ± 2.14 | Unusable (hallucinates) | 3,838 | 158.8 |

*Notes:* On the 15W Iris Xe laptop, `TRELLIS35` beats the 4-core CPU (`15.37` vs `13.75 tok/s`), but still trails `Q4_0` (`18.46`) and takes a large `pp128` hit (`107` vs `491`) under the 15W package limit. On the 496 GB/s GDDR6 RTX 2080 SUPER, standard Q4 is not bandwidth-starved, so Trellis's extra decode math is a pure slowdown.

---

### 4. `Qwen4-35B-A3B` (56.38B Total, +10.73 GiB Shared PLE Shard 2)

#### Desktop DDR4 CPU (Intel i7-9700KF, 8t AVX2, `-t 8 -fa 1`)

| Model | Total Size *(Shard 1)* | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---|---:|---:|
| `UD-Q4_K_M` *(Unsloth imatrix)* | 32.76 GiB *(22.04)* | 7.41 ± 0.44 | Best prose, zero loops | 65.14 | 9.18 |
| `UD-Q3_K_XL` *(Unsloth imatrix)* | 28.75 GiB *(18.03)* | 7.01 ± 0.39 | Lowest PPL *(not prompt-tested)* | 63.42 | 9.37 |
| `TRELLIS35` *(MoE+dense, data-free)* | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 75.65 | 11.42–12.56 |
| `TRELLIS3` *(MoE only, data-free)* | 25.67 GiB *(14.95)* | 7.67 ± 0.45 | Superseded by `TRELLIS35` | 68.56 | 9.41 |
| `UD-TRELLIS` *(mixed `T25`+`T35`, data-free)* | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 76.32 | 11.41 |

#### 32 GiB Mini-PC (`loowr-nix`, Ryzen 7 8845HS CPU vs Radeon 780M iGPU, `-fa 1 -p 128 -n 64`)

`UD-Q4_K_M` (`32.76 GiB`) does not fit in 32 GiB RAM. Both Trellis builds fit and offload completely (`-ngl 99`) to the Radeon 780M iGPU:

| Model / Backend | Total Size *(Shard 1)* | WikiText-2 PPL | Quality Verdict | `pp128` (tok/s) | `tg64` (tok/s) |
|---|---:|---:|---|---:|---:|
| `TRELLIS35` — Ryzen 7 8845HS CPU (`-ngl 0 -t 8`) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 38.69 | 14.51 |
| `UD-TRELLIS` — Ryzen 7 8845HS CPU (`-ngl 0 -t 8`) | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 48.21 | 15.47 |
| `TRELLIS35` — Radeon 780M iGPU (`-ngl 99`) | 26.58 GiB *(15.86)* | 7.22 ± 0.42 | Usable, zero loops | 102.25 | 23.13 |
| `UD-TRELLIS` — Radeon 780M iGPU (`-ngl 99`) | 23.84 GiB *(13.12)* | 7.55 ± 0.45 | Experimental (greedy loops) | 113.28 | 23.70 |

*Notes:*
- **`TRELLIS35` (`26.58 GiB`) is the recommended `Qwen4-35B-A3B` build.** Compared to `UD-Q4_K_M`, it is 6.2 GiB smaller, faster (`+24–37%` `tg128`, `+16%` `pp128` on DDR4), slightly lower on WikiText-2 PPL (`7.22` vs `7.41`, within error bars), and produced zero repetition loops. However, `UD-Q3_K_XL` still had lower PPL (`7.01`), and `UD-Q4_K_M` produced richer prose in qualitative tests.
- **`UD-TRELLIS` (`23.84 GiB`) is NOT recommended as a clean daily driver.** Even though its PPL (`7.55`) is close to `UD-Q4_K_M` (`7.41`) and it is faster on Zen 4 / 780M, raw greedy prompt testing exposed exact repetition loops (see below).

---

## Qualitative Reality Check (What Actually Failed)

Perplexity hides failure modes. All `LFM3-1.7B` models were tested on 8 greedy prompts (`--temp 0`, `repeat_penalty = 1.0`: factual QA, arithmetic, syllogism logic, Python `is_prime`, science, formatted list, story continuation, technical explanation) and all `Qwen4-35B-A3B` models on 6 greedy prompts (factual QA, multi-step train math, logic trap, Python `merge_intervals`, technical explanation, primes list):

- **`LFM3-1.7B-TRELLIS35` (`841 MiB`, 65K GPTQ):** Matches `Q4_0` in practice — zero wrong answers on P1–P6, only minor continuation bleed (e.g., appending an extra function after solving `is_prime`). Story continuation (P7) looped on every model including `F16` at `--temp 0`.
- **`LFM3-1.7B-TRELLIS35-256` (`830 MiB`, 11s data-free):** Clean syntax and passes P2–P6 + P8, but noticeably softer on factual detail without calibration data (e.g., explains Canberra as *"moved from Melbourne due to its rapid growth"* instead of the Sydney/Melbourne compromise).
- **`LFM3-1.7B-TRELLIS25` (`655 MiB`, 11s data-free) — UNUSABLE:** Fails coding (`return all(0, 1, 2, 3, ..., 28,`), fails European capitals (`"The capital of the United States" (i.e., "Washington")`), and loops (`"The sky is blue because of the presence of the sky's blue color."`, `"(1) (2) (3) ... (32)"`).
- **`LFM3-1.7B-TRELLIS2` (`579 MiB`, 65K GPTQ) — UNUSABLE:** Severe hallucinations (`"Sydney is a city in New South America"`, `"The sky is blue because it contains a lot of water"`) and degenerate loops (`"# # # # # # ..."`).
- **`Qwen4-35B-A3B-TRELLIS35` (`15.86 GiB` Shard 1):** Zero repetition loops across all 6 prompts; correct on factual QA, logic, primes, and step-by-step math setup (drifted into follow-up questions after one correct sentence on P5).
- **`Qwen4-35B-A3B-UD-TRELLIS` (`13.12 GiB` Shard 1) — EXPERIMENTAL:** First-pass factual and logic answers were right, but under raw greedy decoding (`repeat_penalty = 1.0`) it entered exact verbatim repetition loops on P1 (repeating the Canberra Q&A 3×) and P3 (printing `Score: 1.000000` and repeating the prompt), whereas neither `UD-Q4_K_M` nor `TRELLIS35` looped.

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
- **[`loowr/LFM3-1.7B-TRELLIS-GGUF`](https://huggingface.co/loowr/LFM3-1.7B-TRELLIS-GGUF)** — `LFM3-1.7B-TRELLIS35.gguf` (`841 MiB`, recommended). *(The `TRELLIS2` file in this repo is a speed-benchmark artifact only — unusable for chat.)*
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
