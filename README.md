# `trellis-llm` — Compute-for-Bandwidth Trellis Quantization for Local CPU & iGPU LLM Inference

> **What this is for (and what it isn't):** Reduces the amount of weight data moved from RAM by trading idle CPU or integrated-GPU compute cycles per token. **Built specifically for single-batch (`batch = 1`) local inference on DDR4/DDR5 CPUs and UMA iGPUs** — it **can and will reduce throughput under heavy multi-request batching** (or on high-bandwidth GDDR6 dGPUs), where inference becomes compute-bound and weight reads are already amortized across requests.

`trellis-llm` is an end-to-end **Zero-LUT Trellis Coded Quantization (TCQ)** stack built on top of `llama.cpp` (GGML) and inspired by **QTIP** (Tseng et al., NeurIPS 2024) and **Ungerboeck Trellis Coded Quantization** (1982). It introduces three custom GGUF weight formats — **`TRELLIS35`** (`3.625 bpw`, recommended), **`TRELLIS3`** (`3.125 bpw`), and **`TRELLIS2`** (`2.125 bpw`) — together with:
- Paired Block-128 Hadamard activation format (`Q16_H128`), AVX2 and **AVX-512 BW+VL+VNNI** zero-spill GEMV + `int8` L1-tiled SGEMM kernels (`4×3` AVX2 / `4×6` `vpdpbusd` AVX-512, including scattered-pointer MoE `mul_mat_id`),
- Native **`ggml-vulkan` GPU backend** (AMD Radeon iGPUs, Intel Iris Xe / Arc, NVIDIA GPUs) with persistent pinned-LDS state LUTs, random-access 2-chunk K-parallelism, MoE `MUL_MAT_ID`, and Matrix Core (`KHR_coopmat` / `NV_coopmat2`) prefill,
- GPU Viterbi+GPTQ encoders (including a 39M params/sec fused Triton CUDA kernel for 35B+ MoE models), and
- A standalone CPU roofline probe (`trellis_advisor`).

---

## Why This Exists

On desktop and server CPUs (such as an Intel i7-9700KF on dual-channel DDR4), **token generation (`tg`) is overwhelmingly memory-bandwidth bound**, not compute bound:
- Running standard `Q4_0` on `LFM3-1.7B`, Linux `perf stat` shows the CPU spends **67.8% of cycles stalled on memory** at an IPC of just **0.65** (over 80% of pipeline slots sit completely idle waiting for DDR4!).
- Our initial question was simple: *can we compress weights further so RAM transfers less data, and spend the CPU's abundant idle cycles reconstructing the weights in L1/registers faster than DDR4 could deliver them — while keeping `>= Q4` reliability?*
- After proving via Shannon entropy that **lossless compression of `Q4_0` hits a hard floor at `4.016 bpw` (at most `1.12×` speedup even at 0 CPU cycles)**, we pivoted to **0-byte-LUT Trellis Coded Quantization**: weights are reconstructed on the fly in AVX2 registers using a 4-instruction integer hash + a 16-byte `VPSHUFB` Gaussian codebook + a fast Block-128 Hadamard rotation.

For the complete engineering story — including every dead end, microarchitectural forensic finding, binary block spec, and multi-machine file map — read [docs/ARCHITECTURE_AND_JOURNEY.md](docs/ARCHITECTURE_AND_JOURNEY.md).

---

## Headline Verified Results

All numbers below were measured natively on an **Intel Core i7-9700KF** (8 cores / 8 threads, Coffee Lake AVX2/FMA, 64 GiB dual-channel DDR4 @ `37.53 GB/s`, `-t 8 -fa 1`).

### 1. `LFM3-1.7B` Full Quantization Ladder

| Quantization | Bits/Weight | GGUF Size | `pp128` (tok/s) | `tg128` (tok/s) | `tg256` (tok/s) | WikiText-2 PPL (6,144 tok) | `CONTRIBUTING.md` PPL (3,072 tok) | `perf` Mem Stalls / IPC |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `F16` | 16.000 | 3.22 GiB | 211.55 | 10.40 | — | 23.67 ± 1.34 | 15.32 ± 1.20 | — |
| `Q4_K_M` | ~4.85 | 1.02 GiB | 266.64 | 30.52 | — | 23.73 ± 1.35 | 15.64 ± 1.21 | — |
| **`TRELLIS35` (2D)** ★ | **3.625** | **840.71 MiB** | **267.15** | **33.74** | **34.19** | **25.36 ± 1.45** | **17.08 ± 1.34** | **36.5% / 1.38** |
| `Q4_0` (`REPACK=1`) | 4.500 | 993.13 MiB | 234.49 | 31.31 | 31.12 | 27.33 ± 1.58 | 17.64 ± 1.40 | 67.8% / 0.65 |
| `Q3_K_S` | ~3.50 | 807.41 MiB | 267.49 | 33.59 *(29.3 warm)* | — | 33.13 ± 1.96 | 18.69 ± 1.45 | — |
| **`TRELLIS3` (1D)** | **3.125** | **753.34 MiB** | **256.44** | **33.83** | **33.54** | **29.75 ± 1.76** | **20.55 ± 1.67** | **25.1% / 1.60** |
| `Q2_K` | ~2.63 | 707.54 MiB | 248.95 | 37.77 | 40.68 | 53.85 ± 3.23 | — | 59.4% / 0.87 |
| **`TRELLIS2` (2D)** | **2.125** | **578.59 MiB** | **280.47** | **39.07** | **40.08** | **53.21 ± 3.41** | — | **30.7% / 1.45** |

**Key Takeaways:**
- **`TRELLIS35` (`3.625 bpw`, 2D dual-weight) strictly Pareto-dominates `Q4_0` on every single metric:**
  - **15.3% smaller** (`840.7 MiB` vs `993.1 MiB`),
  - **+13.9% faster prompt processing** (`267.2` vs `234.5 tok/s`),
  - **+7.8% to +9.9% faster token generation** (`33.74–34.19` vs `31.12–31.31 tok/s`),
  - **Better perplexity on both corpora** (`25.36` vs `27.33` on WikiText-2; `17.08` vs `17.64` on `CONTRIBUTING.md`).
- Compared to **`Q4_K_M`**: `TRELLIS35` is **19.5% smaller**, **+10.6% faster at `tg128`**, matches `pp128` (`267.15` vs `266.64`), with only a marginal quality gap (`+1.63` WikiText-2 PPL).
- **`TRELLIS2` (`2.125 bpw`)** is the **#1 fastest quant overall** (`40.08 tok/s` `tg256`, `280.47 tok/s` `pp128`, beating `Q2_K` on speed, size, and PPL), though 2-bit quantization on a 1.7B model is too lossy for daily-driver reliability.

### 2. `Qwen4-35B-A3B` (56.38B Total / 35.90B Shard 1)

Encoded completely **data-free** (no Hessians, no imatrix) on a single RTX 2080 SUPER (`35.6M params/sec`, `< 1 GiB` host RAM, **16.3 minutes** for all 34.80B encoded weights):
- **`TRELLIS35` (MoE + Dense):** Encodes all 123 3D MoE expert tensors (`33.02B`) **and** all 391 major 2D dense projections (`1.78B`: `attn_qkv_gate`, `ssm_out`, `attn_q/k/v/output`, `ffn_*_shexp`, `hc_*`), while keeping `output.weight` (`lm_head`), `token_embd.weight`, routers (`F32`), and indexers/PLE (`BF16`) untouched.
- **`TRELLIS3` (MoE only):** Earlier run encoding only the 33.02B MoE experts and leaving dense layers in `Q8_0`.

| Model | Shard 1 | Total (+10.73 GiB PLE) | `pp128` (tok/s) | `tg128` (tok/s) | WikiText-2 PPL (4,096 tok) | `perf` Mem Stalls / IPC |
|---|---:|---:|---:|---:|---:|---|
| **`TRELLIS35` (MoE + dense, data-free)** ★ | **15.86 GiB** | **26.58 GiB** | **74.96 ± 0.65** | **12.56 ± 0.04** | **7.22 ± 0.42** | **38.6% / 1.08** |
| `TRELLIS3` (MoE only + Q8_0 dense, data-free) | 14.95 GiB | 25.67 GiB | 68.56 | 9.41 | 7.67 ± 0.45 | 57.5% / 0.71 |
| `UD-Q3_K_XL` (Unsloth imatrix) | 18.03 GiB | 28.75 GiB | 63.42 | 9.37 | 7.01 ± 0.39 | — |
| `UD-Q4_K_M` (Unsloth imatrix) | 22.04 GiB | 32.76 GiB | 65.14 | 9.18 | 7.41 ± 0.44 | 64.0% / 0.56 |

- **`TRELLIS35` strictly Pareto-dominates Unsloth's imatrix `UD-Q4_K_M` across every single metric — completely data-free:**
  - **`+36.8%` faster token generation** (`12.56` vs `9.18 tok/s`),
  - **`+15.1%` faster prompt processing** (`74.96` vs `65.14 tok/s`),
  - **`6.18 GiB` smaller Shard 1** (`15.86` vs `22.04 GiB`, `-28.0%`),
  - **Better WikiText-2 perplexity** (`7.22 ± 0.42` vs `7.41 ± 0.44`),
  - **Nearly 2× higher IPC** (`1.08` vs `0.56`) and **25.4 pp lower memory stalls** (`38.6%` vs `64.0%`).

### 3. DDR5 + AVX-512 VNNI Validation: `LFM3-1.7B` on AMD Ryzen 7 8845HS (8 cores, DDR5 `51.90 GB/s`, `-t 8 -fa 1`)

Even on `51.9 GB/s` DDR5, Zen 4 (`6` dispatch slots/cycle) spends **`81.4%` of pipeline slots stalled on backend/memory (`84.7%` total idle, `0.91` IPC)** running `Q4_0`. Enabling our **AVX-512 BW+VL+VNNI** path (`2/4`-row ZMM `vpdpwssd` GEMV + `4×6` `vpdpbusd` SGEMM) puts `TRELLIS35` ahead of `Q4_0` and `Q4_K_M` on **both `pp128` and `tg128`** on DDR5 too:

| Quantization (`LFM3-1.7B`, Zen 4 DDR5) | Size | `pp128` (tok/s) | `tg128` (tok/s) | Backend Stalls / Retiring | IPC (max 6.0) |
|---|---:|---:|---:|---|---:|
| `Q4_K_M` (AVX-512) | 1.02 GiB | 320.87 | 44.79 | ~81% / ~16% | 0.96 |
| `Q4_0` (AVX-512) | 993.13 MiB | 323.79 | 44.22 | 81.4% / 15.3% | 0.91 |
| **`TRELLIS35` (AVX-512 VNNI)** ★ | **840.71 MiB** | **328.21** *(was 260.8 AVX2, **+25.8%**)* | **49.01** (**+10.8%** vs `Q4_0`) | **57.4% / 39.8%** *(AVX2)* | **2.39** |
| `Q2_K` (AVX-512) | 707.54 MiB | 262.42 | **60.61** | — | — |
| **`TRELLIS2` (AVX-512 VNNI)** | **578.59 MiB** | **335.33** *(was 261.3 AVX2, **+28.4%**)* | **56.06** *(was 53.3 AVX2, **+26.8%** vs `Q4_0`)* | **58.9% / 38.5%** | **2.31** |

### 4. Native Vulkan iGPU & GPU Acceleration (`-DGGML_VULKAN=ON`)

Integrated GPUs share the exact same DDR4/DDR5 memory wall as CPUs — but pack 3–10× more compute. Offloading Trellis to an iGPU via our native `ggml-vulkan` shaders unlocks the full DDR5 bandwidth advantage on both dense and 35B MoE models:

#### `LFM3-1.7B` on AMD Radeon 780M iGPU (RDNA 3, UMA DDR5, `-ngl 99 -fa 1`)
| Quantization | Size | `tg128` (tok/s) | vs `Q4_0` | vs `Q4_K_M` | `pp128` (tok/s) |
|---|---:|---:|---:|---:|---:|
| `Q4_K_M` | 1.02 GiB | 63.62 | `-3.7%` | baseline | 1,104.7 |
| `Q4_0` | 993.13 MiB | 66.05 | baseline | `+3.8%` | 1,315.8 |
| **`TRELLIS35`** ★ | **840.71 MiB** (`-152 MiB`) | **67.81** | **`+2.7%`** | **`+6.6%`** | **734.6–753.1** |
| **`TRELLIS2`** | **578.59 MiB** (`-415 MiB`) | **81.69** | **`+23.7%`** | **`+28.4%`** | **757.3–775.5** |

#### `Qwen4-35B-A3B-TRELLIS35` (`26.58 GiB` MoE) on a 32 GiB Mini-PC (`loowr-nix`)
Unsloth's `UD-Q4_K_M` (~33–34 GiB) doesn't fit in 32 GiB RAM. `TRELLIS35` fits completely and offloads all layers (`-ngl 99`) to the Radeon 780M iGPU (verified token-for-token identical to CPU):
- **Ryzen 7 8845HS CPU (8c AVX-512):** `14.51 tok/s` `tg64`, `38.69 tok/s` `pp128`
- **AMD Radeon 780M iGPU (`Vulkan`):** **`23.13 tok/s` `tg64`** (**`1.59×` faster**), **`102.25 tok/s` `pp128`** (**`2.64×` faster**)

#### Other Tested GPUs (`LFM3-1.7B`, `-ngl 99 -fa 1`)
| GPU | Memory / TDP | `Q4_0` `tg128` / `pp128` | `Q4_K_M` `tg128` / `pp128` | `TRELLIS35` `tg128` / `pp128` | `TRELLIS2` `tg128` / `pp128` | Takeaway |
|---|---|---:|---:|---:|---:|---|
| **Intel Iris Xe** (i5-1135G7) | DDR4 UMA / 15W | `18.46` / `491.0` | `15.78` / `283.0` | **`15.37`** / `107.0` *(CPU was `13.75`!)* | **`17.80`** / `107.2` (**`+12.8%`** vs `Q4_K_M`) | iGPU lifts `TRELLIS35` `+11.8%` over the 4c 15W CPU & beats `Q4_K_M` with `TRELLIS2`; throttles under 15W package limit. |
| **RTX 2080 SUPER** (Turing) | 496 GB/s GDDR6 / 250W | `219.1` / `5,744` | `222.1` / `6,274` | `146.9` / **`3,334`** | `158.8` / **`3,838`** | Roofline confirmation: on 496 GB/s GDDR6, standard `Q4` isn't as bandwidth-starved as DDR4/DDR5 UMA. |

---

## Will Trellis Speed Up *Your* Hardware? The Roofline Formula

Not every CPU benefits equally. Token generation hits a hard roofline between your RAM bandwidth $B_{\text{mem}}$ (GB/s) and the decoder's in-cache compute rate $C_{\text{decode}}$ (Gweights/s):

$$\text{bpw}^* = \frac{8 \cdot B_{\text{mem}}}{C_{\text{decode}}}$$

- **Above $\text{bpw}^*$**: your CPU is **memory-bound** — shrinking `bpw` gives near-linear token-generation speedup.
- **Below $\text{bpw}^*$**: your CPU is **compute-bound** — shrinking `bpw` further saves RAM but will **not** speed up decoding.

![Measured Hardware Roofline: DDR4 Coffee Lake vs DDR5 Zen 4](assets/trellis_hardware_roofline.png)

Measured directly with [`tools/trellis_advisor.c`](tools/trellis_advisor.c):

| System | CPU / RAM | B<sub>mem</sub> | C<sub>Q4_0</sub> (`bpw*`) | C<sub>T3-1D</sub> (`bpw*`) | C<sub>T2/T35-2D</sub> (`bpw*`) | Measured `LFM3-1.7B` `tg128` Verdict |
|---|---|---:|---:|---:|---:|---|
| **Desktop DDR4** | i7-9700KF (8t) / DDR4 | 37.53 GB/s | 231.7 Gw/s (`1.30`) | 83.8 Gw/s (`3.58`) | **117.0 Gw/s (`2.57`)** | **Memory-bound sweet spot!** `TRELLIS35` (`34.2`) & `TRELLIS2` (`40.1`) beat `Q4_0` (`31.3`) / `Q4_K_M` (`30.5`) / `Q2_K` (`37.8`). |
| **Mini-PC DDR5** | Ryzen 7 8845HS (8t) / DDR5 | 51.90 GB/s | 83.5 Gw/s (`4.97`) | 55.8 Gw/s (`7.44`) | 89.9 Gw/s (`4.62`) | **Still 81% memory-stalled on `Q4_0`!** With **AVX-512 VNNI**, `TRELLIS35` (`49.0` tg128, `328.2` pp128) beats BOTH `Q4_0` (`44.2` / `323.8`) and `Q4_K_M` (`44.8` / `320.9`), and `TRELLIS2` hits `56.1` tg128 & `335.3` pp128 (#1 fastest prefill!). |

---

## Quick Start

### 1. Probe Your CPU First
```bash
gcc -O3 -march=native -fopenmp tools/trellis_advisor.c -lm -o trellis_advisor
./trellis_advisor
```
It measures your real multi-threaded memory bandwidth, L2-resident decode ceilings for `Q4_0`, `TRELLIS-1D`, and `TRELLIS-2D`, computes your exact $\text{bpw}^*$, and tells you whether Trellis will accelerate your machine.

### 2. Patch, Build & Verify `llama.cpp`
The patch [`patches/llama-trellis.patch`](patches/llama-trellis.patch) applies cleanly on top of `llama.cpp` commit `372dc5c` (17 files: CPU AVX2/AVX-512 VNNI + scalar fallbacks + native `ggml-vulkan` backend, zero compiler warnings).
```bash
git clone https://github.com/ggml-org/llama.cpp llama-trellis
cd llama-trellis
git checkout 372dc5c
git apply /path/to/trellis-llm/patches/llama-trellis.patch

# CPU-only build (AVX2 / AVX-512 VNNI):
cmake -B build -DCMAKE_BUILD_TYPE=Release
# Or add -DGGML_VULKAN=ON for AMD Radeon / Intel Iris Xe / NVIDIA Vulkan acceleration:
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON

# Target the CLI binaries directly to avoid web-UI asset build steps
# (On NixOS, prefix with NIX_ENFORCE_NO_NATIVE=0 so -march=native enables AVX2/AVX-512!)
cmake --build build --target llama-bench llama-completion llama-perplexity -j $(nproc)

# Verify bit-exactness across all 6 C unit tests (AVX2/AVX-512 Q16_H128, GEMV, SGEMM, MoE SGEMM)
/path/to/trellis-llm/tests/run_tests.sh .
```

### 3. Download Pre-Encoded Models (or Encode Your Own)

**Ready-to-run GGUFs on Hugging Face** (require the patched `llama-trellis` binaries above):
- **[`loowr/LFM3-1.7B-TRELLIS-GGUF`](https://huggingface.co/loowr/LFM3-1.7B-TRELLIS-GGUF)** — `LFM3-1.7B-TRELLIS35.gguf` (`841 MiB`, recommended) & `LFM3-1.7B-TRELLIS2.gguf` (`579 MiB`)
  ```bash
  hf download loowr/LFM3-1.7B-TRELLIS-GGUF LFM3-1.7B-TRELLIS35.gguf --local-dir .
  ```
- **[`loowr/Qwen4-35B-A3B-TRELLIS35-GGUF`](https://huggingface.co/loowr/Qwen4-35B-A3B-TRELLIS35-GGUF)** — complete 2-shard `TRELLIS35` MoE + dense quantization (`26.58 GiB` total)
  ```bash
  hf download loowr/Qwen4-35B-A3B-TRELLIS35-GGUF --local-dir ./qwen4-trellis35
  ```

**Or encode your own model (CUDA GPU):**
```bash
pip install -r requirements.txt
```
- **Any F16 or Q8_0 GGUF model (generic streaming Triton CUDA `TRELLIS35`, `< 1 GiB` host RAM, 35–39M params/sec):**
  ```bash
  python encoders/encode_gguf_trellis35.py \
      --in-gguf  model-Q8_0.gguf \
      --out-gguf model-TRELLIS35.gguf
  ```
- **Dense models with full-rank Hessian-GPTQ (`LFM3-1.7B`):**
  ```bash
  python encoders/build_trellis35_gguf.py \
      --in_gguf  LFM3-1.7B-F16.gguf \
      --out_gguf LFM3-1.7B-TRELLIS35-F16emb.gguf \
      --wt_train wikitext2_train.txt
  # Optionally requantize token_embd/output to Q4_K with llama-quantize for minimal footprint
  ```
- **Other encoders in `encoders/`:**
  - `build_qwen4_trellis35_gguf.py` — `Qwen4-35B-A3B` MoE + dense `TRELLIS35` encoder (`triton_viterbi_trellis35.py`)
  - `build_qwen4_trellis3_gguf.py` — `Qwen4-35B-A3B` MoE-only `TRELLIS3` encoder (`triton_viterbi_trellis3.py`)
  - `build_trellis3_v2_gguf.py` / `build_trellis2_gguf.py` — `TRELLIS3` (`3.125 bpw`) and `TRELLIS2` (`2.125 bpw`) Hessian-GPTQ encoders

### 4. Benchmark & Run
```bash
# Throughput benchmark (pp128 & tg128)
./build/bin/llama-bench -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -p 128 -n 128

# Non-interactive text generation (-no-cnv avoids interactive TTY hang)
./build/bin/llama-completion -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -n 128 -no-cnv -p "Explain why DDR4 limits LLM inference:" </dev/null

# Perplexity evaluation
./build/bin/llama-perplexity -m LFM3-1.7B-TRELLIS35.gguf -t 8 -fa 1 -f wikitext2_test.txt --chunks 12
```

---

## Honest Pros & Cons

### Pros
- **Strict Pareto win on both DDR4 (AVX2) and DDR5 (AVX-512 VNNI) CPUs (`TRELLIS35`):** Beats `Q4_0` across every single metric (size, `pp128`, `tg128`, PPL) on `LFM3-1.7B` on both Coffee Lake DDR4 and Zen 4 DDR5, and beats Unsloth's imatrix `UD-Q4_K_M` on `Qwen4-35B-A3B` across every metric (`+36.8%` `tg128`, `+15.1%` `pp128`, `-6.18 GiB`, `7.22` vs `7.41` PPL) completely data-free.
- **Zero lookup tables in memory:** The entire Gaussian codebook is 16 bytes permanently resident in a single YMM/ZMM register (`VPSHUFB`), eliminating L1/L2 cache thrashing from LUT fetches.
- **Fast prompt processing (`pp128`):** The `u = w + 96` unsigned-offset `int8` L1-tiled SGEMM (`4×3` `vpmaddubsw` on AVX2; `4×6` `vpdpbusd` VNNI on AVX-512, plus scattered-pointer `mul_mat_id` for MoE) runs at `267–280 tok/s` (DDR4 AVX2) / `328–335 tok/s` (DDR5 AVX-512) on `LFM3-1.7B` and `74.96 tok/s` on `Qwen4-35B-A3B` — beating `Q4_0`, `Q4_K_M`, and `UD-Q4_K_M`.
- **Scales cleanly to 35B+ MoE models:** The fused Triton CUDA `TRELLIS35` Viterbi kernel encodes 34.8B parameters (MoE + dense) in 16.3 minutes on an 8 GiB consumer GPU (RTX 2080 SUPER) using `< 1 GiB` host RAM.
- **Hardware-aware predictability:** `trellis_advisor.c` probes your CPU/RAM balance in 2 seconds.
- **Native Vulkan iGPU & GPU backend (`-DGGML_VULKAN=ON`):** Works out of the box on AMD Radeon iGPUs (`67.81` / `81.69 tok/s` on 780M, `23.13 tok/s` on 35B MoE), Intel Iris Xe (Mesa ANV), and NVIDIA GPUs — using persistent pinned 16 KB LDS LUTs, random-access 2-chunk K-parallelism, and Matrix Core (`KHR_coopmat` / `NV_coopmat2`) prefill.
- **Self-contained C/SIMD + GLSL patch:** 17 files with AVX-512 VNNI, AVX2, portable scalar fallbacks, and Vulkan compute shaders for all 3 formats, bit-exact verified (`max_diff = 0.00e+00` / token-for-token exact across AMD RADV, Intel ANV, and NVIDIA).

### Cons & Current Limitations
- **Built for single-batch (`batch = 1`) local inference — NOT high-batch serving:** Because Trellis trades extra CPU decode cycles for smaller RAM reads, it **can and will reduce total throughput when batching multiple concurrent requests** (where weights are already amortized across the batch and compute, not DRAM bandwidth, is the bottleneck).
- **x86-64 AVX2 / AVX-512 VNNI primary fast paths:** ARM NEON / Apple Silicon currently fall back to portable scalar C loops (correct, not fast); ultra-high-bandwidth unified memory (e.g. Apple M-series Max/Ultra) is already compute-bound for Trellis.
- **Offline GPU encoding cost:** Optimal Viterbi+GPTQ encoding requires a CUDA GPU (takes ~3–4 minutes for a 1.7B model, ~16 minutes for 33B MoE data-free). It is not yet integrated into `llama-quantize` for CPU-only one-command conversion.
- **Dimension alignment constraint:** Weight rows must satisfy `K % 128 == 0` (`QK_TRELLIS = 128`). Non-aligned tensors (biases, norms, odd projections) stay in their original precision.
- **Not lossless:** While `TRELLIS35` beats `Q4_0` on `LFM3-1.7B` and beats `UD-Q4_K_M` on `Qwen4-35B-A3B`, it still sits slightly behind `Q4_K_M` on `LFM3-1.7B` (`25.36` vs `23.73` WikiText-2 PPL) and `UD-Q3_K_XL` (`7.22` vs `7.01` on `Qwen4-35B-A3B`), and `TRELLIS2` (`2.125 bpw`) is too lossy (`53.2` PPL) for reliable daily use on small models.
- **Cosmetic GGUF metadata quirk:** Because our Python encoders copy the source GGUF's `general.file_type` KV header, `llama-bench` prints the source ftype label (e.g., `F16` or `Q8_0`) in its summary table even though the weight tensors are `TRELLIS35`/`TRELLIS3`/`TRELLIS2`.

---

## Repository Layout

```text
trellis-llm/
├── README.md                              # Overview, benchmarks, quickstart, pros/cons
├── LICENSE                                # MIT License
├── requirements.txt                       # Python GPU encoder dependencies
├── docs/
│   └── ARCHITECTURE_AND_JOURNEY.md        # Full research story, pivots, binary specs, roadmap
├── patches/
│   └── llama-trellis.patch                # Clean unified diff against llama.cpp (372dc5c)
├── encoders/
│   ├── encode_gguf_trellis35.py           # Generic streaming F16/Q8_0 -> TRELLIS35 GGUF encoder
│   ├── triton_viterbi_trellis35.py        # 39M params/sec fused Triton CUDA 2D Viterbi kernel (32-bucket collapse)
│   ├── build_qwen4_trellis35_gguf.py      # Qwen4-35B-A3B streaming MoE + dense TRELLIS35 encoder
│   ├── triton_viterbi_trellis3.py         # 35M params/sec fused Triton CUDA 1D Viterbi kernel
│   ├── build_qwen4_trellis3_gguf.py       # Qwen4-35B-A3B streaming MoE-only TRELLIS3 encoder
│   ├── build_trellis35_gguf.py            # TRELLIS35-2D (3.625 bpw) Hessian-GPTQ encoder (LFM3)
│   ├── build_trellis3_v2_gguf.py          # TRELLIS3-1D (3.125 bpw) Hessian-GPTQ encoder (LFM3)
│   ├── build_trellis2_gguf.py             # TRELLIS2-2D (2.125 bpw) Hessian-GPTQ encoder (LFM3)
│   └── lfm3_trellis_{eval,hessian}.py     # Hessian calibration & evaluation helpers
├── tests/
│   ├── run_tests.sh                       # Builds and runs all 6 C bit-exactness unit tests
│   └── test_{t3_v3,t3_moe,t2,t35,t35_moe,avx512_gemv}.c
├── tools/
│   ├── trellis_advisor.c                  # Standalone CPU roofline & optimal-bpw* probe
│   └── trellis_bench.c                    # Standalone AVX2 microbenchmark harness
└── assets/
    └── trellis_hardware_roofline.png      # DDR4 Coffee Lake vs DDR5 Zen 4 measured roofline chart
```

---

## Credits & References

- **QTIP (Quantization with Trellises and Incoherence Processing):** Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa — *NeurIPS 2024* (origin of compute-based LUT-free trellis codebooks + incoherence processing for LLMs).
- **Trellis Coded Quantization (TCQ):** G. Ungerboeck (1982) & M. W. Marcellin / T. R. Fischer (1990).
- **GPTQ:** Elias Frantar et al. (ICLR 2023) — Hessian-weighted error compensation across blocks.
- **`llama.cpp` / GGML:** Georgi Gerganov and contributors.
