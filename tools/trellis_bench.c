// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// trellis-llm-note: nevada steven babe floor shadow abuse
/*
 * trellis_bench.c — Real AVX2 + OpenMP DDR4 Bandwidth & Viterbi Accuracy Benchmark
 *
 * Part 1: Hardware Speed Test (y = W @ x, single-token LLM matvec, batch=1)
 *   Matrix: M=131072, K=4096 -> 536.87M weights (11x–90x larger than 12 MiB L3 cache!)
 *   Compares hand-tuned AVX2+FMA+OpenMP kernels:
 *     - STREAM read ceiling (raw DDR4 bandwidth)
 *     - FP16       (16.0 bpw = 1,024 MB)
 *     - Q8_0       ( 8.5 bpw =   544 MB, block-32 scale)
 *     - Q4_0       ( 4.5 bpw =   288 MB, FP32 FMA & fast int16 madd_epi16)
 *     - Trellis-2b ( 2.0 bpw =   128 MB):
 *         (a) Naive epi32 Irwin-Hall (shows what happens when decode exceeds CPU roofline!)
 *         (b) Optimized epi16 + VPSHUFB register-LUT + madd_epi16 (0B RAM LUT — beats Q4_0!)
 *         (c) Optimized Trellis-2b + full Hadamard FWHT on x
 *
 * Part 2: Real 12-bit Viterbi Trellis Encoder + Hadamard Rotation Accuracy Test
 *   Uses the EXACT bit-identical VPSHUFB Gaussian decoder from kernel (b) on a heavy-tailed
 *   LLM weight matrix with 8x outlier channels!
 *
 * Compile: gcc -O3 -march=native -fopenmp trellis_bench.c -lm -o trellis_bench
 */

#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* Fast Walsh-Hadamard Transform (in-place, normalized by 1/sqrt(n)) */
static void fwht(float *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                float u = a[i + j];
                float v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) a[i] *= inv;
}

/* -------------------------------------------------------------------------
 * Shared Procedural Gaussian Decoder (EXACT bit-identical math in AVX2 & Viterbi!)
 *   - 16-bit/12-bit trellis state hashed via 16-bit odd multiply + xor-shift
 *   - Both low nibble of byte 0 and low nibble of byte 1 index a 16-entry signed
 *     Gaussian-quantile register table (VPSHUFB, 0 bytes RAM/L1!), then summed!
 *   - Sum of two independent Gaussian-shaped quantiles gives a crisp 256-level
 *     bell curve with unit variance after multiplying by GAUSS16_INV_STD.
 * ------------------------------------------------------------------------- */
#define TRELLIS_MULT16 0x9E37u
#define TRELLIS_MULT32 0x9E3779B1u

/* 16 symmetric N(0,1) quantile values scaled by ~24 (fits cleanly in int8) */
static const int8_t GAUSS_Q16[16] = {
    -47, -33, -25, -19, -14, -10, -6, -2,
      2,   6,  10,  14,  19,  25, 33, 47
};
/* Std of sum of two independent draws from GAUSS_Q16:
 * E[g^2] = 2*(47^2+33^2+25^2+19^2+14^2+10^2+6^2+2^2)/16 = 577.5 -> sum var = 1155.0 -> std = 33.9853 */
#define GAUSS16_INV_STD (1.0f / 33.985291f)

static inline int16_t decode_gauss16_int(uint16_t state) {
    uint16_t h = (uint16_t)(state * TRELLIS_MULT16);
    h ^= (uint16_t)(h >> 7);
    int16_t g0 = (int16_t)GAUSS_Q16[h & 0x0Fu];
    int16_t g1 = (int16_t)GAUSS_Q16[(h >> 8) & 0x0Fu];
    return (int16_t)(g0 + g1);
}

static inline float decode_gauss16_float(uint16_t state) {
    return (float)decode_gauss16_int(state) * GAUSS16_INV_STD;
}

/* -------------------------------------------------------------------------
 * Part 1: AVX2 + OpenMP MatVec Kernels
 * ------------------------------------------------------------------------- */

static double bench_stream_read(const uint8_t *buf, size_t nbytes, int iters) {
    double best = 1e9;
    volatile uint64_t sink = 0;
    for (int it = 0; it < iters; it++) {
        double t0 = now_sec();
        uint64_t sum = 0;
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t i = 0; i < nbytes; i += 64) {
            __m256i v0 = _mm256_load_si256((const __m256i *)(buf + i));
            __m256i v1 = _mm256_load_si256((const __m256i *)(buf + i + 32));
            __m256i s = _mm256_add_epi64(v0, v1);
            sum += (uint64_t)_mm256_extract_epi64(s, 0);
        }
        double dt = now_sec() - t0;
        sink += sum;
        if (dt < best) best = dt;
    }
    return best;
}

static void matvec_fp16(const uint16_t *W, const float *x, float *y, int M, int K) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint16_t *wr = W + (size_t)r * K;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (int c = 0; c < K; c += 32) {
            acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + c))),      _mm256_loadu_ps(x + c),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + c + 8))),  _mm256_loadu_ps(x + c + 8),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + c + 16))), _mm256_loadu_ps(x + c + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(wr + c + 24))), _mm256_loadu_ps(x + c + 24), acc3);
        }
        y[r] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    }
}

typedef struct __attribute__((packed)) { uint16_t d; int8_t qs[32]; } block_q8_0;

static void matvec_q8_0(const block_q8_0 *W, const float *x, float *y, int M, int K) {
    int nb = K / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const block_q8_0 *br = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256 vd = _mm256_set1_ps(_cvtsh_ss(br[b].d));
            const int8_t *q = br[b].qs;
            const float *xb = x + b * 32;
            __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 0)))),  _mm256_loadu_ps(xb + 0));
            __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 8)))),  _mm256_loadu_ps(xb + 8));
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 16)))), _mm256_loadu_ps(xb + 16), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(q + 24)))), _mm256_loadu_ps(xb + 24), s1);
            acc = _mm256_fmadd_ps(vd, _mm256_add_ps(s0, s1), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

typedef struct __attribute__((packed)) { uint16_t d; uint8_t qs[16]; } block_q4_0;

static void matvec_q4_0_fp32(const block_q4_0 *W, const float *x, float *y, int M, int K) {
    int nb = K / 32;
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    const __m256i c8 = _mm256_set1_epi32(8);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const block_q4_0 *br = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m256 vd = _mm256_set1_ps(_cvtsh_ss(br[b].d));
            const float *xb = x + b * 32;
            __m128i packed = _mm_loadu_si128((const __m128i *)br[b].qs);
            __m128i lo = _mm_and_si128(packed, low_mask);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), low_mask);
            __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), c8)), _mm256_loadu_ps(xb + 0));
            __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), c8)), _mm256_loadu_ps(xb + 8));
            s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), c8)), _mm256_loadu_ps(xb + 16), s0);
            s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), c8)), _mm256_loadu_ps(xb + 24), s1);
            acc = _mm256_fmadd_ps(vd, _mm256_add_ps(s0, s1), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

/* Fast integer-dot Q4_0 (llama.cpp style: quantize x once to int16, use madd_epi16 -> maxes DDR4!) */
static void matvec_q4_0_fast(const block_q4_0 *W, const float *x, float *y, int M, int K) {
    int16_t xq[4096] __attribute__((aligned(64)));
    float xmax = 1e-8f;
    for (int c = 0; c < K; c++) { float a = fabsf(x[c]); if (a > xmax) xmax = a; }
    float xscale = xmax / 1024.0f;
    float inv_xs = 1.0f / xscale;
    for (int c = 0; c < K; c++) xq[c] = (int16_t)lrintf(x[c] * inv_xs);

    int nb = K / 32;
    const __m128i low_mask = _mm_set1_epi8(0x0F);
    const __m256i c8 = _mm256_set1_epi16(8);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const block_q4_0 *br = W + (size_t)r * nb;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m128i packed = _mm_loadu_si128((const __m128i *)br[b].qs);
            __m256i w0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(packed, low_mask)), c8);
            __m256i w1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(packed, 4), low_mask)), c8);
            __m256i d0 = _mm256_madd_epi16(w0, _mm256_load_si256((const __m256i *)(xq + b * 32)));
            __m256i d1 = _mm256_madd_epi16(w1, _mm256_load_si256((const __m256i *)(xq + b * 32 + 16)));
            __m256 vd = _mm256_set1_ps(_cvtsh_ss(br[b].d) * xscale);
            acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(_mm256_add_epi32(d0, d1)), acc);
        }
        y[r] = hsum256_ps(acc);
    }
}

/* (a) Naive epi32 Trellis-2bit (16+ ops / 8 weights -> intentionally shows compute-bound wall!) */
static void matvec_trellis_naive_epi32(const uint16_t *W, const float *row_scales, const float *x, float *y, int M, int K) {
    const int n_steps = K / 8;
    const __m256i shift_vec = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i mask3 = _mm256_set1_epi32(3), mask12 = _mm256_set1_epi32(0x0FFF);
    const __m256i mult_c = _mm256_set1_epi32((int)TRELLIS_MULT32), mask15 = _mm256_set1_epi32(15), c30 = _mm256_set1_epi32(30);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint16_t *wr = W + (size_t)r * n_steps;
        __m256i st = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        __m256 acc = _mm256_setzero_ps();
        for (int s = 0; s < n_steps; s++) {
            __m256i b = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)wr[s]), shift_vec), mask3);
            st = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi32(st, 2), b), mask12);
            __m256i h = _mm256_mullo_epi32(st, mult_c);
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 13));
            __m256i g = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_and_si256(h, mask15), _mm256_and_si256(_mm256_srli_epi32(h, 4), mask15)),
                _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(h, 8), mask15), _mm256_and_si256(_mm256_srli_epi32(h, 12), mask15)));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(g, c30)), _mm256_loadu_ps(x + s * 8), acc);
        }
        y[r] = hsum256_ps(acc) * (row_scales[r] / 9.219544f);
    }
}

/* (b) OPTIMIZED AVX2 epi16 + VPSHUFB register-LUT Trellis-2bit (2.0 bpw, 0 bytes LUT RAM!)
 *     Layout: 16 bytes = 4 consecutive 2-bit steps across 16 parallel lanes = 64 weights!
 *     Unrolled 2x across independent state registers (st0, st1) = 128 weights per iteration
 *     (32 bytes read from DDR4 -> 2x fewer bytes than Q4_0!).
 *     Decode cost: ~8 AVX2 instructions per 16 weights = ~0.5 instructions/weight!
 */
#define TRELLIS_STEP16(ST, BITS, VX_PTR, ACC) do { \
    ST = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi16(ST, 2), BITS), mask12); \
    __m256i _h = _mm256_mullo_epi16(ST, mult16); \
    _h = _mm256_xor_si256(_h, _mm256_srli_epi16(_h, 7)); \
    __m256i _g = _mm256_shuffle_epi8(gauss_lut, _mm256_and_si256(_h, mask0f)); \
    __m256i _w16 = _mm256_maddubs_epi16(ones_u8, _g); \
    ACC = _mm256_add_epi32(ACC, _mm256_madd_epi16(_w16, _mm256_load_si256((const __m256i *)(VX_PTR)))); \
} while (0)

static void matvec_trellis_fast_avx2(const uint8_t *W, const float *row_scales, const float *x, float *y, int M, int K, int do_fwht) {
    float xbuf[4096];
    const float *xp = x;
    if (do_fwht) {
        memcpy(xbuf, x, sizeof(float) * K);
        fwht(xbuf, K);
        xp = xbuf;
    }

    /* Quantize 1D activation vector x once to int16 (takes < 2 microseconds!) */
    int16_t xq[4096] __attribute__((aligned(64)));
    float xmax = 1e-8f;
    for (int c = 0; c < K; c++) { float a = fabsf(xp[c]); if (a > xmax) xmax = a; }
    float xscale = xmax / 1024.0f;
    float inv_xs = 1.0f / xscale;
    for (int c = 0; c < K; c++) xq[c] = (int16_t)lrintf(xp[c] * inv_xs);

    const __m128i lut128 = _mm_loadu_si128((const __m128i *)GAUSS_Q16);
    const __m256i gauss_lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i mult16  = _mm256_set1_epi16((short)TRELLIS_MULT16);
    const __m256i mask12  = _mm256_set1_epi16(0x0FFF);
    const __m256i mask0f  = _mm256_set1_epi8(0x0F);
    const __m256i mask3   = _mm256_set1_epi16(3);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const size_t row_bytes = (size_t)K / 4; /* exact 2.0 bits per weight! */

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint8_t *wr = W + (size_t)r * row_bytes;
        __m256i st0 = _mm256_setr_epi16(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);
        __m256i st1 = _mm256_setr_epi16(17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int c = 0; c < K; c += 128) {
            /* Load 32 bytes = 128 x 2-bit symbols (2 independent 64-weight blocks!) */
            __m256i p0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(wr + (c >> 2))));
            __m256i p1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(wr + (c >> 2) + 16)));

            /* Step 0 (32 weights: 16 on st0 + 16 on st1) */
            TRELLIS_STEP16(st0, _mm256_and_si256(p0, mask3), xq + c + 0,  acc0);
            TRELLIS_STEP16(st1, _mm256_and_si256(p1, mask3), xq + c + 64, acc1);

            /* Step 1 (32 weights) */
            TRELLIS_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(p0, 2), mask3), xq + c + 16, acc0);
            TRELLIS_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(p1, 2), mask3), xq + c + 80, acc1);

            /* Step 2 (32 weights) */
            TRELLIS_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(p0, 4), mask3), xq + c + 32, acc0);
            TRELLIS_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(p1, 4), mask3), xq + c + 96, acc1);

            /* Step 3 (32 weights) */
            TRELLIS_STEP16(st0, _mm256_srli_epi16(p0, 6), xq + c + 48,  acc0);
            TRELLIS_STEP16(st1, _mm256_srli_epi16(p1, 6), xq + c + 112, acc1);
        }
        int32_t total = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        y[r] = (float)total * (row_scales[r] * xscale * GAUSS16_INV_STD);
    }
}

/* (c) OPTIMIZED AVX2 epi16 + VPSHUFB register-LUT Trellis-3bit (3.0 bpw, 0 bytes LUT RAM!)
 *     Layout: 48 bytes = 8 consecutive 3-bit steps across 16 parallel lanes = 128 weights!
 *       - byte block 0 (16B): bits 0..7   of 24-bit stream for each of 16 lanes
 *       - byte block 1 (16B): bits 8..15
 *       - byte block 2 (16B): bits 16..23
 *     Unpacks all 8 steps (128 weights) with pure shifts/masks — 0 scalar ops, 0 LUT RAM!
 */
#define TRELLIS3_STEP16(ST, BITS, VX_PTR, ACC) do { \
    ST = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi16(ST, 3), BITS), mask12); \
    __m256i _h = _mm256_mullo_epi16(ST, mult16); \
    _h = _mm256_xor_si256(_h, _mm256_srli_epi16(_h, 7)); \
    __m256i _g = _mm256_shuffle_epi8(gauss_lut, _mm256_and_si256(_h, mask0f)); \
    __m256i _w16 = _mm256_maddubs_epi16(ones_u8, _g); \
    ACC = _mm256_add_epi32(ACC, _mm256_madd_epi16(_w16, _mm256_load_si256((const __m256i *)(VX_PTR)))); \
} while (0)

static void matvec_trellis3_fast_avx2(const uint8_t *W, const float *row_scales, const float *x, float *y, int M, int K, int do_fwht) {
    float xbuf[4096];
    const float *xp = x;
    if (do_fwht) {
        memcpy(xbuf, x, sizeof(float) * K);
        fwht(xbuf, K);
        xp = xbuf;
    }

    int16_t xq[4096] __attribute__((aligned(64)));
    float xmax = 1e-8f;
    for (int c = 0; c < K; c++) { float a = fabsf(xp[c]); if (a > xmax) xmax = a; }
    float xscale = xmax / 1024.0f;
    float inv_xs = 1.0f / xscale;
    for (int c = 0; c < K; c++) xq[c] = (int16_t)lrintf(xp[c] * inv_xs);

    const __m256i gauss_lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)GAUSS_Q16));
    const __m256i mult16  = _mm256_set1_epi16((short)TRELLIS_MULT16);
    const __m256i mask12  = _mm256_set1_epi16(0x0FFF);
    const __m256i mask0f  = _mm256_set1_epi8(0x0F);
    const __m256i mask7   = _mm256_set1_epi16(7);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const size_t row_bytes = ((size_t)K * 3) / 8; /* exact 3.0 bits per weight! */

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < M; r++) {
        const uint8_t *wr = W + (size_t)r * row_bytes;
        __m256i st0 = _mm256_setr_epi16(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);
        __m256i st1 = _mm256_setr_epi16(17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32);
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        /* Process 256 weights = 96 bytes per iteration (two independent 128-weight blocks: st0 + st1) */
        for (int c = 0; c < K; c += 256) {
            const uint8_t *p = wr + ((size_t)c * 3) / 8;
            /* Block 0 (48 bytes -> 128 weights on st0) */
            __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 0)));
            __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 16)));
            __m256i a2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 32)));
            __m256i lo0 = _mm256_or_si256(a0, _mm256_slli_epi16(a1, 8));
            __m256i hi0 = _mm256_or_si256(_mm256_srli_epi16(a1, 7), _mm256_slli_epi16(a2, 1));

            /* Block 1 (48 bytes -> 128 weights on st1) */
            __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 48)));
            __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 64)));
            __m256i b2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 80)));
            __m256i lo1 = _mm256_or_si256(b0, _mm256_slli_epi16(b1, 8));
            __m256i hi1 = _mm256_or_si256(_mm256_srli_epi16(b1, 7), _mm256_slli_epi16(b2, 1));

            /* 8 interleaved steps across st0 and st1 */
            TRELLIS3_STEP16(st0, _mm256_and_si256(lo0, mask7),                     xq + c + 0,   acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(lo1, mask7),                     xq + c + 128, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(lo0, 3), mask7), xq + c + 16,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(lo1, 3), mask7), xq + c + 144, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(lo0, 6), mask7), xq + c + 32,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(lo1, 6), mask7), xq + c + 160, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(lo0, 9), mask7), xq + c + 48,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(lo1, 9), mask7), xq + c + 176, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(lo0, 12), mask7),xq + c + 64,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(lo1, 12), mask7),xq + c + 192, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(hi0, mask7),                     xq + c + 80,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(hi1, mask7),                     xq + c + 208, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(hi0, 3), mask7), xq + c + 96,  acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(hi1, 3), mask7), xq + c + 224, acc1);
            TRELLIS3_STEP16(st0, _mm256_and_si256(_mm256_srli_epi16(hi0, 6), mask7), xq + c + 112, acc0);
            TRELLIS3_STEP16(st1, _mm256_and_si256(_mm256_srli_epi16(hi1, 6), mask7), xq + c + 240, acc1);
        }
        int32_t total = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        y[r] = (float)total * (row_scales[r] * xscale * GAUSS16_INV_STD);
    }
}

/* -------------------------------------------------------------------------
 * Part 2: Real 12-bit Viterbi Trellis Encoder (2-bit AND 3-bit)
 * ------------------------------------------------------------------------- */
static uint32_t rng_state = 123456789u;
static inline float rand_uniform(void) {
    uint32_t x = rng_state; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng_state = x;
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}
static float rand_normal(void) {
    return sqrtf(-2.0f * logf(rand_uniform() + 1e-7f)) * cosf(6.283185307f * rand_uniform());
}

static void viterbi_encode_12bit_bits(const float *target, int N, int bits, uint8_t *out_syms, float *out_recon) {
    const int S = 4096;
    const int fanin = 1 << bits; /* 4 for 2-bit, 8 for 3-bit */
    const int hi_shift = 12 - bits;
    const int sym_mask = fanin - 1;
    float *val_lut = (float *)malloc(sizeof(float) * S);
    for (int s = 0; s < S; s++) val_lut[s] = decode_gauss16_float((uint16_t)s);

    float *dp_cur  = (float *)malloc(sizeof(float) * S);
    float *dp_next = (float *)malloc(sizeof(float) * S);
    uint16_t *back = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)N * S);

    for (int s = 0; s < S; s++) dp_cur[s] = 1e30f;
    dp_cur[1] = 0.0f;

    for (int t = 0; t < N; t++) {
        float w_tgt = target[t];
        uint16_t *bt = back + (size_t)t * S;
        for (int ns = 0; ns < S; ns++) {
            float diff = w_tgt - val_lut[ns];
            float emit = diff * diff;
            int base = ns >> bits;
            int best_ps = base;
            float best_cost = dp_cur[base];
            for (int hi = 1; hi < fanin; hi++) {
                int ps = base | (hi << hi_shift);
                float c = dp_cur[ps];
                if (c < best_cost) { best_cost = c; best_ps = ps; }
            }
            dp_next[ns] = best_cost + emit;
            bt[ns] = (uint16_t)best_ps;
        }
        float *tmp = dp_cur; dp_cur = dp_next; dp_next = tmp;
    }

    int best_s = 0;
    for (int s = 1; s < S; s++) if (dp_cur[s] < dp_cur[best_s]) best_s = s;
    int cur_s = best_s;
    for (int t = N - 1; t >= 0; t--) {
        out_syms[t] = (uint8_t)(cur_s & sym_mask);
        out_recon[t] = val_lut[cur_s];
        cur_s = back[(size_t)t * S + cur_s];
    }
    free(val_lut); free(dp_cur); free(dp_next); free(back);
}

static void run_accuracy_test(void) {
    printf("\n==============================================================================\n");
    printf("PART 2: REAL 12-BIT VITERBI TRELLIS ACCURACY (BIT-IDENTICAL VPSHUFB DECODER)\n");
    printf("==============================================================================\n");
    const int R = 64, K = 512;
    float *W = (float *)malloc(sizeof(float) * R * K);
    float *x = (float *)malloc(sizeof(float) * K);

    int outlier_col[512] = {0};
    for (int c = 0; c < K; c++) {
        outlier_col[c] = (c % 47 == 0) ? 1 : 0;
        x[c] = rand_normal() * (outlier_col[c] ? 4.0f : 1.0f);
    }
    for (int r = 0; r < R; r++)
        for (int c = 0; c < K; c++)
            W[r * K + c] = rand_normal() * (outlier_col[c] ? 8.0f : 1.0f);

    float *y_ref = (float *)malloc(sizeof(float) * R);
    double y_norm2 = 0.0;
    for (int r = 0; r < R; r++) {
        double s = 0.0;
        for (int c = 0; c < K; c++) s += (double)W[r * K + c] * x[c];
        y_ref[r] = (float)s;
        y_norm2 += s * s;
    }

    float signs[512], x_rot[512];
    for (int c = 0; c < K; c++) { signs[c] = (rand_uniform() > 0.5f) ? 1.0f : -1.0f; x_rot[c] = x[c] * signs[c]; }
    fwht(x_rot, K);

    double err_s2 = 0, err_hs2 = 0, err_tr2 = 0, err_tr3 = 0, err_q4 = 0;
    double w_s2 = 0, w_hs2 = 0, w_tr2 = 0, w_tr3 = 0, w_q4 = 0, w_n2 = 0;
    const float LM2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};

    double t0 = now_sec();
    #pragma omp parallel for reduction(+:err_s2,err_hs2,err_tr2,err_tr3,err_q4,w_s2,w_hs2,w_tr2,w_tr3,w_q4,w_n2)
    for (int r = 0; r < R; r++) {
        const float *wr = W + r * K;
        float wr_rot[512], norm_row[512], recon[512];
        uint8_t syms[512];

        double rms2 = 0;
        for (int c = 0; c < K; c++) rms2 += (double)wr[c] * wr[c];
        float rms = sqrtf((float)(rms2 / K)) + 1e-8f;
        w_n2 += rms2;

        double y_s2 = 0;
        for (int c = 0; c < K; c++) {
            float z = wr[c] / rms;
            int bi = 0; float bd = fabsf(z - LM2[0]);
            for (int k = 1; k < 4; k++) { float d = fabsf(z - LM2[k]); if (d < bd) { bd = d; bi = k; } }
            float wh = LM2[bi] * rms; y_s2 += (double)wh * x[c];
            double dw = wh - wr[c]; w_s2 += dw * dw;
        }
        err_s2 += (y_s2 - y_ref[r]) * (y_s2 - y_ref[r]);

        double y_q4 = 0;
        for (int b = 0; b < K; b += 32) {
            float amax = 0;
            for (int j = 0; j < 32; j++) { float a = fabsf(wr[b + j]); if (a > amax) amax = a; }
            float d = amax / 7.5f + 1e-8f;
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(wr[b + j] / d);
                if (q < -8) q = -8; if (q > 7) q = 7;
                float wh = (float)q * d; y_q4 += (double)wh * x[b + j];
                double dw = wh - wr[b + j]; w_q4 += dw * dw;
            }
        }
        err_q4 += (y_q4 - y_ref[r]) * (y_q4 - y_ref[r]);

        for (int c = 0; c < K; c++) wr_rot[c] = wr[c] * signs[c];
        fwht(wr_rot, K);

        double y_hs2 = 0;
        for (int c = 0; c < K; c++) {
            float z = wr_rot[c] / rms;
            int bi = 0; float bd = fabsf(z - LM2[0]);
            for (int k = 1; k < 4; k++) { float d = fabsf(z - LM2[k]); if (d < bd) { bd = d; bi = k; } }
            float wh = LM2[bi] * rms; y_hs2 += (double)wh * x_rot[c];
            double dw = wh - wr_rot[c]; w_hs2 += dw * dw;
        }
        err_hs2 += (y_hs2 - y_ref[r]) * (y_hs2 - y_ref[r]);

        for (int c = 0; c < K; c++) norm_row[c] = wr_rot[c] / rms;
        viterbi_encode_12bit_bits(norm_row, K, 2, syms, recon);
        double y_tr2 = 0;
        for (int c = 0; c < K; c++) {
            float wh = recon[c] * rms; y_tr2 += (double)wh * x_rot[c];
            double dw = wh - wr_rot[c]; w_tr2 += dw * dw;
        }
        err_tr2 += (y_tr2 - y_ref[r]) * (y_tr2 - y_ref[r]);

        viterbi_encode_12bit_bits(norm_row, K, 3, syms, recon);
        double y_tr3 = 0;
        for (int c = 0; c < K; c++) {
            float wh = recon[c] * rms; y_tr3 += (double)wh * x_rot[c];
            double dw = wh - wr_rot[c]; w_tr3 += dw * dw;
        }
        err_tr3 += (y_tr3 - y_ref[r]) * (y_tr3 - y_ref[r]);
    }

    printf("Encoded %d x %d outlier matrix via 12-bit Viterbi DP (2b+3b) in %.2fs\n\n", R, K, now_sec() - t0);
    printf("  Method                               | Bits/W | Weight Rel.RMSE | MatVec (Wx) Rel.Err | SNR (dB)\n");
    printf("  -------------------------------------+--------+-----------------+---------------------+---------\n");
    struct { const char *name; double bpw; double wmse; double emse; } rows[5] = {
        {"Naive Scalar 2-bit (no rotation)",      2.0, w_s2,  err_s2},
        {"Hadamard + Scalar 2-bit (Lloyd-Max)",   2.0, w_hs2, err_hs2},
        {"Hadamard + Viterbi Trellis 2-bit",      2.0, w_tr2, err_tr2},
        {"Hadamard + Viterbi Trellis 3-bit",      3.0, w_tr3, err_tr3},
        {"Standard Q4_0 (block-32 reference)",    4.5, w_q4,  err_q4},
    };
    for (int i = 0; i < 5; i++) {
        printf("  %-36s |  %4.1f  |     %6.2f%%     |       %6.2f%%       | %6.2f dB\n",
               rows[i].name, rows[i].bpw, 100.0 * sqrt(rows[i].wmse / w_n2),
               100.0 * sqrt(rows[i].emse / y_norm2), 10.0 * log10(y_norm2 / (rows[i].emse + 1e-12)));
    }
    free(W); free(x); free(y_ref);
}

int main(void) {
    const int M = 131072, K = 4096;
    const size_t N = (size_t)M * K;
    const int ITERS = 6;

    printf("==============================================================================\n");
    printf("PART 1: REAL DDR4 + AVX2 MATVEC SPEED BENCHMARK (i7-9700KF, 8 CORES)\n");
    printf("==============================================================================\n");
    printf("Matrix: %d x %d = %.2fM weights (11x–90x larger than 12 MiB L3 cache!)\n\n", M, K, (double)N / 1e6);

    float *x = (float *)aligned_alloc(64, sizeof(float) * K);
    float *y = (float *)aligned_alloc(64, sizeof(float) * M);
    float *row_scales = (float *)aligned_alloc(64, sizeof(float) * M);
    for (int c = 0; c < K; c++) x[c] = (float)((c % 17) - 8) * 0.1f;
    for (int r = 0; r < M; r++) row_scales[r] = 0.05f;

    /* 0. Raw DDR4 STREAM ceiling */
    size_t sb = 512ULL * 1024 * 1024;
    uint8_t *sbuf = (uint8_t *)aligned_alloc(64, sb);
    memset(sbuf, 0x5A, sb);
    double ddr4_gbps = ((double)sb / 1e9) / bench_stream_read(sbuf, sb, ITERS);
    printf("  Raw DDR4 STREAM Read Ceiling (512 MB): %.2f GB/s\n", ddr4_gbps);
    printf("  (Physical speed-of-light floor: Q4_0=288MB -> %.2f ms | Trellis-2b=128MB -> %.2f ms)\n\n",
           1e3 * (288.0 * 1024 * 1024 / 1e9) / ddr4_gbps, 1e3 * (128.0 * 1024 * 1024 / 1e9) / ddr4_gbps);
    free(sbuf);

    /* 1. FP16 */
    size_t sz_fp16 = N * 2;
    uint16_t *W_fp16 = (uint16_t *)aligned_alloc(64, sz_fp16); memset(W_fp16, 0x3C, sz_fp16);
    double best_fp16 = 1e9;
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_fp16(W_fp16, x, y, M, K); double dt = now_sec() - t0; if (dt < best_fp16) best_fp16 = dt; }
    free(W_fp16);

    /* 2. Q8_0 */
    size_t nb = (size_t)M * (K / 32), sz_q8 = nb * sizeof(block_q8_0);
    block_q8_0 *W_q8 = (block_q8_0 *)aligned_alloc(64, ((sz_q8 + 63) / 64) * 64); memset(W_q8, 0x2A, sz_q8);
    double best_q8 = 1e9;
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_q8_0(W_q8, x, y, M, K); double dt = now_sec() - t0; if (dt < best_q8) best_q8 = dt; }
    free(W_q8);

    /* 3. Q4_0 (FP32 FMA & fast int16 madd_epi16) */
    size_t sz_q4 = nb * sizeof(block_q4_0);
    block_q4_0 *W_q4 = (block_q4_0 *)aligned_alloc(64, ((sz_q4 + 63) / 64) * 64); memset(W_q4, 0x5A, sz_q4);
    double best_q4_fp = 1e9, best_q4_fast = 1e9;
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_q4_0_fp32(W_q4, x, y, M, K); double dt = now_sec() - t0; if (dt < best_q4_fp) best_q4_fp = dt; }
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_q4_0_fast(W_q4, x, y, M, K); double dt = now_sec() - t0; if (dt < best_q4_fast) best_q4_fast = dt; }
    double chk_q4 = y[0] + y[M - 1];
    free(W_q4);

    /* 4. Trellis-2bit (naive epi32 vs optimized epi16 + VPSHUFB register-LUT) */
    size_t sz_tr = N / 4; /* exact 2.0 bits/weight = 128 MiB */
    uint8_t *W_tr = (uint8_t *)aligned_alloc(64, sz_tr); memset(W_tr, 0x6B, sz_tr);
    double best_tr_naive = 1e9, best_tr_fast = 1e9, best_tr_fwht = 1e9;
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_trellis_naive_epi32((const uint16_t *)W_tr, row_scales, x, y, M, K); double dt = now_sec() - t0; if (dt < best_tr_naive) best_tr_naive = dt; }
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_trellis_fast_avx2(W_tr, row_scales, x, y, M, K, 0); double dt = now_sec() - t0; if (dt < best_tr_fast) best_tr_fast = dt; }
    double chk_tr = y[0] + y[M - 1];
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_trellis_fast_avx2(W_tr, row_scales, x, y, M, K, 1); double dt = now_sec() - t0; if (dt < best_tr_fwht) best_tr_fwht = dt; }
    free(W_tr);

    /* 4b. Trellis-3bit (3.0 bpw = 192 MiB) */
    size_t sz_tr3 = (N * 3) / 8;
    uint8_t *W_tr3 = (uint8_t *)aligned_alloc(64, sz_tr3); memset(W_tr3, 0x6B, sz_tr3);
    double best_tr3 = 1e9;
    for (int it = 0; it < ITERS; it++) { double t0 = now_sec(); matvec_trellis3_fast_avx2(W_tr3, row_scales, x, y, M, K, 1); double dt = now_sec() - t0; if (dt < best_tr3) best_tr3 = dt; }
    free(W_tr3);

    printf("  Kernel                                |  RAM Size |  Time (ms) | Eff.BW | Eff.GFLOP/s | vs FP16 | vs Q4_0\n");
    printf("  --------------------------------------+-----------+------------+--------+-------------+---------+--------\n");
    struct { const char *name; size_t sz; double dt; } res[8] = {
        {"FP16 (F16C + AVX2 FMA, 16.0 bpw)",       sz_fp16, best_fp16},
        {"Q8_0 (AVX2, 8.5 bpw)",                 sz_q8,   best_q8},
        {"Q4_0 (AVX2 FP32 FMA, 4.5 bpw)",        sz_q4,   best_q4_fp},
        {"Q4_0 (AVX2 int16 madd, 4.5 bpw)",      sz_q4,   best_q4_fast},
        {"Trellis-2b NAIVE (epi32, 2.0 bpw)",    sz_tr,   best_tr_naive},
        {"Trellis-3b FAST + FWHT (3.0 bpw)",     sz_tr3,  best_tr3},
        {"Trellis-2b FAST (epi16+VPSHUFB)",      sz_tr,   best_tr_fast},
        {"Trellis-2b FAST + FWHT (2.0 bpw)",     sz_tr,   best_tr_fwht},
    };
    double flops = 2.0 * (double)N;
    for (int i = 0; i < 8; i++) {
        printf("  %-37s | %6.1f MB | %7.2f ms | %4.1fGB | %8.1f GF |  %5.2fx |  %5.2fx\n",
               res[i].name, (double)res[i].sz / (1024.0 * 1024.0), res[i].dt * 1e3,
               ((double)res[i].sz / 1e9) / res[i].dt, (flops / 1e9) / res[i].dt,
               best_fp16 / res[i].dt, best_q4_fast / res[i].dt);
    }
    printf("\n  (checksums: Q4=%.1f Trellis=%.1f)\n", chk_q4, chk_tr);

    free(x); free(y); free(row_scales);
    run_accuracy_test();
    return 0;
}
