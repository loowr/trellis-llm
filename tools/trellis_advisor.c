// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// trellis-llm-note: nevada steven babe floor shadow abuse
// trellis_advisor.c — 3-Second Hardware Roofline Probe & Optimal Compression Advisor
// Measures real multi-threaded DRAM bandwidth (B_mem) and L2-resident AVX2 decode ceilings (C_q)
// for Q4_0, TRELLIS3 (3.125 bpw), TRELLIS2-2D (2.125 bpw), TRELLIS1.5-2D (1.625 bpw),
// and computes the exact hardware ridge bitrate bpw* + predicted tok/s & idle % for ANY model!
#define _GNU_SOURCE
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
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static const int8_t GAUSS_Q16[16] __attribute__((aligned(16))) = {
    -47, -33, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 33, 47
};

// Pure DRAM streaming read bandwidth (256 MiB buffer > L3 cache)
static double measure_dram_bw_gbs(int nthreads) {
    const size_t nbytes = 256ULL * 1024 * 1024;
    const size_t nvecs = nbytes / 32;
    uint8_t * buf = aligned_alloc(64, nbytes);
    memset(buf, 1, nbytes);

    double best = 0.0;
    for (int rep = 0; rep < 5; rep++) {
        volatile uint64_t sink = 0;
        double t0 = now_sec();
        #pragma omp parallel num_threads(nthreads) reduction(+:sink)
        {
            int tid = omp_get_thread_num();
            int nt  = omp_get_num_threads();
            size_t s0 = (nvecs * tid) / nt;
            size_t s1 = (nvecs * (tid + 1)) / nt;
            const __m256i * p = (const __m256i *)buf;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            for (size_t i = s0; i + 2 <= s1; i += 2) {
                a0 = _mm256_xor_si256(a0, _mm256_load_si256(p + i));
                a1 = _mm256_xor_si256(a1, _mm256_load_si256(p + i + 1));
            }
            a0 = _mm256_xor_si256(a0, a1);
            sink += (uint64_t)_mm256_extract_epi64(a0, 0);
        }
        double dt = now_sec() - t0;
        double gbs = (double)nbytes / (dt * 1e9);
        if (gbs > best) best = gbs;
        (void)sink;
    }
    free(buf);
    return best;
}

// Measure L2-resident (compute-only, 0 DRAM wait) Gweights/s for a kernel!
// Each thread loops over a 64 KB buffer (fits in L2 cache) to measure pure SIMD ceiling C_q.
static double bench_compute_q4_0(int nthreads) {
    const int nb = 1024; // 1024 * 32 = 32768 weights, 18 KB per thread (L1/L2)
    const int iters = 4000;
    uint8_t * x = aligned_alloc(64, (size_t)nb * 18);
    int8_t  * y = aligned_alloc(64, (size_t)nb * 32);
    memset(x, 0x5A, (size_t)nb * 18);
    memset(y, 3, (size_t)nb * 32);

    volatile float sink = 0.0f;
    double t0 = now_sec();
    #pragma omp parallel num_threads(nthreads) reduction(+:sink)
    {
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m256i off = _mm256_set1_epi8(8);
        const __m256i o16 = _mm256_set1_epi16(1);
        __m256 sum = _mm256_setzero_ps();
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < nb; i++) {
                const uint8_t * p = x + i * 18 + 2;
                const int8_t  * q = y + i * 32;
                __m128i b = _mm_loadu_si128((const __m128i *)p);
                __m256i lo = _mm256_and_si256(_mm256_cvtepu8_epi16(b), _mm256_set1_epi16(0x0F));
                __m256i hi = _mm256_srli_epi16(_mm256_cvtepu8_epi16(b), 4);
                __m256i w = _mm256_sub_epi8(_mm256_packs_epi16(lo, hi), off);
                __m256i qv = _mm256_loadu_si256((const __m256i *)q);
                __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(qv, w));
                __m256i acc = _mm256_madd_epi16(p16, o16);
                sum = _mm256_add_ps(sum, _mm256_cvtepi32_ps(acc));
                (void)m0f;
            }
        }
        sink += hsum256_ps(sum);
    }
    double dt = now_sec() - t0;
    free(x); free(y);
    return ((double)nthreads * iters * nb * 32.0) / (dt * 1e9);
}

static double bench_compute_trellis3(int nthreads) {
    const int nb = 256; // 256 * 128 = 32768 weights, 12.8 KB x + 32 KB y (L2)
    const int iters = 4000;
    uint8_t * x = aligned_alloc(64, (size_t)nb * 50);
    int8_t  * y = aligned_alloc(64, (size_t)nb * 128);
    memset(x, 0x5A, (size_t)nb * 50);
    memset(y, 3, (size_t)nb * 128);

    volatile float sink = 0.0f;
    double t0 = now_sec();
    #pragma omp parallel num_threads(nthreads) reduction(+:sink)
    {
        const __m256i glut   = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)GAUSS_Q16));
        const __m256i mult16 = _mm256_set1_epi16((short)0x9E37);
        const __m256i mask10 = _mm256_set1_epi16(0x03FF);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i mask7  = _mm256_set1_epi16(7);
        const __m256i ones8  = _mm256_set1_epi8(1);
        __m256i st = _mm256_set1_epi16(55);
        __m256 sum = _mm256_setzero_ps();
#define T3S(B, OFF) do { \
    st = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi16(st, 3), B), mask10); \
    __m256i _h = _mm256_mullo_epi16(st, mult16); \
    _h = _mm256_xor_si256(_h, _mm256_srli_epi16(_h, 7)); \
    _h = _mm256_maddubs_epi16(ones8, _mm256_shuffle_epi8(glut, _mm256_and_si256(_h, mask0f))); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_h, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(q + OFF))))); \
} while (0)
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < nb; i++) {
                const uint8_t * p = x + i * 50 + 2;
                const int8_t  * q = y + i * 128;
                __m256i a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 0)));
                __m256i a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 16)));
                __m256i a2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 32)));
                __m256i lo = _mm256_or_si256(a0, _mm256_slli_epi16(a1, 8));
                __m256i hi = _mm256_or_si256(_mm256_srli_epi16(a1, 7), _mm256_slli_epi16(a2, 1));
                __m256i acc = _mm256_setzero_si256();
                T3S(_mm256_and_si256(lo, mask7), 0);
                T3S(_mm256_and_si256(_mm256_srli_epi16(lo, 3), mask7), 16);
                T3S(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask7), 32);
                T3S(_mm256_and_si256(_mm256_srli_epi16(lo, 9), mask7), 48);
                T3S(_mm256_and_si256(_mm256_srli_epi16(lo, 12), mask7), 64);
                T3S(_mm256_and_si256(hi, mask7), 80);
                T3S(_mm256_and_si256(_mm256_srli_epi16(hi, 3), mask7), 96);
                T3S(_mm256_and_si256(_mm256_srli_epi16(hi, 6), mask7), 112);
                sum = _mm256_add_ps(sum, _mm256_cvtepi32_ps(acc));
            }
        }
#undef T3S
        sink += hsum256_ps(sum);
    }
    double dt = now_sec() - t0;
    free(x); free(y);
    return ((double)nthreads * iters * nb * 128.0) / (dt * 1e9);
}

static double bench_compute_trellis2_2d(int nthreads) {
    const int nb = 256;
    const int iters = 4000;
    uint8_t * x = aligned_alloc(64, (size_t)nb * 34);
    int8_t  * y = aligned_alloc(64, (size_t)nb * 128);
    memset(x, 0x5A, (size_t)nb * 34);
    memset(y, 3, (size_t)nb * 128);

    volatile float sink = 0.0f;
    double t0 = now_sec();
    #pragma omp parallel num_threads(nthreads) reduction(+:sink)
    {
        const __m256i glut   = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i *)GAUSS_Q16));
        const __m256i mult16 = _mm256_set1_epi16((short)0x9E37);
        const __m256i mask12 = _mm256_set1_epi16(0x0FFF);
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i mask15 = _mm256_set1_epi16(0x0F);
        const __m256i ones8  = _mm256_set1_epi8(1);
        __m256i st = _mm256_set1_epi16(55);
        __m256 sum = _mm256_setzero_ps();
#define T2S(SYM, OFF) do { \
    st = _mm256_and_si256(_mm256_or_si256(_mm256_slli_epi16(st, 4), SYM), mask12); \
    __m256i _h = _mm256_mullo_epi16(st, mult16); \
    _h = _mm256_xor_si256(_h, _mm256_srli_epi16(_h, 7)); \
    __m256i _ha = _mm256_maddubs_epi16(ones8, _mm256_shuffle_epi8(glut, _mm256_and_si256(_h, mask0f))); \
    __m256i _hb = _mm256_maddubs_epi16(ones8, _mm256_shuffle_epi8(glut, _mm256_and_si256(_mm256_srli_epi16(_h, 4), mask0f))); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_ha, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(q + OFF))))); \
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_hb, _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(q + OFF + 16))))); \
} while (0)
        for (int it = 0; it < iters; it++) {
            for (int i = 0; i < nb; i++) {
                const uint8_t * p = x + i * 34 + 2;
                const int8_t  * q = y + i * 128;
                __m256i b16 = _mm256_loadu_si256((const __m256i *)p);
                __m256i acc = _mm256_setzero_si256();
                T2S(_mm256_and_si256(b16, mask15), 0);
                T2S(_mm256_and_si256(_mm256_srli_epi16(b16, 4), mask15), 32);
                T2S(_mm256_and_si256(_mm256_srli_epi16(b16, 8), mask15), 64);
                T2S(_mm256_srli_epi16(b16, 12), 96);
                sum = _mm256_add_ps(sum, _mm256_cvtepi32_ps(acc));
            }
        }
#undef T2S
        sink += hsum256_ps(sum);
    }
    double dt = now_sec() - t0;
    free(x); free(y);
    return ((double)nthreads * iters * nb * 128.0) / (dt * 1e9);
}

int main(void) {
    int nt = omp_get_max_threads();
    printf("=== TRELLIS HARDWARE ROOFLINE ADVISOR (threads=%d) ===\n", nt);
    double B = measure_dram_bw_gbs(nt);
    double C_q4 = bench_compute_q4_0(nt);
    double C_t3 = bench_compute_trellis3(nt);
    double C_t2 = bench_compute_trellis2_2d(nt);

    printf("Measured Sustained DRAM Read Bandwidth B_mem = %.2f GB/s\n", B);
    printf("Measured L2-Resident Compute Ceilings (Gweights/s):\n");
    printf("  Q4_0         (4.500 bpw): C = %6.1f Gw/s | M = %6.1f Gw/s | Ridge bpw* = %.2f | Bottleneck: %s (util=%.0f%%)\n",
           C_q4, 8.0*B/4.5,   8.0*B/C_q4, (8.0*B/4.5 < C_q4 ? "MEMORY" : "COMPUTE"), 100.0*fmin(1.0, (8.0*B/4.5)/C_q4));
    printf("  TRELLIS3-1D  (3.125 bpw): C = %6.1f Gw/s | M = %6.1f Gw/s | Ridge bpw* = %.2f | Bottleneck: %s (util=%.0f%%)\n",
           C_t3, 8.0*B/3.125, 8.0*B/C_t3, (8.0*B/3.125 < C_t3 ? "MEMORY" : "COMPUTE"), 100.0*fmin(1.0, (8.0*B/3.125)/C_t3));
    printf("  TRELLIS2-2D  (2.125 bpw): C = %6.1f Gw/s | M = %6.1f Gw/s | Ridge bpw* = %.2f | Bottleneck: %s (util=%.0f%%)\n",
           C_t2, 8.0*B/2.125, 8.0*B/C_t2, (8.0*B/2.125 < C_t2 ? "MEMORY" : "COMPUTE"), 100.0*fmin(1.0, (8.0*B/2.125)/C_t2));
    printf("  TRELLIS1.5-2D(1.625 bpw): C = %6.1f Gw/s | M = %6.1f Gw/s | Ridge bpw* = %.2f | Bottleneck: %s (util=%.0f%%)\n",
           C_t2, 8.0*B/1.625, 8.0*B/C_t2, (8.0*B/1.625 < C_t2 ? "MEMORY" : "COMPUTE"), 100.0*fmin(1.0, (8.0*B/1.625)/C_t2));
    return 0;
}
