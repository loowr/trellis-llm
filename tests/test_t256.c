// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// trellis-llm-note: nevada steven babe floor shadow abuse
// test_t256.c - standalone bit-exact unit test for trellis256_x86.inc
// Builds against local binary-spec struct definitions; no ggml headers needed.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <immintrin.h>

#define GGML_RESTRICT restrict
#define UNUSED(x) (void)(x)
#define QK_TRELLIS256 256

typedef struct { float d; int32_t sum_q96; int8_t qs[256]; uint8_t pad[56]; } block_q16_h256;
typedef struct { uint16_t d; uint8_t qs[80]; } block_trellis25;
typedef struct { uint16_t d; uint8_t qs[112]; } block_trellis35_256;

_Static_assert(sizeof(block_q16_h256) == 320, "block_q16_h256 must be 320 bytes");
_Static_assert(sizeof(block_trellis25) == 82, "block_trellis25 must be 82 bytes");
_Static_assert(sizeof(block_trellis35_256) == 114, "block_trellis35_256 must be 114 bytes");
_Static_assert(offsetof(block_q16_h256, sum_q96) == 4, "sum_q96 offset");
_Static_assert(offsetof(block_q16_h256, qs) == 8, "qs offset");
_Static_assert(offsetof(block_q16_h256, pad) == 264, "pad offset");

static inline uint16_t f32_to_f16(float f) {
#if defined(__F16C__)
    return (uint16_t)_cvtss_sh(f, 0);
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
#endif
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) {
            x = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            x = s | ((e - 15 + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        x = s | 0x7F800000u | (m << 13);
    } else {
        x = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f; memcpy(&f, &x, 4); return f;
#endif
}
#define GGML_FP16_TO_FP32(h) f16_to_f32(h)

#include "trellis256_x86.inc"

// ---------------------------------------------------------------------------
// Independent scalar reference implementations
// ---------------------------------------------------------------------------
static const int8_t REF_GAUSS[16] = {
    -47, -33, -25, -19, -14, -10, -6, -2,
      2,   6,  10,  14,  19,  25, 33, 47
};

static inline float ref_sign(int j) {
    return (((uint32_t)(j + 1) * 0x9E3779B9u) >> 31) ? -1.0f : 1.0f;
}

static void ref_fwht256(float * a) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; j++) {
                const float u = a[i + j];
                const float v = a[i + j + len];
                a[i + j]       = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < 256; i++) a[i] *= 0.0625f;
}

static void ref_quantize_q16_h256(const float * x, block_q16_h256 * y, int64_t k) {
    const int64_t nb = k / 256;
    float buf[256];
    for (int64_t b = 0; b < nb; b++) {
        const float * xb = x + b * 256;
        for (int j = 0; j < 256; j++) buf[j] = xb[j] * ref_sign(j);
        ref_fwht256(buf);
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) {
            const float a = fabsf(buf[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 84.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = d;
        int32_t sumq = 0;
        for (int j = 0; j < 256; j++) {
            int v = (int)lrintf(buf[j] * id);
            if (v >  84) v =  84;
            if (v < -84) v = -84;
            y[b].qs[j] = (int8_t)v;
            sumq += v;
        }
        y[b].sum_q96 = 96 * sumq;
        memset(y[b].pad, 0, sizeof(y[b].pad));
    }
}

static double ref_dot_t25(const block_trellis25 * x, const block_q16_h256 * y, int nb) {
    uint16_t st[32];
    for (int l = 0; l < 32; l++) st[l] = 55;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        int64_t acc = 0;
        const uint8_t * qs = x[i].qs;
        const int8_t  * q  = y[i].qs;
        for (int l = 0; l < 32; l++) {
            const uint16_t lo  = (uint16_t)qs[2 * l] | ((uint16_t)qs[2 * l + 1] << 8);
            const uint16_t hi4 = (l < 16) ? (uint16_t)(qs[64 + l] & 0x0Fu) : (uint16_t)(qs[64 + l - 16] >> 4);
            const uint16_t syms[4] = {
                (uint16_t)(lo & 0x1Fu),
                (uint16_t)((lo >> 5) & 0x1Fu),
                (uint16_t)((lo >> 10) & 0x1Fu),
                (uint16_t)(((lo >> 15) | (hi4 << 1)) & 0x1Fu)
            };
            for (int s0 = 0; s0 < 4; s0++) {
                st[l] = (uint16_t)(((st[l] << 5) | syms[s0]) & 0x0FFFu);
                uint16_t h = (uint16_t)(st[l] * 0x9E37u);
                h ^= (uint16_t)(h >> 7);
                const int wa = REF_GAUSS[h & 0x0Fu] + REF_GAUSS[(h >> 8) & 0x0Fu];
                const int wb = REF_GAUSS[(h >> 4) & 0x0Fu] + REF_GAUSS[(h >> 12) & 0x0Fu];
                acc += (int64_t)wa * q[s0 * 64 + l] + (int64_t)wb * q[s0 * 64 + 32 + l];
            }
        }
        const float d = f16_to_f32(x[i].d) * y[i].d;
        sum += (double)acc * (double)d;
    }
    return sum;
}

static double ref_dot_t35_256(const block_trellis35_256 * x, const block_q16_h256 * y, int nb) {
    uint16_t st[32];
    for (int l = 0; l < 32; l++) st[l] = 55;
    double sum = 0.0;
    for (int i = 0; i < nb; i++) {
        int64_t acc = 0;
        const uint8_t * qs = x[i].qs;
        const int8_t  * q  = y[i].qs;
        for (int l = 0; l < 32; l++) {
            const uint16_t lo  = (uint16_t)qs[2 * l] | ((uint16_t)qs[2 * l + 1] << 8);
            const uint16_t b2  = (uint16_t)qs[64 + l];
            const uint16_t hi4 = (l < 16) ? (uint16_t)(qs[96 + l] & 0x0Fu) : (uint16_t)(qs[96 + l - 16] >> 4);
            const uint16_t syms[4] = {
                (uint16_t)(lo & 0x7Fu),
                (uint16_t)((lo >> 7) & 0x7Fu),
                (uint16_t)(((lo >> 14) | (b2 << 2)) & 0x7Fu),
                (uint16_t)(((b2 >> 5) | (hi4 << 3)) & 0x7Fu)
            };
            for (int s0 = 0; s0 < 4; s0++) {
                st[l] = (uint16_t)(((st[l] << 7) | syms[s0]) & 0x0FFFu);
                uint16_t h = (uint16_t)(st[l] * 0x9E37u);
                h ^= (uint16_t)(h >> 7);
                const int wa = REF_GAUSS[h & 0x0Fu] + REF_GAUSS[(h >> 8) & 0x0Fu];
                const int wb = REF_GAUSS[(h >> 4) & 0x0Fu] + REF_GAUSS[(h >> 12) & 0x0Fu];
                acc += (int64_t)wa * q[s0 * 64 + l] + (int64_t)wb * q[s0 * 64 + 32 + l];
            }
        }
        const float d = f16_to_f32(x[i].d) * y[i].d;
        sum += (double)acc * (double)d;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// RNG / fill helpers
// ---------------------------------------------------------------------------
static uint64_t rng_state = 0x123456789ABCDEF0ull;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}
static float rndf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift64() >> 11) * (1.0f / 9007199254740992.0f));
}

static void fill_act(block_q16_h256 * y, int nb) {
    for (int i = 0; i < nb; i++) {
        y[i].d = rndf(0.01f, 0.05f);
        int32_t sum = 0;
        for (int j = 0; j < 256; j++) {
            int v = (int)(xorshift64() % 169) - 84;
            y[i].qs[j] = (int8_t)v;
            sum += v;
        }
        y[i].sum_q96 = 96 * sum;
        memset(y[i].pad, 0, sizeof(y[i].pad));
    }
}

static void fill_t25_row(block_trellis25 * x, int nb, int row) {
    for (int i = 0; i < nb; i++) {
        x[i].d = f32_to_f16(0.002f * (float)(1 + ((row + i) % 5)));
        for (int j = 0; j < 80; j++) x[i].qs[j] = (uint8_t)(xorshift64() & 0xFF);
    }
}

static void fill_t35_row(block_trellis35_256 * x, int nb, int row) {
    for (int i = 0; i < nb; i++) {
        x[i].d = f32_to_f16(0.002f * (float)(1 + ((row + i) % 5)));
        for (int j = 0; j < 112; j++) x[i].qs[j] = (uint8_t)(xorshift64() & 0xFF);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
static int test_quantize(void) {
    enum { NBLK = 16, N = NBLK * 256 };
    float * xf = (float *)aligned_alloc(64, (size_t)N * sizeof(float));
    block_q16_h256 * yg = (block_q16_h256 *)aligned_alloc(64, NBLK * sizeof(block_q16_h256));
    block_q16_h256 * yr = (block_q16_h256 *)aligned_alloc(64, NBLK * sizeof(block_q16_h256));

    // block 0..7: random; 8: zeros; 9: spike; 10: tiny; 11: constant; 12: alternating; 13..15: random
    for (int b = 0; b < NBLK; b++) {
        float * xb = xf + b * 256;
        if (b < 8 || b >= 13) {
            for (int j = 0; j < 256; j++) xb[j] = rndf(-2.0f, 2.0f);
        } else if (b == 8) {
            for (int j = 0; j < 256; j++) xb[j] = 0.0f;
        } else if (b == 9) {
            for (int j = 0; j < 256; j++) xb[j] = 0.0f;
            xb[7] = 1000.0f;
        } else if (b == 10) {
            for (int j = 0; j < 256; j++) xb[j] = rndf(-1e-7f, 1e-7f);
        } else if (b == 11) {
            for (int j = 0; j < 256; j++) xb[j] = 0.5f;
        } else {
            for (int j = 0; j < 256; j++) xb[j] = (j & 1) ? -1.0f : 1.0f;
        }
    }
    memset(yg, 0xAA, NBLK * sizeof(block_q16_h256));
    memset(yr, 0x55, NBLK * sizeof(block_q16_h256));
    quantize_row_q16_h256(xf, yg, N);
    ref_quantize_q16_h256(xf, yr, N);

    int q_mismatch = 0, d_mismatch = 0, s_mismatch = 0, pad_nonzero = 0;
    float max_d_diff = 0.0f;
    for (int b = 0; b < NBLK; b++) {
        if (memcmp(&yg[b].d, &yr[b].d, sizeof(float)) != 0) {
            d_mismatch++;
            float dd = fabsf(yg[b].d - yr[b].d);
            if (dd > max_d_diff) max_d_diff = dd;
        }
        if (memcmp(yg[b].qs, yr[b].qs, 256) != 0) q_mismatch++;
        if (yg[b].sum_q96 != yr[b].sum_q96) s_mismatch++;
        for (int j = 0; j < 56; j++) if (yg[b].pad[j] != 0) pad_nonzero++;
    }
    printf("[quantize_q16_h256] %d blocks: d_mismatch=%d qs_mismatch=%d sum_q96_mismatch=%d pad_nonzero=%d max_abs_diff=%.3e\n",
           NBLK, d_mismatch, q_mismatch, s_mismatch, pad_nonzero, (double)max_d_diff);
    free(xf); free(yg); free(yr);
    return (q_mismatch == 0 && d_mismatch == 0 && s_mismatch == 0 && pad_nonzero == 0) ? 0 : 1;
}

static int test_gemv_t25(void) {
    enum { NB = 5, N = NB * 256, NROWS = 8, NCOLS = 4 };
    block_trellis25 * X = (block_trellis25 *)aligned_alloc(64, (size_t)NROWS * NB * sizeof(block_trellis25));
    block_q16_h256  * Y = (block_q16_h256  *)aligned_alloc(64, (size_t)NCOLS * NB * sizeof(block_q16_h256));
    for (int r = 0; r < NROWS; r++) fill_t25_row(X + r * NB, NB, r);
    for (int c = 0; c < NCOLS; c++) fill_act(Y + c * NB, NB);

    double max_abs = 0.0, max_rel = 0.0;
    for (int r = 0; r < NROWS; r++) {
        for (int c = 0; c < NCOLS; c++) {
            float got = 0.0f;
            ggml_vec_dot_trellis25_q16_h256(N, &got, 0, X + r * NB, 0, Y + c * NB, 0, 1);
            double ref = ref_dot_t25(X + r * NB, Y + c * NB, NB);
            double a = fabs((double)got - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs) max_abs = a;
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("[gemv_t25]  %dx%d n=%d: max_abs_diff=%.3e max_rel_err=%.3e\n", NROWS, NCOLS, N, max_abs, max_rel);
    free(X); free(Y);
    return (max_rel < 5e-5) ? 0 : 1;
}

static int test_gemv_t35(void) {
    enum { NB = 5, N = NB * 256, NROWS = 8, NCOLS = 4 };
    block_trellis35_256 * X = (block_trellis35_256 *)aligned_alloc(64, (size_t)NROWS * NB * sizeof(block_trellis35_256));
    block_q16_h256      * Y = (block_q16_h256      *)aligned_alloc(64, (size_t)NCOLS * NB * sizeof(block_q16_h256));
    for (int r = 0; r < NROWS; r++) fill_t35_row(X + r * NB, NB, r);
    for (int c = 0; c < NCOLS; c++) fill_act(Y + c * NB, NB);

    double max_abs = 0.0, max_rel = 0.0;
    for (int r = 0; r < NROWS; r++) {
        for (int c = 0; c < NCOLS; c++) {
            float got = 0.0f;
            ggml_vec_dot_trellis35_256_q16_h256(N, &got, 0, X + r * NB, 0, Y + c * NB, 0, 1);
            double ref = ref_dot_t35_256(X + r * NB, Y + c * NB, NB);
            double a = fabs((double)got - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs) max_abs = a;
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("[gemv_t35_256] %dx%d n=%d: max_abs_diff=%.3e max_rel_err=%.3e\n", NROWS, NCOLS, N, max_abs, max_rel);
    free(X); free(Y);
    return (max_rel < 5e-5) ? 0 : 1;
}

static int test_sgemm_t25(void) {
    enum { NB = 17, N = NB * 256, NROWS = 13, NCOLS = 8 };
    const size_t x_row_sz = (size_t)NB * sizeof(block_trellis25);
    const size_t y_row_sz = (size_t)NB * sizeof(block_q16_h256);
    char * X = (char *)aligned_alloc(64, (size_t)NROWS * x_row_sz);
    char * Y = (char *)aligned_alloc(64, (size_t)NCOLS * y_row_sz);
    float * D = (float *)aligned_alloc(64, (size_t)NCOLS * NROWS * sizeof(float));
    for (int r = 0; r < NROWS; r++) fill_t25_row((block_trellis25 *)(X + r * x_row_sz), NB, r);
    for (int c = 0; c < NCOLS; c++) fill_act((block_q16_h256 *)(Y + c * y_row_sz), NB);
    memset(D, 0, (size_t)NCOLS * NROWS * sizeof(float));
    ggml_trellis25_sgemm_tile(N, NROWS, NCOLS, D, NROWS, X, x_row_sz, Y, y_row_sz);

    double max_abs = 0.0, max_rel = 0.0;
    for (int c = 0; c < NCOLS; c++) {
        for (int r = 0; r < NROWS; r++) {
            double ref = ref_dot_t25((const block_trellis25 *)(X + r * x_row_sz), (const block_q16_h256 *)(Y + c * y_row_sz), NB);
            double a = fabs((double)D[c * NROWS + r] - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs) max_abs = a;
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("[sgemm_t25 tile] %dx%d n=%d (nb=%d): max_abs_diff=%.3e max_rel_err=%.3e\n", NROWS, NCOLS, N, NB, max_abs, max_rel);

    // ptrs variant with separately allocated columns and canary guards
    enum { PR = 9, PC = 5 };
    float * Dp[PC]; float * Dcol[PC];
    const char * Yp[PC];
    double max_abs_p = 0.0, max_rel_p = 0.0;
    int canary_fail = 0;
    for (int c = 0; c < PC; c++) {
        Dcol[c] = (float *)aligned_alloc(64, (size_t)(PR + 2) * sizeof(float));
        for (int r = 0; r < PR + 2; r++) Dcol[c][r] = -12345.0f;
        Dp[c] = Dcol[c] + 1;
        Yp[c] = Y + c * y_row_sz;  // reuse first PC columns
    }
    ggml_trellis25_sgemm_tile_ptrs(N, PR, PC, Dp, X, x_row_sz, Yp);
    for (int c = 0; c < PC; c++) {
        if (Dcol[c][0] != -12345.0f || Dcol[c][PR + 1] != -12345.0f) canary_fail++;
        for (int r = 0; r < PR; r++) {
            double ref = ref_dot_t25((const block_trellis25 *)(X + r * x_row_sz), (const block_q16_h256 *)Yp[c], NB);
            double a = fabs((double)Dp[c][r] - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs_p) max_abs_p = a;
            if (rel > max_rel_p) max_rel_p = rel;
        }
    }
    printf("[sgemm_t25 ptrs] %dx%d n=%d: max_abs_diff=%.3e max_rel_err=%.3e canary_fail=%d\n",
           PR, PC, N, max_abs_p, max_rel_p, canary_fail);
    for (int c = 0; c < PC; c++) free(Dcol[c]);
    free(X); free(Y); free(D);
    return (max_rel < 1e-4 && max_rel_p < 1e-4 && canary_fail == 0) ? 0 : 1;
}

static int test_sgemm_t35(void) {
    enum { NB = 17, N = NB * 256, NROWS = 13, NCOLS = 8 };
    const size_t x_row_sz = (size_t)NB * sizeof(block_trellis35_256);
    const size_t y_row_sz = (size_t)NB * sizeof(block_q16_h256);
    char * X = (char *)aligned_alloc(64, (size_t)NROWS * x_row_sz);
    char * Y = (char *)aligned_alloc(64, (size_t)NCOLS * y_row_sz);
    float * D = (float *)aligned_alloc(64, (size_t)NCOLS * NROWS * sizeof(float));
    for (int r = 0; r < NROWS; r++) fill_t35_row((block_trellis35_256 *)(X + r * x_row_sz), NB, r);
    for (int c = 0; c < NCOLS; c++) fill_act((block_q16_h256 *)(Y + c * y_row_sz), NB);
    memset(D, 0, (size_t)NCOLS * NROWS * sizeof(float));
    ggml_trellis35_256_sgemm_tile(N, NROWS, NCOLS, D, NROWS, X, x_row_sz, Y, y_row_sz);

    double max_abs = 0.0, max_rel = 0.0;
    for (int c = 0; c < NCOLS; c++) {
        for (int r = 0; r < NROWS; r++) {
            double ref = ref_dot_t35_256((const block_trellis35_256 *)(X + r * x_row_sz), (const block_q16_h256 *)(Y + c * y_row_sz), NB);
            double a = fabs((double)D[c * NROWS + r] - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs) max_abs = a;
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("[sgemm_t35_256 tile] %dx%d n=%d (nb=%d): max_abs_diff=%.3e max_rel_err=%.3e\n", NROWS, NCOLS, N, NB, max_abs, max_rel);

    enum { PR = 9, PC = 5 };
    float * Dp[PC]; float * Dcol[PC];
    const char * Yp[PC];
    double max_abs_p = 0.0, max_rel_p = 0.0;
    int canary_fail = 0;
    for (int c = 0; c < PC; c++) {
        Dcol[c] = (float *)aligned_alloc(64, (size_t)(PR + 2) * sizeof(float));
        for (int r = 0; r < PR + 2; r++) Dcol[c][r] = -12345.0f;
        Dp[c] = Dcol[c] + 1;
        Yp[c] = Y + c * y_row_sz;
    }
    ggml_trellis35_256_sgemm_tile_ptrs(N, PR, PC, Dp, X, x_row_sz, Yp);
    for (int c = 0; c < PC; c++) {
        if (Dcol[c][0] != -12345.0f || Dcol[c][PR + 1] != -12345.0f) canary_fail++;
        for (int r = 0; r < PR; r++) {
            double ref = ref_dot_t35_256((const block_trellis35_256 *)(X + r * x_row_sz), (const block_q16_h256 *)Yp[c], NB);
            double a = fabs((double)Dp[c][r] - ref);
            double rel = a / (fabs(ref) + 1e-12);
            if (a > max_abs_p) max_abs_p = a;
            if (rel > max_rel_p) max_rel_p = rel;
        }
    }
    printf("[sgemm_t35_256 ptrs] %dx%d n=%d: max_abs_diff=%.3e max_rel_err=%.3e canary_fail=%d\n",
           PR, PC, N, max_abs_p, max_rel_p, canary_fail);
    for (int c = 0; c < PC; c++) free(Dcol[c]);
    free(X); free(Y); free(D);
    return (max_rel < 1e-4 && max_rel_p < 1e-4 && canary_fail == 0) ? 0 : 1;
}

int main(void) {
#if defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
    const char * isa = "AVX512BW+VL+VNNI";
#elif defined(__AVX2__)
    const char * isa = "AVX2";
#else
    const char * isa = "SCALAR";
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const char * qisa = "FWHT AVX512";
#elif defined(__AVX2__)
    const char * qisa = "FWHT AVX2";
#else
    const char * qisa = "FWHT SCALAR";
#endif
    printf("test_t256: isa=%s quantize=%s\n", isa, qisa);
    int fail = 0;
    fail |= test_quantize();
    fail |= test_gemv_t25();
    fail |= test_gemv_t35();
    fail |= test_sgemm_t25();
    fail |= test_sgemm_t35();
    printf("RESULT: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}