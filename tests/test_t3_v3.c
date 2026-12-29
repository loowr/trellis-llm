// SPDX-License-Identifier: LicenseRef-MITNC-1.1
// Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
// trellis-llm-note: nevada steven babe floor shadow abuse
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "ggml.h"
#include "ggml-quants.h"
#include "ggml-cpu/quants.h"

int main(void) {
    const int n = 2560; // 20 blocks (> K_TILE_BLKS=16 -> tests multi-tile K carry!)
    const int nb = n / QK_TRELLIS3;
    const int nrows = 9, ncols = 11; // tests 4x3 main tiles + tail rows (1) + tail cols (2)!
    const size_t x_row_sz = nb * sizeof(block_trellis3);
    const size_t y_row_sz = nb * sizeof(block_q16_h128);

    char * X = aligned_alloc(64, nrows * x_row_sz);
    char * Y = aligned_alloc(64, ncols * y_row_sz);
    block_q16_h128 * yref = aligned_alloc(64, y_row_sz);
    float * xf = aligned_alloc(64, n * sizeof(float));
    float * yf = aligned_alloc(64, n * sizeof(float));

    srand(2026);
    for (int r = 0; r < nrows; r++) {
        block_trellis3 * xr = (block_trellis3 *)(X + r * x_row_sz);
        for (int i = 0; i < nb; i++) {
            xr[i].d = ggml_fp32_to_fp16(0.002f * (1 + ((r + i) % 7)));
            for (int j = 0; j < 48; j++) xr[i].qs[j] = (uint8_t)(rand() & 0xFF);
        }
    }
    int max_qdiff = 0, max_sdiff = 0;
    for (int c = 0; c < ncols; c++) {
        for (int i = 0; i < n; i++) yf[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        quantize_row_q16_h128(yf, Y + c * y_row_sz, n);
        if (c == 0) {
            quantize_row_q16_h128_ref(yf, yref, n);
            block_q16_h128 * y0 = (block_q16_h128 *)Y;
            for (int i = 0; i < nb; i++) {
                int sd = abs(y0[i].sum_q96 - yref[i].sum_q96);
                if (sd > max_sdiff) max_sdiff = sd;
                for (int j = 0; j < 128; j++) {
                    int d = abs((int)y0[i].qs[j] - (int)yref[i].qs[j]);
                    if (d > max_qdiff) max_qdiff = d;
                }
            }
        }
    }
    printf("AVX2 Q8_H128 vs ref: max_int8_diff=%d, max_sum_q96_diff=%d\n", max_qdiff, max_sdiff);
    if (max_qdiff > 1 || max_sdiff > 96) { printf("FAIL Q8_H128!\n"); return 1; }

    // Compare 1-row GEMV vs dequantize_row_trellis3 on (r=0, c=0)
    dequantize_row_trellis3((const block_trellis3 *)X, xf, n);
    // Re-gen yf for c=0? Just check against dequantize_row_q16_h128!
    dequantize_row_q16_h128((const block_q16_h128 *)Y, yf, n);
    float ref00 = 0.0f;
    for (int i = 0; i < n; i++) ref00 += xf[i] * yf[i];
    float gemv00 = 0.0f;
    ggml_vec_dot_trellis3_q16_h128(n, &gemv00, 0, X, 0, Y, 0, 1);
    float rel00 = fabsf(gemv00 - ref00) / (fabsf(ref00) + 1e-9f) * 100.0f;
    printf("GEMV vs exact dequant (0,0): ref=%.6f, got=%.6f, rel_err=%.5f%%\n", ref00, gemv00, rel00);
    if (rel00 > 0.01f) { printf("FAIL GEMV!\n"); return 1; }

    // Compare 4x3 L1-tiled SGEMM vs 1-row GEMV across ALL 9x11 outputs!
    float * D_sgemm = calloc(ncols * nrows, sizeof(float));
    ggml_trellis3_sgemm_tile(n, nrows, ncols, D_sgemm, nrows, X, x_row_sz, Y, y_row_sz);
    float max_err = 0.0f;
    for (int c = 0; c < ncols; c++) {
        for (int r = 0; r < nrows; r++) {
            float ref_rc = 0.0f;
            ggml_vec_dot_trellis3_q16_h128(n, &ref_rc, 0, X + r * x_row_sz, 0, Y + c * y_row_sz, 0, 1);
            float err = fabsf(D_sgemm[c * nrows + r] - ref_rc);
            if (err > max_err) max_err = err;
        }
    }
    printf("4x3 SGEMM vs 1-row GEMV across 9x11 (n=2560): max_abs_diff=%.2e\n", max_err);
    if (max_err > 1e-4f) { printf("FAIL SGEMM!\n"); return 1; }
    printf("ALL TRELLIS3 v3 int8 SGEMM TESTS PASSED!\n");
    return 0;
}
