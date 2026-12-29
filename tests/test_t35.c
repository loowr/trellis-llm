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
    const int n = 2560, nb = n / QK_TRELLIS35, nrows = 9, ncols = 11;
    const size_t x_row_sz = nb * sizeof(block_trellis35);
    const size_t y_row_sz = nb * sizeof(block_q16_h128);
    char * X = aligned_alloc(64, nrows * x_row_sz);
    char * Y = aligned_alloc(64, ncols * y_row_sz);
    float * xf = aligned_alloc(64, n * sizeof(float));
    float * yf = aligned_alloc(64, n * sizeof(float));
    srand(3535);
    for (int r = 0; r < nrows; r++) {
        block_trellis35 * xr = (block_trellis35 *)(X + r * x_row_sz);
        for (int i = 0; i < nb; i++) {
            xr[i].d = ggml_fp32_to_fp16(0.002f * (1 + ((r + i) % 5)));
            for (int j = 0; j < 56; j++) xr[i].qs[j] = (uint8_t)(rand() & 0xFF);
        }
    }
    for (int c = 0; c < ncols; c++) {
        for (int i = 0; i < n; i++) yf[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
        quantize_row_q16_h128(yf, Y + c * y_row_sz, n);
    }
    dequantize_row_trellis35((const block_trellis35 *)X, xf, n);
    dequantize_row_q16_h128((const block_q16_h128 *)Y, yf, n);
    float ref00 = 0.0f, got00 = 0.0f;
    for (int i = 0; i < n; i++) ref00 += xf[i] * yf[i];
    ggml_vec_dot_trellis35_q16_h128(n, &got00, 0, X, 0, Y, 0, 1);
    float rel00 = fabsf(got00 - ref00) / (fabsf(ref00) + 1e-9f) * 100.0f;
    printf("TRELLIS35 GEMV vs dequant: ref=%.6f, got=%.6f, rel_err=%.5f%%\n", ref00, got00, rel00);
    if (rel00 > 0.01f) { printf("FAIL GEMV!\n"); return 1; }

    float * D = calloc(ncols * nrows, sizeof(float));
    ggml_trellis35_sgemm_tile(n, nrows, ncols, D, nrows, X, x_row_sz, Y, y_row_sz);
    float maxe = 0.0f;
    for (int c = 0; c < ncols; c++) {
        for (int r = 0; r < nrows; r++) {
            float rf = 0.0f;
            ggml_vec_dot_trellis35_q16_h128(n, &rf, 0, X + r * x_row_sz, 0, Y + c * y_row_sz, 0, 1);
            float e = fabsf(D[c * nrows + r] - rf);
            if (e > maxe) maxe = e;
        }
    }
    printf("TRELLIS35 4x3 SGEMM vs GEMV (9x11, n=2560): max_abs_diff=%.2e\n", maxe);
    return (maxe < 1e-4f) ? 0 : 1;
}
