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
    const int n = 2048, nb = n / QK_TRELLIS35, nrows = 13, ncols = 7;
    const size_t x_row_sz = nb * sizeof(block_trellis35);
    const size_t y_row_sz = nb * sizeof(block_q16_h128);
    char * X = aligned_alloc(64, nrows * x_row_sz);
    char * Y = aligned_alloc(64, ncols * y_row_sz);
    float * yf = aligned_alloc(64, n * sizeof(float));
    const char * s1p[7];
    float * dp[7];
    float * out = calloc(ncols * nrows, sizeof(float));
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
        // Scattered order!
        int sc = (c * 3) % ncols;
        s1p[c] = Y + sc * y_row_sz;
        dp[c]  = out + c * nrows;
    }
    ggml_trellis35_sgemm_tile_ptrs(n, nrows, ncols, dp, X, x_row_sz, s1p);
    float max_err = 0.0f;
    for (int c = 0; c < ncols; c++) {
        for (int r = 0; r < nrows; r++) {
            float ref = 0.0f;
            ggml_vec_dot_trellis35_q16_h128(n, &ref, 0, X + r * x_row_sz, 0, s1p[c], 0, 1);
            float e = fabsf(dp[c][r] - ref);
            if (e > max_err) max_err = e;
        }
    }
    printf("TRELLIS35 MoE scattered 4x3 SGEMM vs 1-row GEMV (13x7, K=2048): max_abs_diff=%.2e\n", max_err);
    return (max_err < 1e-5f) ? 0 : 1;
}
