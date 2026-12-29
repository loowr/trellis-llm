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
    const int n = 2048, nb = n / 128, nrows = 13;
    float * yf = aligned_alloc(64, n * sizeof(float));
    char * Y = aligned_alloc(64, nb * sizeof(block_q16_h128));
    srand(512);
    for (int i = 0; i < n; i++) yf[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    quantize_row_q16_h128(yf, Y, n);

    // Test TRELLIS35 4-row AVX-512 GEMV
    const size_t x35_sz = nb * sizeof(block_trellis35);
    char * X35 = aligned_alloc(64, nrows * x35_sz);
    float out35[13] = {0};
    for (int r = 0; r < nrows; r++) {
        block_trellis35 * xr = (block_trellis35 *)(X35 + r * x35_sz);
        for (int i = 0; i < nb; i++) {
            xr[i].d = ggml_fp32_to_fp16(0.002f * (1 + ((r + i) % 5)));
            for (int j = 0; j < 56; j++) xr[i].qs[j] = (uint8_t)(rand() & 0xFF);
        }
    }
    ggml_trellis35_gemv_tile(n, nrows, out35, X35, x35_sz, Y);
    float max_e35 = 0.0f;
    for (int r = 0; r < nrows; r++) {
        float ref = 0.0f;
        ggml_vec_dot_trellis35_q16_h128(n, &ref, 0, X35 + r * x35_sz, 0, Y, 0, 1);
        float e = fabsf(out35[r] - ref);
        if (e > max_e35) max_e35 = e;
    }

    // Test TRELLIS2 4-row AVX-512 GEMV
    const size_t x2_sz = nb * sizeof(block_trellis2);
    char * X2 = aligned_alloc(64, nrows * x2_sz);
    float out2[13] = {0};
    for (int r = 0; r < nrows; r++) {
        block_trellis2 * xr = (block_trellis2 *)(X2 + r * x2_sz);
        for (int i = 0; i < nb; i++) {
            xr[i].d = ggml_fp32_to_fp16(0.002f * (1 + ((r + i) % 5)));
            for (int j = 0; j < 32; j++) xr[i].qs[j] = (uint8_t)(rand() & 0xFF);
        }
    }
    ggml_trellis2_gemv_tile(n, nrows, out2, X2, x2_sz, Y);
    float max_e2 = 0.0f;
    for (int r = 0; r < nrows; r++) {
        float ref = 0.0f;
        ggml_vec_dot_trellis2_q16_h128(n, &ref, 0, X2 + r * x2_sz, 0, Y, 0, 1);
        float e = fabsf(out2[r] - ref);
        if (e > max_e2) max_e2 = e;
    }

    printf("AVX-512 4-row GEMV vs AVX2 1-row (13 rows, K=2048): T35 max_diff=%.2e, T2 max_diff=%.2e\n", max_e35, max_e2);
    return (max_e35 < 1e-5f && max_e2 < 1e-5f) ? 0 : 1;
}
