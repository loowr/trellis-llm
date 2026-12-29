#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
set -euo pipefail

# Compile and run all 7 Trellis C unit tests against a built llama-trellis checkout.
# Usage: ./tests/run_tests.sh /path/to/llama-trellis

LLAMA_DIR="${1:-../llama-trellis}"
BUILD_DIR="${LLAMA_DIR}/build"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ ! -d "${BUILD_DIR}/bin" ]]; then
  echo "Error: expected built libraries under ${BUILD_DIR}/bin" >&2
  exit 1
fi

TESTS=(test_t3_v3 test_t3_moe test_t2 test_t35 test_t35_moe test_avx512_gemv test_t256)

for t in "${TESTS[@]}"; do
  echo "=== Building & running ${t} ==="
  gcc -O3 -march=native \
    -I "${LLAMA_DIR}/ggml/include" \
    -I "${LLAMA_DIR}/ggml/src" \
    -I "${LLAMA_DIR}/ggml/src/ggml-cpu" \
    -I "${LLAMA_DIR}/ggml/src/ggml-cpu/arch/x86" \
    "${SCRIPT_DIR}/${t}.c" \
    -L "${BUILD_DIR}/bin" -lggml -lggml-cpu -lggml-base -lm \
    -Wl,-rpath,"${BUILD_DIR}/bin" \
    -o "${TMP_DIR}/${t}"
  "${TMP_DIR}/${t}"
done

echo "ALL ${#TESTS[@]} TRELLIS UNIT TESTS PASSED!"
