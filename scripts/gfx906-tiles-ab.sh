#!/usr/bin/env bash
# A/B the gfx906 64-row tiled weights (mmvq-*-tiles.cu) on MI50 cards: correctness of the tile
# kernels against the CPU with test-backend-ops, then llama-bench with the tiles on and off.
#
# "off" is the same build with GGML_CUDA_{Q4,Q8,KQUANT,IQ}_TILES=0: the weights then load as before
# the port (Q8_0 and the dense K-quants back into the q8_repack buffer type).
#
#   scripts/gfx906-tiles-ab.sh                                    # GPU 0, correctness only
#   DEVICES="0 1" MODEL=/models/qwen-q4_1.gguf scripts/gfx906-tiles-ab.sh
#
# Env:
#   BUILD_DIR   build of this checkout with tests (default build); built for test-backend-ops and
#               llama-bench unless SKIP_BUILD=1
#   BACKEND     test-backend-ops backend (default ROCm0; HIP_VISIBLE_DEVICES picks the card)
#   DEVICES     HIP device indices, one run each (default 0)
#   MODEL       GGUF for llama-bench; without it llama-bench is skipped. Several: MODEL="a.gguf b.gguf"
#   PROMPTS     llama-bench -p values (default 16,64,512: mat-vec, mid GEMM, big GEMM)
#   GEN         llama-bench -n (default 128)
#   REPS        llama-bench repetitions (default 3)
#   BENCH_ARGS  more llama-bench flags (default "-ngl 999 -fa 1")
#   SKIP_TEST=1 / SKIP_BENCH=1 skip a stage
#   OUT         results directory (default tiles-ab-<date>)
set -uo pipefail

cd "$(dirname "$0")/.."
BUILD_DIR=${BUILD_DIR:-build}
DEVICES=${DEVICES:-0}
MODEL=${MODEL:-}
PROMPTS=${PROMPTS:-16,64,512}
GEN=${GEN:-128}
REPS=${REPS:-3}
BENCH_ARGS=${BENCH_ARGS:--ngl 999 -fa 1}
BACKEND=${BACKEND:-ROCm0}
OUT=${OUT:-tiles-ab-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
SUMMARY="$OUT/summary.md"

TILES_OFF="GGML_CUDA_Q4_TILES=0 GGML_CUDA_Q8_TILES=0 GGML_CUDA_KQUANT_TILES=0 GGML_CUDA_IQ_TILES=0"
# mode 2 also tiles the test tensors (any non-compute buffer, not only *.weight)
# Q8_0 tiles are off by default (slower at pp512 than q8_repack); the on run opts in
TILES_ON="GGML_CUDA_Q4_TILES=1 GGML_CUDA_Q8_TILES=1 GGML_CUDA_KQUANT_TILES=1 GGML_CUDA_IQ_TILES=1"
TILES_TEST="GGML_CUDA_Q4_TILES=2 GGML_CUDA_Q8_TILES=2 GGML_CUDA_KQUANT_TILES=2 GGML_CUDA_IQ_TILES=2"

if [[ ${SKIP_BUILD:-0} != 1 ]]; then
    cmake --build "$BUILD_DIR" --config Release -j"$(nproc)" --target test-backend-ops llama-bench || exit 1
fi
BIN="$BUILD_DIR/bin"

{
    echo "# gfx906 tiles A/B $(date -Iseconds)"
    echo
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null)"
    echo
} > "$SUMMARY"

for dev in $DEVICES; do
    export HIP_VISIBLE_DEVICES=$dev
    name=$(rocm-smi -d "$dev" --showproductname 2>/dev/null | grep -m1 'Card SKU\|Card series' | sed 's/.*: //')
    echo "## device $dev ${name}" >> "$SUMMARY"
    echo >> "$SUMMARY"

    if [[ ${SKIP_TEST:-0} != 1 ]]; then
        for op in MUL_MAT GET_ROWS; do
            log="$OUT/test-$dev-$op.log"
            env $TILES_TEST "$BIN/test-backend-ops" test -b "$BACKEND" -o "$op" > "$log" 2>&1
            rc=$?
            sed -i 's/\x1b\[[0-9;]*m//g' "$log"
            pass=$(grep -c ': OK$' "$log")
            fail=$(grep -c ': FAIL$' "$log")
            echo "- test-backend-ops $op with tiles: exit $rc, $pass OK, $fail FAIL ($(basename "$log"))" >> "$SUMMARY"
        done
        echo >> "$SUMMARY"
    fi

    if [[ ${SKIP_BENCH:-0} != 1 && -n $MODEL ]]; then
        for m in $MODEL; do
            for cfg in off on; do
                log="$OUT/bench-$dev-$(basename "$m" .gguf)-$cfg.md"
                if [[ $cfg == off ]]; then
                    env $TILES_OFF "$BIN/llama-bench" -m "$m" -p "$PROMPTS" -n "$GEN" -r "$REPS" $BENCH_ARGS -o md > "$log" 2>"$log.err"
                else
                    env $TILES_ON "$BIN/llama-bench" -m "$m" -p "$PROMPTS" -n "$GEN" -r "$REPS" $BENCH_ARGS -o md > "$log" 2>"$log.err"
                fi
                {
                    echo "### $(basename "$m"), tiles $cfg"
                    echo
                    cat "$log"
                    echo
                } >> "$SUMMARY"
            done
        done
    fi
done

echo "results: $SUMMARY"
