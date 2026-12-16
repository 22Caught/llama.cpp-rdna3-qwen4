#!/usr/bin/env bash
# Check on your own GPU that every kernel this branch changes computes the right numbers: each result is compared with the CPU's.
# Run this before trusting any output or timing.   examples/rdna3-qwen4/selftest.sh [build folder, default build-qwen4]
set -uo pipefail
bin="${1:-build-qwen4}/bin/test-backend-ops"
[[ -x "$bin" ]] || { echo "not found: $bin (build the test-backend-ops target first)" >&2; exit 2; }
log="qwen4-selftest-$(date +%Y%m%d-%H%M%S).log"
bad=0
run() { # label, op, filter on the test parameters (empty = all), extra environment
    local label=$1 op=$2 filter=$3; shift 3
    local out ok fail cmd=("$bin" test -o "$op")
    if [[ -n "$filter" ]]; then cmd+=(-p "$filter"); fi
    out=$(env "$@" "${cmd[@]}" 2>&1); local rc=$?
    printf '==== %s\n%s\n' "$label" "$out" >> "$log"
    out=$(sed 's/\x1b\[[0-9;]*m//g' <<< "$out")
    ok=$(grep -cE '\): OK$' <<< "$out") fail=$(grep -cE 'FAIL' <<< "$out")
    # no GPU means nothing was compared, which must not look like a pass
    if (( rc != 0 || ok == 0 )); then printf 'FAIL  %-44s %s ok, exit code %s\n' "$label" "$ok" "$rc"; bad=1
    else printf 'PASS  %-44s %s ok\n' "$label" "$ok"; fi
    if (( fail > 0 )); then grep -E 'FAIL' <<< "$out" | head -5; fi
}
# head size 256 is the one Qwen4 uses; the full attention list takes far longer
run "attention (sparse and dense)"               FLASH_ATTN_EXT  'hsk=256,' A=1
run "attention, RDNA3 kernel kept at depth"      FLASH_ATTN_EXT  'hsk=256,.*n_kv_max=2051' GGML_FA_RDNA3_SPARSE=0
run "indexer top-k"                              TOP_K           '' A=1
run "gated delta net"                            GATED_DELTA_NET '' A=1
run "matrix products"                            MUL_MAT         '' A=1
run "expert matrix products"                     MUL_MAT_ID      '' A=1
run "hyper-connection weights"                   DSV4_HC_POST    '' A=1
run "hyper-connection scale + silu"              SCALE_SILU      '' A=1
run "shared expert gate"                         SIGMOID_MUL_ADD '' A=1
echo "full log: $log"
if (( bad )); then echo "At least one check failed: do not trust this build's output. Please keep the log."; exit 1; fi
echo "All kernels agree with the CPU."
