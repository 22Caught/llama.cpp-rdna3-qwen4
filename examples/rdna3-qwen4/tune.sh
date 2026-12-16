#!/usr/bin/env bash
# Find the context size from which sparse attention reads Qwen4 prompts faster than the dense RDNA3 kernel on your card, with a Q8 cache.
# Takes a few minutes; stop any running model first.   examples/rdna3-qwen4/tune.sh [build folder, default build-qwen4]
set -uo pipefail
bin="${1:-build-qwen4}/bin/test-backend-ops"
[[ -x "$bin" ]] || { echo "not found: $bin (build the test-backend-ops target first)" >&2; exit 2; }
measure() { # prints "context microseconds" per line
    GGML_FA_RDNA3_SPARSE=$1 "$bin" perf -o FLASH_ATTN_EXT -p 'nr23=\[8,1\],kv=[0-9]+,nb=1024,.*type_K=q8_0,type_V=q8_0,.*n_kv_max=2051' 2>&1 |
        sed 's/\x1b\[[0-9;]*m//g' | sed -nE 's/.*kv=([0-9]+),nb=1024,.*[^0-9.]([0-9.]+) us\/run.*/\1 \2/p'
}
echo "measuring the dense kernel ..."  >&2; dense=$(measure 0)
echo "measuring the sparse kernel ..." >&2; sparse=$(measure 1)
[[ -n "$dense" && -n "$sparse" ]] || { echo "no measurements: is the GPU visible to this build?" >&2; exit 1; }
join <(sort -k1,1 <<< "$dense") <(sort -k1,1 <<< "$sparse") | sort -n | awk '
    BEGIN { printf "%10s %14s %14s\n", "context", "dense (us)", "sparse (us)" }
    { printf "%10d %14.0f %14.0f  %s\n", $1, $2, $3, $3 < $2 ? "sparse wins" : "dense wins"; n++; if ($3 < $2) { if (!from) { from = $1; idx = n } } else from = 0 }
    END {
        print ""
        if (!from)         print "Dense won at the largest size. Start the server with:  export GGML_FA_RDNA3_SPARSE=0"
        else if (idx == 1) print "Sparse wins everywhere it applies: the default is right, nothing to set."
        else               printf "Start the server with:  export GGML_FA_RDNA3_SPARSE=%d\n", from
    }'
