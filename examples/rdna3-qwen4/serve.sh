#!/usr/bin/env bash
# Start llama-server for Qwen4-35B-A3B on one RX 7900 XT. Works with any llama.cpp build, so the same settings can be
# used to compare this build with others: only QWEN4_BIN changes.
#
#   QWEN4_BIN    folder with llama-server (required)
#   QWEN4_MODEL  first GGUF file of the model (required)
#   QWEN4_PLE    n-gram table GGUF, if it is not next to the model under its shard name
#   QWEN4_CTX    context size (default 65536)
#   QWEN4_KV     cache type for keys and values: q8_0 (default) or f16
#   QWEN4_DISK   folder for conversations that no longer fit in RAM, also kept after a restart (off by default, experimental in llama.cpp)
#   QWEN4_MTP    speculative decoding with the model's own MTP head: off (default), on (2 tokens ahead), or the number of tokens
#   QWEN4_DRAFT  MTP head GGUF, for model files that do not contain one (only with QWEN4_MTP)
#   QWEN4_NCMOE  layers whose experts stay in system RAM (default 0: everything on the GPU)
#   QWEN4_CACHE  MiB of VRAM that cache those experts (only with QWEN4_NCMOE)
#   QWEN4_UB     prompt batch (default 1024; more is faster for prompts and takes more VRAM)
#   QWEN4_PORT   port (default 8080)
# Anything after the script name goes to llama-server as is. --print shows the command without running it.
set -euo pipefail
: "${QWEN4_BIN:?Set QWEN4_BIN to the folder that holds llama-server}"
: "${QWEN4_MODEL:?Set QWEN4_MODEL to the first GGUF file of the model}"
print=0
if [[ "${1:-}" == --print ]]; then print=1; shift; fi
[[ -x "$QWEN4_BIN/llama-server" ]] || { echo "no llama-server in $QWEN4_BIN" >&2; exit 2; }
[[ -f "$QWEN4_MODEL" ]] || { echo "model file not found: $QWEN4_MODEL" >&2; exit 2; }

kv="${QWEN4_KV:-q8_0}" ncmoe="${QWEN4_NCMOE:-0}"
case "${QWEN4_MTP:-off}" in
    off|0|no|false) mtp=0 ;;
    on|yes|true)    mtp=2 ;;
    *[!0-9]*)       echo "QWEN4_MTP must be off, on or a number, not: $QWEN4_MTP" >&2; exit 2 ;;
    *)              mtp=$((10#$QWEN4_MTP)) ;;
esac
args=(-m "$QWEN4_MODEL" --alias qwen4-35b-a3b --host 127.0.0.1 --port "${QWEN4_PORT:-8080}"
      -ngl 99 --fit off -np 1 -c "${QWEN4_CTX:-65536}" -fa on -ctk "$kv" -ctv "$kv"
      -b 2048 -ub "${QWEN4_UB:-1024}"
      # the n-gram table (12-41 GB) is read from disk as needed and never takes VRAM
      --load-mode mmap --lazy-mode on
      --cache-ram 2048 --metrics)
if [[ -n "${QWEN4_PLE:-}" ]]; then
    [[ -f "$QWEN4_PLE" ]] || { echo "n-gram table not found: $QWEN4_PLE" >&2; exit 2; }
    args+=(--ple "$QWEN4_PLE")
fi
if [[ -n "${QWEN4_DISK:-}" ]]; then
    mkdir -p -- "$QWEN4_DISK"
    args+=(--cache-disk "$QWEN4_DISK")
fi
# off is llama.cpp's own default, so nothing is passed for it: with an explicit "--spec-type none" a draft file given any other way crashes the
# server. Settings left in the shell must not turn drafting on or load a second model
unset LLAMA_ARG_SPEC_TYPE LLAMA_ARG_SPEC_DRAFT_MODEL LLAMA_ARG_SPEC_DRAFT_HF_REPO
if (( mtp > 0 )); then
    args+=(--spec-type draft-mtp --spec-draft-n-max "$mtp" -ctkd q8_0 -ctvd q8_0)
    if [[ -n "${QWEN4_DRAFT:-}" ]]; then
        [[ -f "$QWEN4_DRAFT" ]] || { echo "MTP file not found: $QWEN4_DRAFT" >&2; exit 2; }
        args+=(-md "$QWEN4_DRAFT" -ngld 99)
    fi
    echo "MTP speculative decoding: on, $mtp tokens ahead (needs an MTP head in the model file, or a separate one in QWEN4_DRAFT)" >&2
else
    echo "MTP speculative decoding: off (QWEN4_MTP=on turns it on)" >&2
    if [[ -n "${QWEN4_DRAFT:-}" ]]; then echo "QWEN4_DRAFT has no effect while QWEN4_MTP is off" >&2; fi
fi
if (( ncmoe > 0 )); then
    args+=(--n-cpu-moe "$ncmoe")
    if [[ -n "${QWEN4_CACHE:-}" ]]; then args+=(--moe-cache-mib "$QWEN4_CACHE" --moe-cache-cpu-share 0.98); fi
elif [[ -n "${QWEN4_CACHE:-}" ]]; then
    echo "QWEN4_CACHE has no effect without QWEN4_NCMOE" >&2
fi
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
if (( print )); then printf '%q ' "$QWEN4_BIN/llama-server" "${args[@]}" "$@"; echo; exit 0; fi
exec "$QWEN4_BIN/llama-server" "${args[@]}" "$@"
