#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# INT4_KV: f16 or q8_0 (the default build includes the Q8 cache kernels), INT4_CTX: context size,
# INT4_ALIAS: model name the server reports, INT4_CKPT: recurrent-state checkpoints kept in host RAM (0 = fastest prompt processing, more lets long chats reuse the cache)
# Every layer stays on the GPU (-ngl 99 in run.sh) and the context is fixed by -c, so llama.cpp's automatic fitting is off: it only
# adjusts settings left unset. If the context does not fit, the server stops at start-up with an out-of-memory error; lower INT4_CTX.
# INT4_MTP: an ordinary MTP draft GGUF for the same model (for example ggml-org's mtp-Qwen3.8-27B-Q4_0.gguf): the model then guesses INT4_MTP_N tokens
# ahead (default 2) and checks them in one pass. Output is still decided by the full model. It takes about 1-2 GB of VRAM, so use it with INT4_KV=q8_0.
kv="${INT4_KV:-f16}"
spec=(--spec-type none)
if [[ -n "${INT4_MTP:-}" ]]; then
    [[ -f "$INT4_MTP" ]] || { echo "INT4_MTP file not found: $INT4_MTP" >&2; exit 2; }
    spec=(--spec-type draft-mtp -md "$INT4_MTP" -ngld 99 --spec-draft-n-max "${INT4_MTP_N:-2}" -ctkd q8_0 -ctvd q8_0)
fi
exec "$script_dir/run.sh" llama-server \
    --alias "${INT4_ALIAS:-qwen3.8-27b-int4}" --host 127.0.0.1 --port 8080 \
    -tb 12 -b 2048 -ub 512 -c "${INT4_CTX:-65536}" -np 1 -ctk "$kv" -ctv "$kv" -fa on \
    --metrics --perf --timeout 3600 --no-cache-idle-slots --cache-ram 0 \
    --ctx-checkpoints "${INT4_CKPT:-0}" --fit off "${spec[@]}" "$@"
