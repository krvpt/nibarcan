#!/usr/bin/env bash
# Start the nibarcan chat UI + OpenAI-compatible API server (http://127.0.0.1:4444).
#
# usage: ./run.sh [extra "nib serve" flags]        e.g. ./run.sh --port 8080
# Environment overrides:
#   NIB_MODEL   model file            (default models/Inkling-2-Mini-NVFP4-Mixed.gguf)
#   NIB_MTP     drafter file or none  (default models/mtp.safetensors if present)
#   NIB_CTX     context size          (default 262144 on 22 GB+ GPUs, otherwise the largest that fits)
#   NIB_SPARSE  sparse-attention pages, 0 = dense attention (default 224)
#   NIB_UBATCH  prefill chunk size    (default 2048 on 22 GB+ GPUs, otherwise 1024)
#   NIB_HOST / NIB_PORT               (default 127.0.0.1 / 4444)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[ -x build/nib ] || { echo "build/nib not found. Run ./setup.sh first." >&2; exit 1; }
model="${NIB_MODEL:-models/Inkling-2-Mini-NVFP4-Mixed.gguf}"
[ -f "$model" ] || { echo "model not found: $model. Run ./setup.sh first." >&2; exit 1; }

vram=0
for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] || continue
    b="$(cat "$f")"; [ "$b" -gt "$vram" ] && vram="$b"
done
big=0; [ "$vram" -ge $((22 * 1024 * 1024 * 1024)) ] && big=1

args=(serve -m "$model"
      --kv-type q8_0
      --sparse-pages "${NIB_SPARSE:-224}"
      --slots 1
      --cpu-embd
      --host "${NIB_HOST:-127.0.0.1}"
      --port "${NIB_PORT:-4444}")
if [ -n "${NIB_UBATCH:-}" ]; then args+=(--ubatch "$NIB_UBATCH")
elif [ "$big" = 1 ]; then          args+=(--ubatch 2048)
else                               args+=(--ubatch 1024)
fi
if [ -n "${NIB_CTX:-}" ]; then args+=(-c "$NIB_CTX"); fi
mtp="${NIB_MTP:-models/mtp.safetensors}"
if [ "$mtp" != none ] && [ -e "$mtp" ]; then args+=(--mtp "$mtp"); fi

exec ./build/nib "${args[@]}" "$@"
