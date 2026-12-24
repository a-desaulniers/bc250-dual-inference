#!/usr/bin/env bash
# Qwen4-35B-A3B across two BC-250s: this board is Vulkan0, the second board is RPC0.
# Run on the main board. Start ggml-rpc-server on the second board first.
#
# Required: RPC_HOST (second board's address), API_KEY (clients send it as a Bearer token).
# Optional: LLAMA_BIN, MODEL, MMPROJ (empty = no vision), MCP_CONFIG (empty = no MCP tools),
#   GPU_MHZ (clock lock on both boards, default 1500, off = governor; above 1500 use clock-guard.py), SECOND_BOARD (user@host for
#   the clock lock over SSH, default $USER@$RPC_HOST), SPLIT, CTX, UB,
#   CACHE_RAM (MiB), CKPT (context checkpoints), MTP_N, BUDGET (reasoning tokens), PRESENCE, BATCH.
# PATCHED=1: use the switches of the patched llama.cpp (docs/llama-cpp-changes.md). Both boards must run the patched
#   build, and the second one must be started with scripts/start-second-board.sh. SPIN_MS=0 turns active waiting off.
# Extra arguments are passed to llama-server.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)

RPC_HOST=${RPC_HOST:?set RPC_HOST to the second board, e.g. RPC_HOST=192.168.1.50}
API_KEY=${API_KEY:?set API_KEY to the key clients will use}
LLAMA_BIN=${LLAMA_BIN:-$HOME/llama.cpp/build/bin}
MODEL=${MODEL:-$HOME/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
MMPROJ=${MMPROJ-$HOME/models/mmproj-Qwen4-35B-A3B-F16.gguf}
MCP_CONFIG=${MCP_CONFIG-$REPO/mcp/mcp.json}

# Vision projector on the second board: the main board also holds the per-layer embedding table.
vision=(--no-mmproj)
[ -n "$MMPROJ" ] && vision=(--mmproj "$MMPROJ" --mmproj-device RPC0 --image-max-tokens 1536)

# Switches of the patched build. A stock build ignores them, except for replay, which is stock.
agent=(--ui-agent)
if [ "${PATCHED:-0}" = 1 ]; then
  export GGML_VK_DISABLE_GRAPH_REPLAY=1 GGML_VK_RDNA1_TUNE=1 GGML_VK_MOE_SG=32 GGML_VK_GDN_STATE_CPY=1
  export GGML_SPIN_MS=${SPIN_MS:-40} GGML_SCHED_OPTIMIZE_RPC=1
  export LLAMA_AHEAD=1 LLAMA_AHEAD_CHAIN_MIN_P=0.85 LLAMA_AHEAD_CHAIN_DRAFT_P=0.7
  export LLAMA_MTP_HEAD_VOCAB=98304 LLAMA_CKPT_DEVICE=4
  BATCH=${BATCH:-8192}
  agent=() # newer llama.cpp has no --ui-agent
fi

# MCP tools for the built-in web UI (create mcp/mcp.json with mcp/make-config.sh).
mcp=()
[ -n "$MCP_CONFIG" ] && [ -f "$MCP_CONFIG" ] && mcp=(--mcp-servers-config "$MCP_CONFIG" "${agent[@]}")

# Lock both GPUs (the governor drops the clock while each board waits on the other).
# Inside a distrobox container the lock has to run on the host.
# Never above 1500 from here: scripts/clock-guard.py raises the clock and watches the temperatures.
mhz=${GPU_MHZ:-1500}
if [ "$mhz" != off ] && [ "$mhz" -gt 1500 ]; then
  echo "note: starting at 1500 MHz; run scripts/clock-guard.py $mhz on the host to go higher" >&2
  mhz=1500
fi
if [ "$mhz" != off ]; then
  run=(env "SECOND_BOARD=${SECOND_BOARD:-$(id -un)@$RPC_HOST}" "$REPO/scripts/gpu-clock.sh" "$mhz")
  [ -f /run/.containerenv ] && run=(distrobox-host-exec "${run[@]}")
  "${run[@]}" >/dev/null 2>&1 || echo "warning: GPU clock lock failed" >&2
fi

# Never sample tokens that contain an em dash (Qwen4 tokenizer ids).
# One comma-joined list: with repeated -l flags only the last one counts.
bans=()
ids=$(cat "$REPO/config/qwen4-emdash-token-ids.txt" 2>/dev/null | xargs || true)
[ -n "$ids" ] && bans=(-l "$(printf '%s-inf\n' $ids | paste -sd,)")

exec "$LLAMA_BIN/llama-server" \
  -m "$MODEL" \
  --rpc "$RPC_HOST:50052" \
  -ngl 99 --split-mode layer --tensor-split "${SPLIT:-0.55,0.45}" \
  -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja "${vision[@]}" --load-mode mmap --fit off \
  -t 8 -c "${CTX:-131072}" -b "${BATCH:-2048}" -ub "${UB:-512}" --cache-ram "${CACHE_RAM:-1024}" -ctxcp "${CKPT:-8}" \
  --spec-type draft-mtp --spec-draft-n-max "${MTP_N:-2}" \
  --reasoning-budget "${BUDGET:-8192}" \
  --reasoning-budget-message "Okay, I've reasoned enough. Time to give the final answer." \
  -n 16384 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --presence-penalty "${PRESENCE:-0}" --repeat-penalty 1.0 "${bans[@]}" \
  "${mcp[@]}" \
  --host 0.0.0.0 --port 8080 --api-key "$API_KEY" \
  "$@"
