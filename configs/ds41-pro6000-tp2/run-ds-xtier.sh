#!/usr/bin/env bash
# XTier on DeepSeek-V4.1-Flash-1017, TP=2 across two RTX PRO 6000 Blackwell (SM120, 96 GB) cards
# sitting on separate NUMA nodes (0 and 1). Extra server arguments are appended ("$@"); XTIER_* and
# SGLANG_* overrides come from the environment. Every knob below is overridable, e.g.:
#   M=/path/to/DeepSeek-V4.1-Flash-1017 DSPARK=1 DRYRUN=1 bash configs/ds41-pro6000-tp2/run-ds-xtier.sh
set -eo pipefail
M=${M:?set M to the DeepSeek-V4.1-Flash-1017 checkpoint directory}
DRAFT_MODEL=${DRAFT_MODEL:-$M}
PY=${PY:-python3}
PORT=${PORT:-18193}
HOST=${HOST:-127.0.0.1}

# ---- CUDA / PyTorch / SM120 ----
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-backend:native,expandable_segments:False}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-backend:native,expandable_segments:False}
export FLASHINFER_CUDA_ARCH_LIST=12.0 TVM_FFI_GPU_BACKEND=cuda TVM_FFI_CUDA_ARCH_LIST=12.0
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export no_proxy=127.0.0.1,localhost,::1 NO_PROXY=127.0.0.1,localhost,::1
if [ -n "${RUSTUP_TOOLCHAIN_PIN:-}" ]; then export RUSTUP_TOOLCHAIN=$RUSTUP_TOOLCHAIN_PIN; fi

# ---- NUMA & SGLang native binding ----
# Bind one TP rank per NUMA node before model/Engram construction so expert workers and host RAM
# stay local to each GPU socket; SYS interconnect (no NVLink) disables custom all-reduce below.
export SGLANG_DSV41_REASONING_EFFORT=${SGLANG_DSV41_REASONING_EFFORT:-max}
export SGLANG_NUMA_BIND_V2=${SGLANG_NUMA_BIND_V2:-0}
export SGLANG_AUTO_NUMA_BIND=${SGLANG_AUTO_NUMA_BIND:-0}
export SGLANG_CRASH_ON_NUMA_BIND_FAILURE=${SGLANG_CRASH_ON_NUMA_BIND_FAILURE:-1}

# ---- XTier engine / cache / SM120 prefill ----
export XTIER=${XTIER:-1} XTIER_LAYERS=${XTIER_LAYERS:-all} XTIER_TP_NODES=${XTIER_TP_NODES:-"0|1"}
export XTIER_THREADS=${XTIER_THREADS:-48} XTIER_MAIN_CPUS=${XTIER_MAIN_CPUS:-auto}
export XTIER_THP=${XTIER_THP:-0} XTIER_SPIN_COUNT=${XTIER_SPIN_COUNT:-1048576}
export XTIER_DYNAMIC=${XTIER_DYNAMIC:-2} XTIER_DOWN_BF16=${XTIER_DOWN_BF16:-1} XTIER_DOWN_GRAIN=${XTIER_DOWN_GRAIN:-24}
export XTIER_CACHE_SLOTS=${XTIER_CACHE_SLOTS:-144} XTIER_CACHE_EVERY=${XTIER_CACHE_EVERY:-2}
export XTIER_CACHE_SWAPS=${XTIER_CACHE_SWAPS:-32} XTIER_CACHE_LOG=${XTIER_CACHE_LOG:-500}
export XTIER_CACHE_ELASTIC=${XTIER_CACHE_ELASTIC:-0}
if [ -n "${XTIER_CACHE_PROFILE:-}" ]; then export XTIER_CACHE_PROFILE; fi
export XTIER_SLOT_TOKENS=${XTIER_SLOT_TOKENS:-24}
export XTIER_MXFP8_B12X_ROWS=${XTIER_MXFP8_B12X_ROWS-1-32}
export XTIER_FP8_CONFIGS=${XTIER_FP8_CONFIGS:-0}
export XTIER_PREFILL_CPU_SHARE=${XTIER_PREFILL_CPU_SHARE:-0}
export XTIER_PREFILL_FP4=${XTIER_PREFILL_FP4:-1} XTIER_PREFILL_UNPACK=1 XTIER_PREFILL_PREFETCH=1
export XTIER_PREFILL_OVERLAP=${XTIER_PREFILL_OVERLAP:-1} XTIER_PREFILL_PREFETCH_CHUNKS=${XTIER_PREFILL_PREFETCH_CHUNKS:-6}
export XTIER_PREFILL_EXPERT_CHUNK=${XTIER_PREFILL_EXPERT_CHUNK:-8} XTIER_PREFILL_ROUTE_ACCUM=${XTIER_PREFILL_ROUTE_ACCUM:-1}
export XTIER_PREFILL_RELEASE_WORKSPACE=${XTIER_PREFILL_RELEASE_WORKSPACE:-1}
export XTIER_CPU_PREFILL_BATCH=${XTIER_CPU_PREFILL_BATCH:-2048}
export XTIER_GPU_PREFILL_MIN=${XTIER_GPU_PREFILL_MIN:-640}
export XTIER_HYBRID_PREFILL_MAX=${XTIER_HYBRID_PREFILL_MAX:-640}
export XTIER_SPLIT_PREFILL_MAX=${XTIER_SPLIT_PREFILL_MAX:-6144}
export XTIER_DOWN_PRECISION=tf32 XTIER_PREFILL_TILE_M=64
export XTIER_GATE_BN=128 XTIER_GATE_LAUNCH=8,3 XTIER_DOWN_BN=128 XTIER_DOWN_BK=64 XTIER_DOWN_LAUNCH=8,3

# ---- Engram placement: RAM host table (default for >=512 GiB hosts) or NVMe row store ----
ENGRAM=${ENGRAM:-ram}
ENGRAM_ARGS=()
if [ "$ENGRAM" = nvme ]; then
  export XTIER_ENGRAM_ROWS=nvme XTIER_ENGRAM_MODEL="$M" XTIER_ENGRAM_CACHE_GIB=${XTIER_ENGRAM_CACHE_GIB:-4}
elif [ "$ENGRAM" = ram ]; then
  export XTIER_ENGRAM_ROWS=""
  ENGRAM_ARGS=(--engram-config '{"placement":"cpu"}')
else
  echo "Unsupported ENGRAM=$ENGRAM (expected ram or nvme)" >&2
  exit 2
fi

# ---- Context / shared KV pool & 1M RoPE extension ----
# At 1M context, SGLang reserves 2 sequence tokens internally and DSpark evaluates speculative
# positions beyond the accepted tail, so extend physical RoPE tables to CONTEXT + 512 and add
# 512 reserved tokens to >=1M KV pools.
CONTEXT=${CONTEXT:-1048576}
KV_POOL=${KV_POOL:-2097152}
if (( KV_POOL < CONTEXT )); then KV_POOL=$CONTEXT; fi
CTX_ARGS=()
if (( CONTEXT >= 1048576 )); then
  SEQ_LEN=$((CONTEXT + 2))
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
  CTX_ARGS=(--json-model-override-args "{\"max_position_embeddings\":$((CONTEXT + 512))}")
else
  SEQ_LEN=$CONTEXT
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=0
fi
TOKEN_POOL=$((KV_POOL >= 1048576 ? KV_POOL + 512 : KV_POOL))

# ---- DSpark speculative decoding ----
SPEC=()
if [ "${DSPARK:-0}" = 1 ]; then
  export XTIER_DRAFT=${XTIER_DRAFT:-1}
  export XTIER_DRAFT_SLOTS=${XTIER_DRAFT_SLOTS:--1}
  export XTIER_DSPARK_TRUNCATE=${XTIER_DSPARK_TRUNCATE:-0}
  export SGLANG_RAGGED_VERIFY_MODE=${SGLANG_RAGGED_VERIFY_MODE:-compact}
  export XTIER_RECALL=${XTIER_RECALL:-1}
  SPS_TABLE=${SPS_TABLE:-$(cd "$(dirname "$0")" && pwd)/sps-table.json}
  SPEC=(
    --speculative-draft-model-path "$DRAFT_MODEL"
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 5
    --speculative-num-draft-tokens 6
    --speculative-dspark-sps-table-path "$SPS_TABLE"
  )
  if [ "$SGLANG_RAGGED_VERIFY_MODE" = compact ]; then
    SPEC+=(--speculative-dspark-align-verify-tokens-to-graph-tier)
  fi
fi

# ---- Prefill-decode interleave ----
PDI=${PDI:-16}
PDI_ARGS=()
if [ "$PDI" != 0 ]; then
  PDI_ARGS=(--prefill-decode-interval "$PDI" --prefill-decode-interval-min-bs 0)
fi

# ---- Server ----
CHUNK=${CHUNK:-32768}
PREFILL_TOKENS=${PREFILL_TOKENS:-$CHUNK}
ARGS=(
  --model-path "$M"
  --served-model-name DeepSeek-V4.1-Flash-1017
  --host "$HOST" --port "$PORT"
  --tp-size 2
  --numa-node "${NUMA_NODE_0:-0}" "${NUMA_NODE_1:-1}"
  --trust-remote-code
  --skip-server-warmup
  --max-running-requests "${MAX_REQ:-4}"
  --context-length "$SEQ_LEN"
  --max-total-tokens "$TOKEN_POOL"
  --chunked-prefill-size "$CHUNK"
  --max-prefill-tokens "$PREFILL_TOKENS"
  --mem-fraction-static "${MEM:-0.85}"
  --disable-custom-all-reduce
  --disable-shared-experts-fusion
  --cuda-graph-backend-prefill disabled
  --cuda-graph-backend-decode full
  --fp8-gemm-backend "${FP8_GEMM:-flashinfer_cutlass}"
  --enable-decoder-swa-bounded-replay
  --enable-deepseek-v4-fp4-indexer
  --reasoning-parser deepseek-v41
  --tool-call-parser deepseekv41
  --watchdog-timeout 1200
  --enable-metrics
  --enable-cache-report
  --weight-loader-drop-cache-after-load
)
if [ "${#PDI_ARGS[@]}" -gt 0 ]; then ARGS+=("${PDI_ARGS[@]}"); fi
if [ "${#ENGRAM_ARGS[@]}" -gt 0 ]; then ARGS+=("${ENGRAM_ARGS[@]}"); fi
if [ "${#CTX_ARGS[@]}" -gt 0 ]; then ARGS+=("${CTX_ARGS[@]}"); fi
if [ "${#SPEC[@]}" -gt 0 ]; then ARGS+=("${SPEC[@]}"); fi

if [ "${DRYRUN:-0}" = 1 ]; then
  printf '%s\n' "${ARGS[@]}"
  exit 0
fi

exec "$PY" -m sglang.launch_server "${ARGS[@]}" "$@"
