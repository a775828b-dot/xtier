# DeepSeek-V4.1-Flash on 2×RTX PRO 5000 Blackwell 72 GB (SM120), TP=2

Dual-GPU `TP=2` configuration for `DeepSeek-V4.1-Flash` (`1214` / `1017`) on **2× NVIDIA RTX PRO 5000 Blackwell (72 GB, SM120)** paired with a dual-socket EPYC host (`≥384 GiB` DDR5), targeting `XTier v0.2.7` and upstream `SGLang main 34cf0c427a` with zero SGLang source patches.

## Hardware layout & NUMA binding

| Component | Target topology |
|---|---|
| GPUs | 2× NVIDIA RTX PRO 5000 Blackwell 72 GB (SM120, ~73,415 MiB/GPU), PCIe interconnect (no NVLink / P2P required) |
| CPUs / NUMA | Dual-socket AMD EPYC (64+ cores total, NPS4 or NPS1); default **56 expert workers / rank** (112 total, selectable `56 / 48 / 32`) |
| Host RAM | `≥384 GiB` DDR5 (default `ENGRAM=nvme` with 8 GiB row cache stays zero-swap on 384 GiB hosts; `ENGRAM=ram` available on `≥512 GiB` hosts) |

- **Automatic NPS4 / NPS1 NUMA binding**: When `XTIER_TP_NODES` is unset, `run-ds-xtier.sh` checks `/sys/devices/system/node/node3` and binds 4-node NPS4 hosts to `XTIER_TP_NODES="0,1|2,3"` with `--numa-node 0 2`, or 2-node NPS1 hosts to `XTIER_TP_NODES="0|1"` with `--numa-node 0 1`. When `XTIER_TP_NODES` is passed explicitly (for example `XTIER_TP_NODES="0,1,2,3|4,5,6,7"` on an 8-node dual-socket NPS4 host), the script automatically extracts each rank's leading NUMA node for `--numa-node`.
- **No NVLink / P2P required**: `--disable-custom-all-reduce` keeps all-reduce on standard NCCL across PCIe sockets.

## Key SM120 TP=2 design decisions

- **Hot expert slots & bounded elastic growth**: **`104` resident hot expert slots / layer / GPU** (~`36.4 GiB` / card at ~`0.35 GiB` / slot / rank, selectable `104 / 96 / 80`) paired with bounded elastic growth up to **`136` slots / layer / GPU** (`XTIER_CACHE_ELASTIC=1`, `XTIER_CACHE_ELASTIC_RESERVE_GIB=14`, `XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB=1.6`). Uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` so 2 MiB VMM arenas reclaim idle allocator segments cleanly alongside elastic slot growth and release.
- **`Layer-Major` `TP=2` dual `All-Reduce` & concurrent chunk capping**: Default `64K` (`65536`) prefill chunks (`65536 / 32768 / 24576 / 16384`) execute L0..L19 in `8192`-token sub-chunks with `TP > 1` dual `All-Reduce` (`tensor_model_parallel_all_reduce` per attention sub-chunk and `post_experts_all_reduce` after MoE, supporting both sharded and replicated shared-expert layouts). When concurrent decode requests are active, XTier's model-agnostic concurrent chunk cap (`XTIER_CONCURRENT_CHUNK_SIZE=auto`, `24576` for `64K`) and proportional affine `--prefill-decode-interval 24` prevent large prefills from starving active decode streams without slowing solo `c=1` `64K` prefill.
- **1M context & 2M shared KV pool**: Default `CONTEXT=1048576` enables `--context-length 1048578` with `--json-model-override-args '{"max_position_embeddings":1049088}'` and `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` for DSpark lookahead; `KV_POOL=2097152` (`TOKEN_POOL=2097664`) protects concurrent multi-agent prefixes from mutual eviction.
- **DSpark `compact` verify, TP-synced Recall & prompt warmup**: Ships with the SM120 54-cell C1–C4 SPS cost table (`sps-table.json`), omits the deprecated `--speculative-dspark-align-verify-tokens-to-graph-tier` flag, enables the seven zero-loss `SGLANG_OPT_*` fast paths, and enables `XTIER_CACHE_PROMPT=1` / `XTIER_PRESTASH_K=8` + TP-synchronized `XTIER_RECALL=1`.

## Engram placement (`nvme` vs `ram`)

- **NVMe row store (default, `ENGRAM=nvme`)**: Sets `XTIER_ENGRAM_ROWS=nvme` with `XTIER_ENGRAM_CACHE_GIB=8` (console options `nvme-8`, `nvme-4`, `nvme-16`), keeping host memory comfortably within `384 GiB` without swapping.
- **Host RAM (`ENGRAM=ram`)**: Passes `--engram-config '{"placement":"cpu"}'` with `XTIER_ENGRAM_ROWS=""` (~189 GiB resident Engram table). Recommended only on hosts with `≥512 GiB` DDR5.

## Configuration defaults

| Knob | Default (`console.py` / `run-ds-xtier.sh`) | Override |
|---|---|---|
| Port / Served name | `18194` / `DeepSeek-V4.1-Flash` | `PORT=... XTIER_SERVED_MODEL=...` |
| Context / Shared KV pool | `1048576` (1M) / `2097152` (2M) | `CONTEXT=... KV_POOL=...` |
| Resident / Elastic hot slots | `104` (~36.4 GiB/card) / elastic `on` (max `136`, reserve `14 GiB`) | `XTIER_CACHE_SLOTS=... XTIER_CACHE_ELASTIC=0` |
| Prefill chunk / Interleave | `65536` (64K) / `24` (proportional affine) | `CHUNK=... PDI=...` |
| CPU expert threads / NUMA | `56` / rank (112 total), auto `0,1\|2,3` or `0\|1` | `XTIER_THREADS=... XTIER_TP_NODES=...` |
| Engram placement | `nvme` (`XTIER_ENGRAM_CACHE_GIB=8`) | `ENGRAM=ram` or `XTIER_ENGRAM_CACHE_GIB=4\|16` |
| DSpark / Recall | `compact` (`sps-table.json`, `DSPARK=1` in console) / `XTIER_RECALL=1` | `DSPARK=1 SGLANG_RAGGED_VERIFY_MODE=static` |
| NVMe L2 KV offload | `off` (`kvoffload='off'`) | `XTIER_KV_OFFLOAD=1` |

## Verification status & boundaries

**What has been verified (on `XTier v0.2.7` + `SGLang 34cf0c427a`):**

- **2-process `Layer-Major` `TP=2` dual `All-Reduce` equivalence** (`tests/ds_layer_major_tp_check.py`): Verified all three branches (`shared_rep=False` with `use_prequant_direct=True`, `shared_rep=False` with `use_prequant_direct=False`, and `shared_rep=True`) against single-rank full reference over 2-process `torch.distributed` (`gloo`), with `0.00e+00` relative L2 error and exact `All-Reduce` call counts.
- **Real-weight 2-rank CPU engine sharding** (`tests/tp_check.py --preset ds41_1017 --tp 2 --threads 112 --rank-threads 56`): Passed with worst relative L2 error **`1.10e-07`** against single-rank output.
- **Console contract & exhaustive option matrix** (`tests/console_check.py`): All **`331,776`** option combinations of `ds41-pro5000-tp2` validated and built cleanly; `run-ds-xtier.sh` `DRYRUN=1` verified.

**What has NOT yet been verified:**

- **Physical 2× RTX PRO 5000 72 GB live server benchmarking**: This host has a single RTX PRO 5000 card, so full live `TP=2` server launch, throughput (`tok/s`), and multi-hour stability on physical dual RTX PRO 5000 hardware have **not** been measured yet. No dual-card throughput numbers are claimed until measured on physical dual-GPU hardware (and `sps-table.json` should be re-profiled via `tools/sps_profile.py` on the target dual-card host for best `compact` accuracy).

## Running it

```bash
# Print resolved launch flags without starting the server
M=/path/to/DeepSeek-V4.1-Flash DSPARK=1 DRYRUN=1 \
  bash configs/ds41-pro5000-tp2/run-ds-xtier.sh

# Launch directly with NVMe Engram (default, safe for 384 GiB hosts)
M=/path/to/DeepSeek-V4.1-Flash PY=/path/to/env/bin/python DSPARK=1 \
  bash configs/ds41-pro5000-tp2/run-ds-xtier.sh

# Launch on an 8-node dual-socket NPS4 host with RAM Engram (>=512 GiB DDR5)
M=/path/to/DeepSeek-V4.1-Flash PY=/path/to/env/bin/python DSPARK=1 \
  ENGRAM=ram XTIER_TP_NODES="0,1,2,3|4,5,6,7" \
  bash configs/ds41-pro5000-tp2/run-ds-xtier.sh
```
