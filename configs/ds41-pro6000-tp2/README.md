# DeepSeek-V4.1-Flash-1017 on 2×RTX PRO 6000 Blackwell 96 GB (SM120), TP=2

Dual-GPU `TP=2` configuration for `DeepSeek-V4.1-Flash-1017` on **2× NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)** with **one GPU per NUMA node** (`XTIER_TP_NODES=0|1`, `--numa-node 0 1`), running on intact upstream `XTier v0.1.16` (`13fced9b`) and `SGLang main 58859cd81a`.

## Hardware layout & NUMA binding

| Component | Target topology |
|---|---|
| GPUs | 2× NVIDIA RTX PRO 6000 Blackwell 96 GB (SM120, ~97,887 MiB/GPU), SYS interconnect (no NVLink) |
| CPUs / NUMA | 2× AMD EPYC 9575F (2 NUMA nodes, 64 physical cores / socket); 48 expert workers/rank + 16 cores reserved for scheduler/OS |
| Host RAM | ~566 GiB DDR5 (≥512 GiB recommended for default `ENGRAM=ram`; use `ENGRAM=nvme` on smaller-memory hosts) |

- **One TP rank per NUMA node**: XTier binds each rank's expert worker threads (`48` / rank) and scheduler memory affinity per NUMA node (`XTIER_TP_NODES=0|1`, `--numa-node 0 1`, `SGLANG_NUMA_BIND_V2=0`). Keep `SGLANG_NUMA_BIND_V2=0` so native v1 preferred memory placement runs before model/Engram construction without locking the entire scheduler into hard `membind`.
- **No NVLink / P2P across sockets**: `--disable-custom-all-reduce` disables custom all-reduce IPC registration that fails without P2P.

## Key SM120 TP=2 tuning decisions

- **Hot expert slots & prefill chunk**: `144` resident hot slots/layer (~50.43 GiB/rank at ~0.35 GiB/slot/rank) paired with `32K` (`32768`) prefill chunks. On 96 GB cards, earlier A/B tuning showed `32K` cuts prefill wall time compared to `16K` while leaving ~8.3 GiB VRAM headroom, whereas `48K` (`49152`) saturates prefill throughput while tightening VRAM headroom (~5.1 GiB free, ~90.5 GiB / 92,626 MiB peak) and lengthening interleave stalls.
- **1M context & 2M shared KV pool**: Default `CONTEXT=1048576` sets `--context-length 1048578` with `--json-model-override-args '{"max_position_embeddings":1049088}'` and `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` so DSpark can evaluate speculative positions beyond the last accepted token. Default `KV_POOL=2097152` (`TOKEN_POOL=2097664`) prevents concurrent sub-agent traffic from evicting the main session's cached prefix.
- **DSpark `compact` verify & TP-synchronized `Recall`**: Uses the measured 54-cell C1–C4 SPS cost table (`sps-table.json`) with `--speculative-dspark-align-verify-tokens-to-graph-tier`, `XTIER_SLOT_TOKENS=24`, `XTIER_MXFP8_B12X_ROWS=1-32`, `XTIER_GPU_PREFILL_MIN=640`, `XTIER_HYBRID_PREFILL_MAX=640`, and `--enable-deepseek-v4-fp4-indexer`. Context Recall (`XTIER_RECALL=1`) is enabled by default (`v0.1.16` includes PR #24 cross-rank `recall_hot` broadcast for compact verification).
- **Prefill-decode interleave (`16`) & CPU share (`off`)**: `--prefill-decode-interval 16` keeps active decode streams responsive during `32K` chunked prefills. `XTIER_PREFILL_CPU_SHARE` defaults to `0` (`off`, lossless) because earlier A/B tuning on this SM120 TP=2 topology showed splitting cold prefill routes to CPU regressed prefill latency by 2.9–4.6%.

## Engram memory & cold JIT note

- **RAM Engram (default, `ENGRAM=ram`)**: Passes `--engram-config '{"placement":"cpu"}'` with `XTIER_ENGRAM_ROWS=""`, keeping the ~189 GiB Engram table in host RAM with zero NVMe I/O. Total resident host RSS under TP=2 reaches ~480 GiB.
- **Cold FlashInfer / CuTe JIT compilation**: With ~480 GiB host RSS resident, concurrent Ninja JIT compilation jobs can exhaust remaining host RAM. Set `MAX_JOBS=1` (or prewarm FlashInfer modules beforehand) on a cold cache.
- **Smaller-RAM hosts (`ENGRAM=nvme`)**: Set `ENGRAM=nvme` (or select `NVMe 行存` in the console) with `XTIER_ENGRAM_CACHE_GIB=4` to stream Engram rows from disk.

## Measured 54-cell C1–C4 SPS calibration (`sps-table.json`)

Calibrated on `XTier v0.1.16` (`13fced9b`) + `SGLang main 58859cd81a` (`2×RTX PRO 6000 96 GB SM120`, TP=2, C1–C4 across `M=1..24`, 3 alternating repeats = 162 rounds, 25,229 steady-state steps):

- Missing / interpolated cells: `0` (`54/54` measured)
- Fit RMS: `0.5226 ms` (median relative error `2.015%`, max `5.590%`)
- Minimum reachable predicted step: `14.388 ms` (`bias = 15.304 ms`)

## Configuration defaults

| Knob | Default (`console.py` / `run-ds-xtier.sh`) | Override |
|---|---|---|
| Context / Shared KV pool | `1048576` (1M) / `2097152` (2M) | `CONTEXT=... KV_POOL=...` |
| Hot expert slots / layer | `144` (elastic `off`) | `XTIER_CACHE_SLOTS=... XTIER_CACHE_ELASTIC=1` |
| Prefill chunk / interleave | `32768` (32K) / `16` | `CHUNK=... PDI=...` |
| CPU expert threads / rank | `48` (NUMA `0\|1`) | `XTIER_THREADS=... XTIER_TP_NODES=...` |
| Engram placement | `ram` (`--engram-config '{"placement":"cpu"}'`) | `ENGRAM=nvme XTIER_ENGRAM_CACHE_GIB=4` |
| DSpark | `compact` (`sps-table.json`, `DSPARK=1` in console) | `DSPARK=1 SGLANG_RAGGED_VERIFY_MODE=static` |
| Context Recall / CPU share | `XTIER_RECALL=1` / `XTIER_PREFILL_CPU_SHARE=0` | `XTIER_RECALL=0` / `XTIER_PREFILL_CPU_SHARE=1` |

## Measured (`XTier v0.1.16`, `13fced9b` + `SGLang 58859cd81a`)

Measured on `2×RTX PRO 6000 Blackwell 96 GB (SM120)` + `2×EPYC 9575F` with default profile settings (`TP=2`, `C4`, DSpark `compact` + aligned graph tier, `XTIER_RECALL=1`, `32K` chunk, `2M` shared KV pool, `144` hot slots/layer, `interleave=16`, `ENGRAM=ram`, `cpu_share=off`):

### Verbatim copy (`bench/copy_test.py`, 8 chunks of `scheduler.py`)

| Mode | Concurrency | Temperature | Body diffs (ignoring line-1 leading indent) | Raw diffs | Errors |
|---|---:|---:|---:|---:|---:|
| Greedy C1 | 1 | 0.0 | **0/8** | 2/8 (12 leading spaces dropped on line 1 of chunks 5 & 7) | 0 |
| Greedy C4 | 4 | 0.0 | **0/8** | 1/8 (12 leading spaces dropped on line 1 of chunk 5) | 0 |
| Sampled C4 | 4 | 0.01 | **0/8** | 1/8 (12 leading spaces dropped on line 1 of chunk 5) | 0 |

### Coding agent (`bench/agent_bench.py`, 1 round, `64k`→`500k`)

89 requests total across 5 sessions (`32,202` output tokens, `wall = 301.2 s`, `0` failures, `85` tool-call requests, subsequent cached-turn median TTFT **`0.80 s`**):

| Scope | Requests | Output tokens | Decode (tok/s) | Median req (tok/s) | Accept len | Step time |
|---|---:|---:|---:|---:|---:|---:|
| **All requests** | 89 | 32,202 | **280.9** | **413.4** | 4.572 | **16.23 ms** |
| **Long replies (`>= 300` tok)** | 19 | 27,676 | **267.3** | — | 4.483 | **16.77 ms** |
| `500k` session (`483K`→`567K`) | 24 | 11,479 | **297.4** | 421.4 | 4.963 | 16.65 ms |

*At `~567K` context (`500k` session steps 21–22, 4,096-token replies), sustained decode reached `284.8–304.9 tok/s` (`17.24–17.26 ms/step`).*

Cold prefill (`cached_tokens = 0`):

| Session | Prompt tokens | TTFT (s) | Cold prefill (tok/s) |
|---|---:|---:|---:|
| `64k` | 67,604 | 5.444 | **12,418** |
| `128k-write` | 130,422 | 9.439 | **13,817** |
| `256k` | 258,767 | 18.779 | **13,780** |
| `384k` | 388,011 | 28.396 | **13,664** |
| `500k` | 483,155 | 35.725 | **13,524** |

### Concurrent decode (`bench/decode_speed.py`, 512 tokens × 2 rounds, `temperature=0`, thinking off)

| Concurrency | Per-request (tok/s) | Aggregate (tok/s) |
|---:|---:|---:|
| C1 | **210.6** | **211.0** |
| C2 | **167.7** | **263.6** |
| C4 | **118.5** | **355.0** |

### Prefill-decode interleave (`bench/interleave_probe.py`, ~228.8K cold prompt, `interleave=16`, `32K` chunk)

| Metric | Measured |
|---|---|
| Alone cold prefill (`228,819` tokens) | **`15.997 s`** TTFT (~`14,304 tok/s`) |
| Concurrent mix B TTFT (`228,821` tokens) | **`16.966 s`** (+`6.1%`) |
| Concurrent stream A rate (before / during / after B) | `62.8` → **`6.66 chunks/s`** (~`27.0 tok/s` at `4.05 tok/chunk`) → `62.26 chunks/s` |
| Stream A longest pause during B prefill | **`2.252 s`** |

### Stability & Recall audit

- `0` worker restarts, `/ready HTTP 200` throughout, `0` runtime/OOM/TP-sync errors in service logs (`xtier recall` landed `24,870` tokens, `budget_hot = 2,938`).

## Running it

```bash
# Print resolved launch flags without starting the server
M=/path/to/DeepSeek-V4.1-Flash-1017 DSPARK=1 DRYRUN=1 \
  bash configs/ds41-pro6000-tp2/run-ds-xtier.sh

# Launch directly with DSpark compact verify + Recall enabled
M=/path/to/DeepSeek-V4.1-Flash-1017 PY=/path/to/env/bin/python DSPARK=1 \
  bash configs/ds41-pro6000-tp2/run-ds-xtier.sh

# Launch with NVMe Engram on smaller-memory hosts
M=/path/to/DeepSeek-V4.1-Flash-1017 PY=/path/to/env/bin/python DSPARK=1 ENGRAM=nvme \
  bash configs/ds41-pro6000-tp2/run-ds-xtier.sh
```

`run-ds-xtier.sh` builds its argument list in an array — keep `#` comments outside the array so bash never truncates subsequent flags.
