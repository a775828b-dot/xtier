# XTier

[中文](../README.md) · [Quick start](quickstart.en.md) · [Docs index (ZH)](README.md) · [Support matrix (ZH)](support.md)

**Cross-tier CPU/GPU hybrid MoE inference for [SGLang](https://github.com/sgl-project/sglang).** XTier is a zero-patch plugin for upstream SGLang (`main`): hot MoE experts live in GPU VRAM, the rest in host DRAM with adaptive scheduling, while NVMe holds large embedding tables (DeepSeek Engram, Qwen PLE) or optional cold-expert tails.

**Status: early development** ([plan](PLAN.md)). Inkling-2-Small, Hunyuan-4-Flash NVFP4, DeepSeek V4.1 Flash 1214 / 1017, Qwen3.8 Flash Next and GLM-5.3 Flash run on upstream SGLang `main`; MiniMax-M3.1-Flash is paused.

- **Zero SGLang source patches**: attaches via official plugin hooks with startup self-checks.
- **Model-agnostic core**: wraps standard `FusedMoE` quantized layers (NVFP4 / MXFP4 / MXFP8).
- **Optional packs**: model-specific kernels and fixes live in `xtier/packs/` and can be toggled in the web console.

## Layout

```
xtier/
├── backend/   Hybrid MoE backend: weight offload, CUDA-graph mailbox decode, GPU grouped GEMM / CPU prefill
├── cache/     Adaptive hot-expert cache (elastic slots), second-GPU pool (XTIER_GPU2_SLOTS), NVMe cold pool (XTIER_COLD=1)
├── planner/   Auto-layout planner from host probes & routing profiles (docs/planner.md)
├── engine/    CPU engine Python bindings & pinned memory (C++ sources in csrc/)
├── packs/     Model packs: inkling2 / hy4_flash / deepseek_v4 / qwen4_exp / glm5_next / minimax_m3 / speculative
├── kvstore/   Generic multi-drive NVMe L2 KV offload (O_DIRECT + io_uring, off by default, model-agnostic)
├── tables/    NVMe-backed large embedding tables (Engram / PLE) with CUDA-graph row cache
└── console/   Stdlib-only web console for model launch, tuning & live telemetry
csrc/          AVX-512 / AVX2 CPU expert kernels, NUMA thread pool & mailbox
configs/       Per-(model × hardware) launch scripts and console cards (console.py)
tests/ tools/  Unit/regression tests, tiered release verification (tools/fast_verify.py), build & planner tools
bench/         Acceptance benchmarks (PPL, verbatim copy, agent_bench, context & concurrent PD speed)
```

## Quick start

See [Quick start](quickstart.en.md) for a full setup. With an existing SGLang environment:

```bash
git -C /path/to/sglang checkout 34cf0c427a      # tested upstream SGLang main (2026-12-28)
SGLANG_BUILD_RUST_EXTS=none pip install -e /path/to/sglang/python
tools/build_engine.sh /path/to/site-packages/nvidia/cu13
pip install --no-deps -e .
python tools/check_sglang.py --strict
python -m xtier.console --port 8080
```

## Supported models

| Model | Pack | Highlights |
|---|---|---|
| Inkling-2-Small (594B / 17B, multimodal) | `inkling2` | Runs on `main` (512K / 2-conc, 5-layer DSpark + 23-layer ViT): NVFP4 KV (6.75 GiB), 64K single-chunk prefill, lossless DSpark truncation, default Plan A+ (2% cold tail). [Report (ZH)](reports/2026-11-25-inkling2-small.md) |
| Hunyuan-4-Flash NVFP4 | `hy4_flash` | Runs on `main` (1M context / 4-conc, native 5-layer DFly2): hybrid SWA+DSA NVFP4 KV (7.95 GB), FP8 IndexPool, NVMe Engram; zero-pack-change benefits from `v0.2.7` `c=4 PD` core, 0/4 copy errors |
| DeepSeek V4.1 Flash 1214 / 1017 | `deepseek_v4` | Runs on `main` (**1M single-session** / 4-conc, 1M KV pool, DSpark + Recall): supports **1214** & 1017, NVMe Engram, default **64K / 46-slot + dynamic 24K concurrent chunking + `CPU-Share=auto(≤8K)`**, 520K cold prefill **9,845 tok/s**, `decode c=1` **189.2 tok/s**, 950K decode **118.7 tok/s** zero OOM |
| Qwen3.8 Flash Next | `qwen4_exp` | Runs on `main` (512K, MTP): NVFP4 KV + auto planner layout, NVMe PLE, production-grade accuracy |
| GLM-5.3 Flash | `glm5_next` | Runs on `main` (512K, EAGLE): FP8 dense layers, hot-vocab rejection sampling, elastic slots (+22% decode) |
| MiniMax-M3.1-Flash | `minimax_m3` | **Paused** (2026-10-26, SGLang PR #45925 branch) |

## Supported GPUs & multi-GPU

Full verification matrix: [support.md](support.md) (in Chinese).

| GPU / Mode | Status |
|---|---|
| Blackwell (SM120) | Primary dev/benchmark platform (RTX PRO 5000 72 GB); RTX PRO 6000 96 GB verified on Qwen3.8 |
| Ada / RTX 40 & L4 / L20 (SM89) | Supported: RTX 4090 & L4 verified on Qwen3.8 ([config](../configs/qwen38-rtx4090-3090/README.md)); community `2×L20 TP=2` DeepSeek config ([config](../configs/ds41-l20-tp2/README.md)) |
| Ampere / RTX 30 & A100 (SM86 / SM80) | Supported: RTX 3090 & A100 40 GB verified on Qwen3.8 (bit-exact software FP8 decode) |
| Dual-GPU `TP=2` | No P2P/NVLink needed (NCCL fallback); 2× RTX 3090 +42–48% on Qwen3.8 ([report](reports/2026-10-30-tp.md)); DeepSeek V4.1 `Layer-Major TP=2` & presets ([2×PRO 5000](../configs/ds41-pro5000-tp2/README.md) · [2×PRO 6000](../configs/ds41-pro6000-tp2/README.md) · [2×L20](../configs/ds41-l20-tp2/README.md)) |
| Second-GPU hot pool (`XTIER_GPU2_SLOTS=auto`) | Offloads hot experts to a slower second GPU (`TP=1`), +28–40% in 24+16 GB emulation ([report](reports/2026-10-31-second-gpu-pool.md)) |

## Test machine hardware

All benchmarks and regressions below were measured on this single-node host:

| Component | Specification |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell (SM120, 73,415 MiB, PCIe 5.0 ×16) |
| CPU | 2× AMD EPYC 9334 (64 cores / 128 threads total, Zen 4, AVX-512 BF16, 8-NUMA NPS4) |
| Memory | 384 GiB DDR5 (24-channel, 377 GiB usable) |
| Storage | 4× Samsung 9100 PRO 1 TB (PCIe 5.0 NVMe, cold/model pool) · 2× Optane P5800X 400 GB U.2 (embedding tables) · 1× 990 PRO 1 TB |
| OS & Stack | Ubuntu 24.04.4 LTS (Linux 7.0) · NVIDIA 595.112.13 · CUDA 13.0 · PyTorch 2.15.0 · Triton 3.9.0 · FlashInfer 0.7.8 · SGLang main `34cf0c427a` |

## Speed

Measured in `tok/s`. Baseline = console "packs off" (upstream SGLang + XTier hybrid backend + required bring-up fixes, **not stock SGLang**). Full methodology & accuracy: [benchmarks.md](benchmarks.md).

### Inkling-2-Small (594B / 17B, multimodal)

512K context / 2 concurrent requests (40 NVFP4 + 8 MXFP8 MoE, 5-layer DSpark + 23-layer ViT), SGLang `4ce41378f9`:

| Mode | Decode bs=1 | Decode bs=2 agg | 64K cold prefill | 256K cold prefill | 500K cold prefill | 500K cached decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + packs (default)** | **74.7** (r0 81.7) | **81.1** (steady 89.8) | **3,986** | **2,514** | **1,627** | **56.0** |
| Baseline (packs off) | 47.9 | ~43 | 1,591 | 1,217 | OOM | OOM |

Packs vs baseline: **2.41× / 2.07×** faster 64K / 256K prefill, **+56% / +89%** faster `bs=1` / `bs=2` decode, and NVFP4 KV (6.75 GiB) unlocks 500K. With Universal Recall enabled, warm round-2 `agent_bench` long replies reach **73.6 tok/s** (`54.0 ms/step`, accept 4.93 / `74.8 tok/s` at 384K, `3,793` Recall tokens landed; prior 2-round mean 66.2 tok/s). Accuracy: 13-seg `ΔNLL +0.00423` / `KL 0.00938`, copy `0/8`, 256K/500K needles `5/5`. Plan A+/B2 & trace anatomy: [report](reports/2026-11-25-inkling2-small.md) (ZH).

### Hunyuan-4-Flash NVFP4

1M KV pool / 1M context / 4-conc (hybrid SWA+DSA NVFP4 KV 7.95 GB + native 5-layer DFly2), SGLang `4ce41378f9`:

| Mode | Decode bs=1 | Decode bs=4 agg | 100K needle prefill | 4×128K prefill | 876K–950K prefill | Long cached decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + packs + DFly2 (default)** | **94.0** (mean 89.8, steady 124–152) | **194.4** (steady 225.5) | 3,630 (PASS) | 3,565 | 3,454 (876K) | **87.5–110.8** (876K) |
| Baseline (FP8 KV, BF16 dense) | 55–56 | 148–162 | 3,657 (PASS) | — | 3,084 (950K) | 43.8 (950K) |

In-graph DFly2 Universal Recall (`908` tokens landed), copy `0/4` (299–306 tok/s at conc=2), 100% lossless PPL, 0 OOM retries at 876K. With zero model-pack changes in `v0.2.7`, the model-agnostic `c=4 PD` core accelerates `3D`-concurrent `32K` cached `+128` 8-request burst drain from **`19.64 → 5.53 s` (`3.55×`)**, raises `2D+2P` rolling background decode from **`50.8 → 68.7 tok/s` (`+35.2%`)**, and cuts max stall from **`10.77 → 4.83 s` (`-55.2%`)**.

### DeepSeek V4.1 Flash 1214 / 1017

[agent_bench.py](../bench/agent_bench.py) 64K→500K coding agent & **`v0.2.7` `c=4` concurrent PD** benchmarks (SGLang `34cf0c427a` with **`DeepSeek-V4.1-Flash-1214`**, console default **1M single-session**, **`64K single-chunk / 46 base hot slots`** [dynamically capped to `24K` while decode streams are active, elastic up to `58–68` slots, **`CPU-Share=auto(≤8K)`** + `HYBRID_PREFILL_MAX=1536`] + `Mxfp4Scale2b` double-buffered pinned prefill ring + SM100+ full-rank NVFP4 draft LM head + L0..L19 `8192`-tok sub-chunked layer-major prefill + 4-Ring `io_uring` Engram + decoupled `gamma=5 / stride=12` superblock speculation & strict `TVD=0` `stochastic_sam`):

| DSpark | Workload | Cold prefill 64K / 128K | Cold prefill 500K | Decode (all / range) | Acceptance | Per step |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + packs (1214 · 1M · v0.2.7)** | `decode_speed` (1,500 tok) | — | — | `c=1` **`189.2`** · `c=2` **`144.7`** · `c=4` **`185.3`** | — | — |
| **XTier + packs (1214 · 1M · v0.2.7)** | `c=4` PD suite | `64K c=1` **`7,819`** | — | Pure `c=4` **`214.9`** (max stall **`144 ms`**); `3D+1P 64K` stall **`-61.0%`** | — | — |
| **XTier + packs (1214 · 1M · v0.2.5)** | `agent_bench` (77 reqs) | **5,224*** / **8,753** | **8,885** | **`186.6`** (med **`269.6`**; `128k-write` / `500K` **`197.9 / 337.1`**, peak **`418.5`**) | **5.38** | `28.7 ms` (500K **`23.6 ms`**) |
| **XTier + packs (1214 · 5-dom `c=1`, v0.2.3 baseline)** | 2-round mean | — | — | **`138.2`** (R2 **`139.6`**; story **`101.5`** / JSON **`217.7`**) | 1.9–5.5 | — |
| Baseline (packs off, 1017) | 1 | 3,318 | 3,627 | — / 65.5 | 3.25 | 50.9 ms |

- **Long-context & 1M single-session (`context_speed.py`, 1214 `v0.2.7` + `100 GiB` NVMe KV)**: 64K cold prefill **`7,317 tok/s`** / decode **`123.3 tok/s`** (`25.20 ms/step`, repeat TTFT `0.86 s`); 520K cold prefill **`9,845 tok/s`** / decode **`112.9 tok/s`** (`25.35 ms/step`, repeat TTFT `1.64 s`); **950K single-session (1M window) PASS** — NVMe L2 KV 520K reload + extend **`17,050 tok/s`**, decode **`118.7 tok/s`** (**`+10.4%`** vs `v0.2.6`, `25.64 ms/step`, repeat TTFT `2.47 s`, 0 OOM).
- **`c=4` concurrent PD anti-interference ([c4_pd_interference_bench.py](../bench/c4_pd_interference_bench.py), `v0.2.7` vs `v0.2.6`)**: pure `c=4` decode **`189.2 → 214.9 tok/s` (`+13.6%`)**, max inter-chunk gap **`657.6 → 144.4 ms` (`-78.0%`)**; `32K` cached `+128` 8-burst tail TTFT **`27.74 → 6.94 s` (`4.00×`)**; `3D+1P` `2048` TTFT **`3,038 → 1,707 ms` (`-43.8%`)**, `4096` **`3,286 → 2,237 ms` (`-31.9%`)**; `3D+1P 64K` background max stall **`8,118 → 3,165 ms` (`-61.0%`)** while `1P TTFT` also drops **`13.46 → 13.15 s`**; 10-min `real_agent_gate.py` **`63/63` PASS** (mid P90 TTFT **`2.399 → 1.931 s`**, prefix hit `99.78%`, post-image retention `99.94%`, `<2K` elastic churn `4.3%`).
- **Strictly lossless accuracy & reliability (`v0.2.7` full suite)**: greedy `c=1/c=2/c=4` copy ALL **`0/8`**, 13-seg `6×4096` PPL **`1.20832`** (vs `v0.2.6` `1.20934`), `abuse_test` **`44/44` PASS** (post-abuse copy `0/8`), multimodal Recall **`6/6` PASS**, `2^31` & `2^32` seq wrap **`0/8`**, **SM86 whole-model emulation** (with `v0.2.7` PD flags) `c=1/c=2` copy ALL **`0/8`**. See [v0.2.7 report (ZH)](reports/2027-01-02-v0.2.7-c4-pd-and-tp2.md), [v0.2.6 report (ZH)](reports/2026-12-28-v0.2.6-sglang-34cf0c4.md) & [v0.2.5 report (ZH)](reports/2026-12-23-v0.2.5-ds41-lossless-speedup.md).

### Qwen3.8 Flash Next

| MTP | Round | Cold prefill 64K | Cold prefill 500K | Decode (long replies) | Acceptance | Per step |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + packs** | 1 | 5,715 | 5,170 | 181.7 | 2.57 | 14.2 ms |
|  | 2 | 5,610 | 5,150 | 207.2 | 2.68 | 13.0 ms |
| Baseline (packs off) | 1 | 5,319 | 4,078 | 139.5 | 2.13 | 15.2 ms |

Packs vs baseline: 11% faster per step, 6% / 27% faster cold prefill (NVFP4 KV + auto planner, 0 copy errors). With `v0.1.14` Universal Recall enabled, same-build A/B gains **+5.1–7.4%** and 2026-11-28 `agent_bench` round-1 long replies rise to **194.2 tok/s** (`13.1 ms/step`, 384K edit steps up to `213–242 tok/s`, `4,078` Recall tokens landed).

### GLM-5.3 Flash

| EAGLE | Round | Cold prefill 64K | Cold prefill 500K | Decode (long replies) | Acceptance | Per step |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + packs** | 1 | 2,416 | 2,505 | **96.9** | 2.52 | **26.0 ms** |
|  | 2 | 2,533 | 2,507 | **102.9** | **2.91** | 28.3 ms |
| Baseline (packs off) | 1 | 2,663 | 2,518 | 76.8 | 2.61 | 34.4 ms |

Packs vs baseline (2026-11-28 `v0.1.14` on SGLang `4ce41378f9`, Universal Recall + lossless EAGLE rejection sampling): 2-round long replies cross 100 tok/s at **101.0 tok/s** (accept `2.78`, **+31.5%** over baseline, 20–24% faster per step), all 116 requests **105.5 tok/s** (accept `2.94`, tool calls `149–241 tok/s`), FP8 dense + elastic slots, 0 copy errors.

### MiniMax-M3.1-Flash (paused)

SGLang M3.1 branch (PR #45925), 64K session: 51.7 vs 46.1 tok/s (55.4 vs 84.1 ms/step, 34% faster); [report](reports/2026-10-24-minimax-512k.md).

## Cold experts on NVMe & minimal run

When host DRAM cannot fit all experts, `XTIER_COLD=1` offloads the coldest tail to NVMe ([design](design-cold-experts.md)), with single-copy checkpoint punching (`tools/cold_punch.py`), unequal drive weighting (`XTIER_COLD_UNITS`), and optional route tail skip (`XTIER_TAIL_SKIP`).

- **4× PCIe 5.0 NVMe (DeepSeek 64K)**: 10% / 20% / 30% / 50% cold yields `135 (−5%)` / `124 (−13%)` / `112 (−21%)` / `80 (−44%) tok/s`; [report](reports/2026-11-01-cold-pcie5.md).
- **Minimal run (32 GB VRAM + 128 GB RAM emulated, 70% cold)**: DeepSeek 32K–128K prefill `1,155–1,186 tok/s`, decode `28.1–32.7 tok/s`; [report](reports/2026-10-27-ds41-minimal.md).

## NVMe L2 KV Cache Offload (Off by Default, Opt-in)

When multi-session switching or concurrency overflows the GPU KV pool, XTier supports generic multi-drive NVMe L2 KV offloading (`XTIER_KV_OFFLOAD=1`), asynchronously writing evicted KV pages via `O_DIRECT + io_uring` (`libxtier_kvstore.so`, bypassing OS page cache) and reloading them directly on return without cold prefill. **Off by default** (`XTIER_KV_OFFLOAD=0`: zero hooks, zero overhead, no pool dependency); opt in via the web console (`100 GiB = 4×25 GiB` / `200 GiB = 4×50 GiB`) or env vars `XTIER_KV_OFFLOAD=1`, `XTIER_KV_PATHS=...`, `XTIER_KV_SIZE_GIB=<100|200>` (building `libxtier_kvstore.so` needs `liburing-dev`; `tools/build_engine.sh` skips it automatically if absent).

- **Model-agnostic & zero SGLang patches**: attaches via upstream SGLang HiCache `buffer_only` dynamic storage backend; zero model-name branches in `csrc/kvstore/` and `xtier/kvstore/`.
- **4× Samsung 9100 PRO PCIe 5.0 microbench (200 GiB ring)**: **28.19 GB/s** write, **40.28 GB/s** read, **35.79 GB/s** E2E NVMe→Pinned→GPU (`bounce=0`, `Dirty ≈ 0`).
- **4-model E2E eviction→reload (`KV_POOL=64K`, `copy_test 0/8`)**: DS4.1 **99.2–99.4%** hit (**9.3–10.4×** TTFT), GLM-5.3 **99.5–99.6%** (**17–21×**), Hy4-Flash **99.8–99.9%** (**13–32×**, `11.37 GB/s` zero-copy), Qwen3.8 **99.9–100%** (**9.0–20.9×**, `11.39 GB/s` zero-copy).
- **DS4.1 production `1M KV pool + 100 GiB NVMe` live `dsh` validation** (`5.20 GiB` pinned staging): 370K session evicted by 1.5M traffic reloaded in **`4.86s` vs `49.73s` cold** (`<0.9s` server TTFT, **364,032 tokens 100% from NVMe**, `99.94%` hit); native `read_image` multimodal + same-text different-image anti-collision (**99.6%** hit, zero cross-bleed) and real `dsh` auto-compaction (**98.2%** post-compaction NVMe reload) all passed with 0 errors (`puts=83,481 / hits=13,752 / misses=0`). [Report (ZH)](reports/2026-11-26-nvme-kv-offload.md).

## Recent changes

- **2027-01-02 (v0.2.7)**: **model-agnostic `c=4` concurrent PD interference mitigation, `DeepSeek V4.1` mid-band cliff removal, `Layer-Major TP=2` dual `All-Reduce` + dual RTX PRO 5000 preset, and community PR `#28/#29/#30/#31` hardening** (keeps upstream SGLang `34cf0c427a` with zero dependency changes and zero SGLang patches): (1) **Model-agnostic concurrent PD core**: `xtier/platform.py` scales `--prefill-decode-interval` via deterministic workload-proportional affine duty cycling (`XTIER_PROPORTIONAL_INTERLEAVE=1`, `XTIER_INTERLEAVE_BASE_FRAC=0.09`, geometric-mean reference chunk) and dynamically caps chunk size when decode is active (`XTIER_CONCURRENT_CHUNK_SIZE=auto`, leaving solo `c=1` untouched) while hooking `ForwardBatch.init_new` & `Scheduler.on_idle`; `xtier/backend/prefill.py` moves residency + empty-chunk filtering ahead of DMA priming in `_run_fp4` / `_run_mxfp8`, adds race-free `step % 2` double-buffered empty-chunk skipping to `<SM90` `_run_overlap`, and adds band-gated `XTIER_PREFILL_CPU_SHARE=auto` (`<=8192` shared, `>8192` GPU-only, `TP>=2` static cost); `xtier/prebuild.py` & `xtier/cache/prefill.py` prewarm Triton kernels at startup to eliminate serving-time JIT warnings; `xtier/cache/elastic.py` extends `SMALL>=4096`, `<=8K` conservative prior, and non-draft `recent_pred[-32:]` p75 floor to eliminate 100K+ small-turn slot churn; `csrc/mailbox/mailbox.cpp` + `xtier/cache/pool.py` add deterministic `busy_decode` W-TinyLFU protection and deferred final-chunk `record_prompt`; `xtier/console/core.py` adds 3-state `share_option('auto')`. (2) **`DeepSeek V4.1` & `TP=2`**: `mhc_sm120.py` adds 4-point startup Sinkhorn prewarm; `layer_major_prefill.py` lowers `min_tokens` to `12288` and enables `TP>1` dual `All-Reduce` across sharded and replicated shared-expert paths; `ds41` defaults switch to `HYBRID_PREFILL_MAX=1536` + `cpushare=auto(≤8K)`; adds [configs/ds41-pro5000-tp2/](../configs/ds41-pro5000-tp2/README.md), `bench/c4_pd_interference_bench.py`, and `tests/{pd_general_check,ds_layer_major_tp_check}.py`. Live results: zero-pack-change `hy4flash` `Exp-0b +128` 8-burst `3.55×`, `Exp-5 W0+W1 +35.2%`, max stall `-55.2%`; `DS4.1-1214` pure `c=4` decode **`214.9 tok/s`** (`+13.6%`, max gap **`144 ms`** `-78.0%`), `Exp-0b +128` **`4.00×`**, `3D+1P 2K` TTFT **`-43.8%`**, `64K` 3D max stall **`-61.0%`**, `decode_speed c=1/c=4` **`189.2 / 185.3`**, `context_speed` 64K/520K/950K decode **`123.3 / 112.9 / 118.7 tok/s`** (0 OOM), 13-seg PPL **`1.20832`**, 10-min `real_agent_gate` **`63/63` PASS** (mid P90 TTFT **`1.931 s`**, `<2K` elastic churn `4.3%`). Verified across full Tier 0–3 (5-arch `check_sglang --strict` 0 drift, ASan/TSan 0 reports, dual-rank `ds_layer_major_tp_check` `0.00e+00` & `tp_check --tp 2` `1.10e-07`, `hy4flash/qwen38/glm53` Tier 2 `6/6`, `DS4.1` & `GLM-5.3` Tier 3, `SM86 c=1/c=2` emulation `0/8`) and clean checkout rehearsal. [Report (ZH)](reports/2027-01-02-v0.2.7-c4-pd-and-tp2.md)
- **2026-12-28 (v0.2.6)**: **tracks upstream SGLang main `34cf0c427a` (+737 commits) & `flashinfer-python==0.7.8`** (zero SGLang patches; `torch 2.15.0` / `triton 3.9.0` & all other deps unchanged): (1) **KV pool configurator & HiCache paths** (`kvstore/bridge.py`, `hy4_flash/kv_fp4.py`, `inkling2/kv_fp4.py`): follows `#62145/#62147/#61465` to `tree_cache_builder`, `hicache_draft_plan`, and `kv_cache_configurator.{pool_sizing,sizing_helpers}`; (2) **Hy4-Flash `IndexPoolRing` & retired DFly2 workarounds** (`hy4_flash/{swa,dfly,__init__}.py`): adapts `#61433` by injecting `indexpool_layer_ids`/`indexpool_mrope`/`max_running_requests` into hybrid `SWAKVPool` and forwarding all 3 ring accessors, while retiring upstream-fixed `_reject_hyv4_hook` / `sampling_params_pool` hooks (`#61216`) and capturing `_tp_sync.sync` outputs; (3) **FA4 beta43 / QSA / Engram** (`elastic.py`, `inkling2/*`, `qsa_prefill.py`, `deepseek_v4/__init__.py`): migrates to `flash_attn.cute_legacy.interface` (`#58529`), aligns QSA prefill logits width via `qsa_logits_width(keys)` for 4-float ragged top-k v2 (`#58151`), sets `EngramEmbedding.layer_id` (`#61368`), and refreshes 171 5-arch fingerprints in `tools/hook_sources.json`. Verified across Tier 0 (5-arch `check_sglang --strict` 0 drift), Tier 1 (57+25 checks), Tier 2 (`hy4flash` `91.2/150.0` / `qwen38` `118.8/273.3` / `glm53` `77.0/103.7`, all `6/6` incl. Multimodal Recall), full `DS4.1-1214` 1M Tier 3 (`c=1/2/4` copy `0/8`, 13-seg PPL **`1.20934`**, `context_speed` 64K/520K/950K decode **`107.8/109.4/107.5 tok/s`** [`25.64 ms/step`, 0 OOM], **10-min `real_agent_gate.py` 61/61 PASS** [prefix hit `99.90%`, post-image retention `99.98%`, mid P90 TTFT `2.399 s`], multimodal `6/6` + 4×JPEG `4/4`, `abuse_test 44/44` + recovery `0/8`, `2^31`/`2^32` wrap `0/8`, SM86 emulation `0/8`), `GLM-5.3` Tier 3 core (`copy c=1/2 0/8`, 13-seg PPL `1.38706`, 520K `89.6 tok/s`, `abuse 44/44`, `2^31` wrap `0/8`), and clean checkout rehearsal. [Report (ZH)](reports/2026-12-28-v0.2.6-sglang-34cf0c4.md)
- **2026-12-23 (v0.2.5)**: **DS4.1-1214 end-to-end strictly lossless (`TVD = 0`) speedup & model-agnostic core upgrades** (SGLang `a0867fb934`, zero SGLang patches, DeepInfer-aligned accuracy): (1) **Model-agnostic CPU/prefill/IO core**: `csrc/engine/engine.cpp` adds MXFP4 2-bit delta scale compression `Mxfp4Scale2b` (`XTIER_MXFP4_S2B=1`, fixed 80-block stride + lossless `0xFF` exception side-table, dual AVX-512 VBMI + AVX2 `0-ULP` paths) paired with a fixed `2×405 MiB` double-buffered pinned async scale staging ring in `xtier/backend/prefill.py` (`VmLck=6.28 GiB`, cutting end-of-run DS4.1 host RSS by **`-43.4 GiB`** with `0 kB` swap); SM100+ full-rank **W4A16 NVFP4 (4/6-MSE) draft LM head** (`355.1 MiB` `-44%`, `1.82×` at `M=5`); **4-Ring `io_uring READ_FIXED`** (`1.81×` vs `pread`) and non-blocking zero-sync Draft-Time Engram prefetch in `csrc/tables/rows.cpp`; (2) **L0..L19 sub-chunked 64K layer-major prefill & decoupled superblock speculation**: `layer_major_prefill.py` runs `8192`-token sub-chunks with fused in-place mHC + sub-chunk MXFP8 prequantization, switching the DS4.1 default to **`64K single-chunk / 46 base hot slots`** (`+9` permanent slots over `v0.2.4`, elastic up to `58` on decode, `CPU-Share` default off); `dspark_superblock.py` decouples **`draft_gamma=5` vs `verify_stride=12`** (compact graph buckets `[6, 12, 18, 24]`) so Recall suffix superblocks verify up to 11 tokens in one pass with strict `TVD=0` `stochastic_sam` on `T>0`; opt-in lossless SM120 DSA cert pruning (`XTIER_DS_CERT_PRUNE=1`). Live `DS4.1-1214` 1M + `100G` NVMe KV vs `v0.2.4` on the same machine: boot **`154.4 s`** (`-50%`), `decode_speed c=1` **`188.3 tok/s`** (**`+19.7%`**), `agent_bench` **`186.6 tok/s`** (**`+11.2%`**, med **`269.6`**, `500K` **`337.1`** peak `418.5`, cached TTFT **`1.38 s`** `-42%`, 64K cold prefill **`+38.9%`**), `context_speed` `64K` **`7,576`** (`+11.0%`) / `520K` **`9,933`** / `950K` decode **`104.5 tok/s`** (**`+14.8%`**, 0 OOM), 13-seg PPL **`1.20924`** (`ΔNLL=-0.00010`). Verified across Tier 0–3 (incl. `hy4flash/qwen38/glm53` 3/3 multimodal `6/6`, `abuse_test 44/44`, `2^31`/`2^32` wrap, SM86 emulation `163.3 s` `0/8`), C++ Sanitizers, and clean checkout rehearsal (`build_engine.sh 35.7 s`, cold-JIT boot `476.8 s`, `copy_test 0/8`, `0` fatals). [Report (ZH)](reports/2026-12-23-v0.2.5-ds41-lossless-speedup.md)
- **2026-12-21 (v0.2.4)**: **tracks upstream SGLang main `a0867fb934`** (502 commits after `22cc4c02cb`, zero third-party Python dependency changes, zero SGLang patches): (1) **`EngramEmbedding` `weight_dtype` adaptation** (`xtier/packs/deepseek_v4/__init__.py`): accepts upstream `weight_dtype=torch.float8_e4m3fn` while rejecting MXFP4/INT8 tables on NVMe row store; (2) **QSA NVFP4 KV compatibility & SM120 prefill boost** (`xtier/packs/qwen4_exp/qsa_fp4.py`): `pack_qsa_prefill_kv` and `extraction` accept upstream `k_scales / v_scales` (`fp4_e4m3_block16` passthrough) while keeping in-register dequantization for production `nvfp4` KV and picking up upstream `sparse_gqa_prefill_sm120` on fresh prefills (Qwen3.8 64K needle prefill **`4,289 tok/s`**); (3) **`< SM89` (RTX 30) DSv4 FP4 fake-quant software E4M3 rebuild** (`xtier/packs/deepseek_v4/fake_quant_fp8.py`): rebuilds extracted `fp4_compressed_kv.fp4_quant_blocks` with bit-exact software `e4m3_bits / e4m3_f32` and refreshes `rope_tail_fake_quant_fp4_row`; refreshes 164 5-arch fingerprints in `tools/hook_sources.json`. Verified across Tier 0 (5-arch `check_sglang --strict` 0 drift), Tier 1 (44+23 checks incl. `ds_fp8_soft_check` & `tp_check`), Tier 2 (`hy4flash` / `qwen38` 6/6 incl. Multimodal Recall `6/6` & `0/4` copy), full `DS4.1-1214` 1M Tier 3 (`c=1/2/4` copy `0/8`, 13-seg PPL `1.20934`, 520K cold prefill `9,754 tok/s`, 950K single-session 0 OOM, `agent_bench` `167.8 tok/s` [med `238.7`], multimodal Recall `6/6` + 4-way JPEG `4/4`, 1M `abuse_test 44/44` + post-abuse `0/8`, `2^31`/`2^32` wrap `0/8`, SM86 whole-model emulation `0/8`), and clean checkout rehearsal. [Report (ZH)](reports/2026-12-21-v0.2.4-sglang-a0867fb.md)
- **2026-12-18 (v0.2.3)**: **pre-pack `compact bs>=2` GPU truncation, PAV monotone cost table & live multimodal Recall release gate (`DS4.1-1214` `decode_speed c=2/c=4` `+19.1% / +15.0%`, `mixed_c4` `+28.9%`, 5-domain `c=1` `138.2 tok/s`, 950K step time `-7.4%` to `25.67 ms`)**, zero SGLang patches: (1) **pre-pack `compact bs>=2` low-confidence draft truncation** (`xtier/packs/speculative/dspark_truncate.py`): clamps low-confidence tail drafts before packing via `RaggedVerifyLayout.from_verify_lens_device` (zero CPU sync, TP-synced, `_scatter`-offset safe), turning dropped drafts into MoE-skipped padding rows across all 40 layers, and removes the now counterproductive `--speculative-dspark-align-verify-tokens-to-graph-tier` from `configs/ds41-pro5000-nps4/run-ds-xtier.sh`; (2) **PAV non-decreasing `sps-table.json` smoothing** (`tools/sps_profile.py` + `configs/ds41-pro5000-nps4/sps-table.json`): eliminates negative-slope noise across verify tiers; (3) **live multimodal Recall release gate** (`bench/multimodal_recall_test.py` + `tools/fast_verify.py` Tier 2 `[6/6]` + `docs/release-checklist.md`): covers exact image-boundary greedy match, 3-image sampled path, image-tail prompt, 3-turn dialogue, and concurrent mixed streaming. Verified across Tier 0 (SM120/SM86/SM100 `check_sglang --strict` 0 drift), Tier 1 (41/41 incl. `recall_universal_check` & `dspark_truncate_compact_check`), Tier 2 (`hy4flash` / `qwen38` / `glm53` 3/3 all `6/6` incl. Multimodal Recall), and full `DS4.1-1214` 1M release verification (multimodal full `6/6` + 4-way large-image stress `8/8`, greedy `c=1/2/4` copy `0/8`, sampled `t=0.6` `0/4`, 13-seg PPL `1.20895`, `abuse_test 44/44` + post-abuse copy `0/4`, `2^32` wrap copy `0/4` + multimodal `6/6`, full README bench suite, 0 fatals).

Earlier releases and full technical notes: [docs/changelog.md](docs/changelog.md) (ZH).

## License

Apache-2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE).
