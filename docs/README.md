# XTier 文档目录

第一次用 XTier：先看[支持情况](support.md)确认能不能跑，再照[快速开始](quickstart.md)跑通第一次请求。遇到问题先看[常见问题](faq.md)。

English: [README](README.en.md) · [Quick start](quickstart.en.md)

## 我想……

| 想做什么 | 看这里 |
|---|---|
| 确认我的模型和显卡能不能跑 | [支持情况](support.md)（实际验证过什么） |
| 从空机器跑通第一次请求 | [快速开始](quickstart.md) |
| 用网页选模型、调参数 | [启动台](console.md) |
| 解决启动报错、内存或显存不够、速度不对 | [常见问题](faq.md) |
| 跑内存放不下的大模型 | [冷专家卸载到硬盘](../README.md#冷专家卸载到硬盘)、[大模型只存一份](../README.md#大模型只存一份) |
| 用两张卡 | [多卡](../README.md#多卡张量并行)、[快卡带慢卡](../README.md#异构卡快卡带慢卡第二张卡纯当热专家池) |
| 看能跑多快 | [测速](../README.md#测速)、[测速细节](benchmarks.md) |
| 看每个版本改了什么 | [版本更新](changelog.md) |

## 安装

| 内容 | 文档 |
|---|---|
| 从空机器到第一次请求：环境、模型准备、启动命令、测试请求 | [快速开始](quickstart.md)（[English](quickstart.en.md)） |
| 已经有 SGLang 环境 | [快速上手](../README.md#快速上手) |
| 测试过的版本：SGLang、Python、PyTorch、驱动、模型 | [支持情况](support.md#v027-的测试环境)、[constraints.txt](../constraints.txt) |
| 不加载模型，核对 SGLang 和 XTier 对得上 | `python tools/check_sglang.py --strict` |
| 单卡 24 GB（RTX 4090 / 3090）和约 120 GB 内存，比如租用的云主机 | [Qwen3.8 配置](../configs/qwen38-rtx4090-3090/README.md) |
| Zen2 + 双卡（已准备，还没有在这类机器上跑过） | [部署说明](deploy-zen2-dual-gpu.md) |

## 配置

**启动参数有三个入口**：启动台（最简单）、`configs/` 里的启动脚本、环境变量。`configs/` 大多数脚本里的路径是测试机的，用之前要改成自己的（见[常见问题](faq.md#启动脚本说路径不存在)）。

| 内容 | 文档 |
|---|---|
| 启动台：网页上选模型和参数、看加载进度和速度、加新模型 | [启动台](console.md) |
| 全部 `XTIER_*` 开关和默认值 | [xtier/config.py](../xtier/config.py) 开头的说明；功能各自的开关在对应模块开头（如 [cache/cold.py](../xtier/cache/cold.py)、[backend/direct.py](../xtier/backend/direct.py)） |
| 每层放几个热专家、自动规划 | [规划器](planner.md) |
| 冷专家池：盘的要求、池子大小、只存一份的流程、按盘速分段、尾部跳过 | [冷专家设计](design-cold-experts.md) |
| 大嵌入表（DeepSeek Engram、Qwen PLE）的行放 NVMe | [大嵌入表设计](design-tables-nvme.md) |

**现成的启动配置**（[configs/](../configs/)）：

| 目录 | 模型和硬件 | 说明 |
|---|---|---|
| [inkling2-small-pro5000-nps4](../configs/inkling2-small-pro5000-nps4/) | Inkling-2-Small，RTX PRO 5000 72GB + 2× EPYC 9334 | 默认方案 A+（2% 冷尾，64K 单块）与方案 B2（`cold=off`） |
| [hy4-flash-pro5000-nps4](../configs/hy4-flash-pro5000-nps4/) | Hunyuan-4-Flash NVFP4，RTX PRO 5000 72GB + 2× EPYC 9334 | 1M 上下文 + 原生 DFly2 投机解码 |
| [ds41-pro5000-nps4](../configs/ds41-pro5000-nps4/) | DeepSeek V4.1 Flash 1214 / 1017，RTX PRO 5000 72GB + 2× EPYC 9334 | 测速用的单卡 1M 配置 |
| [ds41-pro5000-tp2](../configs/ds41-pro5000-tp2/README.md) | DeepSeek V4.1 Flash 1214 / 1017，2× RTX PRO 5000 72GB（SM120）TP=2 | 104→136 弹性热槽 + NVMe Engram + Layer-Major TP=2（双进程单测已过，待实体双卡实测） |
| [ds41-pro6000-tp2](../configs/ds41-pro6000-tp2/README.md) | DeepSeek V4.1 Flash 1017，2× RTX PRO 6000 96GB（SM120）TP=2 | 社区实测双卡 96GB 1M/2M 池配置（#27） |
| [ds41-l20-tp2](../configs/ds41-l20-tp2/README.md) | DeepSeek V4.1 Flash 1214 / 1017，2× NVIDIA L20 48GB（SM89）TP=2 | 社区实测双卡 SM89 配置，支持 1M RoPE 扩展（#18 / #31） |
| [ds41-mini-5090sim](../configs/ds41-mini-5090sim/) | 同上，模拟 32 GB 显存 + 128 GB 内存 | [最小化运行](../README.md#最小化运行32-gb-显存--128-gb-内存跑-deepseek-v41-flash-1017) |
| [glm53-pro5000-nps4](../configs/glm53-pro5000-nps4/README.md) | GLM-5.3 Flash，RTX PRO 5000 | 测速用的配置 |
| [glm53-2x5070ti-zen2](../configs/glm53-2x5070ti-zen2/README.md) | GLM-5.3 Flash，2× RTX 5070 Ti + 2× EPYC 7642 | 已准备，还没有在这类机器上跑过 |
| [qwen38-pro5000-nps4](../configs/qwen38-pro5000-nps4/README.md) | Qwen3.8 Flash Next，RTX PRO 5000 | 测速用的配置 |
| [qwen38-rtx4090-3090](../configs/qwen38-rtx4090-3090/README.md) | Qwen3.8 Flash Next，1–2 张 RTX 4090 / 3090 | 路径和选项都走环境变量，改起来最省事 |
| [minimax-m31-pro5000-nps4](../configs/minimax-m31-pro5000-nps4/) | MiniMax-M3.1-Flash，RTX PRO 5000 | 暂停开发 |

**常用工具**（[tools/](../tools/)）：

| 工具 | 做什么 |
|---|---|
| [check_sglang.py](../tools/check_sglang.py) | 不加载模型，核对 SGLang 提交、钩子、import、被钩函数的源码有没有变 |
| [build_engine.sh](../tools/build_engine.sh) | 编译 CPU 引擎和信箱库 |
| [mem_guard.sh](../tools/mem_guard.sh) | 可用内存太低时停掉服务（启动台默认带） |
| [low_cpu.sh](../tools/low_cpu.sh) | 模型在线时跑吃 CPU 的程序，不拖慢解码（[原因](faq.md#解码突然慢了十倍别的程序一停又恢复)） |
| [cold_punch.py](../tools/cold_punch.py) | 专家只留在冷存储，模型文件打洞释放空间，也能写回 |
| [cold_relayout.py](../tools/cold_relayout.py) | 冷存储换布局（换盘、分段、按盘速分配），逐条读回比对，旧存储不动 |
| [sps_profile.py](../tools/sps_profile.py) | 测 DSpark 变长验证（compact）要用的成本表 |
| [plan_probe.py](../tools/plan_probe.py)、[plan_trace.py](../tools/plan_trace.py)、[plan_auto.py](../tools/plan_auto.py)、[plan_calibrate.py](../tools/plan_calibrate.py) | 规划器：探测、路由档案、出方案、校准 |

## 常见问题

[常见问题](faq.md)按症状分类，日志里的原文可以直接搜：

- [安装和启动](faq.md#安装和启动)：SGLang 版本警告、钩子没生效、XTier 装钩子出错、第一次启动慢、每次都重新编译
- [内存和显存](faq.md#内存和显存)：服务被内存守护停掉、显存不够、模型比内存还大
- [冷专家和只存一份](faq.md#冷专家和只存一份)：选什么盘、启动台选项是灰的、打洞后启动报错、从别的目录启动被拦下
- [速度和精度](faq.md#速度和精度)：比测速表慢、别的程序一跑解码就慢十倍、解码停住又自己恢复、崩溃转储、温度 0 两次输出不一样

## 测试报告

**先看这三个**：[支持情况](support.md)（每个模型、显卡和多卡模式验证到什么程度）、[测速细节](benchmarks.md)（README 各速度表的测法、配置和原始数据）、[版本更新](changelog.md)（按时间列出所有改动）。

下面的报告按主题分类，每组按时间从新到旧。

**版本和升级**

| 报告 | 内容 |
|---|---|
| [2027-01-02 v0.2.7：c=4 并发 PD 抗互卡通用底座、DS4.1 中段提速与 Layer-Major TP=2](reports/2027-01-02-v0.2.7-c4-pd-and-tp2.md) | 零 SGLang 补丁（SGLang `34cf0c427a`）+ PR `#28/#29/#30/#31` 收口加固：模型无关 `c=4 PD` 抗互卡底座（比例仿射 `--prefill-decode-interval` + 几何均值分母、并发活跃解码动态缩块 `XTIER_CONCURRENT_CHUNK_SIZE`、`ForwardBatch.init_new` / `Scheduler.on_idle` 联动、非盲 `_run_fp4`/`_run_mxfp8` 驻留过滤与 `<SM90` `_run_overlap` `step % 2` 双缓冲空块跳过、频段门控 `XTIER_PREFILL_CPU_SHARE=auto`、启动期 Triton 预热清零运行期 JIT 告警、弹性热槽 `recent_pred[-32:]` p75 抗 100K+ 震荡、确定性 `busy_decode` W-TinyLFU 保护与跨块末块延迟 `record_prompt`）+ `DS4.1` 专项（`mhc_sm120` 4 点预热、`HYBRID_PREFILL_MAX=1536` + `cpushare=auto(≤8K)`、`Layer-Major` `TP>1` 双 `All-Reduce` 与 `configs/ds41-pro5000-tp2/`）；`hy4flash` 零改包 `Exp-0b` `3.55×`、`Exp-5` `W0+W1` `+35.2%`；`DS4.1-1214` `c=4` 纯解码 `214.9 tok/s`（最大卡顿 `144 ms`）、`Exp-0b` `4.00×`、`3D+1P` `2K` TTFT `-43.8%`、`64K` `3D` 冰封 `-61.0%`、`950K` 解码 `118.7 tok/s`、13 段 PPL `1.20832`、10 分钟 `real_agent_gate` `63/63`（中段 P90 `1.931 s`）；全量 Tier 0–3、ASan/TSan、SM86 `c=1/2` 与干净 checkout 演练全过 |
| [2026-12-28 跟进 SGLang 34cf0c4 与 FlashInfer 0.7.8（v0.2.6）](reports/2026-12-28-v0.2.6-sglang-34cf0c4.md) | 零 SGLang 补丁跟进官方 main `34cf0c427a`（+737 提交）与 `flashinfer-python==0.7.8`（`torch`/`triton` 零变更）：适配 KV 池配置器包拆解（#62147/#62145）、HiCache 草稿计划迁移（#61465）、FA4 beta43 `cute_legacy`（#58529）、QSA `float4` top-k 4-float 对齐（#58151）、Hy4-Flash 混合 SWA+DSA `IndexPoolRing` 全量透传与注入（#61433），主动退役已上游修复的 Hy4 DFly2 拦截/签名绕行钩子（#61216），5 架构 171 条指纹全绿；DS4.1-1214 1M 全量 Tier 3（13 段 PPL `1.20934`、950K 单会话 `107.5 tok/s` `25.64 ms/步` 0 OOM、10 分钟 `real_agent_gate` 61/61 全绿、SM86 模拟 `0/8`）、GLM-5.3 核心回归、3 模型 Tier 2 与干净 checkout 演练全过 |
| [2026-12-23 v0.2.5：DS4.1-1214 全链路严格无损（TVD=0）提速与通用底座升级](reports/2026-12-23-v0.2.5-ds41-lossless-speedup.md) | 零 SGLang 补丁、对标官方 DeepInfer 逐位对齐：MXFP4 2-bit 差值压缩 `s2b`（AVX-512 VBMI + AVX2 双 ISA 0-ULP，宿主 RSS `-43.4 GiB` / `Swap 0`）+ 810 MiB 环形锁页异步 Scale 流水、全秩 NVFP4 草稿词表头（`355 MiB`，1.82×）、L0..L19 分层子块 64K 单块预填（默认 `64K/46 槽` + 1M KV）+ 可选 SM120 DSA 认证剪枝、4-Ring `io_uring READ_FIXED` 行表引擎与零同步 Draft-Time Engram 预热、解耦 `draft_gamma=5 / verify_stride=12` SAM 超块与严格 `TVD=0` `stochastic_sam`；DS4.1-1214 `decode_speed c=1 188.3`（`+19.7%`）、`agent_bench 186.6`（中位 `269.6`、`500K 337.1`）、`64K/520K` 冷预填 `7,576 / 9,933 tok/s`、`950K 104.5 tok/s`（`+14.8%`）、13 段 PPL `1.20924`；全量 Tier 0–3、TSan/ASan、SM86 模拟与新用户演练全绿 |
| [2026-12-21 跟进 SGLang a0867fb（v0.2.4）](reports/2026-12-21-v0.2.4-sglang-a0867fb.md) | 核心依赖零变更；零补丁适配 SGLang `a0867fb934`（`EngramEmbedding` `weight_dtype`、`qsa_fp4` `k_scales/v_scales`、`<SM89` `fp4_quant_blocks` 软件 E4M3 缩放重建，5 架构 164 条指纹全绿）；Qwen3.8 64K 捞针预填受益上游 `sparse_gqa_prefill_sm120` 达 `4,289 tok/s`；DS4.1-1214 单会话 1M 全量 Tier 3（950K / `agent_bench` / 多模态 `6/6` / `abuse_test 44/44` / `2^31`&`2^32` 回绕 / SM86 整模型模拟）与干净 checkout 演练全过 |
| [2026-12-16 v0.2.1：单会话与全并发深度剖析与通用引擎加速（DS4.1-1214 1M）](reports/2026-12-16-ds41-1214-c1-optimization.md) | 步级全链路剖析 + 5 项 100% 无损通用优化（MXFP4 单源 `vpermb` / `XTIER_WIDE_ROWS_M=2` / `ELASTIC_SMT` 默认关、`<4 MiB` 自动 Coalesce DMA、命中率骤降自适应突发换槽 W-TinyLFU、大并发 `m≥18` 门控 L3 Pre-Stash、`compact` `bs=1` 置信度截断与 `bs≥2` 填充行跳过 + 重标定 `sps-table.json`）；DS4.1-1214 5 域单发 `131.3 tok/s`（`24.2 ms/步`）、`agent_bench 182.3 tok/s`（`25.5 ms/步`）、950K 单会话 `109.9 tok/s`（`+49.5%`）、`code_c4 351.4 tok/s`，TSan/ASan/Tier 0–3 与 SM86 模拟全绿 |
| [2026-12-15 v0.2.0：跟进 SGLang 22cc4c0、DS4.1-1214 单会话 1M 与通用底座加速](reports/2026-12-15-v0.2.0-sglang-22cc4c0.md) | 零补丁跟进 SGLang `22cc4c02cb`（PyTorch 2.15 / Triton 3.9 / FlashInfer 0.7.7）+ PR #27；落地 2 MiB THP+NUMA、弹性 SMT、解耦弹性预测器、W-TinyLFU 聚合 DMA 环、NVFP4 YMM 微核、DS4.1-1214 单会话 1M 与 64K 单块分块、5 步预热与启动台 Keep-Alive；DS4.1-1214 全量 Tier 3（520K `9,907 tok/s` / 950K 单会话 0 OOM / SM86 模拟）与 Hy4/Qwen Tier 2、TSan/ASan、新用户演练全过 |
| [2026-12-07 跟进 SGLang 58859cd（v0.1.16）](reports/2026-12-07-sglang-58859cd.md) | 核心依赖零变更；零补丁适配 SGLang `58859cd81a`（`is_draft_moe_model`、`build_verify_grammar_mask`、`Inkling2` `kvqr`、`DFly._accept`、`Recall output_emitted` 等）；打包 TinyLFU 行缓存、TP/LZ4 二级 KV、模型包解耦与社区 PR #24/#25/#26；5 模型回归、SM86 模拟与新用户演练全过 |
| [2026-12-02 跟进 SGLang 4f705e3（v0.1.15）](reports/2026-12-02-sglang-4f705e3.md) | 依赖更新（`flashinfer-python 0.7.5.post1`、`sgl-deepseek-recipe 0.2.2`、`xgrammar 0.2.9`）；零补丁对接上游内置 DFly2（含 `sampling_params_pool` 兼容修复）与退役冗余钩子；打包 SM120 融合 DSA 索引器与锁页/冷存储修复；5 模型回归、SM86 模拟与新用户演练全过 |
| [2026-11-26 通用多盘 NVMe KV 二级卸载与 dsh 实测](reports/2026-11-26-nvme-kv-offload.md) | 4×9100 PRO `O_DIRECT + io_uring` 100/200 GiB 环池（开源默认关闭、按需开启）、底层 `40.28 GB/s` 基准、四模型端到端挤出读回与 DS4.1 1M 池 `dsh` 多会话/图片/自动压缩全链路验收 |
| [2026-11-11 DeepSeek 的 prefill 分块 22K → 48K](reports/2026-11-11-prefill-chunk.md) | 冷 prefill 快 28–35%、decode 不变的原因和各档实测；显存从热专家槽让、弹性槽补回；512K 不爆显存的验证；两个请求时的表现；CPU 分担 prefill（DeepSeek 默认开；GLM、Qwen 上更慢，不开）；GLM、Qwen 为什么不改 |
| [2026-11-10 长 prefill 时让另一个请求继续 decode（v0.1.4）](reports/2026-11-10-prefill-interleave.md) | 启动台选项「Prefill 中穿插 decode」（默认开）三个模型各挡的实测、弹性热专家槽在分块之间不再加槽、只为长提示加预热不需要 |
| [2026-11-10 稳定性审阅和修复（v0.1.3）](reports/2026-11-10-stability-fixes.md) | 别的程序抢 CPU、日志和指标文件写盘卡住解码、插件异常被吞、FP4 prefill 重跑、冷存储唯一副本、核心转储；修了什么、怎么验证的 |
| [2026-11-06 跟进 SGLang 27bc1a0（v0.1.2）](reports/2026-11-06-sglang-27bc1a0.md) | 依赖变化；XTier 改的三处（SM12x 的 DeepSeek 索引器、Engram、变长验证）；三个模型的回归 |
| [2026-11-01 代码审计和修复](reports/2026-11-01-audit-fixes.md) | v0.1.0：修了什么、查明了什么、试过但没采用什么，三个模型的回归结果 |
| [2026-10-30 跟进 SGLang 6162b07](reports/2026-10-30-sglang-6162b07.md) | 升级 SGLang 时改了什么、怎么验证 |

**显卡和多卡**

| 报告 | 内容 |
|---|---|
| [2026-10-31 第二张卡纯当热专家池](reports/2026-10-31-second-gpu-pool.md) | 显存或速度不同的两张卡 |
| [2026-10-30 双卡张量并行](reports/2026-10-30-tp.md) | `TP=2`，双 RTX 3090 实测 |
| [2026-10-29 RTX 30 系](reports/2026-10-29-rtx30.md) | SM86，RTX 3090 实测 |
| [2026-10-29 RTX 40 系](reports/2026-10-29-rtx40.md) | SM89，RTX 4090 实测 |

**内存、硬盘和加载**

| 报告 | 内容 |
|---|---|
| [2026-11-06 尾部跳过不再只管冷专家](reports/2026-11-06-tail-skip-cpu.md) | CPU 算的专家都可以跳，写法 `5/6`；DeepSeek 不卸载时每步 −2.3% / −5.3% |
| [2026-11-06 冷存储分段和尾部跳过](reports/2026-11-06-cold-units-tail-skip.md) | 盘数不是 4 块、盘速不一样时按盘速分配；不读排名靠后的冷专家（旧规则） |
| [2026-11-01 PCIe 5.0 冷专家池和只存一份](reports/2026-11-01-cold-pcie5.md) | 卸载 10–50% 实测、打洞和恢复 |
| [2026-10-27 最小化运行](reports/2026-10-27-ds41-minimal.md) | 模拟 32 GB 显存 + 128 GB 内存跑 DeepSeek |
| [2026-10-27 快速加载](reports/2026-10-27-fast-load.md) | 专家直接从模型文件或冷存储读进引擎 |
| [2026-10-26 冷专家池](reports/2026-10-26-cold-experts.md) | 第一版，四类盘的对比 |

**热专家和调度**

| 报告 | 内容 |
|---|---|
| [2026-10-28 未命中专家 GPU 代算](reports/2026-10-28-decode-miss-gpu.md) | 可选，默认关 |
| [2026-10-26 弹性热专家槽](reports/2026-10-26-elastic-cache.md) | prefill 用不完的显存，decode 时给热专家 |
| [2026-10-25 提示词预热热专家池](reports/2026-10-25-prompt-warmup.md) | 实测没有明显收益，默认关 |
| [2026-10-24 自动规划器](reports/2026-10-24-planner.md) | 按显存预算自动分配每层的槽数 |

**各模型的优化记录**

| 报告 | 内容 |
|---|---|
| [2026-11-25 Inkling-2-Small 支持、极限压榨与解码/预填剖析（v0.1.10）](reports/2026-11-25-inkling2-small.md) | 594B 多模态模型零补丁支持、方案 A+/B2 压榨实测、GPU Chrome Trace 解码 CPU/GPU 等待剖析与 64K→500K Prefill 拆解与优化路线 |
| [2026-11-22 跟进 SGLang 4ce4137（v0.1.8）](reports/2026-11-22-sglang-4ce4137.md) | 依赖变化（sglang-kernel 0.4.11、sgl-deep-gemm 0.2.9、sgl-fa3 0.1.0 等）；移除上游已原生合入的 DS 索引器与 EAGLE 热词表拒绝采样钩子（GLM decode 每步快约 1–1.5 ms）；通用层默认开启 CPU 多模态图像/视频解码与核数预算限流；三模型全量回归与 SM86 模拟通过 |
| [2026-11-19 全双工零同步预填突破 9,000 tok/s、SM120 mHC 精确核与工具回传提速](reports/2026-11-19-lossless-9k-prefill.md) | 不改 48K 默认分块、100% 无损：通用层（`_run_fp4` 预重排纯 DMA 24 槽、零同步位图/直方图、单遍 `_reduce_band`、全双工 `CPU_SHARE`、`engine.cpp` 动态窃取、并行 BPE 分词、`elastic` 2048 边界）与 DeepSeek 加速包（PTX `mhc.post` 消除 +22.5 GiB 尖峰、24-bit `bf16x3` mHC、`>=512` 行 CUTLASS MXFP8 自调优、分组 BF16 `wo_a`、中间块 SWA 剪枝、640 阈值）；实测排除 `SLOT_TOKENS=24`；500K 冷 prefill 升至 8,930–9,085 tok/s（458K 达 9,180 tok/s）、工具回传 2.07 → 1.12 s |
| [2026-11-18 全链路无损预填、Engram 跨块预热与 DSpark 上下文检索（v0.1.7）](reports/2026-11-18-lossless-prefill-recall.md) | 通用层（1K–6K 绕过 `_split_prefill`、`_run_fp4` 单次量化融合、NVMe 行表 LBA 去重与预热、弹性缓存跨模态边界保护）与 DeepSeek 加速包（第 14 层后跨块预热 Engram 行、DSpark 上下文草稿检索 Recall、`wo_a` / `b12x` / `markov_w2`）；实测排除项；三个模型在 SGLang 084a5e9 下的回归、两轮 `agent_bench` 与各 15 分钟 dsh 真实任务 |
| [2026-11-14 跟进 SGLang 084a5e9（v0.1.6）](reports/2026-11-14-sglang-084a5e9.md) | 依赖变化（FlashInfer 0.7.4 等）；17 个改了源码的被钩函数逐个核对、XTier 运行时不用改；模拟 30 系的工具跟着改一处；三个模型的回归；DeepSeek 冷 prefill 快约 10% |
| [2026-11-12 DeepSeek 同时跑 4 个请求（v0.1.5）](reports/2026-11-12-ds-four-requests.md) | 并发上限 2 → 4、KV 池 1M、一次专家调用最多 16 个 token、变长验证成默认；1、2、4 个请求的速度；成本表测到 4 个请求，每步时间按 6 行一档；子 agent 不再挤掉主会话的缓存；三个模型的回归 |
| [2026-11-11 DeepSeek decode 一步的构成](reports/2026-11-11-decode-step.md) | GPU 上的大头都已按显存带宽读权重；草稿和两个请求的 FP8 投影改走快内核（每步 −0.6–0.8 ms，两个请求同时 −16%）；成本表重测；多个请求同时的估算 |
| [2026-11-06 DeepSeek 变长验证（compact）](reports/2026-11-06-ds-compact-verify.md) | 来自 #13：要配本机实测的成本表；照抄 0 错，默认仍是 static（当时两个请求同时快 17%；2026-11-11 固定验证变快以后两者差不多；2026-11-12 成本表测到 4 个请求，变长验证成了启动台的默认） |
| [2026-10-24 MiniMax 512K](reports/2026-10-24-minimax-512k.md) | NVFP4 KV、DSpark 按置信度截断（已暂停开发） |
| [2026-10-24 Qwen NVFP4 KV、DeepSeek agent 实测](reports/2026-10-24-qwen-kv-ds-agent.md) | 省下的显存怎么用 |
| [2026-10-24 DeepSeek decode、分词和 MiniMax](reports/2026-10-24-ds-woa-minimax.md) | FP8 wo_a、分页索引器、deepseek-recipe 分词 |
| [2026-10-23 通用投机解码、Qwen NVFP4 KV](reports/2026-10-23-speculative-fp4kv.md) | GLM 拒绝采样、DeepSeek 的剩余差距 |
| [2026-10-23 DeepSeek Engram 提前查表](reports/2026-10-23-ds-engram-prefetch.md) | 提前查表、草稿词表头 FP8 |
| [2026-10-23 GLM / Qwen 512K prefill](reports/2026-10-23-prefill.md) | 长上下文 prefill |
| [2026-10-23 DeepSeek 上官方 main](reports/2026-10-23-step3-ds-tables.md) | 大表放 NVMe、Zen2 和双卡的准备 |
| [2026-10-23 Qwen、GLM 上官方 main](reports/2026-10-23-step2-qwen.md) | 最早的移植记录 |

## 设计和开发

想改代码再看这部分，只是使用可以跳过。

| 内容 | 文档 |
|---|---|
| 工作计划和路线 | [PLAN.md](PLAN.md) |
| 发版前要跑哪些测试 | [发布前检查清单](release-checklist.md) |
| 从生产管线移植时的盘点 | [inventory.md](inventory.md) |
| 代码结构 | [README 的结构一节](../README.md#结构) |
| 验收脚本：PPL、照抄、验证步、并发、prefill 延迟 | [bench/](../bench/README.md) |
| 单层测试 | [tests/](../tests/README.md) |
| 不需要 GPU 的检查（CI 每次推送都跑） | `python tools/repo_check.py`、`tests/console_check.py`、`tests/planner_check.py` |
