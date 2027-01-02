# XTier

[English](docs/README.en.md) · [文档目录](docs/README.md) · [快速开始](docs/quickstart.md) · [支持情况](docs/support.md)

XTier 是官方 [SGLang](https://github.com/sgl-project/sglang) 的插件（跟 `main` 分支），做 CPU/GPU 分层 MoE 推理：热专家常驻显存、其余放内存并按热度自适应调度；NVMe 只放大嵌入表（DeepSeek Engram、Qwen PLE）或可选的冷专家尾池。

**状态：早期开发**（[工作计划](docs/PLAN.md)）。Inkling-2-Small、Hunyuan-4-Flash NVFP4、DeepSeek V4.1 Flash 1214 / 1017、Qwen3.8 Flash Next、GLM-5.3 Flash 跑在官方 SGLang `main` 上；MiniMax-M3.1-Flash 已暂停开发。

- **不改 SGLang 源码**：通过官方插件钩子接管混合推理入口，加载后自检接管状态。
- **与模型无关**：包装官方 `FusedMoE` 量化方法，标准 MoE 模型（NVFP4 / MXFP4 / MXFP8）装上即可跑。
- **加速包可选**：各模型专属内核与修正集中在 `xtier/packs/`，启动台可一键开关对比基线。

## 结构

```
xtier/
├── backend/   混合 MoE 后端：接管权重加载、CUDA 图信箱解码、GPU 分组 GEMM / CPU 预填
├── cache/     热专家缓存（弹性热槽、自适应换入换出）、双卡热池（XTIER_GPU2_SLOTS）、冷专家池（XTIER_COLD=1）
├── planner/   规划器：结合本机探测耗时与路由档案自动分配每层热槽（docs/planner.md）
├── engine/    CPU 引擎 Python 绑定与锁页内存（C++ 源码在 csrc/）
├── packs/     模型加速包：inkling2 / hy4_flash / deepseek_v4 / qwen4_exp / glm5_next / minimax_m3 / speculative
├── kvstore/   通用多盘 NVMe KV 二级卸载（O_DIRECT + io_uring，默认关闭，零模型分支）
├── tables/    大嵌入表放 NVMe（Engram / PLE），行缓存 + CUDA 图内查表
└── console/   零依赖 Web 启动台：选模型、调参数、启停服务与实时遥测
csrc/          AVX-512 / AVX2 CPU 专家内核、NUMA 线程池与信箱通信
configs/       各「模型 × 硬件」启动脚本与启动台卡片（console.py）
tests/ tools/  单层与回归测试、发版验证（tools/fast_verify.py）、构建与规划工具
bench/         验收脚本（PPL、照抄、agent_bench、上下文与并发 PD 压测）
```

## 快速上手

完整部署见[快速开始](docs/quickstart.md)。已有 SGLang 环境时：

```bash
git -C /path/to/sglang checkout 34cf0c427a      # 测试过的官方 SGLang main（2026-12-28）
SGLANG_BUILD_RUST_EXTS=none pip install -e /path/to/sglang/python
tools/build_engine.sh /path/to/site-packages/nvidia/cu13   # 编译 CPU 引擎与信箱库
pip install --no-deps -e .                      # 注册插件入口 sglang.srt.plugins: xtier
python tools/check_sglang.py --strict           # 核对 SGLang 钩子
python -m xtier.console --port 8080             # 打开启动台（或直接运行 configs/ 下的脚本）
```

## 启动台

`python -m xtier.console --port 8080` 提供单页 Web 控制台：选模型卡片、调参数（默认即实测推荐配置，关加速包即基线）、查看加载阶段与 decode 遥测。新增模型只需在 `configs/<模型>-<硬件>/` 添加 `console.py`，详见 [docs/console.md](docs/console.md)。

## 支持的模型

| 模型 | 加速包 | 状态与要点 |
|---|---|---|
| Inkling-2-Small（594B / 17B，多模态） | `inkling2` | 官方 `main` 跑通（512K / 2 并发，5 层 DSpark + 23 层 ViT）：NVFP4 KV（6.75 GiB）、64K 单块预填、DSpark 在线截断，默认方案 A+（2% 冷尾）[报告](docs/reports/2026-11-25-inkling2-small.md) |
| Hunyuan-4-Flash NVFP4 | `hy4_flash` | 官方 `main` 跑通（1M 上下文 / 4 并发，原生 5 层 DFly2）：混合 SWA+DSA NVFP4 KV（7.95 GB）、FP8 IndexPool、Engram 放 NVMe，零改包自动受益 `v0.2.7` `c=4 PD` 抗互卡底座，照抄 0 错 |
| DeepSeek V4.1 Flash 1214 / 1017 | `deepseek_v4` | 官方 `main` 跑通（**单会话 1M** / 4 并发，1M KV 池，DSpark + Recall）：支持 **1214** 与 1017，Engram 放 NVMe、默认 **64K/46 槽 + 并发动态 24K 切片 + `CPU-Share=auto(≤8K)`**、520K 冷预填 **9,845 tok/s**、`decode c=1` **189.2 tok/s**、950K 单会话解码 **118.7 tok/s** 零 OOM、`c=4` PD 并发抗互卡全面优化 |
| Qwen3.8 Flash Next | `qwen4_exp` | 官方 `main` 跑通（512K，MTP）：NVFP4 KV + 自动规划布局、PLE 放 NVMe，精度与生产一致 |
| GLM-5.3 Flash | `glm5_next` | 官方 `main` 跑通（512K，EAGLE）：FP8 权重、热词表拒绝采样、弹性热槽，长回复每步快 22% |
| MiniMax-M3.1-Flash | `minimax_m3` | **暂停开发**（2026-10-26，SGLang PR #45925 分支，代码与卡片保留） |

## 支持的显卡与多卡

完整矩阵与实测范围见[支持情况](docs/support.md)。

| 显卡 / 模式 | 状态 |
|---|---|
| Blackwell（SM120） | 开发与测速平台（RTX PRO 5000 72 GB）；RTX PRO 6000 96 GB 已验 Qwen3.8 整模型 |
| Ada / RTX 40 系 & L4 / L20（SM89） | 支持：RTX 4090 / L4 已验 Qwen3.8 整模型（[配置](configs/qwen38-rtx4090-3090/README.md)）；社区贡献 `2×L20 TP=2` DeepSeek 配置（[配置](configs/ds41-l20-tp2/README.md)） |
| Ampere / RTX 30 系 & A100（SM86 / SM80） | 支持：RTX 3090、A100 40 GB 已验 Qwen3.8 整模型（FP8 软件逐位解码）；详见 [RTX 30 报告](docs/reports/2026-10-29-rtx30.md) |
| 双卡张量并行（`TP=2`） | 无需 P2P / NVLink（走 NCCL），双 RTX 3090 跑 Qwen3.8 提速 +42–48%（[报告](docs/reports/2026-10-30-tp.md)）；DeepSeek V4.1 提供 `Layer-Major TP=2` 与双卡预设（[2×PRO 5000](configs/ds41-pro5000-tp2/README.md) · [2×PRO 6000](configs/ds41-pro6000-tp2/README.md) · [2×L20](configs/ds41-l20-tp2/README.md)） |
| 异构双卡热专家池（`XTIER_GPU2_SLOTS=auto`） | 第二张慢卡只存热专家并代算（`TP=1`），模拟 24+16 GB 提速 +28–40%（[报告](docs/reports/2026-10-31-second-gpu-pool.md)） |

## 测试机硬件配置

下文所有测速与回归均在以下单机平台实测：

| 部件 | 规格 |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，73,415 MiB，PCIe 5.0 ×16） |
| CPU | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4，AVX-512 BF16，8-NUMA NPS4） |
| 内存 | 384 GiB DDR5（24 通道，系统可用 377 GiB） |
| 存储 | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe，冷专家/模型池）· 2× Optane P5800X 400 GB U.2（大嵌入表）· 1× 990 PRO 1 TB |
| 系统与软件 | Ubuntu 24.04.4 LTS（Linux 7.0）· NVIDIA 595.112.13 · CUDA 13.0 · PyTorch 2.15.0 · Triton 3.9.0 · FlashInfer 0.7.8 · SGLang main `34cf0c427a` |

## 测速

单位 `tok/s`。基线 = 启动台「关加速包」（官方 SGLang + XTier 混合后端与跑通必需修正，**不是原版 SGLang**）。详细配置、精度与原始数据见[测速细节](docs/benchmarks.md)。

### Inkling-2-Small（594B / 17B，多模态）

512K 上下文 / 2 并发（40 NVFP4 + 8 MXFP8 MoE，5 层 DSpark + 23 层 ViT），SGLang `4ce41378f9`：

| 模式 | 单路 decode（bs=1） | 2 并发合计（bs=2） | 64K 冷 prefill | 256K 冷 prefill | 500K 冷 prefill | 500K 缓存 decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + 加速包（默认）** | **74.7**（首轮 81.7） | **81.1**（稳态 89.8） | **3,986** | **2,514** | **1,627** | **56.0** |
| 基线（关加速包） | 47.9 | ~43 | 1,591 | 1,217 | OOM | OOM |

加速包对基线：64K / 256K 冷 prefill 提速 **2.41× / 2.07×**，短文 `bs=1` / `bs=2` 提速 **+56% / +89%**，NVFP4 KV（6.75 GiB）完整解锁 500K；开启通用 Recall 后 `agent_bench`（64K→500K）热态第 2 轮长回复升至 **73.6 tok/s**（`54.0 ms/步`，384K 接受长度 4.93 达 `74.8 tok/s`，Recall 落地 `3,793` token；旧两轮均值 66.2 tok/s）。精度：13 段 `ΔNLL +0.00423` / `KL 0.00938`，照抄 `0/8`，256K/500K 捞针全 `5/5`。方案 A+/B2 对比与解/预填剖析见[报告](docs/reports/2026-11-25-inkling2-small.md)。

### Hunyuan-4-Flash NVFP4

1M KV 池 / 1M 上下文 / 4 并发（混合 SWA+DSA NVFP4 KV 7.95 GB + 原生 5 层 DFly2），SGLang `4ce41378f9`：

| 模式 | 单路 decode（bs=1） | 4 并发合计（bs=4） | 100K 召回 prefill | 4×128K 并发 prefill | 876K–950K 冷 prefill | 超长缓存 decode |
|---|---:|---:|---:|---:|---:|---:|
| **XTier + 加速包 + DFly2（默认）** | **94.0**（两轮均 89.8，稳态 124–152） | **194.4**（稳态 225.5） | 3,630（PASS） | 3,565 | 3,454（876K） | **87.5–110.8**（876K） |
| 基线（全量 FP8 KV，BF16 稠密层） | 55–56 | 148–162 | 3,657（PASS） | — | 3,084（950K） | 43.8（950K） |

DFly2 图内融合通用 Recall（落地 908 token），照抄 `0/4` 差（双路达 299–306 tok/s），PPL 100% 无损，876K 缓存 decode 零 OOM 重试。在 `v0.2.7` 中零改模型包自动受益于通用 `c=4 PD` 抗互卡底座：`3D` 并发下 `32K` 缓存 `+128` 8 连发排空 **`19.64 → 5.53 s`（`3.55×`）**，`2D+2P` 混合滚动 `W0+W1` 解码 **`50.8 → 68.7 tok/s`（`+35.2%`）**、最大冻帧 **`10.77 → 4.83 s`（`-55.2%`）**。

### DeepSeek V4.1 Flash 1214 / 1017

[agent_bench.py](bench/agent_bench.py) 64K→500K 编码代理与 **`v0.2.7` `c=4` 并发 PD 实测**（SGLang `34cf0c427a` / **`DeepSeek-V4.1-Flash-1214`**，启动台默认 **单会话 1M**、**`64K 单块 / 46 基础常驻槽`**［并发活跃解码时动态收敛至 `24K`、弹性补满 `58–68` 槽、默认 **`CPU-Share=auto(≤8K)`** + `HYBRID_PREFILL_MAX=1536`］+ `Mxfp4Scale2b` 环形锁页预填流水 + SM100+ 全秩 NVFP4 草稿头 + L0..L19 `8192` 子块 Layer-Major 预填 + 4-Ring `io_uring` Engram + 解耦 `gamma=5 / stride=12` 超块投机与严格 `TVD=0` `stochastic_sam`）：

| DSpark | 场景 / 轮 | 冷 prefill 64K / 128K | 冷 prefill 500K | decode（全部 / 范围） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包（1214 · 1M · v0.2.7）** | `decode_speed` (1,500 tok) | — | — | `c=1` **`189.2`** · `c=2` **`144.7`** · `c=4` **`185.3`** | — | — |
| **XTier + 加速包（1214 · 1M · v0.2.7）** | `c=4` PD 并发基准 | `64K c=1` **`7,819`** | — | 纯 `c=4` **`214.9`**（max stall **`144 ms`**）；`3D+1P 64K` 冻帧 **`-61.0%`** | — | — |
| **XTier + 加速包（1214 · 1M · v0.2.5）** | `agent_bench` (77 请求) | **5,224*** / **8,753** | **8,885** | **`186.6`**（中位 **`269.6`**；`128k-write` / `500K` **`197.9 / 337.1`** 峰 **`418.5`**） | **5.38** | `28.7 ms`（500K **`23.6 ms`**） |
| **XTier + 加速包（1214 · 5 域 `c=1`，v0.2.3 基线）** | 2 轮均值 | — | — | **`138.2`**（R2 **`139.6`**；小说 **`101.5`** / JSON **`217.7`**） | 1.9–5.5 | — |
| 基线（关加速包，1017） | 1 | 3,318 | 3,627 | — / 65.5 | 3.25 | 50.9 ms |

- **长上下文与单会话 1M 实测**（`context_speed.py`，1214 **`v0.2.7`** + `100G` NVMe KV）：64K 冷预填 **`7,317 tok/s`** / 解码 **`123.3 tok/s`**（`25.20 ms/步`，复用 TTFT `0.86 s`）；520K 冷预填 **`9,845 tok/s`** / 解码 **`112.9 tok/s`**（`25.35 ms/步`，复用 TTFT `1.64 s`）；**单会话 950K（1M 满窗）PASS**——NVMe L2 KV 520K 续展 **`17,050 tok/s`**，解码 **`118.7 tok/s`**（较 `v0.2.6` **`+10.4%`**，`25.64 ms/步`，复用 TTFT `2.47 s`，0 OOM）。
- **`c=4` 并发 PD 抗互卡实测**（[c4_pd_interference_bench.py](bench/c4_pd_interference_bench.py)，`v0.2.7` vs `v0.2.6` 基线）：纯 `c=4` 解码 **`189.2 → 214.9 tok/s`（`+13.6%`）**、最大步间隔 **`657.6 → 144.4 ms`（`-78.0%`）**；`32K` 缓存 `+128` 8 连发队尾 TTFT **`27.74 → 6.94 s`（`4.00×`）**；`3D+1P` 中段 `2048` TTFT **`3,038 → 1,707 ms`（`-43.8%`）**、`4096` **`3,286 → 2,237 ms`（`-31.9%`）**；`3D+1P` `64K` 大块 `3D` 最长冻帧 **`8,118 → 3,165 ms`（`-61.0%`）** 且 `1P TTFT` 同降 **`13.46 → 13.15 s`**；10 分钟 `real_agent_gate.py` **`63/63` 全绿**（中段 P90 TTFT **`2.399 → 1.931 s`**、前缀命中 `99.78%`、插双图保留 `99.94%`、`<2K` 弹性放槽 `4.3%`）。
- **严格无损精度与稳定性（`v0.2.7` 全量实测）**：贪心 `c=1/c=2/c=4` 照抄全 **`0/8`**、13 段 `6×4096` PPL **`1.20832`**（vs `v0.2.6` `1.20934`）、`abuse_test` **`44/44` PASS**（恢复照抄 `0/8`）、多模态 Recall **`6/6` PASS**、`2^31`&`2^32` 序号回绕 **`0/8`**、**SM86 整模型模拟**（带齐 `v0.2.7` PD 参数）`c=1/c=2` 照抄全 **`0/8`**。详见 [v0.2.7 报告](docs/reports/2027-01-02-v0.2.7-c4-pd-and-tp2.md)、[v0.2.6 报告](docs/reports/2026-12-28-v0.2.6-sglang-34cf0c4.md) 与 [v0.2.5 报告](docs/reports/2026-12-23-v0.2.5-ds41-lossless-speedup.md)。

### Qwen3.8 Flash Next

| MTP | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包** | 1 | 5,715 | 5,170 | 181.7 | 2.57 | 14.2 ms |
|  | 2 | 5,610 | 5,150 | 207.2 | 2.68 | 13.0 ms |
| 基线（关加速包） | 1 | 5,319 | 4,078 | 139.5 | 2.13 | 15.2 ms |

加速包对基线：每步快 11%，冷 prefill 快 6% / 27%（NVFP4 KV + 自动规划，照抄 0 错）。`v0.1.14` 接入通用 Recall 后同版本 A/B 提速 **+5.1–7.4%**，2026-11-28 `agent_bench` 首轮长回复升至 **194.2 tok/s**（`13.1 ms/步`，384K 改写步达 `213–242 tok/s`，Recall 落地 `4,078` token）。

### GLM-5.3 Flash

| EAGLE | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **XTier + 加速包** | 1 | 2,416 | 2,505 | **96.9** | 2.52 | **26.0 ms** |
|  | 2 | 2,533 | 2,507 | **102.9** | **2.91** | 28.3 ms |
| 基线（关加速包） | 1 | 2,663 | 2,518 | 76.8 | 2.61 | 34.4 ms |

加速包对基线：开启通用 Recall + EAGLE 无损拒绝采样（2026-11-28 `v0.1.14` / SGLang `4ce41378f9`），两轮长回复合计破百达 **101.0 tok/s**（接受长度 `2.78`，对比基线提速 **+31.5%**，每步快 20–24%），全部 116 请求含工具调用合计 **105.5 tok/s**（接受长度 `2.94`，工具调用达 `149–241 tok/s`），FP8 稠密层 + 弹性热槽，照抄 0 错。

### MiniMax-M3.1-Flash（暂停开发）

SGLang M3.1 分支（PR #45925），64K 会话加速包对比官方代码 + 必需修正：长回复 51.7 对 46.1 tok/s（每步 55.4 对 84.1 ms，快 34%），见[报告](docs/reports/2026-10-24-minimax-512k.md)。

## 冷专家卸载与最小化运行

内存放不下全部专家时开启 `XTIER_COLD=1` 将少用专家放 NVMe（[设计](docs/design-cold-experts.md)），并支持 `tools/cold_punch.py` 让大模型在硬盘只存一份、按盘速分段（`XTIER_COLD_UNITS`）与尾部跳过（`XTIER_TAIL_SKIP`）。

- **4 块 PCIe 5.0 实测（DeepSeek 64K）**：卸载 10% / 20% / 30% / 50% 对应 decode `135 (−5%)` / `124 (−13%)` / `112 (−21%)` / `80 (−44%) tok/s`，详见[报告](docs/reports/2026-11-01-cold-pcie5.md)。
- **最小化运行（模拟 32 GB 显存 + 128 GB 内存，70% 冷卸载）**：DeepSeek 32K–128K prefill `1,155–1,186 tok/s`、decode `28.1–32.7 tok/s`，详见[报告](docs/reports/2026-10-27-ds41-minimal.md)。

## NVMe KV 二级卸载（默认关闭，按需开启）

多会话切换或并发超出 GPU KV 池时，可开启通用多盘 NVMe 二级 KV 卸载（`XTIER_KV_OFFLOAD=1`），将挤出的 KV 页经 `O_DIRECT + io_uring`（`libxtier_kvstore.so`，绕过 OS 页缓存）异步写入多块 NVMe 环形池，切回时直接从 NVMe 读回免冷 prefill。**开源默认关闭**（零钩子、零开销、无外部盘依赖），需要使用时在启动台选择 `100 GiB（4×25 GiB）` / `200 GiB（4×50 GiB）` 或通过环境变量 `XTIER_KV_OFFLOAD=1`、`XTIER_KV_PATHS=...`、`XTIER_KV_SIZE_GIB=<100|200>` 开启（编译需 `liburing-dev`，未安装时 `tools/build_engine.sh` 自动跳过）。

- **与模型无关 & 零 SGLang 补丁**：挂载在官方 SGLang HiCache `buffer_only` 动态存储后端上，核心引擎 `csrc/kvstore/` 与 `xtier/kvstore/` 零模型分支，自动覆盖 MLA / MHA / SWA / DSA / NVFP4 KV 与草稿侧池。
- **4× Samsung 9100 PRO PCIe 5.0 底层基准（200 GiB 环池）**：写入 **28.19 GB/s**、读回 **40.28 GB/s**、端到端 NVMe→Pinned→GPU **35.79 GB/s**（`bounce=0`，`Dirty ≈ 0`）。
- **4 模型端到端挤出→读回（`KV_POOL=64K`，全员照抄 `0/8`）**：DS4.1 命中 **99.2–99.4%**（TTFT **9.3–10.4×**）、GLM-5.3 **99.5–99.6%**（**17–21×**）、Hy4-Flash **99.8–99.9%**（**13–32×**，零拷贝 `11.37 GB/s`）、Qwen3.8 **99.9–100%**（**9.0–20.9×**，零拷贝 `11.39 GB/s`）。
- **DS4.1 生产 `1M KV 池 + 100 GiB NVMe` 真实 `dsh` 全链路实测**（锁页缓冲仅 `5.20 GiB`）：多会话 1.5M 流量挤出 1M 池后切回 370K 会话，`dsh` 耗时 **`49.73s → 4.86s`**（服务端 `<0.9s`，**364,032 token 100% 从 NVMe 读回**，命中 `99.94%`）；原生 `read_image` 图片输入 + 同文本不同图防碰撞（两路 **99.6%** 读回、零串味）与 `dsh` 自动压缩（压缩后 **98.2%** 读回）全程零报错（`puts=83,481 / hits=13,752 / misses=0`）。详见[报告](docs/reports/2026-11-26-nvme-kv-offload.md)。

## 版本更新

- **2027-01-02（v0.2.7）**：**模型无关 `c=4` 并发 PD 抗互卡通用底座、`DeepSeek V4.1` 中段无悬崖提速、`Layer-Major TP=2` 双 `All-Reduce` + 双 RTX PRO 5000 预设，以及社区 PR `#28/#29/#30/#31` 收口加固**（保持官方 SGLang main `34cf0c427a` 与零依赖变更、零 SGLang 源码补丁）：① **通用并发调度与预填底座**：`xtier/platform.py` 按确定性 `EXTEND` 工作量对 `--prefill-decode-interval` 做比例仿射缩放（`XTIER_PROPORTIONAL_INTERLEAVE=1`、`XTIER_INTERLEAVE_BASE_FRAC=0.09` + 几何均值参考分母，消除小增量被 72 步锁死并兼顾背景解码占空比），并在活跃解码存在时通过 `XTIER_CONCURRENT_CHUNK_SIZE=auto` 动态收敛并发预填分块（单发 `c=1` 零干预）且挂载 `ForwardBatch.init_new` / `Scheduler.on_idle` 联动跨块状态；`xtier/backend/prefill.py` 为 `_run_fp4` / `_run_mxfp8` 前置驻留表与空块裁剪（消灭盲传），为 `<SM90` `_run_overlap` 实现严格 `step % 2` 双缓冲空块跳过（防覆写竞态），新增频段门控 `XTIER_PREFILL_CPU_SHARE=auto`（`<=8192` 分担、`>8192` 纯 GPU，含 `TP>=2` 静态代价）；`xtier/prebuild.py` 与 `xtier/cache/prefill.py` 在启动期预热通用 Triton 预填核清零运行期 JIT 告警；`xtier/cache/elastic.py` 扩展 `SMALL>=4096` 与 `<=8K` 保守先验并用非草稿 `recent_pred[-32:]` p75 消除 100K+ 小步抽槽震荡；`csrc/mailbox/mailbox.cpp` + `xtier/cache/pool.py` 为并发在途解码增加确定性 `busy_decode` W-TinyLFU 热槽保护与多块预填末块延迟 `record_prompt`；`xtier/console/core.py` 扩展三态 `share_option('auto')`。② **DeepSeek V4.1 专项与 `TP=2`**：`mhc_sm120.py` 启动期 4 点预热清零运行期 Sinkhorn 懒编译；`layer_major_prefill.py` 下调门槛至 `12288` 并完整打通 `TP>1` 双 `All-Reduce`（覆盖分片/复制型共享专家）；`ds41` 默认切换 `HYBRID_PREFILL_MAX=1536` + `cpushare=auto(≤8K)`；新增双卡预设 [configs/ds41-pro5000-tp2/](configs/ds41-pro5000-tp2/README.md) 与 `bench/c4_pd_interference_bench.py`、`tests/{pd_general_check,ds_layer_major_tp_check}.py`。实测：`hy4flash` 零改包 `Exp-0b +128` 8 连发 `3.55×`、`Exp-5 W0+W1 +35.2%`、最大冻帧 `-55.2%`；`DS4.1-1214` 纯 `c=4` 解码 **`214.9 tok/s`**（`+13.6%`，最大步间隔 **`144 ms`** `-78.0%`）、`Exp-0b +128` **`4.00×`**、`3D+1P` `2K` TTFT **`-43.8%`**、`64K` `3D` 冰封 **`-61.0%`**、`decode_speed c=1/c=4` **`189.2 / 185.3`**、`context_speed` 64K/520K/950K 解码 **`123.3 / 112.9 / 118.7 tok/s`**（0 OOM）、13 段 PPL **`1.20832`**、10 分钟 `real_agent_gate` **`63/63` 全绿**（中段 P90 TTFT **`1.931 s`**、`<2K` 弹性放槽 `4.3%`）。全量 Tier 0–3（5 架构 `check_sglang --strict` 0 漂移、ASan/TSan 0 告警、双进程 `ds_layer_major_tp_check` `0.00e+00` 与 `tp_check --tp 2` `1.10e-07`、`hy4flash/qwen38/glm53` Tier 2 全 `6/6`、`DS4.1` & `GLM-5.3` Tier 3、`SM86 c=1/c=2` 模拟 `0/8`）与干净 checkout 新用户演练全过。[报告](docs/reports/2027-01-02-v0.2.7-c4-pd-and-tp2.md)
- **2026-12-28（v0.2.6）**：**零补丁跟进官方 SGLang main `34cf0c427a`（+737 提交）与 `flashinfer-python==0.7.8`**（`torch 2.15.0` / `triton 3.9.0` 等其余依赖零变更，零 SGLang 源码补丁）：① **KV 池与 HiCache 路径适配**（`xtier/kvstore/bridge.py`、`xtier/packs/hy4_flash/kv_fp4.py`、`xtier/packs/inkling2/kv_fp4.py`）：跟进 `#62145/#62147/#61465` 迁至 `tree_cache_builder`、`hicache_draft_plan` 与 `kv_cache_configurator.{pool_sizing,sizing_helpers}`（双钩包顶与 `sizing_helpers.calculate_mla_kv_cache_dim`）；② **Hy4-Flash `IndexPoolRing` 闭环与 DFly2 钩子主动退役**（`xtier/packs/hy4_flash/{swa,dfly,__init__}.py`）：适配 `#61433` 将 `indexpool_layer_ids` / `indexpool_mrope` / `max_running_requests` 注入混合 `SWAKVPool` 并透传三个 ring 访问器（零双倍显存预留、保撤回状态）；主动退役已上游修复的 `_reject_hyv4_hook` / `_AllowHiCacheCfg` 与 `sampling_params_pool` 签名绕行并捕获 `_tp_sync.sync` 返回值；③ **FA4 beta43 / QSA / Engram 适配**（`xtier/cache/elastic.py`、`xtier/packs/inkling2/{attn,kv_fp4,moe}.py`、`xtier/packs/qwen4_exp/qsa_prefill.py`、`xtier/packs/deepseek_v4/__init__.py`）：跟进 `#58529` 切至 `flash_attn.cute_legacy.interface`、`#58151` 经 `qsa_logits_width(keys)` 4-float 对齐 ragged top-k v2、`#61368` 补齐 `EngramEmbedding.layer_id`；重建 5 架构 171 条 `tools/hook_sources.json` 指纹。验证：Tier 0（5 架构 `check_sglang --strict` 0 漂移、`isa_check` PASS、`repo_check` 0 findings、`console_check --fast` 3,094 组合）+ Tier 1（57 项 `fast_verify` + 25 项专项单测全绿）+ Tier 2（`hy4flash` `91.2/150.0 tok/s` / `qwen38` `118.8/273.3` / `glm53` `77.0/103.7` 全 `6/6` 含多模态 Recall）+ Tier 3 `DS4.1-1214` 单会话 1M + `100G` NVMe KV 全量回归（`c=1/2/4` 照抄全 `0/8`、13 段 PPL **`1.20934`** [`ΔNLL=+0.00010`]、`decode_speed c=1/2/4` `165.7/160.8/182.2`、`agent_bench` 96 请求 `173.0` [中位 `235.9`，TTFT `1.33 s`]、`context_speed` 64K/520K/950K 解码 **`107.8 / 109.4 / 107.5 tok/s`** [`25.64 ms/步`，0 OOM]、**10 分钟 `real_agent_gate.py` 61/61 全绿** [前缀命中 `99.90%`、插图保留 `99.98%`、中段 P90 TTFT `2.399 s`]、多模态 `6/6` + 4×JPEG `4/4`、`abuse_test 44/44` + 恢复 `0/8`、`2^31/2^32` 回绕 `0/8`、SM86 整模型模拟 `0/8`）+ `GLM-5.3` Tier 3 核心回归（`copy c=1/2 0/8`、13 段 PPL `1.38706`、520K `89.6 tok/s` 0 OOM、`abuse 44/44` + 恢复 `0/8`、`2^31` 回绕 `0/8`）+ 干净 checkout 新用户演练全过。[报告](docs/reports/2026-12-28-v0.2.6-sglang-34cf0c4.md)
- **2026-12-23（v0.2.5）**：**DeepSeek V4.1 Flash 1214 全链路严格无损（`TVD = 0`）提速与通用底座升级**（SGLang `a0867fb934`，零 SGLang 源码补丁，精度对标官方 DeepInfer）：① **通用引擎与预填底座**：`csrc/engine/engine.cpp` 新增 MXFP4 2-bit 差值压缩 `Mxfp4Scale2b`（`XTIER_MXFP4_S2B=1`，80 块定长步幅 + `0xFF` 异常侧表，AVX-512 VBMI + AVX2 双 ISA `0-ULP`）并配合 `xtier/backend/prefill.py` `2×405 MiB` 环形锁页异步 Scale 流水（`VmLck=6.28 GiB`，DS4.1 端到端 RSS 较 `v0.2.4` 降 **`-43.4 GiB`**、`Swap=0`）；SM100+ 启用全秩 **W4A16 NVFP4 草稿词表头**（`355.1 MiB` `-44%`，`M=5` `1.82×`）；`csrc/tables/rows.cpp` 接入 **4-Ring `io_uring READ_FIXED`**（`1.81×`）与非阻塞零同步 Draft-Time Engram 预热；② **DS4.1 分层子块 64K 单块预填与解耦超块投机**：`layer_major_prefill.py` 在 L0..L19 实现 `8192` 子块预填与子块级 MXFP8 预量化/原地 mHC 融合，启动台默认切为 **`64K 单块 / 46 常驻槽`**（较 `v0.2.4` 多 `+9` 常驻槽、Decode 弹性补满 `58` 槽、默认关 `CPU-Share`）；`dspark_superblock.py` 解耦 **`draft_gamma=5 / verify_stride=12`**（`compact` 图档 `[6, 12, 18, 24]`），Recall 后缀超块最高 11 词一次验证并由 `stochastic_sam` 保证 `T>0` 严格 `TVD=0`；可选 `XTIER_DS_CERT_PRUNE=1` 认证剪枝。DS4.1-1214 1M + `100G` NVMe KV 同口径对比 `v0.2.4`：冷启 **`154.4 s`**（`-50%`）、`decode_speed c=1` **`188.3 tok/s`**（**`+19.7%`**）、`agent_bench` **`186.6 tok/s`**（**`+11.2%`**，中位 **`269.6`**，500K **`337.1`** 峰 `418.5`，复用 TTFT **`1.38 s`** `-42%`，64K 冷预填 **`+38.9%`**）、`context_speed` `64K` **`7,576`**（`+11.0%`）/ `520K` **`9,933`** / `950K` 解码 **`104.5 tok/s`**（**`+14.8%`**，0 OOM）、13 段 PPL **`1.20924`**（`ΔNLL=-0.00010`）。全量 Tier 0–3（含 `hy4flash/qwen38/glm53` 3/3 多模态 `6/6`、`abuse 44/44`、`2^31`/`2^32` 回绕、SM86 模拟 `163.3 s` `0/8`）、C++ Sanitizers 与干净 checkout 演练（`build_engine.sh 35.7 s`、`copy_test 0/8`、`0` 致命错误）全绿。[报告](docs/reports/2026-12-23-v0.2.5-ds41-lossless-speedup.md)
- **2026-12-21（v0.2.4）**：**跟进官方 SGLang main `a0867fb934`**（`22cc4c02cb` 之后 502 个提交，第三方 Python 依赖零变更，零 SGLang 源码补丁）：① **`EngramEmbedding` 权重类型适配**（`xtier/packs/deepseek_v4/__init__.py`）：兼容上游新增 `weight_dtype=torch.float8_e4m3fn` 参数并拦截 MXFP4/INT8 嵌入表；② **QSA 稀疏注意力 NVFP4 KV 兼容与 SM120 新鲜预填提速**（`xtier/packs/qwen4_exp/qsa_fp4.py`）：`pack_qsa_prefill_kv` 与 `extraction` 兼容上游 `FP4E4M3Block16KVCacheMethod` 传入的 `k_scales / v_scales` 参数，生产 `nvfp4` KV 继续走寄存器内反量化，无缓存新鲜预填自动受益于上游 `sparse_gqa_prefill_sm120`（Qwen3.8 64K 捞针预填达 **`4,289 tok/s`**）；③ **RTX 30 系（`< SM89`）DSv4 FP4 压缩 KV 伪量化软件 E4M3 重建**（`xtier/packs/deepseek_v4/fake_quant_fp8.py`）：跟随上游重构改为对 `fp4_compressed_kv.fp4_quant_blocks` 注入逐位精确软件 `e4m3_bits / e4m3_f32` 并重绑 `rope_tail_fake_quant_fp4_row`；重建 5 架构 164 条 `tools/hook_sources.json` 指纹。验证：Tier 0（5 架构 `check_sglang --strict` 0 漂移）+ Tier 1（44+23 项含 `ds_fp8_soft_check` / `tp_check` 全过）+ Tier 2（`hy4flash` / `qwen38` 6/6 全绿含多模态 Recall `6/6`、`0/4` 照抄）+ `DS4.1-1214` 单会话 1M Tier 3 全套（`c=1/2/4` 照抄全 `0/8`、13 段 PPL `1.20934`、520K 冷预填 `9,754 tok/s`、950K 单会话 0 OOM、`agent_bench` `167.8 tok/s` [中位 `238.7`]、多模态 Recall `6/6` + 4 路大图 `4/4`、1M `abuse_test 44/44` + 恢复 `0/8`、`2^31`&`2^32` 回绕 `0/8`、SM86 整模型模拟 `0/8`）与干净 checkout 演练全过。[报告](docs/reports/2026-12-21-v0.2.4-sglang-a0867fb.md)
- **2026-12-18（v0.2.3）**：**`compact` 多并发纯 GPU 预打包截断、PAV 单调成本表与多模态 Recall 发版门禁（DS4.1-1214 `decode_speed c=2/c=4` `+19.1% / +15.0%`、混 4 并发 `+28.9%`、5 域 `c=1` `138.2 tok/s`、950K 单步 `-7.4%` 至 `25.67 ms`）**，零 SGLang 补丁：① **全批 `compact bs≥2` 预打包低置信度截断**（`xtier/packs/speculative/dspark_truncate.py`）：在 `pack` 前经 `RaggedVerifyLayout.from_verify_lens_device` 零 CPU 同步截停低置信尾部草稿（含 TP 同步且保持 `_scatter` 偏移精确），将丢弃草稿转为跳过 40 层 MoE 的填充行，并移除 `configs/ds41-pro5000-nps4/run-ds-xtier.sh` 中已成负收益的 `--speculative-dspark-align-verify-tokens-to-graph-tier`；② **PAV 非递减成本表平滑**（`tools/sps_profile.py` + `configs/ds41-pro5000-nps4/sps-table.json`）：消除测量噪声造成的负斜率档位；③ **多模态 Recall 发版门禁**（`bench/multimodal_recall_test.py` + `tools/fast_verify.py` Tier 2 `[6/6]` + `docs/release-checklist.md`）：覆盖精确图边界、三图采样、图尾边界、三轮多模态与图文混跑。验证：Tier 0（含 SM86/SM100 模拟 0 漂移）+ Tier 1（41/41 含 `recall_universal_check` 与 `dspark_truncate_compact_check`）+ Tier 2（`hy4flash` / `qwen38` / `glm53` 3/3 全 `6/6` 含多模态 Recall）+ `DS4.1-1214` 1M 全量发版测试（多模态完整 `6/6` + 4 路大图并发 `8/8`、贪心 `c=1/2/4` 照抄全 `0/8`、采样 `t=0.6` `0/4`、13 段 PPL `1.20895`、`abuse_test 44/44` + 恢复 `0/4`、`2^32` 回绕照抄 `0/4` + 多模态 `6/6`、全套 README 测速、0 致命日志）全过。

更早的版本更新与完整细节见 [docs/changelog.md](docs/changelog.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
