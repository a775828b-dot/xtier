# 发布前检查清单

每次推送 `main`、发版或跟进 SGLang 时用。[回到文档目录](README.md)

## 0. 快速分层验证流程（推荐日常与常规发版）

随着支持的模型增多（Qwen3.8 / GLM-5.3 / DeepSeek V4.1 / Hunyuan-4-Flash），每个模型都跑完 45–60 分钟全套长回归已不现实。使用 [tools/fast_verify.py](../tools/fast_verify.py) 按改动面分层验证：

| 层级 | 目标耗时 | 适用场景 | 执行内容 |
|---|---|---|---|
| **Tier 0（静态与契约门禁）** | **~10 s**（无 GPU） | 每次提交 / 推 `main` | `repo_check`、`planner_check`、`console_check --fast`（成对采样覆盖全部卡片，替代 280 万笛卡尔积）、`check_sglang --strict`（改核心/平台/钩子时同步跑 `--emulate sm86`） |
| **Tier 1（差异感知单层 GPU 单测）** | **1–3 min** | 每次推 `main` / 小改动 | 根据 `git diff --name-only <base>` 自动匹配受影响模块的单测与代表 preset（`glm53` NVFP4 / `ds41_1017` MXFP4 / `hy4flash` NVFP4 top-16 / 各模型 pack 单测） |
| **Tier 2（代表模型快检，单次启动）** | **5–7 min / 模型** | 常规推送 `main` / 候选版本 | 仅改单个模型 pack 时跑该模型；改核心层时跑代表锚点模型（覆盖 NVFP4 + MXFP4 + SWA/DSA + EAGLE/DSpark + Engram）。每个模型**只启动一次**，串行跑完 6 项门禁：启动与零致命日志扫描 → 4 块 2 并发照抄 → 2×4096 PPL → bs=1/并发 decode 速度 → 64K 大海捞针 + 零显存分配重试 → 多模态 Recall 边界回归（`bench/multimodal_recall_test.py --quick`）；改动预填/弹性槽/KV/投机时可追加 `--real-agent` 跑 2–3 分钟快速真实代理回归（`bench/real_agent_gate.py --quick`） |
| **Tier 3（全量发布清单，见下 §1–§5）** | **1.5–3 h** | 大版本发版 / 跟进 SGLang 主线 | **仅校验指定的主力模型**（当前：`ds41`、`glm53`，执行前先确认清单；原 `inkling2` 已归档）的 520K/950K 长上下文、**10 分钟自动化真实代理任务门禁（`bench/real_agent_gate.py`）**、`abuse_test`、`2^31` 回绕、`SM86` 真机/模拟、干净 checkout 演练；**其余模型**（`hy4flash`、`qwen38` 等）统一走 **Tier 2 快速校验通道** |

```bash
# 仅跑 Tier 0 + Tier 1（~1–3 min）
python tools/fast_verify.py --tier 1 --base origin/main

# 跑 Tier 0 + 1 + 2（默认按 git diff 自动选模型，也可用 --models 指定）
python tools/fast_verify.py --tier 2 --base origin/main
python tools/fast_verify.py --tier 2 --base origin/main --models hy4flash,glm53

# 大版本发版时：最新 3 个主力模型走 §3 全量 Tier 3，其余较早模型走 Tier 2 快速通道
python tools/fast_verify.py --tier 2 --base origin/main --models fast-track

# 预览将执行的检查项（不真正运行）
python tools/fast_verify.py --tier 2 --base origin/main --dry-run
```

---

## 1. 自动检查（CI）

每次推送和 PR 由 [GitHub Actions](../.github/workflows/check.yml) 跑，不需要 GPU：

```bash
python tools/repo_check.py        # 语法、换行符、XTIER_* 名单、原生库接口、FAIL 要非零退出
python tests/console_check.py     # 启动台：所有模型的所有选项组合都能生成启动命令
python tests/planner_check.py     # 规划器（只需要 numpy）
```

新增 `XTIER_*` 开关后运行 `python tools/repo_check.py --write` 更新名单。

## 2. 单层测试（一张卡 + 模型）

测试脚本要像启动脚本一样设好 CUDA 环境，否则 FlashInfer 会用系统里旧的 nvcc：

```bash
export CUDA_HOME=<venv>/lib/python3.12/site-packages/nvidia/cu13 PATH=$CUDA_HOME/bin:$PATH
```

看结果要同时看退出码和有没有 `FAIL`。

| 内容 | 命令（都在 `tests/` 下） |
|---|---|
| 不需要模型 | `fp4_decode_check` `fp8_decode_check` `fp8_encode_check` `qsa_decode_check` `qsa_fp4_check` `qsa_fp8_check` `qsa_prefill_check` `ds_sparse_mla_check` `ds_fp8_soft_check` `hc_mix_check` `ple_blocks_check` `swiglu_oai_check` `spec_truncate_check` `glm_indexer_torch_check` `draft_bf16_check` `draft_lmhead_fp8_check` `ds_mxfp8_rows_check` `fp8_weights_check` `elastic_check` `elastic_need_check` `elastic_release_check` `elastic_chunk_check` `elastic_critical_check` `tables_check` `table_lookup_check` `ds_wo_a_check` `ds_w8a16_check` `direct_load_check` `pool_wrap_check` `prefill_errors_check` `startup_checks_check` `hy4_flash_check` `sm89_block_fp8_check` `recall_universal_check`（含多模态 62-bit `pad_value` CPU/GPU 越界防护） `pd_general_check` `ds_layer_major_tp_check` |
| 主力模型（`--preset hy4flash`、`ds41_1017`、`qwen38`，另按需带 `glm53`） | `formats_check`；`mailbox_check --threads N`；`cache_check --threads N --slots 64`；`hybrid_prefill_check --threads N --slots 64 --lengths 100,500,1000`；`resident_prefill_check`；`miss_gpu_check --threads N`；DeepSeek 另跑 `prefill_fp4_retry_check`（SM120 的 FP4 prefill 失败后重跑）、`prefill_cpu_share_check --threads N`（CPU 分担 prefill） |
| CPU 模拟多卡 | `tp_check --preset glm53 --tp 2` |
| 冷专家（往支持 O_DIRECT 的 NVMe 目录写测试数据） | `python tests/cold_check.py --lib-dir build/engine --trace TRACE --x 0.1 0.2 0.3 --store DIR1 DIR2`；`python tests/cold_punch_check.py DIR`（再用 `XTIER_COLD_UNITS=3 python tests/cold_punch_check.py DIR` 跑一次）；`python tests/cold_sole_copy_check.py DIR`；`python tests/cold_passes_check.py DIR1 DIR2`；`python tests/cold_prefill_check.py --store DIR1 DIR2 --x 0.3 --lengths 1024,3000,8192` |
| 两张卡 | `python tests/second_gpu_check.py --preset qwen38 --threads 30 --out /tmp/second_gpu_check` |

路径和模型位置写在脚本开头，换机器要改。`tools/check_sglang.py --strict` 也要通过：除了钩子目标和 import 都在，还比对被钩函数的源码指纹（[tools/hook_sources.json](../tools/hook_sources.json)，不看注释、文档字符串和排版）和 XTier 带默认值读取的上游属性。跟进 SGLang 后，逐个看完它列出的改动并确认该钩子是否已被上游修复而可以退役，再用 `--write-sources` 记下新提交的指纹（`--emulate sm86` 再记一次 SM86 才挂的钩子）。

CPU 引擎改了的话，再用线程检查（TSan）和内存检查（ASan、UBSan）构建引擎跑一遍并发驱动程序，0 报告：`tests/engine_san.sh thread|address DIR`（DIR 在支持 O_DIRECT 的盘上）。

## 3. 整模型回归（Tier 3：指定主力模型）

Tier 3 全量回归覆盖**指定的主力模型**（不再按最新模型自动滚动替换；当前指定清单：**`ds41`（DeepSeek-V4.1-Flash-1214）**、**`glm53`（GLM-5.3-Flash）**；原 `inkling2` 已归档），**发大版本或升级 SGLang 执行 Tier 3 前须先确认本次主力模型清单**。其余模型（如 `hy4flash`、`qwen38` 等）发版前统一走 Tier 2 快速通道（`python tools/fast_verify.py --tier 2 --models fast-track`），不再逐项跑满全量清单。

以下 3 个主力模型都用启动台默认配置，每项都要通过：

| 测试 | 命令 | 通过标准 |
|---|---|---|
| 照抄，单路和两路 | `bench/copy_test.py --port P --model M --chunks 8 --concurrency 1`（再跑 `2`，DeepSeek 再跑 `4`；Qwen 加 `--ignore-first-indent`） | 0 错。温度 0 偶尔翻 1 个 token（[原因](faq.md#温度-0两次输出不完全一样)），有错要重复多次，和上个版本比出错率 |
| 精度 | `bench/ppl_eval.py --port P --tokenizer T --segments 6 --tokens 4096` | NLL 和上个版本的差在两次启动之间的波动内（约 0.01） |
| 长上下文 | `bench/context_speed.py --port P --model M --tokenizer T --contexts 65536,65536,520000 --output 1024` | 不 OOM，速度和上个版本接近 |
| 10 分钟真实代理任务门禁 | `bash tools/low_cpu.sh python bench/real_agent_gate.py --port P --model M --engine xtier --duration 600 --log-file LOG --out F`（含 `64K+` 冷启、小/中/大三档工具回传、中途 2 图多模态 + 后续纯文本追问、长代码改写耐力；纯文本模型加 `--no-images`） | 机器自动判绿（退出码 `0`）：`0` 请求错/`0` 致命日志；增量前缀命中率 `>= 95%`；**中途插图后纯文本前缀保留 `>= 90%`**（不触发整段重算）；`640–2,048 tok` 增量 P90 TTFT `<= 2.5 s`；`< 2,048 tok` 弹性槽释放占比 `<= 25%`；视觉模型日志 `0` 条 Rust 图像回退 PIL 警告 |
| 换槽序号回绕 | `XTIER_DEBUG_SEQ_START=2147478648` 起服务，再跑一次照抄（DeepSeek 还要测 `4294962296`） | 0 错，日志没有 GPU 错误 |
| 异常客户端 | `bench/abuse_test.py --port P --model M --out F`：中途断开、超长、坏参数、并发，约 5 分钟 | 全部通过，之后照抄 0 错 |
| 多模态 Recall 回归 | `bench/multimodal_recall_test.py --port P --model M --out F`：图片边界精确触发、三图采样、图尾边界、三轮多模态、图文并发 + 恢复探活 | 6/6 全过，0 断连/0 越界，日志无致命错误 |
| 日志 | `grep -E "Traceback\|OutOfMemory\|FATAL\|Scheduler hit\|does not know"` | 没有 |

改了冷专家的话，还要在 GLM（NVFP4）上跑开 / 关冷专家的 PPL：DeepSeek 是 MXFP4，全局缩放都是 1，会掩盖缩放类错误。

## 4. 多卡和其他显卡

改到相关代码才需要，要租用真卡。结果更新到[支持情况](support.md)。

- 2× RTX 3090 或 4090：`TP=2` 和第二张卡当热专家池，Qwen3.8 照抄和速度（[配置](../configs/qwen38-rtx4090-3090/README.md)）。
- RTX 4090 / 3090 单卡：`tools/arch_check.py` 查内核能不能编译，真卡跑 Qwen3.8 整模型。

跟进了 SGLang 的话，不租卡也要模拟 SM86 跑一次 DeepSeek 整模型（`tools/arch_check.py sm86 --emulate sm86 -- 启动脚本`，去掉 SM120 专用的参数），
发请求并跑照抄。SM90 以下的钩子在 RTX PRO 5000 上不注册，`check_sglang.py` 查不到；目标还在、但调用方换了入口时，只有这样才能发现（[#10](https://github.com/a775828b-dot/xtier/pull/10)）。

## 5. 发布

1. 更新版本号（`pyproject.toml`、`xtier/__init__.py`）、[README 的版本更新](../README.md#版本更新)（只留 5 条）、[changelog](changelog.md)、新报告，并把报告加进[文档目录](README.md)。
2. 跟进了 SGLang 的话，更新 `SGLANG_COMMIT`、[constraints.txt](../constraints.txt)、[支持情况](support.md)里的环境表。
3. **干净的 checkout 按[快速开始](quickstart.md)跑一遍**（新环境、新缓存），能发现漏提交的文件和写错的步骤。
4. 推送、打标签、发 GitHub Release，Release 说明里写清 XTier 和 SGLang 的提交、环境、验证范围。
