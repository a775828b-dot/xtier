# 版本更新

按日期倒序，README 只列最近 5 条。

- 2026-12-18（v0.2.3）：**`compact` 多并发纯 GPU 预打包截断、PAV 单调成本表与多模态 Recall 发版门禁（`d35cb06` / `1605b5d`，零 SGLang 源码补丁）**：① **全批 `compact bs≥2` 纯 GPU 预打包截断**（`xtier/packs/speculative/dspark_truncate.py`）：将 `XTIER_DSPARK_TRUNCATE` 的低置信度尾部草稿截断从 `bs=1` 扩展到 `compact bs≥2`，在 `pack` 前经 `RaggedVerifyLayout.from_verify_lens_device` 零 CPU 同步收窄 `verify_lens`（含 TP `all_reduce` 同步且保持 `_scatter` 槽偏移完全精确），让丢弃草稿通过 `active_flags` 跳过全部 40 层 MoE 计算；顺势移除 `configs/ds41-pro5000-nps4/run-ds-xtier.sh` 中已成负收益的 `--speculative-dspark-align-verify-tokens-to-graph-tier`；② **PAV 单调成本表平滑**（`tools/sps_profile.py` + `configs/ds41-pro5000-nps4/sps-table.json`）：新增 Pool-Adjacent-Violators（PAV）非递减保序回归，消除 `sps-table.json` 测量噪声带来的负斜率，并扩展 `tests/dspark_truncate_compact_check.py` 覆盖 `bs≥2` 预打包截断、TP 同步、填充行跳过与 PAV 单调性；③ **多模态 Recall 发版门禁固化**（`bench/multimodal_recall_test.py` + `tools/fast_verify.py` + `docs/release-checklist.md`）：新增零外部依赖的 6 项流式多模态 Recall 回归（单图精确边界、三图采样、图尾边界、三轮多模态、图文 `c=2` 混跑、健康探活），并接入 `fast_verify.py` Tier 2 `[6/6]` 与 Tier 1 `dspark_truncate_compact_check`。DS4.1-1214 1M 实测提速（对照 `v0.2.1`）：`decode_speed.py` `c=2` `174.3 → 207.6 tok/s`（**`+19.1%`**）、`c=4` `197.6 → 227.2 tok/s`（**`+15.0%`**）；5 域 `c=1` 均速 `131.3 → 138.2 tok/s`（**`+5.2%`**，R2 `139.6` / JSON `217.7`），采样 `t=0.6` `zh_story 91.4 / code_py 160.5`（`+7.3% / +7.6%`）；`mixed_c4` sum `203.6 → 262.4`（**`+28.9%`**，agg `152.2 → 172.6` `+13.4%`）、`code_c2/c4` `242.9 / 366.5`；`agent_bench`（101 请求，`100/101` 工具调用）全请求 `184.0`（中位 `232.4 → 251.2 tok/s` **`+8.1%`**，500K 档 `222.8 → 239.4 tok/s` **`+7.5%`**，复用 TTFT 中位 `1.46 → 1.36 s`）；`context_speed` 520K 冷预填 `9,891 tok/s`（`+8.5%`）、解码 `104.9 tok/s`，**950K 单会话解码 `110.7 tok/s`（`25.67 ms/步`，单步快 `-7.4%`，峰 `122.8`，复用 TTFT `2.51 s`，0 OOM）**。发版验证：Tier 0（含 SM120 / SM86 / SM100 `check_sglang --strict` 0 漂移）+ Tier 1（41/41 全过）+ Tier 2（`hy4flash` / `qwen38` / `glm53` 3 模型 × 6/6 全过，均通过 `[6/6]` 多模态 Recall `6/6`、`0/4` 照抄、`0` 致命日志）+ `DS4.1-1214` 1M 端到端全量验证（完整多模态 Recall `6/6` + 2 轮 4 路大分辨率多图并发 `8/8`、贪心 `c=1/2/4` 照抄全 `0/8`、采样 `t=0.6` `c=4` `0/4`、13 段 `6×4096` PPL `1.20895`、`abuse_test 44/44` + 恢复 `0/4`、`2^32` 序号回绕照抄 `0/4` + 多模态 Recall `6/6`、Recall 落地 `21,137 + 2,837` token、0 致命日志）全部通过。
- 2026-12-17（v0.2.2）：**修复多模态长对话下 Universal Recall 跨图越界崩溃**（`176e1fd`，零 SGLang 源码补丁、全模型通用，覆盖 DSpark / EAGLE / DFly2 三类投机适配器）：① **根因**：SGLang 在多模态请求的 `req.origin_input_ids` 中以 `≥ 1_000_000` 的 62-bit `pad_value` 替换图像占位 token，原 Recall 未按 `vocab_size` 过滤，导致生成文本命中图片前短语时 CPU `_OwnSuffixIndex` / `_Stream` / `RecallRecord` 与 GPU `GpuSuffixPool`（原 `int64 → int32` 还会截断高 32 位产生超大合法正整数）将多模态哨兵写入 `draft_tokens / verify_ids`，引发目标模型 `embedding` 查表越界崩溃；② **全链路修复**：`xtier/packs/speculative/recall/core.py` 统一将 `< 0` 或 `>= max_token_id` 清洗为 `SENTINEL = -1` 分段边界（`_OwnSuffixIndex` 跳过含哨兵 4-gram 且不遮蔽早期合法匹配、`_Stream` 跨哨兵重置 `valid_run`、`RecallRecord.add()` 按哨兵切分合法段并在索引/续写层拦截旧盘脏数据、`_QStore` 同步校验）；`gpu_suffix.py` 先经 `int64` 清洗为 `-1` 再转 `int32`，Triton `_suffix_insert_kernel` 跳过含/接哨兵的 6-gram，`_probe_and_chain_one` 遇负哨兵立即截停保留剩余神经草稿；`runtime.py` 自动解析运行模型 `model_config.vocab_size`（上限 `1_000_000`）、修正 `tokenizer.json` 稀疏 `added_tokens` 上界，并在 `build_plan()` 增加纵深截断与 `pending` 回收守卫；③ **文档同步**（`2327c28`）：`docs/quickstart.md` / `docs/quickstart.en.md` 同步至 `v0.2.2` / `torch 2.15.0` / SGLang `22cc4c02cb`，`docs/faq.md` 补充 DSPARK 不支持 `min_p > 0` 的 SSE 断流排查项。验证：新增 `tests/recall_universal_check.py` Test 8（200K 多模态高/低 32 位双哨兵 CPU+CUDA+磁盘复现，8/8 PASS）、Tier 0/1（`repo_check` 0 告警、`console_check --fast` 3,032 组合、`check_sglang --strict` SM120/SM86/SM100 全部 0 漂移）、Tier 2（`hy4flash` `0/4` 照抄 `91.4/156.5 tok/s`、`qwen38` `0/4` 照抄 `157.2/167.5 tok/s`，`fatals=0`）与 `DS4.1-1214` 真机 7/7 实测（紧贴图界贪心复现、3 图 24K 采样、图尾锚点、多轮多模态、混跑 `c=2` 及 `c=1/c=2` 照抄全 `0/8`，Recall 实测落地 7,763 token、`bad_lines=0`）。
- 2026-12-16（v0.2.1）：**单会话与全并发无损深度提速（DS4.1-1214 5 域单发 `131.3 tok/s` / `24.2 ms/步`，`agent_bench 182.3 tok/s`，950K 单会话 `109.9 tok/s` `+49.5%`）**，零 SGLang 源码补丁、核心全部模型无关：① **CPU AVX-512 引擎升级**（`csrc/engine/engine.cpp`）：`XTIER_WIDE_ROWS_M=2` + 标量预归约消除 `libm` ZMM 溢出、MXFP4 单次查表 + 单源 `vpermb zmm`（18 组微基准 100% 位精确，`8exp_M=6 -7.1%`）、`prestash_worker` 细粒度中断步长 `8 KiB`、`XTIER_ELASTIC_SMT` 改为按需开启（满 112 线程释放 NPS4 DDR5 并发度，`-5% ~ -14%`）；② **自适应零 CPU 拷贝热槽缓存**（`csrc/mailbox/mailbox.cpp`）：`< 4 MiB` 小专家自动聚合 DMA（保 Qwen3.8）、`≥ 4 MiB` 大专家直走 GPU 硬件 Copy Engine 消除 903 MB/轮单线程 `memcpy`；新增快/慢 EMA 命中率骤降检测，切域时立即 `sketch >>= 1` 并触发 12 轮最高 48 槽/轮突发换槽（恢复 `≥ 68%` 提前退回稳态）；大并发（`m ≥ 18`）自动门控 L3 Pre-Stash 兼得单/双并发零开销与 4 并发 `+4%`；③ **`compact` 变长验证 `bs=1` 置信度截断与 `bs≥2` 填充行 MoE 跳过**（`xtier/packs/speculative/dspark_truncate.py`）：修复 `compact bs=1` 满块跳过截断的空洞（同步 `DsparkVerifyEpilogue.begin_step` 与无偏 `_observe_acceptance`），并按 `qo_indptr_device[-1]` 跳过多并发填充行 MoE（零 host 同步、100% 无损）；④ **重标定 DS4.1-1214 `sps-table.json` 与默认参数**：`bias 23.40 → 20.48 ms`、`theta(24) 55.48 → 47.35 ms`，DS4.1 默认启用 `XTIER_DSPARK_TRUNCATE=0.25`、`XTIER_CACHE_PROMPT=1`、`XTIER_PRESTASH_K=8` 与 7 项上游 `SGLANG_OPT_*` 开关。实测：DS4.1-1214 5 域单发 `118.6 → 131.3 tok/s`（`28.7 → 24.2 ms/步`，中文小说 `21.9 ms`、JSON `206.1 tok/s`）、采样 `t=0.6` `+26% ~ +33%`、同构 `code_c2/c4 237.9 / 351.4 tok/s`、`agent_bench 182.3 tok/s`（`25.5 ms/步`）、950K 单会话 `109.9 tok/s`（`27.7 ms/步`）。验证：Tier 0（`repo_check` 0 告警、`check_sglang` SM120/SM86/SM100 全绿）、TSan/ASan 0 报告、新增 `tests/dspark_truncate_compact_check.py`、SM86/SM89 模拟、Tier 1（43/43）、Tier 2（Hy4-Flash / Qwen3.8 全过）、DS4.1-1214 1M Tier 3（贪心/采样照抄全 0 错、`6×4096 PPL 1.20887`、`abuse_test 34/34`、`2^32` 回绕全 0 错）。[报告](reports/2026-12-16-ds41-1214-c1-optimization.md)
- 2026-12-15（v0.2.0）：**全面支持 DeepSeek V4.1 Flash 1214 与单会话 1M 上下文**、跟进官方 SGLang main `22cc4c02cb`（+464 提交，升级 `torch 2.15.0` / `triton 3.9.0` / `flashinfer-python 0.7.7` / `sglang-kernel 0.4.12` / `sgl-deep-gemm 0.3.0`，零 SGLang 源码补丁）、合入社区 **PR #27**（2× RTX PRO 6000 Blackwell TP=2 配置），并落地一整套**模型无关通用底座加速**：① **宿主内存 2 MiB THP + NUMA Node 0 隔离**（`MADV_HUGEPAGE` + `MPOL_INTERLEAVE 0xFE`，`AnonHugePages 288.3 GiB`、`Swap 0 kB`，停服 `53.7 → 15.6 s`）；② **CPU 引擎 ZMM 溢出修复 + `SeqCst` 无 `FUTEX_WAKE` 稳态解码 + `64↔112` 无丢唤醒弹性 SMT**（`XTIER_ELASTIC_SMT=1`，`TSan`/`ASan+UBSan` 0 报告）；③ **弹性显存预测器解耦**（消除 40K+ 多轮缓存续写整池误释放，T2 首包 `21.0 → 1.18 s`）；④ **W-TinyLFU 抗抖动换槽 + Socket-0 本地 8×18 MiB THP 锁页聚合 DMA 环**（换槽降 **6.5×**，零种子 1214 自动收敛至 `61.4%` 命中 / `436 µs`）；⑤ **NVFP4 纯 256-bit YMM 微核**（`XTIER_NVFP4_YMM=1`）、**DS4.1 单会话 1M RoPE 扩展与可选 64K 单块分块**、**5 步开机预热**（预编 `bm=64` 续写核 + 预增长弹性热槽，首请求 `2.66 → 0.35 s`）及 **启动台 HTTP/1.1 Keep-Alive + `TCP_NODELAY`**。全量 Tier 0/1（43+11 项）、TSan/ASan、Tier 2 快检（Hy4-Flash / Qwen3.8）、DS4.1-1214 1M Tier 3 全套（520K **`9,907 tok/s`**、950K 单会话 `69.8 GiB` 零 OOM、1/2/4 路照抄全 `0/8`、1M `abuse_test` `44/44`、`2^31`/`2^32` 回绕、SM86 模拟）与干净 checkout 演练全过。[报告](reports/2026-12-15-v0.2.0-sglang-22cc4c0.md)
- 2026-12-07（v0.1.16）：跟进官方 SGLang main `58859cd81a`（`4f705e351b` 之后 488 个提交，核心依赖零变更），并打包发布 v0.1.15 之后合入的新特性、架构解耦与社区 PR：① **`RowStore` 4-Way W-TinyLFU + Doorkeeper 与预取 Pin、`kvstore` `TP >= 1` 分片与可选零显存 `2-Byte Shuffle + LZ4` 无损压缩（`XTIER_KV_COMPRESS=1`）、`dspark_online` 在线步耗 EMA 校准（`XTIER_DSPARK_ONLINE_SPS=1`）、`thinking_grammar` 思考区语法掩码跳过（`XTIER_THINKING_GRAMMAR_FAST=1`）及 `mhc_sm120` 启动调优显存峰值减半（`22.25 → 9.35 GB`）**（`eb335fe`）；② **模型包彻底解耦与门禁收敛**（`1f1765c`：抽离 `_fp8_weights.py`、`speculative/draft_lmhead_fp8.py`、`dspark_truncate.cutoff_layout`，合并 6 处门控激活为 `kernels.gated_act`，统一 21 项 `XTIER_RECALL_*` 并移除旧别名/兼容壳，退役 `TOKEN_SYNC` 与 `JIT_DEPS` 死钩子，扩展 `fast_verify` 与 `repo_check`）；③ **社区 PR 合入**：#24（`ef998ab`，TP 跨卡 CPU 广播同步 `recall_hot` 修复 compact 验证预算分歧）、#25（`1e99836`，CMake `-DXTIER_BUILD_KVSTORE=ON|OFF` 开关）、#26（`50c945d`，启动台启停生命周期串行化与停机前参数校验）；④ **零补丁适配 SGLang `58859cd81a`**（`0d9f3d3`）：`xtier/planner/__init__.py` 替换退役 `in_speculative_scope` 为 `is_draft_moe_model()`（#55054）、`thinking_grammar.py` 适配 `build_verify_grammar_mask`、`platform.py` 并行分词返回三元组 `(ids, None, None)`、`hy4_flash/dfly.py` 适配 `DFlyWorkerV2._accept` 关键字签名与 `_forward_decode(..., on_publish=None, ...)`（保留 `sampling_params_pool` 兼容钩子）、`inkling2/{attn,moe}.py` 适配 `self.kvqr` 重排（#53372）与 `moe_a2a_backend`、`deepseek_v4/__init__.py` 补齐 `EngramEmbedding._offload_backend = None`（#52723）、`recall/runtime.py` 计入 `output_emitted`（#55540）、`kvstore/bridge.py` 捕获 `(ValueError, RuntimeError)`（#54386）、更新 `tests/ds_sm120_indexer_check.py`（`TopKSelector.ragged`，#50651）并修复 `tests/tail_skip_check.py` 临时张量悬垂读；重建 5 架构 162 条 `tools/hook_sources.json` 指纹。验证：Tier 0（`repo_check` / `planner_check` / `console_check --fast` / `check_sglang --strict` 原生 SM120 + `--emulate sm86/sm100` + 20 项属性全绿）、Tier 1（50 项 + 18 项专项单测全过）、Tier 3 主力 3 模型全量回归（DS4.1 520K 冷预填 **9,799 tok/s** / PPL `1.19869` / `agent_bench` `182.1 tok/s` / `speed4` `141.2/190.7/251.9 tok/s` / 4 路 JPEG CPU 解码 4/4 / `abuse_test` 44/44 / `verify=static` / `2^31`&`2^32` 回绕 / **SM86 模拟**；GLM-5.3 PPL `1.38697` / 520K `2,602 tok/s` / `abuse_test` 44/44 / `2^31` 回绕；Inkling-2 PPL `0.99923` / 原生 SM120 ViT 4/4 / 500K `1,602 tok/s` / `abuse_test` 44/44 / `2^31` 回绕）、Tier 2 快检（Hy4-Flash / Qwen3.8 全过）与干净 checkout 新用户演练（Qwen3.8 首次启动 419 s、照抄 `0/8`、0 错误）全部通过。[报告](reports/2026-12-07-sglang-58859cd.md)
- 2026-12-02（v0.1.15）：跟进官方 SGLang main `4f705e351b`（`4ce41378f9` 之后 708 个提交），并打包发布 v0.1.14 之后合入的新特性：① **DeepSeek V4.1 SM120 融合 MXFP4 DSA 索引器**（`xtier/packs/deepseek_v4/dsa_indexer_sm120.py`，`d22eaea` / `bf19e82`），520K 冷预填提至 **9,409 tok/s**（较 v0.1.8 +6.5%）、520K decode 步耗降至 **29.41 ms**（`-3.25 ms/步`），一轮 `agent_bench` 99 请求达 **191.4 tok/s**（`25.58 ms/步`，`accept=4.931`）；② **预填主机锁页预算保护与回退缓冲**、**冷专家库 `flock` 与 CRC 校验**、**单 NUMA 4 盘条带**（`ac0f3e1`）与社区 **2× L20 TP=2 启动台卡片**（#21，`3aab06c` / `967a671`）；③ **零补丁适配 SGLang `4f705e351b`**：重构 `packs/hy4_flash/dfly.py` 对接上游内置 `HYV4FlashDFly` / `DFlyWorkerV2`（净删 1,250+ 行镜像并零补丁兼容修复上游 `DFlyWorkerV2.alloc_memory_pool` 遗漏 `sampling_params_pool` 缺陷）、退役已上游化的 `FlashIndexPool._select` 与 `Inkling2VisionAttention` 钩子、适配 `Inkling2Attention` `ModuleList` 与 `Inkling2Experts` 新属性、修复 `packs/speculative/recall/runtime.py` `SamplingBatchInfo.facts.all_greedy`、适配 `qwen4_exp` `tokens_per_seq` 与 `in_graph=metadata.is_cuda_graph`、收紧 `minimax_m3` 分支探测并修复 `bench/{ppl_eval,context_speed}.py` 在 HiCache 异步写回下的 `/flush_cache` 重试。依赖更新：`flashinfer-python 0.7.5.post1`、`sgl-deepseek-recipe 0.2.2`、`xgrammar 0.2.9`、`portalocker 4.4.2`（CUDA `13.0.3` + PyTorch `2.14.1+cu130` 不变）。验证：5 架构 160 条钩子指纹与 16 项属性守卫全绿、36 项 Tier 0/1 单测全过、DS4.1 / Hy4-Flash / Inkling-2 全量 Tier 3 回归（含 4 路 CPU 图像解码、Inkling-2 原生 SM120 视觉冒烟、`abuse_test`、`2^31`/`2^32` 序号回绕与 SM86 整模型模拟）、Qwen3.8 / GLM-5.3 Tier 2 快检及干净 checkout 新用户演练全部通过。[报告](reports/2026-12-02-sglang-4f705e3.md)
- 2026-11-28（v0.1.14）：① **通用上下文草稿检索（Universal Recall）与零同步 GPU 后缀续写（`propose_after`）**（`xtier/packs/speculative/recall/`，保留 `xtier/packs/deepseek_v4/recall/` 兼容 shim）：将 Recall 与 8-gram CPU 后缀索引 + 零同步 GPU 后缀池推广至全部三类投机解码框架（`DSparkWorkerV2`、`EAGLEWorkerV2`、`DFlyWorkerV2` CUDA 图内融合），默认对全部 6 个活跃模型卡片开启（`XTIER_RECALL=1`），主模型逐词/拒绝采样验证 100% 无损；② **DeepSeek V4.1 mHC Prefill 原地写回与弹性显存双防线**：新增 `xtier/packs/deepseek_v4/mhc_sm120.py` 的原地写回路径（`XTIER_DS_MHC_INPLACE=1`，含融合 Triton 内核 `_mhc_post_combine_norm_inplace_kernel`，48K 单算子省 `1.875 GiB`、实机首块省 `1.56 GiB`）；修复 `xtier/cache/elastic.py` 暖池尾块外推压低冷启峰值的弹性预测悬崖（`learn()` 与 `predict()` 单调下界），并新增动态 PyTorch 分配器水位墙（`XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB=1.6`，`0.009 ms` 调用，触及真正 OOM 时自动放开回 `1.0` 重试，消除 `expandable_segments:True` 碎片段撞穿空闲显存触发 `CUDACachingAllocator.cpp:528` 告警）；DS4.1 默认热槽升级为 `48K/37`、`32K/44`，全程 500K 峰值稳守 `69.52 GiB`（`1.60 GiB` 真实可用余量，0 OOM 告警）；③ **300W 全模型官方重测**（SGLang `4ce41378f9`，0 fatal）：DS4.1 两轮 `agent_bench` 169 请求合计 `163.9 → 174.0 tok/s`（接受长度 `4.81`、`27.6 ms/步`，次轮长回复 `158.0`、64K/256K/384K/500K 冷预填 `8,024 / 9,082 / 9,096 / 9,103`）；GLM-5.3 长回复破百 `97.6 → 101.0 tok/s`（次轮 `102.9`、全部 116 请求 `105.5`）；Inkling-2 `bs=2` `78.4 → 81.1`（稳态 `89.8`）、500K 缓存 decode `56.0`、热态 `agent_bench` 长回复 `73.6 tok/s`；Hy4-Flash `bs=4` `186.8–190.4 → 194.4`（稳态 `225.5`）、双路 `copy_test 0/4`；Qwen3.8 首轮长回复升至 `194.2 tok/s`（`13.1 ms/步`，Recall 落地 `4,078` token）。新增 `tests/recall_universal_check.py` 与 `tests/ds_mhc_inplace_check.py`，10 项门禁（含 SM86 模拟）全绿。
- 2026-11-28（v0.1.13）：新增三项零 SGLang 源码补丁稳定性与冷启动修复（对齐 SGLang main `4ce41378f9`）：① `xtier/kvstore/bridge.py` 修复 `write_through` HiCache 混合驻留/落盘前缀过度承诺（`FullComponent.finalize_match_result_in_tree_core` 仅计已驱逐节点并支持上游修复后自动退场，同时在 `XTIER_KV_OFFLOAD=1` 时通过 `resolve_tree_core_backend` 锁定 Python `TreeCore` 防止 Rust `full.rs` 绕过，关闭时仍为 0 钩子）；② `xtier/platform.py` 修复 `SWAComponent.prepare_for_caching_req` 在 SWA 分支点截断 Radix 插入导致的缓存冻结死点（保留 `evicted_seqlen` 与 `swa_branching_seqlen` 元数据并返回 `None`）；③ `xtier/platform.py` 新增 `EagleDraftWorker._capture_cuda_graphs` 启动期 Eager 草稿核预热与 QSA 多步草稿图元数据克隆缓冲预热（`XTIER_DRAFT_PREWARM=1` 默认开启，使用 `accept_lens=ones` 零内核修改规避越界读，消除首请求 ~500 ms `cuModuleLoadData` 卡顿与 TP>1 死锁）。新增 `tests/radix_draft_fixes_check.py` 与 7-hook `tests/kvstore_bridge_check.py`，通过 Tier 0/1（含 SM86 模拟）及 Tier 2 实模型验证（`qwen38` 实测预热 34 次 eager + 2 次 QSA 元数据、Copy `0/4`、Decode `162.0/167.6 tok/s`；`ds41` Copy `0/4`、PPL `1.28834`、64K 捞针 `6,195 tok/s`，全程 `fatals=0`）。
- 2026-11-26（v0.1.12）：修复一些 bug。
- 2026-11-26（v0.1.11）：新增**通用多盘 NVMe KV 二级卸载**（`csrc/kvstore/kvstore.cpp`、`xtier/kvstore/`，**默认关闭**，按需通过启动台 `100 GiB / 200 GiB` 或 `XTIER_KV_OFFLOAD=1` 开启），并打包合入 11-25 Prefill 100% 无损提速（`83bd45f`）与社区 PR #20（`6f13411`，弹性缓存 `release()` 排空防 SM89 TP=2 SIGBUS/SIGSEGV）。NVMe KV 核心：零 SGLang 源码补丁、零模型分支，挂载官方 HiCache `buffer_only` 动态存储后端 + `O_DIRECT` + `io_uring` 环形槽池（CLOCK 热点迁移、跨进程清空）；4× Samsung 9100 PRO（200 GiB）底层基准写 `28.19 GB/s` / 读 `40.28 GB/s` / 端到端 `35.79 GB/s`（`bounce=0`，`Dirty ≈ 0`，ASan/UBSan/TSan 0 错）；DS4.1 / GLM-5.3 / Hy4-Flash / Qwen3.8 四模型端到端挤出读回命中 `99.2–100%`、TTFT 提速 `9–32×`、照抄全 `0/8`；DS4.1 生产默认 `1M KV 池 + 100 GiB NVMe`（锁页缓冲仅 `5.20 GiB`）实测真实 `dsh` 客户端多会话 1.5M 挤出读回（370K `49.73s → 4.86s`，364,032 token 100% NVMe 读回，乒乓切回 B 同样命中）、原生图片 `read_image` + 同文本不同图防碰撞（两路 `99.6%` 命中零串味）与 `dsh` 自动压缩（压缩后 `98.2%` 读回）全程零报错（`puts=83,481 / hits=13,752 / misses=0`）。[报告](reports/2026-11-26-nvme-kv-offload.md)
- 2026-11-25（v0.1.10）：新增 **Thinking Machines Inkling-2-Small（594B / 17B active，多模态）** 完整零补丁加速包与启动台卡片，并打包合入 11-24 的 DeepSeek V4.1 全链路无损 9K+ 优化。核心新增：CPU 引擎/信箱 MXFP8 + SiTU（4.0/25.0）支持、零内存全驻 GPU 层（`XTIER_CACHE_FULL` 无冷专家零 host 占用）、Prefill NVFP4 `4over6 MAE` + MXFP8 cuDNN、116 层 FP8/W8A8（`tl.int64` 大矩阵修复）、Global Attention 3 流切片投影（`-3.3 GiB` 显存）、Target 48 层 NVFP4 KV（`6.75 GiB`/512K）+ 远区无掩码解码核（500K `14.70 → 11.31 ms`）、Hook `_mix_norm` 绕过上游 Triton `int32` 溢出解锁 64K 单块 Prefill（`3,835 tok/s`）、零补丁 DSpark `OnlineAcceptanceEstimator` 在线截断（`0.20`）+ Recall、修复 `_copy_stream` DMA UAF 与 `cold.relink()` 预读链；启动台新增每模型 `guard_gib`，默认 **方案 A+**（`cold=2%`, 45 热槽, `12–15 GiB` 内存余量, `guard_gib=8`）及无冷专家 **方案 B2**（仅 `L47` 全驻 GPU, 48K 分块, 35 热槽）。13 段 PPL `ΔNLL +0.00423` / `KL 0.00938`、照抄 `0/8`、256K/500K 捞针 `5/5`、两轮 `agent_bench` `66.3 tok/s`（接受长度 `4.02`）。
- 2026-11-24：DeepSeek V4.1 Flash 1017 与通用层新一轮 100% 无损提速（24-token `2x16` 权重复用、写回融合、43 层 FP8 `wo_a`、SM120 Eager MXFP8 快分发与非末块跳过 `L21..39` 尾循环）：`agent_bench` 冷 prefill 64K `5,969 / 7,967`、500K 双破九千 `9,038 / 9,023 tok/s`，4 路同时新写 `268 tok/s`（`51.0 ms/步`），双路 `195.8 tok/s`。
- 2026-11-23（v0.1.9）：新增 **Hunyuan-4-Flash NVFP4** 完整零补丁加速包（1M 混合 SWA+DSA NVFP4 KV `7.95 GB`、FP8 IndexPool、Engram NVMe、零补丁原生 5 层 DFly2 投机解码与置信度截断 `0.20`）与三层快速发版验证工具 `tools/fast_verify.py`；合入社区 L20 SM89（#18）、SM86/89 软件 E4M3（#7）与 SM89 block-FP8 守卫（#19）。
- 2026-11-22（v0.1.8）：跟进官方 SGLang main `4ce41378f9`（`084a5e9aae` 之后 672 个提交），并打包合入 11-19 的 **9,000+ 无损 prefill / 工具回传 1.1 s** 优化与 **通用层默认 CPU 多模态解码 + 核数限流**（`XTIER_CPU_IMAGE=1`、`XTIER_MM_CPU_WORKERS`，Tokenizer/API 进程 0 显存占用、避免默认 128 进程 fork 争抢 MoE 核）。依赖更新：`sglang-kernel 0.4.11`、`sgl-deep-gemm 0.2.9`、`sgl-fa3 0.1.0`、`tml-renderers 0.4.2`（torch 2.14.1+cu130 与 FlashInfer 0.7.4 不变）。移除上游已原生合入的 DS SM120 索引器与 EAGLE 热词表拒绝采样钩子（解锁上游 `use_fused_draft_sample`，GLM-5.3 每步 decode 快约 1–1.5 ms）。三个模型全量回归（含 DeepSeek 4 路高分多图 CPU 解码、固定验证、序号回绕与模拟 SM86）全部通过。[报告](reports/2026-11-22-sglang-4ce4137.md)
- 2026-11-19：全链路 100% 无损预填突破 9,000 tok/s 与工具回传提速（保持 48K 默认分块不变）。通用核心层：①`xtier/backend/prefill.py` 的 `_run_fp4` 在锁页内存一次性预重排 `UE8M0` 权重缩放（消除 `_copy_stream` 上每块 3,840 次 GPU 核）、自适应扩至 24 个纯 DMA 暂存槽（`m < 2048` 用 8 槽）并在 `compute` 流统一分配防双流显存池割裂，以 L2 驻留 `uint8` 位图 `_mark_chunk_tokens` + `_compact_chunk_rows` 替代 `torch.unique`（省 171 ms/块）、以零同步 `_hist_rows` 替代 `torch.bincount`（消除每块 200 次 `.min()/.max().item()` 隐式流同步）、以保序单遍 `_reduce_band`（`BAND_ROWS=65536`、`FP4_ROWS=8192`，逐位相同）替代多遍累加、以 `_d2h_stream` + `_copy_stream` 全双工交叠 `CPU_SHARE` 并用 64-bit `_copy_pool_chunk8` 融合热池拷贝；②`csrc/engine/engine.cpp` 对 `m > 16`（`m * H <= 16M`）放开动态 guided 工作窃取与线程私有 L2 缓冲；③`xtier/cache/prefill.py` 复用常驻线程与锁页缓冲；④`xtier/platform.py` 为 HTTP 入口超长文本启用换行边界多线程并行 BPE 分词（68.2 万 token 1,570 → 208 ms，逐 token 一致）；⑤`xtier/cache/elastic.py` 补齐 `self.small` 联动与 2,048 暂存档位边界。DeepSeek 加速包（`xtier/packs/deepseek_v4/`）：①新增 `mhc_sm120.py`，提供逐位精确 PTX `mhc.post`（`T > 384` 时 60.1 → 4.4 ms，消除 48K 分块 +22.5 GiB 广播显存尖峰）、在 SM120 启用 24-bit 精确 `bf16x3` mHC 投影（5.54 → 1.94 ms）并为 `>=512` 行开启自调优 CUTLASS MXFP8 投影（`<512` 行保持 `b12x`）；②`wo_a.py` 新增 L2 分组 BF16 预填核（逐位相同，单层 23.4 → 15.7 ms）并将解码上限放宽到 96 行；③非末尾分块跳过冗余 SWA 重放，无冷专家时将混合/GPU 预填阈值调至 640（743 token 工具回传首字 2.07 → 1.12 s）。实测排除 `SLOT_TOKENS=24`（`BM=32` 放大槽核与暂存显存，吃掉 2 个弹性热槽且 `m=15..24` 反慢）。验证：58 项单测与 TSan / ASan 全绿；DeepSeek 两轮 `agent_bench` 冷 prefill 64K 5,719 / 7,713、500K 8,950 / 8,930 tok/s（384K–500K 达 8,894–9,085，458K 单次冷提示 9,180 tok/s），长回复 159.0 tok/s，13 段 PPL NLL 1.2003（v0.1.7 为 1.1990），`abuse_test` 44/44、序号回绕与 GLM-5.3 回归（双路照抄 0/8、NLL 1.3853）全部通过，全程日志 0 错误。[报告](reports/2026-11-19-lossless-9k-prefill.md)
- 2026-11-18（v0.1.7）：全链路无损加速与 DSpark 上下文草稿检索（Recall）。通用核心层：①`xtier/backend/method.py` 在 `_fp4_ready` 成立时绕过 1K–6K 长度的 `_split_prefill`（原来传 `output_dtype=float32` 击穿 FP4 退化），4K 冷 prefill 969 → 1,694 tok/s（+75%），`agent_bench` 多轮工具回传中位首字 2.27 → 1.95 s；②`xtier/backend/prefill.py` 的 `_run_fp4` 改为每层单次 `mxfp8_quantize` 加融合 Triton Gather 与无原子 BF16→FP32 累加器，并按当层实际最大分片行数 `ws_cap` 收敛 CUTLASS 工作空间显存；③`csrc/tables/rows.cpp` 增加批内 ID 去重、16,384 页全局 `(fd, 4KB 页)` 去重与 LBA 升序并发 `pread`，并导出 `xtier_rows_prefetch` 后台缓存预热接口；④`xtier/cache/elastic.py` 禁止 `< max(hybrid_prefill_max, gpu_prefill_min)` 的无工作空间记录向 GPU prefill 跨模态外推显存，避免多轮变长会话跨过 1,024 阈值时误判空闲显存。DeepSeek 加速包（`xtier/packs/deepseek_v4/`）：①第 14 层 Engram 结束后在后台线程提前把下一块 48K 的 Engram 行预热进缓存（`XTIER_ENGRAM_LOOKAHEAD`），消除下一块第 1 层约 396 ms 的 NVMe 等待，合上通用项后每块 48K 净省 563 ms，README 的 DeepSeek 行重测为冷 prefill 64K 5,568 / 7,158、500K 7,677 / 7,590 tok/s；②接入 DSpark 上下文草稿检索（`recall/`，`XTIER_RECALL` 默认开，启动台新增「上下文草稿检索」开关）：在内存维护会话与近期回复的滚动哈希索引，修复折叠草稿下 `proposal.verify_ids` 同步，单卡未命中 0 GPU kernel 发射，主模型逐词验证无损；`agent_bench` 两轮 159 个请求合计 decode 180.4 tok/s（接受长度 4.79，每步 26.5 ms；长回复每步 28.8 ms），4 路并发 258.3 tok/s，代码改写与多子 agent 编辑并发 332–382 tok/s；③`wo_a` 分组投影上限 16 → 64 行、`b12x` 默认 1–32 行（逐位相同）、草稿 `markov_w2` 单行补齐到 2 行走 SM120 Tensor Core（每步 −0.30 ms）。验证：56 项单测与 TSan / ASan 全过（顺带补上 `tests/ple_blocks_check.py` 模拟批的 `query_start_loc` 字段）；DeepSeek、GLM-5.3、Qwen3.8 三个模型的整模型回归（1/2 路照抄全 0/8、PPL、64K / 520K、异常客户端）、两轮 `agent_bench` 及各 15 分钟 dsh 真实任务（分别完成 34 / 46 / 72 个任务、20 篇笔记门色召回全 3/3、0 失败）全部通过，序号回绕与 SM86 模拟照抄 0/8，全程日志 0 错误。[报告](reports/2026-11-18-lossless-prefill-recall.md)
- 2026-11-14（v0.1.6）：跟进官方 SGLang main 084a5e9（27bc1a0 之后 592 个提交），XTier 运行时的代码不用改。依赖：FlashInfer 0.7.4、nvidia-cudnn-frontend 1.32.3、sgl-deep-gemm 0.2.8、sgl-flash-mla 1.0.5。17 个改了源码的被钩函数逐个对过，钩子指纹已更新。三个模型回归通过，decode 持平；DeepSeek 冷 prefill 快约 10%（64K 6,144–6,691、520K 6,761 tok/s，上游改了 DSv4 prefill 的分块），GLM、Qwen 持平。`tools/arch_check.py` 的模拟模式跟着 SGLang JIT 工具链的接口改了一处。换 FlashInfer 后第一次启动要编译内核，会慢几分钟。[报告](reports/2026-11-14-sglang-084a5e9.md)
- 2026-11-12（v0.1.5）：DeepSeek V4.1 可以同时跑 4 个请求，4 个同时合计 254 tok/s（每步 49.7 ms；原来最多 2 个同时，合计约
  175 tok/s），2 个同时 191 tok/s（每步 39.0 ms，原来 45 ms），只有一个请求时基本不变（每步 27.7–28.2 ms，原来 27.7 ms）。起因是 agent 会
  派子 agent：原来第 3 个请求要排队，子 agent 读进来的内容还会把主会话的缓存挤出只有一个上下文大的 KV 池。改了五处：
  ①`run-ds-xtier.sh` 的 `--max-running-requests` 2 → 4，多出的两档 CUDA 图和滑窗缓存占 0.37 GiB 显存。②启动台起服务时 KV 池从 512K 改成
  1M token（`KV_POOL`；单个请求的上下文上限仍是 512K）：多的 512K token 占 0.86 GiB，decode 时每层少 1 个热专家槽；约 37 万 token 的会话在
  3 个 8 万 token 的请求之后回来，缓存全在、首字 1.8 秒（512K 池被挤掉 12 万 token，要 20 秒）。③一次专家调用最多的 token 从 8 个改成
  16 个（`XTIER_SLOT_TOKENS`，三个模型都一样；一个槽最多 128 条路由，top-10 的 Qwen 是 12 个）：两个请求的 12 行验证原来分 8 + 4 两次
  调用，两个请求都用到的专家每次各算一遍，现在一次算完，固定验证下 2 / 4 个请求同时每步 45.3 → 42.0 ms、81.2 → 75.7 ms。④启动台的
  DSpark 验证默认从固定改成变长，成本表按这个版本重测、测到 4 个请求（`tools/sps_profile.py` 默认测 1–4 个）：每步时间按验证的行数
  6 行一档（6 / 12 / 18 / 24 行约 28 / 37–43 / 58–60 / 80 ms），请求多的时候少验一点更快。变长验证时启动脚本加上 SGLang 的
  `--speculative-dspark-align-verify-tokens-to-graph-tier`：选好档位以后把补齐出来的行换成真的草稿 token（那些行反正要算），4 个请求同时
  237–245 → 251–254 tok/s。`run-ds-xtier.sh` 单独运行时默认仍是固定验证，启动台上也可以选回固定。
  ⑤FP8 投影的小批量快内核改成 1–24 行都走（`XTIER_MXFP8_B12X_ROWS=1-24`；3、4 个请求的 15、18、20、24 行原来不在名单里，1–32 行两个
  内核的输出逐位相同）。修复：弹性热专家槽的低显存检查只看驱动报的空闲量，读完长提示后分配器缓存里的显存也算成了在用；1M 池下刚启动
  就读 128K 提示会触发，额外的槽被全部收回、10 分钟不加（单请求每步 30.9 对 28.2 ms），现在先清分配器缓存再判断。README 的 DeepSeek 行按新的默认重测：冷 prefill 64K / 500K 5,561–6,082 / 6,658–6,689，长回复
  每步 29.9 / 29.9 ms。验证：三个模型的整模型回归（照抄、PPL、64K / 520K、agent_bench、异常客户端）通过，DeepSeek 1–4 路照抄 0 错，
  4 个请求占满 512K 池、放不下时排队、1M 池占到 100 万 token 都正常；单层测试覆盖到 16 个 token 的调用，CPU 引擎的线程和内存检查
  0 报告。第二张卡当热专家池时一次调用仍是 8 个 token（没有真卡重测）；最小化配置（`ds41-mini-5090sim`）保持 2 个请求。
  [报告](reports/2026-11-12-ds-four-requests.md)
- 2026-11-11：DeepSeek V4.1 的 decode 每步少 0.6–0.8 ms，两个请求同时每步 52.3 → 44.0 ms（−16%）。重新剖了 decode 的一步：GPU 上的
  热专家、FP8 投影、词表头都已经按显存带宽（约 1.0–1.15 TB/s）在读权重，没有空间。剩下一处：FP8 投影的小批量快内核
  （FlashInfer b12x）只对 1、4、6 行开，DSpark 草稿模型的 5 行、两个请求同时的 10 和 12 行留在 CUTLASS 上，同样大小的 GEMM
  125–159 µs 对 39–41 µs。加速包的默认行数改成 1、4、5、6、10、12（`XTIER_MXFP8_B12X_ROWS`）：草稿模型一遍 3.03 → 2.20 ms，
  固定验证两个请求同时每步 52.3 → 44.0 ms；只换内核，实测两个内核的输出逐位相同，照抄 0 错。变长验证的
  成本表（`configs/ds41-pro5000-nps4/sps-table.json`）按新的耗时重测：8 个以上 token 的额外成本 22–26 → 15–18 ms。两个请求同时
  变长验证的吞吐基本没变（两个长回答合计 179 → 175 tok/s），固定验证追上来了：两个长回答合计 184 对 175 tok/s，采样聊天
  154 对 165 tok/s，两种验证现在差不多（原来变长验证快 17%）。README 的 DeepSeek 两行改用固定验证（启动台默认）重测：冷 prefill
  64K / 500K 5,554–6,122 / 6,656–6,681，长回复每步 29.6 / 29.5 ms（此前那两行是用测试机保存的变长验证
  测的）。MiniMax 的启动脚本保持原来的 1、4、6 行（暂停开发，没有重测）。新单测 `tests/ds_mxfp8_rows_check.py`。
  [报告](reports/2026-11-11-decode-step.md)
- 2026-11-11：DeepSeek V4.1 的冷 prefill 快 28–35%，decode 不变。启动台默认的 prefill 分块从 22K 改成 48K：每读一块，每层都要把不在
  热专家槽里的专家传上显卡，约 2.5 秒，和块里有多少 token 无关，块大了这段时间摊给更多 token（agent_bench 冷 prefill 64K / 500K
  4,107 / 4,893 → 5,268–5,886 / 6,576–6,600 tok/s，长回复每步 30.3 → 30.2–30.7 ms）。大块的 forward 多用的显存从热专家槽里让：每层
  基础槽 50 → 35，decode 时弹性热专家槽补回到 68；启动台按分块限制槽数（48K 至多 35、32K 至多 43、22K 及以下至多 50），关弹性时给出提示。
  「Prefill 中穿插 decode」默认 48 → 72 步：另一个请求仍保持约 20% 的速度，最长停顿 4.7 → 7.4 秒。520K 提示、两个请求占满 512K KV 池、
  两轮 agent_bench 实跑没有显存不足。GLM、Qwen 实测分块加大没有收益，不改；读长提示时让空闲的 CPU 分担 prefill
  （`XTIER_PREFILL_CPU_SHARE=1`，启动台 DeepSeek 卡片「CPU 分担 prefill」，**DeepSeek 默认开**）：路由少的专家块不上传，交给 CPU
  同时算，48K 分块下再快约 3%（agent_bench 开着两轮：冷 prefill 64K / 500K 5,246–6,230 / 6,620–6,721，长回复每步
  30.3–30.5 ms），22K 分块下快 7–10%，decode 不变，输出和关着时有微小差别（照抄 0 错）。GLM、Qwen 没有这条路径：把它们的
  大块 prefill 按专家拆给 CPU 实测更慢（128K 冷提示 GLM −33%、Qwen −6–11%），不开，代码没有合并。
  `run-ds-xtier.sh` 自己的默认值没有改。[报告](reports/2026-11-11-prefill-chunk.md)
- 2026-11-10（v0.1.4）：长提示在读时让另一个请求继续 decode。SGLang 调度时 prefill 优先，一个请求读 20 万 token 的冷提示时，另一个请求的 decode 停 40 秒左右。
  启动台加选项「Prefill 中穿插 decode」（SGLang 自带的 `--prefill-decode-interval`），**默认开**：每读完一块先让另一个请求 decode 若干步。默认挡
  （DeepSeek 48 步、GLM 64 步、Qwen 96 步）实测另一个请求保持约 22% 的速度，长提示首字晚 26–28%；没有请求在 decode 时不生效，单个请求的速度不变。
  弹性热专家槽在一个提示的两块之间不再加槽（原来每块之间加上、下一块前又释放，DeepSeek 每块白传 8.4 GiB；`XTIER_CACHE_ELASTIC_IDLE_CHUNK`）。
  新工具 `bench/interleave_probe.py`、测试 `tests/elastic_chunk_check.py`。详见[报告](reports/2026-11-10-prefill-interleave.md)。
- 2026-11-10（v0.1.3）：稳定性审阅后的修复，正常路径的行为不变：
  - 别的程序抢 CPU 时解码会慢十倍（专家线程占满几乎所有核，Linux 先按控制组分 CPU）：启动台给服务的 scope 设 `CPUWeight=10000`（`--cpu-weight`），
    登录会话里的程序用新的 `tools/low_cpu.sh` 起；
  - 解码循环里每步写盘的两样东西，盘卡住时解码跟着停：服务日志（启动台 `--log-dir` 放到可靠的盘）、SGLang 的指标文件（XTier 挪到 `/dev/shm`）；
  - 装钩子时出错直接退出，不再带着半套 XTier 起；DeepSeek FP4 prefill 失败后的重跑不再用过期的驻留记录（会段错误）；decode 里 CPU 调用失败直接终止，不再输出 NaN；
  - 冷存储：唯一副本记在存储自己的清单里，从别的目录启动不会再用读成零的专家重写记录；预留到一半失败时归还内存槽；`XTIER_COLD_UNITS` 两边解析一致；
  - 弹性槽分批释放（一次超过 2048 个会整个失败）；崩溃时不再把几百 GiB 的内存写进核心转储（`XTIER_CORE_DUMP=1` 恢复）；
  - 快速加载一开始就试 O_DIRECT；启动台显示服务退出的原因；`tools/check_sglang.py` 比对被钩函数的源码指纹和上游属性；
  - 新测试 `prefill_fp4_retry_check`、`cold_sole_copy_check`、`elastic_release_check`、`tests/engine_san.sh`，`bench/abuse_test.py`。

  详见[报告](reports/2026-11-10-stability-fixes.md)。
- 2026-11-06（v0.1.2）：跟进官方 SGLang main 27bc1a0（6162b07 之后 562 个提交）。依赖：sgl-deep-gemm 0.2.6、sgl-flash-mla 1.0.2、humming-kernels 0.1.18，
  新加 blake3，不再需要 flash-attn-4 和 kernels。XTier 跟着改了三处：
  - SM12x 上 DSv4.1 索引器继续用 DeepGEMM 的 fp8_fp4 MQA-logits（新钩子挂在 `v41_indexer.is_sm100`）：27bc1a0 把它收窄到 SM100 系列，SM120 改走
    torch / Triton 索引器后 520K prefill 慢 1.8 倍；
  - Engram：XTier 替换的 `EngramEmbedding.__init__` 补上 SGLang 新加的 `mxfp4`、`row_bytes`（NVMe 行表只支持 FP8 的表）；
  - 变长验证改用 SGLang 自己的按请求映射，删掉 #13 的两个钩子，`tests/engram_ragged_check.py` 改成检查 SGLang 的实现。

  三个模型回归通过：照抄、序号回绕、PPL、64K / 520K、dsh 15 分钟，另外模拟 SM86 跑了 DeepSeek。详见[文档](reports/2026-11-06-sglang-27bc1a0.md)。
- 2026-11-06（晚）：DeepSeek V4.1 的 DSpark 变长验证（`SGLANG_RAGGED_VERIFY_MODE=compact`）能跑对了：Engram 哈希按每个请求自己的历史算、低压缩比注意力
  按请求起点映射打包的 token（来自 [#13](https://github.com/a775828b-dot/xtier/pull/13)，感谢 [cyrus-xc](https://github.com/cyrus-xc)；控制台部分没有合并）。DS 启动脚本的验证模式可以通过环境变量指定。
  11-06 夜更正：当时的测试里成本表斜率为 0，compact 没有生效；配上本机实测的表（`tools/sps_profile.py`，启动台 DS 卡可选「变长」），
  单请求不变、两个请求同时快 17%，照抄 0 错。默认仍是 static，其他机器请先测表。
  `bench/copy_test.py`、`bench/agent_bench.py` 单个请求出错时记下来、最后非零退出。
  详见[文档](reports/2026-11-06-ds-compact-verify.md)。
- 2026-11-06（下午）：尾部跳过不再只管冷专家：decode 时 CPU 算的专家都可以跳（GPU 上的热专家照算，prefill 不跳，DSpark 草稿模型的层不动），
  写法改成「保留/总共」（`XTIER_TAIL_SKIP=5/6`；单写一个数、总数和模型的 top-k 对不上，启动时报错）。引擎加 `xtier_forward_decode`（mailbox 用）
  和 `xtier_tail_stats`，日志一行 `[xtier] tail skip K/N`。DeepSeek V4.1 Flash 1017 不卸载时 5/6 每步 −2.3%、4/6 −5.3%（GPU、CPU 两边已调平），
  默认关。详见[文档](reports/2026-11-06-tail-skip-cpu.md)。
- 2026-11-06：冷专家池的两个选项，从 Kimi K3.1 实验分支（`kimi-k31`，已归档）移植过来，都默认关，默认设置下以前的冷存储照常复用：
  - 分段（`XTIER_COLD_UNITS=3`）：每片再切成 gate、up、其余三段，一条记录 24 段由 `XTIER_COLD_PARTS` 按盘速分，盘数不是 4 块或盘速不一样时用，存储名加 `-u3`。
    `tools/cold_relayout.py` 把已有存储换成新布局（逐条读回比对，DS 268.9 GiB 用 116 s）。Kimi 上 4 块 PCIe 5.0 加 2 块傲腾按 5:5:5:5:2:2 分，decode +13.6%。
  - 尾部跳过（`XTIER_TAIL_SKIP=R`，会改变输出）：decode 一步里每个 token 都排在第 R 名以后的冷专家不读、不算，不重新归一化；`XTIER_TAIL_SKIP_EVAL=1`、
    `bench/ppl_eval.py --top N`、`bench/kl_compare.py` 测精度。DS 卸载 30%、R = 4 时每步冷读 −37%、decode 约 +5%，NLL 在波动内；Kimi R = 9 时 decode 2.1 倍。
  新测试 `tests/tail_skip_check.py`；`tests/cold_passes_check.py` 可以接任意块盘。详见[文档](reports/2026-11-06-cold-units-tail-skip.md)。
- 2026-11-01（v0.1.1）：修了 DeepSeek 在 RTX 30 / 40 系上第一个请求就崩（`Unsupported architecture for sparse decode fwd`）。SGLang 10-23 把 V4 后端改成
  经 `flash_mla_interface` 调 FlashMLA，XTier 10-30 跟进 6162b07 后，`packs/deepseek_v4` 的钩子还挂在旧入口上；旧入口还在，所以启动检查查不出
  （iounstone 发现，[#10](https://github.com/a775828b-dot/xtier/pull/10)）。修复后在 RTX PRO 5000 上模拟 SM86 跑整模型：照抄 0 错，NLL 1.19735（升级前 1.19867）。真卡还要等他确认。
  发布前清单加了模拟 SM86 这一步。
- 2026-11-01（v0.1.0）：全面代码审计后的修复。稳定性：DeepSeek 的 CUTLASS 内核在加载权重前编译（不再在第一个请求里现编、被内存守护杀掉）；换槽序号回绕；split
  prefill、混合 prefill、冷专家写盘的线程报错不再被吞；专家没加载全、钩子没生效、调度入口改名都在启动时报错；未知的 `XTIER_*` 启动时警告；测试 FAIL 一律非零退出，加
  `tools/repo_check.py` 和 CI。查明同一提示词重算 logprob 摆动来自 top-k 输出顺序，不是 bug；几项换槽参数和提示词预热 A/B 没有收益，默认不变。详见[文档](reports/2026-11-01-audit-fixes.md)。
  冷专家：池子换到 4 块 PCIe 5.0 盘，DeepSeek 卸载 10 / 20 / 30 / 40 / 50% 时 decode 每步 31.6 / 34.4 / 37.9 / 44.5 / 53.5 ms（不卸载 30.0）；`tools/cold_punch.py` 让大模型的专家只存一份
  （逐字节核对后在模型文件里打洞，DeepSeek 的副本 290 → 21 GiB，`--restore` 写回）。详见[文档](reports/2026-11-01-cold-pcie5.md)。
  文档：新增[文档目录](README.md)、[快速开始](quickstart.md)（从空机器到第一次请求，新环境实跑过）、[支持情况](support.md)（实际验证到什么程度）、[常见问题](faq.md)、[发布前检查清单](release-checklist.md)和英文版 [README](README.en.md)、[快速开始](quickstart.en.md)；
  `constraints.txt` 固定依赖版本，`tools/check_sglang.py --strict`；测速表的“官方 main”改叫“基线”，它带着 XTier 的混合推理，不是原版 SGLang。
- 2026-10-31：第二张卡可以不放模型、纯当热专家池（可选，`XTIER_GPU2_SLOTS=N|auto`，默认关；`TP=1`），给显存或速度不一样的两张卡用：
  主卡不变，信箱调度线程把主卡没命中、第二张卡有的专家交给它，结果经内存加回 CPU 输出，每次调用分给它多少专家自动调整。双 RTX 4090
  模拟 24 + 16 GiB：Qwen3.8 decode 57.3 / 55.9 tok/s（32K / 120K），同样配置的 TP 51.1 / 49.4，单卡 41.0 / 43.6；第二张卡约慢 1.2 倍时
  54.5 / 54.2。同样的专家放第二张卡和放主卡，单层结果逐位相同（Qwen3.8、GLM-5.3、DeepSeek V4.1）。真实异构卡还没测过。功能关时
  三个模型的照抄、PPL、长上下文与上次一致，dsh 连续 15 分钟无错。详见[文档](reports/2026-10-31-second-gpu-pool.md)。
- 2026-10-30（下午）：跟进官方 SGLang main `6162b07199`（10-22 的 `8cd3c494` 之后 592 个提交）。XTier 跟着改了 Engram 行放
  NVMe、MoE 方法的 top-k、Qwen PLE 分段 prefill；DeepSeek 的 prompt 改由上游用 deepseek-recipe 编码，删掉 `recipe_tokens`。测试过的
  提交写进安装步骤和 `xtier.SGLANG_COMMIT`，装的版本不同时启动会警告，`tools/check_sglang.py` 核对钩子目标与 import。三个模型照抄、
  PPL 与旧版一致，512K 不 OOM，dsh 连续 15 分钟无错。另外：快速加载支持 MoE 张量并行（双 RTX 4090 实测通过：分片与普通加载逐字节相同）；英伟达官方
  GLM NVFP4 检查点（NextN 层是 BF16）开 MTP 不再崩溃，草稿层的专家加载时转成 NVFP4 交给 CPU 引擎；启动台在 chroot 等没有用户
  systemd 的环境里退回 setsid。详见[文档](reports/2026-10-30-sglang-6162b07.md)。
- 2026-10-30：双卡张量并行（`TP=2`）实测通过：双 RTX 3090 上 Qwen3.8 decode +42–48%、120K 首字 −35%，照抄 0 错；修了
  `~/.cache` 是软链接时 SGLang 的 JIT 内核每次启动都重编（30 系单卡启动省约 5 分钟）。详见[文档](reports/2026-10-30-tp.md)。
- 2026-10-29（晚）：支持 RTX 30 系（SM86）：没有 FP8 硬件，FP8 一律读时软件解码（与硬件逐位相同），DeepSeek 的 FP8
  投影只量化权重；RTX 3090 实测 Qwen3.8 整模型照抄 0 错、120K 上下文。详见[文档](reports/2026-10-29-rtx30.md)。
- 2026-10-29：支持 RTX 40 系（SM89）：FP4 读时软件解码（与硬件逐位相同，不增加精度损失），三个模型的加速包补上 SM90
  以下的内核；RTX 4090 实测 Qwen3.8 整模型照抄 0 错、120K 上下文。详见[文档](reports/2026-10-29-rtx40.md)。
- 2026-10-28：decode 时可把一部分未命中的专家交给 GPU 代算（可选，`XTIER_DECODE_MISS_GPU`，默认关；启动台三张卡可选），
  给 CPU 比 PCIe 慢的机器用，结果与命中的专家相同。详见[文档](reports/2026-10-28-decode-miss-gpu.md)。
- 2026-10-27（下午）：快速加载（可选，`XTIER_FAST_LOAD=1`，默认关）：专家直接从模型文件或冷存储读进 CPU 引擎，仍是全部装好
  才报在线；DeepSeek 启动 472 → 186 s，卸载 30% 409 → 124 s。详见[文档](reports/2026-10-27-fast-load.md)。
- 2026-10-27：启动台新卡片「DeepSeek V4.1 Flash 1017 · 最小化」：32 GB 显存 + 128 GB 内存（模拟 RTX 5090），70% 的专家放硬盘，
  prefill 约 1,160、decode 约 30 tok/s。详见[文档](reports/2026-10-27-ds41-minimal.md)。
- 2026-10-26（晚）：冷专家卸载到硬盘（可选，`XTIER_COLD=1`），四个模型都能用；DeepSeek 卸载 30% 时 decode 每步 +44%。
  详见[文档](reports/2026-10-26-cold-experts.md)。
- 2026-10-26：弹性热专家槽（DeepSeek 每步 −4.3%、GLM −1.5%）；GLM 常备槽 60 → 58；启动台报在线前先预热；MiniMax-M3.1-Flash
  暂停开发。详见[文档](reports/2026-10-26-elastic-cache.md)。
- 2026-10-25：测速表改为官方 main 对加速包；Qwen 启动台默认用自动规划布局；热专家池可选用提示的路由预热（`XTIER_CACHE_PROMPT=1`，
  默认关）；修了 MiniMax 包钩子和 GC 冻结两个启动报错。详见[文档](reports/2026-10-25-prompt-warmup.md)。
- 2026-10-24（晚）：自动规划器第一版：本机测出各层 GPU / CPU 耗时，在显存预算内逐层定热专家槽数（`XTIER_CACHE_PLAN=auto`）；
  Qwen 启动时自动布局冷 prefill +2.4–2.9%，其余模型保留手工布局。详见[文档](reports/2026-10-24-planner.md)。
- 2026-10-24（下午）：MiniMax 固定 512K、KV 存 NVFP4（42.5 → 24 GiB），DSpark 按置信度截断验证（无损，agent decode +11%）。详见[文档](reports/2026-10-24-minimax-512k.md)。
- 2026-10-24（上午，二）：SM120 上 prefill 大小的 MXFP8 GEMM 改用 128×128 tile（输出逐位相同），MiniMax 64K 冷 prefill
  1,606 → 1,963 tok/s。详见[文档](reports/2026-10-24-ds-woa-minimax.md)。
- 2026-10-24（上午）：新模型 MiniMax-M3.1-Flash（SGLang M3.1 分支），加速包 agent 每步 70.6 → 59.5 ms；DeepSeek 索引器 decode
  走分页路径，每步 33.0 → 32.5 ms。详见[文档](reports/2026-10-24-ds-woa-minimax.md)。
- 2026-10-24（清晨）：DeepSeek 的 wo_a 保持 FP8（每步 33.9 → 33.0 ms，显存 −1.25 GiB），提示按 deepseek-recipe 分词；修了 TP 1
  下 NCCL 临时申请显存导致的 OOM。详见[文档](reports/2026-10-24-ds-woa-minimax.md)。
- 2026-10-24（夜）：测速统一用 agent 速度；启动参数补上生产的接口参数（缓存命中上报、工具调用解析）。详见[文档](reports/2026-10-24-qwen-kv-ds-agent.md)。
- 2026-10-24：控制台 `xtier/console/`：一个网页选模型、调参数、启动 / 停止，加模型只需加配置目录。详见[文档](console.md)。
- 2026-10-24：Qwen 默认 NVFP4 KV，省下的显存多放一层常驻（冷 prefill +0.5–1.4%）；DeepSeek 按生产 agent_bench 实测冷 prefill 快
  10–25%。详见[文档](reports/2026-10-24-qwen-kv-ds-agent.md)。
- 2026-10-23（夜）：通用投机解码包：GLM 用热词表拒绝采样和置信度截断，decode 93.0 → 95.6 tok/s（生产 84.8）。详见[文档](reports/2026-10-23-speculative-fp4kv.md)。
- 2026-10-23（晚）：512K prefill 追平生产：Qwen 125 → 102 s（生产 106 s），GLM 224 → 192 s（生产 201 s）。详见[文档](reports/2026-10-23-prefill.md)。
- 2026-10-23（晚）：DeepSeek 移植 Engram 提前查表和草稿词表头 FP8，decode 每步 −8%。详见[文档](reports/2026-10-23-ds-engram-prefetch.md)。
- 2026-10-23：README 测速表；加载不再换出，DeepSeek 启动 811 → 409 s。详见[文档](reports/2026-10-23-step3-ds-tables.md)。
- 2026-10-23：第 3 步：DeepSeek 跑通官方 main，通用 NVMe 表，GLM 的 FP8 权重，双卡准备。详见[文档](reports/2026-10-23-step3-ds-tables.md)。
- 2026-10-23：第 2 步：后端、热专家缓存、GPU prefill 在官方 main 上跑通 Qwen 与 GLM。详见[文档](reports/2026-10-23-step2-qwen.md)。
- 2026-10-23：第 1 步：CPU 引擎迁入 `csrc/`，三个模型的真实层与 lkqmoe 0.5.6 逐位一致（`bench/results/engine-ab-20261023.json`）。
