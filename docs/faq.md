# 常见问题

按症状分类，日志里的原文可以直接搜。[回到文档目录](README.md)

## 安装和启动

### 日志警告 `is tested with SGLang main`

XTier 每次只认一个测试过的 SGLang 提交（[xtier/__init__.py](../xtier/__init__.py) 的 `SGLANG_COMMIT`）。版本不同时服务还能起来，但可能有钩子挂不上。运行 `python tools/check_sglang.py` 看具体是哪些；最稳的是 checkout 这个提交，步骤见[快速上手](../README.md#快速上手)。

### 启动直接退出：`hooks not applied` 或 `has no run_scheduler_process`

这个 SGLang 和 XTier 对不上。继续跑的话加速项会悄悄消失，甚至退回官方路径，所以直接退出。处理方法同上。不想用 XTier 时去掉 `XTIER=1`。

### 启动直接退出：`setting up XTier failed`

XTier 装钩子时出错了，原因在同一行，比如 `unknown packs ['deepseek']` 是 `XTIER_PACKS` 写错了（应为 `deepseek_v4`），上面几行是完整的出错位置。SGLang 会把插件的异常记一行日志然后继续启动，服务就带着半套 XTier 跑，几十秒后报一个不相干的错（比如显存不足），所以 XTier 在这里直接退出。

### 日志有 `settings XTier does not know are ignored`

环境变量拼错了，或者这个开关已经删掉。开关的名字和默认值见 [xtier/config.py](../xtier/config.py)。

### 启动脚本说路径不存在

`configs/` 大多数脚本开头的 `D=`（SGLang 环境）、`M=`（模型目录）、`P=`（档案和草稿）是测试机的路径，要改成自己的。[qwen38-rtx4090-3090](../configs/qwen38-rtx4090-3090/README.md) 和 [glm53-2x5070ti-zen2](../configs/glm53-2x5070ti-zen2/README.md) 可以直接用环境变量指定。启动台调用的就是这些脚本，也要先改。

### 第一次启动很久，日志停在 `building FlashInfer modules`

FlashInfer 的内核在加载权重之前编译，好过在第一个请求里现编。从零编译要几分钟（DeepSeek 实测 365 秒、4,300 CPU 秒），每个编译任务约 4–6 GiB 内存，并发数按可用内存自动限制。编好后有缓存，下次不用再编。

`XTIER_PREBUILD=0` 可以关，但编译会推迟到第一个长 prefill 请求里，那时内存可能已经不够。

### 每次启动都重新编译

一般是 `ninja` 变了：FlashInfer 靠 ninja 判断要不要重编，虚拟环境里的 ninja 和系统的版本不同，切换一次就全部重编。启动服务时 `PATH` 要保持一致，不要有时激活虚拟环境、有时不激活。

### 日志有 `post-warmup freeze_gc failed`，请求返回 502 或空内容

环境里设了 `http_proxy`：服务发给自己的请求和本机的 curl 都走了代理。启动服务和发请求之前 `export no_proxy=127.0.0.1,localhost`。

### 流式推理刚发出就断开 / 空回复，或日志出现 `min_p is not supported with DSPARK speculative decoding`

SGLang 的 DSPARK 投机解码不支持 `min_p > 0`（`min_p=0` 正常）。部分客户端预设默认会携带 `min_p`（例如 `0.05`），服务端会先返回 `HTTP 200`，再在 SSE 首帧里返回错误并立刻发 `[DONE]`；不解析 SSE `error` 字段的客户端会直接表现为连接断开或空输出。在客户端将 `min_p` 设为 `0` 或关闭即可。

## 内存和显存

### 日志有 `mem_guard: MemAvailable ... killing process group`

主机可用内存低于下限（启动台默认 20 GiB），内存守护停掉了服务，避免把机器推进 swap 或 OOM killer。这一行的 `largest` 列出了占内存最多的进程，日志在模型日志旁边的 `.guard.log`。

先看是不是别的进程占的；如果就是模型放不下，查 README 的[所需内存表](../README.md#冷专家卸载到硬盘)，开冷专家卸载。启动台的 `--mem-guard-gib` 可以改下限。

### 显存不够

按省显存多少，依次试启动台的这些选项：

- **热专家槽 / 层**（`XTIER_CACHE_SLOTS`）：每少一个槽，省“层数 × 每个专家大小”的显存。
- **Prefill 分块**：分块越小，prefill 的缓冲越小，长 prefill 会变慢。
- **上下文 / KV 池**：上下文越短，KV 占得越少。

启动前也看看 GPU 上有没有别的进程。启动台发现别的进程占着超过 2 GiB 时不会启动。

### 模型比内存还大

开冷专家：内存只放一部分专家，其余放 NVMe，用到时读回来（`XTIER_COLD=1`）。卸载比例和速度的关系见[实测表](../README.md#deepseek-v41-flash-1017卸载比例与速度)，用法和盘的要求见[设计文档](design-cold-experts.md)。

注意力、嵌入这些非专家部分必须放显存，它们比显存还大时，冷专家也救不了，要换更大的卡或用多卡。

### WSL2 / Windows 下锁页失败（`cudaHostRegister` 报错）或锁页内存受限

Windows / WSL2 的 WDDM/dxg 驱动对 `cudaHostRegister` 锁页总量有严格上限，默认给全部模型权重锁页（100–300+ GiB）会触发失败。现在可以按需限额或关闭锁页：

- **`XTIER_PIN_BUDGET_GIB=N`**：给主机锁页设上限（单位 GiB，留空不限，裸机行为不变；`0` 表示全部不锁页）。
- **`XTIER_PREFILL_PIN=auto|0|1`**（默认 `auto`）：在 `auto` 下锁页达到预算或被系统拒绝时，未锁页的层自动退化为小的双缓冲锁页中转区上传（`XTIER_PIN_BOUNCE_MIB`，默认 64 MiB，如连中转区也不能锁页则自动回退到普通 pageable H2D），不再让启动崩溃；设为 `0` 可直接跳过全部锁页；设为 `1` 为严格模式。
- 分片未锁页时，`XTIER_DECODE_MISS_GPU` 会自动关闭并打印一次性提示；MXFP4/MXFP8 下如需省锁页，用 `XTIER_PREFILL_PIN=0` 或 `XTIER_PIN_BUDGET_GIB`，不要用 `XTIER_PREFILL_FROM_SHARDS=0`。

## 冷专家和只存一份

### 冷专家池用什么盘

看大块读的带宽，不看 4K IOPS。每次缺失要读一个完整专家，并且要等最慢的那块盘，所以尽量用几块同型号的盘。4 块 PCIe 5.0 盘实测每次缺失多花约 0.5 ms。

**一定要做几分钟的持续读测试**：无 DRAM 的 HP FX700 满速读约 100 秒后塌到约 60 MB/s，几秒钟的短测看不出来。

### 启动台的冷专家选项是灰的，提示“本机没有冷专家盘目录”

卡片里的 `COLD_PATHS`（[configs/ds41-pro5000-nps4/console.py](../configs/ds41-pro5000-nps4/console.py)）是测试机的目录。改成自己每块盘上的目录并建好，再重启启动台。

### 只存一份之后，还能换卸载比例吗

能。冷存储存的是全部专家，改 `XTIER_COLD_FRACTION` 不用重写。

### 启动报 `the checkpoint no longer holds its experts`

这个模型目录打过洞（目录里有 `XTIER-COLD-ONLY`），专家只在冷存储里，而这次启动的配置没法从冷存储加载。报错是有意的，否则会读到全零的权重。检查三件事：

- `XTIER_COLD=1` 和 `XTIER_FAST_LOAD=1` 都开着；
- `XTIER_COLD_PATHS` 和打洞时一样，盘都挂上了；
- 这一层是部分缓存的层（热专家槽大于 0，且小于专家数）。

想恢复完整的模型文件：`python tools/cold_punch.py 模型目录 --restore`。

### 启动报 `holds the only copy of its experts` 或 `expert tensors read as zeros`

这次启动用的模型目录和冷存储里的记录对不上，而这些记录是专家唯一的一份（打过洞）。常见原因是从另一个目录启动：同一模型的变体、没带 `XTIER-COLD-ONLY` 的目录副本。这种目录的专家张量读出来是零，以前会拿这些零把记录整个重写一遍。现在冷存储自己记着哪些层是唯一副本（清单里的 `only`，旁边的 `KEY.only`），一律不重写；没有这个记号的旧存储，看到专家张量是零也不写。

从打洞的那个目录启动（开 `XTIER_FAST_LOAD=1`），或者先 `python tools/cold_punch.py 那个目录 --restore` 把专家写回去。

### 单 NUMA 机器挂多块冷盘（如 4 块 NVMe），怎么让所有盘一起出力

默认 `XTIER_COLD_UNITS=auto` 在逻辑 NUMA 节点数小于冷盘数时，会自动启用 3 段或 4 段切分（如 1 NUMA + 4 块盘自动选 `4`，把每个专家均匀铺到全部 4 块盘上，兼容 `cold_punch.py` 和 `cold_relayout.py`）。也可以显式设 `XTIER_COLD_UNITS=4`，或用 `XTIER_SPLIT_NODES=4` 把单 NUMA 逻辑拆成 4 个节点分片。多 NUMA 机器（节点数 ≥ 盘数）下 `auto` 保持不分段（`1`）。

### 启动报 `O_DIRECT` 错误（`EINVAL`）或 `.lock is held by another process`

- **`O_DIRECT` / `EINVAL`**：冷存储读写使用 `O_DIRECT`。在 WSL2 下请把 `XTIER_COLD_PATHS` 放在 WSL2 内的 ext4 磁盘上，不要放在 `/mnt/c` 等 9p/drvfs 路径下。
- **`.lock is held by another process`**：冷存储有跨进程文件锁（`KEY.lock`），禁止两个进程同时重写同一冷存储，也禁止在推理服务未停止时运行 `tools/cold_punch.py` 或覆写目标的 `tools/cold_relayout.py`。先停掉占用的服务进程再执行。

### 打洞之后有什么风险

冷存储成了唯一一份，任何一块盘坏了都要重新下载模型。没有 XTier 的官方 SGLang 不能加载打洞后的目录。TP 下不能打洞。

## 速度和精度

### 比 README 的测速表慢

- **先比硬件**：表是 RTX PRO 5000 72GB + 2× EPYC 9334（NPS4）+ 384 GiB DDR5 上测的。DeepSeek 和 GLM 的 decode 主要受 CPU 内存带宽限制，Qwen 主要受 GPU 限制。
- **再比测法**：表里的 decode 只算长回复（≥ 300 token），用 [bench/agent_bench.py](../bench/agent_bench.py) 可以同样测一遍。token/s 还受投机接受率影响，比较时看每步耗时更稳。
- **看线程数**：`XTIER_THREADS` 要是 NUMA 节点数的倍数。
- **启动后第一个长请求会慢几秒**（64K 实测多 2.6–7 s），第二个开始才是正常速度。

### 解码突然慢了十倍，别的程序一停又恢复

模型在线时，同一台机器上有吃 CPU 的程序在跑（编译、测试脚本、渲染），哪怕它是 `nice 19`。专家的 CPU 线程占满了几乎所有核，每层都要等所有线程算完，一个核被抢，整层就跟着等。Linux 先按控制组分 CPU 时间：ssh 登录会话和跑服务的用户管理器（`user@UID.service`）是同级的两个组，在同一个核上各拿一半，进程自己的 nice 值和调度类只在组内起作用。实测 DeepSeek 空闲 37 步/秒，16 个 `nice 19` 的忙循环让它掉到 3.5，落在专家线程的核上时 0.4。

- 启动台起服务时给它的 scope 设了 `CPUWeight=10000`（`--cpu-weight`，0 不设），同一个用户管理器下的其他服务抢不动它。
- 从登录会话跑吃 CPU 的东西，用 `tools/low_cpu.sh 命令`：放进 CPU 权重为 1 的 scope，模型只慢百分之几，那个程序拿模型剩下的 CPU。`LOW_CPU_CPUS=` 可以再限定到没有专家线程的核。
- 想一劳永逸，用 root 给 `user@UID.service` 设高权重，或者把系统服务和登录会话的 `AllowedCPUs` 限到没有专家线程的核。

### 解码停了几十秒到两分钟，然后自己恢复

先看内核日志里有没有盘超时：`journalctl -k | grep -i "nvme.*timeout"`。解码循环里有两样东西每步都写盘，盘不响应时写的那一下卡住，解码就跟着停，盘恢复后接着跑：

- **服务日志**，同步写。实测把日志所在的文件系统冻结 15 秒，解码就停 15 秒。日志要写在可靠的盘上：启动台 `--log-dir`（默认在 `--state-dir` 下）。
- **SGLang 的指标文件**（`--enable-metrics`），每个进程通过内存映射写，默认在 `/tmp` 下。XTier 现在把它们放到内存盘 `/dev/shm/xtier-metrics-UID/`（自己设了 `PROMETHEUS_MULTIPROC_DIR` 时不动）。

盘本身的问题（比如进出自动省电时超时）另外处理。

### 进程崩溃后 `/var/crash` 里没有完整的内存转储

XTier 让服务进程崩溃时只转储线程的寄存器，不写内存（`/proc/self/coredump_filter` 设为 0）。服务进程的内存是几百 GiB，Ubuntu 的 apport 不管 `ulimit -c` 都会把它写进系统盘的 `/var/crash`，写的那几分钟里进程不退出、显存不释放，服务也起不来。出错位置看服务日志。确实要完整转储时设 `XTIER_CORE_DUMP=1`。

### 温度 0，两次输出不完全一样

不是 bug。top-k 内核（SGLang 的 `fast_topk`）输出的集合相同，但顺序取决于原子竞争，浮点累加的舍入跟着变，逐层放大。大多数时候没有影响，在两个 token 分数很接近的地方偶尔会翻一个（比如照抄时漏一个词）。

判断精度看 [bench/ppl_eval.py](../bench/ppl_eval.py) 的 PPL 均值，不要看单次输出。

### 开了冷专家，输出和不开时不一样

原因同上。冷专家的结果差在 FP32 末位，照抄 0 错、NLL 在两次启动之间的波动内，见[报告](reports/2026-11-01-cold-pcie5.md)。

### 多卡（DP+TP）移植 SM120 DSA 索引器（`dsa_indexer_sm120.py`）怎么操作、避免卡顿

早期版本的 `_finish_positions_to_slots_kernel` 把 `BATCH`、`K`、`SENTINEL`（即 `lmax`）等动态参数误标成 `tl.constexpr`，在非图/预热/eager decode 下每步 `lmax` 变化都会触发 Triton + LLVM + `ptxas` 重编译；多卡 Attention-DP+TP 全局锁步时，各分片并发编译还会瞬间吃光容器内存并把整机拖进长达数分钟的停顿。`bf19e82` 起已彻底修复，移植到多卡仓库按以下 5 步操作：

1. **同步最新文件**：整体同步 `xtier/packs/deepseek_v4/dsa_indexer_sm120.py` 与 `xtier/packs/deepseek_v4/sm120_dsa_indexer_csrc/`（确认 `_finish_positions_to_slots_kernel` 仅 `RATIO`、`BLOCK` 为 `tl.constexpr`，且带 `do_not_specialize=['BATCH', 'K', 'SENTINEL', 'OUT_WIDTH', 'IDX_STRIDE', 'TABLE_STRIDE', 'PAGE_STRIDE']`）。
2. **核对多卡高并发预热下限与图安全守卫**：保留 `_PREWARM_MIN_ROWS = 64`（若单 DP 图最大行数超过 64 则按需调大），并保留 `_decode_ws_ready()` 对 `_LOGITS` 的容量校验与 `_decode_logits()` 的 `is_current_stream_capturing()` 拦截，防止懒捕获把 CUDA Graph 私有内存池泄漏进全局 `_LOGITS`。
3. **移除旧版 paged indexer 钩子**：如果目标仓库还挂着旧的 `paged_indexer.py`，直接从 `install()` 中移除，避免与 `dsa_indexer_sm120.py` 冲突。
4. **清理旧 Triton 缓存并验证编译数**：升级前清理历史 `~/.triton/cache`（可先用 `grep -rl _finish_positions_to_slots_kernel ~/.triton/cache | wc -l` 确认旧版是否堆积了大量重复缓存；修复后整个服务生命周期每个 `(RATIO, BLOCK)` 严格只编译 1 次）。
5. **异常排查应急开关**：如多卡排障需临时二分，可设 `XTIER_DS_SM120_INDEXER_DECODE=0`（只保留 prefill 加速）或 `XTIER_DS_SM120_INDEXER=0` 退回官方路径；上线前建议跑 `python tests/ds_sm120_indexer_check.py` 验证零重编译与图内存池回归。

### MiniMax 还能用吗

代码还在，但 2026-10-26 起暂停开发，新版本没有再测过，也需要 SGLang 的 M3.1 分支（PR #45925）。
