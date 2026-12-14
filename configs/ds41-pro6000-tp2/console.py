"""XTier console entry: DeepSeek V4.1 Flash 1017 on 2×RTX PRO 6000 Blackwell 96 GB (SM120), TP=2.

Hardware topology (measured on a dual-socket EPYC 9575F host, 2 NUMA nodes, 64 physical cores/socket,
~566 GiB DDR5, SYS PCIe interconnect without NVLink):

  GPU0 -> NUMA node 0 (48 expert threads, 16 physical cores reserved for scheduler/host tasks)
  GPU1 -> NUMA node 1 (48 expert threads, 16 physical cores reserved for scheduler/host tasks)

Key SM120 TP=2 choices (XTier v0.1.16 + SGLang 58859cd81a):
- One TP rank per NUMA node (`XTIER_TP_NODES=0|1`, `--numa-node 0 1`, `SGLANG_NUMA_BIND_V2=0`) with
  `--disable-custom-all-reduce` (no P2P/NVLink across sockets).
- DSpark `compact` verification backed by the 54-cell C1–C4 SPS table (`sps-table.json`, `SLOT_TOKENS=24`,
  `XTIER_MXFP8_B12X_ROWS=1-32`, `XTIER_GPU_PREFILL_MIN=640`, `XTIER_HYBRID_PREFILL_MAX=640`,
  `--enable-deepseek-v4-fp4-indexer`), with `XTIER_RECALL=1` synchronized across TP ranks (PR #24).
- 144 resident hot expert slots/layer (50.43 GiB/rank), `32K` prefill chunks, `1M` context with RoPE
  extension + `2M` shared KV pool, `interleave=16`, and `cpu_share=off`.
- RAM Engram host table (`--engram-config '{"placement":"cpu"}'`) by default for >=512 GiB hosts, with
  `nvme-4`/`nvme-8`/`nvme-16` options (`XTIER_ENGRAM_ROWS=nvme`) for smaller-memory hosts.
"""

import os
from pathlib import Path

from xtier.console.core import (common_options, elastic_option, interleave_option, interleave_tags,
                                kv_offload_args, kv_offload_env, kv_offload_option, kv_offload_tags,
                                share_env, share_option, share_tags)

HERE = Path(__file__).resolve().parent
RUN = HERE / 'run-ds-xtier.sh'
SPS_TABLE = HERE / 'sps-table.json'
POOL = 2097152


def _common():
    options = common_options('DSpark', threads=('48', '32'), contexts=('1048576', '524288', '262144'))
    context = next(o for o in options if o['key'] == 'context')
    context.update(label='上下文 · KV 池 2M', hint=(
        '单请求上下文上限。加速包开启时所有请求共用的 KV 池保底 2,097,152 token（2M），'
        '多 Agent / 子会话并行不易互相挤出；基线模式按单上下文等大分配。'
        '1M 窗口通过 max_position_embeddings=1049088 与 +512 保留槽兼容 DSpark 超前预测'))
    threads = next(o for o in options if o['key'] == 'threads')
    threads.update(hint=(
        '每 rank 的 CPU 专家线程数。每卡独占一个 NUMA 节点（如双路 EPYC 9575F 每 socket 64 物理核），'
        '48 为每 socket 留出 16 个物理核给调度器、Python 与系统任务；32 核 CPU 主机可选 32'))
    return options


MODEL = {
    'id': 'ds41-pro6000', 'order': 55,
    'name': 'DeepSeek V4.1 Flash · 2×PRO 6000 TP2', 'code': 'DSV4.1-PRO6K',
    'port': 18193, 'served': 'DeepSeek-V4.1-Flash-1017', 'spec': 'DSpark',
    'arch': '40 层 + 3 层 DSpark 草稿 · 384 专家/层 · TP=2 SM120 FP4 索引器 + MXFP4',
    'hardware': '2×RTX PRO 6000 96GB SM120（一卡一 NUMA 节点）· 2×EPYC 9575F · ≥512 GiB（或 NVMe Engram）',
    'ready_timeout': 2400,
    'bench': {'kind': 'agent', 'dec': '267.3', 'pre': '12418 / 13524',
              'title': 'agent 速度（agent_bench v0.1.16 一轮实测）：decode = 长回复(>=300 tok) 267.3 tok/s / 16.77 ms/步（全部 89 请求 280.9 tok/s / 16.23 ms/步，decode_speed 4 并发 355.0 tok/s），prefill = 64K / 500K 冷 prefill（12418 / 13524 tok/s）'},
    'options': _common() + [
        {'key': 'verify', 'label': 'DSpark 验证', 'default': 'compact',
         'choices': [['compact', '变长（compact）· 实测 · 54 格成本表'], ['static', '固定（static）']],
         'hint': '变长（compact）：按同目录实测 54 格 C1–C4 成本表（sps-table.json）为并发请求动态规划'
                 '验证 token 数并补满到 CUDA 图档位；固定（static）作为同包回退，适合不适用本成本表的环境',
         'off_when': [{'spec': 'off'}]},
        {'key': 'recall', 'label': '上下文草稿检索', 'default': 'on', 'switch': True,
         'choices': [['on', '开 · 上下文记忆草稿（TP 同步）'], ['off', '关']],
         'hint': '在主机内存索引当前会话与近期回复后缀，经 TP 跨卡同步 recall_hot 预算后送入 DSpark 逐词无损验证',
         'off_when': [{'packs': 'off'}, {'spec': 'off'}]},
        {'key': 'engram', 'label': 'Engram 放置', 'default': 'ram',
         'choices': [['ram', '内存（RAM）· 默认 · ≥512 GiB 主机'],
                     ['nvme-4', 'NVMe 行存 · 4 GiB 缓存'],
                     ['nvme-8', 'NVMe 行存 · 8 GiB 缓存'],
                     ['nvme-16', 'NVMe 行存 · 16 GiB 缓存']],
         'hint': '内存模式使用原生 --engram-config cpu 常驻主机内存（约 189 GiB，免 NVMe I/O）；'
                 '内存低于 512 GiB 的主机可选 NVMe 行存（XTIER_ENGRAM_ROWS=nvme）'},
        elastic_option('off', '可选有界弹性热槽：以常驻槽为基线，decode 最高扩至 160 槽 / 预留 16 GiB 显存；'
                              '2×96 GB 默认常驻 144 槽已留足余量，默认关'),
        {'key': 'slots', 'label': '热专家槽 / 层', 'default': '144',
         'choices': [['144', '144 · 实测（50.4 GiB/卡）'],
                     ['128', '128（44.8 GiB/卡）'],
                     ['96', '96（33.6 GiB/卡）']],
         'hint': '每卡每层常驻 GPU 的热专家槽数（约 0.35 GiB/槽/卡），2×96 GB 显存下 144 槽兼顾高命中率与早期 A/B 调优约 8.3 GiB 余量',
         'off_when': [{'packs': 'off'}]},
        {'key': 'chunk', 'label': 'Prefill 分块', 'default': '32768',
         'choices': [['32768', '32K · 实测'], ['16384', '16K'], ['49152', '48K · 显存峰值更高']],
         'hint': 'TP=2 下 32K 分块相对 16K 可显著降低预填墙钟并保持充足显存余量；48K 吞吐提升有限且显存余量收紧',
         'off_when': [{'packs': 'off'}]},
        share_option('off', '长提示读入时 CPU 分担部分专家；双 RTX PRO 6000 SM120 早期 A/B 调优实测冷 prefill 反而慢 2.9–4.6%，默认关（100% 无损）'),
        interleave_option([['16', '每块后穿插 16 步 · 实测（混跑 228.8K：decode 约 27 tok/s，最长停顿 2.25 s，首字 +6.1%）'],
                           ['4', '每块后穿插 4 步'], ['32', '每块后穿插 32 步']], '16',
                          '长提示 prefill 每块（32K）后强制穿插 N 步 decode，防止在跑请求长时间卡顿；'
                          '实测 228.8K 冷提示混跑（interleave=16）：在跑请求保持 6.66 chunks/s（约 27.0 tok/s）、'
                          '最长停顿 2.252 s，插入请求首字仅增 6.1%（15.997 → 16.966 s）'),
        kv_offload_option(),
    ],
    'notes': [
        {'when': {'packs': 'off'},
         'text': '基线（关加速包）：Triton 块 FP8、32K 分块、144 槽、不开 Engram 预取 / 草稿 FP8 头 / Recall / SM120 融合索引器'},
        {'when': {'packs': 'on', 'chunk': '49152'}, 'warn': True,
         'text': '48K 分块显存余量较紧（早期 A/B 调优峰值约 90.5 GiB/卡 / 92,626 MiB），且 prefill 吞吐较 32K 接近饱和；建议保持默认 32K'},
        {'when': {'engram': 'ram'},
         'text': 'RAM Engram 常驻约占 189 GiB 主机内存（整机常驻 RSS 约 480 GiB）；首次冷启 FlashInfer/CuTe JIT 编译建议设 MAX_JOBS=1 或提前预热，主机内存不足 512 GiB 请改选 NVMe 行存'},
    ],
}


def _engram_cache_gib(o):
    return o['engram'].split('-', 1)[1] if o['engram'].startswith('nvme-') else ''


def build(o, port):
    """(environment additions, argv): wire all declared options into run-ds-xtier.sh env and flags."""
    base = o['packs'] == 'off'
    spec = o['spec'] == 'on'
    chunk = '32768' if base else o['chunk']
    slots = '144' if base else o['slots']
    kv_pool = o['context'] if base else str(max(int(o['context']), POOL))
    env = {
        'PORT': str(port),
        'CONTEXT': o['context'],
        'KV_POOL': kv_pool,
        'XTIER_THREADS': o['threads'],
        'DSPARK': '1' if spec else '0',
        'CHUNK': chunk,
        'PREFILL_TOKENS': chunk,
        'XTIER_CACHE_SLOTS': slots,
        'PDI': '0' if o['interleave'] == 'off' else o['interleave'],
    }
    if (cache_gib := _engram_cache_gib(o)):
        env.update(ENGRAM='nvme', XTIER_ENGRAM_CACHE_GIB=cache_gib)
    else:
        env['ENGRAM'] = 'ram'
    if base:
        env.update(
            XTIER_FP8_CONFIGS='0', FP8_GEMM='auto', XTIER_MXFP8_B12X_ROWS='',
            XTIER_ENGRAM_PREFETCH='0', XTIER_DRAFT_LMHEAD_FP8='0', XTIER_ENGRAM_LOOKAHEAD='0',
            XTIER_DS_MARKOV_PAD2='0', XTIER_RECALL='0', XTIER_DS_MHC_BF16X3='0',
            XTIER_DS_MHC_INPLACE='0', XTIER_DS_SM120_INDEXER='0', XTIER_DS_MXFP8_AUTOTUNE='0',
            XTIER_DS_SKIP_INTERMEDIATE_SWA_REPLAY='0', XTIER_DS_WO_A_PREFILL='0',
            XTIER_CACHE_ELASTIC='0', XTIER_GPU_PREFILL_MIN='1024', XTIER_HYBRID_PREFILL_MAX='1024',
        )
    else:
        if o['elastic'] == 'on':
            env.update(
                XTIER_CACHE_ELASTIC='1', XTIER_CACHE_ELASTIC_BASE='1.0',
                XTIER_CACHE_ELASTIC_MAX_SLOTS='160', XTIER_CACHE_ELASTIC_RESERVE_GIB='16',
                XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB='1.6',
            )
        else:
            env['XTIER_CACHE_ELASTIC'] = '0'
        if spec:
            env['XTIER_RECALL'] = '1' if o.get('recall', 'on') == 'on' else '0'
        env.update(share_env(o))
    if spec:
        env['SGLANG_RAGGED_VERIFY_MODE'] = o['verify']
        if o['verify'] == 'compact':
            env['SPS_TABLE'] = str(SPS_TABLE)
    model = os.environ.get('XTIER_MODEL_PATH') or os.environ.get('M')
    if model:
        env['M'] = model
    draft = os.environ.get('DRAFT_MODEL')
    if draft:
        env['DRAFT_MODEL'] = draft
    env.update(kv_offload_env(o))
    return env, [str(RUN), *kv_offload_args(o)]


def tags(o):
    """Extra parts of the server's label, reflecting the active card options."""
    out = []
    if o['packs'] == 'on' and o['elastic'] == 'on':
        out.append('elastic')
    if o['spec'] == 'on':
        out.append(f"{o['verify']} verify")
    if o['packs'] == 'on':
        if o['spec'] == 'on' and o.get('recall', 'on') == 'on':
            out.append('Recall')
        out += share_tags(o)
    if (cache_gib := _engram_cache_gib(o)):
        out.append(f'Engram NVMe {cache_gib}G')
    return out + interleave_tags(o) + kv_offload_tags(o)
