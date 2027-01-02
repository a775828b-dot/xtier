"""XTier console entry: DeepSeek V4.1 Flash on 2×RTX PRO 5000 Blackwell 72 GB (SM120), TP=2.

Targeted at dual-socket EPYC + 384 GiB DDR5 (NPS4 or NPS1) hosts with two RTX PRO 5000 72 GB cards:
- Auto-detects 4-node NPS4 (`XTIER_TP_NODES=0,1|2,3`, `--numa-node 0 2`) vs 2-node NPS1 (`0|1`, `0 1`).
- Defaults Engram to NVMe row store with 8 GiB row cache (`nvme-8`) so <512 GiB hosts stay zero-swap,
  while keeping `nvme-4`, `nvme-16`, and `ram` choices.
- 104 resident hot expert slots/layer (~36.4 GiB/card) with bounded elastic growth up to 136 slots
  (14 GiB VRAM reserve), 64K prefill chunks (auto-benefiting from Layer-Major TP=2, proportional interleave, and concurrent chunk capping),
  `interleave=24`, DSpark `compact` verify + TP-synced Recall, and `kvoffload='off'` by default.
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
    options = common_options('DSpark', threads=('56', '48', '32'), contexts=('1048576', '524288', '262144'))
    context = next(o for o in options if o['key'] == 'context')
    context.update(label='上下文 · KV 池 2M', hint=(
        '单请求上下文上限。加速包开启时所有请求共用的 KV 池保底 2,097,152 token（2M），'
        '多 Agent / 子会话并行不易互相挤出；基线模式按单上下文等大分配。'
        '1M 窗口通过 max_position_embeddings=1049088 与 +512 保留槽兼容 DSpark 超前预测'))
    threads = next(o for o in options if o['key'] == 'threads')
    threads.update(hint=(
        '每 rank 的 CPU 专家线程数。双路 64 核主机每路默认 56 线程（为调度器与系统任务留出核心），'
        '也可按核数选择 48 或 32'))
    return options


MODEL = {
    'id': 'ds41-pro5000-tp2', 'order': 56,
    'name': 'DeepSeek V4.1 Flash · 2×PRO 5000 TP2', 'code': 'DSV4.1-PRO5K-TP2',
    'port': 18194, 'served': 'DeepSeek-V4.1-Flash', 'spec': 'DSpark',
    'arch': '40 层 + 3 层 DSpark 草稿 · 384 专家/层 · TP=2 Layer-Major + SM120 FP4 索引器 + MXFP4',
    'hardware': '2×RTX PRO 5000 72GB SM120（NPS4/NPS1 自动绑核）· 双路 EPYC · ≥384 GiB（NVMe Engram 默认）',
    'ready_timeout': 2400,
    'bench': {'kind': 'agent', 'dec': '— (待双卡实测)', 'pre': '— (64K Layer-Major TP2)',
              'title': '2×RTX PRO 5000 72GB TP=2 生产预设（NPS4/NPS1 自动绑核 + NVMe 8G Engram + 104->136 弹性热槽 + Layer-Major TP=2，待双卡真机实测填入）'},
    'options': _common() + [
        {'key': 'verify', 'label': 'DSpark 验证', 'default': 'compact',
         'choices': [['compact', '变长（compact）· 54 格 C1–C4 成本表'], ['static', '固定（static）']],
         'hint': '变长（compact）：按同目录 SM120 TP=2 54 格 C1–C4 成本表（sps-table.json）为并发请求动态规划'
                 '验证 token 数并补满到 CUDA 图档位；固定（static）作为回退',
         'off_when': [{'spec': 'off'}]},
        {'key': 'recall', 'label': '上下文草稿检索', 'default': 'on', 'switch': True,
         'choices': [['on', '开 · 上下文记忆草稿（TP 同步）'], ['off', '关']],
         'hint': '在主机内存索引当前会话与近期回复后缀，经 TP 跨卡同步 recall_hot 预算后送入 DSpark 逐词无损验证',
         'off_when': [{'packs': 'off'}, {'spec': 'off'}]},
        {'key': 'engram', 'label': 'Engram 放置', 'default': 'nvme-8',
         'choices': [['nvme-8', 'NVMe 行存 · 8 GiB 缓存 · 默认（384 GiB 主机零 Swap）'],
                     ['nvme-4', 'NVMe 行存 · 4 GiB 缓存'],
                     ['nvme-16', 'NVMe 行存 · 16 GiB 缓存'],
                     ['ram', '内存（RAM）· ≥512 GiB 主机']],
         'hint': '默认 NVMe 行存 + 8 GiB 缓存（XTIER_ENGRAM_ROWS=nvme），确保 384 GiB 主机零 Swap；'
                 '内存 ≥512 GiB 主机可选 RAM 常驻'},
        elastic_option('on', '有界弹性热槽：以常驻槽为基线，decode 最高扩至 136 槽 / 预留 14 GiB 显存；'
                             '配合 Layer-Major TP=2 大块预填自动稳态回退'),
        {'key': 'slots', 'label': '热专家槽 / 层', 'default': '104',
         'choices': [['104', '104 · 默认（~36.4 GiB/卡）'],
                     ['96', '96（~33.6 GiB/卡）'],
                     ['80', '80（~28.0 GiB/卡）']],
         'hint': '每卡每层常驻 GPU 的热专家槽数（约 0.35 GiB/槽/卡），2×72 GB 下 104 槽配合弹性 136 槽兼顾高命中率与 2M KV 余量',
         'off_when': [{'packs': 'off'}]},
        {'key': 'chunk', 'label': 'Prefill 分块', 'default': '65536',
         'choices': [['65536', '64K · 默认（Layer-Major TP=2 + 并发自动切片）'],
                     ['32768', '32K'], ['24576', '24K'], ['16384', '16K']],
         'hint': '单发冷预填按 64K 一次吞吐；并发活跃 Decode 时由通用底座动态收敛分块上限，兼顾单发速度与并发抗卡顿',
         'off_when': [{'packs': 'off'}]},
        share_option('off', '长提示读入时 CPU 分担部分专家；默认关（纯 GPU MXFP8 DMA 流水）'),
        interleave_option([['24', '每块后穿插 24 步 · 默认（配合比例仿射缩放）'],
                           ['16', '每块后穿插 16 步'], ['48', '每块后穿插 48 步']], '24',
                          '长提示 prefill 每块后穿插 N 步 decode，并由通用底座按 EXTEND 长度仿射缩放'),
        kv_offload_option(),
    ],
    'notes': [
        {'when': {'packs': 'off'},
         'text': '基线（关加速包）：Triton 块 FP8、32K 分块、104 槽、关闭 Layer-Major / Engram 预取 / 草稿 FP8 头 / Recall / SM120 融合索引器'},
        {'when': {'engram': 'ram'}, 'warn': True,
         'text': 'RAM Engram 常驻约占 189 GiB 主机内存；主机内存低于 512 GiB 请保持默认 NVMe 行存（nvme-8）以防 Swap'},
    ],
}


def _engram_cache_gib(o):
    return o['engram'].split('-', 1)[1] if o['engram'].startswith('nvme-') else ''


def build(o, port):
    """(environment additions, argv): wire all declared options into run-ds-xtier.sh env and flags."""
    base = o['packs'] == 'off'
    spec = o['spec'] == 'on'
    chunk = '32768' if base else o['chunk']
    slots = '104' if base else o['slots']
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
            XTIER_DS_LAYER_MAJOR_PREFILL='0', XTIER_CACHE_ELASTIC='0',
            XTIER_CACHE_PROMPT='0', XTIER_PRESTASH_K='0',
            XTIER_GPU_PREFILL_MIN='1024', XTIER_HYBRID_PREFILL_MAX='1024',
        )
    else:
        if o['elastic'] == 'on':
            env.update(
                XTIER_CACHE_ELASTIC='1', XTIER_CACHE_ELASTIC_BASE='1.0',
                XTIER_CACHE_ELASTIC_MAX_SLOTS='136', XTIER_CACHE_ELASTIC_RESERVE_GIB='14',
                XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB='1.6',
            )
        else:
            env['XTIER_CACHE_ELASTIC'] = '0'
        env.update(
            XTIER_CACHE_PROMPT='1',
            XTIER_PRESTASH_K='8',
            SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE='1',
            SGLANG_OPT_DSV41_DSPARK_MID_FOLD='1',
            SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS='1',
            SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW='1',
            SGLANG_OPT_FREEZE_ENV_READS='1',
            SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED='1',
            SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING='1',
        )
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
