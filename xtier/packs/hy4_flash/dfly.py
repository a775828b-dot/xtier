"""Zero-patch XTier extensions for SGLang's native 5-layer DFly2 speculative decoding on Hunyuan-4-Flash.

Hooks upstream SGLang's builtin ``HYV4FlashDFly`` and ``DFlyWorkerV2`` (merged in PR #51938) to add:
- ModelOpt NVFP4 compatibility: keeps bundled ``model.dfly_layers.*`` unquantized (BF16) during init so
  checkpoints with BF16 DFly weights load cleanly without triggering FP4 weight loaders.
- Confidence-head verify truncation (``XTIER_DSPARK_TRUNCATE``): loads ``confidence_head.{proj.,}{weight,bias}``,
  evaluates per-step survival probabilities inside the CUDA graph via zero-alloc Triton kernels, skips
  truncated rows in XTier MoE via ``active_flags``, and caps both greedy and sampled acceptance.
- Fused group-128 FP8 draft LM-head argmax (``XTIER_DRAFT_LMHEAD_FP8``) and optional ``XTIER_FP8_WEIGHTS``
  compression of ``hidden_correction.gate_up_proj``.
- Pre-sized NVFP4 MLA KV gather buffers (``kv_fp4.ensure_gather_buffers``) for CUDA-graph safety.
- Universal Recall CUDA-graph integration (``bind_dfly_buffers``, ``prepare_dfly_step``, ``merge_dfly_graph``).
- HiCache override (``_reject_hyv4_hook``) when ``XTIER_KV_OFFLOAD=1``.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
from torch import nn
import triton
import triton.language as tl

from xtier.arch import e4m3_f32

logger = logging.getLogger(__name__)

# Hook targets (all native SGLang >= 4f705e351b symbols)
REJECT_HYV4 = 'sglang.srt.arg_groups.model_overrides.deepseek_v2._reject_unsupported_hyv4_flash'
DFLY_CLS = 'sglang.srt.models.hunyuan_v4_flash_dfly.HYV4FlashDFly'
DFLY_WORKER = 'sglang.srt.speculative.dfly_worker_v2.DFlyWorkerV2'
HY4_FWD = 'sglang.srt.models.hunyuan_v4_flash.HYV4FlashForConditionalGeneration.forward'


def parse_dfly_config(text_config, block_size: int):
    from sglang.srt.configs.hy_v4_flash import parse_dfly_config as _parse

    return _parse(text_config, block_size)


def build_draft_topk(*, state_topk, req_pool_indices, verify_slots, out_rows, out_counts) -> None:
    from sglang.srt.speculative.dfly_utils import build_draft_topk as _build

    _build(
        state_topk=state_topk,
        req_pool_indices=req_pool_indices,
        verify_slots=verify_slots,
        out_rows=out_rows,
        out_counts=out_counts,
    )


def _register_dfly() -> bool:
    """No-op once upstream SGLang provides builtin ``SpeculativeAlgorithm.DFLY``."""
    return False


# ---------------------------------------------------------------------------
# Triton kernels: fused FP8 draft LM-head argmax + confidence-head truncation
# ---------------------------------------------------------------------------


@triton.jit
def _fp8_lmhead_argmax_kernel(
    X, Q, S, OUT_VAL, OUT_IDX,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Fused group-128 FP8 W8A16 LM-head projection + per-block argmax (draft proposals only)."""
    pn = tl.program_id(0)
    rows_n = pn * BN + tl.arange(0, BN)
    nmask = rows_n < N
    rows_m = tl.arange(0, BM)
    mmask = rows_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    d128 = tl.arange(0, 128)
    ng = K // 128
    for pg in range(0, ng):
        x = tl.load(X + rows_m[:, None] * K + (pg * 128 + d128)[None, :], mask=mmask[:, None], other=0.0)
        w = e4m3_f32(tl.load(
            Q + rows_n[:, None] * K + (pg * 128 + d128)[None, :], mask=nmask[:, None], other=0
        ))
        sc = tl.load(S + rows_n * ng + pg, mask=nmask, other=0.0)
        wb = (w * sc[:, None]).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(wb), acc)
    acc = tl.where(nmask[None, :], acc, float('-inf'))
    best_v, best_local = tl.max(acc, axis=1, return_indices=True)
    best_i = pn * BN + best_local
    tl.store(OUT_VAL + rows_m * tl.num_programs(0) + pn, best_v, mask=mmask)
    tl.store(OUT_IDX + rows_m * tl.num_programs(0) + pn, best_i, mask=mmask)


def _fp8_lmhead_argmax(hidden: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor):
    rows, k = hidden.shape
    n = qweight.shape[0]
    bn = 64
    bm = 16 if rows <= 16 else 32
    nblk = triton.cdiv(n, bn)
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    vals = torch.empty((rows, nblk), dtype=torch.float32, device=x.device)
    idxs = torch.empty((rows, nblk), dtype=torch.int32, device=x.device)
    _fp8_lmhead_argmax_kernel[(nblk,)](
        x, qweight.view(torch.uint8), scales, vals, idxs, rows, n, k,
        BM=bm, BN=bn, num_warps=4, num_stages=2,
    )
    local_max, blk = vals.max(dim=-1)
    local_arg = idxs.gather(1, blk[:, None]).squeeze(1).to(torch.int64)
    return local_max, local_arg


@triton.jit
def _dfly_conf_dot_kernel(
    X, W, B, OUT,
    STEP, N_STEPS, H: tl.constexpr, BH: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros((BH,), dtype=tl.float32)
    for k0 in range(0, H, BH):
        offs = k0 + tl.arange(0, BH)
        mask = offs < H
        x = tl.load(X + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        acc += x * w
    logit = tl.sum(acc, axis=0) + tl.load(B).to(tl.float32)
    prob = 1.0 / (1.0 + tl.exp(-logit))
    tl.store(OUT + row * N_STEPS + STEP, prob)


@triton.jit
def _dfly_conf_caps_kernel(
    PROBS, CAPS, FLAGS, THRESH,
    N_STEPS: tl.constexpr, WIDTH: tl.constexpr, HAS_FLAGS: tl.constexpr,
):
    row = tl.program_id(0)
    surv = 1.0
    keep = 0
    for step in tl.static_range(N_STEPS):
        prob = tl.load(PROBS + row * N_STEPS + step)
        surv = surv * prob
        keep += tl.where(surv >= THRESH, 1, 0)
    keep = tl.maximum(keep, 1)
    cap = keep + 1
    tl.store(CAPS + row, cap)
    if HAS_FLAGS:
        for col in tl.static_range(WIDTH):
            tl.store(FLAGS + row * WIDTH + col, tl.where(col < cap, 1, 0))


def _prepare_fp8_draft(dfly) -> None:
    from xtier.arch import HW_FP8
    from xtier.packs import _fp8_weights as fp8_weights

    if (
        HW_FP8
        and os.environ.get('XTIER_DRAFT_LMHEAD_FP8', '1') != '0'
        and dfly._fp8_lmhead is None
        and dfly.lm_head is not None
    ):
        shard = dfly.lm_head.shard_indices
        w = dfly.lm_head.weight[: shard.num_org_elements]
        if w.is_cuda and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] % fp8_weights.GROUP == 0:
            q, s = fp8_weights.quantize(w.data)
            dfly._fp8_lmhead = (q, s)
            dfly._fp8_lmhead_cnt = torch.zeros(
                triton.cdiv(q.shape[0], 32), dtype=torch.int32, device=q.device
            )
            logger.info(
                'xtier: Hy4-Flash DFly2 draft LM head FP8 (group-128): %.2f GiB -> %.2f GiB',
                w.numel() * 2 / (2**30),
                (q.numel() + s.numel() * 4) / (2**30),
            )
    if os.environ.get('XTIER_FP8_WEIGHTS', '0') == '1':
        gu = dfly.hidden_correction.gate_up_proj
        w = getattr(gu, 'weight', None)
        if (
            isinstance(w, torch.Tensor)
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.shape[1] % fp8_weights.GROUP == 0
            and getattr(gu, '_xtier_fp8_scale', None) is None
        ):
            q, s = fp8_weights.quantize(w.data)
            gu.weight = nn.Parameter(q, requires_grad=False)
            gu._xtier_fp8_scale = s
            gu._xtier_w8_cnt = torch.zeros(triton.cdiv(q.shape[0], 32), dtype=torch.int32, device=q.device)
            gu._xtier_w8a8 = False


def _sampling_accept_capped(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    sampling_info,
    caps: torch.Tensor,
    max_top_k: Optional[int],
    uniform_top_k_value: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless chain sampling accept capped at per-request verify lengths ``caps`` (2..block_size)."""
    from sglang.kernels.ops.speculative.verify_sampling import tree_speculative_sampling_target_only
    from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.dflash_utils import (
        _get_or_create_chain_verify_buffers,
        build_speculative_verify_target_probs,
    )

    bs, draft_token_num = candidates.shape
    device = next_token_logits.device
    threshold_single = float(get_spec().speculative_accept_threshold_single)
    threshold_acc = max(float(get_spec().speculative_accept_threshold_acc), 1e-9)
    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(bs=bs, draft_token_num=draft_token_num, device=device)
    row_ids = torch.arange(bs, dtype=torch.long, device=device)
    next_tok = retrieve_next_token.clone()
    next_tok[row_ids, (caps - 1).to(torch.long)] = -1
    with borrow_graph_pool(user='DFLY verify probabilities'):
        coins = torch.rand((bs, draft_token_num), dtype=torch.float32, device=device)
        coins_final = torch.rand((bs,), dtype=torch.float32, device=device)
        target_probs = build_speculative_verify_target_probs(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_token_num=draft_token_num,
            bs=bs,
            max_top_k=max_top_k,
            uniform_top_k_value=uniform_top_k_value,
            use_sparse_topk=True,
        )
        draft_probs = torch.zeros_like(target_probs)
        candidates_i64 = candidates if candidates.dtype == torch.int64 else candidates.to(torch.int64)
        tree_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates_i64,
            retrive_index=retrieve_index,
            retrive_next_token=next_tok,
            retrive_next_sibling=retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_final,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
            deterministic=True,
        )
    correct_len = accept_token_num
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    bonus = predicts[accept_pos].to(torch.int64)
    return correct_len, bonus


# ---------------------------------------------------------------------------
# Zero-patch hooks on upstream HYV4FlashDFly & DFlyWorkerV2
# ---------------------------------------------------------------------------


class _AllowHiCacheCfg:
    def __init__(self, cfg):
        self._cfg = cfg

    @property
    def enable_hierarchical_cache(self):
        return False

    def __getattr__(self, name):
        return getattr(self._cfg, name)


def _reject_hyv4_hook(original, cfg):
    if bool(getattr(cfg, 'enable_hierarchical_cache', False)) and os.environ.get('XTIER_KV_OFFLOAD') == '1':
        return original(_AllowHiCacheCfg(cfg))
    return original(cfg)


def _dfly_init(original, self, config, dfly_config, quant_config=None):
    # ModelOpt NVFP4 checkpoints keep DFly layers in BF16 (exclude_modules lists unfused names,
    # not fused_qkv_a_proj_with_mqa / mlp.gate_up_proj), so construct DFly unquantized there.
    if quant_config is not None and quant_config.get_name() == 'modelopt_fp4':
        quant_config = None
    original(self, config, dfly_config, quant_config=quant_config)
    self.confidence_head = nn.Linear(
        config.hidden_size,
        1,
        bias=True,
        device=self.norm.weight.device,
        dtype=self.norm.weight.dtype,
    )
    self._conf_loaded = False
    self.active_flags: Optional[torch.Tensor] = None
    self.verify_caps: Optional[torch.Tensor] = None
    self._conf_probs: Optional[torch.Tensor] = None
    self._conf_step = 0
    self._truncate_threshold = float(os.environ.get('XTIER_DSPARK_TRUNCATE', '0'))
    self._fp8_lmhead = None
    self._fp8_lmhead_cnt: Optional[torch.Tensor] = None


def _dfly_load_weights(original, self, weights):
    conf_weights = []

    def filtered():
        for name, value in weights:
            if name.startswith('confidence_head.'):
                conf_weights.append((name, value))
                continue
            yield name, value

    conf_mod = self._modules.pop('confidence_head', None)
    try:
        res = original(self, filtered())
    finally:
        if conf_mod is not None:
            self._modules['confidence_head'] = conf_mod

    if conf_mod is not None and conf_weights:
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        conf_params = dict(conf_mod.named_parameters())
        loaded_conf = set()
        for name, value in conf_weights:
            sub = name.removeprefix('confidence_head.')
            if sub.startswith('proj.'):
                sub = sub.removeprefix('proj.')
            if sub in conf_params:
                default_weight_loader(conf_params[sub], value)
                loaded_conf.add(sub)
        self._conf_loaded = loaded_conf == set(conf_params.keys())

    if self._truncate_threshold > 0 and not self._conf_loaded:
        logger.warning(
            'xtier: Hy4-Flash DFly2 checkpoint missing confidence_head weights; disabling verify truncation'
        )
        self._truncate_threshold = 0.0

    logger.info(
        'xtier: loaded Hy4-Flash DFly2 drafter (%d layers, target_kv=%s, block_size=%d, conf_head=%s)',
        self.dfly_config.num_layers,
        list(self.dfly_config.target_kv_layers),
        self.dfly_config.block_size,
        self._conf_loaded,
    )
    return res


def _dfly_propose(original, self, block_ids, positions, target_hidden, forward_batch):
    self._conf_step = 0
    try:
        return original(self, block_ids, positions, target_hidden, forward_batch)
    finally:
        self._conf_step = 0


def _dfly_greedy(original, self, hidden: torch.Tensor) -> torch.Tensor:
    if self._truncate_threshold > 0 and self._conf_probs is not None:
        n_steps = self.dfly_config.block_size - 1
        step = self._conf_step
        if step < n_steps:
            cx = hidden if hidden.is_contiguous() else hidden.contiguous()
            _dfly_conf_dot_kernel[(cx.shape[0],)](
                cx,
                self.confidence_head.weight,
                self.confidence_head.bias,
                self._conf_probs,
                step,
                n_steps,
                H=cx.shape[1],
                BH=1024,
                num_warps=4,
            )
        self._conf_step = step + 1

    if self._fp8_lmhead is None or hidden.shape[0] > 32:
        return original(self, hidden)

    from sglang.srt.runtime_context import get_parallel

    head = self.lm_head
    shard = head.shard_indices
    local_max, local_arg = _fp8_lmhead_argmax(hidden, *self._fp8_lmhead)
    local_ids = local_arg + shard.org_vocab_start_index
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return local_ids
    rows = hidden.shape[0]
    maxes = local_max.new_empty((tp_group.world_size * rows,))
    ids = local_ids.new_empty((tp_group.world_size * rows,))
    tp_group.all_gather_into_tensor(maxes, local_max.contiguous())
    tp_group.all_gather_into_tensor(ids, local_ids.contiguous())
    best = maxes.view(-1, rows).argmax(dim=0)
    return ids.view(-1, rows).gather(0, best[None]).squeeze(0)


def _dfly_draft_into_verify(original, self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch) -> None:
    original(self, input_ids, positions, forward_batch)
    num_rows = input_ids.shape[0]
    width = self.dfly_config.block_size
    bs = num_rows // width
    if getattr(self, '_recall_plan', None) is not None:
        from xtier.packs.speculative import recall

        pos_1d = positions[0] if positions.ndim == 2 else positions
        recall.merge_dfly_graph(self, input_ids.view(bs, width), pos_1d, bs, width)
        self.candidates_out[:num_rows].copy_(input_ids)
    if self._truncate_threshold > 0 and self.verify_caps is not None and self._conf_probs is not None:
        flags_arg = self.active_flags if self.active_flags is not None else self.verify_caps
        _dfly_conf_caps_kernel[(bs,)](
            self._conf_probs,
            self.verify_caps,
            flags_arg,
            float(self._truncate_threshold),
            N_STEPS=width - 1,
            WIDTH=width,
            HAS_FLAGS=self.active_flags is not None,
            num_warps=1,
        )


def _hy4_forward(original, self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
    dfly = getattr(self, 'dfly', None)
    reset_flags = (
        dfly is not None
        and forward_batch.forward_mode.is_target_verify()
        and getattr(dfly, 'active_flags', None) is not None
    )
    try:
        return original(self, input_ids, positions, forward_batch, input_embeds=input_embeds, **kwargs)
    finally:
        if reset_flags:
            dfly.active_flags[: input_ids.shape[0]].fill_(1)


def _worker_alloc_memory_pool(original, self, *args, **kwargs):
    # Upstream SGLang 4f705e351b passes sampling_params_pool= from scheduler.init_memory_pools,
    # which DFlyWorkerV2.alloc_memory_pool omitted (DFly has no separate draft_worker).
    import inspect

    if 'sampling_params_pool' in kwargs and 'sampling_params_pool' not in inspect.signature(original).parameters:
        kwargs = {k: v for k, v in kwargs.items() if k != 'sampling_params_pool'}
    result = original(self, *args, **kwargs)
    dfly = self.dfly
    if dfly._truncate_threshold > 0:
        from xtier.backend.method import active_flags

        max_bs = max(1, self._max_rows // self.block_size)
        dfly.active_flags = active_flags(self.device)
        dfly.verify_caps = torch.full((max_bs,), self.block_size, dtype=torch.int32, device=self.device)
        dfly._conf_probs = torch.empty(
            (max_bs, self.block_size - 1), dtype=torch.float32, device=self.device
        )
        logger.info(
            'xtier: Hy4-Flash DFly2 confidence-head verify truncation enabled (survival >= %.3f)',
            dfly._truncate_threshold,
        )
    from xtier.packs.speculative import recall

    recall.bind_dfly_buffers(dfly)
    from xtier.packs.hy4_flash import kv_fp4

    if kv_fp4.kv_fp4_enabled():
        kv_fp4.ensure_gather_buffers(self._max_rows * self.dfly_config.draft_index_topk, self.device)
    _prepare_fp8_draft(dfly)
    return result


def _worker_forward_decode(original, self, batch, on_publish=None, *args, **kwargs):
    from xtier.packs.speculative import recall

    recall.prepare_dfly_step(self.dfly, batch, self.block_size - 1)
    try:
        return original(self, batch, on_publish, *args, **kwargs)
    finally:
        if self.dfly.active_flags is not None:
            self.dfly.active_flags[: len(batch.seq_lens) * self.block_size].fill_(1)


def _worker_accept(original, self, *, candidates, next_token_logits, sampling_info, draft_input):
    caps_buf = getattr(self.dfly, 'verify_caps', None)
    if caps_buf is None:
        return original(
            self,
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
        )

    bs = candidates.shape[0]
    caps = caps_buf[:bs]
    from sglang.srt.speculative.dflash_utils import is_dflash_sampling_verify_available
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    if (
        sampling_info is not None
        and not sampling_info.facts.all_greedy
        and is_dflash_sampling_verify_available()
    ):
        num_correct_drafts, bonus = _sampling_accept_capped(
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            caps=caps,
            max_top_k=draft_input.max_top_k,
            uniform_top_k_value=draft_input.uniform_top_k_value,
        )
        self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
        self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus)
        return num_correct_drafts, bonus, None

    num_correct_drafts, bonus, target_predict = original(
        self,
        candidates=candidates,
        next_token_logits=next_token_logits,
        sampling_info=sampling_info,
        draft_input=draft_input,
    )
    max_drafts = (caps - 1).to(num_correct_drafts.dtype)
    num_correct_drafts = torch.minimum(num_correct_drafts, max_drafts)
    bonus = target_predict.gather(1, num_correct_drafts.to(torch.int64)[:, None]).squeeze(1)
    return num_correct_drafts, bonus, target_predict


def install_serving(registry, hook_type):
    registry.register(REJECT_HYV4, _reject_hyv4_hook, hook_type.AROUND)


def install(registry, hook_type):
    registry.register(REJECT_HYV4, _reject_hyv4_hook, hook_type.AROUND)
    registry.register(f'{DFLY_CLS}.__init__', _dfly_init, hook_type.AROUND)
    registry.register(f'{DFLY_CLS}.load_weights', _dfly_load_weights, hook_type.AROUND)
    registry.register(f'{DFLY_CLS}.propose', _dfly_propose, hook_type.AROUND)
    registry.register(f'{DFLY_CLS}._greedy', _dfly_greedy, hook_type.AROUND)
    registry.register(f'{DFLY_CLS}.draft_into_verify', _dfly_draft_into_verify, hook_type.AROUND)
    registry.register(HY4_FWD, _hy4_forward, hook_type.AROUND)
    registry.register(f'{DFLY_WORKER}.alloc_memory_pool', _worker_alloc_memory_pool, hook_type.AROUND)
    registry.register(f'{DFLY_WORKER}._forward_decode', _worker_forward_decode, hook_type.AROUND)
    registry.register(f'{DFLY_WORKER}._accept', _worker_accept, hook_type.AROUND)
