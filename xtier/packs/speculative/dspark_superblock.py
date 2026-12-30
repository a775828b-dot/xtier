"""Wave B2: Decoupled DSpark draft_gamma (native 5) vs Target verify_stride (12/16) for SAM Superblocks.

On DeepSeek-V4.1-Flash-1214 the draft checkpoint's native trained block size is ``dspark_block_size = 5``.
Setting ``--speculative-num-draft-tokens 12`` directly without decoupling would bloat every ordinary step's
3-layer DSpark forward to 11 untrained ``<noise>`` slots (+2-3 ms/step).

This module decouples the two widths with zero SGLang source patches:
- Draft side (``DeepseekV4ForCausalLMDSpark``, ``ModelRunner.decode_num_tokens_per_req``,
  ``DraftBlockProposer``, ``DsparkDraftSampler``) stays pinned at ``draft_gamma`` (default: checkpoint's
  ``dspark_block_size = 5``; override via ``XTIER_DSPARK_DRAFT_GAMMA`` for AB tests).
- Target verify side (``VerifyWindow``, ``DsparkVerifyEpilogue``, ``TargetHiddenKvInjector``,
  ``DSparkVerifyPlanner``) runs at ``verify_stride`` (e.g. 12 -> ``verify_gamma = 11``), with compact CUDA
  graph buckets augmented to include ``draft_gamma + 1`` (6) so ordinary prose steps replay the exact
  6-token CUDA graph with zero overhead while SAM/Recall superblock hits replay the 12-token CUDA graph and
  commit all 1..12 accepted hidden states through standard ``TargetHiddenKvInjector`` (no KV chain break).
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_WORKER = 'sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2'
_RUNNER = 'sglang.srt.model_executor.model_runner.ModelRunner'
_GRAPH_RUNNER = 'sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner'

_installed_registries: set[int] = set()
_step_state = {
    'tier_hint': None,        # CPU-known int graph_num_tokens hint for compact verify (e.g. 6/12/18/24)
    'max_req_keep': None,     # CPU-known int per-request keep cap (draft_gamma on prose, verify_gamma on superblock)
    'draft_gamma': None,      # int draft_gamma when decoupled
    'verify_gamma': None,     # int verify_gamma when decoupled
    'gpu_hit_host': None,     # 1-element pinned int32 for 1-step async zero-sync GPU suffix superblock relay
    'gpu_hit_ev': None,       # CUDA event tracking last async copy
    'gpu_hit_armed': False,
    'worker': None,
}


def enabled() -> bool:
    return os.environ.get('XTIER_DSPARK_SUPERBLOCK', '1').strip().lower() not in ('0', 'false', 'no', 'off')


def resolve_draft_gamma(draft_hf_config=None, verify_gamma: Optional[int] = None) -> Optional[int]:
    """Return decoupled draft_gamma (<= verify_gamma), or None if no decoupling applies."""
    if not enabled() or verify_gamma is None or int(verify_gamma) < 2:
        return None
    vg = int(verify_gamma)
    raw = os.environ.get('XTIER_DSPARK_DRAFT_GAMMA', '').strip()
    if raw:
        try:
            dg = int(raw)
            return dg if 1 <= dg < vg else None
        except ValueError:
            pass
    # Default: honor the checkpoint's native dspark_block_size (5 for DS4.1-1214) whenever verify_gamma > block_size.
    blk = None
    if draft_hf_config is not None:
        blk = getattr(draft_hf_config, 'dspark_block_size', None)
        if blk is None:
            blk = getattr(draft_hf_config, 'block_size', None)
        if blk is None and isinstance(draft_hf_config, dict):
            blk = draft_hf_config.get('dspark_block_size') or draft_hf_config.get('block_size')
    if blk is not None:
        try:
            dg = int(blk)
            if 1 <= dg < vg:
                return dg
        except (TypeError, ValueError):
            pass
    return None


def set_tier_hint(tier: Optional[int], max_req_keep: Optional[int] = None) -> None:
    _step_state['tier_hint'] = tier
    _step_state['max_req_keep'] = max_req_keep


def get_tier_hint() -> Optional[int]:
    return _step_state['tier_hint']


def get_max_req_keep() -> Optional[int]:
    return _step_state['max_req_keep']


def get_decoupled_gammas() -> tuple[Optional[int], Optional[int]]:
    return _step_state['draft_gamma'], _step_state['verify_gamma']


def clear_gpu_superblock_hit() -> None:
    _step_state['gpu_hit_armed'] = False


def poll_prev_gpu_superblock_hit() -> bool:
    """Zero-sync 1-step async check of whether the previous step's GPU 6-gram suffix matched into slots >= 7."""
    if not _step_state['gpu_hit_armed']:
        return False
    ev = _step_state['gpu_hit_ev']
    host = _step_state['gpu_hit_host']
    if ev is None or host is None:
        return False
    # Only read if the prior async copy has already completed (strictly zero GPU->CPU stall!).
    # One-shot consume so a hit on a prior bs==1 request never leaks into a later request or bs>=2 batch!
    if ev.query():
        _step_state['gpu_hit_armed'] = False
        return int(host[0].item()) != 0
    return False


def record_gpu_superblock_hit_async(overwrite: torch.Tensor, min_col: int = 7) -> None:
    """Async copy 1-int superblock-hit indicator to pinned host for next step's zero-sync tier hint."""
    if overwrite.shape[-1] <= min_col:
        return
    if _step_state['gpu_hit_host'] is None:
        _step_state['gpu_hit_host'] = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        _step_state['gpu_hit_ev'] = torch.cuda.Event()
    flag = (overwrite[..., min_col:].any()).to(torch.int32).view(1)
    _step_state['gpu_hit_host'].copy_(flag, non_blocking=True)
    _step_state['gpu_hit_ev'].record()
    _step_state['gpu_hit_armed'] = True


class _WidenBuffers:
    """Persistent GPU staging buffers for widening [bs, draft_gamma] -> [bs, verify_gamma] without per-step allocs."""

    def __init__(self, max_bs: int, draft_gamma: int, verify_gamma: int, device) -> None:
        self.max_bs = int(max_bs)
        self.draft_gamma = int(draft_gamma)
        self.verify_gamma = int(verify_gamma)
        self.verify_stride = self.verify_gamma + 1
        self.device = device
        self.draft_tokens = torch.zeros((self.max_bs, self.verify_gamma), dtype=torch.int64, device=device)
        self.confidence = torch.zeros((self.max_bs, self.verify_gamma), dtype=torch.float32, device=device)
        self.verify_ids = torch.zeros((self.max_bs, self.verify_stride), dtype=torch.int64, device=device)
        self.draft_block_ids = torch.zeros((self.max_bs, self.verify_gamma), dtype=torch.int64, device=device)
        self.corrected_logits: Optional[torch.Tensor] = None
        self._logits_shape: Optional[tuple] = None

    def ensure_logits(self, src: torch.Tensor) -> torch.Tensor:
        V = int(src.shape[2])
        key = (self.max_bs, self.verify_gamma, V, src.dtype)
        if self.corrected_logits is None or self._logits_shape != key:
            buf = torch.full((self.max_bs, self.verify_gamma, V), float('-inf'), dtype=src.dtype, device=self.device)
            # Valid one-hot on token 0 for unused extension slots so SoftmaxTemp / NotNaN invariant NEVER triggers.
            buf[:, self.draft_gamma :, 0] = 0.0
            self.corrected_logits = buf
            self._logits_shape = key
        return self.corrected_logits


def widen_proposal(worker, out, bs: int):
    """Widen a draft_gamma DraftProposal into verify_gamma buffers (zeros in extension confidence slots)."""
    dg = getattr(worker, '_xtier_draft_gamma', None)
    vg = getattr(worker, '_xtier_verify_gamma', None)
    if dg is None or vg is None or dg >= vg:
        return out, None
    dblk = out.draft_block
    dt_narrow = dblk.draft_tokens
    if dt_narrow is None:
        return out, None
    if int(dt_narrow.shape[1]) >= vg:
        # Already widened on a decoupled worker: preserve the true draft_gamma so Recall
        # keeps neural_gamma and superblock tier hints even if hook order is reversed.
        return out, dg

    bufs: Optional[_WidenBuffers] = getattr(worker, '_xtier_widen_bufs', None)
    if bufs is None or bufs.max_bs < bs:
        max_bs = max(bs, int(getattr(getattr(worker, '_verify_epilogue', None), 'max_bs', 8) or 8))
        bufs = _WidenBuffers(max_bs, dg, vg, dt_narrow.device)
        worker._xtier_widen_bufs = bufs

    dt = bufs.draft_tokens[:bs]
    dt[:, :dg].copy_(dt_narrow)
    dt[:, dg:].zero_()

    conf = None
    if out.confidence is not None:
        conf = bufs.confidence[:bs]
        conf[:, :dg].copy_(out.confidence[:, :dg])
        conf[:, dg:].zero_()

    vids = bufs.verify_ids[:bs]
    vids[:, 0].copy_(out.draft_block_ids[:, 0])
    vids[:, 1 : 1 + dg].copy_(dt_narrow)
    vids[:, 1 + dg :].zero_()

    cl_wide = None
    if dblk.corrected_logits is not None:
        cl_buf = bufs.ensure_logits(dblk.corrected_logits)
        cl_wide = cl_buf[:bs]
        cl_wide[:, :dg, :].copy_(dblk.corrected_logits[:bs, :dg, :])
        # Reset extension slots [dg:vg] to valid one-hot at token 0 (overwritten if SAM extends past dg).
        cl_wide[:, dg:, :].fill_(float('-inf'))
        cl_wide[:, dg:, 0].zero_()

    # Reconstruct immutable msgspec DraftBlockResult + DraftProposal carrying widened views.
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult, DraftProposal

    wide_block = DraftBlockResult(
        draft_tokens=dt,
        corrected_logits=cl_wide,
        greedy_mask=dblk.greedy_mask,
        temperatures=dblk.temperatures,
        greedy_draft=dblk.greedy_draft,
        vocab_shard=dblk.vocab_shard,
        noise=dblk.noise,
    )
    wide_out = DraftProposal(
        draft_block_ids=out.draft_block_ids,
        draft_block=wide_block,
        confidence=conf,
        confidence_raw=out.confidence_raw,
        acceptance_features=out.acceptance_features,
        folded=out.folded,
        verify_ids=vids,
    )
    return wide_out, dg


def _sync_widened_proposal(worker, out, bs: int, dg: int, *, clear_gpu_hit: bool) -> None:
    """Sync widened proposal buffers into verify epilogue/verify_ids and publish base tier hint."""
    dt_wide = out.draft_block.draft_tokens
    gamma = int(dt_wide.shape[1])
    epi = getattr(worker, '_verify_epilogue', None)
    if epi is None:
        vex = getattr(worker, '_verify_executor', None)
        epi = getattr(vex, 'verify_epilogue', None) if vex is not None else None
    epilogue_buf = getattr(epi, 'draft_tokens_buf', None)
    if epilogue_buf is not None and epilogue_buf.numel() >= bs * gamma:
        epilogue_buf[: bs * gamma].view(bs, gamma).copy_(dt_wide)
    verify_ids = getattr(out, 'verify_ids', None)
    if verify_ids is not None and verify_ids.dim() == 2 and verify_ids.shape[1] >= 1 + gamma:
        verify_ids[:bs, 1 : 1 + gamma].copy_(dt_wide.to(verify_ids.dtype))
    if clear_gpu_hit or bs != 1:
        clear_gpu_superblock_hit()
    base_tier = dg + 1
    set_tier_hint(base_tier if bs == 1 else bs * base_tier, max_req_keep=dg)


def _fallback_widen_after_propose(worker, kw, out, *, recall_ran_inside: bool):
    """Widen decoupled proposals at the source when Recall is off or skips a batch."""
    if worker is None or out is None:
        return out
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return out
    dg = getattr(worker, '_xtier_draft_gamma', None)
    vg = getattr(worker, '_xtier_verify_gamma', None)
    if dg is None or vg is None or dg >= vg:
        return out
    dblk = getattr(out, 'draft_block', None)
    dt = getattr(dblk, 'draft_tokens', None)
    if dt is None or dt.dim() != 2 or int(dt.shape[1]) >= vg:
        return out
    bs = int(kw['bs']) if kw.get('bs') is not None else int(dt.shape[0])
    if bs <= 0:
        return out
    out, resolved_dg = widen_proposal(worker, out, bs)
    if resolved_dg is not None:
        _sync_widened_proposal(worker, out, bs, resolved_dg, clear_gpu_hit=recall_ran_inside)
    return out


def _make_superblock_propose(worker, inner):
    recall_ran_inside = bool(getattr(inner, '__recall_wrapped__', False))

    def propose(*args, **kw):
        out = inner(*args, **kw)
        return _fallback_widen_after_propose(worker, kw, out, recall_ran_inside=recall_ran_inside)

    propose.__superblock_wrapped__ = True
    return propose


def _wrap_proposer(worker, prop) -> None:
    if prop is None or getattr(prop.propose, '__superblock_wrapped__', False):
        return
    _step_state['worker'] = worker
    try:
        prop.propose = _make_superblock_propose(worker, prop.propose)
    except (AttributeError, TypeError):
        pcls = type(prop)
        if not getattr(pcls.propose, '__superblock_wrapped__', False):
            inner = pcls.propose
            recall_ran_inside = bool(getattr(inner, '__recall_wrapped__', False))

            def propose(self_, *a2, **kw2):
                out = inner(self_, *a2, **kw2)
                return _fallback_widen_after_propose(
                    _step_state.get('worker'), kw2, out, recall_ran_inside=recall_ran_inside
                )

            propose.__superblock_wrapped__ = True
            pcls.propose = propose


def _around_decode_num_tokens_per_req(original, self, *args, **kwargs):
    """Pin DSpark draft ModelRunner capture width to native draft_gamma when decoupled from verify_stride."""
    if getattr(self, 'spec_algorithm', None) is not None and self.spec_algorithm.is_dspark() and getattr(self, 'is_draft_worker', False):
        try:
            from sglang.srt.runtime_context import get_spec
            from sglang.srt.speculative.dspark_components.dspark_config import get_dspark_sample_from_anchor

            ndt = kwargs.get('num_draft_tokens')
            if ndt is None:
                ndt = get_spec().speculative_num_draft_tokens
            if ndt is not None and int(ndt) >= 2:
                dg = resolve_draft_gamma(self.model_config.hf_config, int(ndt) - 1)
                if dg is not None:
                    sample_anchor = get_dspark_sample_from_anchor(self.model_config.hf_config)
                    return int(dg) if sample_anchor else int(dg) + 1
        except Exception as exc:
            logger.debug('xtier superblock decode_num_tokens_per_req passthrough: %r', exc)
    return original(self, *args, **kwargs)


def _after_ragged_token_buckets(result, self, *args, **kwargs):
    """Ensure compact target verify captures the native (draft_gamma + 1) bucket (e.g. 6) alongside superblock 12."""
    if not enabled() or not result:
        return result
    try:
        w = int(getattr(self, 'captured_req_width', 0) or 0)
        if w > 6:
            # Resolve draft_gamma + 1 (default 6 for DS4.1-1214) so ordinary bs=1 prose steps replay exact 6-tok graph.
            raw = os.environ.get('XTIER_DSPARK_DRAFT_GAMMA', '').strip()
            base_w = (int(raw) + 1) if raw.isdigit() and 1 <= int(raw) < w - 1 else 6
            extra = [base_w]
            if w >= 12 and 18 < max(result):
                extra.append(18)
            merged = sorted({*result, *(t for t in extra if 0 < t <= max(result))})
            if merged != result:
                logger.info('xtier superblock: compact verify graph buckets %s -> %s (req_width=%d)', result, merged, w)
                return merged
    except Exception as exc:
        logger.debug('xtier superblock bucket hook skipped: %r', exc)
    return result


def _after_worker_init(result, self, *args, **kwargs):
    """Decouple DraftBlockProposer to native draft_gamma while keeping Target verify side at verify_stride."""
    if not enabled() or not getattr(self, '_hosts_draft', True):
        return result
    try:
        vg = int(self.gamma)
        hf_cfg = self.draft_model_runner.model_config.hf_config
        dg = resolve_draft_gamma(hf_cfg, vg)
        if dg is None or dg >= vg:
            _step_state['draft_gamma'] = None
            _step_state['verify_gamma'] = None
            set_tier_hint(None, None)
            return result
        from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info

        draft_q = dg if bool(self.sample_from_anchor) else (dg + 1)
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(draft_q), device=self.device
        )
        prop = self._proposer
        prop.gamma = dg
        prop.query_token_num = draft_q
        prop._draft_block_spec_info = self._draft_block_spec_info
        prop._draft_block_ids_buf = None
        self._xtier_draft_gamma = dg
        self._xtier_verify_gamma = vg
        _step_state['draft_gamma'] = dg
        _step_state['verify_gamma'] = vg
        _wrap_proposer(self, prop)
        logger.info(
            'xtier superblock: decoupled DSpark draft_gamma=%d (query=%d) vs target verify_gamma=%d (stride=%d)',
            dg, draft_q, vg, self.verify_num_draft_tokens,
        )
    except Exception as exc:
        logger.warning('xtier superblock worker init decouple skipped: %r', exc)
    return result


def _around_maybe_build_draft_sampler(original, self, *args, **kwargs):
    """Build DsparkDraftSampler at draft_gamma with private out/verify_ids buffers when decoupled."""
    dg = getattr(self, '_xtier_draft_gamma', None)
    vg = getattr(self, '_xtier_verify_gamma', None)
    if dg is None or vg is None or dg >= vg:
        return original(self, *args, **kwargs)
    saved_gamma = self.gamma
    saved_epi = self._verify_epilogue
    had_tvi = '_target_verify_input_ids' in self.__dict__
    saved_tvi = self.__dict__.get('_target_verify_input_ids')
    try:
        self.gamma = dg
        self._verify_epilogue = None
        # Keep DsparkDraftSampler verify_ids private (width dg+1) instead of aliasing target input_ids (width vg+1).
        self._target_verify_input_ids = lambda: None
        return original(self, *args, **kwargs)
    finally:
        self.gamma = saved_gamma
        self._verify_epilogue = saved_epi
        if had_tvi:
            self._target_verify_input_ids = saved_tvi
        else:
            self.__dict__.pop('_target_verify_input_ids', None)



def _around_capture_prepare(original, self, *args, **kwargs):
    """Restore real captured_req_width during extra ragged-verify bucket capture_prepare calls."""
    real_w = getattr(self, '_xtier_real_req_width', None)
    if real_w is None:
        return original(self, *args, **kwargs)
    saved = self.captured_req_width
    try:
        self.captured_req_width = real_w
        return original(self, *args, **kwargs)
    finally:
        self.captured_req_width = saved


def _around_capture_one_stream(original, self, *args, **kwargs):
    """Capture only the compact ragged-verify tiers actually needed ([6, 12, 18, 24]), skipping unused 36/48 graphs.

    Keeping capture_num_tokens == [6, 12, 18, 24] matches stride=6's exact 4-graph VRAM footprint (+0.00 GiB overhead!)
    while still allowing bs==1 SAM superblocks to replay the 12-token graph and bs=2/3/4 to replay 12/18/24 graphs.
    """
    if not enabled() or not getattr(self, 'ragged_verify_mode', False):
        return original(self, *args, **kwargs)
    buckets = getattr(self, 'capture_num_tokens', None)
    real_w = int(getattr(self, 'captured_req_width', 0) or 0)
    raw = os.environ.get('XTIER_DSPARK_DRAFT_GAMMA', '').strip()
    base_w = (int(raw) + 1) if raw.isdigit() and 1 <= int(raw) < real_w - 1 else 6
    if not buckets or real_w <= base_w:
        return original(self, *args, **kwargs)

    # Compact tiers needed: {bs * base_w for bs in capture_bs} union {real_w} (e.g. [6, 12, 18, 24] for base_w=6, real_w=12).
    max_tok = max(int(x) for x in buckets)
    target_buckets = sorted({int(bs) * base_w for bs in self.capture_bs if int(bs) * base_w <= max_tok} | {min(real_w, max_tok)})
    self.capture_num_tokens = target_buckets

    from sglang.srt.model_executor.runner_utils.capture_mode import (
        _set_capture_attention_variant,
        capture_logits_variant,
        capture_lora_variant,
    )
    from sglang.srt.runtime_context import get_parallel

    lora_variants = ('lora', 'nolora') if self.record_nolora_graph else (None,)
    logger.info(
        'xtier superblock: capturing compact verify graph buckets %s (skipping unused wide tiers > %d; real_req_width=%d)',
        list(reversed(target_buckets)), max(target_buckets), real_w,
    )
    self._xtier_real_req_width = real_w
    try:
        for nt in reversed(target_buckets):
            slot_bs = self._ragged_capture_slots(nt)
            attention_variants = (
                self.attention_graph_variants.capture_labels
                if self._attention_varies_at(slot_bs)
                else (None,)
            )
            for variant_label in lora_variants:
                with capture_lora_variant(variant_label):
                    for attention_variant in attention_variants:
                        _set_capture_attention_variant(attention_variant)
                        for logits_variant in self.logits_graph_variants:
                            self._set_profile_trace_tag(nt, variant_label, attention_variant, logits_variant)
                            with (
                                capture_logits_variant(logits_variant),
                                self.backend.prepare_capture_forward(
                                    self.model_runner.model,
                                    enable_compile=False,
                                    num_tokens=nt,
                                    tp_group=get_parallel().tp_group,
                                ) as forward,
                            ):
                                self.captured_req_width = nt
                                try:
                                    self.capture_one_shape(
                                        1,
                                        forward,
                                        variant_label,
                                        attention_variant,
                                    )
                                finally:
                                    self.captured_req_width = real_w
        _set_capture_attention_variant(None)
    finally:
        self.captured_req_width = real_w
        self._xtier_real_req_width = None
    return None

def install(registry, hook_type) -> None:
    if not enabled():
        return
    reg_id = id(registry)
    if reg_id in _installed_registries:
        return
    _installed_registries.add(reg_id)
    registry.register(f'{_RUNNER}.decode_num_tokens_per_req', _around_decode_num_tokens_per_req, hook_type.AROUND)
    registry.register(f'{_GRAPH_RUNNER}._build_ragged_verify_token_buckets', _after_ragged_token_buckets, hook_type.AFTER)
    registry.register(f'{_GRAPH_RUNNER}.capture_prepare', _around_capture_prepare, hook_type.AROUND)
    registry.register(f'{_GRAPH_RUNNER}._capture_one_stream', _around_capture_one_stream, hook_type.AROUND)
    registry.register(f'{_WORKER}.__init__', _after_worker_init, hook_type.AFTER)
    registry.register(f'{_WORKER}._maybe_build_draft_sampler', _around_maybe_build_draft_sampler, hook_type.AROUND)
