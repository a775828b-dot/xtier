"""DSpark's verify truncated at the draft's confidence (XTIER_DSPARK_TRUNCATE = survival threshold; 0 = off).

SGLang's DSpark draft carries a confidence head (per drafted token, the probability that the target accepts it given
its accepted prefix), which SGLang builds only for its ragged verify modes; here it is built for static verify as well.
Truncation and decode-path token skipping activate on:
  1. static verify (every step; layout is None);
  2. compact ragged verify single-request full-block steps (bs == 1 and layout.is_full_block(stride)), where SGLang's
     own compact planner skips budgeting because floor_tier == full_tier == stride, even though skipping dropped draft
     rows via XTier's decode-path active_flags saves routed CPU/GPU MoE work inside the same CUDA graph;
  3. compact ragged verify multi-request steps (bs >= 2), where low-confidence tail drafts are clamped directly in
     layout.verify_lens on device via RaggedVerifyLayout.from_verify_lens_device before packing (zero CPU sync, keeping
     compact scatter offsets / accept / commit 100% aligned while turning dropped drafts into skipped padding rows); and
  4. compact ragged verify padded rows (rows [qo_indptr[-1] .. graph_num_tokens - 1] for any bs when total_verify_tokens
     < graph_num_tokens), which are unused padding discarded by scatter and can skip routed MoE losslessly.

A request keeps its leading drafts while their survival (the product of those probabilities) stays >= the threshold,
at least one. On static / bs == 1 full-block steps, the kept count k caps the request's verify at k + 1 rows in every
accept path (both static and compact in-graph DsparkVerifyEpilogue, sampling accept, and eager accept) and grades only
those k drafts in _observe_acceptance so the online acceptance estimator stays unbiased. On bs >= 2 compact steps,
returning the rebuilt RaggedVerifyLayout propagates the clamped verify_lens natively through packing, attention,
DsparkVerifyEpilogue, and _observe_acceptance. A dropped draft is thus rejected whatever the target computes for it
(100% lossless), and its verify rows skip their routed experts through XTier's decode-path token flags (attention being
causal, they feed neither the kept rows nor the accept): on a hybrid MoE mostly CPU work.
XTIER_DSPARK_CONFIDENCE=1 builds the head without truncating.
"""

import logging
import os

import torch

logger = logging.getLogger(__name__)
THRESHOLD = float(os.environ.get('XTIER_DSPARK_TRUNCATE', '0'))
COLLECT = os.environ.get('XTIER_DSPARK_CONFIDENCE', '0') == '1'
DSPARK = 'sglang.srt.speculative.dspark_components'
HEAD = 'sglang.srt.models.dspark.build_confidence_head'
WORKER = f'{DSPARK}.dspark_worker_v2.DSparkWorkerV2'
PLANNER = f'{DSPARK}.dspark_planner.DSparkVerifyPlanner'
EPILOGUE = f'{DSPARK}.dspark_verify.DsparkVerifyEpilogue'
EXECUTOR = f'{DSPARK}.dspark_verify.TargetVerifyExecutor'
ACCEPT = f'{DSPARK}.dspark_verify.accept_draft_tokens'
MAX_BS = 64
_state = {}   # caps: int32 [MAX_BS], flags, arange, stride; keep/trunc: current step


class _Cutoff:
    """What accept_draft_tokens and _observe_acceptance read of a ragged layout: the verify lengths."""

    def __init__(self, verify_lens):
        self.verify_lens = verify_lens


def _confidence_head(original, config, *args, **kwargs):
    head = original(config, *args, **kwargs)
    if head is not None:
        return head
    from sglang.srt.models.dspark import DSparkConfidenceHead   # as SGLang builds it outside static verify

    markov_rank = int(getattr(config, 'markov_rank', 0))
    with_markov = bool(getattr(config, 'confidence_head_with_markov', markov_rank > 0))
    logger.info('xtier: DSpark confidence head in static verify (%s)',
                f'verify truncated at survival < {THRESHOLD}' if THRESHOLD > 0 else 'not truncating')
    return DSparkConfidenceHead(hidden_size=int(config.hidden_size), markov_rank=markov_rank, with_markov=with_markov)


def _alloc_memory_pool(result, self, *args, **kwargs):
    """Before the target's CUDA graphs are captured: the token flags they read, the caps the accept graphs read."""
    from xtier.backend.method import active_flags

    stride = int(self.verify_num_draft_tokens)
    flags = active_flags(self.device)
    _state.update(flags=flags, stride=stride, trunc=False, logged=False, logged_batch=False,
                  arange=torch.arange(flags.numel(), dtype=torch.int32, device=self.device),
                  caps=torch.full((MAX_BS,), stride, dtype=torch.int32, device=self.device))
    return result


def _schedule_layout(original, self, *args, **kwargs):
    """Compute per-request survival caps on static verify or compact steps (bs==1 full-block & bs>=2 pre-pack)."""
    layout = original(self, *args, **kwargs)
    _state.pop('keep', None)
    if 'caps' not in _state:
        return layout
    if _state.pop('dirty', False):   # the accepts after the previous verify have read its caps
        _state['caps'].fill_(_state['stride'])
        _state['trunc'] = False
    confidence = kwargs.get('confidence')
    if confidence is None:
        return layout
    stride = _state['stride']
    bs, gamma = confidence.shape
    if bs > MAX_BS or gamma + 1 != stride or bs * stride > _state['flags'].numel():
        return layout
    # Compact multi-request (bs >= 2): clamp verify_lens on device BEFORE packing via from_verify_lens_device so
    # compact scatter offsets, epilogue accept/commit, and padding-row MoE skip stay 100% consistent (zero CPU sync).
    if (
        self.mode_value == 'compact'
        and bs >= 2
        and layout is not None
        and getattr(layout, 'verify_lens', None) is not None
        and hasattr(type(layout), 'from_verify_lens_device')
    ):
        survival = torch.cumprod(confidence.float(), dim=1)
        keep = (survival >= THRESHOLD).sum(dim=1).clamp_(min=1)
        cfg = getattr(self, '_schedule_cfg', None)
        floor = max(1, int(getattr(cfg, 'min_verify_len', 1)))
        cap = (keep + 1).clamp_(min=floor).to(dtype=layout.verify_lens.dtype)
        clamped = torch.minimum(layout.verify_lens, cap)
        tp_sync = getattr(self, '_tp_sync', None)
        if tp_sync is not None:
            from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

            tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, clamped)
        if not _state.get('logged_batch'):
            _state['logged_batch'] = True
            logger.info('xtier: DSpark compact bs>=2 pre-pack confidence truncation active (threshold=%s)', THRESHOLD)
        return type(layout).from_verify_lens_device(
            verify_lens=clamped,
            graph_num_tokens=int(layout.graph_num_tokens),
        )
    # Static verify (layout is None) OR compact single-request full-block (where SGLang skips budgeting and
    # compact row indexing for request 0 is identical to strided [0..keep]).
    eligible_static = layout is None and self.mode_value == 'static'
    eligible_compact_b1 = (
        self.mode_value == 'compact'
        and bs == 1
        and layout is not None
        and layout.is_full_block(stride)
    )
    if not (eligible_static or eligible_compact_b1):
        return layout
    survival = torch.cumprod(confidence.float(), dim=1)
    keep = (survival >= THRESHOLD).sum(dim=1).clamp_(min=1)
    _state['caps'][:bs].copy_(keep + 1)
    _state.update(keep=keep, dirty=True, trunc=True)
    if not _state.get('logged'):
        _state['logged'] = True
        logger.info('xtier: DSpark confidence truncation active (mode=%s, threshold=%s)', self.mode_value, THRESHOLD)
    return layout


def _begin_static_step(result, self, bs, *args, **kwargs):
    if 'keep' in _state:
        self.verify_lens_buf[:bs].copy_(_state['caps'][:bs])
        self._static_step_state = None   # refilled at the next untruncated step
    return result


def _begin_step(result, self, verify_lens, *args, **kwargs):
    if 'keep' in _state and verify_lens is not None:
        bs = int(verify_lens.shape[0])
        self.verify_lens_buf[:bs].copy_(_state['caps'][:bs])
    return result


def cutoff_layout(batch_size: int):
    """Ragged cutoff layout for the current truncated verify step, or None when untruncated."""
    if not _state.get('trunc'):
        return None
    caps = _state.get('caps')
    return None if caps is None else _Cutoff(caps[:batch_size])


def _accept(original, *args, **kwargs):
    if _state.get('trunc'):
        bs = kwargs['candidates'].shape[0]
        kwargs['cutoff_layout'] = cutoff_layout(bs)
    return original(*args, **kwargs)


def _observe_acceptance(original, self, *args, **kwargs):
    if _state.get('trunc'):
        features = kwargs.get('features')
        if features is not None:
            kwargs['layout'] = cutoff_layout(features.shape[0])
    return original(self, *args, **kwargs)


def _run_with_flags(original, self, *args, **kwargs):
    keep = _state.get('keep')
    if keep is not None:
        stride, flags, arange = _state['stride'], _state['flags'], _state['arange']
        rows = keep.numel() * stride
        flags[:rows].copy_((arange[:stride] <= keep[:, None]).view(-1))
        try:
            return original(self, *args, **kwargs)
        finally:
            flags[:rows].fill_(1)   # after the verify on its stream; the caps stay for the accepts that follow it
            _state.pop('keep', None)
    # Compact ragged verify with padded dummy rows [qo_indptr[-1] .. graph_num_tokens - 1]: skip routed MoE on padding.
    layout = kwargs.get('layout')
    if layout is not None and 'flags' in _state:
        tier = int(layout.graph_num_tokens)
        known = layout.total_verify_tokens
        flags = _state['flags']
        if 0 < tier <= flags.numel() and (known is None or known < tier):
            n_valid = layout.qo_indptr_device[-1]
            flags[:tier].copy_(_state['arange'][:tier] < n_valid)
            try:
                return original(self, *args, **kwargs)
            finally:
                flags[:tier].fill_(1)
    return original(self, *args, **kwargs)


def install(registry, hook_type):
    compact = os.environ.get('SGLANG_RAGGED_VERIFY_MODE', '').lower() == 'compact'
    if THRESHOLD <= 0 and not COLLECT and not compact:
        return
    if THRESHOLD > 0 or COLLECT:
        registry.register(HEAD, _confidence_head, hook_type.AROUND)
    if THRESHOLD > 0:
        registry.register(f'{WORKER}.alloc_memory_pool', _alloc_memory_pool, hook_type.AFTER)
        registry.register(f'{WORKER}._observe_acceptance', _observe_acceptance, hook_type.AROUND)
        registry.register(f'{PLANNER}.schedule_layout', _schedule_layout, hook_type.AROUND)
        registry.register(f'{EPILOGUE}.begin_static_step', _begin_static_step, hook_type.AFTER)
        registry.register(f'{EPILOGUE}.begin_step', _begin_step, hook_type.AFTER)
        registry.register(ACCEPT, _accept, hook_type.AROUND)
        registry.register(f'{EXECUTOR}.run_non_compact', _run_with_flags, hook_type.AROUND)
        registry.register(f'{EXECUTOR}.run_compact', _run_with_flags, hook_type.AROUND)
    elif compact:
        registry.register(f'{WORKER}.alloc_memory_pool', _alloc_memory_pool, hook_type.AFTER)
        registry.register(f'{EXECUTOR}.run_compact', _run_with_flags, hook_type.AROUND)
