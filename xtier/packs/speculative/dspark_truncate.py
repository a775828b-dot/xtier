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
from typing import Optional

import torch

logger = logging.getLogger(__name__)
THRESHOLD = float(os.environ.get('XTIER_DSPARK_TRUNCATE', '0'))
DINKELBACH = os.environ.get('XTIER_DSPARK_DINKELBACH', '0').strip().lower() in ('1', 'true', 'yes', 'on')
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


def build_renewal_cost_vector(gamma: int, planner=None, device=None) -> torch.Tensor:
    """Build smooth per-verify-length step-cost vector C[0..gamma-1] (ms for verify_len = k+1 = 2..gamma+1).

    Anchored to the loaded sps-table.json when present; smooths flat graph-tier plateaus with active_flags MoE
    marginal cost (~1.2 ms/row) so Dinkelbach renewal maximization k* = argmax_k (1 + sum_{j<=k} S_j) / C(k+1)
    accurately trades expected accepted tokens against real CPU-MoE + CUDA-graph step latency.
    """
    sps = getattr(getattr(planner, '_budget_planner', None), '_sps_table', None) if planner is not None else None
    raw_ms = []
    if sps is not None and hasattr(sps, 'step_time'):
        for k in range(1, gamma + 1):
            raw_ms.append(float(sps.step_time(num_reqs=1, budget=k)) * 1e3)
    else:
        # Calibrated PRO 5000 + EPYC 9334 fallback (matches configs/ds41-pro5000-nps4/sps-table.json).
        for k in range(1, gamma + 1):
            m = k + 1
            if m <= 2:
                raw_ms.append(20.48)
            elif m <= 6:
                raw_ms.append(25.86)
            elif m <= 12:
                raw_ms.append(35.59)
            else:
                raw_ms.append(35.59 + 2.2 * (m - 12))
    # Smooth flat plateaus within a tier with linear ramp from tier floor to tier ceiling so active_flags MoE
    # skipping is priced accurately (~1.1-1.3 ms/row inside M=2..6, ~0.8 ms/row inside M=7..12).
    eff_ms = list(raw_ms)
    base = eff_ms[0]
    if gamma >= 5 and eff_ms[4] > base + 0.5:
        slope_lo = (eff_ms[4] - base) / 4.0
        for k in range(1, min(5, gamma)):
            eff_ms[k] = base + slope_lo * k
    if gamma >= 11 and eff_ms[10] > eff_ms[4] + 1.0:
        # Step jump when moving from 6-tok graph tier to 12-tok graph tier (~60% fixed tier jump + ~40% per-row MoE)
        tier_base = eff_ms[4] + 0.60 * (eff_ms[10] - eff_ms[4])
        slope_hi = 0.40 * (eff_ms[10] - eff_ms[4]) / 6.0
        for k in range(5, gamma):
            eff_ms[k] = tier_base + slope_hi * (k - 4)
    return torch.tensor(eff_ms, dtype=torch.float32, device=device)


def dinkelbach_keep(confidence: torch.Tensor, cost_vec: torch.Tensor, max_keep: Optional[int] = None) -> torch.Tensor:
    """Exact zero-sync GPU renewal-rate maximizer: k* = argmax_{k in 1..K} (1 + sum_{j=1..k} S_j) / C(k+1)."""
    g = int(confidence.shape[1])
    k_lim = g if max_keep is None else max(1, min(g, int(max_keep)))
    surv = torch.cumprod(confidence[:, :k_lim].float().clamp_(0.0, 1.0), dim=1)
    expected_toks = 1.0 + torch.cumsum(surv, dim=1)
    rates = expected_toks / cost_vec[:k_lim].unsqueeze(0)
    return (torch.argmax(rates, dim=1) + 1).to(torch.int32)


def _compute_keep(confidence: torch.Tensor, planner, max_keep: Optional[int] = None) -> torch.Tensor:
    if DINKELBACH:
        key = ('cost_vec', int(confidence.shape[1]), confidence.device)
        cv = _state.get(key)
        if cv is None:
            cv = build_renewal_cost_vector(int(confidence.shape[1]), planner=planner, device=confidence.device)
            _state[key] = cv
        return dinkelbach_keep(confidence, cv, max_keep=max_keep)
    g = int(confidence.shape[1])
    k_lim = g if max_keep is None else max(1, min(g, int(max_keep)))
    survival = torch.cumprod(confidence[:, :k_lim].float(), dim=1)
    return (survival >= THRESHOLD).sum(dim=1).clamp_(min=1).to(torch.int32)


def _schedule_layout(original, self, *args, **kwargs):
    """Compute per-request Dinkelbach/survival caps on static verify or compact steps (incl. superblock tier switch)."""
    layout = original(self, *args, **kwargs)
    _state.pop('keep', None)
    if 'caps' not in _state:
        return layout
    if _state.pop('dirty', False):   # the accepts after the previous verify have read its caps
        _state['caps'].fill_(_state['stride'])
        _state['trunc'] = False
    stride = _state['stride']
    confidence = kwargs.get('confidence')

    from xtier.packs.speculative import dspark_superblock as _sb

    tier_hint = _sb.get_tier_hint()
    max_req_keep = _sb.get_max_req_keep()

    if confidence is None:
        if self.mode_value != 'compact' or tier_hint is None:
            return layout
        req_idx = kwargs.get('req_pool_indices')
        if req_idx is not None:
            bs = int(req_idx.shape[0])
            dev = kwargs.get('device') or req_idx.device
        elif layout is not None and getattr(layout, 'verify_lens', None) is not None:
            bs = int(layout.verify_lens.shape[0])
            dev = layout.verify_lens.device
        else:
            return layout
        gamma = stride - 1
        decoupled = False
    else:
        bs, gamma = confidence.shape
        dev = confidence.device
        # Defensive narrow-confidence fallback when decoupled draft_gamma < verify_gamma
        # (dspark_superblock widens proposals at the source, so normal steps see gamma + 1 == stride).
        decoupled = False
        if gamma + 1 != stride:
            dg, vg = _sb.get_decoupled_gammas()
            decoupled = (
                dg is not None
                and vg is not None
                and int(dg) == int(gamma)
                and int(vg) + 1 == int(stride)
            )
            if not decoupled:
                return layout

    if bs <= 0 or bs > MAX_BS or bs * stride > _state['flags'].numel():
        return layout

    def _keep(max_keep: Optional[int] = None) -> torch.Tensor:
        k_lim = gamma if max_keep is None else max(1, min(gamma, int(max_keep)))
        if THRESHOLD <= 0 or confidence is None:
            return torch.full((bs,), k_lim, dtype=torch.int32, device=dev)
        return _compute_keep(confidence, self, max_keep=k_lim)

    def _resolve_compact_tier(target_tokens: int) -> Optional[int]:
        if hasattr(self, '_compact_graph_tier'):
            res = self._compact_graph_tier(int(target_tokens))
            if res is not None:
                return int(res)
        runner = getattr(self, 'model_runner', None)
        tiers = getattr(getattr(runner, 'decode_cuda_graph_runner', None), 'capture_num_tokens', None)
        if not tiers:
            tiers = getattr(getattr(runner, 'graph_runner', None), 'capture_num_tokens', None)
        if tiers:
            for t in sorted(int(x) for x in tiers):
                if t >= int(target_tokens):
                    return t
        return None

    # Decoupled superblock compact bs==1 (e.g. stride=12, draft_gamma=5): select zero-sync CPU-known graph tier
    # (6 on ordinary prose steps -> 0 overhead; 12 on SAM superblock hits -> up to 12 tokens in one verify!).
    if (
        self.mode_value == 'compact'
        and bs == 1
        and layout is not None
        and hasattr(type(layout), 'from_verify_lens_device')
    ):
        if tier_hint is None and decoupled:
            tier_hint = gamma + 1
            max_req_keep = gamma
        if tier_hint is not None and 2 <= int(tier_hint) <= stride:
            resolved_tier = _resolve_compact_tier(int(tier_hint))
            if resolved_tier is not None and resolved_tier <= stride:
                k_lim = min(resolved_tier - 1, int(max_req_keep) if max_req_keep is not None else (resolved_tier - 1))
                keep = _keep(max_keep=k_lim)
                cfg = getattr(self, '_schedule_cfg', None)
                floor = max(1, int(getattr(cfg, 'min_verify_len', 1)))
                vlen = (keep + 1).clamp_(min=floor, max=resolved_tier).to(dtype=layout.verify_lens.dtype)
                tp_sync = getattr(self, '_tp_sync', None)
                if tp_sync is not None:
                    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

                    tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, vlen)
                if not _state.get('logged'):
                    _state['logged'] = True
                    logger.info(
                        'xtier: DSpark superblock compact truncation active (dinkelbach=%s, stride=%d, tier=%d)',
                        DINKELBACH, stride, resolved_tier,
                    )
                return type(layout).from_verify_lens_device(
                    verify_lens=vlen,
                    graph_num_tokens=resolved_tier,
                )

    # Compact multi-request (bs >= 2): clamp verify_lens on device BEFORE packing via from_verify_lens_device so
    # compact scatter offsets, epilogue accept/commit, and padding-row MoE skip stay 100% consistent (zero CPU sync).
    # Also rescues step-1 verify-all batches when SGLang returned layout=None because bs*stride (e.g. 4*12=48) > max_tier (24).
    if self.mode_value == 'compact' and bs >= 2:
        if tier_hint is None and decoupled:
            tier_hint = bs * (gamma + 1)
            max_req_keep = gamma
        capped_superblock = (
            tier_hint is not None
            and max_req_keep is not None
            and int(max_req_keep) < stride - 1
        )
        if THRESHOLD <= 0 and not capped_superblock:
            return layout
        if (
            layout is not None
            and getattr(layout, 'verify_lens', None) is not None
            and hasattr(type(layout), 'from_verify_lens_device')
        ):
            target_tier = int(layout.graph_num_tokens)
            if capped_superblock:
                resolved_tier = _resolve_compact_tier(int(tier_hint))
                if resolved_tier is not None and resolved_tier >= bs * (int(max_req_keep) + 1):
                    target_tier = min(target_tier, resolved_tier)
            keep = _keep(max_keep=(int(max_req_keep) if capped_superblock else max_req_keep))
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
                logger.info(
                    'xtier: DSpark compact bs>=2 pre-pack truncation active (dinkelbach=%s, threshold=%s, tier=%d)',
                    DINKELBACH, THRESHOLD, target_tier,
                )
            return type(layout).from_verify_lens_device(
                verify_lens=clamped,
                graph_num_tokens=target_tier,
            )
        if layout is None and capped_superblock:
            resolved_tier = _resolve_compact_tier(int(tier_hint))
            if resolved_tier is not None and resolved_tier >= bs * (int(max_req_keep) + 1):
                from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

                keep = _keep(max_keep=int(max_req_keep))
                cfg = getattr(self, '_schedule_cfg', None)
                floor = max(1, int(getattr(cfg, 'min_verify_len', 1)))
                vlen = (keep + 1).clamp_(min=floor, max=int(max_req_keep) + 1).to(dtype=torch.int32)
                tp_sync = getattr(self, '_tp_sync', None)
                if tp_sync is not None:
                    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

                    tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, vlen)
                if not _state.get('logged_batch'):
                    _state['logged_batch'] = True
                    logger.info(
                        'xtier: DSpark compact bs>=2 rescued onto capped tier=%d (dinkelbach=%s, threshold=%s)',
                        resolved_tier, DINKELBACH, THRESHOLD,
                    )
                return RaggedVerifyLayout.from_verify_lens_device(
                    verify_lens=vlen,
                    graph_num_tokens=resolved_tier,
                )
    if THRESHOLD <= 0 or confidence is None:
        return layout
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
    keep = _compute_keep(confidence, self, max_keep=max_req_keep)
    _state['caps'][:bs].copy_(keep + 1)
    _state.update(keep=keep, dirty=True, trunc=True)
    if not _state.get('logged'):
        _state['logged'] = True
        logger.info('xtier: DSpark truncation active (mode=%s, dinkelbach=%s, threshold=%s)', self.mode_value, DINKELBACH, THRESHOLD)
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
        from xtier.packs.speculative import dspark_superblock as _sb

        registry.register(f'{WORKER}.alloc_memory_pool', _alloc_memory_pool, hook_type.AFTER)
        if _sb.enabled():
            registry.register(f'{PLANNER}.schedule_layout', _schedule_layout, hook_type.AROUND)
        registry.register(f'{EXECUTOR}.run_compact', _run_with_flags, hook_type.AROUND)
