"""Skip no-op vocabulary bitmask allocation, H2D copy, and GPU masking while ReasonerGrammarObject is inside an open
unconstrained reasoning region (XTIER_THINKING_GRAMMAR_FAST=1, default on).

SGLang's ReasonerGrammarObject already defers inner JSON/EBNF grammar constraints until ``think_end_ids`` or
``tool_start_ids`` completes, leaving every bit of ``vocab_mask`` set to 1 while thinking (when no think-token budget or
strict thinking token filter is active). Returning ``None`` from ``build_grammar_mask`` / ``build_grammar_vocab_mask``
when no token in the step can complete a reasoning terminator elides the CPU bitmask allocation, DFS walk, H2D DMA copy,
and device ``apply_vocab_mask`` kernel without altering token acceptance or risking boundary overshoot.
"""

from __future__ import annotations

import os

ENABLED = os.environ.get('XTIER_THINKING_GRAMMAR_FAST', '1') == '1'
GM = 'sglang.srt.sampling.grammar_mask'


def _is_unconstrained_thinking(g) -> bool:
    if g is None or getattr(g, 'finished', False):
        return True
    is_thinking = getattr(g, '_is_thinking', None)
    if is_thinking is None or not is_thinking():
        return False
    if getattr(g, 'reasoning_in_grammar', True):
        return False
    if getattr(g, 'enable_token_filter', True):
        return False
    if getattr(g, 'max_think_tokens', 0) >= 0:
        return False
    return bool(getattr(g, 'think_end_ids', None))


def _boundary_end_tokens(g) -> tuple[int, ...]:
    ends = []
    te = getattr(g, 'think_end_ids', None)
    if te:
        ends.append(int(te[-1]))
    ts = getattr(g, 'tool_start_ids', None)
    if ts:
        ends.append(int(ts[-1]))
    return tuple(ends)


def _build_grammar_mask(original, grammars, *args, **kwargs):
    if grammars and all(_is_unconstrained_thinking(g) for g in grammars):
        return None
    return original(grammars, *args, **kwargs)


def _build_grammar_vocab_mask(original, *, reqs, tree, sampling_info, device, barrier):
    # Check fast-path eligibility after advancing previous step's committed tokens via barrier.
    # If not eligible, pass barrier=None into original so barrier() never runs twice.
    if barrier is not None:
        barrier()
    active_reqs = [(i, r.grammar) for i, r in enumerate(reqs) if r.grammar is not None]
    if not active_reqs:
        return None
    if all(_is_unconstrained_thinking(g) for _, g in active_reqs):
        _, _, draft_tokens_cpu = tree.resolve()
        hit_boundary = False
        for i, g in active_reqs:
            stop_last = _boundary_end_tokens(g)
            row_tokens = draft_tokens_cpu[i].tolist()
            if any(tok in stop_last for tok in row_tokens):
                hit_boundary = True
                break
        if not hit_boundary:
            return None
    return original(reqs=reqs, tree=tree, sampling_info=sampling_info, device=device, barrier=None)


def install(registry, hook_type):
    if not ENABLED:
        return
    registry.register(f'{GM}.build_grammar_mask', _build_grammar_mask, hook_type.AROUND)
    registry.register(f'{GM}.build_grammar_vocab_mask', _build_grammar_vocab_mask, hook_type.AROUND)
