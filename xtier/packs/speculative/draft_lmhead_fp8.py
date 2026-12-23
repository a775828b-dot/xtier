"""Row-scaled FP8 E4M3 copy of the target's BF16 LM head for DSpark drafts (XTIER_DRAFT_LMHEAD_FP8, default on)."""

import logging
import weakref

import torch

logger = logging.getLogger(__name__)
FP8_MAX = 448.0
DRAFT_PROJECT = 'sglang.srt.models.dspark.project_through_lm_head'
_installed = weakref.WeakSet()


def quantize_lm_head(lm_head):
    """Row-scaled FP8 E4M3 copy of a BF16 LM head for the draft: (weight [vocab, hidden], scales [1, vocab])."""
    weight = lm_head.weight.data
    n, k = weight.shape
    qweight = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale = torch.empty((n, 1), dtype=torch.float32, device=weight.device)
    for start in range(0, n, 8192):   # bounded FP32 transients
        rows = weight[start:start + 8192].float()
        sc = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
        qweight[start:start + 8192] = (rows / sc).to(torch.float8_e4m3fn)
        scale[start:start + 8192] = sc
    lm_head._xtier_draft_fp8 = (qweight, scale.t().contiguous())
    logger.info('xtier: DSpark draft LM head as a row-scaled FP8 copy %s (%.2f GiB)', tuple(qweight.shape),
                qweight.numel() / 2**30)


def attach_shared(result, self, *args, **kwargs):
    """After the DSpark draft attached the target's LM head (before its graphs are captured)."""
    head = getattr(self, 'lm_head', None)
    if (head is not None and getattr(head, 'weight', None) is not None and head.weight.dtype == torch.bfloat16
            and head.weight.dim() == 2 and getattr(head, '_xtier_draft_fp8', None) is None):
        quantize_lm_head(head)
    return result


def draft_project(original, hidden, lm_head):
    packed_fp4 = getattr(lm_head, '_xtier_draft_fp4', None)
    if packed_fp4 is not None:
        mm_fn, b_prep, sf_prep, alpha_prep, v, h = packed_fp4
        x2d = hidden.reshape(-1, h)
        if x2d.shape[0] == 0:
            return torch.empty((*hidden.shape[:-1], v), dtype=torch.bfloat16, device=x2d.device)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out = mm_fn(x2d, b_prep, sf_prep, alpha_prep, backend='cute-dsl', out_dtype=torch.bfloat16, block_size=16)
        return out.view(*hidden.shape[:-1], v)
    packed = getattr(lm_head, '_xtier_draft_fp8', None)
    if packed is None:
        return original(hidden, lm_head)
    qweight, scale = packed
    x = hidden.reshape(-1, hidden.shape[-1]).float()
    sx = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / FP8_MAX
    out = torch._scaled_mm((x / sx).to(torch.float8_e4m3fn), qweight.t(), scale_a=sx, scale_b=scale,
                           out_dtype=torch.bfloat16)
    return out.view(*hidden.shape[:-1], qweight.shape[0])


def register_project(registry, hook_type):
    if registry not in _installed:
        _installed.add(registry)
        registry.register(DRAFT_PROJECT, draft_project, hook_type.AROUND)


def install(registry, hook_type, draft_model: str):
    registry.register(f'{draft_model}.attach_shared_modules', attach_shared, hook_type.AFTER)
    register_project(registry, hook_type)
