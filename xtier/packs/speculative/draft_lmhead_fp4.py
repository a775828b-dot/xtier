"""Full-rank W4A16 NVFP4 (4/6-MSE) copy of the target's BF16 LM head for DSpark drafts (XTIER_DRAFT_LMHEAD_FP4).

On Blackwell (SM100/SM120) GPUs, replaces the row-scaled FP8 draft LM head (~632 MiB, ~0.65 ms on RTX PRO 5000) with a
full-rank block-16 NVFP4 weight copy (~355 MiB, saving ~277 MiB VRAM) evaluated against exact BF16 activations via
FlashInfer's CuTe-DSL ``mm_bf16_fp4`` kernel (~0.356 ms at M=5, ~0.373 ms at M=20 — ~1.82x faster than FP8, ~3.24x
faster than BF16).

Why full-rank W4A16 NVFP4 instead of low-rank SVD:
  - Preserves all H=5120 singular dimensions (real DeepSeek-V4.1-Flash LM head has a flat singular spectrum where low-rank
    SVD degrades DSpark accept_len severely).
  - Keeps activations in exact BF16 (single kernel launch, 100% CUDA-graph capturable, zero activation quantization
    error, ~18 ms one-time quantization at startup).
  - Strictly lossless on target output (TVD = 0 at T=0 and T>0): used only for draft proposals; target verifies with its
    exact BF16 LM head and T>0 rejection sampling consumes the exact same draft logits used to sample.
  - Falls back cleanly to ``draft_lmhead_fp8`` whenever Blackwell CuTe-DSL NVFP4 is unavailable or shapes are unaligned.
"""

from __future__ import annotations

import logging
import os

import torch

from xtier.packs.speculative import draft_lmhead_fp8

logger = logging.getLogger(__name__)
DRAFT_PROJECT = draft_lmhead_fp8.DRAFT_PROJECT
_SUPPORTED_MAJORS = (10, 11, 12)


def enabled() -> bool:
    return os.environ.get('XTIER_DRAFT_LMHEAD_FP4', '1') != '0'


def configured_4over6_mode() -> str:
    raw = os.environ.get('XTIER_DRAFT_LMHEAD_FP4_4OVER6', 'mse').strip().lower()
    if raw in ('0', 'off', 'false', 'none'):
        return 'off'
    if raw == 'mae':
        return 'mae'
    return 'mse'


def quantize_lm_head(lm_head, err_mode: str | None = None) -> bool:
    """Build full-rank W4A16 NVFP4 copy on ``lm_head._xtier_draft_fp4`` (returns False on fallback)."""
    weight = lm_head.weight.data
    if weight.dtype != torch.bfloat16 or weight.dim() != 2 or not weight.is_cuda:
        return False
    major, _ = torch.cuda.get_device_capability(weight.device)
    if major not in _SUPPORTED_MAJORS:
        return False
    v, h = int(weight.shape[0]), int(weight.shape[1])
    if v % 16 != 0 or h % 16 != 0:
        return False
    mode = configured_4over6_mode() if err_mode is None else err_mode.strip().lower()
    try:
        import flashinfer
        cfg = None
        if mode in ('mse', 'mae'):
            enum_val = (flashinfer.NVFP44Over6ErrMode.MSE if mode == 'mse'
                        else flashinfer.NVFP44Over6ErrMode.MAE)
            cfg = flashinfer.NVFP44Over6Config(err_mode=enum_val)
        w_contig = weight.contiguous()
        with torch.inference_mode():
            w_gs = flashinfer.make_nvfp4_global_scale(w_contig, False, nvfp4_4over6_config=cfg)
            w_nv4, w_sf = flashinfer.nvfp4_quantize(w_contig, w_gs, nvfp4_4over6=cfg)
            alpha = (1.0 / w_gs).to(torch.float32)
            b_prep, sf_prep, alpha_prep = flashinfer.prepare_bf16_fp4_weights(
                w_nv4, w_sf, alpha, backend='cute-dsl', block_size=16,
            )
            del w_nv4, w_sf, w_gs, alpha
        lm_head._xtier_draft_fp4 = (flashinfer.mm_bf16_fp4, b_prep, sf_prep, alpha_prep, v, h)
        nbytes = (b_prep.numel() * b_prep.element_size() + sf_prep.numel() * sf_prep.element_size()
                  + (alpha_prep.numel() * alpha_prep.element_size() if alpha_prep is not None else 0))
        tag = f'4/6-{mode}' if cfg is not None else 'std'
        logger.info(
            'xtier: DSpark draft LM head as full-rank W4A16 NVFP4 (%s) %s (%.1f MiB, vs %.1f MiB FP8)',
            tag, (v, h), nbytes / 2**20, (v * h) / 2**20,
        )
        return True
    except Exception as exc:
        logger.warning('xtier: NVFP4 draft LM head unavailable (%s); falling back to FP8', exc)
        return False


def attach_shared(result, self, *args, **kwargs):
    """After DSpark attaches target lm_head (before CUDA graph capture): build NVFP4 copy or fall back to FP8."""
    head = getattr(self, 'lm_head', None)
    if (head is not None and getattr(head, 'weight', None) is not None and head.weight.dtype == torch.bfloat16
            and head.weight.dim() == 2 and getattr(head, '_xtier_draft_fp4', None) is None):
        if not quantize_lm_head(head):
            if getattr(head, '_xtier_draft_fp8', None) is None:
                draft_lmhead_fp8.quantize_lm_head(head)
    return result


def project(packed, hidden: torch.Tensor) -> torch.Tensor:
    mm_fn, b_prep, sf_prep, alpha_prep, v, h = packed
    x2d = hidden.reshape(-1, h)
    if x2d.shape[0] == 0:
        return torch.empty((*hidden.shape[:-1], v), dtype=torch.bfloat16, device=x2d.device)
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = mm_fn(x2d, b_prep, sf_prep, alpha_prep, backend='cute-dsl', out_dtype=torch.bfloat16, block_size=16)
    return out.view(*hidden.shape[:-1], v)


def draft_project(original, hidden, lm_head):
    packed = getattr(lm_head, '_xtier_draft_fp4', None)
    if packed is not None:
        return project(packed, hidden)
    return draft_lmhead_fp8.draft_project(original, hidden, lm_head)


def install(registry, hook_type, draft_model: str):
    registry.register(f'{draft_model}.attach_shared_modules', attach_shared, hook_type.AFTER)
    draft_lmhead_fp8.register_project(registry, hook_type)
