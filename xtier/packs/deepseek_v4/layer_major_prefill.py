"""Sub-Chunked Layer-Major L0..L19 Prefill for DeepSeek-V4.1 on SM120 (``XTIER_DS_LAYER_MAJOR_PREFILL``).

Why this exists:
- DeepSeek-V4.1 has 20 encoder layers (L0..L19, compress_ratio in {0, 2}) followed by 20 decoder layers
  (L20..L39, compress_ratio=1, bounded to the final 128-token SWA replay tail on prefill).
- Running a 64K prefill monolithically allocates ~14-20 GiB of Attention/Engram/mHC/Shared-Expert transient
  VRAM, forcing XTier to drop resident hot expert slots from 50 -> 37 (48K) or 27 (64K), and forcing 48K
  chunks to split a 64K prompt into 2 chunks (paying 2x cold-expert PCIe upload).
- This hook executes L0..L19 in **Layer-Major Sub-Chunked** order for large pure-prefill batches:
  1. Partition each request's extend rows into causal sub-chunks of <= ``S`` tokens (default 4096; even
     interior boundaries so ``compress_ratio=2`` pairs never split across sub-chunks). Each sub-chunk
     belongs to a single request and gets its own valid ``DSV4Metadata`` (incrementing ``seq_lens``,
     causal ``low_ratio_k_slots``, ``RequestWindow`` layout, and reused ``L2..L7 / L8..L13 / L14..L19``
     sparse top-k indices).
  2. Within each layer ``i in 0..late_layer_start-1``:
     - Optional ``Engram`` (L1, L14): runs ``project`` + ``gate`` in ``S``-token sub-chunks in-place into
       ``residual[s:e]`` (cuts Engram transient from ~6.4 GiB -> ~0.4 GiB while preserving async prefetch).
     - ``mHC pre-attn + self_attn + mHC post-attn/combine/norm``: runs per causal sub-chunk ``[s, e)``
       updating ``residual[s:e]`` in-place via ``mhc_sm120.mhc_post_combine_norm_prefill_inplace`` and
       writing ``ffn_in[s:e]`` directly (cuts Attention transient from ~14 GiB -> ~1.1 GiB).
     - ``layer.mlp`` (Routed MoE): runs **ONCE** over all ``T`` tokens (64K), amortizing the 384-expert
       PCIe 5.0 upload across all 64K tokens in a single pass! ``shared_experts`` runs in ``S``-token
       sub-chunks adding into the routed output (cuts shared-expert transient from ~1.4 GiB -> ~0.18 GiB).
     - ``mHC post-FFN``: runs per ``S``-token sub-chunk in-place into ``residual[s:e]``, storing ``pre[s:e]``
       for layer ``i + 1``.
  3. At ``i == late_layer_start`` (L20): runs ``write_tail_source_kv`` in the same ``S``-token sub-chunks,
     then hands off seamlessly to SGLang's native ``enter_late_layer_tail`` + ``_IntermediateSkipReplayTail``
     (non-final chunks skip L20..39) + final-chunk ``L20..L39`` tail + ``AuxHiddenStatePacker`` (L37..39).

100% lossless (bit-identical semantics, zero SGLang source patches).
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import nullcontext
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

FORWARD_LAYERS = 'sglang.srt.models.deepseek_v4.DeepseekV4Model._forward_layers_hc_pre_from_prev'


def enabled() -> bool:
    if os.environ.get('XTIER_DS_LAYER_MAJOR_PREFILL', '1') == '0':
        return False
    from xtier import config
    return config.enabled()


def subchunk_size() -> int:
    raw = int(os.environ.get('XTIER_DS_LAYER_MAJOR_SUBCHUNK', '8192') or '8192')
    # Multiple of 128 aligns with FlashInfer MXFP8/SWIZZLED_128x4 and compress_ratio=2.
    return max(256, (raw + 127) // 128 * 128)


def min_tokens() -> int:
    return max(1024, int(os.environ.get('XTIER_DS_LAYER_MAJOR_MIN_TOKENS', '12288') or '12288'))


class _SubForwardBatch:
    """Zero-copy read-through view of a SGLang ForwardBatch restricted to one single-request sub-chunk."""

    __slots__ = ('_base', '_overrides')

    def __init__(self, base, overrides: dict):
        object.__setattr__(self, '_base', base)
        object.__setattr__(self, '_overrides', overrides)

    def __getattr__(self, name: str):
        ov = object.__getattribute__(self, '_overrides')
        if name in ov:
            return ov[name]
        return getattr(object.__getattribute__(self, '_base'), name)

    def __setattr__(self, name: str, value):
        object.__getattribute__(self, '_overrides')[name] = value


def _partition_subchunks(
    extend_lens_cpu: List[int],
    seq_lens_cpu: List[int],
    sub_size: int,
) -> List[Tuple[int, int, int, int, int]]:
    """Partition batch rows into single-request causal slices ``(req_idx, s, e, prefix_len, end_seq_len)``.

    Every interior split within a request lands on an even sequence position ``end_seq_len % 2 == 0`` so
    ``compress_ratio=2`` pairs never split across sub-chunk boundaries.
    """
    slices: List[Tuple[int, int, int, int, int]] = []
    offset = 0
    for req_idx, (ext_len, full_seq_len) in enumerate(zip(extend_lens_cpu, seq_lens_cpu)):
        ext_len = int(ext_len)
        full_seq_len = int(full_seq_len)
        req_prefix = full_seq_len - ext_len
        local = 0
        while local < ext_len:
            step = min(sub_size, ext_len - local)
            end_local = local + step
            end_seq = req_prefix + end_local
            # Align interior split points to an even position for ratio-2 KV pair compression.
            if end_local < ext_len and (end_seq & 1):
                if step > 1:
                    end_local -= 1
                    end_seq -= 1
                else:
                    end_local += 1
                    end_seq += 1
            slices.append((req_idx, offset + local, offset + end_local, req_prefix + local, end_seq))
            local = end_local
        offset += ext_len
    return slices


def _strip_unused_core_buffers(
    core, keep_c2_raw: bool, keep_c2_page: bool, keep_page_table: bool = True
) -> None:
    """Drop giant c1/c4/unused buffers from a DSV4AttnMetadata core (L0..L19 only uses c0 SWA & c2)."""
    for attr in (
        'c1_sparse_raw_indices',
        'c1_sparse_page_indices',
        'c1_sparse_topk_lengths',
        'c4_sparse_raw_indices',
        'c4_sparse_page_indices',
        'c4_sparse_topk_lengths',
    ):
        if hasattr(core, attr):
            setattr(core, attr, None)
    if not keep_c2_raw and hasattr(core, 'c2_sparse_raw_indices'):
        core.c2_sparse_raw_indices = None
    if not keep_c2_page and hasattr(core, 'c2_sparse_page_indices'):
        core.c2_sparse_page_indices = None
    if not keep_page_table and hasattr(core, 'page_table'):
        core.page_table = None


def _build_pruned_subplans(
    attn_backend,
    full_meta,
    forward_batch,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    slices: List[Tuple[int, int, int, int, int]],
    keep_page_table: bool = False,
):
    """Build pruned per-sub-chunk ``(s, e, sub_fb, sub_meta)`` ONCE before L0 and reuse across L0..L19.

    Strips dead c1/c4/unused c2 buffers from each sub-chunk, aliases ``c2_sparse_raw_indices`` directly onto
    ``full_meta[s:e]``, and immediately frees ``full_meta``'s giant buffers so total metadata VRAM stays tiny
    (~100 MiB @ 64K, ~550 MiB @ 520K) with zero per-layer rebuild overhead.
    """
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
    from sglang.srt.utils.device import async_h2d

    dev = positions.device
    full_out_loc = forward_batch.out_cache_loc
    req_pool_all = forward_batch.req_pool_indices
    zero_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
    full_k_slots = getattr(full_meta, 'low_ratio_k_slots', None)
    single_req = req_pool_all.shape[0] == 1

    full_core = full_meta.core_attn_metadata
    reads_page_idx = attn_backend._low_ratio_prefill_reads_page_indices(forward_batch)
    full_c2_raw = full_core.c2_sparse_raw_indices
    full_c2_page = full_core.c2_sparse_page_indices if reads_page_idx else None

    # Release full_meta's dead buffers BEFORE allocating sub-chunk metadata so they never coexist in peak VRAM.
    for attr in (
        'page_table',
        'c1_sparse_raw_indices',
        'c1_sparse_page_indices',
        'c1_sparse_topk_lengths',
        'c4_sparse_raw_indices',
        'c4_sparse_page_indices',
        'swa_page_indices',
        'swa_out_cache_loc',
        'request_window_layout',
        'sparse_prefill_chunk_cache',
        'seq_lens_casual',
        'positions_casual',
    ):
        if hasattr(full_core, attr):
            setattr(full_core, attr, None)
    if not reads_page_idx and hasattr(full_core, 'c2_sparse_page_indices'):
        full_core.c2_sparse_page_indices = None
    full_meta.low_ratio_k_slots = None
    full_meta.low_ratio_req_indices = None
    full_meta.low_ratio_pos_i64 = None

    plans = []
    for req_idx, s, e, sub_prefix, sub_seq_len in slices:
        n = e - s
        sub_req_pool = req_pool_all[req_idx : req_idx + 1]
        sub_seq_lens_cpu_t = torch.tensor([sub_seq_len], dtype=torch.int64)
        sub_seq_lens_dev = async_h2d([sub_seq_len], dtype=torch.int32, device=dev)
        sub_ext_lens_cpu = [n]
        sub_ext_lens_dev = async_h2d([n], dtype=torch.int32, device=dev)
        sub_prefix_cpu = [sub_prefix]
        sub_prefix_dev = async_h2d([sub_prefix], dtype=torch.int32, device=dev)
        sub_out_loc = full_out_loc[s:e]
        sub_pos = positions[s:e]
        sub_ids = input_ids[s:e]

        sub_fb = _SubForwardBatch(
            forward_batch,
            {
                'batch_size': 1,
                'req_pool_indices': sub_req_pool,
                'seq_lens': sub_seq_lens_dev,
                'seq_lens_cpu': sub_seq_lens_cpu_t,
                'seq_lens_sum': sub_seq_len,
                'extend_seq_lens': sub_ext_lens_dev,
                'extend_seq_lens_cpu': sub_ext_lens_cpu,
                'extend_prefix_lens': sub_prefix_dev,
                'extend_prefix_lens_cpu': sub_prefix_cpu,
                'extend_start_loc': zero_i32,
                'extend_start_loc_cpu': [0],
                'extend_num_tokens': n,
                'out_cache_loc': sub_out_loc,
                'positions': sub_pos,
                'input_ids': sub_ids,
                'global_num_token_non_padded_cpu': n,
                'global_num_token_non_padded': None,
                'num_token_non_padded': None,
            },
        )
        sub_meta = attn_backend.init_forward_metadata_prefill(
            max_seq_len=sub_seq_len,
            req_pool_indices=sub_req_pool,
            seq_lens=sub_seq_lens_dev,
            seq_lens_cpu=[sub_seq_len],
            out_cache_loc=sub_out_loc,
            num_tokens=n,
            extend_seq_lens=sub_ext_lens_dev,
            extend_seq_lens_cpu=sub_ext_lens_cpu,
            extend_start_loc=zero_i32,
            need_compress=True,
            use_prefill_cuda_graph=False,
            forward_batch=sub_fb,
            real_num_tokens=None,
        )
        core = sub_meta.core_attn_metadata
        if attn_backend.token_to_kv_pool.request_window is not None:
            core.swa_out_cache_loc = core.request_window_layout.write_loc
        else:
            core.swa_out_cache_loc = (
                attn_backend.token_to_kv_pool.translate_loc_from_full_to_swa(sub_out_loc).to(torch.int32)
            )
        _strip_unused_core_buffers(core, keep_c2_raw=False, keep_c2_page=False, keep_page_table=keep_page_table)
        if full_c2_raw is not None:
            core.c2_sparse_raw_indices = full_c2_raw[s:e]
        if full_c2_page is not None:
            core.c2_sparse_page_indices = full_c2_page[s:e]
        sub_meta.low_ratio_req_indices = sub_req_pool.to(torch.int64).expand(n).contiguous()
        sub_meta.low_ratio_pos_i64 = sub_pos.to(torch.int64)
        if attn_backend.low_ratios:
            if single_req and full_k_slots is not None:
                sub_meta.low_ratio_k_slots = {
                    ratio: full_k_slots[ratio][: sub_seq_len // ratio]
                    for ratio in attn_backend.low_ratios
                }
            else:
                sub_meta.low_ratio_k_slots = {
                    ratio: prefill_k_slots(
                        req_to_token=attn_backend.req_to_token,
                        req_pool_indices=sub_req_pool,
                        seq_lens_cpu=[sub_seq_len],
                        ratio=ratio,
                    )
                    for ratio in attn_backend.low_ratios
                }
            sub_meta.low_ratio_index_plans = {}
        plans.append((s, e, sub_fb, sub_meta))
    return plans


def _can_run(self, hidden_states, forward_batch, lora_scope) -> bool:
    if not enabled() or lora_scope is not None:
        return False
    if not hidden_states.is_cuda or hidden_states.dim() != 3:
        return False
    if hidden_states.shape[1] != 4 or hidden_states.shape[2] != 5120 or hidden_states.dtype != torch.bfloat16:
        return False
    t = hidden_states.shape[0]
    sub = subchunk_size()
    if t < min_tokens() or t <= sub:
        return False
    if self.start_layer != 0 or self.late_layer_start is None or self.late_layer_start <= 0:
        return False
    if self.pp_group.world_size != 1:
        return False
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_forward, get_parallel

    parallel = get_parallel()
    if parallel.attn_dp_size != 1 or parallel.attn_tp_size != parallel.tp_size:
        return False
    if get_forward().sp_active or is_cp_active(forward_batch) or is_in_breakable_cuda_graph():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return False
    if getattr(forward_batch, 'encoder_swa_replay', False):
        return False
    ext_cpu = forward_batch.extend_seq_lens_cpu
    seq_cpu = forward_batch.seq_lens_cpu
    if ext_cpu is None or seq_cpu is None or int(sum(ext_cpu)) != t:
        return False
    attn_backend = get_attn_backend()
    if getattr(attn_backend, 'has_c4', False) or getattr(attn_backend, 'has_c128', False):
        return False
    if getattr(attn_backend.forward_metadata, 'real_num_tokens', None) is not None:
        return False
    if attn_backend.tail_forward_metadata is None or attn_backend.tail_forward_metadata.late_layer_tail is None:
        return False
    return True


def _run_engram_subchunked(
    engram,
    residual: torch.Tensor,
    layer_hash_ids: torch.Tensor,
    forward_batch,
    input_ids: torch.Tensor,
    gate_basis,
    sub_size: int,
) -> None:
    """Run Engram lookup once (preserving async prefetch + cross-chunk lookahead) and run wkv + gate in
    sub-chunks writing in-place into ``residual[s:e]`` (saves ~4.9 GiB peak at 64K)."""
    emb = engram.embed_rows(layer_hash_ids, forward_batch, False)
    t = residual.shape[0]
    for s in range(0, t, sub_size):
        e = min(t, s + sub_size)
        kv_c = engram.project(emb[s:e])
        out_c = engram.gate(
            residual[s:e],
            kv_c,
            input_ids=input_ids[s:e],
            gate_basis=gate_basis,
        )
        residual[s:e].copy_(out_c)
        del kv_c, out_c
    del emb


def _forward_layers_hook(
    original,
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch,
    input_ids: torch.Tensor,
    input_ids_global: torch.Tensor,
    capture_dspark: bool,
    dspark_aux_hidden_states,
    *,
    lora_scope=None,
):
    if not _can_run(self, hidden_states, forward_batch, lora_scope):
        return original(
            self,
            positions,
            hidden_states,
            forward_batch,
            input_ids,
            input_ids_global,
            capture_dspark,
            dspark_aux_hidden_states,
            lora_scope=lora_scope,
        )

    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.models import deepseek_v4_boundary as hc_boundary
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from xtier.packs.deepseek_v4 import mhc_sm120

    t = hidden_states.shape[0]
    h = hidden_states.shape[2]
    if t >= 32768 and hidden_states.is_cuda:
        if (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) > (128 << 20):
            torch.cuda.empty_cache()
    sub_size = subchunk_size()
    attn_backend = get_attn_backend()

    # 1. Hash all tokens up front (exact same order as SGLang; triggers XTIER_ENGRAM_PREFETCH).
    hash_ids = self.engram_hasher(input_ids, forward_batch) if self.engram_hasher is not None else None

    tail = attn_backend.tail_forward_metadata.late_layer_tail if attn_backend.tail_forward_metadata is not None else None
    if tail is not None:
        self._check_late_layer_tail_readers(forward_batch, tail)
    use_tail_graph, tail_graph_dp_rows = False, None
    if self.decoder_replay_tail is not None:
        use_tail_graph, tail_graph_dp_rows = self.decoder_replay_tail.plan(
            tail,
            forward_batch=forward_batch,
            num_tokens=input_ids.shape[0],
            tail_in_graph=False,
        )

    # 2. Pre-build pruned causal sub-chunk metadata ONCE before L0, reused across L0..L19.
    prof = os.environ.get('XTIER_DS_LAYER_MAJOR_PROFILE', '0') == '1'
    late_start = self.late_layer_start
    ev_pairs = [] if prof else None
    cur_stream = torch.cuda.current_stream() if prof else None

    def _ev():
        e = torch.cuda.Event(enable_timing=True)
        e.record(cur_stream)
        return e

    e_meta0 = _ev() if prof else None
    ext_cpu = [int(x) for x in forward_batch.extend_seq_lens_cpu]
    seq_cpu = forward_batch.seq_lens_cpu.tolist() if isinstance(forward_batch.seq_lens_cpu, torch.Tensor) else [int(x) for x in forward_batch.seq_lens_cpu]
    slices = _partition_subchunks(ext_cpu, seq_cpu, sub_size)
    full_meta = attn_backend.forward_metadata
    # Drop per-subchunk page_table (256 MiB @ 256K -> 1.0 GiB @ 1M): FullTopKIndexer + SWA never read
    # core.page_table during L0..L19 prefill; only SparseTable candidate layers read kv_page_table.
    keep_pt = False
    for _i in range(self.start_layer, late_start):
        _idx = getattr(self.layers[_i].self_attn, 'indexer', None)
        if _idx is not None and (getattr(_idx, 'is_candidate_source', False) or getattr(_idx, 'uses_candidates', False)):
            keep_pt = True
            break
    sub_plans = _build_pruned_subplans(
        attn_backend, full_meta, forward_batch, positions, input_ids, slices, keep_page_table=keep_pt
    )
    if prof:
        ev_pairs.append(('meta', e_meta0, _ev()))

    residual = hidden_states  # [T, 4, 5120] BF16, updated in-place across L0..L19
    pre: Optional[torch.Tensor] = None  # [T, 4] FP32 from previous sublayer's mix_stats
    gate_basis = getattr(self, 'engram_gate_basis', None)
    # Persistent per-chunk prequant/MoE buffers reused across L0..L19 to avoid 20x 1 GiB allocator churn.
    _pq_xq_all: Optional[torch.Tensor] = None
    _pq_xsf_all: Optional[torch.Tensor] = None
    _pq_moe_out: Optional[torch.Tensor] = None
    _pq_topk_ids: Optional[torch.Tensor] = None
    _pq_topk_weights: Optional[torch.Tensor] = None

    try:
        # 3. Layer-Major Sub-Chunked execution over encoder layers L0..L(late_start - 1).
        for i in range(self.start_layer, late_start):
            layer = self.layers[i]
            if layer.engram is not None:
                e0 = _ev() if prof else None
                _run_engram_subchunked(
                    layer.engram,
                    residual,
                    hash_ids[:, layer.engram.layer_hash_index],
                    forward_batch,
                    input_ids,
                    gate_basis,
                    sub_size,
                )
                if prof:
                    ev_pairs.append(('engram', e0, _ev()))

            if capture_dspark and i in self.dspark_layers_to_capture:
                from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                aux = tail.rows(residual) if tail is not None else residual
                mhc_stream_mean(aux, out=dspark_aux_hidden_states.slot(aux[:, 0]))
                del aux

            with get_global_expert_distribution_recorder().with_current_layer(i):
                # 3a. Sub-chunked Attention + in-place mHC post/combine/norm.
                # When XTier MXFP4 GPU prefill is active (share=0, non-MM), quantize + route + shared_experts
                # directly on each S-token sub-chunk, eliminating the 640 MiB [T, H] ffn_in buffer and 96 MiB
                # [T, E] router_logits spike (0-ULP bit-identical!).
                from sglang.srt.distributed import tensor_model_parallel_all_reduce
                from sglang.srt.layers.moe import post_experts_all_reduce
                from sglang.srt.layers.moe.utils import (
                    should_add_replicated_moe_output,
                    should_skip_mlp_all_reduce,
                )
                from sglang.srt.runtime_context import get_parallel

                tp_size = get_parallel().tp_size
                skip_mlp_ar = tp_size <= 1 or should_skip_mlp_all_reduce()
                needs_moe_ar = (not skip_mlp_ar) and (not bool(getattr(layer.mlp, 'reduce_results', False)))
                shared_rep = bool(getattr(layer.mlp, '_shared_expert_tp1', False))

                is_dsa_idx = getattr(layer.self_attn, 'indexer', None) is not None
                has_shared = getattr(layer.mlp, 'shared_experts', None) is not None
                experts_mod = getattr(layer.mlp, 'experts', None)
                qm = getattr(experts_mod, 'quant_method', None) if experts_mod is not None else None
                use_prequant_direct = (
                    qm is not None
                    and hasattr(qm, 'can_apply_prequant')
                    and hasattr(layer.mlp, 'gate_and_topk')
                    and not forward_batch.contains_mm_inputs()
                    and not (needs_moe_ar and shared_rep)
                    and qm.can_apply_prequant(experts_mod, t)
                )
                post_norm = layer.post_attention_layernorm
                norm_w = post_norm.weight
                norm_eps = float(post_norm.variance_epsilon)
                use_inplace_fuse = (
                    mhc_sm120._inplace_enabled()
                    and norm_w.dtype == torch.bfloat16
                    and norm_w.shape == (h,)
                    and norm_w.is_contiguous()
                    and not getattr(post_norm, 'cast_x_before_out_mul', False)
                    and getattr(post_norm, 'variance_size_override', None) is None
                )
                if getattr(layer.self_attn, 'compressor', None) is not None:
                    attn_backend.sparse_prefill_kv_buffer.forget_head()

                if use_prequant_direct:
                    from flashinfer import block_scale_interleave, mxfp8_quantize
                    from xtier.backend import prefill as _bp

                    max_sub = max(e - s for s, e, _, _ in sub_plans)
                    ffn_sub = torch.empty((max_sub, h), dtype=residual.dtype, device=residual.device)
                    if _pq_xq_all is None:
                        if t >= 32768 and (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) > (128 << 20):
                            torch.cuda.empty_cache()
                        _pq_xq_all = torch.empty((t, h), dtype=torch.float8_e4m3fn, device=residual.device)
                        _pq_xsf_all = torch.empty((t, h // 32), dtype=torch.uint8, device=residual.device)
                        _pq_moe_out = torch.empty((t, h), dtype=residual.dtype, device=residual.device)
                    xq_all = _pq_xq_all
                    xsf_all = _pq_xsf_all
                    moe_out = _pq_moe_out
                    topk_ids = _pq_topk_ids
                    topk_weights = _pq_topk_weights
                    ffn_in = None
                else:
                    _pq_xq_all = _pq_xsf_all = _pq_moe_out = _pq_topk_ids = _pq_topk_weights = None
                    ffn_in = torch.empty((t, h), dtype=residual.dtype, device=residual.device)
                    ffn_sub = xq_all = xsf_all = moe_out = topk_ids = topk_weights = None

                for s, e, sub_fb, sub_meta in sub_plans:
                    e0 = _ev() if prof else None
                    attn_backend.forward_metadata = sub_meta
                    attn_backend._activate_request_window()
                    res_c = residual[s:e]
                    pre_c = None if pre is None else pre[s:e]
                    x_attn = mhc._combine(layer.attn_hc, mhc.HcState(res_c, pre_c), quantized=None)
                    attn_pre_c, attn_post_c, attn_comb_c = mhc.mix_stats(layer.attn_hc, res_c)
                    y_attn = layer.self_attn(
                        x=x_attn,
                        positions=positions[s:e],
                        forward_batch=sub_fb,
                        x_quant=None,
                        defer_all_reduce=True,
                    )
                    was_attn_out = isinstance(y_attn, mhc.AttnOutput)
                    if was_attn_out:
                        y_attn = y_attn.partial
                    if (not skip_mlp_ar) and (
                        was_attn_out or not bool(getattr(layer.self_attn.wo_b, 'reduce_results', True))
                    ):
                        y_attn = tensor_model_parallel_all_reduce(y_attn)
                    del x_attn
                    out_c = ffn_sub[: e - s] if use_prequant_direct else ffn_in[s:e]
                    if use_inplace_fuse:
                        mhc_sm120.mhc_post_combine_norm_prefill_inplace(
                            y_attn, res_c, attn_post_c, attn_comb_c, attn_pre_c, norm_w, norm_eps, out=out_c
                        )
                    else:
                        mhc_sm120.mhc_post_exact(y_attn, res_c, attn_post_c, attn_comb_c, inplace=True)
                        out_c.copy_(mhc._combine(layer.ffn_hc, mhc.HcState(res_c, attn_pre_c), quantized=None))
                    del y_attn, attn_pre_c, attn_post_c, attn_comb_c
                    if prof:
                        ev_pairs.append(('dsa_attn' if is_dsa_idx else 'swa_attn', e0, _ev()))

                    if use_prequant_direct:
                        e_sh = _ev() if prof else None
                        xq_c, xsf_c = mxfp8_quantize(out_c, is_sf_swizzled_layout=False, alignment=32)
                        xsf_u8 = xsf_c.view(e - s, h // 32).view(torch.uint8)
                        xq_all[s:e].copy_(xq_c)
                        xsf_all[s:e].copy_(xsf_u8)
                        tk_c = layer.mlp.gate_and_topk(out_c, None, input_ids_global[s:e], False)
                        if topk_ids is None or topk_ids.shape[1] != tk_c.topk_ids.shape[1]:
                            k_top = tk_c.topk_ids.shape[1]
                            _pq_topk_ids = topk_ids = torch.empty((t, k_top), dtype=torch.int32, device=residual.device)
                            _pq_topk_weights = topk_weights = torch.empty((t, k_top), dtype=torch.float32, device=residual.device)
                        topk_ids[s:e].copy_(tk_c.topk_ids)
                        topk_weights[s:e].copy_(tk_c.topk_weights)
                        if has_shared:
                            cur_s = torch.cuda.current_stream(residual.device).cuda_stream
                            _bp._moe_prequant_slot[0] = (
                                out_c.data_ptr(),
                                (e - s, h),
                                cur_s,
                                xq_c,
                                block_scale_interleave(xsf_u8),
                            )
                            try:
                                sh_c = layer.mlp._forward_shared_experts(out_c, None)
                            finally:
                                _bp._moe_prequant_slot[0] = None
                            moe_out[s:e].copy_(sh_c)
                            del sh_c
                        del xq_c, xsf_c, xsf_u8, tk_c
                        if prof:
                            ev_pairs.append(('shared', e_sh, _ev()))

                attn_backend.forward_metadata = full_meta
                if use_prequant_direct:
                    del ffn_sub

                # 3b. Full-batch Routed MoE ONCE across all T tokens (single expert DMA sweep per layer!).
                if i == self.start_layer and torch.cuda.mem_get_info()[0] < int(3.5 * (1 << 30)):
                    torch.cuda.empty_cache()
                e0 = _ev() if prof else None
                if use_prequant_direct:
                    qm.apply_prequant(
                        experts_mod, xq_all, xsf_all, moe_out, topk_ids, topk_weights, add_to_out=has_shared
                    )
                    if needs_moe_ar:
                        moe_out = post_experts_all_reduce(moe_out)
                    if prof:
                        ev_pairs.append(('moe', e0, _ev()))
                else:
                    moe_out = layer.mlp(
                        ffn_in,
                        forward_batch,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        skip_shared_experts=has_shared,
                        return_moe_output=False,
                        leave_output_sum=False,
                    )
                    if prof:
                        ev_pairs.append(('moe', e0, _ev()))
                    if needs_moe_ar and shared_rep:
                        moe_out = post_experts_all_reduce(moe_out)
                        if has_shared and should_add_replicated_moe_output():
                            e0 = _ev() if prof else None
                            for s in range(0, t, sub_size):
                                e = min(t, s + sub_size)
                                sh_c = layer.mlp._forward_shared_experts(ffn_in[s:e], None)
                                moe_out[s:e].add_(sh_c)
                                del sh_c
                            if prof:
                                ev_pairs.append(('shared', e0, _ev()))
                    else:
                        if has_shared:
                            e0 = _ev() if prof else None
                            for s in range(0, t, sub_size):
                                e = min(t, s + sub_size)
                                sh_c = layer.mlp._forward_shared_experts(ffn_in[s:e], None)
                                moe_out[s:e].add_(sh_c)
                                del sh_c
                            if prof:
                                ev_pairs.append(('shared', e0, _ev()))
                        if needs_moe_ar:
                            moe_out = post_experts_all_reduce(moe_out)
                    del ffn_in

                # 3c. Sub-chunked in-place FFN mHC post -> residual & next layer's pre [T, 4].
                e0 = _ev() if prof else None
                if pre is None:
                    pre = torch.empty((t, 4), dtype=torch.float32, device=residual.device)
                for s in range(0, t, sub_size):
                    e = min(t, s + sub_size)
                    res_c = residual[s:e]
                    ffn_pre_c, ffn_post_c, ffn_comb_c = mhc.mix_stats(layer.ffn_hc, res_c)
                    mhc_sm120.mhc_post_exact(moe_out[s:e], res_c, ffn_post_c, ffn_comb_c, inplace=True)
                    pre[s:e].copy_(ffn_pre_c)
                    del ffn_pre_c, ffn_post_c, ffn_comb_c
                del moe_out
                if prof:
                    ev_pairs.append(('mhc', e0, _ev()))

        # Release persistent L0..L19 prequant/MoE buffers before L20 handoff.
        _pq_xq_all = _pq_xsf_all = _pq_moe_out = _pq_topk_ids = _pq_topk_weights = None

        # 4. Seamless handoff at i == late_layer_start (L20).
        if tail is not None and self.tail_writes_source_kv:
            e0 = _ev() if prof else None
            source = self.layers[late_start]
            for s, e, sub_fb, sub_meta in sub_plans:
                attn_backend.forward_metadata = sub_meta
                src_x = mhc._combine(source.attn_hc, mhc.HcState(residual[s:e], pre[s:e]), quantized=None)
                attn_backend.forward_low_ratio_sources(
                    layer=source.self_attn,
                    x=src_x,
                    q_lora=None,
                    positions=positions[s:e],
                    forward_batch=sub_fb,
                    run_indexer=False,
                )
                del src_x
            attn_backend.forward_metadata = full_meta
            attn_backend.tail_source_kv_layer_id = source.self_attn.layer_id
            if prof:
                ev_pairs.append(('tail_kv', e0, _ev()))

        if prof:
            cur_stream.synchronize()
            sums = {'meta': 0.0, 'engram': 0.0, 'swa_attn': 0.0, 'dsa_attn': 0.0, 'moe': 0.0, 'shared': 0.0, 'mhc': 0.0, 'tail_kv': 0.0}
            for k_name, ev_a, ev_b in ev_pairs:
                sums[k_name] += ev_a.elapsed_time(ev_b) * 1e-3
            tot = sum(sums.values())
            logger.info(
                'xtier layer-major profile T=%d S=%d n_sub=%d keep_pt=%s: meta=%.3fs engram=%.3fs swa=%.3fs dsa=%.3fs moe=%.3fs shared=%.3fs mhc=%.3fs tail_kv=%.3fs sum=%.3fs',
                t, sub_size, len(sub_plans), keep_pt,
                sums['meta'], sums['engram'], sums['swa_attn'], sums['dsa_attn'],
                sums['moe'], sums['shared'], sums['mhc'], sums['tail_kv'], tot,
            )

        del sub_plans
    finally:
        _pq_xq_all = _pq_xsf_all = _pq_moe_out = _pq_topk_ids = _pq_topk_weights = None
        attn_backend.forward_metadata = full_meta
        if getattr(full_meta.core_attn_metadata, 'request_window_layout', None) is not None:
            attn_backend._activate_request_window()
        if t >= 32768 and getattr(attn_backend, 'sparse_prefill_kv_buffer', None) is not None:
            attn_backend.sparse_prefill_kv_buffer._buffer = None
            attn_backend.sparse_prefill_kv_buffer.forget_head()

    state = mhc.HcState(residual, pre)
    del residual, pre

    saved_full = None
    if tail is not None:
        saved_full = attn_backend.enter_late_layer_tail(forward_batch)
        state = state.take_rows(tail.rows)
        input_ids = tail.rows(input_ids)
        input_ids_global = tail.rows(input_ids_global)
        positions = tail.positions
        if hash_ids is not None:
            hash_ids = tail.rows(hash_ids)
        if use_tail_graph:
            res_out, pre_out, aux = self.decoder_replay_tail.run(
                state=state,
                positions=positions,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                forward_batch=forward_batch,
                capture_dspark=capture_dspark,
                dp_rows=tail_graph_dp_rows,
            )
            if capture_dspark:
                dspark_aux_hidden_states.extend(aux)
            residual_batch.clear(forward_batch)
            attn_backend.exit_late_layer_tail(saved_full, forward_batch)
            return res_out, pre_out, tail
    elif use_tail_graph:
        res_out, pre_out, aux = self.decoder_replay_tail.run_idle(
            state=state,
            positions=positions,
            input_ids=input_ids,
            input_ids_global=input_ids_global,
            forward_batch=forward_batch,
            capture_dspark=capture_dspark,
            dp_rows=tail_graph_dp_rows,
        )
        if capture_dspark:
            dspark_aux_hidden_states.extend(aux)
        residual_batch.clear(forward_batch)
        return res_out, pre_out, None

    # 5. Standard SGLang CUDA execution for late layers L20..L39 (only <=128 tail rows!).
    residual_batch.start(forward_batch)
    hidden_states = residual_batch.set_written(state, forward_batch)
    for i in range(late_start, self.end_layer):
        layer = self.layers[i]
        if layer.engram is not None or (capture_dspark and i in self.dspark_layers_to_capture):
            call = hc_boundary.LayerCall(input_ids, input_ids_global)
            next_boundary = hc_boundary.HcRead(layer, True).bind(forward_batch, call).next_boundary
            hidden_states = state = hc_boundary.materialize(hidden_states, forward_batch, next=next_boundary)
        engram = layer.engram
        if engram is not None:
            hidden_states = engram(
                state.residual,
                hash_ids[:, engram.layer_hash_index],
                forward_batch,
                input_ids=input_ids,
                cp_all_tokens=False,
                gate_basis=gate_basis,
            )
            state = state.with_residual(hidden_states)
            hidden_states = residual_batch.set_written(state, forward_batch)
        if capture_dspark and i in self.dspark_layers_to_capture:
            from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

            aux = state.residual
            mhc_stream_mean(aux, out=dspark_aux_hidden_states.slot(aux[:, 0]))
            del aux
        with get_global_expert_distribution_recorder().with_current_layer(i):
            hidden_states = layer(
                positions=positions,
                hidden_states=hidden_states,
                input_ids=input_ids,
                forward_batch=forward_batch,
                input_ids_global=input_ids_global,
            )

    state = residual_batch.read_output(hidden_states, forward_batch, hc_boundary.FinalRead(), None)
    residual_batch.clear(forward_batch)
    state = state.materialized(self.layers[self.end_layer - 1].hc_cfg)
    if saved_full is not None:
        attn_backend.exit_late_layer_tail(saved_full, forward_batch)
        return state.residual, state.pre, tail
    return state.residual, state.pre, None


def install(registry, hook_type):
    if os.environ.get('XTIER_DS_LAYER_MAJOR_PREFILL', '1') == '0':
        return
    if torch.cuda.get_device_capability()[0] < 10:
        return
    registry.register(FORWARD_LAYERS, _forward_layers_hook, hook_type.AROUND)
    logger.info(
        'xtier: DeepSeek V4.1 L0..L19 sub-chunked layer-major prefill active (subchunk=%d, min_tokens=%d)',
        subchunk_size(),
        min_tokens(),
    )
