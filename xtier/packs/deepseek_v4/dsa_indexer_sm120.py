"""Lossless SM120 fused DSA indexer for DeepSeek V4.1 (``XTIER_DS_SM120_INDEXER``, default on on SM12x).

Replaces two SM120 bottlenecks in SGLang's ``v41_indexer`` without modifying SGLang source:

1. **Prefill full top-k** (``FullTopKIndexer._deep_gemm_prefill``, layers 2/8/14):
   SGLang's SM120 path materializes ``[tile_q, Tkv]`` FP32 logits via DeepGEMM (~1.1 GiB transient VRAM, writing and
   re-reading 51.5 GB/layer at 512K) and runs ``topk_ragged``.  FlashInfer's SM120 fused ragged DSA indexer
   (``flashinfer/experimental/sm120_dsa_indexer`` @ ``046ec145``, Apache-2.0) scores MXFP4 Q/K and selects the exact
   top-k without materializing logits (bit-identical to DeepGEMM SM120 FP4 MQA logits, 1.14-1.82x faster at 64K-512K,
   -544 MiB peak VRAM on 48K chunks).
2. **Decode candidate publish & consume** (``DenseBlocksBackend.publish_decode`` / ``consume_decode``, layers
   20/24/28/32/36):
   On SM120 SGLang falls back to ``DenseBlocksBackend`` which scores all 5 ratio-1 layers via the ungrouped BF16-dequant
   Triton kernel ``fp4_index_logits_paged`` across the full context and builds a dense ``[bs, lmax]`` candidate mask.
   Here ``publish_decode`` (layer 20) runs FlashInfer's SM120 paged MXFP4 indexer with ``candidate_out`` and
   ``consume_decode`` (layers 24/28/32/36) passes ``candidate_blocks`` directly (bounded by 2048x8=16K virtual keys
   instead of 512K): 1.4-8.0x faster across 16K-512K, CUDA-graph safe, bit-identical top-512 and candidate-2048 sets.

The 7 Apache-2.0 CUDA headers/sources from FlashInfer's ``experimental/sm120_dsa_indexer/csrc`` are bundled under
``sm120_dsa_indexer_csrc/`` because PyPI ``flashinfer-python 0.7.4`` omitted ``csrc/binding.cu`` from its wheel. If an
installed FlashInfer wheel already ships ``csrc/binding.cu``, that upstream source directory is used automatically.

Multi-GPU / Attention-DP + TP porting checklist:
- Copy both ``dsa_indexer_sm120.py`` (at or after ``bf19e82``) and ``sm120_dsa_indexer_csrc/``; keep all dynamic
  arguments of ``_finish_positions_to_slots_kernel`` non-constexpr with ``do_not_specialize`` so DP ranks never
  trigger lockstep Triton recompilation storms on varying ``lmax``.
- Keep ``_PREWARM_MIN_ROWS >= 64`` (or >= max graph batch rows per DP rank) and keep the ``_LOGITS`` capacity +
  ``is_current_stream_capturing()`` guards in ``_decode_ws_ready`` / ``_decode_logits`` so lazy graph captures
  cannot leak graph-pool allocations into global decode scratch.
- Remove any legacy ``paged_indexer.py`` hook from ``install()`` and clear stale ``~/.triton/cache`` entries from
  older revisions.
"""

from __future__ import annotations

import functools
import itertools
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

FULL_TOPK_PREFILL = (
    'sglang.srt.layers.attention.dsv4.v41_indexer.full_topk.FullTopKIndexer._deep_gemm_prefill'
)
DENSE_PUBLISH_DECODE = (
    'sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks.DenseBlocksBackend.publish_decode'
)
DENSE_CONSUME_DECODE = (
    'sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks.DenseBlocksBackend.consume_decode'
)

_VENDORED_CSRC = Path(__file__).resolve().parent / 'sm120_dsa_indexer_csrc'
_HEAD_DIM = 128
_CAPACITY = 8192
_MAX_TOP_K = _CAPACITY // 2
_SAMPLE_SLOTS = 64 * 128
_RES_SLOTS, _RES_CLAIMERS, _RES_LIST = 4, 11, 2048
_RES_CAP = 16384
_CLASS_CAPS = (1, 2, 3)
_CLASS_SLOTS = (4, 2, 2)
_SCAN_ROWS = 4096

# Per-device decode workspaces (same lifecycle as FlashInfer's _api.py; retired buffers stay alive for CUDA graphs).
_LOGITS: dict[tuple[str, Optional[int]], torch.Tensor] = {}
_LONG_WS: dict[tuple[str, Optional[int], int], torch.Tensor] = {}
_RETIRED: list[torch.Tensor] = []
_PREWARM_MIN_ROWS = 64


def enabled() -> bool:
    return os.environ.get('XTIER_DS_SM120_INDEXER', '1') != '0'


def prefill_enabled() -> bool:
    return enabled() and os.environ.get('XTIER_DS_SM120_INDEXER_PREFILL', '1') != '0'


def decode_enabled() -> bool:
    return enabled() and os.environ.get('XTIER_DS_SM120_INDEXER_DECODE', '1') != '0'


def cert_prune_enabled() -> bool:
    # Opt-in ('1'): on real DS4.1 64-key (128-tok) pages high-freq RoPE wraps ~20x so survival is ~100%;
    # clustered/low-rotation workloads see 6.37x bit-identical speedup (tests/dsa_cert_prune_check.py).
    return enabled() and os.environ.get('XTIER_DS_CERT_PRUNE', '0') != '0'


def _csrc_dir() -> Path:
    """Always bind vendored SM120 DSA indexer CUDA sources (includes Wave C2 lossless cert pruning)."""
    return _VENDORED_CSRC


@functools.cache
def _module():
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    csrc = _csrc_dir()
    if not (csrc / 'binding.cu').is_file():
        raise FileNotFoundError(f'sm120_dsa_indexer binding.cu not found under {csrc}')
    nvcc_flags = current_compilation_context.get_nvcc_flags_list(supported_major_versions=[12])
    mod = gen_jit_spec(
        'xtier_sm120_dsa_indexer',
        [csrc / 'binding.cu'],
        extra_cuda_cflags=[*nvcc_flags, '-O3', '-Xptxas=-uumn'],
        extra_include_paths=[csrc],
        extra_ldflags=['-lcuda'],
        use_fast_math=False,
    ).build_and_load()
    logger.info(
        'xtier: DeepSeek V4.1 SM120 fused DSA indexer active (csrc=%s, prefill=%s, decode=%s)',
        csrc,
        prefill_enabled(),
        decode_enabled(),
    )
    return mod


@functools.cache
def _row_sel_keys() -> int:
    return int(_module().decode_row_sel_keys())


@functools.cache
def _long_words() -> int:
    return int(_module().decode_long_words())


@functools.cache
def _sm_count(dev: torch.device) -> int:
    return torch.cuda.get_device_properties(dev).multi_processor_count


def _pdl_enabled(dev: torch.device) -> bool:
    from flashinfer.utils import device_support_pdl

    return bool(device_support_pdl(dev))


def _decode_logits(dev: torch.device, num_rows: int, max_context_len: int) -> torch.Tensor:
    key = (dev.type, dev.index)
    stride = (max(max_context_len, 1) + 3) // 4 * 4
    buf = _LOGITS.get(key)
    if buf is None or buf.numel() < num_rows * stride:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f'xtier sm120_dsa_indexer: paged decode logits workspace needs eager warmup for '
                f'{num_rows} rows x {stride} cols'
            )
        need = max(num_rows * stride, 4)
        if buf is not None:
            _RETIRED.append(buf)
            need = max(need, 2 * buf.numel())
        buf = torch.empty(need, dtype=torch.float32, device=dev)
        _LOGITS[key] = buf
    return buf[: num_rows * stride].view(num_rows, stride)


def _decode_long_ws(dev: torch.device, num_rows: int, slot: int = 0) -> torch.Tensor:
    key = (dev.type, dev.index, slot)
    words = num_rows * _long_words()
    buf = _LONG_WS.get(key)
    if buf is None or buf.numel() < words:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f'xtier sm120_dsa_indexer: paged decode workspace (slot {slot}) needs eager warmup for {num_rows} rows'
            )
        need = words
        if buf is not None:
            _RETIRED.append(buf)
            need = max(need, 2 * buf.numel())
        buf = torch.zeros(need, dtype=torch.int32, device=dev)
        _LONG_WS[key] = buf
    return buf[:words]


def _decode_ws_ready(dev: torch.device, num_rows: int, scan_len: int, max_blocks: int, need_slot1: bool) -> bool:
    """Check whether persistent decode scratch buffers are already large enough for a CUDA graph capture."""
    stride = (max(scan_len, 1) + 3) // 4 * 4
    lb = _LOGITS.get((dev.type, dev.index))
    if lb is None or lb.numel() < num_rows * stride:
        return False
    words = num_rows * _long_words()
    if scan_len > _row_sel_keys():
        b0 = _LONG_WS.get((dev.type, dev.index, 0))
        if b0 is None or b0.numel() < words:
            return False
    if need_slot1 and max_blocks > _row_sel_keys():
        b1 = _LONG_WS.get((dev.type, dev.index, 1))
        if b1 is None or b1.numel() < words:
            return False
    return True


def _prewarm_decode_buffers(dev: torch.device, num_rows: int, max_context_len: int, block_size: int) -> None:
    """Pre-size decode scratch eagerly on the first non-capturing call to avoid retired-buffer growth across graphs."""
    if torch.cuda.is_current_stream_capturing():
        return
    rows = max(num_rows, _PREWARM_MIN_ROWS)
    _decode_logits(dev, rows, max_context_len)
    if max_context_len > _row_sel_keys():
        _decode_long_ws(dev, rows, slot=0)
    max_blocks = (max_context_len + block_size - 1) // block_size
    if max_blocks > _row_sel_keys():
        _decode_long_ws(dev, rows, slot=1)


def _routes(
    bound: int,
    num_keys: int,
    num_rows: int,
    num_segments: int,
    offsets: Optional[torch.Tensor],
    ratio: int,
) -> Tuple[int, bool]:
    max_res = _RES_CAP * _CLASS_CAPS[-1]
    if bound > max_res:
        classes = (1 << len(_CLASS_CAPS)) - 1
        scan = True
    else:
        classes = 0
        for i, cap in enumerate(_CLASS_CAPS):
            lo = 0 if i == 0 else _RES_CAP * _CLASS_CAPS[i - 1]
            if bound > lo:
                classes |= 1 << i
        scan = False
    if num_segments == 1 and offsets is None and ratio == 1:
        min_len = max(0, num_keys - num_rows + 1)
        for i, cap in enumerate(_CLASS_CAPS):
            if min_len > _RES_CAP * cap:
                classes &= ~(1 << i)
    return classes, scan


def _target(top_k: int) -> int:
    return min(max(2 * top_k, 1024), _CAPACITY // 2)


def _res_cta_words(block_q: int, stride: int, slots: int = _RES_SLOTS) -> int:
    return (
        slots * block_q * stride
        + _RES_CLAIMERS * (block_q * _RES_LIST + 2 * block_q)
        + 2 * slots
    )


def ragged_mxfp4_topk(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    k_fp4: torch.Tensor,
    k_sf: torch.Tensor,
    w: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    q_causal_offsets: torch.Tensor,
    *,
    ratio: int,
    top_k: int,
    max_seqlen_k: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Fused SM120 MXFP4 ragged prefill scoring + exact top-k (indices only, segment-local, ascending, -1 padded)."""
    num_rows, num_heads, _ = q_fp4.shape
    dev = q_fp4.device
    if num_rows == 0:
        return out
    bound = min(k_fp4.shape[0], max_seqlen_k)
    if bound == 0:
        out.fill_(-1)
        return out

    q = q_fp4.contiguous()
    k = k_fp4.contiguous()
    w = w.float().contiguous()
    k_scale = k_sf.contiguous().view(torch.int32).reshape(-1)
    q_scale = q_sf.contiguous().view(torch.int32).reshape(num_rows, num_heads)

    i32 = dict(dtype=torch.int32, device=dev)
    f32 = dict(dtype=torch.float32, device=dev)
    num_segments = cu_seqlens_q.numel() - 1
    classes, scan = _routes(bound, k.shape[0], num_rows, num_segments, q_causal_offsets, ratio)
    sr = min(num_rows, _SCAN_ROWS) if scan else 0
    row_ks = torch.empty(num_rows, **i32)
    row_ke = torch.empty(num_rows, **i32)
    tau = torch.empty(sr, **f32)
    count = torch.empty(sr, **i32)
    sample = torch.empty(sr, _SAMPLE_SLOTS, **f32)
    cand_score = torch.empty(sr, _CAPACITY, **f32)
    cand_id = torch.empty(sr, _CAPACITY, **i32)
    fallback_rows = torch.empty(2, sr, **i32)
    fallback_count = torch.empty(4, **i32)
    exact_state = torch.empty(sr, 8, **i32)
    sample_slots = torch.empty(sr, **i32)
    block_q = 128 // num_heads
    q_blocks = (num_rows + block_q - 1) // block_q
    tile_prefix = torch.empty(q_blocks, **i32)
    res_scratch, res_bound, row_classes = None, 0, None
    if classes:
        res_bound = (bound + 31) // 32 * 32
        cta_words = max(
            _res_cta_words(block_q, min(res_bound, _RES_CAP * cap), slots)
            for i, (cap, slots) in enumerate(zip(_CLASS_CAPS, _CLASS_SLOTS, strict=True))
            if classes >> i & 1
        )
        res_scratch = torch.empty(min(q_blocks, _sm_count(dev)) * cta_words, **f32)
        if classes & (classes - 1):
            row_classes = torch.empty((num_rows + 255) // 256, **i32)

    cert_c = cert_r = live_tiles = None
    if scan and cert_prune_enabled() and k.shape[0] <= 1048576:
        num_cert_pages = (k.shape[0] + 63) // 64
        max_tiles = (k.shape[0] + 127) // 128
        sr_qblocks = (sr + block_q - 1) // block_q
        cert_c = torch.empty((num_cert_pages, 128), dtype=torch.uint8, device=dev)
        cert_r = torch.empty((num_cert_pages, 4), **f32)
        live_tiles = torch.empty((sr_qblocks, max_tiles), dtype=torch.uint16, device=dev)
        _module().build_ragged_certs(k, k_scale, 0, cert_c, cert_r)
    _module().run_certified(
        q,
        k,
        k_scale,
        w,
        cu_seqlens_q,
        cu_seqlens_k,
        q_causal_offsets,
        int(ratio),
        int(top_k),
        _CAPACITY,
        _target(top_k),
        row_ks,
        row_ke,
        tau,
        count,
        sample,
        cand_score,
        cand_id,
        fallback_rows,
        fallback_count,
        out,
        None,
        tile_prefix,
        exact_state,
        sample_slots,
        q_scale,
        res_scratch,
        row_classes,
        _RES_CAP,
        int(res_bound),
        int(classes),
        bool(scan),
        _pdl_enabled(dev),
        cert_c,
        cert_r,
        live_tiles,
    )
    return out


def paged_mxfp4_topk(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    k_cache: torch.Tensor,
    w: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    top_k: int,
    max_context_len: int,
    page_rows: int,
    out: torch.Tensor,
    candidate_blocks: Optional[torch.Tensor] = None,
    candidate_block_size: int = 8,
    candidate_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused SM120 MXFP4 paged decode scoring + exact top-k (with optional candidate publish or consume)."""
    batch, next_n, num_heads, _ = q_fp4.shape
    num_rows = batch * next_n
    if num_rows == 0:
        return out
    dev = q_fp4.device
    row_bytes = _HEAD_DIM // 2
    page_bytes = page_rows * (row_bytes + 4)
    page_stride = k_cache.stride(0) * k_cache.element_size()
    pages = torch.as_strided(
        k_cache.view(torch.uint8), (k_cache.shape[0], page_bytes), (page_stride, 1)
    )
    q = q_fp4.contiguous().view(num_rows, num_heads, row_bytes)
    q_scale = q_sf.contiguous().view(torch.int32).reshape(num_rows, num_heads)
    w_f32 = w.float().contiguous()
    row_len = context_lens.reshape(num_rows).contiguous()
    bt = block_table if block_table.is_contiguous() else block_table.contiguous()

    bs = int(candidate_block_size)
    max_blocks = (int(max_context_len) + bs - 1) // bs
    scan_len = int(max_context_len)
    cand = None
    if candidate_blocks is not None:
        cand = candidate_blocks.reshape(num_rows, candidate_blocks.shape[-1])
        if cand.stride(1) != 1:
            cand = cand.contiguous()
        scan_len = min(scan_len, cand.shape[1] * bs)

    unit = 2 if cand is None and next_n % 2 == 0 and (next_n >= 4 or num_rows > 8) else 1
    _module().run_decode(
        q,
        pages,
        w_f32,
        row_len,
        bt,
        int(page_rows),
        unit,
        next_n // unit,
        int(top_k),
        int(max_context_len),
        q_scale,
        out,
        None,
        _decode_logits(dev, num_rows, scan_len),
        _decode_long_ws(dev, num_rows, slot=0) if scan_len > _row_sel_keys() else None,
        _pdl_enabled(dev),
        cand,
        bs.bit_length() - 1,
        None if cand is None else torch.empty_like(cand, memory_format=torch.contiguous_format),
        None if cand is None else torch.empty(num_rows, dtype=torch.int32, device=dev),
        candidate_out,
        None if candidate_out is None else torch.empty(num_rows, (max_blocks + 3) // 4 * 4, dtype=torch.float32, device=dev),
        None if candidate_out is None else torch.empty(num_rows, dtype=torch.int32, device=dev),
        _decode_long_ws(dev, num_rows, slot=1) if candidate_out is not None and max_blocks > _row_sel_keys() else None,
    )
    return out


@triton.jit(do_not_specialize=['BATCH', 'K', 'SENTINEL', 'OUT_WIDTH', 'IDX_STRIDE', 'TABLE_STRIDE', 'PAGE_STRIDE'])
def _finish_positions_to_slots_kernel(
    Indices,
    Lengths,
    Requests,
    ReqTable,
    Pages,
    BATCH,
    K,
    SENTINEL,
    OUT_WIDTH,
    IDX_STRIDE,
    TABLE_STRIDE,
    PAGE_STRIDE,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    col = tl.arange(0, BLOCK)
    sentinel = SENTINEL.to(tl.int32)
    idx = tl.load(Indices + row64 * IDX_STRIDE + col, (row < BATCH) & (col < K), sentinel)
    idx = tl.sort(tl.where(idx >= 0, idx, sentinel), descending=False)
    length = tl.load(Lengths + row, row < BATCH, 0)
    req = tl.load(Requests + row, row < BATCH, 0)
    valid = (row < BATCH) & (col < K) & (idx < length)
    slot = tl.load(
        ReqTable + req.to(tl.int64) * TABLE_STRIDE + idx.to(tl.int64) * RATIO,
        valid,
        0,
    )
    tl.store(
        Pages + row64 * PAGE_STRIDE + col,
        tl.where(valid, slot.to(tl.int64) // RATIO, -1),
        col < OUT_WIDTH,
    )


def finish_positions_to_slots(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    req_rows: torch.Tensor,
    req_to_token: torch.Tensor,
    out_page_indices: torch.Tensor,
    ratio: int,
    sentinel: int,
) -> None:
    """Sort request-local compressed positions ascending and map to compressed KV pool slots (-1 padded)."""
    if not out_page_indices.shape[0]:
        return
    block = triton.next_power_of_2(max(out_page_indices.shape[1], indices.shape[1]))
    _finish_positions_to_slots_kernel[(out_page_indices.shape[0],)](
        indices,
        lengths,
        req_rows,
        req_to_token,
        out_page_indices,
        lengths.numel(),
        indices.shape[1],
        int(sentinel),
        out_page_indices.shape[1],
        indices.stride(0),
        req_to_token.stride(0),
        out_page_indices.stride(0),
        int(ratio),
        block,
        num_warps=4,
    )


# ---------- SGLang hooks ----------


def _full_topk_prefill_hook(original, self, inputs):
    """AROUND hook for ``FullTopKIndexer._deep_gemm_prefill`` on SM12x."""
    if (
        not prefill_enabled()
        or inputs.row_shard is not None
        or inputs.compress_ratio not in (1, 2)
        or inputs.indexer.index_topk > _MAX_TOP_K
        or inputs.indexer.n_local_heads not in (32, 64)
        or inputs.seq_lens_cpu is None
        or inputs.rows_per_request is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return original(self, inputs)

    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import get_deep_gemm_prefill_data

    inputs.reset_outputs()
    data = get_deep_gemm_prefill_data(inputs)
    if data is None:
        return
    out = inputs.out_raw_indices[: data.num_rows]
    topk = inputs.indexer.index_topk
    if out.shape[1] != topk or not out.is_contiguous():
        return original(self, inputs)
    max_k = max(data.lens_per_request, default=0)
    if data.num_rows == 0 or max_k == 0:
        data.write_page_indices(inputs)
        return

    kv_fp4, kv_sf = self.token_to_kv_pool.get_low_ratio_index_k_fp4(inputs.layer_id, data.k_slots)
    dev = data.q_fp4.device
    cu_q_list = list(itertools.accumulate(data.rows_per_request, initial=0))
    cu_k_list = list(itertools.accumulate(data.lens_per_request, initial=0))
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device=dev)
    cu_k = torch.tensor(cu_k_list, dtype=torch.int32, device=dev)
    first_q = cu_q[:-1].clamp(max=max(data.num_rows - 1, 0)).long()
    has_rows = cu_q[1:] > cu_q[:-1]
    q_causal_offsets = torch.where(has_rows, inputs.positions[first_q].to(torch.int64), 0)

    ragged_mxfp4_topk(
        data.q_fp4,
        data.q_sf,
        kv_fp4,
        kv_sf,
        data.weights,
        cu_q,
        cu_k,
        q_causal_offsets,
        ratio=inputs.compress_ratio,
        top_k=topk,
        max_seqlen_k=max_k,
        out=out,
    )
    data.write_page_indices(inputs)


def _prepare_paged_decode(self, inputs):
    """Extract SM120 paged decode operands or return None when unsupported."""
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import get_deep_gemm_decode_data

    metadata = inputs.paged_metadata
    if (
        metadata is None
        or inputs.compress_ratio not in (1, 2)
        or inputs.indexer.index_topk > _MAX_TOP_K
        or inputs.indexer.n_local_heads not in (32, 64)
        or metadata.page_table is None
        or metadata.compressed_page_size < 8
    ):
        return None
    bs = inputs.req_rows.shape[0]
    if bs == 0:
        inputs.reset_outputs()
        return 'empty'
    page_rows = int(metadata.compressed_page_size)
    bt_all = metadata.page_table
    if bt_all.shape[0] < bs:
        return None
    lmax = min(
        int(metadata.max_compressed_seq_len),
        int(self.req_to_token.shape[1] // inputs.compress_ratio),
        int(bt_all.shape[1] * page_rows),
    )
    if lmax <= 0:
        inputs.reset_outputs()
        return 'empty'
    data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
    k_cache = data.k_cache
    if k_cache.shape[0] > 0:
        page_bytes = page_rows * (_HEAD_DIM // 2 + 4)
        page_stride = k_cache.stride(0) * k_cache.element_size()
        if page_stride < page_bytes or page_stride % 16 or k_cache.data_ptr() % 16:
            return None

    lens = ((inputs.positions + 1) // inputs.compress_ratio).to(torch.int32).clamp_(0, lmax)
    n = int(metadata.rows_per_request)
    if 1 < n <= 16 and bs % n == 0 and metadata.deep_gemm_indices is None:
        batch = bs // n
        heads = data.q_fp4.shape[2]
        q_in = data.q_fp4.view(batch, n, heads, 64)
        q_sf_in = data.q_sf.view(batch, n, heads)
        ctx_lens = lens.view(batch, n)
        bt = bt_all[:bs:n]
    else:
        q_in = data.q_fp4
        q_sf_in = data.q_sf
        ctx_lens = lens.view(bs, 1)
        bt = bt_all[:bs]
    return bs, lmax, page_rows, data, lens, q_in, q_sf_in, ctx_lens, bt


def _dense_publish_decode_hook(original, self, inputs):
    """AROUND hook for ``DenseBlocksBackend.publish_decode`` (layer 20) on SM12x."""
    if not decode_enabled() or self.block_size != 8 or self.topk_blocks > _MAX_TOP_K or self.topk_blocks <= 0:
        return original(self, inputs)
    prep = _prepare_paged_decode(self, inputs)
    if prep is None:
        return original(self, inputs)
    if prep == 'empty':
        return None
    bs, lmax, page_rows, data, lens, q_in, q_sf_in, ctx_lens, bt = prep
    dev = q_in.device
    max_blocks = (lmax + self.block_size - 1) // self.block_size
    if torch.cuda.is_current_stream_capturing():
        if not _decode_ws_ready(dev, bs, lmax, max_blocks, need_slot1=True):
            return original(self, inputs)
    else:
        _prewarm_decode_buffers(dev, bs, lmax, self.block_size)

    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

    k = min(inputs.indexer.index_topk, lmax)
    raw_idx = torch.empty((bs, k), dtype=torch.int32, device=dev)
    cand_blocks = torch.empty((bs, self.topk_blocks), dtype=torch.int32, device=dev)
    paged_mxfp4_topk(
        q_in,
        q_sf_in,
        data.k_cache,
        data.weights,
        ctx_lens,
        bt,
        top_k=k,
        max_context_len=lmax,
        page_rows=page_rows,
        out=raw_idx,
        candidate_block_size=self.block_size,
        candidate_out=cand_blocks,
    )
    finish_positions_to_slots(
        raw_idx,
        lens,
        inputs.req_rows,
        self.req_to_token,
        inputs.out_page_indices,
        inputs.compress_ratio,
        sentinel=lmax,
    )
    return BlockIds(blocks=cand_blocks, decode_mask=None)


def _dense_consume_decode_hook(original, self, inputs, published):
    """AROUND hook for ``DenseBlocksBackend.consume_decode`` (layers 24/28/32/36) on SM12x."""
    if not decode_enabled() or published is None or published.decode_mask is not None:
        return original(self, inputs, published)
    if self.block_size != 8 or published.blocks.shape[-1] * self.block_size > _row_sel_keys():
        return original(self, inputs, published)
    prep = _prepare_paged_decode(self, inputs)
    if prep is None:
        raise RuntimeError('xtier sm120_dsa_indexer: consume_decode unsupported after publish_decode succeeded')
    if prep == 'empty':
        return
    bs, lmax, page_rows, data, lens, q_in, q_sf_in, ctx_lens, bt = prep
    assert published.blocks.shape[0] == bs, (published.blocks.shape, bs)
    scan_len = min(lmax, published.blocks.shape[-1] * self.block_size)
    if torch.cuda.is_current_stream_capturing():
        if not _decode_ws_ready(q_in.device, bs, scan_len, 0, need_slot1=False):
            return original(self, inputs, published)
    else:
        _prewarm_decode_buffers(q_in.device, bs, scan_len, self.block_size)
    k = min(inputs.indexer.index_topk, lmax)
    raw_idx = torch.empty((bs, k), dtype=torch.int32, device=q_in.device)
    paged_mxfp4_topk(
        q_in,
        q_sf_in,
        data.k_cache,
        data.weights,
        ctx_lens,
        bt,
        top_k=k,
        max_context_len=lmax,
        page_rows=page_rows,
        out=raw_idx,
        candidate_blocks=published.blocks,
        candidate_block_size=self.block_size,
    )
    finish_positions_to_slots(
        raw_idx,
        lens,
        inputs.req_rows,
        self.req_to_token,
        inputs.out_page_indices,
        inputs.compress_ratio,
        sentinel=lmax,
    )


def install(registry, hook_type):
    if not enabled():
        return
    cap = torch.cuda.get_device_capability()
    if cap[0] != 12:
        return
    if not (_csrc_dir() / 'binding.cu').is_file():
        logger.warning('xtier: sm120_dsa_indexer csrc missing; skipping SM120 fused DSA indexer hooks')
        return
    if prefill_enabled():
        registry.register(FULL_TOPK_PREFILL, _full_topk_prefill_hook, hook_type.AROUND)
    if decode_enabled():
        registry.register(DENSE_PUBLISH_DECODE, _dense_publish_decode_hook, hook_type.AROUND)
        registry.register(DENSE_CONSUME_DECODE, _dense_consume_decode_hook, hook_type.AROUND)
    logger.info(
        'xtier: DeepSeek V4.1 SM120 fused DSA indexer active (prefill=%s, decode=%s)',
        prefill_enabled(),
        decode_enabled(),
    )
