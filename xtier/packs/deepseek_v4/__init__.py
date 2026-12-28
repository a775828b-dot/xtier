"""Acceleration pack for SGLang's ``deepseek_v4`` models (DeepSeek V4.1 Flash 1017).

- Engram rows on NVMe (``XTIER_ENGRAM_ROWS=nvme``; docs/design-tables-nvme.md): an ``EngramEmbedding`` keeps no table
  in device or host memory. Its rows stay in the checkpoint file and come through a row table (xtier.tables: O_DIRECT
  reads, a row cache of ``XTIER_ENGRAM_CACHE_GIB`` over all Engram layers, the owned rows' scales preloaded); the
  owned-row gather ``_owned_rows`` becomes the graph-capturable lookup plus SGLang's ``engram_gather``. Hashing,
  gating, the projections and the TP all-reduce stay SGLang's. The checkpoint directory is the served model's
  (``XTIER_ENGRAM_MODEL`` overrides); staging for ``XTIER_ENGRAM_GRAPH_IDS`` ids (default 16384, 24 per token) is
  allocated before any graph capture.
- Engram rows prefetched (``XTIER_ENGRAM_PREFETCH``, default on; from the 1017 pipeline's DS41_ENGRAM_PREFETCH): every
  forward hashes all tokens up front, so as soon as ``EngramHasher.forward`` returns, each Engram layer's lookup (ids
  to the host, the row table's host function, rows back, dequantize) starts on a side stream of its own and overlaps
  the layers before it (layer 0 for Engram layer 1, layers 2-13 for layer 14); the layer then only waits for its
  event. The rows are the same; a graph captures the fork and the join. Otherwise the GPU waits for the host function
  inside the layer. RTX PRO 5000, DSpark: decode step -2.4 ms (8K and 64K context, with the FP8 draft head below);
  unlike the 1017 pipeline, prefill prefetches too (a 22528-token chunk looks up 540K rows per layer): 64K cold
  prefill +16%.
- DSpark draft LM head in FP8 (``XTIER_DRAFT_LMHEAD_FP8``, default on; DS41_DRAFT_LMHEAD_FP8): the draft projects
  through the target's BF16 LM head (1.32 GB) every step. A copy in FP8 E4M3 with one scale per vocabulary row,
  multiplied by ``torch._scaled_mm`` with per-token activation scales, takes 0.62 instead of 1.11 ms on the RTX PRO
  5000 (+0.66 GB). It is made when the draft attaches the target's head, before any graph capture. Draft proposals
  only: the target verifies every token with its BF16 head, so the output is the target's.
- SM120 fused MXFP4 DSA indexer (``XTIER_DS_SM120_INDEXER``, default on on SM12x; see dsa_indexer_sm120.py): replaces DeepGEMM FP32-logits materialization on prefill (``FullTopKIndexer._deep_gemm_prefill``) and the ungrouped BF16-dequant Triton decode fallback (``DenseBlocksBackend.publish_decode`` / ``consume_decode``) with FlashInfer's Apache-2.0 SM120 fused MXFP4 ragged/paged top-k kernels (CUDA-graph safe, bit-identical top-k).
- SM120 candidate indexer: SGLang sends every SM100-or-newer GPU to the sparse candidate table, whose DeepGEMM paged
  sparse MQA logits exist on SM100 only; on SM120 the dense-block candidates (SGLang's path below SM100, DeepGEMM's
  SM120 dense FP8 / FP4 MQA logits) serve prefill and decode.
- Tuned W8A8 block-FP8 GEMM configs (fp8_configs/, from the 1017 pipeline's bench/ds41_fp8_tune.py): SGLang has none
  for DeepSeek V4.1's 32 x 32 block projections on SM120 and runs one default tile for every shape, 1.5-4.6x slower
  at decode sizes (on the RTX PRO 5000 63 ms of a 68 ms decode step). Files of this directory win over SGLang's own.
- MXFP8 dense GEMMs at decode sizes on b12x: with --fp8-gemm-backend flashinfer_cutlass SGLang serves the
  32 x 32 block FP8 projections as MXFP8 on FlashInfer CUTLASS (on auto it keeps the Triton block kernel, which on
  SM120 has no split-K); calls of XTIER_MXFP8_B12X_ROWS rows (counts and ranges, comma separated) take FlashInfer's
  b12x small-M kernels instead. Default 1-24: the widths of the decode graphs of up to four requests (plain decode;
  with DSpark the draft's block of 5 rows and the verify's 6 rows a request) and every count between them. For the
  same weights on the RTX PRO 5000 a projection takes 125-159 us on CUTLASS and 39-41 us on b12x, the outputs bitwise
  equal at every count from 1 to 32 (tests/ds_mxfp8_rows_check.py). The setting grew with what was measured: 1, 4
  and 6 in the 1017 pipeline's verify6 fast path and here until 2026-11-11; then the draft's 5 rows and two requests'
  10 and 12 (a decode step -0.8 ms, a step of two requests with static verification 52.3 -> 44.0 ms;
  docs/reports/2026-11-11-decode-step.md); the range since 2026-11-12, when the server went to four running requests
  (15, 18, 20 and 24 rows; docs/reports/2026-11-12-ds-four-requests.md).
- Attention wo_a at decode sizes on a Triton grouped einsum, the target's weights in the checkpoint's FP8
  (``XTIER_DS_WO_A``, default on; the 1017 pipeline's LKQMOE_DS41_WO_A_TRITON / _FP8): SGLang dequantizes the 32 x 32
  block FP8 wo_a to BF16 and cuBLAS runs the einsum on an SM80 WMMA kernel, 71-75 us per layer at the DSpark
  verify's 6 tokens on the RTX PRO 5000, the FP8 kernel 30 us; see wo_a.py.
- SM120 native FP8/FP4 DSA indexer (``XTIER_DS_SM120_INDEXER``, default on; ``dsa_indexer_sm120.py``): replaces
  SGLang's SM120 fallback gather + ``torch.topk`` with native SM120 paged scoring and fused top-k.
- (Until SGLang main e22a530 of 2026-10-23 prompts were tokenized here as DeepSeek's deepseek-recipe does; SGLang now
  renders V4 / V4.1 chat prompts with deepseek-recipe itself.)
- Attention below SM90 (sparse_mla.py; RTX 30 / 40 series): off SM120 SGLang serves every DeepSeek V4 attention call
  through FlashMLA, built for SM90 / SM100 only; a Triton sparse MLA over the same FP8 pages takes the backend's calls,
  prefill included (it stays on the paged caches, as on SM120).
- mHC pre-mix below SM90 (mhc_splitk.py): SGLang's TileLang split-K GEMM, which serves it without DeepGEMM, has no
  hidden block for V4.1 Flash's 20480 in its table; the same kernel with V4 Pro's block.
- FP8 below SM89 (RTX 30 series), where Triton has no float8e4nv: the 32 x 32 block FP8 projections weight-only
  (w8a16.py; Marlin, SGLang's choice there, has no 32-wide groups), Engram rows (engram_gather.py; SGLang's gather
  with the payload's bytes decoded in software) and the E4M3 rounding of the compressed KV's FP4 block scales
  (fake_quant_fp8.py; SGLang's kernel rebuilt with the round trip in software). The DSpark draft's FP8 LM head
  (torch._scaled_mm, SM89 and newer) stays BF16 there.
- Decoder replay tail without graphs: with --enable-decoder-swa-bounded-replay SGLang runs the late layers of a
  prefill from row-bucket CUDA graphs captured while serving (up to SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS = 2048
  rows). Their MoE calls of hundreds to thousands of rows cannot go through XTier's capturable decode path (mailbox
  slots of at most 16 tokens), so the tail runs eagerly on XTier's prefill paths; the replay itself is unchanged.
"""

import functools
import json
import logging
import os
import threading
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
ENGRAM = 'sglang.srt.layers.engram.EngramEmbedding'
ENGRAM_LAYER = 'sglang.srt.layers.engram.Engram'
HASHER = 'sglang.srt.layers.engram.EngramHasher'
FORWARD_BATCH_INIT = 'sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new'
TAIL_LAYOUT = 'sglang.srt.layers.attention.deepseek_v4_backend.late_layer_tail_layout'
DSPARK_DRAFT = 'sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark'
FP8_CONFIGS = 'sglang.kernels.ops.gemm.fp8_kernel.get_w8a8_block_fp8_configs'
REPLAY_TAIL = 'sglang.srt.models.deepseek_v4_replay_tail.DecoderReplayTail.maybe_create'
MXFP8_LINEAR = 'sglang.srt.layers.quantization.fp8_utils.flashinfer_mxfp8_blockscaled_linear'
MOE_FORWARD_NORMAL = 'sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal'
FLASH_MLA = 'sglang.kernels.ops.attention.flash_mla_interface.flash_mla_with_kvcache'
SPARSE_PREFILL = 'sglang.srt.layers.attention.deepseek_v4_backend.DeepseekV4AttnBackend._use_sparse_prefill'
FP8_CONFIG_DIR = Path(__file__).with_name('fp8_configs')
ENGRAM_LAYERS = 2   # DeepSeek V4.1 Flash has two Engram layers (1 and 14); the cache budget is split over them
ROW_BYTES, SCALE_BYTES, BLOCK = 256, 8, 32   # an FP8 E4M3 row of 256 with one E8M0 scale per 32
_prefetching = {}   # Engram layer's hash index -> (its EngramEmbedding on the row table, side stream); one target model
_next_chunk_windows = [None]
_last_hasher = [None]
_swa_tail_override = [None]
_swa_skip_tail_layers = [False]
_lookahead_lock = threading.Lock()
_lookahead_cv = threading.Condition(_lookahead_lock)
_lookahead_job = [None]
_lookahead_started = [False]


def model_dir():
    path = os.environ.get('XTIER_ENGRAM_MODEL')
    if not path:
        from sglang.srt.runtime_context import get_model
        path = get_model().model_path
    return path


def open_table(model, layer_id, cache_bytes, row_range=None):
    """Row table of layer `layer_id`'s Engram embedding in checkpoint `model`."""
    from xtier.tables import RowStore, Segment, tensor_locations

    weight, scale = (f'layers.{layer_id}.engram.embed.{n}' for n in ('weight', 'scale'))
    found = tensor_locations(model, (weight, scale))
    (wpath, wshape, wdtype, woff), (spath, sshape, sdtype, soff) = found[weight], found[scale]
    rows = wshape[0]
    if wpath != spath or wshape != [rows, ROW_BYTES] or wdtype != 'F8_E4M3' or sshape != [rows, SCALE_BYTES] \
            or sdtype != 'F8_E8M0':
        raise ValueError(f'xtier: Engram layer {layer_id}: unexpected table {wshape} {wdtype} / {sshape} {sdtype}')
    return RowStore([Segment(wpath, rows, woff, soff)], ROW_BYTES, SCALE_BYTES, cache_bytes, row_range)


class EngramLookup:
    """BF16 Engram rows of device ids (zero rows outside the store's owned range), on the current stream."""

    def __init__(self, store):
        from xtier.tables.lookup import GraphLookup
        self.store, self.lookup = store, GraphLookup(store)

    def warm(self, count, device):
        self.lookup.warm(count, device)

    def fill(self, indices, out):
        from sglang.kernels.ops.embeddings.engram_gather import engram_gather

        n = indices.numel()
        if not n:
            return out
        # Cap eager prefill GraphLookup staging at 131,072 ids (~34 MiB) instead of rounding a 64K chunk
        # (1.5M ids) up to 2M rows (~544 MiB permanent GPU VRAM + 544 MiB pinned RAM per Engram layer).
        max_chunk = 131072
        if n <= max_chunk or torch.cuda.is_current_stream_capturing():
            rows, scales, sequential = self.lookup.fetch(indices)
            engram_gather(rows.data_ptr(), scales.data_ptr(), sequential, out.view(-1, ROW_BYTES), ROW_BYTES, BLOCK)
            return out
        flat_ids = indices.reshape(-1)
        flat_out = out.view(-1, ROW_BYTES)
        for a in range(0, n, max_chunk):
            b = min(n, a + max_chunk)
            rows, scales, sequential = self.lookup.fetch(flat_ids[a:b])
            engram_gather(rows.data_ptr(), scales.data_ptr(), sequential, flat_out[a:b], ROW_BYTES, BLOCK)
        return out

    def __call__(self, indices):
        return self.fill(indices, torch.empty(*indices.shape, ROW_BYTES, dtype=torch.bfloat16, device=indices.device))


def _check_rows(self, param, loaded_weight):
    """Loader of the empty parameters: the checkpoint tensor is only checked, never read (it stays a lazy mapping)."""
    if loaded_weight.shape[0] != self._xtier_rows.rows:
        raise ValueError(f'xtier: Engram table of {loaded_weight.shape[0]} rows, the row store has '
                         f'{self._xtier_rows.rows}')


def _init(original, self, num_embeddings, dim, layer_id, column_bounds, *args, mxfp4=False,
          weight_dtype=torch.float8_e4m3fn, **kwargs):
    from sglang.srt.arg_groups import engram_config   # its EngramLookup, not this module's
    from sglang.srt.layers.engram import resolve_engram_config, shard_range
    from sglang.srt.runtime_context import get_parallel

    if dim != ROW_BYTES:
        raise ValueError(f'xtier: Engram rows on NVMe hold {ROW_BYTES} FP8 values, not {dim}')
    if mxfp4 or weight_dtype == torch.uint8:   # quantization_config.engram_embed_quant = 'mxfp4'
        raise ValueError('xtier: Engram rows on NVMe hold FP8 rows; this checkpoint stores its Engram tables in MXFP4')
    if weight_dtype != torch.float8_e4m3fn:
        raise ValueError(f'xtier: Engram rows on NVMe hold FP8 rows, not {weight_dtype}')
    torch.nn.Module.__init__(self)
    self.layer_id = layer_id
    self.dim = dim
    self.mxfp4, self.row_bytes = False, dim   # the FP8 table: a byte a value
    self.tp_size = get_parallel().tp_size
    self.row_start, row_end = shard_range(num_embeddings, column_bounds, get_parallel().tp_rank, self.tp_size)
    self.rows = row_end - self.row_start
    self.host_table = None
    self.npu_host_table = None
    self._offload_backend = None
    # what SGLang's __init__ sets for its peer reads, host table and DP lookups; none of them serves rows on NVMe, so
    # forward() comes to _lookup and the rows to _owned_rows (replaced below); a peer read falls back to the all-reduce
    self._sort_host_reads = False
    self.staged_by_scheduler = False
    self.peer = None
    lookup, kinds = resolve_engram_config(len(column_bounds) - 1).lookup, engram_config.EngramLookup
    self.lookup = kinds.ALL_REDUCE if lookup == kinds.PEER_READ else lookup
    self._cols_per_rank = engram_config.cols_per_rank(len(column_bounds) - 1, self.tp_size)
    cache = int(float(os.environ.get('XTIER_ENGRAM_CACHE_GIB', '4')) * 2**30) // ENGRAM_LAYERS
    store = open_table(model_dir(), layer_id, cache, (self.row_start, row_end))
    if store.rows != num_embeddings:
        raise ValueError(f'xtier: Engram layer {layer_id}: config {num_embeddings} rows, checkpoint {store.rows}')
    store.preload_scales()
    self._xtier_rows = store
    self._xtier_lookup = EngramLookup(store)
    self._xtier_lookup.warm(int(os.environ.get('XTIER_ENGRAM_GRAPH_IDS', '16384')),
                            torch.device('cuda', torch.cuda.current_device()))
    self.weight = torch.nn.Parameter(torch.empty(0, dim, dtype=torch.float8_e4m3fn), requires_grad=False)
    self.scale = torch.nn.Parameter(torch.empty(0, dim // BLOCK, dtype=torch.float8_e8m0fnu), requires_grad=False)
    self.weight.weight_loader = functools.partial(_check_rows, self)
    self.scale.weight_loader = functools.partial(_check_rows, self)
    logger.info('xtier: Engram layer %d: %d rows [%d, %d) on NVMe (%s), row cache %.1f GiB', layer_id,
                num_embeddings, self.row_start, row_end, store.describe(), cache / 2**30)


def _view_key(t):
    return t.data_ptr(), tuple(t.shape), tuple(t.stride())


def _engram_layer_init(result, self, *args, **kwargs):
    """After ``Engram.__init__``: a layer on the row table joins the prefetch, with a side stream of its own."""
    if getattr(self.embed, '_xtier_lookup', None) is not None:
        _prefetching[self.layer_hash_index] = (self.embed, torch.cuda.Stream())
    return result


def _lookahead_loop():
    while True:
        with _lookahead_cv:
            while _lookahead_job[0] is None:
                _lookahead_cv.wait()
            job = _lookahead_job[0]
            _lookahead_job[0] = None
        try:
            windows, hasher, nonblocking = job
            n = int(hasher.max_ngram_size)
            shifts = torch.arange(n, dtype=torch.int64)
            for seg_ids, lo0, start, end in windows:
                lo = max(0, start - (n - 1))
                sub = seg_ids[lo - lo0:]
                pad_left = (n - 1) - (start - lo)
                padded = ([0] * pad_left + list(sub)) if pad_left > 0 else list(sub)
                seg = torch.tensor(padded, dtype=torch.int64)
                tokens = seg.unfold(0, n, 1).flip(-1)
                pos = torch.arange(start, end, dtype=torch.int64)
                blocked = pos.unsqueeze(-1) < shifts
                hash_ids, _ = hasher.hash_windows(tokens, blocked)
                for index, (embedding, _) in sorted(_prefetching.items()):
                    if index < hash_ids.shape[1]:
                        if nonblocking:
                            embedding._xtier_rows.prefetch_try(hash_ids[:, index])
                        else:
                            embedding._xtier_rows.prefetch(hash_ids[:, index])
        except Exception as exc:
            logger.debug('xtier: Engram cross-chunk lookahead skipped: %s', exc)


def _submit_lookahead(windows, hasher, nonblocking=False):
    with _lookahead_cv:
        if not _lookahead_started[0]:
            t = threading.Thread(target=_lookahead_loop, name='xtier-engram-lookahead', daemon=True)
            t.start()
            _lookahead_started[0] = True
        if nonblocking and _lookahead_job[0] is not None:
            return
        _lookahead_job[0] = (windows, hasher, bool(nonblocking))
        _lookahead_cv.notify()


def prefetch_decode_tokens(windows):
    """Zero-GPU-sync Draft-Time Engram prefetch for CPU-known Recall plan windows: [(seg_ids, lo0, start, end)]."""
    if (not windows or not _prefetching or _last_hasher[0] is None
            or os.environ.get('XTIER_ENGRAM_DRAFT_PREFETCH', '1') == '0'):
        return
    _submit_lookahead(windows, _last_hasher[0], nonblocking=True)


def _on_forward_batch_init(ret, cls, batch, model_runner=None, *args, **kwargs):
    from xtier.backend import prefill as _backend_prefill
    _next_chunk_windows[0] = None
    _swa_tail_override[0] = None
    _swa_skip_tail_layers[0] = False
    _backend_prefill.set_more_chunks(False)
    if not batch.forward_mode.is_extend_without_speculative():
        return ret
    reqs = getattr(batch, 'reqs', None)
    finals = getattr(ret, 'extend_is_final_cpu', None)
    if not reqs or not finals:
        return ret
    if not getattr(model_runner, 'is_draft_worker', False) and not all(finals):
        _backend_prefill.set_more_chunks(True)
    decoding_ids = {id(r) for r in (getattr(batch, 'decoding_reqs', None) or ())}
    if _prefetching and os.environ.get('XTIER_ENGRAM_LOOKAHEAD', '1') != '0':
        extend_lens = getattr(batch, 'extend_lens', None) or getattr(ret, 'extend_seq_lens_cpu', None) or ()
        budget_left = max(int(sum(extend_lens)), 4096)
        windows = []
        for req, is_final in zip(reqs, finals):
            if budget_left <= 0 or is_final or id(req) in decoding_ids:
                continue
            full = getattr(req, 'full_untruncated_fill_ids', None)
            start = getattr(req, 'extend_end', None)
            if not full or start is None or start >= len(full):
                continue
            end = min(len(full), start + budget_left)
            if end > start:
                lo0 = max(0, start - 8)
                windows.append((tuple(full[lo0:end]), lo0, start, end))
                budget_left -= (end - start)
        if windows:
            _next_chunk_windows[0] = windows
    swa_mode = os.environ.get('XTIER_DS_SKIP_INTERMEDIATE_SWA_REPLAY', 'auto')
    if (swa_mode in ('1', 'auto') and not getattr(batch, 'return_logprob', False)
            and len(reqs) == 1 and not finals[0]):
        req0 = reqs[0]
        if id(req0) not in decoding_ids:
            full0 = getattr(req0, 'full_untruncated_fill_ids', None)
            end0 = getattr(req0, 'extend_end', None)
            if full0 and end0 is not None and end0 < len(full0):
                rem = len(full0) - end0
                if rem > 0:
                    _swa_tail_override[0] = max(1, 128 - rem)
                    if rem >= 128 and os.environ.get('XTIER_DS_SKIP_INTERMEDIATE_TAIL_LAYERS', '1') != '0':
                        _swa_skip_tail_layers[0] = True
    return ret


def _late_layer_tail_layout(original, *args, **kwargs):
    override = _swa_tail_override[0]
    whole = kwargs.get('whole_extend')
    if (override is not None and not (whole is not None and any(whole))
            and 'tail_len' in kwargs and override < kwargs['tail_len']):
        kwargs = dict(kwargs, tail_len=override)
    return original(*args, **kwargs)


_deferred_engram_prefetch = []  # [(index, embedding, side, view)] for chained large-prefill Engram staging


def _launch_one_prefetch(embedding, side, view):
    main = torch.cuda.current_stream()
    ids = view.contiguous()
    out = torch.empty(*view.shape, ROW_BYTES, dtype=torch.bfloat16, device=view.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        embedding._xtier_lookup.fill(ids, out)
        done = torch.cuda.Event()
        done.record(side)
    embedding._xtier_prefetched = (_view_key(view), out, done, ids)


def _prefetch(hash_ids, self, input_ids, *args, **kwargs):
    """After ``EngramHasher.forward`` (hash ids [T, Engram layers, hash columns]): every Engram layer's lookup starts
    on its side stream. For large prefills (>= 16K tokens, multiple Engram layers), chain layer 14 after layer 1
    finishes so their staging buffers never coexist while retaining 12 full layers (L2..L13) of async NVMe overlap."""
    _deferred_engram_prefetch.clear()
    if not _prefetching or hash_ids.dim() != 3 or hash_ids.shape[0] == 0 or not hash_ids.is_cuda:
        return hash_ids
    if not torch.cuda.is_current_stream_capturing():
        if getattr(self, '_cpu_hash_params', None) is None:
            self._cpu_hash_params = tuple(t.cpu() for t in (self.token_map, self.multipliers, self.primes, self.offsets))
        _last_hasher[0] = self
    items = [(idx, emb, side) for idx, (emb, side) in sorted(_prefetching.items()) if idx < hash_ids.shape[1]]
    chain = len(items) > 1 and hash_ids.shape[0] >= 16384 and not torch.cuda.is_current_stream_capturing()
    for pos_i, (index, embedding, side) in enumerate(items):
        view = hash_ids[:, index]
        if chain and pos_i > 0:
            embedding._xtier_prefetched = None
            _deferred_engram_prefetch.append((embedding, side, view))
        else:
            _launch_one_prefetch(embedding, side, view)
    return hash_ids


def _owned_rows(self, indices):
    prefetched = getattr(self, '_xtier_prefetched', None)
    done = None
    hit_out = None
    if prefetched is not None:
        self._xtier_prefetched = None
        key, out, done, _ = prefetched
        torch.cuda.current_stream().wait_event(done)   # also orders an inline lookup after it (shared staging)
        if key == _view_key(indices):
            hit_out = out
    out_rows = hit_out if hit_out is not None else self._xtier_lookup(indices)
    if _deferred_engram_prefetch and not torch.cuda.is_current_stream_capturing():
        nxt_emb, nxt_side, nxt_view = _deferred_engram_prefetch.pop(0)
        _launch_one_prefetch(nxt_emb, nxt_side, nxt_view)
    if (_next_chunk_windows[0] is not None and _last_hasher[0] is not None
            and _prefetching and not torch.cuda.is_current_stream_capturing()):
        last_embed = _prefetching[max(_prefetching)][0]
        if self is last_embed:
            windows, hasher = _next_chunk_windows[0], _last_hasher[0]
            _next_chunk_windows[0] = None
            if done is not None:
                done.synchronize()
            _submit_lookahead(windows, hasher)
    return out_rows



@functools.lru_cache
def _tuned(N, K, block_n, block_k):
    device = torch.cuda.get_device_name().replace(' ', '_')
    path = FP8_CONFIG_DIR / f'N={N},K={K},device_name={device},dtype=fp8_w8a8,block_shape=[{block_n}, {block_k}].json'
    if not path.exists():
        return None
    configs = {int(m): c for m, c in json.loads(path.read_text()).items()}
    if any(c['BLOCK_SIZE_K'] < block_k or c['BLOCK_SIZE_K'] % block_k for c in configs.values()):
        return None   # the kernel steps the scales per BLOCK_SIZE_K, which must cover the block
    logger.info('xtier: W8A8 block FP8 config %s', path.name)
    return configs


def _fp8_configs(original, N, K, block_n, block_k):
    if not torch._dynamo.is_compiling():
        configs = _tuned(N, K, block_n, block_k)
        if configs is not None:
            return configs
    return original(N, K, block_n, block_k)


class _IntermediateSkipReplayTail:
    """Skips L20..39 tail layers on non-final prefill chunks where >=128 tokens remain in future chunks:
    SGLang has already executed L20's write_tail_source_kv on all chunk rows before invoking run(), and no token in
    this chunk falls within the final chunk's 128-token SWA floor or produces final logits / DSpark draft inputs."""

    def __init__(self, model):
        self._model = model
        self._tail_start = model.late_layer_start + (1 if getattr(model, 'tail_writes_source_kv', False) else 0)

    def breaks_out_of_prefill_graph(self, tail, *, num_tokens):
        return False

    def plan(self, tail, *, forward_batch, num_tokens, tail_in_graph):
        if (not _swa_skip_tail_layers[0]
                or tail is None
                or tail_in_graph
                or tail.positions.shape[0] != 1
                or getattr(tail, 'cp_metadata', None) is not None):
            return False, None
        from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
        from sglang.srt.runtime_context import get_parallel
        if (get_is_capture_mode()
                or get_parallel().attn_dp_size > 1
                or get_global_expert_distribution_recorder().recording):
            return False, None
        return True, None

    def run(self, *, state, positions, input_ids, input_ids_global, forward_batch, capture_dspark,
            dp_rows=None, out_rows=None):
        _swa_skip_tail_layers[0] = False
        model = self._model
        hc_cfg = model.layers[model.end_layer - 1].hc_cfg
        state = state.materialized(hc_cfg)
        aux = []
        if capture_dspark:
            cap_ids = getattr(model, 'dspark_layers_to_capture', None) or ()
            n_cap = sum(1 for i in range(self._tail_start, model.end_layer) if i in cap_ids)
            if n_cap:
                base_h = state.residual[:, 0].contiguous() if state.residual.dim() == 3 else state.residual.contiguous()
                aux = [base_h] * n_cap
        return state.residual, state.pre, aux


def _replay_tail(original, cls, model, *args, **kwargs):
    from xtier import config
    if config.enabled():
        logger.info('xtier: DeepSeek V4.1 decoder replay tail runs eagerly (intermediate chunks with >=128 remaining '
                    'tokens skip L20..39 after L20 source KV write)')
        if (getattr(model, 'tail_writes_source_kv', False)
                and getattr(model, 'late_layer_start', None) is not None
                and os.environ.get('XTIER_DS_SKIP_INTERMEDIATE_TAIL_LAYERS', '1') != '0'):
            return _IntermediateSkipReplayTail(model)
        return None
    return original(cls, model, *args, **kwargs)


@functools.lru_cache
def _b12x_rows():
    if torch.cuda.get_device_capability()[0] != 12:
        return frozenset()
    rows = set()
    for part in os.environ.get('XTIER_MXFP8_B12X_ROWS', '1-32').split(','):   # counts and ranges: 5,10-12
        first, _, last = part.strip().partition('-')
        if first:
            rows.update(range(int(first), int(last or first) + 1))
    return frozenset(rows)


_fast_mxfp8_state = [None]   # lazily initialized (raw_quant, sf_128x4, runner, gemm_cache, plan_fn, alpha_fn)
_b12x_plan_memo = {}         # (m, n, k, dev_idx) -> (compiled_gemm, alpha_for_launch) or None


def _init_fast_mxfp8():
    st = _fast_mxfp8_state[0]
    if st is not None:
        return st
    try:
        from flashinfer import SfLayout
        from flashinfer.gemm import gemm_base
        from flashinfer.quantization import fp8_quantization as fq
        raw_q = fq.get_mxfp8_quantization_sm100_module().mxfp8_quantize_sm100
        runner = gemm_base._b12x_gemm_mxfp8_runner(12, 0, True, torch.bfloat16)
        kcache = getattr(gemm_base, '_B12X_MM_MXFP8_KERNEL_CACHE', None)
        if kcache is None:
            from flashinfer.gemm import gemm_mm_mxfp8_cute_dsl as _mxfp8_dsl
            kcache = getattr(_mxfp8_dsl, '_B12X_MM_MXFP8_KERNEL_CACHE', None)
        plan_fn = getattr(gemm_base, '_default_dense_plan', None)
        if plan_fn is None:
            from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import (
                _select_default_dense_gemm_plan,
            )
            from flashinfer.utils import get_device_sm_count
            plan_fn = lambda m, n, k, dev: _select_default_dense_gemm_plan(
                m, n, k, get_device_sm_count(dev), is_mxfp8=True, expected_m=m
            )
        alpha_fn = getattr(gemm_base, '_prepare_alpha_for_launch', None)
        st = (raw_q, SfLayout.layout_128x4, runner, kcache, plan_fn, alpha_fn)
    except Exception as exc:
        logger.debug('xtier: SM120 fast MXFP8 eager dispatch unavailable: %s', exc)
        st = False
    _fast_mxfp8_state[0] = st
    return st


def _moe_forward_normal_hook(original, self, hidden_states, *args, **kwargs):
    from xtier.backend import prefill as _bp
    if (not torch.cuda.is_current_stream_capturing()
            and isinstance(hidden_states, torch.Tensor) and hidden_states.is_cuda
            and hidden_states.dim() == 2 and hidden_states.shape[0] >= 640
            and os.environ.get('XTIER_DS_MXFP8_REUSE_QUANT', '1') != '0'):
        _bp._moe_prequant_want[0] = hidden_states.data_ptr()
        _bp._moe_prequant_slot[0] = None
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            _bp._moe_prequant_want[0] = None
            _bp._moe_prequant_slot[0] = None
    return original(self, hidden_states, *args, **kwargs)


def _mxfp8_linear(original, input, *args, **kwargs):
    rows = input.numel() // input.shape[-1]
    if kwargs.get('backend', 'cutlass') == 'cutlass' and rows in _b12x_rows():
        kwargs['backend'] = 'b12x'
    if (len(args) >= 2 and isinstance(input, torch.Tensor) and input.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and not torch._dynamo.is_compiling()
            and os.environ.get('XTIER_DS_MXFP8_FAST_EAGER', '1') != '0'
            and torch.cuda.get_device_capability(input.device) == (12, 0)):
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        if not is_batch_invariant_mode_enabled():
            weight, weight_scale = args[0], args[1]
            input_scale = args[2] if len(args) > 2 else kwargs.get('input_scale')
            bias = args[3] if len(args) > 3 else kwargs.get('bias')
            output_dtype = args[4] if len(args) > 4 else kwargs.get('output_dtype')
            backend = args[5] if len(args) > 5 else kwargs.get('backend', 'cutlass')
            if (input.is_contiguous() and weight.is_cuda and weight.is_contiguous()
                    and weight.dtype == torch.float8_e4m3fn):
                k = input.shape[-1]
                n, k_w = weight.shape
                if k == k_w and k % 32 == 0:
                    st = _init_fast_mxfp8()
                    if st:
                        raw_q, sf_128x4, runner, kcache, plan_fn, alpha_fn = st
                        input_2d = input.view(-1, k)
                        out_dtype = output_dtype or (
                            input_2d.dtype if input_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
                            else torch.bfloat16
                        )
                        q_input, x_scale_u8 = None, None
                        if input_scale is not None:
                            q_input, x_scale_u8 = input_2d, input_scale
                        else:
                            from xtier.backend import prefill as _bp
                            slot = _bp._moe_prequant_slot[0]
                            if slot is not None:
                                ptr, shp, strm, c_xq, c_xs = slot
                                if (ptr == input_2d.data_ptr() and shp == tuple(input_2d.shape)
                                        and strm == torch.cuda.current_stream(input.device).cuda_stream):
                                    q_input, x_scale_u8 = c_xq, c_xs
                                    _bp._moe_prequant_slot[0] = None
                            if q_input is None and input_2d.dtype in (torch.bfloat16, torch.float16):
                                q_input, x_scale_u8 = raw_q(input_2d, sf_128x4, 32, True)
                        if q_input is not None:
                            if backend == 'b12x' and k % 128 == 0 and out_dtype == torch.bfloat16 and weight_scale.ndim == 1:
                                out = torch.empty((rows, n), device=input.device, dtype=out_dtype)
                                dev_idx = input.device.index or 0
                                pkey = (rows if rows <= 1024 else -1, n, k, dev_idx)
                                entry = _b12x_plan_memo.get(pkey)
                                if entry is None and rows <= 1024 and kcache is not None and plan_fn is not None and alpha_fn is not None:
                                    runner(inputs=[q_input, weight.t(), x_scale_u8, weight_scale, out_dtype, out, None], tactic=-1)
                                    plan = plan_fn(rows, n, k, input.device)
                                    tma = (n % 8 == 0)
                                    ckey = (32, plan.mma_tiler_mn, (1, 1), plan.swap_ab, False, 'sm120', tma, True, out_dtype)
                                    hit = kcache.get(ckey)
                                    if hit is None:
                                        hit = kcache.get((32, plan.mma_tiler_mn, (1, 1), plan.swap_ab, False, 'sm120', None, True, out_dtype))
                                    if hit is not None:
                                        entry = _b12x_plan_memo[pkey] = (hit[0], alpha_fn(None, input.device))
                                    if bias is not None:
                                        out += bias
                                    return out.view(*input.shape[:-1], n)
                                if entry is not None:
                                    c_gemm, alpha = entry
                                    c_gemm(q_input, weight, out, (rows + 127) // 128, (n + 127) // 128, (k // 32 + 3) // 4,
                                           x_scale_u8.data_ptr(), weight_scale.data_ptr(), alpha)
                                else:
                                    runner(inputs=[q_input, weight.t(), x_scale_u8, weight_scale, out_dtype, out, None], tactic=-1)
                                if bias is not None:
                                    out += bias
                                return out.view(*input.shape[:-1], n)
                            pin_tactic = args[6] if len(args) > 6 else kwargs.get('pin_tactic', False)
                            return original(q_input.view(*input.shape), weight, weight_scale,
                                            input_scale=x_scale_u8, bias=bias, output_dtype=out_dtype,
                                            backend=backend, pin_tactic=pin_tactic)
    return original(input, *args, **kwargs)


def _markov_step_bias(original, self, prev_tokens, *, hidden_states=None, state=None):
    """On SM120, cuBLAS dispatches a 530 us legacy GEMV for M=1 [1, 256] x [129280, 256] BF16, whereas M=2 dispatches
    its L2-resident Tensor-Core kernel in 230 us (-0.30 ms per decode step, bitwise-identical tokens)."""
    if (getattr(self, '_opt_markov_w2_bf16', False) and prev_tokens.numel() == 1 and prev_tokens.is_cuda):
        latent = self.get_prev_embeddings(prev_tokens)
        if latent.dim() == 2 and latent.shape[0] == 1:
            shard = getattr(self, '_tp_shard', None)
            if shard is None:
                w = self.markov_w2.weight
                bias = torch.nn.functional.linear(latent.to(w.dtype).expand(2, -1).contiguous(), w)[:1].float()
                return bias, state
            w_local = self.markov_w2.weight[shard.org_vocab_start:shard.org_vocab_end]
            bias = torch.nn.functional.linear(latent.to(w_local.dtype).expand(2, -1).contiguous(), w_local)[:1]
            return bias, state
    return original(self, prev_tokens, hidden_states=hidden_states, state=state)


def install(registry, hook_type):
    from xtier.packs.deepseek_v4 import dsa_indexer_sm120, layer_major_prefill, mhc_sm120, ragged_verify, wo_a
    from xtier.packs.speculative import recall

    registry.register('sglang.srt.speculative.dspark_components.dspark_planner.DSparkVerifyPlanner.set_forced_budget_frac',
                      ragged_verify.forced_budget, hook_type.AFTER)
    registry.register(REPLAY_TAIL, _replay_tail, hook_type.AROUND)
    wo_a.install(registry, hook_type)
    mhc_sm120.install(registry, hook_type)
    dsa_indexer_sm120.install(registry, hook_type)
    layer_major_prefill.install(registry, hook_type)
    if os.environ.get('XTIER_FP8_CONFIGS', '1') != '0':   # speed only: 0 keeps SGLang's own configs
        registry.register(FP8_CONFIGS, _fp8_configs, hook_type.AROUND)
    registry.register(MXFP8_LINEAR, _mxfp8_linear, hook_type.AROUND)
    if torch.cuda.get_device_capability() == (12, 0):
        registry.register(MOE_FORWARD_NORMAL, _moe_forward_normal_hook, hook_type.AROUND)
    if torch.cuda.get_device_capability()[0] < 9:
        from xtier.packs.deepseek_v4 import mhc_splitk, sparse_mla
        registry.register(FLASH_MLA, sparse_mla.flash_mla_with_kvcache, hook_type.AROUND)
        registry.register(SPARSE_PREFILL, sparse_mla.no_sparse_prefill, hook_type.AROUND)
        registry.register(mhc_splitk.MHC_PRE, mhc_splitk.mhc_pre, hook_type.AROUND)
    from xtier.arch import HW_FP8
    if not HW_FP8:
        from xtier.packs.deepseek_v4 import engram_gather, fake_quant_fp8, w8a16
        registry.register(f'{w8a16.FP8_METHOD}.__init__', w8a16.no_marlin, hook_type.AFTER)
        registry.register(w8a16.BLOCK_LINEAR, w8a16.linear, hook_type.AROUND)
        registry.register(engram_gather.ENGRAM_GATHER, engram_gather.replace, hook_type.AROUND)
        registry.register(fake_quant_fp8.LAUNCHER, fake_quant_fp8.launcher, hook_type.AROUND)
    if os.environ.get('XTIER_ENGRAM_ROWS', '') == 'nvme':
        registry.register(f'{ENGRAM}.__init__', _init, hook_type.AROUND)
        registry.register(f'{ENGRAM}._owned_rows', _owned_rows, hook_type.REPLACE)
        if os.environ.get('XTIER_ENGRAM_PREFETCH', '1') != '0':
            registry.register(f'{ENGRAM_LAYER}.__init__', _engram_layer_init, hook_type.AFTER)
            registry.register(f'{HASHER}.forward', _prefetch, hook_type.AFTER)
            registry.register(FORWARD_BATCH_INIT, _on_forward_batch_init, hook_type.AFTER)
    if os.environ.get('XTIER_DS_SKIP_INTERMEDIATE_SWA_REPLAY', 'auto') != '0':
        if os.environ.get('XTIER_ENGRAM_ROWS', '') != 'nvme' or os.environ.get('XTIER_ENGRAM_PREFETCH', '1') == '0':
            registry.register(FORWARD_BATCH_INIT, _on_forward_batch_init, hook_type.AFTER)
        registry.register(TAIL_LAYOUT, _late_layer_tail_layout, hook_type.AROUND)
    if os.environ.get('XTIER_DRAFT_LMHEAD_FP8', '1') != '0' and torch.cuda.get_device_capability() >= (8, 9):
        if os.environ.get('XTIER_DRAFT_LMHEAD_FP4', '1') != '0' and torch.cuda.get_device_capability() >= (10, 0):
            from xtier.packs.speculative import draft_lmhead_fp4
            draft_lmhead_fp4.install(registry, hook_type, DSPARK_DRAFT)
        else:
            from xtier.packs.speculative import draft_lmhead_fp8
            draft_lmhead_fp8.install(registry, hook_type, DSPARK_DRAFT)
    if os.environ.get('XTIER_DS_MARKOV_PAD2', '1') != '0' and torch.cuda.get_device_capability()[0] == 12:
        registry.register('sglang.srt.models.deepseek_v4_dspark.DSparkV4MarkovHead.step_bias',
                          _markov_step_bias, hook_type.AROUND)
    recall.install(registry, hook_type)
