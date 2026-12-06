"""Exactness, multi-request, and CUDA-graph regression test for xtier.packs.deepseek_v4.dsa_indexer_sm120."""
import sys
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
    print('SKIP: SM12x required')
    sys.exit(0)

import deep_gemm

from sglang.kernels.ops.attention.dsv4.candidate_blocks import candidate_block_mask
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector

topk_ragged = TopKSelector(DSATopKBackend.SGL_KERNEL).ragged

from xtier.packs.deepseek_v4 import dsa_indexer_sm120 as dsa
dev = 'cuda'
torch.manual_seed(42)

# 1. Prefill multi-request ragged exactness (ratio=1 & ratio=2, varying prefix lengths + empty segment)
for ratio in (2, 1):
    rows_per_req = [1024, 0, 2048, 256]
    seq_lens = [8192 + 1024, 512, 2048, 65536 + 256]
    lens_per_req = [s // ratio for s in seq_lens]
    total_q = sum(rows_per_req)
    total_k = sum(lens_per_req)
    pos_parts = [
        torch.arange(8192, 8192 + 1024, dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.arange(0, 2048, dtype=torch.int32, device=dev),
        torch.arange(65536, 65536 + 256, dtype=torch.int32, device=dev),
    ]
    positions = torch.cat(pos_parts)
    cu_q = torch.tensor([0, 1024, 1024, 3072, 3328], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, lens_per_req[0], sum(lens_per_req[:2]), sum(lens_per_req[:3]), total_k], dtype=torch.int32, device=dev)
    first_q = cu_q[:-1].clamp(max=total_q - 1).long()
    has_rows = cu_q[1:] > cu_q[:-1]
    causal_off = torch.where(has_rows, positions[first_q].to(torch.int64), 0)

    q_fp4 = torch.randint(-128, 127, (total_q, 32, 64), dtype=torch.int8, device=dev)
    q_sf = torch.full((total_q, 32), 0x7f7f7f7f, dtype=torch.int32, device=dev)
    k_fp4 = torch.randint(-128, 127, (total_k, 64), dtype=torch.int8, device=dev)
    k_sf = torch.full((total_k,), 0x7f7f7f7f, dtype=torch.int32, device=dev)
    w = torch.randn((total_q, 32), dtype=torch.float32, device=dev)

    out_fi = torch.full((total_q, 512), -99, dtype=torch.int32, device=dev)
    dsa.ragged_mxfp4_topk(
        q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, causal_off,
        ratio=ratio, top_k=512, max_seqlen_k=max(lens_per_req), out=out_fi,
    )

    req_starts = torch.cat([
        torch.full((rows_per_req[i],), cu_k[i].item(), dtype=torch.int32, device=dev)
        for i in range(4)
    ])
    comp_lens = ((positions + 1) // ratio).to(torch.int32)
    out_dg = torch.full((total_q, 512), -1, dtype=torch.int32, device=dev)
    zeros = torch.zeros_like(comp_lens)
    max_k = max(lens_per_req)
    for st in range(0, total_q, 512):
        ed = min(st + 512, total_q)
        logits = deep_gemm.fp8_fp4_mqa_logits(
            (q_fp4[st:ed], q_sf[st:ed]), (k_fp4, k_sf), w[st:ed],
            req_starts[st:ed], req_starts[st:ed] + comp_lens[st:ed],
            clean_logits=False, max_seqlen_k=max_k,
        )
        topk_ragged(logits, comp_lens[st:ed], out=out_dg[st:ed], offsets=zeros[st:ed])

    for r in range(0, total_q, 17):
        s_fi = set(out_fi[r].tolist()) - {-1}
        s_dg = set(out_dg[r].tolist()) - {-1}
        assert s_fi == s_dg, f'prefill mismatch ratio={ratio} row={r}: diff={len(s_fi ^ s_dg)}'
    print(f'PASS prefill multi-request exactness (ratio={ratio}, total_q={total_q}, max_k={max_k})')

# 2. Decode publish + consume exactness (including short lmax < 16K, long 64K, compact ragged rows, len=0, AND CUDA graph!)
page_size = 64
for mode, B, next_n, lmax, actual_lens in [
    ('short_lmax_512', 1, 6, 512, [0, 1, 17, 128, 300, 512]),
    ('static_64K_B1', 1, 6, 65536, [65531, 65532, 65533, 65534, 65535, 65536]),
    ('compact_ragged_64K', 6, 1, 65536, [0, 32, 511, 8192, 32768, 65536]),
]:
    bs = B * next_n
    max_blocks = lmax // page_size
    num_pages = B * max_blocks
    k_data = torch.randint(0, 256, (num_pages, page_size * 64), dtype=torch.uint8, device=dev)
    k_sf = torch.randint(124, 130, (num_pages, page_size * 4), dtype=torch.uint8, device=dev)
    k_paged = torch.cat([k_data, k_sf], dim=1).view(num_pages, page_size, 1, 68)
    req_to_token = torch.arange(B * lmax, dtype=torch.int32, device=dev).view(B, lmax)
    bt = torch.arange(num_pages, dtype=torch.int32, device=dev).view(B, max_blocks)
    req_rows = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(next_n)
    ctx_lens = torch.tensor(actual_lens, dtype=torch.int32, device=dev).view(B, next_n)
    lens_flat = ctx_lens.reshape(-1)
    q1 = torch.randint(-128, 127, (B, next_n, 32, 64), dtype=torch.int8, device=dev)
    q2 = torch.randint(-128, 127, (B, next_n, 32, 64), dtype=torch.int8, device=dev)
    q_sf = torch.full((B, next_n, 32), 0x7f7f7f7f, dtype=torch.int32, device=dev)
    w1 = torch.randn((bs, 32), dtype=torch.float32, device=dev)
    w2 = torch.randn((bs, 32), dtype=torch.float32, device=dev)

    dsa._prewarm_decode_buffers(torch.device(dev), bs, lmax, 8)
    k_top = min(512, lmax)
    raw1 = torch.empty((bs, k_top), dtype=torch.int32, device=dev)
    cand = torch.empty((bs, 2048), dtype=torch.int32, device=dev)
    out_pages_pub = torch.full((bs + 2, 512), -99, dtype=torch.int32, device=dev)
    raw2 = torch.empty((bs, k_top), dtype=torch.int32, device=dev)
    out_pages_con = torch.full((bs + 2, 512), -99, dtype=torch.int32, device=dev)

    def step():
        dsa.paged_mxfp4_topk(q1, q_sf, k_paged, w1, ctx_lens, bt, top_k=k_top, max_context_len=lmax, page_rows=page_size, out=raw1, candidate_block_size=8, candidate_out=cand)
        dsa.finish_positions_to_slots(raw1, lens_flat, req_rows, req_to_token, out_pages_pub, 1, sentinel=lmax)
        dsa.paged_mxfp4_topk(q2, q_sf, k_paged, w2, ctx_lens, bt, top_k=k_top, max_context_len=lmax, page_rows=page_size, out=raw2, candidate_blocks=cand, candidate_block_size=8)
        dsa.finish_positions_to_slots(raw2, lens_flat, req_rows, req_to_token, out_pages_con, 1, sentinel=lmax)

    step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    out_pages_pub.fill_(-77)
    out_pages_con.fill_(-77)
    g.replay()
    torch.cuda.synchronize()

    assert (out_pages_pub[bs:] == -1).all() and (out_pages_con[bs:] == -1).all()

    sched = deep_gemm.get_paged_mqa_logits_metadata(ctx_lens, page_size, deep_gemm.get_num_sms())
    l1 = deep_gemm.fp8_fp4_paged_mqa_logits((q1, q_sf), k_paged, w1, ctx_lens, bt, sched, lmax, clean_logits=False)
    ref_raw1 = torch.full((bs, k_top), -1, dtype=torch.int32, device=dev)
    topk_ragged(l1, lens_flat, out=ref_raw1, offsets=torch.zeros_like(lens_flat))
    ref_pages_pub = torch.full((bs, 512), -1, dtype=torch.int32, device=dev)
    dsa.finish_positions_to_slots(ref_raw1, lens_flat, req_rows, req_to_token, ref_pages_pub, 1, sentinel=lmax)

    l2 = deep_gemm.fp8_fp4_paged_mqa_logits((q2, q_sf), k_paged, w2, ctx_lens, bt, sched, lmax, clean_logits=False)
    mask2 = candidate_block_mask(cand, lmax, 8)
    l2.masked_fill_(~mask2, -float('inf'))
    ref_raw2 = torch.full((bs, k_top), -1, dtype=torch.int32, device=dev)
    topk_ragged(l2, lens_flat, out=ref_raw2, offsets=torch.zeros_like(lens_flat))
    ref_pages_con = torch.full((bs, 512), -1, dtype=torch.int32, device=dev)
    dsa.finish_positions_to_slots(ref_raw2, lens_flat, req_rows, req_to_token, ref_pages_con, 1, sentinel=lmax)

    assert torch.equal(out_pages_pub[:bs], ref_pages_pub), f'{mode}: pub mismatch!'
    assert torch.equal(out_pages_con[:bs], ref_pages_con), f'{mode}: con mismatch!'
    print(f'PASS decode + CUDA graph exactness ({mode}, bs={bs}, lmax={lmax})')

# 3. Zero-recompilation regression for _finish_positions_to_slots_kernel across varying batch/k/lmax/strides
def _triton_cache_count(fn):
    dc = getattr(fn, 'device_caches', None)
    if dc is not None:
        return sum(len(v[0]) for v in dc.values())
    c = getattr(fn, 'cache', {})
    return sum(len(v) if isinstance(v, dict) else 1 for v in c.values())


for ratio in (1, 2):
    cache_before = None
    for idx_step, (b, lmax_s, table_extra, out_w) in enumerate([
        (1, 193, 0, 512),
        (1, 194, 0, 512),
        (1, 195, 16, 512),
        (6, 200, 32, 512),
        (8, 300, 64, 512),
        (12, 511, 0, 512),
        (24, 512, 128, 512),
        (48, 1024, 0, 512),
        (64, 4096, 64, 512),
        (7, 193, 0, 384),
    ]):
        k_s = min(out_w, lmax_s)
        max_tok = lmax_s * ratio + table_extra + 16
        req_tbl = torch.arange(b * max_tok, dtype=torch.int32, device=dev).view(b, max_tok)
        req_rows_s = torch.arange(b, dtype=torch.int32, device=dev)
        lens_s = torch.randint(0, lmax_s + 1, (b,), dtype=torch.int32, device=dev)
        raw_s = torch.randint(-2, lmax_s, (b, k_s), dtype=torch.int32, device=dev)
        out_s = torch.full((b, out_w), -77, dtype=torch.int32, device=dev)
        dsa.finish_positions_to_slots(raw_s, lens_s, req_rows_s, req_tbl, out_s, ratio, sentinel=lmax_s)
        torch.cuda.synchronize()
        if idx_step == 0:
            cache_before = _triton_cache_count(dsa._finish_positions_to_slots_kernel)
            assert cache_before >= 1, 'expected at least 1 compiled kernel in Triton cache'
        else:
            cache_now = _triton_cache_count(dsa._finish_positions_to_slots_kernel)
            assert cache_now == cache_before, (
                f'finish_positions_to_slots recompiled on ratio={ratio} b={b} k={k_s} lmax={lmax_s} '
                f'out_w={out_w}: cache {cache_before} -> {cache_now}'
            )
        # Spot-check exactness against PyTorch reference
        for r in range(min(b, 4)):
            row_vals = [int(v) for v in raw_s[r].tolist() if 0 <= int(v) < int(lens_s[r])]
            row_vals.sort()
            expected = [int(req_tbl[r, pos * ratio]) // ratio for pos in row_vals]
            expected += [-1] * (out_w - len(expected))
            assert out_s[r].tolist() == expected, f'finish mismatch ratio={ratio} b={b} lmax={lmax_s} r={r}'
print(f'PASS finish_positions_to_slots zero-recompile + exactness (compiled kernels={_triton_cache_count(dsa._finish_positions_to_slots_kernel)})')

# 4. CUDA graph workspace safety (_LOGITS checked in _decode_ws_ready, capture guard, _PREWARM_MIN_ROWS >= 64)
assert dsa._PREWARM_MIN_ROWS >= 64, dsa._PREWARM_MIN_ROWS
saved_logits, saved_long, saved_retired = dict(dsa._LOGITS), dict(dsa._LONG_WS), list(dsa._RETIRED)
try:
    dsa._LOGITS.clear()
    dsa._LONG_WS.clear()
    dsa._RETIRED.clear()
    d = torch.device(dev)
    assert not dsa._decode_ws_ready(d, 6, 512, 64, need_slot1=True), '_decode_ws_ready must check _LOGITS for short lmax'
    g_err = torch.cuda.CUDAGraph()
    raised = False
    try:
        with torch.cuda.graph(g_err):
            dsa._decode_logits(d, 6, 512)
    except RuntimeError as e:
        raised = 'eager warmup' in str(e)
    torch.cuda.synchronize()
    assert raised, '_decode_logits must refuse allocation during CUDA graph capture'
    assert not dsa._LOGITS, '_decode_logits must not leak graph-pool tensor into _LOGITS'
    dsa._prewarm_decode_buffers(d, 1, 512, 8)
    assert dsa._decode_ws_ready(d, 64, 512, 64, need_slot1=True)
    for b_sz in (1, 6, 48, 64):
        dsa._decode_logits(d, b_sz, 512)
    assert len(dsa._RETIRED) == 0, f'unexpected _RETIRED growth up to 64 rows: {len(dsa._RETIRED)}'
finally:
    dsa._LOGITS.clear()
    dsa._LOGITS.update(saved_logits)
    dsa._LONG_WS.clear()
    dsa._LONG_WS.update(saved_long)
    dsa._RETIRED[:] = saved_retired
print('PASS CUDA-graph decode workspace safety')

print('ALL ds_sm120_indexer_check TESTS PASSED!')
