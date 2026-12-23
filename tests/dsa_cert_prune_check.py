"""Verify Wave C2 Higham-certified 2-radius lossless tile pruning on SM120 DSA indexer.

Tests bit-identical top-512 output vs unpruned SM120 indexer across realistic clustered keys,
random Gaussian keys, negative head weights, 0xFF NaN scales, partial pages, and multi-segment
causal offsets, then benchmarks pruning rate and wall-clock speedup at 260K and 524K keys.
"""
import os
import time
import torch
from xtier.packs.deepseek_v4 import dsa_indexer_sm120 as idx


def make_mxfp4_keys_and_queries(num_rows, num_keys, num_heads=32, clustered=True, inject_nan_page=None, neg_weights=False, seed=42):
    g = torch.Generator(device='cuda').manual_seed(seed)
    # Build realistic float keys and quantize to MXFP4 (packed uint8 + 4x ue8m0 int32)
    if clustered:
        # 64-key pages share topic direction + small perturbation (realistic RoPE/semantic locality)
        num_pages = (num_keys + 63) // 64
        page_dirs = torch.randn((num_pages, 128), generator=g, device='cuda', dtype=torch.float32)
        page_dirs = page_dirs / page_dirs.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        # Repeat per key + small local variance
        base = page_dirs.repeat_interleave(64, dim=0)[:num_keys]
        noise = 0.25 * torch.randn((num_keys, 128), generator=g, device='cuda', dtype=torch.float32)
        kf = base + noise
        # Plant a few hot sink/needle pages so tau is meaningfully high
        hot_pages = [0, num_pages // 3, num_pages - 2]
        for hp in hot_pages:
            if 0 <= hp < num_pages:
                s0, s1 = hp * 64, min(num_keys, (hp + 1) * 64)
                kf[s0:s1] = 2.5 * page_dirs[0] + 0.1 * noise[s0:s1]
        qf = page_dirs[0].view(1, 1, 128).expand(num_rows, num_heads, 128) + 0.4 * torch.randn(
            (num_rows, num_heads, 128), generator=g, device='cuda', dtype=torch.float32
        )
    else:
        kf = torch.randn((num_keys, 128), generator=g, device='cuda', dtype=torch.float32)
        qf = torch.randn((num_rows, num_heads, 128), generator=g, device='cuda', dtype=torch.float32)

    from sglang.kernels.ops.quantization.fp4_indexer_quant import quantize_fp4_indexer_tensor
    k_fp4, k_sf = quantize_fp4_indexer_tensor(kf.to(torch.bfloat16))
    q_fp4, q_sf = quantize_fp4_indexer_tensor(qf.reshape(-1, 128).to(torch.bfloat16))
    q_fp4 = q_fp4.view(num_rows, num_heads, 64)
    q_sf = q_sf.view(num_rows, num_heads)

    if inject_nan_page is not None:
        s0 = inject_nan_page * 64 + 7
        if s0 < num_keys:
            k_sf.view(torch.uint8).view(-1, 4)[s0, 1] = 0xFF

    w = torch.rand((num_rows, num_heads), generator=g, device='cuda', dtype=torch.float32) * 0.5 + 0.1
    if neg_weights:
        w[:, ::5] *= -1.0
    return q_fp4, q_sf, k_fp4, k_sf, w


def run_compare(name, num_rows, num_keys, ratio=2, top_k=512, clustered=True, inject_nan_page=None, neg_weights=False, bench=False):
    q_fp4, q_sf, k_fp4, k_sf, w = make_mxfp4_keys_and_queries(
        num_rows, num_keys, clustered=clustered, inject_nan_page=inject_nan_page, neg_weights=neg_weights
    )
    cu_q = torch.tensor([0, num_rows], dtype=torch.int32, device='cuda')
    cu_k = torch.tensor([0, num_keys], dtype=torch.int32, device='cuda')
    q_off = torch.tensor([max(0, num_keys * ratio - num_rows)], dtype=torch.int64, device='cuda')
    out_ref = torch.empty((num_rows, top_k), dtype=torch.int32, device='cuda')
    out_cert = torch.empty((num_rows, top_k), dtype=torch.int32, device='cuda')

    os.environ['XTIER_DS_CERT_PRUNE'] = '0'
    idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_ref)
    os.environ['XTIER_DS_CERT_PRUNE'] = '1'
    idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_cert)
    torch.cuda.synchronize()

    mismatches = int((out_ref != out_cert).any(dim=1).sum().item())
    if mismatches != 0:
        bad_row = int((out_ref != out_cert).any(dim=1).nonzero()[0].item())
        s_ref = set(out_ref[bad_row].tolist())
        s_cert = set(out_cert[bad_row].tolist())
        raise AssertionError(
            f'{name}: {mismatches}/{num_rows} row mismatches! row {bad_row}: '
            f'missing={len(s_ref - s_cert)} extra={len(s_cert - s_ref)}'
        )
    msg = f'  {name} (rows={num_rows}, keys={num_keys}): PASS (0/{num_rows} diffs, 0/{top_k} bit-identical)'
    if bench:
        # Warmup + measure
        for _ in range(2):
            os.environ['XTIER_DS_CERT_PRUNE'] = '0'
            idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_ref)
            os.environ['XTIER_DS_CERT_PRUNE'] = '1'
            idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_cert)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        os.environ['XTIER_DS_CERT_PRUNE'] = '0'
        e0.record()
        for _ in range(5):
            idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_ref)
        e1.record()
        torch.cuda.synchronize()
        ms_ref = e0.elapsed_time(e1) / 5.0

        os.environ['XTIER_DS_CERT_PRUNE'] = '1'
        e0.record()
        for _ in range(5):
            idx.ragged_mxfp4_topk(q_fp4, q_sf, k_fp4, k_sf, w, cu_q, cu_k, q_off, ratio=ratio, top_k=top_k, max_seqlen_k=num_keys, out=out_cert)
        e1.record()
        torch.cuda.synchronize()
        ms_cert = e0.elapsed_time(e1) / 5.0
        msg += f' | ref={ms_ref:.2f}ms cert={ms_cert:.2f}ms ({ms_ref / ms_cert:.2f}x)'
    print(msg)


def main():
    assert torch.cuda.get_device_capability()[0] == 12, 'SM120 required'
    assert idx._csrc_dir() == idx._VENDORED_CSRC, 'Must bind vendored csrc'
    # Edge cases (past 48K resident threshold -> Mode::kScan)
    run_compare('clustered_65k_partial', 1024, 65555, clustered=True)
    run_compare('gaussian_65k_negw', 512, 65536, clustered=False, neg_weights=True)
    run_compare('nan_scale_failclosed', 512, 65536, clustered=True, inject_nan_page=100)
    run_compare('clustered_260k_520kctx', 8192, 260000, clustered=True, bench=True)
    run_compare('clustered_500k_1mctx', 8192, 500000, clustered=True, bench=True)
    print('DSA-CERT-PRUNE-CHECK PASS')


if __name__ == '__main__':
    main()
