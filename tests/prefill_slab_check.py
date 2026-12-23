"""Regression & performance check for Step A3: CH=32 FP4 prefill + byte-budget GPU staging slots (<=4) +
fixed ring-buffered pinned host DMA slab (scale-only and full unpinned modes) + _copy_pool_chunk32 + s2b.

Run:
  python tests/prefill_slab_check.py [--tokens 16384] [--bench]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _vmlck_gib() -> float:
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmLck:'):
            return int(line.split()[1]) / (1024 * 1024)
    return 0.0


def _load_real_layer20(model_dir: str):
    from safetensors import safe_open
    idx_file = Path(model_dir) / 'model.safetensors.index.json'
    with open(idx_file) as f:
        wmap = json.load(f)['weight_map']
    E, H, I = 384, 5120, 2304
    prefix = 'layers.20.ffn.experts.'
    w13 = np.empty((E, 2 * I, H // 2), dtype=np.uint8)
    w2 = np.empty((E, H, I // 2), dtype=np.uint8)
    s13 = np.empty((E, 2 * I, H // 32), dtype=np.uint8)
    s2 = np.empty((E, H, I // 32), dtype=np.uint8)
    g13 = np.ones((E, 2), dtype=np.float32)
    g2 = np.ones((E,), dtype=np.float32)
    by_file = {}
    for e in range(E):
        for proj, suf in (('w1', 'weight'), ('w1', 'scale'),
                          ('w3', 'weight'), ('w3', 'scale'),
                          ('w2', 'weight'), ('w2', 'scale')):
            k = f'{prefix}{e}.{proj}.{suf}'
            by_file.setdefault(wmap[k], []).append((e, proj, suf, k))
    for fname, items in by_file.items():
        with safe_open(str(Path(model_dir) / fname), framework='pt', device='cpu') as sf:
            for e, proj, suf, k in items:
                arr = sf.get_tensor(k).view(torch.uint8).numpy()
                if proj == 'w1' and suf == 'weight':
                    w13[e, :I] = arr
                elif proj == 'w3' and suf == 'weight':
                    w13[e, I:] = arr
                elif proj == 'w1':
                    s13[e, :I] = arr
                elif proj == 'w3':
                    s13[e, I:] = arr
                elif proj == 'w2' and suf == 'weight':
                    w2[e] = arr
                else:
                    s2[e] = arr
    return E, H, I, [w13, w2, s13, s2, g13, g2]


def _make_synthetic():
    rng = np.random.default_rng(20261223)
    E, H, I = 64, 5120, 2304
    w13 = np.ascontiguousarray(rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8))
    w2 = np.ascontiguousarray(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
    s13 = np.ascontiguousarray(rng.integers(120, 125, size=(E, 2 * I, H // 32), dtype=np.uint8))
    s2 = np.ascontiguousarray(rng.integers(120, 125, size=(E, H, I // 32), dtype=np.uint8))
    g13 = np.ones((E, 2), dtype=np.float32)
    g2 = np.ones((E,), dtype=np.float32)
    return E, H, I, [w13, w2, s13, s2, g13, g2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='/data/fast/cold1/models/DeepSeek-V4.1-Flash-1214')
    p.add_argument('--tokens', type=int, default=8192)
    p.add_argument('--bench', action='store_true')
    args = p.parse_args()

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        print('SKIP: prefill_slab_check requires SM100+ GPU')
        return

    os.environ['XTIER_PREFILL_FP4'] = '1'
    os.environ['XTIER_PREFILL_UNPACK'] = '1'
    os.environ['XTIER_PREFILL_ROUTE_ACCUM'] = '1'
    os.environ['XTIER_PREFILL_CPU_SHARE'] = '0'
    os.environ['XTIER_CACHE_ADAPT'] = '0'
    os.environ.setdefault('XTIER_PROBE_DISPATCH_CPU', '95')

    from xtier.backend import prefill as bp
    from xtier.cache.pool import LayerPool
    from xtier.engine import CpuPlan, Mailbox

    idx_file = Path(args.model) / 'model.safetensors.index.json'
    if idx_file.exists():
        E, H, I, arrs = _load_real_layer20(args.model)
        label = 'real DS4.1 L20'
    else:
        E, H, I, arrs = _make_synthetic()
        label = 'synthetic'
    ptrs = [a.ctypes.data for a in arrs]
    K = 6
    M = args.tokens
    torch.manual_seed(42)
    x = (torch.randn((M, H), device='cuda', dtype=torch.float32) * 0.1).to(torch.bfloat16).contiguous()
    ids = torch.randint(0, E, (M, K), device='cuda', dtype=torch.int32)
    # Deduplicate per token so routes are realistic
    for t in range(M):
        pass
    ids = torch.stack([torch.randperm(E, device='cuda')[:K] for _ in range(min(M, 256))]).int()
    if M > 256:
        ids = ids.repeat((M + 255) // 256, 1)[:M].contiguous()
    rw = torch.softmax(torch.randn((M, K), device='cuda', dtype=torch.float32), dim=-1).contiguous()
    stream = torch.cuda.current_stream()

    def run_case(name, chunk, s2b, dma_slab, pin_mode, with_pool):
        bp._reset_pin_state()
        bp._slots = None
        bp._slot_res = None
        bp._slot_free_ev = None
        os.environ['XTIER_PREFILL_EXPERT_CHUNK'] = str(chunk)
        os.environ['XTIER_PREFILL_DMA_SLAB'] = dma_slab
        os.environ['XTIER_PREFILL_PIN'] = pin_mode
        plan = CpuPlan(E, 16, ptrs, hidden=H, inter=I, swiglu_limit=0.0, scale_format='mxfp4')
        if s2b:
            assert plan.compress_scales() is True
        pre = bp.Prefill(E, ptrs, native=plan, hidden=H, inter=I, swiglu_limit=0.0)
        pool = None
        mb = None
        if with_pool:
            mb = Mailbox(plan)
            pool = LayerPool(pre, min(37, E // 2), plan, mb, layer_id=20)
            pre.ensure_registered()
            start_e = min(128, max(0, E - 37))
            pool.fill(list(range(start_e, start_e + min(37, E // 2))), stream)
            plan.pool = pool
        else:
            plan.pool = None
        out = torch.empty((M, H), device='cuda', dtype=torch.bfloat16)
        pre.run(x.data_ptr(), out.data_ptr(), ids.data_ptr(), rw.data_ptr(), M, K, stream.cuda_stream)
        torch.cuda.synchronize()
        n_slots = getattr(pre, 'last_fp4_slots', 0)
        ring = bp._fp4_dma_ring
        ring_mib = ring.nbytes / (1 << 20) if ring is not None else 0.0
        legacy_swiz = getattr(pre, '_fp4_swizzled_scales', None) is not None
        vmlck = _vmlck_gib()
        reused = getattr(pre, 'pool_reused', 0)

        # Optional steady-state timing
        ms = 0.0
        if args.bench:
            for _ in range(2):
                pre.run(x.data_ptr(), out.data_ptr(), ids.data_ptr(), rw.data_ptr(), M, K, stream.cuda_stream)
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                pre.run(x.data_ptr(), out.data_ptr(), ids.data_ptr(), rw.data_ptr(), M, K, stream.cuda_stream)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            ts.sort()
            ms = ts[len(ts) // 2]

        if mb is not None:
            mb.close()
        pre.close()
        plan.close()
        print(f'[{name:28s}] CH={chunk:2d} slots={n_slots:2d} ring={ring_mib:6.1f}MiB legacy_swiz={int(legacy_swiz)} '
              f'reused={reused:3d} VmLck={vmlck:.2f}GiB' + (f' | {ms:6.2f} ms' if args.bench else ''), flush=True)
        return out, n_slots, ring_mib, legacy_swiz, vmlck

    print(f'Running prefill_slab_check on {label} (E={E}, H={H}, I={I}, M={M})', flush=True)
    ref, s_ref, _, _, _ = run_case('ref_ch8_raw_legacy', 8, False, 'off', 'auto', True)
    o_s2b_8, s_8, r_8, leg_8, vl_8 = run_case('ch8_s2b_scale_ring', 8, True, 'auto', 'auto', True)
    o_s2b_32, s_32, r_32, leg_32, vl_32 = run_case('ch32_s2b_scale_ring', 32, True, 'auto', 'auto', True)
    o_full_32, sf_32, rf_32, leg_f, vl_f = run_case('ch32_s2b_full_unpinned', 32, True, 'auto', '0', False)

    for tag, out in (('ch8_s2b_scale_ring', o_s2b_8), ('ch32_s2b_scale_ring', o_s2b_32), ('ch32_s2b_full_unpinned', o_full_32)):
        diff = (out.float() - ref.float()).abs()
        mx = diff.max().item()
        rel = diff.norm().item() / ref.float().norm().clamp_min(1e-6).item()
        print(f'  parity {tag:24s}: max_abs={mx:.6g} rel_l2={rel:.6g}', flush=True)
        # Same chunking = exact 0.0; different chunk reduction order (CH=32 vs CH=8) = FP32 band sum reassociation (~1e-3 BF16)
        tol = 1e-5 if 'ch8' in tag else 5e-2
        assert mx <= tol and rel < 2e-3, f'Parity failed for {tag}: max_abs={mx}, rel={rel}'

    assert s_32 <= 4, f'CH=32 allocated too many GPU staging slots: {s_32} (OOM risk!)'
    assert not leg_32 and not leg_8 and not leg_f, 'Legacy full-model _fp4_swizzled_scales should NOT be allocated'
    assert r_32 <= 145.0, f'Scale DMA ring too big at CH=32: {r_32:.1f} MiB'
    assert rf_32 <= 2500.0, f'Full DMA ring too big at CH=32: {rf_32:.1f} MiB'
    assert max(vl_8, vl_32, vl_f) <= 36.0, f'VmLck exceeded 36 GiB ceiling!'
    print('PASS prefill_slab_check')


if __name__ == '__main__':
    main()
