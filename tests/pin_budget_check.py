"""Regression tests for host pin budgeting, WSL2 cudaHostRegister fallback, and bounce-buffer H2D uploads.

Covers:
  1. XTIER_PREFILL_PIN=0 (0 pinned shard bytes): NVFP4 & MXFP4 GPU prefill, LayerPool fill, hybrid prefill match pinned
     reference exactly; XTIER_DECODE_MISS_GPU degrades cleanly without crashing.
  2. XTIER_PIN_BUDGET_GIB: pins earlier layers up to budget and falls back cleanly for later layers; close() refunds.
  3. Simulated WSL2 cudaHostRegister failure (auto fallback -> bounce buffer & pageable H2D; strict XTIER_PREFILL_PIN=1
     raises); _share_buffers and pinned_interleaved fall back gracefully.
  4. MXFP4 XTIER_PREFILL_FROM_SHARDS=0 error points users to XTIER_PIN_BUDGET_GIB / XTIER_PREFILL_PIN=0.

  python tests/pin_budget_check.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ['XTIER_CACHE_ADAPT'] = '0'
os.environ.setdefault('XTIER_MAIN_CPUS', 'auto')

import torch  # noqa: E402

if not torch.cuda.is_available():
    print('SKIP: CUDA required')
    sys.exit(0)

from xtier.backend import prefill as bp  # noqa: E402
from xtier.cache import prefill as cache_prefill  # noqa: E402
from xtier.engine import memory, placement  # noqa: E402
from xtier.planner import probe  # noqa: E402

_nodes = max(1, len(placement.cpu_nodes()))
_cores = max(_nodes, (os.cpu_count() or 2) // 2)
E, H, I, K = 32, 2560, 640, 4
THREADS = max(_nodes, min(16, _cores) // _nodes * _nodes)
M = 128
placement.apply(THREADS)

g = torch.Generator().manual_seed(20261129)
x = (torch.randn(M, H, generator=g) * 0.01).bfloat16().cuda()
ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(M)]).int().cuda()
weights = torch.softmax(torch.randn(M, K, generator=g), -1).cuda()

bad = 0


def check(name, ok, detail=''):
    global bad
    print(f'{name}: {"ok" if ok else "FAIL"} {detail}'.rstrip(), flush=True)
    bad += not ok


def run_prefill(layer):
    out = torch.empty_like(x)
    layer.prefill.run(x.data_ptr(), out.data_ptr(), ids.data_ptr(), weights.data_ptr(), M, K,
                      torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out


# --- Suite 1: Pinned reference vs XTIER_PREFILL_PIN=0 (NVFP4 & MXFP4) ---
for fmt in ('nvfp4', 'mxfp4'):
    os.environ.pop('XTIER_PREFILL_PIN', None)
    os.environ.pop('XTIER_PIN_BUDGET_GIB', None)
    bp._reset_pin_state()
    ref_layer = probe.Layer(E, H, I, K, fmt, THREADS)
    ok_pin = ref_layer.prefill.ensure_registered()
    ref_out = run_prefill(ref_layer)
    ref_pool = ref_layer.pool(E // 2, list(range(E // 2)))
    ref_hyb = cache_prefill.hybrid_prefill(ref_pool, ref_layer.plan, x, ids, weights)
    torch.cuda.synchronize()
    layer_bytes = ref_layer.prefill._pinned_nbytes
    check(f'{fmt}: baseline pinned', ok_pin and ref_layer.prefill.registered and layer_bytes > 0,
          f'{layer_bytes / 2**20:.1f} MiB')
    ref_layer.prefill.close()
    check(f'{fmt}: close refunds pinned bytes', bp._pinned_bytes == 0, f'left={bp._pinned_bytes}')

    # Now XTIER_PREFILL_PIN=0
    os.environ['XTIER_PREFILL_PIN'] = '0'
    os.environ['XTIER_DECODE_MISS_GPU'] = '0.5'
    bp._reset_pin_state()
    unpinned = probe.Layer(E, H, I, K, fmt, THREADS)
    reg_ret = unpinned.prefill.ensure_registered()
    up_out = run_prefill(unpinned)
    up_pool = unpinned.pool(E // 2, list(range(E // 2)))
    up_hyb = cache_prefill.hybrid_prefill(up_pool, unpinned.plan, x, ids, weights)
    torch.cuda.synchronize()
    check(f'{fmt}: XTIER_PREFILL_PIN=0 skips pinning', (not reg_ret) and (not unpinned.prefill.registered) and bp._pinned_bytes == 0)
    check(f'{fmt}: bounce-buffer prefill matches pinned', torch.equal(up_out, ref_out),
          f'max_diff={(up_out.float() - ref_out.float()).abs().max().item():.6g}')
    check(f'{fmt}: bounce-buffer pool.fill + hybrid_prefill matches',
          float((up_hyb.float() - ref_hyb.float()).abs().max().item()) < 1e-3,
          f'max_diff={(up_hyb.float() - ref_hyb.float()).abs().max().item():.6g}')
    check(f'{fmt}: XTIER_DECODE_MISS_GPU cleanly disabled when unpinned', up_pool.miss is None)
    unpinned.prefill.close()
    os.environ.pop('XTIER_DECODE_MISS_GPU', None)

# --- Suite 2: XTIER_PIN_BUDGET_GIB partial pinning across 2 layers ---
os.environ.pop('XTIER_PREFILL_PIN', None)
bp._reset_pin_state()
l0 = probe.Layer(E, H, I, K, 'mxfp4', THREADS)
l1 = probe.Layer(E, H, I, K, 'mxfp4', THREADS)
one_layer_bytes = sum(sz for row in l0.prefill.shards for _, sz in row)
os.environ['XTIER_PIN_BUDGET_GIB'] = f'{(one_layer_bytes * 1.25) / (1 << 30):.6f}'
r0 = l0.prefill.ensure_registered()
r1 = l1.prefill.ensure_registered()
o0 = run_prefill(l0)
o1 = run_prefill(l1)
check('budget: layer 0 pinned, layer 1 unpinned', r0 and l0.prefill.registered and (not r1) and (not l1.prefill.registered),
      f'pinned={bp._pinned_bytes / 2**20:.1f} MiB')
check('budget: layer 0 & layer 1 outputs equal', torch.equal(o0, o1))
l0.prefill.close()
l1.prefill.close()
check('budget: close refunds all bytes', bp._pinned_bytes == 0)
os.environ.pop('XTIER_PIN_BUDGET_GIB', None)

# --- Suite 3: Simulated WSL2 cudaHostRegister failure (auto fallback + pageable H2D + strict mode) ---
bp._reset_pin_state()
os.environ['XTIER_PREFILL_PIN'] = 'auto'
cudart = bp._runtime()
orig_reg = cudart.cudaHostRegister


class _FailCudart:
    def __init__(self, inner, rc=2):
        self._inner = inner
        self._rc = rc

    def cudaHostRegister(self, ptr, size, flags):
        return self._rc

    def __getattr__(self, name):
        return getattr(self._inner, name)


orig_runtime = bp._runtime
bp._runtime = lambda: _FailCudart(cudart, rc=2)
try:
    l_wsl = probe.Layer(E, H, I, K, 'mxfp4', THREADS)
    r_wsl = l_wsl.prefill.ensure_registered()
    o_wsl = run_prefill(l_wsl)
    check('wsl mock: auto falls back on cudaHostRegister error 2', (not r_wsl) and bp._pin_exhausted)
    check('wsl mock: prefill output exact via bounce buffer', torch.equal(o_wsl, ref_out))

    # Also test pageable fallback when even bounce pin_memory is unavailable
    bp._bounce_disabled = True
    bp._bounce_slots = None
    o_pageable = run_prefill(l_wsl)
    check('wsl mock: prefill output exact via pageable H2D fallback', torch.equal(o_pageable, ref_out))

    # _share_buffers falls back cleanly to pageable slab
    bp._share_host.clear()
    sb = bp._share_buffers(H, K, 64)
    check('wsl mock: _share_buffers falls back to pageable', sb['_reg'] is None and sb['x'].shape == (4096, H))
    bp._share_host.clear()
    l_wsl.prefill.close()

    # Strict XTIER_PREFILL_PIN=1 must raise
    os.environ['XTIER_PREFILL_PIN'] = '1'
    bp._reset_pin_state()
    l_strict = probe.Layer(E, H, I, K, 'mxfp4', THREADS)
    raised = False
    try:
        l_strict.prefill.ensure_registered()
    except RuntimeError as exc:
        raised = 'CUDA error 2' in str(exc)
    check('wsl mock: strict XTIER_PREFILL_PIN=1 raises', raised)
    l_strict.prefill.close()
finally:
    bp._runtime = orig_runtime
    os.environ.pop('XTIER_PREFILL_PIN', None)
    bp._reset_pin_state()

# pinned_interleaved fallback when XTIER_PREFILL_PIN=0 and when cudaHostRegister fails
os.environ['XTIER_PREFILL_PIN'] = '0'
t_pi = memory.pinned_interleaved((1024, 64), torch.uint8)
check('pinned_interleaved: XTIER_PREFILL_PIN=0 returns exact-size tensor', t_pi.shape == (1024, 64) and not t_pi.is_pinned())
os.environ.pop('XTIER_PREFILL_PIN', None)

orig_torch_cudart = torch.cuda.cudart
torch.cuda.cudart = lambda: _FailCudart(orig_torch_cudart(), rc=801)
try:
    t_pi2 = memory.pinned_interleaved((1024, 64), torch.uint8)
    check('pinned_interleaved: falls back on cudaHostRegister error 801', t_pi2.shape == (1024, 64))
finally:
    torch.cuda.cudart = orig_torch_cudart

# --- Suite 4: MXFP4 XTIER_PREFILL_FROM_SHARDS=0 gives actionable hint ---
os.environ['XTIER_PREFILL_FROM_SHARDS'] = '0'
hint_ok = False
try:
    bp.Prefill(E, [None] * 6, native=None, hidden=H, inter=I, scale_format='mxfp4')
except ValueError as exc:
    hint_ok = 'XTIER_PIN_BUDGET_GIB' in str(exc) and 'XTIER_PREFILL_PIN=0' in str(exc)
os.environ.pop('XTIER_PREFILL_FROM_SHARDS', None)
check('MXFP4 FROM_SHARDS=0 error hints pin controls', hint_ok)

print('PIN-BUDGET-CHECK', 'PASS' if not bad else f'FAIL ({bad})')
sys.exit(1 if bad else 0)
