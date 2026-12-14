"""Checks Wave 2 NVFP4 Pure-256-bit YMM microkernel (XTIER_NVFP4_YMM=1 vs 0) and interruptible L3 pre-stash
(xtier_prestash_l3) in csrc/engine/engine.cpp.

  python tests/nvfp4_ymm_prestash_check.py
"""
import ctypes as C
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = (1, 2, 3, 4, 5, 6, 8, 12)
H, I, E, K = 512, 512, 16, 6


def make_nvfp4_inputs():
    import torch
    g = torch.Generator().manual_seed(20261215)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
    # NVFP4 E4M3 positive scales in [32..96] (well within 0..126)
    s13 = torch.randint(32, 96, (E, 2 * I, H // 16), dtype=torch.uint8, generator=g)
    s2 = torch.randint(32, 96, (E, H, I // 16), dtype=torch.uint8, generator=g)
    g13 = torch.full((E, 2), 0.125, dtype=torch.float32)
    g2 = torch.full((E,), 0.25, dtype=torch.float32)
    reqs = []
    for m in CASES:
        x = torch.randn(m, H, generator=g).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(m)]).int()
        rw = torch.softmax(torch.randn(m, K, generator=g), -1)
        reqs.append((m, x, ids, rw))
    return (w13, w2, s13, s2, g13, g2), reqs


def run_worker(threads, out_path, test_prestash=False):
    import torch
    from xtier.engine import CpuPlan, engine

    weights, reqs = make_nvfp4_inputs()
    plan = CpuPlan(E, threads, [t.data_ptr() for t in weights], hidden=H, inter=I, swiglu_limit=0.0,
                   scale_format='nvfp4')
    outs = []
    for m, x, ids, rw in reqs:
        y = torch.empty(m, H, dtype=torch.float32)
        plan.forward(m, K, x.data_ptr(), ids.data_ptr(), rw.data_ptr(), y.data_ptr())
        outs.append(y)

    if test_prestash:
        lib = engine()
        lib.xtier_prestash_l3.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p]
        lib.xtier_prestash_l3.restype = C.c_int
        exps = (C.c_int32 * 6)(0, 1, 2, 3, 4, 5)
        mb = C.c_uint32(0)
        mb_self = C.c_uint32(0)
        rc0 = lib.xtier_prestash_l3(plan.plan, C.cast(exps, C.c_void_p), 6, C.byref(mb), C.byref(mb_self))
        assert rc0 == 0, f'expected prestash complete (0), got {rc0}'
        # Pre-set doorbell=1 on either next or self -> must abort immediately
        mb.value = 1
        rc1 = lib.xtier_prestash_l3(plan.plan, C.cast(exps, C.c_void_p), 6, C.byref(mb), C.byref(mb_self))
        assert rc1 == 1, f'expected immediate abort (1), got rc1={rc1}'
        mb.value = 0
        mb_self.value = 1
        rc2 = lib.xtier_prestash_l3(plan.plan, C.cast(exps, C.c_void_p), 6, C.byref(mb), C.byref(mb_self))
        assert rc2 == 1, f'expected self-doorbell abort (1), got rc2={rc2}'
        # Also verify outputs remain identical after prestash
        m1, x1, ids1, rw1 = reqs[0]
        y_after = torch.empty(m1, H, dtype=torch.float32)
        plan.forward(m1, K, x1.data_ptr(), ids1.data_ptr(), rw1.data_ptr(), y_after.data_ptr())
        assert torch.equal(y_after, outs[0]), 'output changed after prestash_l3!'
    torch.save(outs, out_path)
    plan.close()


def main():
    import torch
    from xtier.engine import topology_nodes

    nodes = topology_nodes()
    threads = min(nodes * 8, 64)
    tmp = Path(tempfile.mkdtemp(prefix='xtier-nvfp4-ymm-'))
    for down_bf16 in ('0', '1'):
        p_ref = tmp / f'zmm_bf16_{down_bf16}.pt'
        p_ymm = tmp / f'ymm_bf16_{down_bf16}.pt'
        env_ref = dict(os.environ, XTIER_NVFP4_YMM='0', XTIER_DOWN_BF16=down_bf16, XTIER_DYNAMIC='2')
        env_ymm = dict(os.environ, XTIER_NVFP4_YMM='1', XTIER_DOWN_BF16=down_bf16, XTIER_DYNAMIC='2')
        subprocess.run([sys.executable, __file__, '--worker', str(threads), str(p_ref)], check=True, env=env_ref)
        subprocess.run([sys.executable, __file__, '--worker', str(threads), str(p_ymm), '--prestash'], check=True, env=env_ymm)
        ref = torch.load(p_ref)
        got = torch.load(p_ymm)
        worst = 0.0
        for m, a, b in zip(CASES, ref, got):
            rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
            worst = max(worst, rel)
            assert rel < 1e-5, f'NVFP4 YMM mismatch (down_bf16={down_bf16}, m={m}): rel L2 = {rel:.2e}'
        print(f'down_bf16={down_bf16}: NVFP4 YMM vs ZMM worst rel L2 = {worst:.2e} across {CASES}: ok')
    print('NVFP4-YMM-PRESTASH-CHECK PASS')


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--worker':
        run_worker(int(sys.argv[2]), sys.argv[3], test_prestash='--prestash' in sys.argv)
    else:
        main()
