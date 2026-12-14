"""Checks Elastic SMT (64 <-> 112) and SeqCst Dekker futex wakeup in csrc/engine/engine.cpp:
1. Bit-exact output equivalence across:
   - fixed physical-core pool (XTIER_THREADS=64, XTIER_ELASTIC_SMT=0)
   - fixed full SMT pool (XTIER_THREADS=112, XTIER_ELASTIC_SMT=0)
   - elastic SMT pool (XTIER_THREADS=112, XTIER_ELASTIC_SMT=1)
   for m in (1, 2, 4, 5, 6, 8, 12, 24, 64) (exercising M=5..6 XTIER_WIDE_ROWS_M=4,
   below/above XTIER_SMT_ROUTE_THRESH, and decode/prefill paths).
2. Rapid sleep/wake and base<->SMT transition stress test (no lost wakeups or deadlocks).

  python tests/elastic_smt_check.py
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = (1, 2, 4, 5, 6, 8, 12, 24, 64)
H, I, E, K = 512, 512, 16, 6


def make_inputs():
    import torch
    g = torch.Generator().manual_seed(20261214)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
    # MXFP4 UE8M0 scales in [120..132]
    s13 = torch.randint(120, 132, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g)
    s2 = torch.randint(120, 132, (E, H, I // 32), dtype=torch.uint8, generator=g)
    g13 = torch.ones((E, 2), dtype=torch.float32)
    g2 = torch.ones((E,), dtype=torch.float32)
    reqs = []
    for m in CASES:
        x = torch.randn(m, H, generator=g).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(m)]).int()
        rw = torch.softmax(torch.randn(m, K, generator=g), -1)
        reqs.append((m, x, ids, rw))
    return (w13, w2, s13, s2, g13, g2), reqs


def run_worker(threads, out_path, stress=False):
    import torch
    from xtier.engine import CpuPlan

    weights, reqs = make_inputs()
    plan = CpuPlan(E, threads, [t.data_ptr() for t in weights], hidden=H, inter=I, swiglu_limit=7.0,
                   scale_format='mxfp4')
    outs = []
    for m, x, ids, rw in reqs:
        y = torch.empty(m, H, dtype=torch.float32)
        plan.forward(m, K, x.data_ptr(), ids.data_ptr(), rw.data_ptr(), y.data_ptr())
        outs.append(y)
    if stress:
        # Stress rapid base <-> SMT transitions and futex sleep/wake cycles
        m1, x1, ids1, rw1 = reqs[0]   # m=1 -> 6 routes (< thresh: base only)
        m2, x2, ids2, rw2 = reqs[6]   # m=12 -> 72 routes (>= thresh: SMT on)
        y1 = torch.empty(m1, H, dtype=torch.float32)
        y2 = torch.empty(m2, H, dtype=torch.float32)
        for step in range(80):
            if step % 10 == 0:
                time.sleep(0.005)     # let both base (low spin) and SMT (park=2ms) enter FUTEX_WAIT
            plan.forward(m1, K, x1.data_ptr(), ids1.data_ptr(), rw1.data_ptr(), y1.data_ptr())
            assert torch.equal(y1, outs[0]), f'stress m=1 mismatch at step {step}'
            plan.forward(m2, K, x2.data_ptr(), ids2.data_ptr(), rw2.data_ptr(), y2.data_ptr())
            assert torch.equal(y2, outs[6]), f'stress m=12 mismatch at step {step}'
    torch.save(outs, out_path)
    plan.close()


def main():
    import torch
    from xtier.engine import topology_nodes

    nodes = topology_nodes()
    # Pick physical-core thread count and an SMT-bearing thread count that fit this host
    with open('/sys/devices/system/node/node0/cpulist') as f:
        from xtier.config import cpulist
        per_node_logical = len(cpulist(f.read()))
    phys_per_node = max(1, per_node_logical // 2)
    base_threads = min(nodes * phys_per_node, 64)
    smt_threads = min(nodes * (phys_per_node + max(1, phys_per_node - 2)), 112)
    if smt_threads <= base_threads:
        smt_threads = base_threads

    tmp = Path(tempfile.mkdtemp(prefix='xtier-esmt-'))
    configs = [
        ('base', base_threads, {'XTIER_ELASTIC_SMT': '0', 'XTIER_DYNAMIC': '2', 'XTIER_DOWN_BF16': '1'}, False),
        ('full', smt_threads, {'XTIER_ELASTIC_SMT': '0', 'XTIER_DYNAMIC': '2', 'XTIER_DOWN_BF16': '1'}, False),
        ('elastic', smt_threads, {
            'XTIER_ELASTIC_SMT': '1', 'XTIER_SMT_ROUTE_THRESH': '18', 'XTIER_SMT_PARK_MS': '2',
            'XTIER_SPIN_COUNT': '1024', 'XTIER_DYNAMIC': '2', 'XTIER_DOWN_BF16': '1',
        }, True),
    ]
    paths = {}
    for name, threads, extra_env, stress in configs:
        p = tmp / f'{name}.pt'
        paths[name] = p
        env = dict(os.environ, **extra_env)
        cmd = [sys.executable, __file__, '--worker', str(threads), str(p)]
        if stress:
            cmd.append('--stress')
        subprocess.run(cmd, check=True, env=env, timeout=60)

    ref = torch.load(paths['base'])
    for name in ('full', 'elastic'):
        got = torch.load(paths[name])
        for (m, a, b) in zip(CASES, ref, got):
            assert torch.equal(a, b), f'{name} vs base NOT bit-exact at m={m}: max diff {(a - b).abs().max().item()}'
    print(f'ELASTIC-SMT-CHECK PASS (bit-exact across {CASES}, base={base_threads}T, smt={smt_threads}T, 80 sleep/wake cycles)')


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == '--worker':
        run_worker(int(sys.argv[2]), sys.argv[3], stress='--stress' in sys.argv)
    else:
        main()
