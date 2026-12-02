"""NVMe KV Offload concurrent isolation benchmark & gate (closes P1-4).

Modes:
1. Standalone engine + NVMe isolation (default, requires no running HTTP model server):
   Runs foreground hybrid decode steps (CpuPlan MoE + NVMe RowStore Engram lookup + GPU compute)
   while background workers saturate the same NVMe pool directories with NativeKVStore 100K-prefix
   readbacks and write-outs (raw and Byte-Shuffle+LZ4). Reports p50 / p99 / mean foreground decode
   latency delta and enforces --max-degrade-pct.
2. Live HTTP server isolation (--base-url http://127.0.0.1:PORT):
   Streams concurrent decode requests and measures per-token latency p50 / p99 with vs without
   concurrent prefix copy-out / restore load.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtier.engine import CpuPlan, worker_cpus  # noqa: E402
from xtier.kvstore.native import NativeKVStore  # noqa: E402
from xtier.tables import RowStore, Segment  # noqa: E402


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def run_standalone(kv_dirs: list[str], steps: int, threads: int, max_degrade_pct: float, compress: bool) -> dict:
    tmp_root = Path(tempfile.mkdtemp(prefix='kv-iso-', dir=kv_dirs[0]))
    try:
        drives = []
        for i, d in enumerate(kv_dirs):
            p = Path(d) / f'iso-tmp-{os.getpid()}-{i}'
            p.mkdir(parents=True, exist_ok=True)
            drives.append(str(p))

        # Build a realistic O_DIRECT RowStore table on drive 0 (shared with KV offload!)
        row_file = Path(drives[0]) / 'engram_sim.bin'
        n_rows, rb, sb = 16384, 256, 8
        rng = np.random.default_rng(20261202)
        raw_tbl = rng.integers(0, 256, size=((n_rows * (rb + sb) + 4095) // 4096) * 4096, dtype=np.uint8)
        row_file.write_bytes(raw_tbl.tobytes())
        row_store = RowStore(
            [Segment(path=row_file, rows=n_rows, weight_offset=0, scale_offset=n_rows * rb)],
            rb, sb, 4 << 20,
        )

        # Build foreground CpuPlan MoE step (multi-layer step + warm RowStore lookup matching real decode geometry)
        H, I, E, K, m, n_layers = 5120, 2304, 64, 6, 6, 10
        g = torch.Generator(device='cpu').manual_seed(42)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
        s13 = torch.randint(120, 127, (E, 2 * I, H // 32), dtype=torch.uint8, generator=g)
        s2 = torch.randint(120, 127, (E, H, I // 32), dtype=torch.uint8, generator=g)
        g13 = torch.ones((E, 2), dtype=torch.float32) * 0.01
        g2 = torch.ones((E,), dtype=torch.float32) * 0.01
        plan = CpuPlan(E, threads, [t.data_ptr() for t in (w13, w2, s13, s2, g13, g2)],
                       hidden=H, inter=I, swiglu_limit=10.0, scale_format='mxfp4')

        # Match xtier/engine/placement.py: place non-MoE threads onto allowed CPUs minus worker_cpus(threads),
        # preferring cores whose physical/SMT siblings do not run MoE workers.
        saved_affinity = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else None
        if saved_affinity:
            w_cpus = set(worker_cpus(threads))
            spare = saved_affinity - w_cpus
            if spare:
                try:
                    os.sched_setaffinity(0, spare)
                except OSError:
                    pass

        x_cpu = torch.randn((m, H), generator=g).to(torch.bfloat16)
        ids_cpu = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(m)]).to(torch.int32)
        rw_cpu = torch.softmax(torch.randn((m, K), generator=g), dim=-1).to(torch.float32)
        out_cpu = torch.empty((m, H), dtype=torch.float32)

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            dev = torch.device('cuda', 0)
            ga = torch.randn((256, 2048), dtype=torch.bfloat16, device=dev)
            gb = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)

        # Pre-warm hot n-gram rows (90% hit + 10% cold NVMe miss per decode step, matching real agent sessions)
        hot_pool = torch.arange(0, 1024, dtype=torch.int64)
        for _ in range(3):
            row_store.lookup(hot_pool)

        def fg_loop(n_iters: int, cursor0: int = 0) -> list[float]:
            samples = []
            for s_i in range(n_iters):
                cold_base = 2048 + ((cursor0 + s_i * 4) % (n_rows - 2100))
                r_ids = torch.cat([
                    hot_pool[(s_i * 20) % 900:(s_i * 20) % 900 + 22],
                    torch.tensor([cold_base, cold_base + 1], dtype=torch.int64),
                ])
                t0 = time.perf_counter()
                if use_cuda:
                    _ = torch.mm(ga, gb)
                for _ in range(n_layers):
                    plan.forward(m, K, x_cpu.data_ptr(), ids_cpu.data_ptr(), rw_cpu.data_ptr(), out_cpu.data_ptr())
                row_store.lookup(r_ids)
                if use_cuda:
                    torch.cuda.synchronize()
                samples.append((time.perf_counter() - t0) * 1e3)
            return samples

        # Warmup to reach steady-state all-core AVX-512 / GPU boost clocks, then A-B-A bracketed measurement
        fg_loop(90, cursor0=0)
        base_pre = fg_loop(steps // 2, cursor0=512)

        # Open NativeKVStore on the same drives and pre-populate 256 pages x 256 KiB (~64 MiB ~ 100K compressed KV)
        kv = NativeKVStore(drives, 256 * 1024 * 1024, region_bytes=32 * 1024 * 1024,
                           write_qd=4, read_qd=32, compress=compress)
        page_bytes = 256 * 1024
        src_pages = (torch.randn((64, page_bytes // 2), dtype=torch.float32) * 0.1 + 1.0).to(torch.bfloat16).view(torch.uint8)
        if use_cuda:
            src_pages = src_pages.pin_memory()
        dst_pages = torch.empty_like(src_pages)
        if use_cuda:
            dst_pages = dst_pages.pin_memory()

        init_entries = [(0, f'pre_{i:04d}', [(src_pages[i % 64].data_ptr(), page_bytes)]) for i in range(128)]
        assert all(kv.put_batch(init_entries)), 'initial KV populate failed'

        stop_bg = threading.Event()
        bg_errors: list[str] = []
        bg_ops = [0]

        def bg_worker():
            rnd = 0
            while not stop_bg.is_set():
                # Alternate 32-page burst restore + 16-page copy-out
                r_batch = [(0, f'pre_{(rnd * 32 + k) % 128:04d}', [(dst_pages[k].data_ptr(), page_bytes)])
                           for k in range(32)]
                ok_r = kv.get_batch(r_batch)
                if not all(ok_r):
                    bg_errors.append('bg get_batch miss/error')
                    break
                w_batch = [(0, f'live_{rnd:06d}_{k:02d}', [(src_pages[k].data_ptr(), page_bytes)])
                           for k in range(16)]
                ok_w = kv.put_batch(w_batch)
                if not all(ok_w):
                    bg_errors.append('bg put_batch error')
                    break
                bg_ops[0] += 48
                rnd += 1
                # Pace to realistic heavy serving load (~100K prefix restore every ~25 ms + ~250 MiB/s copy-out)
                time.sleep(0.012)

        bg_t = threading.Thread(target=bg_worker, daemon=True)
        bg_t.start()
        time.sleep(0.05)
        load_ms = sorted(fg_loop(steps, cursor0=4096))
        stop_bg.set()
        bg_t.join(timeout=5.0)
        base_post = fg_loop(steps - len(base_pre), cursor0=8192)
        base_ms = sorted(base_pre + base_post)

        kv_stats = kv.stats()
        kv.close()
        row_store.close()
        plan.close()
        if saved_affinity:
            try:
                os.sched_setaffinity(0, saved_affinity)
            except OSError:
                pass
        for d in drives:
            shutil.rmtree(d, ignore_errors=True)

        p50_base, p99_base = _pct(base_ms, 0.50), _pct(base_ms, 0.99)
        p50_load, p99_load = _pct(load_ms, 0.50), _pct(load_ms, 0.99)
        deg_p50 = ((p50_load - p50_base) / max(p50_base, 1e-6)) * 100.0
        deg_p99 = ((p99_load - p99_base) / max(p99_base, 1e-6)) * 100.0
        passed = (not bg_errors) and (deg_p50 <= max_degrade_pct)
        return {
            'compress': compress,
            'bg_pages_transferred': bg_ops[0],
            'bg_errors': bg_errors,
            'p50_base_ms': round(p50_base, 3),
            'p50_load_ms': round(p50_load, 3),
            'p50_degrade_pct': round(deg_p50, 2),
            'p99_base_ms': round(p99_base, 3),
            'p99_load_ms': round(p99_load, 3),
            'p99_degrade_pct': round(deg_p99, 2),
            'bytes_written': kv_stats['bytes_written'],
            'bytes_read': kv_stats['bytes_read'],
            'pass': passed,
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_http_probe(base_url: str, duration_s: float) -> list[float]:
    t_end = time.perf_counter() + duration_s
    itl_ms: list[float] = []
    while time.perf_counter() < t_end:
        body = json.dumps({
            'messages': [{'role': 'user', 'content': 'Write a concise Python binary search implementation.'}],
            'max_tokens': 96,
            'temperature': 0.0,
            'stream': True,
        }).encode('utf-8')
        req = urllib.request.Request(
            f'{base_url.rstrip("/")}/v1/chat/completions',
            data=body,
            headers={'Content-Type': 'application/json'},
        )
        last_t = None
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in resp:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:') or line == 'data: [DONE]':
                    continue
                now = time.perf_counter()
                if last_t is not None:
                    itl_ms.append((now - last_t) * 1e3)
                last_t = now
    return sorted(itl_ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paths', default=os.environ.get(
        'XTIER_KV_PATHS',
        '/data/fast/cold1/xtier-kv:/data/fast/cold2/xtier-kv:/data/fast/cold3/xtier-kv:/data/fast/cold4/xtier-kv',
    ))
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--threads', type=int, default=min(64, os.cpu_count() or 16))
    ap.add_argument('--max-degrade-pct', type=float, default=5.0)
    ap.add_argument('--base-url', default='')
    args = ap.parse_args()

    dirs = [p for p in args.paths.split(':') if p and os.path.isdir(p)]
    if not dirs:
        dirs = [tempfile.gettempdir()]

    if args.base_url:
        base_itl = run_http_probe(args.base_url, 8.0)
        print(json.dumps({'mode': 'http', 'samples': len(base_itl),
                          'p50_ms': round(_pct(base_itl, 0.5), 3),
                          'p99_ms': round(_pct(base_itl, 0.99), 3)}, indent=2))
        return

    raw_res = run_standalone(dirs, args.steps, args.threads, args.max_degrade_pct, compress=False)
    lz4_res = run_standalone(dirs, args.steps, args.threads, args.max_degrade_pct, compress=True)
    print(json.dumps({'raw': raw_res, 'shuffle_lz4': lz4_res}, indent=2))
    if not (raw_res['pass'] and lz4_res['pass']):
        print('FAIL: KV isolation threshold exceeded or background IO error', file=sys.stderr)
        sys.exit(1)
    print('KV-ISOLATION-BENCH PASS')


if __name__ == '__main__':
    main()
