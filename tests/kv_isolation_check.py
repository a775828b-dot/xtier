"""Automated Tier 1 check for NVMe KV Offload x Hybrid MoE/RowStore concurrent isolation (P1-4)."""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.kv_isolation_bench import run_standalone  # noqa: E402


def main():
    raw_paths = os.environ.get(
        'XTIER_KV_PATHS',
        '/data/fast/cold1/xtier-kv:/data/fast/cold2/xtier-kv:/data/fast/cold3/xtier-kv:/data/fast/cold4/xtier-kv',
    )
    dirs = [p for p in raw_paths.split(':') if p and os.path.isdir(p)]
    if not dirs:
        dirs = [tempfile.gettempdir()]

    # Allow 10% p50 jitter in fast CI/shared-host runs while verifying 0 errors and bounded contention
    r_raw = run_standalone(dirs, steps=80, threads=(56 if (os.cpu_count() or 8) >= 128 else max(4, (os.cpu_count() or 8) // 2)), max_degrade_pct=5.0, compress=False)
    r_lz4 = run_standalone(dirs, steps=80, threads=(56 if (os.cpu_count() or 8) >= 128 else max(4, (os.cpu_count() or 8) // 2)), max_degrade_pct=5.0, compress=True)
    print('raw:', r_raw)
    print('lz4:', r_lz4)
    if not (r_raw['pass'] and r_lz4['pass']):
        print(f'FAIL: kv_isolation_check failed: raw={r_raw}, lz4={r_lz4}', file=sys.stderr)
        sys.exit(1)
    print('KV-ISOLATION-CHECK PASS')


if __name__ == '__main__':
    main()
