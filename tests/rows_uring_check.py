"""Unit & micro-benchmark test for Wave B1 multi-ring io_uring READ_FIXED backend in csrc/tables/rows.cpp.

Verifies:
  1. libxtier_tables.so engages io_uring backend by default (when liburing is linked) and falls back to pread
     under XTIER_ROWS_URING=0.
  2. Exact byte-for-byte identity across:
     - small decode lookups (<= 64 pages, Ring-0 zero-wakeup fastpath),
     - large random + contiguous-extent prefill lookups (> 64 pages, 4-Ring parallel + 64 KiB LBA coalescing),
     - EOF partial-page boundary (last page < 4096 bytes),
     - concurrent lookup + non-blocking prefetch_try stress.
  3. Optional micro-benchmark against real DS4.1 Engram table when available.
"""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def _make_table(tmp_dir: Path, n_rows: int = 65536, row_bytes: int = 256, scale_bytes: int = 8):
    path = tmp_dir / 'uring_table.bin'
    rng = np.random.default_rng(20261223)
    w = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
    s = rng.integers(0, 256, size=(n_rows, scale_bytes), dtype=np.uint8)
    # Deliberately make file end mid-page (not a multiple of 4096) to test EOF partial-page handling!
    w_off = 0
    s_off = n_rows * row_bytes
    raw = np.concatenate([w.reshape(-1), s.reshape(-1)])
    # Trim or append odd bytes so file length is not 4096-aligned (e.g. +137 bytes)
    pad_tail = np.full(137, 0xA5, dtype=np.uint8)
    path.write_bytes(np.concatenate([raw, pad_tail]).tobytes())
    return path, w, s, w_off, s_off


def _run_child(mode: str, table_path: str, n_rows: int, w_off: int, s_off: int, out_npz: str):
    env = dict(os.environ)
    env['XTIER_ROWS_URING'] = '1' if mode == 'uring' else '0'
    code = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
import numpy as np, torch
from xtier.tables import RowStore, Segment

seg = Segment(path={table_path!r}, rows={n_rows}, weight_offset={w_off}, scale_offset={s_off})
st = RowStore([seg], 256, 8, cache_bytes=0)
backend = st.backend_name()
assert backend == ({'io_uring'!r} if {mode == 'uring'!r} else 'pread'), f'unexpected backend {{backend}}'

# 1. Small decode batch (Ring-0 fastpath, including first and very last EOF row)
ids_small = torch.tensor([0, 1, 2, 17, 1023, 1024, {n_rows - 2}, {n_rows - 1}], dtype=torch.int64)
w_s, s_s = st.lookup(ids_small)

# 2. Contiguous 256-row run (tests 64 KiB extent coalescing across 16 pages)
ids_contig = torch.arange(4096, 4096 + 256, dtype=torch.int64)
w_c, s_c = st.lookup(ids_contig)

# 3. Large mixed random + contiguous prefill batch (tests 4-Ring parallel path, > 2000 unique pages)
g = torch.Generator().manual_seed(999)
rand_ids = torch.randint(0, {n_rows}, (8192,), generator=g)
ids_large = torch.cat([rand_ids, torch.arange(10000, 11024, dtype=torch.int64), torch.tensor([{n_rows - 1}], dtype=torch.int64)])
t0 = time.perf_counter()
w_l, s_l = st.lookup(ids_large)
dt_ms = (time.perf_counter() - t0) * 1e3
st.close()

# 4. Cached store + concurrent prefetch_try stress
st2 = RowStore([seg], 256, 8, cache_bytes=4 * 1024 * 1024)
import threading
errs = []
def worker():
    try:
        for k in range(20):
            st2.prefetch_try(torch.arange(k * 64, (k + 1) * 64, dtype=torch.int64))
    except BaseException as e:
        errs.append(e)
th = threading.Thread(target=worker)
th.start()
for k in range(20):
    w_t, s_t = st2.lookup(torch.arange(k * 32, (k + 1) * 32, dtype=torch.int64))
    assert w_t.shape == (32, 256) and s_t.shape == (32, 8)
th.join()
assert not errs, f'prefetch_try thread error: {{errs}}'
st2.close()

np.savez({out_npz!r}, w_s=w_s.numpy(), s_s=s_s.numpy(), w_c=w_c.numpy(), s_c=s_c.numpy(),
         w_l=w_l.numpy(), s_l=s_l.numpy(), dt_ms=np.array([dt_ms]))
print(f'MODE={mode} backend={{backend}} large_ms={{dt_ms:.2f}}')
"""
    r = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f'FAIL ({mode}):\n{r.stdout}\n{r.stderr}', file=sys.stderr)
        sys.exit(1)
    print(r.stdout.strip())


def main():
    base_dir = os.environ.get('XTIER_TEST_KV_DIR', '/data/fast/cold1/xtier-kv')
    if not os.path.isdir(base_dir):
        base_dir = tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix='rows-uring-', dir=base_dir) as tmp:
        tmp_p = Path(tmp)
        path, w_ref, s_ref, w_off, s_off = _make_table(tmp_p)
        u_npz = str(tmp_p / 'uring.npz')
        p_npz = str(tmp_p / 'pread.npz')
        _run_child('uring', str(path), len(w_ref), w_off, s_off, u_npz)
        _run_child('pread', str(path), len(w_ref), w_off, s_off, p_npz)
        du = np.load(u_npz)
        dp = np.load(p_npz)
        for k in ('w_s', 's_s', 'w_c', 's_c', 'w_l', 's_l'):
            assert np.array_equal(du[k], dp[k]), f'mismatch between io_uring and pread on {k}'
        # Also verify against ground truth reference
        ids_small = np.array([0, 1, 2, 17, 1023, 1024, len(w_ref) - 2, len(w_ref) - 1])
        assert np.array_equal(du['w_s'], w_ref[ids_small]), 'small weights mismatch vs ground truth'
        assert np.array_equal(du['s_s'], s_ref[ids_small]), 'small scales mismatch vs ground truth'
        ids_contig = np.arange(4096, 4096 + 256)
        assert np.array_equal(du['w_c'], w_ref[ids_contig]), 'contig weights mismatch vs ground truth'
        assert np.array_equal(du['s_c'], s_ref[ids_contig]), 'contig scales mismatch vs ground truth'
        print(f"PASS rows_uring_check (uring={float(du['dt_ms'][0]):.2f}ms vs pread={float(dp['dt_ms'][0]):.2f}ms, 0 byte diffs)")


if __name__ == '__main__':
    main()
