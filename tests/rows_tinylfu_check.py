"""Unit test for 4-way set-associative + TinyLFU row cache & advisory prefetch pin in csrc/tables/rows.cpp.

Requires no GPU and no model checkpoint (uses a small temporary O_DIRECT table file).
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtier.tables import RowStore, Segment  # noqa: E402


def _mix64(x: int) -> int:
    m = 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 30)) & m
    x = (x * 0xBF58476D1CE4E5B9) & m
    x = (x ^ (x >> 27)) & m
    x = (x * 0x94D049BB133111EB) & m
    return (x ^ (x >> 31)) & m


def _check(cond: bool, msg: str) -> None:
    if not cond:
        print(f'FAIL: {msg}', file=sys.stderr)
        sys.exit(1)


def main():
    base_dir = os.environ.get('XTIER_TEST_KV_DIR', '/data/fast/cold1/xtier-kv')
    if not os.path.isdir(base_dir):
        base_dir = tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix='rows-tinylfu-', dir=base_dir) as tmp:
        path = Path(tmp) / 'table.bin'
        n_rows, row_bytes, scale_bytes = 32768, 256, 8
        rng = np.random.default_rng(20261202)
        weights_ref = rng.integers(0, 256, size=(n_rows, row_bytes), dtype=np.uint8)
        scales_ref = rng.integers(0, 256, size=(n_rows, scale_bytes), dtype=np.uint8)
        pad = 4096
        w_off = 0
        s_off = ((n_rows * row_bytes + pad - 1) // pad) * pad
        total = ((s_off + n_rows * scale_bytes + pad - 1) // pad) * pad
        buf = np.zeros(total, dtype=np.uint8)
        buf[w_off:w_off + n_rows * row_bytes] = weights_ref.reshape(-1)
        buf[s_off:s_off + n_rows * scale_bytes] = scales_ref.reshape(-1)
        path.write_bytes(buf.tobytes())

        # Cache budget: 1024 B CMS + 1024 slots * (264 + 16) B = 287,744 B -> 256 sets x 4 ways
        per_slot = (row_bytes + scale_bytes) + 16
        cache_bytes = 16384 + 1024 * per_slot
        seg = Segment(path=path, rows=n_rows, weight_offset=w_off, scale_offset=s_off)

        # 1. 4-way conflict test: find 4 distinct row IDs that hash to set 0; all 4 must hit simultaneously.
        colliding = [r for r in range(n_rows) if (_mix64(r) % 256) == 0][:4]
        _check(len(colliding) == 4, 'need 4 colliding ids')
        st = RowStore([seg], row_bytes, scale_bytes, cache_bytes)
        try:
            ids4 = torch.tensor(colliding, dtype=torch.int64)
            w1, s1 = st.lookup(ids4)
            _check(np.array_equal(w1.numpy(), weights_ref[colliding]), '4-way first lookup weights mismatch')
            _check(np.array_equal(s1.numpy(), scales_ref[colliding]), '4-way first lookup scales mismatch')
            h0 = st.stats()['hits']
            w2, s2 = st.lookup(ids4)
            h1 = st.stats()['hits']
            _check(h1 - h0 == 4, f'expected all 4 colliding rows to hit in 4-way set, got {h1 - h0}')
            _check(np.array_equal(w2.numpy(), weights_ref[colliding]), '4-way hit weights mismatch')
        finally:
            st.close()

        # 2. TinyLFU scan-resistance test: warm 512 hot rows (seen 4x), then scan 16,000 cold rows once (16x cache).
        st = RowStore([seg], row_bytes, scale_bytes, cache_bytes)
        try:
            st.preload_scales()
            hot_ids = torch.arange(0, 512, dtype=torch.int64)
            for _ in range(3):
                st.lookup(hot_ids)
            pre0 = st.stats()['hits']
            wh, sh = st.lookup(hot_ids)
            pre_hits = st.stats()['hits'] - pre0
            _check(pre_hits >= 420, f'unexpectedly low 4-way warmup hits: {pre_hits}/512')
            _check(np.array_equal(wh.numpy(), weights_ref[:512]), 'hot warmup weights mismatch')
            _check(np.array_equal(sh.numpy(), scales_ref[:512]), 'hot warmup scales mismatch')

            cold_scan = torch.arange(1024, 17024, dtype=torch.int64)
            wc, sc = st.lookup(cold_scan)
            _check(np.array_equal(wc.numpy(), weights_ref[1024:17024]), 'cold scan weights mismatch')
            _check(np.array_equal(sc.numpy(), scales_ref[1024:17024]), 'cold scan scales mismatch')

            before_hits = st.stats()['hits']
            wh2, sh2 = st.lookup(hot_ids)
            after_hits = st.stats()['hits']
            retained = after_hits - before_hits
            _check(np.array_equal(wh2.numpy(), weights_ref[:512]), 'post-scan hot weights mismatch')
            _check(retained >= int(pre_hits * 0.95),
                   f'TinyLFU scan resistance too low: retained {retained}/{pre_hits} (<95%)')

            # 3. Advisory prefetch pin test: prefetch 4 colliding IDs in one batch, scan 4 other colliding IDs once,
            # verify prefetched rows survive until consumed once.
            set1 = [r for r in range(18000, n_rows) if (_mix64(r) % 256) == 1][:8]
            _check(len(set1) == 8, 'need 8 colliding ids in set 1')
            pref_ids = torch.tensor(set1[:4], dtype=torch.int64)
            scan_ids = torch.tensor(set1[4:8], dtype=torch.int64)
            # Clear set 1 to cold by opening a fresh store
        finally:
            st.close()

        st = RowStore([seg], row_bytes, scale_bytes, cache_bytes)
        try:
            st.prefetch(pref_ids)
            # Single-hit scan of 4 colliding IDs in the same set must NOT evict pinned prefetched rows
            st.lookup(scan_ids)
            h0 = st.stats()['hits']
            wp, sp = st.lookup(pref_ids)
            h1 = st.stats()['hits']
            _check(h1 - h0 == 4, f'advisory pin failed to protect prefetched 4-way set: hits={h1 - h0}/4')
            _check(np.array_equal(wp.numpy(), weights_ref[set1[:4]]), 'prefetched weights mismatch')
            _check(np.array_equal(sp.numpy(), scales_ref[set1[:4]]), 'prefetched scales mismatch')
        finally:
            st.close()

    print(f'ROWS-TINYLFU-CHECK PASS (retained={retained}/{pre_hits} after 16x cold scan, 4-way + pin verified)')


if __name__ == '__main__':
    main()
