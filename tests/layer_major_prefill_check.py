"""Unit checks for Wave C1 Sub-Chunked Layer-Major Prefill helpers & mHC out-buffer parity."""
from __future__ import annotations

import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xtier.packs.deepseek_v4.layer_major_prefill import (
    _SubForwardBatch,
    _partition_subchunks,
)
from xtier.packs.deepseek_v4.mhc_sm120 import mhc_post_combine_norm_prefill_inplace


def test_partition_subchunks():
    # 1. Single 65536 chunk starting at prefix 0 -> 16 exact 4096 slices, all even
    s = _partition_subchunks([65536], [65536], 4096)
    assert len(s) == 16
    assert s[0] == (0, 0, 4096, 0, 4096)
    assert s[-1] == (0, 61440, 65536, 61440, 65536)
    for req_i, a, b, pre, end in s[:-1]:
        assert req_i == 0 and end % 2 == 0 and (b - a) == (end - pre)

    # 2. Odd prefix + odd extend length: every INTERIOR split within a request must land on even end_seq
    s = _partition_subchunks([9001], [9001 + 13], 4096)
    assert sum(b - a for _, a, b, _, _ in s) == 9001
    prev_end_row = 0
    prev_end_seq = 13
    for idx, (req_i, a, b, pre, end) in enumerate(s):
        assert req_i == 0
        assert a == prev_end_row and pre == prev_end_seq
        assert (b - a) == (end - pre) and (b - a) > 0
        if idx < len(s) - 1:
            assert end % 2 == 0, f"interior split not even: {s[idx]}"
        prev_end_row, prev_end_seq = b, end
    assert prev_end_row == 9001 and prev_end_seq == 9014

    # 3. Multi-request mixed odd/even prefixes & lengths
    exts = [5003, 127, 8195]
    seqs = [5003 + 7, 127 + 1001, 8195 + 4096]
    s = _partition_subchunks(exts, seqs, 4096)
    assert sum(b - a for _, a, b, _, _ in s) == sum(exts)
    by_req = {0: [], 1: [], 2: []}
    cur_row = 0
    for tup in s:
        req_i, a, b, pre, end = tup
        assert a == cur_row
        cur_row = b
        by_req[req_i].append(tup)
    for req_i in range(3):
        sl = by_req[req_i]
        assert sl[0][3] == seqs[req_i] - exts[req_i]
        assert sl[-1][4] == seqs[req_i]
        for idx, (_, a, b, pre, end) in enumerate(sl):
            assert (b - a) == (end - pre)
            if idx < len(sl) - 1:
                assert end % 2 == 0
    print("  _partition_subchunks: PASS")


def test_sub_forward_batch():
    base = types.SimpleNamespace(batch_size=4, forward_mode='extend', token_to_kv_pool='pool0')
    sub = _SubForwardBatch(base, {'batch_size': 1, 'seq_lens_sum': 4096})
    assert sub.batch_size == 1
    assert sub.seq_lens_sum == 4096
    assert sub.forward_mode == 'extend'
    assert sub.token_to_kv_pool == 'pool0'
    sub.extend_num_tokens = 4096
    assert sub.extend_num_tokens == 4096
    assert not hasattr(base, 'extend_num_tokens')
    assert base.batch_size == 4
    print("  _SubForwardBatch: PASS")


def test_mhc_out_parity():
    torch.manual_seed(42)
    dev = 'cuda'
    T, n, H = 4096, 4, 5120
    residual_ref = torch.randn(T, n, H, dtype=torch.bfloat16, device=dev)
    residual_out = residual_ref.clone()
    layer_out = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    h_post = torch.rand(T, n, dtype=torch.float32, device=dev)
    h_res = torch.rand(T, n, n, dtype=torch.float32, device=dev)
    h_pre = torch.rand(T, n, dtype=torch.float32, device=dev)
    norm_w = torch.randn(H, dtype=torch.bfloat16, device=dev)

    _, y_ref = mhc_post_combine_norm_prefill_inplace(
        layer_out, residual_ref, h_post, h_res, h_pre, norm_w, 1e-6
    )
    big_out = torch.empty(T * 2, H, dtype=torch.bfloat16, device=dev)
    _, y_out = mhc_post_combine_norm_prefill_inplace(
        layer_out, residual_out, h_post, h_res, h_pre, norm_w, 1e-6,
        out=big_out[T:],
    )
    assert y_out.data_ptr() == big_out[T:].data_ptr()
    assert torch.equal(residual_ref, residual_out), "residual mismatch"
    assert torch.equal(y_ref, y_out), "normed output mismatch"
    print("  mhc_post_combine_norm_prefill_inplace(out=...): PASS (0-bit diff)")


if __name__ == '__main__':
    test_partition_subchunks()
    test_sub_forward_batch()
    test_mhc_out_parity()
    print("LAYER-MAJOR-PREFILL-CHECK PASS")
