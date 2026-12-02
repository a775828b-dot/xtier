"""CUDA Graph scratch & staging poisoning regression check across alternating batch/width shapes.

Before every replay of each captured CUDA graph (covering m=1..16 single-tile and m=17..24 weight-reuse 2x16 kernels,
partial CPU+GPU mailbox residency and full GPU residency, NVFP4 and MXFP4, plus GraphLookup NVMe row-table graphs),
every shared scratch and staging buffer is poisoned with qNaN / 0x7f7f7f7f / 0xdeadbeef to catch cross-graph stale
reads or unmasked tail leaks. Requires a CUDA GPU; needs no model checkpoint.
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('XTIER_CACHE_ADAPT', '0')
os.environ.setdefault('XTIER_PREFILL_PIN', '0')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from xtier.backend.prefill import Prefill  # noqa: E402
from xtier.cache import pool as pool_mod  # noqa: E402
from xtier.cache.pool import LayerPool  # noqa: E402
from xtier.engine import CpuPlan, Mailbox  # noqa: E402
from xtier.tables import RowStore, Segment  # noqa: E402
from xtier.tables.lookup import GraphLookup  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        print(f'FAIL: {msg}', file=sys.stderr)
        sys.exit(1)


def _poison_pool_scratch(H: int, I: int) -> None:
    sc = pool_mod._shared.get((H, I))
    if not sc:
        return
    for t in sc.values():
        if t.is_floating_point():
            t.fill_(float('nan'))
        elif t.dtype == torch.int16:
            t.fill_(0x7FC0)  # BF16 qNaN bit pattern
        else:
            t.fill_(0x7F7F7F7F)


def test_moe_graph_scratch_poison():
    dev = torch.device('cuda', 0)
    g = torch.Generator(device='cpu').manual_seed(20261202)
    shapes_m = (1, 4, 6, 16, 17, 24)  # spans single-tile (<=16) and weight-reuse 2x16 (17..24)

    for label, H, I, fmt, limit in (
        ('nvfp4', 2560, 640, 'nvfp4', 0.0),
        ('mxfp4', 2560, 768, 'mxfp4', 10.0),
    ):
        E, K, slots = 16, 6, 8
        G = 32 if fmt == 'mxfp4' else 16
        lo_s, hi_s = (118, 127) if fmt == 'mxfp4' else (0x28, 0x44)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
        s13 = torch.randint(lo_s, hi_s, (E, 2 * I, H // G), dtype=torch.uint8, generator=g)
        s2 = torch.randint(lo_s, hi_s, (E, H, I // G), dtype=torch.uint8, generator=g)
        g13 = torch.rand((E, 2), dtype=torch.float32, generator=g) * 0.02 + 0.01
        g2 = torch.rand((E,), dtype=torch.float32, generator=g) * 0.02 + 0.01
        ptrs = [t.data_ptr() for t in (w13, w2, s13, s2, g13, g2)]

        plan = CpuPlan(E, 8, ptrs, hidden=H, inter=I, swiglu_limit=limit, scale_format=fmt)
        plan.pool = None
        prefill = Prefill(E, ptrs, native=plan, hidden=H, inter=I, swiglu_limit=limit)
        del w13, w2, s13, s2, g13, g2, ptrs
        box = Mailbox(plan)
        partial = LayerPool(prefill, slots, plan, box, 0)
        full = LayerPool(prefill, E, plan, box, 1)
        init_stream = torch.cuda.Stream(device=dev)
        partial.fill(list(range(0, E, 2))[:slots], init_stream)
        full.fill([], init_stream)
        torch.cuda.synchronize()

        cap_stream = torch.cuda.Stream(device=dev)
        for mode_name, lp in (('partial', partial), ('full', full)):
            captured = {}
            refs = {}
            for m in shapes_m:
                x = torch.randn((m, H), generator=g).to(torch.bfloat16).to(dev)
                ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(m)]).to(torch.int32).to(dev)
                rw = torch.softmax(torch.randn((m, K), generator=g), dim=-1).to(torch.float32).to(dev)
                out = torch.empty((m, H), dtype=torch.float32, device=dev)

                lp.decode(torch.cuda.current_stream().cuda_stream, m, K, x.data_ptr(), ids.data_ptr(),
                          rw.data_ptr(), out.data_ptr())
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.stream(cap_stream):
                    lp.decode(torch.cuda.current_stream().cuda_stream, m, K, x.data_ptr(), ids.data_ptr(),
                              rw.data_ptr(), out.data_ptr())
                    torch.cuda.synchronize()
                    refs[m] = out.clone()
                    with torch.cuda.graph(gr, stream=cap_stream):
                        lp.decode(torch.cuda.current_stream().cuda_stream, m, K, x.data_ptr(), ids.data_ptr(),
                                  rw.data_ptr(), out.data_ptr())
                captured[m] = (gr, x, ids, rw, out)

            # Replay in adversarial alternating order with full scratch poisoning before EVERY replay
            order = (24, 1, 17, 6, 16, 4, 24, 1, 6, 17)
            for m in order:
                gr, x, ids, rw, out = captured[m]
                _poison_pool_scratch(H, I)
                out.fill_(float('nan'))
                torch.cuda.synchronize()
                gr.replay()
                torch.cuda.synchronize()
                _check(bool(torch.isfinite(out).all()), f'{label}/{mode_name} m={m}: NaN/Inf leaked after scratch poison')
                _check(torch.equal(out, refs[m]), f'{label}/{mode_name} m={m}: output changed after scratch poison')
            del captured
        box.close()
        plan.close()


def test_row_lookup_graph_poison():
    dev = torch.device('cuda', 0)
    base_dir = os.environ.get('XTIER_TEST_KV_DIR', '/data/fast/cold1/xtier-kv')
    if not os.path.isdir(base_dir):
        base_dir = tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix='graph-poison-rows-', dir=base_dir) as tmp:
        path = Path(tmp) / 'rows.bin'
        n_rows, rb, sb = 4096, 256, 8
        rng = np.random.default_rng(20261202)
        w_ref = rng.integers(0, 256, size=(n_rows, rb), dtype=np.uint8)
        s_ref = rng.integers(0, 256, size=(n_rows, sb), dtype=np.uint8)
        s_off = n_rows * rb
        total = ((s_off + n_rows * sb + 4095) // 4096) * 4096
        buf = np.zeros(total, dtype=np.uint8)
        buf[:s_off] = w_ref.reshape(-1)
        buf[s_off:s_off + n_rows * sb] = s_ref.reshape(-1)
        path.write_bytes(buf.tobytes())

        store = RowStore([Segment(path=path, rows=n_rows, weight_offset=0, scale_offset=s_off)], rb, sb, 2 << 20)
        try:
            gl = GraphLookup(store)
            gl.warm(512, dev)
            graphs = {}
            for m in (1, 16):
                ids = torch.randint(0, n_rows, (m, 24), dtype=torch.int64, device=dev)
                w0, s0, _ = gl.fetch(ids)
                torch.cuda.synchronize()
                ref_w, ref_s = w0.clone(), s0.clone()
                gr, gs_stream = torch.cuda.CUDAGraph(), torch.cuda.Stream(device=dev)
                with torch.cuda.stream(gs_stream):
                    gl.fetch(ids)
                    torch.cuda.synchronize()
                    with torch.cuda.graph(gr, stream=gs_stream):
                        gw, gs, _ = gl.fetch(ids)
                graphs[m] = (gr, ids, gw, gs, ref_w, ref_s)

            for m in (16, 1, 16, 1):
                for st_tuple in gl._staging.values():
                    st_tuple[0].fill_(-0x21524111)
                    st_tuple[1].fill_(0xFF)
                    st_tuple[2].fill_(0xFF)
                    st_tuple[3].fill_(0xEE)
                    st_tuple[4].fill_(0xEE)
                gr, ids, gw, gs, ref_w, ref_s = graphs[m]
                torch.cuda.synchronize()
                gr.replay()
                torch.cuda.synchronize()
                _check(torch.equal(gw, ref_w) and torch.equal(gs, ref_s),
                       f'GraphLookup m={m} corrupted by staging poison')
            del graphs
        finally:
            store.close()


if __name__ == '__main__':
    test_moe_graph_scratch_poison()
    test_row_lookup_graph_poison()
    print('GRAPH-POISON-CHECK PASS')
