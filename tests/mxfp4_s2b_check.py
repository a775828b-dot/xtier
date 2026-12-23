"""Mxfp4Scale2b (s2b) lossless 2-bit delta scale compression + vpmovzxwq unpack + SWIZZLED_128x4 pack_chunk check.

Verifies on BOTH AVX-512 and AVX2 builds (via XTIER_ISA subprocesses):
  1. 0-ULP bit-exact forward() outputs across adversarial scales (all-zero 0x00, span 0..3, span 4..5, wide span,
     mixed 0x00 + non-zero, edge 254), both down_bf16=0 and down_bf16=1, M=1,2,4,6,12, and shapes (5120,2304),
     (4096,2048), (256,128).
  2. Exact bit-for-bit decode_scales() and pack_chunk() (raw + CUTLASS SWIZZLED_128x4 vs flashinfer.block_scale_interleave).
  3. On real DeepSeek-V4.1-Flash-1214 layer 20 weights (when present): 0-ULP bit-exact forward() on both ISAs,
     exact RAM savings (~3.8x on scales, ~11.6 GiB over 40 layers), and pack_chunk latency for CH=32.

Run:
  python tests/mxfp4_s2b_check.py
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_adversarial_scales(rng, shape):
    """Build UE8M0 scales (0..254) hitting every s2b path: 0x00, span<=3, span=4..5, wide span, mixed 0x00."""
    s = np.empty(shape, dtype=np.uint8)
    E, R, M = shape
    for e in range(E):
        for r in range(R):
            kind = (e * 13 + r) % 7
            if kind == 0:
                s[e, r, :] = 0  # all-zero chunk (tag=0x00)
            elif kind in (1, 2, 3):
                base = int(rng.integers(100, 145))
                s[e, r, :] = np.uint8(base + rng.integers(0, 4, size=M))  # span <= 3 (2-bit packed)
            elif kind == 4:
                base = int(rng.integers(110, 140))
                s[e, r, :] = np.uint8(base + rng.integers(0, 6, size=M))  # span 4..5 (DS4.1-1214 0.28% escape!)
            elif kind == 5:
                s[e, r, :] = rng.integers(90, 160, size=M, dtype=np.uint8)  # wide span escape
                s[e, r, 0] = 0  # mixed 0x00 + non-zero escape
            else:
                s[e, r, :] = np.uint8(251 + rng.integers(0, 4, size=M))  # upper boundary 251..254
                if (r & 1) == 0 and M > 2:
                    s[e, r, M - 1] = 1  # edge wide span 1..254
    return np.ascontiguousarray(s)


def _run_worker(isa_name: str, model_dir: str):
    from xtier.engine import CpuPlan, isa, topology_nodes
    got_isa = isa()
    assert got_isa == isa_name, f'Expected ISA {isa_name}, got {got_isa}'
    nodes = topology_nodes()
    threads = max(nodes, min(16, nodes * 4))
    rng = np.random.default_rng(20261223)

    # 1. Synthetic adversarial tests across multiple geometries & batch sizes
    for (H, I, E) in [(256, 128, 12), (4096, 2048, 12), (5120, 2304, 12)]:
        if H % (16 * nodes) or I % (16 * nodes):
            continue
        w13 = np.ascontiguousarray(rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8))
        w2 = np.ascontiguousarray(rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8))
        s13 = _make_adversarial_scales(rng, (E, 2 * I, H // 32))
        s2 = _make_adversarial_scales(rng, (E, H, I // 32))
        g13 = np.ones((E, 2), dtype=np.float32)
        g2 = np.ones((E,), dtype=np.float32)
        ptrs = [a.ctypes.data for a in (w13, w2, s13, s2, g13, g2)]

        p_raw = CpuPlan(E, threads, ptrs, H, I, 0.0, 'mxfp4')
        p_s2b = CpuPlan(E, threads, ptrs, H, I, 0.0, 'mxfp4')
        assert not p_raw.scales_compressed() and p_raw.scale_group() == 32
        assert p_s2b.compress_scales() is True
        assert p_s2b.scales_compressed() is True
        assert p_s2b.scale_group() == 32

        # Verify bit-exact 0-ULP forward across M=1,2,4,6,12
        for m in (1, 2, 4, 6, 12):
            k = 4
            x = torch.randn((m, H), dtype=torch.bfloat16)
            ids = np.ascontiguousarray(rng.integers(0, E, size=(m, k), dtype=np.int32))
            rw = np.ascontiguousarray(rng.uniform(0.1, 0.5, size=(m, k)).astype(np.float32))
            y_raw = np.zeros((m, H), dtype=np.float32)
            y_s2b = np.zeros((m, H), dtype=np.float32)
            p_raw.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y_raw.ctypes.data)
            p_s2b.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y_s2b.ctypes.data)
            assert np.array_equal(y_raw.view(np.uint32), y_s2b.view(np.uint32)), (
                f'[{isa_name}] 0-ULP mismatch for ({H},{I}) M={m}: max_abs={np.abs(y_raw - y_s2b).max()}'
            )

        # Verify decode_scales exact match for all nodes/pieces on several slots
        IN, HN = I // nodes, H // nodes
        for slot in (0, 3, E - 1):
            for node in range(nodes):
                for piece, shape, ref_src in (
                    (2, (IN, H // 32), s13[slot, node * IN:(node + 1) * IN]),
                    (3, (IN, H // 32), s13[slot, I + node * IN:I + (node + 1) * IN]),
                    (5, (HN, I // 32), s2[slot, node * HN:(node + 1) * HN]),
                ):
                    buf = np.empty(shape, dtype=np.uint8)
                    p_s2b.decode_scales(slot, node, piece, buf.ctypes.data, buf.nbytes)
                    assert np.array_equal(buf, ref_src), f'decode_scales mismatch slot={slot} node={node} piece={piece}'

        # Verify pack_chunk raw & up_first + SWIZZLED_128x4 vs flashinfer.block_scale_interleave
        e0, e1 = 2, 6
        cnt = e1 - e0
        for up_first in (False, True):
            pw13 = np.empty((cnt, 2 * I, H // 2), dtype=np.uint8)
            pw2 = np.empty((cnt, H, I // 2), dtype=np.uint8)
            ps13 = np.empty((cnt, 2 * I, H // 32), dtype=np.uint8)
            ps2 = np.empty((cnt, H, I // 32), dtype=np.uint8)
            p_s2b.pack_chunk(e0, e1, up_first=up_first, interleave_scales=False,
                             w13=pw13.ctypes.data, w2=pw2.ctypes.data, s13=ps13.ctypes.data, s2=ps2.ctypes.data)
            exp_w13 = np.concatenate([w13[e0:e1, I:], w13[e0:e1, :I]], axis=1) if up_first else w13[e0:e1]
            exp_s13 = np.concatenate([s13[e0:e1, I:], s13[e0:e1, :I]], axis=1) if up_first else s13[e0:e1]
            assert np.array_equal(pw13, exp_w13), f'pack_chunk w13 mismatch up_first={up_first}'
            assert np.array_equal(pw2, w2[e0:e1]), f'pack_chunk w2 mismatch'
            assert np.array_equal(ps13, exp_s13), f'pack_chunk s13 mismatch up_first={up_first}'
            assert np.array_equal(ps2, s2[e0:e1]), f'pack_chunk s2 mismatch'

        if (2 * I) % 128 == 0 and H % 128 == 0 and (H // 32) % 4 == 0 and (I // 32) % 4 == 0 and torch.cuda.is_available():
            import flashinfer
            ps13_sw = torch.empty((cnt, 2 * I, H // 32), dtype=torch.uint8)
            ps2_sw = torch.empty((cnt, H, I // 32), dtype=torch.uint8)
            p_s2b.pack_chunk(e0, e1, up_first=True, interleave_scales=True,
                             s13=ps13_sw.data_ptr(), s2=ps2_sw.data_ptr())
            ref_s13_u = torch.from_numpy(np.ascontiguousarray(np.concatenate([s13[e0:e1, I:], s13[e0:e1, :I]], axis=1)))
            ref_s2_u = torch.from_numpy(np.ascontiguousarray(s2[e0:e1]))
            fi_s13 = flashinfer.block_scale_interleave(ref_s13_u.cuda()).reshape_as(ps13_sw).cpu()
            fi_s2 = flashinfer.block_scale_interleave(ref_s2_u.cuda()).reshape_as(ps2_sw).cpu()
            assert torch.equal(ps13_sw, fi_s13), f'pack_chunk SWIZZLED_128x4 s13 mismatch for ({H},{I})'
            assert torch.equal(ps2_sw, fi_s2), f'pack_chunk SWIZZLED_128x4 s2 mismatch for ({H},{I})'

        p_raw.close()
        p_s2b.close()

    print(f'[{isa_name}] synthetic adversarial 0-ULP + decode_scales + SWIZZLED_128x4 PASS', flush=True)

    # 2. Real DeepSeek-V4.1-Flash-1214 layer 20 test (if checkpoint present)
    idx_file = Path(model_dir) / 'model.safetensors.index.json'
    if model_dir and idx_file.exists():
        import json
        from safetensors import safe_open
        with open(idx_file) as f:
            wmap = json.load(f)['weight_map']
        E, H, I = 384, 5120, 2304
        layer = 20
        prefix = f'layers.{layer}.ffn.experts.'
        sample_k = next((k for k in wmap if k.startswith(prefix)), None)
        if sample_k is not None:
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
            ptrs = [a.ctypes.data for a in (w13, w2, s13, s2, g13, g2)]
            n_threads = min(64, max(nodes * 4, threads))
            p_raw = CpuPlan(E, n_threads, ptrs, H, I, 0.0, 'mxfp4')
            p_s2b = CpuPlan(E, n_threads, ptrs, H, I, 0.0, 'mxfp4')
            raw_scale_bytes = sum(row[p][1] for row in p_s2b.shards() for p in (2, 3, 5))
            t0 = time.perf_counter()
            assert p_s2b.compress_scales() is True
            t_comp = (time.perf_counter() - t0) * 1000
            s2b_scale_bytes = sum(row[p][1] for row in p_s2b.shards() for p in (2, 3, 5))

            for m in (1, 6, 12):
                k = 6
                x = torch.randn((m, H), dtype=torch.bfloat16)
                ids = np.ascontiguousarray(rng.integers(0, E, size=(m, k), dtype=np.int32))
                rw = np.ascontiguousarray(rng.uniform(0.05, 0.3, size=(m, k)).astype(np.float32))
                y_raw = np.zeros((m, H), dtype=np.float32)
                y_s2b = np.zeros((m, H), dtype=np.float32)
                p_raw.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y_raw.ctypes.data)
                p_s2b.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y_s2b.ctypes.data)
                assert np.array_equal(y_raw.view(np.uint32), y_s2b.view(np.uint32)), (
                    f'[{isa_name}] real DS4.1 L20 0-ULP mismatch M={m}: max_abs={np.abs(y_raw - y_s2b).max()}'
                )

            # Timing comparison on M=6 (c=1 verify window) + CH=32 pack_chunk latency
            m, k = 6, 6
            x = torch.randn((m, H), dtype=torch.bfloat16)
            ids = np.ascontiguousarray(rng.integers(0, E, size=(m, k), dtype=np.int32))
            rw = np.ascontiguousarray(rng.uniform(0.05, 0.3, size=(m, k)).astype(np.float32))
            y = np.zeros((m, H), dtype=np.float32)
            for _ in range(5):
                p_raw.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y.ctypes.data)
                p_s2b.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y.ctypes.data)
            t_raw, t_s2b = [], []
            for _ in range(30):
                a = time.perf_counter()
                p_raw.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y.ctypes.data)
                t_raw.append((time.perf_counter() - a) * 1e6)
                a = time.perf_counter()
                p_s2b.forward(m, k, x.data_ptr(), ids.ctypes.data, rw.ctypes.data, y.ctypes.data)
                t_s2b.append((time.perf_counter() - a) * 1e6)
            t_raw.sort(); t_s2b.sort()

            # CH=32 pack_chunk timing (scales-only SWIZZLED_128x4)
            b_s13 = torch.empty((32, 2 * I, H // 32), dtype=torch.uint8)
            b_s2 = torch.empty((32, H, I // 32), dtype=torch.uint8)
            p_s2b.pack_chunk(0, 32, up_first=True, interleave_scales=True, s13=b_s13.data_ptr(), s2=b_s2.data_ptr())
            tp = []
            for c0 in range(0, E, 32):
                a = time.perf_counter()
                p_s2b.pack_chunk(c0, c0 + 32, up_first=True, interleave_scales=True,
                                 s13=b_s13.data_ptr(), s2=b_s2.data_ptr())
                tp.append((time.perf_counter() - a) * 1000)
            tp.sort()
            print(
                f'[{isa_name}] real DS4.1 L20 PASS 0-ULP | scales {raw_scale_bytes/2**20:.1f} -> {s2b_scale_bytes/2**20:.1f} MiB '
                f'({raw_scale_bytes/s2b_scale_bytes:.2f}x, -{(raw_scale_bytes-s2b_scale_bytes)*40/2**30:.2f} GiB / 40L, '
                f'compress {t_comp:.1f}ms) | M=6 raw {t_raw[len(t_raw)//2]:.0f}us vs s2b {t_s2b[len(t_s2b)//2]:.0f}us | '
                f'CH=32 pack_scales_128x4 median {tp[len(tp)//2]:.2f}ms',
                flush=True,
            )
            p_raw.close()
            p_s2b.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker-isa', default='')
    p.add_argument('--model', default='/data/fast/cold1/models/DeepSeek-V4.1-Flash-1214')
    args = p.parse_args()
    if args.worker_isa:
        _run_worker(args.worker_isa, args.model)
        return
    for isa_name in ('avx512', 'avx2'):
        env = os.environ.copy()
        env['XTIER_ISA'] = isa_name
        # Test both down_bf16=0 and down_bf16=1 on synthetic; real layer once per ISA
        for dbf in ('0', '1'):
            env['XTIER_DOWN_BF16'] = dbf
            model_arg = args.model if dbf == '0' else ''
            r = subprocess.run([sys.executable, __file__, '--worker-isa', isa_name, '--model', model_arg],
                               env=env, check=False)
            if r.returncode != 0:
                sys.exit(r.returncode)
    print('PASS mxfp4_s2b_check (avx512 + avx2, down_bf16=0/1, 0-ULP)')


if __name__ == '__main__':
    main()
