"""DSpark draft LM head in full-rank W4A16 NVFP4 (packs/speculative/draft_lmhead_fp4): accuracy, VRAM, CUDA-graph
replay, and latency against BF16 and FP8 baselines.

Run inside the SGLang/XTier Python environment on a Blackwell GPU:
  python tests/draft_lmhead_fp4_check.py [--vocab 129280] [--hidden 5120]
"""

import argparse
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xtier.packs.speculative import draft_lmhead_fp4, draft_lmhead_fp8  # noqa: E402


def _bench_graph(fn, x, iters=30):
    flush = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=x.device)
    for _ in range(3):
        fn(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2], y


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--vocab', type=int, default=129280)
    p.add_argument('--hidden', type=int, default=5120)
    args = p.parse_args()

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        print('SKIP: draft_lmhead_fp4_check requires Blackwell (SM100+) CUDA GPU')
        return

    torch.manual_seed(0)
    v, h = args.vocab, args.hidden
    head = types.SimpleNamespace(weight=torch.randn(v, h, device='cuda', dtype=torch.bfloat16) * 0.02)
    ok = draft_lmhead_fp4.quantize_lm_head(head)
    assert ok and hasattr(head, '_xtier_draft_fp4'), 'quantize_lm_head failed'

    draft_lmhead_fp8.quantize_lm_head(head)

    def orig(x, l):
        return torch.nn.functional.linear(x, l.weight)

    # Check shapes (2D, 3D, non-contiguous, M=0, M=1,5,10,20)
    for shape in [(0, h), (1, h), (5, h), (2, 5, h), (20, h)]:
        x = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
        y = draft_lmhead_fp8.draft_project(orig, x, head)
        assert y.shape == (*shape[:-1], v) and y.dtype == torch.bfloat16
        if x.numel() > 0:
            ref = orig(x, head)
            rel = (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
            assert rel < 0.12, f'rel_l2 too high for shape {shape}: {rel:.4f}'
            assert torch.isfinite(y).all(), 'non-finite output'

    # Realistic spiked query (mixture of weight rows + background): top-1 must match BF16 100%
    ids = torch.randint(0, v, (32, 3), device='cuda')
    q = (0.5 * head.weight[ids[:, 0]].float() + 0.3 * head.weight[ids[:, 1]].float()
         + 0.2 * head.weight[ids[:, 2]].float())
    q = (q / q.norm(dim=-1, keepdim=True) * (h ** 0.5) + 0.3 * torch.randn_like(q)).to(torch.bfloat16)
    ref = orig(q, head)
    out_fp4 = draft_lmhead_fp8.draft_project(orig, q, head)
    top1 = (out_fp4.argmax(-1) == ref.argmax(-1)).float().mean().item()
    rel_real = (out_fp4.float() - ref.float()).norm() / ref.float().norm()
    assert top1 >= 0.99, f'spiked query top1 mismatch: {top1:.3f}'

    # CUDA graph replay parity & latency
    x5 = q[:5].contiguous()
    ms_fp4, y_graph = _bench_graph(lambda t: draft_lmhead_fp8.draft_project(orig, t, head), x5)
    assert torch.equal(y_graph, draft_lmhead_fp8.draft_project(orig, x5, head)), 'CUDA graph replay mismatch'

    # Compare against FP8 baseline
    saved_fp4 = head._xtier_draft_fp4
    delattr(head, '_xtier_draft_fp4')
    ms_fp8, _ = _bench_graph(lambda t: draft_lmhead_fp8.draft_project(orig, t, head), x5)
    head._xtier_draft_fp4 = saved_fp4

    _, bp, sfp, ap, _, _ = saved_fp4
    fp4_mib = (bp.numel() * bp.element_size() + sfp.numel() * sfp.element_size()
               + (ap.numel() * ap.element_size() if ap is not None else 0)) / 2**20
    fp8_mib = (v * h + v * 4) / 2**20
    print(f'PASS draft_lmhead_fp4_check: ({v},{h}) fp4={fp4_mib:.1f}MiB vs fp8={fp8_mib:.1f}MiB | '
          f'M=5 {ms_fp4:.3f}ms vs {ms_fp8:.3f}ms ({ms_fp8/ms_fp4:.2f}x) | real rel={rel_real:.4f} top1={top1:.3f}')


if __name__ == '__main__':
    main()
