"""Round-trip check for the block-FP8 -> MXFP8 CPU-engine adapter (xtier/backend/formats.py).

No checkpoint needed: builds a small fake Fp8MoEMethod layer with E4M3 weights and a
per-128x128-block reciprocal FP32 scale (what SGLang loads for GLM-5.3 Flash), then
checks Fp8BlockExperts.engine_inputs() gives the engine its MXFP8 inputs (E4M3 bytes
with UE8M0 scales) and that dequantizing them back stays within the documented
requantization error.

    python tests/fp8block_check.py
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from xtier.backend import formats


def fake_layer(E=2, R=256, C=128, block=128, seed=0):
    torch.manual_seed(seed)
    f = torch.float32
    # byte representation of E4M3 weights; keep magnitudes well inside 448
    w = (torch.rand(E, R, C) * 30 - 15).to(torch.float8_e4m3fn)
    # one reciprocal scale per block, as SGLang's *_weight_scale_inv stores it
    sr, sc = R // block, C // block
    scale = (torch.rand(E, sr, sc) * 0.05 + 0.01)  # ~0.01..0.06
    return (types.SimpleNamespace(data=w.view(torch.uint8)),
            types.SimpleNamespace(data=scale.contiguous()))


def dequant_bytes(wbytes, scale):
    w = wbytes.view(torch.float8_e4m3fn).float()
    E, R, C = w.shape
    sr, sc = scale.shape[-2], scale.shape[-1]
    bn, bk = R // sr, C // sc
    out = torch.empty_like(w)
    for i in range(sr):
        for j in range(sc):
            out[:, i * bn:(i + 1) * bn, j * bk:(j + 1) * bk] = (
                w[:, i * bn:(i + 1) * bn, j * bk:(j + 1) * bk] * scale[:, i, j].reshape(-1, 1, 1))
    return out


w13, s13 = fake_layer()
w2, s2 = fake_layer(R=128, C=256, seed=1)
layer = types.SimpleNamespace(w13_weight=w13, w13_weight_scale_inv=s13,
                              w2_weight=w2, w2_weight_scale_inv=s2)

fmt = formats.Fp8BlockExperts()
assert fmt.name == 'mxfp8'
q13, q2, s13o, s2o, g13, g2 = fmt.engine_inputs(layer, up_first=False)

# output contract: E4M3 bytes, UE8M0 scales (powers of two), unit global scales
assert q13.dtype == torch.uint8 and q2.dtype == torch.uint8
assert s13o.dtype == torch.uint8 and s2o.dtype == torch.uint8
# UE8M0 byte = exponent field of float32 2^e, i.e. e+127; 0 would be an invalid scale
assert torch.all(s13o > 0) and torch.all(s2o > 0)
assert torch.all(g13 == 1) and torch.all(g2 == 1)
assert q13.shape == w13.data.shape and q2.shape == w2.data.shape  # bytes keep the weight layout

# numerical round-trip: dequant engine output ~ original dequantized weights
def dequant_mxfp8(q, s, group=32):
    e = (s.to(torch.float32) - 127).reshape(*s.shape[:-1], -1, 1).expand(*s.shape[:-1], -1, group).flatten(-2)
    return q.view(torch.float8_e4m3fn).float() * torch.exp2(e)
orig13 = formats._dequant_fp8_blocks(w13.data, s13.data)
got13 = dequant_mxfp8(q13, s13o)
err = ((got13 - orig13).abs() / orig13.abs().clamp_min(1e-6)).mean().item()
assert err < 0.10, err
print(f'mxfp8 round-trip mean relative error {err:.3%} (< 10%)')

# detect(): a plain Fp8MoEMethod (non-fp4) must pick this format
class Fp8MoEMethod:
    is_fp4_expert = False
assert isinstance(formats.detect(Fp8MoEMethod()), formats.Fp8BlockExperts)
print('detect(Fp8MoEMethod) -> Fp8BlockExperts')
print('FP8BLOCK-CHECK PASS')
