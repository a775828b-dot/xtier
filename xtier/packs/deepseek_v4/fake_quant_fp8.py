"""DeepSeek V4.1's FP4 fake quantization of compressed KV below SM89 (RTX 30 series): the E4M3 rounding of its block
scales in software.

SGLang's fused RoPE tail and FP4 round trip of the ratio-1/2 latents (fp4_rope_fake_quant.rope_tail_fake_quant_fp4_row
-> fp4_compressed_kv.fp4_quant_blocks) rounds each 16-value block's scale to FP8 E4M3 with float8e4nv conversions,
which Triton has not below SM89. Here that block-quant helper is rebuilt from SGLang's source with the round trip as
xtier.arch.e4m3_bits then e4m3_f32 (bit for bit the hardware conversions: tests/fp8_encode_check.py,
tests/fp8_decode_check.py); on the first call of the launcher (a hook registered below SM89 only) both modules'
bindings and the row JIT wrapper are refreshed so the kernel compiles with it. The rest stays SGLang's.
"""
import importlib
import inspect
import linecache

import triton

MODULE = 'sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant'
ROW = 'rope_tail_fake_quant_fp4_row'
BLOCKS_MODULE = 'sglang.kernels.ops.quantization.fp4_compressed_kv'
BLOCKS = 'fp4_quant_blocks'
LAUNCHER = f'{MODULE}.rope_tail_fake_quant_fp4'
ROUND = 'scale = scale.to(tl.float8e4nv).to(tl.float32)'
_done = []


def _rebuild():
    from xtier.arch import e4m3_bits, e4m3_f32
    module = importlib.import_module(MODULE)
    blocks_module = importlib.import_module(BLOCKS_MODULE)
    src = inspect.getsource(getattr(blocks_module, BLOCKS).fn)
    if src.count(ROUND) != 1:
        raise RuntimeError(f'xtier: {BLOCKS_MODULE}.{BLOCKS}: expected one E4M3 rounding of the block scales')
    src = src.replace(ROUND, 'scale = _xtier_e4m3_f32(_xtier_e4m3_bits(scale))')
    filename = f'<xtier fake_quant_fp8: {BLOCKS}>'
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    namespace = dict(vars(blocks_module), _xtier_e4m3_bits=e4m3_bits, _xtier_e4m3_f32=e4m3_f32)
    exec(compile(src, filename, 'exec'), namespace)
    rebuilt = namespace[BLOCKS]
    setattr(blocks_module, BLOCKS, rebuilt)
    setattr(module, BLOCKS, rebuilt)
    setattr(module, ROW, triton.jit(getattr(module, ROW).fn))


def launcher(original, *args, **kwargs):
    """AROUND hook of rope_tail_fake_quant_fp4."""
    if not _done:
        _rebuild()
        _done.append(True)
    return original(*args, **kwargs)
