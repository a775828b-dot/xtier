"""Regression tests for cold-store cross-process locking, format/CRC validation, single-NUMA 4-drive striping, and
XTIER_SPLIT_NODES topology alignment.

  python tests/cold_safety_check.py [DIR]

DIR must support O_DIRECT (defaults to /data/fast/cold1 if present, else /tmp).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

base_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else (Path('/data/fast/cold1') if Path('/data/fast/cold1').is_dir() else Path('/tmp'))
work = Path(tempfile.mkdtemp(prefix='xtier-cold-safety-', dir=str(base_arg)))
bad = 0


def check(name, ok, detail=''):
    global bad
    print(f'{name}: {"ok" if ok else "FAIL"} {detail}'.rstrip(), flush=True)
    bad += not ok


def run_child(code, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    env['PYTHONPATH'] = str(ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    r = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT), env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f'  child stderr:\n{r.stderr[-1200:]}', flush=True)
        print(f'  child stdout:\n{r.stdout[-1200:]}', flush=True)
    return r


try:
    # --- Suite 1: Single-NUMA (XTIER_NODES=0, nodes=1) 4-drive striping with auto units=4 + fast-load + CPU miss + PrefillCold unpinned ---
    d4 = [work / f'u4_d{i}' for i in range(4)]
    src1 = work / 'model1'
    src1.mkdir()
    (src1 / 'model.safetensors').write_bytes(b'dummy-checkpoint-v1')
    code_u4 = f"""
import json, os, torch
from pathlib import Path
from xtier.backend import prefill as bp
from xtier.cache import cold
from xtier.engine import CpuPlan, topology_nodes

assert topology_nodes() == 1, f'expected 1 node, got {{topology_nodes()}}'
E, H, I, K, THREADS = 16, 2560, 640, 4, 4
g = torch.Generator().manual_seed(7)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
s13 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, dtype=torch.uint8)
g13 = torch.ones((E, 2), dtype=torch.float32)
g2 = torch.ones((E,), dtype=torch.float32)
inputs = (w13, w2, s13, s2, g13, g2)
ptrs_full = [t.data_ptr() for t in inputs]
ptrs_empty = [None, None, None, None, g13.data_ptr(), g2.data_ptr()]

# Reference full-RAM CPU plan
ref_plan = CpuPlan(E, THREADS, ptrs_full, H, I, scale_format='mxfp4')
x = (torch.randn(8, H, generator=g) * 0.02).bfloat16()
ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(8)]).int()
rw = torch.softmax(torch.randn(8, K, generator=g), -1)
ref_y = torch.empty((8, H), dtype=torch.float32)
ref_plan.forward(8, K, x.data_ptr(), ids.data_ptr(), rw.data_ptr(), ref_y.data_ptr())

# Attach cold store across 4 drives with NO XTIER_COLD_UNITS set (auto -> 4)
lp = cold.LayerPlan(0, E, 0)
plan = CpuPlan(E, THREADS, ptrs_full, H, I, scale_format='mxfp4', resident=lp.resident)
pc = cold.attach(plan, lp, inputs, 'mxfp4')
assert os.environ.get('XTIER_COLD_UNITS') == '4', os.environ.get('XTIER_COLD_UNITS')

# Verify 4-drive balance (~25% each) and contiguous reconstruction of node parts
st = cold.store(cold._key(E, H, I, 'mxfp4', 1))
sizes = [p.stat().st_size for p in st.paths]
tot = sum(sizes)
assert all(0.20 <= sz / tot <= 0.30 for sz in sizes), sizes

# Verify CPU cold miss decoding (triggers C++ ensure_resident U==4):
# 1st call has cold_overlap two-pass summation (within 1 fp32 ULP); 2nd call (now in RAM from 4 drives) is bitwise exact!
cold_ids = torch.tensor([[lp.stored[-1], lp.stored[-2], lp.resident[0], lp.resident[1]]], dtype=torch.int32)
cold_rw = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)
ref_y1 = torch.empty((1, H), dtype=torch.float32)
cold_y1 = torch.empty((1, H), dtype=torch.float32)
cold_y1_hit = torch.empty((1, H), dtype=torch.float32)
ref_plan.forward(1, K, x[:1].data_ptr(), cold_ids.data_ptr(), cold_rw.data_ptr(), ref_y1.data_ptr())
plan.forward(1, K, x[:1].data_ptr(), cold_ids.data_ptr(), cold_rw.data_ptr(), cold_y1.data_ptr())
assert (cold_y1 - ref_y1).abs().max().item() < 1e-3, f'cold U=4 miss mismatch: {{(cold_y1 - ref_y1).abs().max().item()}}'
plan.forward(1, K, x[:1].data_ptr(), cold_ids.data_ptr(), cold_rw.data_ptr(), cold_y1_hit.data_ptr())
assert torch.equal(cold_y1_hit, ref_y1), f'cold U=4 post-load bitwise mismatch: {{(cold_y1_hit - ref_y1).abs().max().item()}}'
cold_y = torch.empty((8, H), dtype=torch.float32)
plan.forward(8, K, x.data_ptr(), ids.data_ptr(), rw.data_ptr(), cold_y.data_ptr())
assert (cold_y - ref_y).abs().max().item() < 1e-3, f'cold U=4 multi-pass mismatch: {{(cold_y - ref_y).abs().max().item()}}'

# Verify contiguous unit concatenation matches node part (cold_punch invariant)
sizes_p, part_b, _ = cold._layout(H, I, 1, 'mxfp4')
units = cold._unit_pieces(sizes_p, 4)
concat_ranges = [(p, o, b) for u in units for p, o, b in u]
cur_p, cur_o = 0, 0
for p_i, o_i, b_i in concat_ranges:
    assert p_i == cur_p and o_i == cur_o, (p_i, o_i, cur_p, cur_o)
    cur_o += b_i
    if cur_o == sizes_p[cur_p]:
        cur_p += 1
        cur_o = 0
assert cur_p == 6 and cur_o == 0

# Verify loadable() + attach_loaded() fast-load path
lp2 = cold.LayerPlan(0, E, 0)
assert cold.loadable(lp2, H, I, 'mxfp4', THREADS), 'loadable() returned False on valid U=4 store'
plan2 = CpuPlan(E, THREADS, ptrs_empty, H, I, scale_format='mxfp4', resident=lp2.resident)
from xtier.backend import direct
cold.attach_loaded(plan2, lp2, 'mxfp4')
direct.finish()
fast_y1 = torch.empty((1, H), dtype=torch.float32)
fast_y1_hit = torch.empty((1, H), dtype=torch.float32)
plan2.forward(1, K, x[:1].data_ptr(), cold_ids.data_ptr(), cold_rw.data_ptr(), fast_y1.data_ptr())
assert (fast_y1 - ref_y1).abs().max().item() < 1e-3, 'fast-load U=4 miss output mismatch'
plan2.forward(1, K, x[:1].data_ptr(), cold_ids.data_ptr(), cold_rw.data_ptr(), fast_y1_hit.data_ptr())
assert torch.equal(fast_y1_hit, ref_y1), 'fast-load U=4 post-load bitwise mismatch'
fast_y = torch.empty((8, H), dtype=torch.float32)
plan2.forward(8, K, x.data_ptr(), ids.data_ptr(), rw.data_ptr(), fast_y.data_ptr())
assert (fast_y - ref_y).abs().max().item() < 1e-3, 'fast-load U=4 multi-pass output mismatch'

# Verify PrefillCold works with XTIER_PREFILL_PIN=0 (unpinned staging + bounce buffer)
if torch.cuda.is_available():
    os.environ['XTIER_PREFILL_PIN'] = '0'
    bp._reset_pin_state()
    pf = bp.Prefill(E, ptrs_empty, native=plan, hidden=H, inter=I, scale_format='mxfp4')
    pf.cold = pc
    x_d, ids_d, rw_d = x.cuda(), ids.cuda(), rw.cuda()
    out_gpu = torch.empty((8, H), dtype=torch.bfloat16, device='cuda')
    pf.run(x_d.data_ptr(), out_gpu.data_ptr(), ids_d.data_ptr(), rw_d.data_ptr(),
           8, K, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    assert not pf.registered and not pc.is_pinned()
    assert torch.isfinite(out_gpu).all()
    pf.close()

print('U4_SINGLE_NUMA_OK', sizes)
"""
    r1 = run_child(code_u4, {
        'XTIER_NODES': '0',
        'XTIER_COLD': '1',
        'XTIER_FAST_LOAD': '1',
        'XTIER_COLD_FRACTION': '0.5',
        'XTIER_COLD_PATHS': ':'.join(str(p) for p in d4),
        'XTIER_COLD_SOURCE': str(src1),
        'XTIER_COLD_UNITS': '',
    })
    check('single-NUMA 4-drive auto U=4 + fast-load + unpinned PrefillCold',
          r1.returncode == 0 and 'U4_SINGLE_NUMA_OK' in r1.stdout, r1.stdout.strip().splitlines()[-1] if r1.stdout else '')

    # --- Suite 2: XTIER_SPLIT_NODES=4 alignment between _nodes() and plan.nodes() ---
    dsplit = [work / f'sp_d{i}' for i in range(4)]
    code_split = """
import torch
from xtier.cache import cold
from xtier.engine import CpuPlan, topology_nodes

assert topology_nodes() == 4, topology_nodes()
assert cold._nodes(8) == 4, cold._nodes(8)
E, H, I, THREADS = 16, 2560, 640, 8
g = torch.Generator().manual_seed(11)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
s13 = torch.full((E, 2 * I, H // 32), 127, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, dtype=torch.uint8)
g13 = torch.ones((E, 2), dtype=torch.float32)
g2 = torch.ones((E,), dtype=torch.float32)
lp = cold.LayerPlan(0, E, 0)
inputs = (w13, w2, s13, s2, g13, g2)
plan = CpuPlan(E, THREADS, [t.data_ptr() for t in inputs], H, I, scale_format='mxfp4', resident=lp.resident)
assert plan.nodes() == 4 == cold._nodes(THREADS)
cold.attach(plan, lp, inputs, 'mxfp4')
lp2 = cold.LayerPlan(0, E, 0)
assert cold.loadable(lp2, H, I, 'mxfp4', THREADS), 'loadable failed under XTIER_SPLIT_NODES=4'
print('SPLIT_NODES_OK')
"""
    r2 = run_child(code_split, {
        'XTIER_NODES': '0',
        'XTIER_SPLIT_NODES': '4',
        'XTIER_COLD': '1',
        'XTIER_FAST_LOAD': '1',
        'XTIER_COLD_FRACTION': '0.5',
        'XTIER_COLD_PATHS': ':'.join(str(p) for p in dsplit),
        'XTIER_COLD_SOURCE': str(src1),
        'XTIER_COLD_UNITS': '',
    })
    check('XTIER_SPLIT_NODES=4 aligns cold._nodes() with plan.nodes() & fast-load',
          r2.returncode == 0 and 'SPLIT_NODES_OK' in r2.stdout)

    # --- Suite 3: Cross-process flock (shared vs exclusive contention) ---
    from xtier.cache import cold as cold_mod  # noqa: E402
    lock_dir = work / 'flock_test'
    lock_dir.mkdir()
    key_t = 'test-lock-store'
    # Parent holds shared_lock -> child shared_lock succeeds, child exclusive_lock fails
    with cold_mod.shared_lock(lock_dir, key_t):
        r_sh = run_child(
            f"from xtier.cache import cold; from pathlib import Path\n"
            f"with cold.shared_lock(Path({str(lock_dir)!r}), {key_t!r}): print('SH_OK')", {})
        r_ex = run_child(
            f"from xtier.cache import cold; from pathlib import Path\n"
            f"try:\n"
            f"    with cold.exclusive_lock(Path({str(lock_dir)!r}), {key_t!r}): pass\n"
            f"    print('UNEXPECTED_OK')\n"
            f"except RuntimeError as e:\n"
            f"    print('EX_BLOCKED', e)", {})
    check('flock: concurrent shared locks succeed', r_sh.returncode == 0 and 'SH_OK' in r_sh.stdout)
    check('flock: exclusive lock blocked while reader holds shared lock',
          r_ex.returncode == 0 and 'EX_BLOCKED' in r_ex.stdout and 'held by another process' in r_ex.stdout)

    # Parent holds exclusive_lock -> child shared_lock blocked
    with cold_mod.exclusive_lock(lock_dir, key_t):
        r_sh2 = run_child(
            f"from xtier.cache import cold; from pathlib import Path\n"
            f"try:\n"
            f"    with cold.shared_lock(Path({str(lock_dir)!r}), {key_t!r}): pass\n"
            f"    print('UNEXPECTED_OK')\n"
            f"except RuntimeError as e:\n"
            f"    print('SH_BLOCKED', e)", {})
    check('flock: reader blocked while writer holds exclusive lock',
          r_sh2.returncode == 0 and 'SH_BLOCKED' in r_sh2.stdout and 'held by another process' in r_sh2.stdout)

    # After release, exclusive_lock succeeds
    r_ex2 = run_child(
        f"from xtier.cache import cold; from pathlib import Path\n"
        f"with cold.exclusive_lock(Path({str(lock_dir)!r}), {key_t!r}): print('EX_OK')", {})
    check('flock: exclusive lock succeeds after release', r_ex2.returncode == 0 and 'EX_OK' in r_ex2.stdout)

    # --- Suite 4: Format & integrity validation (schema mismatch, CRC corruption, truncated .cold) ---
    manifest_files = list(d4[0].glob('*.json'))
    assert len(manifest_files) == 1, manifest_files
    mf = manifest_files[0]
    mdata = json.loads(mf.read_text())
    entry0 = mdata['layers']['0']
    check('manifest records schema + sample CRCs',
          entry0.get('format') == 'mxfp4' and entry0.get('hidden') == 2560 and entry0.get('inter') == 640
          and entry0.get('nodes') == 1 and isinstance(entry0.get('samples'), dict) and len(entry0['samples']) >= 3)

    # 4a. Schema format mismatch rejected
    m_badfmt = json.loads(json.dumps(mdata))
    m_badfmt['layers']['0']['format'] = 'nvfp4'
    mf.write_text(json.dumps(m_badfmt))
    r_fmt = run_child(
        "from xtier.cache import cold; lp = cold.LayerPlan(0, 16, 0); print('LOADABLE', cold.loadable(lp, 2560, 640, 'mxfp4', 4))",
        {'XTIER_NODES': '0', 'XTIER_COLD': '1', 'XTIER_FAST_LOAD': '1', 'XTIER_COLD_FRACTION': '0.5',
         'XTIER_COLD_PATHS': ':'.join(str(p) for p in d4), 'XTIER_COLD_SOURCE': str(src1), 'XTIER_COLD_UNITS': ''})
    check('validation: format mismatch rejected by loadable()', r_fmt.returncode == 0 and 'LOADABLE False' in r_fmt.stdout)
    mf.write_text(json.dumps(mdata))

    # 4b. 1-byte corruption in drive 0 .cold detected by fast-load CRC spot check
    cold0 = next(d4[0].glob('*.cold'))
    orig_byte = cold0.read_bytes()[:1]
    with open(cold0, 'r+b') as f:
        f.write(bytes([orig_byte[0] ^ 0xFF]))
        f.flush()
        os.fsync(f.fileno())
    r_crc = run_child(
        "from xtier.cache import cold; lp = cold.LayerPlan(0, 16, 0); print('LOADABLE', cold.loadable(lp, 2560, 640, 'mxfp4', 4))",
        {'XTIER_NODES': '0', 'XTIER_COLD': '1', 'XTIER_FAST_LOAD': '1', 'XTIER_COLD_FRACTION': '0.5',
         'XTIER_COLD_PATHS': ':'.join(str(p) for p in d4), 'XTIER_COLD_SOURCE': str(src1), 'XTIER_COLD_UNITS': ''})
    check('validation: 1-byte .cold corruption detected by loadable()', r_crc.returncode == 0 and 'LOADABLE False' in r_crc.stdout)
    with open(cold0, 'r+b') as f:
        f.write(orig_byte)
        f.flush()
        os.fsync(f.fileno())

    # 4c. Truncated drive 1 .cold detected by _files_intact
    cold1 = next(d4[1].glob('*.cold'))
    orig_sz = cold1.stat().st_size
    os.truncate(cold1, orig_sz - 4096)
    r_tr = run_child(
        "from xtier.cache import cold; lp = cold.LayerPlan(0, 16, 0); print('LOADABLE', cold.loadable(lp, 2560, 640, 'mxfp4', 4))",
        {'XTIER_NODES': '0', 'XTIER_COLD': '1', 'XTIER_FAST_LOAD': '1', 'XTIER_COLD_FRACTION': '0.5',
         'XTIER_COLD_PATHS': ':'.join(str(p) for p in d4), 'XTIER_COLD_SOURCE': str(src1), 'XTIER_COLD_UNITS': ''})
    check('validation: truncated .cold file detected by loadable()', r_tr.returncode == 0 and 'LOADABLE False' in r_tr.stdout)

finally:
    shutil.rmtree(work, ignore_errors=True)

print('COLD-SAFETY-CHECK', 'PASS' if not bad else f'FAIL ({bad})')
sys.exit(1 if bad else 0)
