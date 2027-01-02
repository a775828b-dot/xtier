"""Unit & GPU parity checks for universal concurrent PD interference controls:

  - Interleave: proportional --prefill-decode-interval scaling, active-decode floor, DP deterministic tokens, bypasses
  - Concurrent chunk: active-decode dynamic chunk cap (chunked_prefill_size + max_prefill_tokens), lcm alignment, finally restore,
        and universal ForwardBatch.init_new / ModelRunner.forward / Scheduler.on_idle state hooks
  - Prefill share/overlap: band-gated cpu_share(m) + TP static cost freeze, _run_overlap empty-chunk skipping 0-ULP bitwise parity
        (double-buffer parity under odd/even skip patterns + cross-layer prefetch), and Triton prewarm
  - Elastic & prompt: elastic Governor unseen-point prior (<= 4096, 4096..8192, strict None > 8192), cross-chunk prompt deferral,
        tail flush, <512 single-chunk skip, and C++ xtier_mailbox_pool_mark_idle()

    python tests/pd_general_check.py
"""
import ctypes as C
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from xtier import platform  # noqa: E402
from xtier.backend import prefill as bp  # noqa: E402
from xtier.cache import elastic, pool as cache_pool, prefill as cache_prefill  # noqa: E402
from xtier.engine import mailbox_lib  # noqa: E402

bad = 0


def check(name: str, ok: bool, detail: str = '') -> None:
    global bad
    print(f'  {name}: {"ok" if ok else "FAIL"}' + (f' ({detail})' if detail else ''), flush=True)
    if not ok:
        bad += 1


@contextmanager
def temp_env(updates: dict):
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _FakeMode:
    def __init__(self, ext: bool, ext_no_spec: bool | None = None):
        self._ext = ext
        self._ext_no_spec = ext if ext_no_spec is None else ext_no_spec

    def is_extend(self) -> bool:
        return self._ext

    def is_extend_without_speculative(self) -> bool:
        return self._ext_no_spec


class _FakeBatch:
    def __init__(self, empty=False, prefill_only=False):
        self._empty = empty
        self.is_prefill_only = prefill_only

    def is_empty(self) -> bool:
        return self._empty


def test_u1_proportional_interleave():
    print('[interleave] proportional interleave', flush=True)

    def orig_arm(sched, batch):
        fm = getattr(batch, 'forward_mode', None)
        is_ext = bool(getattr(batch, 'is_extend_in_batch', False)) if sched.require_mlp_sync else bool(
            fm is not None and fm.is_extend())
        if is_ext and sched.prefill_decode_interval > 0:
            sched._prefill_decode_interval_remaining = sched.prefill_decode_interval
        return 'armed'

    def make_sched(interval=72, chunk=65536, rem=0, running=None, req_sync=False, coalesce=False):
        return SimpleNamespace(
            prefill_decode_interval=interval,
            _prefill_decode_interval_remaining=rem,
            chunked_prefill_size=chunk,
            max_prefill_tokens=chunk,
            running_batch=running,
            require_mlp_sync=req_sync,
            prefill_delayer=SimpleNamespace(coalesce=coalesce) if coalesce else None,
        )

    # Affine duty-cycle + geometric-mean denominator mode (default BASE_FRAC=0.09, CONCURRENT_CHUNK_SIZE=auto)
    with temp_env({'XTIER_PROPORTIONAL_INTERLEAVE': '1', 'XTIER_INTERLEAVE_MIN_STEPS': '1',
                   'XTIER_INTERLEAVE_BASE_FRAC': None, 'XTIER_CONCURRENT_CHUNK_SIZE': 'auto',
                   'XTIER_DECODE_MAX': '64'}):
        s_aff = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_128 = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[128], extend_num_tokens=128)
        platform._arm_prefill_decode_interval(orig_arm, s_aff, b_128)
        check('interleave affine geom (64K,cap=24K) 128 -> 7', s_aff._prefill_decode_interval_remaining == 7,
              f'got {s_aff._prefill_decode_interval_remaining}')

        s_aff48 = make_sched(interval=64, chunk=49152, running=_FakeBatch(empty=False))
        platform._arm_prefill_decode_interval(orig_arm, s_aff48, b_128)
        check('interleave affine geom (48K,cap=24K) 128 -> 6', s_aff48._prefill_decode_interval_remaining == 6,
              f'got {s_aff48._prefill_decode_interval_remaining}')

        s_aff_4k = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_4k = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[4096], extend_num_tokens=4096)
        platform._arm_prefill_decode_interval(orig_arm, s_aff_4k, b_4k)
        check('interleave affine geom (eff_ref=40132) 4K -> 13', s_aff_4k._prefill_decode_interval_remaining == 13,
              f'got {s_aff_4k._prefill_decode_interval_remaining}')

        s_aff_16k = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_16k = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[16384], extend_num_tokens=16384)
        platform._arm_prefill_decode_interval(orig_arm, s_aff_16k, b_16k)
        check('interleave affine geom (eff_ref=40132) 16K -> 33', s_aff_16k._prefill_decode_interval_remaining == 33,
              f'got {s_aff_16k._prefill_decode_interval_remaining}')

        s_aff_mid = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_24k = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[24576], extend_num_tokens=24576)
        platform._arm_prefill_decode_interval(orig_arm, s_aff_mid, b_24k)
        check('interleave affine geom (eff_ref=40132) 24K -> 47', s_aff_mid._prefill_decode_interval_remaining == 47,
              f'got {s_aff_mid._prefill_decode_interval_remaining}')

        s_aff_tiny = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_tiny = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[32], extend_num_tokens=32)
        platform._arm_prefill_decode_interval(orig_arm, s_aff_tiny, b_tiny)
        check('interleave <=decode_max skips base_frac -> 1', s_aff_tiny._prefill_decode_interval_remaining == 1,
              f'got {s_aff_tiny._prefill_decode_interval_remaining}')

        s_aff_idle = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=True))
        platform._arm_prefill_decode_interval(orig_arm, s_aff_idle, b_128)
        check('interleave idle ignores base_frac -> 0', s_aff_idle._prefill_decode_interval_remaining == 0,
              f'got {s_aff_idle._prefill_decode_interval_remaining}')

    # Affine mode without concurrent cap (XTIER_CONCURRENT_CHUNK_SIZE=0 -> eff_ref == ref_chunk)
    with temp_env({'XTIER_PROPORTIONAL_INTERLEAVE': '1', 'XTIER_INTERLEAVE_MIN_STEPS': '1',
                   'XTIER_INTERLEAVE_BASE_FRAC': None, 'XTIER_CONCURRENT_CHUNK_SIZE': '0',
                   'XTIER_DECODE_MAX': '64'}):
        s_nocap = make_sched(interval=72, chunk=65536, running=_FakeBatch(empty=False))
        b_24k = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[24576], extend_num_tokens=24576)
        platform._arm_prefill_decode_interval(orig_arm, s_nocap, b_24k)
        check('interleave cap=0 falls back to ref_chunk 24K/64K*72 -> 31', s_nocap._prefill_decode_interval_remaining == 31,
              f'got {s_nocap._prefill_decode_interval_remaining}')

    # Pure through-origin linear mode without concurrent cap (XTIER_INTERLEAVE_BASE_FRAC=0, cap=0)
    with temp_env({'XTIER_PROPORTIONAL_INTERLEAVE': '1', 'XTIER_INTERLEAVE_MIN_STEPS': '1',
                   'XTIER_INTERLEAVE_BASE_FRAC': '0', 'XTIER_CONCURRENT_CHUNK_SIZE': '0'}):
        s = make_sched(running=_FakeBatch(empty=False, prefill_only=False))
        b = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[128], extend_num_tokens=128)
        platform._arm_prefill_decode_interval(orig_arm, s, b)
        check('interleave small extend + active decode -> 1', s._prefill_decode_interval_remaining == 1,
              f'got {s._prefill_decode_interval_remaining}')

        # Small extend without active decode -> 0
        s2 = make_sched(running=_FakeBatch(empty=True))
        platform._arm_prefill_decode_interval(orig_arm, s2, b)
        check('interleave small extend + idle -> 0', s2._prefill_decode_interval_remaining == 0,
              f'got {s2._prefill_decode_interval_remaining}')

        # Mid chunk (24576 / 65536 * 72 = 27)
        s3 = make_sched(running=_FakeBatch(empty=False))
        b3 = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[24576], extend_num_tokens=24576)
        platform._arm_prefill_decode_interval(orig_arm, s3, b3)
        check('interleave mid extend 24576/65536*72 -> 27', s3._prefill_decode_interval_remaining == 27,
              f'got {s3._prefill_decode_interval_remaining}')

        # Full chunk (65536 -> 72)
        s4 = make_sched(running=_FakeBatch(empty=False))
        b4 = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[65536], extend_num_tokens=65536)
        platform._arm_prefill_decode_interval(orig_arm, s4, b4)
        check('interleave full chunk -> 72', s4._prefill_decode_interval_remaining == 72,
              f'got {s4._prefill_decode_interval_remaining}')

        # Previous larger remaining preserved
        s5 = make_sched(rem=40, running=_FakeBatch(empty=False))
        platform._arm_prefill_decode_interval(orig_arm, s5, b)
        check('interleave preserves larger prev_rem=40', s5._prefill_decode_interval_remaining == 40,
              f'got {s5._prefill_decode_interval_remaining}')

        # DP deterministic global_num_tokens
        s6 = make_sched(req_sync=True, running=_FakeBatch(empty=False))
        b6 = SimpleNamespace(forward_mode=_FakeMode(False), is_extend_in_batch=True,
                             global_num_tokens=[128, 32768], extend_lens=[128])
        platform._arm_prefill_decode_interval(orig_arm, s6, b6)
        check('interleave DP max(global_num_tokens)=32768 -> 36', s6._prefill_decode_interval_remaining == 36,
              f'got {s6._prefill_decode_interval_remaining}')

        # Coalesce delayer bypass
        s7 = make_sched(coalesce=True, running=_FakeBatch(empty=False))
        platform._arm_prefill_decode_interval(orig_arm, s7, b)
        check('interleave coalesce delayer bypass -> 72', s7._prefill_decode_interval_remaining == 72,
              f'got {s7._prefill_decode_interval_remaining}')

    # Custom min_steps=4
    with temp_env({'XTIER_PROPORTIONAL_INTERLEAVE': '1', 'XTIER_INTERLEAVE_MIN_STEPS': '4', 'XTIER_INTERLEAVE_BASE_FRAC': '0'}):
        s = make_sched(running=_FakeBatch(empty=False))
        b = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[128])
        platform._arm_prefill_decode_interval(orig_arm, s, b)
        check('interleave custom min_steps=4', s._prefill_decode_interval_remaining == 4,
              f'got {s._prefill_decode_interval_remaining}')

    # Kill-switch = 0
    with temp_env({'XTIER_PROPORTIONAL_INTERLEAVE': '0'}):
        s = make_sched(running=_FakeBatch(empty=False))
        b = SimpleNamespace(forward_mode=_FakeMode(True), extend_lens=[128])
        platform._arm_prefill_decode_interval(orig_arm, s, b)
        check('interleave kill-switch=0 -> 72', s._prefill_decode_interval_remaining == 72,
              f'got {s._prefill_decode_interval_remaining}')


def test_u2_concurrent_chunk_and_hooks():
    print('[concurrent-chunk] dynamic cap & universal hooks', flush=True)

    def make_sched(chunk=65536, max_pf=65536, page_size=64, trunc_align=96, req_sync=False, dcs=None):
        return SimpleNamespace(
            chunked_prefill_size=chunk,
            max_prefill_tokens=max_pf,
            page_size=page_size,
            truncation_align_size=trunc_align,
            require_mlp_sync=req_sync,
            dynamic_chunk_sizer=dcs,
        )

    seen = []

    def fake_create(sched, running_batch):
        seen.append((sched.chunked_prefill_size, sched.max_prefill_tokens))
        return 'adder'

    active_rb = _FakeBatch(empty=False, prefill_only=False)
    empty_rb = _FakeBatch(empty=True, prefill_only=False)
    pf_only_rb = _FakeBatch(empty=False, prefill_only=True)

    with temp_env({'XTIER_CONCURRENT_CHUNK_SIZE': 'auto'}):
        # 64K + active decode -> both narrowed to 24576, restored after
        s = make_sched(chunk=65536, max_pf=65536, page_size=64, trunc_align=96)
        seen.clear()
        platform._create_prefill_adder(fake_create, s, active_rb)
        check('chunk_cap 64K auto narrows both to 24576', seen == [(24576, 24576)], f'seen={seen}')
        check('chunk_cap restores chunk & max_pf after call',
              s.chunked_prefill_size == 65536 and s.max_prefill_tokens == 65536)

        # 48K (49152) + active decode -> 24576
        s48 = make_sched(chunk=49152, max_pf=49152, page_size=64, trunc_align=1)
        seen.clear()
        platform._create_prefill_adder(fake_create, s48, active_rb)
        check('chunk_cap 48K auto -> 24576', seen == [(24576, 24576)], f'seen={seen}')

        # 32K + active decode -> 16384
        s32 = make_sched(chunk=32768, max_pf=32768, page_size=64, trunc_align=1)
        seen.clear()
        platform._create_prefill_adder(fake_create, s32, active_rb)
        check('chunk_cap 32K auto -> 16384', seen == [(16384, 16384)], f'seen={seen}')

        # 16K -> unchanged
        s16 = make_sched(chunk=16384, max_pf=16384)
        seen.clear()
        platform._create_prefill_adder(fake_create, s16, active_rb)
        check('chunk_cap 16K auto -> no narrow', seen == [(16384, 16384)], f'seen={seen}')

        # Empty running_batch (c=1) -> untouched
        seen.clear()
        platform._create_prefill_adder(fake_create, s, empty_rb)
        check('chunk_cap empty running_batch -> untouched', seen == [(65536, 65536)], f'seen={seen}')

        # Prefill-only running_batch -> untouched
        seen.clear()
        platform._create_prefill_adder(fake_create, s, pf_only_rb)
        check('chunk_cap prefill_only -> untouched', seen == [(65536, 65536)], f'seen={seen}')

        # require_mlp_sync -> untouched
        s_dp = make_sched(chunk=65536, max_pf=65536, req_sync=True)
        seen.clear()
        platform._create_prefill_adder(fake_create, s_dp, active_rb)
        check('chunk_cap require_mlp_sync -> untouched', seen == [(65536, 65536)], f'seen={seen}')

        # dynamic_chunk_sizer present -> untouched
        s_dcs = make_sched(chunk=65536, max_pf=65536, dcs=object())
        seen.clear()
        platform._create_prefill_adder(fake_create, s_dcs, active_rb)
        check('chunk_cap dynamic_chunk_sizer -> untouched', seen == [(65536, 65536)], f'seen={seen}')

        # Exception inside original still restores both
        def boom(sched, running_batch):
            assert sched.chunked_prefill_size == 24576 and sched.max_prefill_tokens == 24576
            raise RuntimeError('simulated')

        raised = False
        try:
            platform._create_prefill_adder(boom, s, active_rb)
        except RuntimeError:
            raised = True
        check('chunk_cap exception restores both fields',
              raised and s.chunked_prefill_size == 65536 and s.max_prefill_tokens == 65536)

    # Explicit size + lcm(64, 48) = 192 -> ceil(10000/192)*192 = 10176
    with temp_env({'XTIER_CONCURRENT_CHUNK_SIZE': '10000'}):
        s_align = make_sched(chunk=65536, max_pf=65536, page_size=64, trunc_align=48)
        seen.clear()
        platform._create_prefill_adder(fake_create, s_align, active_rb)
        check('chunk_cap lcm(64,48)=192 aligns 10000 -> 10176', seen == [(10176, 10176)], f'seen={seen}')

    # Kill-switch = 0
    with temp_env({'XTIER_CONCURRENT_CHUNK_SIZE': '0'}):
        seen.clear()
        platform._create_prefill_adder(fake_create, s, active_rb)
        check('chunk_cap kill-switch=0 -> untouched', seen == [(65536, 65536)], f'seen={seen}')

    # ForwardBatch.init_new / ModelRunner.forward / Scheduler.on_idle hooks
    bp.set_extend_state(False, False)
    fb_mid = SimpleNamespace(forward_mode=_FakeMode(True, True), extend_is_final_cpu=[False])
    fb_tail = SimpleNamespace(forward_mode=_FakeMode(True, True), extend_is_final_cpu=[True])
    target_runner = SimpleNamespace(is_draft_worker=False)
    draft_runner = SimpleNamespace(is_draft_worker=True)

    platform._on_forward_batch_init(fb_mid, object, None, model_runner=target_runner)
    check('chunk_cap init_new non-final sets in_extend & more_chunks', bp.in_extend() and bp.more_chunks())

    # Draft worker call must not overwrite target state
    platform._on_forward_batch_init(fb_tail, object, None, model_runner=draft_runner)
    check('chunk_cap init_new ignores draft worker', bp.in_extend() and bp.more_chunks())

    # Tail chunk clears more_chunks, keeps in_extend until _after_model_forward
    platform._on_forward_batch_init(fb_tail, object, None, model_runner=target_runner)
    check('chunk_cap init_new tail clears more_chunks, keeps in_extend', bp.in_extend() and not bp.more_chunks())

    platform._after_model_forward('out', target_runner, forward_batch=fb_tail)
    check('chunk_cap after_model_forward clears in_extend on tail', not bp.in_extend() and not bp.more_chunks())

    # Scheduler on_idle resets state
    bp.set_extend_state(True, True)
    fake_idle_sched = SimpleNamespace(is_fully_idle=lambda: True)
    platform._on_scheduler_idle(None, fake_idle_sched)
    check('chunk_cap on_idle resets extend state', not bp.in_extend() and not bp.more_chunks())


def test_u3_cpu_share_and_overlap_parity():
    print('[prefill-share-overlap] cpu_share band gating, _run_overlap 0-ULP parity, Triton prewarm', flush=True)

    with temp_env({'XTIER_PREFILL_CPU_SHARE': '0', 'XTIER_PREFILL_CPU_SHARE_MAX': None}):
        check('prefill cpu_share=0', not bp.cpu_share(128) and not bp.cpu_share(None))
    with temp_env({'XTIER_PREFILL_CPU_SHARE': '1', 'XTIER_PREFILL_CPU_SHARE_MAX': None}):
        check('prefill cpu_share=1 uncapped', bp.cpu_share(128) and bp.cpu_share(65536))
    with temp_env({'XTIER_PREFILL_CPU_SHARE': '1', 'XTIER_PREFILL_CPU_SHARE_MAX': '4096'}):
        check('prefill cpu_share=1 capped at 4096', bp.cpu_share(4096) and not bp.cpu_share(4097))
    with temp_env({'XTIER_PREFILL_CPU_SHARE': 'auto', 'XTIER_PREFILL_CPU_SHARE_MAX': None}):
        check('prefill cpu_share=auto default 8192',
              bp.cpu_share(None) and bp.cpu_share(256) and bp.cpu_share(8192) and not bp.cpu_share(8193))
    with temp_env({'XTIER_PREFILL_CPU_SHARE': 'auto', 'XTIER_PREFILL_CPU_SHARE_MAX': '2048'}):
        check('prefill cpu_share=auto custom 2048', bp.cpu_share(2048) and not bp.cpu_share(2049))

    # _share_cost_static for TP > 1 and explicit env flag
    dummy_tp1 = SimpleNamespace(native=SimpleNamespace(pool=SimpleNamespace(tp_size=1)))
    dummy_tp2 = SimpleNamespace(native=SimpleNamespace(pool=SimpleNamespace(tp_size=2)))
    with temp_env({'XTIER_PREFILL_CPU_SHARE_STATIC': '0'}):
        check('prefill static cost False on TP=1', not bp.Prefill._share_cost_static(dummy_tp1))
        check('prefill static cost True on TP=2', bp.Prefill._share_cost_static(dummy_tp2))
    with temp_env({'XTIER_PREFILL_CPU_SHARE_STATIC': '1'}):
        check('prefill static cost True when env=1', bp.Prefill._share_cost_static(dummy_tp1))

    # Synthetic GPU _run_overlap 0-ULP bitwise parity under odd/even empty-chunk skips
    E, CH, H, I, K = 32, 4, 256, 256, 2
    g = torch.Generator().manual_seed(20270102)

    def make_synthetic_weights(seed_offset: int):
        gg = torch.Generator().manual_seed(20270102 + seed_offset)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=gg).pin_memory()
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=gg).pin_memory()
        # Use well-behaved E4M3 scale bytes (exponent 4..8, positive, non-NaN) so values stay finite and non-trivial
        s13 = torch.randint(0x28, 0x48, (E, 2 * I, H // 16), dtype=torch.uint8, generator=gg).pin_memory()
        s2 = torch.randint(0x28, 0x48, (E, H, I // 16), dtype=torch.uint8, generator=gg).pin_memory()
        g13 = torch.full((E, 2), 0.125, dtype=torch.float32).pin_memory()
        g2 = torch.full((E,), 0.125, dtype=torch.float32).pin_memory()
        return [w13, w2, s13, s2, g13, g2]

    env_overlap = {
        'XTIER_PREFILL_FP4': '0',
        'XTIER_PREFILL_OVERLAP': '1',
        'XTIER_PREFILL_UNPACK': '1',
        'XTIER_PREFILL_ROUTE_ACCUM': '1',
        'XTIER_PREFILL_EXPERT_CHUNK': str(CH),
        'XTIER_PREFILL_SLOTS': '3',
        'XTIER_PREFILL_FROM_SHARDS': '0',
        'XTIER_GPU_PREFILL_CHUNK': '1024',
        'XTIER_DOWN_PRECISION': 'tf32x3',
    }
    with temp_env(env_overlap):
        wt_a = make_synthetic_weights(0)
        wt_b = make_synthetic_weights(1)
        pre_a = bp.Prefill(E, [t.data_ptr() for t in wt_a], native=None, hidden=H, inter=I, swiglu_limit=0.0)
        pre_b = bp.Prefill(E, [t.data_ptr() for t in wt_b], native=None, hidden=H, inter=I, swiglu_limit=0.0)
        # Wire cross-layer ring A -> B -> A to exercise cross-layer prefetch reclamation too
        pre_a.next_prefill = lambda: pre_b
        pre_b.next_prefill = lambda: pre_a
        stream = torch.cuda.current_stream()

        def run_once(pre, x, ids, rw):
            out = torch.empty_like(x)
            u0, s0 = pre.chunk_uploads, pre.chunks_skipped
            pre.run(x.data_ptr(), out.data_ptr(), ids.data_ptr(), rw.data_ptr(),
                    x.shape[0], K, stream.cuda_stream)
            torch.cuda.synchronize()
            return out, pre.chunk_uploads - u0, pre.chunks_skipped - s0

        def dense_reference(pre, x, ids, rw):
            # Append 1 zero-weight token per chunk so NO chunk is skipped, producing an unskipped exact reference
            n_chunks = E // CH
            pad_x = torch.zeros((n_chunks, H), dtype=torch.bfloat16, device='cuda')
            pad_ids = torch.tensor([[c * CH, c * CH + 1] for c in range(n_chunks)],
                                   dtype=torch.int32, device='cuda')
            pad_rw = torch.zeros((n_chunks, K), dtype=torch.float32, device='cuda')
            fx = torch.cat([x, pad_x], dim=0)
            fids = torch.cat([ids, pad_ids], dim=0)
            frw = torch.cat([rw, pad_rw], dim=0)
            # Clear pending cross-layer state for clean unskipped measurement
            bp._pending = None
            out, ups, sk = run_once(pre, fx, fids, frw)
            assert sk == 0, f'reference unexpectedly skipped {sk} chunks'
            return out[:x.shape[0]].clone(), ups

        m = 24
        x = torch.randn(m, H, generator=g).bfloat16().cuda()
        rw = torch.softmax(torch.randn(m, K, generator=g), -1).cuda()

        patterns = [
            ('even-only-chunks (0,2,4,6)', [0, 2, 4, 6]),
            ('chunk0-empty-mixed (2,5,7)', [2, 5, 7]),
            ('single-tail-chunk (7)', [7]),
            ('odd-only-chunks (1,3,5,7)', [1, 3, 5, 7]),
        ]
        for label, active_chunks in patterns:
            pool_e = []
            for c in active_chunks:
                pool_e.extend(range(c * CH, (c + 1) * CH))
            pe = torch.tensor(pool_e, dtype=torch.int32)
            idx = torch.randint(0, len(pool_e), (m, K), generator=g)
            ids = pe[idx].cuda()
            ref, ref_ups = dense_reference(pre_a, x, ids, rw)
            bp._pending = None
            got, got_ups, got_skip = run_once(pre_a, x, ids, rw)
            # Also run pre_b right after pre_a to verify cross-layer prefetched slots + empty reclamation
            got_b, _, _ = run_once(pre_b, x, ids, rw)
            ref_b, _ = dense_reference(pre_b, x, ids, rw)
            exp_skip = (E // CH) - len(active_chunks)
            exact_a = bool(torch.equal(got, ref))
            exact_b = bool(torch.equal(got_b, ref_b))
            check(f'prefill overlap 0-ULP {label}',
                  exact_a and exact_b and got_skip == exp_skip and got_ups < ref_ups,
                  f'exact_a={exact_a} exact_b={exact_b} skip={got_skip}/{exp_skip} ups={got_ups}<{ref_ups}')

        # All-empty routes (ids = -1) must produce exact zeros
        ids_empty = torch.full((m, K), -1, dtype=torch.int32, device='cuda')
        bp._pending = None
        got_zero, _, sk_zero = run_once(pre_a, x, ids_empty, rw)
        check('prefill overlap all-empty -> exact zero',
              bool((got_zero == 0).all()) and sk_zero == (E // CH),
              f'max_abs={float(got_zero.abs().max()):.3e} skip={sk_zero}')

        # Triton kernel prewarm smoke test on synthetic geometry
        n_b = bp.prewarm_triton_kernels(pre_a, K, out_scale=1.0)
        n_c = cache_prefill.prewarm_triton_kernels(pre_a, K)
        check('prefill prewarm_triton_kernels launches > 0', n_b > 0 and n_c > 0,
              f'backend={n_b} cache={n_c}')

        bp._pending = None
        pre_a.close()
        pre_b.close()


def test_u4_elastic_prior_and_prompt_idle():
    print('[elastic-prompt] elastic prior, cross-chunk prompt deferral & C++ mark_idle', flush=True)

    with temp_env({'XTIER_CACHE_ELASTIC_SMALL': None, 'XTIER_CACHE_ELASTIC_PRIOR_MAX': None,
                   'XTIER_HYBRID_PREFILL_MAX': '2048', 'XTIER_GPU_PREFILL_MIN': '2048'}):
        dummy_pool = SimpleNamespace(arena=[torch.zeros((16, 1024), dtype=torch.uint8, device='cuda')], S=16, base=8)
        gov = elastic.Governor([dummy_pool], mailbox_lib(), lambda: None)
        check('elastic_prompt elastic small floor >= 4096', gov.small == 4096, f'small={gov.small}')
        check('elastic_prompt elastic prior_max == 8192', gov.prior_max == 8192, f'prior_max={gov.prior_max}')
        p2k = gov.predict(2048, False, 4096)
        p6k = gov.predict(6144, False, 4096)
        p8k = gov.predict(8192, False, 4096)
        p16k = gov.predict(16384, False, 4096)
        check('elastic_prompt predict unseen <= 4096 finite', p2k is not None and p2k > 0, f'{p2k}')
        check('elastic_prompt predict unseen 4096..8192 finite & monotone',
              p6k is not None and p8k is not None and p2k < p6k < p8k,
              f'2k={p2k:.2e} 6k={p6k:.2e} 8k={p8k:.2e}')
        check('elastic_prompt predict unseen > 8192 strictly None', p16k is None, f'got {p16k}')

        # Anti-oscillation: buffer() tracks p75 of recent predicted small-forward demands and ignores draft learn()
        gov.seen = {False: {(1536, 1536): 1.7 * elastic.GIB}}
        gov.recent = []
        gov.recent_pred = []
        gov.extra = 0
        for ctx_k in (100000, 110000, 120000, 130000, 140000, 150000):
            gov.before_alloc(1700, False, ctx_k)
            gov.learn(1700, False, 0.4 * elastic.GIB, ctx_k)
            gov.learn(1700, True, 0.05 * elastic.GIB, ctx_k)
        buf_gib = gov.buffer() / elastic.GIB
        check('elastic_prompt learn ignores draft in recent', len(gov.recent) == 6, f'len={len(gov.recent)}')
        check('elastic_prompt buffer() covers predicted small-forward demand (>=2.0 GiB)', buf_gib >= 2.0, f'{buf_gib:.2f} GiB')

    # C++ xtier_mailbox_pool_mark_idle callable and returns 0
    lib = mailbox_lib()
    fn = lib.xtier_mailbox_pool_mark_idle
    fn.argtypes, fn.restype = [], C.c_int
    rc = fn()
    check('elastic_prompt C++ xtier_mailbox_pool_mark_idle() == 0', rc == 0, f'rc={rc}')

    # Python cache/pool.py cross-chunk prompt accumulation, <512 skip, tail flush, and mark_idle cleanup
    saved_prompt = cache_pool._glob.get('prompt')
    saved_adapt = cache_pool._glob.get('adapt')
    flushes = []
    idle_calls = []

    class _FakeLib:
        def xtier_mailbox_pool_prompt(self, stream, host_ptr, rows, stride):
            flushes.append((rows, stride))
            return 0

        def xtier_mailbox_pool_mark_idle(self):
            idle_calls.append(1)
            return 0

    try:
        rows, stride = 2, 17
        dev = torch.device('cuda')
        cache_pool._glob['prompt'] = dict(
            lib=_FakeLib(), rows=rows, stride=stride, ones=None, pending=False,
            counts=torch.zeros((rows, stride), dtype=torch.float32, device=dev),
            host=torch.zeros((rows, stride), dtype=torch.float32, pin_memory=True),
        )
        cache_pool._glob['adapt'] = (_FakeLib(),)
        p0 = SimpleNamespace(index=0)
        p1 = SimpleNamespace(index=1)

        with temp_env({'XTIER_CACHE_PROMPT_MIN_TOKENS': '512'}):
            # Single-chunk micro prompt (<512) skipped
            bp.set_extend_state(True, False)
            ids_small = torch.zeros((128, 2), dtype=torch.int32, device=dev)
            cache_pool.record_prompt(p0, ids_small)
            cache_pool.record_prompt(p1, ids_small)
            check('elastic_prompt single-chunk <512 skipped',
                  len(flushes) == 0 and not cache_pool.has_pending_prompt(),
                  f'flushes={flushes} pending={cache_pool.has_pending_prompt()}')

            # Multi-chunk intermediate chunk (more=True) accumulates without flushing even at last layer
            bp.set_extend_state(True, True)
            ids_big = torch.ones((600, 2), dtype=torch.int32, device=dev)
            cache_pool.record_prompt(p0, ids_big)
            cache_pool.record_prompt(p1, ids_big)
            check('elastic_prompt multi-chunk mid defers flush',
                  len(flushes) == 0 and cache_pool.has_pending_prompt(),
                  f'flushes={flushes} pending={cache_pool.has_pending_prompt()}')

            # Tail chunk (<512 tokens!) still accumulates and flushes on last layer
            bp.set_extend_state(True, False)
            cache_pool.record_prompt(p0, ids_small)
            check('elastic_prompt tail layer 0 still pending', len(flushes) == 0 and cache_pool.has_pending_prompt())
            cache_pool.record_prompt(p1, ids_small)
            check('elastic_prompt tail last layer flushes & clears pending',
                  len(flushes) == 1 and not cache_pool.has_pending_prompt(),
                  f'flushes={flushes} pending={cache_pool.has_pending_prompt()}')

            # Tail fallback flush_pending_prompt() (e.g. if last layer skipped)
            bp.set_extend_state(True, True)
            cache_pool.record_prompt(p0, ids_big)
            bp.set_extend_state(True, False)
            flushed = cache_pool.flush_pending_prompt()
            check('elastic_prompt flush_pending_prompt fallback works',
                  flushed and len(flushes) == 2 and not cache_pool.has_pending_prompt())

            # mark_idle clears orphaned pending prompt and calls C++ mark_idle
            bp.set_extend_state(True, True)
            cache_pool.record_prompt(p0, ids_big)
            cache_pool.mark_idle()
            check('elastic_prompt mark_idle clears pending & calls C++',
                  not cache_pool.has_pending_prompt() and len(idle_calls) == 1
                  and float(cache_pool._glob['prompt']['counts'].sum()) == 0.0)
    finally:
        bp.set_extend_state(False, False)
        if saved_prompt is None:
            cache_pool._glob.pop('prompt', None)
        else:
            cache_pool._glob['prompt'] = saved_prompt
        if saved_adapt is None:
            cache_pool._glob.pop('adapt', None)
        else:
            cache_pool._glob['adapt'] = saved_adapt


def main():
    test_u1_proportional_interleave()
    test_u2_concurrent_chunk_and_hooks()
    test_u3_cpu_share_and_overlap_parity()
    test_u4_elastic_prior_and_prompt_idle()
    print('PD-GENERAL-CHECK', 'PASS' if not bad else f'FAIL ({bad})', flush=True)
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
