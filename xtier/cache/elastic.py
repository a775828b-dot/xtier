"""Elastic expert cache (XTIER_CACHE_ELASTIC=1): extra hot-expert slots in the GPU memory that only a prefill needs.

Between prefills the memory of their activations (and of SGLang's other transient buffers) lies idle. The partly
cached layers get address space for more slots than they start with (cache/pool.py LayerPool: S slots of address
space, the first `base` mapped for good); free memory backs extra slots, which the adaptive policy fills like any
victim (csrc/mailbox: the usable slots `active`). Before a forward that needs more memory than is free, the extra
slots go back: the policy pauses, a commit kernel applies what it posted, the copies in flight land, the experts of
the released slots leave the residency table (commands without an upload), their granules are unmapped (csrc/mailbox
xtier_mailbox_vmm_*). The arena pointers in the decode graphs never change. After a stretch of decode forwards
without such a forward, free memory backs extra slots again, a few at a time from a background thread.

What a forward needs is learnt from the forwards themselves (the larger of its peak allocated and peak reserved memory
over the amounts before it), kept by its size and context (the tokens the batch's requests hold: attention and
indexer workspaces can grow with it, and a long session must not make every later prefill look large). A need seen
bounds any forward no larger in either; taking the need as growing at most in proportion to the tokens and to the
context, it bounds a larger one too, scaled by both ratios up to XTIER_CACHE_ELASTIC_EXTRAPOLATE (2) times. The
tightest bound is the prediction; a forward no need seen bounds gets every extra slot released. Slots are added only
up to what leaves the usual small prefill (the 75th percentile of the recent needs of forwards up to
XTIER_CACHE_ELASTIC_SMALL, 4096 tokens) room on top of the reserve, so a coding agent's
turns do not release and refill them every time; a large prefill takes seconds and releases in a fraction of one. Only the device's
free memory counts (the allocator's cached blocks can be too fragmented for a forward's large allocations); when it
is short, the allocator's cache is emptied first.

Safety, so that a model never runs out of memory because of the extra slots:
- XTIER_CACHE_ELASTIC_RESERVE_GIB (2): free device memory never given to slots (lazy kernel loads, workspaces);
- before every forward that allocates (prefill, mixed, draft extend) the deficit to its predicted need x
  XTIER_CACHE_ELASTIC_MARGIN (1.25) plus the reserve is released;
- every XTIER_CACHE_ELASTIC_CHECK (16) decode forwards: free memory under XTIER_CACHE_ELASTIC_CRITICAL_GIB (1), also
  once the allocator's cache is emptied, releases every extra slot and stops growing for
  XTIER_CACHE_ELASTIC_COOLDOWN_S (600);
- an out-of-memory error in a forward while extra slots are held releases them all, empties the allocator's cache,
  turns the elastic cache off for the process and runs the forward once more. That keeps the server up, but the second
  run is not the first run: the layers before the error have already updated what a forward updates in place (with an
  injected error, GLM-5.3's indexer tails: the retried prompt's logprobs 0.3 nats worse on average, Qwen3.8's PLE
  state: 0.17; DeepSeek V4.1: no difference from run-to-run noise). So the error is logged and the prefix cache goes as soon
  as the server is idle: what that request computed serves nothing after it. It has not happened in any real run so far.
Per layer (layout): address space for XTIER_CACHE_ELASTIC_MAX (2.0) x its configured slots
(XTIER_CACHE_ELASTIC_MAX_SLOTS: a number), at most every expert; XTIER_CACHE_ELASTIC_BASE (1.0) x them mapped for good.
XTIER_CACHE_ELASTIC_IDLE (32): decode forwards after an allocating one before slots are added again.
XTIER_CACHE_ELASTIC_IDLE_CHUNK (1024): the same after a prefill forward that filled its chunk (--chunked-prefill-size):
the prompt's next chunk follows. With --prefill-decode-interval N another request decodes N steps between two chunks;
slots added then went back before every chunk (2026-11-10, DeepSeek V4.1, N = 150: 8.4 GiB released and uploaded again
at each of ten chunks).
XTIER_CACHE_ELASTIC_EXTRAPOLATE (2): how far a need seen is scaled up to bound a larger forward.
XTIER_CACHE_ELASTIC_DEBUG=1: a log line for every need learnt and every prediction made while extra slots are held.
"""
import ctypes as C
import logging
import math
import os
import threading
import time

import torch

from xtier import config

logger = logging.getLogger(__name__)
GIB = 2 ** 30
RING_EVICTIONS = 2048   # evictions xtier_mailbox_pool_shrink posts at once: half the command ring (csrc/mailbox POOL_RING)
FORWARD = 'sglang.srt.model_executor.model_runner.ModelRunner.forward'
ON_IDLE = 'sglang.srt.managers.scheduler.Scheduler.on_idle'
_governor = None
_flush_when_idle = []   # a forward ran twice (_forward)


def enabled():
    return os.environ.get('XTIER_CACHE_ELASTIC', '0') == '1' and os.environ.get('XTIER_CACHE_ADAPT', '1') != '0'


def _env(name, default):
    value = os.environ.get(name, '')
    return float(value) if value.strip() else default


def layout(slots, experts):
    """(base, top) of a partly cached layer configured with `slots`: the slots mapped for good and the address space.
    XTIER_CACHE_ELASTIC_MAX (2.0, or XTIER_CACHE_ELASTIC_MAX_SLOTS) sets the top, XTIER_CACHE_ELASTIC_BASE (1.0) the
    base, both relative to `slots`: 2.0 / 1.0 adds slots in the prefill's memory to a layout; 1.0 / 0.1 keeps the
    layout's slots for decode but maps only a tenth for good, so that the launch can make more layers fully cached
    (they speed the prefill up) in the memory that frees. Without the elastic cache: (slots, slots)."""
    if not enabled() or slots <= 0 or slots >= experts:
        return slots, slots
    cap = os.environ.get('XTIER_CACHE_ELASTIC_MAX_SLOTS', '')
    top = int(cap) if cap.strip() else int(math.ceil(slots * _env('XTIER_CACHE_ELASTIC_MAX', 2.0)))
    top = max(1, min(experts, top))
    base = max(1, min(top, int(round(slots * _env('XTIER_CACHE_ELASTIC_BASE', 1.0)))))
    return base, top


class _Device:
    """__cuda_array_interface__ of reserved address space, for torch.as_tensor (no copy, not owned by torch)."""

    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = dict(shape=tuple(shape), typestr='|u1', data=(ptr, False), version=3)


_credit = [0]   # bytes the base slots given up so far leave unmapped (the elastic layers' plain bytes - mapped bytes)


def fit_base(lib, base, row_shapes):
    """The base of an elastic layer less the slots its arenas' granule rounding takes: the mapped base of every arena
    rounds up to a granule (2 MiB), so with the extra slots released the layers would hold up to four granules each
    more than plain slots; a model laid out to the last MiB (GLM-5.3: 0.6 GB free at its prefill peak) runs out of
    memory on that (10-26). A layer gives up a slot only when the credit the slots given up before leave cannot cover
    its rounding: the elastic layers so far never map more than their plain slots (GLM: one layer in three gives up
    a slot, MiniMax one in four, instead of every one)."""
    gran = lib.xtier_mailbox_vmm_granularity()
    if not gran:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    rows = [math.prod(r) for r in row_shapes]
    plain = base * sum(rows)
    b = base
    while b > 1 and sum(-(-b * r // gran) * gran for r in rows) - plain > _credit[0]:
        b -= 1
    _credit[0] -= sum(-(-b * r // gran) * gran for r in rows) - plain
    return b


def arena(lib, slots, row_shape, mapped, device):
    """uint8 [slots, *row_shape] over reserved device address space, the first `mapped` slots backed."""
    stride = math.prod(row_shape)
    va, gran = C.c_void_p(), C.c_size_t()
    if lib.xtier_mailbox_vmm_reserve(slots * stride, C.byref(va), C.byref(gran)) < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    if lib.xtier_mailbox_vmm_map(va, 0, mapped * stride) < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    t = torch.as_tensor(_Device(va.value, (slots,) + tuple(row_shape)), device=device)
    if t.data_ptr() != va.value:
        raise RuntimeError('xtier elastic cache: the arena tensor does not alias its address space')
    return t


def _check(lib, rc):
    if rc < 0:
        raise RuntimeError(lib.xtier_mailbox_error().decode())
    return rc


class Governor:
    """Sizes the extra slots of the elastic layers against the free device memory: `extra` slots over every layer's
    base (its planner / XTIER_CACHE_SLOTS count), at most its address space; all layers move together."""

    def __init__(self, pools, lib, commit):
        self.pools, self.lib, self.commit = pools, lib, commit
        self.device = pools[0].arena[0].device
        self.extra = 0
        self.cap = max(p.S - p.base for p in pools)
        self.row = [sum(a[0].numel() for a in p.arena) for p in pools]   # bytes of one slot per layer
        self.level = sum(self.row)   # bytes of one extra slot in every layer
        self.reserve = _env('XTIER_CACHE_ELASTIC_RESERVE_GIB', 2.0) * GIB
        self.torch_guard = max(0.0, _env('XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB', 0.0)) * GIB
        self._guard_frac = 1.0
        self.critical = _env('XTIER_CACHE_ELASTIC_CRITICAL_GIB', 1.0) * GIB
        self.margin = _env('XTIER_CACHE_ELASTIC_MARGIN', 1.25)
        self.idle = int(_env('XTIER_CACHE_ELASTIC_IDLE', 16))
        self.idle_chunk = int(_env('XTIER_CACHE_ELASTIC_IDLE_CHUNK', 1024))
        self.chunking = False           # the last prefill forward of the target model filled its chunk: more follow
        self.every = max(1, int(_env('XTIER_CACHE_ELASTIC_CHECK', 16)))
        self.cooldown = _env('XTIER_CACHE_ELASTIC_COOLDOWN_S', 600.0)
        self.lock = threading.Lock()    # one resize at a time
        self.stop = threading.Event()   # asks a growth in progress to end
        self.grower = None
        self.since = 0                  # decode forwards since the last allocating one
        self.decodes = 0
        self.calm_until = 0.0
        self.off = False
        self.seen = {}                  # draft? -> {(tokens, context) rounded down: the largest need seen there}
        self.extrapolate = _env('XTIER_CACHE_ELASTIC_EXTRAPOLATE', 2.0)
        self.ctx_mib_per_k = _env('XTIER_CACHE_ELASTIC_CTX_MIB_PER_K', 12.0)
        self.buffer_min = max(0.0, _env('XTIER_CACHE_ELASTIC_BUFFER_MIN_GIB', 0.8)) * GIB
        self.debug = os.environ.get('XTIER_CACHE_ELASTIC_DEBUG', '0') == '1'
        self.recent = []                # measured needs of the last small non-draft allocating forwards
        self.recent_pred = []           # predicted demands of the last small non-draft allocating forwards
        hm0 = max(config.hybrid_prefill_max(), config.gpu_prefill_min())
        self.small = int(_env('XTIER_CACHE_ELASTIC_SMALL', max(4096, hm0)))
        self.prior_max = int(_env('XTIER_CACHE_ELASTIC_PRIOR_MAX', 8192))
        self.released = self.added = 0
        self.last_log = 0.0

    # --- sizes ---

    def predict(self, tokens, draft, ctx):
        """Bytes a forward of `tokens` tokens at a context of `ctx` tokens needs on top of what is in use (None: no
        need seen bounds it): decoupled token-proportional activations/staging plus additive context workspace, so
        high-context cached turns do not inherit a prior cold prefill's full activation peak and cold-start short
        prompts do not dump all elastic slots."""
        if ctx is None or tokens < 1:
            return None
        best = None
        floor = 0
        hm = 0 if draft else max(config.hybrid_prefill_max(), config.gpu_prefill_min())
        ctx_rate = getattr(self, 'ctx_mib_per_k', 12.0) * (GIB / 1024.0) / 1024.0
        staging_floor = (0.25 * GIB if draft else (2.0 * GIB if (hm > 0 and tokens >= hm) else 0.35 * GIB))
        for (t, c), n in self.seen.get(draft, {}).items():
            if hm > 0 and (t < hm <= tokens or t < 2048 <= tokens):   # staging regime changes at hm and 2048
                continue
            if t <= tokens and c <= ctx and n > floor:
                floor = n
            ctx_add = max(0.0, ctx - c) * ctx_rate
            if t <= tokens:
                ft = tokens / t
                if ft <= self.extrapolate:
                    cand = n * ft + ctx_add
                    if best is None or cand < best:
                        best = cand
            else:
                # Scale down from a larger token observation while keeping a safe staging floor + context delta.
                cand = min(float(n), staging_floor + float(n) * (tokens / t)) + ctx_add
                if best is None or cand < best:
                    best = cand
        if best is None:
            # Cold-start conservative prior up to prior_max (default 8192) so small/medium prefills avoid
            # dumping all extra slots; unseen large prefills (> prior_max) still return None -> release(0).
            if tokens <= self.small:
                tok_slope = 0.25 * GIB if draft else 0.6 * GIB
                best = staging_floor + (tokens / 1024.0) * tok_slope + ctx * ctx_rate
            elif tokens <= self.prior_max:
                tok_slope = 0.35 * GIB if draft else 0.90 * GIB
                best = staging_floor + (tokens / 1024.0) * tok_slope + ctx * ctx_rate
            else:
                return None
        return max(best, floor) * self.margin

    @staticmethod
    def _grid(x):
        """x rounded down to eighths of an octave."""
        return 2 ** (math.floor(8 * math.log2(x)) / 8)

    def learn(self, tokens, draft, need, ctx):
        """A forward's need, at its size and context rounded down to eighths of an octave (the largest need seen there;
        rounding down keeps every bound valid)."""
        if not draft and tokens <= self.small:
            self.recent = (self.recent + [need])[-32:]
        if self.debug:
            logger.info('xtier elastic cache: learnt %.2f GiB for %d tokens%s at %s', need / GIB, tokens,
                        ' (draft)' if draft else '', 'an unknown context' if ctx is None else f'a {ctx}-token context')
        if ctx is None or tokens < 1 or ctx < 1:
            return
        seen = self.seen.setdefault(draft, {})
        key = (self._grid(tokens), self._grid(ctx))
        # A warm caching allocator on chunk 2+ can report a lower delta than chunk 1's cold reservation;
        # enforce monotonicity in (tokens, ctx) so a warm later chunk never undercuts an earlier cold peak.
        lb = max((n for (t, c), n in seen.items() if t <= key[0] and c <= key[1]), default=0)
        seen[key] = max(need, seen.pop(key, 0), lb)   # re-inserted: the most recent last
        if len(seen) > 1024:   # the oldest goes: a bound lost only makes the predictions more careful
            del seen[next(iter(seen))]

    def bytes(self, k0, k1):
        """Memory between k0 and k1 extra slots."""
        return sum(r * (min(k1, p.S - p.base) - min(k0, p.S - p.base)) for p, r in zip(self.pools, self.row))

    def _slots(self, p, k):
        return min(p.S, p.base + k)

    @staticmethod
    def free_bytes(empty=False):
        """Free device memory (after emptying the allocator's cache when `empty`)."""
        if empty:
            torch.cuda.empty_cache()
        return torch.cuda.mem_get_info()[0]

    # --- resizing ---

    def _stop_growth(self):
        g = self.grower
        if g is not None and g.is_alive():
            self.stop.set()
            g.join()
        self.stop.clear()

    def _settle(self):
        """Commit rounds until everything the policy posted is applied and its copies landed (the policy paused)."""
        lib = self.lib
        for _ in range(400):
            self.commit()
            torch.cuda.synchronize()
            if _check(lib, lib.xtier_mailbox_pool_quiesce(25)) == 0:
                return
        raise RuntimeError('xtier elastic cache: the expert policy did not settle')

    def release(self, target, why):
        """Down to `target` extra slots (at least 0) before the memory is needed; returns the slots released."""
        self._stop_growth()
        with self.lock:
            target = max(0, min(target, self.extra))
            if target >= self.extra:
                return 0
            lib = self.lib
            t0 = time.perf_counter()
            _check(lib, lib.xtier_mailbox_pool_pause(1))
            try:
                self._settle()
                # The command ring takes RING_EVICTIONS evictions at once: the slots go in steps over every layer, each
                # applied before the next (2026-11-10 audit R6: 92 layers x 23 slots refused, nothing released).
                step = max(1, RING_EVICTIONS // max(1, len(self.pools)))
                k = self.extra
                while k > target:
                    k = max(target, k - step)
                    _check(lib, lib.xtier_mailbox_pool_shrink(k))
                    self._settle()           # the evictions leave the residency table before the granules go
                freed = self.bytes(target, self.extra)
                # cuMemUnmap invalidates the device VAs at once. _settle() above only drains the
                # kernels launched before it; the scheduler does not take the governor lock, so a
                # forward can still be submitted while the loop below unmaps. Drain both sides.
                torch.cuda.synchronize()
                for p in self.pools:
                    keep = self._slots(p, target)
                    for a in p.arena:
                        _check(lib, lib.xtier_mailbox_vmm_unmap(C.c_void_p(a.data_ptr()), keep * a[0].numel()))
                    p.active = keep
                torch.cuda.synchronize()
                n, self.extra = self.extra - target, target
            finally:
                lib.xtier_mailbox_pool_resume()
        self.released += 1
        self._log(f'released {n} extra slots per layer ({freed / GIB:.1f} GiB) for {why} in '
                  f'{(time.perf_counter() - t0) * 1e3:.0f} ms; +{self.extra} of +{self.cap} left')
        return n

    def _grow(self, target, step):
        """Background: map granules for more usable slots, `step` slots at a time while memory allows."""
        try:
            torch.cuda.set_device(self.device)
            self._grow_steps(target, step)
        except Exception as e:   # noqa: BLE001 - a failed growth turns the elastic cache off, serving goes on
            self.off = True
            logger.error('xtier elastic cache: growth failed (%s); elastic cache off for this process', e)

    def _grow_steps(self, target, step):
        lib = self.lib
        while not self.stop.is_set():
            with self.lock:
                old = self.extra
                new = min(target, old + step, self.fit(torch.cuda.mem_get_info()[0] - self.reserve - self.buffer()))
                if new <= old:
                    return
                try:
                    for p in self.pools:
                        a0, a1 = self._slots(p, old), self._slots(p, new)
                        for a in p.arena:
                            st = a[0].numel()
                            _check(lib, lib.xtier_mailbox_vmm_map(C.c_void_p(a.data_ptr()), a0 * st, (a1 - a0) * st))
                except RuntimeError as e:   # out of memory on the way: back to where it was, no growth for a while
                    for p in self.pools:
                        for a in p.arena:
                            lib.xtier_mailbox_vmm_unmap(C.c_void_p(a.data_ptr()), self._slots(p, old) * a[0].numel())
                    self.calm_until = time.monotonic() + self.cooldown
                    self._log(f'growth stopped at +{old} slots: {e}')
                    return
                _check(lib, lib.xtier_mailbox_pool_grow(new))
                for p in self.pools:
                    p.active = self._slots(p, new)
                self.extra = new
                self.added += 1
            if new >= target:
                self._log(f'+{self.extra} of +{self.cap} extra slots per layer usable '
                          f'({self.bytes(0, self.extra) / GIB:.1f} GiB)')
                return

    def buffer(self):
        """Room kept free for the usual small prefill when slots are added: at least `buffer_min`, the 75th
        percentile of recent measured needs (with margin), and the 75th percentile of recent predicted demands for
        small non-draft forwards (preventing grow/release oscillation on long-context incremental turns)."""
        bmin = getattr(self, 'buffer_min', 0.8 * GIB)
        obs = 0.0
        if self.recent:
            if len(self.recent) < 4:
                obs = max(self.recent) * self.margin
            else:
                obs = sorted(self.recent)[int(0.75 * (len(self.recent) - 1))] * self.margin
        pred = 0.0
        rp = getattr(self, 'recent_pred', None)
        if rp:
            pred = sorted(rp)[int(0.75 * (len(rp) - 1))]
        return max(bmin, obs, pred)

    def fit(self, room):
        """The most extra slots, from the current count up, whose memory fits in `room` bytes."""
        k = self.extra
        while k < self.cap and self.bytes(self.extra, k + 1) <= room:
            k += 1
        return k

    def keep(self, deficit):
        """The most extra slots, from the current count down, that free at least `deficit` bytes."""
        k = self.extra
        while k > 0 and self.bytes(k, self.extra) < deficit:
            k -= 1
        return k

    def emergency(self, why, disable=False):
        """Every extra slot back now; no growth for the cooldown (or ever)."""
        try:
            self.release(0, why)
        finally:
            self.calm_until = time.monotonic() + self.cooldown
            if disable:
                self.off = True
            logger.warning('xtier elastic cache: %s: extra slots released%s', why,
                           ', elastic cache off for this process' if disable else f', no growth for {self.cooldown:.0f} s')

    def _log(self, text, every=30.0):
        now = time.monotonic()
        if now - self.last_log >= every or 'stopped' in text or 'released' in text:
            self.last_log = now
            logger.info('xtier elastic cache: %s (%d releases, %d growth steps so far)', text, self.released,
                        self.added)

    # --- forward hooks ---

    def _device_index(self):
        return self.device.index if isinstance(self.device, torch.device) else self.device

    def apply_torch_guard(self):
        """Cap PyTorch's caching allocator so expandable_segments reclaims idle cached segments before
        consuming the last `torch_guard` bytes of free device memory (protecting non-PyTorch allocations
        such as Triton JIT, FlashInfer workspaces, and the CUDA driver)."""
        if self.torch_guard <= 0:
            return
        dev = self._device_index()
        free_now, total_now = torch.cuda.mem_get_info(dev)
        if total_now <= 0:
            return
        reserved_now = torch.cuda.memory_reserved(dev)
        non_torch_base = max(0, (total_now - free_now) - reserved_now - self.bytes(0, self.extra))
        budget = total_now - non_torch_base - self.torch_guard
        if budget <= reserved_now + 2 * GIB:
            return
        frac = min(1.0, max(0.1, budget / total_now))
        if abs(frac - self._guard_frac) >= 0.002:
            torch.cuda.set_per_process_memory_fraction(frac, dev)
            self._guard_frac = frac
            if self.debug:
                logger.info('xtier elastic cache: torch allocator cap %.3f (%.2f GiB, guard %.2f GiB, non-torch %.2f GiB)',
                            frac, budget / GIB, self.torch_guard / GIB, non_torch_base / GIB)

    def before_alloc(self, tokens, draft, ctx, full=False):
        """A forward that allocates: release what its predicted need and the reserve do not leave free. full: it
        fills its prefill chunk (the prompt goes on in another forward)."""
        self.since = 0
        if not draft:
            self.chunking = full
        self._stop_growth()   # before the free memory is read
        need = self.predict(tokens, draft, ctx) if (self.extra > 0 or (not draft and 0 < tokens <= self.small)) else None
        if not draft and 0 < tokens <= self.small and need is not None:
            self.recent_pred = (self.recent_pred + [need])[-32:]
        if self.extra > 0:
            what = (f'a forward of {tokens} tokens{" (draft)" if draft else ""} at '
                    f'{"an unknown context" if ctx is None else f"a {ctx}-token context"}')
            if self.debug:
                logger.info('xtier elastic cache: %s predicts %s, %.1f GiB free, +%d extra', what,
                            'nothing' if need is None else f'{need / GIB:.2f} GiB', self.free_bytes() / GIB, self.extra)
            if need is None:
                self.release(0, f'{what}, no need seen bounds it')
            else:
                deficit = need + self.reserve - self.free_bytes()
                if deficit > 0:
                    deficit = need + self.reserve - self.free_bytes(empty=True)
                if deficit > 0:
                    self.release(self.keep(deficit), f'{what} (needs {need / GIB:.1f} GiB)')
        self.apply_torch_guard()

    def after_decode(self):
        self.since += 1
        self.decodes += 1
        if self.decodes % self.every:
            return
        # What a prefill left in the allocator's cache is not in use: read again once that is emptied. A 128K prompt's
        # last chunk that needed 4 GiB more than predicted left 0.9 GiB free on the device, held by the cache alone
        # (2026-11-12, DeepSeek V4.1 with a 1M-token KV pool): every extra slot went back, none was added for the
        # cooldown, and decode was 10% slower for one request, 20% for four
        if self.extra > 0 and self.free_bytes() < self.critical and self.free_bytes(empty=True) < self.critical:
            self.emergency(f'free memory under {self.critical / GIB:.1f} GiB')
            return
        # not before a request's prefill has been seen: the decode-sized forwards of SGLang's start-up (CUDA graph
        # warm-ups, the adaptive speculation's captures) come before serving, and the captures need the memory
        # nor between the chunks of a long prompt (decode steps of another request, --prefill-decode-interval): the next
        # chunk would take the slots back
        idle = self.idle_chunk if self.chunking else self.idle
        if (self.off or not self.seen or self.since < idle or self.extra >= self.cap
                or time.monotonic() < self.calm_until or (self.grower is not None and self.grower.is_alive())):
            return
        from xtier.cache import pool
        if not pool.started():
            return
        try:
            from sglang.kernels.ops.attention.flash_attn.cute_legacy.interface import clear_shear_bias_workspace
            clear_shear_bias_workspace()   # release grow-only FA4 rel_bias prefill scratch (6-8 GiB on Inkling-2)
        except Exception:
            pass
        torch.cuda.empty_cache()   # what the last prefill left cached in the allocator
        target = self.fit(torch.cuda.mem_get_info()[0] - self.reserve - self.buffer())
        if target <= self.extra:
            return
        self.grower = threading.Thread(target=self._grow, args=(target, 2), name='xtier-elastic-grow', daemon=True)
        self.grower.start()


def is_chunking() -> bool:
    return _governor is not None and _governor.chunking


def register(pools, lib, commit):
    """The elastic layers, once attached to the adaptive policy (cache/pool.py fill_all)."""
    global _governor
    _governor = Governor(pools, lib, commit)
    g = _governor
    bases = sorted({p.base for p in pools})
    logger.info('xtier elastic cache: %d layers, %s slots mapped, up to %d extra (%.2f GiB per extra slot in every '
                'layer); reserve %.1f GiB, critical %.1f GiB, margin %.2f', len(pools),
                bases[0] if len(bases) == 1 else f'{bases[0]}..{bases[-1]}', g.cap, g.level / GIB, g.reserve / GIB,
                g.critical / GIB, g.margin)


def _decode_like(forward_batch):
    mode = forward_batch.forward_mode
    return mode.is_decode_or_idle() or mode.is_target_verify()


def _context(forward_batch):
    """The tokens the batch's requests hold, from the host-side lengths (None: not there)."""
    n = getattr(forward_batch, 'seq_lens_sum', None)
    if n is None:
        cpu = getattr(forward_batch, 'seq_lens_cpu', None)
        n = None if cpu is None else int(cpu.sum())
    return None if n is None else int(n)


def _fills_chunk(runner, tokens):
    """A prefill forward at the chunk size (--chunked-prefill-size; within a sixteenth: chunks end on page
    boundaries): the scheduler cut a prompt there, its next chunk follows."""
    chunk = getattr(getattr(runner, 'server_args', None), 'chunked_prefill_size', None) or 0
    return chunk > 0 and tokens * 16 >= chunk * 15


def _oom(e):
    return isinstance(e, torch.OutOfMemoryError) or (isinstance(e, RuntimeError) and 'out of memory' in str(e))


def _guarded(g, fn, *args):
    """A governor step that must never fail the forward: an error turns the elastic cache off (slots stay as they are,
    the policy runs on)."""
    try:
        fn(*args)
    except Exception as e:   # noqa: BLE001
        g.off = True
        try:
            g.lib.xtier_mailbox_pool_resume()
        except Exception:   # noqa: BLE001
            pass
        logger.error('xtier elastic cache: %s failed (%s); elastic cache off for this process', fn.__name__, e)


def _forward(original, runner, forward_batch, *args, **kwargs):
    """Around SGLang's ModelRunner.forward: resize the extra slots around the forwards that allocate."""
    g = _governor
    if g is None or g.off or torch.cuda.is_current_stream_capturing():
        return original(runner, forward_batch, *args, **kwargs)
    if _decode_like(forward_batch):
        out = original(runner, forward_batch, *args, **kwargs)
        _guarded(g, g.after_decode)
        return out
    ids = getattr(forward_batch, 'input_ids', None)
    tokens = int(ids.shape[0]) if ids is not None and ids.dim() > 0 else 0
    draft = bool(getattr(runner, 'is_draft_worker', False))
    ctx = _context(forward_batch)
    finals = getattr(forward_batch, 'extend_is_final_cpu', None)
    more = bool(finals is not None and len(finals) > 0 and not all(finals))
    _guarded(g, g.before_alloc, tokens, draft, ctx, more or _fills_chunk(runner, tokens))
    torch.cuda.reset_peak_memory_stats()
    before, held = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    retry = False
    try:
        out = original(runner, forward_batch, *args, **kwargs)
    except Exception as e:   # noqa: BLE001 - only out of memory with extra slots held or guard active is handled
        if not _oom(e) or (g.extra <= 0 and g._guard_frac >= 1.0):
            raise
        retry = True
    if retry:   # out of the except block: the failed attempt's frames and their tensors are released by now
        if g._guard_frac < 1.0:
            g.torch_guard = 0.0
            g._guard_frac = 1.0
            torch.cuda.set_per_process_memory_fraction(1.0, g._device_index())
            logger.warning('xtier elastic cache: lifted torch allocator cap after OOM in %d-token forward', tokens)
        if g.extra > 0:
            _guarded(g, g.emergency, f'out of memory in a forward of {tokens} tokens', True)
            g.off = True
        torch.cuda.empty_cache()
        out = original(runner, forward_batch, *args, **kwargs)
        logger.error('xtier elastic cache: a forward of %d tokens ran twice: that request\'s results may be off, the '
                     'prefix cache is dropped once the server is idle', tokens)
        _flush_when_idle.append(True)
    g.learn(tokens, draft, max(0, torch.cuda.max_memory_allocated() - before, torch.cuda.max_memory_reserved() - held),
            ctx)
    return out


def _on_idle(original, scheduler, *args, **kwargs):
    if _flush_when_idle and scheduler.is_fully_idle():
        _flush_when_idle.clear()
        scheduler.flush_cache()
    return original(scheduler, *args, **kwargs)


def install(registry, hook_type):
    """Scheduler processes: the forward hook (the governor appears once the elastic layers are attached)."""
    if not enabled():
        return False
    registry.register(FORWARD, _forward, hook_type.AROUND)
    registry.register(ON_IDLE, _on_idle, hook_type.AROUND)
    return True
