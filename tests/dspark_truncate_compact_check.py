"""Unit test for xtier.packs.speculative.dspark_truncate & tools.sps_profile PAV monotonicity:
1. compact bs==1 full-block survival truncation (caps, begin_step, active_flags, _accept, _observe_acceptance, reset);
2. compact bs>=2 pre-pack survival truncation via from_verify_lens_device (clamping full-block and already-budgeted
   layouts, zero _state[trunc] side-effects, min_verify_len floor, TP sync, and automatic padding-row MoE skipping);
3. compact bs>=2 passthrough when layout lacks from_verify_lens_device (legacy fake layout);
4. static mode survival truncation (preserved behavior);
5. tools/sps_profile._isotonic_nondecreasing (PAV) removes negative slopes while anchoring index 0 at 0.0.

  python tests/dspark_truncate_compact_check.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ['XTIER_DSPARK_TRUNCATE'] = '0.25'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from tools.sps_profile import _isotonic_nondecreasing  # noqa: E402
from xtier.packs.speculative import dspark_truncate as dt  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
STRIDE = 6
GAMMA = 5


class _FakeLayout:
    def __init__(self, verify_lens, graph_num_tokens, full_block=False, total_known=None):
        self.verify_lens = (
            verify_lens.to(dtype=torch.int32, device=DEV)
            if isinstance(verify_lens, torch.Tensor)
            else torch.tensor(verify_lens, dtype=torch.int32, device=DEV)
        )
        self.graph_num_tokens = graph_num_tokens
        self.total_verify_tokens = total_known
        lens_list = self.verify_lens.cpu().tolist()
        q = [0]
        for v in lens_list:
            q.append(q[-1] + int(v))
        self.qo_indptr_device = torch.tensor(q, dtype=torch.int32, device=DEV)
        self._full = full_block

    def is_full_block(self, stride):
        return self._full

    @classmethod
    def from_verify_lens_device(cls, *, verify_lens, graph_num_tokens):
        return cls(verify_lens, graph_num_tokens=graph_num_tokens, full_block=False, total_known=None)


# Init state (mirrors DSparkWorkerV2.alloc_memory_pool hook)
worker = NS(verify_num_draft_tokens=STRIDE, device=DEV)
dt._alloc_memory_pool(None, worker)
flags = dt._state['flags']
assert (flags == 1).all(), 'initial flags must be all 1'

# 1. compact bs==1 full-block: confidence [0.8, 0.5, 0.4, 0.9, 0.9] -> survival [0.8, 0.4, 0.16, ...] -> keep=2 -> cap=3
planner = NS(mode_value='compact', _schedule_cfg=NS(min_verify_len=1), _tp_sync=None)
layout_b1 = _FakeLayout([6], graph_num_tokens=6, full_block=True, total_known=6)
conf = torch.tensor([[0.8, 0.5, 0.4, 0.9, 0.9]], dtype=torch.float32, device=DEV)
out_layout = dt._schedule_layout(lambda self, **kw: layout_b1, planner, confidence=conf)
assert out_layout is layout_b1
assert dt._state['trunc'] is True
assert dt._state['caps'][0].item() == 3, f"expected cap=3, got {dt._state['caps'][0].item()}"

epilogue = NS(verify_lens_buf=torch.full((8,), 6, dtype=torch.int32, device=DEV))
dt._begin_step(None, epilogue, layout_b1.verify_lens)
assert epilogue.verify_lens_buf[0].item() == 3

seen_flags = []
def _fake_exec(self, *a, **kw):
    n = kw.get('n', 6)
    seen_flags.append(flags[:n].cpu().tolist())
    return 'ok'

assert dt._run_with_flags(_fake_exec, NS(), layout=layout_b1) == 'ok'
assert seen_flags[-1] == [1, 1, 1, 0, 0, 0], f'unexpected flags during compact bs=1: {seen_flags[-1]}'
assert flags[:6].cpu().tolist() == [1, 1, 1, 1, 1, 1], 'flags not restored after compact bs=1'

got_accept = {}
def _fake_accept(**kw):
    got_accept['lens'] = kw['cutoff_layout'].verify_lens.cpu().tolist()
    return 'acc'

dt._accept(_fake_accept, candidates=torch.zeros((1, STRIDE), dtype=torch.int32, device=DEV), cutoff_layout=layout_b1)
assert got_accept['lens'] == [3], f'expected accept cutoff [3], got {got_accept}'

got_obs = {}
def _fake_obs(self, **kw):
    got_obs['lens'] = kw['layout'].verify_lens.cpu().tolist()
    return 'obs'

dt._observe_acceptance(_fake_obs, NS(), features=torch.zeros((1, GAMMA), device=DEV), layout=layout_b1)
assert got_obs['lens'] == [3], f'expected observe cutoff [3], got {got_obs}'

# 2a. compact bs==2 full-block mixed code+prose: [6, 6] clamped to [6, 2], rebuilt via from_verify_lens_device
synced = []
class _FakeSync:
    def sync(self, site, tensor):
        synced.append((site, tensor.cpu().tolist()))

planner_sync = NS(mode_value='compact', _schedule_cfg=NS(min_verify_len=2), _tp_sync=_FakeSync())
layout_b2_full = _FakeLayout([6, 6], graph_num_tokens=12, full_block=True, total_known=12)
conf_mix = torch.tensor([
    [0.95, 0.95, 0.95, 0.95, 0.95],  # code: survival all >= 0.25 -> keep=5 -> cap=6
    [0.10, 0.10, 0.10, 0.10, 0.10],  # prose: keep=1 -> cap=2
], dtype=torch.float32, device=DEV)
out_b2 = dt._schedule_layout(lambda self, **kw: layout_b2_full, planner_sync, confidence=conf_mix)
assert out_b2 is not layout_b2_full
assert out_b2.verify_lens.cpu().tolist() == [6, 2], f'expected [6, 2], got {out_b2.verify_lens.cpu().tolist()}'
assert out_b2.qo_indptr_device.cpu().tolist() == [0, 6, 8]
assert out_b2.graph_num_tokens == 12
assert out_b2.total_verify_tokens is None
assert dt._state['trunc'] is False, 'bs>=2 pre-pack truncation must not hijack bs==1 epilogue caps'
assert len(synced) == 1 and synced[0][1] == [6, 2], f'expected TP sync on [6, 2], got {synced}'

# run_compact must skip padded rows [8..11] via active_flags and restore all 1s afterwards
assert dt._run_with_flags(_fake_exec, NS(), layout=out_b2, n=12) == 'ok'
assert seen_flags[-1] == [1] * 8 + [0] * 4, f'unexpected flags during compact bs=2: {seen_flags[-1]}'
assert flags[:12].cpu().tolist() == [1] * 12, 'flags not restored after compact bs=2'

# 2b. compact bs==2 already budgeted lower than cap: [3, 5] with caps [6, 2] -> [3, 2] (never increases verify_lens!)
layout_b2_budget = _FakeLayout([3, 5], graph_num_tokens=12, full_block=False, total_known=None)
out_b2_min = dt._schedule_layout(lambda self, **kw: layout_b2_budget, planner, confidence=conf_mix)
assert out_b2_min.verify_lens.cpu().tolist() == [3, 2], f'expected [3, 2], got {out_b2_min.verify_lens.cpu().tolist()}'
assert out_b2_min.qo_indptr_device.cpu().tolist() == [0, 3, 5]
assert dt._run_with_flags(_fake_exec, NS(), layout=out_b2_min, n=12) == 'ok'
assert seen_flags[-1] == [1] * 5 + [0] * 7

# 3. static mode survival truncation preserved
planner_static = NS(mode_value='static')
out_st = dt._schedule_layout(lambda self, **kw: None, planner_static, confidence=conf_mix)
assert out_st is None
assert dt._state['trunc'] is True
assert dt._state['caps'][:2].cpu().tolist() == [6, 2]
assert dt._run_with_flags(_fake_exec, NS(), n=12) == 'ok'
assert seen_flags[-1] == [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
assert flags[:12].cpu().tolist() == [1] * 12

# 4. PAV non-decreasing monotonicity in tools/sps_profile.py
noisy = {2: 0.0, 3: 5.5, 4: 4.9, 5: 5.9, 6: 4.87, 8: 18.3, 10: 11.5, 12: 14.4}
mono = _isotonic_nondecreasing(noisy)
vals = [mono[k] for k in sorted(mono)]
assert vals[0] == 0.0, f'expected anchor 0.0, got {vals[0]}'
assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1)), f'not monotone: {vals}'

# 5. Decoupled superblock (draft_gamma=5, verify_gamma=11, stride=12) compact tier & rescue tests
from xtier.packs.speculative import dspark_superblock as sb  # noqa: E402

STRIDE_SB = 12
DG_SB = 5
VG_SB = 11
saved_sb_state = dict(sb._step_state)
saved_threshold = dt.THRESHOLD
try:
    worker_sb = NS(verify_num_draft_tokens=STRIDE_SB, device=DEV)
    dt._alloc_memory_pool(None, worker_sb)
    tiers_sb = [6, 12, 18, 24]

    def _resolve_tier(n):
        for t in tiers_sb:
            if t >= int(n):
                return t
        return None

    planner_sb = NS(
        mode_value='compact',
        _schedule_cfg=NS(min_verify_len=1),
        _tp_sync=None,
        _compact_graph_tier=_resolve_tier,
    )
    sb._step_state['draft_gamma'] = DG_SB
    sb._step_state['verify_gamma'] = VG_SB

    # 5a. bs==1 prose (tier_hint=6, max_req_keep=5) on widened [1, 11] confidence
    sb.set_tier_hint(6, max_req_keep=DG_SB)
    conf_hi5_wide = torch.tensor([[0.95] * DG_SB + [0.0] * (VG_SB - DG_SB)], dtype=torch.float32, device=DEV)
    layout_b1_12 = _FakeLayout([12], graph_num_tokens=12, full_block=True, total_known=12)
    out_sb_b1 = dt._schedule_layout(lambda self, **kw: layout_b1_12, planner_sb, confidence=conf_hi5_wide)
    assert out_sb_b1.graph_num_tokens == 6 and out_sb_b1.verify_lens.cpu().tolist() == [6], (
        out_sb_b1.graph_num_tokens, out_sb_b1.verify_lens.cpu().tolist()
    )

    # 5b. bs==1 superblock hit (tier_hint=12, max_req_keep=11) unlocks full 12-token verify
    sb.set_tier_hint(12, max_req_keep=VG_SB)
    conf_hi11_wide = torch.tensor([[0.95] * VG_SB], dtype=torch.float32, device=DEV)
    out_sb_hit = dt._schedule_layout(lambda self, **kw: layout_b1_12, planner_sb, confidence=conf_hi11_wide)
    assert out_sb_hit.graph_num_tokens == 12 and out_sb_hit.verify_lens.cpu().tolist() == [12], (
        out_sb_hit.graph_num_tokens, out_sb_hit.verify_lens.cpu().tolist()
    )

    # 5c. bs==4 verify-all rescue (layout=None, tier_hint=24, max_req_keep=5) keeps all 5 draft tokens (vlen=6, NOT 5!)
    sb.set_tier_hint(24, max_req_keep=DG_SB)
    conf_b4_wide = torch.cat([conf_hi5_wide] * 4, dim=0)
    out_b4_rescue = dt._schedule_layout(lambda self, **kw: None, planner_sb, confidence=conf_b4_wide)
    assert out_b4_rescue is not None
    assert out_b4_rescue.graph_num_tokens == 24 and out_b4_rescue.verify_lens.cpu().tolist() == [6, 6, 6, 6], (
        out_b4_rescue.graph_num_tokens, out_b4_rescue.verify_lens.cpu().tolist()
    )

    # 5d. bs==2 already budgeted to smaller tier (graph_num_tokens=6 < resolved_tier=12): MUST keep min(6, 12) == 6!
    sb.set_tier_hint(12, max_req_keep=DG_SB)
    layout_b2_small = _FakeLayout([3, 3], graph_num_tokens=6, full_block=False, total_known=None)
    conf_b2_wide = torch.cat([conf_hi5_wide] * 2, dim=0)
    out_b2_keep_small = dt._schedule_layout(lambda self, **kw: layout_b2_small, planner_sb, confidence=conf_b2_wide)
    assert out_b2_keep_small.graph_num_tokens == 6 and out_b2_keep_small.verify_lens.cpu().tolist() == [3, 3], (
        out_b2_keep_small.graph_num_tokens, out_b2_keep_small.verify_lens.cpu().tolist()
    )

    # 5e. Defensive narrow-confidence fallback ([bs, 5] with stride=12, tier_hint=None):
    #     keeps full gamma=5 draft tokens (vlen=6, NOT gamma-1=4!) and never inflates target_tier.
    sb.set_tier_hint(None, None)
    conf_b4_narrow = torch.full((4, DG_SB), 0.95, dtype=torch.float32, device=DEV)
    out_b4_narrow = dt._schedule_layout(lambda self, **kw: None, planner_sb, confidence=conf_b4_narrow)
    assert out_b4_narrow is not None
    assert out_b4_narrow.graph_num_tokens == 24 and out_b4_narrow.verify_lens.cpu().tolist() == [6, 6, 6, 6], (
        out_b4_narrow.graph_num_tokens, out_b4_narrow.verify_lens.cpu().tolist()
    )
    conf_b2_narrow = torch.full((2, DG_SB), 0.95, dtype=torch.float32, device=DEV)
    out_b2_narrow_small = dt._schedule_layout(lambda self, **kw: layout_b2_small, planner_sb, confidence=conf_b2_narrow)
    assert out_b2_narrow_small.graph_num_tokens == 6 and out_b2_narrow_small.verify_lens.cpu().tolist() == [3, 3], (
        out_b2_narrow_small.graph_num_tokens, out_b2_narrow_small.verify_lens.cpu().tolist()
    )

    # 5f. XTIER_DSPARK_TRUNCATE=0 (THRESHOLD=0.0) in compact mode:
    #     non-decoupled returns layout untouched; decoupled honors tier_hint (with or without confidence) without truncating.
    dt.THRESHOLD = 0.0
    sb.set_tier_hint(None, None)
    layout_b2_12 = _FakeLayout([12, 12], graph_num_tokens=24, full_block=True, total_known=24)
    out_t0_noop = dt._schedule_layout(lambda self, **kw: layout_b2_12, planner_sb, confidence=conf_b2_wide)
    assert out_t0_noop is layout_b2_12

    sb.set_tier_hint(6, max_req_keep=DG_SB)
    conf_low_wide = torch.full((1, VG_SB), 0.1, dtype=torch.float32, device=DEV)
    out_t0_b1 = dt._schedule_layout(lambda self, **kw: layout_b1_12, planner_sb, confidence=conf_low_wide)
    assert out_t0_b1.graph_num_tokens == 6 and out_t0_b1.verify_lens.cpu().tolist() == [6], (
        out_t0_b1.graph_num_tokens, out_t0_b1.verify_lens.cpu().tolist()
    )
    out_t0_b1_noconf = dt._schedule_layout(
        lambda self, **kw: layout_b1_12,
        planner_sb,
        confidence=None,
        req_pool_indices=torch.zeros((1,), dtype=torch.int64, device=DEV),
        device=DEV,
    )
    assert out_t0_b1_noconf.graph_num_tokens == 6 and out_t0_b1_noconf.verify_lens.cpu().tolist() == [6], (
        out_t0_b1_noconf.graph_num_tokens, out_t0_b1_noconf.verify_lens.cpu().tolist()
    )

    sb.set_tier_hint(24, max_req_keep=DG_SB)
    conf_b4_low = torch.full((4, VG_SB), 0.1, dtype=torch.float32, device=DEV)
    out_t0_b4 = dt._schedule_layout(lambda self, **kw: None, planner_sb, confidence=conf_b4_low)
    assert out_t0_b4 is not None
    assert out_t0_b4.graph_num_tokens == 24 and out_t0_b4.verify_lens.cpu().tolist() == [6, 6, 6, 6], (
        out_t0_b4.graph_num_tokens, out_t0_b4.verify_lens.cpu().tolist()
    )
finally:
    dt.THRESHOLD = saved_threshold
    sb._step_state.clear()
    sb._step_state.update(saved_sb_state)

print('DSPARK-TRUNCATE-COMPACT-CHECK PASS')
