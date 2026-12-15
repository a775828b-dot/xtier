"""Unit test for xtier.packs.speculative.dspark_truncate:
1. compact bs==1 full-block survival truncation (caps, begin_step, active_flags, _accept, _observe_acceptance, reset);
2. compact bs>=2 non-full-block padded-row MoE skipping via active_flags (qo_indptr_device[-1] < graph_num_tokens);
3. compact bs>=2 full-block passthrough (no truncation, flags untouched);
4. static mode survival truncation (preserved behavior).

  python tests/dspark_truncate_compact_check.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ['XTIER_DSPARK_TRUNCATE'] = '0.25'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from xtier.packs.speculative import dspark_truncate as dt  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
STRIDE = 6
GAMMA = 5


class _FakeLayout:
    def __init__(self, verify_lens, graph_num_tokens, full_block=False, total_known=None):
        self.verify_lens = torch.tensor(verify_lens, dtype=torch.int32, device=DEV)
        self.graph_num_tokens = graph_num_tokens
        self.total_verify_tokens = total_known
        q = [0]
        for v in verify_lens:
            q.append(q[-1] + v)
        self.qo_indptr_device = torch.tensor(q, dtype=torch.int32, device=DEV)
        self._full = full_block

    def is_full_block(self, stride):
        return self._full


# Init state (mirrors DSparkWorkerV2.alloc_memory_pool hook)
worker = NS(verify_num_draft_tokens=STRIDE, device=DEV)
dt._alloc_memory_pool(None, worker)
flags = dt._state['flags']
assert (flags == 1).all(), 'initial flags must be all 1'

# 1. compact bs==1 full-block: confidence [0.8, 0.5, 0.4, 0.9, 0.9] -> survival [0.8, 0.4, 0.16, ...] -> keep=2 -> cap=3
planner = NS(mode_value='compact')
layout_b1 = _FakeLayout([6], graph_num_tokens=6, full_block=True, total_known=6)
conf = torch.tensor([[0.8, 0.5, 0.4, 0.9, 0.9]], dtype=torch.float32, device=DEV)
out_layout = dt._schedule_layout(lambda self, **kw: layout_b1, planner, confidence=conf)
assert out_layout is layout_b1
assert dt._state['trunc'] is True
assert dt._state['caps'][0].item() == 3, f"expected cap=3, got {dt._state['caps'][0].item()}"

# begin_step must overwrite verify_lens_buf[:1] with [3]
epilogue = NS(verify_lens_buf=torch.full((8,), 6, dtype=torch.int32, device=DEV))
dt._begin_step(None, epilogue, layout_b1.verify_lens)
assert epilogue.verify_lens_buf[0].item() == 3

# run_compact must set flags[:6] = [1, 1, 1, 0, 0, 0] inside call and restore to all 1 after
seen_flags = []
def _fake_exec(self, *a, **kw):
    seen_flags.append(flags[:6].cpu().tolist())
    return 'ok'

assert dt._run_with_flags(_fake_exec, NS(), layout=layout_b1) == 'ok'
assert seen_flags[-1] == [1, 1, 1, 0, 0, 0], f'unexpected flags during compact bs=1: {seen_flags[-1]}'
assert flags[:6].cpu().tolist() == [1, 1, 1, 1, 1, 1], 'flags not restored after compact bs=1'

# _accept and _observe_acceptance must receive cutoff_layout with verify_lens=[3]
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

# 2. compact bs==2 non-full-block with padding: verify_lens=[4, 3] (sum=7) inside graph_num_tokens=12
layout_b2_pad = _FakeLayout([4, 3], graph_num_tokens=12, full_block=False, total_known=None)
conf2 = torch.full((2, GAMMA), 0.1, dtype=torch.float32, device=DEV)
dt._schedule_layout(lambda self, **kw: layout_b2_pad, planner, confidence=conf2)
assert dt._state['trunc'] is False, 'bs=2 compact must not activate survival truncation'
assert dt._state['caps'][0].item() == STRIDE, 'caps must reset to stride on untruncated step'

seen_pad = []
def _fake_exec_pad(self, *a, **kw):
    seen_pad.append(flags[:12].cpu().tolist())
    return 'pad_ok'

assert dt._run_with_flags(_fake_exec_pad, NS(), layout=layout_b2_pad) == 'pad_ok'
assert seen_pad[-1] == [1] * 7 + [0] * 5, f'unexpected padded flags: {seen_pad[-1]}'
assert flags[:12].cpu().tolist() == [1] * 12, 'padded flags not restored'

# 3. compact bs==2 full-block: no truncation, no padding
layout_b2_full = _FakeLayout([6, 6], graph_num_tokens=12, full_block=True, total_known=12)
dt._schedule_layout(lambda self, **kw: layout_b2_full, planner, confidence=conf2)
seen_full = []
dt._run_with_flags(lambda self, *a, **kw: seen_full.append(flags[:12].cpu().tolist()), NS(), layout=layout_b2_full)
assert seen_full[-1] == [1] * 12

# 4. static mode bs==2: survival truncation still applies per request
static_planner = NS(mode_value='static')
conf_s = torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.9, 0.1, 0.1]], dtype=torch.float32, device=DEV)
dt._schedule_layout(lambda self, **kw: None, static_planner, confidence=conf_s)
assert dt._state['trunc'] is True
assert dt._state['caps'][:2].cpu().tolist() == [2, 4]   # min keep=1 -> cap 2; 3 drafts survive -> cap 4
seen_static = []
dt._run_with_flags(lambda self, *a, **kw: seen_static.append(flags[:12].cpu().tolist()), NS())
assert seen_static[-1] == [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], f'unexpected static flags: {seen_static[-1]}'
assert flags[:12].cpu().tolist() == [1] * 12

print('DSPARK-TRUNCATE-COMPACT-CHECK PASS')
