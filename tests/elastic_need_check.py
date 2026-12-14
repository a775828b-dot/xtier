"""Checks of the elastic expert cache's learnt needs (xtier/cache/elastic.py Governor.learn / predict), CPU only: a
long session's large needs do not raise a short prompt's (2026-10-26: after a 490K-token session every new session's
first prefill released all extra slots); a need seen bounds smaller forwards and, scaled by the size and context
ratios, larger ones up to 2x; forwards nothing bounds, unknown contexts and the draft worker's apart predict None.

    python tests/elastic_need_check.py        (from the repository root)
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtier.cache import elastic  # noqa: E402

GIB = 2 ** 30
g = object.__new__(elastic.Governor)   # the learnt needs only: no pools, no GPU
g.seen, g.recent, g.small, g.margin, g.extrapolate, g.debug = {}, [], 4096, 1.25, 2.0, False
grid = elastic.Governor._grid

# the console's warm-up (short prompts), then a session grown to about 490K tokens (GLM-5.3, 2026-10-26)
for tokens, ctx, need in [(340, 340, 0.3), (2500, 2500, 0.8), (6800, 6800, 1.5),
                          (1044, 488000, 5.0), (4400, 490000, 6.9), (4602, 450000, 7.0)]:
    g.learn(tokens, False, need * GIB, ctx)


def predict(tokens, ctx, draft=False):
    n = g.predict(tokens, draft, ctx)
    return None if n is None else n / GIB


assert grid(6800) <= 6800 < grid(6800) * 2 ** (1 / 8) and grid(4096) == 4096
# a new session's first prefill: the warm-up's 6.8K prompt scaled linearly + additive context, not the long session's 7 GiB
short = predict(6700, 6700)
long = predict(4400, 495000)
assert long >= 6.9 * 1.25 and short < 0.35 * long, (short, long)
# a need bounds smaller forwards cleanly, and short prompts stay tiny
assert predict(300, 300) <= 0.3 * 1.25 + 1e-6
assert predict(2400, 2400) <= 0.8 * 1.25 + 1e-6
# unseen large prefills (> small) and unknown contexts still return None conservatively; draft stays isolated from target seen
assert predict(20000, 20000) is None and predict(340, None) is None and predict(5000, 5000, draft=True) is None
# cold-start small prompts (<= small) get a conservative finite prior instead of dumping all elastic slots
g_cold = object.__new__(elastic.Governor)
g_cold.seen, g_cold.recent, g_cold.small, g_cold.margin, g_cold.extrapolate, g_cold.debug = {}, [], 1024, 1.25, 2.0, False
for tok in (57, 105, 206, 687):
    p = g_cold.predict(tok, False, tok)
    assert p is not None and 0.2 * GIB <= p <= 4.0 * GIB, (tok, p)
    pd = g_cold.predict(tok, True, tok)
    assert pd is not None and 0.2 * GIB <= pd <= 1.5 * GIB, (tok, pd)
assert g_cold.predict(4096, False, 4096) is None
# decoupled token vs context: a 42K cold prefill must NOT force a 687-tok cached turn at 42.6K ctx to predict 17+ GiB
g_agent = object.__new__(elastic.Governor)
g_agent.seen, g_agent.recent, g_agent.small, g_agent.margin, g_agent.extrapolate, g_agent.debug = {}, [], 1024, 1.25, 2.0, False
g_agent.learn(41988, False, 17.3 * GIB, 41988)
p_turn = g_agent.predict(687, False, 42671)
assert p_turn is not None and p_turn < 4.5 * GIB, p_turn / GIB
g_agent.learn(687, False, 1.4 * GIB, 42671)
p_turn_120k = g_agent.predict(800, False, 120000)
assert p_turn_120k is not None and p_turn_120k < 4.0 * GIB, p_turn_120k / GIB
# a real 48K chunk at 500K ctx still predicts >= 22 GiB (100% OOM-safe)
p_big = g_agent.predict(49152, False, 500000)
assert p_big is not None and p_big >= 22.0 * GIB, p_big / GIB
# the small forwards' needs for the growth buffer
assert g.recent == [0.3 * GIB, 0.8 * GIB, 5.0 * GIB]
# at most 1024 sizes and contexts are kept, the oldest go
rng = random.Random(0)
for _ in range(5000):
    g.learn(rng.randint(1, 16384), True, GIB, rng.randint(1, 524288))
assert len(g.seen[True]) == 1024
# warm-allocator chunk 2 must not undercut cold-allocator chunk 1
g2 = object.__new__(elastic.Governor)
g2.seen, g2.recent, g2.small, g2.margin, g2.extrapolate, g2.debug = {}, [], 4096, 1.25, 2.0, False
g2.learn(49152, False, 16.92 * GIB, 49152)
g2.learn(49152, False, 10.29 * GIB, 98304)
g2.learn(43444, False, 9.04 * GIB, 141748)   # warm tail chunk smaller in tokens must not undercut cold 48K
assert g2.predict(49152, False, 49152) >= 16.92 * GIB * 1.25 - 1
assert g2.predict(49152, False, 98304) >= 16.92 * GIB * 1.25 - 1

# torch_guard: compute cap = (total - non_torch_base - guard) / total, skip when disabled or too tight
import torch
_orig_info = torch.cuda.mem_get_info
_orig_res = torch.cuda.memory_reserved
_orig_set = torch.cuda.set_per_process_memory_fraction
try:
    calls = []
    torch.cuda.mem_get_info = lambda dev=0: (20 * GIB, 71 * GIB)
    torch.cuda.memory_reserved = lambda dev=0: 18 * GIB
    torch.cuda.set_per_process_memory_fraction = lambda f, d=0: calls.append((f, d))
    g2 = elastic.Governor.__new__(elastic.Governor)
    g2.device = 0
    g2.extra = 0
    g2.pools = []
    g2.row = []
    g2.torch_guard = 0.0
    g2._guard_frac = 1.0
    g2.debug = False
    g2.apply_torch_guard()
    assert calls == [], f'guard disabled should not set fraction: {calls}'
    g2.torch_guard = 1.6 * GIB
    g2.apply_torch_guard()
    # non_torch_base = (71 - 20) - 18 = 33 GiB; budget = 71 - 33 - 1.6 = 36.4 GiB -> frac = 36.4 / 71
    assert len(calls) == 1 and abs(calls[0][0] - 36.4 / 71.0) < 1e-6, calls
    # Calling again with same state is a no-op (<0.002 hysteresis)
    g2.apply_torch_guard()
    assert len(calls) == 1
finally:
    torch.cuda.mem_get_info = _orig_info
    torch.cuda.memory_reserved = _orig_res
    torch.cuda.set_per_process_memory_fraction = _orig_set

print('elastic needs ok: tightest bound from the needs seen, short prompts unaffected by a long session')
