"""Unit tests for DSpark online SPS calibration (dspark_online.py) and thinking-zone grammar fast-path
(thinking_grammar.py). Requires no model checkpoint.
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject  # noqa: E402
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject  # noqa: E402
from sglang.srt.speculative.dspark_components.dspark_planner import (  # noqa: E402
    DSparkScheduleConfig,
    HostConfidenceBudgetPlanner,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (  # noqa: E402
    build_uninitialized_sps_table,
    is_uninitialized_sps_table,
)
from xtier.packs.speculative import dspark_online, thinking_grammar  # noqa: E402


def _check(cond: bool, msg: str) -> None:
    if not cond:
        print(f'FAIL: {msg}', file=sys.stderr)
        sys.exit(1)


class _MockInnerGrammar(BaseGrammarObject):
    def __init__(self, allowed_token: int = 42):
        super().__init__()
        self.allowed_token = allowed_token
        self.accepted: list[int] = []
        self.fill_calls = 0

    def accept_token(self, token: int):
        self.accepted.append(int(token))

    def rollback(self, k: int):
        if k > 0:
            del self.accepted[-k:]

    def is_terminated(self) -> bool:
        return False

    def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device) -> torch.Tensor:
        return torch.full((batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        self.fill_calls += 1
        vocab_mask[idx].zero_()
        vocab_mask[idx, self.allowed_token // 32] = 1 << (self.allowed_token % 32)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device)

    def apply_vocab_mask(self, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        pass

    def copy(self):
        c = _MockInnerGrammar(self.allowed_token)
        c.accepted = list(self.accepted)
        return c

    def try_accept_tokens(self, tokens):
        return True


def test_online_sps():
    # Build a minimal mock DSparkVerifyPlanner with HostConfidenceBudgetPlanner on an uninitialized flat table
    pool = types.SimpleNamespace(
        req_to_token=torch.zeros((16, 1), dtype=torch.int32),
        req_generation=torch.ones((16,), dtype=torch.int64),
    )
    runner = types.SimpleNamespace(req_to_token_pool=pool)
    cfg = DSparkScheduleConfig(gamma=5)
    init_table = build_uninitialized_sps_table(max_batch_tokens=24)
    _check(is_uninitialized_sps_table(init_table), 'expected uninitialized table')
    bp = HostConfidenceBudgetPlanner(sps_table=init_table, cfg=cfg, model_runner=runner, relay_lag_steps=0)
    bp.lag_steps = 1
    bp.carry_steps = 0

    planner = types.SimpleNamespace(
        verify_num_draft_tokens=6,
        _budget_planner=bp,
        _is_verify_all=True,
    )
    planner.set_forced_budget_frac = lambda f: setattr(bp, 'forced_budget_frac', f)

    cal = dspark_online._OnlineSpsCalibrator(planner, max_reqs=4)
    # Simulate realistic step costs: M<=6 takes 25 ms, M=12 takes 39 ms, M=18 takes 50 ms, M=24 takes 72 ms
    synthetic_costs = {4: 24.5, 6: 25.2, 10: 38.0, 12: 39.5, 18: 50.0, 24: 72.0}
    for step_idx in range(1, 20):
        rec = cal.before_step()
        if rec:
            frac = bp.forced_budget_frac or 1.0
            m_tier = max(4, min(24, int(round(24 * frac))))
            # Find nearest synthetic tier
            nearest_m = min(synthetic_costs, key=lambda k: abs(k - m_tier))
            cal.ema_ms[nearest_m] = synthetic_costs[nearest_m]

    _check(cal.calibrated, 'calibrator did not transition to calibrated after warmup steps')
    _check(not planner._is_verify_all, '_is_verify_all must clear once calibrated')
    _check(not is_uninitialized_sps_table(bp.sps_table), 'sps_table remained uninitialized')
    # Monotone check on theta_seconds
    thetas = bp.sps_table.theta_seconds
    _check(all(thetas[i] <= thetas[i + 1] for i in range(len(thetas) - 1)), f'non-monotone theta: {thetas}')

    # Low-confidence bs=4 batch must trim below full budget (4 * 5 = 20 drafts), while high-confidence keeps full
    req_idx = torch.arange(4, dtype=torch.int64)
    gen = torch.ones(4, dtype=torch.int64)
    low_conf = torch.full((4, 5), 0.25, dtype=torch.float32)
    high_conf = torch.full((4, 5), 0.99, dtype=torch.float32)
    b_low = bp.compute_budget(confidence=low_conf, generation=gen, current_generation=gen, req_pool_indices_cpu=req_idx)
    b_high = bp.compute_budget(confidence=high_conf, generation=gen, current_generation=gen, req_pool_indices_cpu=req_idx)
    _check(b_low < b_high and b_high >= 14, f'expected low-conf budget < high-conf=20, got low={b_low}, high={b_high}')


def test_thinking_grammar_fastpath():
    from sglang.srt.sampling import grammar_mask as gm

    inner = _MockInnerGrammar(allowed_token=42)
    rg = ReasonerGrammarObject(
        grammar=inner,
        think_end_ids=[900, 901],  # 2-token </think>
        max_think_tokens=-1,
        enable_token_filter=False,
        allocate_vocab_mask_fn=inner.allocate_vocab_mask,
        move_vocab_mask_fn=inner.move_vocab_mask,
        apply_vocab_mask_fn=inner.apply_vocab_mask,
        tool_start_ids=[950, 951],
    )
    rg.maybe_init_reasoning(True)
    _check(rg._is_thinking(), 'must start in thinking mode')

    # 1. Decode 1-row mask fast path: returns None without calling inner.allocate_vocab_mask
    res_dec = thinking_grammar._build_grammar_mask(gm.build_grammar_mask, [rg, None], vocab_size=1024, device='cpu')
    _check(res_dec is None and inner.fill_calls == 0, 'decode thinking fast-path should return None')

    # 2. Speculative verify fast path when draft tokens do NOT contain final delimiter 901 or 951
    class _FakeTree:
        def __init__(self, toks):
            self._toks = torch.tensor(toks, dtype=torch.int64)
            n = self._toks.shape[1]
            self._next = torch.tensor([[i + 1 if i + 1 < n else -1 for i in range(n)]], dtype=torch.int64)
            self._sib = torch.full((1, n), -1, dtype=torch.int64)

        def resolve(self):
            return self._next, self._sib, self._toks

    req = types.SimpleNamespace(grammar=rg)
    sinfo = types.SimpleNamespace(vocab_size=1024)
    barrier_runs = [0]

    def _barrier():
        barrier_runs[0] += 1

    # Even if first token of </think> (900) appears, without 901 reasoning cannot close -> returns None!
    m1 = thinking_grammar._build_grammar_vocab_mask(
        gm.build_grammar_vocab_mask,
        reqs=[req],
        tree=_FakeTree([[0, 11, 900, 22]]),
        sampling_info=sinfo,
        device='cpu',
        barrier=_barrier,
    )
    _check(m1 is None and barrier_runs[0] == 1 and inner.fill_calls == 0, 'spec thinking fast-path failed to elide mask')

    # 3. Exact boundary burst: draft tokens include [0, 900, 901, 42] -> closes </think> at idx 2, MUST build mask!
    m2 = thinking_grammar._build_grammar_vocab_mask(
        gm.build_grammar_vocab_mask,
        reqs=[req],
        tree=_FakeTree([[0, 900, 901, 42]]),
        sampling_info=sinfo,
        device='cpu',
        barrier=_barrier,
    )
    _check(m2 is not None and barrier_runs[0] == 2 and inner.fill_calls >= 1,
           'boundary burst containing </think> must fall through and build inner grammar mask')
    # Verify row 2 (right after 901 closes </think>) only allows token 42!
    row2 = m2.vocab_mask[2]
    allowed_42 = bool((int(row2[42 // 32]) >> (42 % 32)) & 1)
    allowed_43 = bool((int(row2[43 // 32]) >> (43 % 32)) & 1)
    _check(allowed_42 and not allowed_43, f'post-</think> row mask wrong: 42={allowed_42}, 43={allowed_43}')
    # Verify rg rolled back cleanly to thinking state!
    _check(rg._is_thinking(), 'ReasonerGrammarObject must still be in thinking state after speculative tree walk')

    # 4. Once committed past </think>, decode fast-path must NOT elide mask
    rg.accept_token(900)
    rg.accept_token(901)
    _check(not rg._is_thinking(), 'must exit thinking after accepting 900, 901')
    res_gen = thinking_grammar._build_grammar_mask(gm.build_grammar_mask, [rg], vocab_size=1024, device='cpu')
    _check(res_gen is not None, 'generation phase must build real grammar mask')


if __name__ == '__main__':
    test_online_sps()
    test_thinking_grammar_fastpath()
    print('SPEC-ONLINE-GRAMMAR-CHECK PASS')
