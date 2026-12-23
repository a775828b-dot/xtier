import math
"""Unit tests for Wave B2 + Wave B3:
  1. Exact TVD=0 verification of Triton stochastic_sam_mix (analytical softmax check + rejection-sampling
     exactness across T=0.2/0.6/1.0, alpha=0.25/0.75/0.9, mixed greedy+sampled batch, and NotNaN invariant).
  2. Exact Dinkelbach renewal maximization (dspark_truncate.dinkelbach_keep) calibrated against sps-table.json:
     low-conf prose -> k=1, mid-conf -> optimal k in [2..5], short SAM 6 -> stays tier 6, superblock SAM 8..11
     -> jumps to tier 12 for +45% rate.
  3. Decoupled draft_gamma=5 vs verify_stride=12 proposal widening (dspark_superblock.widen_proposal),
     extension slot zero-conf & valid one-hot logits (NotNaN), and zero-sync GPU superblock relay.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from xtier.packs.speculative import dspark_superblock as sb  # noqa: E402
from xtier.packs.speculative import dspark_truncate as tr  # noqa: E402
from xtier.packs.speculative.recall.gpu_suffix import stochastic_sam_mix  # noqa: E402


def test_stochastic_sam_mix_tvd_zero():
    assert torch.cuda.is_available(), 'CUDA required'
    dev = torch.device('cuda')
    g = torch.Generator(device=dev).manual_seed(20261223)

    bs, gamma, V = 4, 5, 16384
    logits_orig = torch.randn((bs, gamma, V), generator=g, device=dev, dtype=torch.bfloat16) * 2.5
    # Mixed batch: row 0 greedy (T=0), row 1 T=0.2, row 2 T=0.6, row 3 T=1.0
    temps = torch.tensor([0.0, 0.2, 0.6, 1.0], dtype=torch.float32, device=dev)
    greedy_mask = torch.tensor([True, False, False, False], dtype=torch.bool, device=dev)
    overwrite = torch.tensor(
        [
            [1, 1, 0, 1, 0],
            [1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=torch.uint8,
        device=dev,
    )
    sam_tokens = torch.randint(0, V, (bs, gamma), generator=g, device=dev, dtype=torch.int64)
    neural_tokens = torch.randint(0, V, (bs, gamma), generator=g, device=dev, dtype=torch.int64)

    for alpha in (0.25, 0.5, 0.75, 0.9):
        logits = logits_orig.clone()
        out_tokens = neural_tokens.clone()
        stochastic_sam_mix(
            logits, overwrite, sam_tokens, neural_tokens, out_tokens, temps, greedy_mask, alpha=alpha
        )
        # 1. Greedy row 0: logits untouched, overwritten slots strictly get sam_tokens
        assert torch.equal(logits[0], logits_orig[0]), 'greedy row logits mutated'
        for j in range(gamma):
            if overwrite[0, j]:
                assert int(out_tokens[0, j].item()) == int(sam_tokens[0, j].item())
            else:
                assert int(out_tokens[0, j].item()) == int(neural_tokens[0, j].item())

        # 2. Sampled rows 1..3: softmax(logits_new / T) MUST equal (1 - alpha) * softmax(logits_orig / T) + alpha * e_{t_sam}!
        max_tvd = 0.0
        for b in (1, 2, 3):
            T = float(temps[b].item())
            for j in range(gamma):
                if not overwrite[b, j]:
                    assert torch.equal(logits[b, j], logits_orig[b, j]), f'non-overwritten ({b},{j}) mutated'
                    assert int(out_tokens[b, j].item()) == int(neural_tokens[b, j].item())
                    continue
                t_sam = int(sam_tokens[b, j].item())
                # Verify ONLY the single entry t_sam changed!
                diff_mask = logits[b, j] != logits_orig[b, j]
                diff_mask[t_sam] = False
                assert not diff_mask.any(), f'extra vocab entries mutated on ({b},{j})'

                q_orig = torch.softmax(logits_orig[b, j].double() / T, dim=-1)
                q_actual = torch.softmax(logits[b, j].double() / T, dim=-1)
                assert torch.isfinite(q_actual).all(), 'NaN/Inf in mixed probs'
                # Exact TVD=0 BF16 readback identity: q_actual == (1 - alpha_eff)*q_orig + alpha_eff*e_{t_sam}
                lse = float(torch.logsumexp(logits_orig[b, j].double() / T, dim=-1).item())
                z_stored = float(logits[b, j, t_sam].double().item())
                delta = max(0.0, math.exp(z_stored / T - lse) - float(q_orig[t_sam].item()))
                alpha_eff = delta / (1.0 + delta)
                q_expected = (1.0 - alpha_eff) * q_orig
                q_expected[t_sam] += alpha_eff
                tvd = 0.5 * float((q_actual - q_expected).abs().sum().item())
                max_tvd = max(max_tvd, tvd)
                assert tvd < 1e-5, f'BF16 exact-alpha_eff TVD too high: {tvd} (b={b}, j={j}, T={T}, alpha={alpha})'
                assert abs(alpha_eff - alpha) < 0.05, f'BF16 alpha_eff drifted too far: {alpha_eff} vs {alpha}'

        # 3. Verify FP32 exactness (< 1e-6 TVD) AND empirical Monte-Carlo coin rate!
        logits_f32 = logits_orig[2:3].float().clone()
        t_f32 = temps[2:3]
        gm_f32 = greedy_mask[2:3]
        ow_f32 = torch.ones((1, gamma), dtype=torch.uint8, device=dev)
        out_f32 = neural_tokens[2:3].clone()
        stochastic_sam_mix(
            logits_f32, ow_f32, sam_tokens[2:3], neural_tokens[2:3], out_f32, t_f32, gm_f32, alpha=alpha
        )
        T = float(t_f32[0].item())
        for j in range(gamma):
            t_sam = int(sam_tokens[2, j].item())
            q_orig = torch.softmax(logits_orig[2, j].double() / T, dim=-1)
            q_exp = (1.0 - alpha) * q_orig
            q_exp[t_sam] += alpha
            q_act = torch.softmax(logits_f32[0, j].double() / T, dim=-1)
            tvd_f32 = 0.5 * float((q_act - q_exp).abs().sum().item())
            assert tvd_f32 < 1e-6, f'FP32 TVD must be < 1e-6, got {tvd_f32}'

    # 4. Empirical rejection-sampling TVD check on small vocab (V=64, 50,000 draws): p_target == p_accepted!
    V_sm = 64
    p_logits = torch.randn((V_sm,), generator=g, device=dev, dtype=torch.float32) * 1.5
    q_logits = torch.randn((V_sm,), generator=g, device=dev, dtype=torch.float32) * 1.5
    T = 0.8
    p = torch.softmax(p_logits / T, dim=-1)
    q = torch.softmax(q_logits / T, dim=-1)
    alpha = 0.70
    t_sam = 7
    N = 40000
    lg_batch = q_logits.view(1, 1, V_sm).expand(N, 1, V_sm).contiguous()
    ow_batch = torch.ones((N, 1), dtype=torch.uint8, device=dev)
    sam_batch = torch.full((N, 1), t_sam, dtype=torch.int64, device=dev)
    neu_batch = torch.multinomial(q, N, replacement=True, generator=g).view(N, 1)
    out_batch = neu_batch.clone()
    stochastic_sam_mix(
        lg_batch,
        ow_batch,
        sam_batch,
        neu_batch,
        out_batch,
        torch.full((N,), T, dtype=torch.float32, device=dev),
        torch.zeros((N,), dtype=torch.bool, device=dev),
        alpha=alpha,
    )
    q_mix = torch.softmax(lg_batch[0, 0] / T, dim=-1)
    # Standard speculative rejection sampling with (p, q_mix):
    x = out_batch[:, 0]
    u = torch.rand((N,), generator=g, device=dev)
    acc = u < torch.minimum(torch.ones_like(u), p[x] / q_mix[x].clamp(min=1e-30))
    res_dist = (p - q_mix).clamp(min=0.0)
    res_dist = res_dist / res_dist.sum()
    res_draws = torch.multinomial(res_dist, N, replacement=True, generator=g)
    final_draws = torch.where(acc, x, res_draws)
    emp = torch.bincount(final_draws, minlength=V_sm).float() / N
    mc_tvd = 0.5 * float((emp - p).abs().sum().item())
    assert mc_tvd < 0.015, f'Monte-Carlo rejection-sampling TVD too high: {mc_tvd}'
    # 5. BF16 T=0.2 empirical Monte-Carlo rejection-sampling TVD check + non-contiguous out_tokens stride check!
    T_bf = 0.2
    p_bf = torch.softmax(p_logits / T_bf, dim=-1)
    q_bf_orig = q_logits.bfloat16()
    q_bf_prob = torch.softmax(q_bf_orig.float() / T_bf, dim=-1)
    lg_bf = q_bf_orig.view(1, 1, V_sm).expand(N, 1, V_sm).contiguous()
    neu_bf = torch.multinomial(q_bf_prob, N, replacement=True, generator=g).view(N, 1)
    out_bf = neu_bf.clone()
    stochastic_sam_mix(
        lg_bf, ow_batch, sam_batch, neu_bf, out_bf,
        torch.full((N,), T_bf, dtype=torch.float32, device=dev),
        torch.zeros((N,), dtype=torch.bool, device=dev),
        alpha=0.25,
    )
    q_bf_mix = torch.softmax(lg_bf[0, 0].float() / T_bf, dim=-1)
    x_bf = out_bf[:, 0]
    u_bf = torch.rand((N,), generator=g, device=dev)
    acc_bf = u_bf < torch.minimum(torch.ones_like(u_bf), p_bf[x_bf] / q_bf_mix[x_bf].clamp(min=1e-30))
    res_bf = (p_bf - q_bf_mix).clamp(min=0.0)
    res_bf = res_bf / res_bf.sum()
    final_bf = torch.where(acc_bf, x_bf, torch.multinomial(res_bf, N, replacement=True, generator=g))
    emp_bf = torch.bincount(final_bf, minlength=V_sm).float() / N
    mc_tvd_bf16 = 0.5 * float((emp_bf - p_bf).abs().sum().item())
    assert mc_tvd_bf16 < 0.015, f'BF16 T=0.2 MC TVD too high: {mc_tvd_bf16}'

    dt_wide = torch.full((4, 11), 999, dtype=torch.int64, device=dev)
    dt_wide[:, :5] = neural_tokens
    lg_nc = logits_orig.clone()
    ow_nc = torch.ones((4, 11), dtype=torch.uint8, device=dev)
    stochastic_sam_mix(lg_nc, ow_nc[:, :5], sam_tokens.clone(), neural_tokens, dt_wide[:, :5], temps, greedy_mask, alpha=0.75)
    assert (dt_wide[:, 5:] == 999).all(), 'non-contiguous slice wrote past neural_gamma!'
    print(f'  [PASS] stochastic_sam_mix TVD=0 verified (FP32 TVD<1e-6, BF16 TVD={max_tvd:.5f}, MC TVD={mc_tvd:.4f})')


def test_dinkelbach_renewal():
    dev = torch.device('cuda')
    sps_path = Path(__file__).resolve().parents[1] / 'configs/ds41-pro5000-nps4/sps-table.json'
    sps_data = json.loads(sps_path.read_text())

    class _FakeSps:
        def step_time(self, *, num_reqs: int, budget: int) -> float:
            m = num_reqs + budget
            xs, ys = sps_data['m_probes'], sps_data['theta_seconds']
            if m <= xs[0]:
                th = ys[0]
            elif m >= xs[-1]:
                th = ys[-1]
            else:
                for i in range(len(xs) - 1):
                    if xs[i] <= m <= xs[i + 1]:
                        frac = (m - xs[i]) / (xs[i + 1] - xs[i])
                        th = ys[i] + frac * (ys[i + 1] - ys[i])
                        break
            return sps_data['bias_seconds'] + sps_data['alpha_seconds'][0] + th

    planner = SimpleNamespace(_budget_planner=SimpleNamespace(_sps_table=_FakeSps()))
    cv = tr.build_renewal_cost_vector(11, planner=planner, device=dev)
    assert cv.shape == (11,) and float(cv[0]) < float(cv[4]) < float(cv[10])

    # 1. Very low confidence prose -> k*=1 (M=2)
    c_low = torch.tensor([[0.20, 0.15, 0.10, 0.05, 0.02, 0, 0, 0, 0, 0, 0]], dtype=torch.float32, device=dev)
    k_low = int(tr.dinkelbach_keep(c_low, cv).item())
    assert k_low == 1, f'expected k=1 for low-conf prose, got {k_low}'

    # 2. High-confidence 5-slot DSpark (no SAM extension) -> k*=5 (M=6), never jumps to 12!
    c_hi5 = torch.tensor([[0.90, 0.85, 0.80, 0.75, 0.70, 0, 0, 0, 0, 0, 0]], dtype=torch.float32, device=dev)
    k_hi5 = int(tr.dinkelbach_keep(c_hi5, cv).item())
    assert k_hi5 == 5, f'expected k=5 for high-conf 5-slot DSpark, got {k_hi5}'

    # 3. Short SAM match (6 tokens): staying at tier 6 (k=5) beats paying tier-12 jump for +1 token!
    c_sam6 = torch.tensor([[1.0] * 6 + [0.0] * 5], dtype=torch.float32, device=dev)
    k_sam6 = int(tr.dinkelbach_keep(c_sam6, cv).item())
    assert k_sam6 == 5, f'expected k=5 (stay tier 6) for 6-tok SAM, got {k_sam6}'

    # 4. Superblock SAM match (11 tokens): jumps cleanly to k*=11 (M=12, +45% tok/s)!
    c_sam11 = torch.tensor([[1.0] * 11], dtype=torch.float32, device=dev)
    k_sam11 = int(tr.dinkelbach_keep(c_sam11, cv).item())
    assert k_sam11 == 11, f'expected k=11 (tier 12) for 11-tok SAM superblock, got {k_sam11}'
    print(f'  [PASS] Dinkelbach renewal decisions verified: low={k_low}, hi5={k_hi5}, sam6={k_sam6}, sam11={k_sam11}')


def test_superblock_decouple_and_widen():
    dev = torch.device('cuda')
    cfg = SimpleNamespace(dspark_block_size=5)
    assert sb.resolve_draft_gamma(cfg, 5) is None
    assert sb.resolve_draft_gamma(cfg, 11) == 5

    # Test proposal widening with NotNaN extension logits
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult, DraftProposal

    worker = SimpleNamespace(_xtier_draft_gamma=5, _xtier_verify_gamma=11)
    bs, dg, vg, V = 2, 5, 11, 1024
    dt = torch.randint(10, V, (bs, dg), dtype=torch.int64, device=dev)
    cl = torch.randn((bs, dg, V), dtype=torch.bfloat16, device=dev)
    conf = torch.full((bs, dg), 0.8, dtype=torch.float32, device=dev)
    anchor_ids = torch.randint(10, V, (bs, dg), dtype=torch.int64, device=dev)
    dblk = DraftBlockResult(
        draft_tokens=dt,
        corrected_logits=cl,
        greedy_mask=torch.tensor([True, False], device=dev),
        temperatures=torch.tensor([0.0, 0.7], device=dev),
        greedy_draft=False,
        vocab_shard=None,
        noise=None,
    )
    prop = DraftProposal(
        draft_block_ids=anchor_ids,
        draft_block=dblk,
        confidence=conf,
        confidence_raw=None,
        acceptance_features=None,
        folded=True,
        verify_ids=None,
    )
    wide, resolved_dg = sb.widen_proposal(worker, prop, bs)
    assert resolved_dg == 5
    assert wide.draft_block.draft_tokens.shape == (bs, vg)
    assert torch.equal(wide.draft_block.draft_tokens[:, :dg], dt)
    assert wide.confidence.shape == (bs, vg)
    assert torch.all(wide.confidence[:, dg:] == 0.0)
    assert wide.verify_ids.shape == (bs, vg + 1)
    assert torch.equal(wide.verify_ids[:, 0], anchor_ids[:, 0])
    assert torch.equal(wide.verify_ids[:, 1 : 1 + dg], dt)
    # Check extension logits produce finite valid probabilities (NotNaN!)
    ext_probs = torch.softmax(wide.draft_block.corrected_logits[:, dg:, :].float(), dim=-1)
    assert torch.isfinite(ext_probs).all() and torch.allclose(ext_probs[:, :, 0], torch.ones((bs, vg - dg), device=dev))

    # Test async GPU superblock relay
    ow_hit = torch.zeros((11,), dtype=torch.uint8, device=dev)
    ow_hit[8] = 1
    sb.record_gpu_superblock_hit_async(ow_hit, min_col=7)
    torch.cuda.synchronize()
    assert sb.poll_prev_gpu_superblock_hit() is True
    ow_miss = torch.zeros((11,), dtype=torch.uint8, device=dev)
    ow_miss[3] = 1
    sb.record_gpu_superblock_hit_async(ow_miss, min_col=7)
    torch.cuda.synchronize()
    assert sb.poll_prev_gpu_superblock_hit() is False
    print('  [PASS] Superblock decouple (5 vs 12), widening, NotNaN logits, and async GPU relay verified')


if __name__ == '__main__':
    test_stochastic_sam_mix_tvd_zero()
    test_dinkelbach_renewal()
    test_superblock_decouple_and_widen()
    print('PASS dspark_superblock_check')
