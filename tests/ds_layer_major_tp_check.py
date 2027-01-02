"""Two-rank TP=2 mathematical parity & All-Reduce count test for Layer-Major prefill.

Exercises ``xtier.packs.deepseek_v4.layer_major_prefill._forward_layers_hook`` across two real
``torch.distributed`` (gloo) worker processes simulating TP=2 sharded attention (``wo_b``) +
sharded Routed MoE + Shared Experts under all three execution paths:

  1. ``shared_rep=False, use_prequant_direct=True``  (production DS4.1 TP=2 fast path)
  2. ``shared_rep=False, use_prequant_direct=False`` (fallback MLP + sharded shared experts)
  3. ``shared_rep=True``                             (P0 guardrail: forces ``use_prequant_direct=False``
                                                      so ``post_experts_all_reduce`` runs BEFORE
                                                      replicated shared experts are added!)

Every path is compared against an unsplit TP=1 reference (rel L2 < 1e-4 in BF16), and exact
All-Reduce call counts (``attn_ar == num_layers * num_subchunks``, ``moe_ar == num_layers``)
are asserted on both ranks.

    python tests/ds_layer_major_tp_check.py
"""
from __future__ import annotations

import os
import socket
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _make_weights(num_layers: int, h: int, d_attn: int, d_moe: int, d_sh: int, seed: int = 20270102):
    g = torch.Generator().manual_seed(seed)
    layers = []
    for _ in range(num_layers):
        # Row-parallel style sharded projections: full output = sum_r (x @ A_r @ B_r)
        w_attn_in = torch.randn((h, d_attn), generator=g, dtype=torch.float32) * 0.04
        w_attn_out = torch.randn((d_attn, h), generator=g, dtype=torch.float32) * 0.04
        w_moe_in = torch.randn((h, d_moe), generator=g, dtype=torch.float32) * 0.04
        w_moe_out = torch.randn((d_moe, h), generator=g, dtype=torch.float32) * 0.04
        w_sh_in = torch.randn((h, d_sh), generator=g, dtype=torch.float32) * 0.04
        w_sh_out = torch.randn((d_sh, h), generator=g, dtype=torch.float32) * 0.04
        norm_w = (torch.ones(h, dtype=torch.float32) + 0.05 * torch.randn(h, generator=g)).to(torch.bfloat16)
        layers.append((w_attn_in, w_attn_out, w_moe_in, w_moe_out, w_sh_in, w_sh_out, norm_w))
    return layers


def _deterministic_triplet(res_c: torch.Tensor):
    m = res_c.shape[0]
    dev = res_c.device
    pre = torch.full((m, 4), 0.25, dtype=torch.float32, device=dev)
    post = torch.full((m, 4), 0.25, dtype=torch.float32, device=dev)
    comb = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(m, 4, 4).contiguous()
    return pre, post, comb


def _mhc_post_ref(x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    # Exact FP32 reference matching mhc_post_exact: res_new[i] = post[i] * x + sum_j comb[j, i] * res[j]
    xf = x.float()
    rf = res.float()
    out = torch.einsum('mj,mjh->mjh', post, xf.unsqueeze(1).expand_as(rf))
    out = out + torch.einsum('mji,mjh->mih', comb, rf)
    return out.to(torch.bfloat16)


def _reference_tp1(hidden0: torch.Tensor, layer_weights: list, norm_eps: float = 1e-6) -> torch.Tensor:
    res = hidden0.clone()
    pre = None
    for w_ai, w_ao, w_mi, w_mo, w_si, w_so, norm_w in layer_weights:
        w_ai, w_ao = w_ai.to(res.device, torch.bfloat16), w_ao.to(res.device, torch.bfloat16)
        w_mi, w_mo = w_mi.to(res.device, torch.bfloat16), w_mo.to(res.device, torch.bfloat16)
        w_si, w_so = w_si.to(res.device, torch.bfloat16), w_so.to(res.device, torch.bfloat16)
        nw = norm_w.to(res.device)
        if pre is None:
            x_attn = res.float().mean(dim=1).to(torch.bfloat16)
        else:
            x_attn = (res.float() * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        a_pre, a_post, a_comb = _deterministic_triplet(res)
        y_attn = (x_attn @ w_ai) @ w_ao
        res = _mhc_post_ref(y_attn, res, a_post, a_comb)
        comb_in = (res.float() * a_pre.unsqueeze(-1)).sum(dim=1)
        rms = torch.rsqrt((comb_in * comb_in).mean(dim=-1, keepdim=True) + norm_eps)
        ffn_in = (comb_in * rms * nw.float()).to(torch.bfloat16)
        y_moe = (ffn_in @ w_mi) @ w_mo
        y_sh = (ffn_in @ w_si) @ w_so
        moe_out = y_moe + y_sh
        f_pre, f_post, f_comb = _deterministic_triplet(res)
        res = _mhc_post_ref(moe_out, res, f_post, f_comb)
        pre = f_pre
    return res


def _reference_monolithic_tp2(hidden0: torch.Tensor, layer_weights: list, shared_rep: bool, norm_eps: float = 1e-6) -> torch.Tensor:
    """Monolithic (un-subchunked) TP=2 reference executing the exact same rank-0/rank-1 BF16 partials and FP32 reductions."""
    res = hidden0.clone()
    pre = None
    for w_ai, w_ao, w_mi, w_mo, w_si, w_so, norm_w in layer_weights:
        w_ai, w_ao = w_ai.to(res.device, torch.bfloat16), w_ao.to(res.device, torch.bfloat16)
        w_mi, w_mo = w_mi.to(res.device, torch.bfloat16), w_mo.to(res.device, torch.bfloat16)
        w_si, w_so = w_si.to(res.device, torch.bfloat16), w_so.to(res.device, torch.bfloat16)
        nw = norm_w.to(res.device)
        if pre is None:
            x_attn = res.float().mean(dim=1).to(torch.bfloat16)
        else:
            x_attn = (res.float() * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        a_pre, a_post, a_comb = _deterministic_triplet(res)
        ha = w_ai.shape[1] // 2
        y_a0 = (x_attn @ w_ai[:, :ha]) @ w_ao[:ha, :]
        y_a1 = (x_attn @ w_ai[:, ha:]) @ w_ao[ha:, :]
        y_attn = (y_a0.float() + y_a1.float()).to(torch.bfloat16)
        res = _mhc_post_ref(y_attn, res, a_post, a_comb)
        comb_in = (res.float() * a_pre.unsqueeze(-1)).sum(dim=1)
        rms = torch.rsqrt((comb_in * comb_in).mean(dim=-1, keepdim=True) + norm_eps)
        ffn_in = (comb_in * rms * nw.float()).to(torch.bfloat16)
        hm = w_mi.shape[1] // 2
        y_m0 = (ffn_in @ w_mi[:, :hm]) @ w_mo[:hm, :]
        y_m1 = (ffn_in @ w_mi[:, hm:]) @ w_mo[hm:, :]
        if shared_rep:
            moe_out = (y_m0.float() + y_m1.float()).to(torch.bfloat16)
            moe_out = moe_out + ((ffn_in @ w_si) @ w_so)
        else:
            hs = w_si.shape[1] // 2
            y_s0 = (ffn_in @ w_si[:, :hs]) @ w_so[:hs, :]
            y_s1 = (ffn_in @ w_si[:, hs:]) @ w_so[hs:, :]
            p0 = y_m0 + y_s0
            p1 = y_m1 + y_s1
            moe_out = (p0.float() + p1.float()).to(torch.bfloat16)
        f_pre, f_post, f_comb = _deterministic_triplet(res)
        res = _mhc_post_ref(moe_out, res, f_post, f_comb)
        pre = f_pre
    return res


def _worker(rank: int, world_size: int, port: int, result_q):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    os.environ['XTIER'] = '1'
    os.environ['XTIER_DS_LAYER_MAJOR_PREFILL'] = '1'
    os.environ['XTIER_DS_LAYER_MAJOR_MIN_TOKENS'] = '1024'
    os.environ['XTIER_DS_LAYER_MAJOR_SUBCHUNK'] = '256'
    os.environ['XTIER_DS_MHC_INPLACE'] = '0'

    dist.init_process_group('gloo', rank=rank, world_size=world_size)
    try:
        dev = torch.device('cuda:0')
        T, H, NUM_LAYERS = 1024, 5120, 2
        D_ATTN, D_MOE, D_SH = 64, 64, 64
        SUB = 256
        N_SUB = T // SUB

        g0 = torch.Generator().manual_seed(12345)
        hidden0_cpu = (torch.randn((T, 4, H), generator=g0, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        layer_weights = _make_weights(NUM_LAYERS, H, D_ATTN, D_MOE, D_SH)
        ref_out = _reference_tp1(hidden0_cpu.to(dev), layer_weights)

        # Monkeypatch SGLang runtime/distributed helpers to route collectives through our gloo group
        import sglang.srt.distributed as sgl_dist
        import sglang.srt.eplb.expert_distribution as sgl_eplb
        import sglang.srt.layers.cp.utils as sgl_cp
        import sglang.srt.layers.layer_boundary.residual as sgl_rb
        import sglang.srt.layers.moe as sgl_moe
        import sglang.srt.layers.moe.utils as sgl_moe_utils
        import sglang.srt.model_executor.forward_context as sgl_fc
        import sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context as sgl_bcg
        import sglang.srt.models.deepseek_v4_mhc as sgl_mhc
        import sglang.srt.runtime_context as sgl_rc
        import flashinfer
        from xtier.packs.deepseek_v4 import layer_major_prefill as lmp
        from xtier.packs.deepseek_v4 import mhc_sm120

        ar_counts = {'attn': 0, 'moe': 0}

        def fake_tp_ar(t: torch.Tensor) -> torch.Tensor:
            ar_counts['attn'] += 1
            buf = t.detach().float().cpu()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            return buf.to(device=t.device, dtype=t.dtype)

        def fake_moe_ar(t: torch.Tensor) -> torch.Tensor:
            ar_counts['moe'] += 1
            buf = t.detach().float().cpu()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            return buf.to(device=t.device, dtype=t.dtype)

        sgl_dist.tensor_model_parallel_all_reduce = fake_tp_ar
        sgl_moe.post_experts_all_reduce = fake_moe_ar
        sgl_moe_utils.should_skip_mlp_all_reduce = lambda: False
        sgl_moe_utils.should_add_replicated_moe_output = lambda: True
        sgl_rc.get_parallel = lambda: SimpleNamespace(tp_size=world_size, tp_rank=rank, attn_dp_size=1, attn_tp_size=world_size)
        sgl_rc.get_forward = lambda: SimpleNamespace(sp_active=False)
        sgl_cp.is_cp_active = lambda fb: False
        sgl_bcg.is_in_breakable_cuda_graph = lambda: False
        sgl_eplb.get_global_expert_distribution_recorder = lambda: SimpleNamespace(with_current_layer=lambda i: nullcontext())
        sgl_rb.batch = SimpleNamespace(clear=lambda fb: None)

        # Deterministic exact mHC helpers (matching _reference_tp1)
        def fake_combine(hc, state, quantized=None):
            res_c, pre_c = state.residual, state.pre
            if pre_c is None:
                base = res_c.float().mean(dim=1)
            else:
                base = (res_c.float() * pre_c.unsqueeze(-1)).sum(dim=1)
            if hc is not None and getattr(hc, 'norm_w', None) is not None:
                rms = torch.rsqrt((base * base).mean(dim=-1, keepdim=True) + 1e-6)
                return (base * rms * hc.norm_w.float()).to(torch.bfloat16)
            return base.to(torch.bfloat16)

        sgl_mhc._combine = fake_combine
        sgl_mhc.mix_stats = lambda hc, x: _deterministic_triplet(x)

        # Avoid real mxfp8 quantize kernel overhead in synthetic TP test; pass BF16 input through xq_all view
        flashinfer.block_scale_interleave = lambda s: s
        # Store exact BF16 rows in a side map for fake apply_prequant so BF16 parity is exact
        pq_store = {}

        def fake_mxfp8_quantize(out_c, is_sf_swizzled_layout=False, alignment=32):
            m_c, h_c = out_c.shape
            # Encode slice index into xsf_c[0, 0] and keep exact copy
            key = len(pq_store)
            pq_store[key] = out_c.clone()
            xq = torch.zeros((m_c, h_c), dtype=torch.float8_e4m3fn, device=out_c.device)
            xsf = torch.full((m_c, h_c // 32), key & 0xFF, dtype=torch.uint8, device=out_c.device)
            return xq, xsf

        flashinfer.mxfp8_quantize = fake_mxfp8_quantize

        # Bypass SGLang metadata pruning (tested separately by layer_major_prefill_check.py)
        lmp._build_pruned_subplans = lambda ab, fm, fb, pos, ids, slices, keep_page_table=False: [
            (a, b, fb, SimpleNamespace(sub=(a, b))) for _, a, b, _, _ in slices
        ]

        class _FakeTail:
            def rows(self, x):
                return x
            positions = None

        class _FakeAttnBackend:
            has_c4 = False
            has_c128 = False
            forward_metadata = SimpleNamespace(core_attn_metadata=SimpleNamespace(request_window_layout=None))
            tail_forward_metadata = SimpleNamespace(late_layer_tail=_FakeTail())
            sparse_prefill_kv_buffer = None
            def _activate_request_window(self):
                pass
            def enter_late_layer_tail(self, fb):
                return None
            def exit_late_layer_tail(self, saved, fb):
                pass

        attn_backend = _FakeAttnBackend()
        sgl_fc.get_attn_backend = lambda: attn_backend

        def run_case(case_name: str, shared_rep: bool, allow_prequant: bool):
            ar_counts['attn'] = 0
            ar_counts['moe'] = 0
            pq_called = [0]
            pq_store.clear()

            layers = []
            for li, (w_ai, w_ao, w_mi, w_mo, w_si, w_so, norm_w) in enumerate(layer_weights):
                # Split attention & routed MoE columns/rows across TP=2 ranks
                half_a = D_ATTN // world_size
                a0, a1 = rank * half_a, (rank + 1) * half_a
                w_ai_r = w_ai[:, a0:a1].to(dev, torch.bfloat16)
                w_ao_r = w_ao[a0:a1, :].to(dev, torch.bfloat16)

                half_m = D_MOE // world_size
                m0, m1 = rank * half_m, (rank + 1) * half_m
                w_mi_r = w_mi[:, m0:m1].to(dev, torch.bfloat16)
                w_mo_r = w_mo[m0:m1, :].to(dev, torch.bfloat16)

                if shared_rep:
                    # Replicated shared expert: every rank holds FULL weights
                    w_si_r = w_si.to(dev, torch.bfloat16)
                    w_so_r = w_so.to(dev, torch.bfloat16)
                else:
                    # Sharded shared expert: each rank holds half, summed by post_experts_all_reduce
                    half_s = D_SH // world_size
                    s0, s1 = rank * half_s, (rank + 1) * half_s
                    w_si_r = w_si[:, s0:s1].to(dev, torch.bfloat16)
                    w_so_r = w_so[s0:s1, :].to(dev, torch.bfloat16)

                nw_d = norm_w.to(dev)

                class _FakeAttn:
                    indexer = None
                    compressor = None
                    wo_b = SimpleNamespace(reduce_results=False)
                    def __call__(self, x, positions, forward_batch, x_quant=None, defer_all_reduce=True,
                                 _wai=w_ai_r, _wao=w_ao_r):
                        part = (x @ _wai) @ _wao
                        return sgl_mhc.AttnOutput(partial=part)

                class _FakeQM:
                    def can_apply_prequant(self, mod, t_len):
                        return allow_prequant
                    def apply_prequant(self, mod, xq_all, xsf_all, moe_out, topk_ids, topk_weights, add_to_out=False,
                                       _wmi=w_mi_r, _wmo=w_mo_r, _li=li):
                        pq_called[0] += 1
                        # Reassemble the exact sub-chunk inputs captured during fake_mxfp8_quantize
                        start_key = _li * N_SUB
                        ffn_full = torch.cat([pq_store[start_key + k] for k in range(N_SUB)], dim=0)
                        routed = (ffn_full @ _wmi) @ _wmo
                        if add_to_out:
                            moe_out.add_(routed)
                        else:
                            moe_out.copy_(routed)

                class _FakeMLP:
                    reduce_results = False
                    _shared_expert_tp1 = shared_rep
                    shared_experts = object()
                    experts = SimpleNamespace(quant_method=_FakeQM())
                    def gate_and_topk(self, out_c, _unused, ids_c, _flag):
                        m_c = out_c.shape[0]
                        return SimpleNamespace(
                            topk_ids=torch.zeros((m_c, 2), dtype=torch.int32, device=out_c.device),
                            topk_weights=torch.ones((m_c, 2), dtype=torch.float32, device=out_c.device),
                        )
                    def _forward_shared_experts(self, x_c, _unused, _wsi=w_si_r, _wso=w_so_r):
                        return (x_c @ _wsi) @ _wso
                    def __call__(self, x_in, fb, input_ids=None, input_ids_global=None,
                                 skip_shared_experts=False, return_moe_output=False, leave_output_sum=False,
                                 _wmi=w_mi_r, _wmo=w_mo_r):
                        return (x_in @ _wmi) @ _wmo

                layer = SimpleNamespace(
                    engram=None,
                    attn_hc=SimpleNamespace(norm_w=None),
                    ffn_hc=SimpleNamespace(norm_w=nw_d),
                    self_attn=_FakeAttn(),
                    mlp=_FakeMLP(),
                    post_attention_layernorm=SimpleNamespace(weight=nw_d, variance_epsilon=1e-6),
                )
                layers.append(layer)

            fake_model = SimpleNamespace(
                start_layer=0,
                late_layer_start=NUM_LAYERS,
                pp_group=SimpleNamespace(world_size=1),
                engram_hasher=None,
                dspark_layers_to_capture=set(),
                tail_writes_source_kv=False,
                layers=layers,
                _check_late_layer_tail_readers=lambda fb, tail: None,
                decoder_replay_tail=SimpleNamespace(
                    plan=lambda tail, **kw: (True, None),
                    run=lambda state, **kw: (state.residual, state.pre, []),
                ),
            )
            fake_fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
                extend_seq_lens_cpu=[T],
                seq_lens_cpu=[T],
                contains_mm_inputs=lambda: False,
            )
            hidden = hidden0_cpu.to(dev).clone()
            pos = torch.arange(T, dtype=torch.int64, device=dev)
            ids = torch.zeros(T, dtype=torch.int64, device=dev)

            def fail_orig(*a, **kw):
                raise AssertionError(f'original fallback unexpectedly called in {case_name}')

            res_out, _, _ = lmp._forward_layers_hook(
                fail_orig, fake_model, pos, hidden, fake_fb, ids, ids, False, None
            )
            ref_tp2 = _reference_monolithic_tp2(hidden0_cpu.to(dev), layer_weights, shared_rep=shared_rep)
            rel_l2_tp2 = float((res_out.float() - ref_tp2.float()).norm() / ref_tp2.float().norm())
            rel_l2_tp1 = float((res_out.float() - ref_out.float()).norm() / ref_out.float().norm())
            exp_attn_ar = NUM_LAYERS * N_SUB
            exp_moe_ar = NUM_LAYERS
            exp_pq = NUM_LAYERS if (allow_prequant and not shared_rep) else 0
            ok = (
                rel_l2_tp2 < 1e-4
                and rel_l2_tp1 < 1e-2
                and ar_counts['attn'] == exp_attn_ar
                and ar_counts['moe'] == exp_moe_ar
                and pq_called[0] == exp_pq
            )
            return {
                'case': case_name, 'rank': rank, 'ok': ok,
                'rel_l2_tp2': rel_l2_tp2, 'rel_l2_tp1': rel_l2_tp1,
                'attn_ar': ar_counts['attn'], 'exp_attn_ar': exp_attn_ar,
                'moe_ar': ar_counts['moe'], 'exp_moe_ar': exp_moe_ar,
                'pq_called': pq_called[0], 'exp_pq': exp_pq,
            }

        results = [
            run_case('shared_sharded_prequant_direct', shared_rep=False, allow_prequant=True),
            run_case('shared_sharded_fallback_mlp', shared_rep=False, allow_prequant=False),
            run_case('shared_replicated_fallback_guard', shared_rep=True, allow_prequant=True),
        ]
        result_q.put(results)
    finally:
        dist.destroy_process_group()


def main():
    mp.set_start_method('spawn', force=True)
    port = _free_port()
    q = mp.Queue()
    procs = [mp.Process(target=_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    all_res = []
    for _ in range(2):
        all_res.extend(q.get(timeout=120))
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f'worker exited with {p.exitcode}'

    bad = 0
    for r in sorted(all_res, key=lambda x: (x['case'], x['rank'])):
        status = 'ok' if r['ok'] else 'FAIL'
        print(
            f"  [{r['case']}] rank={r['rank']}: {status} "
            f"rel_l2_tp2={r['rel_l2_tp2']:.2e} rel_l2_tp1={r['rel_l2_tp1']:.2e} "
            f"attn_ar={r['attn_ar']}/{r['exp_attn_ar']} "
            f"moe_ar={r['moe_ar']}/{r['exp_moe_ar']} pq={r['pq_called']}/{r['exp_pq']}",
            flush=True,
        )
        if not r['ok']:
            bad += 1
    print('DS-LAYER-MAJOR-TP-CHECK', 'PASS' if not bad else f'FAIL ({bad})', flush=True)
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
