"""Online SPS step-time auto-calibration for DSpark compact verification (XTIER_DSPARK_ONLINE_SPS=1, default on).

When SGLANG_RAGGED_VERIFY_MODE=compact is used without a pre-profiled --speculative-dspark-sps-table-path, SGLang starts
with a flat placeholder table and logs that compact verification degenerates to verify-all. On single-rank (tp_size=1)
runs this module probes 4 budget fractions over the first 16 compact verify steps using non-blocking CUDA event pairs,
fits a monotone SpsAdditiveCostTable in-process, switches off verify-all, and gently tracks drift via EMA. When an
explicit sps-table.json is supplied (or static mode / TP > 1 is active), it stays completely inert.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get('XTIER_DSPARK_ONLINE_SPS', '1') == '1'
PLANNER = 'sglang.srt.speculative.dspark_components.dspark_planner.DSparkVerifyPlanner'
WORKER = 'sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2'
EXECUTOR = 'sglang.srt.speculative.dspark_components.dspark_verify.TargetVerifyExecutor'
PROBE_FRACS = (1.0, 0.4, 0.6, 0.8)


class _OnlineSpsCalibrator:
    def __init__(self, planner, max_reqs: int):
        self.planner = planner
        self.max_reqs = max(1, int(max_reqs))
        self.max_m = max(2, self.max_reqs * int(planner.verify_num_draft_tokens))
        self.step = 0
        self.calibrated = False
        self.pending: list[tuple[torch.cuda.Event, torch.cuda.Event, int]] = []
        self.ema_ms: dict[int, float] = {}

    def harvest(self) -> bool:
        updated = False
        keep = []
        for idx, (ev0, ev1, m_tok) in enumerate(self.pending):
            if ev1.query():
                dt_ms = float(ev0.elapsed_time(ev1))
                if 0.1 <= dt_ms <= 5000.0:
                    prev = self.ema_ms.get(m_tok)
                    self.ema_ms[m_tok] = dt_ms if prev is None else (0.85 * prev + 0.15 * dt_ms)
                    updated = True
            else:
                keep.extend(self.pending[idx:])
                break
        self.pending = keep
        return updated

    def maybe_fit(self) -> bool:
        if len(self.ema_ms) < 2:
            return False
        from sglang.srt.speculative.dspark_components.dspark_sps import SpsAdditiveCostTable

        pts = sorted(self.ema_ms.items())
        if pts[0][0] > 1:
            pts.insert(0, (1, pts[0][1]))
        if pts[-1][0] < self.max_m:
            slope = max(0.0, (pts[-1][1] - pts[0][1]) / max(1, pts[-1][0] - pts[0][0]))
            pts.append((self.max_m, pts[-1][1] + slope * (self.max_m - pts[-1][0])))

        bias_s = max(1e-4, pts[0][1] * 1e-3)
        m_probes = []
        theta_s = []
        running = 0.0
        for m, ms in pts:
            running = max(running, max(0.0, ms * 1e-3 - bias_s))
            m_probes.append(int(m))
            theta_s.append(float(running))

        bs_probes = list(range(1, self.max_reqs + 1))
        alpha_s = [0.0] * len(bs_probes)
        table = SpsAdditiveCostTable(
            bias_seconds=bias_s,
            bs_probes=bs_probes,
            alpha_seconds=alpha_s,
            m_probes=m_probes,
            theta_seconds=theta_s,
        )
        bp = self.planner._budget_planner
        if bp is None:
            return False
        bp.sps_table = table
        if bp.forced_budget_frac is None:
            self.planner._is_verify_all = False
        if not self.calibrated:
            self.calibrated = True
            logger.info(
                'xtier: DSpark online SPS calibrated (%d tiers, bias=%.2f ms, max_theta=+%.2f ms)',
                len(m_probes), bias_s * 1e3, theta_s[-1] * 1e3,
            )
        return True

    def before_step(self) -> bool:
        self.harvest()
        self.step += 1
        if not self.calibrated:
            # Skip step 1-2 warmup; steps 3..18 cycle forced_budget_frac across PROBE_FRACS
            if 3 <= self.step <= 18:
                frac = PROBE_FRACS[(self.step - 3) % len(PROBE_FRACS)]
                self.planner.set_forced_budget_frac(frac)
                return True
            if self.step > 18:
                self.planner.set_forced_budget_frac(None)
                self.maybe_fit()
            return False
        if self.step % 64 == 0 and self.harvest():
            self.maybe_fit()
        return (self.step % 8) == 0


def _planner_init(result, self, *args, **kwargs):
    from sglang.srt.runtime_context import get_parallel, get_schedule
    from sglang.srt.speculative.dspark_components.dspark_sps import is_uninitialized_sps_table
    from sglang.srt.speculative.ragged_verify import RaggedVerifyMode

    self._xtier_online_sps = None
    if (
        ENABLED
        and self._ragged_verify_mode is RaggedVerifyMode.COMPACT
        and self._budget_planner is not None
        and is_uninitialized_sps_table(self._budget_planner.sps_table)
        and int(get_parallel().tp_size or 1) == 1
    ):
        max_reqs = int(get_schedule().max_running_requests or 4)
        self._xtier_online_sps = _OnlineSpsCalibrator(self, max_reqs=max_reqs)
    return result


def _worker_init(result, self, *args, **kwargs):
    planner = getattr(self, '_verify_planner', None)
    executor = getattr(self, '_verify_executor', None)
    if planner is not None and executor is not None:
        executor._xtier_online_sps = getattr(planner, '_xtier_online_sps', None)
    return result


def _run_compact(original, self, *args, **kwargs):
    cal = getattr(self, '_xtier_online_sps', None)
    if cal is None or len(cal.pending) >= 8:
        return original(self, *args, **kwargs)
    record = cal.before_step()
    layout = kwargs.get('layout')
    if not record or layout is None or not torch.cuda.is_available():
        return original(self, *args, **kwargs)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    out = original(self, *args, **kwargs)
    ev1.record()
    cal.pending.append((ev0, ev1, int(layout.num_tokens)))
    return out


def install(registry, hook_type):
    if not ENABLED:
        return
    registry.register(f'{PLANNER}.__init__', _planner_init, hook_type.AFTER)
    registry.register(f'{WORKER}.__init__', _worker_init, hook_type.AFTER)
    registry.register(f'{EXECUTOR}.run_compact', _run_compact, hook_type.AROUND)
