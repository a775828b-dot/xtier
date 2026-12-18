"""Measure the step-time table (sps-table.json) that DSpark compact verification needs on this machine by SGLang's
dspark_sps_profiler. Without a measured table, or with a flat one, SGLANG_RAGGED_VERIFY_MODE=compact verifies full width
every step, the same as static (docs/reports/2026-11-06-ds-compact-verify.md).

1. A server to measure, here DeepSeek V4.1 Flash (the profiler checks all three settings):
     SGLANG_RAGGED_VERIFY_MODE=compact SGLANG_DSPARK_ENABLE_SPS_RECORD=1 SGLANG_SIMULATE_ACC_LEN=1.0 DSPARK=1 \
       configs/ds41-pro5000-nps4/run-ds-xtier.sh
2. python tools/sps_profile.py --base-url http://127.0.0.1:18190 --out my-sps-table.json   (a few minutes)
3. Stop that server; serve with the table:
     SGLANG_RAGGED_VERIFY_MODE=compact SPS_TABLE=$PWD/my-sps-table.json DSPARK=1 configs/ds41-pro5000-nps4/run-ds-xtier.sh

  python tools/sps_profile.py [all | run | fit] [dspark_sps_profiler options]

Added when not given: the server http://127.0.0.1:18190 (run-ds-xtier.sh's port), budget fractions 0.2 to 1.0 (--fracs:
the two-dimensional table compact uses), batch sizes 1 to 4 (--batch-size: up to the server's --max-running-requests,
4 in run-ds-xtier.sh), no plot. The fit keeps every measured token count (mbin_w=1) instead of SGLang's 64-token
bins, as verify budgets here are a few tokens (from cyrus-xc's PR #13), and applies Pool-Adjacent-Violators (PAV)
isotonic regression to alpha/theta so measurement noise never produces negative marginal token costs.
"""
import sys

RUN = {'--base-url': ['http://127.0.0.1:18190'], '--fracs': ['0.2', '0.4', '0.6', '0.8', '1.0'],
       '--batch-size': ['1', '2', '3', '4']}
FIT = {'--no-plot': []}


def _isotonic_nondecreasing(mapping: dict) -> dict:
    """Pool-Adjacent-Violators non-decreasing fit preserving the first key's 0.0 anchor."""
    keys = sorted(mapping)
    if len(keys) <= 1:
        return dict(mapping)
    blocks = [[float(mapping[k]), 1] for k in keys]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            w = blocks[i][1] + blocks[i + 1][1]
            avg = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / w
            blocks[i:i + 2] = [[avg, w]]
            if i > 0:
                i -= 1
        else:
            i += 1
    vals = []
    for avg, w in blocks:
        vals.extend([avg] * w)
    shift = vals[0] if mapping[keys[0]] == 0.0 else 0.0
    return {k: max(0.0, v - shift) for k, v in zip(keys, vals)}


def main():
    from sglang.benchmark import dspark_sps_profiler as profiler

    orig_backfit = profiler.ols_resid_backfit

    def monotone_backfit(cells, mbin_w=1):
        bias, alpha, theta, rel, stats = orig_backfit(cells, mbin_w=mbin_w)
        return bias, _isotonic_nondecreasing(alpha), _isotonic_nondecreasing(theta), rel, stats

    profiler.ols_resid_backfit = monotone_backfit
    args = sys.argv[1:]
    if not args or args[0] not in ('all', 'run', 'fit'):
        args = ['all'] + args
    added = {**(RUN if args[0] in ('all', 'run') else {}), **(FIT if args[0] in ('all', 'fit') else {})}
    for flag, values in added.items():
        if flag not in args:
            args += [flag, *values]
    sys.argv = [sys.argv[0]] + args
    profiler.cli_main()


if __name__ == '__main__':
    main()
