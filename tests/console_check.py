"""Checks of the XTier console (xtier/console) without launching a model: the console entries of configs/ load, every
option value validates and builds a launch command, the measured defaults build the README configuration, the page
renders, and the standalone server answers (its POST guard included).

    python tests/console_check.py        (from the repository root; standard library only)
"""

import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xtier.console import __main__ as server, core, ui  # noqa: E402

# runner=auto: systemd only where a user scope starts (a chroot's systemctl answers 0, its systemd-run cannot reach a bus)
def _fake_run(returncode):
    def run(argv, **kwargs):
        assert argv[:3] == ['systemd-run', '--user', '--scope'], argv
        return subprocess.CompletedProcess(argv, returncode, b'', b'Failed to connect to bus' if returncode else b'')
    return run


_which, _run = core.shutil.which, core.subprocess.run
try:
    core.shutil.which = lambda name: f'/usr/bin/{name}'
    core.subprocess.run = _fake_run(1)
    assert core._user_systemd() is False
    core.subprocess.run = _fake_run(0)
    assert core._user_systemd() is True
    core.shutil.which = lambda name: None
    assert core._user_systemd() is False
finally:
    core.shutil.which, core.subprocess.run = _which, _run

models = core.load_models()
assert list(models)[:3] == ['qwen38', 'glm53', 'ds41'], list(models)
console = core.Console(models, tempfile.mkdtemp(prefix='xtier-console-'), runner='setsid', guard_gib=0)
# the server's scope outweighs other processes of the user manager (2026-11-10 audit R1); the guard's scope does not
scoped = core.Console(models, tempfile.mkdtemp(prefix='xtier-console-'), runner='systemd', unit='u', guard_gib=0)
assert scoped.cpu_weight == 10000
assert '--property=CPUWeight=10000' in scoped._wrap('u', ['server'], scoped.cpu_weight)
assert not any('CPUWeight' in a for a in scoped._wrap('u-guard', ['guard'])), scoped._wrap('u-guard', ['guard'])
assert scoped._wrap('u', ['server'], 0)[-1] == 'server' and console._wrap('u', ['server'], 10000) == ['server']
assert core.Console(models, tempfile.mkdtemp(prefix='xtier-console-'), runner='systemd', cpu_weight=0).cpu_weight == 0

FAST = '--fast' in sys.argv
FAST_CAP = 20000


def _sample_forms(m, d):
    """Default + all 1-way, 2-way pairwise, and note/off_when boundary forms (for --fast on huge cards)."""
    opts = m['options']
    keys = [o['key'] for o in opts]
    seen, out = set(), []

    def add(form):
        key = tuple(form[k] for k in keys)
        if key not in seen:
            seen.add(key)
            out.append(form)

    add(dict(d))
    for o in opts:
        for val, _ in o['choices']:
            add({**d, o['key']: val})
    for i, oi in enumerate(opts):
        for oj in opts[i + 1:]:
            for vi, _ in oi['choices']:
                for vj, _ in oj['choices']:
                    add({**d, oi['key']: vi, oj['key']: vj})
    for n in m.get('notes', []):
        add({**d, **n['when']})
    for o in opts:
        for cond in o.get('off_when', []):
            add({**d, **cond})
    return out


combos = 0
for mid, m in models.items():
    keys = [o['key'] for o in m['options']]
    assert len(keys) == len(set(keys)), mid
    b = m.get('bench') or {}   # the card's README speeds: how they were measured and the text shown
    assert b.get('kind') in ('agent', 'text') and isinstance(b.get('dec'), str) and isinstance(b.get('pre'), str), mid
    d = console.defaults(mid)
    assert console.validate(mid, {}) == d
    for o in m['options']:
        assert o['default'] in {c[0] for c in o['choices']}, (mid, o['key'])
        for cond in o.get('off_when', []):
            assert set(cond) <= set(keys), (mid, o['key'], cond)
    for n in m.get('notes', []):
        assert set(n['when']) <= set(keys), (mid, n)
    total = 1
    for o in m['options']:
        total *= len(o['choices'])
    unavail = {o['key']: console.unavailable(o) for o in m['options']}
    for o in m['options']:
        for bad_val in unavail[o['key']]:   # every unavailable choice is refused
            try:
                console.validate(mid, {**d, o['key']: bad_val})
                raise AssertionError(f'accepted an unavailable value: {mid} {o["key"]}={bad_val}')
            except ValueError:
                pass
    avail_choices = [[c[0] for c in o['choices'] if c[0] not in unavail[o['key']]] for o in m['options']]
    forms = (_sample_forms(m, d) if FAST and total > FAST_CAP
             else (dict(zip(keys, v)) for v in itertools.product(*avail_choices)))
    for form in forms:
        if any(unavail[k].get(form[k]) for k in keys):   # sampled unavailable boundary: refused
            try:
                console.validate(mid, form)
                raise AssertionError(f'accepted an unavailable value: {mid} {form}')
            except ValueError:
                continue
        o = console.validate(mid, form)
        env, argv = console.build(mid, o)
        assert env['PORT'] == str(m['port']) and all(isinstance(v, str) for v in env.values()), (mid, o)
        assert Path(argv[0]).is_file() and os.access(argv[0], os.X_OK), argv[0]
        assert all(isinstance(a, str) for a in argv), (mid, o)
        console.describe(mid, o)
        combos += 1
    try:
        console.validate(mid, {keys[0]: 'nope'})
        raise AssertionError('accepted a bad value')
    except ValueError:
        pass

# the measured defaults = the README "+ 加速包" rows
env, argv = console.build('qwen38', console.defaults('qwen38'))
assert argv[0].endswith('run-qwen-mtp.sh') and argv[argv.index('--kv-cache-dtype') + 1] == 'nvfp4'
assert argv[argv.index('--chunked-prefill-size') + 1] == '24576' and ',27' in env['XTIER_CACHE_FULL']
assert 'XTIER_CACHE_ELASTIC' not in env   # off by default: Qwen's decode is GPU-bound
assert console.build('qwen38', {**console.defaults('qwen38'), 'elastic': 'on'})[0]['XTIER_CACHE_ELASTIC'] == '1'
assert all(o.get('switch') for m in console.models.values() for o in m['options'] if o['key'] == 'elastic')
env, argv = console.build('qwen38', {**console.defaults('qwen38'), 'packs': 'off'})
assert argv[argv.index('--kv-cache-dtype') + 1] == 'fp8_e4m3' and env['XTIER_QSA_FP4'] == '0'
env, argv = console.build('qwen38', {**console.defaults('qwen38'), 'kv': 'fp8', 'chunk': '32768'})
assert argv[argv.index('--chunked-prefill-size') + 1] == '24576' and ',27' not in env['XTIER_CACHE_FULL']
# decode steps between a long prompt's prefill chunks (SGLang's --prefill-decode-interval): on by default at the
# measured setting of each model; off takes the argument away and shows in the label
for mid, measured in (('qwen38', '96'), ('glm53', '64'), ('ds41', '72')):
    d = console.defaults(mid)
    choices = next(o for o in console.models[mid]['options'] if o['key'] == 'interleave')['choices']
    assert d['interleave'] == measured == choices[0][0] and choices[-1][0] == 'off' and '穿插' not in console.describe(mid, d)
    for n, _ in choices[:-1]:
        argv = console.build(mid, {**d, 'interleave': n})[1]
        assert argv[argv.index('--prefill-decode-interval') + 1] == n and int(n) > 0
    off = {**d, 'interleave': 'off'}
    assert '--prefill-decode-interval' not in console.build(mid, off)[1] and 'prefill 不穿插' in console.describe(mid, off)
env, argv = console.build('glm53', console.defaults('glm53'))
assert '--speculative-use-rejection-sampling' in argv and env['XTIER_CACHE_SLOTS'] == '58'
assert env['XTIER_CACHE_ELASTIC'] == '1'
env, argv = console.build('glm53', {**console.defaults('glm53'), 'packs': 'off'})
assert '--speculative-use-rejection-sampling' not in argv and env['XTIER_FP8_WEIGHTS'] == '0'
assert 'XTIER_CACHE_ELASTIC' not in env
env, argv = console.build('ds41', console.defaults('ds41'))
assert env['DSPARK'] == '1' and env['BATCH'] == '65536' and env['XTIER_ENGRAM_CACHE_GIB'] == '4'
assert env['XTIER_CACHE_SLOTS'] == '46' and env['MEM'] == '0.88' and env['XTIER_PREFILL_ASYNC_SYNC'] == '1'
assert env['XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB'] == '0'
# Layer-major 64K fits 46 base hot slots alongside 1M KV + 100G NVMe KV; baseline (packs=off) stays at 22K / 50 slots
ds = console.defaults('ds41')
assert console.build('ds41', {**ds, 'slots': '52'})[0]['XTIER_CACHE_SLOTS'] == '46'
assert console.build('ds41', {**ds, 'chunk': '49152', 'slots': '52'})[0]['XTIER_CACHE_SLOTS'] == '48'
assert console.build('ds41', {**ds, 'chunk': '32768', 'slots': '52'})[0]['XTIER_CACHE_SLOTS'] == '50'
assert console.build('ds41', {**ds, 'chunk': '22528', 'slots': '52'})[0]['XTIER_CACHE_SLOTS'] == '52'
assert console.build('ds41', {**ds, 'chunk': '22528', 'slots': '37'})[0]['XTIER_CACHE_SLOTS'] == '37'
assert console.build('ds41', {**ds, 'chunk': '49152'})[0]['XTIER_CACHE_ELASTIC_TORCH_GUARD_GIB'] == '1.6'
l20 = console.defaults('ds41-l20')
l20_env = console.build('ds41-l20', l20)[0]
assert l20_env['XTIER_CACHE_SLOTS'] == '32' and l20_env['XTIER_CACHE_ELASTIC_BASE'] == '1.0'
assert l20_env['XTIER_CACHE_ELASTIC_MAX_SLOTS'] == '128' and l20_env['XTIER_RECALL'] == '1'
assert console.build('ds41-l20', {**l20, 'packs': 'off'})[0]['XTIER_RECALL'] == '0'
env0 = console.build('ds41', {**ds, 'packs': 'off'})[0]
assert env0['BATCH'] == '22528' and env0['XTIER_CACHE_SLOTS'] == '50'
assert env['XTIER_CACHE_ELASTIC'] == '1' and env['XTIER_CACHE_ELASTIC_MAX_SLOTS'] == '68'
assert 'XTIER_CACHE_ELASTIC' not in console.build('ds41', {**console.defaults('ds41'), 'packs': 'off'})[0]
assert 'XTIER_COLD' not in env   # cold experts off by default
# the CPU's share of a prefill (XTIER_PREFILL_CPU_SHARE): band-gated auto (<=8K CPU share, >8K pure GPU) by default
assert env['XTIER_PREFILL_CPU_SHARE'] == 'auto' and 'CPU 自动分担 prefill' in console.describe('ds41', ds)
assert env['XTIER_GPU_PREFILL_MIN'] == '1536' and env['XTIER_HYBRID_PREFILL_MAX'] == '1536'
ds_share_on = {**ds, 'cpushare': 'on'}
assert console.build('ds41', ds_share_on)[0]['XTIER_PREFILL_CPU_SHARE'] == '1'
assert console.describe('ds41', ds_share_on).count('CPU 分担 prefill') == 1
old = {key: value for key, value in ds.items() if key != 'cpushare'}
for other in ({'cpushare': 'off'}, {'packs': 'off'}, {'cold': '30'}):
    assert 'XTIER_PREFILL_CPU_SHARE' not in console.build('ds41', {**ds_share_on, **other})[0], other
    assert 'CPU 分担' not in console.describe('ds41', {**ds_share_on, **other}), other
    assert 'CPU 自动分担' not in console.describe('ds41', {**ds_share_on, **other}), other
assert 'XTIER_PREFILL_CPU_SHARE' not in console.build('ds41', old)[0]
assert console.validate('ds41', old)['cpushare'] == 'auto'   # default auto at 64K
# the KV pool of all requests together (KV_POOL, the run script's --max-total-tokens): 1M tokens on this card with
# the packs, whatever the context of a request (the option's label says so); one context for the baseline
assert env['KV_POOL'] == '1048576' and env['CONTEXT'] == '1048576'
assert console.build('ds41', {**ds, 'context': '262144'})[0]['KV_POOL'] == '1048576'
assert console.build('ds41', {**ds, 'packs': 'off', 'context': '524288'})[0]['KV_POOL'] == '524288'
assert 'KV 池 1M' in next(o for o in models['ds41']['options'] if o['key'] == 'context')['label']
assert 'KV 池 1M' not in next(o for o in models['glm53']['options'] if o['key'] == 'context')['label']
cold = next(o for o in models['ds41']['options'] if o['key'] == 'cold')
# hy4flash defaults: NVFP4 hybrid SWA KV, 48K chunk, 152 base -> 288 elastic slots, 32 GiB L1-weighted Engram
hy4 = console.defaults('hy4flash')
env_hy4, argv_hy4 = console.build('hy4flash', hy4)
assert argv_hy4[0].endswith('run-hy4-xtier.sh') and env_hy4['XTIER_HY4_KV_FP4'] == '1'
assert env_hy4['BATCH'] == '49152' and env_hy4['XTIER_CACHE_SLOTS'] == '152'
assert env_hy4['XTIER_CACHE_ELASTIC'] == '1' and env_hy4['XTIER_CACHE_ELASTIC_MAX_SLOTS'] == '288'
assert env_hy4['KV_POOL'] == '1048576' and env_hy4['XTIER_ENGRAM_CACHE_GIB'] == '32'
assert env_hy4['DFLY'] == '1' and env_hy4['XTIER_DSPARK_TRUNCATE'] == '0.20' and env_hy4['XTIER_DRAFT_LMHEAD_FP8'] == '1'
env_hy4_nospec = console.build('hy4flash', {**hy4, 'spec': 'off'})[0]
assert env_hy4_nospec['DFLY'] == '0' and env_hy4_nospec['XTIER_DSPARK_TRUNCATE'] == '0'
env_hy4_fp8 = console.build('hy4flash', {**hy4, 'kv': 'fp8'})[0]
assert env_hy4_fp8['XTIER_HY4_KV_FP4'] == '0' and env_hy4_fp8['XTIER_CACHE_SLOTS'] == '120'
assert env_hy4_fp8['XTIER_CACHE_ELASTIC_MAX_SLOTS'] == '256'
env_hy4_base = console.build('hy4flash', {**hy4, 'packs': 'off'})[0]
assert env_hy4_base['XTIER_HY4_HYBRID_SWA'] == '0' and env_hy4_base['XTIER_HY4_KV_FP4'] == '0'
assert env_hy4_base['XTIER_CACHE_SLOTS'] == '48' and env_hy4_base['BATCH'] == '16384'
if not console.unavailable(cold):
    env, argv = console.build('ds41', console.validate('ds41', {'cold': '30'}))
    assert env['XTIER_COLD'] == '1' and env['XTIER_COLD_FRACTION'] == '0.30' and len(env['XTIER_COLD_PATHS'].split(':')) == 4
    assert console.describe('ds41', console.validate('ds41', {'cold': '30'})).endswith('冷专家 30%')
# generic NVMe L2 KV offload: off by default on every model (zero hooks/flags), opt-in 100 / 200 GiB (4x25 / 4x50 GiB)
for mid in models:
    d_m = console.defaults(mid)
    kv_opt = next(o for o in models[mid]['options'] if o['key'] == 'kvoffload')
    kv_avail = not console.unavailable(kv_opt)
    assert d_m['kvoffload'] == 'off', (mid, d_m['kvoffload'])
    env_off, argv_off = console.build(mid, d_m)
    assert 'XTIER_KV_OFFLOAD' not in env_off and 'XTIER_KV_SIZE_GIB' not in env_off, mid
    assert '--enable-hierarchical-cache' not in argv_off and 'NVMe KV' not in console.describe(mid, d_m), mid
    if kv_avail:
        for sz in ('100', '200'):
            on_form = console.validate(mid, {'kvoffload': sz})
            env_on, argv_on = console.build(mid, on_form)
            assert env_on['XTIER_KV_OFFLOAD'] == '1' and env_on['XTIER_KV_SIZE_GIB'] == sz, (mid, sz, env_on)
            assert '--enable-hierarchical-cache' in argv_on and '--hicache-storage-backend' in argv_on, mid
            assert 'interface_v1' in argv_on[argv_on.index('--hicache-storage-backend-extra-config') + 1], mid
            assert f'NVMe KV {sz}G' in console.describe(mid, on_form), (mid, sz)

# a choice unavailable on this machine: refused, a saved one falls back to the default of that option only, listed
# for the page (greyed out there)
opt = {'key': 'u', 'label': 'U', 'default': 'a', 'choices': [['a', 'A'], ['b', 'B']], 'unavailable': lambda: {'b': 'no file'}}
other = {'key': 'w', 'label': 'W', 'default': 'x', 'choices': [['x', 'X'], ['y', 'Y']]}
test = core.Console({'t': {**models['qwen38'], 'options': [opt, other]}}, tempfile.mkdtemp(prefix='xtier-console-'),
                    runner='setsid', guard_gib=0)
try:
    test.validate('t', {'u': 'b'})
    raise AssertionError('accepted an unavailable value')
except ValueError:
    pass
assert test.validate('t', {'u': 'b', 'w': 'y'}, lenient=True) == {'u': 'a', 'w': 'y'}
test.save_settings('t', {'u': 'b', 'w': 'y'})
assert test.load_settings()['t'] == {'u': 'a', 'w': 'y'}
listed = test.console_data()['options']['t']
assert listed[0]['unavailable'] == {'b': 'no file'} and listed[1]['unavailable'] == {}
json.dumps(test.console_data())
ple = next(o for o in models['qwen38']['options'] if o['key'] == 'ple')
assert set(console.unavailable(ple)) <= {'nvme'}   # PLE on NVMe needs its copy on this machine

# the page
data = {**console.console_data(), 'status': console.status()}
json.dumps(data)
page = ui.page_html(data)
assert 'id=xtier-console' in page and 'xtierConsoleHooks' in page and 'build' not in json.dumps(data['models'])
assert 'xt-switch' in page and 'role=switch' in page

# the standalone server
httpd = ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(console, server.Jobs(console)))
threading.Thread(target=httpd.serve_forever, daemon=True).start()
base = f'http://127.0.0.1:{httpd.server_address[1]}'


def call(path, body=None, headers=None):
    req = urllib.request.Request(base + path, data=body, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode()


assert call('/')[0] == 200
status, body = call('/api/status')
assert status == 200 and json.loads(body)['state'] == 'offline'
assert call('/api/start', b'model=qwen38')[0] == 403   # no X-Requested-With: refused
status, body = call('/api/start', b'model=nope', {'X-Requested-With': 'fetch'})
assert status == 400 and not json.loads(body)['ok']
status, body = call('/api/job')
assert status == 200 and json.loads(body)['state'] == 'idle'
httpd.shutdown()

# the warm-up before "online": sampled chat requests of growing prompts, each to its end; a failure is reported
seen = []


class FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):
        seen.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
        self.send_response(500 if len(seen) > 5 else 200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{}')

    def log_message(self, *args):
        pass


fake = ThreadingHTTPServer(('127.0.0.1', 0), FakeOpenAI)
threading.Thread(target=fake.serve_forever, daemon=True).start()
deadline = time.monotonic() + 60
assert core.warm_up(fake.server_address[1], 'Some-Model', deadline) == ''
assert [p for p, _ in seen] == ['/v1/chat/completions'] * 5
single = [b for _, b in seen if len(b['messages']) == 1]
extend = [b for _, b in seen if len(b['messages']) == 3]
assert len(single) == 4 and len(extend) == 1 and extend[0]['messages'][0] == single[2]['messages'][0], seen
sizes = [len(b['messages'][0]['content']) for b in single]
assert sizes == sorted(sizes) and single[-1]['max_tokens'] == 160 and all(
    b['model'] == 'Some-Model' and b['top_k'] > 0 and 0 < b['top_p'] < 1 and b['temperature'] > 0
    and (b is single[-1] or b['max_tokens'] == 8) for _, b in seen), seen
assert 'HTTP Error 500' in core.warm_up(fake.server_address[1], 'Some-Model', deadline)
fake.shutdown()
# a warm-up that takes the server down (out of memory, a crash) is not a server that is ready
alive = iter((True, False))
console.active = lambda state: next(alive)
health, warm = core.health, core.warm_up
core.health, core.warm_up = (lambda port: True), (lambda *a: 'the connection dropped')
log = Path(tempfile.mkdtemp(prefix='xtier-console-')) / 'server.log'
log.write_text('mem_guard: killing\n')
ok, why = console.wait_ready(dict(port=1, served='Some-Model', log=str(log)), 60)
core.health, core.warm_up = health, warm
assert not ok and '预热' in why, (ok, why)
# why a server is gone or going (2026-11-10 audit R10): the memory guard's line first, else a fatal line of the log
log = Path(tempfile.mkdtemp(prefix='xtier-console-')) / 'xtier-x-1.log'
log.write_text('[2026-11-10 10:00:00] Decode batch, #running-req: 1\n')
assert core.why_down({'log': str(log)}) == ''
log.write_text('[xtier] FATAL: CPU forward failed in a decode call (m=1 k=8): No RAM slot; aborting\nAborted\n')
assert core.why_down({'log': str(log)}).startswith('[xtier] FATAL: CPU forward failed'), core.why_down({'log': str(log)})
log.with_suffix('.guard.log').write_text('2026-11-10 10:00:01 mem_guard: MemAvailable 19 GiB < 20 GiB, killing process '
                                         'group 7 (pid 7); largest: python 300 GiB, \n')
assert '内存守护' in core.why_down({'log': str(log)}) and '19 GiB' in core.why_down({'log': str(log)})

import contextlib
from unittest import mock

def _spawn(fn, name=None):
    t = threading.Thread(target=fn, name=name, daemon=True)
    t.start()
    return t

def _mk_console(build_fn=None, stub=False, **kw):
    m = {**models['qwen38'], 'id': 'm', 'port': 19999, **({'build': build_fn} if build_fn else {})}
    c = core.Console({'m': m}, tempfile.mkdtemp(prefix='xtier-console-'), runner='setsid', guard_gib=0)
    c.__dict__.update({'stop': lambda r='': True, 'start': lambda mid, v: {'port': 19999, 'log': ''}, 'wait_gpu_free': lambda *a, **k: True,
                       'wait_ready': lambda *a, **k: (True, ''), 'save_settings': lambda *a: None} if stub else {}, **kw)
    return c

@contextlib.contextmanager
def _serve(target, *events):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), target if isinstance(target, type) else server.make_handler(target, server.Jobs(target)))
    t = _spawn(srv.serve_forever)
    def req(path, body=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{srv.server_address[1]}{path}', body,
                                                               {'X-Requested-With': 'fetch'} if body is not None else {}), timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())
    try:
        yield srv.server_address[1] if isinstance(target, type) else req
    finally:
        for ev in events:
            ev.set()
        srv.shutdown()
        srv.server_close()
        t.join(3.0)

def _wait(pred):
    end = time.monotonic() + 3.0
    while time.monotonic() < end:
        if (val := pred()):
            return val
        time.sleep(0.01)
    raise AssertionError('timed out waiting for condition')

def _gate(ev, rel):
    ev.set()
    assert rel.wait(3.0)

# Pre-stop validation: build() errors and blank form values reject before stop() or start()
stops, starts, saved = [], [], []
c_dir = _mk_console(mock.Mock(side_effect=ValueError('bad')), stop=lambda r='': stops.append(r) or True)
try:
    c_dir.start('m', c_dir.defaults('m'))
    raise AssertionError('start() did not propagate build() ValueError')
except ValueError:
    assert not stops
for exc, body, code, msg in ((None, b'model=m&packs=', 400, ''), (ValueError('bad combo'), b'model=m', 400, 'bad combo'),
                             (RuntimeError('boom'), b'model=m', 500, 'boom')):
    with _serve(_mk_console(mock.Mock(side_effect=exc) if exc else None, stub=True,
                            stop=lambda r='': stops.append(r) or True, start=lambda mid, v: starts.append(mid) or {})) as req:
        assert (r := req('/api/start', body))[0] == code and r[1]['ok'] is False and msg in r[1]['error'] and not stops and not starts

# Launch / stop concurrency races, cancellation, and stop() failure
with mock.patch.object(core, 'gpus', return_value={'mem_used': 10.0}):
    t0 = time.monotonic()
    assert _mk_console().wait_gpu_free(max_gib=2.0, timeout=60, cancelled=lambda: True) is False and time.monotonic() - t0 < 2.0
for ep1, ep2, w1, w2 in (('/api/start', '/api/stop', 409, 200), ('/api/stop', '/api/start', 200, 409)):
    in_ev, rel_ev, box = threading.Event(), threading.Event(), []
    b = (lambda o, p: _gate(in_ev, rel_ev) or ({'PORT': str(p)}, ['true'])) if ep1 == '/api/start' else None
    s = (lambda r='': _gate(in_ev, rel_ev) or True) if ep1 == '/api/stop' else (lambda r='': True)
    with _serve(_mk_console(b, stub=True, stop=s, start=lambda mid, v: starts.append(mid) or {}, save_settings=lambda *a: saved.append(a)), rel_ev) as req:
        t = _spawn(lambda: box.append(req(ep1, b'model=m')))
        assert in_ev.wait(3.0) and req(ep2, b'model=m')[0] == w2
        rel_ev.set()
        t.join(3.0)
        assert box[0][0] == w1 and not starts and not saved and (ep1 != '/api/start' or req('/api/job')[1]['state'] == 'idle')
g_in, g_done, g_rel = threading.Event(), threading.Event(), threading.Event()
def _gpu_wait(max_gib=2.0, timeout=60, cancelled=None):
    g_in.set()
    _wait(lambda: (cancelled and cancelled()) or g_rel.is_set())
    g_done.set()
    return False
with _serve(_mk_console(stub=True, wait_gpu_free=_gpu_wait, start=lambda mid, v: starts.append(mid) or {},
                        save_settings=lambda *a: saved.append(a)), g_rel) as req:
    assert req('/api/start', b'model=m')[0] == 200 and g_in.wait(3.0)
    assert req('/api/stop', b'')[0] == 200 and g_done.wait(3.0) and req('/api/job')[1]['state'] == 'cancelled' and not starts and not saved
st_in, st_rel, st_stops, st_saved, st_waited, st_box = threading.Event(), threading.Event(), [], [], [], []
with _serve(_mk_console(stub=True, stop=lambda r='': st_stops.append(r) or True, start=lambda mid, v: _gate(st_in, st_rel) or {'port': 19999, 'log': ''},
                        save_settings=lambda *a: st_saved.append(a), wait_ready=lambda *a, **k: st_waited.append(a) or (True, '')), st_rel) as req:
    assert req('/api/start', b'model=m')[0] == 200 and st_in.wait(3.0)
    stopper = _spawn(lambda: st_box.append(req('/api/stop', b'')))
    _wait(lambda: req('/api/job')[1]['state'] == 'cancelled')
    st_rel.set()
    stopper.join(3.0)
    assert st_box[0][0] == 200 and st_stops == ['', '手动停止'] and not st_saved and not st_waited and req('/api/job')[1]['state'] == 'cancelled'
r_in, r_rel, r_ts, r_stops = [threading.Event(), threading.Event()], [threading.Event(), threading.Event()], [], []
def _staged_ready(state, timeout, cancelled=None):
    i = len(r_ts)
    r_ts.append(threading.current_thread())
    _gate(r_in[i], r_rel[i])
    return (False, 'old boom') if i == 0 else (True, '')
with _serve(_mk_console(stub=True, stop=lambda r='': r_stops.append(r) or True, wait_ready=_staged_ready), *r_rel) as req:
    assert req('/api/start', b'model=m')[0] == 200 and r_in[0].wait(3.0) and req('/api/stop', b'')[0] == 200 and req('/api/job')[1]['state'] == 'cancelled'
    assert req('/api/start', b'model=m')[1]['job'] == 2 and r_in[1].wait(3.0)
    before = len(r_stops)
    for i, want in ((0, 'running'), (1, 'done')):
        r_rel[i].set()
        r_ts[i].join(3.0)
        assert len(r_stops) == before and (job := req('/api/job')[1])['id'] == 2 and job['state'] == want
with _serve(_mk_console(stub=True, stop=lambda r='': False, start=lambda mid, v: starts.append(mid) or {}, save_settings=lambda *a: saved.append(a))) as req:
    assert req('/api/start', b'model=m')[0] == 200
    job = _wait(lambda: j if (j := req('/api/job')[1])['state'] != 'running' else None)
    assert job['state'] == 'failed' and job['error'] and not starts and not saved

# wait_ready / warm_up cancellation, state ownership guard, and overlapping _waiting tokens
c_wr, warm_calls, cancel_ev = _mk_console(active=lambda state=None: True), [], threading.Event()
c_wr.write_state({'port': 1, 'served': 'S', 'log': '', 'stopped_at': 100.0})
with mock.patch.multiple(core, health=lambda p: cancel_ev.set() or True, warm_up=lambda *a: warm_calls.append(a) or ''):
    assert c_wr.wait_ready({'port': 1, 'served': 'S', 'log': ''}, 60, cancelled=cancel_ev.is_set) == (False, '已手动停止')
assert not warm_calls and c_wr.read_state().get('ready_at') is None and c_wr.read_state().get('stopped_at') == 100.0
seen.clear()
with _serve(FakeOpenAI) as port2, mock.patch.object(core, 'health', return_value=True):
    c_wr.write_state({'port': port2, 'served': 'S', 'log': '', 'stopped_at': 123.0})
    assert c_wr.wait_ready({'port': port2, 'served': 'S', 'log': ''}, 60, cancelled=lambda: len(seen) >= 1) == (False, '已手动停止')
    assert len(seen) == 1 and c_wr.read_state().get('ready_at') is None and c_wr.read_state().get('stopped_at') == 123.0
with mock.patch.multiple(core, health=lambda p: True, warm_up=lambda *a: ''):
    for nxt in ({'stopped_at': 20.0}, {'pid': 101, 'started_at': 30.0}):
        base_st = {'model': 'm', 'port': 1, 'served': 'S', 'log': '', 'pid': 100, 'started_at': 10.0, 'ready_at': None, 'stopped_at': None}
        c_own, calls = _mk_console(), iter((False, True))
        c_own.write_state(base_st)
        c_own.active = lambda st, ns=nxt, o=c_own, b=base_st, it=calls: (o.write_state({**b, **ns}) if next(it) else None) or True
        assert c_own.wait_ready(dict(base_st), 60) == (False, '已手动停止')
        assert (s := c_own.read_state()).get('ready_at') is None and all(s.get(k) == v for k, v in nxt.items())
c_ov = _mk_console(active=lambda state=None: True)
c_ov.write_state({'model': 'm', 'port': 19999, 'served': 'S', 'log': '', 'started_at': time.time(), 'ready_at': None})
w_in, w_go, c_ev = ([threading.Event(), threading.Event()] for _ in range(3))
with mock.patch.multiple(core, health=lambda p: _gate(w_in[int(threading.current_thread().name)], w_go[int(threading.current_thread().name)]) or True,
                         models_ok=lambda p: True, gpus=lambda: {}):
    ts = [_spawn(lambda i=i: c_ov.wait_ready({'port': 19999, 'served': 'S', 'log': ''}, 60, cancelled=c_ev[i].is_set), str(i)) for i in (0, 1)]
    try:
        assert w_in[0].wait(3.0) and w_in[1].wait(3.0)
        c_ev[0].set()
        w_go[0].set()
        ts[0].join(3.0)
        assert c_ov.status()['state'] == 'loading'
    finally:
        for ev in c_ev + w_go:
            ev.set()
        for t in ts:
            t.join(3.0)

# UI cancelled/busy/reattach/poll checks and unchanged /api/status schema
assert all(s in page for s in ("st.state === 'cancelled'", 'runningHere || busy', 'API.job', '后台启动中：'))
assert ui.JS.split('async function poll()')[1].split('document.addEventListener')[0].count('clearTimeout(timer)') >= 2
with _serve(_mk_console()) as req:
    assert (res := req('/api/status'))[0] == 200 and 'job' not in res[1]

print(f'console ok: {len(models)} models, {combos} option combinations built, warm-up requests checked')
