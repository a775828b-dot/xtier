"""The console's logic: models, options, launching one server, following it.

Models come from configs/<name>/console.py, one per "model x hardware" launch configuration: a MODEL dict (the card,
the exposed options with their defaults = the measured configuration, README speeds) and build(options, port) ->
(environment additions, argv). One server at a time; it listens on the model's own port (SGLang's OpenAI-compatible
API) and outlives the console: with a user systemd it runs in a transient scope, otherwise in its own session.
"""

import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / 'configs'
# the MODEL fields the page gets (build functions and launch details stay on the server)
PUBLIC = ('name', 'code', 'port', 'served', 'spec', 'arch', 'hardware', 'bench', 'notes')


def common_options(spec, threads=('112', '96', '64'), contexts=('524288', '393216', '262144')):
    """The options every model has: the packs (off = the README "基线" configuration), speculative decoding, the
    context (= the KV pool) and the CPU engine's threads (the first context and thread count are the measured ones)."""
    return [
        {'key': 'packs', 'label': '加速包', 'default': 'on',
         'choices': [['on', '开 · 实测配置'], ['off', '关 · 基线']],
         'hint': '关：只保留跑起来必需的修正，与 README「基线」那行同一配置'},
        {'key': 'spec', 'label': f'{spec} 投机解码', 'default': 'on', 'choices': [['on', '开'], ['off', '关']]},
        {'key': 'context', 'label': '上下文 / KV 池', 'default': contexts[0],
         'choices': [[c, f'{int(c) // 1024}K'] for c in contexts]},
        {'key': 'threads', 'label': 'CPU 专家线程', 'default': threads[0],
         'choices': [[threads[0], f'{threads[0]} · 实测']] + [[t, t] for t in threads[1:]]},
    ]


def elastic_option(default='on', hint=''):
    """The elastic expert cache (XTIER_CACHE_ELASTIC, xtier/cache/elastic.py): the memory only a prefill needs holds
    extra hot experts between prefills; part of the packs. A toggle switch on the page."""
    return {'key': 'elastic', 'label': '弹性热专家', 'default': default, 'switch': True,
            'choices': [['on', '开 · prefill 余量给热专家'], ['off', '关']],
            'hint': hint or 'decode 时把只有 prefill 才用的显存借给热专家，prefill 前先还回；空闲显存不足时自动全部还回',
            'off_when': [{'packs': 'off'}]}


def miss_option(off_when=()):
    """Missed experts on the GPU in decode (XTIER_DECODE_MISS_GPU, xtier/cache/pool.py): the GPU also computes a share
    of each decode call's missed experts, copied from host memory over PCIe, while the CPU computes the others. For
    CPUs that compute an expert slower than PCIe moves it; off by default. Part of the packs; off_when: more
    combinations without effect (cold experts)."""
    return {'key': 'missgpu', 'label': '未命中专家 GPU 代算', 'default': 'off',
            'choices': [['off', '关'], ['10', '10%'], ['20', '20%'], ['30', '30%'], ['50', '50%']],
            'hint': 'decode 时每次未命中的专家按这个比例交给 GPU（经 PCIe 拷进显存再算），CPU 同时算其余的；'
                    'CPU 弱（核少、只有 AVX2、内存带宽有富余）时才可能更快，结果与命中的专家相同',
            'off_when': [{'packs': 'off'}, *off_when]}


def miss_env(o):
    """The environment of the miss option (with the packs)."""
    return {} if o['packs'] == 'off' or o['missgpu'] == 'off' else {'XTIER_DECODE_MISS_GPU': f"0.{o['missgpu']}"}


def share_option(default, hint, off_when=()):
    """The CPU's share of a prefill (XTIER_PREFILL_CPU_SHARE, xtier/backend/prefill.py): while a long prompt is read,
    the CPU engine, idle then, computes a part of every prefill call that the GPU would otherwise upload and compute.
    Part of the packs. default and hint per model: what was measured there; off_when: more combinations without
    effect (cold experts). Tri-state dropdown when default == 'auto', toggle switch otherwise."""
    if default == 'auto':
        return {'key': 'cpushare', 'label': 'CPU 分担 prefill', 'default': 'auto', 'switch': False,
                'choices': [['auto', '自动（≤8K 分担 · >8K 纯 GPU）'], ['on', '开'], ['off', '关']],
                'hint': hint, 'off_when': [{'packs': 'off'}, *off_when]}
    return {'key': 'cpushare', 'label': 'CPU 分担 prefill', 'default': default, 'switch': True,
            'choices': [['on', '开'], ['off', '关']], 'hint': hint, 'off_when': [{'packs': 'off'}, *off_when]}


def share_env(o):
    """The environment of the share option (with the packs; options saved before it existed: off)."""
    if o['packs'] != 'on':
        return {}
    mode = o.get('cpushare', 'off')
    if mode == 'on':
        return {'XTIER_PREFILL_CPU_SHARE': '1'}
    if mode == 'auto':
        return {'XTIER_PREFILL_CPU_SHARE': 'auto'}
    return {}


def share_tags(o):
    """Its part of the server's label."""
    env = share_env(o)
    mode = env.get('XTIER_PREFILL_CPU_SHARE')
    if mode == 'auto':
        return ['CPU 自动分担 prefill']
    if mode == '1':
        return ['CPU 分担 prefill']
    return []


def interleave_option(choices, default, hint):
    """Decode steps between the prefill chunks of a long prompt (SGLang's --prefill-decode-interval N, off there):
    while one request reads a long prompt, the scheduler runs N decode steps of the other request after every chunk
    instead of none until the prompt is read. Nothing changes while no request decodes. choices: [[N, label], ...]
    per model (a chunk's time over a decode step's differs), each label with what was measured; default: the N that
    leaves the other request about a fifth of its speed (2026-11-10: on by default)."""
    return {'key': 'interleave', 'label': 'Prefill 中穿插 decode', 'default': default,
            'choices': choices + [['off', '关 · 另一个请求等整段读完']], 'hint': hint}


def interleave_args(o):
    """The server arguments of the interleave option."""
    return [] if o.get('interleave', 'off') == 'off' else ['--prefill-decode-interval', o['interleave']]


def interleave_tags(o):
    """Its part of the server's label: only when it is off (on is the default)."""
    return ['prefill 不穿插'] if o.get('interleave', 'off') == 'off' else []


def kv_offload_option(default='off', hint='', off_when=()):
    """Generic 4-drive NVMe L2 KV cache offload (XTIER_KV_OFFLOAD, xtier/kvstore): offloads evicted GPU KV pages to
    the 4x9100 PRO ring pool (100 GiB = 4x25 GiB or 200 GiB = 4x50 GiB, O_DIRECT + io_uring) so concurrent and
    multi-session prompts reload from NVMe instead of running cold prefill. Unavailable (and falls back to off) if
    the pool directories or libxtier_kvstore.so are missing."""
    from xtier import kvstore

    ok, _ = kvstore.available()
    eff_default = default if (default == 'off' or ok) else 'off'
    labels = {
        'off': '关',
        '100': '100 GiB（4×25 GiB）' + (' · 默认' if eff_default == '100' else ''),
        '200': '200 GiB（4×50 GiB）' + (' · 默认' if eff_default == '200' else ''),
    }
    order = {'100': ('100', '200', 'off'), '200': ('200', '100', 'off')}.get(eff_default, ('off', '100', '200'))

    def _unavailable():
        avail, reason = kvstore.available()
        return {} if avail else {'100': reason, '200': reason}

    opt = {
        'key': 'kvoffload', 'label': 'NVMe KV 二级卸载', 'default': eff_default,
        'choices': [[k, labels[k]] for k in order],
        'hint': hint or (
            'GPU KV 池挤出时将页卸载到 4 块 9100 PRO（可选 100 GiB = 4×25 GiB 或 200 GiB = 4×50 GiB，'
            'O_DIRECT + io_uring 绕过页缓存），多并发/多会话切换时直接从 NVMe 读回免冷 prefill；'
            '进程重启清空，仅占少量锁页中转缓冲'
        ),
        'unavailable': _unavailable,
    }
    if off_when:
        opt['off_when'] = list(off_when)
    return opt


def kv_offload_env(o):
    """The environment of the NVMe KV offload option."""
    size = o.get('kvoffload', 'off')
    if size in ('off', '', None):
        return {}
    if size == 'on':   # backwards-compatible with settings saved before 100/200 GiB sizing
        size = '200'
    return {'XTIER_KV_OFFLOAD': '1', 'XTIER_KV_SIZE_GIB': str(size)}


def kv_offload_args(o):
    """The SGLang HiCache arguments of the NVMe KV offload option."""
    if o.get('kvoffload', 'off') in ('off', '', None):
        return []
    from xtier import kvstore

    return kvstore.sglang_args()


def kv_offload_tags(o):
    """Its part of the server's label when NVMe KV offload is enabled."""
    size = o.get('kvoffload', 'off')
    if size in ('off', '', None):
        return []
    return [f'NVMe KV {size}G'] if str(size).isdigit() else ['NVMe KV 卸载']


def load_models(names=None, configs=CONFIGS, ports=None):
    """{id: model} from configs/<name>/console.py (every one, or the directories in names) in MODEL['order'];
    ports overrides the listening port by model id."""
    dirs = [Path(configs) / n for n in names] if names else sorted(p.parent for p in Path(configs).glob('*/console.py'))
    models = {}
    for d in dirs:
        module_name = 'xtier_console_config_' + re.sub(r'\W', '_', d.name)
        spec = importlib.util.spec_from_file_location(module_name, d / 'console.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = dict(module.MODEL, config=d.name, build=module.build, tags=getattr(module, 'tags', None))
        if model['id'] in models:
            raise ValueError(f"model id {model['id']} in both {models[model['id']]['config']} and {d.name}")
        if ports and model['id'] in ports:
            model['port'] = ports[model['id']]
        models[model['id']] = model
    return dict(sorted(models.items(), key=lambda kv: (kv[1].get('order', 100), kv[0])))


# --- probes ---

def _get_ok(url, timeout):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def health(port, timeout=2.0):
    """SGLang's /health: runs a one-token generation first, which takes seconds right after start-up."""
    return _get_ok(f'http://127.0.0.1:{port}/health', timeout)


def models_ok(port, timeout=2.0):
    """/v1/models answers: a cheap liveness probe."""
    return _get_ok(f'http://127.0.0.1:{port}/v1/models', timeout)


# the warm-up prompts: this sentence (about 17 tokens) repeated, sized for short decode, hybrid, GPU prefill, and cached extend
_WARM_TEXT = 'The console sends a few requests through the server before it reports the model online. '
WARM_REPEATS = (2, 20, 150, 400)


def warm_up(port, served, deadline, cancelled=None):
    """Sampled chat requests of about 32, 340, 2,500 (+ a cached-prefix turn on the 2,500 prefix) and 6,800 prompt
    tokens, one after the other. They run what /health's one-token generation does not reach: FlashInfer's sampling
    module, zero-sync short prefill, cached-prefix extend (e.g. mHC/Sinkhorn/MLA extend Triton kernels), GPU prefill,
    and enough decode steps on the final turn to pre-grow elastic GPU cache slots before the first user request. Until
    the monotonic deadline; returns '' or why a request failed."""
    is_cancelled = cancelled or (lambda: False)
    def _send(messages, max_tokens=8):
        body = {'model': served, 'max_tokens': max_tokens, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 40,
                'messages': messages}
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=max(30.0, deadline - time.monotonic())) as resp:
            resp.read()

    for tag, repeat in zip('SABC', WARM_REPEATS):
        if is_cancelled():
            return ''
        tail = 'Count from 1 to 120, one number per line.' if tag == 'C' else 'Reply with ok.'
        prompt = f'Warm-up {tag}. ' + _WARM_TEXT * repeat + tail
        try:
            _send([{'role': 'user', 'content': prompt}], max_tokens=160 if tag == 'C' else 8)
            if tag == 'B' and not is_cancelled():
                # Follow-up cached-prefix extend (~600 new tokens on top of ~2,500 cached prefix) to precompile both
                # cached-extend and hybrid-prefill bm=64 Triton kernels before serving starts.
                _send([
                    {'role': 'user', 'content': prompt},
                    {'role': 'assistant', 'content': 'ok'},
                    {'role': 'user', 'content': 'Follow-up cached extend. ' + _WARM_TEXT * 34 + 'Reply with ok.'},
                ])
        except Exception as exc:   # noqa: BLE001 - a failed warm-up only leaves the first-use work to the first request
            return f'{type(exc).__name__}: {exc}'[:300]
    return ''


def _number(text):
    try:
        return float(text)
    except ValueError:
        return 0.0


def gpus():
    """The GPUs together: name, count, memory used / total (GiB), mean utilization (%), power (W); {} without nvidia-smi."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
        rows = [[x.strip() for x in line.split(',')] for line in out.splitlines() if line.count(',') >= 4]
        if not rows:
            return {}
        return {'name': rows[0][0].replace('NVIDIA ', ''), 'count': len(rows),
                'mem_used': round(sum(_number(r[1]) for r in rows) / 1024, 1),
                'mem_total': round(sum(_number(r[2]) for r in rows) / 1024, 1),
                'util': round(sum(_number(r[3]) for r in rows) / len(rows)),
                'power': round(sum(_number(r[4]) for r in rows))}
    except (OSError, subprocess.TimeoutExpired):
        return {}


def _user_systemd():
    """A user service manager to run servers in transient scopes (they then outlive the console and its session): a
    scope running ``true`` has to start. ``systemctl --user`` is no test, it answers 0 where no user manager can be
    reached (in a chroot it ignores the command); systemd-run fails there (Failed to connect to bus)."""
    if not shutil.which('systemd-run'):
        return False
    try:
        return subprocess.run(['systemd-run', '--user', '--scope', '--quiet', '--collect', 'true'],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _systemctl(*args, timeout=30):
    return subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True, timeout=timeout)


def scope_active(unit):
    try:
        return _systemctl('is-active', f'{unit}.scope', timeout=5).stdout.strip() in ('active', 'activating')
    except (OSError, subprocess.TimeoutExpired):
        return False


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


# --- the server log: loading phases and decode telemetry ---

_SHARDS = re.compile(r'loading shards:\s+(\d+)% Completed \| (\d+)/(\d+)')
_LAYER = re.compile(r'xtier: layer (\d+): \d+ experts')
# "#full token" on hybrid pools (DeepSeek, GLM, Qwen), "#token" on one pool (MiniMax)
_DECODE = re.compile(r'Decode batch, #running-req: (\d+), #(?:full )?token: (\d+)(?:.*?accept len: ([\d.]+))?.*?'
                     r'gen throughput \(token/s\): ([\d.]+)')
_PREFILL = re.compile(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)')
_VERSION = re.compile(r'\[xtier\] ([\w.+-]+): hooks installed')
# the log tail: the time of day only, the polling requests dropped, the batch lines in short
_STAMP = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\]\s*')
_ACCESS = re.compile(r'INFO:\s+\S+ - "(\w+) (\S+) HTTP/[\d.]+" (\d+)')
_POLL = re.compile(r'"GET /(?:v1/models|health|metrics|get_model_info|get_server_info)\b')
_QUEUE = re.compile(r'#queue-req: (\d+)')
_PREFILL_TPS = re.compile(r'input throughput \(token/s\): ([\d.]+)')
_CACHE = re.compile(r'XTier cache: \d+ windows, hit ([\d.]+), ([\d.]+) distinct experts and (\d+) us CPU per layer call')
# the same lines with their time, to tell a running server from an idle one (SGLang logs a batch line only while busy)
_AT = r'^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] '
_DECODE_AT = re.compile(_AT + _DECODE.pattern, re.M)
_PREFILL_AT = re.compile(_AT + r'Prefill batch, #new-seq: (\d+).*?#running-req: (\d+)', re.M)


def _fresh(stamps, now, floor, cap=60.0):
    """Whether the newest of these log times is recent: within 2.5 of their usual gaps (at least floor seconds)."""
    times = [time.mktime(time.strptime(s, '%Y-%m-%d %H:%M:%S')) for s in stamps[-6:]]
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > a)
    interval = gaps[len(gaps) // 2] if gaps else floor
    return now - times[-1] <= min(cap, max(floor, 2.5 * interval))


def _count(n):
    n = int(n)
    return str(n) if n < 1000 else f'{n / 1000:.1f}K' if n < 10000 else f'{n / 1000:.0f}K'


def _note(path, text):
    """One console line in the server's log."""
    try:
        with open(path, 'ab') as fh:
            fh.write(f"[xtier-console] {time.strftime('%F %T')} {text}\n".encode())
    except (OSError, TypeError):
        pass


def _read_tail(path, size=262144):
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - size))
            return fh.read().decode('utf-8', 'replace').replace('\r', '\n')
    except (OSError, TypeError):
        return ''


# a server on its way out: XTier's fatal stops, a scheduler that raised. Its API can answer for up to a minute after
# (2026-11-10 audit R10: /v1/models 11 s after a scheduler's kill -9, the port closed after 52 s).
_DOWN = re.compile(r'\[xtier\] FATAL: [^\n]*|Scheduler hit an exception[^\n]*|scheduler is dead[^\n]*'
                   r'|xtier: setting up XTier failed[^\n]*|xtier: hooks not applied[^\n]*')


def why_down(state, text=None):
    """Why the server is gone or going: the memory guard's kill (its own log), a fatal line of the server log (text: its
    tail, if read already); '' if neither."""
    log = state.get('log')
    if not log:
        return ''
    guard = re.findall(r'[^\n]*mem_guard: MemAvailable[^\n]*', _read_tail(str(Path(log).with_suffix('.guard.log')), 8192))
    if guard:
        return '内存守护停掉了服务：' + guard[-1].strip()
    found = _DOWN.findall(_read_tail(log, 65536) if text is None else text)
    return found[-1].strip()[:300] if found else ''


def _short(line):
    """A log line for the page: HH:MM:SS, SGLang's batch lines in short, an access line as method, path, status."""
    line = re.sub(r'\x1b\[[0-9;]*m', '', line)
    stamp = _STAMP.match(line)
    head, line = (stamp.group(1) + ' ', line[stamp.end():]) if stamp else ('', line)
    decode, prefill, access, cache = _DECODE.search(line), _PREFILL.search(line), _ACCESS.search(line), _CACHE.search(line)
    if decode:
        running, tokens, accept, tps = decode.groups()
        line = (f'decode {running} 请求 · {_count(tokens)} token' + (f' · 接受 {accept}' if accept else '')
                + f' · {float(tps):.1f} tok/s')
        queue = _QUEUE.search(decode.string)
        if queue and queue.group(1) != '0':
            line += f' · 排队 {queue.group(1)}'
    elif prefill:
        seqs, new, cached = prefill.groups()
        tps = _PREFILL_TPS.search(line)
        line = (f'prefill {seqs} 请求 · 新 {int(new):,} · 命中 {int(cached):,}'
                + (f' · {float(tps.group(1)):,.0f} tok/s' if tps else ''))
    elif access:
        line = ' '.join(access.groups())
    elif cache:
        hit, experts, us = cache.groups()
        line = f'热专家命中 {hit} · 每层 {experts} 个 CPU 专家 · CPU {us} µs / 层'
    return (head + line)[:240]


def log_tail(path, n=5):
    lines = [ln.strip() for ln in _read_tail(path, 16384).splitlines()
             if ln.strip() and 'Multi-thread loading' not in ln and not _POLL.search(ln)]
    return [_short(ln) for ln in lines[-n:]]


def _progress(text):
    """(phase, label, percent) of a loading server from its log: the latest phase reached wins."""
    if 'The server is fired up' in text:   # HTTP is up, the first /health generation still to pass
        return 'graphs', '预热', 97
    if 'Capturing batches' in text or 'CUDA graph begin' in text:
        return 'graphs', '捕获 CUDA 图', 94 if 'Capture draft' in text else 88
    if 'KV Cache is allocated' in text or 'xtier cache: ' in text:
        return 'pool', '建专家池 / KV 池', 80
    loads = text.count('Load weight begin')
    if loads >= 2:
        return 'draft', '加载草稿模型', 74
    if loads == 1:
        shards = _SHARDS.findall(text)
        return 'weights', '加载权重', 8 + (int(int(shards[-1][0]) * 0.62) if shards else 0)
    return 'boot', '启动进程', 3


class Console:
    """One XTier server at a time for the models given (load_models). state_dir keeps the state (xtier-state.json),
    the last options per model (xtier-launcher-settings.json) and, unless log_dir says otherwise, the server logs.
    runner: 'systemd' (a transient user scope named unit), 'setsid' (own session; stopped through its process group)
    or 'auto'. guard_gib: tools/mem_guard.sh beside the server stops it when the host's available memory drops below
    that many GiB (0 = no guard). cpu_weight: the scope's CPUWeight (systemd: 1-10000, default 100; 0 or None = not set).
    Every MoE layer waits for all CPU expert threads, and they take nearly every core: a busy process elsewhere in the
    user manager's tree costs decode up to 10x unless the server's scope outweighs it (2026-11-10 audit R1). Processes
    started from a login session sit outside that tree: tools/low_cpu.sh. The server log is written synchronously:
    log_dir on a disk that stalls stalls decode with it (R12)."""

    def __init__(self, models, state_dir, *, log_dir=None, runner='auto', unit='xtier-console', guard_gib=20,
                 cwd=None, cpu_weight=10000):
        self.models = models
        self.state_dir = Path(state_dir)
        self.log_dir = Path(log_dir) if log_dir else self.state_dir / 'logs'
        self.state_file = self.state_dir / 'xtier-state.json'
        self.settings_file = self.state_dir / 'xtier-launcher-settings.json'
        self.runner = ('systemd' if _user_systemd() else 'setsid') if runner == 'auto' else runner
        self.unit, self.guard_gib, self.cwd = unit, guard_gib, Path(cwd or REPO)
        self.cpu_weight = int(cpu_weight or 0)
        self._waiting = set()   # (port, token) wait_ready() calls in flight: status() says loading until all finish
        self._status = {'t': 0.0, 'body': None}
        self._lock = threading.Lock()

    # --- options ---

    @staticmethod
    def unavailable(option):
        """Choice -> why it cannot be chosen on this machine (the option's 'unavailable': a dict, or a callable that
        returns one, e.g. when a file the choice needs is missing)."""
        u = option.get('unavailable')
        return dict((u() if callable(u) else u) or {})

    def defaults(self, model):
        return {o['key']: o['default'] for o in self.models[model]['options']}

    def validate(self, model, form, lenient=False):
        """Option values from a form (dict of str or list of str), the default for missing ones; ValueError otherwise.
        lenient (saved settings): a choice unavailable on this machine becomes its option's default."""
        if model not in self.models:
            raise ValueError('未知的 XTier 模型')
        values = {}
        for option in self.models[model]['options']:
            raw = form.get(option['key'], option['default'])
            if isinstance(raw, list):
                raw = raw[0] if raw else option['default']
            raw = str(raw)
            if raw not in {c[0] for c in option['choices']}:
                raise ValueError(f"{option['label']}：不支持的取值 {raw}")
            why = self.unavailable(option).get(raw)
            if why and not lenient:
                raise ValueError(f"{option['label']}：{why}")
            values[option['key']] = option['default'] if why else raw
        return values

    def build(self, model, values):
        """(environment additions, argv) of the server for validated values."""
        m = self.models[model]
        return m['build'](values, m['port'])

    def describe(self, model, o):
        """One line for job labels and the status panel."""
        m = self.models[model]
        parts = [m['name'], '加速包' if o.get('packs', 'on') == 'on' else '基线']
        if m.get('spec'):
            parts.append(m['spec'] + ('' if o.get('spec', 'on') == 'on' else ' 关'))
        if o.get('context'):
            parts.append(f"{int(o['context']) // 1024}K")
        if m.get('tags'):
            parts += m['tags'](o)
        return 'XTier · ' + ' / '.join(parts)

    def console_data(self):
        """What the page renders: the models' card fields, their options and defaults, the saved choices."""
        return {'models': {k: {f: m[f] for f in PUBLIC if f in m} for k, m in self.models.items()},
                'options': {k: [{**{f: v for f, v in o.items() if f != 'unavailable'}, 'unavailable': self.unavailable(o)}
                                for o in m['options']] for k, m in self.models.items()},
                'defaults': {k: self.defaults(k) for k in self.models},
                'saved': self.load_settings()}

    # --- saved options and state ---

    def load_settings(self):
        saved = _read_json(self.settings_file)
        out = {'model': saved.get('model') if saved.get('model') in self.models else next(iter(self.models), None)}
        for model in self.models:
            try:
                out[model] = self.validate(model, saved.get(model) or {}, lenient=True)
            except ValueError:
                out[model] = self.defaults(model)
        return out

    def save_settings(self, model, values):
        saved = _read_json(self.settings_file)   # entries of models not loaded here stay
        saved.update({'model': model, model: values})
        _write_json(self.settings_file, saved)

    def read_state(self):
        return _read_json(self.state_file)

    def write_state(self, state):
        _write_json(self.state_file, state)

    # --- start / stop ---

    def active(self, state=None):
        """Is anything of the server left?"""
        state = self.read_state() if state is None else state
        if state.get('runner', self.runner) == 'systemd':
            return scope_active(self.unit)
        return bool(state.get('pgid')) and _group_alive(state['pgid'])

    def running(self):
        """The state of the running server, or None."""
        state = self.read_state()
        return state if state and self.active(state) else None

    def _wrap(self, unit, argv, cpu_weight=0):
        if self.runner != 'systemd':
            return argv
        weight = [f'--property=CPUWeight={cpu_weight}'] if cpu_weight else []
        return ['systemd-run', '--user', '--scope', '--quiet', '--collect', f'--unit={unit}',
                '--property=KillMode=control-group', '--property=TimeoutStopSec=90', *weight, *argv]

    def start(self, model, values):
        """Launch the server of model (validated values), with the host memory guard beside it; returns the state."""
        env_add, argv = self.build(model, values)
        self.stop()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / f"xtier-{model}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        # the console's environment minus anything that looks like a credential
        env = {k: v for k, v in os.environ.items()
               if k.startswith('XTIER_') or not re.search(r'KEY|TOKEN|SECRET|PASSW', k, re.I)}
        env.update(PYTHONUNBUFFERED='1', **env_add)
        label = self.describe(model, values)
        with log.open('ab') as fh:
            fh.write(f"[xtier-console] {time.strftime('%F %T')} {label}\n".encode())
            fh.write(('[xtier-console] ' + ' '.join(f'{k}={v}' for k, v in env_add.items()) + ' ' + ' '.join(argv)
                      + '\n').encode())
            fh.flush()
            proc = subprocess.Popen(self._wrap(self.unit, argv, self.cpu_weight), stdin=subprocess.DEVNULL, stdout=fh,
                                    stderr=subprocess.STDOUT, env=env, cwd=str(self.cwd), start_new_session=True)
        if self.runner == 'systemd':   # the scope shows up once systemd-run has registered it: until then active() says no
            for _ in range(100):
                if scope_active(self.unit) or proc.poll() is not None:
                    break
                time.sleep(0.1)
        threading.Thread(target=proc.wait, name='xtier-reaper', daemon=True).start()
        m = self.models[model]
        state = {'model': model, 'options': values, 'label': label, 'runner': self.runner, 'pid': proc.pid,
                 'pgid': proc.pid, 'port': m['port'], 'served': m['served'], 'log': str(log),
                 'started_at': time.time(), 'ready_at': None, 'stopped_at': None, 'error': ''}
        guard_gib = m.get('guard_gib', self.guard_gib)
        if guard_gib:
            with log.with_suffix('.guard.log').open('ab') as gfh:
                guard = subprocess.Popen(
                    self._wrap(self.unit + '-guard', [str(REPO / 'tools/mem_guard.sh'), str(proc.pid),
                                                      str(guard_gib), '1']),
                    stdin=subprocess.DEVNULL, stdout=gfh, stderr=subprocess.STDOUT, start_new_session=True)
            threading.Thread(target=guard.wait, name='xtier-guard-reaper', daemon=True).start()
            state['guard_pgid'] = guard.pid
        with self._lock:
            self.write_state(state)
        return state

    def stop(self, reason=''):
        """Stop the server (if any) and its guard; True when nothing of the server is left."""
        state = self.read_state()
        was = bool(state) and self.active(state)
        if state.get('runner', self.runner) == 'systemd':
            for unit in (self.unit, self.unit + '-guard'):
                try:
                    _systemctl('stop', f'{unit}.scope', timeout=120)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        else:
            for key in ('pgid', 'guard_pgid'):
                if state.get(key):
                    _signal_group(state[key], signal.SIGTERM)
        for _ in range(90):
            if not state or not self.active(state):
                break
            time.sleep(1)
        else:
            if state.get('pgid'):
                _signal_group(state['pgid'], signal.SIGKILL)
                time.sleep(2)
        if was:
            with self._lock:
                state.update(stopped_at=time.time(), error=reason or state.get('error', ''))
                self.write_state(state)
        return not (state and self.active(state))

    def wait_ready(self, state, timeout, cancelled=None):
        """Until /health passes and the warm-up requests ran (True, ''), the server exits, cancelled() turns true,
        or timeout seconds pass (False, why). The page shows the warm-up as the last loading phase ("预热")."""
        deadline = time.monotonic() + timeout
        is_cancelled = cancelled or (lambda: False)
        token = (state['port'], object())
        with self._lock:
            self._waiting.add(token)
        try:
            while time.monotonic() < deadline:
                if is_cancelled():
                    return False, '已手动停止'
                if not self.active(state):
                    return False, '服务提前退出：' + (why_down(state) or ' | '.join(log_tail(state.get('log'), 6)))
                if health(state['port']):
                    if is_cancelled():
                        return False, '已手动停止'
                    t0 = time.monotonic()
                    why = warm_up(state['port'], state.get('served'), deadline, cancelled)
                    if is_cancelled():
                        return False, '已手动停止'
                    _note(state.get('log'), f'warm-up {"failed after" if why else "done in"} '
                                            f'{time.monotonic() - t0:.1f} s{": " + why if why else ""}')
                    if not self.active(state):   # the warm-up took the server down (out of memory, a crash)
                        return False, '服务在预热时退出：' + (why_down(state)
                                                             or ' | '.join(log_tail(state.get('log'), 6)))
                    with self._lock:
                        if is_cancelled():
                            return False, '已手动停止'
                        current = self.read_state()
                        if current and (current.get('stopped_at')
                                        or (state.get('started_at') and current.get('started_at') != state.get('started_at'))
                                        or (state.get('pid') and current.get('pid') != state.get('pid'))):
                            return False, '已手动停止'
                        state['ready_at'] = time.time()
                        self.write_state(state)
                    return True, ''
                time.sleep(3)
            return False, f'启动超时（{timeout // 60} 分钟）'
        finally:
            with self._lock:
                self._waiting.discard(token)

    def wait_gpu_free(self, max_gib=2.0, timeout=60, cancelled=None):
        """After a stop: until the GPUs hold at most max_gib (memory of other processes stays); True when they do."""
        deadline = time.monotonic() + timeout
        is_cancelled = cancelled or (lambda: False)
        while True:
            if is_cancelled():
                return False
            g = gpus()
            if not g or g['mem_used'] <= max_gib:
                return True
            if time.monotonic() > deadline:
                return False
            time.sleep(2)

    # --- status for the page ---

    def status(self):
        with self._lock:
            if self._status['body'] is not None and time.monotonic() - self._status['t'] < 1.5:
                return self._status['body']
        state = self.read_state()
        body = {'state': 'offline', 'model': state.get('model'), 'label': state.get('label', ''), 'gpu': gpus(),
                'port': state.get('port'), 'served': state.get('served')}
        if state and self.active(state):
            text = _read_tail(state.get('log'))
            version = _VERSION.findall(text)
            body.update(started_at=state.get('started_at'), options=state.get('options'),
                        elapsed=round(time.time() - state.get('started_at', time.time())),
                        version=version[-1] if version else '', layers=len(set(_LAYER.findall(text))))
            why = why_down(state, text)
            with self._lock:
                waiting = any(p == state.get('port') for p, _ in self._waiting)
            if why:   # still in its scope, but going
                body.update(state='failed', error=why, tail=log_tail(state.get('log'), 6))
            # online once wait_ready saw /health pass; /v1/models when nothing here waits (the console restarted)
            elif state.get('ready_at') or (not waiting and models_ok(state.get('port'))):
                decodes = _DECODE_AT.findall(text)[-40:]
                prefills = _PREFILL_AT.findall(text)
                body.update(state='online', progress=100, phase='online', phase_label='在线')
                now = time.time()
                if decodes:
                    stamp, running, tokens, accept, tps = decodes[-1]
                    spark = [float(d[4]) for d in decodes]
                    if _fresh([d[0] for d in decodes], now, 6.0):
                        body.update(running=int(running), tokens=int(tokens), accept=float(accept) if accept else None,
                                    tps=float(tps), spark=spark)
                    else:   # no decode line for a while: nothing decodes (a prefill may run, below)
                        body.update(running=0, tokens=int(tokens), accept=None, tps=0.0, spark=spark + [0.0])
                if prefills and _fresh([p[0] for p in prefills], now, 20.0) and (
                        not decodes or prefills[-1][0] >= decodes[-1][0]):
                    # a prefill after the newest decode line: its requests and those it joins run
                    body['running'] = int(prefills[-1][1]) + int(prefills[-1][2])
                    body.setdefault('tps', 0.0)
                last = _PREFILL.findall(text)
                if last:
                    body['last_prefill'] = int(last[-1][1])
                if state.get('ready_at'):
                    body['load_s'] = round(state['ready_at'] - state['started_at'])
            else:
                phase, label, pct = _progress(text)
                body.update(state='loading', progress=pct, phase=phase, phase_label=label)
            body.setdefault('tail', log_tail(state.get('log')))
        elif state.get('started_at') and not state.get('stopped_at'):
            body.update(state='failed', error=state.get('error') or why_down(state) or '进程已退出',
                        tail=log_tail(state.get('log'), 6))
        with self._lock:
            self._status.update(t=time.monotonic(), body=body)
        return body
