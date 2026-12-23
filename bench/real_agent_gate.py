#!/usr/bin/env python3
"""Automated 10-minute real coding-agent release gate (XTier & XFlare).

Replaces manual "15-minute dsh" checks with a reproducible, stdlib-only,
multi-turn streaming coding-agent + mid-session multimodal session that enforces
hard PASS/FAIL release gates:

  Phase 1 (~50% budget): Cold long-context prefill (64K default) + multi-turn
    OpenAI tool loop (read_file/list_dir/grep/edit_file/write_file/check_python)
    probing small (<600), mid (640..2048), and large (>2500) incremental deltas.
  Phase 2 (~20% budget): Mid-session multimodal turn (2 deterministic RGB PNGs)
    inside the same 100K+ conversation, followed by pure-text turns verifying
    that images do NOT invalidate prefix cache or trigger full prefill recompute.
  Phase 3 (remaining budget up to --duration 600s): Long code rewrite & recall
    endurance turns exercising speculative decoding / Recall / SAM stability.

Machine-checked gates:
  1. zero_request_errors        : 0 HTTP/SSE/transport errors, >= min_turns ok
  2. prefix_hit_rate            : mean incremental cached / prev_prompt >= 0.95
  3. post_image_prefix_retention: post-image pure-text cached / pre_image >= 0.90
  4. mid_band_ttft_p90          : 640..2048 new-token turns P90 TTFT <= threshold
  5. decode_speed_floor         : optional mean decode tok/s / verify step ms
  6. log_audit                  : 0 fatal lines, 0 PIL Rust-mm fallback (XTier),
                                  bounded <2048 elastic hot-slot churn

Examples:
  # Tier 3 full 10-minute release gate (wrap with tools/low_cpu.sh on host):
  bash tools/low_cpu.sh python bench/real_agent_gate.py \\
      --port 39504 --model DeepSeek-V4.1-Flash --engine xtier \\
      --duration 600 --log-file /path/to/server.log --out /tmp/real_agent.json

  # Tier 2 quick 2-3 minute gate:
  python bench/real_agent_gate.py --port 39504 --quick --log-file /path/to/server.log

  # Offline dry-run (verifies sandbox, prompt tiers, PNG builder, zero GPU):
  python bench/real_agent_gate.py --dry-run
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import py_compile
import re
import shutil
import statistics as st
import struct
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FATAL_LOG_RE = re.compile(
    r'Traceback|OutOfMemoryError|CUDA out of memory|CUDA_ERROR_|FATAL|'
    r'Scheduler hit|does not know|SIGSEGV|SIGABRT|panicked at|'
    r'\bgpu_timeouts=[1-9]\d*|\btimeouts=[1-9]\d*'
)
PIL_FALLBACK_RE = re.compile(r'Rust image processor unavailable;\s*using PIL', re.I)
ELASTIC_REL_RE = re.compile(
    r'xtier elastic cache:\s*released\s+(\d+)\s+extra slots.*?for a forward of\s+(\d+)\s+tokens'
    r'(?:\s+at a\s+(\d+)-token context)?'
)
RECALL_LANDED_RE = re.compile(r'xtier recall:.*?\blanded=(\d+)')
XFLARE_HIT_RE = re.compile(r'\bgpu_hit[=:\s]+([0-9.]+%?)')
SKIP_DIRS = {'.git', '__pycache__', 'build', 'target', 'results', 'node_modules', '.venv', 'venv', 'exports'}
CORPUS_EXTS = {'.py', '.rs', '.cpp', '.h', '.cuh', '.md'}

SYSTEM_PROMPT = (
    '你是一个在终端里工作的编码代理。工作目录是一个真实推理引擎仓库的沙盒副本。\n'
    '规则：先阅读或检索相关代码再提出修改；修改代码用 edit_file 或 write_file，'
    '写完用 check_python 做语法检查；回复使用简洁中文，避免无意义长篇废话。'
)

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': '读取工作目录内文件内容（带行号）。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string', 'description': '相对路径'},
                    'start_line': {'type': 'integer'},
                    'end_line': {'type': 'integer'},
                },
                'required': ['path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_dir',
            'description': '列出工作目录内子目录和文件。',
            'parameters': {
                'type': 'object',
                'properties': {'path': {'type': 'string'}},
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'grep',
            'description': '按正则搜索代码，返回 路径:行号:内容。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'pattern': {'type': 'string'},
                    'path': {'type': 'string'},
                },
                'required': ['pattern'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'edit_file',
            'description': '将文件中唯一出现的 old_string 替换为 new_string。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'old_string': {'type': 'string'},
                    'new_string': {'type': 'string'},
                },
                'required': ['path', 'old_string', 'new_string'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': '写入或覆盖工作目录内的文件。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'content': {'type': 'string'},
                },
                'required': ['path', 'content'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'check_python',
            'description': '用 py_compile 对 Python 文件做语法检查（不执行）。',
            'parameters': {
                'type': 'object',
                'properties': {'path': {'type': 'string'}},
                'required': ['path'],
            },
        },
    },
]


def make_png_data_url(width: int, height: int, pattern: str = 'bars') -> str:
    """Build a deterministic valid RGB PNG data URL using stdlib only."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if pattern == 'bars':
                # High-contrast red/blue/green horizontal benchmark bars
                if y < height // 3:
                    r, g, b = (220, 48, 48) if x < (width * 3) // 4 else (240, 240, 245)
                elif y < (height * 2) // 3:
                    r, g, b = (40, 110, 230) if x < width // 2 else (240, 240, 245)
                else:
                    r, g, b = (36, 170, 96) if x < (width * 2) // 3 else (240, 240, 245)
            else:
                # High-contrast amber/teal quadrant grid
                top = y < height // 2
                left = x < width // 2
                if top and left:
                    r, g, b = (235, 165, 30)
                elif top and not left:
                    r, g, b = (25, 150, 145)
                elif not top and left:
                    r, g, b = (95, 70, 200)
                else:
                    r, g, b = (45, 55, 72)
                if x % 32 == 0 or y % 32 == 0:
                    r, g, b = (250, 250, 250)
            raw.extend((r, g, b))
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    png = (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', ihdr)
        + chunk(b'IDAT', zlib.compress(bytes(raw), level=1))
        + chunk(b'IEND', b'')
    )
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


class Sandbox:
    """Isolated temporary copy of repository source files for safe agent tool calls."""

    def __init__(self, corpus_dir: Path, max_files: int = 240):
        self.root = Path(tempfile.mkdtemp(prefix='real_agent_gate_'))
        self.files: list[str] = []
        src_root = corpus_dir.resolve()
        collected: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(src_root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.'))
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.suffix not in CORPUS_EXTS:
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if sz == 0 or sz > 512_000:
                    continue
                collected.append(p)
        # Prefer Python & Rust/C++ sources first for rich coding context
        collected.sort(key=lambda p: (0 if p.suffix == '.py' else 1 if p.suffix in {'.rs', '.cpp', '.h'} else 2, str(p)))
        for p in collected[:max_files]:
            rel = p.relative_to(src_root)
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            self.files.append(rel.as_posix())
        if not self.files:
            # Fallback synthetic source if corpus_dir had no matching files
            fallback = self.root / 'sample_engine.py'
            fallback.write_text(
                '"""Fallback synthetic module for real_agent_gate."""\n'
                + '\n'.join(f'def step_{i}(x: int) -> int:\n    return x + {i}\n' for i in range(120)),
                encoding='utf-8',
            )
            self.files.append('sample_engine.py')

    def _safe_path(self, rel: str) -> Path:
        q = (self.root / str(rel).lstrip('/')).resolve()
        if q != self.root and self.root not in q.parents:
            raise ValueError('path escapes sandbox root')
        return q

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, 't_' + name, None)
        if fn is None:
            return f'错误：未知工具 {name}'
        try:
            return fn(**args)
        except TypeError as e:
            return f'参数错误：{e}'
        except Exception as e:
            return f'错误：{type(e).__name__}: {e}'

    def t_read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        lines = self._safe_path(path).read_text(encoding='utf-8', errors='replace').splitlines()
        a = max(1, int(start_line or 1))
        b = min(len(lines), int(end_line or len(lines)), a + 999)
        body = '\n'.join(f'{i:6d}\t{lines[i - 1]}' for i in range(a, b + 1))
        if b < len(lines):
            body += f'\n... (共 {len(lines)} 行，可用 start_line/end_line 继续读)'
        return body

    def t_list_dir(self, path: str = '.') -> str:
        d = self._safe_path(path)
        return '\n'.join(sorted((e.name + '/') if e.is_dir() else e.name for e in d.iterdir())[:200])

    def t_grep(self, pattern: str, path: str = '.') -> str:
        rx = re.compile(pattern)
        base = self._safe_path(path)
        files = [base] if base.is_file() else [self.root / rel for rel in self.files if (self.root / rel).is_file()]
        out: list[str] = []
        for f in files:
            try:
                rel = f.relative_to(self.root).as_posix()
                if base.is_dir() and base != self.root and not str(f).startswith(str(base)):
                    continue
                for i, ln in enumerate(f.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                    if rx.search(ln):
                        out.append(f'{rel}:{i}:{ln[:180]}')
                        if len(out) >= 120:
                            return '\n'.join(out) + '\n... (截断至前 120 条)'
            except OSError:
                continue
        return '\n'.join(out) or '无匹配'

    def t_edit_file(self, path: str, old_string: str, new_string: str) -> str:
        f = self._safe_path(path)
        s = f.read_text(encoding='utf-8')
        n = s.count(old_string)
        if n != 1:
            return f'错误：old_string 出现 {n} 次（必须恰好 1 次）'
        f.write_text(s.replace(old_string, new_string, 1), encoding='utf-8')
        return f'已修改 {path}'

    def t_write_file(self, path: str, content: str) -> str:
        f = self._safe_path(path)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content, encoding='utf-8')
        return f'已写入 {path}（{len(content.splitlines())} 行）'

    def t_check_python(self, path: str) -> str:
        try:
            py_compile.compile(str(self._safe_path(path)), doraise=True, cfile=os.devnull)
            return '语法检查通过'
        except py_compile.PyCompileError as e:
            return f'语法错误：{e.msg}'

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def approx_tokens(text: str, chars_per_tok: float = 3.3) -> int:
    return max(1, int(len(text) / chars_per_tok))


def build_excerpt_for_tokens(sb: Sandbox, file_cursor: list[int], target_tokens: int, chars_per_tok: float) -> tuple[str, list[str]]:
    """Collect authentic codebase excerpts sized closely to target_tokens."""
    want_chars = max(200, int(target_tokens * chars_per_tok))
    parts: list[str] = []
    used_files: list[str] = []
    total = 0
    n_files = len(sb.files)
    attempts = 0
    while total < want_chars and attempts < n_files * 2:
        idx = file_cursor[0] % n_files
        file_cursor[0] += 1
        attempts += 1
        rel = sb.files[idx]
        text = sb.t_read_file(rel, 1, 260)
        rem = want_chars - total
        if len(text) > rem + 400 and rem > 300:
            text = text[:rem] + '\n... (excerpt truncated)'
        parts.append(f'--- FILE: {rel} ---\n{text}')
        used_files.append(rel)
        total += len(parts[-1])
    return '\n\n'.join(parts), used_files


def seed_initial_history(sb: Sandbox, target_ctx: int, run_id: str, chars_per_tok: float = 3.3) -> tuple[list[dict], int, int]:
    """Build cold-start conversation with pre-filled read_file turns up to target_ctx tokens."""
    primary_file = next((f for f in sb.files if f.endswith('.py')), sb.files[0])
    msgs: list[dict] = [
        {'role': 'system', 'content': f'[real-agent-gate run={run_id}]\n{SYSTEM_PROMPT}'},
        {
            'role': 'user',
            'content': (
                f'请先结合下方已读源码，梳理 `{primary_file}` 的核心结构与关键边界条件，'
                '先用 grep 或 read_file 核实 1 个关键函数后再给出简洁架构要点（不超过 150 字）。'
            ),
        },
    ]
    used_tok = approx_tokens(msgs[0]['content'] + msgs[1]['content'] + json.dumps(TOOLS, ensure_ascii=False), chars_per_tok)
    file_idx = 0
    pass_num = 0
    call_id = 0
    while used_tok < target_ctx:
        rel = sb.files[file_idx % len(sb.files)]
        file_idx += 1
        if file_idx % len(sb.files) == 0:
            pass_num += 1
            if pass_num > 8:
                break
        start_line = 1 + pass_num * 250
        text = sb.t_read_file(rel, start_line, start_line + 349)
        if not text.strip():
            continue
        est = approx_tokens(text, chars_per_tok) + 28
        if used_tok + est > target_ctx * 1.06 and call_id >= 2:
            # Trim final padding chunk cleanly to target
            rem_chars = max(400, int((target_ctx - used_tok) * chars_per_tok))
            text = text[:rem_chars]
            est = approx_tokens(text, chars_per_tok) + 28
        cid = f'call_seed_{call_id}'
        call_id += 1
        msgs.append({
            'role': 'assistant',
            'content': '',
            'tool_calls': [{
                'id': cid,
                'type': 'function',
                'function': {'name': 'read_file', 'arguments': json.dumps({'path': rel, 'start_line': start_line})},
            }],
        })
        msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': text})
        used_tok += est
    return msgs, used_tok, file_idx


def detect_model(base_url: str) -> str:
    req = urllib.request.Request(f'{base_url}/v1/models')
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    models = data.get('data') or []
    if not models:
        raise RuntimeError(f'No models returned by {base_url}/v1/models')
    return models[0]['id']


def read_verify_calls(base_url: str) -> float | None:
    """Query SGLang /metrics if available; return None on non-Prometheus engines (e.g. XFlare)."""
    try:
        with urllib.request.urlopen(f'{base_url}/metrics', timeout=4) as resp:
            text = resp.read().decode('utf-8', errors='replace')
    except Exception:
        return None
    m = re.search(r'^sglang:spec_verify_calls_total\{[^}]*\}\s+([0-9.eE+-]+)$', text, re.M)
    return float(m.group(1)) if m else None


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    use_tools: bool,
    chat_kwargs: dict,
    timeout: int = 300,
) -> dict:
    """Send one streaming OpenAI chat completion request via stdlib http.client."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or '127.0.0.1'
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    path_prefix = parsed.path.rstrip('/')
    conn_cls = http.client.HTTPSConnection if parsed.scheme == 'https' else http.client.HTTPConnection

    body: dict = {
        'model': model,
        'messages': messages,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if use_tools:
        body['tools'] = TOOLS
        body['tool_choice'] = 'auto'
    if chat_kwargs:
        body['chat_template_kwargs'] = chat_kwargs

    v0 = read_verify_calls(base_url)
    t0 = time.monotonic()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    usage: dict | None = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    tool_calls_map: dict[int, dict] = {}
    finish_reason: str | None = None
    sse_err = None
    done_seen = False

    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request(
            'POST',
            f'{path_prefix}/v1/chat/completions',
            body=json.dumps(body, ensure_ascii=False).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'Connection': 'close'},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_txt = resp.read().decode('utf-8', errors='replace')[:400]
            return {
                'ok': False,
                'http': resp.status,
                'err': err_txt,
                'wall_s': round(time.monotonic() - t0, 3),
            }
        buf = b''
        while True:
            chunk = resp.read1(16384)
            if not chunk:
                break
            buf += chunk
            while b'\n' in buf:
                raw_line, buf = buf.split(b'\n', 1)
                line = raw_line.strip()
                if not line or not line.startswith(b'data:'):
                    continue
                payload_b = line[5:].strip()
                if payload_b == b'[DONE]':
                    done_seen = True
                    continue
                obj = json.loads(payload_b.decode('utf-8'))
                if obj.get('error'):
                    sse_err = obj['error']
                    continue
                if obj.get('usage'):
                    usage = obj['usage']
                for ch in obj.get('choices') or []:
                    if ch.get('finish_reason'):
                        finish_reason = ch['finish_reason']
                    delta = ch.get('delta') or {}
                    got_tok = False
                    if delta.get('content'):
                        content_parts.append(delta['content'])
                        got_tok = True
                    if delta.get('reasoning_content'):
                        reason_parts.append(delta['reasoning_content'])
                        got_tok = True
                    for tc in delta.get('tool_calls') or []:
                        idx = int(tc.get('index', 0))
                        entry = tool_calls_map.setdefault(idx, {'id': None, 'name': '', 'arguments': ''})
                        if tc.get('id'):
                            entry['id'] = tc['id']
                        fn = tc.get('function') or {}
                        if fn.get('name'):
                            entry['name'] += fn['name']
                        if fn.get('arguments'):
                            entry['arguments'] += fn['arguments']
                        got_tok = True
                    if got_tok:
                        now = time.monotonic()
                        if first_tok_t is None:
                            first_tok_t = now
                        last_tok_t = now
    except Exception as e:
        return {
            'ok': False,
            'http': 0,
            'err': f'{type(e).__name__}: {e}',
            'wall_s': round(time.monotonic() - t0, 3),
        }
    finally:
        conn.close()

    t_end = time.monotonic()
    v1 = read_verify_calls(base_url)
    verify_steps = (v1 - v0) if (v0 is not None and v1 is not None and v1 >= v0) else None

    prompt_tokens = (usage or {}).get('prompt_tokens')
    details = (usage or {}).get('prompt_tokens_details') or {}
    cached_tokens = details.get('cached_tokens')
    if cached_tokens is None and usage is not None and 'prompt_cache_hit_tokens' in usage:
        cached_tokens = usage.get('prompt_cache_hit_tokens')
    comp_tokens = (usage or {}).get('completion_tokens') or 0

    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    decode_s = (last_tok_t - first_tok_t) if (first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t) else 0.0
    decode_tps = ((comp_tokens - 1) / decode_s) if (decode_s > 0.02 and comp_tokens > 2) else None
    step_ms = (1000.0 * decode_s / verify_steps) if (verify_steps and verify_steps > 0 and decode_s > 0.02) else None
    accept_len = (comp_tokens / verify_steps) if (verify_steps and verify_steps > 0 and comp_tokens > 0) else None

    calls_ordered = [tool_calls_map[k] for k in sorted(tool_calls_map)]
    ok = (sse_err is None) and (done_seen or finish_reason is not None) and (
        bool(content_parts) or bool(reason_parts) or bool(calls_ordered)
    )
    return {
        'ok': ok,
        'http': 200,
        'err': str(sse_err) if sse_err else (None if ok else 'empty stream or missing finish'),
        'prompt_tokens': prompt_tokens,
        'cached_tokens': cached_tokens,
        'output_tokens': comp_tokens,
        'ttft_s': round(ttft_s, 3),
        'decode_s': round(decode_s, 3),
        'wall_s': round(t_end - t0, 3),
        'decode_tps': round(decode_tps, 1) if decode_tps is not None else None,
        'verify_steps': round(verify_steps, 1) if verify_steps is not None else None,
        'accept_len': round(accept_len, 3) if accept_len is not None else None,
        'step_ms': round(step_ms, 2) if step_ms is not None else None,
        'finish_reason': finish_reason,
        'content': ''.join(content_parts),
        'reasoning': ''.join(reason_parts),
        'tool_calls': calls_ordered,
    }


def append_assistant_and_tools(messages: list[dict], res: dict, sb: Sandbox, turn_idx: int) -> list[str]:
    """Append assistant response + executed tool outputs to conversation history."""
    executed: list[str] = []
    calls = res.get('tool_calls') or []
    if calls:
        tc_payload = []
        tool_msgs = []
        for j, c in enumerate(calls):
            cid = c.get('id') or f'call_t{turn_idx}_{j}'
            raw_args = c.get('arguments') or '{}'
            try:
                parsed = json.loads(raw_args)
                if not isinstance(parsed, dict):
                    raise ValueError('arguments must be JSON object')
                clean_args = raw_args
                out = sb.call(c['name'], parsed)
            except Exception as e:
                clean_args = '{}'
                out = f'参数解析失败：{e}'
            tc_payload.append({
                'id': cid,
                'type': 'function',
                'function': {'name': c['name'], 'arguments': clean_args},
            })
            tool_msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': out})
            executed.append(c['name'])
        messages.append({'role': 'assistant', 'content': res.get('content') or '', 'tool_calls': tc_payload})
        messages.extend(tool_msgs)
    else:
        messages.append({'role': 'assistant', 'content': res.get('content') or '(empty)'})
    return executed


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def audit_log(log_file: Path | None, start_offset: int, engine: str, with_images: bool) -> dict:
    """Scan the server log window for fatal errors, PIL fallback, elastic churn, and telemetry."""
    if not log_file or not log_file.is_file():
        return {'available': False, 'log_file': str(log_file) if log_file else None}
    raw_all = log_file.read_bytes()
    full_txt = raw_all.decode('utf-8', errors='replace')
    win_txt = raw_all[start_offset:].decode('utf-8', errors='replace')

    fatals = [ln.strip()[:220] for ln in win_txt.splitlines() if FATAL_LOG_RE.search(ln)]
    pil_lines = [ln.strip()[:220] for ln in full_txt.splitlines() if PIL_FALLBACK_RE.search(ln)]

    elastic_small = 0
    elastic_large = 0
    elastic_slots_small = 0
    for m in ELASTIC_REL_RE.finditer(win_txt):
        slots = int(m.group(1))
        fwd_toks = int(m.group(2))
        if fwd_toks < 2048:
            elastic_small += 1
            elastic_slots_small += slots
        else:
            elastic_large += 1

    # Recall landed delta across the run window
    before_landed = [int(m.group(1)) for m in RECALL_LANDED_RE.finditer(raw_all[:start_offset].decode('utf-8', errors='replace'))]
    win_landed = [int(m.group(1)) for m in RECALL_LANDED_RE.finditer(win_txt)]
    recall_delta = None
    if win_landed:
        base = before_landed[-1] if before_landed else 0
        recall_delta = max(0, win_landed[-1] - base)

    xflare_hits = XFLARE_HIT_RE.findall(win_txt)
    detected_engine = engine
    if detected_engine == 'auto':
        if 'xtier' in full_txt.lower() or 'sglang' in full_txt.lower():
            detected_engine = 'xtier'
        elif 'xflare' in full_txt.lower() or 'helios' in full_txt.lower():
            detected_engine = 'xflare'

    return {
        'available': True,
        'log_file': str(log_file),
        'detected_engine': detected_engine,
        'window_bytes': len(raw_all) - start_offset,
        'fatal_count': len(fatals),
        'fatal_samples': fatals[:8],
        'pil_fallback_count': len(pil_lines),
        'pil_fallback_samples': pil_lines[:4],
        'elastic_releases_lt_2048': elastic_small,
        'elastic_slots_lt_2048': elastic_slots_small,
        'elastic_releases_ge_2048': elastic_large,
        'recall_landed_delta': recall_delta,
        'xflare_gpu_hit_last': xflare_hits[-1] if xflare_hits else None,
        'checked_pil': with_images and detected_engine == 'xtier',
    }


def evaluate_gates(
    turns: list[dict],
    log_info: dict,
    args: argparse.Namespace,
    pre_image_prompt_tokens: int | None,
) -> tuple[bool, list[dict]]:
    """Evaluate all hard PASS/FAIL release gates and return (all_passed, gate_list)."""
    gates: list[dict] = []

    def add_gate(name: str, passed: bool, detail: str, skipped: bool = False) -> None:
        gates.append({'name': name, 'status': 'SKIP' if skipped else ('PASS' if passed else 'FAIL'), 'detail': detail})

    # 1. Request stability & minimum turns
    errs = [t for t in turns if not t.get('ok')]
    ok_turns = [t for t in turns if t.get('ok')]
    min_turns = args.min_turns if args.min_turns is not None else (5 if args.quick else 12)
    add_gate(
        'zero_request_errors',
        len(errs) == 0 and len(ok_turns) >= min_turns,
        f'ok={len(ok_turns)}/{len(turns)} (min_turns={min_turns}), errors={len(errs)}',
    )

    # 2. Incremental prefix cache hit rate (excluding turn 0 cold prefill and multimodal image turn)
    inc_ratios: list[float] = []
    for t in ok_turns:
        if t['turn'] == 0 or t.get('is_image'):
            continue
        prev_p = t.get('prev_prompt_tokens')
        cached = t.get('cached_tokens')
        if prev_p and prev_p > 0 and cached is not None:
            inc_ratios.append(min(1.0, cached / prev_p))
    if inc_ratios and args.min_prefix_hit > 0:
        mean_hit = st.mean(inc_ratios)
        min_hit = min(inc_ratios)
        add_gate(
            'prefix_hit_rate',
            mean_hit >= args.min_prefix_hit,
            f'mean={mean_hit * 100:.2f}% min={min_hit * 100:.2f}% over {len(inc_ratios)} turns (gate >= {args.min_prefix_hit * 100:.1f}%)',
        )
    else:
        add_gate('prefix_hit_rate', True, 'server did not report cached_tokens or gate disabled', skipped=True)

    # 3. Post-image prefix retention (no full prefill recompute after mid-session image)
    post_img_turns = [t for t in ok_turns if t.get('phase') == 'post_image' and not t.get('is_image')]
    if args.with_images and pre_image_prompt_tokens and post_img_turns:
        retentions = [
            t['cached_tokens'] / pre_image_prompt_tokens
            for t in post_img_turns
            if t.get('cached_tokens') is not None
        ]
        if retentions:
            worst_ret = min(retentions)
            add_gate(
                'post_image_prefix_retention',
                worst_ret >= args.min_post_image_retention,
                f'min_retention={worst_ret * 100:.2f}% across {len(retentions)} post-image turns '
                f'(pre_image={pre_image_prompt_tokens} tok, gate >= {args.min_post_image_retention * 100:.1f}%)',
            )
        else:
            add_gate('post_image_prefix_retention', True, 'cached_tokens unavailable on post-image turns', skipped=True)
    else:
        add_gate('post_image_prefix_retention', True, 'images disabled or phase not reached', skipped=True)

    # 4. Mid-band incremental TTFT cliff check (640..2048 new tokens)
    mid_ttfts = [
        t['ttft_s']
        for t in ok_turns
        if t['turn'] > 0 and not t.get('is_image') and t.get('new_tokens') is not None and 640 <= t['new_tokens'] <= 2048
    ]
    if mid_ttfts and args.max_mid_ttft > 0:
        p50 = percentile(mid_ttfts, 0.50)
        p90 = percentile(mid_ttfts, 0.90)
        add_gate(
            'mid_band_ttft_p90',
            p90 <= args.max_mid_ttft,
            f'n={len(mid_ttfts)} p50={p50:.3f}s p90={p90:.3f}s max={max(mid_ttfts):.3f}s (gate <= {args.max_mid_ttft:.2f}s)',
        )
    else:
        add_gate(
            'mid_band_ttft_p90',
            True,
            f'n={len(mid_ttfts)} mid-band turns, gate={args.max_mid_ttft}s',
            skipped=True,
        )

    # 5. Optional decode speed & step ms floor
    dec_vals = [t['decode_tps'] for t in ok_turns if t.get('decode_tps') is not None and (t.get('output_tokens') or 0) >= 32]
    step_vals = [t['step_ms'] for t in ok_turns if t.get('step_ms') is not None and (t.get('verify_steps') or 0) >= 8]
    if dec_vals and args.min_decode_tps > 0:
        mean_dec = st.mean(dec_vals)
        add_gate(
            'decode_speed_floor',
            mean_dec >= args.min_decode_tps,
            f'mean={mean_dec:.1f} tok/s p50={st.median(dec_vals):.1f} (gate >= {args.min_decode_tps:.1f})',
        )
    else:
        info = f'mean={st.mean(dec_vals):.1f} tok/s' if dec_vals else 'no long decode turns'
        add_gate('decode_speed_floor', True, f'report-only ({info})', skipped=True)

    if step_vals and args.max_step_ms > 0:
        mean_ms = st.mean(step_vals)
        add_gate(
            'verify_step_ms_ceiling',
            mean_ms <= args.max_step_ms,
            f'mean={mean_ms:.2f} ms/step (gate <= {args.max_step_ms:.2f})',
        )
    else:
        info = f'mean={st.mean(step_vals):.2f} ms/step' if step_vals else 'verify_steps unavailable'
        add_gate('verify_step_ms_ceiling', True, f'report-only ({info})', skipped=True)

    # 6. Server log audit (fatals, PIL Rust-mm fallback, elastic churn, optional Recall landed)
    if log_info.get('available'):
        add_gate(
            'log_zero_fatals',
            log_info['fatal_count'] == 0,
            f"fatals={log_info['fatal_count']}" + (f" sample={log_info['fatal_samples'][0]}" if log_info['fatal_samples'] else ''),
        )
        if args.forbid_pil_fallback and log_info.get('checked_pil'):
            add_gate(
                'rust_mm_no_pil_fallback',
                log_info['pil_fallback_count'] == 0,
                f"pil_fallback_warnings={log_info['pil_fallback_count']}",
            )
        else:
            add_gate('rust_mm_no_pil_fallback', True, 'skipped for non-xtier or text-only', skipped=True)

        small_turns = sum(
            1 for t in ok_turns
            if t['turn'] > 0 and not t.get('is_image') and (t.get('new_tokens') or 0) < 2048
        )
        if log_info.get('detected_engine') == 'xtier' and small_turns > 0 and args.max_small_elastic_ratio >= 0:
            rel_cnt = log_info['elastic_releases_lt_2048']
            ratio = rel_cnt / max(1, small_turns)
            add_gate(
                'elastic_slot_churn_lt_2048',
                ratio <= args.max_small_elastic_ratio,
                f'releases_lt_2048={rel_cnt} ({log_info["elastic_slots_lt_2048"]} slots) / {small_turns} turns '
                f'= {ratio * 100:.1f}% (gate <= {args.max_small_elastic_ratio * 100:.0f}%)',
            )
        else:
            add_gate('elastic_slot_churn_lt_2048', True, 'non-xtier or disabled', skipped=True)

        if args.require_recall_landed:
            delta = log_info.get('recall_landed_delta')
            add_gate(
                'recall_landed_nonzero',
                delta is not None and delta > 0,
                f'recall_landed_delta={delta}',
            )
    else:
        add_gate('log_zero_fatals', True, 'no --log-file supplied', skipped=True)

    all_ok = all(g['status'] in ('PASS', 'SKIP') for g in gates)
    return all_ok, gates


def build_phase_prompts(sb: Sandbox, file_cursor: list[int], chars_per_tok: float, quick: bool) -> list[dict]:
    """Build deterministic multi-band prompts covering small, mid (640..2048), large (>2500), image & rewrite."""
    target_py = next((f for f in sb.files if f.endswith('.py')), sb.files[0])
    mid1_txt, _ = build_excerpt_for_tokens(sb, file_cursor, 1050, chars_per_tok)
    mid2_txt, _ = build_excerpt_for_tokens(sb, file_cursor, 1450, chars_per_tok)
    mid3_txt, _ = build_excerpt_for_tokens(sb, file_cursor, 1820, chars_per_tok)
    large_txt, _ = build_excerpt_for_tokens(sb, file_cursor, 3000, chars_per_tok)

    plan: list[dict] = [
        {
            'phase': 'phase1_small',
            'band': 'small',
            'is_image': False,
            'use_tools': True,
            'content': (
                f'请用 grep 搜索 `{target_py}` 里的函数定义，然后用 3 条要点总结其输入输出边界。'
            ),
        },
        {
            'phase': 'phase1_mid',
            'band': 'mid',
            'is_image': False,
            'use_tools': True,
            'content': (
                '以下是刚抓取的一段关联模块日志与代码片段，请结合上文找出其中可能存在性能抖动或边界问题的 2 个位置'
                '（如有需要可调用 read_file 验证），简明作答：\n\n' + mid1_txt
            ),
        },
        {
            'phase': 'phase1_mid',
            'band': 'mid',
            'is_image': False,
            'use_tools': True,
            'content': (
                '继续增量评审以下模块片段，核对异常处理、显存/内存释放顺序与返回值契约，给出简明检查结论：\n\n'
                + mid2_txt
            ),
        },
    ]
    if not quick:
        plan.append({
            'phase': 'phase1_mid',
            'band': 'mid',
            'is_image': False,
            'use_tools': True,
            'content': (
                '下面是一段接近 2K token 边界的工具回传摘要，请核对其中配置项和错误分支是否一致，直接列 3 条结论：\n\n'
                + mid3_txt
            ),
        })
        plan.append({
            'phase': 'phase1_large',
            'band': 'large',
            'is_image': False,
            'use_tools': True,
            'content': (
                '以下是一次较大的批量源码回传（>2.5K tok），请将其与前文读过的文件对照，'
                '列出 3 个跨模块调用依赖点，并在沙盒里用 write_file 新建 `gate_notes.py` 写一个简短的 Python 检查函数，'
                '再用 check_python 验证语法：\n\n' + large_txt
            ),
        })
    return plan


def build_post_image_prompts(sb: Sandbox, file_cursor: list[int], chars_per_tok: float, quick: bool) -> list[dict]:
    mid_post_txt, _ = build_excerpt_for_tokens(sb, file_cursor, 1150, chars_per_tok)
    prompts = [
        {
            'phase': 'post_image',
            'band': 'small',
            'is_image': False,
            'use_tools': False,
            'content': '基于刚才那两张图和前面读过的代码，用 3 句话说明哪一条对比指标改善最明显，不要重复贴代码。',
        },
        {
            'phase': 'post_image',
            'band': 'mid',
            'is_image': False,
            'use_tools': True,
            'content': (
                '继续在同一个会话里做增量代码审查（验证插图后上下文前缀完整保留），'
                '请核对下面这段代码的边界条件并简短总结：\n\n' + mid_post_txt
            ),
        },
    ]
    if not quick:
        prompts.extend([
            {
                'phase': 'post_image',
                'band': 'small',
                'is_image': False,
                'use_tools': True,
                'content': '请用 list_dir 查看沙盒根目录，再确认前面提到的第一个核心文件的名字与职责（50 字内）。',
            },
            {
                'phase': 'post_image',
                'band': 'small',
                'is_image': False,
                'use_tools': False,
                'content': '回忆本会话最开始系统提示里的 run ID（方括号里的字符串），直接原样输出它。',
            },
        ])
    return prompts


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Automated 10-minute real coding-agent release gate (XTier & XFlare)')
    ap.add_argument('--url', default='', help='Server base URL (default: http://127.0.0.1:<port>)')
    ap.add_argument('--port', type=int, default=39504, help='Local server port when --url is omitted (default: 39504)')
    ap.add_argument('--model', default='', help='Served model name (auto-detected via /v1/models if omitted)')
    ap.add_argument('--engine', choices=('auto', 'xtier', 'xflare'), default='auto', help='Engine hint for log audit')
    ap.add_argument('--corpus-dir', default=str(ROOT), help='Source repository directory for sandbox context')
    ap.add_argument('--duration', type=int, default=600, help='Total time budget in seconds (default: 600 = 10 min)')
    ap.add_argument('--target-ctx', type=int, default=64000, help='Initial cold prefill context tokens (default: 64000)')
    ap.add_argument('--max-tokens', type=int, default=768, help='Per-turn max_tokens (default: 768)')
    ap.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature (default: 0.0)')
    ap.add_argument('--request-timeout', type=int, default=300, help='Per-request HTTP timeout in seconds')
    ap.add_argument('--quick', action='store_true', help='Tier 2 quick mode (~2-3 min, 32K ctx, compact phases)')
    ap.add_argument('--with-images', dest='with_images', action='store_true', default=True, help='Enable mid-session multimodal turns (default)')
    ap.add_argument('--no-images', dest='with_images', action='store_false', help='Disable multimodal turns (text-only models)')
    ap.add_argument('--reasoning-effort', default='', help='Optional chat_template_kwargs.reasoning_effort')
    ap.add_argument('--enable-thinking', choices=('default', 'true', 'false'), default='default',
                    help='Optional chat_template_kwargs.enable_thinking')
    ap.add_argument('--log-file', default='', help='Optional server log file to audit for the run window')
    ap.add_argument('--min-turns', type=int, default=None, help='Minimum completed turns for PASS')
    ap.add_argument('--min-prefix-hit', type=float, default=0.95, help='Min mean incremental prefix hit ratio (default: 0.95)')
    ap.add_argument('--min-post-image-retention', type=float, default=0.90, help='Min post-image prefix retention ratio (default: 0.90)')
    ap.add_argument('--max-mid-ttft', type=float, default=2.5, help='Max P90 TTFT (s) for 640..2048 new-token turns (0 disables)')
    ap.add_argument('--min-decode-tps', type=float, default=0.0, help='Optional min mean decode tok/s floor (0 = report-only)')
    ap.add_argument('--max-step-ms', type=float, default=0.0, help='Optional max mean verify step ms (0 = report-only)')
    ap.add_argument('--max-small-elastic-ratio', type=float, default=0.25,
                    help='Max fraction of <2048-tok turns triggering elastic release on XTier (<0 disables)')
    ap.add_argument('--forbid-pil-fallback', dest='forbid_pil_fallback', action='store_true', default=True,
                    help='Fail if XTier log contains Rust image processor PIL fallback warning (default)')
    ap.add_argument('--allow-pil-fallback', dest='forbid_pil_fallback', action='store_false',
                    help='Do not fail on PIL fallback warning')
    ap.add_argument('--require-recall-landed', action='store_true', help='Require Recall landed_delta > 0 in server log')
    ap.add_argument('--out', default='', help='Optional JSON report output path')
    ap.add_argument('--dry-run', action='store_true', help='Build sandbox, prompts, and PNGs offline without calling server')
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        if args.duration == 600:
            args.duration = 150
        if args.target_ctx == 64000:
            args.target_ctx = 32000

    base_url = (args.url or f'http://127.0.0.1:{args.port}').rstrip('/')
    chat_kwargs: dict = {}
    if args.reasoning_effort:
        chat_kwargs['reasoning_effort'] = args.reasoning_effort
    if args.enable_thinking != 'default':
        chat_kwargs['enable_thinking'] = (args.enable_thinking == 'true')

    run_id = f'{time.time_ns():x}'
    sb = Sandbox(Path(args.corpus_dir))
    try:
        messages, est_ctx, cursor_start = seed_initial_history(sb, args.target_ctx, run_id)
        file_cursor = [cursor_start]
        png_bars = make_png_data_url(256, 160, 'bars') if args.with_images else ''
        png_grid = make_png_data_url(256, 160, 'grid') if args.with_images else ''

        if args.dry_run:
            p1 = build_phase_prompts(sb, list(file_cursor), 3.3, args.quick)
            p2 = build_post_image_prompts(sb, list(file_cursor), 3.3, args.quick)
            summary = {
                'status': 'DRY_RUN_OK',
                'run_id': run_id,
                'sandbox_files': len(sb.files),
                'seed_messages': len(messages),
                'est_initial_ctx_tokens': est_ctx,
                'phase1_prompts': len(p1),
                'post_image_prompts': len(p2),
                'with_images': args.with_images,
                'png_bytes': [len(png_bars), len(png_grid)] if args.with_images else [],
                'duration_budget_s': args.duration,
                'engine': args.engine,
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        model = args.model or detect_model(base_url)
        log_path = Path(args.log_file) if args.log_file else None
        log_offset = log_path.stat().st_size if (log_path and log_path.is_file()) else 0

        print(
            f'=== Real Agent Release Gate (run={run_id}, model={model}, engine={args.engine}, '
            f'duration={args.duration}s, target_ctx={args.target_ctx}, images={args.with_images}) ===',
            flush=True,
        )

        t_start = time.monotonic()
        deadline = t_start + args.duration
        turns: list[dict] = []
        turn_idx = 0
        prev_prompt_tokens: int | None = None
        chars_per_tok = 3.3
        pre_image_prompt_tokens: int | None = None

        def run_one_turn(phase: str, band: str, is_image: bool, use_tools: bool) -> dict:
            nonlocal turn_idx, prev_prompt_tokens, chars_per_tok
            res = stream_chat(
                base_url=base_url,
                model=model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                use_tools=use_tools,
                chat_kwargs=chat_kwargs,
                timeout=args.request_timeout,
            )
            pt = res.get('prompt_tokens')
            ct = res.get('cached_tokens')
            new_tok = (pt - ct) if (pt is not None and ct is not None) else None
            hit_pct = (100.0 * ct / prev_prompt_tokens) if (prev_prompt_tokens and ct is not None) else None
            rec = {
                'turn': turn_idx,
                'phase': phase,
                'band': band,
                'is_image': is_image,
                'ok': res['ok'],
                'http': res.get('http'),
                'err': res.get('err'),
                'elapsed_s': round(time.monotonic() - t_start, 1),
                'prev_prompt_tokens': prev_prompt_tokens,
                'prompt_tokens': pt,
                'cached_tokens': ct,
                'new_tokens': new_tok,
                'ttft_s': res.get('ttft_s'),
                'decode_s': res.get('decode_s'),
                'wall_s': res.get('wall_s'),
                'output_tokens': res.get('output_tokens'),
                'decode_tps': res.get('decode_tps'),
                'verify_steps': res.get('verify_steps'),
                'accept_len': res.get('accept_len'),
                'step_ms': res.get('step_ms'),
                'tools_called': [],
            }
            if res['ok']:
                if turn_idx == 0 and pt and pt > 0:
                    total_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
                    chars_per_tok = max(1.8, min(5.5, total_chars / pt))
                executed = append_assistant_and_tools(messages, res, sb, turn_idx)
                rec['tools_called'] = executed
                if pt:
                    prev_prompt_tokens = pt
            turns.append(rec)
            hit_s = f'{hit_pct:5.1f}%' if hit_pct is not None else '  n/a '
            dec_s = f'{rec["decode_tps"]:5.1f} tok/s' if rec['decode_tps'] is not None else '   n/a    '
            print(
                f'  [T{turn_idx:02d} | {phase:12s} | {band:5s}] '
                f'ok={rec["ok"]} prompt={pt} cached={ct} ({hit_s}) new={new_tok} | '
                f'ttft={rec["ttft_s"]}s dec={dec_s} out={rec["output_tokens"]} tools={rec["tools_called"]}',
                flush=True,
            )
            turn_idx += 1
            return rec

        # Turn 0: Cold long-context prefill
        r0 = run_one_turn('phase0_cold', 'cold', False, True)
        if not r0['ok']:
            raise RuntimeError(f'Turn 0 cold prefill failed: {r0.get("err")}')

        # Follow up if Turn 0 called tools (up to 2 tool follow-ups)
        for _ in range(2):
            if not turns[-1]['tools_called'] or time.monotonic() >= deadline:
                break
            r = run_one_turn('phase1_tool', 'tool', False, True)
            if not r['ok']:
                break

        # Phase 1: Multi-band incremental prompts (small, mid 640..2048, large >2500)
        for item in build_phase_prompts(sb, file_cursor, chars_per_tok, args.quick):
            if time.monotonic() >= deadline or any(not t['ok'] for t in turns):
                break
            messages.append({'role': 'user', 'content': item['content']})
            r = run_one_turn(item['phase'], item['band'], False, item['use_tools'])
            if not r['ok']:
                break
            # Drain up to 2 tool turns cleanly
            for _ in range(2):
                if not turns[-1]['tools_called'] or time.monotonic() >= deadline:
                    break
                rt = run_one_turn('phase1_tool', 'tool', False, True)
                if not rt['ok']:
                    break

        # Phase 2: Mid-session multimodal image injection + post-image prefix retention check
        if args.with_images and time.monotonic() < deadline and all(t['ok'] for t in turns):
            pre_image_prompt_tokens = prev_prompt_tokens
            messages.append({
                'role': 'user',
                'content': [
                    {
                        'type': 'text',
                        'text': (
                            '下面是本次推理优化前后的两张可视化对比图（图 1 为三色水平条对比，图 2 为四象限网格图）。'
                            '请用 3 句话分别描述两张图的主要颜色区域，并说明它和前面代码审查里缓存命中率的关系。'
                        ),
                    },
                    {'type': 'image_url', 'image_url': {'url': png_bars}},
                    {'type': 'image_url', 'image_url': {'url': png_grid}},
                ],
            })
            r_img = run_one_turn('phase2_image', 'image', True, False)
            if r_img['ok']:
                for item in build_post_image_prompts(sb, file_cursor, chars_per_tok, args.quick):
                    if time.monotonic() >= deadline:
                        break
                    messages.append({'role': 'user', 'content': item['content']})
                    rp = run_one_turn(item['phase'], item['band'], False, item['use_tools'])
                    if not rp['ok']:
                        break
                    if turns[-1]['tools_called'] and time.monotonic() < deadline:
                        run_one_turn('post_image', 'tool', False, True)

        # Phase 3: Long code rewrite / Recall & SAM endurance until duration budget expires
        cycle = 0
        max_phase3_cycles = 1 if args.quick else 40
        while time.monotonic() < deadline and cycle < max_phase3_cycles and all(t['ok'] for t in turns):
            cycle += 1
            if cycle % 2 == 1:
                # Recall/rewrite heavy turn referencing existing context
                src_file = sb.files[(cycle - 1) % len(sb.files)]
                snippet = sb.t_read_file(src_file, 1, 90)
                messages.append({
                    'role': 'user',
                    'content': (
                        f'请基于下面这段已有代码（来自 `{src_file}`），整理一个结构完全保留、仅补充中文注释与边界断言的精简版本'
                        '（约 250-400 token，直接输出代码块，不需要调用工具）：\n\n' + snippet
                    ),
                })
                run_one_turn('phase3_recall', 'mid', False, False)
            else:
                # Mid-band incremental tool/review turn to keep exercising 640..2048 regime at high context
                inc_tok = 950 + (cycle % 3) * 350
                inc_txt, _ = build_excerpt_for_tokens(sb, file_cursor, inc_tok, chars_per_tok)
                messages.append({
                    'role': 'user',
                    'content': (
                        f'第 {cycle} 轮高上下文增量核查：请对照下列新增源码片段与上文，'
                        '列出 2 条最值得关注的性能或正确性检查点，简洁输出：\n\n' + inc_txt
                    ),
                })
                run_one_turn('phase3_endure', 'mid', False, False)

        total_elapsed = round(time.monotonic() - t_start, 1)
        log_info = audit_log(log_path, log_offset, args.engine, args.with_images)
        passed, gates = evaluate_gates(turns, log_info, args, pre_image_prompt_tokens)

        ok_turns = [t for t in turns if t['ok']]
        dec_vals = [t['decode_tps'] for t in ok_turns if t.get('decode_tps') is not None and (t.get('output_tokens') or 0) >= 32]
        mid_ttfts = [
            t['ttft_s'] for t in ok_turns
            if t['turn'] > 0 and not t['is_image'] and t.get('new_tokens') is not None and 640 <= t['new_tokens'] <= 2048
        ]
        total_out = sum(t.get('output_tokens') or 0 for t in ok_turns)
        total_dec_s = sum(t.get('decode_s') or 0.0 for t in ok_turns)
        total_wall_s = sum(t.get('wall_s') or 0.0 for t in ok_turns)
        cold_tps = (
            round(r0['prompt_tokens'] / r0['ttft_s'], 1)
            if (r0.get('prompt_tokens') and r0.get('ttft_s') and r0['ttft_s'] > 0)
            else None
        )

        report = {
            'status': 'PASS' if passed else 'FAIL',
            'run_id': run_id,
            'model': model,
            'engine': log_info.get('detected_engine', args.engine),
            'elapsed_s': total_elapsed,
            'turns_total': len(turns),
            'turns_ok': len(ok_turns),
            'max_prompt_tokens': max((t.get('prompt_tokens') or 0 for t in ok_turns), default=0),
            'total_output_tokens': total_out,
            'cold_prefill_tps': cold_tps,
            'e2e_tok_s': round(total_out / total_wall_s, 1) if total_wall_s > 0 else None,
            'pure_decode_tok_s': round(total_out / total_dec_s, 1) if total_dec_s > 0 else None,
            'mean_turn_decode_tps': round(st.mean(dec_vals), 1) if dec_vals else None,
            'mid_band_ttft_p50_s': round(percentile(mid_ttfts, 0.50), 3) if mid_ttfts else None,
            'mid_band_ttft_p90_s': round(percentile(mid_ttfts, 0.90), 3) if mid_ttfts else None,
            'pre_image_prompt_tokens': pre_image_prompt_tokens,
            'log_audit': log_info,
            'gates': gates,
            'turns': turns,
        }

        print('\n--- Gate Summary ---', flush=True)
        for g in gates:
            print(f'  [{g["status"]:4s}] {g["name"]:28s} : {g["detail"]}', flush=True)
        print(
            f'REAL_AGENT_GATE {report["status"]}: {len(ok_turns)}/{len(turns)} turns, '
            f'max_ctx={report["max_prompt_tokens"]}, out={total_out} tok, '
            f'cold_prefill={cold_tps} tok/s, e2e={report["e2e_tok_s"]} tok/s, '
            f'pure_decode={report["pure_decode_tok_s"]} tok/s, elapsed={total_elapsed}s',
            flush=True,
        )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            print(f'Report written to {out_p}', flush=True)
        return 0 if passed else 1
    finally:
        sb.close()


if __name__ == '__main__':
    sys.exit(main())
