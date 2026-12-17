"""Multimodal + Universal Recall regression test against a running SGLang server.

Exercises the exact failure mode caught on 2026-12-17 (v0.2.2): SGLang replaces multimodal
placeholders in origin_input_ids with 62-bit pad_values (>= 1_000_000). When Universal Recall
matches repeated text immediately preceding an image, an unsanitized CPU suffix/record path or
int64->int32-truncated GPU GpuSuffixPool can inject out-of-vocab sentinels into draft_tokens /
verify_ids and crash the target embedding lookup.

Runs 6 streaming SSE checks (stdlib-only, deterministic inline PNGs, model-agnostic):
  1. mm_exact_boundary_greedy : repeated phrase directly before an image (temperature=0)
  2. mm_multi_image_sampled   : 3 distinct images interleaved with repeated text (temperature=0.6)
  3. mm_prompt_ends_on_image  : prompt terminating directly on image pad_values
  4. mm_multiturn_3rounds     : 3-turn multimodal dialogue exercising cross-turn Recall history
  5. mm_concurrent_c2_mixed   : concurrent multimodal + pure-text streaming (batched GPU pool)
  6. post_health              : post-test sanity check confirming scheduler/CUDA remain healthy

Usage:
  python bench/multimodal_recall_test.py --port 39504 --model DeepSeek-V4.1-Flash [--quick] [--out out.json]
"""
import argparse
import base64
import concurrent.futures as cf
import http.client
import json
import struct
import time
import zlib
from pathlib import Path


def make_png_data_url(width: int, height: int, seed: int) -> str:
    """Build a deterministic valid RGB PNG data URL with zero external dependencies."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', crc)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.append((x * 3 + seed * 37) & 0xFF)
            raw.append((y * 5 + seed * 71) & 0xFF)
            raw.append(((x ^ y) + seed * 113) & 0xFF)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    png = (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', ihdr)
        + chunk(b'IDAT', zlib.compress(bytes(raw), level=1))
        + chunk(b'IEND', b'')
    )
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


def stream_chat(port: int, payload: dict, timeout: int = 240) -> dict:
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    t0 = time.monotonic()
    try:
        conn.request(
            'POST',
            '/v1/chat/completions',
            body=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'Connection': 'close'},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode('utf-8', 'ignore')
            return {
                'ok': False, 'http': resp.status, 'err': err[:400],
                'chunks': 0, 'text': '', 'reason': '', 'finish': None, 'done': False,
                'dt': round(time.monotonic() - t0, 2),
            }
        buf = b''
        chunks = 0
        text = []
        reason = []
        finish = None
        done = False
        err_obj = None
        while True:
            data = resp.read1(8192)
            if not data:
                break
            buf += data
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                line = line.strip()
                if not line or not line.startswith(b'data:'):
                    continue
                raw = line[5:].strip()
                if raw == b'[DONE]':
                    done = True
                    continue
                obj = json.loads(raw.decode('utf-8'))
                if obj.get('error'):
                    err_obj = obj['error']
                    continue
                ch = (obj.get('choices') or [{}])[0]
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
                delta = ch.get('delta') or {}
                c = delta.get('content') or ''
                rc = delta.get('reasoning_content') or ''
                if c:
                    text.append(c)
                    chunks += 1
                if rc:
                    reason.append(rc)
                    chunks += 1
        dt = round(time.monotonic() - t0, 2)
        ok = (err_obj is None) and done and (finish is not None) and chunks > 0
        return {
            'ok': ok, 'http': 200, 'err': err_obj,
            'chunks': chunks, 'text': ''.join(text), 'reason': ''.join(reason),
            'finish': finish, 'done': done, 'dt': dt,
        }
    except Exception as exc:
        return {
            'ok': False, 'http': 0, 'err': f'{type(exc).__name__}: {exc}',
            'chunks': 0, 'text': '', 'reason': '', 'finish': None, 'done': False,
            'dt': round(time.monotonic() - t0, 2),
        }
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description='Live multimodal + Universal Recall regression suite.')
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--model', required=True, help='Served model name')
    ap.add_argument('--reasoning-effort', default='', help='Optional reasoning_effort chat_template_kwarg')
    ap.add_argument('--quick', action='store_true', help='Shorter prompts/outputs for Tier 2 fast_verify')
    ap.add_argument('--timeout', type=int, default=240)
    ap.add_argument('--out', default='', help='Optional JSON summary output path')
    args = ap.parse_args()

    chat_kw = ({'reasoning_effort': args.reasoning_effort}
               if args.reasoning_effort else {'enable_thinking': False})

    def make_req(messages, temperature=0.0, max_tokens=160):
        return {
            'model': args.model,
            'messages': messages,
            'temperature': temperature,
            'max_tokens': max_tokens,
            'stream': True,
            'chat_template_kwargs': chat_kw,
        }

    # Dimensions divisible by both 14 and 16 (112, 224) for broad ViT patch compatibility.
    img1 = make_png_data_url(224, 224, seed=1)
    img2 = make_png_data_url(112, 112, seed=2)
    img3 = make_png_data_url(224, 112, seed=3)
    img4 = make_png_data_url(112, 224, seed=4)

    t_all = time.monotonic()
    cases = []

    def record(name, res):
        item = {
            'name': name,
            'ok': bool(res['ok']),
            'dt': res['dt'],
            'chunks': res['chunks'],
            'finish': res['finish'],
            'err': res['err'],
        }
        cases.append(item)
        tag = 'PASS' if item['ok'] else 'FAIL'
        detail = f"dt={item['dt']}s chunks={item['chunks']} finish={item['finish']}"
        if item['err']:
            detail += f" err={str(item['err'])[:160]}"
        print(f'  [{tag}] {name}: {detail}', flush=True)
        return item['ok']

    # 1. Exact boundary repro (repeated phrase directly before image pad_value, greedy)
    trigger = '全部学习一遍\n\n'
    r1 = stream_chat(args.port, make_req([
        {'role': 'user', 'content': [
            {'type': 'text', 'text': trigger * 12},
            {'type': 'image_url', 'image_url': {'url': img1}},
            {'type': 'text', 'text': '\n请先原样输出：全部学习一遍\n\n然后再用一句话简述上图颜色特征。'},
        ]},
    ], temperature=0.0, max_tokens=128 if args.quick else 192), timeout=args.timeout)
    record('mm_exact_boundary_greedy', r1)

    # 2. Multi-image interleaved with repeated anchor text (sampled verification path)
    unit = (
        '以下是系统架构归档笔记片段，包含若干重复段落用于触发上下文草稿检索。'
        '全部学习一遍\n\n'
        'def dispatch_route(slot_id, layer_idx, weight_scale):\n'
        '    return (slot_id * 31 + layer_idx * 17) ^ int(weight_scale * 1000)\n\n'
    )
    reps = 18 if args.quick else 110
    r2 = stream_chat(args.port, make_req([
        {'role': 'user', 'content': [
            {'type': 'text', 'text': unit * reps + trigger},
            {'type': 'image_url', 'image_url': {'url': img1}},
            {'type': 'text', 'text': '\n' + unit * reps + trigger},
            {'type': 'image_url', 'image_url': {'url': img2}},
            {'type': 'text', 'text': '\n' + unit * reps + trigger},
            {'type': 'image_url', 'image_url': {'url': img3}},
            {'type': 'text', 'text': '\n请先原样重复上面的 dispatch_route 函数定义与“全部学习一遍”，再用两句话总结三张图。'},
        ]},
    ], temperature=0.6, max_tokens=160 if args.quick else 320), timeout=args.timeout)
    record('mm_multi_image_sampled', r2)

    # 3. Prompt terminating directly on image tokens (origin_input_ids[-1] is multimodal pad_value)
    r3 = stream_chat(args.port, make_req([
        {'role': 'user', 'content': [
            {'type': 'text', 'text': '请先重复“全部学习一遍”，然后简述下面这张图片的主色调。\n' + trigger * 6},
            {'type': 'image_url', 'image_url': {'url': img4}},
        ]},
    ], temperature=0.0, max_tokens=96 if args.quick else 160), timeout=args.timeout)
    record('mm_prompt_ends_on_image', r3)

    # 4. 3-turn multimodal dialogue (cross-turn Recall record + prefix cache)
    hist = [
        {'role': 'user', 'content': [
            {'type': 'text', 'text': '第一轮资料：\n' + trigger * 6},
            {'type': 'image_url', 'image_url': {'url': img2}},
            {'type': 'text', 'text': '\n请简短回复“收到”并重复“全部学习一遍”。'},
        ]},
    ]
    mt_ok = True
    mt_dt = 0.0
    mt_chunks = 0
    mt_err = None
    mt_finish = None
    for turn, temp in enumerate((0.0, 0.3, 0.0), 1):
        rt = stream_chat(args.port, make_req(hist, temperature=temp, max_tokens=96), timeout=args.timeout)
        mt_dt += rt['dt']
        mt_chunks += rt['chunks']
        mt_finish = rt['finish']
        if not rt['ok']:
            mt_ok = False
            mt_err = f'turn {turn}: {rt["err"]}'
            break
        reply = (rt['text'] or rt['reason'] or '收到').strip()[:300]
        hist.append({'role': 'assistant', 'content': reply})
        if turn == 1:
            hist.append({'role': 'user', 'content': [
                {'type': 'text', 'text': '第二轮追加图片：\n' + trigger * 4},
                {'type': 'image_url', 'image_url': {'url': img3}},
                {'type': 'text', 'text': '\n对比两张图并再次写出“全部学习一遍”。'},
            ]})
        elif turn == 2:
            hist.append({'role': 'user', 'content': '第三轮总结：请用一句话总结前两轮的图片，并附带“全部学习一遍”。'})
    record('mm_multiturn_3rounds', {
        'ok': mt_ok, 'dt': round(mt_dt, 2), 'chunks': mt_chunks, 'finish': mt_finish, 'err': mt_err,
    })

    # 5. Concurrent mixed c=2 (multimodal + pure text in the same decode batches)
    p_mm = make_req([
        {'role': 'user', 'content': [
            {'type': 'text', 'text': unit * (10 if args.quick else 30) + trigger},
            {'type': 'image_url', 'image_url': {'url': img1}},
            {'type': 'image_url', 'image_url': {'url': img4}},
            {'type': 'text', 'text': '\n请原样输出 dispatch_route 函数并简述两张图片。'},
        ]},
    ], temperature=0.3, max_tokens=128)
    p_txt = make_req([
        {'role': 'user', 'content': unit * (10 if args.quick else 30) + '\n请原样输出上面重复出现的 dispatch_route 函数。'},
    ], temperature=0.0, max_tokens=128)
    t_c2 = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        f_mm = ex.submit(stream_chat, args.port, p_mm, args.timeout)
        f_txt = ex.submit(stream_chat, args.port, p_txt, args.timeout)
        r_mm, r_txt = f_mm.result(), f_txt.result()
    c2_ok = bool(r_mm['ok'] and r_txt['ok'])
    c2_err = None if c2_ok else f'mm={r_mm["err"]} txt={r_txt["err"]}'
    record('mm_concurrent_c2_mixed', {
        'ok': c2_ok,
        'dt': round(time.monotonic() - t_c2, 2),
        'chunks': r_mm['chunks'] + r_txt['chunks'],
        'finish': f'{r_mm["finish"]}/{r_txt["finish"]}',
        'err': c2_err,
    })

    # 6. Post-test health probe
    r_ok = stream_chat(args.port, make_req([
        {'role': 'user', 'content': 'Reply with OK only.'},
    ], temperature=0.0, max_tokens=32), timeout=60)
    record('post_health', r_ok)

    total_s = round(time.monotonic() - t_all, 1)
    passed = sum(1 for c in cases if c['ok'])
    all_ok = passed == len(cases)
    summary = {
        'status': 'PASS' if all_ok else 'FAIL',
        'model': args.model,
        'quick': args.quick,
        'passed': passed,
        'total': len(cases),
        'total_s': total_s,
        'cases': cases,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"MULTIMODAL_RECALL {summary['status']}: {passed}/{len(cases)} cases ok ({total_s}s)", flush=True)
    return 0 if all_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
