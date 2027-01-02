#!/usr/bin/env python3
"""c=4 concurrent rolling Prefill/Decode interference diagnostic benchmark for XTier.

Pure Python standard library (http.client Keep-Alive SSE streaming, threading, json, time, os, re).
Implements Guardrails A1-A6:
  A1: True wall-clock inter-chunk freeze-frame intervals (step_dt_ms) without dividing by tokens/chunk;
      supports reasoning_content / content / tool_calls and stream_options.include_usage.
  A2: Exp-0b continuous burst queue drain (8 x 32K cached +128 / +256 tok at 30ms spacing under 3D)
      to expose decode-blocks-prefill (--prefill-decode-interval) starvation.
  A3: Zero /flush_cache during 3D+1P runs; unique UUID headers + strictly disjoint high-entropy corpus
      slices to prevent prefix/Engram false hits (cold cached_tokens <= 16 assertion).
  A4: Dense sampling around hybrid/FP4 (1984 vs 2048) and Layer-Major (16000 vs 16384) cliffs in both
      c=1 cold prefill and 3D+1P (Exp-1/2 small-medium & Exp-4 large chunk), plus Exp-0 pure c=4 decode.
  A5: Exp-3A 32K cached-prefix incremental extends (+128/+512/+2048/+8192 under 3D) and
      Exp-3B 4-session 64K x 3-round concurrent multi-turn KV retention verification.
  A6: Exp-5 120s 2D + 2P rolling agent workload + per-experiment server log byte-offset telemetry
      (elastic slot releases/growths, XTier cache hit/swaps, SGLang batch queue/cache stats) and
      host /proc/meminfo & NVMe /sys/block/*/stat write-sector accounting.

Usage:
  python bench/c4_pd_interference_bench.py \
      --host 127.0.0.1 --port 18190 --model DeepSeek-V4.1-Flash \
      --server-log /tmp/server.log --out /tmp/c4_pd_baseline.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]

C1_BUCKETS = [
    64, 128, 512, 1024, 1536, 1984, 2048, 2560, 4096,
    8192, 16000, 16384, 24576, 32768, 65536,
]
EXP12_BUCKETS = [128, 512, 1024, 1536, 1984, 2048, 2560, 4096, 8192]
EXP3A_DELTAS = [128, 512, 2048, 8192]
EXP3B_ROUND_DELTAS = [512, 768, 1024]
EXP4_BUCKETS = [16000, 16384, 32768, 65536]

EXP0_PROMPTS = [
    (
        "python_compiler",
        "Design and implement a complete, production-grade toy compiler in Python for a statically typed "
        "imperative language with algebraic data types, closures, and generics. Include full source code and "
        "detailed explanations for: (1) lexer with span tracking, (2) recursive-descent and Pratt parser with "
        "AST definitions, (3) Hindley-Milner type inference and constraint solver, (4) lowering to SSA-form IR "
        "with phi nodes and dominance frontier computation, (5) optimization passes (SCCP, GVN, LICM, dead-code "
        "elimination), (6) linear-scan register allocator with spilling, and (7) a stack/register bytecode VM "
        "with mark-sweep garbage collection. Be maximally thorough and write complete implementations.",
    ),
    (
        "rust_concurrent_ds",
        "Write an exhaustive systems-engineering deep dive with full Rust implementations (including unsafe "
        "memory ordering invariants, loom-style proof sketches, and cache-line alignment analysis) covering: "
        "(1) epoch-based memory reclamation (EBR) with pin guards and deferred garbage bags, (2) Harris-Michael "
        "lock-free ordered linked list with marked pointers, (3) Michael-Scott lock-free MPMC queue and bounded "
        "ring buffer with Acquire/Release/SeqCst justification for every atomic operation, and (4) Chase-Lev "
        "work-stealing deque with dynamic array resizing. Explain every ABA hazard and memory fence in detail.",
    ),
    (
        "zh_sys_arch",
        "请撰写一篇极其详尽的中文系统架构深度技术长文，系统剖析现代超大规模分布式 KV 存储引擎的底层设计与工程实现。"
        "请完整覆盖以下全部模块并给出关键数据结构、状态机伪代码与性能量化模型："
        "（1）LSM-Tree 存储内核：MemTable 无锁跳表、WAL 组提交、SSTable 布隆过滤器与前缀压缩、Leveled vs Tiered Compaction 写放大与空间放大数学推导；"
        "（2）Multi-Raft 分片共识：Leader Lease 线性一致读、PreVote、成员变更 Joint Consensus、日志流水线与批处理落盘；"
        "（3）分布式事务与 MVCC：Percolator 两阶段提交、时间戳授时 TSO、隔离级别（SI/SSI）与死锁检测；"
        "（4）硬件亲和与存储 I/O：NUMA 节点内存绑定、HugePage、io_uring 异步 O_DIRECT 队列深度调优与尾延迟治理。"
        "请尽可能深入展开，不要省略任何技术细节。",
    ),
    (
        "en_consensus_proof",
        "Provide a rigorous, textbook-length mathematical and systems derivation of distributed consensus "
        "protocols under partial synchrony (GST model). Cover in full detail: (1) FLP impossibility theorem "
        "proof via bivalent configurations and valency preservation, (2) Single-decree Paxos and Multi-Paxos "
        "with formal TLA+-style state invariants and inductive safety proof, (3) Raft leader completeness and "
        "log matching theorems with counterexamples for naive commit rules from prior terms, (4) PBFT three-phase "
        "protocol, view-change safety invariant, and O(n^2) message complexity breakdown, and (5) HotStuff "
        "three-chain commit rule, pacemaker liveness proof, and threshold signature pipelining. Show every step.",
    ),
]

BG_DECODE_TOPICS = [
    (
        "Implement a comprehensive C++20/Python hybrid tensor compiler and runtime scheduler from scratch. "
        "Write out complete code, memory layout diagrams, tiling equations, polyhedral loop transformations, "
        "async DMA double-buffering schedules, and roofline performance analyses for GEMM, FlashAttention, "
        "and sparse MoE dispatch/combine kernels. Continue explaining every optimization pass in full detail."
    ),
    (
        "请从操作系统内核与计算机体系结构底层出发，写一份极其详尽的现代 Linux 调度器与虚拟内存子系统深度剖析报告。"
        "完整展开 EEVDF/CFS 调度算法、cgroup v2 CPUWeight 层次化权重分配、NUMA 拓扑与跨节点延迟、透明大页 THP 压缩与 "
        "page cache 回收机制、以及高并发多线程屏障同步时的尾延迟根因与工程优化策略。请尽可能展开所有公式与源码流程。"
    ),
    (
        "Write an exhaustive reference treatise on modern database query optimizers and vectorized execution engines. "
        "Include complete derivations and implementations for Cascades top-down cost-based search, join-order "
        "enumeration (DPccp), cardinality estimation with multi-column histograms and sketches, SIMD-vectorized "
        "hash joins and late materialization, Morsel-driven parallelism, and adaptive execution re-optimization."
    ),
    (
        "Design a complete distributed training and inference orchestration stack for trillion-parameter sparse "
        "mixture-of-experts models. Detail 3D parallelism (TP/PP/EP/CP), all-to-all communication overlap, "
        "speculative decoding verification trees, radix KV-cache eviction policies, hierarchical NVMe offloading, "
        "and analytical queuing models for prefill-decode interference under strict p99 latency SLOs."
    ),
]


# ---------------------------------------------------------------------------
# Statistics & Host Telemetry
# ---------------------------------------------------------------------------

def percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def summarize_intervals(dts_ms: list[float]) -> dict[str, Any]:
    s = sorted(dts_ms)
    total_ms = sum(s)
    n = len(s)
    gt200 = [x for x in s if x > 200.0]
    gt500 = [x for x in s if x > 500.0]
    gt1000 = [x for x in s if x > 1000.0]
    gt2000 = [x for x in s if x > 2000.0]
    return {
        "count": n,
        "min_ms": round(s[0], 2) if s else None,
        "mean_ms": round(total_ms / n, 2) if n else None,
        "p50_ms": round(percentile(s, 50), 2) if s else None,
        "p90_ms": round(percentile(s, 90), 2) if s else None,
        "p95_ms": round(percentile(s, 95), 2) if s else None,
        "p99_ms": round(percentile(s, 99), 2) if s else None,
        "max_ms": round(s[-1], 2) if s else None,
        "gt_200ms": len(gt200),
        "gt_500ms": len(gt500),
        "gt_1000ms": len(gt1000),
        "gt_2000ms": len(gt2000),
        "freeze_time_gt_200ms_pct": round(100.0 * sum(gt200) / total_ms, 2) if total_ms > 0 else 0.0,
        "freeze_time_gt_500ms_pct": round(100.0 * sum(gt500) / total_ms, 2) if total_ms > 0 else 0.0,
        "freeze_time_gt_1000ms_pct": round(100.0 * sum(gt1000) / total_ms, 2) if total_ms > 0 else 0.0,
        "freeze_time_gt_2000ms_pct": round(100.0 * sum(gt2000) / total_ms, 2) if total_ms > 0 else 0.0,
    }


def summarize_scalars(vals: list[float]) -> dict[str, Any]:
    s = sorted(vals)
    if not s:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p90": None, "max": None}
    return {
        "count": len(s),
        "min": round(s[0], 2),
        "mean": round(sum(s) / len(s), 2),
        "p50": round(percentile(s, 50), 2),
        "p90": round(percentile(s, 90), 2),
        "max": round(s[-1], 2),
    }


def read_meminfo() -> dict[str, int]:
    wanted = {"MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Cached"}
    out: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    key = parts[0].rstrip(":")
                    if key in wanted:
                        out[key + "_kB"] = int(parts[1])
    except OSError:
        pass
    if "SwapTotal_kB" in out and "SwapFree_kB" in out:
        out["SwapUsed_kB"] = out["SwapTotal_kB"] - out["SwapFree_kB"]
    return out


def read_nvme_stats(devs: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for dev in devs:
        if not dev:
            continue
        p = Path(f"/sys/block/{dev}/stat")
        try:
            fields = [int(x) for x in p.read_text(encoding="utf-8").split()]
            if len(fields) >= 8:
                out[dev] = {
                    "reads_completed": fields[0],
                    "reads_merged": fields[1],
                    "sectors_read": fields[2],
                    "ms_reading": fields[3],
                    "writes_completed": fields[4],
                    "writes_merged": fields[5],
                    "sectors_written": fields[6],
                    "ms_writing": fields[7],
                }
        except OSError:
            out[dev] = {"error": -1}
    return out


def diff_nvme_stats(before: dict[str, dict[str, int]], after: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    delta: dict[str, dict[str, int]] = {}
    for dev in sorted(set(before) | set(after)):
        b, a = before.get(dev, {}), after.get(dev, {})
        if "sectors_written" in b and "sectors_written" in a:
            delta[dev] = {
                "reads_completed_delta": a["reads_completed"] - b["reads_completed"],
                "sectors_read_delta": a["sectors_read"] - b["sectors_read"],
                "writes_completed_delta": a["writes_completed"] - b["writes_completed"],
                "sectors_written_delta": a["sectors_written"] - b["sectors_written"],
            }
    return delta


# ---------------------------------------------------------------------------
# Server Log Byte-Offset Telemetry Parser (Guardrail A6)
# ---------------------------------------------------------------------------

RE_ELASTIC_RELEASE = re.compile(
    r"xtier elastic cache:\s+released\s+(\d+)\s+extra slots per layer\s+\(([\d.]+)\s+GiB\)\s+for\s+(.+?)\s+in\s+(\d+)\s+ms;\s+\+(\d+)\s+of\s+\+(\d+)\s+left"
)
RE_ELASTIC_GROW = re.compile(
    r"xtier elastic cache:\s+\+(\d+)\s+of\s+\+(\d+)\s+extra slots per layer usable\s+\(([\d.]+)\s+GiB\)"
)
RE_ELASTIC_WARN = re.compile(
    r"xtier elastic cache:\s+.*(?:growth stopped|growth failed|elastic cache off|OOM|extra slots released)"
)
RE_XTIER_CACHE = re.compile(
    r"XTier cache:\s+(\d+)\s+windows,\s+hit\s+([\d.]+),\s+([\d.]+)\s+distinct experts and\s+(\d+)\s+us CPU per layer call;"
    r"\s+(\d+)\s+swaps in\s+(\d+)\s+rounds so far,\s+(\d+)\s+prompts(?:,\s+\+(\d+)\s+of\s+\+(\d+)\s+slots)?"
)
RE_PREFILL_BATCH = re.compile(
    r"Prefill batch,\s+#new-seq:\s+(\d+),\s+#new-token:\s+(\d+),\s+#cached-token:\s+(\d+).*?"
    r"#running-req:\s+(\d+),\s+#queue-req:\s+(\d+)(?:.*?input throughput \(token/s\):\s+([\d.]+))?"
)
RE_DECODE_BATCH = re.compile(
    r"Decode batch,\s+#running-req:\s+(\d+).*?(?:accept len:\s+([\d.]+).*?)?"
    r"gen throughput \(token/s\):\s+([\d.]+),\s+#queue-req:\s+(\d+)"
)


class ServerLogTracker:
    def __init__(self, path: str | None) -> None:
        self.path = Path(path) if path else None

    def offset(self) -> int:
        if not self.path or not self.path.is_file():
            return 0
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def slice_telemetry(self, start_off: int, end_off: int | None = None) -> dict[str, Any]:
        if not self.path or not self.path.is_file():
            return {"available": False}
        if end_off is None:
            end_off = self.offset()
        end_off = max(start_off, end_off)
        try:
            with self.path.open("rb") as fh:
                fh.seek(start_off)
                raw = fh.read(end_off - start_off)
        except OSError as exc:
            return {"available": False, "error": str(exc)}
        text = raw.decode("utf-8", "replace")
        lines = text.splitlines()

        releases = []
        growths = []
        warnings = []
        cache_lines = []
        prefill_rows = []
        decode_rows = []

        for ln in lines:
            m = RE_ELASTIC_RELEASE.search(ln)
            if m:
                releases.append({
                    "slots_released": int(m.group(1)),
                    "gib": float(m.group(2)),
                    "reason": m.group(3),
                    "duration_ms": int(m.group(4)),
                    "left_extra": int(m.group(5)),
                    "cap_extra": int(m.group(6)),
                })
                continue
            m = RE_ELASTIC_GROW.search(ln)
            if m:
                growths.append({
                    "extra_slots": int(m.group(1)),
                    "cap_slots": int(m.group(2)),
                    "gib": float(m.group(3)),
                })
                continue
            if RE_ELASTIC_WARN.search(ln):
                warnings.append(ln.strip()[-240:])
                continue
            m = RE_XTIER_CACHE.search(ln)
            if m:
                cache_lines.append({
                    "windows": int(m.group(1)),
                    "hit": float(m.group(2)),
                    "distinct_experts": float(m.group(3)),
                    "cpu_us": int(m.group(4)),
                    "swaps_total": int(m.group(5)),
                    "rounds_total": int(m.group(6)),
                    "prompts_total": int(m.group(7)),
                    "extra_slots": int(m.group(8)) if m.group(8) is not None else None,
                })
                continue
            m = RE_PREFILL_BATCH.search(ln)
            if m:
                prefill_rows.append({
                    "new_seq": int(m.group(1)),
                    "new_token": int(m.group(2)),
                    "cached_token": int(m.group(3)),
                    "running_req": int(m.group(4)),
                    "queue_req": int(m.group(5)),
                    "input_tps": float(m.group(6)) if m.group(6) else None,
                })
                continue
            m = RE_DECODE_BATCH.search(ln)
            if m:
                decode_rows.append({
                    "running_req": int(m.group(1)),
                    "accept_len": float(m.group(2)) if m.group(2) else None,
                    "gen_tps": float(m.group(3)),
                    "queue_req": int(m.group(4)),
                })

        cache_summary: dict[str, Any] = {"count": len(cache_lines)}
        if cache_lines:
            hits = [c["hit"] for c in cache_lines]
            cache_summary.update({
                "mean_hit": round(sum(hits) / len(hits), 4),
                "min_hit": round(min(hits), 4),
                "max_hit": round(max(hits), 4),
                "first_swaps_total": cache_lines[0]["swaps_total"],
                "last_swaps_total": cache_lines[-1]["swaps_total"],
                "swaps_delta_observed": cache_lines[-1]["swaps_total"] - cache_lines[0]["swaps_total"],
                "first_prompts_total": cache_lines[0]["prompts_total"],
                "last_prompts_total": cache_lines[-1]["prompts_total"],
                "prompts_delta_observed": cache_lines[-1]["prompts_total"] - cache_lines[0]["prompts_total"],
                "last_extra_slots": cache_lines[-1]["extra_slots"],
            })

        pf_summary: dict[str, Any] = {"count": len(prefill_rows)}
        if prefill_rows:
            pf_summary.update({
                "total_new_tokens": sum(r["new_token"] for r in prefill_rows),
                "total_cached_tokens": sum(r["cached_token"] for r in prefill_rows),
                "zero_cached_batches": sum(1 for r in prefill_rows if r["cached_token"] == 0),
                "max_running_req": max(r["running_req"] for r in prefill_rows),
                "max_queue_req": max(r["queue_req"] for r in prefill_rows),
            })

        dec_summary: dict[str, Any] = {"count": len(decode_rows)}
        if decode_rows:
            accepts = [r["accept_len"] for r in decode_rows if r["accept_len"] is not None]
            tps_vals = [r["gen_tps"] for r in decode_rows]
            dec_summary.update({
                "max_running_req": max(r["running_req"] for r in decode_rows),
                "max_queue_req": max(r["queue_req"] for r in decode_rows),
                "nonzero_queue_batches": sum(1 for r in decode_rows if r["queue_req"] > 0),
                "mean_accept_len": round(sum(accepts) / len(accepts), 3) if accepts else None,
                "mean_gen_tps": round(sum(tps_vals) / len(tps_vals), 2),
                "min_gen_tps": round(min(tps_vals), 2),
                "max_gen_tps": round(max(tps_vals), 2),
            })

        return {
            "available": True,
            "log_offset_start": start_off,
            "log_offset_end": end_off,
            "log_bytes": end_off - start_off,
            "elastic_release_count": len(releases),
            "elastic_total_slots_released": sum(r["slots_released"] for r in releases),
            "elastic_total_release_ms": sum(r["duration_ms"] for r in releases),
            "elastic_max_release_ms": max((r["duration_ms"] for r in releases), default=0),
            "elastic_releases": releases,
            "elastic_growth_count": len(growths),
            "elastic_growths": growths,
            "elastic_warnings": warnings,
            "xtier_cache_summary": cache_summary,
            "xtier_cache_lines": cache_lines,
            "sglang_prefill_summary": pf_summary,
            "sglang_decode_summary": dec_summary,
        }


# ---------------------------------------------------------------------------
# High-Entropy Non-Overlapping Corpus Manager (Guardrail A3)
# ---------------------------------------------------------------------------

class UniqueCorpus:
    """Strictly non-overlapping slice allocator over diverse real source/doc files."""

    def __init__(self, extra_dirs: list[str] | None = None) -> None:
        self._lock = threading.Lock()
        self._cursor = 0
        self._epoch = 0
        self._text = self._load_corpus(extra_dirs or [])
        self.total_chars = len(self._text)

    @staticmethod
    def _load_corpus(extra_dirs: list[str]) -> str:
        roots: list[Path] = []
        for sub in ("xtier", "csrc", "docs", "bench", "tests"):
            p = REPO / sub
            if p.is_dir():
                roots.append(p)
        sibling_sgl = REPO.parent / "xtier-dev" / "sglang" / "python" / "sglang" / "srt"
        if sibling_sgl.is_dir():
            roots.append(sibling_sgl)
        for d in extra_dirs:
            p = Path(d)
            if p.is_dir():
                roots.append(p)

        exts = {".py", ".cpp", ".h", ".md", ".txt", ".sh"}
        skip_parts = {"__pycache__", "results", ".git", "node_modules"}
        files: list[Path] = []
        seen: set[Path] = set()
        for r in roots:
            for p in sorted(r.rglob("*")):
                if p.is_file() and p.suffix in exts and not (skip_parts & set(p.parts)):
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(p)

        rng = random.Random(20270102)
        rng.shuffle(files)
        chunks: list[str] = []
        max_bytes = 32 * 1024 * 1024  # ~32 MiB (~8M tokens), ample for 100% disjoint slicing
        acc = 0
        for p in files:
            try:
                data = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(data) < 200:
                continue
            block = f"\n# === FILE: {p.name} ({len(data)} chars) ===\n{data}\n"
            chunks.append(block)
            acc += len(block)
            if acc >= max_bytes:
                break

        if acc < 1_000_000:
            # Fallback deterministic high-entropy synthetic technical corpus if repo is tiny
            vocab = [
                "scheduler", "radix", "allocator", "kv_block", "mxfp4", "engram", "dispatch",
                "prefill", "decode", "barrier", "numa", "tensor", "warp", "sm120", "ring_buffer",
                "compaction", "epoch", "quorum", "consensus", "checkpoint", "gradient", "throughput",
                "latency", "percentile", "pipeline", "chunked", "elastic", "residency", "eviction",
                "histogram", "vectorized", "alignment", "stride", "superblock", "verifier", "speculative",
            ]
            while acc < 4_000_000:
                line = " ".join(rng.choice(vocab) + f"_{rng.randint(10, 9999)}" for _ in range(24)) + "\n"
                chunks.append(line)
                acc += len(line)
        return "".join(chunks)

    def reserve_slice(self, max_chars: int) -> tuple[str, int]:
        """Atomically advance cursor and return a strictly disjoint substring of length max_chars."""
        with self._lock:
            n = len(self._text)
            start = self._cursor
            if start + max_chars <= n:
                seg = self._text[start:start + max_chars]
                self._cursor = start + max_chars
                return seg, start
            # Should not happen with 32 MiB corpus; wrap safely with unique epoch tag
            self._epoch += 1
            parts = [self._text[start:]]
            need = max_chars - len(parts[0])
            while need > 0:
                take = min(need, n)
                parts.append(self._text[:take])
                need -= take
            self._cursor = (start + max_chars) % n
            return "".join(parts), start


# ---------------------------------------------------------------------------
# HTTP / Keep-Alive SSE Streaming Client & Exact Tokenizer Calibration
# ---------------------------------------------------------------------------

class BenchClient:
    def __init__(self, host: str, port: int, model: str) -> None:
        self.host = host
        self.port = port
        self.model = model
        self.base_url = f"http://{host}:{port}"
        self._local = threading.local()

    def _get_conn(self, timeout: float = 1800.0) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None or conn.sock is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            self._local.conn = conn
        else:
            conn.timeout = timeout
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def flush_cache(self, retries: int = 60, sleep_s: float = 0.5) -> None:
        """Flush KV prefix cache with HTTP 400 retry and full response drain (c=1 only!)."""
        url = f"{self.base_url}/flush_cache"
        for attempt in range(retries):
            req = urllib.request.Request(url, data=b"", method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp.read()
                    return
            except urllib.error.HTTPError as exc:
                try:
                    exc.read()
                except Exception:
                    pass
                if exc.code != 400 or attempt == retries - 1:
                    raise
                time.sleep(sleep_s)

    def tokenize_messages(self, messages: list[dict[str, Any]]) -> int:
        """Query server /v1/tokenize with chat messages for exact prompt token count."""
        payload = json.dumps({"model": self.model, "messages": messages}, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        for attempt in range(2):
            conn = self._get_conn(timeout=120.0)
            try:
                conn.request("POST", "/v1/tokenize", body=payload, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"/v1/tokenize HTTP {resp.status}: {raw[:300]!r}")
                data = json.loads(raw)
                return int(data["count"])
            except (http.client.HTTPException, OSError):
                self._reset_conn()
                if attempt == 1:
                    raise
        raise RuntimeError("tokenize_messages failed")

    def build_calibrated_cold_messages(
        self,
        corpus: UniqueCorpus,
        target_tokens: int,
        tag: str,
        min_tokens: int | None = None,
        max_tokens_bound: int | None = None,
        instruction_suffix: str = "\n\nSummarize the core module structure in one concise sentence.",
    ) -> tuple[list[dict[str, Any]], int]:
        """Allocate a disjoint corpus slice and binary-search exact char length via /v1/tokenize."""
        uid = uuid.uuid4().hex[:12]
        header = f"[bench_uid={uid} tag={tag} target={target_tokens}]\n"
        # Reserve generous disjoint buffer (up to ~6 chars/token + margin)
        buf_chars = max(2048, int(target_tokens * 6.5) + 2048)
        raw_seg, _ = corpus.reserve_slice(buf_chars)

        lo_bound = min_tokens if min_tokens is not None else max(1, target_tokens - 6)
        hi_bound = max_tokens_bound if max_tokens_bound is not None else target_tokens + 6

        def _make(n_chars: int) -> list[dict[str, Any]]:
            return [{"role": "user", "content": header + raw_seg[:n_chars] + instruction_suffix}]

        # Check lower / upper bounds first
        lo, hi = 0, len(raw_seg)
        # Smart initial guess at ~3.5 chars/token
        guess = min(hi, max(16, int(target_tokens * 3.5)))
        c_guess = self.tokenize_messages(_make(guess))
        if c_guess < target_tokens:
            lo = guess
            while hi < len(raw_seg) and self.tokenize_messages(_make(hi)) < target_tokens:
                hi = len(raw_seg)
                break
        else:
            hi = guess

        best_chars, best_cnt = guess, c_guess
        best_err = abs(c_guess - target_tokens)

        for _ in range(18):
            if lo_bound <= best_cnt <= hi_bound:
                break
            if lo > hi:
                break
            mid = (lo + hi) // 2
            cnt = self.tokenize_messages(_make(mid))
            err = abs(cnt - target_tokens)
            # Prefer being inside [lo_bound, hi_bound]
            in_b = lo_bound <= cnt <= hi_bound
            best_in_b = lo_bound <= best_cnt <= hi_bound
            if (in_b and not best_in_b) or (in_b == best_in_b and err < best_err):
                best_chars, best_cnt, best_err = mid, cnt, err
            if cnt < target_tokens:
                lo = mid + 1
            elif cnt > target_tokens:
                hi = mid - 1
            else:
                break

        # If slightly below lo_bound or above hi_bound, step linearly by small char increments
        step_chars = best_chars
        for _ in range(16):
            if lo_bound <= best_cnt <= hi_bound:
                break
            if best_cnt < lo_bound:
                step_chars = min(len(raw_seg), step_chars + max(4, (lo_bound - best_cnt) * 3))
            else:
                step_chars = max(0, step_chars - max(4, (best_cnt - hi_bound) * 3))
            cnt = self.tokenize_messages(_make(step_chars))
            best_chars, best_cnt = step_chars, cnt

        return _make(best_chars), best_cnt

    def build_calibrated_followup_messages(
        self,
        base_messages: list[dict[str, Any]],
        base_tokens: int,
        corpus: UniqueCorpus,
        delta_tokens: int,
        tag: str,
        assistant_reply: str = "Acknowledged.",
        instruction_suffix: str = "\n\nRespond briefly with key takeaways.",
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Append assistant reply + calibrated unique user delta message on top of base_messages."""
        uid = uuid.uuid4().hex[:12]
        header = f"[delta_uid={uid} tag={tag} delta={delta_tokens}]\n"
        buf_chars = max(1024, int(delta_tokens * 6.5) + 1024)
        raw_seg, _ = corpus.reserve_slice(buf_chars)

        target_total = base_tokens + delta_tokens
        lo_bound = target_total - 8
        hi_bound = target_total + 12

        def _make(n_chars: int) -> list[dict[str, Any]]:
            return base_messages + [
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": header + raw_seg[:n_chars] + instruction_suffix},
            ]

        lo, hi = 0, len(raw_seg)
        guess = min(hi, max(16, int(delta_tokens * 3.5)))
        best_chars = guess
        best_cnt = self.tokenize_messages(_make(guess))
        best_err = abs(best_cnt - target_total)
        if best_cnt < target_total:
            lo = guess
        else:
            hi = guess

        for _ in range(16):
            if lo_bound <= best_cnt <= hi_bound:
                break
            if lo > hi:
                break
            mid = (lo + hi) // 2
            cnt = self.tokenize_messages(_make(mid))
            err = abs(cnt - target_total)
            in_b = lo_bound <= cnt <= hi_bound
            best_in_b = lo_bound <= best_cnt <= hi_bound
            if (in_b and not best_in_b) or (in_b == best_in_b and err < best_err):
                best_chars, best_cnt, best_err = mid, cnt, err
            if cnt < target_total:
                lo = mid + 1
            elif cnt > target_total:
                hi = mid - 1
            else:
                break

        return _make(best_chars), best_cnt, best_cnt - base_tokens

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float = 0.0,
        ignore_eos: bool = False,
        stop_event: threading.Event | None = None,
        chunk_sink: list[tuple[float, int]] | None = None,
        turn_id: int = 0,
        timeout: float = 1800.0,
    ) -> dict[str, Any]:
        """Execute a Keep-Alive SSE streaming chat completion (Guardrail A1)."""
        req_body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if ignore_eos:
            req_body["ignore_eos"] = True
        payload = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

        resp = None
        t_send = 0.0
        wall_send = 0.0
        for attempt in range(2):
            conn = self._get_conn(timeout=timeout)
            try:
                t_send = time.perf_counter()
                wall_send = time.time()
                conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
                resp = conn.getresponse()
                break
            except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError):
                self._reset_conn()
                if attempt == 1:
                    raise
        assert resp is not None

        if resp.status != 200:
            err_body = resp.read()[:500]
            self._reset_conn()
            raise RuntimeError(f"HTTP {resp.status}: {err_body!r}")

        chunk_times: list[float] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        content_parts: list[str] = []
        aborted = False

        try:
            for raw in resp:
                if stop_event is not None and stop_event.is_set():
                    aborted = True
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    # Continue reading until HTTP chunked EOF so Keep-Alive stays clean!
                    continue
                try:
                    msg = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if msg.get("usage"):
                    usage = msg["usage"]
                for ch in msg.get("choices") or ():
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c_txt = delta.get("content")
                    r_txt = delta.get("reasoning_content")
                    t_calls = delta.get("tool_calls")
                    if c_txt or r_txt or t_calls:
                        now = time.perf_counter()
                        chunk_times.append(now)
                        if chunk_sink is not None:
                            chunk_sink.append((now, turn_id))
                        if c_txt and len(content_parts) < 64:
                            content_parts.append(c_txt)
        finally:
            if aborted:
                self._reset_conn()

        t_done = time.perf_counter()
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        ptd = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(ptd.get("cached_tokens") or 0)

        t_first = chunk_times[0] if chunk_times else None
        t_last = chunk_times[-1] if chunk_times else None
        total_ms = (t_done - t_send) * 1000.0
        ttft_from_chunk = t_first is not None
        ttft_ms = (t_first - t_send) * 1000.0 if t_first is not None else total_ms
        dts_ms = [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]
        total_chunks = len(chunk_times)
        mean_tok_per_chunk = (completion_tokens / total_chunks) if (completion_tokens and total_chunks) else None
        decode_wall_s = (t_last - t_first) if (t_first is not None and t_last is not None and t_last > t_first) else 0.0
        decode_tok_s = (
            max(completion_tokens - 1, 0) / decode_wall_s
            if (decode_wall_s > 0 and completion_tokens > 1)
            else None
        )

        return {
            "t_send": t_send,
            "wall_send": wall_send,
            "t_first": t_first,
            "t_last": t_last,
            "t_done": t_done,
            "ttft_ms": round(ttft_ms, 2),
            "ttft_from_chunk": ttft_from_chunk,
            "total_ms": round(total_ms, 2),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "new_tokens": max(0, prompt_tokens - cached_tokens),
            "completion_tokens": completion_tokens,
            "total_chunks": total_chunks,
            "mean_tok_per_chunk": round(mean_tok_per_chunk, 3) if mean_tok_per_chunk is not None else None,
            "decode_tok_s": round(decode_tok_s, 2) if decode_tok_s is not None else None,
            "step_dt": summarize_intervals(dts_ms),
            "finish_reason": finish_reason,
            "aborted": aborted,
            "content_preview": "".join(content_parts)[:240],
            "chunk_times": chunk_times,
        }


# ---------------------------------------------------------------------------
# Background Persistent Decode Worker Pool (for 3D+1P and 2D+2P)
# ---------------------------------------------------------------------------

class BgDecodePool:
    """Runs N persistent long-decode worker threads, tagging each chunk with (timestamp, turn_id)."""

    def __init__(self, client: BenchClient, count: int, max_tokens: int = 4096, tag: str = "bg") -> None:
        self.client = client
        self.count = count
        self.max_tokens = max_tokens
        self.tag = tag
        self.stop_event = threading.Event()
        self.chunks: list[list[tuple[float, int]]] = [[] for _ in range(count)]
        self.turns: list[list[dict[str, Any]]] = [[] for _ in range(count)]
        self.errors: list[str] = []
        self._threads: list[threading.Thread] = []

    def _worker(self, idx: int) -> None:
        turn_id = 0
        while not self.stop_event.is_set():
            turn_id += 1
            uid = uuid.uuid4().hex[:10]
            topic = BG_DECODE_TOPICS[(idx + turn_id - 1) % len(BG_DECODE_TOPICS)]
            msgs = [{"role": "user", "content": f"[{self.tag}_w{idx}_t{turn_id}_{uid}]\n{topic}"}]
            try:
                res = self.client.stream_chat(
                    messages=msgs,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                    stop_event=self.stop_event,
                    chunk_sink=self.chunks[idx],
                    turn_id=turn_id,
                )
                # Strip raw chunk_times list from stored turn metadata to keep JSON compact
                meta = {k: v for k, v in res.items() if k != "chunk_times"}
                meta["turn_id"] = turn_id
                self.turns[idx].append(meta)
            except Exception as exc:  # noqa: BLE001
                if not self.stop_event.is_set():
                    self.errors.append(f"w{idx}_t{turn_id}: {type(exc).__name__}: {exc}")
                    time.sleep(0.5)

    def start(self, min_chunks_per_worker: int = 12, timeout_s: float = 120.0) -> None:
        for i in range(self.count):
            t = threading.Thread(target=self._worker, args=(i,), name=f"{self.tag}-w{i}", daemon=True)
            t.start()
            self._threads.append(t)
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if self.errors:
                raise RuntimeError(f"BgDecodePool error during startup: {self.errors}")
            if all(len(c) >= min_chunks_per_worker for c in self.chunks):
                return
            time.sleep(0.1)
        raise RuntimeError(
            f"BgDecodePool timed out waiting for steady decode: {[len(c) for c in self.chunks]}"
        )

    def wait_all_active(self, recency_s: float = 1.5, timeout_s: float = 15.0) -> None:
        """Ensure every worker has produced a chunk within recency_s (none mid-restart)."""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            now = time.perf_counter()
            if all(c and (now - c[-1][0]) <= recency_s for c in self.chunks):
                return
            time.sleep(0.05)

    def stop(self, settle_s: float = 2.0) -> None:
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=15.0)
        time.sleep(settle_s)

    def worker_tok_per_chunk(self, idx: int) -> float | None:
        completed = [
            t for t in self.turns[idx]
            if not t.get("aborted") and t.get("completion_tokens", 0) > 0 and t.get("total_chunks", 0) > 0
        ]
        if not completed:
            return None
        tot_tok = sum(t["completion_tokens"] for t in completed)
        tot_chk = sum(t["total_chunks"] for t in completed)
        return tot_tok / max(tot_chk, 1)

    def calibrate_tok_per_chunk_fallback(self) -> float:
        """Mean tok/chunk across completed turns; fallback to server-wide or None."""
        vals = [v for i in range(self.count) if (v := self.worker_tok_per_chunk(i)) is not None]
        return (sum(vals) / len(vals)) if vals else 0.0

    def same_turn_intervals(
        self,
        win_a: float,
        win_b: float,
        mode: str = "overlap",
    ) -> tuple[list[float], list[float]]:
        """Return (all_dts_ms, per_worker_max_ms) for same-turn chunk intervals in [win_a, win_b].

        mode='overlap': interval (t0, t1) included if t1 >= win_a and t0 <= win_b (captures freezes
        spanning across a short prefill injection window accurately!).
        mode='inside': interval (t0, t1) included if win_a <= t0 and t1 <= win_b.
        """
        all_dts: list[float] = []
        per_worker_max: list[float] = []
        for idx in range(self.count):
            stamps = list(self.chunks[idx])
            w_dts: list[float] = []
            for (t0, tid0), (t1, tid1) in zip(stamps, stamps[1:]):
                if tid0 != tid1:
                    continue
                if mode == "overlap":
                    if t1 >= win_a and t0 <= win_b:
                        w_dts.append((t1 - t0) * 1000.0)
                else:
                    if win_a <= t0 and t1 <= win_b:
                        w_dts.append((t1 - t0) * 1000.0)
            all_dts.extend(w_dts)
            per_worker_max.append(max(w_dts) if w_dts else 0.0)
        return all_dts, per_worker_max

    def window_chunk_rate(self, win_a: float, win_b: float) -> dict[str, Any]:
        dur = max(win_b - win_a, 1e-9)
        per_w_chunks = []
        for idx in range(self.count):
            stamps = list(self.chunks[idx])
            c = sum(1 for t, _ in stamps if win_a <= t <= win_b)
            per_w_chunks.append(c)
        tot_chunks = sum(per_w_chunks)
        return {
            "window_s": round(dur, 3),
            "per_worker_chunks": per_w_chunks,
            "total_chunks": tot_chunks,
            "chunks_per_s": round(tot_chunks / dur, 2),
        }

    def estimate_window_tok_s(
        self,
        win_a: float,
        win_b: float,
        fallback_tpc: float,
    ) -> float | None:
        dur = max(win_b - win_a, 1e-9)
        est_tok = 0.0
        has_tpc = False
        for idx in range(self.count):
            tpc = self.worker_tok_per_chunk(idx) or fallback_tpc
            if tpc and tpc > 0:
                has_tpc = True
                stamps = list(self.chunks[idx])
                c = sum(1 for t, _ in stamps if win_a <= t <= win_b)
                est_tok += c * tpc
        return round(est_tok / dur, 2) if has_tpc else None


def intervals_outside_windows(
    pool: BgDecodePool,
    start_t: float,
    end_t: float,
    excluded: list[tuple[float, float]],
) -> list[float]:
    dts: list[float] = []
    for idx in range(pool.count):
        stamps = list(pool.chunks[idx])
        for (t0, tid0), (t1, tid1) in zip(stamps, stamps[1:]):
            if tid0 != tid1 or t0 < start_t or t1 > end_t:
                continue
            if any(t1 >= a and t0 <= b for a, b in excluded):
                continue
            dts.append((t1 - t0) * 1000.0)
    return dts


# ---------------------------------------------------------------------------
# Experiment Runners
# ---------------------------------------------------------------------------

def _bucket_bounds(target: int, max_chunk: int = 0) -> tuple[int, int]:
    if target == 1984:
        return 1950, 2040
    if target == 2048:
        return 2048, 2140
    if target == 640:
        return 640, 700
    if target == 16000:
        return 15950, 16360
    if target == 16384:
        return 16384, 16580
    if max_chunk > 0 and target == max_chunk:
        return max(1, target - 64), target
    if target >= 32768:
        return target - 40, target + 20
    return max(1, target - 10), target + 12


def run_c1_cold_prefill(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    buckets: list[int] | None = None,
    max_chunk: int = 0,
) -> dict[str, Any]:
    target_buckets = buckets or C1_BUCKETS
    print(f"\n=== [1/8] c=1 Cold Prefill Full Ladder ({len(target_buckets)} buckets) ===", flush=True)
    log_start = log_tracker.offset()
    buckets_out: list[dict[str, Any]] = []

    for target in target_buckets:
        repeats = 2 if target <= 4096 else 1
        lo_b, hi_b = _bucket_bounds(target, max_chunk=max_chunk)

        runs = []
        for r in range(repeats):
            msgs, est_tok = client.build_calibrated_cold_messages(
                corpus, target, tag=f"c1_{target}_r{r}", min_tokens=lo_b, max_tokens_bound=hi_b
            )
            client.flush_cache()
            time.sleep(0.2)
            res = client.stream_chat(msgs, max_tokens=1, temperature=0.0)
            pt = res["prompt_tokens"]
            ct = res["cached_tokens"]
            ttft_ms = res["ttft_ms"] or res["total_ms"]
            tps = round(pt / (ttft_ms / 1000.0), 1) if ttft_ms > 0 else 0.0
            bounds_ok = lo_b <= pt <= hi_b
            cold_ok = ct <= 16
            row = {
                "repeat": r,
                "calibrated_tokens": est_tok,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": ttft_ms,
                "prefill_tok_s": tps,
                "cold_ok": cold_ok,
                "bounds_ok": bounds_ok,
            }
            runs.append(row)
            print(
                f"  c1 target={target:5d} r={r}: pt={pt:5d} cached={ct:2d} "
                f"ttft={ttft_ms:8.1f} ms  rate={tps:7.1f} tok/s  cold_ok={cold_ok} bounds_ok={bounds_ok}",
                flush=True,
            )

        mean_ttft = round(statistics.mean(x["ttft_ms"] for x in runs), 2)
        mean_tps = round(statistics.mean(x["prefill_tok_s"] for x in runs), 1)
        buckets_out.append({
            "target_tokens": target,
            "repeats": repeats,
            "mean_prompt_tokens": round(statistics.mean(x["prompt_tokens"] for x in runs), 1),
            "mean_ttft_ms": mean_ttft,
            "mean_prefill_tok_s": mean_tps,
            "all_cold_ok": all(x["cold_ok"] for x in runs),
            "all_bounds_ok": all(x["bounds_ok"] for x in runs),
            "runs": runs,
        })

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)
    return {
        "buckets": buckets_out,
        "all_cold_ok": all(b["all_cold_ok"] for b in buckets_out),
        "all_bounds_ok": all(b["all_bounds_ok"] for b in buckets_out),
        "server_telemetry": telem,
    }


def run_exp0_pure_c4_decode(
    client: BenchClient,
    log_tracker: ServerLogTracker,
) -> dict[str, Any]:
    print("\n=== [2/8] Exp-0 Pure c=4 Steady Long Decode Baseline ===", flush=True)
    client.flush_cache()
    time.sleep(1.0)
    log_start = log_tracker.offset()

    results: list[dict[str, Any] | None] = [None] * 4
    errors: list[str] = []
    barrier = threading.Barrier(4)

    def _run_one(idx: int) -> None:
        name, text = EXP0_PROMPTS[idx]
        uid = uuid.uuid4().hex[:10]
        msgs = [{"role": "user", "content": f"[exp0_w{idx}_{uid}]\n{text}"}]
        barrier.wait()
        try:
            res = client.stream_chat(msgs, max_tokens=2048, temperature=0.0, ignore_eos=True)
            res["stream_name"] = name
            results[idx] = res
        except Exception as exc:  # noqa: BLE001
            errors.append(f"w{idx}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=_run_one, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"Exp-0 errors: {errors}")

    valid = [r for r in results if r is not None]
    assert len(valid) == 4

    # 4-way simultaneous active window (up to 30s steady state)
    overlap_start = max(r["t_first"] for r in valid)
    overlap_end = min(r["t_last"] for r in valid)
    overlap_s = max(0.0, overlap_end - overlap_start)
    if overlap_s >= 30.0:
        margin = min(1.0, (overlap_s - 30.0) / 2.0)
        win_start = overlap_start + margin
        win_end = win_start + 30.0
    else:
        win_start = overlap_start
        win_end = overlap_end
    actual_win_s = max(win_end - win_start, 1e-9)

    win_all_dts: list[float] = []
    win_est_tok_total = 0.0
    per_stream_out = []
    for idx, r in enumerate(valid):
        ts = r["chunk_times"]
        in_win = [t for t in ts if win_start <= t <= win_end]
        w_dts = [(b - a) * 1000.0 for a, b in zip(in_win, in_win[1:])]
        win_all_dts.extend(w_dts)
        tpc = r["mean_tok_per_chunk"] or 0.0
        est_win_tok = len(in_win) * tpc
        win_est_tok_total += est_win_tok
        per_stream_out.append({
            "stream_id": idx,
            "stream_name": r["stream_name"],
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "completion_tokens": r["completion_tokens"],
            "total_chunks": r["total_chunks"],
            "mean_tok_per_chunk": r["mean_tok_per_chunk"],
            "ttft_ms": r["ttft_ms"],
            "full_decode_tok_s": r["decode_tok_s"],
            "window_chunks": len(in_win),
            "window_est_tok_s": round(est_win_tok / actual_win_s, 2),
            "window_step_dt": summarize_intervals(w_dts),
            "full_step_dt": r["step_dt"],
            "finish_reason": r["finish_reason"],
        })

    full_wall_s = max(r["t_last"] for r in valid) - min(r["t_first"] for r in valid)
    full_agg_tok_s = round(sum(r["completion_tokens"] for r in valid) / max(full_wall_s, 1e-9), 2)
    win_agg_tok_s = round(win_est_tok_total / actual_win_s, 2)
    mean_tpc = round(
        sum(r["completion_tokens"] for r in valid) / max(sum(r["total_chunks"] for r in valid), 1), 3
    )

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)
    win_step_summary = summarize_intervals(win_all_dts)
    print(
        f"  Exp-0 c=4 decode: window={actual_win_s:.2f}s (overlap={overlap_s:.2f}s) "
        f"win_agg={win_agg_tok_s:.1f} tok/s  full_agg={full_agg_tok_s:.1f} tok/s  "
        f"mean_tpc={mean_tpc:.2f}  step_dt p50={win_step_summary['p50_ms']}ms "
        f"p95={win_step_summary['p95_ms']}ms p99={win_step_summary['p99_ms']}ms "
        f"max={win_step_summary['max_ms']}ms  >200ms={win_step_summary['gt_200ms']}",
        flush=True,
    )
    return {
        "overlap_s": round(overlap_s, 3),
        "steady_window_s": round(actual_win_s, 3),
        "window_aggregate_tok_s": win_agg_tok_s,
        "full_aggregate_tok_s": full_agg_tok_s,
        "mean_tok_per_chunk": mean_tpc,
        "window_step_dt_all_streams": win_step_summary,
        "streams": per_stream_out,
        "server_telemetry": telem,
    }


def run_exp0b_d_blocks_p_burst(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    fallback_tpc: float,
    shared_prefix: bool = False,
) -> dict[str, Any]:
    mode_tag = "shared-32K" if shared_prefix else "8x32K"
    print(f"\n=== [3/8] Exp-0b Burst Queue Drain ({mode_tag} cached +128 / +256 under 3D) ===", flush=True)
    client.flush_cache()
    time.sleep(0.5)
    log_start = log_tracker.offset()

    sessions_32k: list[tuple[list[dict[str, Any]], int]] = []
    prewarm_rows = []
    n_prewarm = 1 if shared_prefix else 8
    for i in range(n_prewarm):
        msgs, est_tok = client.build_calibrated_cold_messages(
            corpus, 32768, tag=f"exp0b_s{i}_32k", min_tokens=32650, max_tokens_bound=32900
        )
        res = client.stream_chat(msgs, max_tokens=1, temperature=0.0)
        sessions_32k.append((msgs, res["prompt_tokens"]))
        prewarm_rows.append({
            "session_idx": i,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "ttft_ms": res["ttft_ms"],
        })
        print(
            f"  Pre-warm 32K session #{i}: pt={res['prompt_tokens']} cached={res['cached_tokens']} "
            f"ttft={res['ttft_ms']:.1f} ms",
            flush=True,
        )
    if shared_prefix:
        sessions_32k = [sessions_32k[0]] * 8

    # Pre-calibrate ALL 8 x (+128) and 8 x (+256) follow-up payloads BEFORE starting 3D!
    burst_payloads: dict[int, list[tuple[list[dict[str, Any]], int, int]]] = {}
    for delta in (128, 256):
        plist = []
        for i, (base_msgs, base_pt) in enumerate(sessions_32k):
            fmsgs, tot_tok, new_tok = client.build_calibrated_followup_messages(
                base_msgs, base_pt, corpus, delta, tag=f"exp0b_d{delta}_s{i}"
            )
            plist.append((fmsgs, tot_tok, new_tok))
        burst_payloads[delta] = plist

    # Step 2: Start 3 persistent long-decode background workers
    bg = BgDecodePool(client, count=3, max_tokens=4096, tag="exp0b_bg")
    bg.start(min_chunks_per_worker=12)
    time.sleep(2.0)

    bursts_out: dict[str, Any] = {}
    try:
        for delta in (128, 256):
            bg.wait_all_active()
            sub_log_start = log_tracker.offset()
            plist = burst_payloads[delta]
            req_results: list[dict[str, Any] | None] = [None] * 8
            req_errors: list[str] = []
            t_burst0 = time.perf_counter()

            def _send_one(idx: int, msgs: list[dict[str, Any]]) -> None:
                target_t = t_burst0 + idx * 0.030
                sleep_d = target_t - time.perf_counter()
                if sleep_d > 0:
                    time.sleep(sleep_d)
                actual_offset_ms = (time.perf_counter() - t_burst0) * 1000.0
                try:
                    r = client.stream_chat(msgs, max_tokens=1, temperature=0.0)
                    req_results[idx] = {
                        "seq_idx": idx + 1,
                        "launch_offset_ms": round(actual_offset_ms, 2),
                        "ttft_ms": r["ttft_ms"],
                        "total_ms": r["total_ms"],
                        "prompt_tokens": r["prompt_tokens"],
                        "cached_tokens": r["cached_tokens"],
                        "new_tokens": r["new_tokens"],
                        "cache_hit_ratio": round(r["cached_tokens"] / max(sessions_32k[idx][1], 1), 4),
                        "t_send": r["t_send"],
                        "t_done": r["t_done"],
                    }
                except Exception as exc:  # noqa: BLE001
                    req_errors.append(f"#{idx + 1}: {type(exc).__name__}: {exc}")

            threads = [
                threading.Thread(target=_send_one, args=(i, plist[i][0]))
                for i in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if req_errors:
                raise RuntimeError(f"Exp-0b delta=+{delta} errors: {req_errors}")

            rows = [r for r in req_results if r is not None]
            t_burst_end = max(r["t_done"] for r in rows)
            time.sleep(3.0)  # Let 3D recover and finish any spanning stall interval

            in_dts, per_w_max = bg.same_turn_intervals(t_burst0, t_burst_end + 0.2, mode="overlap")
            tpc_ref = bg.calibrate_tok_per_chunk_fallback() or fallback_tpc
            bg_est_tps = bg.estimate_window_tok_s(t_burst0, t_burst_end + 0.2, tpc_ref)
            sub_telem = log_tracker.slice_telemetry(sub_log_start)

            # Strip internal perf_counter timestamps before storing
            clean_rows = [{k: v for k, v in r.items() if k not in ("t_send", "t_done")} for r in rows]
            ttfts = [r["ttft_ms"] for r in clean_rows if r["ttft_ms"] is not None]
            print(
                f"  Burst +{delta} tok x8 (30ms gap): TTFTs(ms) = "
                + ", ".join(f"#{r['seq_idx']}:{r['ttft_ms']:.0f}" for r in clean_rows),
                flush=True,
            )
            print(
                f"    cached_tokens = {[r['cached_tokens'] for r in clean_rows]}  "
                f"bg_max_stall={max(per_w_max, default=0.0):.1f}ms  bg_est_tps={bg_est_tps}",
                flush=True,
            )
            bursts_out[f"plus_{delta}"] = {
                "delta_tokens": delta,
                "spacing_ms": 30,
                "requests": clean_rows,
                "ttft_summary_ms": summarize_scalars(ttfts),
                "burst_wall_ms": round((t_burst_end - t_burst0) * 1000.0, 2),
                "bg_3d_max_stall_ms": round(max(per_w_max, default=0.0), 2),
                "bg_3d_est_tok_s": bg_est_tps,
                "bg_3d_step_dt": summarize_intervals(in_dts),
                "server_telemetry": sub_telem,
            }
    finally:
        bg.stop()

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)
    return {
        "prewarm_32k": prewarm_rows,
        "bursts": bursts_out,
        "bg_errors": bg.errors,
        "server_telemetry": telem,
    }


def _run_3d_plus_1p_injections(
    label: str,
    client: BenchClient,
    log_tracker: ServerLogTracker,
    payloads: list[dict[str, Any]],
    recovery_s: float,
    fallback_tpc: float,
    assert_cold: bool,
    min_cached: int = 0,
) -> dict[str, Any]:
    """Shared engine for Exp-1/2, Exp-3A, and Exp-4: 3D persistent decode + sequential 1P injections."""
    log_start = log_tracker.offset()
    bg = BgDecodePool(client, count=3, max_tokens=4096, tag=label)
    bg.start(min_chunks_per_worker=15)

    t_baseline_start = time.perf_counter()
    time.sleep(5.0)
    t_baseline_end = time.perf_counter()

    injections_out: list[dict[str, Any]] = []
    injection_windows: list[tuple[float, float]] = []

    try:
        for item in payloads:
            bg.wait_all_active()
            inj_log_start = log_tracker.offset()
            res = client.stream_chat(item["messages"], max_tokens=16, temperature=0.0)
            t_send = res["t_send"]
            t_ttft = res["t_first"] if res["t_first"] is not None else res["t_done"]
            win_a = t_send
            win_b = t_ttft + 0.2
            injection_windows.append((win_a, win_b))

            # Recovery sleep BEFORE slicing intervals so any spanning freeze finishes cleanly!
            time.sleep(recovery_s)

            inj_telem = log_tracker.slice_telemetry(inj_log_start)
            in_dts, per_w_max = bg.same_turn_intervals(win_a, win_b, mode="overlap")
            tpc_ref = bg.calibrate_tok_per_chunk_fallback() or fallback_tpc
            bg_win_rate = bg.window_chunk_rate(win_a, win_b)
            bg_win_tps = bg.estimate_window_tok_s(win_a, win_b, tpc_ref)

            pt = res["prompt_tokens"]
            ct = res["cached_tokens"]
            nt = res["new_tokens"]
            ttft_ms = res["ttft_ms"] or res["total_ms"]
            eff_tokens = pt if assert_cold else nt
            pf_tps = round(eff_tokens / (ttft_ms / 1000.0), 1) if ttft_ms > 0 else 0.0
            cache_ok = (ct <= 16) if assert_cold else (ct >= min_cached)

            in_summary = summarize_intervals(in_dts)
            bg_max_stall = round(max(per_w_max, default=0.0), 2)
            row = {
                "bucket": item["bucket"],
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "new_tokens": nt,
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": ttft_ms,
                "total_ms": res["total_ms"],
                "prefill_tok_s": pf_tps,
                "cache_check_ok": cache_ok,
                "window_s": bg_win_rate["window_s"],
                "bg_3d_chunks_per_s": bg_win_rate["chunks_per_s"],
                "bg_3d_est_tok_s": bg_win_tps,
                "bg_max_stall_ms": bg_max_stall,
                "bg_per_worker_max_stall_ms": [round(x, 2) for x in per_w_max],
                "bg_in_window_step_dt": in_summary,
                "elastic_releases_in_step": inj_telem.get("elastic_release_count", 0),
                "elastic_release_ms_in_step": inj_telem.get("elastic_total_release_ms", 0),
                "server_telemetry": inj_telem,
            }
            injections_out.append(row)
            print(
                f"  [{label}] bucket={str(item['bucket']):>6s}: pt={pt:5d} cached={ct:5d} new={nt:5d} "
                f"TTFT={ttft_ms:8.1f}ms ({pf_tps:7.1f} tok/s) | "
                f"3D bg_max_stall={bg_max_stall:7.1f}ms  3D_est={bg_win_tps} tok/s  "
                f"gt200={in_summary['gt_200ms']} gt500={in_summary['gt_500ms']} gt1000={in_summary['gt_1000ms']} "
                f"elastic_rel={row['elastic_releases_in_step']}({row['elastic_release_ms_in_step']}ms) ok={cache_ok}",
                flush=True,
            )

        t_exp_end = time.perf_counter()
        tpc_final = bg.calibrate_tok_per_chunk_fallback() or fallback_tpc
        clean_dts, _ = bg.same_turn_intervals(t_baseline_start, t_baseline_end, mode="inside")
        clean_est_tps = bg.estimate_window_tok_s(t_baseline_start, t_baseline_end, tpc_final)
        out_dts = intervals_outside_windows(bg, t_baseline_start, t_exp_end, injection_windows)
        all_in_dts: list[float] = []
        for wa, wb in injection_windows:
            d, _ = bg.same_turn_intervals(wa, wb, mode="overlap")
            all_in_dts.extend(d)
    finally:
        bg.stop()

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)
    out_summary = summarize_intervals(out_dts)
    in_all_summary = summarize_intervals(all_in_dts)
    return {
        "clean_3d_baseline": {
            "window_s": round(t_baseline_end - t_baseline_start, 2),
            "est_tok_s": clean_est_tps,
            "step_dt": summarize_intervals(clean_dts),
        },
        "out_of_window_step_dt": out_summary,
        "in_window_aggregate_step_dt": in_all_summary,
        "freeze_count_delta_in_vs_out": {
            "gt_200ms_in": in_all_summary["gt_200ms"],
            "gt_200ms_out": out_summary["gt_200ms"],
            "gt_500ms_in": in_all_summary["gt_500ms"],
            "gt_500ms_out": out_summary["gt_500ms"],
            "gt_1000ms_in": in_all_summary["gt_1000ms"],
            "gt_1000ms_out": out_summary["gt_1000ms"],
            "gt_2000ms_in": in_all_summary["gt_2000ms"],
            "gt_2000ms_out": out_summary["gt_2000ms"],
        },
        "injections": injections_out,
        "all_cache_checks_ok": all(x["cache_check_ok"] for x in injections_out),
        "bg_errors": bg.errors,
        "server_telemetry": telem,
    }


def run_exp1_2_3d1p_small_medium(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    fallback_tpc: float,
    buckets: list[int] | None = None,
    max_chunk: int = 0,
) -> dict[str, Any]:
    target_buckets = buckets or EXP12_BUCKETS
    print(f"\n=== [4/8] Exp-1 & Exp-2: 3D + 1P Small/Medium Cold Prefill ({target_buckets}) ===", flush=True)
    client.flush_cache()
    time.sleep(0.5)
    # Pre-calibrate ALL cold payloads BEFORE starting 3D (NO /flush_cache during 3D!)
    payloads = []
    for target in target_buckets:
        lo_b, hi_b = _bucket_bounds(target, max_chunk=max_chunk)
        msgs, est = client.build_calibrated_cold_messages(
            corpus, target, tag=f"exp12_{target}", min_tokens=lo_b, max_tokens_bound=hi_b
        )
        payloads.append({"bucket": target, "calibrated_tokens": est, "messages": msgs})

    return _run_3d_plus_1p_injections(
        label="exp1_2",
        client=client,
        log_tracker=log_tracker,
        payloads=payloads,
        recovery_s=2.5,
        fallback_tpc=fallback_tpc,
        assert_cold=True,
    )


def run_exp3a_3d1p_cached_extend(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    fallback_tpc: float,
    deltas: list[int] | None = None,
) -> dict[str, Any]:
    target_deltas = deltas or EXP3A_DELTAS
    print(f"\n=== [5/8] Exp-3A: 3D + 1P 32K Cached-Prefix Incremental Extends ({target_deltas}) ===", flush=True)
    # Clean KV cache while server is idle (NEVER called while 3D is running)
    client.flush_cache()
    time.sleep(0.5)
    # Pre-warm 1 unique 32K base prefix while idle
    base_msgs, _ = client.build_calibrated_cold_messages(
        corpus, 32768, tag="exp3a_base32k", min_tokens=32650, max_tokens_bound=32900
    )
    prewarm_res = client.stream_chat(base_msgs, max_tokens=1, temperature=0.0)
    base_pt = prewarm_res["prompt_tokens"]
    print(
        f"  Exp-3A prewarm 32K base: pt={base_pt} cached={prewarm_res['cached_tokens']} "
        f"ttft={prewarm_res['ttft_ms']}ms",
        flush=True,
    )

    payloads = []
    for delta in target_deltas:
        fmsgs, tot_tok, new_tok = client.build_calibrated_followup_messages(
            base_msgs, base_pt, corpus, delta, tag=f"exp3a_d{delta}"
        )
        payloads.append({"bucket": f"+{delta}", "calibrated_new_tokens": new_tok, "messages": fmsgs})

    out = _run_3d_plus_1p_injections(
        label="exp3a",
        client=client,
        log_tracker=log_tracker,
        payloads=payloads,
        recovery_s=2.5,
        fallback_tpc=fallback_tpc,
        assert_cold=False,
        min_cached=32000,
    )
    out["base_32k_prewarm"] = {
        "prompt_tokens": base_pt,
        "cached_tokens": prewarm_res["cached_tokens"],
        "ttft_ms": prewarm_res["ttft_ms"],
    }
    return out


def run_exp3b_c4_64k_multiturn(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
) -> dict[str, Any]:
    print("\n=== [6/8] Exp-3B: c=4 Four 64K Sessions x 3 Concurrent Multi-Turn Rounds ===", flush=True)
    client.flush_cache()
    time.sleep(0.5)
    log_start = log_tracker.offset()

    # Step 1: Calibrate & establish 4 independent 64K prefixes (4 x 64K = 256K inside 1M KV pool)
    histories: list[list[dict[str, Any]]] = []
    expected_prefix_toks: list[int] = []
    setup_rows = []
    for s in range(4):
        msgs, _ = client.build_calibrated_cold_messages(
            corpus, 65536, tag=f"exp3b_s{s}_64k", min_tokens=65400, max_tokens_bound=65700
        )
        res = client.stream_chat(msgs, max_tokens=16, temperature=0.0)
        histories.append(list(msgs))
        expected_prefix_toks.append(res["prompt_tokens"])
        setup_rows.append({
            "session_id": s,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "ttft_ms": res["ttft_ms"],
            "completion_tokens": res["completion_tokens"],
        })
        print(
            f"  Setup 64K session S{s}: pt={res['prompt_tokens']} cached={res['cached_tokens']} "
            f"ttft={res['ttft_ms']}ms",
            flush=True,
        )

    # Pre-calibrate incremental user texts for all 4 sessions x 3 rounds BEFORE concurrent execution
    round_user_texts: list[list[str]] = [[] for _ in range(4)]
    for s in range(4):
        sim_hist = list(histories[s])
        sim_base = expected_prefix_toks[s]
        for r_idx, delta in enumerate(EXP3B_ROUND_DELTAS, start=1):
            reply_stub = f"Session {s} round {r_idx - 1} summary acknowledged."
            fmsgs, tot_tok, _ = client.build_calibrated_followup_messages(
                sim_hist,
                sim_base,
                corpus,
                delta,
                tag=f"exp3b_s{s}_r{r_idx}",
                assistant_reply=reply_stub,
                instruction_suffix="\n\nProvide a detailed technical analysis covering architecture and edge cases.",
            )
            round_user_texts[s].append(fmsgs[-1]["content"])
            sim_hist = fmsgs
            sim_base = tot_tok

    # Step 2: 4-way concurrent 3 rounds (12 turns total), synchronized at each round start
    barrier = threading.Barrier(4)
    per_session_turns: list[list[dict[str, Any]]] = [[] for _ in range(4)]
    errors: list[str] = []

    def _session_worker(s: int) -> None:
        hist = list(histories[s])
        prev_prompt_toks = expected_prefix_toks[s]
        for r_idx, delta in enumerate(EXP3B_ROUND_DELTAS, start=1):
            barrier.wait()
            reply_stub = f"Session {s} round {r_idx - 1} summary acknowledged."
            hist = hist + [
                {"role": "assistant", "content": reply_stub},
                {"role": "user", "content": round_user_texts[s][r_idx - 1]},
            ]
            try:
                res = client.stream_chat(hist, max_tokens=128, temperature=0.0, ignore_eos=True)
                pt = res["prompt_tokens"]
                ct = res["cached_tokens"]
                hit_ratio = round(ct / max(prev_prompt_toks, 1), 4)
                per_session_turns[s].append({
                    "session_id": s,
                    "round": r_idx,
                    "target_delta": delta,
                    "expected_prefix_tokens": prev_prompt_toks,
                    "prompt_tokens": pt,
                    "cached_tokens": ct,
                    "new_tokens": pt - ct,
                    "cache_hit_ratio": hit_ratio,
                    "ge_99pct": hit_ratio >= 0.99,
                    "cold_recompute_anomaly": ct == 0,
                    "ttft_ms": res["ttft_ms"],
                    "total_ms": res["total_ms"],
                    "completion_tokens": res["completion_tokens"],
                    "decode_tok_s": res["decode_tok_s"],
                    "mean_tok_per_chunk": res["mean_tok_per_chunk"],
                    "step_dt": res["step_dt"],
                })
                prev_prompt_toks = pt
            except Exception as exc:  # noqa: BLE001
                errors.append(f"S{s}_R{r_idx}: {type(exc).__name__}: {exc}")
                return

    threads = [threading.Thread(target=_session_worker, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError(f"Exp-3B errors: {errors}")

    all_turns = [t for s_turns in per_session_turns for t in s_turns]
    for t in sorted(all_turns, key=lambda x: (x["round"], x["session_id"])):
        print(
            f"  Exp-3B R{t['round']} S{t['session_id']}: expected={t['expected_prefix_tokens']} "
            f"pt={t['prompt_tokens']} cached={t['cached_tokens']} hit={t['cache_hit_ratio']*100:.2f}% "
            f"TTFT={t['ttft_ms']:.1f}ms dec={t['decode_tok_s']} tok/s "
            f"max_dt={t['step_dt']['max_ms']}ms cold_zero={t['cold_recompute_anomaly']}",
            flush=True,
        )

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)
    return {
        "setup_64k": setup_rows,
        "turns": all_turns,
        "total_turns": len(all_turns),
        "min_cache_hit_ratio": round(min(t["cache_hit_ratio"] for t in all_turns), 4),
        "mean_cache_hit_ratio": round(statistics.mean(t["cache_hit_ratio"] for t in all_turns), 4),
        "all_ge_99pct": all(t["ge_99pct"] for t in all_turns),
        "cold_recompute_count": sum(1 for t in all_turns if t["cold_recompute_anomaly"]),
        "ttft_summary_ms": summarize_scalars([t["ttft_ms"] for t in all_turns if t["ttft_ms"] is not None]),
        "server_telemetry": telem,
    }


def run_exp4_3d1p_large_chunk(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    fallback_tpc: float,
    buckets: list[int] | None = None,
    max_chunk: int = 0,
) -> dict[str, Any]:
    target_buckets = buckets or EXP4_BUCKETS
    print(f"\n=== [7/8] Exp-4: 3D + 1P Large Cold Prefill ({target_buckets}) ===", flush=True)
    client.flush_cache()
    time.sleep(0.5)
    # Pre-calibrate ALL large cold payloads BEFORE starting 3D (NO /flush_cache during 3D!)
    payloads = []
    for target in target_buckets:
        lo_b, hi_b = _bucket_bounds(target, max_chunk=max_chunk)
        msgs, est = client.build_calibrated_cold_messages(
            corpus, target, tag=f"exp4_{target}", min_tokens=lo_b, max_tokens_bound=hi_b
        )
        payloads.append({"bucket": target, "calibrated_tokens": est, "messages": msgs})

    return _run_3d_plus_1p_injections(
        label="exp4",
        client=client,
        log_tracker=log_tracker,
        payloads=payloads,
        recovery_s=4.0,
        fallback_tpc=fallback_tpc,
        assert_cold=True,
    )


def run_exp5_2d2p_rolling_agent(
    client: BenchClient,
    corpus: UniqueCorpus,
    log_tracker: ServerLogTracker,
    duration_s: float,
    fallback_tpc: float,
) -> dict[str, Any]:
    print(f"\n=== [8/8] Exp-5: 2D Persistent Decode + 2P Rolling Agent ({duration_s:.0f}s) ===", flush=True)
    client.flush_cache()
    time.sleep(0.5)

    # Pre-calibrate chars/token ratio once so rolling agent builds exact non-overlapping prompts with zero /tokenize stalls
    sample_msgs, sample_toks = client.build_calibrated_cold_messages(
        corpus, 4096, tag="exp5_calib_4096", min_tokens=4050, max_tokens_bound=4150
    )
    cpt_4k = len(sample_msgs[0]["content"]) / max(sample_toks, 1)
    sample16_msgs, sample16_toks = client.build_calibrated_cold_messages(
        corpus, 16384, tag="exp5_calib_16384", min_tokens=16384, max_tokens_bound=16550
    )
    cpt_16k = len(sample16_msgs[0]["content"]) / max(sample16_toks, 1)
    cpt_small = cpt_4k

    def _fast_cold(target: int, tag: str) -> list[dict[str, Any]]:
        cpt = cpt_16k if target >= 8192 else cpt_4k
        eff_target = target + 256 if target == 16384 else target
        uid = uuid.uuid4().hex[:10]
        n_chars = max(256, int((eff_target - 24) * cpt))
        seg, _ = corpus.reserve_slice(n_chars)
        return [{
            "role": "user",
            "content": f"[exp5_uid={uid} tag={tag}]\n{seg}\n\nSummarize the key logic concisely.",
        }]

    def _fast_delta(
        base_msgs: list[dict[str, Any]],
        delta: int,
        tag: str,
        reply_stub: str,
    ) -> list[dict[str, Any]]:
        uid = uuid.uuid4().hex[:10]
        n_chars = max(128, int((delta - 24) * cpt_small))
        seg, _ = corpus.reserve_slice(n_chars)
        return base_msgs + [
            {"role": "assistant", "content": reply_stub},
            {"role": "user", "content": f"[exp5_duid={uid} tag={tag}]\n{seg}\n\nAnalyze this update."},
        ]

    log_start = log_tracker.offset()
    # Start 2 persistent Decode workers (W0, W1) and wait until steady before starting 120s window
    bg_2d = BgDecodePool(client, count=2, max_tokens=2048, tag="exp5_2d")
    bg_2d.start(min_chunks_per_worker=10)
    time.sleep(1.0)

    t_start = time.perf_counter()
    t_end = t_start + duration_s

    agent_turns: list[dict[str, Any]] = []
    agent_lock = threading.Lock()
    agent_errors: list[str] = []

    def _agent_worker(worker_id: int) -> None:
        cycle = 0
        while time.perf_counter() < t_end:
            cycle += 1
            # Deterministic 5-step sequence:
            # cold_4096 -> gen 96 -> cached_+256 -> gen 96 -> cached_+1536 -> gen 96
            # -> cold_16384 -> gen 96 -> cached_+512 -> gen 96
            sess_a = _fast_cold(4096, f"w{worker_id}_c{cycle}_cold4k")
            steps: list[tuple[str, Any]] = [
                ("cold_4096", lambda m=sess_a: m),
                ("cached_+256", None),
                ("cached_+1536", None),
                ("cold_16384", None),
                ("cached_+512", None),
            ]
            cur_msgs: list[dict[str, Any]] = []
            for step_name, _ in steps:
                if time.perf_counter() >= t_end:
                    break
                if step_name == "cold_4096":
                    cur_msgs = sess_a
                elif step_name == "cached_+256":
                    cur_msgs = _fast_delta(cur_msgs, 256, f"w{worker_id}_c{cycle}_p256", f"Cycle {cycle} 4k ok.")
                elif step_name == "cached_+1536":
                    cur_msgs = _fast_delta(cur_msgs, 1536, f"w{worker_id}_c{cycle}_p1536", f"Cycle {cycle} +256 ok.")
                elif step_name == "cold_16384":
                    cur_msgs = _fast_cold(16384, f"w{worker_id}_c{cycle}_cold16k")
                elif step_name == "cached_+512":
                    cur_msgs = _fast_delta(cur_msgs, 512, f"w{worker_id}_c{cycle}_p512", f"Cycle {cycle} 16k ok.")

                try:
                    res = client.stream_chat(cur_msgs, max_tokens=96, temperature=0.0, ignore_eos=True)
                    rec = {
                        "worker_id": worker_id,
                        "cycle": cycle,
                        "turn_type": step_name,
                        "start_rel_s": round(res["t_send"] - t_start, 3),
                        "end_rel_s": round(res["t_done"] - t_start, 3),
                        "completed_within_window": res["t_done"] <= t_end,
                        "prompt_tokens": res["prompt_tokens"],
                        "cached_tokens": res["cached_tokens"],
                        "new_tokens": res["new_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "ttft_ms": res["ttft_ms"],
                        "total_ms": res["total_ms"],
                        "decode_tok_s": res["decode_tok_s"],
                        "step_dt_max_ms": res["step_dt"]["max_ms"],
                    }
                    with agent_lock:
                        agent_turns.append(rec)
                except Exception as exc:  # noqa: BLE001
                    with agent_lock:
                        agent_errors.append(f"w{worker_id}_c{cycle}_{step_name}: {type(exc).__name__}: {exc}")
                    break

    agent_threads = [
        threading.Thread(target=_agent_worker, args=(wid,), name=f"exp5-agent-w{wid}")
        for wid in (2, 3)
    ]
    for t in agent_threads:
        t.start()

    # Wait until the 120s window expires, then let in-flight agent turns complete cleanly
    rem = t_end - time.perf_counter()
    if rem > 0:
        time.sleep(rem)
    t_window_end = time.perf_counter()
    for t in agent_threads:
        t.join(timeout=120.0)
    bg_2d.stop()

    time.sleep(0.3)
    telem = log_tracker.slice_telemetry(log_start)

    # Analyze W0+W1 strictly inside [t_start, t_window_end]
    win_s = max(t_window_end - t_start, 1e-9)
    d2_dts, d2_per_w_max = bg_2d.same_turn_intervals(t_start, t_window_end, mode="inside")
    d2_step_summary = summarize_intervals(d2_dts)
    d2_rate = bg_2d.window_chunk_rate(t_start, t_window_end)
    tpc_2d = bg_2d.calibrate_tok_per_chunk_fallback() or fallback_tpc
    d2_net_tok_s = bg_2d.estimate_window_tok_s(t_start, t_window_end, tpc_2d) or 0.0
    d2_est_tokens = round(d2_net_tok_s * win_s, 1)

    # Agent stats (both strictly completed within 120s and all started before t_end)
    in_win_turns = [t for t in agent_turns if t["completed_within_window"]]
    eff_all_wall = max([win_s] + [t["end_rel_s"] for t in agent_turns]) if agent_turns else win_s
    agent_pf_new_in = sum(t["new_tokens"] for t in in_win_turns)
    agent_pf_new_all = sum(t["new_tokens"] for t in agent_turns)
    agent_dec_in = sum(t["completion_tokens"] for t in in_win_turns)
    agent_dec_all = sum(t["completion_tokens"] for t in agent_turns)

    agg_pf_tok_s_in = round(agent_pf_new_in / win_s, 1)
    agg_dec_tok_s_in = round((d2_est_tokens + agent_dec_in) / win_s, 1)
    agg_pf_tok_s_all = round(agent_pf_new_all / eff_all_wall, 1)
    agg_dec_tok_s_all = round((d2_est_tokens + agent_dec_all) / eff_all_wall, 1)

    by_type: dict[str, Any] = {}
    for ttype in ("cold_4096", "cached_+256", "cached_+1536", "cold_16384", "cached_+512"):
        sub = [t for t in agent_turns if t["turn_type"] == ttype]
        ttfts = [t["ttft_ms"] for t in sub if t["ttft_ms"] is not None]
        cached_vals = [t["cached_tokens"] for t in sub]
        new_vals = [t["new_tokens"] for t in sub]
        by_type[ttype] = {
            "count_all": len(sub),
            "count_in_window": sum(1 for t in sub if t["completed_within_window"]),
            "ttft_ms": summarize_scalars(ttfts),
            "mean_cached_tokens": round(statistics.mean(cached_vals), 1) if cached_vals else None,
            "mean_new_tokens": round(statistics.mean(new_vals), 1) if new_vals else None,
        }

    print(
        f"  Exp-5 ({duration_s:.0f}s): W0+W1 net={d2_net_tok_s:.1f} tok/s  "
        f"step_dt p50={d2_step_summary['p50_ms']}ms p90={d2_step_summary['p90_ms']}ms "
        f"p95={d2_step_summary['p95_ms']}ms p99={d2_step_summary['p99_ms']}ms max={d2_step_summary['max_ms']}ms | "
        f"freezes >200ms={d2_step_summary['gt_200ms']} ({d2_step_summary['freeze_time_gt_200ms_pct']}%) "
        f">500ms={d2_step_summary['gt_500ms']} >1000ms={d2_step_summary['gt_1000ms']} >2000ms={d2_step_summary['gt_2000ms']}",
        flush=True,
    )
    print(
        f"  Exp-5 agents: turns_in_120s={len(in_win_turns)} (total_started={len(agent_turns)})  "
        f"agg_pf_tok_s={agg_pf_tok_s_in}  agg_dec_tok_s={agg_dec_tok_s_in}  "
        f"elastic_releases={telem.get('elastic_release_count', 0)} ({telem.get('elastic_total_release_ms', 0)}ms)",
        flush=True,
    )
    for ttype, st in by_type.items():
        tsum = st["ttft_ms"]
        print(
            f"    {ttype:13s}: n={st['count_all']:2d} (in120s={st['count_in_window']:2d}) "
            f"TTFT p50={tsum['p50']}ms p90={tsum['p90']}ms max={tsum['max']}ms  "
            f"mean_new={st['mean_new_tokens']} mean_cached={st['mean_cached_tokens']}",
            flush=True,
        )

    return {
        "duration_s": round(win_s, 3),
        "decode_2d": {
            "w0_w1_net_tok_s": d2_net_tok_s,
            "w0_w1_est_tokens": d2_est_tokens,
            "w0_w1_chunks_per_s": d2_rate["chunks_per_s"],
            "w0_w1_per_worker_chunks": d2_rate["per_worker_chunks"],
            "w0_w1_mean_tok_per_chunk": round(tpc_2d, 3),
            "w0_w1_per_worker_max_stall_ms": [round(x, 2) for x in d2_per_w_max],
            "w0_w1_step_dt": d2_step_summary,
            "w0_w1_completed_turns": [
                {k: v for k, v in t.items() if k != "content_preview"}
                for w_turns in bg_2d.turns for t in w_turns if not t.get("aborted")
            ],
            "errors": bg_2d.errors,
        },
        "agents_2p": {
            "agent_turns_in_window": len(in_win_turns),
            "agent_turns_total_started": len(agent_turns),
            "agg_pf_tok_s_in_window": agg_pf_tok_s_in,
            "agg_dec_tok_s_in_window": agg_dec_tok_s_in,
            "agg_pf_tok_s_all": agg_pf_tok_s_all,
            "agg_dec_tok_s_all": agg_dec_tok_s_all,
            "by_turn_type": by_type,
            "turns": agent_turns,
            "errors": agent_errors,
        },
        "server_telemetry": telem,
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XTier c=4 rolling PD interference diagnostic benchmark")
    p.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=18190, help="Server port (default: 18190)")
    p.add_argument("--model", default="DeepSeek-V4.1-Flash", help="Served model name")
    p.add_argument("--server-log", default="", help="Path to server log for byte-offset telemetry slicing")
    p.add_argument("--out", required=True, help="Output JSON report path")
    p.add_argument(
        "--experiments",
        default="c1,exp0,exp0b,exp12,exp3a,exp3b,exp4,exp5",
        help="Comma-separated subset of experiments to run",
    )
    p.add_argument("--exp5-duration", type=float, default=120.0, help="Exp-5 duration in seconds (default: 120)")
    p.add_argument("--c1-buckets", default="", help="Optional comma-separated token buckets for c=1 cold prefill")
    p.add_argument("--exp12-buckets", default="", help="Optional comma-separated token buckets for Exp-1/2")
    p.add_argument("--exp3a-deltas", default="", help="Optional comma-separated delta tokens for Exp-3A")
    p.add_argument("--exp4-buckets", default="", help="Optional comma-separated token buckets for Exp-4")
    p.add_argument("--max-chunk", type=int, default=0, help="Optional server max prefill chunk size (e.g. 49152 or 65536)")
    p.add_argument("--exp0b-shared-prefix", action="store_true", help="Use one shared 32K cached prefix for all 8 Exp-0b bursts (for SWA pools < 256K)")
    p.add_argument("--corpus-dirs", default="", help="Optional comma-separated extra corpus directories")
    p.add_argument("--nvme-devs", default="", help="Optional comma-separated block devices (e.g. nvme7n1,nvme4n1)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    wanted = [x.strip().lower() for x in args.experiments.split(",") if x.strip()]
    nvme_devs = [x.strip() for x in args.nvme_devs.split(",") if x.strip()]
    extra_dirs = [x.strip() for x in args.corpus_dirs.split(",") if x.strip()]

    t_suite_start = time.time()
    mem_before = read_meminfo()
    nvme_before = read_nvme_stats(nvme_devs)

    print(
        f"[c4_pd_bench] host={args.host} port={args.port} model={args.model} "
        f"experiments={wanted} nvme_devs={nvme_devs}",
        flush=True,
    )
    corpus = UniqueCorpus(extra_dirs=extra_dirs)
    print(f"[c4_pd_bench] loaded unique corpus: {corpus.total_chars:,} chars", flush=True)

    client = BenchClient(args.host, args.port, args.model)
    log_tracker = ServerLogTracker(args.server_log or None)
    suite_log_start = log_tracker.offset()

    report: dict[str, Any] = {
        "meta": {
            "host": args.host,
            "port": args.port,
            "model": args.model,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "experiments_requested": wanted,
            "corpus_total_chars": corpus.total_chars,
            "server_log_tracked": bool(args.server_log),
            "nvme_devs": nvme_devs,
        },
        "host_telemetry": {
            "meminfo_before": mem_before,
            "nvme_before": nvme_before,
        },
        "experiments": {},
    }

    # Reference tok/chunk from Exp-0 for accurate sub-window tok/s estimates
    fallback_tpc = 5.0

    def _save_partial() -> None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    def _parse_ints(raw: str) -> list[int] | None:
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
        return vals or None

    c1_buckets = _parse_ints(args.c1_buckets)
    exp12_buckets = _parse_ints(args.exp12_buckets)
    exp3a_deltas = _parse_ints(args.exp3a_deltas)
    exp4_buckets = _parse_ints(args.exp4_buckets)

    if "c1" in wanted:
        report["experiments"]["c1_cold_prefill"] = run_c1_cold_prefill(
            client, corpus, log_tracker, buckets=c1_buckets, max_chunk=args.max_chunk
        )
        _save_partial()

    if "exp0" in wanted:
        exp0 = run_exp0_pure_c4_decode(client, log_tracker)
        report["experiments"]["exp0_pure_c4_decode"] = exp0
        if exp0.get("mean_tok_per_chunk"):
            fallback_tpc = float(exp0["mean_tok_per_chunk"])
        _save_partial()

    if "exp0b" in wanted:
        report["experiments"]["exp0b_d_blocks_p_burst"] = run_exp0b_d_blocks_p_burst(
            client, corpus, log_tracker, fallback_tpc, shared_prefix=args.exp0b_shared_prefix
        )
        _save_partial()

    if "exp12" in wanted:
        report["experiments"]["exp1_2_3d1p_small_medium"] = run_exp1_2_3d1p_small_medium(
            client, corpus, log_tracker, fallback_tpc, buckets=exp12_buckets, max_chunk=args.max_chunk
        )
        _save_partial()

    if "exp3a" in wanted:
        report["experiments"]["exp3a_3d1p_cached_extend"] = run_exp3a_3d1p_cached_extend(
            client, corpus, log_tracker, fallback_tpc, deltas=exp3a_deltas
        )
        _save_partial()

    if "exp3b" in wanted:
        report["experiments"]["exp3b_c4_64k_multiturn"] = run_exp3b_c4_64k_multiturn(
            client, corpus, log_tracker
        )
        _save_partial()

    if "exp4" in wanted:
        report["experiments"]["exp4_3d1p_large_chunk"] = run_exp4_3d1p_large_chunk(
            client, corpus, log_tracker, fallback_tpc, buckets=exp4_buckets, max_chunk=args.max_chunk
        )
        _save_partial()

    if "exp5" in wanted:
        report["experiments"]["exp5_2d2p_rolling_agent"] = run_exp5_2d2p_rolling_agent(
            client, corpus, log_tracker, args.exp5_duration, fallback_tpc
        )
        _save_partial()

    mem_after = read_meminfo()
    nvme_after = read_nvme_stats(nvme_devs)
    nvme_delta = diff_nvme_stats(nvme_before, nvme_after)
    swap_delta_kb = mem_after.get("SwapUsed_kB", 0) - mem_before.get("SwapUsed_kB", 0)

    report["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    report["meta"]["total_wall_s"] = round(time.time() - t_suite_start, 2)
    report["meta"]["corpus_chars_consumed"] = corpus._cursor
    report["host_telemetry"].update({
        "meminfo_after": mem_after,
        "swap_used_delta_kB": swap_delta_kb,
        "swap_delta_zero": swap_delta_kb == 0,
        "nvme_after": nvme_after,
        "nvme_delta": nvme_delta,
        "nvme_writes_all_zero": all(v.get("sectors_written_delta", -1) == 0 for v in nvme_delta.values()),
    })
    report["suite_server_telemetry"] = log_tracker.slice_telemetry(suite_log_start)
    _save_partial()

    print(
        f"\n[c4_pd_bench] DONE in {report['meta']['total_wall_s']:.1f}s -> {args.out}\n"
        f"  SwapUsed delta = {swap_delta_kb} kB  |  NVMe write sectors delta = "
        f"{ {k: v.get('sectors_written_delta') for k, v in nvme_delta.items()} }",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
