"""Parallel multi-tool-call lookup/store on top of TVCache (sibling nodes)."""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Dict, List, Optional, Tuple

from terminal_bench_grpo.tool_call import R2EToolCall
from tvclient import TvcacheToolExecutor

# Cross-rollout in-flight dedupe: (task_id, prefix_hash, call_serialize) -> Future
_SINGLEFLIGHT: Dict[Tuple[str, str, str], asyncio.Future] = {}
_SF_LOCK = asyncio.Lock()


def _split_tool_wait(executor: TvcacheToolExecutor, wall_ms: float) -> Tuple[float, float]:
    """Separate a fresh sandbox /start from tool wait.

    ``TvcacheToolExecutor.last_warmup_ms`` is the /start inside this lookup.
    Hits and fork-bank hand-outs leave it at zero.
    """
    warmup_ms = float(getattr(executor, "last_warmup_ms", 0.0) or 0.0)
    return max(0.0, wall_ms - warmup_ms), warmup_ms


def _prefix_hash(stateful: List[R2EToolCall]) -> str:
    h = hashlib.sha1()
    for c in stateful:
        h.update(c.serialize().encode())
        h.update(b"|")
    return h.hexdigest()


async def _singleflight(key: Tuple[str, str, str], coro_factory):
    async with _SF_LOCK:
        fut = _SINGLEFLIGHT.get(key)
        if fut is None:
            fut = asyncio.get_running_loop().create_future()
            _SINGLEFLIGHT[key] = fut
            owner = True
        else:
            owner = False
    if not owner:
        t0 = time.perf_counter()
        value, meta = await asyncio.shield(fut)
        dt = (time.perf_counter() - t0) * 1000
        leader_tool_ms = float(meta.get("tool_ms", 0.0))
        leader_source = meta.get("source") or ("hit" if meta.get("cache_hit") else "miss")
        avoided_ms = leader_tool_ms if leader_source == "miss" else 0.0
        return value, {
            **meta,
            "cache_hit": True,
            "coalesced": True,
            "latency_ms": dt,
            "tool_ms": dt,
            "warmup_ms": 0.0,
            "leader_tool_ms": leader_tool_ms,
            "leader_source": leader_source,
            "avoided_tool_ms": avoided_ms,
        }
    try:
        value = await coro_factory()
        if not fut.done():
            fut.set_result(value)
        return value
    except Exception as e:  # noqa: BLE001
        if not fut.done():
            fut.set_exception(e)
        raise
    finally:
        async with _SF_LOCK:
            _SINGLEFLIGHT.pop(key, None)


async def _exec_one(
    executor: TvcacheToolExecutor,
    prefix: List[R2EToolCall],
    call: R2EToolCall,
    sandbox_lock: asyncio.Lock,
) -> Tuple[str, dict]:
    task_id = executor.task_name
    key = (task_id, _prefix_hash(prefix), call.serialize())

    async def _do():
        t0 = time.perf_counter()
        # Serialize sandbox use on this rollout; cache hits still benefit from
        # TVCache and cross-rollout singleflight.
        async with sandbox_lock:
            before = executor.total_executions
            value = await executor.lookup_or_execute(list(prefix) + [call])
            hit = executor.total_executions == before
        wall_ms = (time.perf_counter() - t0) * 1000
        tool_ms, warmup_ms = _split_tool_wait(executor, wall_ms)
        return value, {
            "cache_hit": hit,
            "latency_ms": tool_ms,
            "tool_ms": tool_ms,
            "warmup_ms": warmup_ms,
            "call_id": call.call_id,
        }

    return await _singleflight(key, _do)


async def lookup_or_execute_batch(
    executor: TvcacheToolExecutor,
    history: List[R2EToolCall],
    calls: List[R2EToolCall],
    sandbox_lock: Optional[asyncio.Lock] = None,
) -> List[Tuple[R2EToolCall, str, dict]]:
    """Sibling-node batch: readonly in parallel (locked exec), mutators sequential.

    Each call is keyed as path = serialize(stateful_prefix) + serialize(call),
    so partial hits work and call order is restored for the LLM.
    """
    lock = sandbox_lock or asyncio.Lock()
    stateful = [c for c in history if c.will_mutate_state()]

    readonly = [(i, c) for i, c in enumerate(calls) if not c.will_mutate_state()]
    mutating = [(i, c) for i, c in enumerate(calls) if c.will_mutate_state()]
    results: Dict[int, Tuple[str, dict]] = {}

    if readonly:
        outs = await asyncio.gather(
            *[_exec_one(executor, stateful, c, lock) for _, c in readonly]
        )
        for (i, _), out in zip(readonly, outs):
            results[i] = out

    prefix = list(stateful)
    for i, call in mutating:
        results[i] = await _exec_one(executor, prefix, call, lock)
        prefix.append(call)

    return [(call, results[i][0], results[i][1]) for i, call in enumerate(calls)]


async def execute_batch_nocache(
    sandbox,
    calls: List[R2EToolCall],
) -> List[Tuple[R2EToolCall, str, dict]]:
    """Direct sandbox execution with no TVCache lookup/insert (baseline)."""
    out: List[Tuple[R2EToolCall, str, dict]] = []
    for call in calls:
        t0 = time.perf_counter()
        value = await sandbox.execute(call)
        dt = (time.perf_counter() - t0) * 1000
        out.append(
            (
                call,
                value,
                {
                    "cache_hit": False,
                    "latency_ms": dt,
                    "tool_ms": dt,
                    "warmup_ms": 0.0,
                    "call_id": call.call_id,
                },
            )
        )
    return out
