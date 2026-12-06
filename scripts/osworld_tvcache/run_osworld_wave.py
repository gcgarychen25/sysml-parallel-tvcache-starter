#!/usr/bin/env python3
"""OSWorld wave: 8 Impress × k=5 in ONE wave per mode (none/seq/designA).

Maximizes hardware: 40 concurrent Harbor desktops + 1×A100 max-num-seqs=64.
Metric: Harbor session.step backend EXECUTE only (inflight=reuse for Design A).
Does not edit the poster — writes copy-paste JSON under .local-smoke/.

Example:
  PYTHONPATH=vendor/g1_runtime:vendor/cua-lite:. \\
    python scripts/osworld_tvcache/run_osworld_wave.py --mode all --k 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_LIST = ROOT / "configs" / "osworld-designA-favored-8.txt"


def _ensure_path() -> None:
    for p in (ROOT / "vendor" / "g1_runtime", ROOT / "vendor" / "cua-lite", ROOT):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def load_tasks(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise SystemExit(f"Bad task line (need app\\tid): {line!r}")
        app, tid = parts[0].strip(), parts[1].strip()
        label = parts[2].strip() if len(parts) > 2 else tid
        rows.append((app, tid, label))
    if not rows:
        raise SystemExit(f"No tasks in {path}")
    return rows


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


async def _run_mode_wave(
    *,
    mode: str,
    k: int,
    tasks: list[tuple[str, str, str]],
    out_dir: Path,
    pool_urls: list[str],
    auth_token: str,
    cua_lite_path: Path,
    model_base_url: str,
    model_id: str,
    processor_path: str | None,
    lora_path: str | None,
    max_steps: int,
    status_path: Path,
) -> dict[str, Any]:
    from g1.runtime.rollouts.harbor_client import HarborPoolClient
    from g1.runtime.rollouts.runner import HarborRolloutRunner
    from parallel_tvcache.cua.caching_pool import CachingHarborPoolClient
    from parallel_tvcache.cua.tvcache_session import StepTimingStats
    from transformers import AutoProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = StepTimingStats()
    store: dict = {}
    lock = asyncio.Lock()
    ca = os.environ.get("SYSML_OSWORLD_POOL_CA") or None
    raw_pool = HarborPoolClient(pool_urls=pool_urls, auth_token=auth_token, ca_cert_path=ca)
    pool = CachingHarborPoolClient(
        raw_pool,
        mode=mode,
        shared_store=store,
        store_lock=lock,
        stats=stats,
        rollout_id_prefix=f"{mode}-",
    )
    processor = AutoProcessor.from_pretrained(processor_path or model_id, trust_remote_code=True)
    server_cfg = {
        "url": model_base_url.rstrip("/"),
        "temperature": float(os.environ.get("SYSML_OSWORLD_TEMPERATURE", "0.0")),
        "max_new_tokens": int(os.environ.get("SYSML_OSWORLD_MAX_TOKENS", "1024")),
        "credential_env": "OPENAI_API_KEY",
        "request_timeout_seconds": float(os.environ.get("SYSML_OSWORLD_MODEL_TIMEOUT", "180")),
    }
    if lora_path:
        server_cfg["lora_path"] = lora_path

    runner = HarborRolloutRunner(
        pool_client=pool,
        processor=processor,
        cua_lite_path=cua_lite_path,
        server_base_config=server_cfg,
        agent_config={
            "model_id": model_id,
            "enable_thinking": os.environ.get("SYSML_OSWORLD_THINKING", "1")
            not in {"0", "false", "False"},
            "history_n": int(os.environ.get("SYSML_OSWORLD_HISTORY_N", "30")),
            "image_max": 1,
            "fold_size": 1,
        },
        env_config={
            "screen_width": 1920,
            "screen_height": 1080,
            "max_steps": max_steps,
            "post_action_delay": float(os.environ.get("SYSML_OSWORLD_POST_ACTION_DELAY", "0.5")),
            "loop_detect_n": 5,
        },
    )

    run_id = f"sysml-osworld-{mode}-{uuid.uuid4().hex[:8]}"
    n_total = len(tasks) * k
    done = {"n": 0}
    t0 = time.perf_counter()

    async def one(app: str, tid: str, seed: int):
        ep_dir = out_dir / tid / f"seed{seed}"
        try:
            ep = await runner.run_episode(
                run_id=run_id,
                application=app,
                task_id=tid,
                split="sysml-osworld",
                seed=seed,
                policy_version=0,
                lora_path=lora_path,
                output_dir=ep_dir,
                return_logprob=False,
            )
            return tid, seed, ep
        finally:
            done["n"] += 1
            elapsed = time.perf_counter() - t0
            snap = stats.summary()
            _write_status(
                status_path,
                {
                    "phase": f"mode={mode}",
                    "run_id": run_id,
                    "done_episodes": done["n"],
                    "total_episodes": n_total,
                    "elapsed_s": round(elapsed, 1),
                    "episodes_per_min": round(done["n"] / max(elapsed / 60.0, 1e-6), 2),
                    "tvcache_so_far": {
                        "n_steps": snap.get("n_steps"),
                        "n_reuse": snap.get("n_reuse"),
                        "per_call_hit_rate": snap.get("per_call_hit_rate"),
                        "tool_wait_saved_rate": snap.get("tool_wait_saved_rate"),
                        "backend_rpc_seconds_total": snap.get("backend_rpc_seconds_total"),
                    },
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )

    jobs = [one(app, tid, seed) for app, tid, _ in tasks for seed in range(k)]
    print(
        f"=== mode={mode} wave: {len(tasks)} tasks × k={k} = {n_total} concurrent ===",
        flush=True,
    )
    results = await asyncio.gather(*jobs, return_exceptions=True)
    wall = time.perf_counter() - t0

    by_task: dict[str, dict[str, Any]] = {}
    for item in results:
        if isinstance(item, BaseException):
            print(f"EPISODE_ERROR {item!r}", flush=True)
            continue
        tid, seed, ep = item
        slot = by_task.setdefault(
            tid,
            {"seeds": [], "statuses": [], "rewards": []},
        )
        slot["seeds"].append(seed)
        slot["statuses"].append(ep.status)
        slot["rewards"].append(ep.reward)

    stats.write_jsonl(out_dir / "step-rpc-metrics.jsonl")
    summary = stats.summary()
    summary.update(
        {
            "mode": mode,
            "k": k,
            "n_tasks": len(tasks),
            "n_episodes": n_total,
            "run_id": run_id,
            "wave_wall_seconds_includes_model": round(wall, 3),
            "tasks": [
                {
                    "application": app,
                    "task_id": tid,
                    "label": label,
                    **by_task.get(tid, {}),
                }
                for app, tid, label in tasks
            ],
            "excluded_from_tvcache_metric": [
                "vm_boot",
                "docker_image_build",
                "qcow2_download",
                "create_session_reset",
                "verify",
                "model_generation_time",
            ],
            "primary_metric": "tool_wait_saved_rate over Harbor step RPC only",
            "benchmark": "OSWorld",
            "poster_table": "Table 2 OSWorld",
        }
    )
    (out_dir / "tvcache-step-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _compare(none: dict, other: dict, other_name: str) -> dict[str, Any]:
    n_rpc = none.get("backend_rpc_seconds_total", none.get("step_rpc_seconds_total", 0.0))
    o_rpc = other.get("backend_rpc_seconds_total", other.get("step_rpc_seconds_total", 0.0))
    return {
        "benchmark": "OSWorld",
        "poster_table": "Table 2 OSWorld",
        "n_tasks": none.get("n_tasks"),
        "k": none.get("k"),
        "n_episodes": none.get("n_episodes"),
        f"none_backend_rpc_seconds_total": n_rpc,
        f"{other_name}_backend_rpc_seconds_total": o_rpc,
        f"{other_name}_n_hits": other.get("n_hits"),
        f"{other_name}_n_inflights": other.get("n_inflights"),
        f"{other_name}_n_misses": other.get("n_misses"),
        f"{other_name}_per_call_hit_rate": other.get("per_call_hit_rate"),
        f"{other_name}_tool_wait_saved_seconds": other.get("tool_wait_saved_seconds"),
        f"{other_name}_tool_wait_saved_rate": other.get("tool_wait_saved_rate"),
        f"backend_rpc_delta_none_minus_{other_name}": round(n_rpc - o_rpc, 6),
        "metric_scope": "Harbor step backend EXECUTE; inflight=reuse for Design A",
        "copy_paste_hint": (
            f"none hit=0; {other_name} hit_rate="
            f"{other.get('per_call_hit_rate')}; "
            f"tool_wait_saved_rate={other.get('tool_wait_saved_rate')}"
        ),
    }


async def main_async(args: argparse.Namespace) -> int:
    _ensure_path()
    tasks = load_tasks(Path(args.task_list))
    pool_url = args.pool_url or os.environ.get("SYSML_OSWORLD_POOL_URL", "")
    token = (
        args.auth_token
        or os.environ.get("G1_POOL_AUTH_TOKEN")
        or os.environ.get("SYSML_OSWORLD_POOL_TOKEN", "")
    )
    model_url = args.model_base_url or os.environ.get("SYSML_MODEL_BASE_URL", "")
    if not pool_url or not token or not model_url:
        raise SystemExit("Need pool URL, auth token, and model base URL (env or flags)")

    cua_lite = Path(args.cua_lite_path or (ROOT / "vendor" / "cua-lite"))
    cua_root = cua_lite if (cua_lite / "lite").is_dir() else (
        cua_lite.parent if cua_lite.name == "lite" else cua_lite
    )
    out_root = Path(
        args.out_dir or (ROOT / ".local-smoke" / "osworld-tvcache" / "wave")
    )
    status_path = out_root / "live-status.json"

    if args.mode == "all":
        modes = ["none", "sequential", "designA"]
    else:
        modes = [args.mode]

    results: dict[str, dict] = {}
    for mode in modes:
        results[mode] = await _run_mode_wave(
            mode=mode,
            k=args.k,
            tasks=tasks,
            out_dir=out_root / mode,
            pool_urls=[pool_url],
            auth_token=token,
            cua_lite_path=cua_root,
            model_base_url=model_url,
            model_id=args.model_id,
            processor_path=args.processor_path,
            lora_path=args.lora_path,
            max_steps=args.max_steps,
            status_path=status_path,
        )
        print(json.dumps(results[mode], indent=2)[:4000], flush=True)

    poster: dict[str, Any] = {
        "benchmark": "OSWorld",
        "label": "OSWorld",
        "n_tasks": len(tasks),
        "k": args.k,
        "concurrency": len(tasks) * args.k,
        "task_ids": [t[1] for t in tasks],
        "modes": {},
    }
    for m, s in results.items():
        poster["modes"][m] = {
            "per_call_hit_rate": s.get("per_call_hit_rate"),
            "tool_wait_saved_rate": s.get("tool_wait_saved_rate"),
            "tool_wait_saved_seconds": s.get("tool_wait_saved_seconds"),
            "backend_rpc_seconds_total": s.get("backend_rpc_seconds_total"),
            "n_reuse": s.get("n_reuse"),
            "n_steps": s.get("n_steps"),
            "wave_wall_seconds": s.get("wave_wall_seconds_includes_model"),
        }

    if "none" in results and "sequential" in results:
        c = _compare(results["none"], results["sequential"], "sequential")
        (out_root / "compare-none-vs-sequential.json").write_text(json.dumps(c, indent=2) + "\n")
        poster["compare_sequential"] = c
    if "none" in results and "designA" in results:
        c = _compare(results["none"], results["designA"], "designA")
        (out_root / "compare-none-vs-designA.json").write_text(json.dumps(c, indent=2) + "\n")
        poster["compare_designA"] = c

    (out_root / "poster-osworld-copy-paste.json").write_text(json.dumps(poster, indent=2) + "\n")
    # Human-friendly one-pager
    lines = [
        "# OSWorld — copy-paste for poster Table 2",
        f"tasks={len(tasks)}  k={args.k}  concurrent={len(tasks)*args.k}",
        "",
    ]
    for m, block in poster["modes"].items():
        lines.append(
            f"{m}: hit_rate={block['per_call_hit_rate']}  "
            f"tool_wait_saved_rate={block['tool_wait_saved_rate']}  "
            f"backend_rpc_s={block['backend_rpc_seconds_total']}  "
            f"wall_s={block['wave_wall_seconds']}"
        )
    lines.append("")
    lines.append(f"Artifacts: {out_root}")
    (out_root / "POSTER_COPY_PASTE.md").write_text("\n".join(lines) + "\n")
    print("=== POSTER COPY-PASTE ===", flush=True)
    print("\n".join(lines), flush=True)
    _write_status(status_path, {"phase": "DONE", "out_root": str(out_root), **poster["modes"]})
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["none", "sequential", "designA", "all"],
        default="all",
    )
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--task-list", default=str(DEFAULT_TASK_LIST))
    p.add_argument("--out-dir", default="")
    p.add_argument("--pool-url", default="")
    p.add_argument("--auth-token", default="")
    p.add_argument("--model-base-url", default="")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--processor-path", default="")
    p.add_argument("--lora-path", default="")
    p.add_argument("--cua-lite-path", default="")
    p.add_argument("--max-steps", type=int, default=30)
    args = p.parse_args()
    args.processor_path = args.processor_path or None
    args.lora_path = args.lora_path or None
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
