#!/usr/bin/env python3
"""Pass@5 OSWorld Impress timing: none / sequential / Design A (step-RPC only).

Isolated from scripts/run_harbor_wave.sh / TMax Pi path.
Requires vendored G1 runtime + CUA-Lite on PYTHONPATH and a live Harbor pool + model.

Modes:
  none | sequential | designA | both (=none+sequential) | designA-pair (=none+designA)

Example:
  export PYTHONPATH="$ROOT/vendor/g1_runtime:$ROOT/vendor/cua-lite:$ROOT:$PYTHONPATH"
  python scripts/osworld_tvcache/run_pass5_impress.py --mode designA-pair --k 5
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

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK = "2cd43775-7085-45d8-89fa-9e35c0a915cf"
DEFAULT_APP = "libreoffice_impress"


def _ensure_path() -> None:
    for p in (ROOT / "vendor" / "g1_runtime", ROOT / "vendor" / "cua-lite", ROOT):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


async def _run_mode(
    *,
    mode: str,
    k: int,
    application: str,
    task_id: str,
    out_dir: Path,
    pool_urls: list[str],
    auth_token: str,
    cua_lite_path: Path,
    model_base_url: str,
    model_id: str,
    processor_path: str | None,
    lora_path: str | None,
    max_steps: int,
) -> dict:
    from g1.runtime.rollouts.harbor_client import HarborPoolClient
    from g1.runtime.rollouts.runner import HarborRolloutRunner
    from parallel_tvcache.cua.caching_pool import CachingHarborPoolClient
    from parallel_tvcache.cua.tvcache_session import StepTimingStats

    try:
        from transformers import AutoProcessor
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("transformers required for CUA processor") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = StepTimingStats()
    store: dict = {}
    lock = asyncio.Lock()

    ca = os.environ.get("SYSML_OSWORLD_POOL_CA") or None
    raw_pool = HarborPoolClient(pool_urls=pool_urls, auth_token=auth_token, ca_cert_path=ca)
    pool = CachingHarborPoolClient(
        raw_pool, mode=mode, shared_store=store, store_lock=lock, stats=stats, rollout_id_prefix=f"{mode}-"
    )

    proc_src = processor_path or model_id
    processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)

    # SGLangClient (vendored G1) calls ``{url}/generate`` — match G1 Stage-1 serve.
    server_cfg = {
        "url": model_base_url.rstrip("/"),
        "temperature": float(os.environ.get("SYSML_OSWORLD_TEMPERATURE", "0.0")),
        "max_new_tokens": int(os.environ.get("SYSML_OSWORLD_MAX_TOKENS", "1024")),
        "credential_env": "OPENAI_API_KEY",
        "request_timeout_seconds": float(os.environ.get("SYSML_OSWORLD_MODEL_TIMEOUT", "180")),
    }
    if lora_path:
        server_cfg["lora_path"] = lora_path
    _ = model_id  # CUA agent model_id passed separately below

    runner = HarborRolloutRunner(
        pool_client=pool,
        processor=processor,
        cua_lite_path=cua_lite_path,
        server_base_config=server_cfg,
        agent_config={
            "model_id": model_id,
            "enable_thinking": os.environ.get("SYSML_OSWORLD_THINKING", "1") not in {"0", "false", "False"},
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
    t_wall0 = time.perf_counter()

    async def one(seed: int):
        ep_dir = out_dir / f"seed{seed}"
        return await runner.run_episode(
            run_id=run_id,
            application=application,
            task_id=task_id,
            split="sysml-tvcache",
            seed=seed,
            policy_version=0,
            lora_path=lora_path,
            output_dir=ep_dir,
            return_logprob=False,
        )

    episodes = await asyncio.gather(*[one(i) for i in range(k)])
    wall = time.perf_counter() - t_wall0

    stats.write_jsonl(out_dir / "step-rpc-metrics.jsonl")
    summary = stats.summary()
    summary.update(
        {
            "mode": mode,
            "k": k,
            "application": application,
            "task_id": task_id,
            "run_id": run_id,
            "pass5_wall_seconds_includes_model": round(wall, 3),
            "episode_statuses": [e.status for e in episodes],
            "episode_rewards": [e.reward for e in episodes],
            "excluded_from_tvcache_metric": [
                "vm_boot",
                "docker_image_build",
                "qcow2_download",
                "create_session_reset",
                "verify",
                "model_generation_time",
            ],
            "primary_metric": "tool_wait_saved_rate over Harbor step RPC only",
        }
    )
    (out_dir / "tvcache-step-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


async def main_async(args: argparse.Namespace) -> int:
    _ensure_path()
    pool_url = args.pool_url or os.environ.get("SYSML_OSWORLD_POOL_URL", "")
    if not pool_url:
        raise SystemExit("Set --pool-url or SYSML_OSWORLD_POOL_URL")
    token = args.auth_token or os.environ.get("G1_POOL_AUTH_TOKEN") or os.environ.get("SYSML_OSWORLD_POOL_TOKEN", "")
    if not token:
        raise SystemExit("Set --auth-token or G1_POOL_AUTH_TOKEN")
    model_url = args.model_base_url or os.environ.get("SYSML_MODEL_BASE_URL", "")
    if not model_url:
        raise SystemExit("Set --model-base-url or SYSML_MODEL_BASE_URL (Qwen3.5-4B+LoRA /generate router)")

    cua_lite = Path(args.cua_lite_path or (ROOT / "vendor" / "cua-lite"))
    if not (cua_lite / "lite").is_dir() and not (cua_lite / "agents").is_dir():
        # allow cua-lite root that already is the lite package parent
        pass
    if (cua_lite / "lite").is_dir():
        cua_root = cua_lite
    else:
        cua_root = cua_lite.parent if cua_lite.name == "lite" else cua_lite

    out_root = Path(args.out_dir or (ROOT / ".local-smoke" / "osworld-tvcache" / "pass5"))
    if args.mode == "both":
        modes = ["none", "sequential"]
    elif args.mode == "designA-pair":
        modes = ["none", "designA"]
    else:
        modes = [args.mode]
    results = {}
    for mode in modes:
        print(f"=== mode={mode} k={args.k} ===", flush=True)
        results[mode] = await _run_mode(
            mode=mode,
            k=args.k,
            application=args.application,
            task_id=args.task_id,
            out_dir=out_root / mode,
            pool_urls=[pool_url],
            auth_token=token,
            cua_lite_path=cua_root,
            model_base_url=model_url,
            model_id=args.model_id,
            processor_path=args.processor_path,
            lora_path=args.lora_path,
            max_steps=args.max_steps,
        )
        print(json.dumps(results[mode], indent=2), flush=True)

    if "none" in results and "sequential" in results:
        n, s = results["none"], results["sequential"]
        compare = {
            "task_id": args.task_id,
            "k": args.k,
            "none_backend_rpc_seconds_total": n.get("backend_rpc_seconds_total", n["step_rpc_seconds_total"]),
            "sequential_backend_rpc_seconds_total": s.get(
                "backend_rpc_seconds_total", s["step_rpc_seconds_total"]
            ),
            "sequential_tool_wait_saved_seconds": s["tool_wait_saved_seconds"],
            "sequential_tool_wait_saved_rate": s["tool_wait_saved_rate"],
            "sequential_per_call_hit_rate": s["per_call_hit_rate"],
            "metric_scope": "Harbor step backend EXECUTE after ready only",
        }
        (out_root / "compare-none-vs-sequential.json").write_text(json.dumps(compare, indent=2) + "\n")
        print("=== compare none vs sequential ===", flush=True)
        print(json.dumps(compare, indent=2), flush=True)

    if "none" in results and "designA" in results:
        n, a = results["none"], results["designA"]
        compare_a = {
            "task_id": args.task_id,
            "k": args.k,
            "design": "A",
            "none_backend_rpc_seconds_total": n.get(
                "backend_rpc_seconds_total", n["step_rpc_seconds_total"]
            ),
            "designA_backend_rpc_seconds_total": a["backend_rpc_seconds_total"],
            "designA_n_hits": a.get("n_hits"),
            "designA_n_inflights": a.get("n_inflights"),
            "designA_n_misses": a.get("n_misses"),
            "designA_per_call_hit_rate": a["per_call_hit_rate"],
            "designA_tool_wait_saved_seconds": a["tool_wait_saved_seconds"],
            "designA_tool_wait_saved_rate": a["tool_wait_saved_rate"],
            "backend_rpc_delta_none_minus_designA": round(
                n.get("backend_rpc_seconds_total", n["step_rpc_seconds_total"])
                - a["backend_rpc_seconds_total"],
                6,
            ),
            "metric_scope": "Harbor step backend EXECUTE; inflight=reuse (Design A)",
        }
        (out_root / "compare-none-vs-designA.json").write_text(json.dumps(compare_a, indent=2) + "\n")
        print("=== compare none vs designA ===", flush=True)
        print(json.dumps(compare_a, indent=2), flush=True)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["none", "sequential", "designA", "both", "designA-pair"],
        default="designA-pair",
    )
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--application", default=DEFAULT_APP)
    p.add_argument("--task-id", default=DEFAULT_TASK)
    p.add_argument("--out-dir", default="")
    p.add_argument("--pool-url", default="")
    p.add_argument("--auth-token", default="")
    p.add_argument("--model-base-url", default="")
    p.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    p.add_argument("--processor-path", default="", help="HF processor path/dir (defaults to model-id)")
    p.add_argument("--lora-path", default="", help="Optional LoRA adapter path for serving client")
    p.add_argument("--cua-lite-path", default="")
    p.add_argument("--max-steps", type=int, default=30)
    args = p.parse_args()
    if not args.processor_path:
        args.processor_path = None
    if not args.lora_path:
        args.lora_path = None
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
