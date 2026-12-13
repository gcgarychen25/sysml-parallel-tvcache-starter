#!/usr/bin/env python3
"""Replay calls.jsonl through cache configurations → summary.json + report.md.

Examples:
  python scripts/replay/simulate.py results/replay/tmax8-none
  python scripts/replay/simulate.py results/replay/tmax8-none --ablations
  python scripts/replay/simulate.py results/replay/A0 --presets none,tvcache_seq,parallel --fork-cost 5

Presets: none · tvcache_seq (Exp B) · design_a (Exp C) · parallel (proposed) ·
parallel_bashro (proposed + read-only bash) · stateless (unsafe upper bound).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import load_calls, load_sessions, resolve_calls_path, write_jsonl  # noqa: E402
from parallel_tvcache.replay_sim.metrics import hit_rate_by_turn, loop_stats, summarize  # noqa: E402
from parallel_tvcache.replay_sim.report import render  # noqa: E402
from parallel_tvcache.replay_sim.simulate import DEFAULT_PRESETS, PRESETS, PROFILES, SimConfig, simulate  # noqa: E402

# Plan items A1–A3: each varies one knob of the proposed design.
ABLATIONS: dict[str, dict] = {
    # A1 storage granularity
    "A1:per_call": {"storage": "per_call"},
    "A1:whole_turn": {"storage": "whole_turn"},
    "A1:hybrid": {"storage": "hybrid"},
    # A2 key design: argument canonicalization x order inside a parallel turn
    "A2:raw_args": {"args_mode": "raw"},
    "A2:sorted_args": {"args_mode": "sorted"},
    "A2:arrival_order": {"order": "arrival", "arrival": "random"},
    # A3 side effects and duplicates
    "A3:all_mutate": {"mutate_classifier": "all"},
    "A3:bash_readonly": {"mutate_classifier": "tool+bash"},
    "A3:no_coalesce": {"coalesce": "none"},
    "A3:no_snapshots": {"snapshot": "none"},
    "A3:snapshot_every": {"snapshot": "every"},
}


def _cfg_overrides(args) -> dict:
    o = dict(PROFILES[args.profile])
    for flag, field in (("fork_cost", "fork_cost_s"), ("restore_cost", "restore_cost_s"), ("lookup", "lookup_s"),
                        ("insert", "insert_s"), ("exec_overhead", "exec_overhead_s"), ("latency_scale", "latency_scale")):
        v = getattr(args, flag)
        if v is not None:
            o[field] = v
    if args.schedule:
        o["schedule"] = args.schedule
    return o


_AVG = ("per_call_hit_rate", "per_turn_hit_rate", "per_turn_full_hit_rate", "partial_turn_rate", "time_weighted_hit_rate",
        "tool_wait_s", "tool_wait_saved_s", "tool_wait_saved_rate", "e2e_saved_rate", "replay_debt_s", "lock_wait_s",
        "reused_calls", "tool_wait_path_no_reuse_s")


def _seed_average(first: dict, rest: list[dict]) -> dict:
    """Mean of the headline metrics over seeds (detail tables keep seed 0); adds min/max."""
    allv = [first] + rest
    out = dict(first)
    spread = {}
    for k in _AVG:
        vals = [s.get(k) for s in allv if s.get(k) is not None]
        if vals:
            out[k] = sum(vals) / len(vals)
            spread[k] = [min(vals), max(vals)]
    if first.get("multi_call"):
        mc = [s["multi_call"]["per_call_hit_rate"] for s in allv if s.get("multi_call") and s["multi_call"].get("per_call_hit_rate") is not None]
        if mc:
            out["multi_call"] = dict(first["multi_call"], per_call_hit_rate=sum(mc) / len(mc))
    out["seeds"] = len(allv)
    out["seed_range"] = spread
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="dir with calls.jsonl (+ sessions.jsonl), or a calls.jsonl file")
    p.add_argument("--presets", default=",".join(DEFAULT_PRESETS))
    p.add_argument("--ablations", action="store_true", help="also run A1–A3 variants of the 'parallel' preset")
    p.add_argument("--out", type=Path, help="output dir (default: <input>/sim)")
    p.add_argument("--profile", choices=sorted(PROFILES), default="default",
                   help="cost profile fitted to live runs (tmax8-mac: o=0.3 s, snapshot/restore 20 s); flags below override it")
    p.add_argument("--fork-cost", type=float, help="seconds per snapshot (docker commit); default 1.0")
    p.add_argument("--restore-cost", type=float, help="seconds per snapshot restore; default 1.0")
    p.add_argument("--lookup", type=float, help="seconds per cache lookup; default 0.002")
    p.add_argument("--insert", type=float, help="seconds per cache insert; default 0.005")
    p.add_argument("--exec-overhead", type=float, help="extra seconds per executed call through the cache path; default 0")
    p.add_argument("--latency-scale", type=float, help="multiply every tool latency (N6 what-if)")
    p.add_argument("--schedule", choices=("concurrent", "sequential"), help="trials of a task concurrent (default) or one after another")
    p.add_argument("--rows", action="store_true", help="also write per-call / per-turn JSONL for each config")
    p.add_argument("--seeds", type=int, default=None,
                   help="configs with random arrival order (tvcache_seq, design_a) are averaged over this many seeds "
                        "(default: 20, or 5 for inputs over 20k calls)")
    args = p.parse_args()

    calls_path = resolve_calls_path(args.input)
    sess_path = calls_path.with_name("sessions.jsonl")
    ch_path = calls_path.with_name("characterization.json")
    out = args.out or calls_path.parent / "sim"
    calls = load_calls(calls_path)
    sessions = load_sessions(sess_path)
    overrides = _cfg_overrides(args)

    configs: dict[str, SimConfig] = {}
    for name in [x.strip() for x in args.presets.split(",") if x.strip()]:
        configs[name] = PRESETS[name].with_(**overrides)
    if args.ablations:
        base = PRESETS["parallel"].with_(**overrides)
        for name, kw in ABLATIONS.items():
            configs[name] = base.with_(name=name, **kw)

    if args.seeds is None:
        args.seeds = 20 if len(calls) <= 20000 else 5
    def n_runs(c: SimConfig) -> int:
        return 2 * args.seeds if (c.cache and c.arrival == "random") else (2 if c.cache else 1)

    n_sims = sum(n_runs(c) for c in configs.values())
    print(f"{len(calls)} calls · {len(configs)} configs · {n_sims} simulations "
          f"({args.seeds} arrival orders for random-arrival configs)", file=sys.stderr, flush=True)
    t_start = time.time()
    summaries, by_turn = {}, {}
    for name, cfg in configs.items():
        k = n_runs(cfg)
        if k > 2:
            print(f"  running {name} ({k} simulations) …", file=sys.stderr, flush=True)
        res = simulate(calls, cfg)
        summaries[name] = summarize(res, sessions)
        if cfg.cache:
            base = summarize(simulate(calls, cfg.with_(no_reuse=True)), sessions)
            summaries[name]["tool_wait_path_no_reuse_s"] = base["tool_wait_s"]
        if cfg.arrival == "random" and args.seeds > 1:
            rest = []
            for k in range(1, args.seeds):
                sk = summarize(simulate(calls, cfg.with_(seed=k)), sessions)
                sk["tool_wait_path_no_reuse_s"] = summarize(simulate(calls, cfg.with_(seed=k, no_reuse=True)), sessions)["tool_wait_s"]
                rest.append(sk)
            summaries[name] = _seed_average(summaries[name], rest)
        s_ = summaries[name]
        if s_.get("tool_wait_path_no_reuse_s"):
            s_["tool_wait_saved_vs_path_rate"] = 1 - s_["tool_wait_s"] / s_["tool_wait_path_no_reuse_s"]
        by_turn[name] = hit_rate_by_turn(res.calls)
        if args.rows:
            write_jsonl(out / f"{name.replace(':', '_')}.calls.jsonl", res.calls)
            write_jsonl(out / f"{name.replace(':', '_')}.turns.jsonl", res.turns)
        s = summaries[name]
        vp = s.get("tool_wait_saved_vs_path_rate")
        print(f"{name:18s} call-hit {s['per_call_hit_rate'] or 0:6.1%}  turn-hit {s['per_turn_hit_rate'] or 0:6.1%}  "
              f"H {s['time_weighted_hit_rate'] or 0:6.1%}  saved vs no cache {s['tool_wait_saved_rate'] or 0:8.1%}  "
              f"saved vs same path {'—' if vp is None else f'{vp:6.1%}'}   [{time.time() - t_start:5.0f}s]", flush=True)

    meta = {
        "label": calls_path.parent.name,
        "calls": str(calls_path),
        "n_calls": len(calls),
        "n_trials": len({(c["task"], c["trial"]) for c in calls}),
        "n_tasks": len({c["task"] for c in calls}),
        "schedule": overrides.get("schedule", "concurrent"),
        "synthetic_timing": any(c.get("timing") == "synthetic" for c in calls),
        "latency_scale": overrides.get("latency_scale", 1.0),
        "profile": args.profile,
        "configs": {k: dataclasses.asdict(v) for k, v in configs.items()},
    }
    ch = json.loads(ch_path.read_text()) if ch_path.exists() else None
    loops = loop_stats(calls)
    out.mkdir(parents=True, exist_ok=True)
    for s in summaries.values():  # keep summary.json small
        s["straggler"].pop("slowest_miss_over_turn_wait", None)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summaries": summaries, "hit_rate_by_turn": by_turn,
                                                  "loops": loops}, indent=2) + "\n")
    (out / "report.md").write_text(render(meta, summaries, ch, loops))
    print(f"\nwrote {out}/summary.json and {out}/report.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
