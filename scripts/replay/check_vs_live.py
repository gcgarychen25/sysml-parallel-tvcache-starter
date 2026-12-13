#!/usr/bin/env python3
"""Validate the simulator against a live cache-ON run (Exp B or Exp C).

Extract the cache-ON run first (its toolResults carry details.tvcache.source):
  python scripts/replay/extract_calls.py --prefix tmax-qwen38-27b-easy8-tvcache-desA-t100-xh --out results/replay/tmax8-desA
  python scripts/replay/check_vs_live.py results/replay/tmax8-desA --preset design_a

Replays the same calls through the matching preset and compares, call by call,
whether the simulator says "reused" where the live gateway said hit/inflight.
Expected: Exp B (tvcache-metrics 23 hits) ↔ tvcache_seq; Exp C (24) ↔ design_a.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim.calls import REUSE_SOURCES, load_calls, resolve_calls_path  # noqa: E402
from parallel_tvcache.replay_sim.simulate import OUTCOME_REUSE, PRESETS, simulate  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="dir with calls.jsonl extracted from a cache-ON run")
    p.add_argument("--preset", default="design_a", choices=sorted(PRESETS))
    p.add_argument("--show", type=int, default=10, help="print this many disagreements")
    p.add_argument("--seeds", type=int, default=50, help="random arrival orders for the hit-count check")
    args = p.parse_args()
    path = resolve_calls_path(args.input, "Extract the cache-ON run first with scripts/replay/extract_calls.py.")
    calls = load_calls(path)
    live = {(c["task"], c["trial"], c["turn"], c["pos"]): c.get("live_source") for c in calls}
    if not any(live.values()):
        print("no details.tvcache.source in these sessions — is this a cache-ON run?", file=sys.stderr)
        return 1
    # Use the gateway's recorded arrival order inside each parallel turn (a race in the live system).
    # Open loop: every call issued at its recorded gateway arrival time, in recorded order.
    res = simulate(calls, PRESETS[args.preset].with_(arrival="recorded", timeline="recorded"))
    conf = collections.Counter()
    disagree = []
    for r in res.calls:
        k = (r["task"], r["trial"], r["turn"], r["pos"])
        lv = live.get(k)
        if lv is None:
            conf[("no-live-label", r["outcome"] in OUTCOME_REUSE)] += 1
            continue
        lr, sr = lv in REUSE_SOURCES, r["outcome"] in OUTCOME_REUSE
        conf[(lr, sr)] += 1
        if lr != sr:
            disagree.append({"task": r["task"], "trial": r["trial"], "turn": r["turn"], "pos": r["pos"], "tool": r["tool"],
                             "live": lv, "sim": r["outcome"], "key": r["key"][:160]})
    labelled = sum(v for k, v in conf.items() if k[0] != "no-live-label")
    agree = conf[(True, True)] + conf[(False, False)]
    out = {
        "preset": args.preset,
        "calls": len(res.calls),
        "labelled_calls": labelled,
        "live_reused": conf[(True, True)] + conf[(True, False)],
        "sim_reused": conf[(True, True)] + conf[(False, True)],
        "both_reused": conf[(True, True)],
        "live_only": conf[(True, False)],
        "sim_only": conf[(False, True)],
        "agreement": agree / labelled if labelled else None,
    }
    # The order in which a turn's concurrent calls reach the gateway is a race no log records precisely,
    # so the meaningful check is the hit COUNT under random arrival order, not call-by-call identity.
    counts = []
    for seed in range(args.seeds):
        r = simulate(calls, PRESETS[args.preset].with_(arrival="random", seed=seed, timeline="recorded"))
        counts.append(sum(1 for c in r.calls if c["outcome"] in OUTCOME_REUSE))
    counts.sort()
    lo, hi = counts[int(0.05 * (len(counts) - 1))], counts[int(0.95 * (len(counts) - 1))]
    out["random_arrival"] = {"seeds": args.seeds, "mean_sim_reused": sum(counts) / len(counts), "p5": lo, "p95": hi,
                             "live_within_90pct": lo <= out["live_reused"] <= hi}
    print(json.dumps(out, indent=2))
    verdict = "PASS" if out["random_arrival"]["live_within_90pct"] else "CHECK"
    print(f"{verdict}: live reuse {out['live_reused']} vs simulated {out['random_arrival']['mean_sim_reused']:.1f} "
          f"(90% range {lo}–{hi}) under random arrival order", file=sys.stderr)
    for d in disagree[: args.show]:
        print(json.dumps(d))
    (path.parent / f"check_vs_live.{args.preset}.json").write_text(json.dumps({**out, "disagreements": disagree}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
