#!/usr/bin/env python3
"""Capability curve: cache results across models within each harness (Terminal-Bench workloads).

  python scripts/replay/capability_curve.py results/replay/tbench --profile tmax8-mac

For every (harness, model) dir written by import_tbench.py: pass rate, share of multi-call
turns, and for each cache design the per-call hit rate, the hit rate on multi-call turns,
and tool-wait saved (vs no cache and vs the same cache path without reuse). Exp B/C presets
average over --seeds random arrival orders. Writes curve.md, curve.json and two figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay.calls import characterize, load_calls, load_sessions  # noqa: E402
from parallel_tvcache.replay.metrics import summarize  # noqa: E402
from parallel_tvcache.replay.regime import _INK, _INK2, _SERIES, _style  # noqa: E402
from parallel_tvcache.replay.report import pct  # noqa: E402
from parallel_tvcache.replay.simulate import PRESETS, PROFILES, simulate  # noqa: E402



def _run(calls, sessions, cfg, seeds: int) -> dict:
    n = seeds if cfg.arrival == "random" else 1
    acc: dict[str, list[float]] = {"hit": [], "mc_hit": [], "saved_none": [], "saved_path": []}
    for k in range(n):
        c = cfg.with_(seed=k)
        s = summarize(simulate(calls, c), sessions)
        base = summarize(simulate(calls, c.with_(no_reuse=True)), sessions)
        acc["hit"].append(s["per_call_hit_rate"] or 0.0)
        mc = s.get("multi_call") or {}
        if mc.get("per_call_hit_rate") is not None:
            acc["mc_hit"].append(mc["per_call_hit_rate"])
        acc["saved_none"].append(s["tool_wait_saved_rate"] or 0.0)
        if base["tool_wait_s"]:
            acc["saved_path"].append(1 - s["tool_wait_s"] / base["tool_wait_s"])
    return {k: (sum(v) / len(v) if v else None) for k, v in acc.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="dir with index.json from import_tbench.py")
    p.add_argument("--presets", default="design_a,parallel,parallel_bashro")
    p.add_argument("--profile", choices=sorted(PROFILES), default="default")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--out", type=Path, help="default: <root>/curve")
    args = p.parse_args()
    idx_path = args.root / "index.json"
    if not idx_path.exists():
        raise SystemExit(f"{idx_path} not found — run import_tbench.py import first")
    index = json.loads(idx_path.read_text())
    prof = PROFILES[args.profile]
    presets = [x for x in args.presets.split(",") if x]
    rows = []
    for e in index:
        d = Path(e["dir"])
        calls, sessions = load_calls(d / "calls.jsonl"), load_sessions(d / "sessions.jsonl")
        ch = characterize(calls, sessions)
        row = {**e, "multi_call_fraction": ch["parallel_turn_fraction"], "results": {}}
        for name in presets:
            row["results"][name] = _run(calls, sessions, PRESETS[name].with_(**prof), args.seeds)
        rows.append(row)
        r = row["results"]
        print(f"{e['label']:55s} pass {e['pass_rate'] or 0:5.1%}  multi {ch['parallel_turn_fraction'] or 0:5.1%}  "
              + "  ".join(f"{n}: hit {pct(r[n]['hit'])} mc {pct(r[n]['mc_hit'])}" for n in presets), flush=True)
    out = args.out or args.root / "curve"
    out.mkdir(parents=True, exist_ok=True)
    (out / "curve.json").write_text(json.dumps({"profile": args.profile, "presets": presets, "rows": rows}, indent=2) + "\n")

    L = [f"# Capability curve — Terminal-Bench 2.0 trajectories (simulated; profile `{args.profile}`)", "",
         "Hit rates are exact; time saved is estimated with latencies borrowed from our runs. "
         f"Exp B/C presets are means over {args.seeds} arrival orders.", ""]
    for agent in sorted({r["agent"] for r in rows}):
        sub = sorted((r for r in rows if r["agent"] == agent), key=lambda r: r["pass_rate"] or 0)
        L += [f"## {agent}", "",
              "| Model | Pass rate | Trials | Multi-call turns | " + " | ".join(
                  f"`{n}` hit / on multi-call / saved vs same path" for n in presets) + " |",
              "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in presets) + " |"]
        for r in sub:
            cells = [f"{pct(r['results'][n]['hit'])} / {pct(r['results'][n]['mc_hit'])} / {pct(r['results'][n]['saved_path'])}"
                     for n in presets]
            L.append(f"| {r['model']} | {pct(r['pass_rate'])} | {r['trials']} | {pct(r['multi_call_fraction'])} | " + " | ".join(cells) + " |")
        L.append("")
    (out / "curve.md").write_text("\n".join(L) + "\n")
    _plots(rows, presets, out)
    print(f"wrote {out}/curve.md, curve.json, fig_capability_multicall.png, fig_capability_hits.png", file=sys.stderr)
    return 0


def _plots(rows, presets, out: Path) -> None:
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("matplotlib not installed: skipping figures", file=sys.stderr)
        return
    agents = sorted({r["agent"] for r in rows})
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    # 1. share of multi-call turns vs pass rate, one series per harness
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for agent, color in zip(agents, _SERIES * 3):
        pts = sorted((r["pass_rate"] or 0, r["multi_call_fraction"] or 0) for r in rows if r["agent"] == agent)
        ax.plot([100 * x for x, _ in pts], [100 * y for _, y in pts], color=color, linewidth=2, marker="o", markersize=6, label=agent)
    ax.set_xlabel("Pass rate (%)", color=_INK)
    ax.set_ylabel("Turns with >1 tool call (%)", color=_INK)
    ax.set_title("Parallel tool calls vs capability, by harness", color=_INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    fig.tight_layout()
    fig.savefig(out / "fig_capability_multicall.png")
    plt.close(fig)
    # 2. hit rate on multi-call turns vs pass rate: color = cache design, marker = harness
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for name, color in zip(presets, _SERIES):
        for agent, mk in zip(agents, markers):
            pts = sorted((r["pass_rate"] or 0, r["results"][name]["mc_hit"]) for r in rows
                         if r["agent"] == agent and r["results"][name]["mc_hit"] is not None)
            if pts:
                ax.plot([100 * x for x, _ in pts], [100 * y for _, y in pts], color=color, linewidth=1.5, marker=mk,
                        markersize=6, label=f"{name} · {agent}")
    ax.set_xlabel("Pass rate (%)", color=_INK)
    ax.set_ylabel("Hit rate on multi-call turns (%)", color=_INK)
    ax.set_title("Cache reuse on parallel turns vs capability", color=_INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=7, labelcolor=_INK2, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_capability_hits.png")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
