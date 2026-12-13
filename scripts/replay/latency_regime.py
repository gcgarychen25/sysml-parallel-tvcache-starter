#!/usr/bin/env python3
"""Latency-regime diagnostic (plan item N6): why ~10% hits save ~0% tool-wait on TMax-8.

Inputs are dirs written by extract_calls.py. The first --workload is the main
one (e.g. the cache-OFF TMax-8 baseline); add more to place them on the regime map.

  python scripts/replay/latency_regime.py \\
      --workload TMax-8=results/replay/tmax8-none \\
      --workload DeepSWE-A0=results/replay/A0 \\
      --workload DeepSWE-A3=results/replay/A3 \\
      --cache-run results/replay/tmax8-desA \\
      --metrics results/characterization/tmax-qwen38-27b-easy8-tvcache-seq-t100-xh/tvcache-metrics.jsonl \\
      --out results/replay/regime

Steps (each lands in regime.md / regime.json):
  1 latency of reused calls vs all calls, by command class   (fig_latency_cdf.png)
  2 count hit rate h vs time-weighted hit rate H
  3 cache-path overhead o (cache-ON misses vs cache-OFF, same command class) and hit cost c
  4 tool time as a share of wall-clock time
  5 break-even: predicted saved = H - (o + h c)/L  vs simulated
  6 slow live "hits" and whether another rollout was running then (lock wait)
  7 latency scaling sweep on the same trajectories            (fig_scale_sweep.png)
  8 regime map across workloads                              (fig_regime_map.png)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from parallel_tvcache.replay_sim import regime as R  # noqa: E402
from parallel_tvcache.replay_sim.calls import load_calls, load_sessions, read_jsonl, resolve_calls_path  # noqa: E402
from parallel_tvcache.replay_sim.metrics import summarize  # noqa: E402
from parallel_tvcache.replay_sim.report import num, pct  # noqa: E402
from parallel_tvcache.replay_sim.simulate import PRESETS, PROFILES, simulate  # noqa: E402


def _load(spec: str):
    label, _, path = spec.partition("=")
    if not path:
        label, path = Path(spec).name, spec
    calls_path = resolve_calls_path(Path(path))
    return label, load_calls(calls_path), load_sessions(calls_path.with_name("sessions.jsonl"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workload", action="append", required=True, help="LABEL=dir (repeatable; first = main)")
    p.add_argument("--preset", default="design_a", help="cache config whose hit set is diagnosed (default design_a = Exp C)")
    p.add_argument("--map-preset", default="parallel",
                   help="cache config for the regime map (default: proposed design, no gateway locks)")
    p.add_argument("--sweep-presets", default="design_a,parallel,parallel_bashro")
    p.add_argument("--scales", default="1,3,10,30,100")
    p.add_argument("--cache-run", type=Path, help="extract dir of a cache-ON run of the main workload (for o and c)")
    p.add_argument("--metrics", type=Path, help="tvcache-metrics.jsonl of a cache-ON run (outlier check)")
    p.add_argument("--profile", choices=sorted(PROFILES), default="default",
                   help="snapshot/restore costs fitted to live runs (tmax8-mac: 20 s each)")
    p.add_argument("--overhead", type=float, help="override o (s per executed call through the cache path)")
    p.add_argument("--hit-cost", type=float, help="override c (s per hit)")
    p.add_argument("--target", type=float, default=0.05, help="saved-rate target for the break-even scale k* (default 5%%)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--schedule", choices=("concurrent", "sequential"), default="concurrent",
                   help="trials of a task run concurrently (Harbor -n 5, default) or one after another")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    workloads = [_load(w) for w in args.workload]
    main_label, calls, sessions = workloads[0]
    result: dict = {"main_workload": main_label, "preset": args.preset}

    # 3. overhead and hit cost (needed by 5, 7, 8)
    ov = None
    if args.cache_run:
        cache_calls = load_calls(resolve_calls_path(args.cache_run, "Extract the cache-ON run first with scripts/replay/extract_calls.py."))
        ov = R.estimate_overhead(calls, cache_calls)
        result["overhead"] = ov
    o = args.overhead if args.overhead is not None else ((ov or {}).get("overhead_s") or 0.0)
    c = args.hit_cost if args.hit_cost is not None else ((ov or {}).get("hit_cost_s") or PRESETS[args.preset].lookup_s)
    o = max(0.0, o)
    result["o_used_s"], result["c_used_s"] = o, c
    prof = {k: v for k, v in PROFILES[args.profile].items() if k != "exec_overhead_s"}
    if args.overhead is None and not (ov or {}).get("overhead_s") and "exec_overhead_s" in PROFILES[args.profile]:
        o = PROFILES[args.profile]["exec_overhead_s"]
        result["o_used_s"] = o
    sim_kw = {**prof, "exec_overhead_s": o, "lookup_s": c, "schedule": args.schedule}
    result["profile"] = args.profile
    result["schedule"] = args.schedule

    # 1–2. who hits and how slow
    res = simulate(calls, PRESETS[args.preset].with_(**sim_kw))
    sm = summarize(res, sessions)
    split = R.latency_split(res.calls)
    result["latency_split"] = {k: v for k, v in split.items() if not k.endswith("_values")}
    result["class_breakdown"] = R.class_breakdown(res.calls)
    result["ledger"] = R.cost_accounting(res.calls, res.config)
    result["summary"] = {k: sm.get(k) for k in ("per_call_hit_rate", "per_turn_hit_rate", "time_weighted_hit_rate",
                                                 "tool_wait_saved_rate", "e2e_saved_rate", "mean_call_latency_none_s",
                                                 "replay_debt_s", "lock_wait_s", "snapshots", "restores")}
    # 4. tool share
    result["tool_share"] = R.tool_share(sessions)
    # 5. break-even
    result["break_even"] = R.break_even(sm, o, c)
    # 6. outliers
    if args.metrics and args.metrics.exists():
        result["live_outliers"] = R.live_outliers(read_jsonl(args.metrics))
    # 7. scaling sweep
    scales = [float(x) for x in args.scales.split(",")]
    sweep_presets = [x for x in args.sweep_presets.split(",") if x]
    sweep = R.scale_sweep(calls, sessions, sweep_presets, scales, overrides=sim_kw)
    result["scale_sweep"] = sweep
    result["break_even_scale"] = {pname: R.break_even_scale(sweep, pname, args.target) for pname in sweep_presets}
    # 8. regime map
    points = []
    for label, wc, ws in workloads:
        wsm = summarize(simulate(wc, PRESETS[args.map_preset].with_(**sim_kw)), ws)
        rep = R.reuse_eligible_latency(wc)
        points.append({"label": label, "mean_latency_s": wsm["mean_call_latency_none_s"], "h": wsm["per_call_hit_rate"],
                       "H": wsm["time_weighted_hit_rate"], "saved_rate": wsm["tool_wait_saved_rate"],
                       "e2e_saved_rate": wsm.get("e2e_saved_rate"), "tool_share": R.tool_share(ws)["aggregate_tool_share"],
                       **rep})
    result["regime_map"] = points
    result["map_preset"] = args.map_preset

    (args.out / "regime.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    (args.out / "regime.md").write_text(render_md(result, args))
    if not args.no_plots:
        R.plot_latency_cdf(split, args.out / "fig_latency_cdf.png", f"{main_label}: latency of reused vs all calls ({args.preset})")
        R.plot_scale_sweep(sweep, args.out / "fig_scale_sweep.png", f"{main_label}: savings as tool latency grows")
        R.plot_regime_map(points, args.out / "fig_regime_map.png", f"Where caching pays off ({args.map_preset})", o, c)
    print((args.out / "regime.md").read_text())
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def render_md(r: dict, args) -> str:
    s, be, ts, ls = r["summary"], r["break_even"], r["tool_share"], r["latency_split"]
    L = []
    L += [f"# Latency-regime diagnostic — {r['main_workload']} (`{r['preset']}`, trials {r['schedule']})", ""]
    L += ["## 1–2. Which calls hit, and how slow they are", ""]
    L += [f"- Per-call hit rate h = **{pct(s['per_call_hit_rate'])}**, time-weighted hit rate H = **{pct(s['time_weighted_hit_rate'])}**.",
          f"- Median no-cache latency: all calls {num(ls['all']['median_s'], 3)} s · reused calls {num(ls['reused']['median_s'], 3)} s.",
          f"- Simulated tool-wait saved: **{pct(s['tool_wait_saved_rate'])}** (end-to-end {pct(s.get('e2e_saved_rate'))}).", ""]
    L += ["| Command class | Calls | Hit rate | Median latency (s) | Share of tool time | Saved-time ceiling |",
          "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in r["class_breakdown"]:
        L.append(f"| {row['cmd_class']} | {row['calls']} | {pct(row['hit_rate'])} | {num(row['median_latency_s'], 3)} | "
                 f"{pct(row['share_of_tool_time'])} | {pct(row['share_of_saved_time_ceiling'])} |")
    L += ["", "## 3. Cache-path overhead", ""]
    ov = r.get("overhead")
    if ov:
        L += [f"- Estimated o = **{num(ov['overhead_s'], 3)} s** per executed call (median cache-ON miss minus median cache-OFF call; "
              f"count-weighted per-class mean {num(ov['overhead_weighted_mean_s'], 3)} s is inflated by snapshots and lock waits); "
              f"hit cost c = {num(ov['hit_cost_s'], 3)} s from {ov['n_live_hits']} live hits.", "",
              "| Command class | Cache-ON misses | Median through cache (s) | Median without cache (s) | Overhead (s) |",
              "| --- | ---: | ---: | ---: | ---: |"]
        for row in ov["per_class"]:
            L.append(f"| {row['cmd_class']} | {row['n_cache_miss']} | {num(row['median_cache_miss_s'], 3)} | "
                     f"{num(row['median_none_s'], 3)} | {num(row['overhead_s'], 3)} |")
    else:
        L.append("- No cache-ON run given (`--cache-run`); o defaults to 0. Pass `--cache-run` or `--overhead`.")
    L += [f"- Values used below: o = {num(r['o_used_s'], 3)} s, c = {num(r['c_used_s'], 3)} s.", ""]
    L += ["## 4. Tool time as a share of wall-clock time", "",
          f"- Tool wait {num(ts['tool_wait_s'])} s vs model generation {num(ts['llm_s'])} s → tool share **{pct(ts['aggregate_tool_share'])}** "
          f"(median session {pct(ts['median_session_tool_share'])}). End-to-end saving ≤ tool share × tool-wait saving.", ""]
    L += ["## 5. Break-even", "",
          f"- Mean no-cache latency L = {num(be['mean_latency_s'], 3)} s. Predicted saved = H − (o + h·c)/L = **{pct(be['predicted_saved_rate'])}**; "
          f"simulated = **{pct(be['simulated_saved_rate'])}**.",
          f"- Break-even mean latency L* = (o + h·c)/H = **{num(be['break_even_mean_latency_s'], 3)} s** → regime: **{be['regime']}**.",
          "- The formula only knows o and c. The simulator also charges lock waits, replay of skipped state-changing calls, "
          "snapshots and restores; the ledger below shows which of these separates the two numbers.", ""]
    lg = r["ledger"]
    L += ["| Ledger (call-level, s) | Value | Share of no-cache tool time |", "| --- | ---: | ---: |"]
    for k, label in (("avoided_s", "Tool time avoided by reuse"), ("inflight_wait_s", "− waiting on in-flight duplicates"),
                     ("lock_wait_s", "− queueing on gateway locks"), ("replay_s", "− replaying skipped state-changing calls"),
                     ("snapshot_s", "− taking snapshots"), ("restore_s", "− restoring snapshots"),
                     ("path_cost_s", "− lookups, inserts, per-call overhead o"), ("net_call_level_s", "= net")):
        L.append(f"| {label} | {num(lg[k])} | {pct(lg[k] / lg['tool_time_none_s'] if lg['tool_time_none_s'] else None)} |")
    L.append("")
    if r.get("live_outliers") is not None:
        L += ["## 6. Slow live reuse events", ""]
        if r["live_outliers"]:
            L += ["| Task | Tool | Source | Elapsed (s) | Overlapping calls from other rollouts | Longest overlap (s) | Likely lock wait |",
                  "| --- | --- | --- | ---: | ---: | ---: | --- |"]
            for o in r["live_outliers"]:
                L.append(f"| {o['task_id']} | {o['tool']} | {o['source']} | {num(o['elapsed_s'], 2)} | {o['overlapping_other_rollout_calls']} | "
                         f"{num(o['longest_overlap_s'], 2)} | {'yes' if o['likely_lock_wait'] else 'no'} |")
        else:
            L.append("- No reuse event slower than 5 s.")
        L.append("")
    L += ["## 7. Scaling tool latency on the same trajectories", "",
          "| k | " + " | ".join(f"`{p}`" for p in dict.fromkeys(x["preset"] for x in r["scale_sweep"])) + " |",
          "| ---: | " + " | ".join("---:" for _ in dict.fromkeys(x["preset"] for x in r["scale_sweep"])) + " |"]
    for k in dict.fromkeys(x["scale"] for x in r["scale_sweep"]):
        row = [pct(x["tool_wait_saved_rate"]) for x in r["scale_sweep"] if x["scale"] == k]
        L.append(f"| {k:g} | " + " | ".join(row) + " |")
    L += ["", "Break-even scale k* (tool-wait saved ≥ target): " + ", ".join(
        f"`{p}` {('—' if v is None else f'{v:.1f}×')}" for p, v in r["break_even_scale"].items()), ""]
    L += [f"## 8. Regime map (`{r['map_preset']}`)", "",
          "| Workload | Mean latency (s) | Repeated calls | Mean latency of repeated calls (s) | h | H | Tool-wait saved | Tool share |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for pnt in r["regime_map"]:
        L.append(f"| {pnt['label']} | {num(pnt['mean_latency_s'], 3)} | {pct(pnt['repeated_fraction'])} | {num(pnt['mean_repeated_latency_s'], 2)} | "
                 f"{pct(pnt['h'])} | {pct(pnt['H'])} | {pct(pnt['saved_rate'])} | {pct(pnt['tool_share'])} |")
    L += ["", "Figures: `fig_latency_cdf.png`, `fig_scale_sweep.png`, `fig_regime_map.png`."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
