"""Regression tests for scripts/replay/poster_experiments.py and poster_final.py."""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("numpy")

from parallel_tvcache.replay_sim.commands import call_key, command_class
from parallel_tvcache.replay_sim.metrics import summarize
from parallel_tvcache.replay_sim.simulate import simulate

_REPO = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = _REPO / "scripts" / "replay" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _call(task: str, trial: str, turn: int, pos: int, cmd: str, start: float, lat: float, tool: str = "bash"):
    args = {"command": cmd} if tool == "bash" else {"path": cmd}
    return {
        "task": task,
        "trial": trial,
        "turn": turn,
        "pos": pos,
        "tool": tool,
        "args": args,
        "key": call_key(tool, args),
        "start": start,
        "end": start + lat,
        "latency": lat,
        "latency_observed": lat,
        "is_error": False,
        "cmd_class": command_class(tool, args),
        "phase": "work",
        "passed": True,
    }


def _sample_data():
    """Synthetic multi-task dataset exercising stored hits, in-flight joins, and paired CIs."""
    tasks = {}
    for i in range(4):
        tid = f"task_{i}"
        # [calls, stored, inflight, tool_turns, full_turns, full_turns_stored, wait_s, wait_none_s]
        tasks[tid] = {
            "tvcache_seq": [10.0, 1.0 + (i % 2), 0.0, 5.0, 1.0, 1.0, 40.0 + i, 10.0],
            "tvcache_nolock": [10.0, 1.0 + (i % 2), 0.0, 5.0, 1.0, 1.0, 20.0 + i, 10.0],
            "parallel_nocoalesce": [10.0, 2.0 + (i % 2), 0.0, 5.0, 1.0, 1.0, 19.5 + i, 10.0],
            "parallel": [10.0, 2.0 + (i % 2), 1.0, 5.0, 2.0, 1.0, 19.0 + i, 10.0],
        }

    def _entry(preset: str):
        pt = {tid: rows[preset] for tid, rows in tasks.items()}
        calls = sum(r[0] for r in pt.values())
        stored = sum(r[1] for r in pt.values())
        infl = sum(r[2] for r in pt.values())
        turns = sum(r[3] for r in pt.values())
        full = sum(r[4] for r in pt.values())
        wait_s = sum(r[6] for r in pt.values())
        wait_none_s = sum(r[7] for r in pt.values())
        return {
            "per_call_hit_rate": (stored + infl) / calls,
            "stored_hit_rate": stored / calls,
            "inflight_hit_rate": infl / calls,
            "per_turn_full_hit_rate": full / turns,
            "tool_wait_s": wait_s,
            "tool_wait_none_s": wait_none_s,
            "per_task": pt,
        }

    presets = ["tvcache_seq", "tvcache_nolock", "parallel_nocoalesce", "parallel"]
    main_res = {p: {"1.0": _entry(p)} for p in presets}
    return {
        "meta": {
            "All WildClaw": {"tasks": 4, "trials": 16, "calls": 40},
            "slice_a": {"tasks": 4, "trials": 16, "calls": 40},
        },
        "slices": ["slice_a"],
        "systems": ["none"] + presets,
        "scales": [1.0],
        "seeds": 1,
        "profile": {},
        "results": {
            "All WildClaw": {"main": main_res},
            "slice_a": {"main": main_res},
        },
    }


def test_fair_variants_and_per_task_consistency():
    pe = _load_script("poster_experiments")
    nolock = pe.cfg_for("tvcache_nolock")
    nocoalesce = pe.cfg_for("parallel_nocoalesce")
    assert nolock.locks == "none" and nolock.order == "arrival" and nolock.coalesce == "none"
    assert nocoalesce.coalesce == "none" and nocoalesce.order == "turn_set" and nocoalesce.storage == "hybrid"

    calls = [
        _call("T1", "r1", 0, 0, "git clone repo .", 0.0, 10.0),
        _call("T1", "r2", 0, 0, "git clone repo .", 2.0, 10.0),  # in-flight join under parallel
        _call("T1", "r3", 0, 0, "git clone repo .", 15.0, 10.0),  # stored hit
    ]
    res_par = simulate(calls, pe.cfg_for("parallel"))
    res_nocoal = simulate(calls, nocoalesce)
    pt_par = pe.per_task(res_par)["T1"]
    pt_nocoal = pe.per_task(res_nocoal)["T1"]
    sm_par = summarize(res_par)

    assert pt_par[0] == sm_par["calls"] == 3.0
    assert pt_par[1] == 1.0  # stored hit (r3)
    assert pt_par[2] == 1.0  # in-flight join (r2)
    assert pt_nocoal[2] == 0.0  # coalescing disabled -> zero in-flight joins
    assert (pt_par[1] + pt_par[2]) / pt_par[0] == pytest.approx(sm_par["per_call_hit_rate"])
    assert pt_par[4] / pt_par[3] == pytest.approx(sm_par["per_turn_full_hit_rate"])


def test_poster_final_renders_without_font_warnings_and_handles_modes(tmp_path: Path):
    pf = _load_script("poster_final")
    pf.style()
    d = _sample_data()

    # 1. Default run with bootstrap CIs must emit zero UserWarnings (e.g., no missing Helvetica glyphs).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        stats = pf.fig_reuse(d, tmp_path, ["png", "pdf"], "tvcache_seq", "parallel", 200, 0)
        lat_stats, lat_vals = pf.fig_latency(d, tmp_path, ["png", "pdf"], 200, 0)
        pf.numbers(d, tmp_path, "tvcache_seq", "parallel", stats, lat_stats, lat_vals)
    user_warnings = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings, f"Unexpected UserWarnings: {user_warnings}"
    assert (tmp_path / "fig_reuse.png").exists()
    assert (tmp_path / "fig_latency.pdf").exists()
    md = (tmp_path / "fig4_fig5_numbers.md").read_text()
    assert "TVCache call hit" in md
    assert "All (pooled)" in md

    # 2. --boot 0 on new data.json must keep turn_stored point estimates and report --boot 0 accurately.
    out_b0 = tmp_path / "boot0"
    out_b0.mkdir()
    st_b0 = pf.fig_reuse(d, out_b0, ["png"], "tvcache_seq", "parallel", 0, 0)
    assert st_b0["All WildClaw"].value("parallel", "turn_stored") == pytest.approx(0.2)
    ls_b0, lv_b0 = pf.fig_latency(d, out_b0, ["png"], 0, 0)
    pf.numbers(d, out_b0, "tvcache_seq", "parallel", st_b0, ls_b0, lv_b0)
    assert "bootstrap disabled (--boot 0)" in (out_b0 / "fig4_fig5_numbers.md").read_text()

    # 3. --baseline tvcache_nolock updates headers cleanly.
    out_nl = tmp_path / "nolock"
    out_nl.mkdir()
    st_nl = pf.fig_reuse(d, out_nl, ["png"], "tvcache_nolock", "parallel", 200, 0)
    ls_nl, lv_nl = pf.fig_latency(d, out_nl, ["png"], 200, 0)
    pf.numbers(d, out_nl, "tvcache_nolock", "parallel", st_nl, ls_nl, lv_nl)
    assert "TVCache (no lock) call hit" in (out_nl / "fig4_fig5_numbers.md").read_text()

    # 4. _err clamps slight negative deltas safely.
    assert pf._err(0.5, (0.5 + 1e-12, 0.5 - 1e-12)) == [[0.0], [0.0]]


def test_numbers_distinguishes_tie_from_baseline_higher(tmp_path: Path):
    pf = _load_script("poster_final")
    d = _sample_data()
    # Make tvcache_seq strictly better than parallel on full-turn hit for every task.
    for ds in ("All WildClaw", "slice_a"):
        pt_base = d["results"][ds]["main"]["tvcache_seq"]["1.0"]["per_task"]
        pt_ours = d["results"][ds]["main"]["parallel"]["1.0"]["per_task"]
        for tid in pt_base:
            pt_base[tid] = list(pt_base[tid])
            pt_ours[tid] = list(pt_ours[tid])
            pt_base[tid][4] = 4.0  # 80% full-turn hit
            pt_ours[tid][4] = 1.0  # 20% full-turn hit
    stats = {k: pf.Stats(d, k, ["tvcache_seq", "parallel"], 200, 0) for k in ("All WildClaw", "slice_a")}
    lat_stats = pf.Stats(d, "All WildClaw", ["tvcache_seq", "parallel"], 200, 0)
    lat_vals = {"none": 1.0, "tvcache_seq": 4.0, "parallel": 2.0}
    pf.numbers(d, tmp_path, "tvcache_seq", "parallel", stats, lat_stats, lat_vals)
    md = (tmp_path / "fig4_fig5_numbers.md").read_text()
    assert "Full-turn hit, CI includes 0 (no clear difference): none." in md
    assert "Full-turn hit, TVCache higher with the 95% CI below 0:" in md
