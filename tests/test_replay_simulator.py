"""Tests for the trace-driven replay simulator (parallel_tvcache.replay_sim)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from parallel_tvcache.replay_sim.calls import characterize, extract, fill_exec_latency
from parallel_tvcache.replay_sim.commands import call_key, command_class, is_readonly_bash, mutates
from parallel_tvcache.replay_sim.metrics import summarize
from parallel_tvcache.replay_sim.public import import_openai, latency_table
from parallel_tvcache.replay_sim.regime import break_even, estimate_overhead, scale_sweep
from parallel_tvcache.replay_sim.simulate import PRESETS, SimConfig, simulate


# ----------------------------------------------------------------- helpers


def call(task, trial, turn, pos, cmd, start, lat, tool="bash", **kw):
    args = {"command": cmd} if tool == "bash" else {"path": cmd}
    row = {
        "task": task, "trial": trial, "turn": turn, "pos": pos, "tool": tool, "args": args,
        "key": call_key(tool, args), "start": start, "end": start + lat, "latency": lat, "latency_observed": lat,
        "is_error": False, "cmd_class": command_class(tool, args), "phase": "work", "passed": True,
    }
    row.update(kw)
    return row


def worked_example():
    """Two concurrent trials of one task (the example from the plan discussion).

    trial 1: turn 0 git clone (30 s) at t=0; turn 1 [cat a, cat b, grep] at t=40
    trial 2: turn 0 git clone (30 s) at t=5; turn 1 [cat b, cat a, pytest 20 s] at t=50
    """
    return [
        call("T", "t1", 0, 0, "git clone repo .", 0.0, 30.0, phase="setup"),
        call("T", "t1", 1, 0, "cat a.py", 40.0, 0.1),
        call("T", "t1", 1, 1, "cat b.py", 40.0, 0.1),
        call("T", "t1", 1, 2, "grep -r foo .", 40.0, 2.0),
        call("T", "t2", 0, 0, "git clone repo .", 5.0, 30.0, phase="setup"),
        call("T", "t2", 1, 0, "cat b.py", 50.0, 0.1),
        call("T", "t2", 1, 1, "cat a.py", 50.0, 0.1),
        call("T", "t2", 1, 2, "pytest tests/test_x.py", 50.0, 20.0),
    ]


def outcomes(res, trial, turn):
    return [c["outcome"] for c in sorted(res.calls, key=lambda c: c["pos"]) if c["trial"] == trial and c["turn"] == turn]


# ----------------------------------------------------------------- commands


def test_call_key_matches_tvclient_serialize():
    # tvclient: json.dumps(to_dict(), sort_keys=True) with to_dict = {"name", "arguments"}
    assert call_key("bash", {"command": "ls"}) == json.dumps({"name": "bash", "arguments": {"command": "ls"}}, sort_keys=True)
    assert call_key("read", {"path": "a", "limit": 3}) == call_key("read", {"limit": 3, "path": "a"})
    assert call_key("read", {"path": "a", "limit": 3}, "raw") != call_key("read", {"limit": 3, "path": "a"}, "raw")
    assert call_key("bash", {"command": "ls  -la "}, "normalized") == call_key("bash", {"command": "ls -la"}, "normalized")


@pytest.mark.parametrize(
    "cmd,ro",
    [
        ("cat a.py", True),
        ('cd /app && grep -n "a\\|b" x.go | head -10', True),
        ("grep -r x /app 2>/dev/null | head", True),
        ("git status && git log --oneline | head -5", True),
        ("sed -n 1,20p f.py", True),
        ("echo hi > f", False),
        ("sed -i s/a/b/ f", False),
        ("cat <<EOF > f\nx\nEOF", False),
        ("find . -name '*.go' -exec rm {} \\;", False),
        ("git checkout -b x", False),
        ("ls $(pwd)", False),
        ("python3 x.py", False),
        ("", False),
    ],
)
def test_readonly_bash(cmd, ro):
    assert is_readonly_bash(cmd) is ro


def test_mutates_classifiers():
    assert mutates("read", {"path": "a"}) is False
    assert mutates("bash", {"command": "cat a"}, "tool") is True
    assert mutates("bash", {"command": "cat a"}, "tool+bash") is False
    assert mutates("read", {"path": "a"}, "all") is True


def test_command_classes():
    assert command_class("bash", {"command": "set -e\ncd /app && git clone https://x ."}) == "git_clone_fetch"
    assert command_class("bash", {"command": "npm ci"}) == "install"
    assert command_class("bash", {"command": "cd /app && python -m pytest -q"}) == "test"
    assert command_class("bash", {"command": "cat a"}) == "read"
    assert command_class("bash", {"command": "sed -i s/a/b/ f"}) == "edit_write"
    assert command_class("bash", {}) == "invalid"
    assert command_class("edit", {"path": "a"}) == "edit_write"


# ----------------------------------------------------------------- extraction


def _write_trial(root: Path, reward=1.0, details=None):
    trial = root / "job-x" / "task-x__abc"
    sess = trial / "agent" / "pi" / "sessions"
    sess.mkdir(parents=True)
    (trial / "verifier").mkdir()
    (trial / "verifier" / "reward.json").write_text(json.dumps({"reward": reward}))
    (trial / "result.json").write_text(json.dumps({"task_name": "suite/task-x"}))
    t0 = 1_800_000_000_000
    det = details or {}
    lines = [
        {"type": "session", "timestamp": "2026-11-01T00:00:00Z"},
        {"type": "message", "timestamp": "2026-11-01T00:00:01Z", "message": {
            "role": "assistant", "model": "m", "durationMs": 1000, "content": [
                {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "git clone x ."}}]}},
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "c1", "toolName": "bash", "durationMs": 30000,
                                        "timestamp": t0 + 30000, "content": [{"type": "text", "text": "ok"}],
                                        **({"details": {"tvcache": det["c1"]}} if "c1" in det else {})}},
        {"type": "message", "message": {"role": "assistant", "model": "m", "durationMs": 2000, "content": [
            {"type": "toolCall", "id": "c2", "name": "read", "arguments": {"path": "a"}},
            {"type": "toolCall", "id": "c3", "name": "read", "arguments": {"path": "b"}}]}},
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "c2", "toolName": "read", "durationMs": 100,
                                        "timestamp": t0 + 32100, "content": [{"type": "text", "text": "A"}]}},
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "c3", "toolName": "read", "durationMs": 300,
                                        "timestamp": t0 + 32300, "content": [{"type": "text", "text": "B"}]}},
        {"type": "message", "message": {"role": "assistant", "model": "m", "durationMs": 500, "content": [{"type": "text", "text": "done"}]}},
    ]
    (sess / "s.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return trial


def test_extract_trial(tmp_path: Path):
    _write_trial(tmp_path)
    calls, sessions = extract([tmp_path], dataset="d")
    assert len(calls) == 3 and len(sessions) == 1
    c1, c2, c3 = calls
    assert c1["task"] == "suite/task-x" and c1["passed"] is True
    assert c1["latency"] == pytest.approx(30.0) and c1["cmd_class"] == "git_clone_fetch" and c1["phase"] == "setup"
    assert c2["turn"] == c3["turn"] == 1 and (c2["pos"], c3["pos"]) == (0, 1)
    assert c3["start"] - c2["start"] == pytest.approx(0.0)  # both dispatched at t0+32.0
    s = sessions[0]
    assert s["n_turns"] == 3 and s["n_multi_call_turns"] == 1
    assert s["llm_s"] == pytest.approx(3.5) and s["tool_wait_s"] == pytest.approx(30.3)
    ch = characterize(calls, sessions)
    assert ch["turns"] == 3 and ch["turns_gt1"] == 1


def test_extract_fixture_without_timestamps():
    fixture = Path(__file__).resolve().parents[1] / "fixtures"
    calls, _ = extract([fixture])
    assert calls == []  # fixture is not a Harbor trial dir; extraction must not crash


def test_fill_exec_latency_borrows_miss():
    rows = [
        call("T", "t1", 0, 0, "ls", 0.0, 2.0, live_source="miss"),
        call("T", "t2", 0, 0, "ls", 5.0, 0.001, live_source="hit"),
    ]
    rows[1]["latency"] = rows[1]["latency_observed"] = 0.001
    fill_exec_latency(rows)
    assert rows[1]["latency"] == pytest.approx(2.0) and rows[1]["latency_source"] == "borrowed_miss"


# ----------------------------------------------------------------- simulator


def test_none_reproduces_recorded_timeline():
    res = simulate(worked_example(), PRESETS["none"])
    by = {(c["trial"], c["turn"], c["pos"]): c for c in res.calls}
    for r in worked_example():
        assert by[(r["trial"], r["turn"], r["pos"])]["req"] == pytest.approx(r["start"])
    sm = summarize(res)
    assert sm["per_call_hit_rate"] == 0 and sm["tool_wait_saved_rate"] == 0


def test_arrival_order_misses_what_turn_set_hits():
    arrival = simulate(worked_example(), PRESETS["design_a"])
    assert outcomes(arrival, "t2", 1) == ["miss", "miss", "miss"]
    parallel = simulate(worked_example(), PRESETS["parallel"].with_(storage="per_call"))
    assert outcomes(parallel, "t2", 1) == ["hit", "hit", "miss"]


def test_inflight_clone_is_coalesced_and_saves_little():
    res = simulate(worked_example(), PRESETS["parallel"])
    clone = next(c for c in res.calls if c["trial"] == "t2" and c["turn"] == 0)
    assert clone["outcome"] in ("inflight", "turn_inflight")  # hybrid: the one-call turn matches as a whole turn
    assert clone["cost"] == pytest.approx(25.0, abs=1.5)  # waits for t1's clone: saves ~5 s, not 30 s


def test_straggler_partial_turn_saves_nothing():
    res = simulate(worked_example(), PRESETS["parallel"].with_(storage="per_call", snapshot="none", replay_debt=False))
    turn = next(t for t in res.turns if t["trial"] == "t2" and t["turn"] == 1)
    assert turn["partial_reuse"] and turn["wait"] >= turn["wait_none"] - 1e-6  # still waits ~20 s on pytest


def test_replay_debt_after_hit_on_state_changing_call():
    # No snapshots: t2 skipped the clone (inflight), so its first real miss must replay it.
    res = simulate(worked_example(), PRESETS["parallel"].with_(storage="per_call", snapshot="none"))
    pytest_call = next(c for c in res.calls if c["trial"] == "t2" and c["turn"] == 1 and c["pos"] == 2)
    assert pytest_call["replay_s"] == pytest.approx(30.0)
    # With snapshots (t1's 30 s clone exceeds 2x fork cost) the miss restores instead of replaying.
    res2 = simulate(worked_example(), PRESETS["parallel"].with_(storage="per_call"))
    p2 = next(c for c in res2.calls if c["trial"] == "t2" and c["turn"] == 1 and c["pos"] == 2)
    assert p2["replay_s"] == 0 and p2["restored"] == 1


def test_global_lock_serializes_rollouts():
    rows = [call("T", "t1", 0, 0, "make a", 0.0, 10.0), call("T", "t2", 0, 0, "make b", 0.0, 10.0)]
    res = simulate(rows, PRESETS["tvcache_seq"].with_(snapshot="none"))
    waits = sorted(t["wait"] for t in res.turns)
    assert waits[0] == pytest.approx(10.0, abs=0.1) and waits[1] == pytest.approx(20.0, abs=0.1)
    free = simulate(rows, PRESETS["parallel"].with_(snapshot="none"))
    assert max(t["wait"] for t in free.turns) == pytest.approx(10.0, abs=0.1)


def test_whole_turn_hit_needs_identical_set():
    rows = [
        call("T", "t1", 0, 0, "a", 0.0, 1.0, tool="read"), call("T", "t1", 0, 1, "b", 0.0, 1.0, tool="read"),
        call("T", "t2", 0, 0, "b", 5.0, 1.0, tool="read"), call("T", "t2", 0, 1, "a", 5.0, 1.0, tool="read"),
    ]
    res = simulate(rows, PRESETS["parallel"].with_(storage="whole_turn"))
    assert outcomes(res, "t2", 0) == ["turn_hit", "turn_hit"]


def test_errors_are_not_cached():
    rows = [call("T", "t1", 0, 0, "x", 0.0, 1.0, tool="read", is_error=True), call("T", "t2", 0, 0, "x", 5.0, 1.0, tool="read")]
    res = simulate(rows, PRESETS["parallel"])
    assert outcomes(res, "t2", 0) == ["miss"]


def test_summary_and_sources():
    res = simulate(worked_example(), PRESETS["parallel"].with_(storage="per_call"))
    sm = summarize(res)
    assert sm["per_call_hit_rate"] == pytest.approx(3 / 8)
    assert sm["multi_call"]["calls"] == 6
    assert sm["hit_sources"].get("cross_trial_setup") == 1 and sm["hit_sources"].get("cross_trial_work") == 2


# ----------------------------------------------------------------- regime


def test_break_even_formula():
    be = break_even({"per_call_hit_rate": 0.1, "time_weighted_hit_rate": 0.05, "mean_call_latency_none_s": 0.3,
                     "tool_wait_saved_rate": 0.0}, overhead_s=0.02, hit_cost_s=0.001)
    assert be["predicted_saved_rate"] == pytest.approx(0.05 - (0.02 + 0.1 * 0.001) / 0.3)
    assert be["break_even_mean_latency_s"] == pytest.approx((0.02 + 0.0001) / 0.05)
    assert be["regime"] == "overhead-dominated"


def test_estimate_overhead():
    none = [call("T", "t", 0, i, "cat a", 0, 0.2) for i in range(3)]
    cache = [call("T", "t", 0, i, "cat a", 0, 0.3, live_source="miss") for i in range(3)]
    cache += [call("T", "t", 1, 0, "cat a", 0, 0.002, live_source="hit")]
    ov = estimate_overhead(none, cache)
    assert ov["overhead_s"] == pytest.approx(0.1) and ov["hit_cost_s"] == pytest.approx(0.002)


def test_scale_sweep_runs():
    rows = scale_sweep(worked_example(), None, ["parallel"], scales=(1, 10))
    assert [r["scale"] for r in rows] == [1, 10]


# ----------------------------------------------------------------- public import


def test_import_openai_with_borrowed_latency():
    table = latency_table([call("T", "t", 0, 0, "cat a", 0, 0.5), call("T", "t", 0, 1, "pytest", 0, 9.0)])
    rec = {"instance_id": "i1", "trajectory": [
        {"role": "system", "content": "x"},
        {"role": "assistant", "tool_calls": [
            {"id": "1", "function": {"name": "str_replace_editor", "arguments": json.dumps({"command": "view", "path": "/a"})}},
            {"id": "2", "function": {"name": "execute_bash", "arguments": json.dumps({"command": "pytest -q"})}},
            {"id": "3", "function": {"name": "think", "arguments": "{}"}}]},
    ]}
    calls, sessions = import_openai([rec, dict(rec)], table, gen_s=1.0)
    assert len(calls) == 4 and {c["tool"] for c in calls} == {"read", "bash"}
    assert next(c for c in calls if c["tool"] == "bash")["latency"] == pytest.approx(9.0)
    assert len({s["trial"] for s in sessions}) == 2
    res = simulate(calls, PRESETS["parallel"])
    assert summarize(res)["per_call_hit_rate"] > 0


def test_import_swe_rebench_schema_with_numpy_arrays():
    """Rows as pandas reads them from the SWE-rebench parquet: nested numpy arrays, string arguments."""
    np = pytest.importorskip("numpy")
    table = latency_table([call("T", "t", 0, 0, "cat a", 0, 0.5)])
    traj = np.array([
        {"role": "system", "content": "s", "tool_calls": None, "name": None, "tool_call_id": None},
        {"role": "assistant", "content": "", "name": None, "tool_call_id": None, "tool_calls": np.array([
            {"id": "a", "type": "function",
             "function": {"name": "execute_bash", "arguments": json.dumps({"command": "cat a"})}}], dtype=object)},
        {"role": "tool", "content": "x", "name": "execute_bash", "tool_call_id": "a", "tool_calls": None},
    ], dtype=object)
    rows = [{"instance_id": "repo__1", "trajectory_id": f"id{i}", "resolved": np.int64(i), "trajectory": traj} for i in (0, 1)]
    calls, sessions = import_openai(rows, table, gen_s=1.0)
    assert [c["trial"] for c in calls] == ["id0", "id1"]
    assert sessions[1]["passed"] is True and sessions[0]["passed"] is False
    assert summarize(simulate(calls, PRESETS["parallel"]))["per_call_hit_rate"] == pytest.approx(0.5)


def test_missing_input_gives_readable_error(tmp_path):
    from parallel_tvcache.replay_sim.calls import resolve_calls_path

    with pytest.raises(SystemExit, match="does not exist yet"):
        resolve_calls_path(tmp_path / "swe-rebench-480b")


def test_download_selection_and_full_mode(tmp_path, monkeypatch):
    """Task selection keeps repeated tasks; full mode reads parquet via pyarrow (hub download faked)."""
    import importlib.util
    import sys
    import types

    spec = importlib.util.spec_from_file_location(
        "dl", Path(__file__).resolve().parents[1] / "scripts" / "replay" / "download_swe_rebench.py")
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    keep, stats = dl._select([("a", "1"), ("a", "2"), ("a", "3"), ("b", "4")], min_trials=2, max_tasks=5,
                             trials_per_task=2, seed=0)
    assert keep == {"1": "a", "2": "a"} and stats["tasks_eligible"] == 1

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    traj = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "execute_bash", "arguments": json.dumps({"command": "ls"})}}]}]
    rows = [{"instance_id": t, "trajectory_id": f"{t}{i}", "repo": "r", "resolved": i % 2, "exit_status": "ok",
             "trajectory": traj} for t in ("a", "b") for i in range(3)] + [
        {"instance_id": "c", "trajectory_id": "c0", "repo": "r", "resolved": 0, "exit_status": "ok", "trajectory": traj}]
    data = tmp_path / "hub" / "data"
    data.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), data / "train-00000.parquet")
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=lambda **kw: str(tmp_path / "hub")))
    args = types.SimpleNamespace(cache_dir=None, min_trials=2, max_tasks=10, trials_per_task=2, seed=0)
    out, stats = dl._full(args)
    assert sorted(r["trajectory_id"] for r in out) == ["a0", "a1", "b0", "b1"] and stats["tasks_chosen"] == 2
    calls, _ = import_openai(out, latency_table([call("T", "t", 0, 0, "ls", 0, 0.2)]), gen_s=1.0)
    assert len(calls) == 4


# ----------------------------------------------------------------- arrival order, baselines, calibration


def test_random_arrival_is_seeded_and_changes_arrival_hits():
    # t2 issues [bash cat b, bash cat a] in one turn; under arrival-order keys a hit on "cat a" depends on
    # whether "cat b" (state-changing) reached the cache first.
    rows = [
        call("T", "t1", 0, 0, "cat a", 0.0, 0.1), call("T", "t2", 0, 0, "cat b", 5.0, 0.1), call("T", "t2", 0, 1, "cat a", 5.0, 0.1),
    ]
    for seed in range(5):
        a = simulate(rows, PRESETS["design_a"].with_(seed=seed, snapshot="none"))
        b = simulate(rows, PRESETS["design_a"].with_(seed=seed, snapshot="none"))
        assert [c["outcome"] for c in a.calls] == [c["outcome"] for c in b.calls]  # deterministic per seed
    reused = {o for r_ in [simulate(rows, PRESETS["design_a"].with_(seed=k, snapshot="none")) for k in range(20)]
              for o in [next(c["outcome"] for c in r_.calls if c["trial"] == "t2" and c["key"] == call_key("bash", {"command": "cat a"}))]}
    assert reused == {"hit", "miss"}


def test_no_reuse_baseline_has_no_hits():
    res = simulate(worked_example(), PRESETS["parallel"].with_(no_reuse=True))
    assert summarize(res)["per_call_hit_rate"] == 0


def test_first_snapshot_uses_initial_estimate_per_rollout():
    # 3 x 1 s state-changing calls: with the 1 s seed estimate (threshold 2 s) the rollout snapshots
    # after its 3rd second of runtime even though the real fork cost (20 s) would never justify it.
    rows = [call("T", "t1", i, 0, f"make {i}", 10.0 * i, 1.0) for i in range(3)]
    res = simulate(rows, PRESETS["parallel"].with_(fork_cost_s=20.0, restore_cost_s=20.0))
    assert sum(c["forked"] for c in res.calls) == 1
    res2 = simulate(rows, PRESETS["parallel"].with_(fork_cost_s=20.0, initial_fork_estimate_s=20.0))
    assert sum(c["forked"] for c in res2.calls) == 0


def test_simtrace_import_and_live_labels(tmp_path):
    from parallel_tvcache.replay_sim.simtrace import attach_live_sources, import_simtrace

    t0 = 1_800_000_000_000
    lines = [
        {"event": "rollout", "task_id": "tmax/task_1", "trial_name": "task_1__a", "reward": 1.0, "n_turns": 2},
        {"event": "rollout", "task_id": "tmax/task_1", "trial_name": "task_1__b", "reward": 0.0, "n_turns": 2},
        {"event": "tool", "task_id": "tmax/task_1", "trial_name": "task_1__a", "turn": 0, "call_index": 0, "tool": "read",
         "arguments": {"path": "x"}, "tool_start_ms": t0, "tool_end_ms": t0 + 300, "tool_duration_ms": 300,
         "model_duration_ms": 2000, "is_error": False, "parallel_in_turn": 1},
        {"event": "tool", "task_id": "tmax/task_1", "trial_name": "task_1__b", "turn": 0, "call_index": 0, "tool": "read",
         "arguments": {"path": "x"}, "tool_start_ms": t0 + 5000, "tool_end_ms": t0 + 5001, "tool_duration_ms": 1,
         "model_duration_ms": 2000, "is_error": False, "parallel_in_turn": 1},
    ]
    p = tmp_path / "sim-trace.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    calls, sessions = import_simtrace(p)
    assert len(calls) == 2 and len(sessions) == 2 and calls[0]["latency"] == pytest.approx(0.3)
    metrics = [{"event": "tool", "task_id": "task_1", "tool": "read", "source": "miss", "elapsed_s": 0.29, "ts": (t0 + 300) / 1000},
               {"event": "tool", "task_id": "task_1", "tool": "read", "source": "hit", "elapsed_s": 0.001, "ts": (t0 + 5001) / 1000}]
    stats = attach_live_sources(calls, metrics)
    assert stats["hit"] == 1 and stats["miss"] == 1
    fill_exec_latency(calls)
    assert calls[1]["latency"] == pytest.approx(0.3)  # the hit borrows the miss's execution time


# ----------------------------------------------------------------- parallel headroom


def test_headroom_and_rebatch():
    from parallel_tvcache.replay_sim.headroom import headroom, rebatch_readonly

    rows = [
        call("T", "t1", 0, 0, "git clone x .", 0.0, 10.0),
        call("T", "t1", 1, 0, "cat a.py", 20.0, 0.5),
        call("T", "t1", 2, 0, "grep -rn foo .", 30.0, 1.0),
        call("T", "t1", 3, 0, "b.py", 40.0, 0.5, tool="read"),
        call("T", "t1", 4, 0, "pytest -q", 50.0, 5.0),
    ]
    for i, r in enumerate(rows):
        r["turn_llm_s"] = 9.0
    h = headroom(rows)
    assert h["tool_turns"] == 5 and h["tool_turns_if_batched"] == 3 and h["multi_call_turns_after"] == 1
    nc, ns = rebatch_readonly(rows, [{"task": "T", "trial": "t1", "llm_s": 45.0, "n_turns": 6}])
    turns = sorted({r["turn"] for r in nc})
    assert turns == [0, 1, 2]
    batch = [r for r in nc if r["turn"] == 1]
    assert len(batch) == 3 and len({r["start"] for r in batch}) == 1
    assert ns[0]["llm_s"] == pytest.approx(27.0) and ns[0]["n_turns"] == 4
    pyt = next(r for r in nc if r["turn"] == 2)
    assert pyt["start"] == pytest.approx(batch[0]["start"] + 1.0 + 9.5)  # slowest batched call (1 s) + recorded gap (50 - 40.5)


# ----------------------------------------------------------------- public trajectory formats


def _openai_traj():
    return {"task_id": "t1", "run_id": "r0", "model": "Kimi K3.1 Pro", "harness": "OpenCode", "reward": 1, "messages": [
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "tool_calls": [
            {"id": "a", "function": {"name": "read", "arguments": json.dumps({"filePath": "/a.py"})}},
            {"id": "b", "function": {"name": "grep", "arguments": json.dumps({"pattern": "foo"})}},
            {"id": "c", "function": {"name": "todowrite", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "x"}, {"role": "tool", "tool_call_id": "b", "content": "y"},
        {"role": "assistant", "tool_calls": [{"id": "d", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest"})}}]},
        {"role": "tool", "tool_call_id": "d", "content": "ok"},
        {"role": "assistant", "content": "done"}]}


def _claude_code_lines():
    # Claude Code logs each content block of one response as its own line, sharing message.id
    base = {"sessionId": "s1", "isSidechain": False}
    return [
        {**base, "type": "user", "message": {"role": "user", "content": "go"}},
        {**base, "type": "assistant", "message": {"id": "msg1", "role": "assistant", "model": "claude-opus-5", "content": [{"type": "text", "text": "looking"}]}},
        {**base, "type": "assistant", "message": {"id": "msg1", "role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "Read", "input": {"file_path": "/a"}}]}},
        {**base, "type": "assistant", "message": {"id": "msg1", "role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "Bash", "input": {"command": "ls"}}]}},
        {"isSidechain": True, "type": "assistant", "message": {"id": "sub", "role": "assistant", "content": [{"type": "tool_use", "id": "s", "name": "Grep", "input": {}}]}},
        {**base, "type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1"}, {"type": "tool_result", "tool_use_id": "u2"}]}},
        {**base, "type": "assistant", "message": {"id": "msg2", "role": "assistant", "content": [{"type": "tool_use", "id": "u3", "name": "Edit", "input": {"file_path": "/a", "old_string": "x", "new_string": "y"}}]}},
    ]


def test_extract_turns_openai_and_mapping():
    from parallel_tvcache.replay_sim.trajectories import extract_turns, map_tool

    turns, n_resp, fmt, _ = extract_turns(_openai_traj()["messages"])
    assert fmt == "openai" and [len(t) for t in turns] == [3, 1] and n_resp == 3
    assert map_tool("todowrite", {}) is None and map_tool("Read", {"file_path": "x"})[0] == "read"
    assert map_tool("shell", {"command": ["bash", "-lc", "ls -la"]}) == ("bash", {"command": "ls -la"})
    assert map_tool("Glob", {})[0] == "find" and map_tool("MultiEdit", {})[0] == "edit"
    assert map_tool("mcp__fs__read_file", {})[0] == "read"


def test_extract_turns_claude_code_groups_by_message_id():
    from parallel_tvcache.replay_sim.trajectories import extract_turns

    turns, n_resp, fmt, model = extract_turns(_claude_code_lines())
    assert fmt == "claude_code" and [len(t) for t in turns] == [2, 1] and n_resp == 2 and model == "claude-opus-5"
    turns_sc, *_ = extract_turns(_claude_code_lines(), include_sidechains=True)
    assert sum(len(t) for t in turns_sc) == 4


def test_extract_turns_responses_atif_and_pi():
    from parallel_tvcache.replay_sim.trajectories import extract_turns

    codex = [{"type": "response_item", "payload": {"type": "function_call", "call_id": "1", "name": "shell", "arguments": json.dumps({"command": ["bash", "-lc", "cat a"]})}},
             {"type": "response_item", "payload": {"type": "function_call", "call_id": "2", "name": "shell", "arguments": json.dumps({"command": ["bash", "-lc", "cat b"]})}},
             {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "1"}},
             {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "2"}},
             {"type": "response_item", "payload": {"type": "function_call", "call_id": "3", "name": "apply_patch", "arguments": "{}"}}]
    turns, _, fmt, _ = extract_turns(codex)
    assert fmt == "responses" and [len(t) for t in turns] == [2, 1]
    atif = [{"step_id": 1, "source": "user", "message": "x"},
            {"step_id": 2, "source": "agent", "tool_calls": [{"tool_call_id": "a", "function_name": "read_file", "arguments": {"path": "a"}},
                                                             {"tool_call_id": "b", "function_name": "read_file", "arguments": {"path": "b"}}]},
            {"step_id": 3, "source": "agent", "tool_calls": [{"tool_call_id": "c", "function_name": "run_shell_command", "arguments": {"command": "ls"}}]}]
    turns, _, fmt, _ = extract_turns(atif)
    assert fmt == "atif" and [len(t) for t in turns] == [2, 1]
    pi = [{"type": "message", "message": {"role": "assistant", "content": [{"type": "toolCall", "id": "1", "name": "read", "arguments": {"path": "a"}},
                                                                            {"type": "toolCall", "id": "2", "name": "bash", "arguments": {"command": "ls"}}]}},
          {"type": "message", "message": {"role": "toolResult", "toolCallId": "1"}}]
    turns, _, fmt, _ = extract_turns(pi)
    assert fmt == "pi" and [len(t) for t in turns] == [2]


def test_import_trajectories_files_slices_and_replay(tmp_path):
    from parallel_tvcache.replay_sim.trajectories import iter_records, normalize, slice_summary, to_calls

    recs = [dict(_openai_traj(), run_id=f"r{i}") for i in range(3)] + [dict(_openai_traj(), task_id="t2", run_id="r0", harness="Codex")]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    cc = tmp_path / "cc" / "OpenCode" / "Kimi" / "t9" / "run1.jsonl"
    cc.parent.mkdir(parents=True)
    cc.write_text("\n".join(json.dumps(x) for x in _claude_code_lines()) + "\n")
    import zipfile as zf
    with zf.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("runs/x.json", json.dumps(_openai_traj()))
    trajs = [t for rec, src in iter_records([tmp_path]) if (t := normalize(rec, src, path_regex=r"cc/(?P<harness>[^/]+)/(?P<model>[^/]+)/(?P<task>[^/]+)/run(?P<run>\d+)"))]
    assert len(trajs) == 6
    cc_t = next(t for t in trajs if t.fmt == "claude_code")
    assert (cc_t.harness, cc_t.model, cc_t.task, cc_t.run) == ("OpenCode", "Kimi", "t9", "1")
    rows = {(r["harness"], r["model"]): r for r in slice_summary(trajs)}
    oc = rows[("OpenCode", "Kimi K3.1 Pro")]
    assert oc["tasks_with_2plus_runs"] == 1 and oc["multi_call_turns"] == 4 and oc["max_calls_per_turn"] == 3
    table = latency_table([call("T", "t", 0, 0, "cat a", 0, 0.5)])
    calls, sessions, info = to_calls([t for t in trajs if t.harness == "OpenCode" and t.task == "t1"], table, gen_s=1.0)
    assert len(sessions) == 4 and info["dropped_non_environment_tools"].get("todowrite") == 4
    assert summarize(simulate(calls, PRESETS["parallel"]))["per_call_hit_rate"] > 0


def test_roller_like_layout_runs_dedup_and_names():
    """Run number embedded in the task name; the same attempt stored as chat export AND Pi session."""
    from parallel_tvcache.replay_sim.trajectories import canon, dedup, normalize

    def chat(run):
        r = _openai_traj()
        return dict(r, task_id=f"01_Flow_task_6_calendar__run_0{run}", run_id="deepseek-kimi-k3.1-pro",
                    model="kimi-k3.1-pro", harness="deepseek")

    def pi(run):
        msgs = [{"type": "message", "message": {"role": "assistant", "content": [
            {"type": "toolCall", "id": "1", "name": "read", "arguments": {"filePath": "/a.py"}},
            {"type": "toolCall", "id": "2", "name": "grep", "arguments": {"pattern": "foo"}}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "1"}},
            {"type": "message", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": "3", "name": "bash", "arguments": {"command": "pytest"}}]}},
            {"type": "message", "message": {"role": "toolResult", "toolCallId": "3"}},
            {"type": "message", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": "4", "name": "read_image", "arguments": {"path": "x.png"}}]}}]
        return {"task_id": f"01_Flow_task_6_calendar__run_0{run}", "run_id": "deepseek-kimi-k3.1-pro",
                "model": "kimi-k3.1-pro", "harness": "deepseek", "trajectory": msgs}

    trajs = [normalize(r, f"f{i}") for i, r in enumerate([chat(1), chat(2), pi(1), pi(2), pi(3)])]
    assert {t.task for t in trajs} == {"01_Flow_task_6_calendar"} and {t.run for t in trajs} == {"1", "2", "3"}
    kept, info = dedup(trajs)
    assert len(kept) == 3 and sum(info["duplicates_dropped"].values()) == 2
    assert canon("kimi k3.1 pro") in canon("vllm/roller-kimi-k3.1-pro-dflash5")


def test_claude_code_result_between_blocks_of_one_response():
    from parallel_tvcache.replay_sim.trajectories import extract_turns, map_tool

    lines = [
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "Read", "input": {"file_path": "x"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a"}]}},
        {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "tool_use", "id": "b", "name": "Bash", "input": {"command": "ls"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b"}]}},
        {"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "Bash", "input": {"command": "pwd"}}]}},
    ]
    turns, n_resp, _, _ = extract_turns(lines)
    assert [len(t) for t in turns] == [2, 1] and n_resp == 2
    assert map_tool("TaskCreate", {}) is None and map_tool("read_image", {})[0] == "read"
    assert map_tool("process", {})[0] == "process"  # interactive: kept, state-changing
    codex = [{"type": "turn_context", "payload": {"model": "kimi-k3"}},
             {"type": "response_item", "payload": {"type": "function_call", "call_id": "1", "name": "exec_command", "arguments": json.dumps({"cmd": "ls"})}}]
    turns, _, fmt, model = extract_turns(codex)
    assert model == "kimi-k3" and map_tool("exec_command", {"cmd": "ls"}) == ("bash", {"command": "ls"})


def test_reconcile_names_copies_of_the_same_attempt():
    """Chat export names '<task>__run_01'; the session copy only carries the name in its file path."""
    from parallel_tvcache.replay_sim.trajectories import dedup, normalize, reconcile_tasks

    chat = [normalize(dict(_openai_traj(), task_id=f"01_Flow_task_10_pdf_digest__run_0{r}", run_id="slice", model="k", harness="h"),
                      f"chat.jsonl#{r}") for r in (1, 2)]
    sess = [normalize({"task_id": f"sess-{r}", "model": "k", "harness": "h", "messages": _openai_traj()["messages"]},
                      f"/data/roller/sessions/opencode/01_Flow_task_10_pdf_digest__run_0{r}.jsonl") for r in (1, 2, 3)]
    trajs = chat + sess
    info = reconcile_tasks(trajs)
    assert info == {"reconciled": 3, "unmatched": 0}
    assert {(t.task, t.run) for t in sess} == {("01_Flow_task_10_pdf_digest", r) for r in ("1", "2", "3")}
    kept, d = dedup(trajs)
    assert len(kept) == 3 and sum(d["duplicates_dropped"].values()) == 2


def test_file_counter_prefix_is_stripped_and_copies_compared():
    from parallel_tvcache.replay_sim.trajectories import dedup, normalize

    chat = normalize(dict(_openai_traj(), task_id="01_Flow_task_6_cal__run_01", model="k", harness="h"), "export.jsonl#0")
    pi = normalize({"model": "k", "harness": "h", "messages": [
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "toolCall", "id": "1", "name": "read", "arguments": {}}, {"type": "toolCall", "id": "2", "name": "grep", "arguments": {}},
            {"type": "toolCall", "id": "3", "name": "todowrite", "arguments": {}}]}},
        {"type": "message", "message": {"role": "toolResult", "toolCallId": "1"}},
        {"type": "message", "message": {"role": "assistant", "content": [{"type": "toolCall", "id": "4", "name": "bash", "arguments": {}}]}}]},
        "/d/sessions/00000005_01_Flow_task_6_cal__run_01.jsonl")
    assert (pi.task, pi.run) == ("01_Flow_task_6_cal", "1") == (chat.task, chat.run)
    kept, info = dedup([chat, pi])
    assert len(kept) == 1 and info["copies_agree"]["pairs"] == 1 and info["copies_agree"]["same_call_count"] == 1.0


def test_exact_name_filter():
    import importlib.util
    spec = importlib.util.spec_from_file_location("it", Path(__file__).resolve().parents[1] / "scripts/replay/import_trajectories.py")
    it = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(it)
    assert it._match("kimi-k3.1-pro", "kimi k3") and not it._match("kimi-k3.1-pro", "=kimi k3")
    assert it._match("kimi-k3", "=kimi-k3") and it._match("Claude-Code", "claude code")
