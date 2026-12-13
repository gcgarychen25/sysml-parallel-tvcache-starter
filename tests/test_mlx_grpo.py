"""GRPO LoRA step on a tiny module. The 4B run is separate."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from terminal_bench_grpo.mlx.grpo import cache_step_summary, grpo_lora_step


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(30, 8)
        self.proj = nn.Linear(8, 30)

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.proj(self.embed(tokens))


def test_cache_step_summary_counts_join_and_hit_time():
    rows = [
        {
            "epoch": 0,
            "reward": 1.0,
            "turns": [
                {
                    "step": 0,
                    "calls": [
                        {"source": "miss", "tool_ms": 80.0, "avoided_tool_ms": 0.0, "cache_hit": False},
                        {
                            "source": "inflight",
                            "coalesced": True,
                            "tool_ms": 2.0,
                            "avoided_tool_ms": 80.0,
                            "cache_hit": True,
                        },
                    ],
                }
            ],
        },
        {
            "epoch": 0,
            "reward": 0.0,
            "turns": [
                {
                    "step": 0,
                    "calls": [
                        {
                            "source": "hit",
                            "cache_hit": True,
                            "tool_ms": 0.4,
                            "avoided_tool_ms": 0.0,
                            "producer_epoch": 0,
                            "producer_command_ms": 80.0,
                        }
                    ],
                }
            ],
        },
    ]
    summary = cache_step_summary(rows)
    assert summary["n_miss"] == 1.0
    assert summary["n_inflight"] == 1.0
    assert summary["n_hit"] == 1.0
    assert summary["saved_tool_s"] == 0.08
    assert summary["inflight_wait_s"] == 0.002
    assert summary["matched_producer_command_s"] == 0.08


def test_cache_total_snapshot_keeps_earlier_steps():
    from terminal_bench_grpo.mlx.grpo import _add_cache_total

    total = {"n_hit": 0.0, "saved_tool_s": 0.0}
    first = _add_cache_total(total, {"n_hit": 1.0, "saved_tool_s": 0.5})
    second = _add_cache_total(total, {"n_hit": 2.0, "saved_tool_s": 0.25})
    assert first == {"n_hit": 1.0, "saved_tool_s": 0.5}
    assert second == {"n_hit": 3.0, "saved_tool_s": 0.75}


def test_nonzero_advantage_moves_weights():
    model = _Toy()
    tokens = mx.array([[1, 2, 3, 4], [1, 2, 5, 6]])
    mask = mx.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=mx.float32)
    result = grpo_lora_step(model, tokens, mask, [0.5, -0.5], learning_rate=1e-2)
    assert result.loss == result.loss
    assert result.weight_delta > 0


def test_zero_advantage_does_not_move_weights():
    model = _Toy()
    tokens = mx.array([[1, 2, 3, 4], [1, 2, 5, 6]])
    mask = mx.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=mx.float32)
    result = grpo_lora_step(model, tokens, mask, [0.0, 0.0], learning_rate=1e-2)
    assert result.grad_norm == 0.0
    assert result.weight_delta == 0.0
