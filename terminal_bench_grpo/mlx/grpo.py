"""One GRPO weight step on Apple MLX.

veRL's full Adam update of Qwen3-4B stays on the GPUs. This step trains a LoRA
adapter with the same group-mean advantage: reward minus the group mean, with
no standard-deviation scaling. The base 4-bit weights stay frozen.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from terminal_bench_grpo.analyze import epoch_stats, inflight_stats
from terminal_bench_grpo.grpo.advantages import grpo_advantages
from terminal_bench_grpo.mlx.traj_log import append_trajectory


@dataclass
class GrpoStepResult:
    """What one LoRA update did."""

    loss: float
    grad_norm: float
    weight_delta: float
    advantages: list[float]
    rewards: list[float]


def grpo_token_loss(model: nn.Module, tokens: mx.array, mask: mx.array, advantages: mx.array) -> mx.array:
    """Advantage-weighted log probability of the completion tokens.

    ``mask`` is 1 on completion positions. The loss scores the token at each
    of those positions given everything before it.
    """
    logits = model(tokens)
    shifted = logits[:, :-1, :]
    log_probs = shifted - mx.logsumexp(shifted, axis=-1, keepdims=True)
    chosen = mx.take_along_axis(log_probs, tokens[:, 1:, None], axis=-1).squeeze(-1)
    step_mask = mask[:, 1:]
    lengths = mx.maximum(mx.sum(step_mask, axis=-1), mx.array(1.0))
    sequence = mx.sum(chosen * step_mask, axis=-1) / lengths
    return -mx.mean(advantages * sequence)


def grpo_lora_step(
    model: nn.Module,
    tokens: mx.array,
    mask: mx.array,
    advantages: list[float],
    *,
    learning_rate: float = 1e-6,
    optimizer: optim.Optimizer | None = None,
) -> GrpoStepResult:
    """Apply one AdamW step to the trainable LoRA weights.

    The learning rate matches the GPU yaml. Pass the same optimizer on later
    steps so the Adam moments survive across epochs, as they do in veRL.
    """
    before = _weight_vector(model)
    advantage_row = mx.array(advantages, dtype=mx.float32)
    loss_and_grad = nn.value_and_grad(model, grpo_token_loss)
    loss, grads = loss_and_grad(model, tokens, mask, advantage_row)
    grad_norm = _tree_norm(grads)
    if optimizer is None:
        optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=0.0)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss, grad_norm)
    after = _weight_vector(model)
    delta = mx.sqrt(mx.sum((after - before) ** 2))
    mx.eval(delta)
    return GrpoStepResult(
        loss=float(loss),
        grad_norm=float(grad_norm),
        weight_delta=float(delta),
        advantages=list(advantages),
        rewards=[],
    )


def attach_lora(model: nn.Module, *, num_layers: int = 2, rank: int = 8) -> None:
    """Freeze the base model and add LoRA on the last blocks."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    linear_to_lora_layers(
        model,
        num_layers,
        {"rank": rank, "scale": 20.0, "dropout": 0.0},
    )


def build_token_batch(tokenizer, prompt: str, completions: list[str]) -> tuple[mx.array, mx.array]:
    """Pad prompt-plus-completion rows. The mask marks completion tokens."""
    rows: list[list[int]] = []
    masks: list[list[int]] = []
    prompt_ids = tokenizer.encode(prompt)
    for completion in completions:
        completion_ids = tokenizer.encode(completion, add_special_tokens=False)
        if not completion_ids:
            completion_ids = tokenizer.encode(completion)
        rows.append(prompt_ids + completion_ids)
        masks.append([0] * len(prompt_ids) + [1] * len(completion_ids))
    width = max(len(row) for row in rows)
    pad_id = getattr(tokenizer, "pad_token_id", None) or 0
    tokens = [row + [pad_id] * (width - len(row)) for row in rows]
    mask = [row + [0] * (width - len(row)) for row in masks]
    return mx.array(tokens), mx.array(mask, dtype=mx.float32)


def _weight_vector(model: nn.Module) -> mx.array:
    pieces = [mx.flatten(value) for _, value in tree_flatten(model.trainable_parameters())]
    if not pieces:
        return mx.zeros((1,))
    return mx.concatenate(pieces)


def _tree_norm(grads) -> mx.array:
    squares = [mx.sum(value * value) for _, value in tree_flatten(grads) if value is not None]
    if not squares:
        return mx.array(0.0)
    return mx.sqrt(mx.sum(mx.stack(squares)))


async def _grade_commands(commands: list[str]) -> list[float]:
    from terminal_bench_grpo.bash_tool import BashToolCall
    from terminal_bench_grpo.mlx.workspace import LocalWorkspace
    from terminal_bench_grpo.grpo.reward import terminal_bench_reward

    rewards = []
    for command in commands:
        box = LocalWorkspace("hello-world")
        await box.start()
        try:
            if command:
                await box.execute(BashToolCall(command))
            rewards.append(terminal_bench_reward(format_ok=bool(command), tests_passed=await box.grade()))
        finally:
            await box.stop()
    return rewards


def run_hello_world_update(model_id: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit") -> GrpoStepResult:
    """Sample two hello-world commands, then take one GRPO LoRA step."""
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    from terminal_bench_grpo.mlx.rollout import parse_bash_command
    from terminal_bench_grpo.grpo.prompts import TB_SYSTEM
    from terminal_bench_grpo.tb_tasks import TbTask

    model, tokenizer = load(model_id)
    task = TbTask(task_id="hello-world", instruction="Create hello.txt with Hello, world!", task_dir=".")
    messages = [
        {"role": "system", "content": TB_SYSTEM + "Reply with exactly one bash command."},
        {"role": "user", "content": f"task_id: {task.task_id}\n\n{task.instruction}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    commands = []
    for _ in range(2):
        text = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=40,
            sampler=make_sampler(temp=0.7),
            verbose=False,
        )
        commands.append(parse_bash_command(text) or text.strip().splitlines()[0][:200])
    rewards = asyncio.run(_grade_commands(commands))
    advantages = grpo_advantages(rewards)
    attach_lora(model, num_layers=2, rank=8)
    tokens, mask = build_token_batch(tokenizer, prompt, commands)
    result = grpo_lora_step(model, tokens, mask, advantages)
    result.rewards = rewards
    peak = getattr(mx, "get_peak_memory", None)
    if peak is None and hasattr(mx, "metal"):
        peak = getattr(mx.metal, "get_peak_memory", None)
    print(
        {
            "commands": commands,
            "rewards": rewards,
            "advantages": advantages,
            "loss": result.loss,
            "grad_norm": result.grad_norm,
            "weight_delta": result.weight_delta,
            "peak_bytes": int(peak()) if peak else None,
        }
    )
    return result


async def run_close_training(
    *,
    tasks: list,
    epochs: int,
    group_size: int,
    max_turns: int,
    out_dir: Path,
    model_id: str = "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    sandbox: str = "container",
) -> list[dict]:
    """Epoch loop shaped like the GPU trainer, on one MLX model.

    Each task group is sampled, graded, and then one GRPO step updates the
    LoRA adapter. The same Adam state and the same in-process cache are kept
    for every epoch. The base weights stay frozen.

    Every rollout is appended to ``trajectories.jsonl`` with the call fields
    the cache analysis reads: ``source``, ``tool_ms``, ``avoided_tool_ms``,
    and the producer timing on a later hit. The step file stores the group
    summary of those fields.
    """
    from mlx_lm import load

    from terminal_bench_grpo.mlx.rollout import MlxBashSampler, _one_epoch, render_prompt
    from terminal_bench_grpo.grpo.tcg import InProcessTcg

    model, tokenizer = load(model_id)
    attach_lora(model, num_layers=4, rank=8)
    optimizer = optim.AdamW(learning_rate=1e-6, weight_decay=0.0)
    sampler = MlxBashSampler(model=model, tokenizer=tokenizer, temperature=1.0, max_tokens=160)
    tcg = InProcessTcg()
    producers: dict = {}
    steps: list[dict] = []
    cumulative = {
        "n_miss": 0.0,
        "n_hit": 0.0,
        "n_inflight": 0.0,
        "saved_tool_s": 0.0,
        "inflight_wait_s": 0.0,
        "matched_producer_command_s": 0.0,
        "total_tool_s": 0.0,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"
    traj_path.write_text("")
    for epoch in range(epochs):
        for task in tasks:
            group = await _one_epoch(
                task=task,
                sampler=sampler,
                tcg=tcg,
                producers=producers,
                epoch=epoch,
                group_size=group_size,
                max_turns=max_turns,
                use_cache=True,
                join=True,
                sandbox=sandbox,
            )
            rewards = [float(row["reward"]) for row in group]
            advantages = grpo_advantages(rewards)
            for row, advantage in zip(group, advantages):
                append_trajectory(
                    str(traj_path),
                    {**row, "advantage": advantage, "tcg_identity": tcg.identity, "split": "train"},
                )
            completions = [_completion(row) for row in group]
            prompt = render_prompt(tokenizer, task, "")
            tokens, mask = build_token_batch(tokenizer, prompt, completions)
            result = grpo_lora_step(model, tokens, mask, advantages, optimizer=optimizer)
            sampler.version += 1
            cache = cache_step_summary(group)
            record = {
                "epoch": epoch,
                "task_id": task.task_id,
                "rewards": rewards,
                "advantages": advantages,
                "loss": result.loss,
                "grad_norm": result.grad_norm,
                "weight_delta": result.weight_delta,
                "policy_version": sampler.version,
                "commands": completions,
                "tcg": tcg.identity,
                "cache": cache,
                "cache_total": _add_cache_total(cumulative, cache),
            }
            steps.append(record)
            (out_dir / "grpo_steps.json").write_text(json.dumps(steps, indent=2))
            print(json.dumps({key: record[key] for key in record if key != "commands"}), flush=True)
    (out_dir / "grpo_steps.json").write_text(json.dumps(steps, indent=2))
    return steps


def _add_cache_total(total: dict, step: dict) -> dict:
    """Add one group's cache counts onto the run total and return a snapshot."""
    for key in total:
        total[key] += float(step[key])
    return dict(total)


def cache_step_summary(rows: list[dict]) -> dict:
    """Miss, hit, and in-flight counts plus tool seconds for one task group.

    ``saved_tool_s`` is execution time a join did not run again.
    ``inflight_wait_s`` is how long those joined calls waited.
    ``matched_producer_command_s`` is the original execution time of later
    persistent hits whose producer was recorded.
    """
    joined = inflight_stats(rows)
    by_epoch = epoch_stats(rows)
    epoch = next(iter(by_epoch.values()), {})
    return {
        "n_miss": joined["n_miss"],
        "n_hit": joined["n_hit"],
        "n_inflight": joined["n_inflight"],
        "saved_tool_s": joined["saved_tool_s"],
        "inflight_wait_s": joined["inflight_wait_s"],
        "matched_producer_command_s": epoch.get("matched_producer_command_s", 0.0),
        "total_tool_s": epoch.get("total_tool_s", 0.0),
    }


def _completion(row: dict) -> str:
    commands = [call["args"]["command"] for turn in row["turns"] for call in turn["calls"]]
    return "\n".join(commands) if commands else "DONE"
