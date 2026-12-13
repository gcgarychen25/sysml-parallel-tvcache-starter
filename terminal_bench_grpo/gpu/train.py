"""Launch veRL GRPO for terminal-bench. This is the GPU trainer.

The process execs ``verl.trainer.main_ppo``. It does not start or stop
tvcache-rust; ``scripts/gpu/run_tb_grpo_nersc.sbatch`` owns that server.
The Apple run is ``python -m terminal_bench_grpo.mlx.train``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from terminal_bench_grpo.grpo.dataset import write_tb_parquet
from terminal_bench_grpo.tb_tasks import load_tasks

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("tb_grpo_4b.yaml")


def _paper_knobs(document: dict, args: argparse.Namespace) -> dict:
    """Read epochs, batch, and group size from the yaml unless the CLI overrides them."""
    data = document.get("data") or {}
    trainer = document.get("trainer") or {}
    rollout = document["actor_rollout_ref"]["rollout"]
    model = document["actor_rollout_ref"]["model"]["path"]
    return {
        "epochs": args.epochs if args.epochs is not None else int(trainer.get("total_epochs", 10)),
        "batch_size": args.batch_size if args.batch_size is not None else int(data.get("train_batch_size", 4)),
        "group_size": args.group_size if args.group_size is not None else int(rollout.get("n", 8)),
        "model": model,
        "max_tasks": args.max_tasks,
        "tasks_root": Path(args.tasks_root),
        "tvcache_host": args.tvcache_host,
        "tvcache_port": args.tvcache_port,
    }


def launch_verl(document: dict, args: argparse.Namespace, knobs: dict) -> None:
    """Exec veRL GRPO. The trainer reloads the sampler after each ``update_actor``."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(knobs["tasks_root"], knobs["max_tasks"])
    parquet = write_tb_parquet(tasks, out_dir / "train.parquet")
    config_dir = DEFAULT_CONFIG.parent.resolve()
    command = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={config_dir}",
        "--config-name=tb_grpo_4b",
        f"data.train_files={parquet}",
        f"data.val_files={parquet}",
        f"data.train_batch_size={knobs['batch_size']}",
        f"data.max_response_length={document['data']['max_response_length']}",
        f"trainer.total_epochs={knobs['epochs']}",
        f"trainer.n_gpus_per_node={args.gpus}",
        f"actor_rollout_ref.model.path={knobs['model']}",
        f"actor_rollout_ref.rollout.n={knobs['group_size']}",
        "algorithm.adv_estimator=grpo",
        "algorithm.norm_adv_by_std_in_grpo=false",
        f"actor_rollout_ref.rollout.multi_turn.tool_config_path={config_dir / 'bash_tool_config.yaml'}",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={config_dir / 'agent_loop_config.yaml'}",
        f"custom_reward_function.path={ROOT / 'terminal_bench_grpo' / 'grpo' / 'reward.py'}",
        "custom_reward_function.name=compute_score",
        f"data.custom_cls.path={config_dir / 'verl_dataset.py'}",
        "data.custom_cls.name=TerminalBenchDataset",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "vendor" / "verl"), env.get("PYTHONPATH", "")]
    )
    env["TB_USE_CACHE"] = "0" if args.no_cache else "1"
    env["TB_GROUP_SIZE"] = str(knobs["group_size"])
    env["TVCACHE_HOST"] = knobs["tvcache_host"]
    env["TVCACHE_PORT"] = str(knobs["tvcache_port"])
    env["TB_TRAJ_PATH"] = str(out_dir / "trajectories.jsonl")
    env.setdefault("CONTAINER_MGR_URL", "http://127.0.0.1:9901")
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def main() -> None:
    """Parse the GPU flags and exec veRL."""
    parser = argparse.ArgumentParser(description="GPU terminal-bench GRPO via veRL")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/tb-grpo"))
    parser.add_argument("--tasks-root", default="vendor/container-manager/tasks_medium_network_skip")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--tvcache-host", default="127.0.0.1")
    parser.add_argument("--tvcache-port", type=int, default=7878)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    document = yaml.safe_load(args.config.read_text())
    launch_verl(document, args, _paper_knobs(document, args))


if __name__ == "__main__":
    main()
