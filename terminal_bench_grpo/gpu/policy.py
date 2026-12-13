"""veRL actor update. Sampling stays inside the GPU agent loop."""

from __future__ import annotations

from typing import Optional

from terminal_bench_grpo.tb_tasks import TbTask


class VerlActorPolicy:
    """One veRL actor update when a worker group is already alive.

    The job script does not call this object. ``gpu.train`` execs veRL's
    ``main_ppo``, and ``update_actor`` steps the weights there.
    """

    def __init__(self, actor_rollout_wg=None):
        self.actor_rollout_wg = actor_rollout_wg
        self.version = 0
        self.sampler_version = 0

    async def sample(self, task: TbTask, trial: int) -> Optional[list[str]]:
        """veRL samples inside the agent loop, so this method is not used."""
        del task, trial
        raise RuntimeError("veRL samples inside terminal_bench_grpo.gpu.agent_loop")

    async def update(self, rows: list[dict], grouped_advantages: list[list[float]]) -> None:
        """Step the attached veRL actor and bump the sampler version."""
        del rows, grouped_advantages
        if self.actor_rollout_wg is None:
            raise RuntimeError(
                "No veRL actor worker group is attached. "
                "Launch scripts/gpu/run_tb_grpo_nersc.sbatch on a GPU node."
            )
        from terminal_bench_grpo.gpu.verl_update import update_policy

        update_policy(self.actor_rollout_wg, None)
        self.version += 1
        self.sampler_version = self.version
