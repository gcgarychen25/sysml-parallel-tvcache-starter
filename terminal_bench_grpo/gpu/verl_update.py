"""The veRL GRPO weight update.

``RayPPOTrainer`` calls ``actor_rollout_wg.update_actor(batch)`` after
``compute_advantage(..., adv_estimator='grpo')``. That update writes the new
policy and the hybrid engine reloads the sampler before the next step.
The Tool Call Graph is a separate process and is not part of this call.
"""

from __future__ import annotations

from typing import Any


def update_policy(actor_rollout_wg: Any, batch: Any) -> Any:
    """Run one veRL actor update and return the worker's metric proto.

    ``batch`` is the veRL ``DataProto`` that already holds token-level rewards
    and GRPO advantages. The full trainer builds that batch; this function is
    only the weight step plus the sampler reload veRL performs inside it.
    """
    if actor_rollout_wg is None:
        raise RuntimeError("actor_rollout_wg is required for a veRL GRPO update")
    if batch is None:
        raise RuntimeError("veRL update_actor requires the rollout DataProto")
    return actor_rollout_wg.update_actor(batch)
