"""GRPO advantages for one group of terminal-bench rollouts.

veRL's ``compute_grpo_outcome_advantage`` with ``norm_adv_by_std_in_grpo=False``
is this group-mean centering (Dr.GRPO / the TVCache training loop). The paper
4B yaml sets that flag so the veRL trainer and this function agree.
Std-normalization is off: rewards ``[1, 0, 1, 0]`` become ``[+0.5, -0.5, +0.5, -0.5]``.
"""

from __future__ import annotations


def grpo_advantages(rewards: list[float]) -> list[float]:
    """Center rewards by the group mean. One group is the k rollouts of one task."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]


def grpo_advantages_verl(rewards: list[float], *, norm_by_std: bool = False) -> list[float]:
    """Same estimator through veRL when it is installed, otherwise :func:`grpo_advantages`.

    ``norm_by_std`` defaults to False so the numbers match the paper yaml.
    """
    if norm_by_std:
        raise ValueError("Terminal-bench GRPO in this repo does not divide by the group std")
    try:
        import numpy as np
        import torch
        from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    except ImportError:
        return grpo_advantages(rewards)
    if not rewards:
        return []
    scores = torch.tensor([[reward] for reward in rewards], dtype=torch.float32)
    mask = torch.ones_like(scores)
    index = np.zeros(len(rewards), dtype=object)
    advantages, _returns = compute_grpo_outcome_advantage(
        token_level_rewards=scores,
        response_mask=mask,
        index=index,
        norm_adv_by_std_in_grpo=False,
    )
    return [float(advantages[i, 0]) for i in range(len(rewards))]
