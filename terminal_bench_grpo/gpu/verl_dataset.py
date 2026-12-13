"""veRL dataset that keeps the TCG server up across steps.

``on_batch_end`` is the trainer hook after each GRPO update. It does not
restart tvcache. Warm sandboxes are filled in the agent-loop worker.
"""

from __future__ import annotations

from verl.utils.dataset.rl_dataset import RLHFDataset

from terminal_bench_grpo.grpo.session import note_step_boundary


class TerminalBenchDataset(RLHFDataset):
    """RLHF rows for terminal-bench. The class exists so the step hook is ours."""

    def on_batch_end(self, batch=None) -> None:
        """Record that a GRPO step finished. The cache process stays up."""
        del batch
        note_step_boundary()
