"""Apple MLX GRPO for terminal-bench. This is not the GPU veRL trainer.

The local run used Qwen3-4B-Instruct-2507 4-bit, LoRA on the last 4 layers
at rank 8, 13 tasks, 8 rollouts, 10 epochs, and at most 2 turns. One
in-process cache stayed up for the whole run. Launch a short check with
``python -m terminal_bench_grpo.mlx.train``.
"""
