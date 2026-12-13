"""Trace-driven replay of tool-call logs through TVCache designs.

Record once (cache OFF, every tool executed, real latencies), then replay the
same calls through each cache configuration offline. See
``docs/replay_simulator.md`` for the model and assumptions, and
``scripts/replay/`` for the command-line tools.

Modules: ``calls`` (extraction), ``commands`` (keys, read-only rules, command
classes), ``simulate`` (cache model), ``metrics`` (Table 2 style summaries),
``regime`` (latency-regime diagnostic), ``public`` (public trace import).
"""
