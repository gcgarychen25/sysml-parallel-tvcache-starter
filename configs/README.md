# Configs

| File / dir | Role |
| --- | --- |
| `experiment-tasks-tmax-easy8.txt` | Matched TMax-8 task IDs (8 valid tasks) |
| `osworld-designA-favored-8.txt` | OSWorld-8 Impress task list |
| `experiment-tasks.txt` | Exp A DeepSWE setup-in-instruction task list (10 tasks) |
| `models/*.env.example` | Per-cell environment templates — source with `set -a && source … && set +a`, then set your `SYSML_NERSC_USER` and `SYSML_REMOTE_ROOT` |
| `example.env` | Local env template → copy to gitignored `.env` |
| `model-gateway.Dockerfile` | Local Chat Completions gateway container image |

Primary model env templates:

- No-cache TMax: `models/qwen3.8-27b-tmax-easy10-pi.env.example` (set `SYSML_TASK_LIST=configs/experiment-tasks-tmax-easy8.txt`)
- Exp B sequential: `models/qwen3.8-27b-tmax-easy8-tvcache-seq.env.example`
- Exp C Design A: `models/qwen3.8-27b-tmax-easy8-tvcache-desA.env.example`
