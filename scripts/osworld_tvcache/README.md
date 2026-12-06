# OSWorld TVCache pass@5 (isolated from TMax/Pi waves)

**Does not** use `scripts/run_harbor_wave.sh`. Goal: Impress auto-save × pass@5 · **none** vs **sequential** · primary metric = **Harbor `session.step` RPC time only** (excludes Docker/qcow2/VM/reset/verify).

## Layout (SysML-only; G1 not on PYTHONPATH)

| Path | Role |
| --- | --- |
| `vendor/cua-lite/` | Copied pinned CUA-Lite `lite/` from G1 |
| `vendor/g1_runtime/` | Copied G1 Harbor pool client/runner/bridge/serving |
| `parallel_tvcache/cua/` | Sequential TVCache wrap on `session.step` + metrics |
| `scripts/osworld_tvcache/run_pass5_impress.py` | pass@5 orchestrator |
| `.local-smoke/osworld-tvcache/` | Local outputs (gitignored via `.local-smoke/`) |

Refresh vendored trees (G1 unchanged): `bash scripts/osworld_tvcache/vendor_from_g1.sh`

## Defaults (locked)

- Model: **Qwen3.5-4B + LoRA ep2** (match G1 Stage-1)
- NERSC pilot default: `--max-num-seqs 32`. OSWorld only: export `SYSML_MAX_NUM_SEQS=64` on **1×A100-80GB**
- OSWorld (opt-in via `bringup_osworld.sh` / `run_osworld_wave.py`): **8 Impress** · one wave 8×k=5=40 · does **not** change `run_pass5_impress.py` or TMax/`run_harbor_wave.sh`
- Pool setup defaults stay **STANDBY=5 / MAX_ACTIVE=5** (pass@5 pilot). OSWorld bringup exports 40/40 + `G1_POOL_MAX_TOTAL_MODE=cap`
- Concurrency **A**: **k=5** per task (cross-rollout TVCache). Not Design-A within-turn parallel tools.
- Pilot task (historical): Impress `2cd43775-7085-45d8-89fa-9e35c0a915cf`
- Success: timing compare only (reward ignored)

## GCP cost (concurrency A)

Reuse/resize **`sysml-tvcache-osworld-probe` only** (never `g1-*`):

| Machine | Approx on-demand | Notes |
| --- | --- | --- |
| `n2-standard-16` | ~$0.8/hr | Tight for 5× QEMU desktops |
| `n2-standard-32` | ~$1.6/hr | Matches G1 pool sizing; prefer for pass@5 |

A 2–4 hour timed pair (none+seq) ≈ **$3–7** GCP CPU. Stop VM when idle (`gcloud compute instances stop …`). Disk/qcow2 cache persists.

## Run order

1. **NERSC:** copy `scripts/osworld_tvcache/nersc/*` to `$SCRATCH/sysml-osworld-4b-lora`, run `bash serve_node.sh "$WORK"`, tunnel router `:18186` → Mac `SYSML_MODEL_BASE_URL`.
2. **GCP:** resize/start **only** `sysml-tvcache-osworld-probe` to `n2-standard-32`, scp `vendor/g1_runtime` + `setup_harbor_pool_impress.sh`, run pool bootstrap (`SYSML_POOL_STANDBY=40` for OSWorld), put URL+token in env.
3. **Mac:**

```bash
set -a && source .local-smoke/osworld-tvcache/env && set +a
export PYTHONPATH="$PWD/vendor/g1_runtime:$PWD/vendor/cua-lite:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/osworld_tvcache/run_pass5_impress.py --mode both --k 5
```

Outputs: `.local-smoke/osworld-tvcache/pass5/{none,sequential}/tvcache-step-summary.json` and `compare-none-vs-sequential.json`.

## Metric

`tool_wait_saved_rate` from step RPC jsonl — **not** end-to-end wall clock (model time + reset excluded from TVCache claim).
