# NERSC Qwen3.5-4B + LoRA `/generate` (G1-matched)

Copied from G1 Stage-1 (`serve_slora_vllm.py` + `serve_node.sh` + `dp_router.py`). SysML runs use these copies — **do not** PYTHONPATH the G1 repo.

## Locked model

- Base: `${OSWORLD_PSCRATCH_ROOT}/g1-scalecua211/Qwen3.5-4B` (override via `OSWORLD_MODEL_DIR`)
- Active LoRA: **ep2** = `${OSWORLD_PSCRATCH_ROOT}/g1-stage1-gen/runs/stage1-gpt55-5k-2ep-r64-p2/adapter` (override via `OSWORLD_EP2_DIR`)
- Endpoint: CUA-Lite `/generate` (not OpenAI chat)

## Launch (on Perlmutter, after MFA/`sshproxy`)

Minimal pattern (reuse G1 venv if present):

```bash
# on login node: allocate 1×A100-80GB interactive (OSWorld: 40 concurrent gens)
# Prefer an 80GB card so max-num-seqs=64 has KV headroom for 4B+LoRA.
WORK=$SCRATCH/sysml-osworld-4b-lora
mkdir -p "$WORK" && cd "$WORK"
# copy these three files from the Mac SysML repo into $WORK
#   serve_slora_vllm.py  dp_router.py  serve_node.sh
openssl rand -hex 24 > endpoint-token
printf 'ep2\n' > active-adapter.txt
# OSWorld only: bump batch width (serve_node default remains 32 for pilots)
export SYSML_MAX_NUM_SEQS=64
bash serve_node.sh "$WORK"
# tunnel router port 18186 → Mac, then:
#   SYSML_MODEL_BASE_URL=http://127.0.0.1:<local_port>
```

`serve_node.sh` still points at G1 pscratch paths for model/adapters/venv (shared read-only on NERSC). Only the **scripts** are SysML-owned copies.
