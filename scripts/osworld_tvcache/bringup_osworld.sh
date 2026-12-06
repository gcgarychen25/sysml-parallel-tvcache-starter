#!/usr/bin/env bash
# Bring up GCP probe pool (STANDBY=40) + print NERSC 1×A100-80GB recipe for OSWorld.
# Never touches g1-*. Mac-side; IAP ssh to probe.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SMOKE="$ROOT/.local-smoke/osworld-tvcache"
TASK_LIST="$ROOT/configs/osworld-designA-favored-8.txt"
VM="${SYSML_OSWORLD_VM:-sysml-tvcache-osworld-probe}"
ZONE="${SYSML_OSWORLD_ZONE:-us-central1-b}"
MACHINE="${SYSML_OSWORLD_MACHINE:-n2-standard-32}"
mkdir -p "$SMOKE"

echo "[1/5] Start/resize probe $VM → $MACHINE (nested virt OSWorld pool)"
gcloud compute instances start "$VM" --zone="$ZONE" 2>/dev/null || true
# resize only when stopped; if running, leave type (operator can stop first)
CUR=$(gcloud compute instances describe "$VM" --zone="$ZONE" --format='get(machineType)' | awk -F/ '{print $NF}')
echo "  current machineType=$CUR"
if [[ "$CUR" != "$MACHINE" ]]; then
  echo "  resizing requires STOP — stopping then set-machine-type $MACHINE"
  gcloud compute instances stop "$VM" --zone="$ZONE"
  gcloud compute instances set-machine-type "$VM" --zone="$ZONE" --machine-type="$MACHINE"
  gcloud compute instances start "$VM" --zone="$ZONE"
fi
# wait SSH
for i in $(seq 1 30); do
  if gcloud compute ssh "$VM" --zone="$ZONE" --tunnel-through-iap --command="true" 2>/dev/null; then
    break
  fi
  sleep 5
done
IP=$(gcloud compute instances describe "$VM" --zone="$ZONE" --format='get(networkInterfaces[0].accessConfigs[0].natIP)')
echo "  IP=$IP"

echo "[2/5] Sync vendor + setup scripts + task list to probe"
gcloud compute scp --tunnel-through-iap --zone="$ZONE" --recurse \
  "$ROOT/vendor/g1_runtime" \
  "$ROOT/scripts/osworld_tvcache/setup_harbor_pool_impress.sh" \
  "$TASK_LIST" \
  "$VM":/tmp/sysml-osworld/

echo "[3/5] Bootstrap pool STANDBY=40 MAX_ACTIVE=40 VM=2c/2G + stage 8 Impress tasks"
gcloud compute ssh "$VM" --zone="$ZONE" --tunnel-through-iap --command="
  set -euo pipefail
  sudo mkdir -p /tmp/sysml-vendor
  sudo rm -rf /tmp/sysml-vendor/g1_runtime
  sudo cp -a /tmp/sysml-osworld/g1_runtime /tmp/sysml-vendor/
  sudo cp /tmp/sysml-osworld/setup_harbor_pool_impress.sh /tmp/setup_harbor_pool_impress.sh
  sudo cp /tmp/sysml-osworld/osworld-designA-favored-8.txt /tmp/osworld-tasks.txt
  sudo chmod +x /tmp/setup_harbor_pool_impress.sh
  export SYSML_POOL_STANDBY=40 SYSML_POOL_MAX_ACTIVE=40
  export SYSML_VM_CPU_CORES=2 SYSML_VM_RAM_SIZE=2G
  export G1_POOL_MAX_TOTAL_MODE=cap
  export SYSML_OSWORLD_TASK_LIST=/tmp/osworld-tasks.txt
  export SYSML_HARBOR_POOL_PY=/tmp/sysml-vendor/g1_runtime/g1/runtime/rollouts/harbor_pool.py
  bash /tmp/setup_harbor_pool_impress.sh '$IP'
"

echo "[4/5] Pull token + CA into $SMOKE/env"
TOKEN=$(gcloud compute ssh "$VM" --zone="$ZONE" --tunnel-through-iap \
  --command='sudo cat /etc/sysml-harbor/pool.token')
gcloud compute scp --tunnel-through-iap --zone="$ZONE" \
  "$VM":/etc/sysml-harbor/tls.crt "$SMOKE/pool.crt" || true
cat > "$SMOKE/env" <<EOF
# Auto-written by bringup_osworld.sh — do not commit
SYSML_OSWORLD_POOL_URL=https://${IP}:443
G1_POOL_AUTH_TOKEN=${TOKEN}
SYSML_OSWORLD_POOL_CA=${SMOKE}/pool.crt
SYSML_MODEL_BASE_URL=http://127.0.0.1:PLACEHOLDER_TUNNEL_PORT
OPENAI_API_KEY=EMPTY
SYSML_PROCESSOR_PATH=/tmp/sysml-qwen35-4b-processor
SYSML_OSWORLD_THINKING=1
SYSML_OSWORLD_MAX_STEPS=30
SYSML_OSWORLD_TEMPERATURE=0.0
SYSML_POOL_STANDBY=40
SYSML_POOL_MAX_ACTIVE=40
EOF
echo "  wrote $SMOKE/env (fill SYSML_MODEL_BASE_URL after NERSC tunnel)"

echo "[5/5] NERSC recipe (run separately after sshproxy MFA)"
cat <<'EOF'
# On Perlmutter login (prefer 80GB A100):
#   salloc -A m4999 -C gpu --qos=interactive --nodes=1 --gpus-per-node=1 \
#     --cpus-per-task=32 --mem=80G -t 02:00:00 -J sysml-osworld-4b
# Then on the allocated node (srun --pty bash):
#   WORK=$SCRATCH/sysml-osworld-4b-lora
#   mkdir -p "$WORK" && cd "$WORK"
#   # sync scripts/osworld_tvcache/nersc/* from Mac
#   export SYSML_MAX_NUM_SEQS=64   # OSWorld only; pilots keep default 32
#   printf 'ep2\n' > active-adapter.txt
#   test -s endpoint-token || openssl rand -hex 24 > endpoint-token
#   bash serve_node.sh "$WORK"
# Prefer a node whose nvidia-smi shows ~81920 MiB total.
# Tunnel: ssh -N -L 30012:<nid>:18186 perlmutter
# Then set SYSML_MODEL_BASE_URL=http://127.0.0.1:30012 and OPENAI_API_KEY=$(cat endpoint-token)
#
# Wait until pool /status ready_standby≈40 before launching the wave.
# Monitor: bash scripts/osworld_tvcache/monitor_osworld.sh
# Run:     python scripts/osworld_tvcache/run_osworld_wave.py --mode all --k 5
EOF
echo "BRINGUP_GCP_DONE ip=$IP"
