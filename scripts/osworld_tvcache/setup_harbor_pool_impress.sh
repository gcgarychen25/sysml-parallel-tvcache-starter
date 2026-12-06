#!/usr/bin/env bash
# Bootstrap an impress-only Harbor OSWorld pool on sysml-tvcache-osworld-probe.
# Run ON the GCP probe VM (IAP ssh). Does not touch g1-* VMs or the G1 repo.
set -euo pipefail

STATIC_IP="${1:?Usage: setup_harbor_pool_impress.sh STATIC_IP}"
HARBOR_ROOT="${SYSML_HARBOR_ROOT:-/opt/sysml-harbor}"
HARBOR_REV="${SYSML_HARBOR_REV:-39c2219a41b3caa7a689cef1882263b5a93ae93f}"
IMAGE_TAG="${SYSML_HARBOR_IMAGE:-sysml-harbor-osworld:39c2219a}"
TASK_APP="${SYSML_OSWORLD_APP:-libreoffice_impress}"
TASK_ID="${SYSML_OSWORLD_TASK_ID:-2cd43775-7085-45d8-89fa-9e35c0a915cf}"
# Optional task list file (app\tid\tlabel per line). Pilot = single TASK_ID if unset.
TASK_LIST_FILE="${SYSML_OSWORLD_TASK_LIST:-}"
# Defaults keep single-task pass@5 pilots cheap (k=5). OSWorld bringup exports 40/40/2c/2G.
STANDBY="${SYSML_POOL_STANDBY:-5}"
MAX_ACTIVE="${SYSML_POOL_MAX_ACTIVE:-5}"
VM_CPU="${SYSML_VM_CPU_CORES:-4}"
VM_RAM="${SYSML_VM_RAM_SIZE:-4G}"

# Prefer a vendored harbor_pool.py shipped with this repo (scp'd onto the VM).
# Fallback: copy from /tmp/sysml-vendor if present.
POOL_PY_SRC="${SYSML_HARBOR_POOL_PY:-}"
if [[ -z "$POOL_PY_SRC" ]]; then
  for cand in \
    "$(cd "$(dirname "$0")/../.." && pwd)/vendor/g1_runtime/g1/runtime/rollouts/harbor_pool.py" \
    /tmp/sysml-vendor/g1_runtime/g1/runtime/rollouts/harbor_pool.py \
    "$HARBOR_ROOT/pool/harbor_pool.py"
  do
    if [[ -f "$cand" ]]; then POOL_PY_SRC="$cand"; break; fi
  done
fi
[[ -n "$POOL_PY_SRC" && -f "$POOL_PY_SRC" ]] || {
  echo "harbor_pool.py not found. scp vendor/g1_runtime onto the VM first." >&2
  exit 2
}

echo "[1/7] Verify nested KVM and grow root filesystem if disk was enlarged"
test -c /dev/kvm
if command -v growpart >/dev/null 2>&1; then
  ROOT_PART=$(findmnt -n -o SOURCE /)
  ROOT_DISK=$(lsblk -no pkname "$ROOT_PART" | head -n1)
  PART_NUM=$(cat "/sys/class/block/$(basename "$ROOT_PART")/partition" 2>/dev/null || true)
  if [[ -n "$ROOT_DISK" && -n "$PART_NUM" ]]; then
    sudo growpart "/dev/$ROOT_DISK" "$PART_NUM" || true
    sudo resize2fs "$ROOT_PART" || true
  fi
fi
df -h /

echo "[2/7] Ensure pinned Harbor checkout and uv under $HARBOR_ROOT"
sudo mkdir -p "$HARBOR_ROOT/tasks" "$HARBOR_ROOT/download-cache" "$HARBOR_ROOT/pool" /etc/sysml-harbor
sudo chown -R "$(id -u):$(id -g)" "$HARBOR_ROOT"
if [[ ! -d "$HARBOR_ROOT/harbor/.git" ]]; then
  git init -q "$HARBOR_ROOT/harbor"
  git -C "$HARBOR_ROOT/harbor" fetch --depth=1 https://github.com/harbor-framework/harbor.git "$HARBOR_REV"
  git -C "$HARBOR_ROOT/harbor" checkout --detach FETCH_HEAD
fi
test "$(git -C "$HARBOR_ROOT/harbor" rev-parse HEAD)" = "$HARBOR_REV"
UV="$HARBOR_ROOT/bin/uv"
if [[ ! -x "$UV" ]]; then
  curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HARBOR_ROOT/bin" sh
fi

echo "[3/7] Build shared Harbor OSWorld worker image once ($IMAGE_TAG)"
if ! sudo docker image inspect "$IMAGE_TAG" >/dev/null 2>&1; then
  ENV_DIR="$HARBOR_ROOT/harbor/adapters/osworld/src/osworld/task-template/environment"
  sed 's|^COPY --chmod=755 \(.*\) \(.*\)$|COPY \1 \2\nRUN chmod 755 \2|' "$ENV_DIR/Dockerfile" > /tmp/sysml-osworld.Dockerfile
  sudo docker build -t "$IMAGE_TAG" -f /tmp/sysml-osworld.Dockerfile "$ENV_DIR"
fi
sudo docker volume create sysml-harbor-osworld-cache >/dev/null

echo "[4/7] Stage OSWorld task(s)"
# Harbor `osworld --task-ids` wants bare UUIDs (space-separated), not app/uuid.
TASK_APPS=()
TASK_IDS=()
if [[ -n "$TASK_LIST_FILE" && -f "$TASK_LIST_FILE" ]]; then
  while IFS=$'\t' read -r app tid _rest || [[ -n "${app:-}" ]]; do
    [[ -z "${app:-}" || "$app" =~ ^# ]] && continue
    TASK_APPS+=("$app")
    TASK_IDS+=("$tid")
  done < "$TASK_LIST_FILE"
fi
if [[ ${#TASK_IDS[@]} -eq 0 ]]; then
  TASK_APPS=("$TASK_APP")
  TASK_IDS=("$TASK_ID")
fi
echo "Staging ${#TASK_IDS[@]} task(s)"
NEED_IDS=()
for i in "${!TASK_IDS[@]}"; do
  app="${TASK_APPS[$i]}"
  tid="${TASK_IDS[$i]}"
  tdir="$HARBOR_ROOT/tasks/${app}__${tid}"
  if [[ ! -f "$tdir/tests/osworld_task.json" ]]; then
    NEED_IDS+=("$tid")
  else
    echo "  already staged: $tdir"
  fi
done
if [[ ${#NEED_IDS[@]} -gt 0 ]]; then
  (cd "$HARBOR_ROOT/harbor/adapters/osworld" && \
    "$UV" run --locked osworld --output-dir "$HARBOR_ROOT/tasks" --task-ids "${NEED_IDS[@]}")
fi
for i in "${!TASK_IDS[@]}"; do
  app="${TASK_APPS[$i]}"
  tid="${TASK_IDS[$i]}"
  tdir="$HARBOR_ROOT/tasks/${app}__${tid}"
  test -f "$tdir/tests/osworld_task.json" || { echo "Missing staged task: $tdir" >&2; exit 3; }
  echo "  OK $tdir"
done

echo "[5/7] Install FastAPI/uvicorn pool runtime venv + harbor_pool.py"
if [[ ! -x "$HARBOR_ROOT/pool-venv/bin/uvicorn" ]]; then
  "$UV" venv "$HARBOR_ROOT/pool-venv" --python 3.12
  "$UV" pip install --python "$HARBOR_ROOT/pool-venv/bin/python" fastapi==0.119.1 uvicorn==0.34.0 pydantic==2.12.3
fi
mkdir -p "$HARBOR_ROOT/pool"
cp "$POOL_PY_SRC" "$HARBOR_ROOT/pool/harbor_pool.py"

echo "[6/7] Generate pinned self-signed TLS certificate for $STATIC_IP"
if [[ ! -f /etc/sysml-harbor/tls.crt || ! -f /etc/sysml-harbor/tls.key ]]; then
  sudo openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout /etc/sysml-harbor/tls.key \
    -out /etc/sysml-harbor/tls.crt \
    -days 90 \
    -subj "/CN=$STATIC_IP" \
    -addext "subjectAltName=IP:$STATIC_IP,IP:127.0.0.1"
  sudo chmod 600 /etc/sysml-harbor/tls.key
  sudo chmod 644 /etc/sysml-harbor/tls.crt
fi

echo "[7/7] Install and start sysml-harbor-pool systemd service on TCP 443 (standby=$STANDBY)"
if [[ ! -s /etc/sysml-harbor/pool.token ]]; then
  sudo sh -c 'umask 077 && openssl rand -hex 32 > /etc/sysml-harbor/pool.token'
fi
AUTH_TOKEN="$(sudo cat /etc/sysml-harbor/pool.token)"
sudo tee /etc/sysml-harbor/pool.env >/dev/null <<EOF
G1_HARBOR_ROOT=$HARBOR_ROOT
G1_HARBOR_TASKS_DIR=$HARBOR_ROOT/tasks
G1_HARBOR_SRC_DIR=$HARBOR_ROOT/harbor/adapters/osworld/src
G1_HARBOR_DOWNLOAD_CACHE=$HARBOR_ROOT/download-cache
G1_HARBOR_IMAGE=$IMAGE_TAG
G1_HARBOR_CACHE_VOLUME=${SYSML_HARBOR_CACHE_VOLUME:-harbor-osworld-cache}
G1_POOL_MAX_ACTIVE=$MAX_ACTIVE
G1_POOL_STANDBY=$STANDBY
G1_VM_CPU_CORES=$VM_CPU
G1_VM_RAM_SIZE=$VM_RAM
G1_POOL_MAX_TOTAL_MODE=${G1_POOL_MAX_TOTAL_MODE:-sum}
G1_POOL_AUTH_TOKEN=$AUTH_TOKEN
EOF
sudo chmod 600 /etc/sysml-harbor/pool.env

sudo tee /etc/systemd/system/sysml-harbor-pool.service >/dev/null <<EOF
[Unit]
Description=SysML Harbor OSWorld Impress Pool (OSWorld / pass@5)
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=simple
WorkingDirectory=$HARBOR_ROOT/pool
EnvironmentFile=/etc/sysml-harbor/pool.env
ExecStart=$HARBOR_ROOT/pool-venv/bin/uvicorn harbor_pool:app --host 0.0.0.0 --port 443 --timeout-keep-alive 75 --ssl-certfile /etc/sysml-harbor/tls.crt --ssl-keyfile /etc/sysml-harbor/tls.key
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable sysml-harbor-pool.service
sudo systemctl restart sysml-harbor-pool.service
sleep 3
sudo systemctl is-active sysml-harbor-pool.service
echo "SYSML_OSWORLD_POOL_URL=https://${STATIC_IP}:443"
echo "G1_POOL_AUTH_TOKEN=${AUTH_TOKEN}"
echo "SETUP_SYSML_HARBOR_POOL_DONE"
