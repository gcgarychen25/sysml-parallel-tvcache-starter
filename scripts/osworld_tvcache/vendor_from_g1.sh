#!/usr/bin/env bash
# Copy G1 CUA-Lite + runtime into SysML vendor/ (does not modify G1).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
G1_ROOT="${G1_ROOT:?Set G1_ROOT to your local G1 checkout path}"
PINNED_LITE="${G1_ROOT}/artifacts/lite-scalecua-overfit-five-preflight/pinned-cua/lite"
RUNTIME="${G1_ROOT}/g1/runtime"
CONTRACTS="${G1_ROOT}/g1/contracts"

[[ -d "$PINNED_LITE" ]] || { echo "missing $PINNED_LITE" >&2; exit 2; }
[[ -d "$RUNTIME" ]] || { echo "missing $RUNTIME" >&2; exit 2; }

mkdir -p "$ROOT/vendor/cua-lite" "$ROOT/vendor/g1_runtime/g1/runtime/rollouts" "$ROOT/vendor/g1_runtime/g1/contracts"
rsync -a --delete "$PINNED_LITE/" "$ROOT/vendor/cua-lite/lite/"
# CUA path.py requires pyproject.toml sibling to lite/
if [[ ! -f "$ROOT/vendor/cua-lite/pyproject.toml" ]]; then
  cat > "$ROOT/vendor/cua-lite/pyproject.toml" <<'EOF'
[project]
name = "cua-lite-vendored"
version = "0.0.0"
description = "Vendored CUA-Lite tree for SysML OSWorld TVCache (not published)."
requires-python = ">=3.11"
EOF
fi

cp "$RUNTIME/bridge.py" "$RUNTIME/serving.py" "$RUNTIME/preflight.py" "$RUNTIME/runner.py" "$ROOT/vendor/g1_runtime/g1/runtime/"
# Prefer real package __init__ from G1 when present (exports matter).
[[ -f "$RUNTIME/__init__.py" ]] && cp "$RUNTIME/__init__.py" "$ROOT/vendor/g1_runtime/g1/runtime/__init__.py"
cp "$RUNTIME/rollouts/"*.py "$ROOT/vendor/g1_runtime/g1/runtime/rollouts/"
cp "$CONTRACTS/"*.py "$ROOT/vendor/g1_runtime/g1/contracts/"
if [[ -f "$G1_ROOT/g1/__init__.py" ]]; then
  cp "$G1_ROOT/g1/__init__.py" "$ROOT/vendor/g1_runtime/g1/__init__.py"
else
  printf '%s\n' '"""Vendored G1 package for SysML OSWorld CUA (copied; do not edit G1)."""' > "$ROOT/vendor/g1_runtime/g1/__init__.py"
fi
# Ensure runtime/rollouts stay importable even if G1 __init__ is empty/missing.
[[ -f "$ROOT/vendor/g1_runtime/g1/runtime/__init__.py" ]] || \
  printf '%s\n' '"""Vendored g1.runtime subset for SysML OSWorld CUA + TVCache."""' > "$ROOT/vendor/g1_runtime/g1/runtime/__init__.py"
[[ -f "$ROOT/vendor/g1_runtime/g1/runtime/rollouts/__init__.py" ]] || \
  printf '%s\n' '"""Vendored g1.runtime.rollouts."""' > "$ROOT/vendor/g1_runtime/g1/runtime/rollouts/__init__.py"
echo "vendored -> $ROOT/vendor/cua-lite and $ROOT/vendor/g1_runtime"
du -sh "$ROOT/vendor/cua-lite" "$ROOT/vendor/g1_runtime"
