"""Fixed Terminal-Bench cache identity. Set before trials; never inspect live."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import PurePosixPath


def approved_read_paths(raw: str) -> frozenset[str]:
    """Parse TB_CACHE_READ_PATHS as normalized absolute image-baked files."""
    paths = json.loads(raw)
    if not isinstance(paths, list) or not paths or any(
        not isinstance(path, str) or not path.startswith("/") or str(PurePosixPath(path)) != path
        or ".." in PurePosixPath(path).parts for path in paths
    ):
        raise ValueError("TB_CACHE_READ_PATHS must list normalized absolute paths to initial task files")
    if any(PurePosixPath(path).parts[1:2] in {("proc",), ("dev",), ("sys",), ("run",)}
           for path in paths):
        raise ValueError("Virtual system and runtime files cannot be approved")
    return frozenset(paths)


def declared_mounts(raw: str) -> tuple[str, ...]:
    """Parse TB_CACHE_MOUNTS. Empty means every approved path is image-baked."""
    mounts = json.loads(raw)
    if not isinstance(mounts, list) or any(
        not isinstance(mount, str) or not mount.startswith("/") or str(PurePosixPath(mount)) != mount
        or ".." in PurePosixPath(mount).parts for mount in mounts
    ):
        raise ValueError("TB_CACHE_MOUNTS must be a JSON array of normalized absolute mount points")
    return tuple(mounts)


def image_baked_paths(paths: Iterable[str], mounts: Iterable[str]) -> frozenset[str]:
    """Drop approved paths that live under a declared bind mount."""
    mount_roots = tuple(PurePosixPath(mount) for mount in mounts if mount)
    return frozenset(
        path for path in paths
        if not any(PurePosixPath(path).is_relative_to(mount) for mount in mount_roots)
    )


def cache_task_key(namespace: str, image_id: str, instruction: str, user: str) -> str:
    """Stable TCG task id. Uses the task image digest, never a live container id."""
    if not namespace or not image_id:
        raise ValueError("TB_CACHE_NAMESPACE and TB_CACHE_IMAGE_ID must be set before the run")
    return "terminal-bench-initial-read-v1:" + hashlib.sha256(
        json.dumps([namespace, image_id, instruction, user]).encode()
    ).hexdigest()


def load_fixed_image_id() -> str:
    """Return the image digest captured once before Harbor/TB starts trials."""
    image_id = os.environ.get("TB_CACHE_IMAGE_ID", "").strip()
    if not image_id:
        raise RuntimeError(
            "Set TB_CACHE_IMAGE_ID to the task image digest before launch. "
            "Do not inspect or hard-code a live container id; each trial has a new one."
        )
    return image_id
