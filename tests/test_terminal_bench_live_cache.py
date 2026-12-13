"""Identity for Terminal-Bench reads is fixed before trials, not inspected live."""

from __future__ import annotations

import os
from unittest import mock

import pytest

from terminal_bench_grpo.terminal_bench_cache_scope import (
    approved_read_paths,
    cache_task_key,
    declared_mounts,
    image_baked_paths,
    load_fixed_image_id,
)


def test_cache_key_uses_image_digest_not_container_id():
    first = cache_task_key("job-seq", "sha256:abc", "solve the task", "")
    same_image = cache_task_key("job-seq", "sha256:abc", "solve the task", "")
    other_container_would_collide_if_used = cache_task_key(
        "job-seq", "sha256:abc", "solve the task", ""
    )
    other_image = cache_task_key("job-seq", "sha256:def", "solve the task", "")
    assert first == same_image == other_container_would_collide_if_used
    assert first != other_image


def test_load_fixed_image_id_rejects_missing_env():
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="TB_CACHE_IMAGE_ID"):
            load_fixed_image_id()


def test_load_fixed_image_id_reads_env():
    with mock.patch.dict(os.environ, {"TB_CACHE_IMAGE_ID": " sha256:fixed "}, clear=True):
        assert load_fixed_image_id() == "sha256:fixed"


def test_image_baked_paths_drop_declared_mounts_only():
    paths = approved_read_paths('["/app/alice_calendar.ics", "/logs/run.txt"]')
    mounts = declared_mounts('["/logs"]')
    assert image_baked_paths(paths, mounts) == frozenset({"/app/alice_calendar.ics"})
    assert image_baked_paths(paths, ()) == paths
