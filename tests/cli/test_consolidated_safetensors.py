# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify consistent `consolidated.safetensors*` support across registry and checkpoint preflight."""

import json
import struct
from types import MappingProxyType

import pytest

from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint
from ignition.registry import _snapshot_cached, resolve


def _write_safetensors(path, tensor_name="w"):
    payload = b"\x00\x00\x80\x3f" * 4
    header = json.dumps({
        tensor_name: {
            "dtype": "F32",
            "shape": [4],
            "data_offsets": [0, len(payload)],
        }
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return len(payload)


def _recipe():
    return Recipe(
        name="consolidated_test",
        served_model_name="Consolidated-Test",
        checkpoints=(
            Checkpoint(
                alias="consolidated",
                repository="example/consolidated",
                revision="a" * 40,
                architecture="ConsolidatedArch",
                stored_bytes=999,
                device_bytes=999,
            ),
        ),
        context=32768,
        page_tokens=128,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 20, 1 << 28)}),
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20),
    )


def test_consolidated_indexed_snapshot_caches_verifies_resolves_and_inspects(tmp_path):
    snap = tmp_path / "indexed"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"architectures": ["ConsolidatedArch"]}))
    shard = snap / "consolidated-00001-of-00001.safetensors"
    payload_bytes = _write_safetensors(shard, "layers.0.weight")
    (snap / "consolidated.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": payload_bytes},
        "weight_map": {"layers.0.weight": shard.name},
    }))

    assert _snapshot_cached(snap) is True
    resolved = resolve(str(snap), recipes=(_recipe(),))
    assert resolved.checkpoint.stored_bytes == payload_bytes
    assert resolved.cached(tmp_path / "hub") is True
    resolved.verify(tmp_path / "hub")

    inspected = inspect_indexed_checkpoint(snap)
    assert inspected.index_path == snap / "consolidated.safetensors.index.json"
    assert set(inspected.tensors) == {"layers.0.weight"}
    assert inspected.shard_paths == (shard,)

    # Missing shard marks snapshot uncached.
    shard.unlink()
    assert _snapshot_cached(snap) is False

    # Corrupt consolidated index fails verify() and inspect_indexed_checkpoint().
    (snap / "consolidated.safetensors.index.json").write_text("{corrupt")
    with pytest.raises(UsageError, match="unreadable safetensors index"):
        resolved.verify(tmp_path / "hub")
    with pytest.raises(CheckpointError):
        inspect_indexed_checkpoint(snap)


def test_consolidated_single_file_snapshot_caches_verifies_resolves_and_inspects(tmp_path):
    snap = tmp_path / "single"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"architectures": ["ConsolidatedArch"]}))
    weights = snap / "consolidated.safetensors"
    _write_safetensors(weights, "embed.weight")

    assert _snapshot_cached(snap) is True
    resolved = resolve(str(snap), recipes=(_recipe(),))
    assert resolved.checkpoint.stored_bytes == weights.stat().st_size
    assert resolved.cached(tmp_path / "hub") is True
    resolved.verify(tmp_path / "hub")

    inspected = inspect_indexed_checkpoint(snap)
    assert inspected.index_path is None
    assert set(inspected.tensors) == {"embed.weight"}
    assert inspected.shard_paths == (weights,)

    # Empty consolidated.safetensors is rejected by both _snapshot_cached and verify().
    weights.write_bytes(b"")
    assert _snapshot_cached(snap) is False
    with pytest.raises(UsageError, match="invalid safetensors file size"):
        resolved.verify(tmp_path / "hub")
