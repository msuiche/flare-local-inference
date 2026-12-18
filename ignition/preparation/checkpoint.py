# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate checkpoint metadata without importing torch or reading tensor payloads.

Tensor transfer belongs to b12x.loader.DirectWeightSession. Its manifest reader
requires a CUDA session; this preflight runs before CUDA initialization.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ignition.declaration import CheckpointOverlay


class CheckpointError(ValueError):
    """Checkpoint metadata does not satisfy the prepared model's contract."""


@dataclass(frozen=True, slots=True)
class TensorMetadata:
    name: str
    shard: str
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def component(self) -> str:
        if self.name.startswith("mtp."):
            return "mtp"
        if ".ngram_embedding." in self.name:
            return "ple_tables"
        if self.name.startswith("model.visual."):
            return "vision"
        if ".mlp.experts." in self.name:
            return "decoder_experts"
        return "decoder_other"


@dataclass(frozen=True, slots=True)
class ShardMetadata:
    path: str
    file_size: int
    header_size: int
    header_sha256: str
    tensor_count: int


@dataclass(frozen=True, slots=True)
class IndexedCheckpoint:
    snapshot: Path
    tensors: Mapping[str, TensorMetadata]
    shards: tuple[ShardMetadata, ...]

    @property
    def shard_paths(self) -> tuple[Path, ...]:
        return tuple(self.snapshot / shard.path for shard in self.shards)

    @property
    def index_path(self) -> Path | None:
        return safetensors_index_path(self.snapshot)

    @property
    def metadata_path(self) -> Path:
        return self.snapshot


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_json(raw: bytes, source: str) -> dict:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise CheckpointError(f"{source}: {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"{source}: expected a JSON object")
    return value


_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1,
                "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4, "I64": 8}


def _read_header(path: Path, shard: str) -> tuple[ShardMetadata, dict[str, TensorMetadata]]:
    from .checkpoint_source import source_for

    remote = source_for(path)
    if remote is not None:
        name = remote.name(path)
        size = remote.files[name]["bytes"]
        content = remote.headers[name]
        prefix, raw = content[:8], content[8:]
        length = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or length == 0 or length > 100 << 20 or length > size - 8 or len(raw) != length:
            raise CheckpointError(f"{shard}: invalid remote safetensors header")
    else:
        with path.open("rb", buffering=0) as source:
            size = os.fstat(source.fileno()).st_size
            prefix = source.read(8)
            if len(prefix) != 8:
                raise CheckpointError(f"{shard}: truncated safetensors length")
            length = int.from_bytes(prefix, "little")
            if length == 0 or length > 100 << 20 or length > size - 8:
                raise CheckpointError(f"{shard}: invalid safetensors header length")
            raw = source.read(length)
            if len(raw) != length:
                raise CheckpointError(f"{shard}: truncated safetensors header")
    header = _parse_json(raw, shard)
    tensors = {}
    data_start = 8 + length
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(not isinstance(v, str) for v in entry.values()):
                raise CheckpointError(f"{shard}: invalid safetensors metadata")
            continue
        if not name or not isinstance(entry, dict):
            raise CheckpointError(f"{shard}: invalid tensor entry {name!r}")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        dtype = entry.get("dtype")
        if (
            not isinstance(shape, list) or any(type(v) is not int or v < 0 for v in shape)
            or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(v) is not int or v < 0 for v in offsets)
            or not isinstance(dtype, str) or dtype not in _DTYPE_BYTES
        ):
            raise CheckpointError(f"{shard}: invalid shape, dtype, or offsets for {name}")
        start, end = offsets
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        if end - start != nbytes or end > size - data_start:
            raise CheckpointError(f"{shard}: invalid byte range for {name}")
        tensors[name] = TensorMetadata(
            name, shard, data_start + start, nbytes, tuple(shape), dtype
        )
    end = data_start
    for tensor in sorted(tensors.values(), key=lambda value: (value.offset, value.nbytes)):
        if tensor.offset != end:
            raise CheckpointError(f"{shard}: overlap or hole at {tensor.name}")
        end += tensor.nbytes
    if end != size:
        raise CheckpointError(f"{shard}: tensor ranges do not cover the file")
    metadata = ShardMetadata(shard, size, length, hashlib.sha256(raw).hexdigest(), len(tensors))
    return metadata, tensors


def inspect_indexed_checkpoint(snapshot: str | Path) -> IndexedCheckpoint:
    """Read indexed safetensors geometry and validate byte ranges without CUDA.

    Model recipes validate configuration, tensor names and expected precision.
    The direct loader revalidates source file identity before moving payloads.
    """
    snapshot = Path(snapshot).expanduser().absolute()
    from .checkpoint_source import source_for

    remote = source_for(snapshot)
    container = snapshot / "manifest.json"
    if container.is_file():
        description = _parse_json(container.read_bytes(), "manifest.json")
        if description.get("schema") == "lil-mxfp4-csf-checkpoint/1":
            from .csf_checkpoint import inspect_mxfp4_csf

            return inspect_mxfp4_csf(snapshot, description)
    index_path = safetensors_index_path(snapshot)
    if index_path is None:
        single = safetensors_single_path(snapshot, remote)
        if single is not None:
            shard, tensors = _read_header(single, single.name)
            return IndexedCheckpoint(snapshot, MappingProxyType(tensors), (shard,))
        index_path = snapshot / "model.safetensors.index.json"
    index = _parse_json(index_path.read_bytes(), index_path.name)
    return _inspect_indexed_checkpoint(snapshot, index, source=index_path.name)


def parse_safetensors_index(
    index: object,
    source: str,
    *,
    require_shards: bool = False,
    require_positive_total_size: bool = True,
    require_tensor_names: bool = False,
    shard_label: str = "indexed safetensors shard",
) -> tuple[int | None, tuple[str, ...]]:
    """Validate `model.safetensors.index.json` metadata and shard paths.

    Returns `(declared_total_size, shard_names)` where `declared_total_size` is
    `None` when `metadata` or `metadata.total_size` is omitted, and `shard_names`
    is the sorted tuple of unique canonical relative `.safetensors` paths from
    `weight_map`. When `require_shards` is False and `declared_total_size` is
    present, an omitted or empty `weight_map` is accepted; any populated
    `weight_map` is still validated.
    """
    from ignition.declaration import validate_relative_path

    if not isinstance(index, dict):
        raise CheckpointError(f"{source}: expected a JSON object")
    metadata = index.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise CheckpointError(f"{source} has invalid safetensors metadata")
    declared_total_size: int | None = None
    if isinstance(metadata, dict) and "total_size" in metadata:
        declared = metadata["total_size"]
        if type(declared) is not int or (require_positive_total_size and declared <= 0):
            raise CheckpointError(f"{source}: index total_size is invalid: {declared!r}")
        declared_total_size = declared
    weight_map = index.get("weight_map")
    if not require_shards and declared_total_size is not None and (weight_map is None or weight_map == {}):
        return declared_total_size, ()
    if not isinstance(weight_map, dict) or not weight_map:
        raise CheckpointError(f"{source} has an invalid safetensors weight_map")
    seen_shards: set[str] = set()
    for name, shard in weight_map.items():
        if require_tensor_names and (not isinstance(name, str) or not name):
            raise CheckpointError(f"{source} has an invalid {shard_label} path for {name!r}: {shard!r}")
        if not isinstance(shard, str):
            raise CheckpointError(f"{source} has an invalid {shard_label} path: {shard!r}")
        if shard in seen_shards:
            continue
        try:
            validate_relative_path(shard, shard_label)
        except ValueError as error:
            raise CheckpointError(f"{source} has an invalid {shard_label} path: {shard!r}") from error
        if not shard.endswith(".safetensors"):
            raise CheckpointError(f"{source} has an invalid {shard_label} path: {shard!r}")
        seen_shards.add(shard)
    return declared_total_size, tuple(sorted(seen_shards))


def _inspect_indexed_checkpoint(
    snapshot: Path,
    index: dict,
    *,
    source: str = "model.safetensors.index.json",
) -> IndexedCheckpoint:
    declared, shard_names = parse_safetensors_index(
        index,
        source,
        require_shards=True,
        require_positive_total_size=False,
        require_tensor_names=True,
        shard_label="indexed shard",
    )
    weight_map = index["weight_map"]
    tensors, shards = {}, []
    for shard in shard_names:
        record, entries = _read_header(snapshot / shard, shard)
        for name in entries:
            if name in tensors:
                raise CheckpointError(f"duplicate tensor across shards: {name}")
            if weight_map.get(name) != shard:
                raise CheckpointError(f"index/shard mismatch for {name}: found in {shard}")
        tensors.update(entries)
        shards.append(record)
    missing = weight_map.keys() - tensors.keys()
    if missing:
        raise CheckpointError(f"indexed tensor missing from shards: {min(missing)}")
    total = sum(tensor.nbytes for tensor in tensors.values())
    if declared is not None and declared < total:
        raise CheckpointError(f"index total_size is invalid for tensor payload bytes: {total}")
    return IndexedCheckpoint(snapshot, MappingProxyType(tensors), tuple(shards))


_UNSET = object()

_SAFETENSORS_INDEX_NAMES = ("model.safetensors.index.json", "consolidated.safetensors.index.json")
_SAFETENSORS_SINGLE_NAMES = ("model.safetensors", "consolidated.safetensors")


def safetensors_index_path(directory: Path) -> Path | None:
    """Return the preferred safetensors index path in `directory`, or None when absent."""
    for name in _SAFETENSORS_INDEX_NAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def safetensors_single_path(directory: Path, remote=_UNSET) -> Path | None:
    """Return the preferred single-file safetensors path in `directory`, or None when absent."""
    for name in _SAFETENSORS_SINGLE_NAMES:
        candidate = directory / name
        if _file_size_or_none(candidate, remote) is not None:
            return candidate
    return None


def _validate_overlay_arg(overlay: object) -> CheckpointOverlay:
    from ignition.declaration import CheckpointOverlay

    if not isinstance(overlay, CheckpointOverlay):
        raise TypeError("overlay must be a CheckpointOverlay")
    return overlay


def _file_size_or_none(path: Path, remote=_UNSET) -> int | None:
    if remote is _UNSET:
        from .checkpoint_source import source_for

        remote = source_for(path)
    if remote is not None:
        resolved = path.resolve()
        if resolved.is_relative_to(remote.snapshot):
            entry = remote.files.get(resolved.relative_to(remote.snapshot).as_posix())
            if entry is not None:
                return entry["bytes"]
    return path.stat().st_size if path.is_file() else None


def _has_safetensors_assets(directory: Path, remote=_UNSET) -> bool:
    if safetensors_index_path(directory) is not None:
        return True
    return safetensors_single_path(directory, remote) is not None


def _read_manifest_json(manifest_path: Path) -> dict | None:
    if not manifest_path.is_file() and not manifest_path.is_symlink():
        return None
    try:
        raw = manifest_path.read_bytes()
    except OSError as error:
        raise CheckpointError(f"{manifest_path} is unreadable: {error}") from error
    return _parse_json(raw, str(manifest_path))


def read_overlay_manifest(root: str | Path, overlay: CheckpointOverlay) -> dict | None:
    """Return the parsed overlay manifest when `root` declares `overlay.schema`, else None.

    Speculative probe for unknown checkpoint directories: returns `None` when
    `overlay.manifest` is absent or declares a different schema. Raises
    `TypeError` if `overlay` is not a `CheckpointOverlay`, and
    `CheckpointError` when `overlay.manifest` exists under `root` but cannot be
    read as a JSON object.
    """
    _validate_overlay_arg(overlay)
    manifest = _read_manifest_json(Path(root).expanduser() / overlay.manifest)
    return manifest if manifest is not None and manifest.get("schema") == overlay.schema else None


def _require_overlay_manifest(
    resolved: Path,
    overlay: CheckpointOverlay,
    manifest: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    if manifest is None:
        parsed = _read_manifest_json(resolved / overlay.manifest)
        if parsed is None:
            raise CheckpointError(f"{resolved} is missing overlay manifest {overlay.manifest}")
    else:
        if not isinstance(manifest, Mapping):
            raise TypeError("manifest must be a mapping or None")
        parsed = manifest
    if parsed.get("schema") != overlay.schema:
        raise CheckpointError(
            f"{resolved} overlay manifest {overlay.manifest} does not declare schema {overlay.schema!r}"
        )
    return parsed


def _overlay_assets_root(resolved: Path, overlay: CheckpointOverlay, remote=_UNSET) -> Path:
    assets = resolved / overlay.assets_subdir if overlay.assets_subdir else resolved
    if not _has_safetensors_assets(assets, remote):
        location = f" under {overlay.assets_subdir!r}" if overlay.assets_subdir else ""
        raise CheckpointError(
            f"{resolved} declares overlay {overlay.schema!r} but lacks safetensors assets{location}"
        )
    return assets


def checkpoint_assets_root(
    root: str | Path,
    overlay: CheckpointOverlay | None = None,
    *,
    manifest: Mapping[str, object] | None = None,
) -> Path:
    """Return the directory holding `root`'s safetensors index and frontend assets.

    When `overlay` is `None`, returns `Path(root).expanduser()` unchanged. When
    `overlay` is a declared `CheckpointOverlay`, resolution fails closed:
    requires `overlay.manifest` (or the supplied `manifest` mapping) to declare
    `overlay.schema` and requires safetensors carrier assets (indexed or
    single-file, including under an active `RemoteSource`) at
    `root / overlay.assets_subdir` (or `root` when `assets_subdir` is empty),
    raising `CheckpointError` otherwise so callers holding a resolved overlay
    never silently fall back to root metadata or licenses. Use
    `read_overlay_manifest` to probe unknown directories speculatively.
    """
    resolved = Path(root).expanduser()
    if overlay is None:
        return resolved
    _validate_overlay_arg(overlay)
    _require_overlay_manifest(resolved, overlay, manifest=manifest)
    from .checkpoint_source import source_for

    remote = source_for(resolved)
    return _overlay_assets_root(resolved, overlay, remote)


def _overlay_manifest_files(manifest: Mapping[str, object]) -> tuple[tuple[str, int], ...]:
    """Validate required overlay manifest `files` entries and return `(relative_path, byte_size)` pairs."""
    from ignition.declaration import validate_relative_path

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise CheckpointError("overlay manifest 'files' must be a nonempty list")
    entries = []
    seen = set()
    for entry in files:
        path = entry.get("path") if isinstance(entry, dict) else None
        size = entry.get("bytes") if isinstance(entry, dict) else None
        if type(size) is not int or size <= 0:
            raise CheckpointError(f"overlay manifest file entry {entry!r} has an invalid byte size")
        try:
            validated = validate_relative_path(path, "overlay manifest file path")
        except ValueError as error:
            raise CheckpointError(str(error)) from error
        if validated in seen:
            raise CheckpointError(f"overlay manifest repeats file path {validated!r}")
        seen.add(validated)
        entries.append((validated, size))
    return tuple(entries)


def _validate_carrier_assets(
    assets: Path,
    *,
    check_shards: bool,
    require_size: bool = True,
    remote=_UNSET,
) -> int:
    """Validate carrier safetensors metadata (and shards when `check_shards` is True) and return payload bytes."""
    index_path = safetensors_index_path(assets)
    if index_path is not None:
        try:
            raw = index_path.read_bytes()
        except OSError as error:
            raise CheckpointError(f"{index_path} is unreadable: {error}") from error
        index = _parse_json(raw, str(index_path))
        declared, shard_names = parse_safetensors_index(
            index,
            str(assets),
            require_shards=check_shards,
            shard_label="carrier shard",
        )
        if check_shards:
            missing = []
            shard_total = 0
            for shard in shard_names:
                size = _file_size_or_none(assets / shard, remote)
                if size is None or size <= 0:
                    missing.append(shard)
                else:
                    shard_total += size
            if missing:
                raise CheckpointError(
                    f"{assets} lacks carrier tensor files named by its safetensors index: {', '.join(missing)}"
                )
            return declared if declared is not None else shard_total
        if declared is not None:
            return declared
        missing = []
        shard_total = 0
        for shard in shard_names:
            size = _file_size_or_none(assets / shard, remote)
            if size is None:
                missing.append(shard)
            elif size <= 0:
                raise CheckpointError(f"{assets} has an empty carrier tensor file: {shard}")
            else:
                shard_total += size
        if not missing:
            return shard_total
        if require_size:
            raise CheckpointError(
                f"{assets} lacks carrier tensor files named by its safetensors index: {', '.join(missing)}"
            )
        return 0
    single_path = safetensors_single_path(assets, remote)
    if single_path is not None:
        carrier = _file_size_or_none(single_path, remote)
        if carrier is None or carrier <= 0:
            raise CheckpointError(f"{assets} has an invalid safetensors file size: {carrier!r}")
        return carrier
    raise CheckpointError(f"{assets} has no safetensors index or weights file")


def _validate_overlay_files(
    resolved: Path,
    overlay: CheckpointOverlay,
    entries: tuple[tuple[str, int], ...],
    remote=_UNSET,
) -> None:
    missing_required = [rel for rel in overlay.required_files if _file_size_or_none(resolved / rel, remote) is None]
    if missing_required:
        raise CheckpointError(f"{resolved} lacks required overlay files: {', '.join(missing_required)}")
    missing: list[str] = []
    mismatched: list[str] = []
    for rel, expected_size in entries:
        actual = _file_size_or_none(resolved / rel, remote)
        if actual is None:
            missing.append(rel)
        elif actual != expected_size:
            mismatched.append(f"{rel} (expected {expected_size} bytes, got {actual})")
    if missing and mismatched:
        raise CheckpointError(
            f"{resolved} has incomplete files declared by its overlay manifest;"
            f" missing: {', '.join(missing)}; size mismatch: {', '.join(mismatched)}"
        )
    if missing:
        raise CheckpointError(f"{resolved} lacks files declared by its overlay manifest: {', '.join(missing)}")
    if mismatched:
        raise CheckpointError(
            f"{resolved} has size-mismatched files declared by its overlay manifest: {', '.join(mismatched)}"
        )


def check_overlay(
    root: str | Path,
    overlay: CheckpointOverlay,
    *,
    manifest: Mapping[str, object] | None = None,
    complete: bool = True,
    require_carrier_size: bool = False,
) -> tuple[Path, int]:
    """Validate an overlay snapshot in one manifest read and return `(assets_root, stored_bytes)`.

    Reads `overlay.manifest` once (unless `manifest` is already provided) and
    verifies `overlay.schema` and the required nonempty `files` inventory. When
    `complete` is True, requires the manifest, every `overlay.required_files`
    entry, every manifest-declared file at its expected byte size, and the
    carrier safetensors index and non-empty shard files under
    `overlay.assets_subdir` (or `root` when empty). When `complete` is False
    (pre-download metadata validation), returns `(resolved, 0)` if `manifest` is
    not supplied and `overlay.manifest` is absent on disk, and validates carrier
    metadata only when present without requiring shards or sidecars on disk
    unless `require_carrier_size` is True and `metadata.total_size` is omitted.
    Raises `CheckpointError` on failure.
    """
    _validate_overlay_arg(overlay)
    resolved = Path(root).expanduser()
    from .checkpoint_source import source_for

    remote = source_for(resolved)
    if manifest is None and not complete:
        parsed = _read_manifest_json(resolved / overlay.manifest)
        if parsed is None:
            return resolved, 0
        if parsed.get("schema") != overlay.schema:
            raise CheckpointError(
                f"{resolved} overlay manifest {overlay.manifest} does not declare schema {overlay.schema!r}"
            )
    else:
        parsed = _require_overlay_manifest(resolved, overlay, manifest=manifest)
    entries = _overlay_manifest_files(parsed)
    sidecar_bytes = sum(size for _, size in entries)
    if not complete:
        assets = resolved / overlay.assets_subdir if overlay.assets_subdir else resolved
        if _has_safetensors_assets(assets, remote):
            carrier_bytes = _validate_carrier_assets(
                assets,
                check_shards=False,
                require_size=require_carrier_size,
                remote=remote,
            )
            return assets, carrier_bytes + sidecar_bytes
        return assets, sidecar_bytes
    assets = _overlay_assets_root(resolved, overlay, remote)
    _validate_overlay_files(resolved, overlay, entries, remote)
    carrier_bytes = _validate_carrier_assets(assets, check_shards=True, remote=remote)
    return assets, carrier_bytes + sidecar_bytes
