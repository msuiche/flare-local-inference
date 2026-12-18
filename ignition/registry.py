# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve checkpoint aliases, Hugging Face repositories, and local directories against explicit recipes.

A recipe serves any checkpoint of its architecture. Its declared checkpoints are
the pinned defaults that aliases name; a local directory or another Hugging Face
repository replaces them for one invocation.
"""

from collections.abc import Sequence
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, replace
from difflib import get_close_matches
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat

from ignition.declaration import Checkpoint, CheckpointOverlay, Recipe
from ignition.errors import FetchError, UsageError

_ACTIVE_RECIPES: contextvars.ContextVar[tuple[Recipe, ...]] = contextvars.ContextVar(
    "flare_active_recipes", default=()
)
_ACTIVE_PROG: contextvars.ContextVar[str] = contextvars.ContextVar(
    "flare_active_prog", default="ignition"
)

_DIFFUSERS_WEIGHT_STEMS = ("model", "diffusion_pytorch_model")


def current_recipes() -> tuple[Recipe, ...]:
    """Return the recipes active in the current CLI invocation context, or an empty tuple."""
    return _ACTIVE_RECIPES.get()


def current_prog() -> str:
    """Return the CLI program name bound to the current invocation context."""
    return _ACTIVE_PROG.get()


@contextmanager
def active_recipes(recipes: Sequence[Recipe]):
    """Bind `recipes` for the duration of a CLI invocation or test scope."""
    token = _ACTIVE_RECIPES.set(tuple(recipes))
    try:
        yield
    finally:
        _ACTIVE_RECIPES.reset(token)


@contextmanager
def active_prog(prog: str):
    """Bind the CLI program name for rebuild metadata during a CLI invocation or test scope."""
    if not isinstance(prog, str) or not prog.strip():
        raise ValueError("CLI program name must be a nonempty string")
    token = _ACTIVE_PROG.set(prog)
    try:
        yield
    finally:
        _ACTIVE_PROG.reset(token)


def snapshot_directory(hub_cache: Path, checkpoint: Checkpoint) -> Path:
    """Resolve a checkpoint's local source or pinned hub-cache directory."""
    if Path(checkpoint.repository).is_absolute():
        return Path(checkpoint.repository)
    hub_cache = Path(hub_cache)
    name = f"models--{checkpoint.repository.replace('/', '--')}"
    exact = hub_cache / name / "snapshots" / checkpoint.revision
    if _snapshot_cached(exact, checkpoint.overlay) or not hub_cache.is_dir():
        return exact
    for repository in sorted(hub_cache.iterdir()):
        if repository.name != name and repository.name.casefold() == name.casefold():
            snapshot = repository / "snapshots" / checkpoint.revision
            if _snapshot_cached(snapshot, checkpoint.overlay):
                return snapshot
    return exact


def _csf_container(snapshot: Path):
    path = snapshot / "manifest.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) and value.get("schema") == "lil-mxfp4-csf-checkpoint/1" else None


def _csf_stored_bytes(container, snapshot):
    stored = container.get("compressed_weight_file_bytes")
    if type(stored) is not int or stored <= 0:
        raise UsageError(f"{snapshot} has an invalid compressed checkpoint size: {stored!r}")
    return stored


def _snapshot_cached(snapshot: Path, overlay: CheckpointOverlay | None = None) -> bool:
    """Report whether every checkpoint file required by `snapshot` (and `overlay`, when set) is present.

    For overlay checkpoints, validates the overlay manifest, required files,
    manifest-declared file sizes, and carrier safetensors index and non-empty
    shard files in one pass via `check_overlay`. For plain indexed checkpoints,
    confirms every shard named by `weight_map` is a present canonical relative
    `.safetensors` file.
    """
    try:
        if overlay is not None:
            from ignition.preparation.checkpoint import check_overlay

            check_overlay(snapshot, overlay)
            return True
        if _csf_container(snapshot) is not None:
            from ignition.preparation.checkpoint import inspect_indexed_checkpoint

            inspect_indexed_checkpoint(snapshot)
            return True
        if _is_diffusers_snapshot(snapshot):
            _diffusers_stored_bytes(snapshot, str(snapshot), require_complete=True)
            return True
        from ignition.preparation.checkpoint import (
            parse_safetensors_index,
            safetensors_index_path,
            safetensors_single_path,
        )

        index_path = safetensors_index_path(snapshot)
        if index_path is None:
            single_path = safetensors_single_path(snapshot)
            if single_path is not None:
                return single_path.stat().st_size > 0
            return any(p.is_file() and p.stat().st_size > 0 for p in snapshot.glob("*.gguf"))
        index = json.loads(index_path.read_text())
        _, shard_names = parse_safetensors_index(index, str(snapshot), require_shards=True)
        for shard in shard_names:
            size = _local_shard_size(snapshot / shard)
            if size is None or size <= 0:
                return False
        return True
    except (OSError, ValueError, KeyError, AttributeError, TypeError, UsageError):
        return False


@dataclass(frozen=True)
class ResolvedModel:
    """A recipe, the checkpoint it serves, and that checkpoint's local directory when the user named one."""

    recipe: Recipe
    checkpoint: Checkpoint
    directory: Path | None = None

    @property
    def source(self) -> str:
        """Name the checkpoint as the user chose it: a pinned revision, repository and revision, or directory."""
        if self.directory is not None:
            return str(self.directory)
        if self.checkpoint in self.recipe.checkpoints:
            return self.checkpoint.revision[:8]
        return f"{self.checkpoint.repository}@{self.checkpoint.revision[:8]}"

    @property
    def model_id(self) -> str:
        return self.directory.name if self.directory is not None else self.checkpoint.repository

    def snapshot(self, hub_cache: Path) -> Path:
        """Return the checkpoint directory, which exists only once the revision is cached."""
        if self.directory is not None:
            return self.directory
        return snapshot_directory(hub_cache, self.checkpoint)

    def assets(self, hub_cache: Path) -> Path:
        """Return the directory holding carrier safetensors and frontend assets."""
        snapshot = self.snapshot(hub_cache)
        overlay = self.checkpoint.overlay
        if overlay is None:
            return snapshot
        from ignition.preparation.checkpoint import checkpoint_assets_root

        try:
            return checkpoint_assets_root(snapshot, overlay)
        except ValueError as error:
            raise UsageError(f"{snapshot} has an invalid overlay release: {error}") from error

    def verify(self, hub_cache: Path, *, complete: bool | None = None) -> None:
        """Check checkpoint metadata; recipes validate tensor storage and geometry.

        For checkpoints declaring a `CheckpointOverlay`:
        - When `complete` is True (the default for local directories and post-fetch
          verification), validates the overlay manifest, required files, declared
          file sizes, and carrier safetensors index and non-empty shard files in
          one pass via `check_overlay(..., complete=True)`.
        - When `complete` is False (the default for remote Hub checkpoints before
          download), validates any present overlay manifest and carrier index
          metadata without failing on not-yet-downloaded shards or sidecars.

        MXFP4-CSF containers take precedence over native Diffusers `model_index.json`
        snapshots. For native Diffusers snapshots (no root `config.json`, valid root
        `model_index.json`), `complete` follows the same default (`True` for local
        directories, `False` for pre-download Hub checks): `complete=False` validates
        `model_index.json` plus any locally present component indexes and non-empty
        shards, while `complete=True` requires every declared component and weight
        shard to be present and non-empty.
        """
        snapshot = self.snapshot(hub_cache)
        overlay = self.checkpoint.overlay
        if overlay is not None:
            require_complete = self.directory is not None if complete is None else complete
            if not require_complete and not snapshot.exists():
                return
            from ignition.preparation.checkpoint import check_overlay

            try:
                check_overlay(snapshot, overlay, complete=require_complete)
            except ValueError as error:
                raise UsageError(f"{snapshot} has an invalid overlay release: {error}") from error
            return
        try:
            container = _csf_container(snapshot)
        except (OSError, ValueError) as error:
            raise UsageError(f"{snapshot} has an unreadable checkpoint manifest: {error}") from error
        if container is not None:
            _csf_stored_bytes(container, snapshot)
            return
        if _is_diffusers_snapshot(snapshot):
            require_complete = self.directory is not None if complete is None else complete
            _verify_diffusers_snapshot(snapshot, str(snapshot), require_complete=require_complete)
            return
        from ignition.preparation.checkpoint import (
            parse_safetensors_index,
            safetensors_index_path,
            safetensors_single_path,
        )

        try:
            index_path = safetensors_index_path(snapshot)
            if index_path is None:
                single_path = safetensors_single_path(snapshot)
                if single_path is not None:
                    if single_path.stat().st_size <= 0:
                        raise UsageError(f"{snapshot} has an invalid safetensors file size")
                return
            index = json.loads(index_path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as error:
            raise UsageError(f"{snapshot} has an unreadable safetensors index: {error}") from error
        try:
            parse_safetensors_index(index, str(snapshot))
        except ValueError as error:
            raise UsageError(str(error)) from error

    def cached(self, hub_cache: Path) -> bool:
        """Report whether every required checkpoint file (and overlay payload, when set) is cached."""
        return _snapshot_cached(self.snapshot(hub_cache), self.checkpoint.overlay)


def aliases(recipes: Sequence[Recipe]) -> tuple[str, ...]:
    return tuple(checkpoint.alias for recipe in recipes for checkpoint in recipe.checkpoints)


def _unsupported(reason: str, recipes: Sequence[Recipe]) -> UsageError:
    supported = aliases(recipes)
    if not supported:
        return UsageError(f"{reason}; no model recipes are registered in this CLI")
    return UsageError(f"{reason}; supported models: {', '.join(supported)}")


def _detect_overlays(directory: Path, recipes: Sequence[Recipe]) -> dict[CheckpointOverlay, dict]:
    """Return declared `CheckpointOverlay` entries matching `directory`, mapped to their parsed manifests.

    Each distinct manifest filename under `directory` is read and parsed at most once.
    Callers check MXFP4-CSF containers before invoking this helper so root CSF
    containers take precedence over overlay detection.
    """
    from ignition.preparation.checkpoint import _read_manifest_json

    declared = tuple(dict.fromkeys(
        checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
        if checkpoint.overlay is not None
    ))
    if not declared:
        return {}
    matched: dict[CheckpointOverlay, dict] = {}
    parsed_by_name: dict[str, dict | None] = {}
    for overlay in declared:
        try:
            if overlay.manifest not in parsed_by_name:
                parsed_by_name[overlay.manifest] = _read_manifest_json(directory / overlay.manifest)
            parsed = parsed_by_name[overlay.manifest]
        except ValueError as error:
            raise UsageError(f"{directory} has an unreadable overlay manifest: {error}") from error
        if parsed is not None and parsed.get("schema") == overlay.schema:
            matched[overlay] = parsed
    return matched


def _read_model_index_architectures(model_index_path: Path) -> list[str]:
    metadata = json.loads(model_index_path.read_text())
    if not isinstance(metadata, dict):
        raise ValueError("model_index.json must contain a JSON object")
    class_name = metadata["_class_name"]
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("model_index.json requires a nonempty _class_name string")
    return [class_name]


def _checkpoint_architectures(metadata_path: Path, *, allow_model_index: bool = True) -> object:
    if metadata_path.name == "model_index.json":
        if not allow_model_index:
            raise FileNotFoundError(metadata_path)
        return _read_model_index_architectures(metadata_path)
    try:
        return json.loads(metadata_path.read_text())["architectures"]
    except FileNotFoundError:
        if not allow_model_index:
            raise
    return _read_model_index_architectures(metadata_path.with_name("model_index.json"))


def _supporting(config_path: Path, source: str, recipes: Sequence[Recipe],
                overlays: tuple[CheckpointOverlay, ...] = (), *,
                allow_model_index: bool = True) -> tuple[Recipe, Checkpoint]:
    """Return the first declared checkpoint matching checkpoint metadata and overlay packaging."""
    metadata_name = "config.json"
    if config_path.name == "model_index.json" and allow_model_index:
        metadata_name = "model_index.json"
    elif (
        allow_model_index
        and not config_path.exists()
        and config_path.with_name("model_index.json").exists()
    ):
        metadata_name = "model_index.json"
    try:
        architectures = _checkpoint_architectures(config_path, allow_model_index=allow_model_index)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _unsupported(f"{source} has no readable {metadata_name} architecture", recipes) from error
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            if not (isinstance(architectures, list) and checkpoint.architecture in architectures):
                continue
            if overlays:
                if checkpoint.overlay in overlays:
                    return recipe, checkpoint
            elif checkpoint.overlay is None:
                return recipe, checkpoint
    if overlays:
        schemas = ", ".join(dict.fromkeys(overlay.schema for overlay in overlays))
        packaging = f" packaged as {schemas}"
    else:
        packaging = ""
    raise _unsupported(f"no recipe supports architecture {architectures!r}{packaging} in {source}", recipes)


def _local_shard_size(path: Path) -> int | None:
    """Return the byte size of `path` when it resolves to a regular file, else None."""
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _hub_shard_sizes(
    repository: str,
    revision: str | None,
    repo_paths: Sequence[str],
) -> dict[str, int]:
    """Query remote Hub file sizes for `repo_paths` without downloading tensor payloads."""
    from huggingface_hub import get_paths_info
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    from huggingface_hub.hf_api import RepoFolder

    sizes: dict[str, int] = {}
    batch_size = 500
    try:
        for start in range(0, len(repo_paths), batch_size):
            batch = list(repo_paths[start:start + batch_size])
            for entry in get_paths_info(repository, batch, revision=revision):
                if isinstance(entry, RepoFolder):
                    continue
                lfs = getattr(entry, "lfs", None)
                size = getattr(lfs, "size", None) if lfs is not None else getattr(entry, "size", None)
                if type(size) is int:
                    sizes[entry.path] = size
    except (RepositoryNotFoundError, RevisionNotFoundError) as error:
        raise UsageError(
            f"{repository}{'@' + revision if revision else ''} is unavailable on Hugging Face:"
            f" {type(error).__name__}"
        ) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error
    return sizes


def _resolve_remote_shard_sizes(
    hub_repository: str,
    hub_revision: str | None,
    source: str,
    pending_shards: Sequence[tuple[str, str]],
) -> int:
    repo_paths = [repo_path for _, repo_path in pending_shards]
    remote_sizes = _hub_shard_sizes(hub_repository, hub_revision, repo_paths)
    total = 0
    for shard, repo_path in pending_shards:
        size = remote_sizes.get(repo_path)
        if size is None:
            raise UsageError(f"{source} lacks shard {shard} referenced by its safetensors index")
        if size <= 0:
            raise UsageError(f"{source} has an empty safetensors shard: {shard}")
        total += size
    return total


def _stored_bytes(
    index_path: Path,
    source: str,
    *,
    hub_repository: str | None = None,
    hub_revision: str | None = None,
    hub_prefix: str = "",
    require_complete: bool = False,
    pending_remote: list[tuple[str, str]] | None = None,
) -> int:
    from ignition.preparation.checkpoint import parse_safetensors_index

    try:
        index = json.loads(index_path.read_text())
    except (OSError, ValueError) as error:
        raise UsageError(f"{source} has no readable {index_path.name}") from error
    try:
        declared, shard_names = parse_safetensors_index(index, source, require_shards=require_complete)
    except ValueError as error:
        raise UsageError(str(error)) from error
    if declared is not None and not require_complete:
        return declared
    total = 0
    missing_shards: list[str] = []
    for shard in shard_names:
        size = _local_shard_size(index_path.parent / shard)
        if size is None:
            missing_shards.append(shard)
            continue
        if size <= 0:
            raise UsageError(f"{source} has an empty safetensors shard: {shard}")
        total += size
    if not missing_shards:
        return total
    if hub_repository is None:
        raise UsageError(f"{source} lacks shard {missing_shards[0]} referenced by its safetensors index")
    pending_pairs = [(shard, f"{hub_prefix}{shard}") for shard in missing_shards]
    if pending_remote is not None:
        pending_remote.extend(pending_pairs)
        return total
    return total + _resolve_remote_shard_sizes(hub_repository, hub_revision, source, pending_pairs)


def _is_diffusers_snapshot(snapshot: Path) -> bool:
    return not (snapshot / "config.json").exists() and (snapshot / "model_index.json").is_file()


def _diffusers_component_dirs(snapshot: Path, source: str) -> tuple[str, ...]:
    """Return validated single-segment component directory names declared in `model_index.json`."""
    from ignition.declaration import validate_relative_path

    index_file = snapshot / "model_index.json"
    try:
        metadata = json.loads(index_file.read_text())
    except (OSError, ValueError) as error:
        raise UsageError(f"{source} has unreadable model_index.json: {error}") from error
    if not isinstance(metadata, dict):
        raise UsageError(f"{source} has invalid model_index.json metadata")
    components: list[str] = []
    for name, component in metadata.items():
        if isinstance(name, str) and name.startswith("_"):
            continue
        if (
            isinstance(component, list)
            and len(component) == 2
            and all(isinstance(part, str) and part.strip() for part in component)
        ):
            try:
                canonical = validate_relative_path(name, "model_index.json component")
            except ValueError as error:
                raise UsageError(
                    f"{source} has invalid model_index.json component {name!r}: {error}"
                ) from error
            if len(PurePosixPath(canonical).parts) != 1:
                raise UsageError(
                    f"{source} has invalid model_index.json component {name!r}: must be a single directory name"
                )
            components.append(canonical)
    return tuple(dict.fromkeys(components))


def _diffusers_local_weight_entry(snapshot: Path, directory: str) -> tuple[str, Path] | None:
    """Return `('index', path)` or `('single', path)` for the first matching stem in `directory`."""
    base = snapshot / directory if directory else snapshot
    for stem in _DIFFUSERS_WEIGHT_STEMS:
        index_path = base / f"{stem}.safetensors.index.json"
        if index_path.is_file():
            return "index", index_path
    for stem in _DIFFUSERS_WEIGHT_STEMS:
        single_path = base / f"{stem}.safetensors"
        if _local_shard_size(single_path) is not None:
            return "single", single_path
    return None


def _diffusers_dir_is_weight_bearing(entries: Sequence[Path]) -> bool:
    return any(
        (entry.name == "config.json" and entry.is_file())
        or entry.name.endswith(".safetensors")
        or entry.name.endswith(".safetensors.index.json")
        for entry in entries
    )


def _verify_diffusers_snapshot(snapshot: Path, source: str, *, require_complete: bool) -> None:
    """Validate `model_index.json` and component weight indexes (and completeness when requested)."""
    if require_complete:
        _diffusers_stored_bytes(snapshot, source, require_complete=True)
        return
    from ignition.preparation.checkpoint import parse_safetensors_index

    component_dirs = _diffusers_component_dirs(snapshot, source)
    for directory in ("", *component_dirs):
        base = snapshot / directory if directory else snapshot
        if not base.is_dir():
            continue
        for stem in _DIFFUSERS_WEIGHT_STEMS:
            index_path = base / f"{stem}.safetensors.index.json"
            if index_path.is_file():
                try:
                    index = json.loads(index_path.read_text())
                except (OSError, ValueError) as error:
                    raise UsageError(
                        f"{source} has an unreadable safetensors index ({index_path.name}): {error}"
                    ) from error
                try:
                    _, shard_names = parse_safetensors_index(index, source, require_shards=False)
                except ValueError as error:
                    raise UsageError(str(error)) from error
                for shard in shard_names:
                    size = _local_shard_size(base / shard)
                    if size is not None and size <= 0:
                        prefix = f"{directory}/" if directory else ""
                        raise UsageError(f"{source} has an empty safetensors shard: {prefix}{shard}")
            single_path = base / f"{stem}.safetensors"
            size = _local_shard_size(single_path)
            if size is not None and size <= 0:
                prefix = f"{directory}/" if directory else ""
                raise UsageError(f"{source} has an empty safetensors shard: {prefix}{stem}.safetensors")


def _diffusers_stored_bytes(
    snapshot: Path,
    source: str,
    *,
    hub_repository: str | None = None,
    hub_revision: str | None = None,
    hub_cache: Path | None = None,
    require_complete: bool = False,
) -> int:
    """Size native Diffusers root and declared component weights without downloading tensor payloads."""
    component_dirs = _diffusers_component_dirs(snapshot, source)
    scan_dirs = ("", *component_dirs)
    total = 0
    found = False
    unresolved_dirs: list[str] = []
    pending_remote_shards: list[tuple[str, str]] = []
    all_components_present = True
    for directory in scan_dirs:
        prefix = f"{directory}/" if directory else ""
        entry = _diffusers_local_weight_entry(snapshot, directory)
        if entry is not None:
            kind, path = entry
            if kind == "index":
                total += _stored_bytes(
                    path,
                    source,
                    require_complete=require_complete,
                    hub_repository=hub_repository,
                    hub_revision=hub_revision,
                    hub_prefix=prefix,
                    pending_remote=pending_remote_shards if hub_repository is not None else None,
                )
            else:
                size = _local_shard_size(path)
                if size is None or size <= 0:
                    raise UsageError(f"{source} has an empty safetensors shard: {prefix}{path.name}")
                total += size
            found = True
            continue
        if directory:
            component_dir = snapshot / directory
            if not component_dir.is_dir():
                all_components_present = False
                if require_complete:
                    raise UsageError(f"{source} lacks declared component directory {directory}")
                if hub_repository is not None:
                    unresolved_dirs.append(directory)
                continue
            entries = list(component_dir.iterdir())
            if not entries:
                all_components_present = False
                if require_complete:
                    raise UsageError(f"{source} lacks files for component {directory}")
                if hub_repository is not None:
                    unresolved_dirs.append(directory)
                continue
            if _diffusers_dir_is_weight_bearing(entries):
                all_components_present = False
                if require_complete:
                    raise UsageError(f"{source} lacks safetensors for component {directory}")
                if hub_repository is not None:
                    unresolved_dirs.append(directory)
        elif hub_repository is not None:
            unresolved_dirs.append("")
    remote_probe_dirs = [
        directory
        for directory in unresolved_dirs
        if directory or not (found and all_components_present)
    ]
    if hub_repository is not None and remote_probe_dirs:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

        candidate_paths: list[str] = []
        for directory in remote_probe_dirs:
            prefix = f"{directory}/" if directory else ""
            for stem in _DIFFUSERS_WEIGHT_STEMS:
                candidate_paths.append(f"{prefix}{stem}.safetensors.index.json")
                candidate_paths.append(f"{prefix}{stem}.safetensors")
        remote_info = _hub_shard_sizes(hub_repository, hub_revision, candidate_paths)
        for directory in remote_probe_dirs:
            prefix = f"{directory}/" if directory else ""
            matched_index = next(
                (
                    f"{prefix}{stem}.safetensors.index.json"
                    for stem in _DIFFUSERS_WEIGHT_STEMS
                    if f"{prefix}{stem}.safetensors.index.json" in remote_info
                ),
                None,
            )
            if matched_index is not None:
                try:
                    downloaded = Path(
                        hf_hub_download(
                            hub_repository, matched_index, revision=hub_revision, cache_dir=hub_cache
                        )
                    )
                except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
                    raise UsageError(
                        f"{source} lacks readable component index {matched_index}: {type(error).__name__}"
                    ) from error
                except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
                    raise FetchError(f"cannot read {hub_repository} from Hugging Face: {error}") from error
                total += _stored_bytes(
                    downloaded,
                    source,
                    require_complete=require_complete,
                    hub_repository=hub_repository,
                    hub_revision=hub_revision,
                    hub_prefix=prefix,
                    pending_remote=pending_remote_shards,
                )
                found = True
                continue
            for stem in _DIFFUSERS_WEIGHT_STEMS:
                repo_path = f"{prefix}{stem}.safetensors"
                if repo_path not in remote_info:
                    continue
                size = remote_info[repo_path]
                if size <= 0:
                    raise UsageError(f"{source} has an empty safetensors shard: {repo_path}")
                total += size
                found = True
                break
    if pending_remote_shards and hub_repository is not None:
        total += _resolve_remote_shard_sizes(hub_repository, hub_revision, source, pending_remote_shards)
    if not found:
        raise UsageError(f"{source} has no readable component safetensors metadata")
    return total


def _replacement(qualified: Checkpoint, repository: str, revision: str, stored_bytes: int) -> Checkpoint:
    """Describe another checkpoint of a recipe's model, scaling placement from the qualified checkpoint."""
    scale = stored_bytes / qualified.stored_bytes
    return replace(qualified, repository=repository, revision=revision, stored_bytes=stored_bytes,
                   device_bytes=round(qualified.device_bytes * scale),
                   scale_compressed_device_bytes={encoding: round(size * scale)
                       for encoding, size in qualified.scale_compressed_device_bytes.items()},
                   mapped_host_bytes=round(qualified.mapped_host_bytes * scale),
                   expansion_bytes=round(qualified.expansion_bytes * scale))


def _resolve_replacement(recipe: Recipe, qualified: Checkpoint, metadata: Path, repository: str,
                         revision: str, stored_bytes: int, source: str) -> Checkpoint:
    """Describe an unregistered checkpoint, letting the recipe inspect alternate weight containers.

    `metadata` is the directory holding `config.json` or `model_index.json`:
    the checkpoint root for plain checkpoints, `metadata/` for MXFP4-CSF containers, and
    `overlay.assets_subdir` (not the overlay root holding `overlay.manifest`)
    for `CheckpointOverlay` checkpoints with a nonempty `assets_subdir`.
    """
    replacement = _replacement(qualified, repository, revision, stored_bytes)
    if recipe.inspect_replacement is None:
        return replacement
    try:
        inspected = recipe.inspect_replacement(metadata, replacement)
    except UsageError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(f"{source} has unreadable checkpoint metadata: {error}") from error
    if inspected is None:
        return replacement
    if not isinstance(inspected, Checkpoint):
        raise UsageError(f"{source}: recipe replacement inspection returned {type(inspected).__name__}")
    if recipe.page_tokens > 0 and inspected.context is not None and inspected.context % recipe.page_tokens:
        raise UsageError(
            f"{source}: checkpoint context ({inspected.context:,}) must be a multiple of"
            f" the recipe page size ({recipe.page_tokens})"
        )
    return inspected


def _is_commit_sha(revision: str | None) -> bool:
    return (
        isinstance(revision, str)
        and len(revision) == 40
        and all(ch in "0123456789abcdefABCDEF" for ch in revision)
    )


def _snapshot_commit(downloaded: Path, filename: str) -> str | None:
    """Return the 40-hex Hub snapshot commit directory name from a downloaded path, or None."""
    depth = len(PurePosixPath(filename).parts) - 1
    if depth < 0 or depth >= len(downloaded.parents):
        return None
    candidate = downloaded.parents[depth].name
    return candidate if _is_commit_sha(candidate) else None


def _pin_hub_revision(revision: str | None, downloaded: Path, filename: str) -> str | None:
    """Pin an unset or mutable Hub revision to the resolved 40-hex snapshot commit SHA."""
    if _is_commit_sha(revision):
        return revision
    return _snapshot_commit(downloaded, filename) or revision


def _overlays_for_manifests(
    selected: Sequence[CheckpointOverlay],
    all_overlays: tuple[CheckpointOverlay, ...],
) -> tuple[CheckpointOverlay, ...]:
    """Expand `selected` to every overlay in `all_overlays` sharing a manifest filename with it."""
    manifests = {overlay.manifest for overlay in selected}
    if not manifests:
        return ()
    return tuple(overlay for overlay in all_overlays if overlay.manifest in manifests)


def _hub_metadata(repository: str, revision: str | None, hub_cache: Path | None,
                  recipes: Sequence[Recipe]) -> tuple[Path, Path | None]:
    """Fetch root checkpoint architecture metadata (and plain safetensors index) without tensor payloads."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

    active_revision = revision
    try:
        metadata_file = "config.json"
        try:
            config_path = Path(
                hf_hub_download(repository, metadata_file, revision=active_revision, cache_dir=hub_cache)
            )
        except EntryNotFoundError:
            metadata_file = "model_index.json"
            config_path = Path(
                hf_hub_download(repository, metadata_file, revision=active_revision, cache_dir=hub_cache)
            )
        active_revision = _pin_hub_revision(active_revision, config_path, metadata_file)
        if metadata_file == "model_index.json":
            return config_path, None
        index_path = Path(
            hf_hub_download(repository, "model.safetensors.index.json", revision=active_revision, cache_dir=hub_cache)
        )
        return config_path, index_path
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
        raise _unsupported(
            f"{repository}{'@' + active_revision if active_revision else ''} is not a safetensors checkpoint"
            f" on Hugging Face: {type(error).__name__}",
            recipes,
        ) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error


def _hub_overlay_metadata(
    repository: str,
    revision: str | None,
    hub_cache: Path | None,
    overlays: tuple[CheckpointOverlay, ...],
    recipes: Sequence[Recipe],
    *,
    parsed_by_name: dict[str, dict | None] | None = None,
    root_metadata: tuple[Path, Path] | None = None,
    pinned_revision: list[str | None] | None = None,
) -> tuple[Path, Path, dict[CheckpointOverlay, int]] | None:
    """Fetch matching overlay manifests and their carrier config and safetensors index from Hugging Face."""
    if not overlays:
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
    from ignition.preparation.checkpoint import _overlay_manifest_files, _read_manifest_json

    if parsed_by_name is None:
        parsed_by_name = {}
    rev_box = [revision] if pinned_revision is None else pinned_revision
    matched: list[tuple[CheckpointOverlay, dict]] = []
    for overlay in overlays:
        if overlay.manifest not in parsed_by_name:
            try:
                manifest_path = Path(
                    hf_hub_download(repository, overlay.manifest, revision=rev_box[0], cache_dir=hub_cache)
                )
            except EntryNotFoundError:
                parsed_by_name[overlay.manifest] = None
            except (RepositoryNotFoundError, RevisionNotFoundError) as error:
                raise _unsupported(
                    f"{repository}{'@' + rev_box[0] if rev_box[0] else ''} is not a safetensors"
                    f" checkpoint on Hugging Face: {type(error).__name__}",
                    recipes,
                ) from error
            except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
                raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error
            else:
                before = rev_box[0]
                rev_box[0] = _pin_hub_revision(before, manifest_path, overlay.manifest)
                if not _is_commit_sha(before) and _is_commit_sha(rev_box[0]):
                    for key in [name for name, value in parsed_by_name.items() if value is None]:
                        del parsed_by_name[key]
                try:
                    parsed_by_name[overlay.manifest] = _read_manifest_json(manifest_path)
                except ValueError as error:
                    raise UsageError(f"{repository} has an unreadable overlay manifest: {error}") from error
        parsed = parsed_by_name[overlay.manifest]
        if parsed is not None and parsed.get("schema") == overlay.schema:
            matched.append((overlay, parsed))
    if not matched:
        return None
    if len({overlay.assets_subdir for overlay, _ in matched}) > 1:
        subdirs = ", ".join(sorted({repr(overlay.assets_subdir) for overlay, _ in matched}))
        raise UsageError(
            f"{repository} matches multiple overlay specifications with conflicting assets_subdir values: {subdirs}"
        )
    matched_bytes: dict[CheckpointOverlay, int] = {}
    for overlay, parsed in matched:
        try:
            entries = _overlay_manifest_files(parsed)
        except ValueError as error:
            raise UsageError(f"{repository} has an invalid overlay manifest: {error}") from error
        matched_bytes[overlay] = sum(size for _, size in entries)
    assets_subdir = matched[0][0].assets_subdir
    if not assets_subdir and root_metadata is not None:
        return root_metadata[0], root_metadata[1], matched_bytes
    prefix = f"{assets_subdir}/" if assets_subdir else ""
    config_file = f"{prefix}config.json"
    index_file = f"{prefix}model.safetensors.index.json"
    try:
        config_path = Path(hf_hub_download(repository, config_file, revision=rev_box[0], cache_dir=hub_cache))
        rev_box[0] = _pin_hub_revision(rev_box[0], config_path, config_file)
        index_path = Path(hf_hub_download(repository, index_file, revision=rev_box[0], cache_dir=hub_cache))
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
        target = f"{repository}{'@' + rev_box[0] if rev_box[0] else ''}"
        schemas = ", ".join(dict.fromkeys(overlay.schema for overlay, _ in matched))
        location = f" under {assets_subdir!r}" if assets_subdir else ""
        raise UsageError(
            f"{target} declares overlay {schemas} but lacks carrier metadata{location}: {type(error).__name__}"
        ) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error
    return config_path, index_path, matched_bytes


def resolve(model: str, hub_cache: Path | None = None, *, recipes: Sequence[Recipe] | None = None) -> ResolvedModel:
    """Resolve an alias, a Hugging Face repository id with an optional `@revision`, or a checkpoint directory.

    A directory or repository that no recipe declares is served by the recipe
    whose architecture its `config.json` names; when a root `config.json` is
    present it takes precedence and disables Diffusers `model_index.json`
    component aggregation. Plain checkpoints without a root `config.json` fall
    back to the top-level `model_index.json` pipeline class (`_class_name`) and
    aggregate weights across declared component subdirectories. Overlay
    carriers always use `config.json` from `overlay.assets_subdir` (or the
    checkpoint root when empty), and MXFP4-CSF containers (`manifest.json` with
    schema `lil-mxfp4-csf-checkpoint/1`) take precedence over overlay detection.
    """
    if recipes is None:
        recipes = current_recipes()
    directory = Path(model).expanduser()
    if directory.is_dir():
        directory = directory.resolve()
        try:
            container = _csf_container(directory)
        except (OSError, ValueError) as error:
            raise UsageError(f"{directory} has an unreadable checkpoint manifest: {error}") from error
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                # A directory that a recipe declares keeps its declared placement.
                if Path(checkpoint.repository).is_absolute() and Path(checkpoint.repository).resolve() == directory:
                    return ResolvedModel(recipe, checkpoint, directory)
        matched_overlays = {} if container is not None else _detect_overlays(directory, recipes)
        overlays = tuple(matched_overlays)
        if len({overlay.assets_subdir for overlay in overlays}) > 1:
            subdirs = ", ".join(sorted({repr(overlay.assets_subdir) for overlay in overlays}))
            raise UsageError(
                f"{directory} matches multiple overlay specifications with conflicting assets_subdir values: {subdirs}"
            )
        if container is not None:
            metadata = directory / "metadata"
        elif overlays:
            from ignition.preparation.checkpoint import checkpoint_assets_root

            try:
                metadata = checkpoint_assets_root(directory, overlays[0], manifest=matched_overlays[overlays[0]])
            except ValueError as error:
                raise UsageError(f"{directory} has an invalid overlay release: {error}") from error
        else:
            metadata = directory
        recipe, qualified = _supporting(
            metadata / "config.json", str(directory), recipes, overlays,
            allow_model_index=container is None and not overlays,
        )
        # The directory's path identifies its measurements on this host.
        revision = hashlib.sha256(str(directory).encode()).hexdigest()[:40]
        if qualified.overlay is not None:
            from ignition.preparation.checkpoint import check_overlay

            try:
                _, stored = check_overlay(
                    directory,
                    qualified.overlay,
                    manifest=matched_overlays[qualified.overlay],
                    complete=False,
                    require_carrier_size=True,
                )
            except ValueError as error:
                raise UsageError(f"{directory} has an invalid overlay release: {error}") from error
        else:
            from ignition.preparation.checkpoint import safetensors_index_path, safetensors_single_path

            index = safetensors_index_path(directory)
            single = None if index is not None else safetensors_single_path(directory)
            stored = (_csf_stored_bytes(container, directory) if container is not None else
                      _diffusers_stored_bytes(directory, str(directory), require_complete=True)
                      if _is_diffusers_snapshot(directory) else
                      _stored_bytes(index, str(directory)) if index is not None else
                      single.stat().st_size if single is not None else qualified.stored_bytes)
        replacement = _resolve_replacement(recipe, qualified, metadata, str(directory), revision, stored, str(directory))
        return ResolvedModel(recipe, replacement, directory)
    repository, _, revision = model.partition("@")
    if "/" not in repository:
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                if checkpoint.alias == model:
                    if Path(checkpoint.repository).is_absolute():
                        if not Path(checkpoint.repository).is_dir():
                            raise UsageError(f"checkpoint directory is unavailable: {checkpoint.repository}")
                        return replace(resolve(checkpoint.repository, hub_cache, recipes=recipes),
                                       recipe=recipe, checkpoint=checkpoint)
                    return ResolvedModel(recipe, checkpoint)
        suggestions = get_close_matches(model, aliases(recipes), n=1, cutoff=0.6)
        hint = f"; did you mean {suggestions[0]!r}?" if suggestions else ""
        raise _unsupported(f"unknown model {model!r}{hint}", recipes)
    repo_overlays: list[CheckpointOverlay] = []
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            matches = (checkpoint.repository == repository if Path(checkpoint.repository).is_absolute()
                       else checkpoint.repository.casefold() == repository.casefold())
            if matches and revision in ("", checkpoint.revision):
                return ResolvedModel(recipe, checkpoint)
            if matches and checkpoint.overlay is not None:
                repo_overlays.append(checkpoint.overlay)
    all_overlays = tuple(dict.fromkeys(
        checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
        if checkpoint.overlay is not None
    ))
    active_revision: list[str | None] = [revision or None]
    manifest_cache: dict[str, dict | None] = {}
    repo_probe = _overlays_for_manifests(repo_overlays, all_overlays)
    hub_overlay = _hub_overlay_metadata(
        repository, active_revision[0], hub_cache, repo_probe, recipes,
        parsed_by_name=manifest_cache, pinned_revision=active_revision,
    )
    if hub_overlay is None:
        try:
            config_path, index_path = _hub_metadata(repository, active_revision[0], hub_cache, recipes)
        except UsageError as error:
            from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

            if isinstance(error.__cause__, (RepositoryNotFoundError, RevisionNotFoundError)):
                raise
            remaining = tuple(o for o in all_overlays if o.manifest not in manifest_cache)
            hub_overlay = _hub_overlay_metadata(
                repository, active_revision[0], hub_cache, remaining, recipes,
                parsed_by_name=manifest_cache, pinned_revision=active_revision,
            )
            if hub_overlay is None:
                raise
        else:
            before = active_revision[0]
            active_revision[0] = _pin_hub_revision(before, config_path, config_path.name)
            if not _is_commit_sha(before) and _is_commit_sha(active_revision[0]):
                for key in [name for name, value in manifest_cache.items() if value is None]:
                    del manifest_cache[key]
            is_model_index = config_path.name == "model_index.json"
            root_metadata = (
                (config_path, index_path)
                if (not is_model_index and index_path is not None)
                else None
            )
            if is_model_index:
                hub_overlay = None
            else:
                try:
                    architectures = _checkpoint_architectures(config_path, allow_model_index=False)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    architectures = None
                arch_overlays = tuple(dict.fromkeys(
                    checkpoint.overlay for recipe in recipes for checkpoint in recipe.checkpoints
                    if checkpoint.overlay is not None
                    and isinstance(architectures, list) and checkpoint.architecture in architectures
                ))
                arch_probe = _overlays_for_manifests(arch_overlays, all_overlays)
                hub_overlay = _hub_overlay_metadata(
                    repository, active_revision[0], hub_cache, arch_probe, recipes,
                    parsed_by_name=manifest_cache, root_metadata=root_metadata,
                    pinned_revision=active_revision,
                )
            if hub_overlay is None:
                try:
                    recipe, qualified = _supporting(config_path, model, recipes)
                except UsageError:
                    remaining = tuple(o for o in all_overlays if o.manifest not in manifest_cache)
                    hub_overlay = _hub_overlay_metadata(
                        repository, active_revision[0], hub_cache, remaining, recipes,
                        parsed_by_name=manifest_cache, root_metadata=root_metadata,
                        pinned_revision=active_revision,
                    )
                    if hub_overlay is None:
                        raise
                else:
                    # The hub cache stores each file under its commit hash.
                    snapshot_revision = config_path.parent.name
                    hub_revision = snapshot_revision if _is_commit_sha(snapshot_revision) else active_revision[0]
                    stored = (
                        _diffusers_stored_bytes(
                            config_path.parent,
                            model,
                            hub_repository=repository,
                            hub_revision=hub_revision,
                            hub_cache=hub_cache,
                        )
                        if is_model_index else
                        _stored_bytes(index_path, model, hub_repository=repository, hub_revision=hub_revision)
                    )
                    replacement = _resolve_replacement(
                        recipe, qualified, config_path.parent, repository, snapshot_revision, stored, model,
                    )
                    return ResolvedModel(recipe, replacement)
    config_path, index_path, matched_bytes = hub_overlay
    recipe, qualified = _supporting(
        config_path, model, recipes, tuple(matched_bytes), allow_model_index=False,
    )
    matched_overlay = qualified.overlay
    depth = len(PurePosixPath(matched_overlay.assets_subdir).parts) if matched_overlay.assets_subdir else 0
    snapshot_root = config_path.parents[depth]
    hub_revision = snapshot_root.name if _is_commit_sha(snapshot_root.name) else active_revision[0]
    hub_prefix = f"{matched_overlay.assets_subdir}/" if matched_overlay.assets_subdir else ""
    stored = (
        _stored_bytes(
            index_path,
            model,
            hub_repository=repository,
            hub_revision=hub_revision,
            hub_prefix=hub_prefix,
        )
        + matched_bytes[matched_overlay]
    )
    replacement = _resolve_replacement(
        recipe, qualified, config_path.parent, repository, snapshot_root.name, stored, model
    )
    return ResolvedModel(recipe, replacement)
