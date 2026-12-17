# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for multi-deployment unified export CLI orchestration and argv rewriting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition.cli.serve import _rewrite_export_argv
from ignition.parameters import OptionArity


def test_rewrite_export_argv_strips_flags_and_preserves_other_arguments():
    arities = {
        "--enable-offload": OptionArity(0, 0),
        "--offload-only": OptionArity(0, 0),
        "--offload-predictor": OptionArity(1, 1),
        "--offload-predictor-weights": OptionArity(1, 1),
        "--offload-extents-dir": OptionArity(1, 1),
        "--gpus": OptionArity(1, 1),
        "--config": OptionArity(1, 1),
    }
    tokens = [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--enable-offload",
        "--offload-predictor",
        "learned",
        "--offload-predictor-weights=/tmp/pred.safetensors",
    ]
    res_argv = _rewrite_export_argv(
        tokens,
        arities=arities,
        strip_flags=(
            "--enable-offload",
            "--offload-only",
            "--offload-predictor",
            "--offload-predictor-weights",
            "--offload-extents-dir",
        ),
        extra_args=("--offload-extents-dir", "/tmp/ext"),
        destination=Path("/tmp/stage/00-resident"),
    )
    assert res_argv == [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--offload-extents-dir",
        "/tmp/ext",
        "--_export-destination",
        "/tmp/stage/00-resident",
    ]

    off_argv = _rewrite_export_argv(
        tokens,
        arities=arities,
        strip_flags=("--enable-offload", "--offload-only", "--offload-extents-dir"),
        extra_args=("--enable-offload", "--offload-only", "--offload-extents-dir", "/tmp/ext"),
        destination=Path("/tmp/stage/01-offload"),
    )
    assert off_argv == [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--offload-predictor",
        "learned",
        "--offload-predictor-weights=/tmp/pred.safetensors",
        "--enable-offload",
        "--offload-only",
        "--offload-extents-dir",
        "/tmp/ext",
        "--_export-destination",
        "/tmp/stage/01-offload",
    ]


def test_export_unified_falls_back_to_cache_and_cleans_temporary_shared_staging(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, ParameterGroup, RecipeParameters

    @dataclass(frozen=True)
    class _StagingGroup(ParameterGroup):
        enabled: bool = True
        extents_dir: str | None = None

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            shared = self.extents_dir or str(
                Path(staging_dir) / "slabs" if staging_dir is not None else Path(kernel_cache) / "slabs"
            )
            return (
                ("resident", replace(self, enabled=False, extents_dir=shared), ("--enable",), ("--ext", shared)),
                ("offload", replace(self, enabled=True, extents_dir=shared), ("--enable",), ("--enable", "--ext", shared)),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        staging: _StagingGroup = _StagingGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
                "export_staging": "",
            },
        },
        True,
    )
    assert cfg.directory("export_staging") is None

    seen_cmds: list[list[str]] = []
    created_shared: list[Path] = []

    def _fake_runner(cmd, *, label):
        seen_cmds.append(list(cmd))
        ext_idx = cmd.index("--ext") + 1
        shared_path = Path(cmd[ext_idx])
        shared_path.mkdir(parents=True, exist_ok=True)
        (shared_path / f"{label}.bin").write_bytes(b"slab")
        created_shared.append(shared_path)

    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=())))
    monkeypatch.setattr(serve_mod, "derive", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(payloads=len(child_dirs)),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    model = SimpleNamespace(cached=lambda hub: True, directory=None)
    args = SimpleNamespace(
        ranks=1,
        reuse_weights=False,
        gpus="0",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--enable"],
        _option_arities={"--enable": OptionArity(0, 0), "--ext": OptionArity(1, 1)},
    )
    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    initial_specs = params.unified_export_plan(ctx, kernel_cache=cfg.directory("kernel_cache"))
    assert initial_specs is not None

    rc = serve_mod._export_unified(
        args,
        cfg,
        model,
        initial_specs,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=params,
        context=ctx,
        runner=_fake_runner,
    )
    assert rc == 0
    assert len(seen_cmds) == 2
    assert created_shared[0] == created_shared[1]
    assert created_shared[0].is_relative_to(cfg.directory("core_cache"))
    assert not created_shared[0].exists()
    assert list(cfg.directory("core_cache").glob(".unified-export-*")) == []

    # Explicit extents_dir stays outside temporary staging and persists after combine.
    explicit_dir = tmp_path / "persistent-slabs"
    explicit_params = _Params(staging=_StagingGroup(enabled=True, extents_dir=str(explicit_dir)))
    explicit_ctx = ParameterContext(root=explicit_params, defaults=params, command="export")
    explicit_specs = explicit_params.unified_export_plan(explicit_ctx, kernel_cache=cfg.directory("kernel_cache"))
    created_shared.clear()
    rc2 = serve_mod._export_unified(
        args,
        cfg,
        model,
        explicit_specs,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=explicit_params,
        context=explicit_ctx,
        runner=_fake_runner,
    )
    assert rc2 == 0
    assert created_shared == [explicit_dir, explicit_dir]
    assert (explicit_dir / "resident.bin").is_file()
    assert (explicit_dir / "offload.bin").is_file()


def test_export_unified_multi_tp_skips_optional_capacity_errors_and_passes_lcm_shards(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.errors import CapacityError
    from ignition.parameters import (
        ParameterContext,
        ParameterGroup,
        RecipeParameters,
        UnifiedExportVariant,
    )

    @dataclass(frozen=True)
    class _VariantGroup(ParameterGroup):
        enabled: bool = True
        mode: str = "both"

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            shared = str(Path(staging_dir) / "slabs") if staging_dir is not None else str(Path(kernel_cache) / "slabs")
            return (
                UnifiedExportVariant(
                    label="resident",
                    group=replace(self, enabled=False, mode="resident"),
                    strip_flags=("--enable",),
                    extra_args=("--ext", shared),
                    optional_on_capacity_error=True,
                ),
                UnifiedExportVariant(
                    label="offload",
                    group=replace(self, enabled=True, mode="offload"),
                    strip_flags=("--enable",),
                    extra_args=("--enable", "--ext", shared),
                    optional_on_capacity_error=False,
                ),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        variant: _VariantGroup = _VariantGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    fake_gpus = tuple(SimpleNamespace(index=i) for i in range(4))
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=fake_gpus)))

    def _fake_derive(_cfg, _model, _host, *, gpus, parameters, **_kw):
        gpu_count = len(gpus.split(","))
        if parameters.variant.mode == "resident" and gpu_count < 4:
            raise CapacityError(f"resident does not fit on {gpu_count} GPU(s)")
        return SimpleNamespace(world_size=gpu_count)

    seen_jobs: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(serve_mod, "derive", _fake_derive)
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(
            payloads=len(child_dirs),
            total_bytes=4 << 30,
            shared_bytes=1 << 30,
            shard_bytes=2 << 30,
            per_tp_bytes=1 << 30,
            divergences=[],
        ),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    model = SimpleNamespace(cached=lambda hub: True, directory=None)
    args = SimpleNamespace(
        ranks=1,
        reuse_weights=False,
        gpus="0,1,2,3",
        tuning_gpus=None,
        fail_on_divergence=False,
        _raw_argv=["export", "demo", "--tp", "1,2,4", "--gpus", "0,1,2,3", "--enable"],
        _option_arities={"--enable": OptionArity(0, 0), "--ext": OptionArity(1, 1)},
    )
    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, lcm_shards=4, command="export")
    rc = serve_mod._export_unified(
        args,
        cfg,
        model,
        None,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=params,
        context=ctx,
        tp_sizes=(1, 2, 4),
        runner=lambda cmd, *, label: seen_jobs.append((label, list(cmd))),
    )
    assert rc == 0
    assert [label for label, _ in seen_jobs] == ["tp1-offload", "tp2-offload", "tp4-resident", "tp4-offload"]
    for label, cmd in seen_jobs:
        assert "--tp" not in cmd
        assert cmd[cmd.index("--_lcm-shards") + 1] == "4"
        assert "--_lcm-atom-dir" in cmd
    assert seen_jobs[0][1][seen_jobs[0][1].index("--gpus") + 1] == "0"
    assert seen_jobs[1][1][seen_jobs[1][1].index("--gpus") + 1] == "0,1"
    assert seen_jobs[2][1][seen_jobs[2][1].index("--gpus") + 1] == "0,1,2,3"
    assert seen_jobs[3][1][seen_jobs[3][1].index("--gpus") + 1] == "0,1,2,3"


def test_combine_subcommand_removed_and_relocate_weights_registered():
    from ignition.cli import _parser

    parser = _parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["combine", "a", "--output", "b"])

    parsed = parser.parse_args([
        "relocate-weights",
        "/tmp/core",
        "--weight-repo",
        "org/weights@" + "a" * 40,
        "--output",
        "/tmp/out",
    ])
    assert parsed.command == "relocate-weights"
    assert parsed.prefix == "weights/"


def test_column_partitions_cover_only_the_single_row_weight_view():
    import torch
    from ignition.preparation.rebuild_manifest import partition_dim1

    # A single row can be contiguous while retaining the wider parent row stride.
    weight = torch.arange(16, dtype=torch.int16).reshape(2, 8)[1:, 2:6]
    parts = partition_dim1(weight, 2, (0, 1)).parts
    assert [(part.byte_offset, part.atom_row_bytes) for part in parts] == [(0, 4), (4, 4)]


def test_strided_field_3d_and_partition_descriptors_validate():
    import torch
    from ignition.preparation.execution import StridedFieldSpec, StridedInitializerSpec
    from ignition.preparation.rebuild_manifest import (
        Opaque,
        PartitionPart,
        Partitioned,
        Replicated,
        annotate_partition,
        lookup_partition,
        partition_dim0,
        partition_dim1,
    )

    f3d = StridedFieldSpec(
        address=0x1000,
        destination_stride=512,
        source_offset=0,
        nbytes=32,
        inner_count=8,
        inner_source_stride=32,
        inner_destination_stride=64,
    )
    init = StridedInitializerSpec(
        source_path="/tmp/slab.bin",
        record_stride=256,
        record_count=4,
        fields=(f3d,),
    )
    native = init.to_native_dict()
    assert native["fields"][0]["inner_count"] == 8
    assert native["fields"][0]["inner_destination_stride"] == 64

    with pytest.raises(ValueError, match="inner strides must be 0"):
        StridedFieldSpec(address=0x1000, destination_stride=64, source_offset=0, nbytes=32,
                         inner_count=1, inner_source_stride=32, inner_destination_stride=32)

    t0 = torch.zeros((8, 4), dtype=torch.uint8)
    spec0 = partition_dim0(t0, 4, (0, 1))
    assert len(spec0.parts) == 2
    assert spec0.parts[0].byte_offset == 0 and spec0.parts[1].byte_offset == 16
    annotate_partition(t0, spec0)
    assert lookup_partition(t0) == spec0

    t1 = torch.zeros((8, 4), dtype=torch.uint8)
    spec1 = partition_dim1(t1, 4, (2, 3))
    assert spec1.parts[0] == PartitionPart(
        shard_index=2, byte_offset=0, outer_rows=8, outer_stride_bytes=4, atom_row_bytes=2,
    )
    assert spec1.parts[1] == PartitionPart(
        shard_index=3, byte_offset=2, outer_rows=8, outer_stride_bytes=4, atom_row_bytes=2,
    )
    annotate_partition(t1, Replicated())
    assert lookup_partition(t1) == Replicated()
    annotate_partition(t1, Opaque())
    assert lookup_partition(t1) == Opaque()

    # Mutating a live annotated tensor's storage must fail closed rather than silently dropping
    # its partition annotation into Replicated.
    t_mut = torch.zeros((8, 4), dtype=torch.uint8)
    annotate_partition(t_mut, partition_dim0(t_mut, 4, (0, 1)))
    t_mut.data = torch.ones((8, 4), dtype=torch.uint8)
    with pytest.raises(ValueError, match="changed after annotate_partition"):
        lookup_partition(t_mut)
    # Re-annotating after storage replacement updates the recorded fingerprint.
    annotate_partition(t_mut, Opaque())
    assert lookup_partition(t_mut) == Opaque()

    # Stale weakref entries left behind after object death (id reuse) must be evicted cleanly.
    import weakref
    from ignition.preparation import rebuild_manifest as rm

    t_fresh = torch.zeros((4, 4), dtype=torch.uint8)
    other = torch.zeros((4, 4), dtype=torch.uint8)
    rm._PARTITIONS[id(t_fresh)] = {
        "reference": weakref.ref(other),
        "fingerprint": (0, 0, 0, (), ()),
        "spec": Opaque(),
    }
    assert lookup_partition(t_fresh) is None
    assert id(t_fresh) not in rm._PARTITIONS


def test_parse_tp_sizes_sorting_and_validation():
    from ignition.cli.serve import _parse_tp_sizes
    from ignition.errors import UsageError

    assert _parse_tp_sizes(None) == ()
    assert _parse_tp_sizes("4,1,2") == (1, 2, 4)
    assert _parse_tp_sizes(" 2 , 1 ") == (1, 2)
    assert _parse_tp_sizes("4") == (4,)

    for bad in ("", "1,2,2", "0", "-1", "1,-2", "1,,2", "abc"):
        with pytest.raises(UsageError):
            _parse_tp_sizes(bad)


def test_export_unified_rejects_tp_exceeding_gpus_and_no_weights_up_front(tmp_path, monkeypatch):
    import ignition.cli.serve as serve_mod
    from ignition.cli.config import Configuration
    from ignition.errors import CapacityError, UsageError
    from ignition.parameters import ParameterContext, RecipeParameters

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    fake_gpus = tuple(SimpleNamespace(index=i) for i in range(2))
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=fake_gpus)))
    spawned = []
    params = RecipeParameters()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    model = SimpleNamespace(cached=lambda hub: True, directory=None)

    # --tp 1,2,4 with --gpus 0,1 must fail before spawning any child.
    args_small_pool = SimpleNamespace(
        ranks=1,
        no_weights=False,
        reuse_weights=False,
        gpus="0,1",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--tp", "1,2,4", "--gpus", "0,1"],
        _option_arities={},
    )
    with pytest.raises(UsageError, match="fewer than max --tp 4"):
        serve_mod._export_unified(
            args_small_pool,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=(1, 2, 4),
            runner=lambda cmd, *, label: spawned.append(label),
        )
    assert spawned == []

    # Without --gpus, host GPU count < max --tp raises CapacityError.
    args_no_gpus = SimpleNamespace(
        ranks=1,
        no_weights=False,
        reuse_weights=False,
        gpus=None,
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--tp", "1,2,4"],
        _option_arities={},
    )
    with pytest.raises(CapacityError, match="fewer than max --tp 4"):
        serve_mod._export_unified(
            args_no_gpus,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=(1, 2, 4),
            runner=lambda cmd, *, label: spawned.append(label),
        )
    assert spawned == []

    # --tp 1,2 --no-weights must be rejected up front before spawning children or requiring blobs dir.
    args_no_weights = SimpleNamespace(
        ranks=1,
        no_weights=True,
        reuse_weights=False,
        gpus="0,1",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--tp", "1,2", "--no-weights"],
        _option_arities={},
    )
    with pytest.raises(UsageError, match="--no-weights cannot accompany unified"):
        serve_mod._export_unified(
            args_no_weights,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=(1, 2),
            runner=lambda cmd, *, label: spawned.append(label),
        )
    assert spawned == []

    # Also verify top-level serve.export rejects --tp 1,2 --no-weights before the blob-cache check.
    fake_recipe = SimpleNamespace(export_repository=None, parameters=params)
    fake_model = SimpleNamespace(
        recipe=fake_recipe,
        checkpoint=SimpleNamespace(alias="demo"),
        cached=lambda hub: True,
        directory=None,
    )
    monkeypatch.setattr(serve_mod.Configuration, "load", lambda path: cfg)
    monkeypatch.setattr(serve_mod, "resolve_model", lambda c, m: fake_model)
    monkeypatch.setattr(serve_mod, "resolve_parameters", lambda *a, **kw: params)
    args_top = SimpleNamespace(
        config=None,
        model="demo",
        ranks=1,
        roce_ring=False,
        roce_chain=False,
        transfer_streams=None,
        tuning_gpus=None,
        export_destination=None,
        tp="1,2",
        no_weights=True,
        reuse_weights=False,
        gpus="0,1",
        _raw_argv=["export", "demo", "--tp", "1,2", "--no-weights"],
        _option_arities={},
    )
    with pytest.raises(UsageError, match="--no-weights cannot accompany unified"):
        serve_mod.export(args_top)


def test_single_tp_unified_export_sets_lcm_shards_1_and_forwards_fail_on_divergence(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, ParameterGroup, RecipeParameters

    @dataclass(frozen=True)
    class _OffloadGroup(ParameterGroup):
        enabled: bool = True

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            # Single-TP unified export without --tp keeps context.lcm_shards as None.
            assert context.lcm_shards is None
            return (
                ("resident", replace(self, enabled=False), ("--enable",), ()),
                ("offload", replace(self, enabled=True), ("--enable",), ("--enable",)),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        offload: _OffloadGroup = _OffloadGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=())))
    monkeypatch.setattr(serve_mod, "derive", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    assemble_kwargs = {}

    def _fake_assemble(child_dirs, combined_dir, **kw):
        assemble_kwargs.update(kw)
        return SimpleNamespace(payloads=len(child_dirs))

    monkeypatch.setattr(core_snapshot_mod, "payload_assemble_lcm", _fake_assemble)
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    seen_cmds: list[list[str]] = []
    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    model = SimpleNamespace(cached=lambda hub: True, directory=None)
    args = SimpleNamespace(
        ranks=1,
        no_weights=False,
        reuse_weights=False,
        fail_on_divergence=True,
        gpus="0,1,2,3",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--gpus", "0,1,2,3", "--enable", "--fail-on-divergence"],
        _option_arities={"--enable": OptionArity(0, 0)},
    )
    rc = serve_mod._export_unified(
        args,
        cfg,
        model,
        None,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=params,
        context=ctx,
        tp_sizes=(),
        runner=lambda cmd, *, label: seen_cmds.append(list(cmd)),
    )
    assert rc == 0
    assert len(seen_cmds) == 2
    atom_dirs = set()
    for cmd in seen_cmds:
        assert "--fail-on-divergence" not in cmd
        assert cmd[cmd.index("--_lcm-shards") + 1] == "1"
        atom_dirs.add(cmd[cmd.index("--_lcm-atom-dir") + 1])
    assert len(atom_dirs) == 1
    assert assemble_kwargs["fail_on_divergence"] is True


def test_child_export_bypasses_core_cache_and_preserves_kernel_cache(tmp_path, monkeypatch):
    import ignition.cli.serve as serve_mod
    from ignition.cli.config import Configuration
    from ignition.preparation import core_file, core_snapshot, runtime_core

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    fake_model = SimpleNamespace(
        recipe=SimpleNamespace(export_repository=None, parameters=None),
        checkpoint=SimpleNamespace(alias="demo"),
    )
    monkeypatch.setattr(serve_mod.Configuration, "load", lambda path: cfg)
    monkeypatch.setattr(serve_mod, "resolve_model", lambda c, m: fake_model)

    observed = {}

    def _fake_prepare(args, *, destination=None):
        opts = core_snapshot._OPTIONS.get()
        observed["destination"] = destination
        observed["cache"] = opts.cache
        observed["kernel_cache"] = opts.kernel_cache
        observed["lcm_atom_dir"] = opts.lcm_atom_dir
        observed["lcm_shards"] = opts.lcm_shards
        observed["core_file_options"] = core_file._options(destination)
        observed["runtime_cache_options"] = runtime_core._cache_options(opts)
        return 0, SimpleNamespace(entry_path=None)

    monkeypatch.setattr(serve_mod, "_prepare", _fake_prepare)

    child_dest = tmp_path / "stage" / "00-tp1-offload"
    atom_dir = tmp_path / "stage" / "atoms"
    args_child = SimpleNamespace(
        config=None,
        model="demo",
        ranks=1,
        roce_ring=False,
        roce_chain=False,
        transfer_streams=None,
        tuning_gpus=None,
        export_destination=child_dest,
        tp=None,
        no_weights=False,
        reuse_weights=False,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
    )
    assert serve_mod.export(args_child) == 0
    assert observed["destination"] == child_dest
    assert observed["cache"] is None
    assert observed["kernel_cache"] == cfg.directory("kernel_cache")
    assert observed["lcm_atom_dir"] == atom_dir
    assert observed["lcm_shards"] == 4
    assert observed["core_file_options"]["cache"] is None
    assert observed["runtime_cache_options"]["cache"] is None
    assert not cfg.directory("core_cache").exists()


def test_export_unified_skips_optional_usage_error_and_guards_empty_variants(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.errors import CapacityError, UsageError
    from ignition.parameters import (
        ParameterContext,
        ParameterGroup,
        RecipeParameters,
        UnifiedExportVariant,
    )

    @dataclass(frozen=True)
    class _VariantGroup(ParameterGroup):
        mode: str = "both"
        emit_empty: bool = False

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if self.emit_empty:
                return ()
            return (
                UnifiedExportVariant(
                    label="resident",
                    group=replace(self, mode="resident"),
                    optional_on_capacity_error=True,
                ),
                UnifiedExportVariant(
                    label="offload",
                    group=replace(self, mode="offload"),
                    optional_on_capacity_error=False,
                ),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        variant: _VariantGroup = _VariantGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    fake_gpus = tuple(SimpleNamespace(index=i) for i in range(4))
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=fake_gpus)))
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(payloads=len(child_dirs)),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    # TP1 resident raises UsageError (filtered world size), TP2 resident raises CapacityError, TP4 fits both.
    def _fake_derive(_cfg, _model, _host, *, gpus, parameters, **_kw):
        gpu_count = len(gpus.split(","))
        if parameters.variant.mode == "resident" and gpu_count == 1:
            raise UsageError("no supported tensor-parallel size remains for resident on TP1")
        if parameters.variant.mode == "resident" and gpu_count == 2:
            raise CapacityError("resident does not fit on 2 GPUs")
        return SimpleNamespace(world_size=gpu_count)

    monkeypatch.setattr(serve_mod, "derive", _fake_derive)
    seen_labels: list[str] = []
    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, lcm_shards=4, command="export")
    model = SimpleNamespace(cached=lambda hub: True, directory=None)
    args = SimpleNamespace(
        ranks=1,
        no_weights=False,
        reuse_weights=False,
        fail_on_divergence=False,
        gpus="0,1,2,3",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--tp", "1,2,4", "--gpus", "0,1,2,3"],
        _option_arities={},
    )
    rc = serve_mod._export_unified(
        args,
        cfg,
        model,
        None,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=params,
        context=ctx,
        tp_sizes=(1, 2, 4),
        runner=lambda cmd, *, label: seen_labels.append(label),
    )
    assert rc == 0
    assert seen_labels == ["tp1-offload", "tp2-offload", "tp4-resident", "tp4-offload"]

    # Required (optional_on_capacity_error=False) variant failing with UsageError still propagates.
    def _fail_required(_cfg, _model, _host, *, gpus, parameters, **_kw):
        if parameters.variant.mode == "offload":
            raise UsageError("invalid user flag on offload")
        return SimpleNamespace(world_size=len(gpus.split(",")))

    monkeypatch.setattr(serve_mod, "derive", _fail_required)
    with pytest.raises(UsageError, match="invalid user flag on offload"):
        serve_mod._export_unified(
            args,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=(1, 2, 4),
            runner=lambda cmd, *, label: None,
        )

    # Empty variant tuple raises a clear UsageError instead of AssertionError.
    empty_params = _Params(variant=_VariantGroup(emit_empty=True))
    empty_ctx = ParameterContext(root=empty_params, defaults=empty_params, command="export")
    with pytest.raises(UsageError, match="no export variants declared"):
        serve_mod._export_unified(
            args,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=empty_params,
            context=empty_ctx,
            tp_sizes=(1, 2),
            runner=lambda cmd, *, label: None,
        )


def test_lcm_shards_propagates_to_resolve_parameters_and_planning_pre_context(tmp_path):
    from dataclasses import dataclass
    from types import MappingProxyType
    from ignition import planning
    from ignition.cli.preparation import resolve_parameters
    from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
    from ignition.parameters import RecipeParameters
    from ignition.preparation.core_snapshot import export_options

    observed = {"resolve": [], "validate": [], "filter": [], "costs": []}

    @dataclass(frozen=True)
    class _SpyParameters(RecipeParameters):
        def resolve(self, args, configuration, alias, context):
            observed["resolve"].append(context.lcm_shards)
            return super().resolve(args, configuration, alias, context)

        def validate(self, context):
            observed["validate"].append(context.lcm_shards)
            return super().validate(context)

        def filter_world_sizes(self, world_sizes, context):
            observed["filter"].append(context.lcm_shards)
            return super().filter_world_sizes(world_sizes, context)

        def adjust_rank_costs(self, costs, context):
            observed["costs"].append(context.lcm_shards)
            return super().adjust_rank_costs(costs, context)

    params = _SpyParameters(max_concurrency=1, max_concurrency_limit=4, prefill_chunk=4096)
    checkpoint = Checkpoint(
        alias="spy-model",
        repository="example/spy-model",
        revision="ab12cd34" + "0" * 32,
        architecture="SpyForCausalLM",
        stored_bytes=1 << 30,
        device_bytes=1 << 30,
    )
    recipe = Recipe(
        name="spy",
        served_model_name="spy",
        checkpoints=(checkpoint,),
        context=8192,
        page_tokens=64,
        parameters=params,
        ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 16, 1 << 28)}),
        plain_ranks=MappingProxyType({}),
        prepare=lambda *a, **kw: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )
    model = SimpleNamespace(recipe=recipe, checkpoint=checkpoint)
    args = SimpleNamespace(command="export", lcm_shards=None)
    resolved = resolve_parameters(model, args, lcm_shards=4)
    assert observed["resolve"] == [4]
    assert observed["validate"][-1] == 4

    gpus = (planning.Gpu(0, "Test GPU", "GPU-0000", 32 << 30, 30 << 30, (12, 0)),)
    observed["validate"].clear()
    observed["filter"].clear()
    observed["costs"].clear()
    result = planning.plan(recipe, checkpoint, gpus, selected=(0,), parameters=resolved, lcm_shards=4)
    assert result.lcm_shards == 4
    assert result.parameter_context.lcm_shards == 4
    assert observed["validate"] and all(v == 4 for v in observed["validate"])
    assert observed["filter"] == [4]
    assert observed["costs"] and all(v == 4 for v in observed["costs"])

    # Also verify implicit propagation via active export_options context.
    observed["validate"].clear()
    observed["filter"].clear()
    with export_options(tmp_path / "cache", lcm_shards=6):
        result2 = planning.plan(recipe, checkpoint, gpus, selected=(0,), parameters=resolved)
    assert result2.lcm_shards == 6
    assert result2.parameter_context.lcm_shards == 6
    assert observed["validate"] and all(v == 6 for v in observed["validate"])
    assert observed["filter"] == [6]


def test_relocate_weights_cli_rejects_empty_and_leading_slash_prefix(tmp_path):
    from ignition.cli import publishing
    from ignition.errors import UsageError

    commit = "a" * 40
    for bad_prefix in ("", "/weights/"):
        with pytest.raises(UsageError, match="--prefix"):
            publishing.relocate_weights(
                SimpleNamespace(
                    core=tmp_path / "core",
                    weight_repo=f"org/weights@{commit}",
                    output=tmp_path / "out",
                    prefix=bad_prefix,
                )
            )


def _fake_sm120_host(count: int, *, name: str = "RTX PRO 6000 Blackwell", free_gib: int = 90):
    from ignition import planning
    from ignition.cli.preparation import Host

    return Host(
        gpus=tuple(
            planning.Gpu(i, name, f"GPU-{i:04d}", 96 << 30, free_gib << 30, (12, 0))
            for i in range(count)
        ),
        restriction=None,
    )


def test_child_tuning_gpus_arg_derives_replicas_and_enforces_invariants():
    from ignition.cli.serve import _child_tuning_gpus_arg
    from ignition.errors import UsageError

    host16 = _fake_sm120_host(16)
    all16 = ",".join(str(i) for i in range(16))
    first15 = ",".join(str(i) for i in range(15))

    # Absent --tuning-gpus returns None without inspecting devices.
    assert _child_tuning_gpus_arg(None, "0,1,2", 3, host16) is None

    # 16-GPU pool across TP1, TP2, TP3, TP4.
    assert _child_tuning_gpus_arg("0-15", "0", 1, host16) == all16
    assert _child_tuning_gpus_arg("0-15", "0,1", 2, host16) == all16
    assert _child_tuning_gpus_arg("0-15", "0,1,2", 3, host16) == first15
    assert _child_tuning_gpus_arg("0-15", "0,1,2,3", 4, host16) == all16

    # Non-zero serving GPUs are placed first while preserving remaining pool order.
    assert _child_tuning_gpus_arg("0-15", "4,5,6", 3, host16) == "4,5,6,0,1,2,3,7,8,9,10,11,12,13,14"
    assert _child_tuning_gpus_arg("0-15", "4,5,6,7", 4, host16) == "4,5,6,7,0,1,2,3,8,9,10,11,12,13,14,15"

    # Small pool: TP2 gets 2 replicas; TP4 fits only 1 replica and cleanly drops --tuning-gpus.
    host4 = _fake_sm120_host(4)
    assert _child_tuning_gpus_arg("0-3", "0,1", 2, host4) == "0,1,2,3"
    assert _child_tuning_gpus_arg("0-3", "0,1,2,3", 4, host4) is None
    # Non-multiple pool with only one complete replica drops --tuning-gpus instead of erroring.
    host5 = _fake_sm120_host(5)
    assert _child_tuning_gpus_arg("0-4", "0,1,2", 3, host5) is None

    # Explicit compile_workers caps complete replicas per child without hiding serving rank deficits.
    assert _child_tuning_gpus_arg("0-15", "0,1", 2, host16, compile_workers=10) == "0,1,2,3,4,5,6,7,8,9"
    assert _child_tuning_gpus_arg("0-15", "0,1,2", 3, host16, compile_workers=10) == "0,1,2,3,4,5,6,7,8"
    assert _child_tuning_gpus_arg("0-15", "0,1,2,3", 4, host16, compile_workers=10) == "0,1,2,3,4,5,6,7"
    assert _child_tuning_gpus_arg("0-7", "0,1", 2, _fake_sm120_host(8), compile_workers=6) == "0,1,2,3,4,5"
    assert _child_tuning_gpus_arg("0-7", "0,1,2,3", 4, _fake_sm120_host(8), compile_workers=6) is None
    assert _child_tuning_gpus_arg("0-7", "0,1,2,3", 4, _fake_sm120_host(8), compile_workers=3) is None

    # Invalid GPU indices, missing serving GPUs, and malformed lists fail closed.
    with pytest.raises(UsageError, match="outside the visible device list"):
        _child_tuning_gpus_arg("0,1,2,3,16", "0,1,2,3", 4, host16)
    with pytest.raises(UsageError, match="must include the serving GPUs"):
        _child_tuning_gpus_arg("4,5,6,7", "0,1,2,3", 4, host16)
    for bad in ("", "0,0,1,2", "bad"):
        with pytest.raises(UsageError):
            _child_tuning_gpus_arg(bad, "0,1", 2, host16)


def test_export_unified_multi_tp_preserves_and_rewrites_tuning_gpus_through_real_derive(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import MappingProxyType
    import ignition.cli.preparation as prep_mod
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, RecipeParameters

    base_params = RecipeParameters(max_concurrency=1, max_concurrency_limit=4, prefill_chunk=4096)
    checkpoint = Checkpoint(
        alias="multitp-demo",
        repository="example/multitp-demo",
        revision="ab12cd34" + "0" * 32,
        architecture="DemoForCausalLM",
        stored_bytes=4 << 30,
        device_bytes=4 << 30,
    )
    recipe = Recipe(
        name="multitp-demo",
        served_model_name="multitp-demo",
        checkpoints=(checkpoint,),
        context=8192,
        page_tokens=64,
        parameters=base_params,
        ranks=MappingProxyType({
            tp: RankCosts(1 << 20, 1 << 16, 1 << 28) for tp in (1, 2, 3, 4)
        }),
        plain_ranks=MappingProxyType({}),
        prepare=lambda *a, **kw: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )
    model = SimpleNamespace(
        recipe=recipe,
        checkpoint=checkpoint,
        cached=lambda hub: True,
        directory=None,
    )
    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )

    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(payloads=len(child_dirs)),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    real_derive = prep_mod.derive
    derived_plans = []

    def _spy_derive(*a, **kw):
        plan = real_derive(*a, **kw)
        derived_plans.append(plan)
        return plan

    monkeypatch.setattr(serve_mod, "derive", _spy_derive)

    spawned_labels: list[str] = []

    def _run(host, *, tp_sizes, gpus, tuning_gpus, raw_argv, params=base_params):
        derived_plans.clear()
        spawned_labels.clear()
        seen_jobs: list[tuple[str, list[str]]] = []
        monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: host))
        args = SimpleNamespace(
            ranks=1,
            no_weights=False,
            reuse_weights=False,
            fail_on_divergence=False,
            gpus=gpus,
            tuning_gpus=tuning_gpus,
            _raw_argv=list(raw_argv),
            _option_arities={},
        )
        ctx = ParameterContext(recipe=recipe, checkpoint=checkpoint, root=params, defaults=base_params, command="export")

        def _record(cmd, *, label):
            spawned_labels.append(label)
            seen_jobs.append((label, list(cmd)))

        rc = serve_mod._export_unified(
            args,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=tp_sizes,
            runner=_record,
        )
        return rc, list(derived_plans), seen_jobs

    def _flag_value(cmd: list[str], flag: str) -> str | None:
        if flag not in cmd:
            return None
        return cmd[cmd.index(flag) + 1]

    host16 = _fake_sm120_host(16)
    all16 = ",".join(str(i) for i in range(16))
    first15 = ",".join(str(i) for i in range(15))

    # --tp 3,4 with 16 tuning GPUs: TP3 gets 15 GPUs (5 replicas), TP4 gets 16 GPUs (4 replicas).
    rc, plans, jobs = _run(
        host16,
        tp_sizes=(3, 4),
        gpus="0,1,2,3",
        tuning_gpus="0-15",
        raw_argv=["export", "multitp-demo", "--tp", "3,4", "--gpus", "0,1,2,3", "--tuning-gpus", "0-15"],
    )
    assert rc == 0
    assert [tuple(g.index for g in p.tuning_gpus) for p in plans] == [tuple(range(15)), tuple(range(16))]
    assert [(label, _flag_value(cmd, "--gpus"), _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp3", "0,1,2", first15),
        ("tp4", "0,1,2,3", all16),
    ]

    # Omitting --gpus still derives per-TP serving prefixes (0..tp-1) and shards tuning GPUs.
    rc, plans, jobs = _run(
        host16,
        tp_sizes=(3, 4),
        gpus=None,
        tuning_gpus="0-15",
        raw_argv=["export", "multitp-demo", "--tp", "3,4", "--tuning-gpus", "0-15"],
    )
    assert rc == 0
    assert [tuple(g.index for g in p.tuning_gpus) for p in plans] == [tuple(range(15)), tuple(range(16))]
    assert [(label, _flag_value(cmd, "--gpus"), _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp3", "0,1,2", first15),
        ("tp4", "0,1,2,3", all16),
    ]

    # Non-zero serving GPUs inside a range tuning pool are moved to the front so tuning_devices() passes.
    rc, plans, jobs = _run(
        host16,
        tp_sizes=(3, 4),
        gpus="4,5,6,7",
        tuning_gpus="0-15",
        raw_argv=["export", "multitp-demo", "--tp", "3,4", "--gpus", "4,5,6,7", "--tuning-gpus", "0-15"],
    )
    assert rc == 0
    assert [tuple(g.index for g in p.tuning_gpus[: p.world_size]) for p in plans] == [(4, 5, 6), (4, 5, 6, 7)]
    assert [len(p.tuning_gpus) for p in plans] == [15, 16]
    assert [(label, _flag_value(cmd, "--gpus"), _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp3", "4,5,6", "4,5,6,0,1,2,3,7,8,9,10,11,12,13,14"),
        ("tp4", "4,5,6,7", "4,5,6,7,0,1,2,3,8,9,10,11,12,13,14,15"),
    ]

    # --tp 1,2,3 with --tuning-gpus=0-15 (= form): TP1 gets 16, TP2 gets 16, TP3 gets 15.
    rc, plans, jobs = _run(
        host16,
        tp_sizes=(1, 2, 3),
        gpus="0,1,2",
        tuning_gpus="0-15",
        raw_argv=["export", "multitp-demo", "--tp=1,2,3", "--gpus=0,1,2", "--tuning-gpus=0-15"],
    )
    assert rc == 0
    assert [len(p.tuning_gpus) for p in plans] == [16, 16, 15]
    assert [(label, _flag_value(cmd, "--gpus"), _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp1", "0", all16),
        ("tp2", "0,1", all16),
        ("tp3", "0,1,2", first15),
    ]
    assert all(not tok.startswith("--tuning-gpus=") for _, cmd in jobs for tok in cmd)

    # Small pool (4 GPUs) with --tp 2,4: TP2 gets 4 GPUs (2 replicas), TP4 cleanly omits --tuning-gpus.
    host4 = _fake_sm120_host(4)
    rc, plans, jobs = _run(
        host4,
        tp_sizes=(2, 4),
        gpus="0,1,2,3",
        tuning_gpus="0-3",
        raw_argv=["export", "multitp-demo", "--tp", "2,4", "--gpus", "0,1,2,3", "--tuning-gpus", "0-3"],
    )
    assert rc == 0
    assert [tuple(g.index for g in p.tuning_gpus) for p in plans] == [(0, 1, 2, 3), ()]
    assert [(label, _flag_value(cmd, "--gpus"), _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp2", "0,1", "0,1,2,3"),
        ("tp4", "0,1,2,3", None),
    ]

    # Explicit compile_workers clamps replicas per child so real tuning_devices() succeeds.
    capped_params = replace(base_params, compile_workers=10)
    rc, plans, jobs = _run(
        host16,
        tp_sizes=(2, 3, 4),
        gpus="0,1,2,3",
        tuning_gpus="0-15",
        raw_argv=[
            "export", "multitp-demo", "--tp", "2,3,4", "--gpus", "0,1,2,3",
            "--tuning-gpus", "0-15", "--compile-workers", "10",
        ],
        params=capped_params,
    )
    assert rc == 0
    assert [len(p.tuning_gpus) for p in plans] == [10, 9, 8]
    assert [(label, _flag_value(cmd, "--tuning-gpus")) for label, cmd in jobs] == [
        ("tp2", "0,1,2,3,4,5,6,7,8,9"),
        ("tp3", "0,1,2,3,4,5,6,7,8"),
        ("tp4", "0,1,2,3,4,5,6,7"),
    ]

    # compile_workers below serving TP size still fails planning before spawning children.
    too_few_workers = replace(base_params, compile_workers=3)
    with pytest.raises(UsageError, match="one process per local serving rank"):
        _run(
            _fake_sm120_host(8),
            tp_sizes=(2, 4),
            gpus="0,1,2,3",
            tuning_gpus="0-7",
            raw_argv=[
                "export", "multitp-demo", "--tp", "2,4", "--gpus", "0,1,2,3",
                "--tuning-gpus", "0-7", "--compile-workers", "3",
            ],
            params=too_few_workers,
        )
    assert spawned_labels == []

    # Invalid --tuning-gpus or heterogeneous tuning replica fails up front before spawning children.
    with pytest.raises(UsageError, match="outside the visible device list"):
        _run(
            host4,
            tp_sizes=(2, 4),
            gpus="0,1,2,3",
            tuning_gpus="0,1,2,3,99",
            raw_argv=["export", "multitp-demo", "--tp", "2,4", "--gpus", "0,1,2,3", "--tuning-gpus", "0,1,2,3,99"],
        )
    assert spawned_labels == []
    with pytest.raises(UsageError, match="must include the serving GPUs"):
        _run(
            _fake_sm120_host(8),
            tp_sizes=(2, 4),
            gpus="0,1,2,3",
            tuning_gpus="4,5,6,7",
            raw_argv=["export", "multitp-demo", "--tp", "2,4", "--gpus", "0,1,2,3", "--tuning-gpus", "4,5,6,7"],
        )
    assert spawned_labels == []
    mixed_host = replace(
        _fake_sm120_host(8),
        gpus=(*_fake_sm120_host(7).gpus, replace(_fake_sm120_host(8).gpus[7], name="RTX 5090")),
    )
    with pytest.raises(UsageError, match="match its corresponding serving GPU"):
        _run(
            mixed_host,
            tp_sizes=(2, 4),
            gpus="0,1,2,3",
            tuning_gpus="0-7",
            raw_argv=["export", "multitp-demo", "--tp", "2,4", "--gpus", "0,1,2,3", "--tuning-gpus", "0-7"],
        )
    assert spawned_labels == []


def test_export_unified_single_tp_leaves_tuning_gpus_unchanged(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, ParameterGroup, RecipeParameters

    @dataclass(frozen=True)
    class _VariantGroup(ParameterGroup):
        enabled: bool = True

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            return (
                ("resident", replace(self, enabled=False), ("--enable",), ()),
                ("offload", replace(self, enabled=True), ("--enable",), ("--enable",)),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        variant: _VariantGroup = _VariantGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
            },
        },
        True,
    )
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: _fake_sm120_host(4)))
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(payloads=len(child_dirs)),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    seen_derive_tuning: list[str | None] = []
    monkeypatch.setattr(
        serve_mod,
        "derive",
        lambda *a, tuning_gpus=None, **kw: (seen_derive_tuning.append(tuning_gpus), SimpleNamespace())[1],
    )

    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    model = SimpleNamespace(cached=lambda hub: True, directory=None)

    for tp_sizes, raw_argv in (
        ((), ["export", "demo", "--gpus", "0,1", "--tuning-gpus", "0-3", "--enable"]),
        ((2,), ["export", "demo", "--tp", "2", "--gpus", "0,1", "--tuning-gpus", "0-3", "--enable"]),
    ):
        seen_derive_tuning.clear()
        seen_cmds: list[list[str]] = []
        args = SimpleNamespace(
            ranks=1,
            no_weights=False,
            reuse_weights=False,
            fail_on_divergence=False,
            gpus="0,1",
            tuning_gpus="0-3",
            _raw_argv=raw_argv,
            _option_arities={"--enable": OptionArity(0, 0)},
        )
        rc = serve_mod._export_unified(
            args,
            cfg,
            model,
            None,
            cache=cfg.directory("core_cache"),
            repository=None,
            parameters=params,
            context=ctx,
            tp_sizes=tp_sizes,
            runner=lambda cmd, *, label: seen_cmds.append(list(cmd)),
        )
        assert rc == 0
        assert seen_derive_tuning == ["0-3", "0-3"]
        assert len(seen_cmds) == 2
        for cmd in seen_cmds:
            assert cmd[cmd.index("--tuning-gpus") + 1] == "0-3"


def test_export_unified_multi_host_tp3_tp4_plans_dispatches_and_assembles(tmp_path, monkeypatch):
    import ignition.cli.serve as serve_mod
    from ignition.cli.config import Configuration
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext, RecipeParameters
    from ignition.preparation import core_snapshot, host_ranks

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
                "export_staging": str(tmp_path / "staging"),
            },
        },
        True,
    )
    local_gpu = SimpleNamespace(
        index=0, name="NVIDIA GB10", uuid="GPU-0",
        total_bytes=128 << 30, free_bytes=120 << 30, capability=(12, 1), integrated=True,
    )
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=(local_gpu,))))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "src-id")
    monkeypatch.setattr(
        host_ranks, "local_topology",
        lambda gpu: {"host": "maxwell", "boot_id": "boot-0", "gpu": {
            "name": gpu.name, "uuid": gpu.uuid, "total_bytes": gpu.total_bytes,
            "free_bytes": gpu.free_bytes, "capability": list(gpu.capability), "integrated": True,
        }, "rdma": []},
    )

    params = RecipeParameters()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    model = SimpleNamespace(
        recipe=SimpleNamespace(export_repository=None, parameters=params),
        checkpoint=SimpleNamespace(alias="ds41-test"),
        cached=lambda hub: True,
        directory=None,
    )

    # Reject max --tp > --ranks and missing --rendezvous before touching sockets.
    bad_tp_args = SimpleNamespace(
        ranks=3, rendezvous="127.0.0.1:29700", gpus="0", tuning_gpus=None,
        no_weights=False, reuse_weights=False, roce_ring=False, roce_chain=False,
        _raw_argv=["export", "ds41-test", "--ranks", "3", "--rendezvous", "127.0.0.1:29700", "--tp", "3,4"],
        _option_arities={},
    )
    with pytest.raises(UsageError, match="max --tp 4 exceeds --ranks 3"):
        serve_mod._export_unified(
            bad_tp_args, cfg, model, None, cache=cfg.directory("core_cache"),
            repository=None, parameters=params, context=ctx, tp_sizes=(3, 4),
        )

    no_rv_args = SimpleNamespace(
        ranks=4, rendezvous=None, gpus="0", tuning_gpus=None,
        no_weights=False, reuse_weights=False, roce_ring=False, roce_chain=False,
        _raw_argv=["export", "ds41-test", "--ranks", "4", "--tp", "3,4"],
        _option_arities={},
    )
    with pytest.raises(UsageError, match="--rendezvous"):
        serve_mod._export_unified(
            no_rv_args, cfg, model, None, cache=cfg.directory("core_cache"),
            repository=None, parameters=params, context=ctx, tp_sizes=(3, 4),
        )

    # Full multi-host TP3 + TP4 flow: upfront cluster planning, child dispatch, and LCM assembly.
    planned_calls = []
    monkeypatch.setattr(
        serve_mod.planning, "plan",
        lambda recipe, checkpoint, gpus, **kw: planned_calls.append((len(gpus), kw.get("lcm_shards"))),
    )
    monkeypatch.setattr(
        serve_mod, "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="test-ns"),
    )
    monkeypatch.setattr(
        host_ranks, "bind_rendezvous_socket",
        lambda host: (None, f"{host}:{39100 + len(dispatched)}"),
    )

    dispatched = []
    finished = []
    child_cmds = []

    class FakeSession:
        def __init__(self, address, world, *, identity, topology):
            self.world = world
            self.topology = topology

        def accept(self, *, report=None):
            return tuple(
                {"host": f"spark-{i}", "boot_id": f"boot-{i}", "gpu": {
                    "name": "NVIDIA GB10", "uuid": f"GPU-{i}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True,
                }, "rdma": []}
                for i in range(self.world)
            )

        def run_child(self, child_world, child_rv, *, label, root_runner):
            dispatched.append((label, child_world, child_rv))
            root_runner()

        def finish(self):
            finished.append(True)

        def abort(self):
            finished.append("aborted")

    assembled = {}

    def fake_assemble(child_dirs, out_dir, **kw):
        assembled["child_dirs"] = list(child_dirs)
        assembled["fail_on_divergence"] = kw.get("fail_on_divergence")
        out_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(
            payloads=42, total_bytes=300 << 30, shared_bytes=20 << 30,
            shard_bytes=260 << 30, per_tp_bytes=20 << 30, divergences=(),
        )

    monkeypatch.setattr(core_snapshot, "payload_assemble_lcm", fake_assemble)
    monkeypatch.setattr(
        core_snapshot, "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "models/ds41/unified"),
    )

    def fake_runner(cmd, *, label):
        child_cmds.append((label, list(cmd)))
        dest = Path(cmd[cmd.index("--_export-destination") + 1])
        dest.mkdir(parents=True, exist_ok=True)

    args = SimpleNamespace(
        ranks=4, rendezvous="10.200.0.12:29700", gpus="0", tuning_gpus=None,
        no_weights=False, reuse_weights=False, roce_ring=False, roce_chain=False,
        fail_on_divergence=False,
        _raw_argv=[
            "export", "ds41-test", "--ranks", "4", "--rendezvous", "10.200.0.12:29700",
            "--tp", "3,4", "--gpus", "0",
        ],
        _option_arities={},
    )
    rc = serve_mod._export_unified(
        args, cfg, model, None, cache=cfg.directory("core_cache"),
        repository=None, parameters=params, context=ctx, tp_sizes=(3, 4),
        runner=fake_runner, session_factory=FakeSession,
    )
    assert rc == 0
    assert planned_calls == [(3, 12), (4, 12)]
    assert dispatched == [
        ("tp3", 3, "10.200.0.12:39100"),
        ("tp4", 4, "10.200.0.12:39101"),
    ]
    assert finished == [True]
    assert len(assembled["child_dirs"]) == 2
    # Both child commands must share the same --_lcm-atom-dir and --_lcm-shards 12.
    atom_dirs = set()
    for (label, cmd), expected_ranks, expected_rv in zip(
        child_cmds, (3, 4), ("10.200.0.12:39100", "10.200.0.12:39101"), strict=True
    ):
        assert "--tp" not in cmd
        assert cmd[cmd.index("--ranks") + 1] == str(expected_ranks)
        assert cmd[cmd.index("--rendezvous") + 1] == expected_rv
        assert cmd[cmd.index("--_lcm-shards") + 1] == "12"
        atom_dirs.add(cmd[cmd.index("--_lcm-atom-dir") + 1])
    assert len(atom_dirs) == 1


def test_export_unified_multi_host_mixed_tp1_strips_multi_host_flags_and_normalizes_plan(tmp_path, monkeypatch):
    from dataclasses import replace
    import ignition.cli.serve as serve_mod
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, RecipeParameters
    from ignition.preparation import core_snapshot, host_ranks

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
                "export_staging": str(tmp_path / "staging"),
            },
        },
        True,
    )
    local_gpu = SimpleNamespace(
        index=0, name="NVIDIA GB10", uuid="GPU-0",
        total_bytes=128 << 30, free_bytes=120 << 30, capability=(12, 1), integrated=True,
    )
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=(local_gpu,))))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "src-id")
    monkeypatch.setattr(
        host_ranks, "local_topology",
        lambda gpu: {"host": "spark-0", "boot_id": "boot-0", "gpu": {
            "name": gpu.name, "uuid": gpu.uuid, "total_bytes": gpu.total_bytes,
            "free_bytes": gpu.free_bytes, "capability": list(gpu.capability), "integrated": True,
        }, "rdma": []},
    )
    monkeypatch.setattr(
        serve_mod, "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="test-ns"),
    )
    monkeypatch.setattr(
        host_ranks, "bind_rendezvous_socket",
        lambda host: (None, f"{host}:39200"),
    )
    monkeypatch.setattr(
        core_snapshot, "payload_assemble_lcm",
        lambda child_dirs, out_dir, **kw: (out_dir.mkdir(parents=True, exist_ok=True), SimpleNamespace(payloads=10))[1],
    )
    monkeypatch.setattr(
        core_snapshot, "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "models/demo/unified"),
    )

    planned = []
    monkeypatch.setattr(
        serve_mod.planning, "plan",
        lambda recipe, checkpoint, gpus, **kw: planned.append((
            len(gpus),
            kw["parameters"].multi_host,
            kw["parameters"].roce_ring,
            kw["parameters"].roce_chain,
            kw.get("lcm_shards"),
        )),
    )

    dispatched = []
    child_cmds = []

    class FakeSession:
        def __init__(self, address, world, *, identity, topology):
            self.world = world

        def accept(self, *, report=None):
            return tuple(
                {"host": f"spark-{i}", "boot_id": f"boot-{i}", "gpu": {
                    "name": "NVIDIA GB10", "uuid": f"GPU-{i}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True,
                }, "rdma": []}
                for i in range(self.world)
            )

        def run_child(self, child_world, child_rv, *, label, root_runner, cancel_root=None):
            dispatched.append((label, child_world, child_rv))
            root_runner()

        def finish(self):
            pass

        def abort(self):
            pass

    def fake_runner(cmd, *, label):
        child_cmds.append((label, list(cmd)))
        dest = Path(cmd[cmd.index("--_export-destination") + 1])
        dest.mkdir(parents=True, exist_ok=True)

    params = replace(RecipeParameters(), multi_host=True, roce_ring=True, roce_chain=False)
    ctx = ParameterContext(root=params, defaults=params, command="export")
    model = SimpleNamespace(
        recipe=SimpleNamespace(export_repository=None, parameters=params),
        checkpoint=SimpleNamespace(alias="demo"),
        cached=lambda hub: True,
        directory=None,
    )
    args = SimpleNamespace(
        ranks=4, rendezvous="10.200.0.12:29700", gpus="0", tuning_gpus=None,
        no_weights=False, reuse_weights=False, roce_ring=True, roce_chain=False,
        fail_on_divergence=False,
        _raw_argv=[
            "export", "demo", "--ranks", "4", "--rendezvous", "10.200.0.12:29700",
            "--tp", "1,4", "--gpus", "0", "--roce-ring", "--checkpoint-token-file", "/tmp/tok",
            "--transfer-streams", "8",
        ],
        _option_arities={},
    )
    rc = serve_mod._export_unified(
        args, cfg, model, None, cache=cfg.directory("core_cache"),
        repository=None, parameters=params, context=ctx, tp_sizes=(1, 4),
        runner=fake_runner, session_factory=FakeSession,
    )
    assert rc == 0
    # TP1 planning normalizes multi_host/roce_ring to False while TP4 keeps them True.
    assert planned == [
        (1, False, False, False, 4),
        (4, True, True, False, 4),
    ]
    # Only TP4 dispatches through session.run_child; TP1 runs locally via runner directly.
    assert dispatched == [("tp4", 4, "10.200.0.12:39200")]
    assert [label for label, _ in child_cmds] == ["tp1", "tp4"]
    tp1_cmd = child_cmds[0][1]
    for stripped in ("--ranks", "--rendezvous", "--roce-ring", "--checkpoint-token-file", "--transfer-streams"):
        assert stripped not in tp1_cmd
    assert tp1_cmd[tp1_cmd.index("--gpus") + 1] == "0"
    assert tp1_cmd[tp1_cmd.index("--_lcm-shards") + 1] == "4"


def test_export_unified_multi_host_sigterm_tears_down_child_session_and_staging(tmp_path):
    import json
    import os
    import signal
    import subprocess
    import sys
    import time

    from ignition.cli import _parser
    from ignition.cli import serve as serve_mod

    # `--_session-parent-pid` is registered on `export`, and a dead parent PID fails closed immediately.
    parsed = _parser().parse_args([
        "export", "demo", "--_session-parent-pid", str(os.getpid() + 999999),
    ])
    assert parsed.session_parent_pid == os.getpid() + 999999
    if sys.platform == "linux":
        assert serve_mod.export(parsed) == 1

    # Spawn a real outer process running `_export_unified` on the production `_run_unified_child`
    # path with a sleeping detached child, send SIGTERM (mirroring Orbit PREPARE cancellation),
    # and verify the detached child is killed promptly, session.abort() ran, and work_dir is removed.
    child_info = tmp_path / "child.json"
    aborted_flag = tmp_path / "aborted.txt"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    outer_script = f"""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import ignition.cli.serve as serve_mod
from ignition.cli.config import Configuration
from ignition.parameters import ParameterContext, RecipeParameters
from ignition.preparation import host_ranks

cfg = Configuration(
    Path({str(tmp_path / "config.toml")!r}),
    {{"paths": {{
        "hub_cache": {str(tmp_path / "hub")!r},
        "kernel_cache": {str(tmp_path / "kernels")!r},
        "core_cache": {str(tmp_path / "cores")!r},
        "export_staging": {str(staging_dir)!r},
    }}}},
    True,
)
local_gpu = SimpleNamespace(
    index=0, name="NVIDIA GB10", uuid="GPU-0",
    total_bytes=128 << 30, free_bytes=120 << 30, capability=(12, 1), integrated=True,
)
serve_mod.Host.discover = classmethod(lambda cls: SimpleNamespace(gpus=(local_gpu,)))
host_ranks.source_identity = lambda: "src-id"
host_ranks.local_topology = lambda gpu: {{
    "host": "spark-0", "boot_id": "boot-0",
    "gpu": {{"name": gpu.name, "uuid": gpu.uuid, "total_bytes": gpu.total_bytes,
            "free_bytes": gpu.free_bytes, "capability": list(gpu.capability), "integrated": True}},
    "rdma": [],
}}
serve_mod.planning.plan = lambda *a, **kw: None
serve_mod._publisher = lambda *a, **kw: SimpleNamespace(development=False, namespace="test-ns")

child_snippet = (
    "import json, os, sys, time; "
    "open(" + repr({str(child_info)!r}) + ", 'w').write(json.dumps({{'pid': os.getpid(), 'argv': sys.argv[1:]}})); "
    "time.sleep(60)"
)
serve_mod._child_command = lambda argv: [sys.executable, "-c", child_snippet, *argv]

class FakeSession:
    def __init__(self, address, world, *, identity, topology):
        self.world = world

    def accept(self, *, report=None):
        return tuple(
            {{"host": f"spark-{{i}}", "boot_id": f"boot-{{i}}", "gpu": {{
                "name": "NVIDIA GB10", "uuid": f"GPU-{{i}}", "total_bytes": 128 << 30,
                "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True,
            }}, "rdma": []}}
            for i in range(self.world)
        )

    def run_child(self, child_world, child_rv, *, label, root_runner, cancel_root=None):
        root_runner()

    def finish(self):
        pass

    def abort(self):
        Path({str(aborted_flag)!r}).write_text("aborted")

params = RecipeParameters()
ctx = ParameterContext(root=params, defaults=params, command="export")
model = SimpleNamespace(
    recipe=SimpleNamespace(export_repository=None, parameters=params),
    checkpoint=SimpleNamespace(alias="demo"),
    cached=lambda hub: True,
    directory=None,
)
args = SimpleNamespace(
    ranks=2, rendezvous="127.0.0.1:29700", gpus="0", tuning_gpus=None,
    no_weights=False, reuse_weights=False, roce_ring=False, roce_chain=False,
    fail_on_divergence=False,
    _raw_argv=["export", "demo", "--ranks", "2", "--rendezvous", "127.0.0.1:29700", "--tp", "1,2", "--gpus", "0"],
    _option_arities={{}},
)
# Run only the TP2 multi-host child by passing tp_sizes=(2,) with unified entries.
serve_mod._export_unified(
    args, cfg, model, None, cache=cfg.directory("core_cache"),
    repository=None, parameters=params, context=ctx, tp_sizes=(2,),
    session_factory=FakeSession,
)
"""
    outer = subprocess.Popen([sys.executable, "-c", outer_script], stderr=subprocess.PIPE, text=True)
    deadline = time.monotonic() + 5.0
    while not child_info.exists() or not child_info.read_text().strip():
        assert outer.poll() is None, f"outer exited early: {outer.stderr.read()}"
        assert time.monotonic() < deadline, "detached root child did not start"
        time.sleep(0.02)

    recorded = json.loads(child_info.read_text())
    child_pid = int(recorded["pid"])
    child_argv = recorded["argv"]
    assert "--_rendezvous-fd" in child_argv
    if sys.platform == "linux":
        assert child_argv[child_argv.index("--_session-parent-pid") + 1] == str(outer.pid)

    outer.send_signal(signal.SIGTERM)
    rc = outer.wait(timeout=3.0)
    assert rc == 128 + signal.SIGTERM, f"expected 128+SIGTERM, got {rc}: {outer.stderr.read()}"
    assert aborted_flag.read_text() == "aborted"
    assert list(staging_dir.glob(".unified-export-*")) == []

    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.02)
    assert not alive, f"detached root child {child_pid} survived SIGTERM of _export_unified"


def test_parse_and_validate_tp_int_schedule():
    from ignition.errors import UsageError
    from ignition.parameters import (
        parse_tp_int_schedule,
        resolve_tp_int_value,
        validate_tp_int_schedule,
    )

    assert parse_tp_int_schedule("32", flag="--max-concurrency", min_value=1, max_value=64) == 32
    assert parse_tp_int_schedule(16, flag="--max-concurrency", min_value=1, max_value=64) == 16
    assert parse_tp_int_schedule("1:32,2:64", flag="--max-concurrency", min_value=1, max_value=64) == {1: 32, 2: 64}
    assert parse_tp_int_schedule("2:64", flag="--max-concurrency", min_value=1, max_value=64) == {2: 64}

    validate_tp_int_schedule({1: 32, 2: 64}, tp_sizes=(1, 2), flag="--max-concurrency")
    assert resolve_tp_int_value({2: 64}, tp=1, tp_sizes=(1, 2), default=32, flag="--max-concurrency") == (32, False)
    assert resolve_tp_int_value({2: 64}, tp=2, tp_sizes=(1, 2), default=32, flag="--max-concurrency") == (64, True)

    with pytest.raises(UsageError, match="requires --tp"):
        validate_tp_int_schedule({1: 32}, tp_sizes=(), flag="--max-concurrency")
    with pytest.raises(UsageError, match="outside --tp"):
        validate_tp_int_schedule({1: 32, 4: 64}, tp_sizes=(1, 2), flag="--max-concurrency")
    with pytest.raises(UsageError, match="duplicate"):
        parse_tp_int_schedule("1:32,1:64", flag="--max-concurrency")
    with pytest.raises(UsageError, match="1 through 64"):
        parse_tp_int_schedule("1:32,2:128", flag="--max-concurrency", min_value=1, max_value=64)
    with pytest.raises(UsageError, match="1 through 64"):
        parse_tp_int_schedule("1:0", flag="--max-concurrency", min_value=1, max_value=64)
    with pytest.raises(UsageError, match="invalid"):
        parse_tp_int_schedule("1:32,bad", flag="--max-concurrency")


def test_export_unified_resolves_per_tp_max_concurrency_and_variant_stripping(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    from ignition.cli import serve as serve_mod
    from ignition.parameters import (
        ParameterContext,
        ParameterGroup,
        RecipeParameters,
        UnifiedExportVariant,
    )

    @dataclass(frozen=True)
    class _OffloadGroup(ParameterGroup):
        enabled: bool = True
        offload_only: bool = False

        def adjust_resolved(self, root, context):
            if self.enabled and self.offload_only and "--max-concurrency" not in context.explicit_flags:
                return replace(root, max_concurrency=4)
            return root

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled or self.offload_only:
                return None
            return (
                UnifiedExportVariant(
                    label="resident",
                    group=replace(self, enabled=False, offload_only=False),
                    strip_flags=("--enable-offload",),
                    extra_args=(),
                ),
                UnifiedExportVariant(
                    label="offload",
                    group=replace(self, enabled=True, offload_only=True),
                    strip_flags=("--max-concurrency",),
                    extra_args=("--offload-only",),
                ),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        max_concurrency: int = 32
        max_concurrency_limit: int = 64
        offload: _OffloadGroup = _OffloadGroup()

    planned: list[tuple[str, int, frozenset[str]]] = []
    launched: list[tuple[str, list[str]]] = []

    def fake_derive(cfg, model, host, *, gpus=None, parameters=None, tuning_gpus=None, explicit_flags=frozenset(), lcm_shards=None):
        planned.append((gpus, parameters.max_concurrency, explicit_flags))
        return SimpleNamespace()

    def fake_runner(cmd, *, label):
        launched.append((label, list(cmd)))

    def fake_assemble(child_dirs, combined_dir, **kwargs):
        combined_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(payloads=1)

    def fake_convert(combined_dir, cache, **kwargs):
        return SimpleNamespace(entry_path=cache / "entry")

    monkeypatch.setattr(serve_mod, "derive", fake_derive)
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=(SimpleNamespace(index=0), SimpleNamespace(index=3)))))
    monkeypatch.setattr(serve_mod, "_publisher", lambda *a, **k: SimpleNamespace(development=False, namespace="dev"))
    monkeypatch.setattr("ignition.cli.publishing._public_profiles", lambda *a, **k: {})
    monkeypatch.setattr("ignition.preparation.core_snapshot.payload_assemble_lcm", fake_assemble)
    monkeypatch.setattr("ignition.preparation.core_snapshot.payload_convert_cache", fake_convert)

    params = _Params()
    ctx = ParameterContext(
        root=params,
        defaults=params,
        tp_sizes=(1, 2),
        explicit_flags=frozenset({"--max-concurrency"}),
        command="export",
    )
    model = SimpleNamespace(
        recipe=SimpleNamespace(export_repository=None, parameters=params),
        checkpoint=SimpleNamespace(alias="demo"),
        cached=lambda hub: True,
        directory=None,
    )
    cfg = SimpleNamespace(
        directory=lambda name: tmp_path / name,
        reserve_bytes=0,
        max_concurrency=lambda alias, default: SimpleNamespace(value=default),
    )
    args = SimpleNamespace(
        ranks=1, rendezvous=None, gpus="0,3", tuning_gpus=None,
        no_weights=False, reuse_weights=False, roce_ring=False, roce_chain=False,
        fail_on_divergence=False,
        _explicit_flags={
            "max_concurrency": "--max-concurrency",
            "enable_offload": "--enable-offload",
            "autotune_effort": "--autotune-effort",
        },
        _raw_argv=[
            "export", "demo", "--tp", "1,2", "--gpus", "0,3",
            "--max-concurrency", "2:64", "--enable-offload", "--autotune-effort", "audit",
        ],
        _option_arities={
            "--max-concurrency": OptionArity(1, 1),
            "--enable-offload": OptionArity(0, 0),
            "--autotune-effort": OptionArity(1, 1),
        },
    )

    rc = serve_mod._export_unified(
        args, cfg, model, None, cache=tmp_path / "core_cache",
        repository=None, parameters=params, context=ctx, tp_sizes=(1, 2),
        max_concurrency_schedule={2: 64}, runner=fake_runner,
    )
    assert rc == 0
    # Planned: TP1 resident=32 (default), TP1 offload=4 (clamped), TP2 resident=64 (explicit), TP2 offload=4 (clamped).
    assert [(g, mc) for g, mc, _ in planned] == [("0", 32), ("0", 4), ("0,3", 64), ("0,3", 4)]
    assert planned[0][2] == frozenset({"--autotune-effort"})
    assert planned[1][2] == frozenset({"--enable-offload", "--offload-only", "--autotune-effort"})
    assert planned[2][2] == frozenset({"--max-concurrency", "--autotune-effort"})
    assert planned[3][2] == frozenset({"--enable-offload", "--offload-only", "--autotune-effort"})

    by_label = {label: cmd for label, cmd in launched}
    # TP1 resident omits --max-concurrency (default 32), TP2 resident receives scalar 64, offload strips it.
    assert "--max-concurrency" not in by_label["tp1-resident"]
    assert "--max-concurrency" not in by_label["tp1-offload"]
    tp2_res = by_label["tp2-resident"]
    assert tp2_res[tp2_res.index("--max-concurrency") + 1] == "64"
    assert "--max-concurrency" not in by_label["tp2-offload"]


def test_flags_from_extra_args_respects_option_arities():
    from dataclasses import dataclass, replace
    from ignition.parameters import (
        ParameterContext,
        ParameterGroup,
        RecipeParameters,
        UnifiedExportVariant,
        VisionParameters,
        flags_from_extra_args,
        param,
    )

    arities = {
        "--ext": OptionArity(1, 1),
        "--offload-only": OptionArity(0, 0),
        "--toy-compression": OptionArity(0, 1, frozenset({"csf", "native"})),
    }
    assert flags_from_extra_args(
        ("--ext", "--image-concurrency", "--offload-only"),
        arities=arities,
    ) == frozenset({"--ext", "--offload-only"})
    assert flags_from_extra_args(
        ("--ext=--image-concurrency", "--offload-only"),
        arities=arities,
    ) == frozenset({"--ext", "--offload-only"})
    assert flags_from_extra_args(
        ("--toy-compression", "csf", "--offload-only"),
        arities=arities,
    ) == frozenset({"--toy-compression", "--offload-only"})
    assert flags_from_extra_args(
        ("--toy-compression", "--offload-only"),
        arities=arities,
    ) == frozenset({"--toy-compression", "--offload-only"})
    assert flags_from_extra_args(
        ("--offload-only", "--", "--image-concurrency"),
        arities=arities,
    ) == frozenset({"--offload-only"})

    seen_explicit: list[frozenset[str]] = []

    @dataclass(frozen=True)
    class _ExtGroup(ParameterGroup):
        ext: str | None = param(None, flag="--ext", value_type=str)

        def adjust_resolved(self, root, context):
            seen_explicit.append(context.explicit_flags)
            return root

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            return (
                UnifiedExportVariant(
                    label="v0",
                    group=self,
                    strip_flags=(),
                    extra_args=("--ext", "--image-concurrency"),
                ),
            )

    @dataclass(frozen=True)
    class _VisionExtParams(RecipeParameters):
        vision: VisionParameters = VisionParameters(separable_encoder=True, language_model_only=True)
        ext_group: _ExtGroup = _ExtGroup()

    params = _VisionExtParams()
    ctx = ParameterContext(root=params, defaults=params, explicit_flags=frozenset({"--language-model-only"}), command="export")
    entries = params.unified_export_entries(ctx, kernel_cache=None)
    assert entries is not None and len(entries) == 1
    assert seen_explicit == [frozenset({"--language-model-only", "--ext"})]
    # Validate confirms "--image-concurrency" was not spuriously injected alongside "--language-model-only".
    entries[0].parameters.validate(replace(ctx, root=entries[0].parameters, explicit_flags=seen_explicit[0]))


def _make_export_recipe(name: str, alias: str, parameters, *, max_images: int = 0):
    from types import MappingProxyType
    from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults

    gib = 1 << 30
    mib = 1 << 20
    checkpoint = Checkpoint(
        alias=alias,
        repository=f"example/{alias}",
        revision="a" * 40,
        architecture=f"{name.title()}ForCausalLM",
        stored_bytes=16 * gib,
        device_bytes=16 * gib,
        draft_bytes=gib if parameters.speculation is not None else 0,
    )
    ranks = MappingProxyType({
        1: RankCosts(
            16 * mib,
            2 * mib,
            2 * gib,
            vision_bytes=gib if max_images else 0,
            vision_slot_bytes=64 * mib if max_images else 0,
        ),
        2: RankCosts(
            8 * mib,
            mib,
            2 * gib,
            vision_bytes=gib if max_images else 0,
            vision_slot_bytes=64 * mib if max_images else 0,
        ),
    })
    return Recipe(
        name=name,
        served_model_name=alias,
        checkpoints=(checkpoint,),
        context=131072,
        page_tokens=64,
        parameters=parameters,
        ranks=ranks,
        plain_ranks=ranks if parameters.speculation is not None else MappingProxyType({}),
        max_images=max_images,
        prepare=lambda *args, **kwargs: None,
        usage=lambda prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


def _wire_export_e2e(tmp_path, monkeypatch, recipe, *, default_mc_config: int | None = None):
    from ignition import planning
    from ignition.cli import serve as serve_mod
    from ignition.cli.config import Configuration
    from ignition.registry import ResolvedModel

    gib = 1 << 30
    raw_cfg: dict = {
        "paths": {
            "hub_cache": str(tmp_path / "hub"),
            "kernel_cache": str(tmp_path / "kernels"),
            "core_cache": str(tmp_path / "cores"),
            "export_staging": str(tmp_path / "staging"),
        },
    }
    if default_mc_config is not None:
        raw_cfg["defaults"] = {"max_concurrency": default_mc_config}
    cfg = Configuration(tmp_path / "config.toml", raw_cfg, True)

    resolved_model = ResolvedModel(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        directory=None,
    )
    monkeypatch.setattr(ResolvedModel, "cached", lambda self, hub: True)
    monkeypatch.setattr(serve_mod.Configuration, "load", lambda path: cfg)
    monkeypatch.setattr(serve_mod, "resolve_model", lambda c, m: resolved_model)
    gpus = tuple(
        planning.Gpu(index, "Test GPU", f"GPU-{index}", 96 * gib, 90 * gib, (12, 0))
        for index in range(4)
    )
    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: serve_mod.Host(gpus, None)))
    monkeypatch.setattr(serve_mod, "_publisher", lambda *a, **k: SimpleNamespace(development=False, namespace="dev"))
    monkeypatch.setattr("ignition.cli.publishing._public_profiles", lambda *a, **k: {})
    monkeypatch.setattr(
        "ignition.preparation.core_snapshot.payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: (
            combined_dir.mkdir(parents=True, exist_ok=True),
            SimpleNamespace(payloads=len(child_dirs)),
        )[1],
    )
    monkeypatch.setattr(
        "ignition.preparation.core_snapshot.payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "entry"),
    )

    planned: list[tuple[str | None, object, frozenset[str]]] = []
    launched: list[tuple[str, list[str]]] = []
    real_derive = serve_mod.derive

    def spy_derive(configuration, model, host, *, gpus=None, parameters=None, tuning_gpus=None,
                   cache_states=None, explicit_flags=frozenset(), lcm_shards=None):
        plan = real_derive(
            configuration, model, host, gpus=gpus, parameters=parameters,
            tuning_gpus=tuning_gpus, cache_states=cache_states,
            explicit_flags=explicit_flags, lcm_shards=lcm_shards,
        )
        planned.append((gpus, parameters, explicit_flags))
        return plan

    monkeypatch.setattr(serve_mod, "derive", spy_derive)
    real_export_unified = serve_mod._export_unified

    def spy_export_unified(*args, **kwargs):
        kwargs.setdefault("runner", lambda cmd, *, label: launched.append((label, list(cmd))))
        return real_export_unified(*args, **kwargs)

    monkeypatch.setattr(serve_mod, "_export_unified", spy_export_unified)
    return cfg, resolved_model, planned, launched


def test_serve_export_multi_tp_schedule_validates_per_tp_not_unscheduled_fallback(tmp_path, monkeypatch):
    from ignition.cli import parse_args, serve as serve_mod
    from ignition.errors import UsageError
    from ignition.parameters import RecipeParameters, SpeculationParameters, VisionParameters

    # 1. Vision model (default max_concurrency=4) with --max-concurrency 1:16,2:64 --image-concurrency 8.
    vision_recipe = _make_export_recipe(
        "vision-demo",
        "vision-demo",
        RecipeParameters(
            max_concurrency=4,
            max_concurrency_limit=64,
            vision=VisionParameters(separable_encoder=True),
        ),
        max_images=4,
    )
    _, _, planned, launched = _wire_export_e2e(tmp_path / "vision", monkeypatch, vision_recipe)
    args = parse_args(
        [
            "export", "vision-demo", "--tp", "1,2", "--gpus", "0,3",
            "--max-concurrency", "1:16,2:64", "--image-concurrency", "8",
        ],
        recipes=(vision_recipe,),
    )
    assert serve_mod.export(args) == 0
    assert [(g, p.max_concurrency, p.vision.image_concurrency) for g, p, _ in planned] == [
        ("0", 16, 8),
        ("0,3", 64, 8),
    ]
    by_label = {label: cmd for label, cmd in launched}
    assert by_label["tp1"][by_label["tp1"].index("--max-concurrency") + 1] == "16"
    assert by_label["tp2"][by_label["tp2"].index("--max-concurrency") + 1] == "64"

    # Unlisted TP1 falls back to default 4, so --image-concurrency 8 must still be rejected up front.
    launched.clear()
    bad_vision_args = parse_args(
        [
            "export", "vision-demo", "--tp", "1,2", "--gpus", "0,3",
            "--max-concurrency", "2:64", "--image-concurrency", "8",
        ],
        recipes=(vision_recipe,),
    )
    with pytest.raises(UsageError, match="--image-concurrency"):
        serve_mod.export(bad_vision_args)
    assert launched == []

    # 2. Packed speculation (default max_concurrency=32) with --max-concurrency 1:4,2:8 --speculative-graph-budget 10.
    spec_recipe = _make_export_recipe(
        "spec-demo",
        "spec-demo",
        RecipeParameters(
            max_concurrency=32,
            max_concurrency_limit=64,
            speculation=SpeculationParameters(
                draft_tokens=3,
                max_draft_tokens=3,
                token_capacity=128,
                packed_verification=True,
            ),
        ),
    )
    _, _, planned_spec, launched_spec = _wire_export_e2e(tmp_path / "spec", monkeypatch, spec_recipe)
    spec_args = parse_args(
        [
            "export", "spec-demo", "--tp", "1,2", "--gpus", "0,3",
            "--max-concurrency", "1:4,2:8", "--speculative-graph-budget", "10",
        ],
        recipes=(spec_recipe,),
    )
    assert serve_mod.export(spec_args) == 0
    assert [(g, p.max_concurrency, p.speculation.graph_budget) for g, p, _ in planned_spec] == [
        ("0", 4, 10),
        ("0,3", 8, 10),
    ]
    spec_cmds = {label: cmd for label, cmd in launched_spec}
    assert spec_cmds["tp1"][spec_cmds["tp1"].index("--max-concurrency") + 1] == "4"
    assert spec_cmds["tp2"][spec_cmds["tp2"].index("--max-concurrency") + 1] == "8"

    # 3. Config [defaults] max_concurrency=16 exceeds model max_concurrency_limit=8, but schedule overrides every TP.
    capped_recipe = _make_export_recipe(
        "capped-demo",
        "capped-demo",
        RecipeParameters(max_concurrency=4, max_concurrency_limit=8),
    )
    _, _, planned_cap, launched_cap = _wire_export_e2e(
        tmp_path / "capped", monkeypatch, capped_recipe, default_mc_config=16,
    )
    cap_args = parse_args(
        ["export", "capped-demo", "--tp", "1,2", "--gpus", "0,3", "--max-concurrency", "1:4,2:8"],
        recipes=(capped_recipe,),
    )
    assert serve_mod.export(cap_args) == 0
    assert [(g, p.max_concurrency) for g, p, _ in planned_cap] == [("0", 4), ("0,3", 8)]

    # Unlisted TP1 falls back to config default 16 > limit 8 and must be rejected up front.
    launched_cap.clear()
    bad_cap_args = parse_args(
        ["export", "capped-demo", "--tp", "1,2", "--gpus", "0,3", "--max-concurrency", "2:8"],
        recipes=(capped_recipe,),
    )
    with pytest.raises(UsageError, match="1 through 8"):
        serve_mod.export(bad_cap_args)
    assert launched_cap == []


def test_serve_export_single_variant_partial_schedule_matches_child_adjust_resolved(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    from ignition.cli import parse_args, serve as serve_mod
    from ignition.cli.preparation import resolve_parameters
    from ignition.parameters import ParameterGroup, RecipeParameters, param

    @dataclass(frozen=True)
    class _SingleVariantOffload(ParameterGroup):
        enabled: bool = param(False, flag="--enable-offload", value_type=bool)
        offload_only: bool = param(False, flag="--offload-only", value_type=bool)
        derived_half: int = param(0, cli=False, value_type=int)

        def adjust_resolved(self, root, context):
            adjusted = root
            if self.enabled and self.offload_only and "--max-concurrency" not in context.explicit_flags:
                adjusted = replace(adjusted, max_concurrency=4)
            return replace(
                adjusted,
                offload=replace(self, derived_half=adjusted.max_concurrency // 2),
            )

    @dataclass(frozen=True)
    class _OffloadParams(RecipeParameters):
        offload: _SingleVariantOffload = _SingleVariantOffload()

    recipe = _make_export_recipe(
        "offload-demo",
        "offload-demo",
        _OffloadParams(max_concurrency=32, max_concurrency_limit=64),
    )
    cfg, resolved_model, planned, launched = _wire_export_e2e(tmp_path, monkeypatch, recipe)
    args = parse_args(
        [
            "export", "offload-demo", "--tp", "1,2", "--gpus", "0,3",
            "--enable-offload", "--offload-only", "--max-concurrency", "2:64",
        ],
        recipes=(recipe,),
    )
    assert serve_mod.export(args) == 0

    # Parent planning must run adjust_resolved per TP: TP1 clamps to 4 (half=2), TP2 keeps 64 (half=32).
    assert [(g, p.max_concurrency, p.offload.derived_half) for g, p, _ in planned] == [
        ("0", 4, 2),
        ("0,3", 64, 32),
    ]
    assert "--max-concurrency" not in planned[0][2]
    assert "--max-concurrency" in planned[1][2]
    assert "--enable-offload" in planned[0][2] and "--offload-only" in planned[0][2]

    # Re-parse each child's rewritten argv to confirm parent planning matches child resolution exactly.
    by_label = {label: cmd for label, cmd in launched}
    for (label, planned_params) in (("tp1", planned[0][1]), ("tp2", planned[1][1])):
        cmd = by_label[label]
        child_tokens = cmd[cmd.index("export"):]
        child_args = parse_args(child_tokens, recipes=(recipe,))
        child_params = resolve_parameters(resolved_model, child_args, cfg, multi_host=False)
        assert child_params.max_concurrency == planned_params.max_concurrency
        assert child_params.offload.derived_half == planned_params.offload.derived_half


def test_variant_extra_args_max_concurrency_precedence_and_single_tp_int_rewrite(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    from ignition.cli import parse_args, serve as serve_mod
    from ignition.parameters import ParameterGroup, RecipeParameters, UnifiedExportVariant, param

    @dataclass(frozen=True)
    class _OverrideGroup(ParameterGroup):
        enabled: bool = param(False, flag="--enable-override", value_type=bool)

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            return (
                UnifiedExportVariant(
                    label="override",
                    group=replace(self, enabled=False),
                    strip_flags=("--enable-override",),
                    extra_args=("--max-concurrency", "8"),
                ),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        override: _OverrideGroup = _OverrideGroup()

    recipe = _make_export_recipe(
        "override-demo",
        "override-demo",
        _Params(max_concurrency=32, max_concurrency_limit=64),
    )
    _, _, _, launched = _wire_export_e2e(tmp_path / "override", monkeypatch, recipe)
    args = parse_args(
        [
            "export", "override-demo", "--tp", "1,2", "--gpus", "0,3",
            "--enable-override", "--max-concurrency", "2:64",
        ],
        recipes=(recipe,),
    )
    assert serve_mod.export(args) == 0
    by_label = {label: cmd for label, cmd in launched}
    for label in ("tp1-override", "tp2-override"):
        cmd = by_label[label]
        # Variant extra_args --max-concurrency 8 must not be overridden by a trailing schedule value.
        mc_indices = [i for i, tok in enumerate(cmd) if tok == "--max-concurrency"]
        assert len(mc_indices) == 1
        assert cmd[mc_indices[0] + 1] == "8"

    # Single-TP non-unified export rewrites args.max_concurrency to int (not str).
    plain_recipe = _make_export_recipe("plain-demo", "plain-demo", RecipeParameters(max_concurrency=16, max_concurrency_limit=64))
    _wire_export_e2e(tmp_path / "single", monkeypatch, plain_recipe)
    seen_prepare_mc: list[object] = []
    monkeypatch.setattr(
        serve_mod,
        "_prepare",
        lambda a, destination=None: (
            seen_prepare_mc.append(a.max_concurrency),
            (0, SimpleNamespace(entry_path=tmp_path / "entry")),
        )[1],
    )
    single_args = parse_args(
        ["export", "plain-demo", "--tp", "2", "--gpus", "0,3", "--max-concurrency", "2:48"],
        recipes=(plain_recipe,),
    )
    assert serve_mod.export(single_args) == 0
    assert seen_prepare_mc == [48]
    assert type(seen_prepare_mc[0]) is int


def test_max_concurrency_help_describes_per_tp_schedule_only_on_export():
    from ignition.cli import _parser, _subcommand_parser, parse_args
    from ignition.parameters import RecipeParameters

    recipe = _make_export_recipe("help-demo", "help-demo", RecipeParameters(max_concurrency=16, max_concurrency_limit=64))
    export_help = _subcommand_parser(
        _parser(recipes=(recipe,), recipe=recipe, checkpoint=recipe.checkpoints[0]),
        "export",
    ).format_help()
    bench_help = _subcommand_parser(
        _parser(recipes=(recipe,), recipe=recipe, checkpoint=recipe.checkpoints[0]),
        "bench",
    ).format_help()

    assert "N|TP:N,..." in export_help
    assert "TP:N,... per-TP schedule with --tp" in export_help
    assert "N|TP:N,..." not in bench_help
    assert "per-TP schedule" not in bench_help

    with pytest.raises(SystemExit):
        parse_args(["bench", "help-demo", "--max-concurrency", "1:16"], recipes=(recipe,))
