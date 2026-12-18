# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare one checkpoint for native serving or runtime-core export."""

import ipaddress
import json
import socket
import sys
import traceback
from dataclasses import replace

from ignition import planning
from ignition.errors import CapacityError, FlareError, PreparationError, UsageError
from ignition.parameters import explicit_flags_from_args

from . import environment
from .config import Configuration
from .preparation import Host, derive, fetch, resolve_model, resolve_parameters, tuning_devices

# Request bytes allowed per context token: JSON-escaped text (a \uXXXX escape takes six bytes per
# UTF-16 unit) and message structure stay well within this for prompts that fill the context.
_BODY_BYTES_PER_TOKEN = 32
# Matches Helios's HTTP admission cap (`helios/src/server.rs`, `Server::start`).
_MAX_BODY_BYTES = 256 << 20


def _checkpoint_fabric(args):
    if args.ranks < 2:
        if args.transfer_streams is not None:
            raise UsageError("--transfer-streams requires multiple host ranks")
        return None
    return dict(ring=args.roce_ring, chain=args.roce_chain,
                streams=8 if args.transfer_streams is None else args.transfer_streams)


def _address(host: str, port: int) -> str:
    """Validate a listening address and confirm that nothing else holds it."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise UsageError(f"--host must be an IP address; got {host!r}") from error
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    try:
        socket.create_server((host, port), family=family).close()
    except OSError as error:
        raise UsageError(f"cannot listen on {host} port {port}: {error.strerror or error}") from error
    return f"[{host}]:{port}" if address.version == 6 else f"{host}:{port}"


def _keep_reserve(plan, usage) -> None:
    """Require that preparation left the configured reserve free on every GPU."""
    free = min(rank.free_bytes for rank in usage)
    if free < plan.reserve_bytes:
        gib = 1 << 30
        raise CapacityError(f"preparation left {free / gib:.1f} GiB free;\n"
                            f"[memory] reserve requires {plan.reserve_bytes / gib:.1f} GiB.")


def _server_options(configuration, model, plan) -> dict:
    """Derive native server settings independently of preparation's physical KV backing."""
    recipe, checkpoint = plan.recipe, plan.checkpoint
    return {
        "model_id": model.model_id, "served_names": [recipe.served_name(checkpoint)],
        "reserve_bytes": plan.reserve_bytes,
        "api_key": configuration.get("server.api_key").value,
        "queue_capacity": 4 * plan.concurrency, "frontend_workers": plan.concurrency,
        "max_body_bytes": min(
            _MAX_BODY_BYTES,
            plan.max_images * recipe.image_bytes + plan.declared_context * _BODY_BYTES_PER_TOKEN,
        ),
        "context_hint": "context is limited by the checkpoint and available cache capacity",
        "capacity_hint": "--max-concurrency sets the request limit; a lower [memory] reserve leaves more KV pages",
        **({"decode_weight_bytes": checkpoint.decode_weight_bytes} if checkpoint.decode_weight_bytes > 0 else {}),
    }


def _exhausted(error, plan) -> CapacityError | None:
    """Describe a preparation that ran out of GPU memory, or return None for any other failure."""
    torch = sys.modules.get("torch")
    if torch is None or not isinstance(error, torch.OutOfMemoryError):
        return None
    relief = ["fewer concurrent requests", "more GPUs"]
    if plan.speculation is not None:
        relief.insert(1, "--no-mtp")
    return CapacityError(
        f"preparation ran out of GPU memory: {str(error).split(' Including non-PyTorch memory')[0]}\n"
        f"{', '.join(relief[:-1]).capitalize()}, or {relief[-1]} need less memory.")


def _publisher(configuration, args, model=None, hub_cache=None):
    """The signing publisher; with `model`, carrying the license its cached model card declares."""
    from ignition.preparation.protection import Publisher
    values = configuration.values.get("publishing", {})
    try:
        if not any(key in values for key in ("signing_key", "namespace", "official_source")) and not args.official_source:
            from ignition.development import publisher
            signer = publisher(configuration)
        else:
            signer = Publisher.load(values["signing_key"], values["namespace"],
                                    args.official_source or values["official_source"])
    except (KeyError, ValueError, OSError) as error:
        raise UsageError(f"publishing requires an Ed25519 signing_key, namespace, and official_source: {error}") from error
    if model is None:
        return signer
    from ignition.preparation.model_card import model_license
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    try:
        assets = model.assets(hub_cache)
        try:
            metadata = inspect_indexed_checkpoint(assets).metadata_path
        except FileNotFoundError:
            metadata = assets
        subpath = "" if model.checkpoint.overlay is None else model.checkpoint.overlay.assets_subdir
        license = model_license(metadata,
                                None if model.directory is not None else model.checkpoint.repository,
                                model.checkpoint.revision,
                                subpath=subpath)
    except ValueError as error:
        raise UsageError(str(error)) from error
    return replace(signer, license=license)


def _check_host_shape(args) -> None:
    """Reject a host shape the rank count cannot form, before any model or GPU work."""
    from ignition.planning import host_shape_error

    error = host_shape_error(args.roce_ring, args.roce_chain, args.ranks if args.ranks > 1 else None)
    if error:
        raise UsageError(error)


def _rewrite_export_argv(
    tokens,
    *,
    arities,
    strip_flags,
    extra_args,
    destination,
) -> list[str]:
    """Rewrite a parent `ignition export` argv for one standalone child deployment."""
    strip = frozenset(strip_flags) | {"--_export-destination"}
    out: list[str] = []
    i = 0
    n = len(tokens)
    after_double_dash = False
    while i < n:
        tok = tokens[i]
        if after_double_dash:
            out.append(tok)
            i += 1
            continue
        if tok == "--":
            after_double_dash = True
            out.append(tok)
            i += 1
            continue
        if tok.startswith("--"):
            flag, eq, _ = tok.partition("=")
            if flag in strip:
                arity = arities.get(flag)
                if eq:
                    i += 1
                elif arity is not None and arity.min_args == 1:
                    i += 2 if i + 1 < n else 1
                elif arity is not None and arity.max_args == 1 and arity.optional_choices is not None:
                    if i + 1 < n and not tokens[i + 1].startswith("-") and tokens[i + 1] in arity.optional_choices:
                        i += 2
                    else:
                        i += 1
                else:
                    i += 1
                continue
        out.append(tok)
        i += 1
    out.extend(extra_args)
    out.extend(["--_export-destination", str(destination)])
    return out


def _child_command(child_argv: list[str]) -> list[str]:
    from ignition.preparation.host_ranks import ignition_child_command

    return ignition_child_command(child_argv)


def _run_unified_child(cmd: list[str], *, label: str) -> None:
    import subprocess

    proc = subprocess.run(cmd, stdout=sys.stderr, check=False)
    if proc.returncode != 0:
        raise PreparationError(f"{label} deployment export failed with exit code {proc.returncode}")


def _parse_tp_sizes(raw: str | None) -> tuple[int, ...]:
    """Parse `--tp N[,N...]` into sorted unique positive tensor-parallel sizes."""
    if raw is None:
        return ()
    tokens = [part.strip() for part in str(raw).split(",")]
    if not tokens or any(not tok for tok in tokens):
        raise UsageError("--tp requires comma-separated positive integers, e.g. --tp 1,2,4")
    sizes: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        try:
            value = int(tok)
        except ValueError as error:
            raise UsageError(f"invalid --tp entry {tok!r}; expected a positive integer") from error
        if value <= 0:
            raise UsageError(f"--tp values must be positive integers; got {value}")
        if value in seen:
            raise UsageError(f"duplicate tensor-parallel size {value} in --tp")
        seen.add(value)
        sizes.append(value)
    return tuple(sorted(sizes))


def _child_tuning_gpus_arg(
    tuning_gpus_arg: str | None,
    tp_gpus_arg: str | None,
    tp: int,
    host: Host,
    *,
    compile_workers: int | None = None,
) -> str | None:
    """Derive a per-TP `--tuning-gpus` list from a unified multi-TP tuning GPU pool.

    Preserves pool order with the child's serving GPUs first, truncates to complete
    `tp`-sized replicas within any explicit `compile_workers` limit, and returns
    `None` when at most one replica fits.
    """
    if tuning_gpus_arg is None:
        return None
    if tp <= 0:
        raise UsageError(f"--tp values must be positive integers; got {tp}")
    tuning_pool = planning.parse_gpus(tuning_gpus_arg)
    available = {gpu.index for gpu in host.gpus}
    if any(index not in available for index in tuning_pool):
        raise UsageError("--tuning-gpus names a GPU outside the visible device list")
    tp_gpus = tuple(range(tp)) if tp_gpus_arg is None else planning.parse_gpus(tp_gpus_arg)
    if len(tp_gpus) != tp:
        raise UsageError(f"--gpus {tp_gpus_arg!r} provides {len(tp_gpus)} GPU(s), expected {tp}")
    tuning_set = set(tuning_pool)
    if any(index not in tuning_set for index in tp_gpus):
        raise UsageError("--tuning-gpus must include the serving GPUs")
    tp_set = set(tp_gpus)
    ordered = tp_gpus + tuple(index for index in tuning_pool if index not in tp_set)
    max_ranks = len(ordered) if compile_workers is None else max(0, min(len(ordered), compile_workers))
    usable = (max_ranks // tp) * tp
    if usable <= tp:
        return None
    return ",".join(str(index) for index in ordered[:usable])


def _format_binary_bytes(nbytes: int) -> str:
    if nbytes >= (1 << 30):
        return f"{nbytes / (1 << 30):.2f} GiB"
    if nbytes >= (1 << 20):
        return f"{nbytes / (1 << 20):.2f} MiB"
    if nbytes >= (1 << 10):
        return f"{nbytes / (1 << 10):.1f} KiB"
    return f"{nbytes} B"


def _normalize_plan_entries(specs):
    from ignition.parameters import UnifiedExportPlanEntry

    normalized = []
    for item in specs:
        if isinstance(item, UnifiedExportPlanEntry):
            normalized.append(item)
        else:
            label, child_params, strip_flags, extra_args = item
            normalized.append(
                UnifiedExportPlanEntry(
                    label=label,
                    parameters=child_params,
                    strip_flags=tuple(strip_flags),
                    extra_args=tuple(extra_args),
                    optional_on_capacity_error=False,
                )
            )
    return tuple(normalized)


def _export_unified(
    args,
    configuration: Configuration,
    model,
    plan_specs,
    *,
    cache,
    repository: str | None,
    parameters=None,
    context=None,
    tp_sizes: tuple[int, ...] = (),
    max_concurrency_schedule: dict[int, int] | None = None,
    runner=_run_unified_child,
    session_factory=None,
) -> int:
    import math
    import os
    import shutil
    import signal
    import tempfile
    import threading
    from pathlib import Path
    from ignition import development
    from ignition.parameters import (
        ParameterContext,
        UnifiedExportPlanEntry,
        flags_from_extra_args,
        resolve_tp_int_value,
    )
    from ignition.preparation.core_snapshot import payload_assemble_lcm, payload_convert_cache
    from ignition.progress import StartupProgress, phase
    from . import export_option_arities
    from .publishing import _public_profiles

    if getattr(args, "no_weights", False):
        raise UsageError("--no-weights cannot accompany unified multi-deployment export")
    if getattr(args, "reuse_weights", False):
        raise UsageError("--reuse-weights cannot accompany unified multi-deployment export")

    multi_host = args.ranks > 1
    progress = StartupProgress()
    hub_cache = configuration.directory("hub_cache")
    host = Host.discover()
    explicit = explicit_flags_from_args(args)
    multi_tp = len(tp_sizes) > 1
    tp_lcm_shards = math.lcm(*tp_sizes) if tp_sizes else None
    child_lcm_shards = math.lcm(*tp_sizes) if tp_sizes else 1

    session = None
    rendezvous_host: str | None = None
    cluster_gpus: tuple = ()
    local_gpu_index = 0
    gpu_pool: tuple[int, ...] = ()

    if multi_host:
        from ignition.preparation.host_ranks import (
            HostSessionRendezvous,
            _terminate_process_group,
            bind_rendezvous_socket,
            local_topology,
            parse_address,
            source_identity,
            topology_gpu,
        )

        if getattr(args, "rendezvous", None) is None:
            raise UsageError("--ranks greater than one requires --rendezvous ADDRESS:PORT for the peer hosts")
        if tp_sizes:
            max_tp = max(tp_sizes)
            if max_tp > args.ranks:
                raise UsageError(f"max --tp {max_tp} exceeds --ranks {args.ranks}")
        selected = planning.parse_gpus(args.gpus or "0")
        if len(selected) != 1 or selected[0] >= len(host.gpus):
            raise UsageError("multi-host ranks each use one GPU; --gpus names this host's")
        local_gpu_index = selected[0]
        if not model.cached(hub_cache):
            raise UsageError(f"{model.checkpoint.alias} is not cached; a single-host export downloads it")
        rendezvous_host, _ = parse_address(args.rendezvous)
        factory = HostSessionRendezvous if session_factory is None else session_factory
    elif tp_sizes:
        max_tp = max(tp_sizes)
        if args.gpus:
            gpu_pool = planning.parse_gpus(args.gpus)
            if len(gpu_pool) < max_tp:
                raise UsageError(
                    f"--gpus {args.gpus!r} provides {len(gpu_pool)} GPU(s), fewer than max --tp {max_tp}"
                )
        else:
            if len(host.gpus) < max_tp:
                raise CapacityError(
                    f"host has {len(host.gpus)} visible GPU(s), fewer than max --tp {max_tp}"
                )
            gpu_pool = tuple(range(max_tp))

    iter_tps: tuple[int | None, ...] = tp_sizes if tp_sizes else (None,)
    effective_command = getattr(args, "command", None) or "export"
    tp_resolved: dict[int | None, tuple[object, frozenset[str], ParameterContext | None]] = {}
    for tp in iter_tps:
        resolved_world = (
            tp
            if tp is not None
            else (args.ranks if multi_host else (context.world_size if context is not None else None))
        )
        if parameters is None:
            tp_params = resolve_parameters(
                model,
                args,
                configuration,
                multi_host=multi_host,
                lcm_shards=tp_lcm_shards,
                tp_sizes=tp_sizes,
                world_size=resolved_world,
                command=effective_command,
            )
            if max_concurrency_schedule is None:
                tp_explicit = explicit
            else:
                _, tp_mc_explicit = resolve_tp_int_value(
                    max_concurrency_schedule,
                    tp=tp,
                    tp_sizes=tp_sizes,
                    default=tp_params.max_concurrency,
                    flag="--max-concurrency",
                )
                tp_explicit = (
                    (explicit | {"--max-concurrency"})
                    if tp_mc_explicit
                    else (explicit - {"--max-concurrency"})
                )
            tp_ctx: ParameterContext | None = ParameterContext(
                recipe=model.recipe,
                checkpoint=model.checkpoint,
                root=tp_params,
                defaults=model.recipe.parameters,
                world_size=resolved_world,
                lcm_shards=tp_lcm_shards,
                tp_sizes=tp_sizes,
                explicit_flags=tp_explicit,
                command=effective_command,
            )
        else:
            if max_concurrency_schedule is None:
                tp_params = parameters
                tp_explicit = explicit
            else:
                default_mc = configuration.max_concurrency(
                    model.checkpoint.alias, model.recipe.parameters.max_concurrency,
                ).value
                tp_mc, tp_mc_explicit = resolve_tp_int_value(
                    max_concurrency_schedule,
                    tp=tp,
                    tp_sizes=tp_sizes,
                    default=default_mc,
                    flag="--max-concurrency",
                )
                tp_params = replace(parameters, max_concurrency=tp_mc)
                tp_explicit = (
                    (explicit | {"--max-concurrency"})
                    if tp_mc_explicit
                    else (explicit - {"--max-concurrency"})
                )
            tp_ctx = (
                replace(
                    context,
                    root=tp_params,
                    world_size=resolved_world,
                    lcm_shards=tp_lcm_shards,
                    tp_sizes=tp_sizes,
                    explicit_flags=tp_explicit,
                )
                if context is not None
                else None
            )
        tp_resolved[tp] = (tp_params, tp_explicit, tp_ctx)

    base_arities = export_option_arities()
    arg_arities = getattr(args, "_option_arities", {})

    def _entry_arities(entry_params, tp_ctx: ParameterContext | None):
        merged = dict(base_arities)
        if (
            entry_params is not None
            and tp_ctx is not None
            and (tp_ctx.recipe is None or hasattr(tp_ctx.recipe, "page_tokens"))
        ):
            merged.update(entry_params.option_arities(tp_ctx, include_multi_host=True))
        merged.update(arg_arities)
        return merged

    if multi_host:
        session = factory(
            args.rendezvous,
            args.ranks,
            identity=source_identity(),
            topology=local_topology(host.gpus[local_gpu_index]),
        )

    terminated_signal = [None]
    previous_sigterm = None
    install_sigterm = multi_host and threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _handle_sigterm(signum, _frame):
            terminated_signal[0] = signum
            raise SystemExit(128 + signum)

        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        try:
            if session is not None:
                with phase(progress, "Wait for tensor-parallel hosts") as stage:
                    topologies = session.accept(report=stage.update)
                cluster_gpus = tuple(topology_gpu(topology, index) for index, topology in enumerate(topologies))

            def _entries_for_tp(tp: int | None, staging_dir: Path | None):
                tp_params, _tp_explicit, tp_ctx = tp_resolved[tp]
                if tp_params is not None and tp_ctx is not None:
                    entries = tp_params.unified_export_entries(
                        tp_ctx,
                        kernel_cache=configuration.directory("kernel_cache"),
                        staging_dir=staging_dir,
                    )
                    if entries is not None:
                        return entries
                if tp is None and plan_specs is not None:
                    return _normalize_plan_entries(plan_specs)
                assert tp is not None
                entry_params = tp_params
                if (
                    parameters is not None
                    and max_concurrency_schedule is not None
                    and entry_params is not None
                    and tp_ctx is not None
                ):
                    for _, subgroup in entry_params._subgroups():
                        entry_params = subgroup.adjust_resolved(entry_params, tp_ctx)
                return (
                    UnifiedExportPlanEntry(
                        label=f"tp{tp}",
                        parameters=entry_params,
                        strip_flags=(),
                        extra_args=(),
                        optional_on_capacity_error=False,
                    ),
                )

            # Validate every surviving child deployment's GPU memory plan up front before running preparation.
            planned_jobs: list[tuple[str, int | None, str | None, str | None, UnifiedExportPlanEntry]] = []
            skipped_messages: list[str] = []
            with phase(progress, "Plan unified deployments") as stage:
                for tp in iter_tps:
                    child_world = (tp if tp is not None else args.ranks) if multi_host else tp
                    tp_gpus_arg = (
                        ",".join(str(g) for g in gpu_pool[:tp])
                        if (not multi_host and tp is not None)
                        else args.gpus
                    )
                    entries = _entries_for_tp(tp, None)
                    if not entries:
                        raise UsageError(
                            f"no export variants declared for tensor-parallel size {tp}"
                            if tp is not None
                            else "no export variants declared for unified export"
                        )
                    _, tp_explicit, tp_ctx = tp_resolved[tp]
                    surviving = 0
                    last_error: FlareError | None = None
                    for entry in entries:
                        job_label = f"tp{tp}-{entry.label}" if (multi_tp and not entry.label.startswith(f"tp{tp}")) else entry.label
                        entry_arities = _entry_arities(entry.parameters, tp_ctx)
                        entry_explicit = (
                            (tp_explicit - frozenset(entry.strip_flags))
                            | flags_from_extra_args(entry.extra_args, arities=entry_arities)
                        )
                        if multi_host:
                            child_tuning_gpus_arg = None
                        elif multi_tp:
                            assert tp is not None
                            effective_params = (
                                entry.parameters
                                if entry.parameters is not None
                                else getattr(getattr(model, "recipe", None), "parameters", None)
                            )
                            child_tuning_gpus_arg = _child_tuning_gpus_arg(
                                args.tuning_gpus,
                                tp_gpus_arg,
                                tp,
                                host,
                                compile_workers=getattr(effective_params, "compile_workers", None),
                            )
                        else:
                            child_tuning_gpus_arg = args.tuning_gpus
                        try:
                            if multi_host:
                                assert child_world is not None
                                tp_gpus = cluster_gpus[:child_world]
                                plan_params = entry.parameters
                                if child_world == 1 and plan_params is not None:
                                    plan_params = replace(
                                        plan_params,
                                        multi_host=False,
                                        roce_ring=False,
                                        roce_chain=False,
                                    )
                                planning.plan(
                                    model.recipe,
                                    model.checkpoint,
                                    tp_gpus,
                                    selected=tuple(range(len(tp_gpus))),
                                    parameters=plan_params,
                                    reserve_bytes=configuration.reserve_bytes,
                                    explicit_flags=entry_explicit,
                                    lcm_shards=child_lcm_shards,
                                )
                            else:
                                derive(
                                    configuration,
                                    model,
                                    host,
                                    gpus=tp_gpus_arg,
                                    parameters=entry.parameters,
                                    tuning_gpus=child_tuning_gpus_arg,
                                    explicit_flags=entry_explicit,
                                    lcm_shards=child_lcm_shards,
                                )
                        except (CapacityError, UsageError) as error:
                            if entry.optional_on_capacity_error:
                                skipped_messages.append(f"Skipping {job_label}: {error}")
                                last_error = error
                                continue
                            raise
                        planned_jobs.append((job_label, tp, tp_gpus_arg, child_tuning_gpus_arg, entry))
                        surviving += 1
                    if surviving == 0:
                        if last_error is not None:
                            raise last_error
                        raise UsageError(
                            f"no export variants survived planning for tensor-parallel size {tp}"
                            if tp is not None
                            else "no export variants survived planning for unified export"
                        )
                stage.update(" + ".join(job[0] for job in planned_jobs))

            for message in skipped_messages:
                print(message, file=sys.stderr)

            if not multi_host and not model.cached(hub_cache):
                if model.directory is not None:
                    raise UsageError(f"{model.directory} lacks tensor files named by its safetensors index")
                with phase(progress, "Download checkpoint"):
                    fetch(model, hub_cache, progress_bars=False)
                    model.verify(hub_cache, complete=True)

            publisher = _publisher(configuration, args, model, hub_cache)
            if publisher.development:
                development.profile(configuration, publisher)

            staging_parent = configuration.directory("export_staging") or cache
            staging_parent.mkdir(parents=True, exist_ok=True)
            raw_argv = getattr(args, "_raw_argv", None)
            if not raw_argv:
                raise UsageError("unified export requires CLI argv tokens")

            work_dir = Path(tempfile.mkdtemp(prefix=".unified-export-", dir=staging_parent))
            try:
                atom_dir = work_dir / "atoms"
                atom_dir.mkdir(parents=True, exist_ok=True)
                # Re-resolve recipe variant specs with the actual shared staging directory.
                entries_by_tp: dict[int | None, dict[str, UnifiedExportPlanEntry]] = {}
                for tp in iter_tps:
                    entries_by_tp[tp] = {
                        entry.label: entry for entry in _entries_for_tp(tp, work_dir / "shared")
                    }
                child_dirs: list[Path] = []
                for idx, (job_label, tp, tp_gpus_arg, child_tuning_gpus_arg, planned_entry) in enumerate(planned_jobs):
                    live_entry = entries_by_tp.get(tp, {}).get(planned_entry.label, planned_entry)
                    _, _, tp_ctx = tp_resolved[tp]
                    entry_arities = _entry_arities(live_entry.parameters, tp_ctx)
                    strip_flags = set(live_entry.strip_flags) | {
                        "--tp",
                        "--fail-on-divergence",
                        "--_lcm-shards",
                        "--_lcm-atom-dir",
                        "--_rendezvous-fd",
                        "--_session-parent-pid",
                    }
                    extra_args = list(live_entry.extra_args)
                    if max_concurrency_schedule is not None and "--max-concurrency" not in strip_flags:
                        strip_flags.add("--max-concurrency")
                        if (
                            tp is not None
                            and tp in max_concurrency_schedule
                            and "--max-concurrency" not in flags_from_extra_args(live_entry.extra_args, arities=entry_arities)
                        ):
                            extra_args = ["--max-concurrency", str(max_concurrency_schedule[tp]), *extra_args]
                    child_world = (tp if tp is not None else args.ranks) if multi_host else None
                    child_rendezvous: str | None = None
                    child_sock = None
                    try:
                        if multi_host:
                            assert child_world is not None
                            if runner is _run_unified_child and sys.platform == "linux":
                                extra_args.extend(["--_session-parent-pid", str(os.getpid())])
                            if child_world == 1:
                                strip_flags |= {
                                    "--ranks",
                                    "--rendezvous",
                                    "--checkpoint-token-file",
                                    "--transfer-streams",
                                    "--roce-ring",
                                    "--roce-chain",
                                    "--gpus",
                                }
                                extra_args.extend(["--gpus", str(local_gpu_index)])
                            else:
                                assert rendezvous_host is not None
                                strip_flags |= {"--ranks", "--rendezvous"}
                                child_sock, child_rendezvous = bind_rendezvous_socket(rendezvous_host)
                                extra_args.extend([
                                    "--ranks", str(child_world),
                                    "--rendezvous", child_rendezvous,
                                ])
                                if runner is _run_unified_child:
                                    extra_args.extend(["--_rendezvous-fd", str(child_sock.fileno())])
                                elif child_sock is not None:
                                    child_sock.close()
                                    child_sock = None
                        elif tp is not None and tp_gpus_arg is not None:
                            strip_flags.add("--gpus")
                            extra_args.extend(["--gpus", tp_gpus_arg])
                            if multi_tp:
                                strip_flags.add("--tuning-gpus")
                                if child_tuning_gpus_arg is not None:
                                    extra_args.extend(["--tuning-gpus", child_tuning_gpus_arg])
                        extra_args.extend(["--_lcm-shards", str(child_lcm_shards), "--_lcm-atom-dir", str(atom_dir)])
                        child_dir = work_dir / f"{idx:02d}-{job_label}"
                        child_argv = _rewrite_export_argv(
                            raw_argv,
                            arities=entry_arities,
                            strip_flags=tuple(sorted(strip_flags)),
                            extra_args=tuple(extra_args),
                            destination=child_dir,
                        )
                        cmd = _child_command(child_argv)
                        with phase(progress, f"Export {job_label} deployment", live=False) as stage:
                            if session is not None and child_world is not None and child_world > 1:
                                assert child_rendezvous is not None
                                if runner is _run_unified_child:
                                    import subprocess

                                    proc_lock = threading.Lock()
                                    proc_state: dict[str, object] = {"proc": None, "cancelled": False}

                                    def _cancel_root(lock=proc_lock, state=proc_state):
                                        with lock:
                                            state["cancelled"] = True
                                            active = state["proc"]
                                        if active is not None and active.poll() is None:
                                            _terminate_process_group(active)

                                    def _run_root(
                                        c=cmd,
                                        lbl=job_label,
                                        sock=child_sock,
                                        lock=proc_lock,
                                        state=proc_state,
                                    ):
                                        pass_fds = () if sock is None else (sock.fileno(),)
                                        proc = None
                                        try:
                                            with lock:
                                                if state["cancelled"]:
                                                    raise PreparationError(f"{lbl} deployment export cancelled before launch")
                                                proc = subprocess.Popen(
                                                    c,
                                                    stdout=sys.stderr,
                                                    start_new_session=True,
                                                    pass_fds=pass_fds,
                                                )
                                                state["proc"] = proc
                                            if sock is not None:
                                                sock.close()
                                            rc = proc.wait()
                                        finally:
                                            with lock:
                                                state["proc"] = None
                                            if proc is not None and proc.poll() is None:
                                                _terminate_process_group(
                                                    proc,
                                                    grace_seconds=0.15 if terminated_signal[0] else 5.0,
                                                )
                                        if rc != 0:
                                            raise PreparationError(f"{lbl} deployment export failed with exit code {rc}")

                                    session.run_child(
                                        child_world,
                                        child_rendezvous,
                                        label=job_label,
                                        root_runner=_run_root,
                                        cancel_root=_cancel_root,
                                    )
                                else:
                                    session.run_child(
                                        child_world,
                                        child_rendezvous,
                                        label=job_label,
                                        root_runner=lambda c=cmd, lbl=job_label: runner(c, label=lbl),
                                    )
                            else:
                                runner(cmd, label=job_label)
                            stage.update(job_label)
                    finally:
                        if child_sock is not None:
                            child_sock.close()
                    child_dirs.append(child_dir)

                if session is not None:
                    session.finish()

                combined_dir = work_dir / "combined"
                profiles = _public_profiles(args, configuration)
                with phase(progress, "Assemble unified deployments", live=False) as stage:
                    combined = payload_assemble_lcm(
                        child_dirs,
                        combined_dir,
                        publisher=publisher,
                        profiles=profiles,
                        accepted=publisher.namespace,
                        target_accepted=publisher.namespace,
                        fail_on_divergence=getattr(args, "fail_on_divergence", False),
                    )
                    stage.update(f"{len(child_dirs)} deployments · {getattr(combined, 'payloads', 0)} payloads")

                # Release child staging directories and raw atom blobs before cache installation;
                # combined_dir retains hardlinks to all companions referenced by the assembled core.
                for child_dir in child_dirs:
                    shutil.rmtree(child_dir, ignore_errors=True)
                shutil.rmtree(atom_dir, ignore_errors=True)

                with phase(progress, "Install unified core in cache", live=False) as stage:
                    installed = payload_convert_cache(
                        combined_dir,
                        cache,
                        profiles=profiles,
                        form="directory",
                        adopt_source=True,
                    )
                    stage.update(str(installed.entry_path))
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
        except BaseException:
            if session is not None:
                session.abort()
            raise
    finally:
        if install_sigterm and previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)

    if hasattr(combined, "total_bytes"):
        print(
            f"Weight sharing: total {_format_binary_bytes(combined.total_bytes)} "
            f"(shared {_format_binary_bytes(getattr(combined, 'shared_bytes', 0))}, "
            f"lcm-shards {_format_binary_bytes(getattr(combined, 'shard_bytes', 0))}, "
            f"per-tp {_format_binary_bytes(getattr(combined, 'per_tp_bytes', 0))})"
        )
        divergences = getattr(combined, "divergences", ()) or ()
        if divergences:
            print(f"Diverged views routed per-TP: {len(divergences)}")
    print(f"Exported cache entry: {installed.entry_path}")
    if repository:
        print(f"Hugging Face target: {repository}")
    return 0


def export(args) -> int:
    import math
    from ignition.parameters import ParameterContext
    from ignition.preparation.core_snapshot import export_options
    from .publishing import validate_repository

    parent_pid = getattr(args, "session_parent_pid", None)
    if parent_pid is not None:
        from ignition.preparation.host_ranks import bind_parent_death_signal

        if not bind_parent_death_signal(parent_pid):
            return 1
    configuration = Configuration.load(args.config)
    _check_host_shape(args)
    model = resolve_model(configuration, args.model)
    repository = getattr(args, 'repo_id', None) or model.recipe.export_repository
    if repository:
        validate_repository(repository)
    _checkpoint_fabric(args)
    if args.ranks > 1 and args.tuning_gpus is not None:
        raise UsageError("--tuning-gpus applies to local preparation; multi-host ranks retain their sharding")
    cache = configuration.directory('core_cache')
    destination = getattr(args, 'export_destination', None)
    tp_sizes = _parse_tp_sizes(getattr(args, 'tp', None))
    max_concurrency_schedule: dict[int, int] | None = None
    raw_max_concurrency = getattr(args, "max_concurrency", None)
    if isinstance(raw_max_concurrency, str) and ":" in raw_max_concurrency:
        from ignition.parameters import parse_tp_int_schedule, validate_tp_int_schedule

        parsed_mc = parse_tp_int_schedule(
            raw_max_concurrency,
            flag="--max-concurrency",
            min_value=1,
            max_value=model.recipe.parameters.max_concurrency_limit,
        )
        assert isinstance(parsed_mc, dict)
        validate_tp_int_schedule(parsed_mc, tp_sizes=tp_sizes, flag="--max-concurrency")
        max_concurrency_schedule = parsed_mc
    if destination is None:
        tp_lcm_shards = math.lcm(*tp_sizes) if tp_sizes else None
        if len(tp_sizes) > 1:
            return _export_unified(
                args, configuration, model, None,
                cache=cache, repository=repository, parameters=None, context=None,
                tp_sizes=tp_sizes, max_concurrency_schedule=max_concurrency_schedule,
            )
        effective_command = getattr(args, "command", None) or "export"
        target_world = tp_sizes[0] if len(tp_sizes) == 1 else None
        parameters = resolve_parameters(
            model, args, configuration, multi_host=(args.ranks > 1),
            lcm_shards=tp_lcm_shards, tp_sizes=tp_sizes,
            world_size=target_world, command=effective_command,
        )
        context = ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=parameters,
            defaults=model.recipe.parameters,
            world_size=target_world,
            lcm_shards=tp_lcm_shards,
            tp_sizes=tp_sizes,
            explicit_flags=explicit_flags_from_args(args),
            command=effective_command,
        )
        unified_entries = parameters.unified_export_entries(
            context, kernel_cache=configuration.directory('kernel_cache'),
        )
        if unified_entries is not None:
            return _export_unified(
                args, configuration, model, unified_entries,
                cache=cache, repository=repository, parameters=parameters, context=context,
                tp_sizes=tp_sizes, max_concurrency_schedule=max_concurrency_schedule,
            )
        if len(tp_sizes) == 1:
            requested_tp = tp_sizes[0]
            if max_concurrency_schedule is not None and requested_tp in max_concurrency_schedule:
                args.max_concurrency = max_concurrency_schedule[requested_tp]
            if args.ranks > 1:
                if requested_tp != args.ranks:
                    raise UsageError(
                        f"--tp {requested_tp} disagrees with --ranks {args.ranks}"
                    )
            elif args.gpus:
                selected = planning.parse_gpus(args.gpus)
                if len(selected) != requested_tp:
                    raise UsageError(
                        f"--tp {requested_tp} disagrees with --gpus {args.gpus!r} ({len(selected)} GPUs)"
                    )
            else:
                args.gpus = ",".join(str(i) for i in range(requested_tp))
    if getattr(args, 'no_weights', False) and not (cache / 'blobs').is_dir():
        raise UsageError('--no-weights requires an existing blob cache; export or convert a core first')
    weight_source = reuse_weights = None
    if getattr(args, 'reuse_weights', False):
        import flare_heliopause
        from .publishing import _public_profiles

        try:
            weight_source = flare_heliopause.export_reuse_weights(
                str(cache), model.model_id, json.dumps(_public_profiles(args, configuration)))
            reuse_weights = json.loads(weight_source.metadata())
        except (ValueError, OSError) as error:
            raise UsageError(str(error)) from error
    # Throwaway child exports under --_export-destination write directly to their
    # destination without polluting core_cache blobs, models, or default refs.
    export_cache = (
        None
        if destination is not None
        and not getattr(args, 'no_weights', False)
        and reuse_weights is None
        else cache
    )
    with export_options(export_cache, no_weights=getattr(args, 'no_weights', False) or reuse_weights is not None,
                        reuse_weights=reuse_weights,
                        kernel_cache=configuration.directory('kernel_cache'),
                        lcm_atom_dir=getattr(args, 'lcm_atom_dir', None),
                        lcm_shards=getattr(args, 'lcm_shards', None)):
        prepare = _export_hosts if args.ranks > 1 else _prepare
        kwargs = {} if destination is None else {"destination": destination}
        if weight_source is not None:
            kwargs["weight_source"] = weight_source
        code, result = prepare(args, **kwargs)
    if destination is not None:
        print(f'Exported core: {destination}')
        return code
    print(f'Exported cache entry: {result.entry_path}')
    if repository:
        print(f'Hugging Face target: {repository}')
    return code


def _preflight_weight_reuse(weight_source, model, plan):
    if weight_source is None:
        return None
    from ignition.preparation.rebuild_manifest import from_plan

    validate = getattr(weight_source, "validate_preparation", None)
    if validate is None:
        raise UsageError("--reuse-weights requires a matching flare-heliopause build. "
                         "Rebuild or reinstall flare-heliopause for this Ignition version.")
    manifest = from_plan(model, plan)
    try:
        validate(json.dumps(manifest), plan.world_size, plan.gpus[0].capability)
    except ValueError as error:
        raise UsageError(str(error)) from error
    return manifest


def _export_hosts(args, *, destination=None, weight_source=None):
    """Prepare one rank per host and collect a shared core snapshot on rank zero."""
    import uuid

    from ignition.progress import phase
    from ignition.preparation.host_ranks import HostRendezvous, local_topology, source_identity, topology_gpu

    _check_host_shape(args)
    if args.rendezvous is None:
        raise UsageError("--ranks greater than one requires --rendezvous ADDRESS:PORT for the peer hosts")
    progress = _serving_progress(args.verbose)
    configuration = Configuration.load(args.config)
    hub_cache = configuration.directory("hub_cache")
    model = resolve_model(configuration, args.model)
    if not model.cached(hub_cache):
        raise UsageError(f"{model.checkpoint.alias} is not cached; a single-host export downloads it")
    lcm_shards = getattr(args, "lcm_shards", None)
    parameters = resolve_parameters(model, args, configuration, multi_host=True, lcm_shards=lcm_shards)
    host = Host.discover()
    selected = planning.parse_gpus(args.gpus or "0")
    if len(selected) != 1 or selected[0] >= len(host.gpus):
        raise UsageError("multi-host ranks each use one GPU; --gpus names this host's")
    local = (host.gpus[selected[0]],)
    rendezvous = HostRendezvous(args.rendezvous, args.ranks, identity=source_identity(),
                                topology=local_topology(local[0]),
                                checkpoint_fabric=_checkpoint_fabric(args),
                                checkpoint_token_file=(str(args.checkpoint_token_file) if getattr(args, "checkpoint_token_file", None) is not None else configuration.get("preparation.checkpoint_token_file").value),
                                b12x_environment=model.recipe.b12x_environment,
                                listener_fd=getattr(args, "rendezvous_fd", None))
    with phase(progress, "Wait for tensor-parallel hosts") as stage:
        topologies = rendezvous.accept(report=stage.update)
    gpus = tuple(topology_gpu(topology, index) for index, topology in enumerate(topologies))
    plan = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus,
        selected=tuple(range(len(gpus))),
        parameters=parameters,
        reserve_bytes=configuration.reserve_bytes,
        explicit_flags=explicit_flags_from_args(args),
        lcm_shards=lcm_shards,
    )
    plan = replace(plan, hub_cache=hub_cache)
    manifest = _preflight_weight_reuse(weight_source, model, plan)
    environment.apply(configuration, local, plan.recipe.b12x_environment)
    options = _server_options(configuration, model, plan)
    options.pop("api_key")
    print(json.dumps({"plan": plan.to_dict()}), file=sys.stderr, flush=True)
    import flare_heliopause

    signals = flare_heliopause.CliSignals()
    signals.__enter__()
    try:
        import torch

        from ignition.preparation.module_images import ModuleImages
        from ignition.preparation.core_storage import CoreStorage

        recorder = ModuleImages()
        with recorder:
            torch.cuda.set_device(0)
            storage = CoreStorage(world=plan.world_size, local_ranks=1)
            with storage:
                prepared = model.recipe.prepare(
                    model.snapshot(hub_cache), plan, compile_forwards=plan.parameters.compiled_forwards,
                    kernel_cache=configuration.directory("kernel_cache"), progress=progress,
                    retain_graphs=True, core_storage=storage, ranks=rendezvous)
        with prepared:
            with phase(progress, "Export native cores", live=False) as stage:
                from ignition.preparation.rebuild_manifest import from_plan

                options['preparation_manifest'] = manifest or from_plan(model, plan)
                result = prepared.export(destination, options=options, export_id=uuid.uuid4().hex, images=recorder,
                                         storage=storage, publisher=_publisher(configuration, args, model, hub_cache),
                                         staging=configuration.directory("export_staging"),
                                         progress=progress)
                stage.update(f"{destination if destination is not None else result.entry_path} ({plan.world_size} ranks)")
        for region in storage.host_regions:
            region.close()
        return 0, result
    finally:
        signals.__exit__(None, None, None)


def _prepare(args, *, destination=None, weight_source=None):
    from ignition.progress import StartupProgress, phase

    class Progress(StartupProgress):
        def __call__(self, message):
            super().__call__(message)
            if args.verbose:
                self.console.print(f"  {message}", style="dim", highlight=False)

    progress = Progress()
    configuration = Configuration.load(args.config)
    _publisher(configuration, args)
    hub_cache = configuration.directory("hub_cache")
    with phase(progress, "Resolve checkpoint") as stage:
        model = resolve_model(configuration, args.model)
        cached = model.cached(hub_cache)
        stage.update(f"{model.checkpoint.alias} · {model.source} · {'cached' if cached else 'not cached'}")
    with phase(progress, "Select GPUs") as stage:
        parameters = resolve_parameters(model, args, configuration, multi_host=False)
        host = Host.discover()
        plan = derive(
            configuration, model, host, gpus=args.gpus, parameters=parameters,
            tuning_gpus=args.tuning_gpus, explicit_flags=explicit_flags_from_args(args),
        )
        indices = planning.format_gpus(gpu.index for gpu in plan.gpus)
        # A caller's restriction changes which GPU each index names.
        restricted = "" if host.restriction is None else f" of CUDA_VISIBLE_DEVICES={host.restriction}"
        parts = [f"GPU{'s' if plan.world_size > 1 else ''} {indices}{restricted}"]
        parts.extend(plan.parameters.status_parts(plan.parameter_context))
        if plan.tuning_gpus:
            parts.append("tuning GPUs " + planning.format_gpus(gpu.index for gpu in plan.tuning_gpus))
        stage.update(" · ".join(parts))
    manifest = _preflight_weight_reuse(weight_source, model, plan)
    if args.config is None and not configuration.exists:
        configuration.write_initial(model.checkpoint.alias, plan.concurrency)
    if not cached:
        if model.directory is not None:
            raise UsageError(f"{model.directory} lacks tensor files named by its safetensors index")
        with phase(progress, "Download checkpoint"):
            fetch(model, hub_cache, progress_bars=False)
            model.verify(hub_cache, complete=True)

    environment.apply(configuration, plan.gpus, plan.recipe.b12x_environment)
    import flare_heliopause

    # Preparation runs native CUDA work that cannot unwind; a signal ends the process at once.
    signals = flare_heliopause.CliSignals()
    signals.__enter__()
    try:
        try:
            from ignition.preparation.module_images import ModuleImages
            from ignition.preparation.tuning_replicas import prepare_recipe

            recorder = ModuleImages()
            preparation_options = {"retain_graphs": True}
            with recorder:
                import torch
                from ignition.preparation.core_storage import CoreStorage

                torch.cuda.set_device(0)
                storage = CoreStorage(world=plan.world_size)
                preparation_options["core_storage"] = storage
                with storage:
                    prepared = prepare_recipe(
                        model.recipe.prepare,
                        model.snapshot(hub_cache), plan, compile_forwards=plan.parameters.compiled_forwards,
                        kernel_cache=configuration.directory("kernel_cache"), progress=progress,
                        **preparation_options)
        except FlareError:
            raise
        except MemoryError as error:
            raise CapacityError(f"insufficient memory during model preparation: {error}") from error
        except Exception as error:  # noqa: BLE001 - Every other preparation failure maps to one exit code.
            if args.verbose:
                traceback.print_exc()
            raise (_exhausted(error, plan)
                   or PreparationError(f"preparation failed: {type(error).__name__}: {error}")) from error
        with prepared:
            usage = model.recipe.usage(prepared)
            _keep_reserve(plan, usage)
            options = _server_options(configuration, model, plan)
            from ignition.preparation.model_core import export_core

            publisher = _publisher(configuration, args, model, hub_cache)
            with phase(progress, "Export native core", live=False) as stage:
                try:
                    options.pop("api_key")
                    from ignition.preparation.rebuild_manifest import from_plan

                    options['preparation_manifest'] = manifest or from_plan(model, plan)
                    result = export_core(prepared, recorder, storage, destination, options=options, publisher=publisher,
                                         progress=progress, console=progress.console,
                                         staging=configuration.directory("export_staging"))
                except Exception as error:
                    if args.verbose:
                        traceback.print_exc()
                    raise PreparationError(f"native core export failed: {error}") from error
                stage.update(str(destination if destination is not None else result.entry_path))
            return 0, result
    finally:
        signals.__exit__(None, None, None)


def _serving_progress(verbose):
    from ignition.progress import StartupProgress

    class Progress(StartupProgress):
        def __call__(self, message):
            super().__call__(message)
            if verbose:
                self.console.print(f"  {message}", style="dim", highlight=False)

    return Progress()


def debug_serve(args) -> int:
    """Prepare in this process for diagnostic HTTP requests, optionally across ranks.

    Requires heliopause's qualification build, which embeds the HTTP server in Python. With
    --direct, Ignition's diagnostic step loop serves instead, without Helios or that build.
    Actual serving and comparisons against other runtimes use exported cores with flare run.
    """
    from ignition.progress import phase

    _check_host_shape(args)
    _checkpoint_fabric(args)
    if args.ranks > 1 and args.tuning_gpus is not None:
        raise UsageError("--tuning-gpus applies to local preparation; multi-host ranks retain their sharding")
    if args.eager and not args.direct:
        raise UsageError("--eager applies only to --direct execution")
    if args.graph_times is not None and not args.direct:
        raise UsageError("--graph-times applies only to --direct execution")
    if args.eager and args.graph_times is not None and not args.graph_times.is_file():
        raise UsageError(f"--graph-times {args.graph_times} does not exist; graph replay with --graph-times saves it")
    if not args.direct:
        requirement = ("ignition debug-serve requires Heliopause's qualification Cargo feature; rebuild ./heliopause "
                       "with --config-settings 'build-args=--features=qualification'")
        try:
            import flare_heliopause
        except ImportError as error:
            raise UsageError(requirement) from error
        if not hasattr(flare_heliopause, "Server"):
            raise UsageError(requirement)
    progress = _serving_progress(args.verbose)
    configuration = Configuration.load(args.config)
    hub_cache = configuration.directory("hub_cache")
    model = resolve_model(configuration, args.model)
    if not model.cached(hub_cache):
        raise UsageError(f"{model.checkpoint.alias} is not cached; ignition export downloads it")
    parameters = resolve_parameters(model, args, configuration, multi_host=(args.ranks > 1))
    host = Host.discover()
    bind = _address(configuration.get("server.host", args.host).value,
                    configuration.get("server.port", args.port).value)
    rendezvous = None
    if args.ranks == 1:
        gpus = host.gpus if args.gpus is None else tuple(host.gpus[i] for i in planning.parse_gpus(args.gpus))
        local = gpus
    else:
        from ignition.preparation.host_ranks import HostRendezvous, local_topology, source_identity, topology_gpu

        if args.rendezvous is None:
            raise UsageError("--ranks greater than one requires --rendezvous ADDRESS:PORT for the peer hosts")
        selected = planning.parse_gpus(args.gpus or "0")
        if len(selected) != 1 or selected[0] >= len(host.gpus):
            raise UsageError("multi-host ranks each use one GPU; --gpus names this host's")
        local = (host.gpus[selected[0]],)
        rendezvous = HostRendezvous(args.rendezvous, args.ranks, identity=source_identity(),
                                    topology=local_topology(local[0]),
                                    checkpoint_fabric=_checkpoint_fabric(args),
                                    checkpoint_token_file=(str(args.checkpoint_token_file) if getattr(args, "checkpoint_token_file", None) is not None else configuration.get("preparation.checkpoint_token_file").value),
                                    b12x_environment=model.recipe.b12x_environment)
        with phase(progress, "Wait for tensor-parallel hosts") as stage:
            topologies = rendezvous.accept(report=stage.update)
        gpus = tuple(topology_gpu(topology, index) for index, topology in enumerate(topologies))
    plan = planning.plan(
        model.recipe,
        model.checkpoint,
        gpus,
        selected=None if args.ranks == 1 and args.gpus is None else tuple(range(len(gpus))),
        parameters=parameters,
        reserve_bytes=configuration.reserve_bytes,
        cache_states=args.prefix_cache_states,
        explicit_flags=explicit_flags_from_args(args),
    )
    plan = replace(plan, hub_cache=hub_cache)
    if rendezvous is None:
        plan = tuning_devices(plan, host, args.tuning_gpus)
        local = plan.gpus
    environment.apply(configuration, local, plan.recipe.b12x_environment)
    options = _server_options(configuration, model, plan)
    options["thinking_token_budget"] = configuration.get("server.thinking_token_budget").value
    options["scheduler_checkpoint_extra_work_fraction"] = configuration.get("server.scheduler_checkpoint_extra_work_fraction").value
    print(json.dumps({"plan": plan.to_dict()}), file=sys.stderr, flush=True)
    preparation_options = {}
    storage = None
    if rendezvous is None:
        import torch
        from ignition.preparation.core_storage import CoreStorage

        torch.cuda.set_device(0)
        storage = CoreStorage(world=plan.world_size)
        preparation_options["core_storage"] = storage
    elif rendezvous is not None:
        preparation_options["ranks"] = rendezvous
    from contextlib import nullcontext
    from ignition.preparation.tuning_replicas import prepare_recipe

    with storage if storage is not None else nullcontext():
        prepared = prepare_recipe(
            model.recipe.prepare,
            model.snapshot(hub_cache), plan, compile_forwards=plan.parameters.compiled_forwards,
            kernel_cache=configuration.directory("kernel_cache"), progress=progress,
            **preparation_options)
    if plan.speculation is not None and plan.speculation.packed_verification:
        local_model = prepared.model if hasattr(prepared, "model") else prepared
        if not any(
                signature.kind == "speculative" and signature.packed_token_capacity
                for signature in local_model.signatures.values()):
            prepared.close()
            raise UsageError("this prepared recipe does not declare packed verification capacities")
        if plan.speculation.draft_prefix_selection == "gpu" and not any(
                signature.kind == "speculative" and signature.confidence_width > 0 for signature in local_model.signatures.values()):
            prepared.close()
            raise UsageError("this prepared recipe does not declare GPU prefix-selection rounds")
    if args.direct:
        from ignition.direct.server import serve_direct

        code = serve_direct(prepared, bind=bind, eager=args.eager, verbose=args.verbose, graph_times=args.graph_times,
                            served_names=(*options["served_names"], options["model_id"]))
    else:
        code = _serve_prepared(prepared, bind, options)
    # Native replay has drained before core-backed host mappings are released.
    if storage is not None:
        for region in storage.host_regions:
            region.close()
    print("Stopped; every rank drained and released its resources.", flush=True)
    return code


def _diagnostic_options(prepared, options):
    """Limit diagnostic admission to the physical backing retained by preparation."""
    from ignition.components.capacity import request_capacity

    model = getattr(prepared, "model", prepared)
    rows, pages = model.buffers["memory_capacity"].cpu().tolist()
    graphs = model.server_config["model_contract"]["graphs"]
    execution_rows = request_capacity(model.max_active) * max(graph["state_rows_per_request"] for graph in graphs)
    if rows <= execution_rows or pages <= 0:
        raise PreparationError("diagnostic backing cannot hold the prepared request concurrency")
    # Row zero is reserved. Export retains the declared capacities; only this
    # diagnostic server is restricted to the backing that already exists.
    snapshots = min(model.server_config["snapshots"], rows - 1 - execution_rows)
    return {**options, "pages": min(model.server_config["pages"], pages), "snapshots": snapshots}


def _serve_prepared(prepared, bind, options):
    import signal

    with prepared:
        ranks = [{key: value for key, value in rank.items() if key != "tuning"}
                 for rank in prepared.memory_report.get("ranks", (prepared.memory_report,))]
        print(json.dumps({"memory": ranks}, default=str), file=sys.stderr, flush=True)
        limited = _diagnostic_options(prepared, options)
        print(json.dumps({"diagnostic_capacity": {key: limited[key] for key in ("pages", "snapshots")}}),
              file=sys.stderr, flush=True)
        server = prepared.start_server(bind=bind, options=limited)
        print(f"Listening on {server.address}", flush=True)

        def stop(signum, frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, stop)
        try:
            while server.wait(1000):
                pass
            raise PreparationError("native HTTP server stopped unexpectedly")
        except KeyboardInterrupt:
            return 0
        finally:
            signal.signal(signal.SIGTERM, previous)


def join(args) -> int:
    """Run one peer rank on this host for rank zero's rendezvous on another host."""
    import time

    from ignition.preparation.host_ranks import (
        bind_parent_death_signal,
        knock,
        local_topology,
        serve_peer,
        serve_peer_session,
        source_identity,
    )

    parent_pid = getattr(args, "session_parent_pid", None)
    if parent_pid is not None and not bind_parent_death_signal(parent_pid):
        return 1

    started = time.monotonic()

    def progress(message):
        print(f"{time.monotonic() - started:8.1f}s rank {args.rank}: {message}", flush=True)

    configuration = Configuration.load(args.config)
    hub_cache = configuration.directory("hub_cache")
    host = Host.discover()
    if not 0 <= args.gpu < len(host.gpus):
        raise UsageError(f"--gpu {args.gpu} names a GPU this host does not have")
    gpu = host.gpus[args.gpu]
    identity = source_identity()
    control, executor, b12x_environment = knock(
        args.rendezvous, args.rank, args.ranks, identity=identity,
        topology=local_topology(gpu), report=progress)
    if executor is None:
        return serve_peer_session(
            control,
            rank=args.rank,
            gpu=args.gpu,
            config=args.config,
            checkpoint_token_file=getattr(args, "checkpoint_token_file", None),
            progress=progress,
        )
    try:
        environment.apply(configuration, (gpu,), b12x_environment)
    except BaseException:
        control.close()
        executor.close()
        raise
    serve_peer(control, executor, args.rank, args.ranks, hub_cache=hub_cache, progress=progress,
               export_staging=configuration.directory("export_staging"), identity=identity,
               core_cache=configuration.directory("core_cache"),
               kernel_cache=configuration.directory("kernel_cache"),
               checkpoint_token_file=(str(args.checkpoint_token_file) if getattr(args, "checkpoint_token_file", None) is not None else configuration.get("preparation.checkpoint_token_file").value))
    return 0
