# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export CUDA graph resources with explicit allocation-relative bindings."""

from __future__ import annotations

from collections.abc import Mapping
import ctypes as C
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
import os
import json
from pathlib import Path
import weakref


@dataclass(frozen=True)
class Reference:
    allocation: str
    offset: int = 0


@dataclass(frozen=True)
class Relocation:
    offset: int
    target: Reference
    kind: str = "pointer"


@dataclass(frozen=True)
class Argument:
    """Parameter bytes and explicit bindings needed when allocations relocate."""

    size: int
    relocations: tuple[Relocation, ...] = ()
    numeric: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class FileSource:
    """Immutable tensor bytes appended directly from a checkpoint file."""

    path: Path
    offset: int
    nbytes: int

    def __post_init__(self):
        from .checkpoint_source import source_size

        if self.offset < 0 or self.nbytes <= 0 or self.offset + self.nbytes > source_size(self.path):
            raise ValueError("tensor source must name a nonempty range within its checkpoint file")


@dataclass(frozen=True)
class Allocation:
    name: str
    address: int
    nbytes: int
    alignment: int = 256
    initialize: str = "snapshot"
    relocations: tuple[Relocation, ...] = ()
    preserve_address: bool = False
    memory: str = "device"
    snapshot_spans: tuple[tuple[int, int], ...] | None = None
    sizing: dict | None = None


@dataclass(frozen=True)
class Kernel:
    function: int
    module: str
    arguments: tuple[Argument, ...]


class _Cuda:
    def __init__(self):
        self.lib = C.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else C.CDLL("libcuda.so.1")

    def call(self, name, *args):
        function = getattr(self.lib, name)
        function.restype = C.c_int
        status = function(*args)
        self.check(name, status)

    def check(self, name, status):
        if status:
            message = C.c_char_p()
            self.lib.cuGetErrorString(C.c_int(status), C.byref(message))
            raise RuntimeError(f"{name}: CUDA {status}: {message.value!r}")


@lru_cache(maxsize=1)
def _cuda_driver() -> _Cuda:
    return _Cuda()



def _graph_operation_kind_name(raw_kind) -> str | None:
    """Resolve a GraphContract `kind` int or enum string to its lowercase GraphSignature kind."""
    from . import runtime_core_pb2 as pb

    if isinstance(raw_kind, str):
        return raw_kind.lower()
    if type(raw_kind) is int:
        try:
            return pb.GraphOperation.Name(raw_kind).lower()
        except ValueError:
            return None
    return None


def _populate_default_text_outputs(server, execution):
    """Populate default frame-telemetry OutputBindings on text cores whose graphs declare none.

    Returns a shallow copy without mutating ``server`` so recipes that predate explicit
    ``GraphContract.outputs`` automatically emit typed ``TEXT_TOKENS``, ``LOGPROBS``, and
    ``PROMPT_LOGPROBS`` bindings on wire.
    """
    from .contract import _TEXT_FORWARD_KINDS, text_outputs

    if not isinstance(server, Mapping) or not isinstance(execution, Mapping):
        return server
    model_contract = server.get("model_contract")
    if not isinstance(model_contract, Mapping):
        return server
    vocabulary = model_contract.get("vocabulary")
    if type(vocabulary) is not int or vocabulary <= 0:
        return server
    graphs = model_contract.get("graphs")
    if not isinstance(graphs, list) or not graphs:
        return server
    if any(
        isinstance(graph, Mapping)
        and _graph_operation_kind_name(graph.get("kind")) in _TEXT_FORWARD_KINDS
        and graph.get("outputs")
        for graph in graphs
    ):
        return server
    buffers = execution.get("buffers")
    if not isinstance(buffers, list):
        return server
    buffer_names = {buf.get("name") for buf in buffers if isinstance(buf, Mapping)}
    has_logprobs = "completion_logprobs" in buffer_names
    has_prompt_logprobs = "prompt_logprobs" in buffer_names
    updated_graphs = []
    changed = False
    for graph in graphs:
        if not isinstance(graph, Mapping):
            updated_graphs.append(graph)
            continue
        kind_name = _graph_operation_kind_name(graph.get("kind"))
        default_outputs = (
            text_outputs(kind_name, logprobs=has_logprobs, prompt_logprobs=has_prompt_logprobs)
            if kind_name is not None
            else []
        )
        if default_outputs:
            updated_graphs.append({**graph, "outputs": default_outputs})
            changed = True
        else:
            updated_graphs.append(graph)
    if not changed:
        return server
    return {**server, "model_contract": {**model_contract, "graphs": updated_graphs}}


class RuntimeCore:
    """Metadata adapter retaining captured graph and allocation owners during native export."""

    def __init__(self, *, allocations, modules, kernels, owners=(), reservations=(),
                 events=None, transports=(), device_address_floor=0, recorder=None):
        self.allocations = tuple(allocations)
        self.modules, self.kernels = modules, tuple(kernels)
        self.owners, self.reservations = tuple(owners), tuple(reservations)
        self.events, self.transports = dict(events or {}), tuple(transports)
        self.device_address_floor = device_address_floor
        self.recorder = recorder
        self.export_counts = dict(kernels=len(self.kernels), modules=len(self.modules),
            cubin_bytes=sum(len(image) for image in self.modules.values() if isinstance(image, bytes)))

    def write(self, path, graphs, *, execution=None, server=None, progress=None, core_data=None,
              publisher=None, sources=False, rebuild_weights=None, zero_ranges=()):
        import flare_heliopause
        from .core_snapshot import _OPTIONS
        from .rebuild_manifest import rebuild_weights_metadata, weight_payload_request

        if any(isinstance(module, bytes) for module in self.modules.values()):
            raise ValueError("module images must be native recorder handles or cubin file paths")
        context, _ = flare_heliopause.current_context()
        from . import provenance
        provenance.flush_finalizers()
        # Absent cache configuration stays absent: the native exporter owns
        # default destination and cache selection.
        cache = _OPTIONS.get()
        server = _populate_default_text_outputs(server, execution)
        request = dict(path=str(path), context=context, graphs=_graphs(graphs, recorder=self.recorder),
            allocations=[asdict(a) for a in self.allocations], kernels=[asdict(k) for k in self.kernels],
            modules={name: str(path) for name,path in self.modules.items()},
            roots=[a.name for a in self.allocations],
            cupti_path=_cupti_path(), publisher=_publisher_metadata(publisher),
            reservations=[(r["address"], r["nbytes"]) for r in self.reservations], events=self.events,
            transports=self.transports, device_address_floor=self.device_address_floor, execution=execution,
            server=server, core_data=None if core_data is None else core_data.export_metadata(),
            rebuild_weights=None if rebuild_weights is None else rebuild_weights_metadata(rebuild_weights),
            weight_payload=weight_payload_request(rebuild_weights),
            zero_ranges=list(zero_ranges), sources=sources,
            options=_cache_options(cache))
        self.source_path = Path(path)
        self._capture(request, (self, self.owners, graphs), self.recorder)

    def _capture(self, request, owners, recorder):
        import flare_heliopause

        self.native_output = flare_heliopause.export_capture(json.dumps(request), owners, recorder)
        output = json.loads(self.native_output.summary())
        self.allocations = tuple(Allocation(**a) for a in output["allocations"])
        self.module_globals = output["module_globals"]
        self.external = output["external"]
        self.export_counts = output["export_counts"]


@dataclass
class _RecordedGraphMetadata:
    recorder: object
    executable: int = 0

    def release(self, executable):
        try:
            self.recorder.release_graph(executable)
        finally:
            if self.executable == executable:
                self.executable = 0

    def record(self, graph):
        if self.executable:
            self.release(self.executable)
        executable = int(graph.raw_cuda_graph_exec())
        try:
            self.recorder.record_graph(int(graph.raw_cuda_graph()), executable)
            graph.register_destroy_callback(partial(self.release, executable))
        except BaseException as error:
            try:
                self.release(executable)
            except BaseException as cleanup:
                error.add_note(f"graph metadata cleanup failed: {cleanup!r}")
            raise
        self.executable = executable


class RecordedExportGraph:
    """Own immutable native graph metadata and its externally retained CUDA pools."""

    def __init__(self, recorder, recorded, context, pools, owners=()):
        self.recorder, self.recorded, self.context = recorder, recorded, context
        self.pools = tuple(pools)
        self.owners = tuple(owners)
        self._release = weakref.finalize(self, recorder.release_template, recorded)

    def reset(self):
        self._release()
        self.recorded = 0
        self.pools = ()
        self.owners = ()


CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 1
CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 8
PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS = (
    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
)


def _executable_instantiation_flags(graph) -> int:
    """Read the CUDA instantiation bitmask recorded on a live ``CUgraphExec`` handle."""
    executable = int(graph.raw_cuda_graph_exec())
    flags = C.c_uint64(0)
    _cuda_driver().call("cuGraphExecGetFlags", C.c_void_p(executable), C.byref(flags))
    return int(flags.value)


def _validated_executable_instantiation_flags(graph) -> int:
    """Read and validate the CUDA instantiation bitmask on a live ``CUgraphExec`` handle."""
    prior_flags = _executable_instantiation_flags(graph)
    if (
        type(prior_flags) is not int
        or prior_flags < 0
        or prior_flags & ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS
    ):
        raise ValueError("captured graph executable carries unsupported CUDA instantiation flags")
    return prior_flags


def validate_instantiation_flags(flags: int) -> int:
    """Validate CUDA graph instantiation flags permitted by Helios export."""
    if type(flags) is not int or flags < 0 or flags & ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS:
        raise ValueError("graph instantiation flags may only select automatic free and node priority")
    return flags


def validate_retained_template(graph) -> int:
    """Verify ``graph`` retains a live CUDA graph template suitable for custom instantiation flags."""
    if isinstance(graph, RecordedExportGraph) or getattr(graph, "_flare_graph_metadata", None) is not None:
        raise ValueError("graph instantiation flags require a retained CUDA graph template")
    raw_graph = getattr(graph, "raw_cuda_graph", None)
    if not callable(raw_graph):
        raise ValueError("graph instantiation flags require a retained CUDA graph template")
    try:
        template = int(raw_graph())
    except RuntimeError as error:
        raise ValueError("graph instantiation flags require a retained CUDA graph template") from error
    if not template:
        raise ValueError("graph instantiation flags require a retained CUDA graph template")
    return template


def record_export_graph(
    graph,
    storage,
    *,
    owners=(),
    instantiation_flags=CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
):
    """Retain a captured template, its executable and external export resources.

    Owners must not reference the graph: Torch's destruction finalizer retains
    them independently. Native replay callers must drain before resetting graphs.
    When ``instantiation_flags`` is an integer bitmask, the graph must retain a
    live CUDA template without post-instantiation release metadata; export
    combines ``instantiation_flags`` with any permitted flags already present on
    the instantiated executable so Helios instantiates the graph with matching
    flags while honoring per-node stream priorities. Passing ``None`` clears any
    prior ``_flare_instantiation_flags`` override so export reads flags from the
    live executable or recorded metadata.
    """
    if instantiation_flags is not None:
        validate_instantiation_flags(instantiation_flags)
        validate_retained_template(graph)
    pools = (storage.pool, storage.graph_pool)
    for attr in ("_cublas_workspace_pool", "_retained_pool"):
        extra_pool = getattr(storage, attr, None)
        if extra_pool is not None:
            pools = (*pools, extra_pool)
    owned = {pool.id for pool in pools}
    if not set(graph.pools()) <= owned:
        raise ValueError("export graph uses a CUDA pool without an external owner")
    # Device pointers in captured nodes do not retain their Python resource owners.
    # Release these references only when the graph is reset or collected.
    graph.retain_object((pools, tuple(owners)), synchronize_before_release=True)
    instantiate_graph(graph)
    if hasattr(graph, "_flare_instantiation_flags"):
        delattr(graph, "_flare_instantiation_flags")
    if instantiation_flags is not None:
        prior_flags = _validated_executable_instantiation_flags(graph)
        graph._flare_instantiation_flags = prior_flags | instantiation_flags
    return graph


def capture_graph(*, retain_graphs=False):
    """Copy export metadata before releasing a graph's CUDA template."""
    import torch
    from .module_images import ModuleImages

    if not retain_graphs:
        return torch.cuda.CUDAGraph()
    images = ModuleImages.current()
    if images is None:
        return torch.cuda.CUDAGraph(keep_graph=True)
    graph = torch.cuda.CUDAGraph(keep_graph=False)
    metadata = _RecordedGraphMetadata(images.native)
    graph._flare_graph_metadata = metadata
    graph.register_post_instantiate_hook(metadata.record)
    return graph


def instantiate_graph(graph):
    """Instantiate retained templates or validate recorded export executables."""
    metadata = getattr(graph, "_flare_graph_metadata", None)
    if metadata is None:
        graph.instantiate()
    elif not metadata.executable or metadata.executable != int(graph.raw_cuda_graph_exec()):
        raise RuntimeError("export graph metadata does not match its instantiated executable")


def _graphs(graphs, *, recorder=None):
    result = []
    for name, graph in graphs.items():
        raw_min_sms = getattr(graph, "_flare_min_compute_sms", None)
        min_compute_sms = 0 if raw_min_sms is None else raw_min_sms
        if type(min_compute_sms) is not int or min_compute_sms < 0:
            raise ValueError(f"graph {name!r} min_compute_sms must be a nonnegative integer")
        extra = {"min_compute_sms": min_compute_sms} if min_compute_sms > 0 else {}
        raw_policies = getattr(graph, "_flare_cooperative_grid_policies", None)
        if raw_policies is not None:
            from ignition.runtime_patches.static_triton import COOPERATIVE_GRID_POLICIES

            if not isinstance(raw_policies, dict):
                raise ValueError(f"graph {name!r} cooperative_grid_policies must be a dict")
            bindings = []
            for fn_handle, policy in raw_policies.items():
                if type(fn_handle) is not int or fn_handle <= 0:
                    raise ValueError(
                        f"graph {name!r} cooperative_grid_policies function handle must be a positive integer"
                    )
                if policy not in COOPERATIVE_GRID_POLICIES:
                    raise ValueError(
                        f"graph {name!r} unsupported cooperative_grid_policy {policy!r}"
                    )
                bindings.append({"function": fn_handle, "policy": policy})
            if bindings:
                bindings.sort(key=lambda item: item["function"])
                extra["cooperative_grid_policies"] = bindings
        if isinstance(graph, RecordedExportGraph):
            if graph.recorder is not recorder:
                raise ValueError(f"graph {name!r} metadata belongs to another native module recorder")
            if not graph.recorded:
                raise ValueError(f"graph {name!r} export metadata has been released")
            result.append(dict(name=name, recorded=graph.recorded, **extra))
            continue
        flags = getattr(graph, "_flare_instantiation_flags", None)
        if flags is not None:
            validate_instantiation_flags(flags)
            template = validate_retained_template(graph)
            result.append(dict(name=name, graph=template, instantiate_flags=flags, **extra))
            continue
        executable = int(graph.raw_cuda_graph_exec())
        metadata = getattr(graph, "_flare_graph_metadata", None)
        template = (0 if metadata is not None and metadata.executable and metadata.executable == executable
                    else int(graph.raw_cuda_graph()))
        result.append(dict(name=name, graph=template, executable=executable, **extra))
    return result


def _cache_options(cache, options=None):
    reuse = None if cache is None else cache.reuse_weights
    if reuse is not None:
        reuse = dict(
            reuse,
            preparation_manifest=None if options is None else options.get('preparation_manifest'),
            rebuild_manifest=None if options is None else options.get('rebuild_manifest'),
        )
    return dict(cache=None if cache is None or cache.cache is None else str(cache.cache),
                no_weights=False if cache is None else cache.no_weights,
                remote_cache=False if cache is None else cache.remote_cache,
                reuse_weights=reuse,
                lcm_atom_dir=None if cache is None or cache.lcm_atom_dir is None else str(cache.lcm_atom_dir),
                lcm_shards=None if cache is None else cache.lcm_shards)


def _cupti_path():
    from .module_images import cupti_library
    return str(cupti_library())


def _publisher_metadata(publisher):
    return None if publisher is None else publisher.native_request


def export_model(prepared, images, storage, path, *, options, progress=None, publisher=None, bundle_only=False,
                 sources=False):
    """Hand captured handles and preparation metadata to the native exporter."""
    import flare_heliopause
    from .tensor_metadata import live_metadata
    from .core_snapshot import _OPTIONS
    from .rebuild_manifest import rebuild_weights_metadata, weight_payload_request
    from .host_memory import release_unused
    from .memory_inventory import collect_inventory, print_inventory, summarize_cuda_segments

    if storage.error is not None:
        raise RuntimeError("native core allocator failed") from storage.error
    if prepared._consumed:
        raise RuntimeError("runtime core export requires an unused prepared model")
    context, _ = flare_heliopause.current_context()
    flare_heliopause.export_synchronize(context, (prepared, storage, images))
    dynamic = tuple(storage.dynamic_regions)
    zero_ranges = [(address, size) for address, size in prepared.export_zero_ranges
        if not any(region.address <= address < region.address + region.extent for region in dynamic)]
    zero_pool_ids = {tuple(storage.graph_pool.id)}
    ws_pool = getattr(storage, "_cublas_workspace_pool", None)
    if ws_pool is not None:
        zero_pool_ids.add(tuple(ws_pool.id))
    warmup_pool = getattr(storage, "_warmup_pool", None)
    if warmup_pool is not None:
        zero_pool_ids.add(tuple(warmup_pool.id))
    # Filter unfiltered memory_snapshot() in Python (avoids PyTorch 2.14.1 mempool_id refcount
    # underflow when pool_id[1] > 256) and mark live cuBLAS workspace scratch initialize="zero".
    import torch

    # Collect unreachable cycles before the single allocator snapshot so zero_ranges,
    # inactive ranges, and segment_summary observe the same live PyTorch segments.
    release_unused()
    snapshot = torch.cuda.memory_snapshot(include_traces=False)
    zero_ranges.extend(
        (segment["address"], segment["total_size"])
        for segment in snapshot
        if segment.get("device") == storage.device
        and tuple(segment.get("segment_pool_id", ())) in zero_pool_ids
    )
    segment_summary = summarize_cuda_segments(
        snapshot,
        device=storage.device,
        graph_pool_id=storage.graph_pool.id,
    )
    inactive = storage.unused_ranges(snapshot=snapshot)
    del snapshot
    release_unused()
    zero_ranges.extend((start, end - start) for start, end in inactive)
    transports = [runtime.native_description() for runtime in storage.transports]
    for runtime in storage.transports:
        runtime.close()
    for transport in transports:
        zero_ranges.extend((transport[part]["address"], transport[part]["nbytes"])
                           for part in ("region", "counters"))
    allocations = [Allocation(f"device-{index}", mapping.address, mapping.nbytes,
        alignment=storage.granularity, preserve_address=True)
        for index, mapping in enumerate(sorted(storage.mappings.values(), key=lambda m: m.address))]
    imports = {} if storage.peer_storage is None else storage.peer_storage.imported
    allocations.extend(Allocation(f"peer-{index}", address, size, alignment=storage.granularity,
        initialize="zero", preserve_address=True, memory="peer")
        for index, (address, size) in enumerate(sorted(imports.items())))
    allocations.extend(Allocation(f"host-{index}", region.address, region.extent, alignment=4096,
        preserve_address=True, memory="mapped_host") for index, region in enumerate(storage.host_regions)
        if not region.closed)
    allocations.extend(Allocation(region.name, region.address, region.extent, alignment=storage.granularity,
        initialize="zero", preserve_address=True, sizing=dict(capacity=region.group,
        unit_bytes=region.unit_bytes, maximum=region.maximum,
        minimum=getattr(region, "minimum", 0),
        pin_in_device=bool(getattr(region, "pin_in_device", False)))) for region in dynamic)
    numeric_bounds = [*allocations, *(Allocation(f"recorded-{address}", address, size)
        for address, (size, kind) in images.allocations.items() if kind == "device")]
    numeric, parameter_layouts = live_metadata(
        numeric_bounds, storage.numeric_storage, prepared.buffers, zero_ranges=zero_ranges)
    # Warmup/binding has finalized expert storage by export time.
    from . import provenance
    provenance.flush_finalizers()
    context, _ = flare_heliopause.current_context()
    # Absent cache configuration stays absent; the native exporter decides.
    cache = _OPTIONS.get()
    extra_modules = {}
    if getattr(prepared, "async_transfers", ()) and torch.cuda.get_device_capability(storage.device) == (8, 9):
        from .cubin import compile_cubin

        source = Path(__file__).with_name("queued_upload_sm89.ptx")
        kernel_cache = None if cache is None else cache.kernel_cache
        extra_modules[source.stem] = str(compile_cubin(source, (8, 9), kernel_cache, "queued_upload"))
    server = None if bundle_only else {**prepared.server_config, **options}
    if server is not None and "sampling_defaults" in server and server["sampling_defaults"] is None:
        server = {key: value for key, value in server.items() if key != "sampling_defaults"}
    model_contract = prepared.server_config.get("model_contract")
    has_codec_layout = (
        isinstance(model_contract, dict)
        and isinstance(model_contract.get("cache"), dict)
        and bool(model_contract["cache"].get("codec_layout"))
    )
    if has_codec_layout:
        from .kv_codec import GPU_CODEC_MODULE_NAME, compile_gpu_codec_cubin

        cubin_path = compile_gpu_codec_cubin(
            device=storage.device,
            cache_dir=None if cache is None else cache.kernel_cache,
        )
        extra_modules[GPU_CODEC_MODULE_NAME] = str(cubin_path)
        if server is not None:
            contract_copy = dict(server["model_contract"])
            cache_copy = dict(contract_copy["cache"])
            layout_copy = dict(cache_copy["codec_layout"])
            layout_copy["gpu_module"] = GPU_CODEC_MODULE_NAME
            cache_copy["codec_layout"] = layout_copy
            contract_copy["cache"] = cache_copy
            server = {**server, "model_contract": contract_copy}
    execution_manifest = prepared.export_manifest()
    server = _populate_default_text_outputs(server, execution_manifest)
    request = dict(path=str(path), context=context, rank=storage.rank, granularity=storage.granularity,
        world_size=storage.world, local_ranks=storage.local_ranks,
        publisher=_publisher_metadata(publisher),
        peer_addresses=[] if storage.peer_storage is None else list(storage.peer_storage.owned),
        peer_mappings=[] if storage.peer_storage is None else
            [part for parts in storage.peer_storage.imported_mappings.values() for part in parts],
        graphs=_graphs(prepared.graphs, recorder=images.native), allocations=[asdict(a) for a in allocations], discover_allocations=True,
        modules=extra_modules,
        events=prepared.export_events, numeric=numeric, inactive=inactive,
        parameter_layouts=parameter_layouts, zero_ranges=zero_ranges, transports=transports,
        device_address_floor=storage.EXTERNAL_FLOOR if storage.integrated else 0,
        execution=execution_manifest, server=server,
        external_extents=[
            {
                "channel": ch.name,
                "directory": str(ch.extent_directory),
                "segments": [str(segment) for segment in ch.extent_segments],
                **({"segment_names": list(ch.extent_segment_names)} if ch.extent_segment_names else {}),
            }
            for ch in getattr(prepared, "async_transfers", ())
            if ch.extent_directory
        ],
        strided_initializers=[
            spec.to_native_dict()
            for spec in getattr(prepared, "strided_initializers", ())
        ],
        deployment_id=(
            options.get("deployment_id")
            if isinstance(options, Mapping) and options.get("deployment_id")
            else getattr(prepared, "deployment_id", None)
        ),
        core_data=None if bundle_only or prepared.core_data is None else prepared.core_data.export_metadata(),
        rebuild_weights=None if getattr(prepared, "rebuild_weights", None) is None else
            rebuild_weights_metadata(prepared.rebuild_weights),
        weight_payload=weight_payload_request(getattr(prepared, "rebuild_weights", None)),
        options=_cache_options(cache, options), sources=sources)
    core = RuntimeCore(allocations=allocations, modules={}, kernels=(), owners=(prepared, storage, images))
    core.source_path = Path(path)
    core._capture(request, core.owners, images.native)
    del (
        request,
        numeric,
        parameter_layouts,
        zero_ranges,
        allocations,
        numeric_bounds,
        execution_manifest,
        server,
        transports,
        inactive,
        extra_modules,
    )
    release_unused()
    core.memory_inventory = collect_inventory(
        prepared,
        storage,
        core,
        external=core.external,
        segment_summary=segment_summary,
    )
    if publisher is not None:
        print_inventory([core.memory_inventory], console=getattr(progress, "console", None))
    return core
