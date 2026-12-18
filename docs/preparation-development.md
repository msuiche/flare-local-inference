# Preparation development

Ignition prepares weights, tunes operators, plans storage, compiles forwards,
and captures graphs before Helios serves them. Follow
[repository guidance](../AGENTS.md) and
[the preparation boundary](runtime-core-design.md#2-the-preparation-boundary).
For running preparation, see [model preparation and serving](model-preparation.md);
for recipe and frontend contracts, see [model development](model-development.md).

## Recipe parameters and preparation manifests

Each recipe declares its contract by binding a frozen `RecipeParameters`
(`ignition/parameters.py`) on `Recipe.parameters`. Core `ignition` defines
universal fields (`max_concurrency`, `prefill_chunk`, `autotune_effort`,
`compile_workers`, `lock_gpu_clocks`, `compiled_forwards`, `roce_ring`,
`roce_chain`) and four optional Helios `GraphOperation` ABI groups
(`SpeculationParameters`, `VisionParameters`, `PromptLogprobsParameters`,
`MixedPrefillParameters`); external recipes add `ParameterGroup` components and
subclasses via `param(...)` (CLI spelling, bounds, `ParameterScope`, manifest
key, status label) without adding model flags to core `ignition`.
`ignition.cli.parse_args` resolves the recipe offline without PyTorch and
registers only its flags. `planning.Plan` dispatches validation, sizing, and
manifest hooks to `plan.parameters`, `ignition.preparation.rebuild_manifest.from_plan`
serializes `PreparationManifest` exclusively from `plan.parameters` and
checkpoint provenance
([preparation metadata](runtime-core-design.md#preparation-metadata)), and
`BasePreparationConfig` (`ignition/preparation/bootstrap.py`) forwards universal
and ABI fields via `common_preparation_kwargs`.

## Operator declaration, tuning, and binding

Constructors declare b12x requests via `ignition.preparation.tuning.declare`
without compiling or priming default plans. Submit the complete serving shape
catalog in one preparation batch, bind selected plans via `register_finalizer`,
and size scratch and bindings after tuning; never pin kernel plans without a
demonstrated requirement.

`RecordedPreparationSession` uses `PreparationSession(prime=False)`: selected
plans materialize, build prepare-call bindings, retain owners, and run
restore/close hooks, skipping reset, activation production, and execution;
factories must not depend on those hooks. Tuning candidates and retained
benchmark calls prime, and complete-forward warmup in `capture_forwards` runs
every selected variant before the capture guard locks kernel resolution.

## Startup progress

Report startup phases via `ignition.progress.phase` on rank zero only; weight
loading and kernel preparation retain phase bars while transient b12x panels
share their Rich console. Heliopause renders native export phases (scanned,
hashed, copied, installed, reused bytes) on stderr while the enclosing Python
phase uses `live=False`, keeping bulk transfers free of Python callbacks.

## Complete-forward compilation and capture

[`capture_forwards`](../ignition/preparation/capture.py) restores cached
compiled forwards and compiles missing variants with static shapes and
autotuning. Workers run Dynamo tracing, lowering, and Inductor compilation from
tensor and plan metadata while CUDA resources stay in the owning rank. Preserve
native mutations, aliases, and stream dependencies; under Inductor
functionalization, use byte storage for mixed-dtype aliases and typed storage
for single-dtype aliases. Bind process-local kernel handles and caller-owned
tensors at startup, synchronize ranks before each warmup and capture, warm the
complete catalog before retaining any serving graph, and keep kernel owners
alive until native replay drains.

When `warmup_storage` (`CoreStorage` in `ignition/preparation/core_storage.py`)
is supplied, eager warmups allocate from transient pools and release them
before capture so warmup workspaces never coexist with graph intermediates,
cuBLAS warmup workspaces are seeded in `CoreStorage.warmup_pool()`, and
capture- and side-stream cuBLAS workspaces are routed into
`CoreStorage.cublas_workspace_pool()` (a core-backed preparation pool outside
`graph_pool` whose inactive tails are emitted by `unused_ranges()` for
granule trimming). During `export_model()`, Ignition marks both
`CoreStorage.warmup_pool()` and `CoreStorage.cublas_workspace_pool()` segments
disposable (`zero_ranges`) so export never archives cuBLAS workspace scratch as
`"snapshot"` data. Inductor's
`"combined"` memory pool uses deterministic flat 1D offset packing with
multi-stage strip-packing compaction (`ignition/runtime_patches/memory_planning.py`)
for large pools (`>= 64 MiB`), eliminating guillotine fragmentation while
falling back to Inductor's allocator on symbolic, deferred, or degenerate
live ranges. Entering `CoreStorage` binds
`b12x._lib.device_constants.persistent_constant_allocator` (when present) to
route immutable b12x device constants into persistent VMM storage
(`persistent_empty`), clearing the scope before unmapping in
`CoreStorage.close()`. Recipes that allocate many small symmetric peer-IPC
buffers on tight-VRAM topologies may pack them into a single VMM granule via
`PeerSlab` (`ignition/preparation/peer_storage.py`), either carving explicit
`PeerSlabSlice` views or passing the slab directly as an `ipc=` provider, and
wrap raw device byte buffers with `CudaByteBufferView`. Callers with asymmetric auxiliary-stream forks may pass
a `compile_options` override (for example, `{'reorder_for_peak_memory': False}`)
through `capture_forwards` to `ForwardCache`, merging over defaults without
mutating them.

**Staged forward compilation.** A prepared forward may implement
`compiled_stages()` returning `CompiledStage` entries
(`ignition/preparation/aot.py`) deduplicated by
`(key, variant, namespace_exclude, signature)`, compiled once per template,
warmed via `CompiledCompositeForward` / `InductorSelections.warm_composite`,
and captured as one whole-forward CUDA graph. Stages taking runtime carries
declare zero-VRAM `StageTensorSpec` placeholders in `example_args` and rebase
per-layer views to `storage_offset=0` with `rebase_view`. Slot wiring uses
`reads`, `writes`, and `drop_slots`: `writes=None` writes the default `"carry"`
slot with `memory_pool="combined"`; `writes=()` updates carry in place without
allocating; explicit named slot targets (`str` or `(slot_name, count)` pairs)
set `CompiledStage.isolate_outputs`, switching `memory_pool` to
`"intermediates"` so live carries do not pin upstream intermediate pools. When
staged forwards declare positive carry estimates and the catalog's largest work
allocation is at least 32 MiB, `capture_forwards` primes the shared CUDA graph
pool once before the first capture with a work segment, adds a disjoint carry
segment only when a staged forward has large-pool carry (`> 1 MiB` per carry
allocation, excluding small-pool allocations) and either cuBLAS workspace
trimming is inactive or its single-segment upper bound exceeds the work segment
(raising `(1 MiB, 10 MiB)` carry primes to 10 MiB so PyTorch's caching allocator
allocates a 10 MiB segment instead of the 20 MiB `kLargeBuffer` bucket), and
adds a 32 MiB stream-workspace segment only when cuBLAS workspace trimming is
inactive (export captures already bind capture and side-stream cuBLAS workspaces
in `CoreStorage.cublas_workspace_pool()`).

**Separate tuning and forward namespaces.** Place forward-only settings in
`RecordedPreparationSession.forward_namespace` rather than `session.namespace`
so b12x tuning entries stay shared across export modes (`trial_session`
propagates `forward_namespace` extras). Forwards or stages independent of
forward-only keys declare `compilation_namespace_exclude` or
`CompiledStage.namespace_exclude` to share filtered cache roots;
`ForwardCache._publication_lock` locks touched roots in sorted path order.

### Runtime patches

`ignition.runtime_patches.apply()` installs process-local Dynamo, Inductor, and
Triton fixes after dependency setup and before Torch/CUDA initialization,
compilation, or artifact loading (`apply_triton()` installs only the Triton
helper fix without importing Torch or initializing CUDA). It enforces
`torch==2.14.1+cu132`, `triton==3.8.0`, and source-context checks (accepting
already source-patched installs) while leaving dependency and wheel-cache files
untouched. Spawned ranks, tuning replicas, b12x compiler workers, and Inductor
sidecar/job/spawned workers install required fixes; Inductor subprocess
`PYTHONPATH` puts `sys.path` ahead of `torch_package_root` so workspace and
venv packages are not shadowed. Patch sources hash into Ignition forward cache
keys and `torch.compiler.config.cache_key_tag`; exported cores execute natively
without these patches.

## Runtime core export

`ignition.preparation.runtime_core` passes live graph handles, typed storage
and execution metadata, tensor-view roles, compiler signatures, frontend
assets, and retained owners to `flare_heliopause`, which owns CUPTI recording,
pointer traversal, downloads, serialization, zstd level-3 compression, signing,
conversion, rank transfers, and publication. Retain graph templates,
instantiated executables, pools, kernel owners, and buffers until native drain
confirms (failed drains retain owners). `--reuse-weights` pins and authenticates
the cached default core and rebinds each retained declared tensor view's
occupied numeric byte ranges from the cached weight initializers independently
(skipping cached allocations that disappear or hold only omitted views, allowing
views to move, split, merge, reorder, or untie without a single allocation-wide
offset shift, coalescing adjacent contiguous spans, and keeping zero-elided
ranges elided; pointer-bearing storage and undeclared initial state keep live
export, while overlap with cached non-weight or strided initializers,
conflicting destination aliases, or declared weight-group spans lacking a
matching retained view fail closed); `--no-weights` requires exact cached
stored-data blobs; neither falls back on missing or incompatible metadata. See
[native export transfers](runtime-core-design.md#native-export-transfers-and-progress).

## Persistent model tensor storage

Weights and immutable constants use `persistent_empty`, `persistent_zeros`,
`persistent_copy`, and `persistent_cat` (`ignition/preparation/persistent.py`),
placing aligned, disjoint descriptors in `CoreStorage`'s persistent arena, which
grows physically at device allocation granularity without moving addresses and
spills into successive slabs of at most 32 GiB so each slab stays below
Heliopause's single-blob publish limit.
Shared loaders target it by default; pass `temporary=True` for discarded
conversion inputs, and pass allocation callbacks for retained quantized output
planes while keeping conversion arithmetic transient. Never move bound tensors
or place disposable outputs in the persistent arena. Outliving library caches
must keep their own storage and never hold pointers into the model arena.
Placement does not classify a tensor as numeric weight data; immutable pointer
tables keep opaque metadata and relocation handling. `PreparedModel.close()`
releases the arena after confirmed drain and graph cleanup (failed drains
retain mappings).

`ignition/preparation/quantization.py` validates compressed NVFP4 expert-scale
declarations (`csf` slab and `csf_32x2_v1` tiled encodings; `quant_algo="NVFP4"`,
`group_size=16`). Packed FP4 weights and calibration stay TP-independent while
preparation and replay expand native scales into reusable scratch.

## Serving temporaries and concurrent lifetimes

Allocate graph-local activations, packed metadata, sampling intermediates,
expanded scales, and operator workspaces inside prepared forwards and pass them
explicitly. Custom operators take destination and workspace tensors and declare
reads, mutations, and aliases so Inductor plans pool reuse; opaque internal
allocations cannot participate. Constructor-retained tensors appear as external
inputs kept alive across variants.

Cloned temporaries mutated by opaque operations retain an explicit
materialization boundary whenever their source is offset, non-contiguous,
sliced, shared, or persistent so views address zero-based clone storage; clones
of single-use, contiguous, zero-offset full-storage temporaries and clones
mutated only by deferred copies omit it.

Constructors share declaration examples via
[`ignition/preparation/examples.py`](../ignition/preparation/examples.py) keyed
by semantic role, dtype, and device: declare capacities largest-to-smallest so
smaller layouts slice larger allocations, give simultaneously live operands
distinct roles, and clear the example dictionary after finalizers and CUDA
drain. Synchronize CUDA work and call `ScratchArena.release_preparation()`
before compiling forwards, dropping examples from fields, argument tuples,
closures, priming owners, and library buffers (including expanded CSF scale
examples).

Weights, rotary tables, fixed page indices, and scalar quantization constants
use [persistent tensor storage](#persistent-model-tensor-storage); native
inputs, completion frames, request state, cache history, snapshots, saved hidden
vectors, image features, and transport buffers keep explicit storage across
graph boundaries.

For auxiliary-stream overlap, pass every live source, output, encoded plane, and
workspace in an explicit pending record: the fork waits for input production,
and the join receives the pending operands plus the preceding main-stream
dependency before waiting for the auxiliary stream. `ScratchArena.register_parallel`
sizes simultaneous preparation workspaces and enforces cooperative SM floors
(`reserve_sms`) against plans registered with `register_cooperative_plan`.

Capture serialized variants (prefill, decode, speculative, maintenance, vision)
in one shared CUDA graph pool via `capture_forwards`, warming and capturing
compiled forwards in descending order of largest compiler-planned allocation
(tie-breaking by total planned bytes, then catalog order, using maximum sizes
across TP ranks; uncompiled forwards follow in catalog order). Escaping values
belong in explicit storage, and pools, kernel owners, graph executables, and
library allocations must survive drain.

Graphs returned by `capture_forwards` on the same `(device, stream)` share a
process-local cuBLAS/cuBLASLt workspace lifetime group (direct `capture_graph()`
and raw `torch.cuda.CUDAGraph` captures outside `capture_forwards` are not
tracked). Reset sibling graphs together via `reset_captured_graphs(...)` (or
`close_captured_graphs(...)`), or isolate independent capture groups with
`isolated_capture_stream(...)`; resetting a subset while live siblings remain
raises `RuntimeError`, and once a shared stream is
invalidated by reset or un-reset sibling garbage collection, surviving
`graph.replay()` calls and new captures on that stream fail closed with
`RuntimeError` until all siblings on that stream are torn down. If a multi-graph
capture fails on a stream that already holds live siblings, partially captured
graphs are retained as orphans (blocking stream destruction) until the surviving
group tears down.

Every serving graph writes scratch before reading it; export zeros disposable
storage and omits preparation contents. Derive constants from geometry, rewrite
them per graph, or store them persistently, and validate native replay with
disposable scratch zeroed (debug serving alone does not prove this). Diagnostic
`--no-compile` runs the same prepared calls without Inductor lifetime planning.

## Physical cache backing and preparation memory

Separate virtual serving capacity from physical preparation backing: describe
full virtual shapes with CUDA metadata during compilation, then pass a
`materialize` callback to `capture_forwards` to bind only the physical working
set (touched KV pages, null row, simultaneously live request/verification rows,
disjoint snapshot destinations) after compiler workers exit and before warmup
and capture, validating guards against those tensors. Never physically allocate
planned prefix-cache capacity during export; Helios sizes serving caches after
graph upload.

Retire loading, conversion, tuning, and warmup pools once their owners drop
(a surviving tensor pins its allocator segment). Derive worker and race budgets
from hardware in `ignition/preparation/host_memory.py` and admit tuning
candidates under one shared rank scratch limit. Warmup reuses one transient
Torch pool: normal exit from `CoreStorage.transient()` and teardown of
`retain_transient_backing()` run garbage collection and, when only ephemeral
cuBLAS/cuBLASLt workspace blocks remain outside `capture_forwards` warmup
retention with no live captured workspaces, clear them before raising
`RuntimeError` if any allocation stays pinned. `allow_pinned=True` is allowed only outside `retain_transient_backing()`
(for retired-pool fixtures in `RecordedPreparationSession.benchmark_resource`);
retire the pool before releasing native physical-retention references.
Mutable allocations that must outlive an enclosing `CoreStorage.transient()`
scope (such as `RecordedPreparationSession.tune()` finalization and retained
scratch) allocate inside `CoreStorage.retained_storage()`, which routes them to
a distinct core-backed preparation pool registered with `CoreStorage`.

For tight-VRAM exports where resident weights approach GPU capacity:
- `Recipe.host_offload_bytes(world_size)` subtracts per-rank weights parked in
  device-visible host memory from `Recipe.base_weights_bytes()` (clamped at `0`).
- `ScratchPool.retire(discard_unbacked=True)` runs GC, frees all-inactive
  unbacked segments at zero VRAM cost via `empty_cache()`, and only remaps
  remaining live segments; calling `ScratchPool.retire()` without
  `discard_unbacked=True` raises `RuntimeError` while backing is released (and
  both paths re-raise any sticky `storage.error`). `ScratchPool.materialize()`
  reconciles against segments still owned by the pool before remapping, forwards
  `gpudirect`, and synchronizes after async zeroing.
- `set_declaration_pool(examples, pool, exclude_prefixes=())`,
  `flush_declaration_pool(examples, next_pool=..., retire=...)`, and
  `retire_declaration_pools(examples)` route declaration tensors into
  explicitly flushed and retired `ScratchPool` instances at phase boundaries
  (passing `pool=None` unbinds future allocations while retaining prior pools
  for `retire_declaration_pools()`).
- `worker_device_bytes_override(nbytes)` and `tuning_growth_bytes_override(nbytes)`
  scope tighter per-worker and tuning-growth estimates without changing defaults.
- `RecordedPreparationSession.add_auxiliary_streams(streams)` registers extra
  side streams for cuBLAS workspace seeding outside transient pools,
  `RecordedPreparationSession.set_skip_arena_aux_cublas_seed(skip=True)` omits
  seeding `ScratchArena._auxiliary_stream` when no cuBLAS operations run on it
  (while still seeding explicitly registered extra auxiliary streams),
  `CoreStorage.trial_graph_pool()` owns a
  core-backed graph pool for non-exported trial captures that stays registered
  in `_preparation_pools` and blocks premature cuBLAS workspace clears while
  live, and `set_graph_instantiation_flags(graph, flags)` /
  `graph_instantiation_flags(graph)` manage validated CUDA graph instantiation
  flag overrides on recorded retained graph templates.

## Tensor-parallel compilation

PCIe collective declarations tune alongside local kernels in b12x.
`CollectivePreparation` relays collective tuning in TP rank order (scored by
slowest rank). When ranks hold unequal local catalogs on identical devices with
matching scratch limits, `RecordedPreparationSession._mixed_tuning_batches`
exchanges dependency-closed local keys and candidate materialization
fingerprints via `CollectivePreparation.gather_tuning_metadata`, running shared
local groups first as a sharded batch before remainder batches (non-local ranks
still join completion and failure relays). `ReplicaPreparation` scopes
exchanges within each serving TP replica while sharding independent candidates
across corresponding ranks of replicas.

Pass the preparation coordinator to `capture_forwards` so each variant compiles
once across ranks (borrowing idle host workers before closing compiler pools and
exchanging missing artifacts across hosts). While any rank compiles or closes
its compiler pool, all ranks exchange compact heartbeat status tokens on the
Gloo control group well below its timeout so multi-forward compilations do not
expire waiting peers while preserving stall bounds, failure propagation, and
dead-peer detection. All ranks bind local tensors and
handles and warm/capture in the agreed descending order. At each
complete-forward boundary, ranks adopt the first canonical Inductor selection
per generated source and candidate contract (normalizing only CUDA ordinal).
When a bound forward or stage is unfrozen or reconciled selections change on
any rank, a second warmup verifies frozen selections and persists the frozen
artifact; matching frozen cache hits skip replay and rewrites. Keep shard
offsets and native handles in runtime bindings, use `compilation_variant` for
distinct rank behavior, and never retrace on a binding mismatch.

Warm, freeze, and save one forward at a time, then drop portable compiler
state, generated source, and bundled tuning metadata while retaining canonical
selections, executable guards, live kernel owners, and bound storage. Loading
strips Dynamo diff trees, duplicate debug lists, guard construction stacks, and
Inductor diagnostic graph text. Guard invalidation managers are referenced
weakly by object finalizers so discarding wrapper owners releases guard trees
and globals even while guarded types stay alive. Complete catalog warmup before
capturing any graph, then drop compiled Python wrappers and guards after
capture unless eager forwards are retained.

## Shape and graph-transition validation

Packed speculative catalogs decouple physical target rows from logical widths;
use `packed_speculative_shapes` (`ignition/components/capacity.py`) to
distribute the graph budget across buckets while preserving bucket endpoints.
Size target workspaces from maximum physical capacity and sampling/state
workspaces from logical widths. Validate non-multiple capacities, single
aggregate draft rows, inactive lanes, alternating variants in the shared CUDA
graph pool, and chunked prefill through >= 4,096 tokens. See
[speculative execution](mtp-design.md) and
[GPU performance work](performance-work.md).
