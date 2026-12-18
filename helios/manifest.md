# Prepared execution manifest

Execution ABI `6` describes graph execution and transport over one existing CUDA
context. A resource owner retains the context, graphs, and allocations through
confirmed shutdown drain. `NativeResources` reconstructs these resources from a
runtime core written by Ignition before native serving starts; the model recipe
defines each executable's numerical behavior.

`proto/runtime_core.proto` (`Execution`, `ExecutionGraph`, `Buffer`,
`TuningGraph`, `PersistentWorker`, `AsyncTransfer`, and `GrammarDelivery`)
defines the wire schema; `ignition/preparation/execution.py` builds the
matching preparation descriptor.
Execution ABI numbers are descriptive metadata and do not gate loading or rank
agreement; Helios validates declared graph operations, buffer geometry, and
storage dependencies so engine upgrades load previously supported layouts.

## Startup tuning bindings

A tuned binding names a persistent device buffer and the captured tuning graph
that produces it. Consumers read that storage directly. A producer can write
multiple outputs, and several consumers can share an output, but each output has
exactly one producer and cannot also receive request uploads or overlap mutable
request or cache state. Tuning graphs are self-contained and have no request
geometry, frame bindings, or completion records.

The executor runs each referenced producer once after all ranks and transports
are ready, before dependent execution, with all ranks agreeing on producer order
and binding schema. Each producer has a separate contiguous `int32[1]` status
buffer initialized by the executor to `-1`; the graph writes `0` after
publishing its outputs, and any nonzero terminal status fails startup. CUDA
failures and deadlines retain the standard coordinated drain rules.

Tuning graphs implement measurement and selection while native execution treats
their outputs as opaque values that remain fixed during serving. Core graph
selection retains referenced producers and their executable resources and prunes
unused producers. Tuning storage remains owned through execution drain.

## Persistent worker graphs

`Execution.persistent_workers` (`PersistentWorker`, field 8 in
`proto/runtime_core.proto`) optionally declares a dedicated graph running
concurrently with serving graphs on a spatially partitioned CUDA Green Context.
Helios accepts at most one entry on single-rank cores; cores declaring multiple
entries, multi-rank cores, and multi-host cluster cores declaring a persistent
worker fail validation before execution.

Each entry specifies a positive `worker_sm_count`, a dedicated `graph` name
disjoint from all serving and startup tuning graphs, a 4-byte-aligned in-bounds
32-bit `stop_flag` `Reference` in a fixed `Memory::MappedHost` allocation, and
optional `metrics` / `metrics_count` (when `metrics_count > 0`, an
8-byte-aligned in-bounds range of `metrics_count * 8` bytes in fixed
`Memory::MappedHost`; when `metrics_count == 0`, `metrics` must be absent).
Helios reads `metrics` atomically from host memory without GPU synchronization
and drains active telemetry readers before unmapping allocations on teardown.

`NativeResources` retains the device's primary CUDA context whenever a core
declares a persistent worker or GPU prefix-cache compression is enabled. It
partitions SMs via `cuDevSmResourceSplit`—or `cuDevSmResourceSplitByCount` on
CUDA 13.0 drivers that do not export `cuDevSmResourceSplit`, placing compute in
`result[0]` and splitting three-way remainders through a temporary green
context—into disjoint green contexts: 2-way `(worker, compute)` for
persistent-worker cores without GPU compression, 2-way `(codec, compute)` for
non-worker cores with GPU compression, or 3-way `(worker, codec, compute)` when
both are enabled. `cuDevSmResourceSplit` rounds the worker group up to the
device's co-scheduled SM alignment and assigns remaining co-scheduled SMs to an
explicit structured compute group. Before reserving virtual addresses for a
partitioned load, Helios resolves the maximum `min_compute_sms` and
`max_cluster_size` across non-worker graphs. For each graph with zero
`max_cluster_size`, it scans recorded regular cluster dimensions (attribute 4).
Structured partitions must also satisfy the required co-scheduled alignment;
both bounds and per-node cluster dimensions are also enforced against the
physical device's SM count when no green context partition is active.

Helios applies recorded CUDA context limits and cache configuration to the
primary context and every active green context. Modules load on the primary
context; each graph is instantiated and uploaded using its partition's context
and stream. On a count-based compute partition a regular cluster wider than
the reported alignment requires sufficient potential width and positive active
residency. Cooperative clustered kernels require enough active clusters for
the final grid even within alignment. Required occupancy queries fail closed;
only invalid context (201) or invalid handle (400) on the compute stream permits
one null-stream retry in the same context. If setting a kernel-node attribute
or instantiating a partitioned graph rejects the cluster size (912), the loader
reports the graph and partition geometry.

Cooperative capacity is `blocks_per_sm * available_sms`, limited further to
`active_clusters * regular_cluster_size` for clustered cooperative nodes on a
count-based compute partition. `FIXED` rejects oversized grids rather than
changing them. `CLAMP_LARGEST_AXIS` and `UNSPECIFIED` may reduce only the
largest axis; on the count-based clustered path its reduced extent must fit a
positive multiple of the preferred (if effective) or regular cluster dimension.
These checks finish before any persistent worker starts. Serving and copy
streams open on the compute green context via
`cuCtxFromGreenCtx`, GPU KV-codec streams open on the codec green context, and
the worker graph launches once on a dedicated non-blocking stream inside the
worker green context after startup tuning finishes
(`GraphExecutor::finish_startup` or `NativeResources::start_persistent_worker`).
Launch is idempotent and zeroes `stop_flag` with release semantics before
`cuGraphLaunch`.

During shutdown, `GraphExecutor::close` drains compute and copy streams first,
writes `1u32` (release) to `stop_flag`, and polls `cuStreamQuery` on the worker
stream against a bounded timeout with CUDA context save/restore before releasing
pinned host buffers (`cuMemFreeHost`) and execution streams. Timeout or a CUDA
driver error returns `ExecutionError::Drain` and sets
`WorkerState::FailedDrain`. Teardown stops any running worker, synchronizes the
primary context, destroys worker and compute streams only after context
synchronization succeeds, destroys executables, modules, and mappings, and
destroys all green contexts before releasing virtual-address reservations and
the primary context. On failed drain, driver and GPU resources remain retained
until process exit.

Ignition exports `stop_flag` as an allocation-relative `Reference` in fixed
`Memory::MappedHost` and retains both `stop_flag` and any non-numeric
descriptor-referenced `Memory::MappedHost` allocations during reachability
pruning. In-process Python execution (`GraphExecutor`,
`serve_tensor_parallel_rank`, and `Server`) rejects persistent-worker manifests;
persistent workers run only through exported cores served by `flare run`.

## Asynchronous extent transfers

`Execution.async_transfers` (`AsyncTransfer`, field 9 in
`proto/runtime_core.proto`) pairs with runtime-sized `Capacity::DEVICE_POOL`
allocations and authenticated `RankBody.external_extents` tables (field 18 of
`RankBody`) to connect captured graphs to a stateless, domain-agnostic host
transfer worker. The worker copies aligned read-only extents from core storage
(`O_DIRECT` + `io_uring` on Linux, `pread` elsewhere) through an optional
runtime-sized pinned `HOST_POOL` and dedicated non-blocking CUDA Copy Engine
streams into and out of `DEVICE_POOL`.

Each channel declares a rank-unique nonempty `name`, a fixed-VA
`Capacity::DEVICE_POOL` `device_pool`, a power-of-two `alignment >= 4096`, an
optional `max_host_pool_bytes` ceiling (`0` disables `HOST_POOL`), and a
64-byte-aligned `control` `Reference` (`control_bytes`) in fixed
`Memory::MappedHost`. The control region holds a 256-byte `ControlHeader` (four
cache lines: startup geometry, producer doorbells `cmd_tail`/`active_epoch`,
consumer progress `cmd_head`/`worker_state`/`last_error`, and lock-free
telemetry counters), a power-of-two ring of 64-byte `TransferCommand` slots
(`ring_capacity` in `[16, 4096]`), and `completion_slots` 64-bit host completion
words. Optional `device_completions` names an 8-byte-aligned `Memory::Device`
range of `completion_slots` 64-bit words written in stream order after Copy
Engine DMA by `cuStreamWriteValue64_v2` (when
`CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 122` is supported), using
`cuStreamWaitEvent` whenever different Copy Engine streams reuse a slot. Both
host completion mirrors (via atomic `fetch_max`) and `device_completions` (by
skipping writes smaller than the highest value already queued for that slot)
enforce per-slot lifetime monotonic non-regression so preempted transfers and
deferred mirrors cannot regress reused slots and bit-63 fault sentinels stay
sticky.

Supported command opcodes are:

- `DISK_TO_HOST` (`1`), `HOST_TO_DEV` (`2`), and `DISK_TO_DEV` (`3`, accepting a
  caller host offset or sentinel `u64::MAX` for internal pinned bounce staging
  when `host_pool_bytes == 0`),
- `CANCEL_EPOCH` (`4`),
- `DEV_TO_HOST` (`5`, copying from `DEVICE_POOL` to `HOST_POOL` on a dedicated
  D2H Copy Engine stream).

Priorities `DEMAND` (`0`), `PREFETCH` (`1`), and `WARM` (`2`) feed a
preemptible host queue with bounded background I/O, DMA depth, and aggregate
background bounce-slot residency across in-flight I/O, queued stage-2 DMA, and
in-flight DMA (reserving bounce capacity for `DEMAND` fused reads, while
non-bounce reads bypass bounce-blocked entries in the same priority queue).
`CANCEL_EPOCH` and `ControlHeader.active_epoch` drop queued non-demand commands
from older epochs while preserving `DEMAND`. Caller `signal_value` cookies
occupy the low 63 bits (`(signal_value & (1 << 63)) == 0`); bit 63
(`COMPLETION_ERROR_BIT`) is reserved for fault sentinels
(`COMPLETION_ERROR_BIT | error_code`) emitted on `IoFailure`, `CudaFailure`,
or `RingOverrun`. GPU consumers polling completion words must check bit 63
(`COMPLETION_ERROR_BIT`) to reject faulted completion words on-device rather
than treating them as satisfied sequence numbers. Any runtime `IoFailure`,
`CudaFailure`, or `RingOverrun` latches a fatal channel error, broadcasts the
fault sentinel across all completion slots, fail-stops the channel out of
`Running` into bounded hardware drain (unblocking GPU waiters and preventing
reuse of faulted completion slots), and causes the serving runtime and
per-rank graph executors (including multi-host peer ranks and startup tuning
graphs) to fail active requests before publishing step completions. Malformed
commands fail validation and increment `rejected_cmds` without stopping the
channel.

Each channel allows up to 16 in-flight storage reads and 16 in-flight H2D
transfers, with at most 4 background operations of each kind, plus 2 in-flight
D2H transfers. Linux uses a 128-entry `io_uring` submission ring per channel.
The worker reserves 18 CUDA events so that every in-flight transfer can use
its own event even when a batch falls back to individual copies.

While the channel's CUDA context is current, the worker queries
`cuStreamGetGreenCtx` on the H2D stream immediately after creation. Only a
successful query returning a null Green Context handle permits batching.
Green Context streams, missing entry points and query failures use individual
copies. R580 drivers can fault inside `cuMemcpyBatchAsync_v2` when copying
from a mapped host alias into a `cuMemMap` VMM range on a Green Context stream.

When batching is available, the worker coalesces consecutive eligible H2D
transfers of the same priority with pairwise disjoint `DEVICE_POOL` destinations
into one stream-ordered `cuMemcpyBatchAsync_v2` call behind one CUDA event.
The CUDA wrapper limits batches to 16 MiB and 4096 entries. The channel's
in-flight limit further restricts each batch to at most 16 commands. Every
coalesced command keeps its own completion slot, signal cookie, byte telemetry,
and fault reporting. Coalescing stops at the first DMA with a different
priority, an overlapping destination, or a size that would exceed the batch
limits; that DMA is submitted after the batch on the same stream, preserving
FIFO overwrite order. Batched sources use the device alias that
`cuMemHostGetDevicePointer` returns for the pinned pool. A group containing a
source without a device alias, a group of one DMA, and a batch whose submission
fails are issued as individual `cuMemcpyHtoDAsync_v2` copies with one event
each.

Startup waits for every channel worker to bind its CUDA context, initialize its
I/O backend, create its Copy Engine streams and event pool, and publish
`ControlHeader.worker_state = Running` before running `Execution.tuning_graphs`,
so startup tuning kernels observe populated `device_pool_bytes` and
`host_pool_bytes` on a live channel. Cores combining `async_transfers` with
graphs containing Copy Engine `Memory::Peer` copy nodes are rejected at load
time because in-graph demand waits cannot serialize behind `CopyEngineGate`
without deadlocking the Copy Engine. Teardown drains serving streams, cancels
queued background work, drains in-flight storage I/O (bounded by a kernel
timespec on `io_uring`) and all Copy Engine streams within a bounded timeout,
invalidates mapped-host telemetry before unmapping, and transitions unconfirmed
drains to `FailedDrain` while retaining pinned host memory, storage handles, and
CUDA handles until process exit.

Helios implements no model-specific routing, eviction, prefetch policy, or cache
directory layout inside `AsyncTransfer`; captured graphs own all slot mapping
and policy state. In-process Python execution rejects `async_transfers`
manifests; channels run only through exported cores served by `flare run`.

## Asynchronous mid-graph grammar delivery

`Execution.grammar_delivery` (`GrammarDelivery`, field 10 in
`proto/runtime_core.proto`) paired with `ExecutionGraph.grammar_delivery`
(field 17) connects captured sampling graphs to a dedicated host grammar worker
(`flare-grammar`) so conditional vocabulary bitmasks for speculative draft
prefixes are computed on the CPU while target layers execute on the GPU. Cores omitting `Execution.grammar_delivery` retain synchronous host-uploaded
grammar masks without modification; because reasoning spans in
grammar-constrained requests also execute under synchronous width-1 masking on
those cores (with 1 step in flight), re-exporting with
`Execution.grammar_delivery` is required to recover speculative decode width
across reasoning and answer spans.

Each rank's `GrammarDelivery` descriptor names:

- `mailbox_buffer` (field 1): a fixed `Memory::MappedHost` `int64` allocation
  holding `4 + request_capacity * (6 + 2 * commit_token_capacity) + 1` words:
  a 4-word header (`lane_count`, `packed_rows`, `submission_sequence`,
  `reserved`), `request_capacity` per-lane records (6 header words
  `[slot, generation, row_offset, row_count, last_commit_seq, last_emitted_count]`
  followed by `commit_token_capacity` depth-1 committed token IDs and
  `commit_token_capacity` speculative draft token IDs), and a trailing
  release-published sequence flag word.
- `row_mask_index_buffer` (field 2): device `int32[max_packed_rows]` mapping
  each packed target row to its compact mask row (`0..max_packed_rows - 1`) or
  `-1` when unconstrained.
- `masks_buffer` (field 3): device `int32[max_packed_rows, mask_words]` storing
  packed 32-bit little-bit-order vocabulary masks. `Execution.grammar_delivery`
  is supported only on single-rank cores; multi-rank single-host and multi-host
  topologies are rejected at load time.
- `ready_event` (field 4): a named external CUDA event awaited inside each
  participating graph before logit masking (`ignition/components/grammar_delivery.py`).
- `max_packed_rows` (field 5, `>= 1`), `mask_words` (field 6, `>= 1`),
  `commit_token_capacity` (field 7, `>= max(1, completion_token_capacity)`),
  and optional `readiness_interval` (field 8, zero-based interval index in
  `readiness_timestamps`).

Only text-forward graphs whose `sampling_rows()` do not exceed
`max_packed_rows` may set `ExecutionGraph.grammar_delivery = true`. On each
submission, the executor queues a frame-parity staging transfer (`STAGING_FRAMES
= 2`) on a dedicated non-blocking grammar transfer stream and records
`ready_event` before launching the graph on the compute stream. Steps with zero
active asynchronous-grammar lanes take an immediate host-staged fast path that
copies an all-`-1` index vector without waking the grammar worker. When at
least one constrained lane is active, the captured graph writes active lane
descriptors, depth-1 committed tokens (for two-frame pipelined commit
carryover), and draft proposals into `mailbox_buffer` right after proposal
generation and before target layers run. The `flare-grammar` worker advances
each constrained lane's parser through any unapplied committed tokens,
evaluates conditional bitmasks across its candidate prefix in parallel across
lanes, aliases unreachable rows behind an invalid draft to the last reachable
row's mask, isolates per-lane parser failures into all-zero fail-closed masks
(triggering GPU `INVALID_DISTRIBUTION` on that lane alone), copies only active
compact rows to device, and releases the mapped 32-bit stream-wait flag so
`ready_event` fires before logit masking. Shutdown and cancellation release
pending waits cleanly and drain the grammar transfer stream before unmapping
pinned storage.

## Serving graph transport

`Execution.completion_token_capacity` (uint32) resolves `0` or omission to `8`;
a positive value sets token capacity `T` uniformly across all ranks. Completion
records carry `16` metadata fields plus `T` token fields; generation logprobs
use `T` positions and optional survival outputs use `T - 1` positions.
`proposal_confidence` is contiguous `float32` storage of shape
`[2, request_capacity, draft_capacity]` indexed by completion frame, submission
row (`request_capacity = Execution.max_active.next_power_of_two()`), and draft
depth `1..=T - 1`, covering every graph's `confidence_width`; cores with `T = 1`
omit these zero-depth outputs. Graph verification widths cannot exceed `T`.
Continuation-state geometry is independent of `T`.

Supported buffer dtypes are `bool`, `uint8`, `float8_e4m3fn`, `int32`, `int64`,
`float32`, `float16`, and `bfloat16`. Shapes are nonempty with positive
extents, `nbytes` equals contiguous element count times dtype size, device
addresses and host offsets are dtype-aligned, names are nonempty and unique,
graph handles are nonzero and unique, and registered device spans do not
overlap. Captured weights and scratch need not appear in this I/O manifest but
must remain in the resource owner.

Graph kinds are `init`, `restore`, `snapshot`, `prefill`, `terminal_prefill`,
`scored_prefill`, `decode`, `speculative`, `mixed`, `resume`, `vision`,
`audio_encode`, `diffusion_encode`, `diffusion_denoise`, and `diffusion_decode`:

- `decode`, `speculative`, `resume`, and state-maintenance graphs enumerate
  available batch capacities directly from the manifest in `1..=request_slots`
  (at most 64); `decode` processes one token per lane.
- `speculative` executes complete proposal, optional confidence/allocation,
  verification, and commit, declaring explicit extents `B` (`batch_capacity`),
  `D` (`draft_tokens`), `W` (`token_capacity` / `verify_tokens` in `1..=T`), and
  `P` (`packed_token_capacity` in `B..=B * W`). Omitted or zero
  `packed_token_capacity` resolves to `B * W` during core decoding;
  `ExecutionManifest::validate` requires the resolved value. Width-one
  speculative graphs set `D = 0` and preserve draft context. No standalone
  proposal, verification, or packed-speculative kind exists.
- `mixed` uses `batch_capacity` in `2..=request_slots`, `W` in `1..=T`,
  `prefill_capacity` as a positive multiple of `64`, and binds `int32[1]`
  `prefill_row`; every other kind sets `prefill_capacity` to `0`.
- `prefill` and `terminal_prefill` may optionally declare packed multi-request
  execution (`2 <= B <= request_slots`, `1 <= W <= P`, `draft_tokens == 0`,
  64-aligned `max(64, B) <= P <= B * W`, `P <= prefill_chunk_size`);
  single-request `prefill`, `terminal_prefill`, and `scored_prefill` use
  `batch_capacity = 1`, `packed_token_capacity = 0`, and token capacities `1`,
  `16`, or a positive multiple of `64`.
- `vision` uses `batch_capacity = 1` and positive patch capacities listed in
  increasing order in `vision.patch_capacities`, each a multiple of
  `patches_per_feature`.
- `audio_encode` uses `batch_capacity = 1` and `token_capacity = 1`, encoding
  one reference-audio input into a prepared speaker-embedding feature slot.
- `diffusion_encode`, `diffusion_denoise`, and `diffusion_decode` use
  `batch_capacity` in `1..=request_slots` (at most 64), `speculation_enabled`
  disabled or absent, and positive `token_capacity` (prompt token capacity for
  `diffusion_encode`; latent `patch_tokens` for `diffusion_denoise` and
  `diffusion_decode`).

Any `ExecutionGraph` may declare bulk host readbacks in
`ExecutionGraph.output_bindings` (`repeated OutputReadback`, field 16:
`buffer_name`, `rank_zero_only`). Each named buffer must be a registered
contiguous device buffer distinct from reserved transport buffers and graph
inputs, with `shape[0] == batch_capacity` and `nbytes` divisible by
`batch_capacity`. Participating ranks copy the buffer to a preallocated pinned
host staging buffer after `frame.produced` and return each copy in
`FrameCompletion.outputs` (`Vec<BufferReadback>`, one entry per declared
binding in declaration order); non-zero ranks skip copies marked
`rank_zero_only = true`. Because bulk readback buffers are single-buffered on
device, any graph with non-empty `output_bindings` drains in-flight frames
before launch and blocks subsequent frames until its transfer completes.

When a graph declares a `VIDEO_NV12_U8` output in `ModelContract`,
`ExecutionManifest::bind_video_outputs` records a `VideoOutputBinding` in
`ExecutionManifest.video_outputs` (`graph_index`, `buffer_name`, `width`,
`height`, `frames`, `fps`). Every `VIDEO_NV12_U8` output must appear in that
graph's `output_bindings` with `rank_zero_only = true` so the graph still
drains before and after launch while excluding non-zero ranks. On rank zero,
`GraphExecutor` skips pinned-host `output_readback` allocation and D2H copy
for buffers listed in `video_outputs` (and `max_output_readback_bytes` excludes
them), probes NVENC H.264/NV12 support at startup, and encodes directly from
device VRAM into `FrameCompletion.video_outputs` (`Vec<EncodedVideoOutput>`)
during `poll()` before releasing the frame slot. If NVENC returns an unconfirmed
drain (`!error.is_drained()`), the executor is poisoned and `close()` reports
`Shutdown { drained: false, .. }` while retaining `NvencLibrary` and CUDA
resources until process exit.

When a non-diffusion graph declares a standalone `AUDIO_PCM_F32` output in
`ModelContract` (without a co-declared `VIDEO_NV12_U8` output) and lists that
buffer in its execution `output_bindings`, `ExecutionManifest::bind_audio_outputs`
records its `graph_index` in `ExecutionManifest.audio_output_graphs`. Callers
constructing an executor from a `ModelContract` invoke `bind_audio_outputs`
before execution so transport completion decoding accepts non-negative
`output_samples` in completion record field 7 for active lanes (`status` `1` or
`2`) on those graphs (`ExecutionManifest::allows_audio_output_samples`) while
continuing to reject nonzero field 7 on all other graphs and on inactive or
error lanes.

On a multi-rank deployment (`world_size > 1`), a binding with
`rank_zero_only = false` is copied on every rank, and rank zero verifies the
copies against each other before publishing the frame. `ThreadedExecutor`
receives each peer's copies in its completion reply and checks exact dtype,
shape, and byte equality. `TensorParallelExecutor` appends a compact
`(nbytes, 32-byte Blake2b-256 digest)` entry (40 bytes per all-rank binding,
preceded by an 8-byte count word when non-empty) to the peer's `COMPLETE`
control packet, taking names, dtypes, and shapes from rank zero's manifest
(which every rank's `HELLO` layout must match for bindings and flags), and
verifies each peer's `(nbytes, digest)` against rank zero's copy. A missing,
extra, or differing copy fails that frame and poisons the executor, and
nothing is published for it. The published `FrameCompletion.outputs` holds rank
zero's copies. `OutputReadback` declares no shard layout, so ranks that hold
different bytes for one binding violate the contract: distinct per-rank shards
cannot be assembled into one output, and such a buffer must declare
`rank_zero_only = true`. The `COMPLETE` packet (completion records plus the
all-rank output digest trailer) must fit the 64 MiB control packet limit,
which is validated at executor startup before any CUDA work on rank zero and on
each peer; raw output buffers themselves are not shipped over the control
socket and are not bounded by the 64 MiB packet limit.

`request_slots` equals `max_active.next_power_of_two()`; runtime admission may
use a smaller `SchedulerLimits.max_active` while transport buffers retain their
captured strides and completion-frame extent. Continuation storage partitions
row `0` (null), execution rows sized by selected concurrency and verification
width, and prefix-cache snapshots independently of transport slot indices. Every
graph uses `sampling_mode = "general"` (positive normal FP32 temperature);
unsupported mode strings fail manifest parsing before CUDA initialization.

Two inputs are reserved and required in every serving graph's bindings, while
`completion_records` is an output that cannot appear in input bindings:

| Buffer | Dtype | Shape | Writer |
|---|---|---|---|
| `frame_index` | int32 | `[1]` | Native executor |
| `submission_sequence` | int64 | `[1]` | Native executor |
| `completion_records` | int64 | `[2,capacity,16+T]` | Captured graph finalizer |

Each buffer has one fixed host offset shared across all graphs that bind it,
with non-overlapping host spans. Commands may upload any aligned subrange of
non-reserved bindings; omitted bytes preserve resident device values. The native
executor always writes `frame_index` and a positive, monotonic
`submission_sequence`.

Optional logprob reporting binds `logprob_requested: int32[C]`,
`logprob_token_ids: int32[C,128]`, and `logprob_token_id_counts: int32[C]` on
sampling graphs alongside output `completion_logprobs: int32[2,C,T,258]` (or
last extent `42` without explicit-ID inputs), and binds
`prompt_target_tokens: int32[N]` with output `prompt_logprobs: int32[2,N,43]` on
`scored_prefill` graphs. See [the logprob contract](../docs/logprobs-design.md)
for pitched readback, staging geometry, and wire costs.

Optional output `readiness_timestamps` (`int64[2,3*N]`, `1 <= N <= 64`) records
three GPU timestamps per readiness interval in each frame: before the external
readiness wait, after readiness, and after any prepared post-wait reduction
(or identically equal to the post-wait timestamp for intervals with no
reduction, such as `Execution.grammar_delivery.readiness_interval`). Graphs
consuming an interval write its triple for their frame; other graphs leave it
untouched, and the executor retains readback through the transfer fence. For
embedding-table intervals, the duration estimator takes the minimum
readiness-through-reduction span and minimum reduction-only span separately per
table across ranks and subtracts them to estimate delivery delay exposed after
the last rank arrives while retaining the reduction's own cost—using local
durations without cross-device clock alignment. Differences in rank reduction
completion instants remain measurement error; reported CUDA intervals and
service charges retain all elapsed time. For a grammar-delivery interval, Helios merges the maximum wait span across
ranks, reports it through `flare_grammar_readiness_wait_nanoseconds_total`, and
includes it in `ReadinessIntervals::wait_ns()` subtracted from the duration
estimator while retaining all elapsed time in reported CUDA intervals and
service charges. Cores without this output estimate costs from raw replay
intervals.

Each completion lane begins with eight signed 64-bit fields: (0) positive
request generation (`<= INT64_MAX`), (1) submission sequence, (2) consumed-token
count, (3) generated-token count, (4) sampled token ID or `-1`, (5) status (`0`
inactive, `1` running, `2` finished, `3` error), (6) error code (`0` on
success), and (7) `output_samples` for active lanes (`status` `1` or `2`) on
non-diffusion graphs declaring a standalone `AUDIO_PCM_F32` output without
`VIDEO_NV12_U8` (recorded in `ExecutionManifest.audio_output_graphs`, in
`0..=max_samples_per_step`), or `0` on all other graphs and inactive/error
lanes. Indices `8` through `15 + T` carry:

| Index | Meaning |
|---|---|
| 8 | Emitted token count, `0` through verification width |
| 9 | Offered draft count, `0` through width minus one |
| 10 | Accepted drafts within the emitted prefix |
| 11 | Bitmask of offered drafts supplied by copying (bit 0 = first draft; low 63 bits) |
| 12 | Reserved field; every prepared model contract requires `-1` |
| 13 | Committed draft-cache length, `max(consumed_tokens - lag_tokens, 0)` for declared cursor; `-1` without a draft cache |
| 14 | Reserved, `0` |
| 15 | Verification width, `1` through `T` |
| 16 through 15+T | Emitted token IDs in order, unused entries `-1` |

The scalar token (field 4) equals the last vector token or `-1` when empty.
Accepted drafts equal `emitted_count - 1` or `emitted_count` (when EOS or output
budget clips inside the accepted draft prefix) and never exceed offered drafts.
Ordinary sampling emits at most one token with width `1`; maintenance and
non-sampling prefill emit zero tokens. The executor validates vector bounds,
padding, epochs, and transport-reserved fields before delivery, and the model
contract validates field 12 before advancing request state. Speculative
completions require a token vector with field 15 equal to the graph's
`token_capacity` and consumed-token delta equal to `emitted_count`.

Optional `completion_speculative_survival` (`float32[2,capacity,T-1]`, output
only) records the cumulative product of `min(1, p(token)/q(token))` through each
draft-prefix depth using the stochastic verification distributions. Observed
values must be finite, in `[0, 1]`, and nonincreasing; unobserved suffixes,
inactive/error slots, and prefill rows in mixed graphs hold `-1`. Termination
inside an accepted prefix censors later positions. Transport reads this output
for speculative and mixed graphs with `W > 1` on the completion stream; every
rank validates values, rank zero feeds scheduling without additional
collectives, and absent buffers fall back to binary feedback. These values
influence future scheduling only, never sampling or acceptance.

Lane index equals physical request slot; captured finalizers scatter packed rows
and mark unused lanes inactive. Active lanes carry the submitted sequence and
request generation; finished requests suppress further mutation. Maintenance,
`vision`, and `audio_encode` require an active completion for every submitted
live lane.

The executor allocates two pinned input frames and two pinned completion frames
over a model stream and a copy stream synchronized by production and completion
events. A frame stays occupied until its transfer finishes and its completion is
consumed. `decode`, complete `speculative`, `diffusion_denoise` (when it
declares no `output_bindings`), and non-terminal `prefill` can occupy both
frames. Non-terminal `prefill` requires an empty window and blocks following
work until completion while a decoder, resuming request, or terminal cleanup
has a positive age price. This lets the scheduler compare prompt progress with
observed decode service after every chunk. Checkpoint capture, prompt logprobs,
and prompt or prefill-limit boundaries also require completion feedback.
`terminal_prefill` and sampling `prefill` tail chunks block following steps
until completion (`blocks_following = true`) but may chain behind an in-flight
non-feedback `prefill` frame on single-rank `GraphExecutor`, same-process
`ThreadedExecutor`, and multi-process `TensorParallelExecutor` when no
age-priced stream, synchronous grammar constraint, prompt-logprobs barrier,
already-armed checkpoint capture, completion input, or probe is active. A stale
prefill cost alone does not force a drain. The state-lifecycle graphs `init`,
`restore`, `resume`, and `snapshot` also block following steps until completion
and may chain on the same executors behind one non-blocking `decode`,
`speculative`, or `prefill` frame on disjoint request slots. Chaining requires
a fresh state step cost, no completion inputs, no probe, and no synchronous
grammar constraint on the state step's lanes. `scored_prefill`, `mixed`, `vision`,
`audio_encode`, `diffusion_encode`, `diffusion_decode`, any graph with non-empty
`output_bindings`, and state-lifecycle graphs that cannot chain drain the
window before replay. Synchronous host-uploaded device grammar enforcement
requires an empty window, whereas asynchronous mid-graph grammar delivery
(`Execution.grammar_delivery`) and host string or token-sequence stops keep
two-frame pipelining active on participating graphs. Scheduler dependencies
also serialize host-fed pending tokens, committed cursors, history inputs,
timing probes requiring isolated measurement, and phase transitions.

`ExecutionGraph.estimated_duration_ns` uses `0` for indeterminate duration
(Ignition leaves it `0`; Helios learns and refreshes costs as specified in
[duration estimates](../docs/scheduling-runtime-design.md#duration-estimates)).
Preallocated CUDA timing events wrap each captured graph:
`FrameCompletion.timing.gpu_ns` records local GPU execution excluding uploads
and completion transfer, `timing.wall_ns` spans host dispatch through all-rank
completion observation, and `timing.queued` flags submissions dispatched with
another frame outstanding (queued host intervals must not be summed as GPU busy
time). Heliopause's `ExecutionCompletion` exposes `gpu_ns`, `wall_ns`, and
`queued`. Submission sequences define the completion fence; resource retirement
and shutdown wait for confirmed drain, retaining owners until process exit if
drain is unconfirmed.

## KV page migration

Three `ExecutionManifest` fields describe a rank's prefix-cache storage and
copy-engine coordination for two-tier KV page migration. The native runtime
fills them when it builds the rank manifests; none is part of the core wire
format:

- `cache` holds the rank's `CacheGeometry`: page capacity and the base address
  and per-page unit size of each KV plane. A page pair `(source, destination)`
  addresses the same page offset in every plane.
- `shared_host_kv` is present when replicated KV planes share one physical
  host-VMM allocation across local ranks. Local rank zero maps the shared
  ranges read-write; every peer maps them read-only and sets
  `is_writer_rank = false`. `shared_byte_ranges` lists, per plane in `cache`
  order, the sorted, non-overlapping byte ranges backed by shared handles. A peer
  rank skips every copy byte whose destination falls in one of its shared
  ranges, splitting a page copy that straddles a range boundary, because local
  rank zero writes identical bytes into the same physical memory.
- `copy_gate` is the `CopyEngineGate` shared by a host's ranks, present when
  graphs contain peer copy nodes or several local ranks without all-NVLink
  connectivity launch peer-access graphs. Peer-copy graphs, host offload, and KV
  migration copies take leases from it so their copy-engine traffic is
  ordered. When it is absent, a rank uses the gate of its offload binding;
  without either, migration copies run ungated.

`GraphExecutor::start_kv_migration` accepts a batch only when the fence it
names has completed on the rank, every plane's byte extent fits in the address
space, every index is in range, no pair copies a page onto itself, and no
destination repeats. It splits the batch into copies of at most 8 MiB and
`BATCH_ENTRIES` descriptors, submits them to a
`KvMigrationWorker` thread on the rank's lowest-priority stream, and allows one
batch in flight per rank. Each copy takes a `CopyEngineGate` lease at the
batch's priority when a gate exists. A copy that fails without confirming drain
of the copy stream poisons the gate before releasing its lease, and the rank
stops submitting graphs while its submitted frames still drain.

## Native runtime core

Payload cores (`__metadata__.format = "flare-payload"`) and legacy
logical-resource cores (`"flare"` or `"flare-snapshot"`) are specified in
[the core format design](../docs/core-format-design.md) and
[runtime cores](../docs/runtime-core-design.md). Legacy primary files hold two
1-D `U8` tensors—`flare.payload` (resources and padding, aligned to 4 KiB after a
header capped at 64 KiB) followed by `flare.metadata` (the signed
`ProtectedIndex`, capped at 128 MiB)—and an optional `flare.layout` tensor
naming companion files.

Native manifests with offloaded Engram tables use a shared host reader,
rank-local readiness events, and two pinned payload frames with ready flags per
table. Single-plane `BF16` tables store raw `embedding_width * 2`-byte rows with
no scale plane (`scales` absent, `scale_buffer` empty, `scale_block == 0`,
`global_scale == 0`). Single-plane `FP8_E4M3_GLOBAL` tables store raw
`embedding_width`-byte FP8 E4M3 rows with no scale plane and a finite positive
`global_scale`. `EngramHash.Method.IDENTITY` tables use `heads = 1`, empty
`token_map` and hash arrays, `compressed_vocabulary == rows`, and GPU request
delivery (`request_buffer`) publishing one `int64` row ID per token in
`[0, stored_rows)` (partition-local when sharded) or `-1` for inactive slots;
out-of-range IDs fail gathering. Each rank queues its readiness wait, compact
H2D copies, and event record before launching the consumer; transfer `N + 1`
waits on the compute-stream start event following graph `N` to protect reusable
scratch, and a host frame is reused only after every participating rank
completes its consumer. Shutdown drains row-copy, model, and completion streams,
retaining owners on unconfirmed drain; the core memory budget counts both host
staging frames once per shared rank group.

An `EngramTable` using GPU `request_buffer` delivery may optionally declare
`prefetch_buffer` (field `16`, unique buffer name up to 64 bytes). Every rank
must back it with a contiguous stride-`[1]` 1-D `int64` `MappedHost` allocation,
8-byte aligned, with rank-uniform length `3 <= shape[0] <= max_tokens *
staged_heads + 2`. Its layout holds `cap = shape[0] - 2` opaque row IDs from the
buffer base, the active row count at `nbytes - 16` (`int64`), and the
release-published submission sequence at `nbytes - 8` (`int64`). The reader
snapshots the mailbox after observing the synchronous `request_buffer` sequence
and before signaling staging ready, charging the `cap * 8`-byte per-table warm
queue against the core's host memory budget. Cores without `prefetch_buffer`
serve unchanged without advisory warming.

Schemas live in `proto/runtime_core.proto` and `proto/core.proto`; `prost-build`
generates Rust bindings when building with `runtime-core` (requiring `protoc`).
Regenerate `ignition/preparation/runtime_core_pb2.py` with `protoc` v36.2 so
its Python runtime check matches the `protobuf` minimum of 7.36.2 in
`pyproject.toml`:

```sh
protoc --proto_path=helios/proto --python_out=ignition/preparation helios/proto/runtime_core.proto
```

Supported CUDA graph nodes are kernels, empty nodes, memset operations, named
external event waits, contiguous device-to-device copies, and batch memory
operations (`cuGraphAddBatchMemOpNode` / `cuGraphBatchMemOpNodeGetParams`,
node type 12); other node types and device-updatable kernels reject export.
`BatchMemOp` nodes require `flags == 0`, at least one entry, and opcodes
`1..=6` (`WAIT_VALUE_32`, `WRITE_VALUE_32`, `FLUSH_REMOTE_WRITES`,
`WAIT_VALUE_64`, `WRITE_VALUE_64`, `BARRIER`): value ops (`1|2|4|5`) require
an in-bounds 4- or 8-byte aligned target (`allocation.alignment`, `offset`, and
any recorded base address) with `value <= u32::MAX` for 32-bit ops (`1|2`),
wait flags `(flags & !(1 << 30)) <= 3`, and write flags `flags <= 1`;
`FLUSH_REMOTE_WRITES` (`3`) and `BARRIER` (`6`) forbid `address` and nonzero
`value`, with `flags == 0` for flush and `flags <= 1` for barrier.
