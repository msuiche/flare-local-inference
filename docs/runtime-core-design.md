# Runtime cores: the preparation boundary and native serving

Flare serves a prepared model from a runtime core containing everything a Rust
process needs to rebuild the model's CUDA graphs and storage without Python.
The [core format](core-format-design.md) defines packed `.safetensors` files
and directory cores (`model.safetensors` plus immutable payload companions);
the Flare model cache stores the directory form. Engine upgrades preserve
previously supported models without re-export: Execution ABI labels do not gate
loading, and declared operations and layouts are validated directly.

Preparation runs in Python with PyTorch, Transformers, and b12x. Serving
requires only the NVIDIA driver, the core, `flare`, and its system libraries
(C/C++ runtimes, plus `libibverbs.so.1` loaded lazily on aarch64 Linux only for
multi-host RoCE cores; libjpeg-turbo compiles statically through the
`turbojpeg` crate's `cmake` feature). Model semantics, scheduling, and prefix
caching are specified in [the model contract](../helios/model-contract.md),
[prepared-graph scheduling](scheduling-runtime-design.md), and
[the GPU prefix cache](gpu-prefix-cache.md); this document specifies how
prepared state crosses the export boundary and rebuilds in native serving.

## 1. Components

![Flare component relationships](images/component-architecture.png)

[AGENTS.md](../AGENTS.md) describes each repository crate and package.
Preparation knowledge, recipes, planning, checkpoint acquisition, compilation,
kernel optimization, and capture stay on the preparation host; prepared startup
tuning graphs may still select persistent runtime binding values from
precompiled candidates during native startup. Ignition passes graph handles,
allocation declarations, tensor-view metadata, and resource owners to
`flare_heliopause` (`ignition/preparation/runtime_core.py`), whose Rust
exporter in `heliopause/src/export/` serializes and publishes the core with the
GIL released. `ignition export` writes the core, closes the prepared model, and
exits; `flare run CORE` loads it in a separate Rust process. Dependency
direction is `flare -> Helios` and `heliopause -> Helios`; Helios has no
CPython or preparation-tool dependency, and Heliopause builds no executable.

### Distribution builds

Build public executables from the repository root:

```sh
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
```

This produces `flare-cli/target/release/flare` (`flare.exe` on Windows). The
release profile strips symbols while retaining Rust panic messages, source
locations, and unwinding behavior, using the stable toolchain without unstable
compiler flags. Publisher stamping via `python -m ignition.release` preserves
the embedded verification-profile section.

## 2. The preparation boundary

Ignition supplies captured graph handles, allocation and cache declarations,
tensor shapes/strides/numeric roles, compiler parameter signatures, frontend
metadata, checkpoint embedding ranges, generated tokenizer/template assets, and
resource owners, refusing export if any input is incomplete. Heliopause owns
CUPTI callbacks, graph introspection, pointer reachability, D2H transfers,
graph/core serialization, asset materialization, cubin debug stripping and
kernel pruning, hashing, compression, signing, conversion, rank payload
channels, and publication. Ordinary export retains each captured CUDA template,
an instantiated executable, and its external pool and kernel owners until
native CUDA work drains (retaining them on failed drain). The Python executable
is not stored in the core; Helios reconstructs and instantiates graphs at load.

**Storage and arena layout.** PyTorch's persistent device allocations come from
one virtual range reserved before model loading through a `MemPool` backed by
the Rust arena (`heliopause/src/allocator.rs`): 1 TiB per rank from
`0x0800_0000_0000` on Linux (48 GiB from `0x0c_0000_0000` on integrated SM 8.7)
or `0x0400_0000_0000` on Windows, backed on demand with `cuMemCreate` and
`cuMemMap` at allocation granularity. Cores reserve GiB-aligned enclosing
ranges covering retained allocations and declared dynamic-cache maxima,
omitting unused arena gaps. Ordinary preparation and capture use separate
PyTorch pools on that arena. Mapped host buffers (including n-gram mailboxes)
use fixed addresses from `0x0c00_0000_0000` (or `0x2000_0000_0000` when Linux
device ranges extend past `0x0c00_0000_0000`), with a disjoint 1 TiB host range
per rank (falling back to 8 GiB on constrained non-WDDM host-VMM devices, or up
to 1 TiB within `1 << bits` on narrow Windows WDDM adapters). Linux maps and
registers host pages when `HOST_REGISTER_SUPPORTED` and
`CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM` hold; Windows and other Linux devices
use host-backed CUDA VMM (`HOST_NUMA`), exposing the recorded address to both
CPU and GPU.

A CUPTI subscriber tracks driver allocations and clears records on context
destruction. Persistent external device allocations outside the arena are
grouped into complete VMM pages in granularity-aligned reservations (keeping
external spans wholly inside `request.inactive`, such as primed library scratch
pools, isolated across adjacent granule boundaries from neighbouring spans),
checked for serving-context ownership, and stored only across live byte spans
(page gaps are zero). On Linux integrated GPUs, preparation reserves the low address
window up to `CoreStorage.EXTERNAL_FLOOR` (256 GiB default; 36 GiB on
integrated GA10B / SM 8.7 with a 48 GiB device base and 48 GiB reservation,
leaving `[36 GiB, 40 GiB)` for external allocations and `[40 GiB, 48 GiB)` for
host VMM within Orin Nano's ~96.5 GiB and AGX Orin's 128 GiB VMM ceilings)
without physical backing. Export on integrated platforms rejects reachable
external device storage below that floor, where context mappings prevent replay.

**Reachability and pruning.** Export retains allocations reachable from graph
arguments, copy/memset/batch-mem-op endpoints, module globals, native execution
buffers, and declared peer storage, following pointer-bearing contents while
writing payloads. Checkpoint transfers record weak-owned numeric tensor spans; live
floating-point views add numeric spans (excluding integer aliases crossing
coverage boundaries and strided holes); native I/O buffers are numeric by
contract. Numeric spans and verified compiler-declared scalar arguments are
traversal leaves (retained when referenced, not scanned as addresses). Triton
parameter sizes are checked against the driver; kernels with integer-to-pointer
casts, inline assembly, or opaque calls, plus untyped structs, tensor maps,
globals, and non-numeric integer/byte storage, retain conservative address
scanning.

Temporary preparation PyTorch pools release free segments before forward
compilation. Within preparation pools (including retired pools with surviving
tensors), address candidates must fall within requested sizes; inactive blocks
and allocator rounding padding are cleared and excluded from payload reads and
address scanning. Before export reachability scanning, Ignition marks
`CoreStorage.warmup_pool()` and `CoreStorage.cublas_workspace_pool()` segments
disposable (`zero_ranges`) as cuBLAS scratch. The
private graph pool is excluded from that filter because its intermediates stay
live across replay after Python tensors drop.
Argument-relative 8-byte-aligned values inside the recorded address envelope
that match no active allocation emit a non-blocking per-rank stderr diagnostic
without retaining inactive storage. Omitted arena allocations remain virtually
reserved and physically unmapped so unexpected accesses fault. Recipes mark
disposable KV, scratch, workspaces, and intermediates before export; the graph
pool and unused allocator bytes are cleared (splitting merged disposable
`zero_ranges` at declared, prepared, and discovered external allocation
boundaries before issuing `cuMemsetD8_v2` so clears never span adjacent CUDA
allocations), while weights, rotary/pointer tables, and initialized metadata
persist.

**Contract and graph framing.** Payload format 2 and signed logical-resource
formats 4 and 6 carry typed `ServingContract` and `ModelContract` metadata
(`ModelIndex` field 4 is reserved; arbitrary Protobuf `Struct` metadata is
rejected). Execution ABI 6, model contract 3, and payload format 2 are
independent version domains; Helios loads contract versions 1–3. See
[the model contract](../helios/model-contract.md) for contract, sampling, and
frontend metadata, and [prefix-cache offload](prefix-cache-offload.md) plus
[`selene-manager/PROTOCOL.md#lossless-packet-format`](../selene-manager/PROTOCOL.md#lossless-packet-format)
for optional `CacheContract.codec_layout` (whose `gpu_module` loads lazily only
under `--lossless-kv-compression gpu`).

Graph bodies, cubins, globals, packed tensors, and frontend assets occupy
separate indexed payload spans. Each decoded graph body holds its declared
`Node` count followed by `Edge` count as little-endian `u32` lengths plus
Protobuf records (1 MiB record limit). An edge's data is the captured
`CUgraphEdgeData`; a programmatic dependent launch appears there as the
programmatic source port with the programmatic dependency type, because
`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` is a launch attribute
and not a kernel node attribute. Graph bodies are independent so
unselected graphs need not be read. Rust uses `prost-build`; Ignition uses
checked-in `protoc` Python bindings.

Each allocation's payload concatenates ordered, disjoint `data_spans` (empty
`filename`) without padding. Disposable ranges and zero-filled 64 KiB blocks
are elided; an all-zero allocation has empty `data_spans` and no payload, and
runtime-sized row/KV allocations store no payload. Helios zeroes omitted
regions and copies only stored spans.

Each preparation rank writes its resource file before final assembly leases
referenced payloads. In single-host TP export, the supervisor monitors peer
liveness while ranks close prepared models, release registered host buffers,
and acknowledge completion; rank zero then starts a 60-second deadline for Gloo
shutdown and peer exit before joining peers, releasing its host buffers, and
assembling the core. Offloaded Engram tables stream directly from checkpoint
ranges during rank export without materializing in host memory.

### Native export transfers and progress

`heliopause/src/export/` runs bulk I/O with the GIL released. CUDA downloads
and storage commits each use a two-slot 8 MiB pinned ring (32 MiB per
preparation rank). File transfer workers share bounded 8 MiB pools with 4 KiB
alignment padding and an unaligned-range scratch pool, budgeted by
`min(1 GiB, available_RAM / 16)` divided across preparation ranks after pinned
rings (each rank keeps at least one lazily allocated buffer). Capture frees its
storage pool and pinned rings before materializing frontend assets; publication
after model closure uses the full file-transfer budget.

Rank transfers borrow established control and fabric sockets exclusively,
retaining their Python owners until all native workers join (including error
and cancellation paths) and returning authenticated sequence counters for
Python to restore. Linux bulk I/O uses `O_DIRECT` + `io_uring` (Windows uses
unbuffered overlapped I/O) to bypass the page cache; unaligned ranges use
aligned scratch reads, and direct-I/O errors fail the export.

Publication verifies source bytes and cached objects before reuse. Engram
weight and scale planes resolve across up to eight workers largest-first,
stopping on first error and recording leases in declared table/shard order:
single-file planes share a process-wide read-ahead digest pool (bounded to 16
concurrent digests and 1 GiB of buffers), while multi-file planes stream-hash
through 4 MiB buffers. Cache publication checks up to eight payloads
concurrently while holding file handles and cache leases through staging-link
creation; object installation, staging links, and location records serialize.
`--no-weights` requires exact cached weight and tuned-weight payloads while
allowing updated executable and initial-state payloads. Temporary uncompressed
cubin/graph spans during rank assembly skip standalone digests and per-file
`fsync` because executable sealing compresses, hashes, and syncs each rank
archive before publication. Native stderr progress reports capture,
publication, and combination phases independently of Python; byte totals count
plaintext executable or source-occurrence bytes rather than physical disk I/O.

### Preparation metadata

`ignition export` records `PreparationManifest` (`ModelIndex.preparation` field
12 in staging; `DeploymentBody.preparation` field 10 in payload cores) with
provenance fields (`version`, `recipe`, `source_identity`,
`checkpoint_repository`, `checkpoint_revision`, `local_checkpoint`, canonical
`reproduction_args` free of host-local paths or secrets) and key-sorted
`PreparationParameter` entries carrying typed `PreparationValue` values and a
`PreparationParameterScope`:

- `DEPLOYMENT`: deployment-local options (capacities, compiler, transport,
  tuning, speculative shapes); ignored by combination and cached-weight reuse.
- `COMBINE`: shared semantics (`language_model_only`, `mla_compute_mode`,
  `speculation.vocabulary_parallel_sampling`) that must agree across combined
  deployments without constraining target-only weight reuse.
- `TARGET_WEIGHT`: target weight conversion/packing semantics (`online_mxfp8`,
  resolved `online_mxfp8_scope`, `expert_scale_compression`) that must agree
  for combination and cached-weight reuse.
- `DRAFT_WEIGHT`: draft weight semantics (`speculation.has_draft`, method,
  resolved body/head/Markov quantization) that must agree for combination and
  draft-bearing weight reuse; `--reuse-weights --no-mtp` omits draft-weight
  parameters.

Ignition resolves effective defaults and inheritance before export (including
explicit `online_mxfp8_scope = "all"` when omitted and DFlash2's inherited
`mxfp8` draft body quantization) so Rust checks generic scope equality. Packed
speculative preparation requires an explicit positive `speculation.graph_budget`.
Deprecated `RebuildManifest` (`ModelIndex.rebuild` 11 /
`DeploymentBody.rebuild` 6) projects into the equivalent scoped view for
compatibility with legacy exports; carrying both `preparation` and `rebuild` is
rejected.

After reachability pruning, retained recipe weight views serialize into
`BundleIndex.rebuild_weights` and then `RankBody`'s `PreparedWeightCatalog`
(stored inline or as a single zstd level-3 frame checked against decoded-size
bounds before single-catalog decompression); meta tensors, discarded storage,
and disposable scratch are marked unavailable. Designed, not implemented: a
recipe importer and core rebuild command consuming those catalogs. `flare
inspect` exposes `preparation` / `rebuild` (from the verified selected
deployment or bounded `--unverified` primary metadata) and per-rank
`rebuild_weights` (`version`, `tensors`, `unavailable`; `--all` includes full
`RebuildWeights` or `PreparedWeightCatalog` catalogs) for both logical-resource
and payload cores within the selected-rank metadata budget, failing loudly on
overflow (narrow with `--tensor-parallel` / `--rank`) or corrupt/conflicting
catalogs rather than reporting `null`. Helios ignores preparation and rebuild
metadata during loading and replay.

### Publisher authentication and executable access

Payload cores authenticate `CoreBody`, `DeploymentBody`, and `RankBody` with
Ed25519 under domain `flare-package-signature-v5` and parent digest commitments
([semantic records](core-format-design.md#semantic-records)). Legacy signed
logical-resource containers (`ProtectedIndex`, formats 4 and 6) carry three
shared Ed25519 groups plus one `RankProtection` per rank:

| Group | Authenticated contents | Payload checks |
|---|---|---|
| 1 | Model index without rank bundles, publisher namespace, source URL, development marker, recorded model license name/link, rank count, and SHA-256 commitments to groups 2–3 | Before publisher acceptance or CUDA initialization |
| 2 | Frontend asset spans and hashes | Before consumption |
| 3 | Shared embedding table ranges and SHA-256 (including padding) | With `flare run --verify-weights` |
| Rank *r* | Rank *r* bundle; cubin/graph spans, sizes, chunk hashes; module global spans/hashes; stored allocation and embedding partition ranges and SHA-256 (including padding) | Bundle before load; resources as for groups 2–3 |

Every signature for served ranks is mandatory; a host serving one rank of a
multi-host core verifies only the shared groups and its own rank. Missing,
overlapping, unclassified, or misclassified spans fail loading. The 128 MiB
limit applies to `flare.manifest`, each spilled `flare.body.<sha256>` record
(stored and decoded), and each reconstructed rank body; aggregate reconstructed
metadata across selected ranks is capped at 1 GiB and checked before
decompressing external bodies or compressed weight catalogs. For multi-host
agent core transfers and caching, see [Orbit](orbit.md) (controllers and agents
require matching `PROTOCOL_VERSION` 7 in `flare-cli/src/orbit/mod.rs`).

Payload format 2 and legacy format 6 (`flare-package-signature-v6`) encode each
cubin or graph as one zstd level-3 frame authenticated per 4 MiB compressed
chunk with an 8 MiB decoder window
([authentication and conversion](core-format-design.md#authentication-and-conversion)).
Legacy format 4 (`flare-package-signature-v4`) uses AES-256-GCM over up to
4 MiB plaintext chunks plus 16-byte tags, deriving the key from publisher key,
core ID, accepted namespace, and resource offset after checking signed
ciphertext hashes. All three domain-separator spellings are frozen.

Loading enforces a typed state machine: `CoreClaim::read` parses untrusted
signer claims; `VerifiedCore::open` authenticates signatures against supplied
profiles; `VerifiedCore::authorize` requires the acceptance string to equal the
signed publisher namespace exactly (and optionally hashes stored data),
yielding `AuthorizedCore`—the only type accepted by `NativeModel::load` and
`NativeResources::load`. Open core file descriptors stay pinned through
deferred frontend and embedding-table reads; core files must stay immutable
while loaded. Signatures authenticate bytes and do not sandbox GPU code.

Source builds embed an empty array in `helios/src/runtime_core/publishers.json`
and reserve an ELF `.flare_publishers` section stamped into distribution
binaries by:

```sh
.venv/bin/python -m ignition.release flare-cli/target/release/flare \
  --output /path/to/distribution/flare --publishers /private/publishers.json
```

Each profile declares `name`, `namespace`, `public_key` (32 bytes), and
optional `development`; conflicting attributes for one key are rejected. Online
`publisher.json` verification, key revocation, first-use acceptance, and
unattended `--dangerously-approve-key` / `--dangerously-accept-publisher` /
`flare trust revoke` rules are specified in [signing](signing.md) and
[CLI design](cli-design.md#signing-and-local-development).

## 3. Address rules

Kernel arguments replay verbatim, so rebuilt processes must reproduce recorded
addresses under three NVIDIA driver behaviors (characterized on driver
610.57.04):

- `cuMemAddressReserve` allocates out of its active 64 MiB block whenever a
  request fits, ignoring the requested address; fixed requests <= 64 MiB can
  move, whereas 128 MiB through 1 TiB requests are honored between 8 TiB and
  127 TiB. Cores therefore reserve GiB-aligned enclosing ranges and map
  allocations at recorded offsets inside them.
- On Linux, `NativeResources::load_prepared` and `NativeModel::load` /
  `NativeModel::load_agreeing` make a best-effort attempt to place one-page
  exterior `PROT_NONE` bookend guards (`va_guard.rs`, using
  `PROT_NONE | MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE`)
  immediately below and above each merged recorded fixed interval (device
  reservations page-aligned outward, and fixed `Memory::MappedHost` ranges
  aligned outward to at least 2 MiB for standard Linux CUDA VMM granules, since
  `cuMemGetAllocationGranularity` cannot be queried before `cuInit(0)`) before
  loading the CUDA driver or calling `cuInit(0)`. On tested Linux drivers
  (observed on CUDA 13.2 / driver 620.85.02), OS VMAs already mapped during
  `cuInit(0)` are excluded from subsequent `cuMemAddressReserve` calls even
  after `munmap`; bracketing only the exterior edges avoids mapping the
  recorded interiors themselves while preventing any contiguous non-replacing
  `mmap(NULL, L)` larger than the merged interval span (such as `cuInit`'s
  randomized 8.0625 GiB host VA reservation over a `< 8.0625 GiB` merged high
  external window) from overlapping that interval so long as both boundary
  pages remain occupied. Smaller mappings can still fit inside, pre-existing
  mappings are never displaced, earlier `cuInit(0)` calls (for example when
  `NativeResources::visible_device_capabilities` falls back to `Driver::load()`
  + `cuInit(0)` on integrated GPUs, MIG slices, heterogeneous `FASTEST_FIRST`
  hosts, or hosts without NVML) cannot be steered, and every bookend installed
  by `va_guard` is unmapped once `reserve` and `allocate` complete.
- Host memory mapped with `MAP_FIXED_NOREPLACE` and registered with the driver
  receives the same device address across processes.
- 128-byte tensor-map parameters and module constants/globals embed global
  addresses and replay unchanged once base addresses match.

The loader compares every reserved virtual address and registered host device
pointer against the recorded value before uploading any bytes, failing loudly
on any mismatch.

## 4. Rebuild and serving

`NativeResources::load` (`helios/src/runtime_core/mod.rs`) reconstructs each
rank in order: create the CUDA context with recorded flags, non-stack limits
(bounding the recorded persisting L2 cache size by the serving device's
maximum), and cache config; reserve address ranges and verify exact addresses; back device
allocations and map host regions; upload payloads or zero-fill; apply typed
relocations; read and decompress module cubins once in `prepare_kernels`,
automatically sizing `CU_LIMIT_STACK_SIZE` from static ELF64 stack/call-graph
analysis (`helios/src/runtime_core/stack_limit.rs`) across all serving kernels
and any embedded `kv_codec_gpu` cubin when GPU KV compression is enabled
(because CUDA Green Contexts share `CU_LIMIT_STACK_SIZE` with the primary
context, Helios derives `CU_LIMIT_STACK_SIZE` automatically as
`align_up(max(32, max_verified), 32)` whenever the core records a stack limit
and skips ELF analysis when no stack limit is recorded: cycle detection and
`CG_ICALL` / `CG_ICALL_EDGE` indirect-call attribution are scoped per symbol
(so unreachable cyclic or indirect-calling siblings in unpruned cubins never
poison bounded registered kernels, and `SHT_CUDA_PROTOTYPE` / `CG_PROTO`
sections emitted by `nvlink` are accepted whenever `.nv.callgraph` includes the
`CG_ICALL` subsection attributing indirect callers); lowering below the
recorded limit reclaims per-thread local-memory reservation, while verified
requirements above the recorded limit automatically raise `CU_LIMIT_STACK_SIZE`
subject to both a `1 MiB` per-thread ceiling and a device-scaled aggregate
resident-thread budget (`min(available_vram / 8, 2 GiB)` across
`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT × CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`);
any unbounded registered or codec kernel, unattributable module metadata
(malformed ELF, unrecognized non-empty callgraph subsection, or prototype
metadata without `CG_ICALL`), missing codec cubin when a codec partition is
reserved, budget/ceiling excess, or `cuCtxSetLimit` driver failure fails closed
with a diagnostic naming the rank and offending kernel, target bytes, or module
reason; `CU_LIMIT_STACK_SIZE` is applied uniformly across the primary, worker,
compute, and codec contexts on initial loads and via
`apply_stack_limit_to_contexts` on progressive batch-catalog passes, where the
sibling Green-Context loop is defensive future-proofing because every current
production progressive pass runs with `primary_context == false` and
`green_partition == None`); load modules and
resolve functions (verifying parameter sizes); set function attributes; build
graph nodes, attributes, and edges; read the built dependency set back and
compare it with the declared edges and their programmatic annotations;
instantiate and upload graphs; and rebase and validate the execution manifest.

Undefined CUDA `vprintf` symbols are a compatibility exception to external-call
rejection and static call-tree accumulation. The analyzer retains caller stack
metadata and analyzes defined functions named `vprintf` normally, but assigns no
additional bytes to the driver-provided implementation. This permits existing
cores with diagnostic printf calls to load. Reachable uses propagate through the
call graph and across all registered kernels and shared GPU codec kernels,
including callers below the largest analyzed requirement. If any uses this
exception, automatic sizing preserves the core's recorded stack limit rather
than lowering it; increases still obey the existing per-thread and aggregate
memory budgets. Unreachable printf callers do not prevent lowering for other
registered kernels. The exception does not inspect control flow or prove a
portable stack bound for printf during either successful execution or failure
diagnostics; qualification of that contribution is tracked in [TODO.txt](TODO.txt).

**Green Contexts, persistent workers, and teardown.** See
[persistent worker graphs](../helios/manifest.md#persistent-worker-graphs) and
[asynchronous extent transfers](../helios/manifest.md#asynchronous-extent-transfers)
for ABI rules, SM splitting (`cuDevSmResourceSplit` / CUDA 13.0
`cuDevSmResourceSplitByCount`), and channel protocols. Two driver and teardown
constraints govern native loading:

- `Stream::open` and `Stream::open_lowest_priority` query `cuStreamGetGreenCtx`
  once and route Green Context streams through `cuMemcpyAsync` inside
  `Stream::copy_batch` to avoid R580 driver faults on `cuMemcpyBatchAsync_v2`
  against `cuMemMap` VMM ranges. `AsyncTransferRuntime` applies the same rule
  to its H2D Copy Engine stream. When the driver exports `cuMemcpyBatchAsync_v2`,
  the worker queries `cuStreamGetGreenCtx` immediately after stream creation,
  before restoring the caller's CUDA context. It uses `cuMemcpyHtoDAsync_v2`
  per command unless the query succeeds and returns a null Green Context handle.
  The [channel limits](../helios/manifest.md#asynchronous-extent-transfers)
  count individual transfers, not batches. `ModelRuntime` opens the host prefix store
  before constructing `RankExecutor` so `cuModuleLoadData` for embedded GPU
  codec kernels finishes before any persistent worker graph launches.
- Multi-rank teardown runs a three-phase cross-rank barrier: (1) every rank
  stops persistent workers and async-transfer workers without short-circuiting
  and synchronizes its CUDA context before freeing shared memory; (2) while
  `Memory::MappedHost` mailboxes and contexts stay live, Engram and prefix
  offload workers join, then every rank destroys streams, executables, modules,
  and allocations (draining active telemetry readers before unmapping); (3)
  every rank destroys green contexts (clearing caller current context if it
  referred to any destroyed green context), VMM reservations, and primary
  contexts in reverse rank order. Any rank failing drain causes all ranks to
  retain CUDA and host resources until process exit.

**GPU visibility and JIT.** Before CUDA initialization or serving threads,
Flare restricts `CUDA_VISIBLE_DEVICES` to `--gpus` (defaulting to the first N
visible GPUs, or one per host for multi-host cores), executing pre-context
device capability and host-RAM probing inside a short-lived hidden
`flare device-capabilities` subprocess so neither NVML background threads nor
early `cuInit(0)` driver state enter the launcher before `CUDA_VISIBLE_DEVICES`
is finalized. Flare sets `CUDA_FORCE_PRELOAD_LIBRARIES=0` and
`CUDA_DISABLE_JIT=1` (missing native cubins fail loading instead of
JIT-compiling PTX), and defaults `CUDA_DEVICE_MAX_CONNECTIONS=32` when
selecting more than one local GPU unless already set to a non-empty value.

**Deployment selection and async pool sizing.** When a payload core offers
multiple deployments for one TP size, callers may pin one directly with
`--deployment ID` (bypassing automatic selection and multi-host cluster
re-negotiation) or let `deployment_select::select_deployment` rank candidates
within the same concurrency and KV fit by `(has_external_extents, has_async_transfers, has_device_pool,
has_mapped_host_weights, deployment_id)` ascending using pre-context
`NativeResources::visible_device_capabilities` probes, host RAM, and configured
options (`--memory-limit`, `--pool-vram`, `--pool-ram`, `--kv-cache-limit`,
`--max-concurrency`, `--mtp-draft-tokens`, `--embedding-table-*`, and
`--prefix-cache-*`) without interpreting `deployment_id` names. Pre-context
feasibility shares sizing helpers with `helios/src/runtime_core/memory.rs`:
per-KV-plane alignment with `(draft_page_offset + 1) * active` minimum pages
for `context` and `concurrency` KV limits, Engram host and unified-DRAM
accounting (`plan_engram_host_memory`, including per-rank staging and prefetch
queue lanes for unpartitioned compact tables), prefix-cache offload and vision
input-window overhead (`plan_prefix_cache_overhead`), sequential `DEVICE_POOL`
floor checks, and a `3,688 MiB` SM120 TMA driver reserve beyond the `512 MiB`
base pre-context allowance on SM120 ranks referencing TMA tensor-map
relocations or `>= 128`-byte kernel parameters. Multi-host serving distribution
negotiates across every participating rank's GPU capability and host RAM via
`deployment_select::select_cluster_deployment` before core transfer or rank
plans (unless `--deployment ID` pins the deployment), reopening rank zero's
authorized deployment when cluster-wide feasibility differs from rank zero's
local-only selection. The selector first compares the prepared or explicitly
requested concurrency. When a candidate offers automatic expert offload, it
checks whether each deployment can also back 131,072 shared KV tokens within
the selected KV mode. A numeric KV limit supplies the comparison target
directly. A deployment that needs the automatic one-request feasibility retry
ranks behind one that fits at the requested width. At the same fit, pure-VRAM
fixed residency ranks first, followed by mapped-host-weight fixed residency (checked
against host RAM on discrete GPUs), non-disk pooled, and disk-capable
pooled/async deployments whose `Sizing.minimum` fits. Under automatic host-pool
sizing (`--pool-ram` omitted), Linux `host_memory_bytes` clamps available host
RAM to cgroup v2 ceilings (`memory.max`, `memory.current`, reclaimable
`inactive_file`). On discrete Windows GPUs the process's WDDM non-local
headroom also bounds the automatic pool. A host allocation or registration OOM
reduces the optional pool in aligned steps down to disk-only operation. Linux
halves each attempt. Windows uses the smaller decrements described in
[Windows serving](windows.md#pinned-ram-for-asynchronous-transfers-on-discrete-gpus).
Explicit `--pool-ram` values fail without step-down.

While sizing automatic device pools, Helios reserves backing for up to 131,072
shared KV tokens after required device-pool minima and execution storage. A
numeric `--kv-cache-limit` sets both the preferred capacity and its ceiling in
total tokens across all requests. Whole logical pages, the prepared extents,
and the available budget bound the allocation. The [runtime memory limits](cli-design.md#runtime-memory-limits)
specify how explicit pool limits interact with the target.

Automatic concurrency uses the ordinary KV minimum on resident-only deployments
and with explicit device-pool limits in named KV modes. For automatic device
pools or an explicit numeric KV limit, it aims for the shared KV target. A
single-host prefix-pool launch checks local cache capacity before registration.
If the manager offers regions that exceed the remaining budget, automatic
concurrency retries with fewer slots before registering those regions.
On a single discrete GPU with automatic device pools, a fixed
auxiliary staging footprint, and no prefix offload or persistent worker, Helios
loads the graphs required for a single request and measures their CUDA charge.
The relative serialized sizes of each larger set's cubins and graph records
give a first estimate of its additional device memory. The largest estimated
fit supplies a starting batch. Missing size data selects incremental probing.

Helios adds only the modules, functions, events and graphs still needed by a
larger batch. Before upload it checks whether the smallest count using that
batch could fit with the resources already resident. After upload it uses live
device memory to resolve the exact count within that batch. A failed upload
due to CUDA out-of-memory or a measured miss at the smallest count releases
the context and retries below that batch. The retry grows from the smallest
catalog. Other topologies and explicit device-pool limits use cold catalog
sizing. All hosts agree on concurrency before publishing cache capacities.
Explicit concurrency bypasses the search.

Cores combining `Capacity::DEVICE_POOL` / `async_transfers` with Copy Engine
`Memory::Peer` graph copy nodes are rejected at load time to avoid
`CopyEngineGate` deadlocks. Cache sizing enforces each `Sizing.minimum`
floor across memory-limit checks, prefix-cache sizing, multi-pool sequential
allocation, and `validate_agreed_device_pools`:

- On discrete GPUs, Helios subtracts planned prefix-cache offload
  and vision input windows (`host_future`, omitting Selene's implicit host
  reserve when `--pool-ram` is explicit), applies `--pool-ram` host-wide before
  dividing across local discrete ranks, reserves
  `pinned_bytes.saturating_mul(discrete_ranks).div_ceil(512) + 256 MiB` of VRAM
  per rank for aggregate multi-rank UVA `cuMemHostRegister_v2` MMU page tables
  and worker streams (covering `HOST_POOL` and the internal bounce pool, which
  caps at 512 MiB with a 16-slot floor on hosts with `>= 16 GiB` or unknown
  total RAM, caps at 64 MiB with a 1-slot floor when cgroup-clamped host RAM is
  `< 16 GiB`, and is disabled when channel alignment exceeds 32 MiB), and
  deducts pinned host memory from prefix-cache growth.
- On integrated unified-DRAM GPUs (such as GB10 and Jetson), `HOST_POOL`
  defaults to `0` unless `--pool-ram` is set, explicit host limits stay bounded
  above the minimum KV requirement, and
  `pinned_bytes + pinned_bytes.div_ceil(512) + 256 MiB` is deducted from the
  unified budget before sizing `DEVICE_POOL`.
- Each `DEVICE_POOL` leaves room for execution state rows and the attainable KV target, caps
  at `--pool-vram`, agrees on the elementwise minimum across local and remote
  ranks via `CacheAgreement::device_pools`, maps at its fixed reserved VA, and
  truncates `Execution.buffers` views to `floor(agreed_bytes / row_bytes)`
  leading rows.

**Graph pruning and reserved operations.** Load-time selection removes unused
graph variants before reading graph bodies; unselected graph templates,
executables, functions, and global-free modules are dropped—retaining
`CodecLayout.gpu_module` while `--lossless-kv-compression gpu` is active and
keeping modules with globals, weights, and fixed scratch intact. Graph
operation identifiers 10, 11, and 13 (`PROPOSAL`, `VERIFICATION`,
`PACKED_SPECULATIVE`) are reserved and rejected by Helios.
`SchedulerLimits.max_active` bounds admission while `request_slots` preserves
captured transport strides and completion-frame extent.

**Runtime-sized caches and null-row aliasing.** Continuation storage and KV
pools reserve full virtual extents in the upper half of each rank's 1 TiB
reservation (fixed resources occupy the lower half) and store no payload. For
shared peer caches, Helios maps the owning rank's physical prefix and grants
readers access; peer records allocate no storage. After fixed resources,
kernels, and selected graphs load and upload, Helios leaves 64 MiB for driver
overhead plus optional `reserve_bytes` (default `0`), taking the minimum
remaining budget across ranks (Linux `MemAvailable` capped by CUDA device total
on integrated GPUs; CUDA free device memory on discrete GPUs). Dedicated rows
comprise null row `0` plus `selected_concurrency * execution_rows_per_request`.
When `row_bytes >= 2 * alignment`, Helios aliases the `floor(row_bytes /
alignment)` leading full granules of null row `0` onto one shared zeroed
physical granule while uniquely backing row `0`'s partial tail and all live
rows, saving `(floor(row_bytes / alignment) - 1) * alignment` physical bytes
per rank. Remaining budget backs KV pages within virtual limits, requiring at
least 8,192 cached tokens per active request.

**Two-tier online KV cache (`--kv-cache-extend`).** On discrete GPUs whose
CUDA driver supports host-backed VMM (preferring
`CU_MEM_LOCATION_TYPE_HOST_NUMA` when `CU_DEVICE_ATTRIBUTE_HOST_NUMA_VMM == 1`,
falling back to `CU_MEM_LOCATION_TYPE_HOST` where supported), each unpinned
`KV_PAGES` virtual reservation may be backed by device VRAM for page IDs
`[0..device_pages)` and host VMM for page IDs `[device_pages..total_pages)`.
A `KV_PAGES` allocation may optionally set `Sizing.pin_in_device = true`
(valid only for `Capacity::KV_PAGES`, protobuf default `false`) to keep that
plane 100% backed in device VRAM across `[0..total_pages)` while sibling
unpinned KV planes spill to host VMM and host parked-snapshot aliases. When
all KV planes are pinned (no spillable KV plane), host-RAM coordination and L0
`DEVICE_POOL` reservation are skipped, `auto`/`ram` leave capacity unchanged
after host-VMM validation, and explicit token targets beyond device capacity
fail after `--kv-cache-limit`, prepared virtual extent, and host-VMM checks.
When host VMM, spillable KV planes, and free host RAM are available,
`allocate_caches` protects a device VRAM L0 KV floor before sizing
`Capacity::DEVICE_POOL` (clamped to half the surplus above `DEVICE_POOL`'s
`Sizing.minimum` so pooled GPUs retain expert capacity; integrated,
unsupported, or all-pinned cores skip L0 reservation completely). For explicit
`--kv-cache-extend <TOKENS>` targets on host-VMM-capable pooled cores,
`allocate_caches` additionally reserves the unclamped pinned-target KV VRAM
floor (`pinned_tokens_kv_floor`) ahead of `DEVICE_POOL` surplus growth while
still preserving each pool's `Sizing.minimum`. `auto` and
`ram` respect `--kv-cache-limit` ceilings and coordinate host RAM with
unpinned `AsyncTransfer` pools; explicit token targets fail early if they
exceed `--kv-cache-limit` or virtual capacity. Joint sizing
(`converge_host_kv_plan`) solves `(device_pages, host_pages)` against pinned
device KV VRAM (reporting `"pinned device KV VRAM"` when pinned backing caps
growth), incoming host page-table fan-in across spillable KV owners and
eligible continuation-row snapshot owners (`incoming_host_pt_budget`, `1/256`
of mapped host KV plus alias-capped snapshot bytes), and capture-growth
overhead, charging unaliased host chunks of `HistoryRegion.replicated` KV
planes once per host rather than once per local rank, and `compact_cache_layouts` reserves the
tier-split handle delta only for spillable planes within Linux's 524,288
`RS_UNIQUE_HANDLE_RANGE` limit before mapping. Because
the scheduler pops lowest free page IDs first, active requests fill device VRAM
before spilling into host RAM, and parked `STATE_ROWS` snapshots alias onto the
highest host page IDs. Across multi-host clusters,
`CacheAgreement::device_pages` negotiates the cluster-wide minimum device page
boundary (`cluster_device_pages`) for rank zero's scheduler while each host
maps its own local VRAM/host split within its budget. For a validated, feasible
admission plan, the runtime performs demand-driven checkpoint page migration
across local, threaded, and socket-coordinated ranks without mutating VRAM on
failed admissions: unrelated idle checkpoints demote device pages to host RAM
(propagating descendant recency and reuse protection upward so shared
system-prompt roots demote last), and decode-bound prefix hits
(`!prompt_logprobs && max_new_tokens >= 8`) promote host pages back into device
VRAM and refresh the admission plan in place while reserving device pages for
new prompt tail and Selene inbound pages; a background demotion also restores
free device pages when fewer than 10 percent remain. Local and threaded ranks
copy pages on a per-rank lowest-priority copy stream that overlaps graph
execution, gated by the shared `CopyEngineGate`
([scheduling runtime](scheduling-runtime-design.md#online-kv-tiering-at-admission)).
Rank zero of a threaded group commits a migration only after the local copy and
all peer copies succeed. A peer that cannot confirm copy-stream drain reports
the failure, stops accepting work, drains submitted frames and exits. Peer loss,
an undrained copy or a missed reply deadline poisons the coordinator and
requires peer drain. Socket-coordinated multi-host ranks migrate synchronously
and only with no frame outstanding.

Two-tier VMM mapping is live-qualified on single-GPU SM103/SM120 and single-host
TP=2 SM120. On one SM120 GPU, `flare run` with 32 device and 224 host KV pages
exercised promotion and demotion during concurrent decode and prefix hits. On
four SM120 GPUs in one host (TP=4), `ThreadedExecutor` ran two-tier migration
alongside serving graphs with cross-rank fencing and commit. Live qualification
also covers Level-2 VMM sleep and wake, successful inference after wake, and
clean peer drain and close.

CPU fault-injection tests and bounded lifecycle models cover coordinator poison
and frame drain after an undrained peer copy. CPU tests cover shared replicated
host backing with read-only peer mappings (`PROT_READ`), cross-host migration
and `device_pages` agreement (loopback sockets for multi-host tests). None of
these cases is live-qualified across GPUs. A single-GPU CUDA test exercises
peer write elision without a second rank mapping the shared handle.

**Driver handle compaction (`RS_UNIQUE_HANDLE_RANGE`).** Linux UVM duplicates
external mappings into a shared NVIDIA RM client limited to 524,288 automatic
handles (`RS_UNIQUE_HANDLE_RANGE` in drivers 580.105.08 and 615.71.10);
exhaustion raises `NV_ERR_INSUFFICIENT_RESOURCES` (`CUDA_ERROR_OUT_OF_MEMORY`)
despite free VRAM. Without reducing KV pages or snapshot rows, the native cache
layout permutes backing-plane assignments of matching-geometry chunks and
reorders/merges adjacent same-plane chunks wholly contained within one snapshot
row (splitting a final-snapshot plane prefix into two physical handles so only
the first aliases the snapshot). On single-host Linux, if the estimated handle
plus reader-mapping count still reaches 524,288, Helios packs the longest
contiguous single-plane span at each snapshot address until below the limit; if
still over, it groups KV pages into successively wider granularity-derived
bands and fails explicitly with the handle shortfall before creating GPU
allocations if no grouping fits. Multi-host ranks exchange page/row counts,
keep canonical placement, and include snapshot conflict ranges in the scheduler
contract hash. Prefix-compacted placement is qualified on Linux 16-GPU
Blackwell (`615.71.10`); wide-group compaction is verified by CPU unit tests
only.

**Snapshot plane aliasing and exclusion.** Immutable snapshots borrow KV
backing through VMM aliases. Capacity planning and mapping apply identical
plane eligibility: the densest planes always participate; planes whose granules
span at most one row's ideal page cost participate; and when a row already
spans at least two densest-plane bands, exact half-width planes
(`largest == 2 * unit`) also participate. Eligible chunks sort by descending
logical-page interval midpoint so half-width granules center inside matching
densest-plane bands; excluded planes stay dedicated to KV. Across ranks, the
scheduler enforces the union of conflicting ranges (verified during multi-host
handshake). Owned snapshots reference-count excluded page IDs; snapshots inside
alignment padding exclude no pages, and execution rows never alias KV. For
runtime eviction, retention, and host-tier restores, see
[GPU prefix cache](gpu-prefix-cache.md) and
[prefix-cache offload](prefix-cache-offload.md).

**Loader I/O and cooperative grid clamping.** Loaded physical row and page
counts write to `memory_capacity`, and the runtime sequence limit is the
smaller of prepared context extent and loaded KV capacity after per-request
draft-page allowance. `flare_snapshot_backing_pages` counts unique page IDs
excluded by owned snapshots (including retiring rows); `flare_free_snapshots`
counts unowned virtual slots. Loading separates `Allocate model memory`
(capacity) from `Load weights` (non-elided payload bytes), decodes one graph
record at a time, drops CUDA graph templates after instantiation/upload, maps
cubins from file spans, and frees index metadata after startup.

When reconstructing a kernel node, Helios leaves its preferred cluster
dimension (attribute 11) unset if the recorded value is 64 zero bytes with
no relocations. This preserves the fresh node's default on drivers that
reject setting the attribute. All other attributes, including explicit
preferred dimensions, follow the same validation and CUDA error checks.
When `cuGraphKernelNodeSetAttribute` returns a non-zero CUDA status, the error
includes the rank, manifest graph index and name, kernel-node index, attribute
ID, recorded payload byte count, all-zero flag, relocation count, and loaded CUDA
driver API version (`unavailable` if `cuDriverGetVersion` fails), without
exposing raw attribute bytes or pointers.

Before reserving virtual addresses for a green partition, the loader resolves
`min_compute_sms` and `max_cluster_size` across non-worker graphs. For graphs
with a zero `max_cluster_size` (including legacy cores), it scans recorded
regular cluster dimensions (attribute 4). SM bounds apply to the compute
partition, or to the physical device for unpartitioned loads. Structured splits
must also satisfy the required co-scheduled alignment.

On a count-based compute partition, a regular cluster wider than the reported
alignment requires both sufficient potential width (`cuOccupancyMaxPotentialClusterSize`)
and positive active residency (`cuOccupancyMaxActiveClusters`). Cooperative
clustered nodes require residency for the entire final grid even within the
alignment. Queries use the loaded function and compute stream; only invalid
context (201) or invalid handle (400) permits one null-stream retry with the
compute context still current. Missing or failed required queries reject the
load. If setting a kernel-node attribute or instantiating a partitioned graph returns
`CUDA_ERROR_INVALID_CLUSTER_SIZE` (912), the diagnostic includes the graph and
partition geometry. This status does not trigger an occupancy retry.

Cooperative grid capacity in CTAs is `blocks_per_sm * available_sms`. For a
clustered cooperative node on a count-based compute partition, capacity is the
lesser of that bound and `active_clusters * regular_cluster_size`. `FIXED`
preserves the captured grid (for example, a reduction with a compiled-in
`RSPLIT`) and rejects insufficient capacity or `CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE`.
`CLAMP_LARGEST_AXIS` and legacy `UNSPECIFIED` reduce only the largest axis. On
the count-based clustered path, the reduced extent rounds down to a positive
multiple of the effective preferred cluster dimension on that axis, or the
regular dimension without a preference. If no such grid fits, loading fails.

Clean core file pages are released before CUDA context creation and after
payload load (preventing file cache from shrinking reported free DRAM on
integrated GPUs). Payload loading opens files with `O_DIRECT` and selects a
runtime `IoPlan` per memory tier (`Device` and `MappedHost`) from CPU count,
rank count, Linux block-device `optimal_io_size` when available, and available
host memory: each rank runs `clamp(cpus / ranks, 4, 8)` file-reader threads,
and device-tier pinned staging double-buffers up to `2 * readers` slots per
rank within a process-wide cap of `min(128 MiB, max(16 MiB, MemAvailable / 200))`
(defaulting to `128 MiB` when available memory is unreadable), starting chunk
size at up to `8 MiB / ranks` (aligned to 4 KiB and, within budget, to
`optimal_io_size`) and shrinking so `ranks * slots * (chunk_bytes + 8 KiB)`
stays within the cap. Reads cover complete 4 KiB blocks (accepting a partial
final block that covers the requested payload) and write only declared bytes.

Each rank uploads device chunks asynchronously on its own CUDA stream with
completion events guarding staging reuse. Host-resident `MappedHost` spans whose
file and destination offsets share 4 KiB alignment read directly into mapped
host memory via `O_DIRECT` without CUDA staging; unaligned edges,
alignment-mismatched spans, and strided initializers read through per-worker
4 KiB-aligned host bounce buffers. On Unix hosts using `mmap` plus
`cuMemHostRegister_v2` (non-VMM host mapping), cores with both device and
mapped-host payloads overlap coalesced fixed `MappedHost` VMA mapping with
device weight uploads; Linux `MADV_HUGEPAGE` advice and ordered 2 MiB-strided
pre-faulting run only when Linux transparent huge page policy is non-blocking
(matching `eos::map_host`). Host registration runs in `512 MiB`-aligned chunks
coordinated through `RegistrationGate` so `MappedHost` readers stream into each
chunk as soon as it is registered. Once registration completes, kernel loading,
graph preparation, and embedding-table setup overlap with remaining
`MappedHost` reads (except when `Memory::Peer` allocations require host-payload
peer-table scanning before graph preparation). Cache allocation and host
prefix-cache setup also overlap unless an integrated GPU requires host bounce
scratch, in which case cache sizing waits for host readers to join and release
bounce mappings before sampling system RAM. Readers join and uploads drain
before relocations, negotiated `memory_capacity` publication, async-transfer
setup, or graph execution. On single-process non-clustered
loads, frontend tokenizer and chat-template loading also runs on a background
CPU thread and is reused at session start. Loader tests verify via
`/proc/self/maps` that the serving process embeds no Python runtime.

## 5. Flare CLI

`flare run` resolves cores through the shared model cache or Hub acquisition,
validates architecture, free addresses, free memory, and supported contract
version (1–3) without pinning driver or Helios builds, configures the listener
and signals, and drives Helios's loading stages. See
[CLI design](cli-design.md) for commands, flags, and configuration.

## 6. Tensor-parallel ranks as threads

Single-host tensor-parallel serving runs one CUDA execution thread per rank in
a single Rust process with shared pointers, concurrent cross-rank loading
(overlapping mapped-host VMA setup with device weight uploads, and overlapping
chunked host registration and runtime setup with mapped-host reads when
permitted by the core's memory layout, joining rank threads at each barrier and
before relocations, async-transfer setup, or graph execution) within the
process-wide `16–128 MiB` device pinned staging cap
(`min(128 MiB, max(16 MiB, MemAvailable / 200))` divided across ranks), and a
120-second collective deadline. See
[tensor-parallel ranks in one process](same-process-tp.md) for peer-access
grants, `cuMemSetAccess` diagnostics, coordination, and failure/shutdown rules.

## 7. Process images

A CRIU image taken with NVIDIA's process checkpoint support restores a loaded
Helios process bit-exactly across tensor maps, module symbols, pinned and
registered host memory, multi-GPU peer access, and legacy CUDA IPC inside a
`cuda-checkpoint` job. Images are a validation tool rather than a production
path: restore copies the full device footprint into anonymous host pages and
back to the GPU (bandwidth-bound: ~29 s from NVMe and ~13 s from RAM for a
70 GiB footprint), requires the exact driver build, bakes in the Helios binary,
needs root and CRIU, holds the full GPU footprint in host RAM during dump and
restore, and corrupts if any thread touches GPU driver state during the
checkpoint window—including a thread polling `cuEventQuery`.

## 8. Limitations

- Full-model relocation requires complete pointer and tensor-map relocations in
  parameters, persistent storage, and module globals; because the exporter
  preserves addresses for opaque resources, cores load only at recorded
  addresses.
- The `sm_120` TMA tile path links against driver-provided code and reserves
  about 3.6 GiB of device memory per context when loaded. Pre-context
  deployment selection reserves `3,688 MiB` beyond the `512 MiB` base
  pre-context allowance on SM120 ranks referencing TMA tensor-map relocations
  or `>= 128`-byte kernel parameters; post-context cache sizing measures the
  actual driver memory drop after context creation.
- Legacy logical-resource cores pack weights in allocator address order so
  allocation-order changes rename later blobs and duplicate weights per TP
  size; payload cores store stable layer payloads and multi-TP deployments as
  specified in [the core format design](core-format-design.md).
