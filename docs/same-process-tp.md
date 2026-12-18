# Tensor-parallel ranks in one process

A single-host tensor-parallel runtime core loads into one Helios process with one CUDA
context and execution thread per rank. Each rank owns a fixed device arena, mapped host
regions, modules, graphs, and replay streams, keeping peer addresses identical across Python
rank-process preparation and Rust rank-thread serving. See
[runtime core design](runtime-core-design.md) for serialization and loading,
[prepared model contract](../helios/model-contract.md) for model interfaces, and
[prepared-graph scheduling](scheduling-runtime-design.md) for scheduling policy.

## 1. CUDA contexts and peer access

CUDA unified addressing gives device, mapped host, and registered host allocations distinct
process-wide addresses while tracking each owning device. Contexts own streams, events,
modules, functions, and graph executables; each rank thread binds its context via
`cuCtxSetCurrent` before CUDA calls, loading modules and one graph per rank. Storage uses
CUDA VMM (`cuMemCreate`, `cuMemMap`, `cuMemSetAccess`) with one access descriptor per reader
device and no CUDA IPC handle import. Peer traffic crosses PCIe identically across processes
or threads. The b12x PCIe spin-barriers issue system-scope stores to peer signal slots, loads
from local slots, and local-memory atomics; preparation must verify worker-grid residency on
every GPU, and collective transport plus signal and payload buffers stay alive until all
ranks drain.

## 2. Address layout and preparation

Every preparation process reserves every rank's device arena and assigns disjoint mapped host
ranges ([`heliopause/src/allocator.rs`](../heliopause/src/allocator.rs)), 1 TiB per rank `r`:

| Region | Default base |
| --- | --- |
| Device | `0x0800_0000_0000 + r * 2^40` (Linux); `0x0400_0000_0000 + r * 2^40` (Windows) |
| Mapped host | `0x0c00_0000_0000 + r * 2^40` when device ranges end `<= 0x0c00_0000_0000`; else `0x2000_0000_0000 + r * 2^40` (Linux) |

Two narrow-aperture fallbacks handle hosts where the default host window does not fit: under
Windows WDDM (`window_host_layout`), when `HOST_BASE` exceeds `1 << bits`, mapped host ranges
sit granule-aligned immediately after the device windows inside `1 << bits`; on non-WDDM
CUDA VMM host platforms (`vmm_host_window`), if the default range cannot be reserved, the
allocator probes a 1 GiB-aligned fallback (up to 8 GiB/rank), preferring immediately before
the device window at or above `min_host_base` before trying immediately after. Overlaps or
unreservable ranges fail initialization. Preparation exports VMM allocations as POSIX fds so
peers map at the owner's recorded address; pointer tables, kernel parameters, and tensor maps
keep captured bytes, only the owner stores payloads, and the loader reserves all ranges
before mapping (aborting on collisions). N-gram tables store once with a shared reader and
portable mapped staging while mailboxes belong to each rank's context; RAM and disk tables
share rank graphs.

## 3. Loading, access grants, and rank coordination

[`NativeModel`](../helios/src/runtime_core/model.rs) validates GPU count, architecture, rank
layout, peer dependencies, and graph coverage, verifies rank allocations do not overlap, and
creates every device context before mapping storage. Allocation, payload loading (16 MiB
process-wide pinned staging bound), kernel loading, and graph upload run concurrently across
ranks joined between stages, with common runtime-sized row/page capacity across ranks.

- **Reader-group `cuMemSetAccess` grants:** Each mapping gets one `cuMemSetAccess` grant for
  its owner and the ranks importing it as peer memory; signed reader declarations must cover
  those ranks and may list unused ranks (keeping all-rank reader cores compatible without
  granting outside the import group). Static mappings get access at allocation; runtime-sized
  cache mappings get access after backing maps and before zeroing or graph use; continuation
  aliases have permissions independent of the KV plane they borrow.
- **Shared-cache startup logging:** Logs each reader GPU's `cuMemGetInfo_v2` free bytes
  before/after mapping grants, signed used-byte delta, owner, address, backed size, mapping
  count, and reader rank/device pairs (physical backing is already allocated at first sample;
  values include driver access state and external activity rather than transient driver
  peaks; remote KV bytes are not charged as duplicated physical storage; failed grants report
  exact range, readers, and CUDA status).
- **Single-attempt cache grants:** Fixed model and comm buffers allocate before cache sizing.
  Cache backing and access grants are attempted once—errors abort startup with the original
  CUDA status without shrinking capacity and retrying—and capacities publish only after all
  ranks map and grant cache. CUDA free bytes do not describe every driver resource limit.

Serving steps coordinate via the lock-free two-slot parity ping-pong ring `DispatchRing`
([`helios/src/execution/threaded.rs:198-235`](../helios/src/execution/threaded.rs)) with zero
per-step heap allocations. Rank zero publishes `Commit` before `local.submit()` so ranks
enter collectives concurrently; pre-commit backpressure publishes `Cancel` (unpoisoned),
while peer, pre-commit local, or post-commit errors publish `Drain`. Peers inspect `decision`
for their epoch before `drain` so already-committed frames launch and drain. Parity slot
`epoch & 1` is reused for `epoch >= 3` only after `wait_peer_acks((epoch - 1) << 1)` acquires
every peer's readiness store, strictly after peers drop `epoch - 2` slot borrows. Fences
retire only when all ranks agree on epochs, consumed tokens, and status; a 120-second
deadline bounds stranded collectives, and frame, graph, and collective owners stay live until
all referencing ranks complete.

At most two steps are outstanding: a second step enters only after the first commits and is
non-blocking (`can_submit_pending_step` / `step_requires_empty_queue` in
[`protocol.rs`](../helios/src/execution/threaded/protocol.rs) and `GraphKind::pipelines()` in
[`manifest.rs`](../helios/src/execution/manifest.rs): `Decode`, `Speculative`, and `Prefill`).
While an age-priced stream is active, `Prefill` requires an empty window and blocks following
work until completion so the scheduler can reprice requests using observed service. Otherwise
non-terminal `Prefill` pipelines when `plan_requires_feedback` in
[`scheduler.rs`](../helios/src/scheduler.rs) is false. `TerminalPrefill` and sampling
`Prefill` tail chunks set `blocks_following = true` (`plan_requires_feedback = true`) while
setting `requires_empty_queue = false` (`plan_requires_empty_queue = false`) so they may chain
behind a committed non-feedback `Prefill` frame when no synchronous grammar constraint,
active age-priced stream, prompt-logprobs barrier, already-armed checkpoint capture,
completion input, or probe is active. A stale prefill cost alone does not force a drain.

The state-lifecycle graphs `Init`, `Restore`, `Resume`, and `Snapshot`
(`GraphKind::chains_on_disjoint_slots`) always set `blocks_following = true`. To chain
behind one committed non-blocking `Decode`, `Speculative`, or `Prefill` frame, the scheduler
requires disjoint request slots, a fresh state step cost, no completion inputs, no probe,
and no synchronous grammar constraint on the state step's lanes. The scheduler clears
`requires_empty_queue` and the protocol checks the predecessor kind
(`trailing_barrier_accepts_predecessor`). A chained frame passes
through the same peer readiness and `Commit` publication as any other step before rank zero
launches it, and every rank replays both frames in order on its model stream. All other
blocking operations require an empty window;
single-rank `GraphExecutor`, same-process `ThreadedExecutor`, and multi-process
`RankPeers::Processes` (`TensorParallelExecutor`) all enforce the same split
`(requires_empty_queue, blocks_following)` rules via `can_submit_pending_step` and
`step_requires_empty_queue`. Multi-process ranks advertise these admission rules through
rank-control protocol version 12, so mixed-build ranks fail `HELLO` before serving.

## 4. Execution modes and preparation diagnostics

[`rank_group.py`](../ignition/preparation/rank_group.py) runs one Python rank process per GPU
over Gloo ([tensor-parallel compilation](preparation-development.md#tensor-parallel-compilation)).
Heliopause qualification replays in-process bundles while Python owners live via
[`parallel.rs`](../helios/src/execution/parallel.rs) over Unix sockets, supervised by
[`heliopause/src/processes.rs`](../heliopause/src/processes.rs). [`RankExecutor`](../helios/src/execution/ranks.rs)
dispatches three modes: single-rank local (`peers: None` -> `GraphExecutor`), same-process
rank threads (`RankPeers::Threads` -> `ThreadedExecutor`, no Python/processes/sockets), and
multi-process socket ranks (`RankPeers::Processes` -> `TensorParallelExecutor`, Unix sockets
for diagnostics or TCP for [multi-host serving](multi-host.md)).

## 5. Failure, shutdown, and driver assumptions

Shutdown stops admission, drains execution and transfer streams, and joins rank workers
before releasing graphs, peer mappings, and contexts; an unconfirmed drain retains
GPU-referenced owners until process exit, and fatal device faults or stranded collectives
require process exit. Process checkpoint/restore (CRIU) requires all rank threads outside
CUDA driver calls across all contexts ([process-image constraints](runtime-core-design.md#7-process-images)).

**Verified on two GPUs** (one process, one context per device, VMM grants to both devices):
peer PCIe reads match owning contexts; dual-device captured graphs replay identically under
serialized rebinding and concurrent rank threads (~1.5% longer on concurrent 16 MiB dual-GPU
writes); post-CRIU addresses, buffers, context bindings, and later cross-context graph
captures stay valid; and threads parked on host blocking waits (`DispatchRing` condvar or
startup receive) satisfy the process-image rule. **Not qualified:** four ranks, graphs with
b12x spin-barrier collectives, CRIU while threads park on `DispatchRing`, and fixed-address
shareable-handle import in a second process.
