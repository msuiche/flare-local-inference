# Tiered prefix cache offload

Helios keeps immutable prefix checkpoints in GPU memory and evicts them under
pressure. Host retention stores complete model checkpoints (immutable page
chains plus a complete endpoint row across all ranks) and reusable CPU input
records in host memory, on local disk (bounded registered staging), or in a
shared pool; CPU input records use a separate bounded ordinary-memory window.
Recipes define the bytes needed to resume without model-specific logic in
storage, completed restores publish ordinary GPU checkpoints following
[GPU prefix cache](gpu-prefix-cache.md) semantics, and scheduler-owned tickets
retain buffers independently of waiting requests.

Host offload is explicit (`flare run` retains nothing unless memory, disk, or a
pool is configured; see [CLI design](cli-design.md)). Captured graphs always use
the raw layout; preparation may add an optional codec layout. This document
names Linux mechanisms (`mmap`, `O_DIRECT`, `io_uring`, `flock`, `fallocate`,
`SCHED_BATCH`); via `eos/` (`flare-eos`), Windows uses `VirtualAlloc`,
unbuffered overlapped I/O on an IOCP, an exclusive `.lock` file, and
`THREAD_PRIORITY_BELOW_NORMAL`, without preallocation.

## 0. Lossless KV compression

`--lossless-kv-compression` (`[prefix_cache] compression`) selects one of two
lossless checkpoint compression modes when at least one offload tier
(`--prefix-cache-memory`, `--prefix-cache-disk`, or `--prefix-cache-pool`) is
configured:

- **`cpu` (`ZKV1/v1/64-pivots`):** copies raw pages and continuation rows from
  VRAM into pinned staging, encodes each unit with a bit-exact 64-pivot matrix
  predictor and 64 KiB Zstandard frames on a bounded CPU worker pool (half of
  host CPUs, clamped to `[1, 24]`), and decodes both `ZKV1` and `GKV1` restores
  on that pool before host-to-device copy. Reserves **0 GPU VRAM** and never
  loads GPU codec modules, making it a zero-VRAM option on unified-memory GPUs.
- **`gpu` (`GKV1/v2/64-pivots-rans32`):** runs the 64-pivot predictor, 4-lane
  bit packing, 32-way warp-interleaved 12-bit static rANS, on-GPU packet
  assembly, and parallel GPU CRC-32/IEEE directly on each rank's lowest-priority
  transfer stream using one shared 3-buffer aliased per-rank `GpuRankCodec`
  workspace budgeted before KV cache sizing (no secondary CUDA primary context).
  Helios reserves a disjoint CUDA Green Context SM partition for codec
  execution—2-way `(codec, compute)` on standard cores or 3-way
  `(worker, codec, compute)` on cores declaring a persistent worker—validates
  graph `min_compute_sms` and `max_cluster_size` against the compute partition,
  and opens the host store (calling `cuModuleLoadData`) before starting any
  persistent worker graph. Only compressed bytes cross PCIe during capture and
  GPU-decoded restores, with zero runtime dependencies beyond `libcuda.so.1`.

Pure-CUDA kernels in `ignition/preparation/kv_codec_gpu.cu` compile during
Ignition export into a cubin stored in the signed core as
`CodecLayout.gpu_module`, loaded lazily via `cuModuleLoadData` only in `gpu`
mode (no CUDA compiler needed for `cargo` builds; `CUDA_DISABLE_JIT=1` honored;
cores lacking `gpu_module` support `off`/`cpu` and fail `gpu` at startup
suggesting `cpu` or re-export).

Both modes compress at the VRAM-to-DRAM boundary and keep compressed bytes
verbatim across `MemoryStore`, `DiskStore`, `CompositeStore`, `selene-manager`
DRAM/NVMe, shared-memory windows, TCP streams, and RDMA claims. On multi-rank
deployments, byte-identical per-rank packed units deduplicate into one payload
with `PackedUnit.replicas` before slab compaction, disk spill, or pool export.
`MemoryStore` compacts compressed slabs and frees trailing slabs;
`CompositeStore` spills and promotes v4 `.ckpt` files verbatim; pool puts send
`PutBegin.packed` so the manager sizes the arena to the compressed v4 extent and
flushes verbatim. Incompressible units fall back to `Literal` storage with xxh3
(all-literal local disk captures emit raw v3). Decoders verify stored and
original CRC-32/IEEE checksums before publishing and retain source windows
through the last rank's copy fence.

Locking and routing in `gpu` mode:

- Background captures acquire `CopyEngineGate::enter_offload_batch` **before**
  locking the per-rank GPU codec mutex so captures blocked behind active
  peer-copy graphs never hold the codec mutex.
- Matrix-predictor and large-page (`>= 256 KiB`) `GKV1` restores partition
  windows into maximal GPU-batched, CPU-batched, and singleton runs so
  interleaved `Literal` or CPU-routed pages do not disable GPU batching for
  following `GKV1` pages.
- Foreground GPU restores check `CopyEngineGate::would_wait_offload` and probe
  `codec.try_lock()` before running CPU CRC32 verification and packet header
  parsing (`PreparedDecodeUnit`/`PreparedDecodeBatch`) unlocked, stage packet
  bytes and header tables into pinned host buffers under `codec.try_lock()`
  without holding `CopyEngineGate`, and acquire
  `CopyEngineGate::try_enter_offload_batch(OffloadPriority::Urgent)` strictly
  around CUDA H2D upload, decode kernels, and stream synchronization. When the
  per-rank GPU codec mutex or `CopyEngineGate` is contended at probe time,
  restores fall back immediately to the CPU worker pool without blocking,
  repeating CRC32 work, or consuming a gate wave token (a race that loses
  `codec.try_lock()` or `try_enter_offload_batch` after `prepare` still falls
  back safely to CPU decoding). Smaller (`< 256 KiB`) non-matrix `GKV1` and all
  `ZKV1` restores decode on the CPU pool over async H2D DMA.

Both `cpu` and `gpu` modes advertise `[ZKV1, GKV1]` across single-process local
tiers, single-process pools (including single-host `TP >= 2`), standalone
multi-host `--rank` local disk, and multi-host `--rank` + `--prefix-cache-pool`
(both pool-only and combined with local `--prefix-cache-disk`; rank rendezvous
and `RankAttach` handshakes reject mismatched compression modes across ranks at
startup, and rank 0 merges per-rank v4/literal metadata into world-wide packed
offers for pool puts and host-tier exports). Multi-process packed pool paths
(pool-only and combined with local disk, using `ZKV1` wire envelopes over shared
memory and per-rank TCP) are exercised in in-process CPU tests (single-process
tests additionally cover mixed `ZKV1` and `GKV1` profiles); spawned-process
packed pool runs and physical multi-host GPU serving (live CUDA `GKV1`
encode/decode across distinct hosts) require separate qualification. Running
with `off` incurs zero codec overhead, misses packed pool records, and **prunes
v4 `.ckpt` files** during startup scan of an exclusive local
`--prefix-cache-disk` directory. With compression enabled, each rank excludes
v4 files that require a decoder outside its receive profiles. A truncated row
requires no decoder. Any `selene-manager` sharing a root with codec writers must
support v4 envelopes; a non-v4 manager deletes unrecognized v4 files during
recovery.

## 1. Scope and configurations

Offered GPU checkpoints copy to the first configured host tier in local and pool
modes (live request state and in-flight speculative rounds are never offloaded)
through runtime-sized allocation groups with no model-specific offload logic.
Local tiers compose into `MemoryStore`, `DiskStore`, or `CompositeStore`; an
optional pool wraps them. With no configured tier (including memory `0` alone),
startup omits `Prepare host prefix cache`; an uncreatable disk directory or `0`
limit with no other tier reports `disabled` with the reason.

| Warm memory | Local disk | Pool | Behavior |
|---|---|---|---|
| `0` | none | none | Disabled. |
| `> 0` | none | none | `MemoryStore`; retain checkpoints in host memory. |
| `0` | enabled | none | `DiskStore`; stream through automatic intake. |
| `> 0` | enabled | none | `CompositeStore`; retain warm records, spill under pressure. |
| `0` | none | enabled | Single-process ranks capture via registered buffer; separate rank processes only restore. |
| `> 0` | none | enabled | Warm memory, then pool on retirement. |
| `0` | enabled | enabled | Local disk, then pool on retirement; automatic local intake. |
| `> 0` | enabled | enabled | Warm memory, then local disk, then pool on retirement. |

All rows apply on one host. Ranks on separate hosts (`--rank`) support `0` warm
memory with disk and/or pool; nonzero warm memory is refused because that tier
holds all ranks' bytes in one process, while each disk peer uses its host's own
intake.

**Slot geometry and intake sizing.** Host checkpoint memory uses equal
page-record-sized slots (rows span multiple slots across each rank's share; a
row smaller than one slot occupies one slot; slot layout does not affect disk
bytes or checksums). Automatic registered intake is added to the warm budget
whenever local disk is enabled (warm-only or warm-plus-pool allocates zero
intake slots and fails startup if the warm checkpoint share cannot hold one page
record):

- **Discrete GPUs:** disk intake targets
  `2 × max_active × row_slots + 2 × WINDOW_PAGES` slots (`WINDOW_PAGES = 64`),
  typically using `0.5–8 GiB` depending on geometry and concurrency. If host
  headroom cannot hold full intake, it shrinks toward the two-window floor
  `2 × (WINDOW_PAGES + row_slots)` and logs one warning
  (`host prefix intake shrunk to N slots to fit the host budget`) stating the
  bytes needed for full intake.
- **Integrated-memory devices (`CU_DEVICE_ATTRIBUTE_INTEGRATED`):** GPU and host
  share one physical pool, so disk-only retention avoids duplicating VRAM in
  host RAM while providing CPU-mapped `O_DIRECT` staging. Disk intake targets
  `2 × (WINDOW_PAGES + row_slots)` directly (never shrinks or warns); concurrent
  disk restores and stores serialize through those two streaming windows
  (`StoreOutcome::Retry(StoreReason::Queue)` for writes, and admission-side
  inbound-slot waiting via `HostStore::can_fetch` for reads when
  `RECORDS_IN_FLIGHT` fills).
- **CPU image inputs and device page-table budget:** when a core declares image
  inputs, one eighth of the warm budget (rounded down to 4 KiB) goes to ordinary
  CPU memory for prepared inputs and the rest holds checkpoint slots (text-only
  cores give all warm bytes to checkpoints), plus a separate bounded CPU input
  serialization window even at warm `0`. Cache sizing reserves **1/512 of host
  memory mapped into each GPU** (for CUDA VMM page tables: a rank's share of a
  split pool, or the whole registered pool including intake) plus a per-owner
  device margin for transfer streams and driver allocations: **6 MiB per owner**
  for uncompressed (`off`) and CPU-compressed (`cpu`) offload, and **16 MiB per
  owner** for GPU-compressed (`gpu`) offload—charged once for local tiers and
  once for a remote pool (**12 MiB** total for `off`/`cpu` or **32 MiB** total
  for `gpu` when both are enabled).

## 2. Design

### 2.1 Checkpoint bytes

Each rank declares runtime-sized allocations via `Sizing` in
`helios/proto/runtime_core.proto`: one `STATE_ROWS` allocation and one or more
`KV_PAGES` page planes indexed by physical page ID (`base + id × unit_bytes`). A
GPU checkpoint (`helios/src/cache.rs`) owns its tail pages since its parent plus
one snapshot row (partial tail, recurrent/convolution/selector/sliding state,
last hidden vector, consumed count). Checkpoints exclude `PEER` allocations
(copied once under TP/CP) and contain no physical IDs, so pages and rows restore
into any free IDs (row restore validates consumed count; unused draft pages at
the first chain page copy regardless). `allocate_caches`
(`helios/src/runtime_core/memory.rs`) builds per-rank `CacheGeometry`
(`selene/src/geometry.rs`) and attaches it to `ExecutionManifest`.

A **16-byte layout fingerprint** (BLAKE2b of rank count, page tokens, and
per-rank ordered page plane names/unit sizes and row plane name/unit size)
disambiguates cores sharing a model ID with different row/plane layouts while
staying invariant across `flare run` concurrency and verification-width flags.
The **32-byte storage namespace identity** (`offload_identity` in
`helios/src/runtime_core/model.rs`, domain `flare-prefix-state-v1`) hashes model
identity with continuation-state mode: ordinary execution (including permanently
fixed width 1), learned speculation, or copy speculation. Ordinary records never
load into speculative execution; changes retaining speculation share one
namespace.

### 2.2 Store interface

The worker interacts with `HostStore` (`selene/src/store.rs`), implemented by
`MemoryStore`, `DiskStore`, `CompositeStore`, and `PooledStore`. All calls from
the worker return without waiting; `poll` drains completions and failures.

**Copy-at-publish and retry gating.** The worker calls `store` on each offered
GPU checkpoint without waiting for GPU pressure: message and prompt checkpoints
at publication, terminal checkpoints on exact resume (including preemption), and
compaction heirs with refreshed descendant offers. A `PublishedCheckpoint`
carries up to 256 offered ancestors (nearest first, strictly decreasing tokens),
complete page chain, tail count, bucket digest, and row slot.

- `Queued` holds one GPU pin until `Stored` or `Deferred`; `Present` requires a
  committed local copy (lookup hints never suffice); `Unprofitable` is a
  terminal skip for a disk-only store; `Oversize` covers records (with required
  ancestors) that cannot fit the disk limit.
- `Retry` takes no copy; `Deferred` releases the pin and schedules retry after
  store progress. On store progress, one resident `StoreReason::Queue` retry
  (across `DiskStore`, `CompositeStore`, and `PooledStore`) may precede ordinary
  publications: the worker prefers the deepest consumed prefix (FIFO on ties)
  and resolves to its rootmost pending ancestor in the pass so a child never
  precedes an unsubmitted parent or compaction heir. After a promoted copy
  queues, at least one ordinary copy must queue before another promotion (reset
  on sleep drain). Waiting holds no GPU pin and does not reserve capacity
  against restores or admission; an evicted candidate is still abandoned. Prefix
  depth is a scheduling heuristic, not a measured prefill-time estimate. Before
  re-submitting a non-fresh deferred `StoreReason::Slabs` publication, the
  worker checks `can_retry_slabs` (default `true`; `CompositeStore` returns
  `false` while disk spills sit at `MAX_SPILLS`, already cover the shortfall, or
  cannot start any parked spill due to the 50 ms `ENOSPC` backoff, pending
  ancestor/reclaim blocks, or a latched disk-reservation stall; `MemoryStore`
  returns `false` when free and reclaimable clean slots cannot cover the
  checkpoint and no thinning, drain pruning, interior-row compaction, or pool
  retirement can make progress; fresh publications bypass the gate). Identical
  repeated `Retry` outcomes do not mark worker progress. On `ENOSPC` or quota
  exhaustion, parked copies stay in DRAM. A capture streamed directly to disk
  instead rolls back its reservation and releases its GPU pin. During the 50 ms backoff after a space error, `DiskStore` also defers fresh
  and reoffered streamed disk captures with `Retry(Budget)` (without blocking
  DRAM-fitting captures in `CompositeStore`), and the worker holds `Budget`
  and `Queue` deferrals and parked spills until expiry, even if the rollback
  or unrelated work advances store progress.
  Polling signals expiry once, including when no transfers remain. A final disk
  unpin also signals newly evictable space. `MemoryStore` advances progress on slab, unpin (with
  final-unpin tracking on `Core::unpin_epoch`), role-promotion,
  `prefill_saved_ns`, announcement, spill-policy, and drain transitions so
  waiting retries resume.
- GPU eviction orders victims by offload-aware GDSF priority with a `4x`
  reuse multiplier for reused checkpoints (see
  [GPU prefix cache](gpu-prefix-cache.md)); host restores mark a GPU checkpoint
  as reused only when a live fresh-admission waiter is attached (normal child
  inheritance from an already-reused GPU parent still applies on creation;
  preempted readmissions and waiterless restores refresh demand recency only).
  Completed stores, fetches, and `Present` confirmations attach host-restore
  cost hints so already-offloaded idle checkpoints yield VRAM before
  un-offloaded prefixes, and host eviction or expiry clears those hints. Local
  stores implement `reused` to refresh recency on GPU reuse or completion.

### 2.3 Index and lookup

Each store owns a single-writer, lock-free tree index
(`selene/src/shared/index.rs`) keyed by exact-endpoint `PrefixKey`, indexed by a
bucket map on aligned 64-token boundaries. Because `PrefixHistory` mixes any
non-empty request `cache_salt` into its root digest (`helios/src/cache/hash.rs`),
host-store publications and lookups remain isolated per salt namespace while
unsalted requests keep the exact unsalted key chain. Lookup walks boundaries from the
request's `PrefixHistory` down to the block containing the deepest ready GPU
checkpoint (`a`), probing buckets for row-bearing nodes with `c > a` and
`history.key_at(c)` matching the node key. A candidate is feasible when walking
parent links reaches a parent at or below `a` (or root) without gaps; its tail
pages sum to `floor(c / page_tokens) - floor(p / page_tokens)`, skipping
`floor(a / page_tokens) - floor(p / page_tokens)` pages so only missing pages
upload. The first (deepest) feasible match wins. Duplicate outbound keys are
skipped; duplicate inbound keys join the in-flight transfer as another waiter.

Each tier links a publication under the nearest offered ancestor it holds ready
(up to 256 offered locally, 4,096 on pool puts) or stores a complete root when
none is held (or when a manager chain reaches 2,048 records or arena pressure
demands a root). In standalone DRAM, a publication waits on a known copying-out
ancestor; in `CompositeStore`, DRAM is flat and the disk index picks the parent.

**Row retention and compaction.** `Message`, `Anchor`, root, and fork rows stay
retained while held. An `Endpoint` omits its row when an ancestor already holds
a row on the same completed page (a covered child never justifies dropping its
covering parent's row). DRAM and disk retain redundant non-root rows while free
retention headroom (excluding reserved intake) exceeds two continuation rows
(disk counts only committed children). When headroom drops to that floor or an
incoming record needs room, tiers thin unpinned single-child interior `Endpoint`
rows in LRU order (leaving pages intact for descendants; in pool mode, disk
thins redundant rows before handing leaves to the pool; composite spills write
parent rows and truncate later under pressure; manager disk pressure compacts
durable interior `Endpoint` rows whose sole child has a durable row). Startup
prunes childless page-only records and any ancestors they leave childless. DRAM
eviction removes any unpinned leaf standalone, or only durable unpinned leaves
in `CompositeStore`.

### 2.4 The three stores

- **`MemoryStore`** owns an index, slab pool, and transfer handle; `store`
  allocates slabs (evicting under tree policy) and `fetch` uploads resident
  slabs. In warm memory-plus-pool mode, completed pool handovers remain resident
  as clean, cheaply evictable copies serving local restores and descendant
  linking; role promotion, forking, or dropping a covering same-page parent row
  invalidates clean handover so the record re-offers before eviction.
- **`DiskStore`** rebuilds its index on startup and moves records via
  `DiskTransport` (`Staged`, or `shard::Sharded` in
  [Section 2.14](#214-ranks-on-separate-hosts)). `Staged` shares the slab pool
  with `MemoryStore` and owns an independent transfer handle and disk thread.
  For raw device restores, `Staged` reads and verifies replicated shares at
  stored width. Multiple pages can share one staging slot. A replicated row
  spans the full width of separate slots. The mapped copier reads each share
  for every rank, while `read_into` expands replicas for host promotion.
  Concurrent device `fetch` jobs targeting the same immutable segment share one
  open file handle and coalesce `WINDOW_PAGES`-aligned (64-page) windows across
  both raw v1–v3 staging slots and v4 packed `ReadPacked` buffers; windows free
  only after disk read and every attached GPU upload/decode complete, and the
  last user waits for file close before reporting `Fetched` so no read outlives
  the index pin. Under concurrent restores, window scheduling prioritizes
  windows demanded by multiple sibling restores over private tails. Sharing
  covers live `Reading`/`Read` windows only (`skip_pages % WINDOW_PAGES != 0`
  adds at most one partial window); a segment open/read/content error
  (`record_read`) fails all attached restores after drain, while private-segment
  or follower upload errors fail only that restore. Composite `read_into` and
  `read_into_packed` run on a private path.
- **`CompositeStore`** orchestrates `MemoryStore` and `DiskStore` so **memory
  contents stay a subset of disk contents** (counting in-flight writes). `store`
  copies into DRAM and parks the record until maintenance or pressure writes
  those same slabs to disk; if disk reservation fails, the record stays parked
  in DRAM with uncharged chain metadata and a pinned parent until reservation
  succeeds. Records exceeding evictable DRAM stream directly through intake via
  `disk.store`. `lookup` queries the disk index (including parked/in-flight
  entries served from DRAM). `fetch` uploads DRAM residents directly, promotes
  missing nodes via `read_into` into evictable DRAM slabs when the chain fits
  (an interior ancestor sharing its parent's last page owns zero pages and uses
  an empty resident stand-in without reading), or streams directly via
  `disk.fetch` when the chain exceeds DRAM retention without evicting residents.
  Memory evicts only durable records; disk removal deletes the memory copy;
  `ENOSPC`/quota errors retain parked copies and retry after backoff; terminal
  disk I/O errors discard and count them.

### 2.5 Transfers, slabs, and record files

`Transfers` (`helios/src/offload/transfer.rs`) runs one thread per rank on a
lowest-priority stream with a blocking-sync event, expanding page/slot IDs into
addresses off the worker thread, sorting and coalescing adjacent contiguous
`(source, destination)` raw-path descriptors up to the active batch byte limit
(codec jobs bypass descriptor coalescing), and submitting `cuMemcpyBatchAsync`
batches capped at **16 MiB and 4,096 entries** (driver bindings and CUDA < 13.0
per-entry `cuMemcpyAsync` fallback live in `helios/src/cuda.rs`). Failures
report only after stream synchronization.

Transfers use 64-page windows plus the multi-slot row from one startup-mapped
anonymous slab pool (`eos::map_host`). On Linux, `eos::map_host` inspects
`/sys/kernel/mm/transparent_hugepage/{enabled,defrag,hpage_pmd_size}` to avoid
synchronous compaction stalls—advising `MADV_HUGEPAGE` upfront under
`defer`/`never`, skipping advice under `always` + `madvise`/`defer+madvise`, and
otherwise anchoring one shared `anon_vma` and prefaulting PMD-aligned chunks
(`max(16 MiB, hpage_pmd_size)`) while watching `/proc/buddyinfo` (filtered by
`Mems_allowed_list`), fault latency, and `/proc/vmstat` `compact_stall`, falling
back to base pages and issuing one whole-range `madvise` so Linux merges one
contiguous VMA before CUDA registration.

- **Rank replication packing.** After multi-rank copy-out, Selene compares local
  ranks' unpadded page and row bytes independently: identical shares pack into
  existing slots (freeing unused slots) and fan out on restore. Disk spills
  reuse DRAM's decision without re-comparing; disk-only stores decide on the
  first page window and abandon on any later mismatch without publishing.
  Memory-only split pools and pooled records stay per-rank (memory stores with
  replicated records refuse pool announcement; recovered replicated files remain
  local).
- **Maintenance floors.** Allocation preserves `intake_slots` free slots by
  evicting coldest eligible durable records. Composite maintenance starts disk
  writes when `free + clean < 2 × intake_slots + compressing_slots` (bounding
  write-ahead to `2 × intake + 1 largest record`). Warm memory-plus-pool
  maintenance starts pool retirements when
  `free + reclaimable_clean < intake_slots + headroom + compressing_slots`,
  where
  `headroom = clamp(5% of retention_slots, 2 × max(row_slots, 1), 10% of retention_slots)`
  and clean ancestors blocked behind unpersisted descendants are excluded from
  `reclaimable_clean`. Pool-only capture buffers drop moved records immediately
  once unpinned. Undrained copiers leak their mapping at close rather than
  freeing memory under active DMA.
- **NUMA split pool vs registered pool.** Because `cuMemHostRegister` maps host
  memory into every GPU's page tables (1:512 device memory cost), standalone
  memory-only stores without disk or pool split slabs per rank via `cuMemCreate`
  on each device's nearest host NUMA node, restricting `cuMemSetAccess` to that
  rank's GPU and host (falling back to a registered anonymous mapping where
  `HOST_NUMA` VMM is unsupported, such as Windows WDDM and integrated Tegra
  GPUs). Composite and disk stores use one registered mapping so CPU disk
  threads read whole records.
- **Record files and disk I/O.** Files live at
  `<directory>/<identity prefix>-<layout fingerprint>/<consumed:016x>-<digest:032x>.ckpt`.
  Header layouts (v1–v3 raw, v4 packed), replication/role flags, checksum
  segments, and 4 KiB-aligned segments are defined in
  [`selene/src/shared/record.rs`](../selene/src/shared/record.rs) (see also
  [`PROTOCOL.md#14-opaque-checkpoint-envelopes-revision-4`](../selene-manager/PROTOCOL.md#14-opaque-checkpoint-envelopes-revision-4)).
  Raw v3 uses `u32` plane sizes when all planes fit; v1/v2 preserve encoding on
  rewrite. **A binary that does not support a record's version deletes it during
  recovery.** Compaction truncates at the row segment offset; writes stream to a
  `fallocate`-preallocated temp file and rename into place. The loader holds an
  exclusive nonblocking directory lock through shutdown; startup scan validates
  headers, seeds LRU from `mtime`, removes temp files and orphans, and fails
  closed on unreadable `.ckpt` files before deleting anything. On Unix, each
  namespace directory maintains a best-effort CRC32-framed `.catalog` sidecar
  (capped at 512 MiB per namespace outside the checkpoint disk budget, atomic
  rewrites via `.catalog.tmp`) caching trimmed `.ckpt` headers keyed by
  filename and POSIX inode metadata (`dev`, `ino`, `size`, `mtime`, `ctime`,
  `mode`, `uid`, `gid`); matching readable entries skip opening `.ckpt` at
  startup while mismatches/unreadable entries fall back to disk (silent media
  errors with unchanged inode metadata surface at read time).
  `selene/src/disk.rs` drives `io_uring`/IOCP `O_DIRECT` chunked at 8 MiB
  (whole-record v4 writes use `O_DIRECT` via 4 KiB-aligned zero-padded tail
  buffers truncated to exact v4 length before `fdatasync`/rename, falling back
  to buffered I/O only on `EINVAL`; partial streaming writes stay buffered). Raw
  opens coalesce the 4 KiB header and page checksums within a 1 MiB scratch
  buffer (`MAX_TAIL_PAGES`), retrying header-only on failure; raw xxh3 hashing
  fans out across up to 4 scoped threads (`std::thread::scope`) for `>= 4` pages
  and `>= 4` CPUs. Failed ring submissions drain all kernel-owned buffers before
  reporting; undrained shutdown retains worker and buffers.

### 2.6 Durability, shutdown drain, and expiry

- **Crash and `SIGKILL` durability.** Publication and GPU-to-RAM copies do not
  imply disk durability; only temp files renamed into place survive a crash or
  `SIGKILL` (idle waiting does not flush RAM-only records). Records passing the
  disk write-profitability gate reserve disk budget (or park with uncharged
  metadata on reservation failure) and commit under pressure, enabled shutdown
  drain, or protected recapture; records failing the gate stay uncharged unless
  promoted by fork deduplication. When `prefill_saved_ns == 0` (cold unpriced
  paths or scanned records after restart), the write-profitability gate fails
  open until republished.
- **Shutdown drain (`--prefix-cache-drain-on-shutdown[=DURATION]`).** Off by
  default. Saves parked DRAM records to local disk (recent endpoints first after
  required ancestors) or to the pool when DRAM feeds the manager directly,
  accepting bare flag (unlimited), positive duration, or `=off`. When the local
  disk tier is full, the drain may thin redundant rows and evict committed disk
  leaves strictly colder than the incoming DRAM record (never evicting warmer
  committed records or records written during the same drain) only when those
  colder records can cover the incoming record's size. Poll-time background row
  thinning remains disabled during drain, and `close()` enforces blanket
  preservation once the drain completes. Unreserved records that still do not
  fit are skipped; extending the timeout does not increase the disk budget.
  Size container stop grace as normal stop time plus `DRAM bytes / disk write rate`.
  On timeout or write error, shutdown still drains accepted transfers before
  releasing memory.
- **Expiry (`--prefix-cache-max-age DURATION|off`).** Off by default; does not
  apply to the GPU tier. When enabled, publication, admission reuse, completion,
  restore, and child publication refresh last-use timestamps for the record and
  required ancestors in memory only (pool manager copies refresh only on put or
  restore). Recovery uses file `mtime`, so reused un-rewritten disk records may
  expire up to one `max-age` early after restart, and enabling expiry on
  existing files can expire them on the first sweep. At most once per minute,
  model poll walks from the oldest entry, dropping up to 64 expired unpinned
  leaves directly (never cascading them down) and pruning childless page-only
  ancestors.

### 2.7 Scheduler integration

`helios/src/scheduler.rs` and `helios/src/scheduler/sharing.rs` add
`RequestPhase::Inbound` (never selected by `RequestScheduler::plan`) and
two-step admission (`plan_admission*` -> `admit_planned`). On an inbound hit at
consumed count `c` with `n` chain pages under GPU ancestor `A`, the scheduler
reserves resources as if at depth `c`, creates or joins one scheduler-owned
inbound ticket (`n` pages and one snapshot from free lists, pin on `A`, waiting
handles), and starts the request in `Inbound`. `finish_inbound(key, success)`
publishes immediately (`ready_after = completed_fence`) and moves waiters to
`Restore` (freeing duplicate ticket buffers if the key already exists), or on
failure (or delayed fence readiness) returns ticket buffers, retires waiters
cleanly, and returns handles for readmission. Cancelling a waiter leaves the
ticket running so the restored checkpoint still publishes. `take_publications`
drains offered checkpoints; `release_after_shutdown` drops tickets.

### 2.8 Worker integration

`Worker` (`helios/src/server/runtime.rs`) runs `service_store` before planning
each step: polling completions, applying inbound/outbound results, delivering
logical eviction notices (including compaction lineage), refreshing recency via
`reused`, submitting `store` (taking copy-out pins before the next admission),
and retrying capacity deferrals after progress.

Admission prices saved prefill time via the scheduler's read-only prefill-delta
estimator over prepared graph timings (covering terminal/scored variants,
sliding-window tails, atomic spans, and partial fills, with a cold per-token
fallback only before prefill graphs are measured) and compares it against
active restore transfer time (`HostHit::estimated_seconds`, priced from active
inbound rates excluding copier queue, `CopyEngineGate`, and host poll wait so
both sides of `worth_restore` share the same uncontended service-time basis),
fetching when effective transfer time is below half the saved prefill time;
row-only restores (`pages == 0`) track setup/transfer latency separately from
bulk bandwidth. If
a distinct restore key cannot start immediately because the store has reached
its inbound concurrency limit (`!scheduler.has_inbound_ticket(&hit.key)` and
`!store.can_fetch(&hit)` while `store.inbound_in_flight() > 0`), or if GPU
capacity cannot reserve restore buffers while active work, tickets, pins, or
retirement fences can still free them, admission waits within one shared
per-request `RestoreWait` budget as long as
`wait + transfer < 0.5 × saved_prefill` (checking expiry even when resource
counts stay unchanged, keeping store-inbound waiters asleep across GPU steps
and unrelated store events until `StoreEvent::Fetched` or expiry, admitting
other runnable requests meanwhile, and falling back to recomputation on expiry
as `enqueue_rejected` for busy inbound slots or `capacity_rejected` for GPU
capacity, waiting without timeout spinning if recomputation also lacks room).
Requests targeting a key that already has an active inbound ticket attach to
that ticket immediately without needing another store fetch slot. Failed
restores requeue waiters at the front of the pending queue with host lookup
disabled for that attempt.

**Pool lookup ticket ownership.** Each request owns one `LookupTicket`
(`selene/src/pool/lookup.rs`); first lookups start even while capacity is
blocked once prompt scoring completes. The worker clears the ticket explicitly
at admission rather than by dropping `Incoming` (which moves into `Active`).
While queued, tickets survive capacity retries while GPU residency stays at or
above the ticket's offset (a shrink cancels and refreshes at most once per
admission episode before falling back to local lookup); unanswered tickets
replace only when selected for admission. A ticket still pending at admission
stays with the admitted text request until prefill submits: the worker drops it
on prefill submission, on conditioned inputs, or on an answer without a longer
prefix; an answer with a longer prefix triggers one ordinary readmission after
initialization or restoration drains. Candidates are validated against the
request's complete held plan, not GPU residency alone.

Shutdown closes the executor, then closes the store (draining streams, threads,
and bounded writes) before `release_after_shutdown`; any undrained resource
owner stays alive rather than freeing registered host or GPU memory underneath
active transfers.

### 2.9 Loader integration

When any tier is configured, `NativeModel::load`
(`helios/src/runtime_core/model.rs`) runs `Prepare host prefix cache` after
`allocate_caches`: deriving the namespace, resolving settings, locking the disk
directory, mapping/registering the slab pool (or creating split rank pools), and
scanning disk records, then attaching one shared `Binding` to each rank's
`ExecutionManifest` for the model worker to consume once.

### 2.10 Policy and isolation

- **Outbound and recency notices.** Offered checkpoints copy to the first host
  tier; in pool mode records cascade only under pressure. GPU admission hits
  refresh matching host records. On successful terminal publication, the worker
  reports the terminal's direct parent first, then the terminal; completion or
  client stop after progress without terminal publication reports only the
  retained prefix (preemption, errors, and zero-progress cancels emit no
  completion notice). Notices update only the named key's LRU position without
  recreating evicted copies or blocking compaction.
- **Inbound profitability and initial rates.** Restores run when transfer time
  (bytes / tier rate) is below half of replaced prefill time. Initial seeds
  before three completed transfers set the rolling median are `20e9` bytes/s
  (~18.6 GiB/s) for memory (`INITIAL_MEMORY_RATE` in `selene/src/store.rs`),
  `3e9` bytes/s (~2.79 GiB/s) for disk (`INITIAL_STAGED_DISK_RATE`), 400 MiB/s
  for remote pool levels (`selene/src/levels.rs`), and 8,000 tokens/s for
  prefill (`INITIAL_PREFILL_RATE`).
- **Stream, copy-engine, CPU, and I/O isolation.** The model stream never waits
  on an offload event. When a loaded model contains CUDA graphs with in-graph
  peer-to-peer Copy Engine nodes (`Node::Copy` with `Memory::Peer`), or runs on
  a single-host PCIe multi-rank topology (lacking all-pairs NVLink) whose
  kernels, memsets, batch memory operations, globals, or pointer tables access
  `Memory::Peer`, a
  per-model `CopyEngineGate` serializes offload Copy Engine batches against
  gated peer-access graphs (120 s drain bound); models without gated graphs stay
  ungated. `CopyEngineGate` separates latency-critical inbound H2D restores
  (`OffloadPriority::Urgent`, 16 MiB batches, bounded fairness wave every 4
  peer-copy admissions blocking new background D2H admissions while urgent
  batches are active or waiting) from opportunistic outbound D2H checkpoint
  captures (`OffloadPriority::Background`, 4 MiB default gated quanta,
  configurable via `--prefix-cache-background-batch-bytes` /
  `[prefix_cache] background_batch_bytes` across `1M..=16M` for raw transfers,
  CPU-codec staging, and GPU-codec page batches, or one unit for GPU-codec pages
  or rows exceeding the configured quantum, running immediately during idle gaps
  and tracking an independent 64-credit peer streak normalized by `4 ms` nominal
  peer steps (calibrated to SM120 Blackwell PCIe TP single-request decode step
  latency, ~3–4 ms, so urgent restores never reset a waiting background
  countdown, fast decode steps keep the exact 64/4 cadence, and longer
  prefill/batched steps yield on wall time rather than waiting 64 long graphs).
  Once a waiting background capture reaches its streak budget (or in a
  peer-free gap), at most 2 urgent waves or unqueued urgent admissions may
  preempt it before it earns a bounded wave; when GPU cache unpin pressure,
  outbound store queue/slab backpressure (`StoreReason::Queue` or
  `StoreReason::Slabs`), or a remote pool export (`ExportRequested`) is active
  (`set_background_urgent(true)`, sustained until saturated outbound in-flight
  captures finish draining), background captures promote to the 4-credit
  streak, strict 1:1 wave alternation with urgent restores, and a duty-cycle
  wave window (`1/5` of peer-active time, capped at `8 ms`, staying sub-step
  `<= 3.2 ms` after 4 fast decode steps and bounding pause after `>= 40 ms`
  prefill/batched steps) that allows consecutive configured quanta (and
  immediately queued outbound windows) inside one lease while yielding at the
  next quantum/D2H boundary (at most one configured batch quantum, plus
  inter-chunk CPU emission on retained GPU-codec urgent waves) to waiting or
  active urgent H2D restores or gate demotion. Non-urgent background captures
  remain strictly single-quantum per wave to preserve low-concurrency decode
  isolation.
  When a gated submission fails after cross-rank commit or an executor closes
  (including on `RankExecutor` drop) without confirming GPU drain,
  `CopyEngineGate::poison` terminally blocks all waiting and future peer-graph
  and offload admissions before Rust `PeerGraphGuard` leases drop. Offload
  threads run at `SCHED_BATCH` with positive nice on Linux (inherited by scoped
  hashing helpers) or `THREAD_PRIORITY_BELOW_NORMAL` on Windows. Idle inbound
  polling runs at `50 µs` (`2 ms` otherwise); idle multi-host disk peers sleep
  on `poll(POLLIN)` on Unix (`1 ms` otherwise). Direct I/O isolates the OS page
  cache from normal record writes; all queues and slab pools are fixed and
  bounded at startup. Manager write-back workers and 270 s shutdown budgeting are
  specified in
  [`selene-manager/README.md#sizing-lifecycle-and-recovery`](../selene-manager/README.md#sizing-lifecycle-and-recovery).

### 2.11 Configuration and defaults

CLI flags and configuration-file precedence are defined in
[CLI design](cli-design.md); all Prometheus metrics are defined in
`helios/src/server/metrics.rs`. Host retention is off by default until the
Section 4 isolation thresholds hold for derived defaults. Non-obvious rules:

- **Disk limit default:** when `--prefix-cache-disk` (`[paths] prefix_cache`) is
  set without `--prefix-cache-disk-limit` (`[prefix_cache] disk_limit`), the
  limit defaults to **10% of free space** on that filesystem at startup; an
  explicit `0` disables disk without creating the directory. Checkpoints and CPU
  input records share this limit and directory lock.
- **Strict `[prefix_cache]` schema:** unknown keys in `[prefix_cache]`,
  including `disk_transport`, are rejected at startup.
  `LoadOptions::prefix_cache` (`PrefixCacheOffload`) carries memory, disk
  directory/limit, compression, shutdown drain, max age, and pool options;
  `LoadOptions::prefix_cache_background_batch_bytes` carries the optional
  `1M..=16M` gated background D2H batch quantum (default 4 MiB).
- **Startup and metric nuances:** `Prepare host prefix cache` reports slab
  size/slots, separate `allocate` or `populate`/`register` times, CPU input
  limits, directory, disk limit, scanned records, `staged` transport, and `scan`
  duration. `flare_host_cache_slots_*` counts pages, row pieces, and staging
  slots together (including intake); deferred `Slabs` retries skipped by
  `can_retry_slabs` do not increment `flare_host_cache_store_skipped_total` or
  `store_reasons_total`; lookup cost histograms
  (`flare_host_cache_missing_tokens`, `estimated_transfer_ns`,
  `estimated_prefill_ns`) record once per resolved admission decision rather
  than on deferred retries, and `enqueue_rejected` counts both direct
  `store.fetch` refusals and requests whose inbound-slot wait expired; disk
  gauges separate ready records (`disk_records`/`disk_bytes`) from uncommitted
  reservations (`disk_reserved_*`). Terminal `CopyEngineGate::poison` surfaces
  as `ExecutionError::Poisoned` on failing offload or peer-copy operations.
  Background copy-gate visibility is exposed via
  `flare_host_cache_background_gate_wait_nanoseconds_total` (contended condvar
  wait time), `flare_host_cache_background_gate_quanta_total` (executed gated
  background D2H batch quanta: initial lease acquisitions plus continued
  urgent-wave quanta), and `flare_host_cache_background_batch_bytes` (configured
  quantum in bytes; `0` when ungated). Outbound queue retry promotion is
  covered by the Linux-only `capture_pressure_tests` real-`DiskStore` suite and
  `phase_tests` ancestor-ordering regressions.

### 2.12 Invariants

- Only published, GPU-ready checkpoints copy out; their bytes are immutable and
  require no model-stream ordering.
- A checkpoint stays GPU-pinned for the whole copy-out, excluding leaf eviction
  and ancestor compaction.
- Inbound destination IDs come from scheduler free lists whose last GPU use
  passed a completed fence; ticket resources remain scheduler-owned until
  `finish_inbound`.
- Index nodes stay pinned while any transfer reads or writes their slabs or
  files; failures report only after the stream or batch drains.
- Restored endpoints match row and page prefix; GPU ancestor pages stay resident
  and only the missing suffix uploads.
- Compression is strictly lossless; state is never requantized.
- Record files key on namespace identity plus layout fingerprint; incompatible
  state never restores. Each directory holds one exclusive process owner for its
  full I/O lifetime.
- In `CompositeStore`, memory contents are a subset of disk contents (counting
  in-flight writes) and memory evicts only durable records.
- Slab allocation never blocks; unsatisfiable allocations fail their job.
- The model stream never waits on offload; the worker waits only for a bounded
  in-flight offload batch (at most 16 MiB for inbound H2D restores or the
  configured 1M..=16M quantum, default 4 MiB, for gated outbound D2H captures,
  or one unit for GPU-codec pages or rows exceeding that quantum) to drain
  before launching a gated peer-access graph. If a gated
  submission fails post-commit or executor teardown does not confirm GPU drain, `CopyEngineGate` is
  terminally poisoned so dropping Rust leases cannot admit new Copy Engine
  batches while peer-copy graphs remain live. Stalled peer sockets fail their
  job instead of delaying the worker.
- A transfer whose completion cannot be reported stops the store and worker so
  IDs and pins are never reused or released.
- Offload issues are bounded and run below serving thread priority.
- Steady-state serving allocates no device or pinned memory and keeps persistent
  transfer and disk threads fixed from startup (apart from short-lived scoped
  page-hashing helpers).

### 2.13 Reusable CPU inputs

Source-description records map encoded image keys (encoding, bytes, preparation
settings) to semantic identities (decoded representation including alpha, CMYK,
and resize mode under a versioned domain) and geometry; prepared-input records
map semantic identity to serialized CPU tensors. The frontend describes inputs
and validates budgets before admission without resizing or patch building.
Admission selects inputs whose token dependencies extend past the reused
checkpoint, grouping whole images into feature-storage windows materialized by a
bounded CPU worker (vision requests wait while unrelated requests run; chunked
prefill consumes one window per private GPU snapshot/restore boundary).

CPU records live in ordinary host memory with active leases charged until
released, a bounded serialized-record window derived from prepared graph image
buffers (including at warm `0`), and a fixed 4,096-record / 1 MiB disk index
accounted before GPU cache sizing. CPU preparation holds at most one image
tensor result across queued work, delivery, and packing; cold decoded sources
share a one-use allowance of `max_image_pixels × 8` bytes (overflows keep
encoded bytes and re-decode only if needed), accounted even when host retention
is disabled.

Versioned `.input` files use bounded lengths, checksums, and atomic replacement
independently of `.ckpt` files; misses or corruption fall back to the original
source, concurrent lookups share disk reads, and source locks avoid duplicate
decoding. Startup fails closed before removing temporary, corrupt, or
over-budget `.input` files if scanning cannot determine disk usage or if removal
fails; valid files admit in lexicographic path order up to count and budget
bounds. An unremovable failed temp file keeps its reservation charged and halts
further input disk writes until restart. Checkpoints and `.input` files share
disk reservations while remaining semantically independent: evicting either
never invalidates the other, and preemption or failed restores re-derive plans
from original sources. With host retention disabled, fully covered inputs still
skip tensor preparation and vision replay after semantic identification.

### 2.14 Ranks on separate hosts

For multi-host cores running one process per rank, each host stores its own
rank's planes and row in its local record directory using the ordinary format
(identical filenames across hosts; packed lengths can differ). The layout
fingerprint includes rank and world size. Warm memory retention is refused
(`--prefix-cache-memory` must be `0`).

Rank 0's `DiskStore` owns indexing, sizing (bounded by the minimum disk limit
across ranks), eviction, and planning via `shard::Sharded`, mirroring every
store, fetch, truncate, and unlink to each peer over a dedicated TCP link and
completing only after every rank finishes. On partial store failure, rank 0
unlinks files written by succeeding ranks before reporting failure (propagating
cleanup unlink errors). A partially succeeding replacement invalidates the old
entry (unreadable unless covered by a GPU prefix, retaining parent links and
replacement size charge until reclaimed); if all ranks fail before replacing,
the prior record remains readable.

Per-connection writer threads keep the worker nonblocking (full queues fail
jobs). Any peer disconnect or job timeout during an outstanding job
**fail-stops** the transport and worker without reporting job failure,
preventing in-use GPU IDs on peers from returning to free lists.

Ranks join after RoCE transport setup and before the execution protocol starts:
peers open their own `Staged` transport before reporting scans; all ranks must
enable or disable disk uniformly. Rank 0 listens on a wildcard address, gives
each peer its rendezvous local address and nonce, verifies peer
address/nonce/rank/geometry fingerprint (failing mismatched per-rank
geometries). Each rank offers only locally readable records. Rank 0 intersects
logical headers (ignoring fingerprint, row checksum, and physical packing),
keeps rows only when every rank holds them, and drops orphaned descendants.
Before indexing, every rank removes excluded files, truncates rows to match the
agreement, and charges its disk budget for the surviving bytes. If rank 0's
copier cannot read an agreed file, startup fails without deleting that file.
On shutdown, peers retain transport, threads, and staging together and
exit with error if drain cannot be confirmed. Event framing preserves `ENOSPC`
deferral and prioritizes `record_read` errors across ranks; result codes and
trailing `excluded_wait` nanoseconds require identical builds across ranks.

### 2.15 Sharing through a pool

`--prefix-cache-pool ADDRESS` attaches the instance to `selene-manager` (see
[`selene-manager/README.md#network-and-rdma`](../selene-manager/README.md#network-and-rdma)
for address forms, TLS trust, warnings, and experimental RDMA). The manager's
`--name` salts scope and instance IDs (`instance_id` hashes sorted GPU UUIDs,
stable across restarts), while on-disk record directories remain pool-name
independent. Without `--prefix-cache-pool`, no sharing code runs. Pooled
instances always consult local tiers first.

**Mandatory startup attachment and budget approval.** `Reach prefix cache pool`
probes `Hello` before weight loading; `Wait for prefix cache pool` then attaches
once before GPU cache sizing (30 s `STARTUP_WAIT` for `Hello`, separate 40 s
session-opening allowance, registration time excluded). Timeout, refusal,
registration failure, or budget rejection fails startup. Selene's `PoolBuilder`
owns pool identity, attachment, and registration-plan accounting; before any
CUDA registration, the complete Hello registration plan (same-host manager arena
plus staging, or remote private staging) must fit both host and GPU budgets:

- Host supply is available physical memory minus future local host allocations
  and—unless an explicit `--memory-limit` overrides implicit reserves on an
  integrated GPU—a scaled service allowance (`64 MiB` at `<= 16 GiB` total RAM,
  `min(2 GiB, total / 32)` above `16 GiB`) plus 5% of total RAM.
- Every GPU is charged 1/512 of each registered region (rounded up separately
  per region); integrated GPUs also share the host-byte charge once per host.
- Exceeding either budget or failing to observe host supply registers nothing
  and fails startup with required vs available bytes.

Startup registrations require identical host and CUDA addresses and persist
across manager restarts whenever `regions_generation`, paths, and sizes match
(clients drain prior copies before reconnecting; managers hold reused regions
under
[`PROTOCOL.md#86-persistent-shared-regions`](../selene-manager/PROTOCOL.md#86-persistent-shared-regions)).
A mismatch disables the pool with one warning until instance restart.

**Worker hooks and transfer policy.** `PooledStore` coordinates nonblocking
worker hooks:

- **Exports and counterfactual headroom:** `ExportRequested` runs atomically on
  the worker (`Busy`/`NotFound`/`ChainGap`/`NoHeadroom` -> `pin_checkpoint` ->
  `export_pinned`; `ExportEnded` is the sole unpin, and undrained exports keep
  their pin). The store refuses chains exceeding `reserved_bytes` (`NoWindows`).
  `RequestScheduler::export_fits` and
  `PrefixCheckpointCache::reclaimable_if_pinned` check read-only whether free,
  retiring, and reclaimable pages/rows with the export pinned still cover the
  next step of every running decode plus the next eligible request (using exact
  admission reservation and alias arithmetic).
- **Evictions:** logical retirement (leaf or compaction with heir) queues
  notices sent via `HostStore::evicted` before the next `store`; queue overflow
  triggers `evictions_lost` resync.
- **Lookups and deadlines:** `begin_lookup` starts asynchronously; `lookup_for`
  combines local hits with ready pool candidates. A pending lookup holds
  admission up to its grace period—2 ms locally, or
  `clamp(4 × RTT, 2 ms, 250 ms)` over the network—after which admission proceeds
  locally while retaining the pending ticket for one readmission on a longer
  prefix (Section 2.8). Claims budget 10 s setup (clamped to manager's 30 s
  default) plus bytes at 8 MiB/s (requester adds 12 s plus allowance for queued
  restores ahead), alongside the 3 s no-progress timeout.
- **Eviction cascade and disk-queue fairness:** records cascade DRAM -> local
  NVMe -> manager under pressure, retaining sources until acceptance. In
  `Staged::pump_all`, inbound restores run before outbound writes, then
  unlinks/truncates; after `MAINTENANCE_DEFER_LIMIT` (`8`) consecutive passes
  where maintenance lost queue slots, the next pass reserves one slot for
  maintenance so reclamation stays bounded. Pool `INVALID`/`OVERSIZE` puts
  discard the source; `BUDGET`/`INFLIGHT` retain selection for one retry after a
  fixed 50 ms backoff then discard; other failures keep records local and retry
  after progress or backoff. Single-source restores fall back only to an
  equivalent local copy after drain, never replanning other pool sources.
- **Remote staging and multi-host pools:** against a remote manager, the
  instance registers private staging of
  `(claim_slots + max_open_puts + export_slots) × window_credits` slots (16
  default), each `max(4 MiB, page_record, row_record)` (`>= 64 MiB`). Copy
  priority is fixed (neighbour GPU, host DRAM, host NVMe, remote NVMe) with no
  synthetic startup transfers; failed and row-only restores do not update rates.
  For multi-host pooled instances, rank 0 owns the session and peers run rank
  agents (all ranks must approve and register before cache sizing; local
  retention is disk-only; internal pool links carry secrets and tokens in
  plaintext on the cluster fabric).
- **Pool-only capture buffer and shutdown drain:** with only a pool and all
  ranks in one process, Flare registers a CPU-readable capture buffer of
  `max(automatic_intake, min(gpu_pages, ceil(max_seq / page_tokens)) + row_slots)`
  bounded by host budget, capping GPU page capacity so one full chain plus one
  row fits (failing `host budget cannot hold a full pool capture` if even the
  minimum cannot fit). Up to 4 completed leaves retire concurrently while the
  manager accepts puts; multi-host pool-only instances only restore.
  DRAM-to-pool shutdown drain skips clean handed-over records, stops early when
  the manager cannot accept, and cancels unfinished puts before closing the
  copier.

## 3. Crate boundaries

| Component | Location | Responsibility |
|---|---|---|
| OS primitives | `eos/` (`flare-eos`) | Host mappings (`map_host`), direct/overlapped I/O, locks, thread priorities, free space. |
| Host tiers and pool client | `selene/` (`flare-selene`) | `HostStore`, geometry, slab pool, index, `.ckpt`/`.input` formats, disk thread, local/sharded stores, codecs, pool client. |
| CUDA and worker glue | `helios/src/offload/`, `helios/src/{cuda,scheduler,server/runtime,runtime_core/model}.rs` | Per-rank transfer threads, CUDA registration, `CopyEngineGate`, GPU codec engine, scheduler tickets, worker/loader hooks. |
| Pool manager | `selene-manager/` | Shared index, claim/window broker, DRAM/NVMe store, TCP/TLS/RDMA data channel ([`README.md`](../selene-manager/README.md)). |

## 4. Validation

Any correctness failure blocks performance claims.

Host-tier CPU tests (`FLARE_OFFLOAD_TEST_DIR` or `TMPDIR` for `O_DIRECT`,
skipping if refused):

```sh
cargo test --manifest-path selene/Cargo.toml --features test-support
cargo test --manifest-path helios/Cargo.toml --features runtime-core,server --lib
```

Add `--all-features` on `helios` to include `roce`/`rdma` (`libibverbs`).
Core-backed GPU tests verify byte-exact pages/rows, multi-window transfers,
eviction, bounded streaming, and restarts (one core at a time, following
`helios/src/runtime_core/event_tests.rs`):

```sh
CUDA_VISIBLE_DEVICES=0 FLARE_OFFLOAD_TEST_CORE=/path/to/core.safetensors \
FLARE_OFFLOAD_TEST_DIR=/path/to/offload-tests \
cargo test --manifest-path helios/Cargo.toml --all-features offload:: -- --ignored --test-threads=1
```

HTTP end-to-end offload regressions (against a Qwen TP1 core with ordinary and
MTP5 graphs; use a dedicated `--basetemp` path):

```sh
cargo build --release --manifest-path flare-cli/Cargo.toml
CUDA_VISIBLE_DEVICES=0 FLARE_RUN_CUDA_TESTS=1 \
FLARE_OFFLOAD_TEST_CORE=/path/to/qwen-tp1-mtp5-core.safetensors \
.venv/bin/python -m pytest tests/server/test_prefix_cache_offload.py -q \
  --basetemp /path/to/offload-tests/http
```

End-to-end model cache, multi-host sharded, and serving-isolation qualification
drivers live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
The isolation thresholds below gate derived host defaults (Section 2.11) and any
change of default disk transport:

| Measurement | Workload | Metric | Threshold |
|---|---|---|---|
| Decode latency under copy-out | concurrency 4, continuous short exchanges of 256-token prompts and 64-token answers for ten minutes, the maximum publication rate | per-token latency p50 and p99 from HTTP observation timestamps; tokens per second | within 2% of baseline |
| Decode latency under inbound | three requests decoding at 64K context while a fourth restores a 100K-token prefix from disk | the same | within 2% of baseline |
| Prefill throughput under copy-out | 32K-token prompts admitted back to back | prefill tokens per second | within 2% of baseline |
| Speculative round time | the first workload | round GPU time from `/metrics` | within noise |
| Inbound latency | 8K, 32K, and 100K token prefixes, through each store and transport | admission to `Restore` submission | reported beside the prefill time of the same prefix |
| Copy-out bandwidth | per rank, each transport | bytes per second from store counters | reported |

**Wall-clock vs active-time rate accounting.** Across all stores, observability
gauges (`StoreStats.inbound_rate`, `StoreStats.pool_inbound_rates`) report
**wall-clock** end-to-end transfer throughput so operators see live contention,
while restore admission pricing (`HostHit::estimated_seconds`, `worth_restore`,
`RestoreWait`), GDSF offload-cost hints (`StoreStats.active_inbound_rate`),
pool-vs-local degradation ranking, and write-side spill profitability use
**active** transfer time (`Reply::active_elapsed`, slowest participating rank
from worker dequeue to reply—including codec and stream sync, excluding copier
queue wait, `CopyEngineGate` wait, and host poll delay). On `DiskStore`,
`bytes_in` credits restored payload bytes per completed fetch (raw for v1–v3,
compressed for v4, including coalesced followers), while `inbound_rate` divides
uncompressed checkpoint bytes by fetch wall time and `active_inbound_rate`
divides by `elapsed - excluded_wait` (tracking copier-queue backpressure once
staging windows finish reading from disk); coalesced followers joining an
in-flight shared segment update both rates only downward so pre-staged windows
never inflate bandwidth while slowdowns still lower them (`CompositeStore`
tracks `disk_inbound_rate` over `read_into`/`read_into_packed` completions and
pairs it with `MemoryStore::active_inbound_rate`). `DiskStore` and
`PooledStore` subtract non-overlapping copier wait `excluded_wait`, with
`Sharded` computing collective wait from the slowest rank's active duration so
slow peer disks are never masked. In multi-process pooled deployments,
`RankAgent` forwards inbound copier wait via the trailing `excluded_wait` ns
field on `Msg::WindowDone` and `Msg::Done` (requiring matching builds across
rank processes; mixed-build peers fail frame decoding and close the rank link):
lockstep shared-memory ranks estimate copier-busy wait by summing
`episode_wall.saturating_sub(episode_active)` across busy episodes capped by
reported waits, and independent data-channel peers use per-rank
`elapsed - excluded_wait` from claim grant (as in single-process restores,
copier wait overlapping upstream source/storage/network readiness across
pipelined windows remains in estimated excluded wait). Genuine storage,
decode, or uncontended network slowdowns stay in active time and still
suppress unprofitable restores and spills.

## 5. Known limitations

- Disk compaction does not propagate to a memory copy; its row slots stay
  allocated until the memory copy is evicted.
- A publication naming a stale memory copy pinned by an in-flight upload is
  skipped rather than rewritten.
- Shutdown deadlines apply separately to pipelines, disk workers, and CUDA
  transfers, so total shutdown time can exceed one drain deadline.
- `bytes_out` counts every completed memory copy, including copies later refused
  by the disk limit; `stored` counts only records that reached disk.
- Separate-host ranks retain local records on disk only; warm memory is
  unsupported.

## 6. Designed, not implemented

- **GPUDirect Storage (`Direct`) transport:** lazy `libcufile.so`
  `DiskTransport` registering per-rank VMM allocations for 4 KiB-aligned
  `O_DIRECT` batch DMA (`cuFileBatchIO*`, 16 MiB cap, `nvidia-fs` required,
  compat mode forbidden via `CUFILE_ENV_PATH_JSON`, GPU checksum reduction),
  gated on Section 4 isolation and fabric-bandwidth measurements.
- **Derived host defaults:** `.prefix-cache` directory beside the core, derived
  memory/disk sizes (disk-only on integrated GPUs), and measured rate seeds,
  gated on Section 4 thresholds.
- **GPU cache split:** restore a compacted ancestor's row onto its child's
  resident pages without copying pages.
- **Page-granular GPU matching** (depends on low-cost row refetch) and
  **speculative continuation prefetch**.
