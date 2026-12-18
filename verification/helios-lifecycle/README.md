# Helios lifecycle verification

TLA+ models, Rust observed-edge conformance tests, Kani sequential proofs, and scoped `cargo-mutants` checks verify Helios ownership, rank coordination, cache retention, speculation accounting, offload/async transfers, and validator arithmetic without a GPU or model checkpoint.

## Run the check

Prerequisites: Java 11+ (CI in `.github/workflows/formal-verification.yml` uses Java 21), [TLA+ tools 1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4), Python 3, Cargo, `protoc`, CMake, and a C compiler (for Helios's `server` feature / `libjpeg-turbo`).

```sh
python3 verification/helios-lifecycle/check.py --tlc-jar /path/to/tla2tools.jar
```

Use `--java /path/to/java` when Java is outside `PATH`. Use
`--target-dir /path/to/build-directory` to isolate Cargo outputs from another
worktree. Use `--jobs N` (`-j N`) to bound parallel TLC and Rust test workers
(defaults to `min(os.cpu_count(), 32)`). Tool failure, a timeout, a Rust
assertion, or a TLC violation fails the command. Temporary TLA modules and test
inputs are removed on exit.

In an idle worktree, add `--mutations` to check deliberate Rust faults in
retirement fencing, generation validation, unconfirmed drain, rank readiness,
rank completion, commit dispatch, inherited cache fences, offload aggregation,
speculative pending bounds, and full-lane page reservation. The runner
temporarily edits the corresponding Rust source, requires each
fault to trigger its corresponding behavioral assertion, restores the source,
then reruns the unmodified implementation and its TLA+ conformance check.
It also checks that premature cancellation release in a temporary copy of the
model violates `QueuedReferencesRetainOwnership`.
Additional model faults check early rank commitment, early queue removal, and
ownership release after partial dispatch failure, lost inherited fences, and
speculative pending bounds, and publication before checkpoint-copy completion.

## Scheduler ownership

`Lifecycle.tla` checks two request slots, two queued submissions, four submission
identities, and two generations per slot. Its initial state represents two
requests ready for ordinary decode. A slot is free, live, or retiring. Each
submission retains its fence,
participating slots and generations, whether it sets a feedback barrier
(`barrier = 1`, preventing subsequent submissions from queuing behind it), and
whether it is a prefill step (`prefill = 1`).
Completion consumes the oldest submission.

| Model operation | Rust implementation |
|---|---|
| `Admit` | `RequestScheduler::admit` and `admit_planned` in `helios/src/scheduler.rs` |
| `Commit` | `RequestScheduler::commit` |
| `Complete` | `RequestScheduler::complete_inner` and `advance_retirement` |
| `Cancel` | `RequestScheduler::cancel` and `retire` |
| `FinishForPark` | `RequestScheduler::finish_for_park` |
| `ToggleGrammar` | `RequestScheduler::set_grammar_constrained` |
| `UnconfirmedDrain`, `ConfirmedDrain` | `RequestScheduler::release_after_shutdown` |

The invariants require ordered completion, retained ownership and generation
identity for every queued reference, retirement through the last-use fence,
trailing feedback-barrier placement (`FeedbackIsExclusive`: no submission
queues behind a `barrier = 1` entry, and a `barrier = 1` entry may occupy queue
slot 2 only behind a `barrier = 0` slot 1 when either both entries are prefill
steps or the `barrier = 1` entry is a non-prefill step whose slots are disjoint
from slot 1's members, the state-lifecycle chaining of `Init`, `Restore`,
`Resume`, and `Snapshot` behind non-blocking text work), and exclusive feedback-barrier
enforcement whenever a live grammar-constrained slot is queued
(`GrammarRequiresFeedbackBarrier`: `barrier = 1` and `Len(queue) = 1`).
`ToggleGrammar` flips a live slot's grammar-constrained bit only while that slot
has no queued submission, and `Commit` requires `barrier = 1` and an empty queue
whenever any selected slot has `grammar[s] = 1`. Submission and generation bounds stop
further allocation; identities never wrap. Failed drain is a permitted stutter.
Confirmed drain clears ownership and grammar flags but does not prohibit later
admission through the scheduler API.

The Rust test `scheduler::lifecycle_tests::scheduler_matches_lifecycle_model`
warms two real requests through initialization, prefill, and prompt snapshots.
It normalizes the completed warmup fences to zero, then explores operation
sequences through depth 12 and four further submissions. Re-admitted requests
use the ordinary preparation stages. Equivalent test states are pruned using
selected request, submission, retirement, resource, and statistics fields.
This is bounded conformance testing, not exhaustive Rust-state exploration.

Each operation emits its before state, action, and after state. The runner writes
these observed edges into a temporary `Observed.tla` module whose `Observed.cfg`
retains every `INVARIANT` from `<module>.cfg` alongside `INVARIANT Corresponds`.
TLC steps `state` across each observed `before` and `after` projection and checks
every edge with `AllowedEdge`, which checks exact projection round-trip,
`ObservedSafe` (type and safety invariants) on both endpoints, and the same
transition definitions as `Next` in the exhaustive model. Model and Rust state
are connected through an 18-integer
projection containing submitted/completed fences, slot phases, generations,
last-use fences, queue fences, participant masks, feedback barriers,
per-slot grammar-constrained flags, and per-queue prefill flags.
Queued generations are checked directly against the real submission lanes in
Rust; the projection reconstructs them from the retained slot generations.

Rust assertions also check disjoint free/live/retiring private pages and
snapshots, exact resource retention across cancellation, queued generations,
pending submission counts, stale handles and plans, malformed generation
completions, and duplicate or out-of-order completion rejection. Retained plans
exercise commit rejection with a full window or pending feedback barrier. Rejected
operations preserve the test's observed state.

## Response ownership

`ResponseLifecycle.tla` checks three reusable response cells, two host admission
permits, and one- or two-choice generation groups. Each response has independent
producer and reader owners, a bounded event queue, publication and consumption
counts, cancellation, and a terminal marker. A group retains its entire permit
reservation while any producer or reader in that group survives. Producer
retirement and reader release are separate actions; reading an event does not
release admission. Cells and group reservations can be reused without an
admission-count cutoff.

The invariants independently derive required admission from the owner sets and
compare it with observed semaphore availability. They also require event
conservation while a reader survives, bounded total retained events, and
cancellation of a producer whose reader was dropped. A live reader can also set
cancellation while retaining its queued events and admission reservation, then
receive a terminal event. The producer contract allows two nonterminal events
and one terminal event per response, with queue capacity five. It does not prove
the scheduler's output-limit arithmetic, payload byte sizes, or Tokio's internal
queue implementation.

`server::runtime::phase_tests::response_lifecycle_tests::native_responses_match_lifecycle_model`
replays operation sequences through depth ten against production
`ModelRuntime::generate_many`, `Incoming::emit` and `fail`, native event receivers,
`Generation::cancel`, and the `Incoming` and `Generation` destructors. It observes
semaphore permits, actual producer/reader ownership, and queue lengths. A
28-integer projection contains available permits, three group reservation sizes,
and each cell's group, producer, reader, publication, consumption, queue, terminal,
and cancellation fields. All observed edges are checked against
`ResponseLifecycle.AllowedEdge`.
Equivalent projected states are pruned; this is bounded conformance, not
exhaustive exploration of all Rust state. Repeated grouped admission and release
also exercises reuse of the same runtime.

The runner separately drives worker completion through synthetic completion
records to check that unread output releases model slots while retaining host
admission, including a reasoning continuation. An HTTP test checks all four
streaming protocols while terminal frames retain ingress admission after native
generation handles have been released. These checks exercise the production
host paths without a GPU. HTTP encoder state is outside the TLA+ projection.
The non-streaming JSON path releases admission before its serialized body is
consumed. The response ownership model does not cover that path.

Response mutations remove either producer or reader permit ownership, undercount
a generation group's admission, shrink the queue below its promised budget, and
release a model reservation when only its producer has retired. Each fault must
fail the corresponding Rust assertion or TLA+ admission invariant.

## Rank coordination

`RankProtocol.tla` checks two submissions, six graph identities (`0 = Decode` or
`Speculative`, `1 = Prefill`, `2 = TerminalPrefill`, `3 = DiffusionDenoise`,
`4 = DiffusionDenoise` declaring `output_bindings`, and `5` = a state-lifecycle
graph: `Init`, `Restore`, `Resume`, or `Snapshot`), and three ranks.
Readiness is tracked for both peers; completion is tracked for every rank.
Preparing frames occupy execution-window slots. A second reservation requires
the preceding frame to be committed and non-blocking (`barrier = 0`).
Feedback-dependent frames (`barrier = 1`, including all `TerminalPrefill` and
`output_bindings` frames) occupy the window exclusively unless they chain in
queue slot 2 behind a matching committed non-blocking predecessor: `Prefill` or
`TerminalPrefill` behind `Prefill` (`graph = 1, barrier = 0`),
`DiffusionDenoise` without `output_bindings` (`graph = 3`) behind
`DiffusionDenoise` (`graph = 3, barrier = 0`), or a state-lifecycle graph
(`graph = 5`, always `barrier = 1`) behind `Decode`, `Speculative`, or `Prefill`
(`graph \in {0, 1}, barrier = 0`). The protocol model admits the
state-lifecycle chain whenever its predecessor matches; request-slot
disjointness is a scheduler precondition (`plan_requires_empty_queue`) checked
in `Lifecycle.tla`. Graphs with `output_bindings`
(`graph = 4`) always drain the queue before launch (`Len(queue) = 0`) and set
`barrier = 1` so single-buffered readback storage cannot be overwritten while a
copy is in flight. Queue removal requires every rank's completion for the oldest
frame.

The Rust tests call the private helpers in
`helios/src/execution/threaded/protocol.rs` shared by
`TensorParallelExecutor` (`helios/src/execution/parallel.rs`) and
`ThreadedExecutor` (`helios/src/execution/threaded.rs`).
The 15-integer projection contains submission/removal counts and each pending
frame's fence, graph, barrier, readiness mask, commitment marker, and completion
mask. TLC checks observed helper transitions against `RankProtocol.AllowedEdge`.

`DispatchRing.tla` checks `ThreadedExecutor`'s two-slot lock-free `DispatchRing`
across three ranks (rank zero plus two peers) and three epochs, covering
two-deep pipelining, explicit post-commit local CUDA launch (`LaunchingLocal`),
backpressure cancellation, parity-slot reuse while an earlier committed frame
remains in flight, peer validation failure during a pipelined second step,
post-commit local submission failure, and in-flight drain before close.
It also covers up to two asynchronous KV page migrations published through the
ring's migration job slot. Rank zero publishes a migration between steps while
frames remain in flight and tracks at most one migration at a time
(`InFlightThreadedMigration`); each peer starts the copy without blocking its
loop, keeps observing steps, and replies from its loop or, after drain, once its
frames have drained. A reply covers success and drained copy failure alike. An
undrained copy failure replies and then exits the peer, which drains submitted
frames and abandons; rank zero then fails the migration, poisons, and drains the
surviving peers. When rank zero's migration response deadline expires while a
peer has not replied and no peer has exited, rank zero likewise poisons and
drains the peers; a peer still copying replies after its frames drain and
closes only once its copy finished. Rank zero completes a migration only after
every peer replied, and it requests a clean drain only once no migration is in
flight.
Invariants require every-peer readiness before commit (`CommitRequiresEveryPeer`),
peer `Commit` publication before rank-zero local CUDA launch
(`CommitBeforeLocalLaunch`), conflict-free parity-slot reuse (`SlotReuseSafe`),
observation of committed decisions before drain (`NoStrandedCollective`),
draining in-flight GPU work and in-flight migrations before peer close
(`NoAbandonedInFlightWork`), bounded ordered execution windows
(`WindowAndOrder`), one unacknowledged migration at a time with completion only
after every peer reply (`MigrationSerialized`), and no step prepared after an
undrained peer migration failure (`UndrainedMigrationStopsServing`).

`execution::threaded::tests::dispatch_ring_matches_model_edges` drives both live
multi-thread runs of the production `coordinate_step` orchestrator (including a
blocking cross-rank collective barrier) and the complete reachable state graph
of the `DispatchRing` atomics and `drain_outstanding_frames` helper across two
peers, three epochs, and two migrations, emitting a 24-integer projection
checked against `DispatchRing.AllowedEdge`. The exploration must publish a
migration while frames are in flight, drain a peer whose migration is still in
flight, fail a peer migration undrained, and expire rank zero's migration
response deadline with a reply missing. TLA+ model mutations, a synthetic
observed-edge `SlotReuseSafe` violation check, and Rust source mutations in
`check.py --mutations` verify that checking `drain` before `decision`,
abandoning in-flight work on drain, accepting partial peer readiness, checking
peer acks before `peer_exited`, committing without re-checking `peer_exited`,
calling rank-zero local submission before publishing peer `Commit`, publishing a
second migration while one is in flight, completing a migration before every
peer replied, ending a timed-out migration without draining the peers, keeping
a peer serving after an undrained migration failure,
closing a peer with a migration in flight, or dropping a drained migration error
from `ThreadedCoordinator::close` is caught immediately.

The commitment transition represents the marker set after successful peer
dispatch and local submission. CPU exploration checks its eligibility predicate;
it does not execute the CUDA calls around that marker. Peer completion insertion
requires the peer's oldest missing fence and matching graph. Rank-zero insertion
finds a frame by fence, and duplicate insertion returns an error without
overwriting the stored completion. CUDA's local completion ordering and
identity remain external to these helper checks.

Queue removal happens before completion agreement and timing merging. The model's
removed fence represents bookkeeping removal, not successful publication to the
scheduler. Tests exercise a rejected agreement after removal. After the record
agreement, each peer's copies of the bindings every rank read back
(`rank_zero_only = false`) must match rank zero's copies in name, dtype, shape,
and bytes; an absent, extra, or differing copy is rejected at the same point.
`agree_outputs` (threaded full-copy agreement) and `agree_output_digests`
(socket compact `(nbytes, blake2b-256)` agreement, sharing rank-zero binding
validation via `validate_root_outputs`) compare outputs sequentially and are
outside the TLA+ projection. CPU tests cover agreement, divergence, and absent
copies on both paths, and `check.py --mutations` breaks each of their
comparisons.

`RankDispatch.tla` separately models three ordered peer sends, local submission,
independent rank completion, failure, publication, and release. A peer may finish
after receiving its commit while another peer has not received one. Failed
dispatch retains ownership even when accepted peers finish later. Successful
release assumes the runtime's external drain contract.
Failure can also follow local enqueue; a failed submission does not imply that
rank zero queued no work.

The concrete channel tests call the production `dispatch_commit` and
`commit_and_launch` helpers with three real `mpsc` receivers. They check success
and disconnection at every send position, including the exact accepted prefix,
propagated error, absence of later sends or local launch on peer failure, and
that peer `Commit` dispatch completes before rank-zero local submission enters a
blocking cross-rank collective barrier. The Rust mutation check in
`check.py --mutations` additionally mutates `commit_and_launch` to run local
submission before `dispatch_commit` and verifies the failure. These are
channel-contract tests; the dispatch model is not a refinement proof of the
complete executor.

## Prefix-checkpoint ownership

`CacheOwnership.tla` explores its complete finite graph with three one-time
checkpoint identities, fences zero through two, binary direct pins, and a
three-checkpoint chain or branch. Actions publish, pin, unpin, mark used, cancel
pending publication, compact or evict, advance completion, and publish a duplicate.
Invariants require immutable descendant page chains, disjoint owned pages,
inherited read fences, retirement retention, and completion-gated reclamation.

`cache::lifecycle_tests::bounded_cache_ownership_matches_tla` calls the production
`PrefixCheckpointCache` methods through depth ten. Successor branches copy every
cache field before calling an operation. The visited key includes the projection
and relative retention order. The 29-integer projection contains completed fence,
publication count, three original-page read fences, and eight fields per node
(status, parent, original parent, page mask, readiness fence, last-use fence,
direct pins, retirement fence). All observed edges are checked against
`CacheOwnership.AllowedEdge` in batches of at most 2,000 to bound TLC parser memory.

Rust assertions additionally check ordered page chains, cumulative pins,
transactional rejection, duplicate-publication caller ownership, and unique
returned resources. A separate test compares `reclaimable_if_pinned` with actual
pinning and eviction in 36 chain, branch, readiness, and pin configurations.
Victim selection is abstracted to any eligible victim; the model does not prove
demand/role retention ranking or identity/resource reuse.

The scheduler alias test independently covers all 225 pairs of contiguous ranges
within four pages, reservation budgets zero through five, both release orders,
and reacquisition. It checks actual snapshot reservation/release against
per-page owner counts, free sets, backing-page statistics, and retained page
budgets. It does not exercise physical CUDA memory aliasing.

## Checkpoint destination reservations

`CheckpointReservation.tla` checks two requests, three snapshot rows, and submission
fences zero through three. Each row is free, an unused anchor guard, an armed capture
destination, an in-flight copy, a published checkpoint, a retired destination, or
mandatory execution storage. Each live request also tracks whether a non-terminal
prefill chunk left trailing continuation state deferred (`deferred`). A request may
hold one guard while an earlier extra capture owns another row. Mandatory allocation
can revoke a guard; it cannot reclaim an armed or copying destination before
completion. Cancellation immediately releases unused guards, clears deferred status,
and retains outstanding destinations through their final fence. Publication requires
copy completion, and deferred requests cannot hold a completed armed capture, start
a checkpoint copy, or reserve a terminal snapshot until a terminal prefill completes
and clears `deferred` (`DeferredHasNoReadyCapture`). Submitted and completed fences do
not wrap, and rows can be reused within those bounds.

`scheduler::checkpoint_lifecycle_tests` calls the production scheduler's planning,
commit, completion, and cancellation methods. It cancels an anchor capture during
its producing submission, while waiting to copy, during its copy submission, and
after publication. The tests check release after the relevant fence and published
checkpoint survival after cancellation. A separate guard test checks oldest-first
revocation and overlapping backing aliases through the production allocator and
revocation helper. Guard setup in that test assigns allocated rows directly to
live requests; it does not exercise optional-cut selection.
`terminal_reservations_match_lifecycle_model` additionally checks ordinary
terminal allocation (`allocate_terminal_capture` across spare-row reservation,
protected-anchor refusal, aged-anchor reaping, large-gain anchor eviction, and
non-root endpoint replacement) alongside early finish and preemption (including
protected-anchor refusal) against `TerminalDestination` in
`CheckpointReservation.tla`, projecting `request.terminal_snapshot` and
`cache.pending_retirement()` directly without overwriting observed states.
`deferred_prefill_reservations_match_lifecycle_model` checks non-terminal prefill
deferral, refused terminal capture while deferred, forced `TerminalPrefill` at a
small boundary cut, deferred clearing on completion, and subsequent boundary
publication.
`check.py --mutations` verifies that removing the protected-token budget check
in `helios/src/cache.rs`, replacing `retain_snapshot`'s atomic `immediate = true`
quote with an `immediate = false` eviction loop, or bypassing the `deferred_prefill`
guard fails this suite.

In an idle worktree, add `--mutations` to verify deliberate model and Rust guard faults (retirement fencing, generation checks, unconfirmed drain, rank readiness/completion/commit ordering, `DispatchRing` `drain`-before-`decision`/`peer_exited`, protected-token budget & atomic `retain_snapshot` quote, `deferred_prefill` guard, seven packed-prefill guards covering image-lane rejection / aggregate token cap / non-terminal classification / sequential `SnapshotQuotePool` / cumulative `wait_snapshots` Anchor wait / simulated victim eviction / aliased backing pages, inherited cache fences, offload aggregation, speculative pending bounds, full-lane page reservation, proactive demotion exhaustion, and response producer/reader permit ownership). The runner mutates Rust source, requires behavioral failure, restores source, and reruns the clean conformance suite.

## TLA+ models and Rust conformance

Each model is checked exhaustively by TLC under its `.cfg` bounds, and a Rust test drives the corresponding production entry points, emits integer state projections for observed edges, and checks every observed edge with TLC against the model's `AllowedEdge` relation and invariants (see `verification/helios-lifecycle/*.{tla,cfg}` and `check.py` for exact bounds and integer projection layouts):

The Rust fixture drives `RequestScheduler::plan`, `commit`, and `complete` across
one/two lanes, widths one through eight plus nine and sixteen, page sizes
64/128/256, and selected batch/draft/packed geometries and acceptance sequences.
Its six-vector projection
contains geometry, each lane's consumed/generated/scheduled positions and page
count, both queued lane ceilings, and submission/completion counters. Observed
commit/completion edges use the model's arithmetic relations.
Widths through eight use completion capacity eight; widths nine and sixteen
use completion capacity sixteen. Completion records and confidence sidecars
follow those declared capacities.

Separate direct tests reject malformed lane records and aggregate physical
overruns without partial mutation. They also check terminal no-op feedback,
cancellation, deferred page ownership, slot reuse, and stale generations while
speculative work is queued. Those lifecycle cases are outside this arithmetic
model. GPU draft/KV contents, arbitrary acceptance distributions, and progress
are outside these checks.

## Offload transfer aggregation

`OffloadTransfer.tla` checks two transfer keys and two/three ranks. Every accepted
subset is permitted, including a zero-acceptance rejection. Rank replies occur
once per accepted job in rank FIFO order, with every success/error assignment
and cross-rank interleaving. Pending ownership and outstanding rank counts must
remain until all accepted ranks reply. Exactly one aggregate then reports the
first error and sum of completed bytes.

`offload::transfer::lifecycle_tests::offload_transfers_match_model` calls production
`Transfers::submit`, `absorb`, and `poll`. Real channels inject full/disconnected
offers and rank replies; parked threads satisfy the worker-liveness check. Both
same-job/different-window and different-job/same-window keys are covered. Its
16-integer projection contains each key's accepted/replied masks, pending marker,
aggregate count, error and bytes, followed by rank outstanding counts and active
rank count. Duplicate in-flight submission and empty polling are checked too.
CUDA copies, physical slab ownership, worker channel lifetimes, shutdown drain,
and scheduler cancellation require their separate contracts and execution tests.

## Copy Engine gate

`CopyEngineGate.tla` checks `CopyEngineGate` (`helios/src/offload/copy_gate.rs`)
with `MaxPeers = 2`, `MaxOffload = 2`, `MaxUrgentStreak = 2`,
`MaxBackgroundStreak = 4`, and `MaxBgDeferrals = 2`. The shipped
`MAX_PEER_STREAK_BACKGROUND = 64` cadence (`MAX_PEER_STREAK_URGENT = 4`,
`MAX_URGENT_WAVES_BEFORE_BACKGROUND = 2`) and gated background batch quantum
(`4 MiB` default, configurable `1M..=16M`) are outside the TLC state projection
and not model-checked; streak bounds are kept at `2` and `4` to keep
exhaustive TLC checking tractable across the 2-frame pipelining window. Actions
model immediate peer-copy entry, peer waiting, peer wakeup, peer wait timeout,
peer exit (including independent urgent and background peer streaks with bounded
deferral aging), immediate/waiting/waking/non-blocking offload entry across both
`Urgent` (inbound H2D restore) and `Background` (opportunistic outbound D2H
capture) priorities, offload exit (including peer-free background wave arming
once urgent deferrals reach the limit), emergency unpin promotion
(`ToggleBgUrgent`), terminal gate poisoning (`Poison` on post-commit submission
failure or unconfirmed GPU drain), poisoned waiter aborts (`PeerAbortPoisoned`,
`OffloadAbortPoisoned`), and poisoned admission rejection (`PoisonedReject`).

Invariants enforce strict mutual exclusion between active peer-copy graphs and
active offload Copy Engine batches (`MutualExclusion`), permanent exclusion of
offload Copy Engine batches once `Poison` marks unconfirmed live peer graphs
even after Rust `PeerGraphGuard` leases drop (`UnconfirmedPeerExcludesOffload`;
`unconfirmedPeerLive` stays `FALSE` when `Poison` arrives while an offload batch
is already active and `peerActive = 0`, matching the test-only ghost predicate in
`State::poison`), zero armed waves once poisoned (`PoisonedHasNoWave`),
drainability of every armed urgent or background offload wave
(`OffloadWaveDrainable`: `UrgentTurn` implies `~poisoned`,
`0 < waveRemaining <= urgentWaiting`, and `peerActive = 0`; `BackgroundTurn`
implies `~poisoned`, `0 < waveRemaining <= bgWaiting`, and `peerActive = 0`;
`PeerTurn` implies `waveRemaining = 0`), zero idle streak/deferral counters when
the matching waiter count is zero (`TypeOK`), and deadlock freedom whenever
either side is waiting (`ProgressAvailable`).

`offload::copy_gate::tests::copy_engine_gate_matches_model` explores the
bounded reachable state graph through the production `CopyEngineGate` transition
helpers, `should_yield_to_offload()`, `try_enter_offload_batch()`,
`set_background_urgent()`, and `poison()`, emitting a 14-integer projection
(`peerActive`, `peerWaiting`, `urgentActive`, `bgActive`, `urgentWaiting`,
`bgWaiting`, `bgUrgent`, saturated `urgentPeerStreak`, saturated `bgPeerStreak`,
saturated `bgDeferrals`, `turn`, `waveRemaining`, `poisoned`,
`unconfirmedPeerLive`) checked against `CopyEngineGate.AllowedEdge`. TLA+
mutations in `check.py --mutations` verify that removing mutual-exclusion
checks, leaving an offload turn armed after draining the wave, starving armed
urgent offload waves behind waiting peers, or allowing waiting offload batches
to enter after `Poison` violates `MutualExclusion`, `OffloadWaveDrainable`,
`ProgressAvailable`, and `UnconfirmedPeerExcludesOffload`. Coupled Rust
mutations in `check.py --mutations` verify that resetting `background_peer_streak`
on urgent waves, blocking aged-out background waves behind urgent waiters,
omitting `CopyEngineGate::poison` on post-commit `submit_step` failure, or
clearing leases on an unconfirmed `!shutdown.drained` close fails
`offload::copy_gate::tests` and `execution::threaded::coordinator_tests`.

## Asynchronous extent transfer scheduling

`AsyncTransfer.tla` checks bounded asynchronous extent-transfer scheduling and
drain ownership across five phases (`IDLE`, `RUNNING`, `DRAINING`, `STOPPED`,
`FAILED_DRAIN`) with `MaxTotalIo = 2`, `MaxBgIo = 1`, `MaxTotalDma = 2`,
`MaxBgDma = 1`, `MaxD2h = 1`, `BounceSlots = 2`, `MaxEpoch = 2`, and
`MaxQueue = 2`.
Invariants enforce no memory release while any storage I/O, H2D DMA, or D2H DMA
is in flight (`NoUnmapWhileInflight`), permanent retention after failed drain
(`FailedDrainRetainsResources`), zero in-flight work when stopped or paused back
to idle (`StoppedHasZeroInflight`, `IdleHasZeroInflight`), bounded total, background, and D2H hardware
concurrency (`BoundedHardwareDepth`), exact conservation of internal bounce
slots across in-flight I/O, queued follow-on DMA, and in-flight DMA
(`BounceSlotConservation`), bounded aggregate background bounce-slot residency
across in-flight I/O, queued background DMA, and in-flight background DMA so
demand reads retain reserved bounce capacity (`BgBounceBounded`), drained queues
once shutdown begins (`DrainingHasEmptyQueues`), retained in-flight and bounce
ownership after partial CUDA H2D or D2H submission faults until confirmed
hardware drain (`FaultedDmaRetainsOwnership`), bounded unflushed storage SQE
counts (`UnflushedIoBounded`), and suppression of host error-sentinel writes for
faulted H2D or D2H DMAs whose completion slot was already signaled by hardware
(`HwSignaledFaultedSafe`).

`async_transfer::lifecycle_tests::async_transfer_scheduler_matches_lifecycle_model`
drives production `TransferScheduler` transitions (`start`, `enqueue`,
`cancel_epoch`, `dispatch_io`, `mark_io_flushed`, `complete_io`, `dispatch_dma`,
`complete_dma`, `mark_dma_faulted`, `dispatch_d2h`, `complete_d2h`,
`mark_d2h_faulted`, `begin_drain`, `finish_drain`, `finish_pause`, `fail_drain`)
across priority preemption, epoch cancellation, partial and full SQE flushes,
unflushed-completion rejection, fused bounce-staged transfers, partial-DMA and
D2H fault retention, hardware-signaled vs. host-signaled faulted DMA notices,
confirmed resumable pause (`DRAINING -> IDLE -> RUNNING`), and confirmed vs. failed drain. Its 23-integer projection carries the phase,
active epoch, queued I/O and DMA counts, demand/background in-flight I/O and
DMA counts, bounce-slot partition, release predicate, faulted in-flight DMA
count, unflushed I/O count, hardware-signaled faulted DMA count, queued,
in-flight, faulted, and hardware-signaled faulted D2H counts, and background
bounce-slot residency across in-flight I/O, queued DMA, and in-flight DMA. Linux `io_uring`
submission, CUDA Copy Engine ordering, `cuStreamWriteValue64` completion
signaling, and pinned host memory registration require their separate CUDA
integration tests.

### DiffusionLifecycle

`DiffusionLifecycle.tla` / `DiffusionLifecycle.cfg` models bounded iterative diffusion scheduling across two request slots (`Slots = {0, 1}`), a two-frame execution queue (`MaxSubmissions = 6`, `MaxGeneration = 2`, `MaxSteps = 2`), frame-parity ownership (`frameOwner`), and exclusive rank-0 RGB output-buffer ownership (`rgbBufOwner`, `rgbBufFence`, `rgbBufGen`). `CommitEncode` and `CommitDecode` require an empty queue and set `barrier = 1`; `CommitDenoise` sets `barrier = 1` on the final denoise step (`scheduledSteps + 1 = totalSteps`) and may chain a trailing barrier in queue slot 2 only behind a non-barrier `CommitDenoise`. Output-binding D2H readback completes synchronously inside `GraphExecutor::poll()` before `Complete` runs, so `rgbBufOwner` is reserved on `CommitDecode` and released on `Complete`. `scheduler::diffusion::lifecycle_tests::diffusion_scheduler_matches_lifecycle_model` checks bounded BFS conformance over a 37-integer projection covering submission/completion fences, slot phases, generations, `last_use` fences, stages, step counters, frame-parity owners, RGB buffer ownership, and both queued frames, plus rejection checks for out-of-order completions, stale generations, duplicate completions, and full-window/barrier commits.

### GrammarDelivery

`GrammarDelivery.tla` / `GrammarDelivery.cfg` models asynchronous mid-graph grammar delivery across two request slots (`Slots = {0, 1}`), two parity staging frames (`Parities = {0, 1}`), `MaxSeq = 4`, and `MaxGen = 2`. Actions cover slot registration/unregistration, constrained and unconstrained frame dispatch (`BeginFrame`), ordered GPU mailbox publication (`GpuPublish`), host worker depth-1 commit carryover and per-lane error isolation (`WorkerEvaluate`), GPU readiness-event completion (`GpuEventComplete`), host commit confirmation (`ConfirmCommit`), ordered frame retirement (`FinishFrame`), cancellation (`Cancel`), and cancel-safe waiter release (`CancelRelease`). Invariants require disjoint parity-frame ownership (`FrameParityDisjoint`), exclusive single-frame mailbox occupancy while the host worker reads (`MailboxNoOverwriteWhileRead`), host-staged bypass of unconstrained frames (`UnconstrainedSkipsWorker`), ordered GPU event waits (`EventWaitRequiresReady`), monotonic commit application bounded by completed GPU work (`CommitSeqMonotonic`), and clean cancellation draining (`CancellationDrainsCleanly`). `grammar_delivery::lifecycle_tests::grammar_delivery_matches_tla_model` drives the production `FrameTable` state machine and emits a 20-integer projection checked against `GrammarDelivery.AllowedEdge`. Model mutations in `check.py --mutations` verify that dropping `EarlierFrameFinished` in `GpuPublish` violates `MailboxNoOverwriteWhileRead` and relaxing `seq <= before.completed` to `seq <= before.submitted` in `ConfirmCommit` violates `CommitSeqMonotonic`.

## Assumptions and limits

- Scheduler methods are serialized by one worker; the executor must supply ordered aggregate completion fences and truthful drain confirmation. These checks verify how host bookkeeping consumes those signals, not CUDA stream/kernel ordering, inactive-row GPU writes, physical memory aliasing, or live multi-GPU collectives.
- `RankProtocol` and `DispatchRing` verify extracted helpers, lock-free atomics, and host drain; `poll_ranks`, `rank_loop`, poison teardown, `close` against CUDA, and `execution/parallel.rs`'s socket loop require their own execution tests.
- Bounded Rust trace conformance prunes equivalent projected states and checks finite depths; it checks safety only (failed drain may retain resources indefinitely) and is not an unbounded refinement proof.
- When covered Rust changes, review transitions, projections, bounds, and rejection assertions against the model; replay counterexamples against actual Rust before treating a violation as a runtime bug versus a modeling error. See [docs/verification.md](../../docs/verification.md) for check selection.

## Sequential Rust proofs

Install pinned Kani `0.68.0` (CBMC 6.11.0, `nightly-2026-08-21`):

```sh
cargo install --locked kani-verifier --version 0.68.0
cargo kani setup
```

Run all Kani proofs (matches `.github/workflows/formal-verification.yml`; `--features runtime-core` is required to include `core::schema::kani_proofs`) and the accompanying manifest-lookup diagnostic test:

```sh
cargo kani --manifest-path helios/Cargo.toml --features runtime-core --lib
cargo test --locked --manifest-path helios/Cargo.toml --lib \
  model::contract::tests::state_view_validation_resolves_buffers_and_preserves_storage_errors -- --exact
```

Harnesses live behind `#[cfg(kani)]` beside the production code they prove (enumerate exact proof functions with `git grep '#\[kani::proof\]' helios/src/`):

- `helios/src/async_transfer/kani_proofs.rs` (6 harnesses): control layout, extent entries, `resolve_pool_bytes`, `validate_command`, and host-RAM-aware bounce-pool bounds (including the 16 GiB threshold) against `u128` oracles.
- `helios/src/core/schema.rs` (`core::schema::kani_proofs`, 9 harnesses, requires `--features runtime-core`): `align_up_product`, `validate_strided_source`, `checked_strided_span`, 2D/3D `validate_strided_field`, and periodic cluster collapse (`collapse_periodic_cluster`) disjointness/containment/interleaving proofs against `u128` oracles.
- `helios/src/execution/transport/kani_proofs.rs`: completion-vector safety and reachability (lengths 0–16) plus 65-token / 63–64-draft signed copy-mask boundary.
- `helios/src/grammar_delivery.rs` (`grammar_delivery::kani_proofs`, 3 harnesses): mapped-host proposal mailbox geometry and non-aliasing trailing flag word (`mailbox_geometry_and_lane_offsets_stay_in_bounds`), `validate_geometry` compact bitmask bounds (`descriptor_validation_bounds_compact_masks`), and zero-allocation mailbox header/lane decoding safety and bounds (`decode_mailbox_lanes_never_panics_and_enforces_bounds`).
- `helios/src/model/kani_proofs.rs`: `model::validate_completion` soundness and completeness (lengths 0–16, `u32` vocab/cursor lag) against an `i128` oracle.
- `helios/src/model/contract/kani_proofs.rs`: `StateView::contains`, `StateView::fits_storage` (all dtypes, empty/nonempty geometry via `u128` oracle; excludes manifest lookup covered by the `cargo test` above), and `core_parameter` validation/canonicalization.
- `helios/src/output/tagged/kani_proofs.rs`: `partial_marker` ASCII oracle and UTF-8 char boundaries, `TaggedTools::eos_decision` (uses `mem::forget` on empty `Arc` fixture to isolate the borrowed method), and `select_candidate` up to the 1 MiB parser bound.

Automatic safety, overflow, and unwinding checks remain enabled. Vector geometries above 16 (except the 65-token mask harness), cursor lags above `u32::MAX`, manifest lookup, allocation failures, resource destruction, concurrency, and GPU state are outside these proofs.

## Two-tier KV page migration

`KvMigration.tla` checks bounded two-tier KV checkpoint page migration across five physical pages (device VRAM `{0, 1}` and host VMM `{2, 3, 4}`, with page `4` snapshot-aliased) and one published checkpoint under concurrent reader pinning, GPU last-use fencing, completion advancement, lenient demotion/promotion commit (`remap_tail_pages`), drained abort (`abort_kv_migration(..., true)`), and unconfirmed-drain abort (`abort_kv_migration(..., false)`). Migrations copy asynchronously while frames run, so a reader may pin or use the source checkpoint after the copy begins. A commit remaps the checkpoint only when the migration holds its sole pin and every recorded use has completed; otherwise it keeps the source pages and returns the destination pages to `free_pages`.

| Model operation | Rust implementation |
|---|---|
| `BeginDemote`, `CommitDemote` | `RequestScheduler::begin_device_demotion`, `commit_device_demotion_batch_lenient`, `PrefixCheckpointCache::remap_tail_pages` |
| `BeginPromote`, `CommitPromote` | `RequestScheduler::begin_device_promotion`, `commit_device_promotion_lenient`, `PrefixCheckpointCache::remap_tail_pages` |
| `AbortDrained`, `AbortUnconfirmed` | `RequestScheduler::abort_kv_migration(plan, true/false)` |
| `PinReader`, `UseReader`, `UnpinReader`, `Complete` | `PrefixCheckpointCache::pin`, `mark_used`, `unpin`, `advance_completed` |

The invariants require exact physical page conservation and disjointness across checkpoint ownership, `free_pages`, reserved migration destinations, and unconfirmed-abort quarantined pages (`PagePartition`), checkpoint pin retention and tier direction during migration (`MigrationHoldsPinAndTier`), migration start and remapping commit only on a quiescent checkpoint (`MigrationRequiresQuiescence`), and exclusion of snapshot-aliased pages (`AliasedPageNeverMigrated`). `scheduler::kv_migration_lifecycle_tests::kv_migration_matches_model` explores reachable scheduler transitions, asserts transactional rejection of pinned/non-quiescent `remap_tail_pages` and snapshot-aliased destinations, and emits 11-integer observed edges checked against `KvMigration.tla`. For both demotion and promotion, `check.py --mutations` drops the quiescence condition from the begin and commit actions and the pin increment from the begin action, and expects `MigrationRequiresQuiescence` or `MigrationHoldsPinAndTier` to fail. The serving worker attempts a background proactive demotion on each loop iteration; after an attempt finds no batch, it skips the prefix-tree scan until the loop makes progress, admits an admin command, or handles sleep. `server::runtime::phase_tests::async_kv_migration_promotes_and_proactively_demotes_under_continuous_active_load` checks that an attempt with every device checkpoint pinned suppresses rescans after the pins drop until progress clears the exhaustion, and `check.py --mutations` removes the exhaustion guard or its setter and expects that test to fail.

## Reclaimed snapshot-aliased KV page read-side masking

`ReclaimedPageMasking.tla` / `ReclaimedPageMasking.cfg` models bounded KV page reuse after releasing snapshot-aliased pages without zeroing (`Refs #116`). Across three physical pages (`{0, 1}` device VRAM, `{2}` host VMM; snapshots `0` and `1` aliasing pages `1` and `2`), releasing a snapshot returns its aliased page directly to `free_pages` with arbitrary non-FP8 row bytes (`junkMask`, e.g. `0x7F`/`0xFF` FP8 E4M3FN NaN) left in place. Subsequent GPU request allocations (`CommitReuse`), `HostStore::fetch` prefix restores (`BeginHostRestore` / `FinishHostRestore`), and complete-page two-tier device↔host migrations (`BeginDemote`/`CommitDemote`, `BeginPromote`/`CommitPromote`) reuse dirty destinations without pre-zeroing: complete-page writes and checkpoint migrations (`cache.rs`; `KvMigrationWorker` on local and threaded executors, `GraphExecutor::migrate_kv_pages` on multi-host `Parallel` executors) overwrite all destination `plane.unit_bytes` and clear the destination page's `junkMask` bit, whereas partial GPU request allocations and partial restores retain unwritten junk bytes in slots at or past the valid token length.

| Model operation | Rust implementation |
|---|---|
| `ReleaseSnapshot`, `ReserveSnapshot` | `RequestScheduler::release_snapshot`, `reserve_snapshot_id` in `helios/src/scheduler/cache_memory.rs` |
| `CommitReuse`, `FinishRequest` | `RequestScheduler::admit`, `commit`, `complete`, `cancel` in `helios/src/scheduler.rs` |
| `MaskedRead` | Bounded read-extent observation (`reqReadExtent <= reqValid`) over simulated FP8 E4M3FN page buffers; shipping kernel-side masking is enforced in `local-inference-lab/flashinfer` |
| `BeginHostRestore`, `FinishHostRestore`, `AbortHostRestore` | Direct `remove_free_page` / `insert_free_page` reservation modeling unzeroed `HostStore::fetch` inbound page reuse |
| `BeginDemote`, `CommitDemote`, `AbortDemote`, `BeginPromote`, `CommitPromote`, `AbortPromote` | `RequestScheduler::begin_device_demotion`, `commit_device_demotion`, `begin_device_promotion`, `commit_device_promotion`, `abort_kv_migration` |

The invariants require disjoint page ownership across checkpoints, active snapshot aliases, `free_pages`, active requests, host restores, and in-flight migrations (`PagePartition`), state-only read-side masking safety consulting `junkMask` (`ReaderMaskingSafe`: complete-page checkpoints and full-page requests carry no residual junk bit, active read extents satisfy `reqReadExtent <= reqValid`, and no read on any page in `Bits(junkMask)` exposes unwritten tail bytes via `JunkTailExposedAt`), and consistent migration tier directions (`MigrationAndRestoreConsistency`). `scheduler::reclaimed_masking_lifecycle_tests::reclaimed_page_masking_matches_model` drives production `RequestScheduler` transitions through depth 12 to verify page-ownership partitioning under unzeroed reuse, asserts on every active partial junk page and partial dirty host restore that the unwritten tail retains `0xFF` bytes and an unmasked `0.0 * decode_fp8_e4m3fn` reduction over that same buffer produces `NaN` while the masked read matches `1.0f32`, and emits 10-integer observed edges checked against `ReclaimedPageMasking.tla`. Kernel-side read masking itself is enforced and tested against shipping SM120 `b12x` kernels in `local-inference-lab/flashinfer` (with SM103 `inkling2` TMA V-tile masking tracked open under `#116`); `execution::threaded::cuda_tests::two_gpu_reclaimed_kv_masking_cuda_tests::two_gpu_local_threaded_and_parallel_mask_0xff_reclaimed_kv_pages_in_place` exercises a synthetic PTX FP8 masked reader across Helios's `Local`, `Threaded`, and `Parallel` executors and `HostStore` (scheduled in `.github/workflows/gpu-tests.yml`'s `gpu-2` job). Model and Rust mutations in `check.py --mutations` verify detection of unmasked out-of-range reads (`ReaderMaskingSafe`), stale destination `junkMask` on complete-page demotion (`ReaderMaskingSafe`), alias/free-page partition faults (`PagePartition`), tier mismatches (`MigrationAndRestoreConsistency`), and missing `release_snapshot`/`reserve_snapshot_id` free-page updates.

## Mutation coverage with cargo-mutants

Install `cargo-mutants` `27.1.0`. Run from the repository root with `TMPDIR="$PWD"` so the copied crate sits beside `eos/`, `selene/`, and `selene-manager/` (preserving relative dev/target dependency paths that `cargo-mutants` does not rewrite):

```sh
TMPDIR="$PWD" cargo mutants --manifest-path helios/Cargo.toml --no-config \
  --file src/execution/threaded/protocol.rs \
  --re '(ready_to_commit|pop_completed_front|dispatch_commit)' \
  --test-tool cargo --test-workspace=false --gitignore=false --cap-lints=false \
  --jobs 1 --jobserver-tasks 4 --build-timeout 300 --timeout 30 \
  --output /tmp/flare-protocol-mutants --cargo-arg=--lib \
  -- execution::threaded::protocol_tests::

TMPDIR="$PWD" cargo mutants --manifest-path helios/Cargo.toml --no-config \
  --file src/model/contract.rs --re 'StateView::fits_storage' \
  --test-tool cargo --test-workspace=false --gitignore=false --cap-lints=false \
  --jobs 1 --jobserver-tasks 4 --build-timeout 300 --timeout 30 \
  --output /tmp/flare-storage-mutants --cargo-arg=--lib \
  -- model::contract::tests::state_view_validation_resolves_buffers_and_preserves_storage_errors
```

Both selections expect zero surviving mutations (unviable mutations such as `Some(Default::default())` on `Pending` do not count as caught). Faults that `cargo-mutants` does not synthesize (such as `.all` -> `.any` or ignoring a failed commit send) are checked separately by `check.py --mutations`; strict-boundary `<` vs `<=` on `fits_storage` is also caught by Kani.
