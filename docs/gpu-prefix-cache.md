# GPU prefix cache

Helios retains immutable, content-addressed GPU checkpoints at exact consumed
token endpoints: complete message boundaries, the final prompt boundary, and the
terminal consumed boundary. Equal endpoints share one checkpoint through
parent-linked complete-page chains, ancestor pinning, and fenced retirement.
[Prefix-cache offload](prefix-cache-offload.md) extends this cache into host
RAM, local disk, and shared pool tiers; live output page growth and preemption
are specified in
[page growth, preemption, and readmission](scheduling-runtime-design.md#page-growth-preemption-and-readmission).
See [attention histories and cache policy](../helios/model-contract.md#attention-histories-and-cache-policy)
and [`PrefixCheckpointCache`](../helios/README.md#prefix-checkpoint-policy) for
the storage contract and Rust metadata API.

Distinguish three token classes:

- **Consumed tokens:** incorporated into every model state.
- **Pending token:** sampled but not yet consumed.
- **Visible output:** tokens exposed after presentation rules.

Only consumed history can define a checkpoint. Captured maintenance graphs
reset, restore, and snapshot declared continuation and partial-page state;
`helios/src/cache.rs` manages logical ownership, readiness, pinning, and
eviction without implementing model state-update math.

## Exact endpoint capture

The shared frontend renders the complete normalized conversation once. Annotated
Jinja templates emit zero-output byte marks, segmented templates record
completed segment counts, and native encoders record normalized-message byte
ends while appending output. Completed preambles and messages of every supported
role are eligible; the open assistant generation header is excluded.

Shared mapping converts those byte marks through the full prompt encoding's
untrimmed token offsets. An exact cut requires every preceding token to end at
or before the mark and every following token to start at or after it—BPE tokens
crossing a mark and overlapping Unicode spans never produce partial-token cuts.
Continuation truncation excludes later positions. Endpoints are sorted,
deduplicated, and strictly inside the prompt; image placeholder expansion shifts
them without splitting atomic image spans. Reuse depends on prepared prefix
identity, so context-dependent changes to earlier tokens cannot match an earlier
checkpoint.

The scheduler selects the last eligible complete-message boundary as the
candidate conversation anchor, or the prompt end when none exists. Zero snapshot
capacity suppresses all checkpoint cuts. When
`scheduler_checkpoint_extra_work_fraction > 0` (default `0.05`) and the prompt
opens a reasoning block (`output.content.start == OutputStart::Reasoning`), an
interior message boundary before the prompt end is kept as the conversation
anchor without charging its split so stripped reasoning tags do not break
multi-turn prefix reuse—unless the prepared chat template's generation prompt is
probed to remain an exact token prefix of subsequent turns even when prior
assistant reasoning is omitted or stripped, in which case interior anchor
selection returns to the normal budget rule. When cross-turn prefix comparison
observes a growing conversation whose prior trailing message mutated, the
frontend drops the final message boundary (only when it equals the final
message's shifted token end and lies strictly before the prompt end), preserves
the preceding message anchor, and marks it deferrable
(`defer_uneconomical_anchor`): on cached continuations, the scheduler defers the
interior cut to the prompt end when predicted split overhead is nonzero and the
full newly added prefix's marginal prefill duration (measured from the baseline
interval start rather than the advancing chunk cursor) is strictly less than
predicted split overhead plus snapshot-copy cost, latching the chosen anchor
endpoint across multi-chunk prefill (both when deferred to prompt end and when
retained at the interior boundary). Otherwise an interior message boundary is kept only
when splitting prefill adds predicted work within
`scheduler_checkpoint_extra_work_fraction` times estimated uncached prefill work
(exact zero split cost when the fraction is `0`), falling back to the prompt end
when it does not; retaining a budgeted interior anchor charges its split
overhead against that allowance while its single anchor snapshot copy remains
uncharged. Earlier complete-message boundaries compete in reverse message order,
followed by a distinct prompt end (omitted from checkpoint selection and
zero-decode terminal capture when an interior anchor is preserved for an
open-reasoning prompt, except when the request is the prefill leader of an
intra-batch shared-prompt fan-out group), with no capture-count cap or fixed
per-request snapshot share.

When a multi-choice or multi-prompt batch shares an identical multi-token
prompt and snapshot capacity is nonzero, the worker serializes followers
without `prompt_logprobs` behind the first matching request and requires a
zero-charged prompt-end `Endpoint` capture on that leader even when an interior
anchor is preserved, `scheduler_checkpoint_extra_work_fraction` is `0`, or
snapshot-copy duration is not yet measured; followers then admit into
`Restore -> Resume` once the leader's prompt prefill and prompt-end snapshot
finish (or proceed independently if the leader exits early or snapshot capacity
cannot retain the prompt-end row).

Extra captures share that request-local work allowance, charging the extra
predicted prefill time from splitting their enclosing interval plus
snapshot-copy time. Prefill and snapshot-copy estimates retain measured costs
after expiry. Under a nonzero fraction, when the baseline prefill interval is
unmeasured, prefill extras budget splits against the same fraction using minimum
padded prefill-catalog capacity tokens plus one minimum-capacity fixed launch
unit per chunk, while persisting spent fallback token work in request checkpoint
accounting across reservation clears, guard revocation, and preemption. When
`Snapshot(1)` duration is already measured while the baseline prefill interval
is unmeasured, measured copy nanoseconds (and combined token-work plus
nanosecond usage) are checked against a conservative measured lower bound on the
baseline prefill interval (skipping extras as unknown when no measured prefill
bucket bounds the interval); `checkpoint_copy_allowed` re-checks that baseline
estimate or lower bound before launching a measured copy and counts unreserved
measured copy cost for captures armed while `Snapshot(1)` was unmeasured. Once
the baseline prefill interval is measured, candidates whose own sub-interval
split overhead is unmeasured are skipped as unknown rather than mixed with
capacity-token work, and remaining unmeasured cuts are re-evaluated against the
measured baseline interval before any unmeasured split executes (preserving any
already-spent fallback token fraction). An unmeasured snapshot-copy duration is
priced at zero, and under a positive fraction at most one in-flight unmeasured
non-anchor discovery copy is permitted across prefill extras and terminal
captures. Under zero fraction, unknown prefill falls back to the prompt end and
excludes all extras. Productive completed decode earns
the same fraction of measured decode time for a distinct terminal endpoint; a
coincident prompt and terminal endpoint uses one capture. Mandatory
conditioned-input state transfers do not charge this allowance, and preemption
preserves earned and spent allowance.

Snapshot rows come from the global allocator, which tracks physical KV-page
aliases. Selection checks a conservative feasible set of rows for future cuts
without reserving or evicting, and each immediate allocation minimizes extra
page backing within that set. Before arming an earlier extra, the scheduler
guards a row for the later anchor (revocable for mandatory request pages or
state transfers). Prefill destinations arm before their producing submission,
and distinct terminal destinations allocate after generation drains and before
the terminal snapshot submission; cancellation retains armed or copying
destinations through their last GPU-use fence. Extras without feasible storage
are excluded initially; if a selected extra later loses storage or its copy
estimate expires, prefill may retain the cut while omitting the copy (executed
splits stay charged; unsubmitted copies release work reservations).

At each required prefill endpoint, the scheduler drains submitted work,
snapshots live state, and publishes only after the copy fence completes, pinning
the shared parent and transferring completed private pages into the chain
without altering logical page order. Terminal capture uses the final consumed
count and excludes any pending token. Cuts stay exact token boundaries
independent of `page_tokens`, while prefix hashing uses fixed 64-token blocks.
Complete pages hold immutable shared KV content; when `S % page_tokens != 0`,
snapshot storage owns the whole physical tail page and restore copies it into a
private allocation, while aligned maintenance never writes a shared full page.
On two-tier KV pools (`device_pages < pages`), an unpinned checkpoint whose
recorded GPU uses have completed may migrate physical `PageId` backing between
device VRAM (`0..device_pages`) and host-backed CUDA VMM (`device_pages..pages`,
with any `Sizing.pin_in_device` KV planes remaining VRAM-resident across all
page IDs). The migration pins the checkpoint and copies its pages on a
low-priority copy stream while other frames run;
`PrefixCheckpointCache::remap_tail_pages` then swaps in the destination pages,
preserving logical page order and KV contents, only when no other pin remains
and every GPU use recorded on the checkpoint has completed. Otherwise the
checkpoint keeps its source pages and the destination pages return to the free
list.

The continuation state pool reserves row `0` for the null state. For runtime
concurrency `C` and maximum loaded verification width `W`, request slot `s` owns
rows `1 + s * W` through `1 + (s + 1) * W - 1`, and immutable snapshot `i`
occupies row `1 + C * W + i`, fixed while loaded. Metadata validation checks
source count, epoch, transfer direction, needed page mappings, and cross-row
aliases before state mutation. Snapshot and restore preserve committed state
without allocating during replay.

## Full prompt hits

Each checkpoint preserves the final hidden vector needed to project logits at
its exact consumed endpoint. On a full prompt hit, Helios restores the
checkpoint and runs the prepared resume-sampling graph instead of replaying an
already-consumed token or rerunning the prefix. Sampling state initializes from
the admitted request's parameters and seed; prefix reuse never inherits another
request's RNG stream.

## Branching and lifetime

A branch pins its ancestor checkpoint, shares immutable pages, restores state
into a private live slot, and allocates private suffix pages including any
required target or draft boundary pages. Duplicate publication releases only its
unused snapshot reservation without replacing the live request's page chain, and
admission reuse counts remain fixed as the request publishes additional shared
ancestors. Logical references and outstanding GPU use are tracked separately; a
page or snapshot slot becomes reusable only after both end.

GPU retention orders eligible checkpoints with an offload-aware
Greedy-Dual-Size-Frequency (GDSF) priority key backed by a monotonic global
inflation clock `inflation_l` (in nanoseconds per freed VRAM page), tie-broken
by `RetentionRank` and checkpoint ID. `RetentionRank` orders by logical-request
demand epoch, then role (`Endpoint` < `Message` < `Anchor`), then
consumed-token count. Each admitted logical request receives a demand epoch
inherited by its captures. Fresh cross-request admission hits, duplicate
capture publications, and host-store restores with a live fresh-admission
waiter set the checkpoint's reuse flag (`reused`), granting a `4x` priority
multiplier over un-reused entries (`1x`) to resist one-shot scans. A published
child inherits `reused` only when its parent is reused and covers at least
one-third of the combined prefix (`parent_len * 2 >= tail_tokens`), preserving
linear multi-turn continuations while keeping low-reuse scans behind a short
boilerplate prefix at `1x`.

Each checkpoint records the estimated prefill duration (`prefill_ns`) for its
span beyond its parent (using `RequestScheduler::checkpoint_span_prefill_ns` /
`span_prefill_ns_from_catalog` over `interval_prefill_ns_for` with sub-chunk
linear proration and an 8,000 tokens/s cold fallback before prefill graphs are
measured) and any aliased snapshot-backing page count
(`snapshot_backing_pages`). Once host offload confirms a checkpoint is stored
(`StoreEvent::Stored`), fetched (`StoreEvent::Fetched`), or already present
(`StoreOutcome::Present`), its miss cost drops to `min(prefill_ns,
host_restore_ns)` (with `host_restore_ns` priced from
`StoreStats::active_inbound_rate` on the active service-time basis documented
in [prefix-cache-offload.md](prefix-cache-offload.md)) without advancing its
recency clock, so already-offloaded
idle sessions yield VRAM ahead of un-offloaded work; host eviction or expiry
clears cached restore hints so VRAM eviction never relies on stale host
residency. For a candidate checkpoint, freed VRAM size is `tail_pages +
freeable_snapshot_pages` for a leaf and `freeable_snapshot_pages` for a
single-child ancestor compaction (clamped to at least 1, using exact unblocked
backing counts under snapshot-alias pressure and configured
`snapshot_backing_pages` otherwise). Role-preserving single-child interior
compactions (`child.role >= ancestor.role`, or any `Endpoint` interior
compaction, excluding interior message anchors preserved before an open
reasoning block) have priority `0`; all other candidates have priority
`clock_base_l + (reuse_multiplier * miss_cost_ns) / freed_pages`. Publishing,
reuse hits, and completion refreshes latch `clock_base_l` to `inflation_l`.
Retiring a ready leaf or a non-zero-cost (role-destroying) ancestor compaction
advances `inflation_l` to at least the retired candidate's priority so abandoned
entries age out smoothly under cache pressure without a sticky demotion cliff;
cost-zero role-preserving interior compactions do not advance `inflation_l`.
Successful completion refreshes at most two checkpoints (the published terminal
and its direct parent from the cache record, local or host-restored) with one
completion-time epoch without setting `reused`; grandparents retain their
epochs. Without a terminal capture, completion refreshes only the retained
prefix. Cancellation after completed inference (including client stops)
refreshes only the retained prefix; cancellation before inference and execution
failure refresh nothing. Preemption carries the admission epoch into
readmission unchanged; duplicate publication retains maximum role,
`prefill_ns`, and epoch before retirement refresh.

Removable victims are unpinned leaves and single-child ancestors with no direct
request pin. Under page pressure (`need_pages > 0`, for both non-aliased and
snapshot-aliased caches), the allocator prefers checkpoints releasing usable KV
pages (leaf tail pages or unblocked snapshot-backing pages) over zero-page
compactions or blocked rows, ordering within each group by optional-capture
protected-budget preference (`spends_protected_budget`) and GDSF priority using
exact freeable snapshot-page counts. When free KV pages suffice and only a
non-conflicting snapshot row is needed, GDSF priority runs directly so
cost-zero interior compactions and lowest-density victims reclaim without
displacing hotter high-cost prefixes. Two-tier online VMM device-to-host
demotion (`demotion_key`) intentionally keeps binary subtree reuse-protection
and demand-recency ordering independently of VRAM eviction.

Optional capture cannot displace an equal or higher `RetentionRank`. Optional
`Anchor` and `Message` captures reclaim lower-rank victims in GDSF priority
order. Optional `Endpoint` captures (prompt-end and ordinary terminal) use the
same order while bounding cumulative protected victim destruction by marginal
prefill cost beyond the already-resident parent (or full consumed length
without one): role-preserving single-child interior compactions (excluding
interior message anchors preserved before an open reasoning block) and older
non-root `Endpoint` leaves cost zero protected budget, while evicting
higher-role (`Anchor`, `Message`) or root leaves—or compacting a higher-role
ancestor into a strictly lower-role child or compacting a preserved
open-reasoning boundary anchor—charges the age-discounted miss cost
`miss_cost_ns / (1 + age)`, where `age = rank.use_epoch - victim.accessed`.
Early finish and preemption under page pressure use mandatory reclamation, which
can reclaim any eligible rank and revoke unused anchor guards. Host, disk, and
remote-store retention maintain independent eviction policies; local copy-out
checks GPU headroom before pinning a chain.

Compacting a single-child ancestor transfers its ordered page segment,
accumulated `prefill_ns`, and last-use fence to its sole child, bypasses it in
the parent chain, and retires only its snapshot. Descendant IDs, snapshots, and
complete page chains remain valid while the removed prefix stops matching
lookups; branching ancestors and directly pinned checkpoints keep their
snapshots. Contract padding sentinels must never address another request's
writable state.

## Multimodal identity

The chained prefix digest incorporates conditioning identities where inputs
enter the token stream. Image identity covers the complete decoded
representation consumed by its preprocessing profile, the profile settings, and
the model and token layout; appending another image preserves earlier prefix
digests. Encoded-source keys (declared encoding and source bytes) are separate
and accelerate description lookup. Placeholder token IDs alone do not identify
model state.

Canonical positions, token dependencies, and feature indices describe the whole
prompt. Admission derives an execution plan from the selected GPU or host
checkpoint's consumed endpoint; only inputs whose dependency spans extend past
that endpoint require preprocessing and vision replay. Selected features occupy
contiguous storage from zero without changing prompt identity. CPU descriptions
and prepared tensors use host retention tiers with independent eviction:
checkpoints need no image tensors to resume past an image span, prepared tensors
stay reusable when surrounding text changes, and requests retain reconstructible
encoded sources across preemption and restore failure to replan against a
shallower prefix.
