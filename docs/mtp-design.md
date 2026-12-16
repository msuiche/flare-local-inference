# Multi-token prediction and speculative execution

Recipes declare learned drafters through `Recipe.speculation` in
[`ignition/declaration.py`](../ignition/declaration.py) (official drafters live
in [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)).
Python prepares weights, kernels, storage, and complete CUDA graphs; Rust
schedules requests, manages prefixes, and replays graphs while proposal
generation, verification, acceptance, and token feedback run on the device.
Token trees are designed, not implemented (they require parent-indexed
recurrent, convolution, and attention histories).

See [the execution manifest](../helios/manifest.md),
[the prepared model contract](../helios/model-contract.md),
[prepared-graph scheduling](scheduling-runtime-design.md#funded-acceptance-learning),
[the GPU prefix cache](gpu-prefix-cache.md), and
[serving flags](cli-design.md#32-native-serving-flags) for ABI6 completion
layouts, packed versus rectangular catalogs, funded acceptance learning, and
runtime options. Standalone proposal and verification operations (identifiers
`10`, `11`, and `13`) are reserved in `helios/proto/runtime_core.proto`, and
Helios rejects any prepared contract declaring them.

Recursive draft states are proposal-only: even when proposed tokens are
accepted, cached draft projections may depend on approximate draft hidden
states, so reusable draft history must absorb actual target hidden states and
accepted next-token IDs. Zero-draft width-one speculative graphs (`D = 0`,
`W = 1`) use ordinary decode attention and direct target-cache writes while
keeping draft-state absorption so later rounds can widen; exporting with
`--include-no-mtp` separately captures ordinary non-speculative graphs selected
by `flare run --mtp-draft-tokens 0`.

## Speculative round state transaction

At round entry, an active request holds `N` consumed tokens, one pending token
`p`, accepted-prefix target state, and draft state derived from committed target
history. A round offers `K` draft tokens after `p`:

1. **Draft:** complete the feedback pair from the saved target tail and `p`,
   then propose up to `K` tokens using proposal RNG and scratch histories
   disjoint from committed sampling state.
2. **Verify:** run the target on `[p, d[0], ..., d[K-1]]` with exact causal
   prefixes, retaining all `K+1` vocabulary distributions and required target
   residuals.
3. **Accept:** pick the accepted draft prefix and target correction or bonus
   token. With `a` accepted drafts, chain verification consumes `a+1` inputs
   and emits `a+1` newly generated tokens (`a` drafts plus one pending target
   sample); incoming `p` came from the preceding round.
4. **Commit:** clip at device-visible EOS or output budget, select matching
   target state, advance committed histories and penalties once, repair draft
   history from actual target residuals, and write a bounded ABI6 token-vector
   completion; unaccepted rows remain private and unreachable.

Let `t` be the emitted prefix length after EOS and budget clipping
(`1 <= t <= a+1`). Commit advances consumed and generated counts by `t`,
selects state after verification input `t-1`, and retains emitted token `t-1`
as pending (emitting only `d[0]` consumes `p`, not `d[0]`). Terminal tokens
stay pending; exhausted requests execute no transition. Generated, consumed,
and visible counts are distinct. Device terminal flags suppress later queued
rounds on that slot, and resource retirement waits for all referencing graphs
and transfers.

## Target state and checkpoint alignment

Verification keeps candidate histories (recurrent checkpoints/corrections,
convolutions, embedding histories) isolated per candidate prefix until
acceptance; inactive rows never mutate another request's state. Attention
caches may physically write rejected KV or selector rows only into private
suffix pages (never immutable shared pages), while logical lengths, raw tags,
and interval anchors exclude them; reserve private suffix and boundary pages
before submission.

For drafters whose feedback pairs `(h[i], x[i+1])` lag target consumption by
one token (`lag_tokens = 1`), a nonempty prefix checkpoint at `P` consumed
tokens retains target state through `x[P-1]` (final sampling vector and
pre-mixer residual `h[P-1]`) while reusable draft history holds `P - 1` entries
through `(h[P-2], x[P-1])`, because `(h[P-1], x[P])` depends on the next
continuation. At page/compression boundaries (such as `P % 64 == 0` with
four-token compression groups), target caches have no open group while the
lagging draft cache has three entries in an open group: checkpoints must keep
raw selector keys, tags, positions, and anchors for that open group, target
restore's blanket raw-ring invalidation is invalid for lagging draft caches,
and draft-only selection-reuse anchors reset separately. Full prompt hits
restore both histories, sample `p` from the saved target vector, complete the
feedback pair from the saved tail, and initialize incoming request RNG and
penalties. Publish checkpoints only for actually accepted consumed prefixes.

## Width-transition horizon retention

Speculative-mode prefill graphs absorb target feedback into draft state. A
wider graph cannot run unless its kernels, history extent, page reservations,
and completion storage exist; padding changes capacity, not causal history. All
speculative width variants must retain the same maximum draft history horizon
(all recurrent checkpoint columns, raw rings, and convolution capacities).
Because the preceding round's accepted count can exceed the next round's width,
a wide-to-width-one transition must preserve that accepted count and full state
layout rather than truncating to a non-speculative one-column binding. Because
width-one speculative graphs still absorb draft feedback, their cost differs
from non-speculative decode.

## Grammar enforcement, TMLv0 frame recovery, and host stops

Device-generated drafts cannot reuse a single static grammar mask across
conditional positions. Helios enforces request grammars uniformly across both
reasoning and structured-answer spans through one of two mechanisms selected
from core metadata, with no host-unmasked reasoning rollback or `</think>`
transition path:

- **Synchronous host-uploaded masks (cores omitting
  `Execution.grammar_delivery`):** active device grammar masks restrict
  speculative requests to width one with a step-level feedback barrier until
  host grammar state and uploaded masks are ready.
- **Asynchronous mid-graph grammar delivery (cores declaring
  `Execution.grammar_delivery` and `ExecutionGraph.grammar_delivery = true`):**
  constrained speculative requests run at full speculative widths (`W > 1`)
  with two-frame pipelining and zero host feedback barrier across both open
  reasoning and structured outputs. Immediately after draft proposal generation
  and before target layer execution, the captured graph publishes active lane
  descriptors, depth-1 committed tokens (for pipelined commit carryover across
  the two-frame window), and draft proposals into `mailbox_buffer`
  (`Memory::MappedHost`) via `ignition/components/grammar_delivery.py`. While
  target layers execute on the GPU, the `flare-grammar` host worker advances
  each constrained lane's `llguidance` parser through any unapplied committed
  tokens, evaluates conditional bitmasks across `[pending, d[0], ..., d[K-1]]`
  in parallel across lanes, aliases unreachable rows behind an invalid draft to
  the last reachable row's mask, isolates any per-lane parser error into
  all-zero fail-closed masks (failing only that lane with
  `INVALID_DISTRIBUTION`), stages compact mask rows into two-frame pinned host
  memory, copies only active rows to device on a dedicated grammar transfer
  stream, and releases the stream wait preceding `ready_event`. Before logit
  masking, `PreparedGrammarWait` awaits `ready_event`, and target/single-token
  score kernels index `row_mask_index` into compact `masks` rows (falling back
  to any `one_shot_mask` when a row is `-1`). Steps with zero active
  asynchronous-grammar lanes bypass the worker via a host-staged all-`-1` index
  copy. `Mixed` graphs without `grammar_delivery = true` exclude
  asynchronous-grammar requests; when an explicit thinking-token budget injects
  a closing delimiter (`reasoning_cut`), Helios reclaims the lane's parser from
  `flare-grammar`, advances it across the injected close token, and parks the
  request for readmission.

Unconstrained TMLv0 chat requests reuse the synchronous width-1 feedback
barrier only on rare frame-protocol violations: `TmlFrameGuard` leaves
`grammar_constrained = false` on the common path so full speculative widths and
two-frame pipelining stay active, and on a multi-token violation rolls back
before the offending token and readmits with a single-step `one_shot_mask`
(`grammar_constrained = true`). After that masked token is accepted, the
runtime clears `one_shot_mask` and returns to unconstrained decoding (in-place
toggle on cores binding `ValueSource::GrammarEnabled`, checkpoint-preserving
`finish_for_park` when non-deferred otherwise, rollback on deferred prefill, or
skip if the slot is already preempted, failed, or finishing). On a singleton
recovery it injects the legal control token and parks unconstrained; on
empty-frame spin or intervention cap it terminates cleanly via
`Termination::ProtocolStop`.

Host-evaluated custom stops (stop strings and token sequences) run at full
speculative widths with two-frame pipelining and no feedback barrier. On
completion, Helios scans each accepted burst in token order, halts on the first
match, suppresses trailing burst tokens, subtracts skipped tokens from reported
generated tokens, and cancels the slot; any queued second frame drains cleanly
without emitting output or publishing a terminal snapshot. Tentative progress
past a host stop stays private, never publishes, and retires only after all
referencing work drains; host truncation alone never commits model state.

## Sampling and Philox RNG contracts

Stochastic verification at positive temperature is the primary serving path
(using checkpoint `SamplingDefaults` unless overridden; temperature-zero checks
are reported separately). Chain verification uses FlashInfer's
`chain_speculative_sampling`: accept with `min(1, p(token) / q(token))`; on
rejection, sample normalized `max(p - q, 0)`, or sample the target bonus
distribution after full acceptance. `q` must be the exact proposal distribution;
target `p` reflects temperature, penalties, grammar, and top-k/top-p/min-p
filtering at each conditional prefix.

Reset chain counters each round (they accumulate in place), use **emitted draft
count plus one** (not independent acceptance count) as output length, store
returned tokens in persistent completion storage before pool reuse, and never
capture PyTorch generator-backed RNG for raw Rust replay. Because the public
chain API takes fixed `K` with no valid-length argument, stochastic requests
use captured widths or separate per-row fixed-length calls (masking target rows
or inventing padded `q` is invalid).

Follow the one-row convention in `ignition/components/sampling.py` so Philox
subsequence zero is independent of packed lane position, with explicit device
seeds, offsets, and separate declared domains for draft versus target RNG.
FlashInfer's chain kernel consumes **`K+1`** scalar Philox draws when all
drafts are accepted and **`K+2`** after a rejection (its independent-acceptance
statistic resamples the rejection position). Reserve nonoverlapping ranges in
the RNG API's offset units and verify compiled-kernel progression; advancing by
emitted count alone reuses draws. Distribution-preserving verification differs
token-for-token from single-token sampling at a fixed seed due to distinct RNG
streams and width-dependent tie arithmetic.

## Correctness and numerical validation

Qualify across all-accept, all-reject, and every intermediate prefix;
compression-group and page boundaries; every graph bucket and padded lane;
maximum-width to width-one transitions after full-width acceptance; cold,
prefix-hit, and branch continuations; multimodal prompts; EOS, stop, and budget
clipping; penalties, RNG progression, and slot generations; cancellation,
grammar transitions, and snapshot/page pressure. Verify prompt counts
initialize once, generated counts advance once, and rejected proposals never
enter committed state or output.

Compare Python and Rust replay of identical graphs and restores (exact metadata
and state equality; deterministic plans exact; variable-reduction plans bounded
by measured component repeatability). Teacher-forced checks record
full-vocabulary logits, relative L2, top-10 overlap, and FP32
`KL(reference || actual)`; component comparisons over identical operands govern
numerical acceptance (higher acceptance never explains away a component
discrepancy). Verify zero steady-state allocations, compilation, recapture, or
Python callbacks; poison shared scratch between calls, alternate families and
capacities, drain execution and transfer streams before releasing owners, fail
startup when fixed state and reserved pages do not fit, and qualify each GPU
architecture (such as SM120 and SM121) independently.
