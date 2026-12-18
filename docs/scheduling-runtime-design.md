# Prepared-graph scheduling in Helios

Helios selects prepared physical CUDA graphs by expected useful value per
execution time, combining token and delivery fairness prices with a decode-age
continuation term for nonpreemptible execution. `helios/src/scheduler.rs` owns
admission, commit, completion, and request resources; its submodules in
`helios/src/scheduler/` partition policy and state:

| Module | Responsibility |
|---|---|
| `policy.rs`, `utility.rs`, `service.rs` | Candidate selection, padding dominance, `ServicePrice`/`LaneValue`/`ValueRate`, exact cohort solvers, rate normalizers, and delivery references |
| `cost.rs`, `refresh.rs`, `learning.rs` | Retained duration estimates, prefill NNLS/interpolation, timing-refresh and acceptance-learning ledgers, and acceptance probes |
| `rounds.rs`, `speculation.rs` | Packed speculative pricing, hierarchical drafter calibration, allocation surplus, and per-request acceptance estimates |
| `checkpoints.rs`, `cache_memory.rs`, `sharing.rs` | Exact-prefix cut selection and work accounting, snapshot-alias/KV-page quoting, and shared-pool eviction notices, export chains, and headroom checks |
| `valuation.rs` (`#[cfg(test)]`) | Test-only serial continuation composition mirroring the simulator; not called by the Helios selector |

The simulator and mathematical references live in `scripts/scheduling_sim/`
([scheduling simulator and mathematical references](scheduling-theory.md)) and
never execute in Helios. Diagnostic `ignition debug-serve --direct` runs
`ignition/direct/policy.py`, which fixes step-kind order and uses a simplified
decode score (per-event delivery pricing, `K*T/b` references without
excluded-only waiting savings, no `rebase`/`rebase_upward`, and an expiring 7/8
moving average reverting to unmeasured after 30 s) rather than Helios parity.
The native catalog covers solo and optional packed multi-request `PREFILL` and
`TERMINAL_PREFILL` ([packed-prefill-design.md](packed-prefill-design.md)),
`SCORED_PREFILL`, `DECODE`, complete `SPECULATIVE` (proposals, optional GPU
confidence/prefix allocation, verification, and commit as one quantum),
`MIXED`, `VISION`, `AUDIO_ENCODE`, `RESUME`, `INIT`, `RESTORE`, and `SNAPSHOT`, plus
`DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, and `DIFFUSION_DECODE` (scheduled
alongside autoregressive steps via `RequestScheduler::plan_unified`,
`DiffusionPolicyConfig`, and `FixedCostTable` cost modeling; see
[helios/model-contract.md](../helios/model-contract.md#iterative-diffusion-and-omni-graphs)).
Ignition captures mixed graphs only with `--mixed-prefill` for recipes declaring
mixed capture.

## Policy purity and anti-heuristic invariants

Every Helios scheduling decision must follow from declared contract geometry,
measured physical-program timings, and exact continuation/cohort valuation
mirrored in `scripts/scheduling_sim/`. Keep `helios/src/scheduler/` free of
ad-hoc policy heuristics:

- **Physical padding dominance stays within one graph family:** `prune_padding`
  eliminates only strictly larger padded shapes of the same graph kind performing
  identical work. Never merge distinct graph kinds (such as `Prefill` and
  `TerminalPrefill`) into one dominance family or scatter cross-kind exclusion
  overrides across candidate enumeration, `service_rates`,
  `PrefillCoverCatalog::solve_dp`, `IntervalPrefillPricer`, and fast paths.
- **Exact parity across pricing solvers:** `PrefillCoverCatalog::solve_dp`, its
  `all_constant` and `all_affine` fast paths, `PrefillCoverCatalog::build`,
  `PrefillCoverCatalog::from_catalog_costs`, and `IntervalPrefillPricer` must
  evaluate identical feasibility and dominance rules.
- **No tokenizer or prompt-format magic constants in checkpoint selection:**
  `helios/src/scheduler/checkpoints.rs` operates on declared token counts,
  message boundaries, and measured split costs—never hardcoded token-count
  cutoffs for chat-template headers or reasoning suffixes. Request-level anchor
  intent (such as `preserve_message_anchor`) belongs at admission/frontend.
- **Fix cost and discovery semantics at the root:** When an unmeasured shape
  competes unfavorably with a measured shape or a pricing model misestimates a
  regime, repair discovery or cost estimation uniformly and validate the change
  through `scripts/scheduling_sim/` (`learning.py` screening and the 64-seed
  validation catalog) rather than adding hard exclusion rules.
- **Isolate lifecycle fixes from policy changes:** Structural state-machine
  bugfixes (such as draining completions on errored requests) belong in their
  own focused changes verified by lifecycle conformance (`verification/helios-lifecycle/check.py`),
  never bundled with scheduling heuristics.

## Speculative graph coverage

A speculative physical program declares four explicit extents: request capacity
`B`, proposal depth `D` (counting all produced candidates including greedy for
learned proposals), per-request target capacity `W` (including the pending
token), and aggregate target capacity `P` (`P = B * W` for rectangular shapes;
`W` and `P` do not imply `D`). Width-one programs (`D = 0`) maintain draft
context to resume wider rounds and compete at every captured request capacity.
Ignition prepares request buckets `(1, 2, 4, 6, 8, 16, 32, 64)` through padded
concurrency (`ignition/components/capacity.py`); Helios enumerates valid batch
capacities (`1..=request_slots`) from core metadata without hardcoded bucket
lists. `--speculative-token-capacity R` bounds wider shapes (`B * W <= R`
rectangular, `P <= R` ragged); load-time reductions require matching captured
programs. Fixed selection supports host-allocated ragged shapes; GPU confidence
allocation requires adaptive selection.

- **`QueryLength` (host allocation):** host fixes exact per-lane lengths
  summing within `P` before proposal draws from completed observations and
  measured complete-program costs.
- **`SpeculativePrefixLimit` (GPU allocation):** host passes immutable ceilings
  `<= min(D + 1, W, request limit)` whose sum may exceed `P` (reservations
  cover all ceilings and cache draft extent). The GPU generates `D` proposals,
  evaluates causal confidence, and admits the highest joint-probability
  frontier step within `P` (ties: shorter prefix, original slot) without
  altering cohort membership; frozen host prices rank cohorts, not the GPU
  frontier.

Both paths price the complete physical program including unused rows and never
split proposal/verification dispatches or retain proposals across rounds.

## Completed confidence and acceptance

For prefix-survival estimates `s_i`, expected output at width `W` is
`1 + sum(s_1..s_(W-1))` (bounded by proposal work, output limit, and context);
selection raises each `s_i` to `adaptive_verification_alpha` (default `1`).
Accepted prefixes supply positive observations, rejection zeroes longer offered
prefixes, termination censors the suffix, and width-one rounds measure cost
without acceptance observations. Confidence-producing programs declare
`confidence_width = D` and write FP32 `proposal_confidence`
`[2, request_capacity, draft_capacity]` (`request_capacity =
Execution.max_active.next_power_of_two()`, depths `1..=completion_token_capacity
- 1`). Only completed rounds update forecasts; rank zero drives host decisions
while peers supply valid probabilities without bitwise equality (identities,
consumption, emitted prefixes, and committed state match across ranks).

The population prior starts at `0.5^d` (weight `4.0`, EWMA cap `64.0`) and
updates once per round: from completed sidecars on models with any
GPU-allocating graph, or along the survival-weighted conditional chain rule
(`w_0 = 1.0`, `w_d > 1e-6`, live non-error lanes) otherwise. Per-request step
estimates (`PrefixEstimate` in `speculation.rs`, shared by host
`AcceptanceProfile` and GPU-confidence `Forecast::prefixes`) seed at weight `2`
(population without GPU confidence; conditional `0.5` with it), cap at `40`,
age with a 32-token half-life, and keep unobserved suffixes at conditional
means. On GPU-confidence models (`rounds.rs`), two completed-round corrections
adjust pricing:

- **Hierarchical calibration (`DepthCalibration` + `RequestCalibration`):**
  models per-step conditional ratio `clamp(realized / predicted, 0.0, 4.0)`
  (`1.0` when `predicted <= 1e-6`) from offered outcomes computed once in
  `complete_inner` (Rao-Blackwellized with `completion_speculative_survival`
  cumulative `min(1, p/q)` when reported, else binary acceptance). Global
  `DepthCalibration` (unobserved `0.5`, prior `4.0`, cap `64.0`) updates once
  per round with weight `clamp(sum(w_d)/count, 0, 1)`; per-request
  `RequestCalibration` seeds at `anchor = max(cond_pred, 0.05)` (decayed prior
  `2.0`, cap `32.0`, 128-token half-life, retaining a longer window than
  `PrefixEstimate` because it estimates systematic confidence-head bias rather
  than short-term acceptance shifts). Unobserved depths fall back to
  observed global depth, then deepest observed shallower depth (local over
  global), else `1.0`; pricing applies the cumulative product, clamps `[0, 1]`,
  and enforces nonincreasing survival.
- **Allocation surplus (`SurplusHistory`):** for crowded GPU-allocated rounds
  (`B >= 2`, `P < B * W`, `depth >= 1`) with cohort size `b`, dual 256-entry
  rings (deep `>= 2` and dedicated `depth == 1`, min 4 samples, deepest
  `eff_depth <= depth` without extrapolation) compute the normalized Lorenz
  ratio at quota `r = (P - b)/b`, scaled by `(1 - 1/b) * min(alpha, 1.0)`
  (where `alpha` is `adaptive_verification_alpha`), clamped `[1.0, 2.0]`, and
  capped by `draft_budget` (identically `1.0` for `b = 1`, uncrowded shapes,
  mean shifts, and between-request heterogeneity).

Ordinary selection uses calibrated means plus surplus; funded acceptance
learning adds Hoeffding UCB `min(1, calibrated_mean + sqrt(ln(20) / (2 *
aged_weight)))` (using the minimum aged weight of forecast and calibration on
the GPU-confidence path). On the host-estimated path (`AcceptanceProfile::curve`),
each depth's optimistic conditional is clamped by the running minimum of
shallower raw UCB values and floored at its own clamped conditional mean
(`max(min(cond_cap, upper), mean)`), preventing unobserved deeper steps from
flatlining at `1.0` while keeping `optimistic >= mean` at every depth.
Traces record `B/D/W/P`, duration, age, reason, and exploration credit;
`flare_speculative_*` counters cover complete speculative programs.

## Useful service and selection

Prompt progress counts consumed uncached prompt tokens; output progress counts
committed target tokens (accepted drafts plus replacement or bonus); padding,
rejected drafts, inactive rows, restored history, and state copies earn zero.
Delivery service tracks dimensionless served delivery-time share `s_i in (0, 1]`
(normalizer `1.0`): a round of duration `T` publishing visible output earns `T`
ms regardless of burst token count; an excluded round earns zero.

With token rate `x_i` (normalizer `m_i`), delivery share `s_i`, output-token
value `beta`, token fairness `f`, and delivery fairness `g`, stationary rate
utility `F = intrinsic work/ms + sum_i f*log(x_i/m_i) + sum_{decode} g*log(s_i)`
gives gradient prices `1 + f/x_i` (prefill token), `beta + f/x_i` (output
token), and `g/s_i` (delivery, value per served ms). `ServicePrice`
(`utility.rs`) implements entropy mirror descent storing `log(p/f)` for
physical price `p = q/m` (normalized price `q = p * m`), integrating
`dp/dt = (f - p*y)/(m*tau)` (normalized rate `u = y/m`, adaptation time `tau`)
exactly over duration `T` and delivered service `Y`:

```text
q' = q * exp(-u*T/tau) + (f/u) * (1 - exp(-u*T/tau)),   Y > 0
q' = q + f * T / tau,                                   Y = 0
```

Unserved intervals grow linearly and equal-rate splits compose invariantly.
Token histories initialize at `ServicePrice::initial(m / n)` across `n`
runnable participants. Across prefill chunks when feasible token rate changes,
`ServicePrice::rebase(prev, curr)` rescales physical price by `prev / curr` so
`p * m` stays continuous; entering decode after prompt completion,
`ServicePrice::rebase_upward(prev, curr)` caps upward jumps (`curr > prev`),
clears `prefill_rate`, and leaves equal or downward transitions unchanged
(later decode timing/acceptance updates leave physical prices intact until
service occurs). Prefill normalizers read only the eligible prefill catalog
(`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`), excluding `MIXED` for
`prompt_logprobs` and `deferred_prefill` requests. Among capacities giving a
request the same kind and prefill work, only the smallest measured capacity
contributes. Among `MIXED` shapes giving it the same prefill work, a measured
shape contributes only if no other measured shape with at most its rows,
decode width, and prompt capacity does that work. `prune_padding` removes the
other graphs for the request alone, so a dominated graph's duration estimate
for that work never sets the normalizer.

When active decoders are under-batched relative to the measured decode catalog
and queued prefills can enter decode (`max_new_tokens > 1`, not
`prompt_logprobs`), each prefiller adds a per-token coalescing continuation
bonus valuing the `K -> K + m` decode-batch throughput surplus at intrinsic
`output_token_value` over a bounded cohort-mean horizon
(`coalescing_horizon_tokens`, default `64.0`, clamping each decoder's remaining
budget and expected speculative output to the prefiller's post-prefill budget
and configured horizon), amortized uniformly across `initial_prefill` uncached
tokens (1x total regardless of chunking; except when the remaining prompt suffix
is an indivisible completing tail fitting the smallest eligible prefill capacity
with no remaining interior cut or prefill limit, where the completing launch
receives the full unlocked surplus; zero when saturated or
`max_new_tokens == 1`).

Only excluded decoders pay linear waiting cost `c_j*(A_j*T + T^2/2)` over `T`
(`A_j' = A_j + T`); served decoders pay zero during service and reset `A_i' = 0`
at completion. Across `K` delivery-bearing streams (`Decode`, `Speculative`,
`Resume`, terminal `Snapshot`; prefill-only excluded), each family of `k`
streams selects the measured graph minimizing `T / min(batch_capacity, k)`
(ties: larger `b = min(batch_capacity, k)`), yielding served share `s_i = b/K`
and excluded-only waiting reference `sigma_i = (K - b)*T/b` (`0` when `b == K`;
multistage blocked streams use `b = 1`). For horizon `H` and prerequisite wait
`preceding_ms` (`service_ms = H - preceding_ms`), `LaneValue::decode_within`
credits `output_token*E[out] + delivery_price*service_ms + c_i*sigma_i*(A_i + H)
+ c_i*service_ms*(A_i + (H + preceding_ms)/2)` to the served lane's numerator.
For a ready single-stage graph (`preceding_ms = 0`, `service_ms = H = T`),
selection maximizes:

```text
[sum of expected priced token service
 + sum_{served decode i} (delivery_price_i*T + c_i*sigma_i*(A_i + T)
                          + c_i*T*(A_i + T/2))
 + sum_{served waiting prompt p} decode_age_price*(b_served*T_dec)*A_first*frac] / T
- (T / 2) * sum_{active age-priced j} c_j
```

When all active decoders are served and `sigma_i = 0`, `+delivery_price_i` and
`+c_i*A_i` are independent of `T`, maximizing priced throughput; duration
trade-offs scale strictly with excluded active decoders.

Waiting prompts (`max_new_tokens > 0`, not `prompt_logprobs`) hold no delivery
coordinate and omit `-(T/2)*sum c_j`. Under `decode_age_price > 0` with a
measured active decoder, they earn the first-output credit above: `b_served *
T_dec` is the fastest pure incumbent `Decode`/`Speculative` stream-ms
(excluding `Mixed`), `A_first` is elapsed ms from `first_output_wait_ns` (set
at arrival, advanced on progress, projected across queued prefills, anchored to
most recent output publication across preemption/readmission including forced
reasoning closure), and `frac` is `1` on completion or `work / initial_prefill`
on partial chunks (propagated through `Init`/`Restore`/`Vision`/`Snapshot`
lookahead). `first_output_wait_ns` is preserved across progress on (1) an armed
interior `RetentionRole::Anchor` split and boundary snapshot when the pre-chunk
remainder fits in one eligible prefill graph (even if anchor equals chosen
capacity), and (2) an age-priced intermediate `Prefill` or `TerminalPrefill`
chunk without capture when the admission uncached prompt fit in one eligible
prefill graph; if a
`deferred_prefill` request lands `TerminalPrefill` on an interior cut before
`prompt_tokens`, `first_output_value` credits `(end - prefix_tokens) /
initial_prefill` while token credit stays proportional to chunk tokens.

Decisions share one positive scaling factor (`ScheduledPlan::selection_value_rate()`,
`selection_log_scale()`); unknown duration (`0`) scores optimistically by value.
Selection is bounded to 64 slots without exponential subset search, hardcoded
batch buckets, duration ceilings, or oldest-request filters. Unconstrained
shapes take top additive lanes (`best_cohort`), host ragged fits `B` and `P`,
and adaptive GPU ragged checks cohort prefixes under three orderings (total
value, pending-token delivery value, value per target row) priced with their
causal allocation. `prune_padding` discards physically dominated shapes for the
same kind, cohort, prefill row, and logical prefixes (plus `D` for speculative
and prompt work for mixed), as well as strictly wider padded GPU-allocated
ragged speculative batches when a surviving (non-dominated, ascending-batch)
strictly tighter witness covers the active cohort (including strict superset
cohorts) with identical `(W, D)` and `packed_token_capacity >=
min(lane_ceilings_sum, larger.packed_token_capacity)`, keeping dominated
candidates only in the tail for timing refresh.

Prefill planning predicts checkpoint-cut work without quoting storage (estimate
and quote selections cache separately per planning scope, reusing entries with
non-anchor cuts or unreached guarded/charged/spent anchors); submission quotes
storage for the winning row. If storage shortage changes quoted work, mixed
plans and pure prefills with `age_price == 0` or required terminal completion
advance toward the cut up to catalog max, while age-priced non-terminal prefills
cap growth at the winning capacity; both pick the smallest eligible capacity
(restricting `deferred_prefill` to `TERMINAL_PREFILL`) and recompute duration/value
(mixed resizes only prompt capacity; unavailable lookups, refresh, and discovery
keep capacity and clip work). Atomic spans, feature windows, and prompt length
bound logical work. When `TERMINAL_PREFILL` covers a subset of aligned prefill
capacities, the tail-protection window is the largest ordinary `PREFILL`
capacity absent from `TERMINAL_PREFILL`. On terminal-catalog capacities,
`TERMINAL_PREFILL` runs at prompt completion, checkpoint cuts, conditioned-window
boundaries, and penultimate chunks leaving `<=` tail-protection window; earlier
chunks run `PREFILL` and set `deferred_prefill` until a `TERMINAL_PREFILL`
completes (excluding `MIXED` and non-terminal-catalog capacities and suppressing
checkpoints/early retirement). Under active age-priced streams, prompts fitting
the largest terminal capacity still allow non-terminal `PREFILL` chunks leaving
more than the tail-protection window; cut budgeting uses separate non-terminal
and terminal durations (with sibling fallback).

Measured solo prefill candidates (`batch == 1`, no atomic prefill spans) that
do not finish the current segment (up to the next checkpoint cut, conditioned
window limit, or prompt end) are capped by `ValueRate::sequence` whenever their
launch plus the cheapest measured cover of the remaining segment takes longer
than the cheapest measured cover of the full segment. Sequence valuation spreads
the whole segment's value over the sequence duration while charging decoder-age
waiting only for the single launch duration, so padded larger graphs win when
splitting leaves a slower tail, while launches on a cheapest cover, finishing
launches, unmeasured or interpolated discovery candidates, packed multi-request
prefills, mixed graphs, and active-decoder age-price knees retain their normal
rates. The cover dynamic program respects position- and partial-fill-dependent
`PrefillPredictor` durations as well as `TERMINAL_PREFILL` catalogs,
`deferred_prefill`, and the tail-protection window.

## Prerequisites and completion

When `Init`, `Restore`, `Vision`, or nonterminal `Snapshot` immediately enables
inference, `best_two_stage_cohort` jointly solves every prerequisite/following
shape pair via sorted prefix sums over `k >= 1` newly ready rows, filling
remaining following capacity with ready rows and remaining prerequisite
capacity with terminal completions. Both stage-1 prefix and full `T + F`
sequence are scored (ready decoders wait `[0, T]` and serve `[T, T + F]`;
terminal rows stop aging at `T`; ties advance more rows). Only stage one runs
with duration `T` (lookahead `F` never enters timing or cost learning; setup
earns no tokens). Longer chains rank cohorts by individual continuation
`V * T / (T + F)` over `T` minus decoder waiting (including remaining image
ops; unknown durations compare by value).

Image dependencies group into feature-storage windows with atomic spans inside
one prefill chunk. Multi-window requests reserve one private snapshot row: work
drains at each boundary before snapshotting exact consumed state, restore binds
a fresh generation, and the next window writes feature offsets from zero while
preserving prompt, seed, sampling, usage, partial pages, and continuation state
(neither publishing prefix-cache entries nor requiring host caching).

Terminal snapshots enable visible completion and release resources under
independent `terminal_value` (`v`) and `terminal_age_price` (`c`), with clock
`A` starting at validated termination or preemption initiation (not reset by
queued work or final-token publication). Over horizon `H` (`T`, or `T + F` if
retired in stage one) with snapshot-family excluded-wait reference `sigma`,
`LaneValue::finish` adds `v + c*sigma*(A + H) + c*H*(A + H/2)` against
`-(H/2)*sum c_j`, competing on the same value-rate score without priority
overrides in both `balanced` and `throughput` presets, earning no token or
delivery credit, and publishing before immediate continuation admission; errors
and cancellations preserve fenced ownership.

## Duration estimates

`estimated_duration_ns` starts at `0` (indeterminate) in Helios, ignoring
nonzero manifest values. `cost.rs` keys entries by `(kind, batch, tokens,
drafts, prefill, packed)`—where `packed` identifies packed verification or
packed multi-request prefill—independent of active row count (smaller captured
producers retain actual `B/D/W/P`). Observations take max positive rank-local
CUDA replay interval minus exposed frame-owned embedding-readiness and
grammar-readiness delay (RAM/disk/mailbox); service charges and throughput use
raw replay/wall times, host dispatch/polling are excluded, and missing/zero
intervals neither update nor freshen estimates.

Fixed-work graphs and packed multi-request prefill graphs (`batch >= 2`) take
the flat 9-sample rolling median (middle-pair mean for even counts `< 9`). Solo
(`batch == 1`) pure prefill (`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`)
and `MIXED` graphs define fill fraction `u = clamp(work, 1, capacity) / capacity`
and context feature `h = u * (start_position / 4096)`, stratifying 9-sample
medians across 16 positive-fill × context buckets (4 fill strata: `u <= 0.0625`,
`0.0625 < u <= 0.45`, `0.45 < u <= 0.85`, `u > 0.85` × 4 context strata:
`< 4096`, `4096..32768`, `32768..131072`, `>= 131072`) plus 1 `zero_fill` bucket
for decode-only `MIXED` (`work == 0`), fitting `theta_0 + theta_1*u + theta_2*h`
by relative-error NNLS: narrow positive-fill spans (`pos_u_max - pos_u_min < 0.15`)
floor base cost for `u > pos_u_max` at `pos_t_at_umax * min(u / pos_u_max, 4)`
before adding `theta_2*h`; each model retains its most recent near-full
(`pos_u_max > 0.85`) zero-context baseline `last_measured_full_nanos` across
freshness resets (de-biased with any available larger-peer borrowed context
slope when observed in a single context stratum with `pos_h_at_umax > 0`), and
when no near-full observation is present (`pos_u_max <= 0.85`) and a nonzero
baseline exists, base-cost upward extrapolation for `u > pos_u_max` is capped at
`full_cap_nanos` while `pos_t_at_umax <= full_cap_nanos` and at
`full_cap_nanos + (pos_t_at_umax - full_cap_nanos) * min(u / pos_u_max, 4)`
above it (floored at the fitted base cost at `pos_u_max` for monotonicity);
decode-only `MIXED` uses `theta_0` only when anchored
by `zero_fill` with `theta_0 > 0` (else `t_at_umin`, and zero-fill-only entries
keep `work > 0` at `0`); capacities without observations in at least two distinct
context strata borrow `theta_2 / peer_capacity` from the largest fresh strictly
larger peer of the same kind (falling back from `TERMINAL_PREFILL` to `PREFILL`,
and matching `(batch, width)` for `MIXED`). Entries turn stale after 30 s
(`estimate_ttl_ns`), remain usable for ranking and normalizers, and clear/replace
on the next valid sample (time never turns a measured graph unknown), except that
a stale `Confirmed` speculative context bin receiving an isolated `> 20%` spike
(`sample * 5 > prev * 6`) retains the prior duration in `StaleSingleSample` and
replaces it on a follow-up replay within the freshness window. Packed
`(batch, width)` lookups take the minimum positive duration (`0` only when all
matching shapes are unmeasured).

Cold pure-prefill discovery (no active age-priced stream) restricts unmeasured
graphs to natural fit: the smallest catalog capacity achieving max single-step
work through the next cut, atomic span, or endpoint (excluding larger padded
shapes; smaller unmeasured shapes do not preempt larger fitting graphs except
under the active-age cold-seed rule). When active age-priced streams (decoding,
resume, or terminal cleanup, including under `throughput` while terminal cleanup
carries `terminal_age_price > 0`) exist and a full forward-pass decode step
(`Decode` or `Speculative`) is measured before any pure-prefill peer of that
family, cold discovery seeds from the smallest eligible legal catalog capacity
across both solo (`B == 1`) and packed (`B >= 2`) shapes by aggregate token
capacity (preferring solo on ties, respecting atomic spans and
terminal/deferred-prefill constraints). If a cold-seed discovery completes with
missing or zero usable GPU timing while that family still lacks a measured peer,
the family backs off whenever an emitted age-priced service candidate (`Decode`,
`Speculative`, `Resume`, `Mixed` with at least one decode/speculative/resume
lane, or terminal-cleanup `Snapshot` including terminal boundary captures) is
available, yielding until such a service step completes (prompt-only `Mixed`,
`Init`, `Restore`, `Vision`, and interior-anchor `Snapshot` neither trigger
yield nor clear backoff; when none is emitted, the seed stays runnable). After
two consecutive unmeasured cold-seed failures in a family, the seed yields once
more to any emitted service candidate and then falls back to natural-fit (and
packed) discovery; any positive pure-prefill GPU sample (solo or packed) resets
backoff and the failure counter. Once at least one pure-prefill peer (solo or
packed) is measured, unmeasured solo capacities `<= natural_fit` and unmeasured
packed prefill shapes compete by `ValueRate` via a positive GPU-derived
estimate: first a measured equal-capacity peer (preferring same batch class,
then same graph kind), else linear interpolation between the nearest smaller
peer (or fastest measured decode) and nearest strictly larger peer, else upward
secant extrapolation from two smaller measured anchors (two largest smaller
peers, or decode floor and largest smaller peer) whenever the larger anchor is
strictly slower. First execution drains the queue (`!is_fresh`), commits as
`TimingOrigin::Discovery` without earning refresh credit, and records actual GPU
duration. Indeterminate (`0`) outranks determinate by useful value, then shorter
time, more requests, less recently used requests, and smaller padding; unknown
and stale dispatches drain the queue and recheck freshness on commit.

## Funded timing refresh

Ordinary valid completions earn `(0.002 / 0.998) * duration` (queued: max rank
GPU; isolated: `max(GPU, wall)`), capped at 5 ms; discovery earns none. Full
credit (2,495 ms cumulative credited ordinary execution across idle gaps, as
bounded credit `<= 5 ms` and debt survive idle) allows one stale alternative to
displace the ordinary winner, ordered by `max(observed_at_ns, last_attempt_ns)`
then useful-value rank. Attempts advance on commit, invalid timings pay
isolated wall time without freshening, ordinary winners refresh for free,
speculative refreshes pay one complete program once, cancellation suppresses
publication without inventing timing, and one probe may be active. Expense
obeys `P <= (0.002 / 0.998) * O + D` (aggregate bound with one nonpreemptible
overrun; not a decode-stall cap).

## Funded acceptance learning

Ordinary completions earn a separate `(0.01 / 0.99) * raw_duration`, capped at
5 ms. Full credit permits one acceptance probe (disabled in fixed-width mode;
timing refresh takes precedence; one active probe total) offering at least one
lane depth beyond the ordinary choice, beating it under Hoeffding optimistic
yield, and leaving output and context to use the observation; probes rank by
optimistic gain per physical duration, then least-informed added prefix,
shorter duration, and smaller geometry. When no candidate beats a width-one
ordinary speculative choice (`draft_tokens == 0`) under optimistic yield, the
wakeup fallback selects the eligible measured speculative candidate
(`draft_tokens > 0`, `capacity > 1`) for the same cohort with the highest
optimistic `ValueRate` (breaking ties by shorter duration via
`ValueRate::compare`, larger capacity, larger packed token capacity, and
smaller batch) within the same funded budget. A probe pays incremental duration
beyond the displaced ordinary baseline, floored at `min(duration, 5 ms)`:
`charge = max(duration - ordinary_duration, min(duration, 5 ms))` (including
readiness stalls), bounding cumulative charges by
`C <= (0.01 / 0.99) * O + D_extra`. Observations stop at each lane's
`min(D + 1, W)` ceiling; ledgers never double-charge, retain bounded credit and
debt across idle, and on abort discard positive credit while keeping debt. Cost
models subtract readiness stalls whereas ledgers use raw physical time.
`flare_scheduler_execution_nanoseconds_total` and
`flare_scheduler_executions_total` report ordinary, discovery, refresh, and
acceptance-learning executions separately.

## Service accounting and publication

`commit` records resident runnable handles, generations, and measured catalog
normalizers (excluding later admissions and external-restore waiters;
generation checks prevent cancelled handles from charging slot replacements).
`complete` validates every lane before mutating costs, acceptance, prices, or
committed state. Useful service uses deltas against committed counters; each
positive-device frame adds one service interval (queued: max rank GPU;
isolated: `max(GPU, wall)`), crediting zero to unselected participants without
invalidating unrelated plans.

Completion initially records zero deliveries; the first visible
`published_output` for that fence replaces the interval's delivery update with
one served delivery (`delivered = duration_ms`, normalizer `1.0`), ignoring
later burst tokens. Publication must precede the next completion so price
correction never rewinds across frames; output age uses host publication time
independently of device accounting. Missing delivery history on a first visible
burst initializes from `ServicePrice::initial(1.0)` and applies the served
interval; token prices follow `rebase`/`rebase_upward`
([Useful service and selection](#useful-service-and-selection)).

## Planning and the execution queue

Scheduling runs through `advance_to`, `plan`, `commit`, `complete` (plus
`complete_packed_round`, `complete_with_survival`, and
`complete_packed_round_with_survival` for GPU allocation or survival sidecars),
and `published_output`. Plans freeze shape, lane work, epochs, duration, and
score; `commit` verifies ownership, epochs, resources, and feedback
dependencies without rerunning selection. Cancellation stops selection
immediately while pinning pages and slots through the last submitted fence.

The transport has two frame slots. Ordinary decode and complete speculative
rounds can fill both. While any decoder, resuming request, or terminal cleanup
has a positive age price, every `PREFILL` chunk requires an empty queue and
blocks following work until completion. A queued decode projects delivery at
its expected finish, so its projected age can be zero before it publishes
output. If prefill wins at that projected time, the scheduler drains and
replans using observed service rather than committing the chunk behind the
decode. All streams compete again after the chunk completes.

Without an active age-priced stream, nonterminal `PREFILL` chunks can pipeline
unless they reach a prompt or conditioned-window boundary, arm or land on a
checkpoint cut, or require other feedback. `RequestScheduler` separates
empty-queue admission (`plan_requires_empty_queue`) from trailing feedback
barriers (`plan_requires_feedback`): `TERMINAL_PREFILL` and sampling `PREFILL`
tail chunks block following work until completion, but may chain behind a
preceding non-feedback `PREFILL` chunk when no age-priced stream, synchronous
grammar constraint, prompt-logprobs barrier, already-armed checkpoint capture,
completion input, or probe is active. Lazy prefill prewarming lets a tail
chain even when its cost is stale.

The state-lifecycle graphs `INIT`, `RESTORE`, `RESUME`, and
`SNAPSHOT` (`GraphKind::chains_on_disjoint_slots`) also set
`requires_feedback = true`, and may chain behind exactly one non-blocking
`DECODE`, `SPECULATIVE`, or `PREFILL` frame on disjoint request slots.
Chaining requires a fresh state step cost, no completion inputs, no probe,
and no synchronous grammar constraint on the state step's lanes. Disjoint
slots use separate state and snapshot rows, and both frames replay in
submission order on the model stream. Armed checkpoint captures record their
arming fence so completing an earlier `PREFILL` chunk preserves captures
armed for a chained tail chunk while releasing unconsumed captures whose
fence has completed.

`SCORED_PREFILL`, `MIXED`, `VISION`, `DIFFUSION_ENCODE`,
`DIFFUSION_DECODE`, any graph declaring `ExecutionGraph.output_bindings`,
state-lifecycle graphs that cannot chain, costs requiring isolated measurement,
synchronous host-uploaded grammar constraints, copy-only proposals, host-fed
pending tokens/committed cursors, history inputs, and phase transitions drain
the window before replay (graphs declaring
`ExecutionGraph.grammar_delivery = true` serve asynchronous-grammar requests at
full speculative widths with two-frame pipelining, while `MIXED` graphs without
`grammar_delivery` exclude asynchronous-grammar lanes; graphs declaring
`output_bindings` also set a trailing barrier so single-buffered readback
storage cannot be overwritten before host copy completion; `DIFFUSION_DENOISE`
without `output_bindings` pipelines and may chain a trailing barrier behind
non-barrier `DIFFUSION_DENOISE` in the transport layer). Tail chaining applies
across single-rank `GraphExecutor`, same-process `ThreadedExecutor`, and
multi-process / cross-node `RankPeers::Processes` (`TensorParallelExecutor`,
over rank-control protocol version 12's split step barrier flags). Checkpoint cuts budget
exact frontend endpoints against `checkpoint_extra_work_fraction`
(`checkpoints.rs`, `cache_memory.rs`) using retained prefill/snapshot-copy
durations (under a nonzero fraction, falling back to minimum padded
prefill-catalog capacity tokens plus one minimum-capacity fixed launch unit per
chunk when the baseline prefill interval is unmeasured, persisting spent
fallback token work across reservation clears and preemption, bounding measured
`Snapshot(1)` copy nanoseconds against a conservative measured prefill lower
bound without double-spending across units, skipping candidates whose
sub-interval split overhead is unmeasured once the baseline prefill interval is
measured, re-evaluating remaining unmeasured cuts when prefill measurements
arrive before execution, pricing unmeasured `Snapshot(1)` at zero with at most
one in-flight unmeasured non-anchor discovery copy across prefill extras and
terminal captures, deferring uneconomical ephemeral-tail interior anchors via
`defer_uneconomical_anchor` per [gpu-prefix-cache.md](gpu-prefix-cache.md),
adding an uncharged prompt-end capture for an intra-batch shared-prompt fan-out
leader when snapshot capacity is nonzero, and earning terminal budget from
productive completed decode). For
packed multi-request prefill steps, `plan_checkpoints` advances a read-only
snapshot pool simulation (`SnapshotQuotePool`) sequentially across lanes so
each lane quotes disjoint destinations against preceding lanes' simulated
victim evictions and aliased backing pages, and `checkpoint_anchor_waiting`
checks pending resources against cumulative preceding claims plus one
(`wait_snapshots`) rather than dropping unguarded `Anchor` captures; see
[exact endpoint capture](gpu-prefix-cache.md#exact-endpoint-capture),
[branching and lifetime](gpu-prefix-cache.md#branching-and-lifetime), and
[packed-prefill-design.md](packed-prefill-design.md).

Feedback-dependent winners stay visible while ordinary work is queued, scored
from projected service and projected delivery ages at the queue's expected end
without mutating observed history, visible age, or committed state; if the
winner requires an empty window (including discovery and probes), submission
waits until drain and replans. Frames have no millisecond cap (overruns suspend
queueing until feedback without disqualifying the graph). A queued speculative
lane advances at most `min(lane ceiling, P)` tokens; page reservations cover
full ceiling and draft storage through the last submitted fence.

## Page growth, preemption, and readmission

Context limit bounds one request; aggregate page capacity bounds all active and
cached histories. Cache management follows declared attention storage:

| Attention mechanism | Growing history | Continuation state |
|---|---|---|
| Causal full or sparse attention | Append logical KV or latent/index pages | Partial page and saved hidden state |
| Compressed latent attention | Append pages at declared compression geometry | Compression interval, overlap, partial pages, and sliding window |
| Recurrent linear attention | No token-proportional pages for the recurrence | Recurrent matrices and convolution history |
| Sliding-window attention | Fixed window in a continuation row | Window contents and position |

Hybrid models combine these requirements; every prepared model shares one
page-growth policy driven by page size, draft-page headroom, and
continuation-row extent (never model names or per-model flags). Admission
reserves the prompt plus one output page (including image/conditioned requests)
without pre-reserving full output history; reservations grow a page ahead of
decode rounds, evicting unpinned prefix pages first while admission waits in
the bounded queue during shortage. Blocked reservations never prevent smaller
queued requests from using available resources; initial reservations exceeding
the whole pool fail admission. When a running request still cannot continue,
the newest eligible decoder publishes its terminal checkpoint when backing
allows and is readmitted with its history and remaining output budget (eviction
can require recomputing history; shared handling extends text-position and
image-index metadata before readmission). Output stream, stop/grammar state,
and penalty counts continue; device RNG restarts from a seed derived from
request seed and pre-preemption generated count. Requests exceeding the whole
pool end at that length. Image and conditioned requests retain reconstructible
sources and re-plan image work from the restored endpoint
([multimodal identity](gpu-prefix-cache.md#multimodal-identity)).

### Online KV tiering at admission

When host-backed CUDA VMM extends the KV pool beyond device VRAM
(`device_pages < pages`, configured via `RequestScheduler::set_device_pages`),
physical `PageId` slots `[0, device_pages)` reside in device VRAM on every rank
and `[device_pages, pages)` reside in host-backed CUDA VMM for unpinned
`KV_PAGES` planes on at least one rank (planes marked `Sizing.pin_in_device =
true` stay in device VRAM across all `[0, pages)` and still participate in
page-table remapping via D2D copies during page migration).
Active requests allocate lowest page IDs first (`BTreeSet::pop_first`), filling
device VRAM before overflowing into host VMM. When replicated KV planes share
one physical host allocation across local ranks
(`RequestScheduler::set_shared_host_kv`), peer ranks map the shared host pages
read-only, so writable request and inbound-restore allocations stay within
`[0, device_pages)`, and peer ranks skip migration copy bytes that land in
shared host ranges, which local rank zero writes.
Admission then rejects a request whose own page reservation exceeds
`device_pages` with `AdmissionError::Context`, and a request plus inbound-restore
demand above it with `AdmissionError::Capacity`, before evicting any checkpoint.

Inter-tier migration copies run while graph frames execute. On local and
threaded executors, each rank copies on a dedicated lowest-priority CUDA stream
(`KvMigrationWorker`) in quanta of at most 8 MiB, each entered through the
shared `CopyEngineGate`, and the runtime polls the batch without blocking graph
submission. One batch is in flight at a time. A batch starts only after the
last GPU fence that wrote or read each source checkpoint has completed; its
source checkpoints stay pinned and its destination pages stay outside
`free_pages` until the copy finishes. Socket-coordinated multi-host (`Parallel`)
executors migrate synchronously and only when `executor.outstanding() == 0`.
Migration starts only for admission candidates that `can_admit_planned`
accepts, so rejected requests never mutate VRAM:

- **Admission deferral:** `prepare_async_kv_migration_for_admission` computes
  the candidate's device page demand, starts an urgent demotion or promotion
  batch, and leaves the candidate pending with `AdmissionBlock::KvMigration`
  until that batch finishes. A candidate that needs device pages waits behind
  any in-flight batch, and a prefix hit waits behind an in-flight promotion of
  its own ancestor chain; other candidates admit while the copy runs.
- **Subtree-aware coalesced demotion:** `begin_device_demotion_batch_excluding`
  ranks all idle, unpinned, GPU-quiescent checkpoints holding device pages in a
  single bottom-up pass that propagates descendant reuse protection and access
  recency upward (within each protection tier, access recency precedes
  `child_count > 0` and `RetentionRole`, so every child demotes before its own
  ancestor while hot session leaves are not demoted ahead of dead sessions'
  interior checkpoints) while excluding the incoming prefix hit's ancestor chain.
  The full admission demotion demand coalesces across cold checkpoints into one
  copy batch targeting unaliased host VMM pages; with no unaliased free host
  page, demotion returns before ranking.
- **Selective promotion on hit:** decode-bound prefix hits
  (`!spec.prompt_logprobs` and `spec.max_new_tokens >= MIN_PROMOTE_DECODE_TOKENS`,
  where `MIN_PROMOTE_DECODE_TOKENS = 8`) promote unpinned host VMM prefix pages
  back into device VRAM. One promotion batch coalesces every idle host-resident
  checkpoint in the hit's ancestor chain, root first, up to 256 pages, so a
  short budget makes shared ancestors device-resident first. Promotion leaves
  free device pages for the request's own writable pages: its initial
  reservation, or its full requested generation when writable pages are
  restricted to device pages. Admission then refreshes `AdmissionPlan` in place
  before commit. Short replies (`max_new_tokens < 8`) and `prompt_logprobs`
  requests attend directly to host VMM pages without bulk promotion.
- **Proactive demotion:** while no batch is in flight and free device pages
  fall below 10 percent of `device_pages`, a background-priority batch demotes
  up to 256 cold pages toward 20 percent free (`proactive_demotion_pages`).
  An attempt that finds no idle unpinned device checkpoint or no unaliased free
  host page is not repeated until the worker loop makes progress, handles an
  admin command, or enters sleep, so waiting on in-flight frames does not rescan
  the prefix tree.
- **Lenient commit:** when a batch completes, each checkpoint is remapped
  (`remap_tail_pages`) only if the batch holds its sole pin and every use
  recorded on it has completed. A checkpoint that a reader still pins, or
  whose use during the copy has not completed, keeps its source pages, and its
  destination pages return to `free_pages`. A failed batch returns destination
  pages only when the copy stream confirmed drain; otherwise they stay withheld.
- **Formal lifecycle verification:** `verification/helios-lifecycle/KvMigration.tla`
  and `helios/src/scheduler/kv_migration_lifecycle_tests.rs` check page
  ownership, pin/quiescence gating, snapshot-alias disjointness, and rollback
  conservation across demotion, promotion, and abort paths.

### Reclaimed snapshot-aliased KV pages (read-side masking contract)

When a snapshot shares physical backing with KV page IDs (`snapshot_pages`) and
`release_snapshot` drops the last reference on an aliased page, Helios returns
the page directly to `free_pages` without zeroing. Reclaimed pages therefore
re-enter allocation carrying whatever prior row bytes (such as `0x7F`/`0xFF`
FP8 E4M3FN NaN) occupy that backing storage, and are reused without pre-zeroing
across GPU request allocations, `HostStore::fetch` prefix restores, and
two-tier device↔host migrations (`KvMigrationWorker` on local and threaded
executors, `GraphExecutor::migrate_kv_pages` on multi-host `Parallel`
executors).
Complete-page transfers (published checkpoint migrations and full-page writes)
overwrite all destination `plane.unit_bytes`, whereas partial GPU request
allocations and any stored page carrying unwritten tail bytes retain prior
bytes in slots at or past the valid token length.

Correctness relies on read-side KV masking:
- Masked KV read kernels clamp token loads to `[window_start, cache_seqlens)`
  (or `valid_count` / `bound` for sparse indices and paged indexer gathers) and
  replace/predicate out-of-range V, scale, and index operands with zero (never
  multiplying an unsanitized operand by `0.0`) before MMA or reduction, so
  `0.0 * NaN` never enters softmax or output accumulation.
- **Support scope and compatibility:** SM120 `b12x` attention, MLA, and indexer
  kernels enforce read-side masking once `local-inference-lab/flashinfer#444`
  lands (head `7576cee88`, to be pinned after merge). SM103 `inkling2` TMA
  V-tile masking remains open (`#116`), and pre-fix exported cores embed
  unmasked kernel cubins and require re-export to obtain kernel-side masking.
- **Verification:** `verification/helios-lifecycle/ReclaimedPageMasking.tla`
  and `helios/src/scheduler/reclaimed_masking_lifecycle_tests.rs` verify
  `RequestScheduler` page-ownership partitioning under unzeroed reuse and
  read-side bounds over junk-bearing pages across snapshot release/re-alias,
  partial/full GPU reuse, host restore, and complete-page two-tier migration.
  `two_gpu_local_threaded_and_parallel_mask_0xff_reclaimed_kv_pages_in_place`
  in `helios/src/execution/threaded/cuda_tests.rs` exercises a synthetic PTX
  FP8 masked reader through Helios's real `Local`, `Threaded`, and `Parallel`
  executors and `HostStore` with `0xFF`/`0x7F` tails left untouched in VRAM,
  while shipping `b12x` kernels are tested in `local-inference-lab/flashinfer`.

## Policy preferences

`PolicyConfig` (`helios/src/scheduler/policy.rs`), set before admission via
`configure_policy`:

| Field | Default | Meaning |
|---|---:|---|
| `output_token_value` | 64 | Prompt-value units per output token |
| `token_fairness` | 16 | Token-rate log-utility coefficient, value/ms |
| `delivery_fairness` | 4 | Delivery-share log-utility coefficient, value/ms |
| `decode_age_price` | 0.1 | Linear output-age cost coefficient, value/ms² |
| `terminal_value` | 256 | Value per terminal retirement, in prompt-token units |
| `terminal_age_price` | 1 | Linear terminal-wait cost coefficient, value/ms² |
| `adaptation_ms` | 100 | Service-price adaptation time |
| `estimate_ttl_ns` | 30,000,000,000 | Timing freshness interval (30 s) |
| `adaptive_verification_alpha` | 1 | Exponent on prefix-survival estimates (`> 0`) |
| `adaptive_verification_alpha_by_batch` | `[]` | Optional ascending `(max_batch, alpha)` schedule overriding `adaptive_verification_alpha` per physical batch |
| `checkpoint_extra_work_fraction` | 0.05 | Fraction (`0..=1`) of prefill/decode time budgeted for optional checkpoint splits and copies (mandatory anchors and intra-batch fan-out leader prompt-end captures are uncharged) |
| `ttft_target_ms` | 0 (`interactive`: 50) | First-token wait threshold (ms) after which an overdue prompt forces the next round (`0` disables) |
| `ttft_max_chunk` | 0 | Maximum prefill chunk size on a TTFT-forced round (`0` allows largest prepared) |
| `ttft_decode_interleave` | 1 | Non-forced rounds permitted between two forced rounds of one overdue prompt |
| `ttft_order` | `oldest` | Overdue prompt tie-break: `oldest` (arrival order) or `shortest` (fewest remaining chunks, alternating back to oldest) |
| `prefill_tail_merge` | `false` | Absorb a tiny final message tail (`<= chunk/16`, clamped 64–512 tokens) across a message-checkpoint boundary into the preceding chunk when `!preserve_message_anchor` |
| `prefill_tail_balance` | `false` | Rebalance the penultimate chunk of a single-request non-terminal prefill across two balanced page-aligned catalog chunks when `chunk_size >= 12288` and `chunk_size < remaining < chunk_size + min(4096, chunk_size / 4)` (preserving atomic `prefill_spans`, checkpoint cuts, and interactive age-priced streams) |
| `prefill_merge_min_rows` | 0 | Merge interior message pieces shorter than `ROWS` into the following piece when starting from the request's own checkpoint (`0` disables) |
| `coalescing_horizon_tokens` | 64 | Output-token horizon for decode-batch coalescing bonus on queued prefills |

Coefficients express throughput/cadence preferences, not hard latency guarantees
(zero disables a term). `flare run` defaults to `--scheduler-policy balanced`;
`--scheduler-policy throughput` selects both `PolicyConfig::throughput()`
(zeroing `delivery_fairness` and `decode_age_price` while keeping token
fairness, output-token value, and terminal terms) and
`DiffusionPolicyConfig::throughput()` (zeroing `delivery_fairness` and
`step_age_price`); `--scheduler-policy interactive` keeps `balanced`
coefficients with `ttft_target_ms = 50`. The CLI selects among these three named
presets through `--scheduler-policy` (`balanced`, `throughput`, `interactive`)
while `[server] scheduler_checkpoint_extra_work_fraction` remains configurable
in `config.toml`; individual internal utility coefficients are configured only
in Helios server configuration JSON and the scheduling simulator
([CLI design](cli-design.md)). On Linux, authenticated single-device and
local-TP deployments persist measured graph duration priors (including separate
shallow/deep speculative context bins and prefill/mixed context slopes; solo
prefill and `MIXED` entries without a near-full observation (`pos_u_max <= 0.85`)
persist their retained zero-context near-full baseline `last_measured_full_nanos`,
or `0` when none exists, rather than an extrapolated partial-fill prediction) under
`~/.cache/flare/scheduler-costs`, scoped by core digest, GPU topology, executable,
driver, resolved embedding-table storage, and graph catalog (disable explicitly via
`--no-scheduler-cost-cache`) and restore them as stale priors across restarts so
the scheduler avoids cold-start mispredictions.

`DiffusionPolicyConfig` (`helios/src/scheduler/diffusion.rs`, mirrored by
`DiffusionUtilityConfig` in `scripts/scheduling_sim/diffusion.py`) sets the
analogous diffusion scheduling parameters:

| Field | Default | Meaning |
|---|---:|---|
| `job_value` | 1,000 | Completion value per image request |
| `fairness` | 15.2 | Work-rate log-utility coefficient |
| `delivery_fairness` | 3.8 | Denoise-step delivery-share log-utility coefficient (`0` in throughput preset) |
| `step_age_price` | 0.08 | Linear step-age cost coefficient (`0` in throughput preset) |
| `terminal_value` | 1,500 | Terminal decode completion value |
| `terminal_age_price` | 0.8 | Linear terminal-wait cost coefficient |
| `adaptation_ms` | 40,000 | Diffusion service-price adaptation time (used on diffusion-only cores and omni cores without active text requests; active text on omni cores uses `PolicyConfig::adaptation_ms`) |
| `estimate_ttl_ns` | 30,000,000,000 | Timing freshness interval (30 s) |
| `terminal_decode_priority` | `true` | Prioritize ready `DiffusionDecode` completions over further denoise/encode work |
| `two_stage_lookahead` | `true` | Score encode candidates with lookahead over their immediate denoise step |
| `coalescing_bonus` | `true` | Add batch-coalescing bonus to queued encode candidates sharing a resolution |

## Mixed execution contract

Mixed graphs declare `batch_capacity` in `2..=request_slots` (`<= 64`,
enumerated from core metadata), decode `token_capacity` in
`1..=completion_token_capacity` (`8` when omitted), and positive 64-aligned
`prefill_capacity` (`0` on non-mixed families). Core selection retains the
`speculation_enabled` variant matching the loaded mode (including width one
with draft-state maintenance); fixed-width limits apply identically to mixed
and separate graphs. At most one active row prefills, identified by `int32[1]`
`prefill_row` (`-1` for none) via `ScheduledStep::mixed`; prefix sums of
logical query lengths give packed offsets independent of slot IDs, inactive
rows and unused capacity perform no state mutation, and max packed extent is
`prefill_capacity + (batch_capacity - 1) * token_capacity` (`prefill_capacity >=
token_capacity` so decode-only cohorts fit).

Selection compares decode-only cohorts against best prompt row plus top
decoders (prompt-only is legal), keyed by `(kind, batch, width,
prefill_capacity)`, and includes mixed shapes in service-rate references and
two-stage lookahead (prompt absent, ready, or newly enabled). Completion
commits prompt work plus optional first token on the prompt row and accepted
prefixes on decode rows, drains feedback before queueing another frame, and
shares all checkpoint, acceptance, publication, cancellation, and
fenced-retirement contracts; state-row reservations cover max verification
width across separate and mixed catalogs. Captured mixed forwards share packed
target execution across phases (proposals, commit, output projection,
collectives, sampling); Helios never synthesizes mixed steps. With
`--mixed-prefill`, `ignition/components/capacity.py::mixed_shapes` pairs each
batch `>= 2` with every prompt bucket at width one and one multiplicative-midpoint
anchor prompt bucket per wider width inside the target-token envelope.

## Verification

CPU unit/phase tests and live HTTP integration against an idle 4-slot /
4096-prefill native service (run for ordinary, fixed-width, and adaptive
speculative modes):

```sh
cargo test --manifest-path helios/Cargo.toml --features server --lib scheduler::
cargo test --manifest-path helios/Cargo.toml --features server --lib \
  server::runtime::phase_tests::
cargo test --locked --release --manifest-path helios/Cargo.toml \
  --features runtime-core,server --target-dir flare-cli/target

FLARE_RUN_CUDA_TESTS=1 FLARE_SCHEDULER_TEST_URL=http://127.0.0.1:18131 \
  .venv/bin/python -m pytest -q -s tests/server/test_scheduler.py
```

Synthetic scheduler traces and client SSE arrival gaps do not establish GPU
throughput or per-token GPU latency; mixed capture correctness requires a core
containing mixed forwards.
