# Scheduling simulator and mathematical references

[`scripts/scheduling_sim/`](../scripts/scheduling_sim/) provides the
discrete-event simulator, stationary optimality checks, completion-episode
oracle, and timing-learning validation harness for prepared-graph scheduling.
The native Rust runtime specification lives in
[prepared-graph scheduling in Helios](scheduling-runtime-design.md). Simulator
results validate scheduling mathematics and policy regressions without a GPU;
they do not establish native runtime behavior or GPU performance.

## Simulator structure and workloads

Each simulated graph is a nonpreemptible service quantum with explicit prefill
capacity, decode capacity, verification width, and execution duration in
milliseconds. Requests have known remaining prompt work, observable generated
output, explicit output limits, and hidden EOS. A tensor-parallel GPU group is
modeled as one execution resource.

| Module | Role |
|---|---|
| `model.py`, `scheduler.py`, `simulator.py` | Graph/request primitives, fixed-value baseline (`sum_i w_i*(P_i + beta*D_i)/T`), and discrete-event runner |
| `workloads.py` | Synthetic pure/mixed catalogs, 21 standard workloads, plus synthetic 16,384-token 4x GB10 TP4 fixtures (`gb10_catalog`, `prefill_storm_gb10`) |
| `utility.py` | Ongoing service utility (`UtilityScheduler`, `ServicePrice`), coalescing bonus, and first-output wait age |
| `analysis.py` | Offline exact references: `fair_allocation`, `prefill_completion_ms`, `conditional_remaining`, `output_age_area` |
| `oracle.py`, `continuation.py`, `oracle_sweep.py` | Finite-episode backward DP oracle, rollout improvement, `SerialReference`, and 11-workload sweep CLI |
| `timing.py`, `learning_policy.py`, `learning_run.py`, `learning_scenarios.py`, `learning_analysis.py`, `learning.py` | Synthetic timing-learning estimators, exploration/refresh policies (including `retained-refresh`), scenario suite, paired bootstrap gates, and CLI |

The 21 workloads in `workloads.py::workloads()` cover solo and concurrent
prefills, prompt tails (`64` and `576` tokens), low/high/heterogeneous
acceptance, up to 16 concurrent requests, mixed prefill/decode phases, delayed
arrivals, short and continuous decodes, and 4- and 8-request prompt bursts.
Durations are synthetic unless `--catalog` supplies measured complete-graph
JSON timings (`[{"name", "duration_ms", "prefill_capacity", "decode_capacity", "width"}, ...]`).

## Helios versus simulator divergences

| Dimension | Helios (`helios/src/scheduler/`) | Simulator (`scripts/scheduling_sim/`) |
|---|---|---|
| Price rebasing | `ServicePrice::rebase` preserves `p * m` across prefill chunks; `ServicePrice::rebase_upward` caps upward jumps into decode (`utility.rs`, `service.rs`) | `ServicePrice.rebase` in `utility.py` unconditionally preserves physical price on every normalizer change |
| Timing estimator | 9-sample rolling medians; 4×4 stratified (4 fill strata: `u <= 0.0625`, `<= 0.45`, `<= 0.85`, `> 0.85` × 4 context strata: `< 4096`, `4096..32768`, `32768..131072`, `>= 131072`) 3-parameter NNLS with upward floor, continuous prior-baseline cap on partial-fill upward extrapolation (`pos_u_max <= 0.85`), deep-context slope borrowing (also de-biasing retained near-full baselines), 2-bin (`<64K` / `>=64K`) speculative decode timing with post-TTL `> 20%` spike confirmation hold (`cost.rs`), and Schema-4 persisted stale priors under `~/.cache/flare/scheduler-costs` on Linux gated on near-full observations (`cost_cache.rs`) | `retained-refresh` uses a 1/8 EMA over scalar graph costs and does not model fill/context strata, partial-fill extrapolation caps, or post-TTL speculative spike confirmation (`learning_policy.py`) |
| Execution pipeline | Up to two queued frames with projected service and deferred `published_output` delivery correction; disjoint state operations may chain, but prefill drains while age-priced streams are active ([execution queue](scheduling-runtime-design.md#planning-and-the-execution-queue)) | Single graph in flight; output published immediately at completion |
| Operations and resources | `Init`, `Restore`, `Vision`, `Snapshot`, two-stage lookahead, terminal retirement, `TERMINAL_PREFILL`, admission/preemption, cache pages, `B/D/W/P` packed rounds | Pure prefill, decode, and mixed graphs only; no prerequisites, terminal retirement, cache capacity, or packed GPU allocation |
| Waiting-cost model | Excluded-only waiting (`sigma_i = (K - b) * T / b`) | `utility.py` matches excluded-only waiting; `oracle.py` and `continuation.py` charge all live decoders during every graph |
| Rate history | Entropy-dual service-weighted prices only (`ServicePrice`) | `--rate-history` selects `service`, `exponential`, or `cumulative` |

## Rate utility, stationary optimality, and rate histories

Maximizing immediate useful value per time (`sum_i w_i*(P_i + beta*D_i) / T(a)`)
alone does not establish makespan optimality, starvation freedom, or fair
sharing: `tests/test_scheduling_sim.py` encodes executable counterexamples for
greedy 129-token prefill-tail splitting, continuous-decode starvation of
prefill, and five-stream batch-four entitlement skew. Both `UtilityScheduler`
(`scripts/scheduling_sim/utility.py`) and Helios (`helios/src/scheduler/policy.rs`)
address solo prefill-tail splitting by capping non-finishing measured solo
prefill launches off the cheapest measured cover of the remaining segment to
the sequence value over sequence duration (charging decoder-age waiting only
for the launch itself).

For a frozen backlogged set, `analysis.py::fair_allocation` solves the concave
rate-utility optimum `maximize sum_i [v_i * x_i + f_i * log(x_i)]` over
wall-time mixtures of action rate vectors via pairwise conditional gradients
with exact line search, certifying suboptimality by its concavity gap.
`tests/test_scheduling_utility.py::test_stationary_prices_match_offline_rate_allocation`
checks that both `service` and `exponential` controllers achieve a utility gap
below `0.0001` relative to `fair_allocation` across three stationary regions
after 25,000 warmup and 25,000 measurement rounds (`adaptation_ms = 1000`).

`UtilityScheduler` supports three `--rate-history` modes (for adaptation time
`tau`, normalized service rate `u_i = Y_i / (m_i * T)`, and fairness weight
`f_i`):

- `service`: exact held-duration integration of the entropy-dual flow
  `dq_i/dt = (f_i - q_i*u_i)/tau`; matches Helios `ServicePrice`.
- `exponential` (simulator-only): time-decayed normalized rate EMA
  `r_i <- exp(-T/tau)*r_i + (1 - exp(-T/tau))*Y_i/(m_i*T)`.
- `cumulative` (simulator-only): lifetime time-weighted mean seeded with `tau`
  ms of prior service at fraction `1 / n`.

## Completion-episode oracle

`scripts/scheduling_sim/oracle.py` computes exact conditional schedules for
small finite workloads where all requests are present at `t = 0`, graph timings
are fixed and known, and each request carries a finite discrete prior over its
total output length `L`. After each graph, the scheduler observes accepted
output and EOS and conditions surviving priors on `L > g` for generated count
`g`; optimization runs outside each action's outcome expectation, preventing
clairvoyant choices. Backward dynamic programming solves `V(done) = 0`,
`V(s) = max_a [r(s, a) - rho * t(a) + E[V(s')]]` over all legal cohorts to
maximize `J(pi) = E[R - rho * T]` (`rho > 0`), where net episode work is
`R = P + beta * D - c_first * F - c_finish * C - c_age * A` over consumed
prompt tokens `P`, output tokens `D`, integrated prefill-wait `F`,
unfinished-wait `C`, and decode-age `A`. Exceeding `max_states` (default
`100_000`) raises an error without an approximate fallback.

Two modeling caveats distinguish the oracle from ongoing-service dispatch:
`oracle.py` charges all live decoders `a*t + t^2/2` for stream age `a` and
graph duration `t` (rather than excluded-only waiting), and every complete
schedule finishes the same expected useful work `E[P + beta * D]`, making
`beta` additive on finite episodes; sustained phase tradeoffs require the
ongoing-service simulator. For packed prefill graphs
(`prefill_batch_capacity >= 2`), `oracle.py` enumerates every prefill-only
cohort of `2..=prefill_batch_capacity` requests whose per-lane work stays
within `prefill_capacity` and whose sum stays within `packed_token_capacity`
(each completing lane independently emits one first token), providing the exact
reference for `_select_packed_prefill_lanes` in `scheduler.py`
([packed-prefill-design.md](packed-prefill-design.md)). The separate Dinkelbach
parametric ratio solver
(`Oracle.solve`, maximizing `E[R] / E[T]`) can reward wasting time when net
episode value is negative
(`test_normalizing_negative_net_value_by_episode_time_can_reward_waste`).

`Oracle.rollout` evaluates any completing baseline's exact continuation surplus
`V_pi(s)` and improves it via `[r(s, a) + E[V_pi(s')] - V_pi(s)] / t(a)`,
which cannot decrease expected surplus under the fixed time price `rho`.
`SerialReference` (`scripts/scheduling_sim/continuation.py`) provides a
cheaper baseline that finishes requests in input order from per-request
isolated tables without joint acceptance branching;
`helios/src/scheduler/valuation.rs::serial_metrics` mirrors this composition in
`#[cfg(test)]`-only Rust and is not called by the Helios selector.

Run the 11-workload sweep (matching optimum when `surplus_gap < 1e-7`):

```sh
.venv/bin/python -m scripts.scheduling_sim.oracle_sweep \
  --decode-values 1,64 --time-values 0.1,1 --age-prices 0,0.01,0.1 \
  --output /tmp/flare-oracle-sweep.csv
```

## Validation protocol and acceptance gates

Changes to graph selection, service pricing, timing estimation, refresh or
exploration budgets, or cohort algorithms must pass the Python test suite and
simulator checks without a GPU:

```sh
.venv/bin/python -m pytest tests/test_scheduling_*.py -q

.venv/bin/python -m scripts.scheduling_sim --policy utility --decode-values 64 \
  --rate-history service --token-fairness 16 --delivery-fairness 4 \
  --adaptation-ms 100 --age-price 0.1 --horizon-ms 15000 \
  --output /tmp/flare-utility
```

Timing-estimator and funded-refresh changes require the two-stage screening and
heldout validation protocol in `scripts/scheduling_sim/learning.py` (using
`--reference ttl` for retained-cost evaluations; `--output` must name a
nonexistent directory; `--comparison-configs` adds fixed controls outside
nomination and multiplicity). In `learning_policy.py`, `initial_discovery =
"interpolated"` matches `native` when `age_price == 0` or no active decoding
stream waits; when `age_price > 0` with active decoders and a decode graph is
measured before any solo or packed pure-prefill peer, cold discovery seeds from
the smallest eligible pure-prefill token capacity (preferring solo on ties),
backs off on missing/zero timing whenever a measured `decode_capacity > 0`
incumbent is eligible until one completes (falling back to natural-fit/packed
after two consecutive failures and one final yield), and once any pure-prefill
peer is measured estimates unmeasured solo `<= natural_fit` and packed shapes
via equal-capacity peer (same batch class first), linear interpolation (clamping
non-monotonic pairs to the larger peer), or upward secant extrapolation from two
strictly slower-ordered smaller anchors (falling back to natural fit without a
positive slope). Interpolated candidates compete on value rate without polluting
normalizers, execute as bootstrap without earning/spending exploration credit,
and suppress discretionary exploratory nominations while guarded (`ttl` and
`jitter` retain default `"productive"`, while `"native"`/`"interpolated"` govern
first discoveries and preserve expiry re-probing; native resolved prefill kinds,
atomic spans, checkpoint cuts, `Resume`, prompt-only vs decode-bearing `Mixed`,
and terminal `Snapshot` lanes are covered in
[the scheduling runtime design](scheduling-runtime-design.md)):

```sh
# 1. Screen on tuning seeds 0..16; nominates up to three nondominated configs.
.venv/bin/python -m scripts.scheduling_sim.learning \
  --preset screen --screen-grid --reference ttl \
  --workers 12 --output /tmp/flare-learning-tuning

# 2. Freeze nominated.json, then evaluate on disjoint heldout seeds 10000..10064.
.venv/bin/python -m scripts.scheduling_sim.learning \
  --preset validate --configs /tmp/flare-learning-tuning/nominated.json \
  --reference ttl --workers 12 --output /tmp/flare-learning-validation
```

An explicit disjoint 64-seed range (`--seeds START:END`) may replace
`10000:10064`. The `smoke` preset and partial scenario subsets are diagnostic
only and cannot qualify a policy. Heldout failures never weaken gates or
authorize retuning on heldout seeds.

Acceptance gates enforced by `scripts/scheduling_sim/learning_analysis.py` and
`tests/test_scheduling_utility.py`:

- **Core stationary workloads** (30 occupied s learn, 120 occupied s measure,
  bounded drain): every applicable workload must retain at least `98%` of the
  reference's busy useful throughput and at most `105%` of its per-seed p99
  TTFT and p99 decode gap, evaluated on ratios of mean per-seed metrics by
  paired seed-cluster bootstrap (`2000` replicates) at one-sided confidence
  `1 - 0.05 / K` (`K` in `1..=3` frozen configurations), with at least `100`
  uncensored endpoints per seed, zero unresolved censoring, and no extra
  unfinished or starved requests.
- **Recovery fixtures** (unique best rate `>= 20%` above runner-up, step change
  at 30,000 occupied ms): at least `61 / 64` seeds (`ceil(0.95 * 64)`) must
  recover within `60` occupied seconds (`>= 95%` ordinary execution time on the
  best graph across sustained 10-occupied-second completion windows).
- **Estimator calibration and reset diagnostics:** matched-likelihood nominal
  95% interval coverage `>= 90%` at `16` and `1,000` samples with median width
  at `1,000` at most `1/4` of width at `16`; stationary empirical regime-reset
  frequency `<= 1%` (`0 / 64` seeds).
- **Stationary rate utility:** utility gap `< 0.0001` to
  `analysis.py::fair_allocation`.

Among configurations passing every gate, selection maximizes geometric-mean
core throughput, then minimizes worst decode-tail ratio and probe expense.
