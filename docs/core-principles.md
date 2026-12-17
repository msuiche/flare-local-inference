# Flare and Helios core principles

Flare separates offline model preparation (`ignition/` and external recipe repositories such as `local-inference-lab/hyperflare-recipes`) from native CUDA-graph serving (`helios/`). This document specifies the architectural principles governing where functionality belongs across that boundary and how Helios may be extended.

Detailed runtime specifications live in [runtime-core-design.md](runtime-core-design.md), [gpu-prefix-cache.md](gpu-prefix-cache.md), [model-contract.md](../helios/model-contract.md), and [manifest.md](../helios/manifest.md). Commit-time enforcement lives in [design-review.md](design-review.md).

## 1. Extend Helios only with minimal, domain-agnostic primitives

Helios is a minimal execution host for prepared CUDA graphs, not a model or algorithm framework. When a capability requires runtime support, factor out only the smallest irreducible operating-system, CUDA driver, memory-ownership, scheduling, or lifecycle primitive that a captured graph cannot perform itself. Domain algorithms, internal memory layouts, GPU-side synchronization protocols, eviction or routing heuristics, quantization encodings, and model state-update computation belong in Ignition, model recipes, and captured programs.

Applicability across multiple models does not place a subsystem in Helios. Cross-model capabilities such as dynamic Mixture-of-Experts (MoE) weight tiering, startup kernel selection, or model-internal prefetching remain outside Helios whenever captured graphs over explicit storage can implement them. Helios validates structural safety on every primitive (alignment, bounds, lifetimes, stream drains, exit status) while treating internal buffer semantics and GPU-side protocols as opaque.

### The extension test

Before adding a Protobuf field, graph contract, or mechanism to Helios, answer four questions in order:

1. **Can captured CUDA graphs over explicit device or mapped-host storage implement this without Helios involvement?** If yes, keep it in Ignition and recipes.
2. **What is the smallest hardware, OS, or lifecycle primitive the captured graph cannot execute itself?** Isolate only that primitive (such as SM partitioning, one-shot pre-serving execution, bounded shutdown drain before host unmapping, host-to-device parameter packing, or CUDA virtual memory management (VMM) cache backing).
3. **Does the proposed contract name domain concepts or encode domain policy?** If it refers to experts, layers, quantization formats, model families, tuning protocols, or fixed batch-capacity lists, reduce it to structural geometry, opaque buffers or handles, and generic lifecycle states.
4. **Can Helios support this contract permanently under model core compatibility?** Every wire field and native mechanism is a permanent loading obligation across engine upgrades. Keeping domain logic inside exported cubins and graphs lets recipes evolve without accumulating obsolete native paths.

### Reference primitives in Helios

- **Persistent worker graphs in CUDA Green Contexts** (`Execution.persistent_workers` in [runtime_core.proto](../helios/proto/runtime_core.proto) and [manifest.md](../helios/manifest.md#persistent-worker-graphs)): Helios owns SM partitioning (`cuDevSmResourceSplit` with structured backfill and cluster alignment), cooperative grid clamping, launch ordering after startup tuning, a mapped-host stop flag with bounded stream drain before unmapping, and lock-free atomic reads of an opaque `u64` counter array. Recipes build complete GPU-resident background services (such as device-HBM/host-NUMA expert tiering, epoch reclamation, routing prediction, asynchronous TMA transfers, and prefill staging) inside captured graphs.
- **Startup tuning graphs** (`Execution.tuning_graphs` and `GraphContract.tuned_bindings` in [manifest.md](../helios/manifest.md#startup-tuning-bindings)): Helios runs referenced producer graphs once after rank transports are ready, checks one `int32` zero status word, and retains output storage through drain; candidate measurement and kernel selection remain opaque inside the graph.
- **Per-request core parameters** (`ModelContract.core_parameters` and `ValueSource::CORE_PARAMETER` in [model-contract.md](../helios/model-contract.md)): Helios validates declared names, applies defaults and inclusive ranges, binds canonical FP32 bits into prefix-history identity, and packs request rows without interpreting how captured graphs use them.
- **Storage-driven cache contracts** (`CacheContract`, `STATE_ROWS`, `KV_PAGES` in [model-contract.md](../helios/model-contract.md) and [prefix-cache-offload.md](prefix-cache-offload.md)): Helios and Selene manage opaque page planes and continuation rows (allocation, prefix hashing, pinning, eviction, preemption, offload transfer, lossless compression); captured forward and maintenance graphs execute every state update, recurrence step, and speculative rollback.
- **Offloaded n-gram tables** (`Engram` in [manifest.md](../helios/manifest.md)): Helios owns host/disk I/O, bounded pinned staging, and readiness signaling into compact GPU buffers; captured graphs own request generation and embedding consumption.

## 2. Python prepares; Helios serves captured graphs

Offline preparation in Python uses PyTorch, Transformers, Triton, and FlashInfer/b12x to load checkpoints, compose forwards, autotune operators, compile complete forwards, capture CUDA graphs, and export signed runtime cores.

Native serving in Rust loads those cores without a Python interpreter or callbacks. Steady-state serving performs no eager fallback, runtime kernel compilation, graph recapture, or GPU allocation. Requests outside prepared feature or capacity bounds fail admission explicitly with typed errors. `ignition debug-serve --direct [--eager]` ([direct-execution.md](direct-execution.md)) is strictly an explicit diagnostic path, never production serving or a fallback.

## 3. Declarative contracts over runtime policy switches

`PreparedContract` (decoded from Protobuf `ModelContract`) is validated data declaring buffer bindings, persistent-state views, dependencies, cache geometry, capacities, and frontend syntax enums. It is never a runtime policy extension point.

- Admission, page reservation and growth, eviction, preemption, readmission, offload, and graph selection are shared runtime mechanisms driven by declared geometry, capacities, and measured GPU timings.
- Keep the Helios scheduler strictly grounded in declared geometry, measured physical-program timings, and exact continuation/cohort mathematics (`scripts/scheduling_sim/`). Never pollute `helios/src/scheduler/` with ad-hoc heuristics: cross-kind hard-exclusion or dominance overrides scattered across candidate enumeration, `prune_padding`, `service_rates`, DP, and fast-path pricers; hardcoded tokenizer, chat-template, or prompt-format token thresholds in checkpoint or anchor selection (request-level intent belongs at admission/frontend); or special-case guards masking cost-model or discovery defects. Fix discovery and pricing semantics uniformly in the cost/discovery model and validate them in `scripts/scheduling_sim/`. Keep structural lifecycle bugfixes separate from scheduling policy changes.
- Per-model native traits, model-identity dispatch, `supports_*` or `can_*` boolean allowlists, and hardcoded batch-capacity or graph-shape enumerations in Helios are prohibited. Enum values, callbacks, schema names, and metadata fields must not encode the same model allowlist. Tool/reasoning parser and image preparation/layout enums identify syntax or preprocessing implementations only and cannot select scheduling, cache policy, text-graph packing, or completion behavior.
- Helios enumerates available graphs and batch capacities directly from the loaded core manifest.
- A runtime defect reproduced on one model must be traced across every supported cache scheme and applied to every compatible contract; restrictions must follow from concrete storage or execution constraints declared in the contract.
- Introducing a captured-graph operation family or changing an existing operation contract (even when reusing an existing graph kind or enum value) requires prior explicit approval from project owner Luke Alonso (`lalonso@gmail.com`). Shape and capacity variants of an unchanged operation contract do not require approval.

## 4. Explicit state, storage lifetimes, and memory topology

All model history required to continue, branch, preempt, restore, or roll back a request—KV and latent pages, partial tails, recurrent matrices, convolution and n-gram histories, saved hidden vectors, and speculative draft state—lives in declared storage and immutable content-addressed checkpoints. Inactive rows perform no state mutation.

Asynchronous work preserves strict ownership: input frames, completion frames, mapped-host control and telemetry regions, cache pages, snapshot rows, and multi-rank collective buffers remain owned until every referencing GPU fence completes and streams drain. An unconfirmed drain retains GPU and driver resources until process exit rather than risking use-after-free.

Physical memory is budgeted across loading, compilation, capture, and serving according to actual machine topology. On unified-memory systems where CPU and GPU share one DRAM pool (such as DGX Spark), host and device allocations count against one physical budget.

## 5. Direct hardware and kernel coupling

Flare supports recipe-declared NVIDIA SM89 preparation alongside its SM87, SM103, SM110, SM120, and SM121 preparation targets. It targets NVIDIA GPUs and FlashInfer/b12x directly without interchangeable kernel backends, device portability layers, or general-purpose cluster schedulers. Prefer proven b12x operators and FlashInfer sampling over duplicate kernels.

## 6. Permanent model core compatibility

Every engine version must load and serve cores supported by previous engine versions without re-export, re-signing, or changes to captured graphs. Execution ABI numbers are descriptive metadata, not loading gates; loading validates actual operations, buffers, capacities, dependencies, signatures, and resources. Protobuf additions must use compatible defaults (an absent or zero `completion_token_capacity` means `8`), reserve removed wire tags and enum values, and retain readers and tests needed by existing cores.

Minimizing Helios's contract surface (Principle 1) is what keeps permanent backward compatibility sustainable as recipes and GPU algorithms advance.

## 7. Explicit configuration and property-matched verification

Behavior is configured through recipe declarations, configuration files, or CLI flags—never environment-variable feature switches or tuning overrides (outside documented CUDA, credential, terminal, and temporary-directory policies in [cli-design.md](cli-design.md)).

Verification matches the property at risk ([verification.md](verification.md)): CPU unit/contract tests for observable behavior, `scripts/scheduling_sim/` for scheduling policy and timing rules, TLA+ models with Rust trace conformance and Kani proofs in [verification/helios-lifecycle/README.md](../verification/helios-lifecycle/README.md) for lifecycle ordering and sequential safety invariants, mutation testing for guard sensitivity, and real single- or multi-GPU execution for CUDA ordering, collectives, and performance.

## 8. Proportional complexity and single-source-of-truth ownership

Every mechanism, cache, synchronization primitive, and optimization must justify its code size, state surface, concurrency hazard, and maintenance cost with a clear, material end-to-end improvement on realistic served workloads—not isolated microbenchmarks or zero-reuse edge cases.

- **Single source of truth per invariant:** Keep each analysis and ownership rule in the layer that already owns the authoritative representation (for example, graph-node inspection and transitive reachability belong in Heliopause's native Rust exporter, never duplicated in a weaker Python/`ctypes` walker). Avoid secondary refcounted indexes or mirrored state maps unless their invariant is strictly necessary and cannot be served by the primary structure.
- **Keep pure value types simple:** Do not convert simple value types into interior-mutable `Mutex`/`OnceLock` state machines or add secondary indexes to chase sub-millisecond CPU savings that disappear inside served GPU execution time or fail to improve realistic multi-turn/shared-prefix workloads.
- **Protect the synchronous serving loop:** Never defer synchronous CPU work out of admission onto the scheduler's step-completion, boundary-publication, or retirement loop where concurrent active requests wait for the next GPU graph submission.
- **Fix root causes at the owning layer:** Eliminate unnecessary allocations, seeds, or copies at the producer or admission boundary rather than layering complex post-hoc filters, pruners, or workarounds downstream.

## 9. Zero-argument serving as the default contract

`flare run <CORE>` requires zero optional command-line flags in the vast majority of single-host and paired multi-host deployments. Hardware placement, Hub tensor-parallel planning, KV cache sizing and online extension, auxiliary embedding storage tiering, idle sleep wake-on-request, host prefix caching (once qualified), and RoCE fabric topology derive deterministically from the signed core manifest, probed machine and fabric capabilities, and persisted host or Orbit configuration through one pure, hardware-independent serving policy engine (`helios/src/runtime_core/policy.rs`), paired with multi-deployment manifest capability and memory-feasibility selection in `helios/src/runtime_core/deployment_select.rs`.

Command-line flags on `flare run` express explicit operator intent that cannot be inferred from the core or host (such as binding a non-default listener address, capping VRAM on a shared GPU, choosing an alternate scheduler policy preset, or granting unattended first-use publisher consent). Mechanism tuning knobs, experimental feature switches, and internal rank-spawning parameters do not belong in the public `flare run` interface.

### The flag admission gate

Before adding a CLI flag to `flare run` or retaining an existing one in the public surface, answer four questions in order:

1. **Can the signed core manifest, probed hardware/fabric topology, or measured runtime telemetry derive this setting?** If yes, encode the rule in the pure serving policy engine instead of requiring a flag.
2. **Is this a persistent host, model, or cluster property rather than a per-invocation override?** If yes, place it in `~/.config/flare/config.toml` (synchronized across native Flare and Ignition) or `orbit.toml` so operators configure it once.
3. **Does the flag express operator intent or internal mechanism?** Operator intent (`--host`, `--port`, `--scheduler-policy`, `--memory-limit`, `--kv-cache-limit`) belongs on `flare run`. Raw scheduler utility weights, verification alpha curves, and ungraduated experiments are tuned in code and `scripts/scheduling_sim/`, never exposed as visible or hidden CLI tuning switches on the serving binary.
4. **Does omitting the flag preserve safety, trust, and explicit failure semantics?** Zero-flag defaults never bypass Ed25519 signature verification, publisher consent, revocation checks, PCIe/RoCE safety checks, or `--memory-limit` ceilings, and never silently migrate onto another GPU when a compatible lower-ordinal GPU is occupied.

## Architectural anti-patterns

| Shortcut | Why it violates core principles | Compliant design |
|---|---|---|
| Add a model- or MoE-specific weight-offload subsystem to Helios | Pulls layers, experts, quantization layouts, and eviction heuristics into native code and permanent core compatibility debt | Expose a minimal hardware/lifecycle primitive (such as a green-context persistent worker) and implement movement, epoch reclamation, and prediction inside captured graphs |
| Break open captured forward graphs at layer boundaries for host-driven transfers | Entangles host scheduling with model internals and breaks single-launch whole-forward replay | Keep transfers GPU-driven inside captured graphs or persistent workers, or declare explicit asynchronous readiness waits |
| Add `supports_*` or `can_*` flags or model-name checks to `ModelContract` | Encodes per-model allowlists and splits shared runtime policy | Derive behavior from concrete storage views, value bindings, history regions, and capacities |
| Hardcode expected batch-capacity or shape lists in Helios | Couples runtime scheduling to one preparation catalog | Enumerate and validate available shapes directly from the loaded core manifest |
| Add cross-kind dominance bans or chat-template token thresholds to `helios/src/scheduler/` | Pollutes the cost-driven scheduler with fragile heuristics, risks fast-path vs. DP divergence, and bypasses simulator validation | Keep `prune_padding` within one graph family, place prompt/request intent at admission/frontend, and fix pricing or discovery semantics uniformly with `scripts/scheduling_sim/` validation |
| Add interior-mutable lazy caches, secondary index maps, or duplicate Python graph walkers for negligible served payoff | Adds concurrency hazards, soundness gaps, index-drift surface, and maintenance cost without material end-to-end serving gain | Keep single-source-of-truth analysis in the owning layer, fix waste at the producer, and require material served-workload payoff proportional to added complexity |
| Add a runtime fallback (eager execution, Python callback, or GPU allocation) | Violates bounded admission, latency predictability, and Python-free serving | Prepare required variants ahead of time and reject unsupported capacities at admission |
| Add an environment-variable switch for an experimental behavior | Hides configuration from plans, reports, and reproducibility | Pass settings through recipe declarations, configuration files, or explicit CLI flags |
| Require routine tuning flags or add mechanism/research CLI switches to `flare run` | Breaks zero-argument serving, splits policy across crates, and exposes uncalibrated internals as permanent CLI surface | Derive placement, tiering, memory, and topology in the pure policy engine (`helios/src/runtime_core/policy.rs`) alongside manifest feasibility selection (`helios/src/runtime_core/deployment_select.rs`), place persistent host choices in `config.toml` or `orbit.toml`, and tune algorithms in code and `scripts/scheduling_sim/` |
