# Working on Flare

Flare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs (named Hyperflare in `README.md`; Flare in code, CLI, and docs). Repository layout:

- `ignition/`: recipe-free Python preparation library and CLI (`ignition-core` / `ignition.cli.main`) using PyTorch, Transformers, and FlashInfer/b12x. Official model recipes, reusable b12x model components, tuning fixtures, numerical references, and qualification drivers live in [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
- `heliopause/`: Rust PyO3 extension (`flare_heliopause`) built for Ignition; depends on `helios/`.
- `helios/`: native Rust serving runtime replaying prepared CUDA graphs with no Python or preparation dependency.
- `flare/` & `flare-cli/`: application library and `flare` CLI (including Orbit controller/agent in `flare-cli/src/orbit/`).
- `selene/`, `selene-manager/`, `eos/`: host/disk prefix-cache checkpoint storage, shared pool manager (`selene`), and OS primitives.
- `flare-winui/`: Windows desktop client on `flare/`.
- `tests/`, `scripts/` (`scripts/scheduling_sim/`), `verification/helios-lifecycle/`: core Python tests, scheduling simulator, and TLA+ lifecycle models.
- Each Rust crate owns its own `Cargo.lock`; there is no Cargo workspace.

## Required setup, commit review, and prose rules

On entering a clone or worktree, and after pulling changes, read this file, [docs/core-principles.md](docs/core-principles.md), [docs/design-review.md](docs/design-review.md), and [.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md). Enable `.githooks/commit-msg` per [hook installation](docs/design-review.md#hook-installation) while preserving any active hooks, and complete the staged-diff review before every commit.

Apply [.agents/skills/repo-prose/SKILL.md](.agents/skills/repo-prose/SKILL.md) to all documentation, comments, docstrings, names, errors, commits, PRs, issue/review comments, plans, and agent reports. Every repository document has one or both purposes: specifying architecture or instructing agents how to work in the repository. Mark unimplemented specs `designed, not implemented`, state support as present qualification, track unresolved work in [docs/TODO.txt](docs/TODO.txt), and never add defect reports, investigation logs, run journals, or development audit/receipt/provenance bundles.

Every delegated task must include the resolved absolute path of `.agents/skills/repo-prose/SKILL.md`, require the delegate to read and follow it, and pass that requirement to further delegates. Review returned prose before incorporating or publishing it.

## Required PR descriptions and contact

Every PR description (and commit body per [design-review.md](docs/design-review.md)) must stand on its own without the diff or conversation and answer four questions **in this exact order**:

1. **Why is this change proposed?** State the affected workflow, concrete defect/cost/missing capability, why it matters, and the dataflow/ownership/execution constraint making this approach valid.
2. **What exactly changed?** Name affected components and give an explicit before/after description of behavior, numerical, compatibility, and lifetime changes.
3. **What benefit or result is claimed?** Distinguish expectations from measurements; state headline comparisons, metric direction, scope, and limitations without attributing combined-stack gains to one PR.
4. **What evidence supports those claims?** Connect each material claim to tested behavior, baseline/reference, configuration, results, skipped checks, and concrete reproduction commands. Never invent evidence.

Keep a clear hierarchy (central design and principal risks before details; avoid exhaustive file/buffer/test inventories), resolve internal shorthand and stacked-PR dependencies, and omit empty process assurances ("reviewed", "ready to ship"). Scale length to the change; fixed headings are not required.

End every PR and issue description after the technical explanation with a contact line giving the opener's Discord username without a leading `@` (for example `Discord: example_user`) or `Discord: no username provided`. Never omit the line; an agent uses the person it acts for (asking when unknown, never guessing or using its own identity).

## Scope, architecture, and boundaries

Single-host execution and cross-node tensor parallelism are in scope. Orbit supervises serving ranks, reconciles saved groups through `flare orbit apply`, validates and optionally saves fabric orders through `flare orbit check --write`, advertises agents over mDNS by default, and can launch `ignition export` and `ignition join` on paired preparation hosts; direct multi-host preparation does not require Orbit. Every contribution must address an explicit maintainer request, demonstrated defect, measured performance/memory issue, or inaccurate documentation.

- **Non-negotiable boundaries:** Follow all nine principles in [docs/core-principles.md](docs/core-principles.md) (minimal domain-agnostic Helios primitives, Python prepares / Rust serves captured graphs, declarative `PreparedContract` with shared heuristic-free runtime policy and no `supports_*`/`can_*` or hidden model allowlists, explicit state/lifetimes/unified DRAM budgets, direct SM103/SM120/SM121 + FlashInfer/b12x coupling, permanent backward model core compatibility, explicit configuration, proportional complexity with single-source-of-truth ownership, and zero-argument `flare run <CORE>` serving backed by the shared pure policy engine). Reject unapproved scope expansion (CPU/non-NVIDIA backends, interchangeable backends, training/fine-tuning, multi-model hosting/routing, unrelated APIs, general cluster orchestration), weakened guarantees, ad-hoc scheduler heuristics, duplicate cross-layer analyzers, unsupported abstractions/churn without material served payoff, mechanism/research CLI switches on `flare run`, and mock/source-text-only tests. Neither feature requests, passing tests, flags, temporary paths, nor design acknowledgments waive architectural invariants; recommend rejection rather than rescuing violations.
- **Repository-specific boundaries:**
  - New captured-graph operation families or changed operation contracts require prior explicit approval from project owner Luke Alonso (`lalonso@gmail.com`).
  - Keep `ignition/components/` limited to the 15 Helios-ABI runtime interface modules (`async_transfer`, `capacity`, `completion`, `engram`, `flashinfer_sampling`, `grammar_delivery`, `logprobs`, `ngram_delivery`, `readiness`, `roce`, `sampling`, `state`, `state_transfer`, `vision_delivery`, `vision_state`), enforced by `tests/preparation/test_core_boundary.py`. Put reusable b12x/Triton model blocks and non-RoCE collective wrappers in `hyperflare_recipes/components/` in `hyperflare-recipes`. Core `ignition` must never import `hyperflare_recipes` or add plugin discovery.
  - DeepSeek DSML markup parsing belongs to the pinned `deepseek-recipe` crate; fix the dependency and bump its pin rather than adding a second parser in Helios.
  - Never read environment variables as feature toggles, tuning overrides, or debug switches; only the documented CUDA, credential, terminal, temporary-directory, and test-opt-in variables ([docs/cli-design.md](docs/cli-design.md)) are permitted, and test variables must not alter code under test.

## CUDA kernel and model optimization authorship

Claude Opus, Fable, Sonnet, and Haiku models are not reliable for low-level kernel changes in this project. Do not use them to design or implement low-level CUDA kernels (CUDA C++, PTX, CuTe DSL, Triton) or changes to existing model fusion and GPU execution optimizations (projection packing, fused arithmetic, stream overlap, scratch aliasing in optimized model paths), and do not incorporate their generated changes to those mechanisms through another contributor or agent. General PyTorch modeling, recipe integration, checkpoint loading, frontend processing, preparation orchestration, CLI/runtime work, tests, and documentation are permitted outside those restricted mechanisms.

## Choose guidance by task

Read the guidance for every affected task before implementing or running work:

| Task | Required guidance |
|---|---|
| Build, install dependencies, or launch Flare | [Serving quickstart](QUICKSTART.md) for prepared cores; [Build, run, and test](#build-run-and-test), [environment setup](docs/model-preparation.md#environment-setup), [CLI design](docs/cli-design.md) |
| Prepare, export, or serve an existing model | [Model preparation](docs/model-preparation.md) and [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes); [direct execution](docs/direct-execution.md) for `--direct` fault reproduction |
| Add or change a model recipe or reusable b12x component | Work in [`hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) following [model development](docs/model-development.md) and [preparation development](docs/preparation-development.md) |
| Change tuning, compilation, memory planning, capture, or TP prep | [Preparation development](docs/preparation-development.md) and [preparation resources](docs/model-preparation.md#preparation-resources) |
| Change Helios runtime, caches, transport, or frontend | [Core principles](docs/core-principles.md), [model contract](helios/model-contract.md), [manifest](helios/manifest.md), [Helios README](helios/README.md), [GPU prefix cache](docs/gpu-prefix-cache.md), [same-process TP](docs/same-process-tp.md) |
| Change Protobuf metadata, core format, loading, export, or signing | [Core principles](docs/core-principles.md), [runtime core design](docs/runtime-core-design.md), [core format](docs/core-format-design.md), [signing](docs/signing.md), [model contract](helios/model-contract.md) |
| Diagnose or optimize GPU performance | [GPU performance work](docs/performance-work.md), plus affected preparation or model docs |
| Change CLI, HTTP API, or configuration behavior | [CLI design](docs/cli-design.md) and [API](docs/api.md) |
| Change graph selection, scheduling policy, or timing estimates | [Scheduling runtime](docs/scheduling-runtime-design.md), [packed prefill](docs/packed-prefill-design.md), and [scheduling simulator](docs/scheduling-theory.md) |
| Change speculative decoding, logprobs, or prompt scoring | [Speculative decoding](docs/mtp-design.md) and [logprobs](docs/logprobs-design.md) |
| Change prefix-cache offload, host tiers, Selene, or manager | [Prefix-cache offload](docs/prefix-cache-offload.md), [Selene manager](selene-manager/README.md), [protocol](selene-manager/PROTOCOL.md) |
| Change Orbit, host agents, or multi-host prep/serving/RoCE | [Orbit](docs/orbit.md) and [multi-host serving](docs/multi-host.md) |
| Change Helios lifecycle, cancellation, or rank coordination | [Verification](docs/verification.md), [lifecycle verification](verification/helios-lifecycle/README.md), [helios-lifecycle skill](.agents/skills/helios-lifecycle/SKILL.md) |
| Build or change Windows serving or desktop client | [Windows serving](docs/windows.md) and [WinUI client](flare-winui/README.md) |
| Build containers, Debian packages, or release archives | [Packaging and releases](docs/packaging-and-release.md) and [third-party notices](THIRD_PARTY_NOTICES.md) |

Sampling or frontend changes must also satisfy [sampling and frontend metadata](docs/model-development.md#sampling-and-frontend-metadata) and [prompt renderers and checkpoint boundaries](docs/model-development.md#prompt-renderers-and-checkpoint-boundaries).

## Build, run, and test

Run from the repository root:

```sh
cargo build --release --manifest-path flare-cli/Cargo.toml
# Local core Ignition/Heliopause development (official recipe exports run from hyperflare-recipes):
python3 scripts/setup_preparation.py
```

For serving-only Rust changes, rebuild Flare and load a compatible core (`flare-cli/target/release/flare run CORE`; stop with Ctrl-C or SIGTERM so native replay drains cleanly). Changing prepared kernels, capacities, or core format requires re-exporting a core (see [re-exporting with cached weights](docs/model-preparation.md#re-exporting-with-cached-weights)).

`ignition debug-serve` (native, `--direct`, or `--eager`) is strictly diagnostic ([development without core export](docs/cli-design.md#development-without-core-export); native `debug-serve` requires Heliopause's `qualification` feature). Never use it for production serving or comparative runtime benchmarks—benchmark exported cores through `flare run`.

Run Python tests and Rust crate suites (matching `.github/workflows/rust-cpu.yml`; `--target-dir flare-cli/target` shares build outputs):

```sh
.venv/bin/python -m pytest tests/cli -q

cargo test --locked --release --manifest-path eos/Cargo.toml --target-dir flare-cli/target
cargo test --locked --release --manifest-path selene/Cargo.toml --features test-support --target-dir flare-cli/target
cargo test --locked --release --manifest-path selene-manager/Cargo.toml --features test-support --target-dir flare-cli/target
cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server --target-dir flare-cli/target
cargo test --locked --release --manifest-path flare/Cargo.toml --target-dir flare-cli/target
cargo test --locked --release --manifest-path flare-winui/bridge/Cargo.toml --target-dir flare-cli/target
cargo test --locked --release --manifest-path flare-cli/Cargo.toml
```

GPU tests skip unless `FLARE_RUN_CUDA_TESTS=1`; TP tests also need `FLARE_RUN_TP_CUDA_TESTS=1` and assigned `CUDA_VISIBLE_DEVICES`. Checkpoint/core/service tests read suite-specific variables (such as `FLARE_API_TEST_URL`) and skip when unset—always report skipped tests as unrun checks. Helios chat-template tests require `FLARE_TEST_TEMPLATE_DIR` populated by `tests/frontend/prepare_templates.py` and at least 64 MiB locked-memory limit.

Select ordinary tests, Kani, TLA+, mutation testing, or GPU execution per [docs/verification.md](docs/verification.md). When a defect or excess fixed VRAM appears in one model, inspect shared components and equivalent paths across recipes and follow [cross-model scratch planning](docs/performance-work.md#cross-model-scratch-planning). Track follow-up items in [docs/TODO.txt](docs/TODO.txt).
