# Ignition preparation and Flare serving commands

For environment setup and model-specific launch workflows, see
[model preparation and serving](model-preparation.md). For HTTP APIs, metrics,
and mDNS records, see [native inference APIs](api.md).

## 1. Principles

- **Zero-argument serving (`flare run <CORE>`).** Standard single-host and
  paired multi-host launches require zero optional flags. Hardware placement,
  deployment/TP selection, KV limits and online extension, auxiliary embedding
  tiering, idle sleep wake-on-request, and RoCE fabric topology derive through
  the pure serving policy engine (`helios/src/runtime_core/policy.rs`), paired
  with multi-deployment manifest capability and memory-feasibility selection in
  `helios/src/runtime_core/deployment_select.rs`, from the signed core manifest,
  probed machine/fabric state, and host or Orbit configuration.
- **Intent, not mechanism.** Flags name user decisions (GPUs, concurrency,
  storage, listener, scheduler policy); execution geometry (context, pages,
  snapshots, buckets, workers, body limits) derives from the recipe, host, and
  capacities. Raw scheduler utility weights, verification alpha schedules, and
  experimental switches are tuned in code and `scripts/scheduling_sim/`, never
  exposed as CLI flags on `flare run`.
- **Recipe-owned models.** Checkpoints, pinned revisions, TP sizes, cost
  models, sampling defaults, and `RecipeParameters` live in external recipe
  packages ([`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)),
  never in core `ignition`.
- **Two-level precedence, no settings env layer.** Flags > `~/.config/flare/config.toml`
  > recipe/core defaults. Flare reads environment variables only for:
  `CUDA_VISIBLE_DEVICES` (`--gpus` ordinals); `CUDA_DEVICE_MAX_CONNECTIONS`
  (preserved when set to a non-empty value; `flare` defaults it to `32` before
  CUDA initialization when selecting more than one local GPU); non-Windows
  CUDA toolkit fallback
  when `[paths] cuda` is unset (`ignition/cli/environment.py`: non-empty
  `CUDA_HOME`, else `/usr/local/cuda`, unsetting blank `CUDA_HOME`; keeps
  pre-set `TRITON_PTXAS_PATH` and prepends `<toolkit>/include` to `CPATH`);
  Hub auth when `--token-file` is omitted (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
  `HF_TOKEN_PATH`, `HF_HOME` — never `HF_HUB_CACHE` or `HF_ENDPOINT`);
  `TERM=dumb` (disables styling/animation); `TMPDIR` (fallback scratch,
  including `kv_codec` cubins when `[paths] kernel_cache` is unset/unwritable);
  and on Unix, `HOME` solely as a home-directory fallback when the running UID
  has no system user-database entry (validated as a non-empty absolute path
  without `..` components; see
  [serving container](packaging-and-release.md#serving-container)).
- **Estimate before load, size from the device.** Preparation estimates GPU
  memory to pick GPUs and reject infeasible plans pre-load; page pools size
  from free device memory at load time.

## 2. Commands

This repository installs recipe-free `ignition` and console script
`ignition-core` (`python -m ignition`); `ignition` with bundled official
recipes comes from [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
Subcommands (`ignition/cli/__init__.py`): `export`, `debug-serve`, `bench`,
`join`, `convert`, `edit`, `keygen`, `key-password`, `sign`, `relocate-weights`. `MODEL`
is a recipe alias, Hub ID (`org/name[@revision]`), or local checkpoint
directory; when omitted, `export`, `debug-serve`, and `bench` all call
`resolve_model()` (`defaults.model`, else `UsageError`; `bench` has no
hardcoded fallback). `MODEL --help` generates that recipe's `RecipeParameters`
offline without importing PyTorch, probing GPUs, or reading `config.toml`.

See `flare-cli/src/cli.rs` for the full `flare` subcommand and flag grammar:

- Serving & diagnostics: `run`, `download`, `inspect`, `doctor`, `parallax`
  (alias `worker`).
- Trust & model cache: `trust revoke`, `models` (`list`, `inspect`, `download`
  aliasing `flare download`, `downloads`, `select`, `remove`, `gc`);
  `--core-cache` accepts aliases `--model-cache` and `--package-cache`.
- Multi-host (Unix only; Windows rejects them): `agent` (`install`, `pair`,
  `reset`; `--no-mdns` suppresses `_flare-agent._tcp.local.` broadcast), `orbit`
  (`discover`, `pair`, `controllers`, `check`, `prepare`, `apply`, `status`,
  `run`, `attach`, `stop`, `sleep`, `wake`, `rm`, `forget`, `push`, `cores` aliasing `packages`,
  `ls`, `dashboard`); see [multi-host serving](multi-host.md) and
  [Orbit](orbit.md).

`flare run --hosts` runs rank 0 locally and forwards resolved options (excluding
rank 0's local `[memory] limit` and `[memory] reserve`) to paired peers; when `--hosts` is omitted on
a multi-host core, `flare run` auto-targets a sole matching saved Orbit cluster
or paired peer set. `flare orbit run` applies serving flags to all ranks and
rank-0 flags (`--host`, `--port`, `--served-model-name`, `--core-parameter`, `--no-advertise`,
`--scheduler-policy`, `--sleep-on-idle`, `--sleep-on-idle-level`,
`--wake-on-request`, `--no-wake-on-request`, and `--api-key-file` read on rank
0) to rank 0. Retired scheduler/MTP flags found in saved `orbit.toml` groups are
warned and dropped on load/apply.
`--transfer-streams N` (`1..=64`, default `8` or saved group value) sets
parallel fabric TCP streams per destination file on `orbit push`/`orbit run`
(`flare-cli/src/orbit/controller.rs` also forwards it to serving ranks) and per
peer on `flare run` / multi-host `ignition export`.

### GPU graph latency benchmark

`ignition bench [MODEL]` prepares target/draft checkpoints, captures the
selected graph catalog, and times complete speculative rounds (or one exact
prefill chunk with `--prefill`) using CUDA events, with no HTTP listener or
export. TP runs report the slowest rank's duration. See `ignition/cli/bench.py`
for all flags (`--prefill`, `--batches`, `--contexts`, `--verify-width`,
`--verify-prefixes`, `--speculation-study`, `--study-widths`, `--warmup`,
`--repetitions`, `--seeds`, `--output`).

- **Timed boundary and `ignore_eos`.** Speculative timing covers proposals,
  target verification, vocabulary projection, sampling, and state commit
  (`--prefill` times the final chunk after an untimed `context`-token prefix,
  Inductor-compiled unless `--no-compile`). Preparation, prefix prefill,
  same-device mutable-state snapshot/restore, scheduling, and HTTP stay outside
  timing. Requests use `ignore_eos: true` so sampled EOS tokens stay real
  pending/accepted tokens without ending the request, preserving fixed widths.
- **`--speculation-study` and `--study-widths`.** Prepares private single-request
  graphs (`--batches 1 --max-concurrency 1`, widths from `8,13,16`, overriding
  checkpoint nominal block size) omitting native completion publication and
  export. `--study-widths` shares one tuning session, weights, prefill graph,
  and restored state across widths to isolate depth. JSON records
  `cuda_graph_speculation_study_latency_ms`, `native_completion_publication=false`,
  untimed per-seed diagnostic `acceptance` observations, `emitted_counts`, and
  `useful_tokens_per_gpu_second` (not serving throughput).
- **Status.** Equal-weight mean of case medians in milliseconds (lower is
  better), separate per GPU class. `--output` updates after each seed:
  completed runs record `status: complete`, failed runs preserve partial
  samples with `status: incomplete` and no aggregate score.

## 3. Parameters

### 3.1 Ignition command-line flags

Core `ignition` owns universal `RecipeParameters` (`--max-concurrency`,
`--prefill-chunk-size`, `--autotune-effort`, `--compile-workers`,
`--lock-gpu-clocks`, `--no-compile`, `--roce-ring`, `--roce-chain`) and the
four Helios `GraphOperation` ABI groups (`SpeculationParameters`,
`VisionParameters`, `PromptLogprobsParameters`, `MixedPrefillParameters`).
Recipes declare model-specific groups directly; undeclared flags raise usage
errors, and resolved values serialize into `PreparationManifest`.

- **Weight caching (`--no-weights` vs `--reuse-weights`, `export` only).**
  Mutually exclusive, and both are rejected during unified multi-deployment
  (`--tp` or recipe-declared multi-variant) export. Normal export hashes live
  weights and reuses matching cached blobs; `--no-weights` keeps live hashing
  and fails on any missing or changed weight payload (state and executable
  payloads still write fresh). `--reuse-weights` reuses the cached default
  version's signed weight hashes and mappings (including Engram/PLE tables and
  TP partitions) without reading live weight bytes or rehashing cached blobs,
  requiring matching recipe, checkpoint revision, GPU architecture, TP size,
  named weight views, shapes, strides, packing, and checkpoint mappings. Cached
  allocations that disappear or hold only omitted views are skipped, and
  retained views may move to different offsets or allocations (including
  splitting, merging, reordering, or untying aliased views) without requiring a
  single allocation-wide offset shift; adjacent spans contiguous in both
  destination and source coalesce, and zero-elided ranges stay elided. Missing
  payloads, incompatible metadata, overlap with cached non-weight or strided
  initializers, conflicting destination aliases (including zero-versus-stored
  overlaps), or declared weight-group spans lacking a matching retained view
  fail export.
- **Unified multi-TP export (`--tp`, `--fail-on-divergence`, `export` only).**
  `--tp N[,N...]` exports comma-separated tensor-parallel sizes into one signed
  core sharing canonical LCM weight shards (defaulting to a single deployment
  sized by `--gpus`, or `--ranks` on multi-host exports). When `--tuning-gpus`
  is also supplied across multiple `--tp` sizes on single-host exports, each
  child deployment places its serving GPUs first, truncates the remaining pool
  to complete `tp`-sized replicas within any explicit `--compile-workers` limit,
  and omits `--tuning-gpus` when at most one replica fits. On multi-host exports
  (`--ranks N --rendezvous ADDR:PORT --tp ...`), the checkpoint must already be
  cached locally on rank zero, multiple `--tp` entries require
  `max(tp) <= N`, while a single `--tp` entry without multi-variant recipe
  entries must equal `--ranks`; rank zero coordinates peers once and spawns
  fresh per-TP child exports on the participating subset `0..tp-1`,
  deduplicating peer LCM atoms into rank zero's atom store before assembling one
  unified core. `--fail-on-divergence` fails export if any shared or partitioned
  view produces distinct SHA-256 bytes across deployments instead of routing
  diverged views per-TP. `--max-concurrency` accepts either a single positive
  integer `N` or a per-TP schedule `TP:N,...` (for example `1:32,2:64`, with
  unlisted `--tp` sizes retaining their default); per-TP schedules require
  `--tp`, reject TP keys absent from `--tp`, resolve and validate each `--tp`
  size independently, and rewrite to plain integers on each child deployment.
  Unified export variants apply their declared `strip_flags` and `extra_args`
  to each child deployment's `explicit_flags` during planning and
  `adjust_resolved` as well as child argv rewriting.
- **Speculative catalogs.** Complete programs are identified by `(B, D, W, P)`
  (request capacity, actual proposal draws, per-request width, aggregate target
  rows); standalone proposal/verification graphs are not loadable. `--no-mtp`
  omits draft weights/state; `--include-no-mtp` adds ordinary graphs so
  `flare run --mtp-draft-tokens 0` can disable speculation at load time.
  `--speculative-token-capacity` caps physical target rows;
  `--speculative-graph-budget` caps packed round graphs (excluding width-one
  and ordinary graphs) and must cover both physical-row endpoints per eligible
  bucket in `BATCH_CAPACITIES` (at least 14 at concurrency 32 / 128 rows, or 16
  at concurrency 64).
- **Prompt scoring & tuning resources.** `--prompt-logprobs` captures scored
  prefill graphs ([prompt scoring](logprobs-design.md#prompt-scoring)).
  `--tuning-gpus`, `--compile-workers`, `--autotune-effort`, and
  `--lock-gpu-clocks` are documented in
  [preparation resources](model-preparation.md#preparation-resources).

#### Development without core export

`ignition debug-serve` is strictly for diagnosing model and preparation faults;
do not use its native, `--direct`, or `--eager` modes for serving or
apples-to-apples performance comparisons (use `ignition export` + `flare run`).
Native `debug-serve` hands captured graphs to Helios in-process, retains
bounded preparation cache backing, and requires Heliopause built with
`--features=qualification` (`uv pip install --python .venv/bin/python --no-deps
./heliopause --config-settings 'build-args=--features=qualification'`).
`--direct` (with `--eager`, `--graph-times PATH`) schedules in Python without
Helios or `qualification` ([direct execution](direct-execution.md)).
`--prefix-cache-states N` is `debug-serve`-only.

### 3.2 Native serving flags

`flare run CORE` reads `~/.config/flare/config.toml` (`--config PATH` overrides)
with flags winning. `flare-cli/src/cli.rs` is authoritative for the complete
flag set (including `--roce-switch-only`); `flare run --help` works before or
after `CORE` without opening the core or initializing CUDA (exit 0 help, 2
usage). For containers, see [serving container](packaging-and-release.md#serving-container).

- **Deployment pinning (`--deployment ID`) and automatic GPU/TP selection.**
  `flare run`, `flare orbit run`, and `flare orbit push` accept
  `--deployment ID` to select one authenticated deployment directly by signed
  `deployment_id` from a payload-format core (rejected on legacy cores or with a
  conflicting `--tensor-parallel` size), skipping automatic capability selection
  and cluster re-negotiation. When `--gpus` and `--tensor-parallel` are omitted,
  `flare run` filters out incompatible GPU architectures within
  `CUDA_VISIBLE_DEVICES`, fails closed if a compatible lower-ordinal GPU is
  occupied, evaluates resident deployments before offloaded deployments inside
  `--memory-limit`, and selects the largest feasible TP across compatible GPUs
  (preferring full pairwise NVLink P2P subsets). Hub downloads pass compatible
  per-platform GPU counts and fall back across `<platform>-tp<K>` revisions on
  HTTP 404; cached verified Hub-origin cores warn and serve locally when Hugging
  Face is unreachable (still rejecting HTTP 401/403/404 and reachable key
  revocation).
- **Scheduler controls.** `--scheduler-policy balanced|throughput|interactive`
  (`[server] scheduler_policy`, default `balanced`) preserves token-service
  fairness; `interactive` uses `balanced` coefficients with a `50 ms`
  first-token wait target (`ttft_target_ms = 50`). Internal scheduler utility,
  TTFT, and prefill-merge coefficients live in code and
  `scripts/scheduling_sim/` rather than CLI flags. `[server]
  scheduler_checkpoint_extra_work_fraction` (default `0.05`, finite `[0,1]`)
  remains accepted in `config.toml` for backward compatibility, and
  `--no-scheduler-cost-cache` stays hidden for profiling runs.
- **Load-time capacity reductions.** `--max-concurrency` and `--mtp-draft-tokens`
  must fit prepared capacities (concurrency 3 uses batch-4). Actual `D` is
  never inferred from `W`; uncaptured draft reductions fail before GPU
  allocation. `--mtp-draft-tokens 0` disables draft execution/maintenance while
  retaining draft weights (freeing weights needs `--no-mtp` export).
  `--[no-]mtp-adaptive-verification` stays hidden for live test compatibility;
  verification token budget and alpha curves are calibrated in code and
  `scripts/scheduling_sim/`. Execution ABI labels do not gate loading, and
  `COPY_DRAFT` graphs are ignored.
- **Dynamic pools & online KV extension.** `--pool-vram` caps
  `Capacity::DEVICE_POOL` per GPU; `--pool-ram` caps pinned
  `Execution.async_transfers` per host (split evenly across local discrete
  ranks). Both accept `0`, size (`12G`), reserve (`-8G`), or fraction (`0.25`)
  and are ignored when undeclared. `--kv-cache-extend off|auto|ram|<TOKENS>`
  (for example `512k`, `2M`; default `auto`, or `[memory] kv_cache_extend`)
  extends unpinned online `KV_PAGES` beyond device VRAM via host-backed CUDA
  VMM (`[0, device_pages)` in device VRAM and `[device_pages, total_pages)` in
  host RAM, with parked continuation snapshots aliasing the host tail; planes
  declaring `Sizing.pin_in_device = true` stay VRAM-resident across `[0,
  total_pages)` and can cap growth with `"pinned device KV VRAM"`). Under
  `auto`, discrete GPUs engage host-backed VMM spill only when post-`DEVICE_POOL`
  VRAM KV falls below the KV floor (`max(128K, 1 × max_sequence_tokens + draft
  pages)`, clamped by ceiling and virtual extent): when VRAM already meets the
  floor, `auto` commits zero host VMM pages, pays zero `HostPtBudget` VRAM
  overhead, and leaves `DEVICE_POOL` and `HOST_POOL` untouched. When VRAM falls
  below the floor (including under a tight explicit `--memory-limit`), `auto`
  spills up to the floor within WDDM non-local/host-RAM bounds while keeping
  device VRAM plus page tables strictly within `--memory-limit`. `auto` is a
  clean no-op on integrated, unsupported, all-pinned, and `zero_kv` cores.
- **Auxiliary embedding tables (PLE / Engram).** `--embedding-table-storage
  auto|disk|ram` (`[defaults]`/`[models.<name>] embedding_table_storage`,
  default `auto`) selects storage tiering automatically from core table bytes
  and available RAM: on discrete GPUs, after fixed `MappedHost`, guarded host-KV
  spill, and `HOST_POOL`, `auto` picks `ram` when all tables fit, or `disk` with
  a whole-table promotion budget or bounded row cache; on unified-memory GPUs,
  KV cache receives strict priority up to `concurrency * max_sequence_tokens`
  inside `--memory-limit` first, and only surplus DRAM promotes tables to `ram`
  or whole-table-promoted `disk` (deferring anonymous row-cache allocation past
  `cuMemAlloc`). In `disk` mode, complete logical tables promote into host RAM
  in ascending layer order (atomically across local rank groups on single-host
  multi-rank cores) while they fit inside `--embedding-table-cache-size`, and
  any remaining budget backs the disk row cache for tables left on disk (with
  startup progress reporting promoted counts and the next promotion threshold).
  When `--embedding-table-resident-scales` is active, scales are budgeted
  separately and only weight planes count against `--embedding-table-cache-size`;
  `--embedding-table-cache-size 0` promotes no tables and serves all tables
  uncached from disk. Low-level `--[no-]embedding-table-resident-scales`,
  `--no-embedding-table-prefetch`, and `--embedding-table-workers` stay hidden
  until auto-derivation is qualified across all hardware.
- **Served names, listener, video/audio storage, and mDNS.** Cores embed the
  recipe's canonical name; `--served-model-name` (`[models.<name>]
  served_model_name`) replaces advertised aliases while keeping the canonical ID
  accepted and exposed as `root`. `--core-parameter NAME=VALUE` (repeatable;
  last occurrence per name wins) overrides the default FP32 value of a
  core-declared parameter for requests that omit it across all generation
  endpoints and in `/v1/models` `flare.core_parameters[].default`. Values are
  parsed as finite FP32 numbers (canonicalizing `-0.0` to `+0.0`), validated
  against the core's declared names and inclusive ranges before loading GPU
  resources (rejecting undeclared names and out-of-range values), and remain
  overridden by explicit per-request `core_parameters`. `--host` accepts numeric IPv4 or unbracketed
  IPv6 (`::1`). `--api-key-file` (`[server] api_key_file`, exclusive with
  `[server] api_key`) loads the bearer key from a file. `--video-dir PATH` sets
  the directory storing `/v1/videos` job records and completed MP4 files
  (default: `[paths].video_dir`, else `~/.cache/flare/videos`).
  `--audio-voices-dir PATH` sets the directory storing `/v1/audio/voices`
  uploaded reference metadata and WAV files (default: `[paths].audio_voices_dir`,
  else `~/.cache/flare/voices`). Non-loopback listeners
  advertise `_ai-gateway._tcp.local.` unless `--no-advertise` or `[server]
  advertise = false` ([mDNS advertisement](api.md#mdns-advertisement)).
- **Idle sleep and wake-on-request.** `--sleep-on-idle DURATION|off`
  (`[server] sleep_on_idle`, default `off`) accepts `off` or a positive
  whole-second duration of at least `1s` (for example `5m`, `300s`, `1h`) and
  puts a VMM-sleep-capable server to sleep automatically after that idle
  duration with no active HTTP or WebSocket generation requests.
  `--sleep-on-idle-level 1|2|auto` (`[server] sleep_on_idle_level`, default
  `auto`) selects level 2 on integrated unified-memory GPUs and level 1 on
  discrete GPUs. Enabling `--sleep-on-idle` (or `[server] sleep_on_idle`)
  implies `wake_on_request = true` by default unless `--no-wake-on-request` or
  `[server] wake_on_request = false` is explicitly set (used by Orbit
  multi-standby GPU sharing). Explicit CLI `--sleep-on-idle` /
  `--wake-on-request` fails on pure-diffusion runtimes; host-configured
  `[server] sleep_on_idle` warns and skips on pure-diffusion cores. `flare orbit
  run` forwards these flags to rank zero.
- **Host prefix cache and pool.** See
  [tiered prefix cache offload](prefix-cache-offload.md) and
  `flare-cli/src/cli.rs` for `--lossless-kv-compression off|cpu|gpu`,
  `--prefix-cache-memory`, `--prefix-cache-disk`, `--prefix-cache-disk-limit`,
  `--prefix-cache-max-age`, `--prefix-cache-drain-on-shutdown[=VAL]` (bare
  means `on`; value requires `=`), `--prefix-cache-pool ADDRESS` (`[prefix_cache]
  pool`: `unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`), and
  `--prefix-cache-pool-ca FILE` (`[prefix_cache] pool_ca`, requires `tls:`).
  `--prefix-cache-background-batch-bytes` (`1M..=16M`, default `4M`) stays
  hidden until auto-derivation is qualified. Derived automatic host prefix-cache
  defaults (centralized `~/.cache/flare/prefix-cache`, discrete single-host warm
  DRAM, `compression = auto`, bounded shutdown drain, graceful degradation under
  `--memory-limit`) remain gated on Section 4 isolation qualification
  ([TODO.txt](TODO.txt)).

### Runtime memory limits

`--kv-cache-limit auto` (default, `[memory] kv_cache_limit`) resolves to
`memory` on discrete GPUs, to a `concurrency` ceiling (`active *
max_sequence_tokens + draft pages`) with the `8,192`-token/request automatic
concurrency floor (clamped if `max_sequence_tokens < 8192`) on unified-memory
GPUs, and to a clean no-op on `zero_kv` cores. `--kv-cache-limit memory` uses
remaining memory for KV; `context` caps useful
KV history (prompt + generated tokens) at one prepared context; `concurrency`
caps it at one context per selected active request (concurrency 3 uses three
contexts even on batch-4 graphs). Short requests share the pool in `context` mode. History caps round each context up
to logical pages plus required private draft-page storage using the prepared
ceiling before fitting physical memory, bounded by available memory and virtual
extents. Minimum floors: one history page plus draft storage per active request
in capped modes, and `8,192` tokens/request in `memory` mode; smaller pools
fail startup. A positive integer, such as `--kv-cache-limit 262144`, targets
that many total tokens across the shared physical KV pool, including private
draft storage. It rounds down to complete logical pages and uses fewer pages
when memory or a prepared extent limits capacity. A value too small for the
selected requests and their draft pages fails startup. A numeric limit below the
prepared prefill chunk size is rejected before GPU allocation.

When sizing device pools automatically, Flare first budgets for 131,072 shared
KV tokens (128K), up to the selected mode and prepared extent. Mandatory pool
staging and execution storage take precedence when VRAM is tight. Additional
VRAM grows the device pools, and any remainder can grow KV up to its limit.
An explicit token count replaces the 128K preference. With a numeric target,
an explicit `--pool-vram` remains an upper bound on the device pool. With a
named KV mode, an explicit `--pool-vram` retains its existing sizing policy.
When the full expert pool and 128K KV fit together, both retain their
usual allocation and remaining space can grow KV. For a resident-only
deployment, automatic concurrency uses the selected KV mode's normal minimum.
A numeric KV target applies to both resident and pooled deployments.
With automatic expert pools, Flare keeps the highest request count that
fits the preferred KV target. If even one request falls short, it uses the
available cache. CLI and configuration values for `max_concurrency` fix the
count. With automatic device pools on a single discrete GPU, Flare can estimate
the starting count from the core's graph records and compiled kernels, then
verify the fit on the GPU. It reuses resident weights as it adds graph variants.
A graph set that exceeds the available budget can require a cold retry.
Prefix checkpoints borrow shared KV backing under shared eviction
policy in all modes.

`--memory-limit 30g` caps Flare at `30 GiB` per selected GPU (weights, graphs,
scratch, state, caches); `-30g` leaves `30 GiB` free at startup; `0.8` budgets
80% of CUDA-visible total memory (not free memory; other processes still limit
supply). Size suffixes parse as binary units (`K`/`M`/`G`/`T`, including `GB`
and `GiB`); occupied/reserve forms require a suffix, bare fractions must lie in
`(0, 1]`, and zero/negative-fraction/nonfinite/overflow values are rejected.
Both `--memory-limit -30g` and `--memory-limit=-30g` work.

An explicit `--memory-limit` or configured `[memory] reserve` replaces default
serving reserve, `64 MiB` driver margin, and integrated-GPU reserves with no
hidden reserve subtracted on top. Integrated GPUs charge resident host tables,
embedding row caches, and prefix-cache host pools once per host against the
same physical budget. Occupied caps below fixed resources fail pre-load; the
loader reconciles observed footprint post-graph-upload (NVML on discrete GPUs;
Linux `MemAvailable` on integrated GPUs). Pools stay fixed during serving. On
Linux integrated GPUs, `Plan cache` appends `/proc/meminfo` `MemFree /
MemAvailable / Cached`, warns on stderr when memory-limited with `MemAvailable
- MemFree > 10 GiB`, and attaches those counts (with a `drop_caches` hint above
`4 GiB`) to `CUDA_ERROR_OUT_OF_MEMORY` during CUDA context creation. On Linux
hosts running with a nonzero embedding row cache, startup also warns on stderr
when `/proc/self/status` reports `VmSwap >= 1 MiB` after catalog load finishes.
TP ranks agree on a shared backable capacity. Runtime memory flags are absent
from `ignition export` and `debug-serve`.

### Downloading published cores

```sh
flare download ORG/MODEL --gpus 0,1,2,3
flare run ORG/MODEL@gb202 --filename model.safetensors --gpus 0,1,2,3
```
Repositories hold prepared cores on GPU platform revisions such as `ad102`,
`ga100` and `gb202`. Auto-detection queries PCI IDs via NVML in a short-lived
process without initializing CUDA. It falls back to CUDA compute capability for
`ga10b` and `gb10b`. Select GPUs of one platform or pass `--revision`, which
also works without GPUs.

If the Hub returns HTTP 404 for an exact platform name in
[`PLATFORMS`](../helios/src/core/naming.rs), Flare tries `<platform>-tp<K>`
in descending order through `-tp1`. Flare starts at the largest requested
`--tensor-parallel` size. Without that option it starts at the number of
GPUs selected with `--gpus` or the detected compatible GPU count, with a
minimum of one. A successful lookup or an error other than HTTP 404 stops
the search.

Primary selection ignores SHA-256 blobs and `*-data-NN-of-NN.safetensors`
companions (multiple primaries need `--filename`); companions resolve from the
primary's directory at the pinned commit. `--rank N` fetches only rank `N`'s
payload closure for a single `--tensor-parallel` deployment (payload-format
cores only; rejected when multiple `--tensor-parallel` sizes are selected or
`N >= tensor_parallel`) without updating the default `refs/<model>` selection.
Local paths (existing, absolute, `./`, `../`, or `.safetensors`) reject
download flags.

- **Publisher import.** Unknown signing keys trigger fetching `publisher.json`
  from the resolved commit and verifying signed metadata before downloading
  companions. Interactive namespace confirmation saves the profile under
  `imported` (separate from `trusted` execution approvals); unattended runs
  require `--publisher-keys`.
- **Transport and user HF cache.** `flare/src/hub.rs` owns HTTP/2 striping,
  concurrent file transfers (up to 8 file workers, or 4 on hosts with less than
  `16 GiB` of total RAM, ordered largest first), range resume, backoff, and
  progress. File identity always comes from the repository origin (never CDN
  redirects); tokens never go off-origin; SHA-256 ETags quarantine/retry bad
  bytes once, while opaque ETags leave signed core verification authoritative.
  Matching complete files in `[paths] hub_cache` (default
  `~/.cache/huggingface/hub`) at the pinned commit (verified by size + LFS
  SHA-256 or Git blob hash) copy read-only into transport without mutating or
  locking the user cache (`--offline` skips it).
- **Updates and offline bound records.** Local exports have no Hub origin.
  Unqualified Hub-origin `MODEL` checks its recorded repo/revision on
  `flare run` unless `--offline`, rejects model-ID changes, and keeps the
  default unchanged on failure (`MODEL@VERSION` and paths stay pinned).
  Downloads record the authenticated envelope SHA-256 in `sources/`; `--offline`
  requires a matching bound record (rejecting unbound/mismatched records, never
  reading HF snapshots), and requesting another TP size never falls back to an
  older commit.

### Core snapshots

`ignition export MODEL` writes an immutable directory-form core under
`~/.cache/flare/cores` (`blobs/`, `models/<key>/<version>/`, `refs/`,
`sources/`, `staging/`, `locks/`) with hardlinked content-addressed blobs and
prints the entry path (plus validated `--repo-id` or recipe `export_repository`
without modifying the entry). `ignition convert CACHE_ENTRY --form packed
--output FILE` (or `--output DIR`) converts without GPU or signing key
(`--output` refuses existing paths; hardlinks on same filesystem). Conversion
accepts payload cores only and rejects logical-resource containers, while
serving accepts payload format 2 and signed format-4/6 containers
([core format](core-format-design.md),
[re-exporting with cached weights](model-preparation.md#re-exporting-with-cached-weights)).

Private S3 archive storage uses `s3://flare-models-555824081510-us-west-2/`
(`us-west-2`): public access blocked, bucket-owner enforced, S3-managed AES-256
at-rest encryption (separate from zstd level-3 executable framing), with
incomplete multipart uploads expiring after 7 days (completed objects do not
expire). Upload packed single-file cores via `uv run scripts/s3_upload.py` (see
`--help` for `--threads`, `--part-size-mib`, `--profile`, `--region`,
`--dry-run`).

### Editing core frontend metadata

`ignition edit CORE --output PATH` writes a development-signed copy replacing
`--served-model-name` and/or `--chat-template` (UTF-8 Jinja validated for syntax
and message boundaries; non-Jinja prompt encoders reject template edits). At
least one edit is required, `--output` must not exist, unchanged companions
hardlink on the same filesystem without rehashing weights or recompressing
executables, and output always uses the local development key beside the config
file regardless of `[publishing]` (promote via `ignition sign`).

### Signing and local development

All exported cores are signed with zstd-compressed executables; there is no
unsigned mode or blanket approval for development keys. Set all three
`[publishing]` fields (`signing_key` owner-only Ed25519 PKCS#8 PEM,
`namespace`, `official_source`) for production exports; otherwise Ignition
creates `development-signing-key.pem` and `development-publisher.json` beside
`config.toml` (`local-development`). Online loads fetch `publisher.json` from
signed `official_source` and unconditionally reject revoked/unlisted keys.
First use requires interactive namespace/license consent or both
`--dangerously-approve-key` and `--dangerously-accept-publisher`; revoke with
`flare trust revoke`. `ignition relocate-weights CORE --weight-repo
[ORG/NAME]@COMMIT --output DIR [--prefix PREFIX]` rewrites only unsigned
`flare.locations` in a directory-form payload core so companions under `PREFIX`
(default `weights/`) reference a pinned 40-character lowercase commit SHA in
the same (`@COMMIT`) or another (`ORG/NAME@COMMIT`) Hub repository: signed
bodies and Ed25519 signatures stay unchanged, no signing key is needed, and
relocated companions are omitted from `DIR`. On acquisition, Flare downloads
referenced companions from that target, verifies every byte against signed
`PayloadDescriptor.id` SHA-256, and clears the external hint in the installed
offline cache entry. See [production signing](signing.md).

### 3.3 Configuration file

Default path: `~/.config/flare/config.toml` (`--config PATH` overrides; absent
default supplies no overrides; missing explicit path or invalid setting fails;
`--help` skips config). On first export, `ignition/cli/config.py::write_initial()`
writes commented defaults only for the "Emitted by `write_initial()`" keys
below; additional optional keys are accepted when added manually:

| Section | Emitted by `write_initial()` | Additional optional keys |
| --- | --- | --- |
| `[publishing]` | *(empty table header)* | `signing_key`, `namespace`, `official_source` |
| `[server]` | `host`, `port`, `api_key`, `thinking_token_budget` | `api_key_file` (exclusive with `api_key`), `advertise` (`flare run` disables mDNS if `false`; desktop advertises only if `true`), `scheduler_policy` (`balanced`, `throughput`, `interactive`), `scheduler_checkpoint_extra_work_fraction` (backward compat), `sleep_on_idle`, `sleep_on_idle_level`, `wake_on_request` |
| `[defaults]` | `model`, `max_concurrency` | `embedding_table_storage` (`auto`, `ram`, `disk`) |
| `[preparation]` | `compile_workers`, `autotune_effort` | `checkpoint_token_file`, `checkout` |
| `[memory]` | `reserve` | `limit` (full `MemoryLimit`, exclusive with `reserve`), `kv_cache_limit` (`auto`, `memory`, `context`, `concurrency`, or tokens), `pool_vram`, `pool_ram` (`0`, `12G`, `-8G`, `0.25`), `kv_cache_extend` (`off`, `auto`, `ram`, `512k`, `2M`) |
| `[prefix_cache]` | *(omitted)* | `memory`, `background_batch_bytes` (`1M..=16M`), `disk_limit`, `drain_on_shutdown`, `max_age`, `compression`, `pool`, `pool_ca` (`deny_unknown_fields` in native Flare) |
| `[models.<name>]` | *(omitted)* | `max_concurrency`, `served_model_name`, `embedding_table_storage` |
| `[paths]` | `hub_cache`, `kernel_cache`, `core_cache`, `export_staging`, `cuda` | `prefix_cache`, `video_dir`, `audio_voices_dir` (and alias `package_cache` only when `core_cache` is absent) |
| `[roce]` | *(omitted)* | `devices` (at most 4 RDMA device names; absent: every eligible device), `traffic_class` (`0..=255`, DSCP << 2 \| ECN; absent: 0) (`deny_unknown_fields` in native Flare) |

Ignition enforces this static schema strictly and rejects unknown sections or
keys. Native Flare reads `[server]`, `[memory]`, `[defaults]`
(`max_concurrency`, `embedding_table_storage`), `[models.<name>]`
(`max_concurrency`, `served_model_name`, `embedding_table_storage`),
`[prefix_cache]`, `[paths]` (`prefix_cache`, `core_cache`, `video_dir`,
`audio_voices_dir`, read-only `hub_cache`), and `[roce]`, ignoring unused keys
everywhere except `[prefix_cache]` and `[roce]`, which enforce
`deny_unknown_fields`. The desktop `flare` controller (`flare/src/settings.rs`,
`flare/src/controller.rs`) parses and validates the full schema and forwards
`[memory]` and `[defaults] embedding_table_storage`, while desktop forwarding of
`[server] scheduler_policy`, `[models.<name>] served_model_name`, and
`[models.<name>] embedding_table_storage` remains tracked in
[TODO.txt](TODO.txt). `[roce]` applies to multi-host serving ranks, core
distribution, the agent's fabric transfers, `flare doctor`, and Ignition
preparation on the host; it has no command-line flag and is never forwarded to
other ranks ([RoCE devices and traffic class](multi-host.md#roce-devices-and-traffic-class)).
`[models.<name>]` matches signed canonical IDs and aliases independently of
filename or `--served-model-name` (conflicts error unless `--max-concurrency`
overrides). On `orbit run`, host `[memory] limit` or `[memory] reserve` applies
when neither flags nor a saved group set `--memory-limit` and never persists
into saved group definitions. Sampling defaults and bounds come from core
metadata (only `[server] thinking_token_budget` is configurable).

### 3.4 Configuration boundaries

| Setting | Owner or derivation |
| --- | --- |
| Checkpoint, TP & concurrency | `MODEL`; `--gpus` count else smallest fitting TP; `--max-concurrency` > `[models.<name>]` > `[defaults]` > recipe; `--image-concurrency` = `min(4, max_concurrency)` |
| Context, KV & prefix cache | Smaller of prepared ceiling and physical KV pool (after fixed memory, reserves, `--kv-cache-limit`, virtual extents); GPU prefix cache borrows KV backing on demand under extra-work allowance |
| Headroom & margin | Prep: `1 GiB` (`128 MiB` if all GPUs `<= 16 GiB` Linux integrated SoCs) + `128 KiB`/token above `4,096`; serving margin: `64 MiB` |
| Live state, buckets & tuning | One null row + recipe rows/slot; `1..=max_concurrency` rounded to recipe buckets; recipe defaults overridden by `--prefill-chunk-size`, `--no-mtp`, `--mtp-*`, `--compile-workers`, `--autotune-effort`, `--tuning-gpus` |
| RoCE devices & traffic class | Each host's `[roce] devices` and `traffic_class`; otherwise every eligible device and class 0. Ranks must agree on the class |
| Toolkit, API key & sampling | `[paths] cuda` else non-Windows `CUDA_HOME` -> `/usr/local/cuda`; `--api-key-file` > `[server] api_key` (excluded from cores); recipe defaults + optional clamping ranges |

## 5. Command behavior

### 5.1 `ignition export` & 5.2 `flare run`

- **`ignition export`** resolves `MODEL`, plans GPUs via NVML, downloads
  missing weights, prepares graphs, and publishes an immutable cache entry
  under `paths.core_cache` (staging in `[paths] export_staging`). Failures
  publish nothing; `SIGINT`/`SIGTERM` exit immediately. Exit codes: `0`
  success, `2` usage, `3` fetch, `4` capacity, `5` preparation.
- **`flare run`** verifies signed metadata and mandatory frontend/module-global
  hashes (adding weights and embedding planes under `--verify-weights`),
  initializes GPUs, loads resources, sizes caches, starts HTTP, and manages
  mDNS. On Linux single-process `TP > 1`, right after GPU init and before
  allocation, it checks `/proc/driver/nvidia/params` and IOMMU (not ACS);
  failures on non-NVLink pairs abort directing the operator to `flare doctor`
  unless `--bypass-performance-check` is passed. When mapped-host VMA setup
  overlaps with device weight uploads, `Allocate model memory` appends
  `(overlapping)` to its host-size summary; kernel, graph, embedding, cache,
  and prefix-cache stages that run alongside mapped-host weight loading replay
  in canonical stage order after `Load weights` completes with a
  ` · overlapped` detail suffix and their original measured elapsed times.

### 5.3 `flare inspect`

Shared with `flare models inspect`. Existing, absolute, `./`, or `../` paths
take precedence over `MODEL[@VERSION]` even with `@`. Verifies signed index and
companion layout offline without weights, executables, CUDA, or consent prompts.
Multi-deployment cores need `--deployment ID` or unique `--tensor-parallel N`
(`flare run`, `flare orbit run`, and `flare orbit push` also accept
`--deployment ID` on payload cores, omitting it to select automatically from
hardware memory and serving flags); `--rank N` inspects one rank. Additive
flags: `--memory-map`, `--graphs`, `--frontend`, `--all`, `--json`, `--plain`,
`--unverified` (primary metadata only; conflicts with `--publisher-keys` /
`--trust-store`). Declaring `DEVICE_POOL`, `async_transfers`, `external_extents`,
tuning graphs, or persistent workers adds dynamic-pool output in text and JSON.

### 5.4 `flare doctor`

Checks Linux TP readiness (`flare doctor [--gpus N[,N...]] [--json | --plain]`)
via NVML without creating a CUDA context:

- **Linux PCIe `TP > 1`** (`not_applicable` if all selected pairs have NVLink):
  `/proc/driver/nvidia/params` (`EnablePCIERelaxedOrderingMode: 1`,
  `EnableResizableBar: 1`, `RegistryDwords` with `ForceP2P=0x11`,
  `RMForceP2PType=1`, `RMPcieP2PType=1` or `2`, `GrdmaPciTopoCheckOverride=1`);
  IOMMU `off` or `identity` (`/sys/bus/pci/devices/<bdf>/iommu_group/type`,
  fallback kernel cmdline); and PCIe ACS (`0x000d`: `ReqRedir`, `CmpltRedir`,
  `UpstreamFwd`, `EgressCtrl` disabled on bridges from selected GPUs' lowest
  common ancestor downward; reading `/sys/bus/pci/devices/<bdf>/config` needs
  `CAP_SYS_ADMIN`, else `unverified` suggesting `sudo flare doctor`).
- **Linux GB10 / RTX Spark N1X ConnectX-7** (independent of `--gpus`;
  `not_applicable` without PF `15b3:1021`): checks driver, active links,
  RoCEv2 GIDs, IPv4 prefixes, and MTUs (warns on missing driver/link/GID,
  `/0` or `/32`, network/broadcast addresses, overlapping non-link-local
  subnets, or link-local IPv4 without LLDP-confirmed direct peer; MTU 9000
  direct vs 1500 ring/switched). Applies the host's `[roce] devices` as serving
  does, naming the active devices it excludes and warning on a listed device
  serving cannot use, and states the `[roce] traffic_class` of the queue pairs.
- **Output.** JSON statuses `pass`, `fail`, `warn`, `unverified`,
  `not_applicable`; only `fail` exits nonzero. Non-Linux hosts report
  `not_applicable` and exit 0.

## 6. Capacity errors

Infeasible plans fail pre-load naming required vs available per-GPU memory
(weights + graphs + live state + `8,192` tokens/request minimum pages) and
single-option fixes (lower `[memory] reserve`, lower `--max-concurrency`,
`--no-mtp`, or more GPUs). Mid-preparation OOMs, invalid GPU counts, and HTTP
admission rejections use the same contract naming the limit and setting. During
serving deployment selection, automatic concurrency rejects a deployment for
insufficient capacity only if a single request also exceeds the budget.

## 7. Caches and model resolution

Compiled kernels, autotuning cache, and FlashInfer JIT builds live under
`[paths] kernel_cache` (default `~/.cache/flare/kernels`), keyed by checkpoint
revision, recipe version, GPU, and settings. FlashInfer workspaces hash each
installation's resolved path (`ignition/cli/environment.py`), isolating
editable checkouts sharing a version and architecture. On Linux, Helios persists
warm graph-duration priors (including per-context speculative bins and
prefill/mixed context slopes) under `~/.cache/flare/scheduler-costs`, scoped by
core digest, GPU topology, executable, driver, resolved embedding-table storage, and graph catalog
(`--no-scheduler-cost-cache` disables reads and writes).

`MODEL` resolves in order: (1) existing directory, (2) `org/name[@rev]` matched
case-insensitively against declared Hub sources, (3) alias. With
`CheckpointOverlay(manifest, schema, assets_subdir, required_files)`
declarations: local directories check MXFP4-CSF `manifest.json` before overlay
manifests; remote declared overlay repos at non-pinned revisions check their
declared overlay manifest filenames first and match parsed manifests against
every declared overlay sharing that filename, while undeclared repos probe root
`config.json` and `model.safetensors.index.json` first (falling back to root
`model_index.json` for plain Diffusers checkpoints only when `config.json` is
absent; a root `config.json` always takes precedence and disables Diffusers
component aggregation) and check overlays only when root metadata is absent,
matches an architecture whose recipes declare overlays, or names an
architecture no plain recipe supports (so supported plain architectures make no
extra Hub requests). Missing repositories or revisions
fail immediately without overlay probes; when an unpinned or mutable revision
resolves its first metadata file to a 40-hex commit SHA, subsequent metadata
downloads in that resolution pin to that commit. Matching overlay manifests
require `schema == overlay.schema` and a nonempty `files` list of canonical
relative paths with positive byte sizes; carrier `config.json` and the
safetensors index read from `overlay.assets_subdir` (or checkpoint root when
empty), `Recipe.inspect_replacement(metadata_dir, replacement)` receives
`overlay.assets_subdir` when nonempty (matching MXFP4-CSF's `metadata/`, not
the overlay root holding `overlay.manifest`), and conflicting `assets_subdir`,
omitted `files`, or missing carrier metadata raises a usage error. Pre-download
verifies manifest and carrier index metadata, while local/post-download checks
verify every required file, declared file size, and non-empty carrier shard.
Plain Diffusers checkpoints resolved via `model_index.json` match `_class_name`
against declared recipe architectures, derive component subdirectories
dynamically from `model_index.json` (rejecting invalid or multi-segment names),
aggregate indexed and single-file `model`/`diffusion_pytorch_model` safetensors
weights once per component directory without downloading tensor payloads (and
with zero Hub size queries on warm local snapshots), validate `model_index.json`
and any present component indexes/shards pre-download, and verify all declared
component directories and weight-bearing shards on local or post-download
completeness checks (overlays and MXFP4-CSF containers never fall back to
`model_index.json`).
Core Ignition passes the checkpoint root to preparation for sidecars, provides
`read_overlay_manifest` for speculative probing, and exposes fail-closed
carrier/frontend asset lookup through `ResolvedModel.assets(hub_cache)`,
`checkpoint_assets_root`, and `prepare_frontend(..., overlay=...)`. Hub aliases
reuse complete pinned snapshots (exact-case before case-variant; incomplete
snapshots never hide complete case-variants; other revisions never substitute);
external draft checkpoints share the hub cache and skip under `--no-mtp`. For
recipe obligations, see [model development](model-development.md).

### Experimental RoCE ring configuration

`ignition export` and `ignition debug-serve` accept `--roce-ring` or
`--roce-chain` with `--ranks N`; `flare run`, `flare orbit run`, and
`flare orbit push` accept mutually exclusive `--roce-ring` or `--roce-chain`
with optional `--roce-proxy` for multi-host cores (`flare run` and `flare orbit run` also accept
explicit `--roce-hairpin`, mutually exclusive with `--roce-proxy`, so Orbit
agents fail fast against executables without hardware-hairpin support). Both
`--roce-ring` and `--roce-chain` default to ConnectX-7 NIC hardware-hairpin
routing (`Shape::HairpinRing` / `Shape::HairpinChain`, `2..=4` ranks, direct
all-to-all RoCEv2 QPs without CPU proxy relay while keeping neighbor-relayed
TCP core distribution); Orbit and `flare run --hosts` reject 5..16-rank hairpin
serving groups while retaining 5..16-rank CPU-proxy serving (`--roce-proxy`,
`Shape::Ring` / `Shape::Chain`) and TCP-only staging. Rank order defines the
ring or chain across `2..=16` ranks; `--roce-switch-only` and
`--transfer-streams` (`1..=64`, default `8`) configure fabric topology and
transfer streams. See
[RoCE ring and chain transport](multi-host.md#roce-ring-and-chain-transport)
and [Orbit](orbit.md).

## Local model management

`flare models` uses `--core-cache PATH` (flag > `paths.core_cache` or alias
`paths.package_cache` [error if both] > `~/.cache/flare/cores` > in-place
`~/.cache/flare/packages` when `cores` is absent): `select MODEL@VERSION`
atomically sets the default ref for a published entry; `remove MODEL@VERSION
[--clear-default]` refuses leased entries and refuses the default without
`--clear-default` (never silently selects another); removing the last version
removes the model's empty directory.

- `gc [--prune] [--downloads [--cache-dir PATH]] [--json]` removes abandoned
  staging trees, empty model directories, unreferenced payload blobs, and
  unreferenced `blobs/legacy/` containers without touching published entries,
  refs, or leases; empty model directories are reported as
  `empty_model_directories` in `--json`. `--prune`
  deletes superseded entries per `(model, build)` matching
  `<platform>-tp<N>[+tp<M>...]-<YYYYMMDDHHMM>[-<ordinal>]`, retaining the most
  recent readable entry while preserving defaults, leased entries, and
  unrecognized names (unreadable entries never displace readable anchors).
  Unlocked staging trees holding `models--*`/`datasets--*`/`spaces--*` with
  `blobs/` are preserved as `preserved_transport_trees` until `gc --downloads`.
- `list [MODEL] [--json] [--offline]` decodes manifests unverified, checks Hub
  updates unless `--offline`, and reports: `logical_bytes` (unique signed
  payload lengths; not disk usage, not reclaimable), `disk_logical_bytes` /
  `disk_physical_bytes` (apparent sizes and `st_blocks * 512` of unique entry
  inodes), `shared_logical_bytes` / `shared_physical_bytes` (inodes with link
  count > 1), and `reclaimable_bytes` (single-linked bytes freeable on unleased
  non-default entries, else `null` with `reclaimable_note`).

### Download cache

`flare models downloads [--cache-dir PATH] [--json]` inspects
`<parent>/transport/hub/v1` read-only (JSON schemas: `flare/src/download_cache.rs`).
`acquisition.lock` is held shared by acquisitions and exclusively (non-blocking)
by post-install cleanup and `gc --downloads`. `<scope>` is `SHA-256(endpoint ||
NUL || repo_folder)`; `<key>` losslessly encodes ETags without `.` (`_` ->
`_5F`, `.` -> `_2E`, other non-`[A-Za-z0-9-]` -> `_XX`) to avoid suffix
collisions with `.part`, `.lock`, `.corrupt-*`, and `.adopt-*`. Successful
installs reclaim consumed snapshots/blobs under exclusive `acquisition.lock`
(deferring via `repos/<scope>/<folder>/installed/<commit>` when busy).
On Linux and Windows, the installed cache can hardlink a completed transport
file that exactly matches a canonical single-payload companion and verifies
against the signed payload digest. The transport and installed paths share
storage. Cross-filesystem installs and other container layouts stream payloads
into the installed cache. The transport keeps incomplete files for resume.
Cleanup removes consumed transport links and preserves files referenced by
another transport snapshot. A failed scan leaves the installed commit's
snapshot available for a later cleanup attempt.
`gc --downloads` skips the shared root if `acquisition.lock` is held; otherwise
it keeps root/`version`/`acquisition.lock`/scopes/`*.lock`/unknown/foreign
entries, locking each `<key>.lock` exclusively before removing complete,
`.part`, `.corrupt-*`, or `.adopt-*` files. Legacy `staging/trees/<txn>` trees
reclaim only when `locks/staging/<txn>.lock` and all inner locks are free with
no files outside `blobs/`, `refs/`, and `snapshots/`. `gc --downloads` never
removes `.flare-hub-staging-*` directories (unverified legacy staging lacking
an operation lease). On platforms without inode identity, `retained_bytes`
double-counts hardlinks and blob cleanup defers to explicit `gc --downloads`.
