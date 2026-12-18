# Helios

Helios (`flare-helios`) is Flare's Rust runtime library. It supplies the native
frontend, prefix cache, live-request scheduler, CUDA core loader, and graph
executor through direct CUDA driver calls (`libcuda.so.1` on Linux,
`nvcuda.dll` on Windows). The `flare/` application library links Helios for
`flare-cli/` and `flare-winui/`; neither depends on Python or preparation
tools. `ignition` imports the `flare_heliopause` CPython extension
(`heliopause/`, which depends on Helios) to prepare and export cores. See
[runtime cores](../docs/runtime-core-design.md) for the export/load contract.

## Crate features, builds, and tests

- `server`: HTTP/SSE serving and live-request scheduling (enables `frontend`,
  `images`, and `grammar`).
- `runtime-core`: core loading and Protobuf decoding (requires `protoc`).
- `frontend`, `images`, `grammar`: tokenizer/template rendering, native image
  decoding/preprocessing, and structured-output constraints.
- Heliopause `extension-module` builds `flare_heliopause`; its `qualification`
  feature adds in-process HTTP and raw-replay Python bindings omitted from
  normal core serving builds.

```sh
cargo test --manifest-path helios/Cargo.toml --offline
cargo build --manifest-path heliopause/Cargo.toml --features extension-module
```

Building and running native Rust unit tests requires no CUDA libraries.
`.github/workflows/rust-cpu.yml` raises the Linux locked-memory limit to
64 MiB and runs:

```sh
cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server
```

Frontend tests that render upstream chat templates require
`FLARE_TEST_TEMPLATE_DIR` populated by
`python tests/frontend/prepare_templates.py --output DIR`; they panic if unset.

The `images` and `server` features decode JPEG via `turbojpeg` 1.5.1 with only
its `cmake` feature, compiling and statically linking the bundled libjpeg-turbo
source with CMake and a C compiler (no `pkg-config` or system `libturbojpeg`;
without NASM on `PATH`, libjpeg-turbo builds without SIMD).

## Lifecycle, signals, errors, and embedded sessions

During export, Ctrl-C and SIGTERM terminate Ignition directly, bypassing Python
finalizers and CUDA graph destruction. During `flare run`, shutdown stops
admission, grants active responses a five-second HTTP grace period, drains
native execution, and exits `0`; unexpected runtime failure exits `1`. Failed
CUDA drains retain prepared resources until process exit; worker recovery is
unsupported.

The terminal dashboard reads native metrics without touching the GPU and starts
when stderr is an interactive terminal (redirected stderr emits plain logs).
Dashboard telemetry runs only while active: the execution thread writes to a
preallocated 1024-completion buffer under a nonblocking lock, the UI retains at
most 16,384 completions and 128 request rows (overflow or contention increments
the dropped-update counter), request state samples on demand every 500 ms, and
terminal input preserves Ctrl-C shutdown handling.

Native APIs return `flare_helios::Error` with distinct `AdmissionError`,
`ExecutionError`, and `FrontendError` variants preserving underlying sources
and CUDA operation/status codes; cloned errors share their cause.

Embedded Rust callers can move a loaded `NativeModel` into
`server::LoadedSession`, adjust `ServerConfig`, and start a `ServingSession`
that retains local rank resources through confirmed GPU drain and releases them
on drop (retaining them until exit on failed startup or drain). Multi-host
coordination uses `Server::start`. `StartupProgress::observed` exposes a
bounded stage snapshot without terminal output, owned sessions disable stderr
diagnostics by default, and `Server::snapshot` reads typed runtime and
HTTP/frontend gauges independently (not transactionally) with session ID and
monotonic sample time. `pause_admission` rejects subsequent generation with
503 while admitted responses drain, `wait_for_requests` waits up to a timeout,
and `resume_admission` reopens a healthy listener. See
[native inference APIs](../docs/api.md) for HTTP routes, status codes,
admission bounds, stop handling, and `/metrics`.

## Qualification bindings and runtime ownership

Raw-replay Python bindings (`qualification` feature) expose a single
nonblocking CUDA stream that repeats captured executables entirely in Rust
(serializing aliased scratch; distinct from the serving two-frame pipeline):

```text
current_context() -> (context_handle, device_ordinal)
GraphReplayWorker(owner, context, device, graph_execs, buffers, queue_capacity=8)
worker.submit(graph_index, repetitions=1) -> ticket
worker.poll(timeout_ms=0) -> ReplayCompletion | None
worker.outstanding -> accepted commands whose completion has not been consumed
worker.close()
```

`buffers` validates `(address, nbytes)` arithmetic and executable handle
uniqueness; callers must synchronize preparation before registration and keep
`owner` strongly retaining all graphs, tensors, modules, allocations, and
context without concurrent mutation until `close()` returns. Pooled
intermediates cannot escape their graph unless protected by the preparation
contract, and graphs launched directly by Rust must use explicit device RNG
state rather than generator-backed PyTorch RNG. `close()` is idempotent, drains
queued work and the stream before releasing `owner`, and leaks `owner` if drain
cannot be confirmed.

```sh
PYO3_PYTHON=/path/to/python cargo build --manifest-path heliopause/Cargo.toml --features extension-module,qualification
CUDA_VISIBLE_DEVICES=GPU-UUID /path/to/python helios/tests/test_cuda_graph_replay.py \
  --extension heliopause/target/debug/libflare_heliopause.so
```

Two-frame execution (`execution::GraphExecutor` and `ExecutionManifest`,
specified in [manifest.md](manifest.md)) runs on one native OS thread;
`execution::ExecutionWorker` wraps it with a synchronous control channel, and
the optional Python qualification binding releases the GIL around native calls:

```text
GraphExecutor(owner, manifest, *, peer_fds=None, contract_json=None)
executor.submit(graph_index, [(buffer_name, byte_offset, bytes), ...],
                grammar_constrained=False) -> fence | None
executor.poll() -> ExecutionCompletion | None
executor.outstanding -> number of occupied frames
executor.drained -> whether close confirmed both streams drained
executor.close()
```

`peer_fds` supplies Linux TP rank sockets. Submission failure poisons the
executor; `close()` drains both streams before releasing pinned memory and
`owner` outside the ownership mutex (allowing reentrant Python finalizers) and
retains both on unconfirmed drain.

```sh
PYO3_PYTHON=/path/to/python cargo build --manifest-path heliopause/Cargo.toml \
  --features extension-module --offline
timeout 60s env CUDA_VISIBLE_DEVICES=GPU-UUID /path/to/python \
  helios/tests/test_execution.py --extension heliopause/target/debug/libflare_heliopause.so
```

Live-request scheduling, cost estimation, speculative acceptance calibration,
and GPU prefix retention are specified in
[prepared-graph scheduling](../docs/scheduling-runtime-design.md) and
[the GPU prefix cache](../docs/gpu-prefix-cache.md). In `server::ModelRuntime`,
one native model thread owns `RequestScheduler`, `GraphExecutor`, and a private
`Worker` managing ingress, pending/active requests, admissions, and reusable
`model::Inputs` bound from `model::PreparedContract`
([model-contract.md](model-contract.md)). Each worker turn runs admission
before ordered completion processing, terminal publication, and submission;
completion-triggered retirement runs before polling another completion, and
message/prompt publication stays atomic inside `RequestScheduler::complete`.
The model thread retains `GraphExecutor` outside the `catch_unwind` closure
running `Worker`: on worker failure or panic, active, pending, and queued
consumers are notified before draining the executor, and scheduler resources
and input storage are released only after confirmed drain.

## Native frontend

The `frontend` feature provides `Frontend::load` over explicit tokenizer and
chat-template bytes with expected SHA-256 digests and typed token settings (no
downloads or Python calls). Prompt-boundary annotation rules and programmatic
encoders are specified in
[prompt renderers and checkpoint boundaries](../docs/model-development.md#prompt-renderers-and-checkpoint-boundaries).

`frontend::jinja` compiles chat templates to compact bytecode at load
(immutable template constants/jumps vs per-render operand stacks, scopes,
namespaces, and output buffers), borrowing JSON inputs and appending namespace
lists without copying accumulated contents while preserving Hugging Face
spacing, Unicode, key order, and float formatting (following Transformers
`utils/chat_template_utils.py` at revision
`4cc2aa84301c9aa210b5513dab9fefae03981f6e`, Apache-2.0, with MiniJinja 2.24.0
as a dev reference). Four exact deployed templates are upgraded in memory using
SHA-256-guarded insertion patches in `helios/src/frontend/templates.rs`
(`qwen38.patch.json`, `step5.patch.json`, `kimi3.patch.json`, and
`kimi3_legacy.patch.json`, the Kimi K3 patches inserting
`{%- mark ns.segments | length -%}`); Helios embeds no upstream template text.

The Jinja renderer tracks which output bytes originate from request strings and
object keys (`RenderedPrompt::ordinary`), propagating ordinary ranges through
captures, namespaces, and string operations (including the `str.format` subset
supporting automatic `{}` positional, unsigned-digit `{0}` numbered, `{name}`
keyword, and `{{`/`}}` escaped-brace placeholders while preserving receiver and
argument provenance and argument checkpoint hints, and rejecting format specs,
conversions, or attribute/item indexing) while treating template literals
and unoverridden template defaults as controls. After whole-prompt encoding,
controls include special tokens, template/default-named added tokens, contract
markers (reasoning delimiters/terminals, tool parser markers, image feature and
span tokens), and spelled RADIO `<image>` placeholders when template plus
spelled placeholders match the attached image count (other added tokens such as
`/nothink` stay lexical). Whenever a control token overlaps ordinary bytes (not
counting `lstrip`/`rstrip` whitespace), the frontend re-encodes that span with
an added-vocabulary-free tokenizer so user text cannot forge control tokens
(except valid RADIO image placement). Output parsers skip marker matches wholly
inside `RenderedPrompt::ordinary`.

`Frontend::encode`, `decode`, and `incremental_decoder` wrap Hugging Face's
Rust `tokenizers` crate (preserving incomplete UTF-8 across chunks). Verify CPU
parity and template throughput with:

```sh
cargo run --manifest-path helios/Cargo.toml --features frontend,test-tools --bin test_frontend -- \
  /absolute/path/to/model/snapshot tests/frontend/qwen38.json
cargo bench --manifest-path helios/Cargo.toml --features frontend --bench template -- \
  NAME=/absolute/path/to/chat_template.jinja
```

## Embedding row cache

Disk-backed embedding tables use a bounded host-RAM row cache defaulting to
4 GiB per host on discrete GPUs or 1 GiB when any selected GPU shares host
memory (`flare run --embedding-table-cache-size SIZE`; `0` disables; RAM tables
allocate none), deducted from host memory before KV and snapshot sizing. On
integrated (unified-memory) GPUs, disk readers and resident scale planes load
in the background before `Plan cache`, while row-cache allocation and
pre-faulting wait until after GPU KV cache, prefix-cache offload, and
async-transfer allocations complete so unswappable CUDA allocations do not
trigger Linux swap-out of the row cache; Linux startup also warns on stderr if
`/proc/self/status` reports `VmSwap` while holding a nonzero row cache. Under
`--embedding-table-storage hybrid`, complete tables are promoted into host RAM
in ascending layer order (atomically across local rank groups) while they fit
inside `--embedding-table-cache-size` and commit before KV sizing, while only
leftover disk row-cache bytes above `CachedReader`'s minimum defer past KV,
offload, and async-transfer allocations; RAM-promoted and uncached disk tables
skip advisory lookahead prefetch. Cached
entries hold immutable shared rows copied into pinned staging without altering
consumer fences, protected by approximate usage counts with recency tie-breaks
and periodic decay. Each server start creates an empty cache: demand gathers
stage cache hits and direct-I/O misses into the pinned frame, signal
`engram_ready`, and then insert misses into the cache with no persistent files.
`/metrics` exposes `flare_engram_gather_nanoseconds_total`, `flare_engram_gather_source_nanoseconds_total`, `flare_engram_gather_outcomes_total` (pre-signal gather
time excluding deferred insertion), disk traffic, hits, misses, evictions,
occupancy, capacity, bytes, `flare_engram_prefetch_rows_loaded_total`, and
`flare_engram_prefetch_errors_total` (on single-process multi-rank deployments
with rank-partitioned tables, `/metrics` aggregates across all unique local
rank stores while deduplicating shared stores; multi-process deployments report
the local process's store). When a core declares `prefetch_buffer`
mailboxes and `--no-embedding-table-prefetch` is unset, each reader snapshots
advisory row IDs before signaling `engram_ready` and warms the cache between
gathers, pinning warmed entries with a 1-bit flag until consumed or aged out
after one cache turnover.

## Prefix checkpoint policy

`cache::PrefixHistory` incrementally hashes 64-token blocks with BLAKE2b-128,
binding a 32-byte model/recipe identity into the root and every block and
incorporating ordered 32-byte conditioning events at their absolute token
positions (appending later tokens or images preserves earlier keys; exact
partial endpoints hash the aligned parent plus remaining tokens and
conditioning).

`cache::PrefixCheckpointCache` tracks metadata for immutable exact checkpoints
owning private tail pages and one state snapshot while sharing ancestor pages
through parent links. Publication returns `Created` (transferring proposed
resources; unready fences reserve resources without serving lookups until
`advance_completed`) or `Existing` (leaving unused proposal resources with the
caller through their fence). Pinning increments the checkpoint and all
ancestors with direct-pin accounting, and `mark_used` records GPU fences
independently of logical pins. Offload-aware GDSF eviction (cost-zero
role-preserving compactions when only snapshots are needed, page-releasing
victims first under page pressure, and monotonic inflation-clock priority over
`miss_cost_ns / freed_pages` with a `4x` reuse multiplier) accepts separate
page and snapshot targets and yields `RetiredResources` carrying final-use
fences; storage becomes reusable only via `advance_completed(...).reusable`. Checkpoint IDs are
monotonic and never reused; logical ordinals map through the model contract.

## Native image preparation

The `images` feature provides `frontend::images::ImageProcessor` (enabling
`frontend`) with Rust decoding for base64 `image/png`, `image/jpeg`, static
`image/webp`, and single-frame `image/gif` data URLs (animation, video, and
remote URLs are unsupported). Typed core metadata selects preparation profile
and layout independently across Qwen, MiMo, patch-merge, DeepSeek, DeepSeek
row-major, MoonViT, Step, RADIO, GLM, padded-grid
(`ImagePreparationKind::PaddedGrid`), and area-budget
(`ImagePreparationKind::AreaBudget`).

Decoding enforces encoded-byte and pixel limits before allocation and matches
Pillow parity without running Pillow at serving time: baseline/progressive
Huffman JPEG uses accurate IDCT, smooth chroma upsampling, and at most 100
scans (lossless and arithmetic JPEG are rejected); 16-bit PNG keeps the high
byte for RGB/RGBA/grayscale-alpha and clamps grayscale to 8 bits (animated PNG
rejected); single-frame GIF renders onto the canvas covering logical screen and
frame (animated GIF rejected; MoonViT, padded-grid, and area-budget retain the
transparent index as alpha); PNG/JPEG EXIF orientations 1–8 apply before resize
(out-of-range values decode unrotated; malformed metadata rejected; GIF has no EXIF); RGB conversion drops alpha and
ignores embedded color profiles. `RgbImage` carries the profile's decoded
channels, and semantic identities cover decoded channels plus processor settings
(with area-budget hashing white-composited RGB bytes) while encoded-source keys cover
media type, source bytes, and settings. See
[host retention](../docs/prefix-cache-offload.md) and
[multimodal identity](../docs/gpu-prefix-cache.md#multimodal-identity) for
windowed vision replay and host tensor caching.

For `AreaBudget`, `ImageProcessor` streams area-bounded RGB8 bicubic-antialias
resizing and composites retained alpha onto opaque white per sample (matching
Pillow's decoded-image compositing) to multiples of
`patch_size * pooling_kernel_size`, packs interleaved `(y, x, channel)`
float32 patch vectors scaled by `1/255` with width reported via
`ImageProcessor::patch_features()` (`3 * patch_size²`), and emits `[x, y]`
patch coordinates. `ImageLayoutKind::Bracketed` expands the start/feature/end
token envelope, reading distinct token IDs directly from
`FrontendContract.image_tokens` when `span` is declared (and emitting atomic
spans) while falling back to string-configured envelope tokens on span-less
profiles such as `PatchMerge`.

Resize coefficient generation and integer convolution follow PyTorch's
[`UpSampleKernel.cpp`](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cpu/UpSampleKernel.cpp)
uint8 antialias implementation at `cf30153c4c131c8164ee7798e5022d810682e2cb`
(license: [licenses/PyTorch.txt](licenses/PyTorch.txt)), preserving PyTorch's
adaptive coefficient precision and intermediate uint8 rounding (`llm-multimodal`
at `f0985ef65967615db2c79279aa07818499301bfd` uses Pillow precision and serves
only as an interface reference). Qualify exact CPU image parity with:

```sh
cargo test --manifest-path helios/Cargo.toml --features images --offline
cargo run --manifest-path helios/Cargo.toml --features images,test-tools --offline \
  --bin test_images -- "$SNAPSHOT" tests/frontend/qwen38_images.json
```
Area-budget reference fixtures in `tests/frontend/gemma4_images.json` pin Transformers
`5.23.0`, PyTorch `2.14.1+cu132`, Torchvision `0.29.1+cu132`, and
`google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`
across 8 bit-exact SHA256 RGB cases (`max_soft_tokens` 280 and 1120) and 2
encoded RGBA PNG cases, regenerated with:

```sh
.venv/bin/python tests/frontend/generate_gemma4_image_fixtures.py \
  "$SNAPSHOT" tests/frontend/gemma4_images.json
```

These checks qualify CPU preparation; vision graph execution and decoder
consumption require separate model integration.
