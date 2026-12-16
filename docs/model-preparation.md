# Model preparation and serving

## Runtime cores

Ignition prepares a source checkpoint into a **runtime core** published under
`paths.core_cache` (default `~/.cache/flare/cores`). `model.safetensors` holds
signed `flare.manifest`, unsigned `flare.locations`, and frontend assets;
companions hardlink content-addressed weights, initial state, zstd level-3
cubins, and graph records. `ignition convert CACHE_ENTRY --output DIRECTORY`
copies directory form; `--form packed --output FILE` packs one `.safetensors`
file without a signing key or GPU. Each TP size requires its own core, cache
layouts and page precisions (FP8 E4M3 KV, BF16 draft/selector keys, packed
latents, recurrent state) are fixed at export, development exports create a
per-user key when `[publishing]` is absent, and Helios loads cores without
Python. See [core format](core-format-design.md),
[core snapshots](cli-design.md#core-snapshots), and
[signing](cli-design.md#signing-and-local-development).

## Environment setup

`pyproject.toml` exact-pins (`==`) the listed PyPI and CUDA preparation
dependencies (`torch`, `torchvision`, `transformers`, `nvidia-cutlass-dsl`,
`cuda-python`, `cuda-tile`, `safetensors`, `tokenizers`, `huggingface-hub`,
`accelerate`, `Pillow`, and the Linux `nvidia-cublas` override), tracks
`branch = "main"` of `local-inference-lab/flashinfer` in `[tool.uv.sources]`,
and provides the recipe-free `ignition-core` CLI. Official model recipes and
the `ignition` CLI live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
`uv.lock` is gitignored rather than committed; CI resolves FlashInfer `main`
directly while the listed PyPI and CUDA dependencies stay exact-pinned in
`pyproject.toml`.

Build the native CLI and synchronize the preparation environment from the
repository root (re-run after Rust changes in `heliopause/` or Helios code it
links):

```sh
cargo build --release --manifest-path flare-cli/Cargo.toml
python3 scripts/setup_preparation.py
```

`scripts/setup_preparation.py` defaults to `sync`
(`uv sync --extra prepare --extra test`). Available subcommands:

- `sync [--qualification]`: synchronize `.venv` from `pyproject.toml`, reusing
  any untracked local `uv.lock` for the resolved FlashInfer commit until
  `upgrade` is run (add `--qualification` to rebuild `flare-heliopause` with
  `--features=qualification`).
- `link --flashinfer ../flashinfer [--qualification] [--no-sync]`: overlay a
  sibling FlashInfer checkout in editable mode without editing `pyproject.toml`.
- `upgrade [--qualification]`: advance `flashinfer-python` to upstream `main`
  head and rebuild `flare-heliopause`.
- `status`: inspect installed `ignition`, `flare-heliopause`, and
  `flashinfer-python` origins.

Pull requests that depend on an unmerged `local-inference-lab/flashinfer` pull
request may add `Depends-On: local-inference-lab/flashinfer#NNN` on its own
line in the PR body; `python-cpu.yml` overlays that PR head for CI execution
and blocks `depends-on-gate` until it is merged into `main`.

Process-local PyTorch and Triton fixes live in `ignition.runtime_patches`
([runtime patches](preparation-development.md#runtime-patches)).

Native builds require a C/C++ compiler, CMake, Ninja, pkg-config, `protoc`,
OpenSSL headers, Python headers, and liburing headers (on Ubuntu:
`sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev`).
Windows builds also need Perl for bundled static OpenSSL (resulting binaries
need no OpenSSL DLLs); JPEG decoding builds bundled libjpeg-turbo. Preparation
needs the CUDA toolkit (`nvcc`, CUPTI); export compiles the GPU KV-cache codec
(`kv_codec_gpu.cu`) with `nvcc`, caching cubins under
`[paths] kernel_cache/kv_codec` or a private mode-`0700` fallback under
`$TMPDIR`. `[paths] cuda` selects a toolkit directory; otherwise non-Windows
hosts follow `CUDA_HOME` and `/usr/local/cuda` rules in
[the CLI design](cli-design.md). The `prepare` extra installs
`cuda-tile[tileiras]`, whose `tileiras` compiler is discovered in Python
independently of the native build toolkit.

The three DeepSeek Rust crates share a pinned revision of
[`local-inference-lab/deepseek-recipe`](https://github.com/local-inference-lab/deepseek-recipe)
(`flare` branch: normalized-message byte boundaries, advisory hints, numeric
V4.1 reasoning effort) in `helios/Cargo.toml`. When updating them, integrate
upstream changes on that branch, update all three pins together, refresh all
five lockfiles (`helios/Cargo.lock`, `flare/Cargo.lock`, `flare-cli/Cargo.lock`,
`heliopause/Cargo.lock`, `flare-winui/bridge/Cargo.lock`), rebuild Flare and
Heliopause, run Helios frontend/protocol tests, and compare rendered prompts
and token IDs against upstream.

## Preparation resources

Core assembly holds file handles and cache leases for every rank's weight
payloads until publication finishes. On Unix, assembly preflights
`RLIMIT_NOFILE` against open descriptors, payload handles, and leases before
staging rank payloads; for 16-rank Linux exports, set at least
`ulimit -Sn 65536` within a permitting hard limit. Checkpoint reads use b12x's
pinned-host reader, initializing only each rank's destination GPU.

Kernel tuning checkpoints each completed measurement batch in a SQLite database
beside the kernel selection cache (saved per rank, including completed local
races awaiting winner exchange). Restarting resumes from measured candidates
and the carried winner; interruptions lose only the in-flight batch while
compiled kernels stay cached. Partial checkpoints require matching candidate
program identities, effort, tuning shard count, and measurement settings
(kernel or predicate edits invalidate affected races; completed selection
caches work across shard counts). Resource-dependent cooperative launch
rejections retry on restart; fatal CUDA errors require fresh processes.

`--compile-workers N` (overriding `[preparation] compile_workers`) budgets
per-host CPU compiler processes shared across local ranks; automatic sizing
lives in `ignition/preparation/host_memory.py` (32 GiB/forward worker, 2 GiB
single-worker floor; Linux `<= 16 GiB` integrated SoCs use a 128 MiB OS floor,
2 GiB/forward worker with 256 MiB floor, and 1 GiB/tuning worker with 128 MiB
growth reserve, bounded by cgroup-v2 limits). Integrated GPUs split kernel
tuning into memory-bounded jobs. See
[CLI flags](cli-design.md#31-ignition-command-line-flags) for
`--autotune-effort`, `--lock-gpu-clocks`, `--tuning-gpus`, `--gpus`, and
runtime memory or capacity flags.

### Re-exporting with cached weights

`--reuse-weights` rebuilds graphs for the same checkpoint revision, TP size,
architecture, and compatible weight layouts (including Engram file-backed
tables, quantization, vocabulary maps, and hashing parameters). It reuses the
cached default core's signed weight hashes and initializer mappings, skips
reading declared numeric weights, and hardlinks cached payloads without
rehashing while still running loading, preparation, and capture. Cached bytes
are authoritative; use ordinary export after changing weight values or packing.
`--no-weights` hashes live weights and requires exact cached payloads (mutually
exclusive with `--reuse-weights`). See
[export flags](cli-design.md#31-ignition-command-line-flags).

## Official model recipes

Official recipes, export commands, hardware profiles, and qualification notes
live in [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes/blob/main/docs/model-preparation.md);
external recipe packages depend on `ignition` and pass their `Recipe` tuple to
`ignition.cli.main(...)`.

## VRAM inventory

Every export prints a per-rank VRAM inventory (even without `--verbose`).
Heliopause measures device usage and core allocator mappings; Ignition
attributes retained ranges to checkpoint tensors, graph temporaries, I/O and
persistent state, communication buffers, kernel globals, and allocator slack
(counting aliases once and showing representative owners for shared storage).
Preparation-only storage is listed separately from fixed core storage; cache
figures count physically backed pages rather than virtual capacity, and mapped
host or peer mappings stay outside local VRAM totals. PyTorch allocated and
reserved totals overlap attributed storage; cubin sizes exclude resident code
and driver/graph-executable overhead, which stay in the unattributed remainder.
`RuntimeCore.memory_inventory` stores every group (console shows the top five
per category) with owning classes or closures, not allocation stack traces.

## DGX Spark

DGX Spark's GB10 is SM121 and shares physical DRAM with the CPU; prepare an
SM121 core on Spark (SM120 cores fail architecture validation). Weights, KV,
registered host buffers, resident embedding tables, compiler workers, and the OS
share DRAM, so reserve host headroom via `[memory] reserve` (for example,
`reserve = "4G"` leaves 4 GiB outside the cache budget). RAM embedding tables
load before cache sizing; disk tables default to a 1 GiB host-RAM row cache
(`--embedding-table-cache-size`, `0` disables) and optionally pin scales with
`--embedding-table-resident-scales`. `--embedding-table-storage hybrid` promotes
complete tables in ascending layer order within `--embedding-table-cache-size`
before KV sizing and defers only the remaining disk row-cache allocation past
KV, prefix-cache offload, and async-transfer allocations so unified-memory
`cuMemAlloc` does not push an already pre-faulted row cache into Linux swap.

NVML does not report VRAM capacity on Spark. Ignition detects integrated GPUs
via CUDA and plans against Linux `MemAvailable` capped by CUDA device total
(swap is not GPU capacity; CUDA free-memory queries exclude reclaimable page
cache on GB10). Compiler budgets count both CPU and GPU allocations, and Helios
sizes caches independently after loading. VMM allocations and registered host
mappings remain distinct CUDA memory types despite sharing DRAM: never
dereference a device allocation on the CPU or replace system-scope
synchronization with volatile accesses
([NVIDIA Spark CUDA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html)).
For 2–4 Spark TP export and serving over ConnectX-7 RoCEnante and Orbit, see
[multi-host serving](multi-host.md).

Serve exported cores with `flare run CORE`
([runtime core design](runtime-core-design.md), [CLI](cli-design.md#32-native-serving-flags));
`ignition debug-serve` (including `--direct`/`--eager`) is diagnostic only
([debug launch](cli-design.md#development-without-core-export), [direct execution](direct-execution.md)).
