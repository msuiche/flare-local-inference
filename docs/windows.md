# Native Windows serving

Flare builds on Windows 11 x64 and ARM64 (`x86_64-pc-windows-msvc`,
`aarch64-pc-windows-msvc`) to serve prepared `.safetensors` cores matching an
SM120 or SM121 GPU. The loader accepts payload format version 2 cores and
signed format-4/format-6 logical-resource containers
([runtime core design](runtime-core-design.md)); loading logical-resource
containers on Windows is not qualified.

The runtime loads the NVIDIA driver directly via `nvcuda.dll` with no Python,
CUDA toolkit, WSL, or Wine dependency. Default local CLI builds require the
host-architecture Microsoft Visual C++ Redistributable; release `flare.exe`
binaries link the static C runtime (`+crt-static`), and the desktop client
bundles its runtime files.

On WDDM SM89 devices with one copy engine, expert offload uses two queued-frame
kernels from the signed model core. Export the SM89 offload deployment with
Ignition on a CUDA preparation host. The same core can serve on Linux and Windows.

## Build from Linux

Install Rust, Clang/LLVM (`lld-link`), CMake, Ninja, NASM, and `protoc`, then
cross-compile with `cargo-xwin` (`--release` only; the default cross-toolchain
cache omits the debug CRT requested by `libjpeg-turbo`):

```sh
rustup target add x86_64-pc-windows-msvc
cargo install --locked cargo-xwin --version 0.23.1
cargo xwin build --locked --release --manifest-path flare-cli/Cargo.toml \
  --target x86_64-pc-windows-msvc
```

Output is `flare-cli/target/x86_64-pc-windows-msvc/release/flare.exe`.

## Build and test on Windows

Provision native tools and build/test from a clone:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_windows.ps1
& ./scripts/dev_windows.ps1 -Action Build
& ./scripts/dev_windows.ps1 -Action Test
```

The scripts keep tool caches, Cargo targets, and development caches under a
short physical directory (`%LOCALAPPDATA%\FlareDev`, or `-DevRoot PATH` saved
in `.local-dev/dev-root.txt`) so MSVC and CMake/Ninja scratch files stay within
Windows `MAX_PATH` limits in nested clones. See `scripts/setup_windows.ps1` and
`scripts/dev_windows.ps1` for switches (`-BuildToolsOnly`, `-RustToolchain`,
`-Action Smoke`, `.local-dev/config.toml`).

Manual builds require native Rust (`*-pc-windows-msvc`), Visual Studio C++
build tools and Windows SDK, CMake/Ninja, and `protoc`, plus NASM on x64 or
ARM64 C++ tools (`vcvarsarm64.bat`) and Clang (for `ring`) on ARM64:

```powershell
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core,server
cargo test --locked --release --manifest-path flare-cli/Cargo.toml
```

The `Rust CPU tests` GitHub Actions workflow (`.github/workflows/rust-cpu.yml`)
builds and runs CPU crate tests on Linux (x86_64, ARM64) and Windows x86_64
(running `selene` with `--test-threads=1` and `helios` with `--test-threads=4`
on Windows); GPU tests remain ignored on Windows without explicit hardware and
cores. Not qualified on Windows ARM64: the `selene` test suite, whose cache
read-ahead tests can stall on ARM64; report ARM64 `selene` failures separately
from CLI and Helios results.

## Serve a prepared core

```powershell
.\flare-cli\target\release\flare.exe run C:\models\qwen38-tp1-mtp5.safetensors `
  --publisher-keys C:\models\publisher.json --gpus 0
```

CLI flags, publisher acceptance, and HTTP APIs follow
[the CLI specification](cli-design.md). Default trust store:
`%LOCALAPPDATA%\Flare\trust.toml` (`--trust-store` overrides). Ctrl-C and
Ctrl-Break abort loading immediately and drain active work before releasing
CUDA resources once serving begins.

### Storage and WDDM I/O contracts

- **Disk embedding tables and prefix caches.** Disk embedding tables use
  Windows I/O rings with registered files and buffers shared across core shards
  by file index; default 4 workers share 128 slots and 8 MiB of staging per
  table. Disk prefix caches use I/O completion ports (IOCP). Both paths use
  unbuffered overlapped I/O with 4 KiB offset, length, and buffer alignment;
  incompatible geometry is rejected.
- **WDDM registered-slab alias hazard.** Registered prefix-cache slabs can have
  distinct CPU and GPU addresses under WDDM. Disk I/O uses the CPU address;
  batched CUDA transfers must use the device alias resolved at registration
  (identical offsets and layout). Treating the CPU address as a GPU pointer can
  fail with `CUDA_ERROR_ILLEGAL_ADDRESS` on the first checkpoint copy.
- **Unbuffered core handles.** Retained core handles are unbuffered
  (`helios/src/runtime_core/protection.rs`) and prevent writes or replacement
  while loaded. Retaining a buffered handle alongside direct readers—even while
  idle—severely degrades random-read throughput; buffered reads are confined to
  startup. Diagnose reads separately from replay via
  `flare_engram_disk_{plan,submit,wait,complete}_nanoseconds_total`.
- **RAM embedding tables.** `ignition debug-serve` RAM-table sharing relies on
  Linux file descriptors; on Windows, export a core and run
  `flare run --embedding-table-storage ram`.

## Hardware compatibility and memory accounting

### Qualification boundaries

Qualified on Windows 11 ARM64 WDDM on RTX Spark N1X (SM121): single-request
generation, prefix restoration, and resume for `nvidia/Qwen3.8-27B-NVFP4`
(Linux-prepared and Windows-prepared device-only cores); Qwen Flash TP1
prefix-cache offload (disk-only and RAM+disk: concurrent requests, checkpoint
writes, post-restart restore, shutdown); and Engram fixture replay (Linux
SM121 fixture with mapped mailboxes, disk/RAM row delivery, inactive rows, read
failures) plus mailbox publication up to 65,536 IDs across repeated
allocation-free replay.

Not qualified on Windows: complete Qwen PLE model correctness and performance,
concurrent Qwen3.8-27B generation (requests can emit EOS early and
`tests/server/test_scheduler.py` does not pass in full), repeatable loading of
Linux-prepared cores (intermittent pre-weight address collisions), other
prefix-cache layouts, and tensor-parallel offload. Multi-host RoCE is
unsupported on Windows; single-host tensor parallelism uses single-process
per-rank threads subject to driver and peer capabilities.

### Pinned RAM for asynchronous transfers on discrete GPUs

With automatic host-pool sizing, Flare queries the WDDM non-local memory budget
and current process usage on each participating CUDA adapter. The smallest
available budget and available physical RAM bound the shared host allocation.
Flare reserves planned host allocations and transfer staging before sizing the
pool. If the WDDM query is unavailable, the physical RAM estimate still applies.

Startup reports the physical and WDDM memory figures and the size and result
of each registration attempt. On a host allocation or CUDA registration OOM,
automatic sizing retries in 2 MiB-aligned decrements of one sixteenth of the
initial pool, with a minimum decrement of 256 MiB. The first success supplies
the pool size to the core. A zero-byte host pool serves from disk.
An explicit `--pool-ram` uses the configured limit and surfaces a registration
failure at the attempted size.

### Queued uploads on discrete Ada GPUs

When an SM89 WDDM adapter reports one asynchronous copy engine and the rank has
expert offload enabled, a queued frame uploads request inputs and embedding rows
from mapped host staging with CUDA kernels. One GPU thread waits for the host
reader to publish the exact staging generation before the row copy runs. This
keeps the copy engine available for the preceding frame's expert transfers
while both model graphs are queued. On these ranks Flare reads completion
records in mapped host memory after the frame's return event completes.

### Unified memory, WDDM commit limit, and virtual addresses

On RTX Spark, CUDA totals include dedicated GPU carveout plus shared system
RAM, Windows physical-memory APIs report CPU-visible RAM only, and NVML reports
the carveout only. GPU planning uses CUDA's combined budget; compiler and
tuning workers are bounded by CPU-visible RAM.

WDDM charges every CUDA allocation (including dedicated carveout) against the
system commit limit (CPU-visible RAM plus page files; system-managed page files
grow to about 3× RAM). Serving sizes caches from the smaller of CUDA free
memory and obtainable commit at maximum page-file size, minus reserves and
headroom. Raising a custom page-file maximum expands commit without consuming
RAM.

The runtime preserves recorded virtual addresses without relocating graphs.
Windows backs mapped graph storage with host-backed CUDA VMM (requiring
host-NUMA VMM support), rounding and merging Linux host allocations to Windows
granularity without changing buffer addresses or graph parameters. Each merged
model host interval retains one virtual reservation. Windows backs that interval
with allocation-granularity-aligned physical chunks of at most 128 GiB. The cap
applies independently of CPU-GPU C2C support and does not limit total host storage
or change device allocations. Linux retains one physical allocation per merged
host-VMM interval.

- **Address windows.** Ignition places rank-0 host storage at `12 TiB` on
  Windows and up to 4 Linux ranks, and at `32 TiB` for larger Linux layouts (up
  to 16 ranks). Default 1 TiB per-rank device windows start at `4 TiB` on
  Windows and `8 TiB` on Linux. `CoreStorage(device_window=(base, extent))`
  places rank `r` at `base + r * extent`, requiring `base >= EXTERNAL_FLOOR`
  (`256 GiB`), granularity alignment, and disjointness from host ranges.
- **RTX Spark N1X 16/32 TiB hang.** On RTX Spark N1X with NVIDIA driver 617.42,
  `cuMemAddressReserve` hangs indefinitely for `16 TiB` or `32 TiB` host
  addresses (even 2 MiB). Re-export Linux TP1 cores to a different filename so
  host storage lands at `12 TiB`.
- **WDDM VA-width preflight.** Export and load query adapter GPU VA width via
  `D3DKMTQueryAdapterInfo` (`KMTQAITYPE_QUERY_GPUMMU_CAPS`) before calling
  `cuMemAddressReserve`, failing with an error naming the reservation and width
  if out of range. This covers Heliopause device windows and Helios device/host
  core reservations, excluding Linux reservations and Ignition's own export
  host-region reservations.

## Native desktop client

The WinUI 3 / C++/WinRT desktop client (`flare-winui.exe` and single-file
`flare-app.exe`) shares the Rust `flare` library and core cache with the CLI.
See [the desktop client guide](../flare-winui/README.md) for builds, settings,
CLI divergences, and qualification, and
[binary releases](packaging-and-release.md#binary-releases) for Windows
archives.

## Prepare Qwen on Windows

Single-GPU `qwen3.8-27b` preparation on Windows is qualified with x64 CPython
3.12, PyTorch `2.13.0+cu130`, CuTe DSL `4.8.0`, `triton-windows`
`3.7.1.post27`, and the x64 CUDA `13.4.1` toolkit. Repository `pyproject.toml`
pins `torch==2.14.1+cu132` (with `triton==3.8.0`) for Linux preparation and
does not provision Windows.

On ARM64 Windows, Python preparation runs under x64 emulation while serving
runs native ARM64: build Heliopause for `x86_64-pc-windows-msvc` from an MSVC
ARM64-to-x64 developer shell with Perl on `PATH` (for Heliopause's bundled
static OpenSSL) and FlashInfer's Windows checkpoint reader / MSVC JIT support.
Point `[paths] cuda` at an x64 toolkit with SM121 `ptxas` (NVCC, NVVM, CCCL,
CUDA runtime, cuRAND headers, NVRTC, nvJitLink, CUPTI) and set an explicit
reserve such as `[memory] reserve = "8G"`:

```powershell
python -m ignition export qwen3.8-27b --gpus 0 --max-concurrency 4 `
  --no-compile --config C:\models\ignition.toml
python -m ignition convert CACHE_ENTRY --config C:\models\ignition.toml `
  --form packed --output C:\models\qwen38-27b.safetensors
```

`--no-compile` disables forward compilation only (kernel compilation,
autotuning, warmup, and graph capture still run). Export rejects reachable
library allocations below the restorable address floor, protects development
signing keys with a Windows DACL granting access only to owner and SYSTEM, and
uses spawn-based worker pools for forward compilation (`tests/preparation/test_compile_pool.py`;
omit `--no-compile` to enable compilation).
