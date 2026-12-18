# Native Windows desktop client

`flare-winui.exe` presents the shared Rust `flare` library through native
WinUI 3 / C++/WinRT controls. C++ owns the window, navigation, file pickers,
publisher consent dialogs, clipboard, taskbar progress, and bounded view state;
the statically linked Rust `bridge` owns discovery, acquisition, library state,
configuration, publisher verification, and the Helios serving session. No
webview or managed UI runtime is shipped: Windows App SDK WebView WinMD
metadata is required only for C++/WinRT projection generation, and no WebView
loader is linked or copied.

## Build

Run [Windows setup](../docs/windows.md#build-and-test-on-windows) first. The
build requires Visual Studio 2022 C++ tools, Windows SDK `10.0.26100.0`, Rust,
pinned Windows App SDK / C++/WinRT NuGet packages, and `MakePri` (no UWP
workload or separate XAML compiler; XAML lookup delegates to WinUI):

```powershell
./flare-winui/build.ps1 -Platform ARM64 -Configuration Release -SingleFile
```

Use `-Platform x64` for x64. C++, Rust `bridge`, and launcher all link
`+crt-static`. Cargo targets write to `%LOCALAPPDATA%\FlareDev\winui-target`
and `launcher-target` (or `-DevRoot`); NuGet packages restore under
`.local-dev/native-packages`. `-SingleFile` outputs
`.local-dev/winui/<ARM64|x64>/SingleFile/flare-app.exe`; omitting it outputs
the unpackaged Release folder (`flare-winui.exe` plus SDK/VC++ runtime DLLs).
`./flare-winui/package-single-file.ps1 -Platform ARM64` repackages an existing
Release folder without rebuilding C++. Outputs are unsigned with no MSIX,
installer, or embedded notices; release archives bundle `flare.exe`,
`flare-app.exe`, and notices via `packaging/archive.py`
([binary releases](../docs/packaging-and-release.md#binary-releases)).

## Use

```powershell
./.local-dev/winui/ARM64/SingleFile/flare-app.exe
```

On first launch, `flare-app.exe` extracts the embedded runtime to
`%LOCALAPPDATA%\Flare\Desktop\<ARM64|x64>\<archive-SHA256>`, starts
`flare-winui.exe`, and exits. Every launch verifies extracted files against the
embedded manifest and self-repairs missing or corrupt files via staging before
starting the UI. Taskbar relaunch metadata points to `flare-app.exe` and
preserves `--config PATH` and caller working directory. Versions extracted from
other archives are not removed, and extraction never alters model cores,
configuration, trust store, or desktop state.

### Storage, discovery, updates, and recommendations

Configuration defaults to `~/.config/flare/config.toml` and core storage to
`~/.cache/flare/cores` (using `~/.cache/flare/packages` in place when `cores`
is absent). External `.safetensors` files and core folders are tracked by
reference without copying or deleting source files. Discovery metadata never
establishes compatibility or trust; publisher profile review, import,
revocation, and first-use consent follow [production signing](../docs/signing.md)
and [downloading published cores](../docs/cli-design.md#downloading-published-cores)
(profiles stored in `desktop-state.json` remain readable).

**For this PC** defaults on in Discover and off in On this PC. Each tab keeps
its own selection while the app is open. Discover checks the selected GPU's
platform revision and the same `-tp1` fallback and primary-file rules used by
downloads. With the filter checked, Discover shows downloads only when the
repository lists a single-GPU build for the selected GPU. This includes
the Recommended section. Clear the filter to see builds with unknown or
unavailable GPU support and the reason on each card.

With an empty library, Home checks the recommended repository in the
background. Home shows the recommendation only when the repository lists
a single-GPU build for the selected GPU, even if **For this PC** is off in
Discover. Otherwise Home offers **Discover models** and **Add model**.

Discover groups published rank graphs by deployment. A single-GPU deployment
keeps the core visible even when it shares a revision with multi-GPU builds.
Repository size includes files that may stay on disk or in host memory with
offload. Only loading checks memory fit. For an installed core, the filter
uses the local compatibility result from Details, independent of Hub changes.

For cached cores with a recorded Hugging Face branch/tag origin, startup,
Models refresh, and Run model check the tracked revision and offer
update-and-run when another commit contains the core file (failed checks still
allow launching the installed core; prior versions stay retained; leased
versions cannot be deleted). `flare/src/recommendations.rs` maps
`local-inference-lab/Qwen3.8-27B-FLARE` to display identity
`nvidia/Qwen3.8-27B-NVFP4` via recorded acquisition provenance only, without
changing download URLs, core IDs, signatures, or licenses.

### Settings and divergences from the CLI

Desktop overrides persist in `desktop-state.json` beside the selected
`config.toml` without modifying the TOML file, API key, library, downloads, or
appearance. Saving takes effect on the next load; Reload model drains accepted
requests first. Parsers match `flare/src/runtime_settings.rs` and the CLI, with
four desktop-specific rules:

- **KV history capacity** defaults to `context` (one prepared context), whereas
  the CLI defaults to `memory`. Both accept a shared KV token count.
- **mDNS advertisement** defaults off on non-loopback listeners and enables
  only when `[server] advertise = true` is set in `config.toml` (no UI toggle;
  see [mDNS advertisement](../docs/api.md#mdns-advertisement)).
- **Single-GPU serving** runs one model on one local GPU (matching selected GPU
  UUID to CUDA ordinal under `CUDA_VISIBLE_DEVICES`); multi-GPU needs the CLI.
- **Appearance** uses a fixed dark theme regardless of Windows Light/System
  settings or saved theme values, while honoring Windows HighContrast.

| Setting (`RuntimeSettings`) | Runtime behavior |
| --- | --- |
| Serving GPU (`gpu`) | Visible NVIDIA GPU index (default `0`), single-GPU cores only |
| Serving memory (`memory_limit`) | Per-GPU occupied size (`30G`), free reserve (`-8G`), or total fraction (`0.8`); blank inherits config/core reserve |
| Pool budgets (`pool_vram`, `pool_ram`) | Per-GPU `Capacity::DEVICE_POOL` and per-host pinned `AsyncTransfer` ceilings (`0`, `12G`, `-8G`, `0.25`); blank inherits config/automatic budget |
| KV capacity (`kv_cache_limit`) | `context` (default), `memory`, `concurrency`, or a positive shared token count |
| Concurrency (`max_concurrency`) | `1..=64` within prepared capacity; blank inherits config/core default |
| Listener (`host`, `port`) | IPv4/IPv6 bind (default `127.0.0.1:8000`) |
| Weight verification (`verify_weights`) | Off by default; scans stored weights before GPU load (signature/executable checks stay on) |
| Host prefix cache | Disk defaults off unless `paths.prefix_cache` or saved desktop preference enables it (fallback `prefix-cache` beside model cache, automatic 10% free-space limit, transfer-staging RAM reserved even with RAM retention off); configures RAM budget, `max_age`, `drain_on_shutdown` |
| Speculation (`mtp_draft_tokens`, `adaptive_verification`) | Draft count and tri-state verification policy (`default`, adaptive, fixed) within prepared graphs |
| Embedding tables (`embedding_table_storage`, `embedding_table_cache_size`) | `auto`/`disk`/`ram` storage and disk RAM-promotion / row-cache budget |

### Snapshot limits, lifecycle, and qualification

UI snapshots cap visible lists at 200 models, 100 transfers, and 32 in-memory
Chat exchanges (never written to disk; cleared when serving ends). Telemetry
uses a 2-second rate window, 120-second dashboard history, and a 60-second /
4,096-request rolling median for first-response latency. Switching pauses
admission and drains accepted work. **Cancel switch** resumes admission while
the previous model is still running. **Cancel loading** stops verification,
weight transfer, and CUDA graph setup at safe points. The app waits for
in-flight reads and GPU work to finish before enabling another load. Closing
cancels downloads and loading cooperatively and drains serving. Unconfirmed GPU
drain requires restarting the application.

Qualified on Windows 11 ARM64: standalone `flare-app.exe` launch from an empty
folder with spaces/Unicode paths (extraction, cache reuse, missing-file repair,
taskbar relaunch), and on RTX Spark N1X loading a cached Qwen3.8-27B core,
multi-turn Chat, and cooperative close. Not qualified: hosts without the dev
environment installed, x64 linking/runtime (C++ shell compiles only), transfer
interruption, switching under load, accessibility, and sleep/GPU-reset recovery.

## Assets

Icon assets live under `flare-winui/Assets/`: vector sources (`flare-app.svg`,
simplified 16–32 px `flare-app-small.svg`), per-size PNGs (`flare-app-{size}.png`),
and the nine-frame 32-bit PNG-compressed `flare-app.ico` (16, 20, 24, 32, 40,
48, 64, 128, 256 px). Regenerate on Windows with Pillow installed (authoring
dependency only): `python flare-winui/Assets/render_icon.py` (validates frame
dimensions, bounds, and alpha). Exclude preview/reference files
(`branding-reference.png`, `flare-app.png`, `flare-app-preview.png`,
`flare-app-small-preview.png`) from deployment. `flare-winui/flare-winui.rc`
embeds `flare-app.ico` (`IDI_FLARE_APP`) and `flare-app-128.png`
(`IDB_FLARE_TITLE`), declared in `flare-winui/resource.h`;
`flare-winui/launcher/build.rs` embeds `flare-app.ico` as icon resource 1.
