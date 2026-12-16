# Packaging and releases

Flare distributes native serving binaries as GitHub Release archives, an Ubuntu
24.04 Debian package, and a driver-only Linux serving container. None bundle
the CUDA toolkit, Python, Ignition, Heliopause, or model cores.

## Binary releases

`.github/workflows/release.yml` publishes one archive per platform when a
version tag is pushed:

| Asset | Runner | Executables |
| --- | --- | --- |
| `flare-linux-amd64.tgz` | `linux-amd64-cpu32` | `flare/flare` (CLI) |
| `flare-linux-arm64.tgz` | `linux-arm64-cpu32` | `flare/flare` (CLI with RoCE transport) |
| `flare-windows-amd64.zip` | `windows-amd64-cpu16` (desktop launch verified on `windows-2025`) | `flare/flare.exe` (CLI), `flare/flare-app.exe` ([desktop client](../flare-winui/README.md)) |
| `flare-windows-arm64.zip` | `windows-11-arm` | `flare/flare.exe` (CLI), `flare/flare-app.exe` (desktop client) |

Unversioned archive names keep `releases/latest/download/<asset>` stable across
releases. Each archive ships `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`,
`licenses/`, and `third_party/` ([third-party notices](../THIRD_PARTY_NOTICES.md)).
GitHub Releases exclude Debian packages (`#debian-package`), the
[Selene manager](../selene-manager/README.md), the serving container
(`#serving-container`), Ignition, Python, and model cores.

Every executable loads the host NVIDIA driver at run time without bundling or
linking CUDA libraries, and embeds no publisher verification profiles
([production signing](signing.md)):

- **Linux (`amd64`, `arm64`).** Built inside `ubuntu:22.04` with Rust 1.94.1 so
  symbol versions stay at `GLIBC <= 2.35` (Ubuntu 22.04+, JetPack 6, Ubuntu
  24.04+). The `arm64` binary loads `libibverbs.so.1` lazily only for
  multi-host RoCE cores (`libibverbs.so` is absent from `DT_NEEDED`);
  single-host needs no RDMA packages, while RoCE needs `libibverbs1` and
  `ibverbs-providers`.
- **Windows (`amd64`, `arm64`).** Unsigned executables linked with
  `+crt-static`. `flare.exe` needs no Visual C++ Redistributable; `flare-app.exe`
  requires Windows 11 and bundles its Windows App SDK and Visual C++ runtime.

Committed checkouts keep version `0.0.0` in `flare-cli/Cargo.toml`,
`flare-winui/bridge/Cargo.toml`, `flare-winui/launcher/Cargo.toml`, and their
lockfiles; never commit version bumps. Push a `vMAJOR.MINOR.PATCH` tag on an
ancestor of the default branch: each job verifies the `0.0.0` baseline, applies
the tag version via `scripts/set_release_version.py`, compiles with Rust 1.94.1
and `--locked`, and fails publication if any target fails. `workflow_dispatch`
runs all builds and checks at `0.0.0` and uploads workflow artifacts without
creating a release. Publication attaches all four archives to a draft release
before publishing (`gh release create --draft` then `gh release edit
--draft=false`) to support GitHub immutable releases and `gh release
verify-asset`; delete a failed draft before rerunning.

See `.github/workflows/release.yml` and `packaging/archive.py` for build and
verification steps: Linux jobs check `GLIBC <= 2.35`, absent `libibverbs.so`
and `libstdc++.so` `DT_NEEDED`, notices, and CLI help in clean
`ubuntu:22.04`/`24.04` containers without RDMA packages; Windows jobs verify isolated `flare.exe` (`dumpbin
/dependents` without dynamic VC++ CRT, CLI help, non-zero `agent` exit) and
isolated `flare-app.exe` launch staying alive for 15 seconds (x86_64 desktop
launch runs in a separate `windows-2025` job because NVIDIA self-hosted Windows
runners lack an interactive desktop session).

Release runners have no NVIDIA GPU and run no crate test suites (`Rust CPU
tests` in `.github/workflows/rust-cpu.yml` runs crate tests on Linux x86_64,
Linux ARM64, and Windows x86_64, plus Linux RDMA feature compilation checks and
Helios RoCE unit tests; GPU tests run in `.github/workflows/gpu-tests.yml` on
SM120 Linux runners). All four binary release targets and desktop-launch
verification steps pass in `.github/workflows/release.yml`; GPU serving
qualification lives in [Windows serving](windows.md),
[the desktop client](../flare-winui/README.md), and
[model preparation and serving](model-preparation.md).

## Serving container

The root `Dockerfile` compiles `flare` with Helios into a Debian slim image
with no CUDA toolkit, Python, Ignition, Heliopause, weights, or compiler.
Helios loads host `libcuda.so.1` to replay a core prepared outside the
container ([runtime cores](model-preparation.md#runtime-cores)). The host needs
a compatible NVIDIA driver, Docker, and NVIDIA Container Toolkit.

```sh
docker build -t flare:local . && docker run --rm flare:local --version
```
One `Dockerfile` builds Linux `amd64` and `arm64` (natively or via Buildx);
ARM64 adds `libibverbs` and providers for RoCE (multi-host RoCE also requires
host RDMA passthrough and fabric networking).

```sh
docker run --rm --name flare \
  --gpus 'device=0,capabilities=compute' \
  --ulimit memlock=-1:-1 --stop-timeout 60 \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,src=/absolute/path/to/cores,dst=/models,readonly \
  flare:local run /models/model.safetensors \
  --publisher-keys /models/publisher.json --trust-store /models/trust.toml \
  --gpus 0 --host 0.0.0.0 --port 8000
```

- **User and mounts.** Runs as `10001:10001`; mounted files and parent
  directories must be readable by that UID/GID. Flare resolves its home
  directory from the system user database first and falls back to `HOME` only
  when the running UID has no user-database entry and `HOME` is an absolute path
  without `..` components. When `--user` picks an undefined UID, pass
  `-e HOME=/path` pointing to an absolute, user-controlled directory (default
  config, caches, and `~/.config/flare/trust.toml` resolve under `HOME`; pass
  `--trust-store` and `--core-cache` when mounting those paths separately), or
  Flare exits with `cannot resolve home directory`. Mount runtime files and
  public keys only
  (never private signing keys). Use `-it` with a writable trust mount for
  first-use approval, or unattended flags
  ([signing and local development](cli-design.md#signing-and-local-development)).
- **GPU mapping.** Docker `--gpus` selects host devices with
  `capabilities=compute` (no CUDA runtime, cuBLAS, or NCCL required in the
  image); video-generation cores require `capabilities=compute,video` so the
  NVIDIA container runtime exposes the host NVENC library
  (`libnvidia-encode.so.1`). Flare `--gpus` indexes container-visible devices
  (host `device=4,5` maps to Flare `--gpus 0,1`).
- **Signals, auth, and mDNS.** `flare` runs as PID 1 and drains replay on
  `SIGTERM` within `--stop-timeout` (pass `--api-key-file` for auth). A
  `0.0.0.0` listener triggers [mDNS advertisement](api.md#mdns-advertisement),
  which cannot cross Docker's bridge network and advertises the container IP
  and port rather than the published host port; pass `--no-advertise` on
  bridged containers or use `--network host`.
- **Downloading cores.** Mount a writable directory owned by `10001:10001`
  (`sudo chown 10001:10001 "$HOME/flare-cores"`), pass `--core-cache /cores`
  (plus `--trust-store` and `--token-file` as needed), and see
  [published cores](cli-design.md#downloading-published-cores).
- **`io_uring` and locked memory.** Disk-backed embedding tables and disk
  prefix-cache offload require seccomp permission for `io_uring_setup`,
  `io_uring_enter`, and `io_uring_register` (for example
  `selene-manager/deploy/seccomp-io-uring.json`), a writable `10001:10001`
  prefix-cache disk bind mount, and `--ulimit memlock=-1:-1` for pinned
  transfer storage.

## Debian package

`flare-inference` installs `/usr/bin/flare` (serving, host-agent, and Orbit
commands) on Ubuntu 24.04 (`amd64` and `arm64`; ARM64 includes RoCE for DGX
Spark). The package name avoids colliding with Ubuntu's `flare` game package;
the installed command is `flare`.

```sh
sudo apt install ./dist/debian/flare-inference_VERSION_ARCH.deb
```
Installation and upgrades do not create or restart services and do not update
`~/.local/lib/flare-agent/flare`. After upgrading, stop groups served by the
agent and rerun `/usr/bin/flare agent install` (re-passing `--listen` if
customized) to refresh the binary and restart the systemd user service while
preserving identities and caches; restart saved groups explicitly and confirm
`command -v flare` resolves to `/usr/bin/flare`
([agent setup and pairing](orbit.md#agent-setup-and-pairing)).

Build from a clean committed checkout (uncommitted changes cannot be recorded
in `/usr/share/doc/flare-inference/build-info`) with Docker Buildx:

```sh
./scripts/build_deb.sh --maintainer 'Release Maintainer <maintainer@example.org>'
```

The builder compiles locked Cargo dependencies in Ubuntu 24.04 (Rust 1.94.1)
and writes the root-owned `.deb` with license notices under `dist/debian/`
(`--output`, `--version` optional). Running compilation and `dpkg-shlibdeps`
inside Ubuntu 24.04 prevents host NVIDIA OFED from raising minimum library
versions; ARM64 adds `ibverbs-providers`. Set `DOCKER_HOST=ssh://HOST` to build
natively on a remote target architecture while writing the `.deb` locally.
