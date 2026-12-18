# Multi-host serving

Flare serves one prepared multi-host runtime core across separate hosts, with one
tensor-parallel rank per host. Rank zero exposes the HTTP API and coordinates peers; the
core fixes the rank count and GPU architecture. Serving ranks own core distribution and
collective rendezvous across all three launch modes:

| Mode | Command | Process ownership |
| --- | --- | --- |
| Manual | `flare run CORE --rank 0 --rendezvous ZERO:PORT`, then `flare run --rank R --rendezvous ZERO:PORT` per peer | Operator starts every rank |
| Agent-assisted | `flare run CORE --hosts PEER1,PEER2,...` on rank zero | Local rank zero starts ordered peers via paired agents |
| Orbit | `flare orbit run CORE` | Orbit places and supervises every rank via agents |

All modes share the same native core receiver and ConnectX-7 (CX7) transport; see
[Orbit](orbit.md) for placement, persistent groups, detached supervision, and metrics
(controllers need no GPU and may use a different CPU architecture).

Graph input uploads use rank-control packets of at most 64 MiB. Larger input sets split on
tensor-element boundaries within the prepared input-frame extent; small inputs fit in one
packet. Peers validate the complete upload set before acknowledging readiness, and graph
replay begins only after every rank is ready. Each peer's `COMPLETE` (`5`) packet carries
its completion records and, for a graph that declares an `OutputReadback` with
`rank_zero_only = false`, a compact `(nbytes, 32-byte Blake2b-256 digest)` entry (40 bytes
per binding, preceded by an 8-byte count word) so rank zero can verify cross-rank output
agreement without shipping raw payloads over the control socket; the records and digest
trailer of one frame must fit the 64 MiB packet. Ranks must match the rank-control protocol
version (`12`); packet-framing changes do not require core re-export. When idle (no
outstanding frames on any rank), rank zero coordinates GPU VMM sleep and wake over
`SLEEP` (`14`), `SLEPT` (`15`), `WAKE` (`16`), and `WOKEN` (`17`), synchronizing local and
peer CUDA streams before any rank unmaps physical VMM backing and re-creating mappings and
peer permissions across all ranks before resuming graph execution. When idle, rank zero also
coordinates online two-tier KV page migration over `MIGRATE_KV` (`18`) and `MIGRATED_KV`
(`19`), and between-frame RoCE sequence rollover for 32-bit sequence cores (proxy ABIs 9, 10,
11, and 14) over `PAUSE_ROCE` (`20`), `PAUSED_ROCE` (`21`), `RESET_ROCE` (`22`), and
`RESUMED_ROCE` (`23`).

## Requirements

- A multi-host core matching the serving GPUs and rank count (a single-host TP4 core needs
  four GPUs on one host and cannot span four hosts).
- Compatible Linux, NVIDIA drivers, and Flare builds supporting the core's graph contract
  and RoCE proxy ABI. [Debian packages](packaging-and-release.md#debian-package) supply the
  native CLI and agent; Ignition and the CUDA toolkit are needed only for preparation.
- Active RoCEv2 ports with IPv4 GIDs, reachable peer endpoints, and free memory/disk (see
  [DGX Spark preparation](model-preparation.md#dgx-spark) for unified-memory budgeting). Run
  [`flare doctor`](cli-design.md#54-flare-doctor) on each host to verify CX7 links and IPv4
  RoCEv2 state before launch.

Linux aarch64 builds enable the `roce` feature by default; Linux x86_64 builds require
`libibverbs` headers and `cargo build --release --locked --manifest-path flare-cli/Cargo.toml --features roce`.
Both load `libibverbs.so.1` lazily only when opening multi-host RoCE transport, so
single-host serving needs no RDMA packages. Default x86_64 builds omit RoCE and reject
multi-host serving before loading GPU resources; `--stage-only` needs no RoCE. Multi-host
x86_64 RoCE on RDMA hardware is not qualified (functional Soft-RoCE coverage only). The
separate `rdma` feature enables the Selene prefix-pool data channel.

For multi-host prefix-cache offload, pass identical `--prefix-cache-disk`,
`--prefix-cache-pool`, and optional `--prefix-cache-background-batch-bytes`
settings to every rank; `--prefix-cache-memory` is rejected across
hosts, pool and record links use plaintext on rank zero's ephemeral TCP port over the
cluster fabric, and any rank registration failure aborts startup. See
[ranks on separate hosts](prefix-cache-offload.md#214-ranks-on-separate-hosts) and
[sharing through a pool](prefix-cache-offload.md#215-sharing-through-a-pool).

### Network connections and fabric routing

| Connection | Destination | Port and trust boundary |
| --- | --- | --- |
| Agent control and prestaging | Every agent (reachable by controller and peers) | TCP 29900 (default), encrypted |
| Serving core payloads | Serving ranks' CX7 interfaces | Dynamic TCP per rank, plain TCP + signature/publisher verification |
| Serving rendezvous | Rank zero (reachable by peers) | TCP 29800 for Orbit/agent-assisted launches |
| Host prefix record and pool links | Rank zero on rendezvous interface | Dynamic TCP per launch, plaintext (trusted fabric required) |
| HTTP API and mDNS | Rank zero (`127.0.0.1` default bind) | Operator HTTP port; UDP 5353 (`224.0.0.251`, `ff02::fb`) if non-loopback |
| Preparation rendezvous and coordination | Preparation rank zero / peers | Operator port (e.g., TCP 29630) + dynamic TCPStore/Gloo ports |
| Preparation checkpoint and export payloads | Preparation hosts' CX7 interfaces | Dynamic TCP per rank, shared-token HMAC auth without encryption |

Bulk core, checkpoint, and export transfers bind local CX7 IPv4 interfaces and fail without
falling back to management networks; RDMA collectives are unencrypted and require a trusted
fabric. Flare never configures interfaces, addresses, routes, switches, or firewalls. Rank
zero alone advertises non-loopback HTTP listeners over mDNS unless `--no-advertise` or
`[server] advertise = false` is set ([mDNS advertisement](api.md#mdns-advertisement)).

Route planning ([`helios/src/execution/roce_fabric.rs`](../helios/src/execution/roce_fabric.rs))
is independent of the preparation fabric:

- Each rank discovers up to 4 active RoCEv2 devices, limited to those its
  [`[roce] devices`](#roce-devices-and-traffic-class) names, and plans up to 2 rails per peer;
  core distribution and `orbit push` use those same devices.
- Index pairing (`rail h` -> `device h`) applies only when every shared subnet spans all
  ranks, no LLDP direct cable exists, and rail devices sit on distinct PCIe links and
  physical ports.
- Per-peer pairing detects direct cables via a unique 2-rank IPv4 subnet or LLDP neighbor
  port MACs from `lldpctl` (`lldpd` on one host suffices; LLDP does not cross switches).
- IPv4 link-local addresses (`169.254.0.0/16`) never identify a cable by subnet breadth and
  link only between LLDP neighbors; switch ports require configured non-link-local subnets.
- Multi-rail selection prefers distinct PCIe links (`domain:bus:device`, separating Spark
  functions behind each PCIe x4 link) before LLDP/breadth, then distinct physical ports
  (`phys_switch_id:phys_port_name` from sysfs) before network/address tie-breakers.
- `--roce-switch-only` restricts routing to all-rank non-LLDP subnets (on 2 ranks, excluding
  cables only when LLDP identifies them); peers follow rank zero for distribution and abort
  on disagreement during transport connect.
- `Connect RoCE transport` logs local rail devices and an inferred `direct` marker per peer
  based on subnet/LLDP evidence, not verified reachability.

### RoCE devices and traffic class

A host's `[roce]` configuration section restricts which RDMA devices its ranks use and sets the
IP traffic class of their queue pairs:

```toml
[roce]
devices = ["rocep1s0f1", "roceP2p1s0f1"]
traffic_class = 106
```

- **`devices`:** at most four RDMA device names; absent, every device whose port is active and
  holds a RoCEv2 IPv4 GID is eligible. A listed device that does not exist, whose port is not
  active, or that has no RoCEv2 IPv4 GID stops startup with an error naming it. List devices
  when an active port must not carry model collectives, such as a port cabled to a separate
  best-effort network for bulk file transfers: when every rank holds an address there, the
  planner treats it like the RoCE switch's subnets and can place one rail of every peer on it.
- **`traffic_class`:** the IP traffic class byte of every packet the queue pairs send (DSCP in
  the upper six bits, ECN in the lower two); absent, 0 (best effort). A switch carrying RoCE
  losslessly on one priority needs the class mapped to it, for example 106 for DSCP 26 with an
  ECN-capable transport. Flare does not configure DSCP mapping, PFC, or ECN.
- **Per host:** device names belong to the host and ranks exchange only the selected endpoints,
  so every rank plans over the same restricted lists. Neither `--hosts` nor Orbit forwards the
  section; each rank's `flare run` reads its own host's file. Ranks exchange traffic classes
  during `Connect RoCE transport` and stop, naming the rank, when they differ, since mismatched
  ranks would carry each link's two directions in different switch priorities. The startup
  line reports a nonzero class, e.g. `2 rails per peer, traffic class 106: rank 1 ...`.
- **Distribution and preparation:** the same devices carry core distribution and Orbit
  prestaging (an agent reads the section at start; restart it after a change). Ignition
  preparation opens only the listed devices for RoCEnante collectives and checkpoint and export
  transfers; when the section sets `traffic_class`, preparation passes it explicitly to
  `ignition.components.roce.AllReduce` (and sets `B12X_ROCE_TRAFFIC_CLASS` in the process
  environment for legacy b12x consumers). A core does not record the fabric it was prepared
  on, so changing the section needs no re-export. [`flare doctor`](cli-design.md#54-flare-doctor)
  reports the selected devices, the active devices the section excludes, and the class.

## Manual and agent-assisted serving

Start manual ranks with identical serving options (`--roce-ring` or `--roce-chain` and
`--transfer-streams 1..64`, default `8`, on rank zero, which propagates routing mode):

```sh
flare run /data/model.safetensors --rank 0 --rendezvous ZERO_HOST:29800  # rank zero
flare run --rank R --rendezvous ZERO_HOST:29800                          # each peer R
```

Peers pull only their required sparse byte ranges into `--core-cache PATH` (aliases
`--model-cache`, `--package-cache`; defaults to `[paths].core_cache`, `~/.cache/flare/cores`,
or existing `~/.cache/flare/packages`), verify signatures and publisher trust independently,
and reuse verified entries. `--stage-only` on rank zero distributes and verifies files, then
exits all ranks before GPU loading.

With paired peer agents, `flare run CORE --hosts PEER1,PEER2,...` runs rank zero locally and
starts ordered peers using each agent's installed executable (default rendezvous toward the
first peer on TCP 29800; local rank zero owns process lifetime and forwards peer output). See
[agent setup and pairing](orbit.md#agent-setup-and-pairing) and [Orbit](orbit.md) for agent
installation, pairing, cluster setup, persistent groups, detached launches, and updates.

### Prestaged cores

When external tooling or shared storage supplies each rank's files, pass `--prestaged` and
the local core path or directory on every rank:

```sh
flare run /data/rank-0/model.safetensors --rank 0 --rendezvous ZERO_HOST:29800 --prestaged
flare run /data/rank-1/model.safetensors --rank 1 --rendezvous ZERO_HOST:29800 --prestaged
```

Each rank needs the same signed catalog, matching `--tensor-parallel N` for multi-deployment
cores, and its required payloads; rank zero opens only its own payloads. Every rank verifies
local signatures and publisher trust, peers verify envelope, model, deployment size, and
export identity against rank zero, and `--verify-weights` applies normally. Missing files
fail startup without transferring; Hugging Face repositories and `--hosts` are rejected with
`--prestaged`. Adding `--stage-only` on rank zero checks prestaged files and exits all ranks
before GPU loading.

For concurrent local verification, start the prestaged ranks together. A peer can verify
its local files before joining rank zero when it has an explicit deployment ID, one
tensor-parallel size, both explicit publisher approval arguments, and `--verify-weights`.
Local verification counts against the 30-minute rendezvous deadline. A peer that
starts late can miss rank zero's deadline while verifying its files. All other peers
wait for the plan, including peers with a trusted publisher that omit the approval flags.

A peer that verifies early saves the approval to its trust store only after matching
the plan and signed core identity. A failed join or rejected plan leaves no new
approval. The peer still needs rank zero's permission to serve.

## Core sources

Orbit accepts `ORG/NAME[@REVISION]`, a controller-local path, or `NODE:/absolute/path` (see
[Orbit](orbit.md#launching-lifecycle-and-groups) and [core caching](orbit.md#core-caching)).
`flare download` downloads onto a host and prints its model-cache directory; `flare inspect
PRIMARY --plain` shows rank count and hardware contract.

| Artifact | Preparation rank zero / source host | Peer host |
| --- | --- | --- |
| Source checkpoint | Complete checkpoint in hub cache or local directory | Pulls only tensor byte ranges needed by its loader |
| Export data | Collects rank manifests and pulls missing payload files | Prepares and retains its rank's payload blobs locally |
| Serving core | Complete core on serving rank zero | Required rank slices and shared payloads (sparse files) |
| Serving executable | Installed agent binary by default | Installed agent binary by default |

Directory cores hardlink companion payloads to content-addressed objects (no size split
threshold); `ignition convert --form packed` writes one standalone file. Hardlinking
requires export output and `[paths] core_cache` on the same filesystem (see
[core snapshots](cli-design.md#core-snapshots)); `--no-weights` requires matching cached
payloads.

## Prepare the core

Multi-host preparation runs `ignition export` on rank zero and `ignition join` on the peers.
Operators can start these processes directly or use paired Orbit agents as described below.
This repository provides the recipe-free `ignition-core` entry point (`pyproject.toml`);
official model recipes, supported rank counts, and the recipe-bundled `ignition` CLI live in
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).
Every host must run matching Flare, Ignition, and FlashInfer sources
(`flashinfer-python` tracks `local-inference-lab/flashinfer` `main` in
`pyproject.toml` `[tool.uv.sources]`); source-identity mismatches fail admission.

`HostRendezvous` ([`ignition/preparation/host_ranks.py`](../ignition/preparation/host_ranks.py))
admits 2 through 16 ranks (`2..=16`); `--rendezvous` and `ignition join` require `IPv4:PORT`.
Preparation can run directly on each host (below) or through paired Orbit agents via
`flare orbit prepare` (which generates and distributes an ephemeral 32-byte `0600` token per
run and overrides `[preparation] checkpoint_token_file` automatically via
`--checkpoint-token-file`; see [Orbit](orbit.md)). For direct runs, provision identical
`[preparation] checkpoint_token_file` contents (default `~/.config/flare/agent.token`, mode
`0600`, at least 32 random bytes, separate from Orbit keys) on every host for unencrypted
HMAC frame authentication:

```sh
.venv/bin/ignition export RECIPE --ranks 4 --rendezvous 10.200.0.12:29630 --gpus 0 [--tp 3,4] [--roce-ring | --roce-chain]
.venv/bin/ignition join 10.200.0.12:29630 --rank R --ranks 4   # run for each peer R = 1..3
```

When `--tp` names multiple tensor-parallel sizes (for example `--tp 3,4 --ranks 4`,
or through `flare orbit prepare RECIPE --cluster NAME -- --tp 3,4`), rank zero requires the
checkpoint to be cached locally, opens a
`HostSessionRendezvous`, validates every planned deployment against the joined cluster
GPUs up front, and runs each child size sequentially in fresh child processes on ranks
`0..tp-1` while idle ranks remain connected without initializing CUDA. Peers stage LCM
atoms in a peer-local temporary directory under `export_staging` (falling back to
`core_cache` when `export_staging` is unset), transfer only atoms
absent from rank zero's coordinator atom store over the authenticated fabric channels,
and release their staging directory after transfer; rank zero then assembles the child
cores into one signed multi-deployment core sharing canonical LCM weights and Engram
shards.

Key preparation constraints:

- **Admission environment:** Rank zero sends the recipe's non-cache `B12X_*`
  `b12x_environment` settings during admission; each peer applies them with its local
  `kernel_cache` before importing preparation libraries.
- **Warmup timeout widening:** RoCEnante collectives time out after ~20 seconds during
  serving and captured graphs; preparation widens this wait to ~10 minutes during
  compiled-forward warmup alone to tolerate first-use Triton compilation skew across ranks.
- **Fabric TCP checkpoint and export transport:** Each rank starts one native helper on CX7
  interfaces (using Flare from `PATH` or `flare-cli/target/release/flare`, 1..64 streams via
  `--transfer-streams`, default 8). Prefetch retains at most one 4 MiB payload per stream;
  peers pass one reusable 4 MiB `memfd` file descriptor to the native weight loader without
  writing checkpoint weights to peer disk. Keep source files unchanged during loading. Export
  reuses those authenticated channels to return missing payloads concurrently in bounded
  4 MiB frames, hashes before atomic publication, aborts sibling streams on error, and shares
  a lock between publication and temporary hardlink removal so concurrent cache verification
  observes a stable inode.
- **Cross-host forward cache keys:** `ForwardCache` keys compiled forwards on
  execution-relevant `B12X_*` settings and excludes host-local cache directories, worker
  counts, RDMA device and traffic class selectors, and logging flags so distinct hosts share identical relative keys
  (see [tensor-parallel compilation](preparation-development.md#tensor-parallel-compilation)).

## RoCE ring and chain transport

`--roce-ring` (cyclic rank order `0, 1, ..., N - 1, 0`) and `--roce-chain` (open-ended
`0 - 1 - ... - (N - 1)`, where any contiguous slice of a cabled ring runs as a chain) are
mutually exclusive, and ranks reject shape mismatches before route planning:

- **Default hardware hairpin (`Shape::HairpinRing` / `Shape::HairpinChain`, `2..=4` ranks):**
  Every rank opens direct RC queue pairs to every peer (`relays() == false`, zero CPU relay
  mailboxes), relying on ConnectX-7 NIC-level hardware hairpin (`tc flower skip_sw` `in_hw`)
  on intermediate hosts to forward non-neighbor RoCEv2 UDP/4791 packets directly in hardware.
  `flare run` and `flare orbit run` also accept explicit `--roce-hairpin` (mutually exclusive
  with `--roce-proxy`) so Orbit agents fail fast against pre-hairpin executables.
- **Host CPU proxy relay (`--roce-ring --roce-proxy` / `--roce-chain --roce-proxy`,
  `Shape::Ring` / `Shape::Chain`, `2..=16` ranks):** Connects neighboring queue pairs only
  (even on a switch) and forwards non-neighbor transfers on host CPUs—following the shorter
  cycle path in ring mode (equal-length ties toward increasing rank modulo `N`; two ranks
  have one neighbor, three or more have two) or along the single chain path (end ranks relay
  nothing). Bulk TCP core distribution (`flare-cli/src/fabric.rs`) retains neighbor-relayed
  paths in both modes so NIC hairpin rules need only offload RoCEv2.

Routing covers RoCEnante one-shot reductions, two-shot reductions, and variable-length
gathers: GPU programs own collective arithmetic while the native proxy owns routing,
relay/pacing, and RDMA progress. Cores recording proxy ABI 9, 10, 11, 14, or 15 whose
captured graphs use mesh-compatible collectives (`KIND_ONESHOT`, `KIND_PIPE_*`,
`KIND_VARLEN`) run on mesh, hardware hairpin, or `--roce-proxy` without re-export. Cores
prepared with `ignition export --roce-ring` whose captured graphs emit closed-ring 1-hop ops
(`KIND_RING2_STEP1/2`, `KIND_RING_RS/AG/RSAG`) require `--roce-proxy` (`Shape::Ring`, where
`helios/src/execution/roce_proxy/` runs in closed-ring mode); Helios rejects them under
non-`Shape::Ring` shapes before replay. Preparation on physical ring/chain cables still
needs `--roce-ring` or `--roce-chain` during warmup and capture.

### Hardware-hairpin pacing and host setup

- **Pacing and rank cap:** `plan_shape_routes` caps hardware hairpin at `2..=4` ranks
  (`5..=16` requires `--roce-proxy`). Startup marks non-neighbor peers lacking direct/switched
  end-to-end rails via `roce_set_hairpin_peers` (`hairpin_transit[peer] == true`; switched
  end-to-end peers stay unpaced). Inline start-of-op credits (4-byte on ABIs 9–14, 8-byte on
  ABI 15) and small `KIND_ONESHOT` writes whose aggregate per-egress-HCA multi-hop footprint
  stays within the `128 KiB` budget run unpaced. Over-budget `KIND_ONESHOT` (`post_op`),
  pipelined (`run_pipe_op`), and variable-length (`run_varlen_op`) collectives post unpaced
  peers first, then interleave hairpin-transit writes across rails in `<= 64 KiB` signaled
  segments capped at `128 KiB` in flight per egress HCA across all multi-hop peers and lanes
  (with an inline `seq` flag on each rail's final segment: 4 bytes on ABIs 9–14, 8 bytes on
  ABI 15), targeting intermediate ConnectX-7 hairpin RQ occupancy below the `512 KiB` hairpin RQ
  SRAM budget on `mode legacy` with Global Pause (see Qualification below for hardware
  coverage of over-budget `KIND_ONESHOT` and multi-peer per-HCA pacing).
- **Ring diagonal and chain rails:** In `Shape::HairpinRing`, two-rail equal-length diagonals
  (`0 <-> 2`, `1 <-> 3` on 4 ranks) split Rail 0 clockwise and Rail 1 counter-clockwise with
  disjoint HCAs, PCIe links, and physical ports at both ends. In `Shape::HairpinChain`,
  non-neighbor pairs route along the single chain path (`right_out -> left_out`) with disjoint
  rails.
- **Host setup (`scripts/setup_cx7_hairpin_ring.sh`):** Flare never modifies eswitch mode,
  `tc` rules, routes, or ARP tables. Use `scripts/setup_cx7_hairpin_ring.sh` (dry-run by
  default; `--apply` deletes prior hairpin priorities down to `refcnt = 0` before re-adding
  so port bounces cannot leave stale `mlx5e_hairpin_entry` SQ pins; `--verify`; `--teardown`).
  Keep dual-PF ConnectX-7 ports in `devlink dev eswitch mode legacy` with factory IEEE 802.3x
  Global Pause (never `mode switchdev`, where cross-PF `mirred` offload fails and RDMA shifts
  off port 1). Because `mode legacy` RDMA RX steering intercepts standard `0x0800` UDP/4791
  transit frames into `rx_icrc_encapsulated`, bypassing it requires pairing an out-of-band
  sending-host TX Ethertype tagger (rewriting multi-hop transit destinations only to e.g.
  `0x88b5`/`0x88b8`, leaving 1-hop peers `0x0800`) with `--transit-ethertype 0x88b5` on
  intermediate hosts. Before serving, verify `in_hw` in `tc -s filter show dev <if> ingress
  pref 100`, 2-hop `ib_write_lat -d <local_hca> -x 3 -F --report_gbits <remote_mgmt_ip>`
  (pass management IP for the TCP handshake since hairpin forwards UDP/4791 only), and zero
  drops on `rx_discards_phy`, `rx_out_of_buffer`, `packet_seq_err`, and `roce_adp_retrans`.

### CPU-proxy relay memory, ordering, and ABI invariants

- **Startup relay region (`--roce-proxy` only):** Allocates registered host memory at startup
  sized at ~2.008 MiB per rank (~8.03 MiB at 4 ranks, ~32.13 MiB at 16 ranks), separate from
  captured graph storage and the core's collective region, holding 16 relay mailboxes,
  acknowledgment words, and outgoing descriptors per origin rank across 2 rails (64 KiB max
  relay packet). Hardware-hairpin modes allocate no CPU relay mailboxes.
- **Ordering and NIC-vs-GPU semantics:** Each hop writes payload and descriptor before
  publishing the packet serial; the final hop orders payload writes before the destination
  readiness flag and awaits send completion before acking upstream. Relay acknowledgments
  protect NIC-read send buffers only and never imply destination GPU consumption (GPUs
  synchronize via collective readiness flags and sequences).
- **Per-origin credit isolation:** Each origin holds 16 independent mailbox credits per rail
  so one stalled origin cannot block others. While waiting for credits or completions,
  proxies keep progressing incoming relay packets monotonically toward destinations.
- **Two-shot send-buffer release:** After posting all-gather writes, the proxy waits for its
  own sends to complete before publishing `pipe_done`; the GPU kernel awaits `pipe_done`
  before advancing the epoch that allows overwriting `pipe_send`. Receiving all peer outputs
  alone does not release `pipe_send`.
- **Proxy ABI and single Rust implementation:** Helios implements both proxy ABI 15
  (64-bit collective sequences over an 8 KiB control page with 8-byte inline RDMA flags and
  credits) and proxy ABI 14 (32-bit collective sequences over a 4 KiB control page with
  4-byte inline RDMA flags and credits) directly in Rust
  ([`helios/src/execution/roce_proxy/`](../helios/src/execution/roce_proxy/)), dynamically
  loading `libibverbs.so.1` via `dlopen`/`dlvsym` (`IBVERBS_1.1`) without a C build step.
  Serving connects 4 queue-pair lanes per rail (`PROXY_LANES = 4`), disables all-gather
  relay, tags queue-pair rendezvous records with the active wire ABI (`14` for cores
  recording ABI 9, 10, 11, or 14; `15` for cores recording ABI 15) so every rank verifies
  matching flag width before connecting, and rejects all other ABI versions (including 12,
  13, and versions above 15) before replay. `flare_heliopause` exposes the same Rust
  `RoceProxy` and ABI 15 layout constants directly to `ignition.components.roce` for
  preparation (`tests/preparation/test_roce_proxy_parity.py`).

### Protocol model and runtime checks

FlashInfer retains the historical formal RoCEnante protocol models under
`tests/experimental/b12x/comm/formal` in
[`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer)
(`main`). They check GPU staging, proxy
posting, NIC reads, completions, and relay acknowledgments under finite configurations and
explicit progress assumptions; they do not establish CPU/GPU/NIC coherence, unbounded
sequences, fault recovery, or full-model serving correctness.

Helios enforces three runtime safety boundaries around the proxy:

1. **Pre-replay validation:** Validates proxy ABI, collective region layout, and routing
   tables; rank zero waits until all ranks connect.
2. **Running and post-frame health and poisoning:** Polls CPU proxy liveness while a frame
   is in flight so proxy failure poisons the executor immediately without waiting for GPU kernel
   timeouts, and checks full transport and GPU control-page health after CUDA frame completion
   before publishing completion records; proxy or GPU control errors poison the executor, and
   kernel timeouts fail the step.
3. **Shutdown ordering:** Drains replay streams while retaining transport and core, stops the
   proxy and destroys queue pairs before releasing memory registrations and core storage, and
   retains those owners until process exit when drain is unconfirmed.

On cores with 64-bit collective sequence numbers (proxy ABI 15, 8 KiB control page), each
collective sequence runs within `1..=2^63 - 1` (`9,223,372,036,854,775,807`; zero is reserved
for uninitialized ready words and the healthy error sentinel). Between-frame rollover is
disabled for ABI 15 cores; sequence exhaustion past `2^63 - 1` fails before posting with
`RoCE sequence space exhausted`.

On cores with 32-bit collective sequence numbers (proxy ABIs 9, 10, 11, and 14, 4 KiB control
page), each collective generation runs within `1..=2,147,483,647` across mesh, ring, and chain
modes (zero is reserved for uninitialized ready words and the healthy error sentinel). To
prevent sequence exhaustion during long-running serving, Helios triggers an automatic
coordinated between-frame rollover once rank zero's control sequence reaches `2^30`
(`1,073,741,824`, leaving over one billion collectives of headroom):

- Rank zero stops submitting additional frames until the 1–2 in-flight frames complete.
- Once all ranks are idle, rank zero broadcasts `PAUSE_ROCE` (`20`); every rank synchronizes its
  model CUDA stream, stops its RoCE proxy thread, posts 0-byte signaled flushes for any
  unsignaled batched two-step ring writes, drains all RDMA completions and CPU ring relay
  mailboxes, verifies no errors or unprocessed doorbells remain, and replies `PAUSED_ROCE` (`21`).
- After global quiesce, rank zero broadcasts `RESET_ROCE` (`22`); every rank zeroes its device
  counters buffer (`epoch`, `poison`, and arrival counters), zeroes host control and flag slices
  while preserving queue pairs, memory registrations, routes, and CPU ring mailbox state, resets
  proxy sequence tracking to zero, restarts the proxy thread, and replies `RESUMED_ROCE` (`23`).
- Rollover failures fail closed and poison the coordinator; sequence exhaustion past
  `2,147,483,647` fails before posting with `RoCE sequence space exhausted`.

Run native ABI, relay, hairpin-pacing, rollover, preflight, and control-error tests without an
RDMA device, CUDA context, or C compiler:

```sh
cargo test --locked --release --manifest-path helios/Cargo.toml --features roce,runtime-core --lib execution::roce
```

### Validation and limits

Exercise CX7 discovery, authenticated 1 GiB checkpoint reads, 256 MiB reverse export
transfers, and helper teardown without Orbit (run ranks `0..3` across hosts; omit `--ring` on
a switch or use `--ranks 2`):

```sh
.venv/bin/python -m tests.preparation.validate_checkpoint_fabric \
  --rank 0 --ranks 4 --ring --rendezvous ZERO_HOST:29631 \
  --streams 8 --mib 1024 --token-file ~/.config/flare/agent.token
```

Exercise the native RDMA proxy without a CUDA context using FlashInfer's
standalone validator (run ranks `0..3` with matching `--hca-names` and
`--gid-index`; add `--mesh` for direct or `--ring-open` for chain):

```sh
python3 tests/experimental/b12x/comm/validate_roce_ring_native.py \
  --rank 0 --world-size 4 --rendezvous ZERO_HOST:29783 \
  --iterations 120 --skew-rank 2
```

**Qualification:** Qualified on four DGX Sparks cabled as a physical ring:
Qwen3.8-Flash TP4 (`--roce-ring --roce-proxy` on the pure-Rust `roce_proxy`,
covering preparation via `ignition.components.roce` and
`flare_heliopause.RoceProxy`, export, fabric TCP checkpoint/export transfer,
signed-core verification, native `flare run` serving including concurrent
completions, and coordinated shutdown; plus direct 4-host ConnectX-7 RDMA
collective verification across `KIND_ONESHOT`, fused addends, `KIND_RING2`,
`KIND_PIPE_RS`/`AG`, `KIND_RING_RS`/`AG`, `KIND_VARLEN`, and CUDA graph
replay), GLM-5.3 Flash TP4 (`--roce-ring --roce-proxy`, covering preparation,
export, native serving, fabric TCP checkpoint/export transfer, signed-core
verification, and coordinated shutdown), and Qwen3.8-27B-NVFP4 /
DeepSeek-V4.1-Flash TP4 (default `--roce-ring` ConnectX-7 hardware hairpin
with `128 KiB` multi-hop pacing in `mode legacy` using an out-of-band
multi-hop TX Ethertype tagger and Global Pause, zero intermediate
`rx_out_of_buffer` or RDMA errors); and on two DGX Sparks (GB10 + ConnectX-7
RoCEv2): dual-ABI serving of both exported legacy ABI 14 TP2 collective cores
(including eight consecutive coordinated between-frame sequence rollovers using
a temporary threshold-10 qualification build, plus 105 collectives with zero
spurious rollovers on the unmodified `1 << 30` threshold; the `2^30` count
itself was not crossed on live hardware) and newly exported ABI 15 64-bit
sequence TP2 collective cores (zero rollovers) across one-shot BF16, 4 MiB
pipelined two-shot BF16, and one-shot FP32 (bit-exact on every frame), plus
`ignition.components.roce` ABI 15 over `flare_heliopause.RoceProxy` across all
collective kinds in mesh and ring modes and 64-bit sequence boundary graph
replay crossing `INT32_MAX`, `UINT32_MAX`, and failing cleanly at
`INT64_MAX + 1`. Not qualified: other recipes, other rank counts, live physical
`--roce-chain` (`Shape::HairpinChain` is covered by route-planning unit tests),
3+/4-node hardware runs of per-egress-HCA multi-peer pacing, over-budget
`KIND_ONESHOT` hairpin pacing, multi-hop ring/relay sequence rollover, and
3+/4-node multi-hop ABI 15 ring/relay collectives (covered by the Rust
mock-fabric, transport, and coordinator unit suites in
`helios/src/execution/roce_proxy/tests.rs`, `helios/src/execution/roce.rs`,
`helios/src/execution/parallel/tests.rs`, and
`helios/src/runtime_core/model.rs`; 2-host TP2 runs have zero hairpin transit
hops), ConnectX-7 `mode legacy` hardware-hairpin runs and GLM-5.3 Flash TP4
runs on the pure-Rust `roce_proxy`, and x86_64 RDMA hardware. Neighbor-failure recovery is
unsupported; stop and restart all ranks together.

| Symptom | Check |
| --- | --- |
| `core RoCE kernels use proxy ABI ...` | Align preparation build (`ignition/components/roce`) and serving build; runtime loads ABI 9, 10, 11, 14, or 15. |
| `RoCE endpoint record has no PCIe link field` | Run matching builds with the same route planner on every rank. |
| `selected RoCE device NAME ...` | The host's `[roce] devices` names a device that does not exist, whose port is not active, or that has no RoCEv2 IPv4 GID; compare with `flare doctor`. |
| `rank R selected RoCE transport shape ... traffic-class N ...` | Set the same `[roce] traffic_class` on every host. |
| `RoCE rails have a link to rank ...` or missing GID | Check active ports, IPv4 RoCEv2 GIDs, rank order, and neighbor subnets (link-local needs LLDP; switches need configured subnets). |
| `rank R selected RoCE transport shape ...` or `rank zero did not select --roce-ring` | Pass `--roce-ring` or `--roce-chain` on rank zero with matching builds. |
| Preparation auth failed or source changed | Use identical `checkpoint_token_file` contents (mode `0600`) and keep source files immutable during load. |
| Proxy error, timeout, rollover failure, or `RoCE sequence space exhausted` | Stop all ranks, inspect the originating rank's log, and restart cleanly. |
