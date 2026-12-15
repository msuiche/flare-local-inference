# Orbit

Orbit pairs a controller (`flare orbit`) with host agents (`flare agent`), places prepared
model cores on their GPUs, stages core files, and supervises serving groups. Native serving
ranks distribute peer shards over ConnectX-7 (CX7) interfaces. The controller needs no model
GPU, may use a different CPU architecture from serving hosts, and never proxies HTTP. Orbit
is implemented on Unix only; Windows builds reject Orbit commands.

Every host in an Orbit group, including rank zero, runs its rank under its agent while
retaining the rendezvous, capacity agreement, and RoCEnante transport in
[multi-host serving](multi-host.md). See [CLI design](cli-design.md) and
[`flare-cli/src/cli.rs`](../flare-cli/src/cli.rs) for `flare agent` and `flare orbit`
subcommand syntax. Manual `flare run --rank`, agent-assisted `flare run --hosts`, and
multi-host preparation (`ignition export` / `ignition join`, using
`[preparation] checkpoint_token_file` per [multi-host preparation](multi-host.md#prepare-the-core))
require no Orbit clusters or saved groups.

## Roles and identities

Identities are Ed25519 key pairs whose fingerprints are lowercase hex SHA-256 digests of the
public key, matching [production signing](signing.md). Every authorization check compares
the Ed25519 key that authenticated the session:

| Artifact | Path | Role |
| --- | --- | --- |
| Node key | `~/.config/flare/agent/node.key` (mode `0600`) | Authenticates `flare agent`; created by `agent install` or first start |
| Authorized controllers | `~/.config/flare/agent/controllers.toml` | Signed controller-set record updated by pairing and `controllers` |
| Join code digest | `~/.config/flare/agent/join-code` | SHA-256 of 24-hour single-use pairing code from `agent install` |
| Controller key | `~/.config/flare/orbit/controller.key` (mode `0600`) | Signs grants and controller sets; created on first `orbit`, `agent pair`, or `run --hosts` |
| Orbit file | `~/.config/flare/orbit.toml` | Signed `[controllers]`, `[[node]]`, `[cluster.<name>]`, saved `[[group]]` ([`store.rs`](../flare-cli/src/orbit/store.rs)) |

Node names default to hostnames recorded at pairing; host renames preserve keys and orbit
records. Serving ranks (`flare run`) carry no identity beyond their host and launch grant.

## Agent setup and pairing

Run `flare agent install [--join-code CODE] [--accept-first] [--listen ADDR] [--core-cache PATH]`
on each serving host as the account owning model files. The installer copies the invoking
executable to `~/.local/lib/flare-agent/flare`, installs and restarts the `flare-agent`
systemd user unit (default listener `0.0.0.0:29900`), requests `loginctl enable-linger`, and
prints the node name, fingerprint, and pairing code.

Pairing authorizes a controller on an unpaired node and records the node in `orbit.toml`:

- **Join code (default):** `agent install` generates 20 random bytes (eight 4-char base32
  groups) and keeps its SHA-256 digest for 24 hours or one pairing (`--join-code CODE` shares
  one code across hosts). `flare orbit pair HOST... --code CODE` sends
  `HMAC-SHA256(key, "controller" || handshake_hash)` in `PAIR`; the node replies with
  `HMAC-SHA256(key, "node" || handshake_hash)` in `OK`, binding proofs to session static keys
  so on-path relays cannot impersonate either side.
- **Accept first:** `agent install --accept-first` authorizes the first connecting controller
  without a code on trusted networks; it is never default and never clears existing pairings.
- **Delegation:** An authorized controller adds another via `flare orbit controllers add NAME PUBLIC_KEY`.

`flare agent pair HOST... [--code CODE]` shares the node registry and controller key with
Orbit for `flare run --hosts` (`--agents-file` and `--controller-key` override defaults).
Compare printed fingerprints with host output before trusting a node. APT upgrades replace
`/usr/bin/flare` only; to upgrade a resident agent and its default serving binary, stop
running groups and re-run `flare agent install` (re-passing custom `--listen` or
`--core-cache`), preserving node keys, authorized controllers, and caches.

## Controller set

Nodes store one signed controller-set record: a monotonic `revision`, a non-empty list of
controller public keys (at least one must remain), and an Ed25519 signature by a key in the
preceding stored revision (pairing writes revision 1; `controllers add`/`remove` writes
`N + 1`). Updates apply only when the revision strictly exceeds the stored revision and
verifies against the stored list.

Revocation propagates lazily: `HELLO` advertises the sender's revision, and any controller
with a higher revision sends `CONTROLLERS` on connect. Once applied, removed keys are
rejected; unreachable nodes trust their stored set until contacted by a remaining controller.
Orbit files are per-controller: distribute public records and saved groups without copying
private keys. Any authorized controller holds agent-user execution authority on every paired
node; protect `controller.key` like a signing key ([production signing](signing.md)).

## Placement

Candidate-list precedence differs by command: `orbit run` uses `--nodes`, then explicit
`--cluster`, then a saved group's `nodes`, then all paired nodes answering `STATUS` (never
implicitly choosing a sole named cluster); `status`, `ls`, `cores`, `dashboard`, `attach`,
and `stop` default to the sole configured cluster when `--cluster` is omitted; `push`
requires `--to`; `rm` queries every paired node.

The planner ([`flare-cli/src/orbit/plan.rs`](../flare-cli/src/orbit/plan.rs)) matches the
core's signed index against live `STATUS` replies (verifying remembered third-party
publishers from `trust.toml` and preserving host-RAM, unified-DRAM, and `--pool-vram`
exclusions through `plan_resolved_core`):

1. Candidate GPUs must match the core's signed platform hardware revision (falling back to
   compute capability only for cores without a device identity), be unheld, and have free
   memory covering the rank's recorded device bytes plus the core's serving reserve.
2. Multi-host cores take one GPU per node across `N` nodes; single-host tensor-parallel cores
   take `N` free GPUs on one node (most adjacent indices, lowest on ties, or exact `--gpus`).
3. With an explicit candidate list (`--nodes`, `--cluster`, or saved `nodes`), list order
   constrains rank order: rank `r` takes the earliest eligible node after rank `r - 1`.
   Without a list, rank zero prefers a node holding the verified complete core or named by
   `NODE:PATH`, peers prefer verified rank caches, ties break by free memory then node name,
   and backtracking reassigns earlier ranks so placement fails only when no assignment exists.
   Within a node, a rank takes the lowest-index eligible GPU.

Placement prints each member's node, GPU, and cache state before payload transfer, applies
explicit or saved memory limits (inheriting controller `[memory] reserve` when unset) and
integrated-GPU host reserves to both payload-format and legacy single-deployment cores, and
does not verify ring adjacency (ring routing follows selected rank order). For multi-deployment
cores when `--deployment` and `--tensor-parallel` are omitted, Orbit evaluates resident
deployments before offload, preferring an exact match to explicit multi-host node lists
(`--nodes`, `--cluster`, or saved `[[group]] nodes`, which take precedence and target multi-host
TP) or `--gpus` alone (which targets single-host TP) and wider fitting multi-host tensor-parallel
sizes before falling through to smaller deployments when fewer nodes are available. `--dry-run` stops here without launching or writing
saved groups.

## Launching, lifecycle, and groups

`CORE` accepts a Hugging Face repo `ORG/NAME[@REVISION]`, a controller-local primary file,
or `NODE:/absolute/path` on a paired node (symlinks to regular files are accepted; `STAT`
rejects missing or nonregular targets). Keep source files and symlinks intact through
transfer and serving.

- **Repository resolution:** `--revision` overrides `@REVISION`; otherwise Orbit infers the
  revision from candidate GPUs, refusing mixed hardware without narrower constraints.
  `--revision` selects the Hub branch without overriding platform matching. The first
  eligible candidate node acquires the core into its local model cache (`--filename`,
  `--offline`, `--tensor-parallel` travel; `--token-file` is read locally and sent encrypted;
  controller `[paths].hub_cache`, `--cache-dir`, and `--core-cache` are never sent). Repo
  resolution may download files even under `--dry-run`. When both sides negotiate
  `HELLO.download_progress`, the node streams advisory `DOWNLOAD_PROGRESS` frames
  (transferred/verified bytes, optional cumulative total, and advisory transport/model-cache
  free space that never rejects acquisition); downloads survive controller disconnect in the
  node's resumable transport cache.
- **Metadata, executable, and startup:** For `NODE:PATH`, the controller mirrors headers and
  the signed index via `GET` (256 MiB per-request cap), verifies signatures and publisher
  acceptance, and computes rank ranges (`runtime_core::rank_ranges`). Rank zero queries
  `STATUS` with `toward` set to the first peer for its rendezvous IP. Ranks default to each
  node's installed binary advertised in `HELLO.executable` (refused before payload transfer
  if omitted); `--executable PATH` uploads a node-compatible override cached by SHA-256
  ([core caching](#core-caching)). Rank zero receives `RUN` first and prints its HTTP URL
  (default `127.0.0.1` bind); startup and `--detach` do not establish `/health` readiness.
  Rank zero advertises non-loopback HTTP listeners over mDNS
  ([mDNS advertisement](api.md#mdns-advertisement)) unless `--no-advertise` is passed.

### Persistent and ephemeral groups

Ordinary `orbit run` launches are ephemeral. `--persistent --name NAME` writes the group
definition (core, `serving`, `rank_zero`, nodes, GPUs, ring/chain, `roce_hairpin`,
`transfer_streams`, publisher profiles, trust store, and executable override, with local
paths absolute) to `orbit.toml` after placement validation and before `RUN` so startup
failures can be retried (`roce_hairpin` defaults to `false` when absent in pre-existing
records so saved ring/chain groups retain CPU proxy relaying unless updated). An explicit
`--roce-ring` or `--roce-chain` replaces the saved topology; `--roce-proxy` or
`--roce-hairpin` can change only the relay mode on a saved topology. Saved `serving` and
`rank_zero` words precede CLI overrides, including `--kv-cache-extend off`; `--no-advertise` saved in
`rank_zero` stays sticky until removed from `orbit.toml`. When neither CLI nor saved group
specifies `--memory-limit`, `orbit run` inherits `[memory] reserve` from controller config at
launch without writing it into `serving` (explicit saved or CLI `--memory-limit` wins). Merged
saved serving options, CLI overrides (including `--deployment ID`), and any inherited
`[memory] reserve` normalize into the effective serving `LoadOptions` before pool deployment
selection and placement planning; when a grant carries a selected `deployment_id`, agents
verify that deployment and forward `--deployment ID` to child `flare run` on every rank,
replacing any stale `--deployment` argument in `grant.serving`. A running group with the same
name on candidates blocks duplicate launch.

`flare orbit rm NAME` deletes the saved definition and all retained runs with that name;
`flare orbit rm RUN_ID` deletes only that launch's history. Both require every paired node
reachable, refuse selected running ranks, keep cached cores, and require agent `REMOVE`
support.

### GPUs and groups

Agents own rank processes across controller disconnect, sleep, or crash. Ctrl-C in attached
`orbit run` stops the group; Ctrl-C in `orbit attach` detaches only. `orbit stop` sends
`STOP` (`SIGTERM`) to rank zero first and waits for `EXIT` so collectives drain; peers still
running 30 seconds after rank zero exits receive `STOP` (peers are not signaled during
drain). `orbit sleep [--cluster NAME] [--level 1|2] [--timeout SECS] [GROUP]` and
`orbit wake [--cluster NAME] [GROUP]` target rank zero of matching running groups over
authenticated `SLEEP` and `WAKE` frames (negotiated via `Hello.sleep` within protocol 7);
rank zero's agent forwards the request to rank zero's local HTTP `/v1/sleep` or `/v1/wake_up`
endpoint (using rank zero's configured bearer key when present), and rank zero coordinates
peer ranks over the serving rank channel. Because `flare-agent.service` sets no `KillMode`, systemd's default `control-group`
stops running ranks on service stop or restart (including `flare agent install`). Neither
failed ranks nor saved groups auto-restart after failure or reboot. Run history is held in
agent memory and lost on agent restart (including failed logs): successful runs expire after
5 minutes, capped at 16 successful runs per agent in launch order; running ranks and nonzero
exits are exempt, each rank retains ~64 KiB of output, and pruning leaves active `ATTACH`
streams intact.

Agents query GPUs via NVML without creating a CUDA context (index, UUID, name, `PLATFORMS`
revision or `sm{major}{minor}`, memory, `integrated` unified-memory flag, utilization,
memory-controller utilization, temperature, SM clock; unsupported fields report missing
rather than zero), falling back to `/proc/meminfo` (`MemTotal` / `MemAvailable`) on
integrated GPUs lacking NVML memory queries, and report cgroup-clamped host RAM
(`host_memory_total`, `host_memory_free`) in `STATUS`.
Grant members expose listed GPU UUIDs via `CUDA_VISIBLE_DEVICES` as contiguous local
ordinals, rejecting GPUs held by awake running groups or multi-host groups while permitting
single-host sleeping standby groups on overlapping GPUs; empty `gpus` claims the entire node
exclusively while awake. Before launching onto GPUs with a single-host sleeping standby or
forwarding `WAKE`, the agent refreshes overlapping sleeping groups' `/metrics?format=json`
state (failing closed to awake on scrape failure), rejects waking a group whose GPUs overlap
another awake or waking running group, and reserves exclusivity while `/v1/wake_up` is in
flight. Orbit rejects concurrent `WAKE` or `SLEEP` frames targeting a group whose `/v1/wake_up`
is already in flight. Orbit's `WAKE` conflict guard covers Orbit-mediated wakes only; `--wake-on-request`
wakes directly inside Helios without consulting Orbit, so operators sharing a GPU across Orbit
standbys should coordinate wakes externally (for example, through a router calling `/v1/sleep`
and `/v1/wake_up` or `flare orbit wake`). Single-host TP grants set `single_host: true` (one
PCIe process, no rendezvous); multi-host grants run one rank per node over RoCEnante. An agent
resolves rank zero's local HTTP base and metrics URLs from `--host`/`--port` falling back to
`[server]` in `config.toml` (via loopback for wildcard binds, failing launch if an explicit
`--config` or malformed `config.toml` cannot be loaded), reads GPUs every 1 second, scrapes
`/metrics?format=json` (recording live `sleep` state alongside `SLEEP`/`WAKE` frames), and
reports non-shareable GPU holders (`gpu.group`: awake running groups and multi-host groups,
including sleeping multi-host groups), sleeping groups (`gpu.sleeping_groups`), and per-group
`sleeping` / `sleep_level` in `STATUS` and `METRICS` (with `orbit status`, `orbit ls`, and
`orbit dashboard` applying rank zero's sleep state across every rank of a multi-host group).
`orbit dashboard` polls `METRICS` every 500 ms and displays estimated weight bandwidth
(verification steps/s times declared decode weight bytes), not a hardware counter.

## Core caching

Agents store uploaded executables in `~/.cache/flare/bin/flare-<digest-prefix>`, public
publisher profiles in `~/.cache/flare/publishers/`, and verified cores in the managed model
cache (`--core-cache`, then `[paths].core_cache`, then `~/.cache/flare/cores`: `models/<model-key>/<entry-id>/`,
`sources/` with `orbit:<dir>`, `<export>-complete`, `<export>-rank<R>`, and `staging/orbit/`).
Every launched rank receives `--core-cache` pointing at that root. Both `orbit push` and
serving bootstrap publish verified rank slices under `<export>-rank<R>` with `.verified` and
`.flare-verified.json` markers so later launches skip re-transfer; peer serving receivers also
reuse complete pre-staged entries (`<export>-complete` and envelope-matching entries in `models/`)
and verified `blobs/` companions directly through `helios/src/core/cache.rs` before fetching
missing files over CX7. Peers store sparse rank files (inspect with `du`); `NODE:PATH` sources
outside cache are read in place.

Running groups and active controller sessions hold `flock` leases on published entries.
Receiving cores never evicts published entries under `models/`; unleased abandoned
`staging/orbit/` directories reclaim on startup, after transfers, or via `flare models gc`
(use `flare models remove`/`gc` for published entries). Executable uploads evict only
unpinned files in `~/.cache/flare/bin/`. Flat rank directories directly under `<core-cache>/`
are not auto-migrated.

`flare orbit push CORE --to NODE,... [--rank RANK | --roce-ring | --roce-chain]` stages
cores without launching ranks or sending executables: without `--rank`, exact rank count `N`
for an `N`-rank multi-host core (preferring a deployment whose tensor-parallel size matches
`--to` when a multi-TP core is pushed without `--deployment` or `--tensor-parallel`) stages the
complete core on node 0 and peer rank slices in listed order, while any other node count (and
any single-host core) stages the complete core on every node. Passing `--rank RANK` overrides the target-count rule for any target list
(`--rank 0` stages the complete core; `--rank R` with `R > 0` stages only rank `R`'s payload
slice; `--rank` cannot be combined with `--roce-ring` or `--roce-chain`). Nodes already
holding the source outside cache are skipped. Before publication, Orbit and peer rank staging
deduplicate verified companion payloads into `blobs/`. `HAVE`'s optional `envelope_digest`,
`tensor_parallel`, and `deployment_id` fields enable canonical reuse within protocol 7 while
remaining backward-compatible with older agents.

## Transport, grants, and security

Agents listen on TCP 29900 using an encrypted, mutually authenticated session
([`flare-cli/src/orbit/session.rs`](../flare-cli/src/orbit/session.rs)) built on `ring`
(X25519, Ed25519, HKDF-SHA256, ChaCha20-Poly1305) with encrypted identities, SHA-256
transcript channel binding, 65535-byte max ciphertext records (65519 plaintext), multi-record
frames up to hundreds of GiB, and one encryption thread per connection. Unknown keys may only
`PAIR`. Frame tags live in [`flare-cli/src/orbit/mod.rs`](../flare-cli/src/orbit/mod.rs).

Controllers and agents must match exact protocol version `7`; `HELLO` negotiates optional
`executable`, `download_progress`, `roce_hairpin`, and `sparse_transfer` flags within version 7.
`sparse_transfer` advertises support for sparse byte ranges on digest-named primaries and shared
companions (older protocol-7 agents omitting it fall back to whole-file transfer during multi-host
staging and return an upgrade error on explicit `--rank` pushes that require sparse digest files). `roce_hairpin`
advertises that an agent reads `Grant.roce_hairpin`, passing `--roce-hairpin` for
hardware-hairpin ring/chain grants (so pre-hairpin `--executable` binaries fail fast rather
than silently running CPU relay) and `--roce-proxy` when `roce_hairpin == false`; both
`flare orbit run` and `flare run --hosts` reject `--roce-ring`/`--roce-chain` launches
against protocol-7 agents omitting `roce_hairpin`, while TCP-only `flare orbit push` does
not require it. In protocol 7, `FABRIC` returns each RoCE endpoint's PCIe link, MAC address,
and LLDP neighbors so Orbit plans fabric TCP links with the same route planner as RDMA rails.

### Core transfers through fabric interfaces

Rank-distributing `orbit push` and staging to rank zero from another group member use
discovered CX7 IPv4 interfaces (up to 2 reachable rails per connection); sources outside the
group transfer to rank zero over their paired management address on 1 stream. `--roce-ring`
and `--roce-chain` forward encrypted sessions along neighbor hops (shortest cycle path in
ring mode, ties toward increasing rank) one record at a time without storing non-local
shards; every hop binds its local fabric IP, verifies peer identity and signed endpoints,
and fails without management-network fallback. Receiving workers buffer at most 1 MiB of
file data beyond encrypted records, write disjoint offsets, and cancel siblings and remove
the partial file on error. Active transfers time out after 120 seconds without progress;
reused native serving source channels allow 30 minutes idle while receivers flush and verify.

`--transfer-streams N` accepts `1..64` parallel TCP streams per destination file across
available rails ([`flare-cli/src/orbit/controller.rs`](../flare-cli/src/orbit/controller.rs)),
defaulting to `8` for `orbit push` (`stage_only`) or when `orbit run` stages a multi-host
core from a non-rank-0 node. On `orbit run`, when the core is single-rank, controller-local,
or already on rank zero, the controller appends `--transfer-streams 1` to `grant.serving`
regardless of CLI or saved `transfer_streams` (see [TODO.txt](TODO.txt)).

### Grants and security boundaries

Grants ([`flare-cli/src/orbit/grant.rs`](../flare-cli/src/orbit/grant.rs)) serialize their
core descriptor under `"package"` for wire compatibility (`export`, `length`, `files`,
`source`, `envelope_digest`, `tensor_parallel`, `deployment_id`) alongside `single_host`,
`roce_chain`, and `roce_hairpin`, signed over exact JSON bytes. Grants expire 10 minutes after issue (bounding launch/transfer start, not running
groups). Controllers re-sign before each transfer phase and before `RUN`; on peer `TRANSFER`
`GRANT_EXPIRED`, the controller reconnects, re-pins binaries and staged files, and resumes
with a fresh grant only while held-file count strictly increases. `FETCH` and `FETCH_FABRIC`
serve bytes only to members of the presented grant.

`TRANSFER` and native serving verify signed indices before publication or GPU load
(`--verify-weights` also digests bytes at load); `PUT` checks filename hashes for
content-addressed blobs only and skips signed-resource verification. Compromised nodes cannot
pair nodes, issue grants, or advance controller sets. `flare orbit forget NODE` edits only
the local orbit file without revoking authorization or stopping ranks; `flare agent reset`
clears authorized controllers and pairing codes while keeping the node key, caches, and
running ranks. RDMA collectives and preparation TCP are unencrypted and require a trusted
fabric. Orbit does not configure RoCE interfaces, routes, or firewalls.

## Phase 2 workflows: discovery, fabric check, prepare, and apply

- **Agent discovery (`flare orbit discover`, `flare agent [--no-mdns]`):** When `flare agent`
  binds a non-loopback address (including its default `0.0.0.0:29900`), it multicasts
  `_flare-agent._tcp.local.` on the local link with live TXT fields (`v`, `fp`, `paired`,
  `gpu`, `rails`) unless `--no-mdns` is passed. `flare orbit discover [--timeout N]` browses
  LAN agents, and `flare orbit pair` verifies advertised fingerprints when resolving mDNS
  targets.
- **Fabric check (`flare orbit check`, `FABRIC_CHECK` frame 26):** Plans RoCE routes via
  the same shape and rail count as serving. Ring and chain default to hardware hairpinning
  (2 to 4 ranks); `--roce-proxy` selects CPU relaying (2 to 16 ranks). The check validates the
  proposed ring or listed chain order, then exercises direct IPv4 rails with authenticated
  TCP probes. NIC transit routes are planned but not TCP-probed. `--roce-ring --write`
  saves only the order, not the relay mode, after whole-shape planning and direct-rail checks
  succeed. Use the same topology and relay options when serving. TCP
  reachability does not qualify RDMA queue pairs or hardware forwarding (see [TODO.txt](TODO.txt)).
- **Agent-managed preparation (`flare orbit prepare`, `PREPARE` frame 27):** Verifies uniform
  `[preparation] checkout` source identity across ranks, distributes an ephemeral `0600`
  32-byte token passed via `--checkpoint-token-file`, streams bounded logs, and tears down
  process groups cleanly on cancellation. Full multi-node GPU TP4 export and serving
  qualification remains open (see [TODO.txt](TODO.txt)).
- **Declarative reconciliation (`flare orbit apply [--dry-run]`):** Matches running groups
  against saved `[[group]]` definitions using `GroupSpec::digest()` (`specs_match_for_digest`,
  `STATUS` `spec_digest` / `supports_spec_digest`), refuses mixed legacy fleets before
  stopping any group, keeps `--dry-run` strictly read-only (zero `DOWNLOAD` RPCs, trust-store
  writes, or `CONTROLLERS` sync), and collects start errors across all planned starts.
