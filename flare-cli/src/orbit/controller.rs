/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The controller side of orbit control: pairing nodes, distributing the controller set, and
//! launching, attaching to, and stopping serving groups. See docs/orbit.md.
//!
//! A launch verifies the core at the controller, where the operator accepts its publisher;
//! checks node capacity; signs a launch grant; deploys an explicit executable override; and
//! stages the complete source on rank zero when needed. RUN starts native serving ranks,
//! which distribute peer shards and establish their collective transport. The controller
//! prints each rank's output with a `[rank R name]` prefix.
//!
//! Stopping sends STOP to rank zero and waits for it to exit, so its coordinated shutdown drains
//! while every peer still participates in collectives. Peers still running 30 seconds after rank
//! zero exits receive STOP.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Read, Write};
use std::net::{IpAddr, SocketAddr};
use std::os::unix::fs::{DirBuilderExt, FileExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use flare_helios::core::progress::{self, Rate};
use flare_helios::runtime_core::{self, AuthorizedCore, MemoryLimit, Publisher};
use flare_helios::startup::StartupProgress;
use serde::Deserialize;
use serde_json::{Value, json};

use super::cache;
use super::grant::{Core, GRANT_EXPIRED, Grant, Member, Signed, Source};
#[cfg(test)]
use super::identity::Key;
use super::plan;
use super::session::{FRAME_LIMIT, Session};
use super::store::Orbit;
use super::store::{GroupSpec, Node};
use super::{Failure, frame, hex, now, random};

/// Rank zero's rendezvous port, on the address its host routes toward its peers.
pub const RENDEZVOUS_PORT: u16 = 29800;
/// How long a grant authorizes RUN after it is issued.
pub const GRANT_SECONDS: u64 = 600;
/// How long peers may keep running after rank zero exits before they receive STOP.
const PEER_GRACE: Duration = Duration::from_secs(30);
/// Maximum time `stop_group` waits for rank zero to drain before forcing peer shutdown.
const RANK_ZERO_STOP_TIMEOUT: Duration = Duration::from_secs(120);
/// An agent sends an empty LOG frame after 20 silent seconds, so an attachment silent for longer
/// has lost its node.
const ATTACH_TIMEOUT: Duration = Duration::from_secs(90);
/// The largest safetensors header Helios accepts in a core file.
const HEADER_LIMIT: u64 = 64 << 10;
const GIB: f64 = (1u64 << 30) as f64;

extern "C" fn interrupt(_: libc::c_int) {
    super::INTERRUPTED.store(true, Ordering::Relaxed);
}

/// Record SIGINT and SIGTERM in [`super::INTERRUPTED`] instead of terminating, so that waiting
/// loops can stop a group in order and blocking orbit locks abort cleanly.
fn catch_interrupts() {
    super::clear_interrupted();
    // SAFETY: the handler only stores to an atomic, which is async-signal-safe.
    unsafe {
        libc::signal(libc::SIGINT, interrupt as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, interrupt as *const () as libc::sighandler_t);
    }
}

fn interrupted() -> bool {
    super::take_interrupted()
}

/// What STATUS reports about a node.
#[derive(Clone, Debug, Deserialize)]
pub struct NodeStatus {
    pub fingerprint: String,
    pub free_bytes: u64,
    pub controllers_revision: u64,
    /// The group the node started most recently.
    pub group: Option<GroupStatus>,
    /// Every group the node runs or retains.
    #[serde(default)]
    pub groups: Vec<GroupStatus>,
    #[serde(default)]
    pub gpus: Vec<GpuStatus>,
    #[serde(default)]
    pub gpus_error: Option<String>,
    #[serde(default)]
    #[serde(alias = "packages")]
    pub cores: Vec<CoreStatus>,
    /// The local address the node routes toward the address a request named as `toward`.
    #[serde(default)]
    pub address_toward: Option<String>,
    /// Total host RAM in bytes (cgroup v2 clamped on Linux); absent on older agents.
    #[serde(default)]
    pub host_memory_total: Option<u64>,
    /// Available host RAM in bytes (cgroup v2 clamped on Linux); absent on older agents.
    #[serde(default)]
    pub host_memory_free: Option<u64>,
    /// True when the agent reports `spec_digest` / `world_size` on running groups.
    #[serde(default)]
    pub supports_spec_digest: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct GroupStatus {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub rank: usize,
    #[serde(default)]
    pub gpus: Vec<String>,
    pub running: bool,
    #[serde(default)]
    pub sleeping: bool,
    #[serde(default)]
    pub sleep_level: Option<u8>,
    pub exit: Option<i32>,
    pub uptime_seconds: u64,
    /// Canonical digest of the saved `[[group]]` definition that originated this launch.
    #[serde(default)]
    pub spec_digest: Option<String>,
    /// Controller public key hex that signed the RUN grant, when reported by the agent.
    #[serde(default)]
    pub owner: Option<String>,
    /// Expected total rank count of the launch, when reported by the agent.
    #[serde(default)]
    pub world_size: Option<usize>,
    /// Total attributable bytes of this rank across its assigned GPU(s), when reported by the agent.
    #[serde(default)]
    pub rank_bytes: Option<u64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct GpuStatus {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub revision: String,
    pub memory_total: u64,
    pub memory_free: u64,
    /// True for integrated unified-DRAM GPUs (such as GB10/Orin); absent on older agents.
    #[serde(default)]
    pub integrated: Option<bool>,
    /// The running awake group holding the GPU.
    pub group: Option<String>,
    /// Running sleeping standby groups assigned to this GPU.
    #[serde(default)]
    pub sleeping_groups: Vec<String>,
}

impl GpuStatus {
    /// True when the agent reported an integrated GPU, or when an older agent omitted the field
    /// on a known unified-memory SoC revision (`gb10`, `gb10b`, `ga10b`).
    pub fn is_integrated(&self) -> bool {
        self.integrated
            .unwrap_or_else(|| super::gpu::is_integrated_revision(&self.revision))
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct CoreStatus {
    pub name: String,
    pub files: Vec<CoreFileStatus>,
    pub verified: bool,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[allow(dead_code)]
pub struct CoreFileStatus {
    pub name: String,
    pub size: u64,
}

impl NodeStatus {
    pub fn running(&self) -> impl Iterator<Item = &GroupStatus> {
        self.groups.iter().filter(|g| g.running)
    }

    /// Raw host RAM snapshot reported by the agent, or zeroed when absent.
    pub fn host_ram(&self) -> runtime_core::MemorySnapshot {
        match (self.host_memory_free, self.host_memory_total) {
            (Some(free), Some(total)) if total > 0 => runtime_core::MemorySnapshot {
                free: free.min(total),
                total,
            },
            _ => runtime_core::MemorySnapshot::default(),
        }
    }
}

/// Options of `flare orbit run`.
pub struct RunOptions {
    /// The operator's name for the group, and the orbit file's `[[group]]` of that name when
    /// one exists; the cluster's name or the core's stem when absent.
    pub name: Option<String>,
    /// Save the effective launch configuration as a persistent named group.
    pub persistent: bool,
    /// Candidate nodes in rank order; empty leaves them to the cluster, the group, or the pool.
    pub nodes: Vec<String>,
    /// NVML indices of the GPUs each member uses on its node; empty lets placement pick.
    pub gpus: Vec<u32>,
    /// Print the placement and exit without starting anything.
    pub dry_run: bool,
    /// Serving options every rank loads with.
    pub serving: Vec<String>,
    /// `[memory] reserve` inherited from host configuration; applied at launch only when
    /// neither the saved group nor the command line specifies `--memory-limit`, and never
    /// persisted into a group's saved `serving` options.
    pub config_memory_limit: Option<MemoryLimit>,
    /// Options for rank zero alone: the HTTP bind and request handling.
    pub rank_zero: Vec<String>,
    pub roce_ring: bool,
    pub transfer_streams: Option<u8>,
    pub roce_chain: bool,
    pub roce_proxy: bool,
    /// An executable to upload; absent means each node uses its installed agent executable.
    pub executable: Option<PathBuf>,
    /// Return once every rank has started instead of following the group.
    pub detach: bool,
    /// Every rank verifies the core's stored data before loading.
    pub verify_weights: bool,
    /// Core verification and publisher acceptance settings, as `flare run` takes them.
    pub run_args: crate::cli::Run,
    /// Explicit saved-group digest forwarded by `flare orbit apply` so launched grants carry
    /// the exact reconciled `GroupSpec::digest()` without re-deriving after normalization.
    pub spec_digest_override: Option<String>,
}

/// The launch settings a grant carries.
#[derive(Clone, Debug, Default)]
pub struct LaunchOptions {
    pub name: String,
    /// The GPU UUIDs each member uses on its node, in rank order; an empty list for a member
    /// leaves the GPUs to the rank.
    pub placements: Vec<Vec<String>>,
    pub serving: Vec<String>,
    pub rank_zero: Vec<String>,
    pub roce_ring: bool,
    pub transfer_streams: Option<u8>,
    /// Place and verify the core on the members without sending the executable or
    /// starting ranks; the returned launch then has no rank sessions.
    pub stage_only: bool,
    /// Serve over a chain in rank order (exclusive with roce_ring).
    pub roce_chain: bool,
    /// Use host CPU proxy relaying for `roce_ring` or `roce_chain` instead of hardware hairpin.
    pub roce_proxy: bool,
    /// Canonical digest of the saved `[[group]]` definition, when launched from or saved to one.
    pub spec_digest: Option<String>,
}

fn validate_roce_proxy(roce_ring: bool, roce_chain: bool, roce_proxy: bool) -> Result<(), Failure> {
    if roce_proxy && !roce_ring && !roce_chain {
        return Err("--roce-proxy requires --roce-ring or --roce-chain".into());
    }
    Ok(())
}

fn validate_roce_group(
    multi_host: bool,
    world: usize,
    roce_ring: bool,
    roce_chain: bool,
    roce_proxy: bool,
    stage_only: bool,
    requires_closed_ring_proxy: bool,
) -> Result<(), Failure> {
    validate_roce_proxy(roce_ring, roce_chain, roce_proxy)?;
    if roce_ring || roce_chain {
        if !multi_host || !(2..=16).contains(&world) {
            return Err(
                "--roce-ring and --roce-chain require a multi-host core with 2..16 ranks".into(),
            );
        }
    }
    if !stage_only && multi_host {
        let shape = crate::cluster::Shape::from_flags(roce_ring, roce_chain, roce_proxy);
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        shape
            .validate_serving_collectives(requires_closed_ring_proxy)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// A `flare orbit run` core argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreReference {
    Local(PathBuf),
    /// A core an orbit node holds at an absolute path.
    Node {
        node: String,
        path: String,
    },
}

/// Where a launch's core comes from.
#[derive(Clone, Debug)]
pub enum Holder {
    /// The controller holds the core; rank zero receives every file complete.
    Controller { primary: PathBuf },
    /// A node holds the core; every other node fetches from it.
    Node { node: Node, path: String },
}

/// One file of a core: the primary or a companion.
#[derive(Clone, Debug)]
pub struct CoreEntry {
    pub name: String,
    pub size: u64,
}

/// The byte ranges of one core file that a rank reads, at their offsets in the file.
#[derive(Clone, Debug)]
pub struct RankFile {
    pub name: String,
    pub size: u64,
    pub ranges: Vec<(u64, u64)>,
}

/// What a core needs from the GPUs that serve it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreNeeds {
    /// The hardware revision every GPU of the group must have.
    pub revision: String,
    /// True when the ranks run on separate hosts over RoCEnante; false for a single-host
    /// tensor-parallel core whose ranks run in one process over PCIe.
    pub multi_host: bool,
    /// Device bytes each rank bundle allocates before its KV cache, in rank order.
    pub rank_bytes: Vec<u64>,
    /// Bytes the serving contract reserves on every GPU beyond the allocations.
    pub reserve_bytes: u64,
    /// True when any captured graph invokes closed-ring 1-hop RoCE collectives requiring
    /// `--roce-ring --roce-proxy` (`Shape::Ring`).
    pub requires_closed_ring_proxy: bool,
}

/// A verified core and what each member reads of it: one member per host of a multi-host
/// core, or one member holding the complete core for a single-host one.
#[derive(Clone, Debug)]
pub struct ResolvedCore {
    /// The export identity every rank's file records, or the primary's stem plus envelope
    /// digest prefix for a single-host core; with the primary's length it names cache directories.
    pub export: String,
    /// SHA-256 of the signed core envelope (`AuthorizedCore::envelope_digest`).
    pub envelope_digest: [u8; 32],
    /// Selected tensor-parallel deployment size, when known.
    pub tensor_parallel: Option<u32>,
    /// Selected authenticated deployment ID, when known.
    pub deployment_id: Option<String>,
    /// The primary file, then its companions.
    pub files: Vec<CoreEntry>,
    /// Each member's files and ranges, indexed by rank.
    pub ranks: Vec<Vec<RankFile>>,
    pub publisher: Publisher,
    pub holder: Holder,
    pub needs: CoreNeeds,
    /// Structural capability and memory profile of the selected deployment for payload cores,
    /// or `None` for legacy cores.
    pub capabilities: Option<runtime_core::DeploymentCapabilities>,
}

/// A started group: its grant and each rank's node with the session streaming its output, in
/// rank order.
pub struct Launch {
    pub grant: Grant,
    pub ranks: Vec<(Node, Session)>,
}

/// How a followed rank ended: its exit status, or why its output stopped arriving.
pub struct RankEnd {
    pub rank: usize,
    pub node: String,
    pub result: Result<i32, String>,
}

/// Orbit placement and lifecycle management use the shared paired-agent client.
/// Merge explicit/development publisher profiles with remembered and imported trust-store
/// profiles so controller operations recognize third-party signers remembered in `trust.toml`.
fn controller_publisher_profiles(
    publisher_keys: &[PathBuf],
    trust_store: Option<&Path>,
) -> Result<Vec<Publisher>, Failure> {
    let mut profiles =
        crate::trust::publishers(publisher_keys, true, crate::environment::home_directory)
            .map_err(|error| error.to_string())?;
    for remembered in
        crate::trust::trusted_profiles(trust_store).map_err(|error| error.to_string())?
    {
        // A fresh explicit profile for the same signer and namespace wins, including
        // a changed display name, matching trust::resolve_identity_with.
        if !profiles.iter().any(|profile| {
            profile.fingerprint() == remembered.fingerprint()
                && profile.namespace == remembered.namespace
        }) {
            profiles.push(remembered);
        }
    }
    Ok(profiles)
}

/// Build one authenticated download request with public verification profiles.
/// Controller-local profile paths are parsed here and never sent to the node.
fn download_request(
    source: &str,
    revision: &str,
    options: &crate::cli::HubOptions,
    publisher_keys: &[PathBuf],
    trust_store: Option<&Path>,
    access_token: Option<String>,
) -> Result<super::agent::DownloadRequest, Failure> {
    let profiles = controller_publisher_profiles(publisher_keys, trust_store)?;
    Ok(super::agent::DownloadRequest {
        source: source.into(),
        // These paths describe the controller. The node must use its own cache
        // and must not receive a controller token-file path.
        options: crate::cli::HubOptions {
            revision: Some(revision.to_owned()),
            token_file: None,
            cache_dir: None,
            core_cache: None,
            ..options.clone()
        },
        access_token,
        profiles,
    })
}

/// One node's live DOWNLOAD row. On a terminal it redraws in place; redirected
/// output prints one line at a time, matching the acquisition's own cadence.
struct DownloadLine {
    node: String,
    tty: bool,
    started: Instant,
    rate: Rate,
    last: u64,
    total: Option<u64>,
    storage: Option<StorageEstimate>,
    drawn: bool,
    logged: Option<Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StorageEstimate {
    /// `None` when the node reports the value as unknown.
    transport_free: Option<u64>,
    core_cache_free: Option<u64>,
}

fn storage_estimate(value: &Value) -> Option<StorageEstimate> {
    let storage = value.get("storage")?;
    Some(StorageEstimate {
        transport_free: storage.get("transport_free").and_then(Value::as_u64),
        core_cache_free: storage
            .get("core_cache_free")
            .or_else(|| storage.get("model_cache_free"))
            .and_then(Value::as_u64),
    })
}

fn download_row(
    node: &str,
    downloaded: u64,
    verified: u64,
    total: Option<u64>,
    rate: f64,
) -> String {
    let mut body = if downloaded > 0 {
        progress::format_progress(downloaded, total, Some(rate))
    } else {
        progress::format_bytes(verified)
    };
    if downloaded > 0 && verified > 0 {
        body.push_str(&format!("  verified {}", progress::format_bytes(verified)));
    }
    format!("{node}: {body}")
}

impl DownloadLine {
    fn new(node: &str) -> Self {
        let tty =
            io::stderr().is_terminal() && !std::env::var("TERM").is_ok_and(|term| term == "dumb");
        Self {
            node: node.to_owned(),
            tty,
            started: Instant::now(),
            rate: Rate::start(0),
            last: 0,
            total: None,
            storage: None,
            drawn: false,
            logged: None,
        }
    }

    fn update(&mut self, body: &[u8]) {
        let Ok(value) = serde_json::from_slice::<Value>(body) else {
            return;
        };
        let Some(downloaded) = value["downloaded"].as_u64() else {
            return;
        };
        let verified = value["verified"].as_u64().unwrap_or(0);
        self.last = downloaded;
        self.total = value["total"].as_u64();
        if let Some(storage) = storage_estimate(&value) {
            self.storage = Some(storage);
        }
        let rate = self.rate.bytes_per_second(downloaded);
        let line = download_row(&self.node, downloaded, verified, self.total, rate);
        if self.tty {
            let mut stderr = io::stderr().lock();
            let _ = write!(stderr, "\r\x1b[2K{line}");
            let _ = stderr.flush();
            self.drawn = true;
        } else if self
            .logged
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(10))
        {
            eprintln!("{line}");
            self.logged = Some(Instant::now());
        }
    }

    /// Finish the row. `reply` is the DOWNLOAD reply when the request succeeded,
    /// so final counters can replace the last observed sample.
    fn finish(&mut self, reply: Option<&Value>) {
        if reply.is_none() && !self.drawn && self.logged.is_none() {
            return;
        }
        let downloaded = reply
            .and_then(|reply| reply["downloaded"].as_u64())
            .unwrap_or(self.last);
        let verified = reply.and_then(|reply| reply["verified"].as_u64());
        if let Some(storage) = reply.and_then(storage_estimate) {
            self.storage = Some(storage);
        }
        let state = if reply.is_some() {
            "downloaded"
        } else {
            "download stopped after"
        };
        let mut text = format!(
            "{}: {state} {}",
            self.node,
            progress::format_bytes(downloaded)
        );
        if let Some(verified) = verified.filter(|verified| *verified > 0) {
            text.push_str(&format!(", verified {}", progress::format_bytes(verified)));
        }
        text.push_str(&format!(" in {:.1}s", self.started.elapsed().as_secs_f64()));
        if let Some(storage) = self.storage {
            let free = |bytes: Option<u64>| match bytes {
                Some(bytes) => progress::format_bytes(bytes),
                None => "unknown".to_owned(),
            };
            text.push_str(&format!(
                "; storage advisory: transport {} free, model cache {} free",
                free(storage.transport_free),
                free(storage.core_cache_free)
            ));
        }
        if self.tty && self.drawn {
            let mut stderr = io::stderr().lock();
            let _ = write!(stderr, "\r\x1b[2K{text}\n");
            let _ = stderr.flush();
        } else {
            eprintln!("{text}");
        }
    }
}

pub struct Controller(crate::agent_client::Client);
impl std::ops::Deref for Controller {
    type Target = crate::agent_client::Client;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for Controller {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl Controller {
    pub fn open(orbit_path: Option<&Path>, key_path: Option<&Path>) -> Result<Self, Failure> {
        Ok(Self(crate::agent_client::Client::open(
            orbit_path, key_path,
        )?))
    }
    #[cfg(test)]
    pub fn new(key: Key, orbit: Orbit, orbit_path: PathBuf) -> Self {
        Self(crate::agent_client::Client::new(key, orbit, orbit_path))
    }
    /// The orbit file's nodes of a cluster, in rank order.
    pub fn cluster_nodes(&self, name: Option<&str>) -> Result<(String, Vec<Node>), Failure> {
        self.cluster(name)
    }

    /// The orbit file's nodes of a cluster, in rank order.
    fn cluster(&self, name: Option<&str>) -> Result<(String, Vec<Node>), Failure> {
        let (name, nodes) = self.orbit.cluster(name)?;
        Ok((name, nodes.into_iter().cloned().collect()))
    }

    // ---- status --------------------------------------------------------------------------------

    /// One node's STATUS; `toward` asks for the local address the node routes toward it.
    pub fn node_status(&self, node: &Node, toward: Option<&str>) -> Result<NodeStatus, Failure> {
        self.query_status(node, toward)
            .map_err(|e| at(&node.name, e))
    }

    fn query_status(&self, node: &Node, toward: Option<&str>) -> Result<NodeStatus, Failure> {
        self.query_status_with_sync(node, toward, true)
    }

    fn query_status_with_sync(
        &self,
        node: &Node,
        toward: Option<&str>,
        sync_controllers: bool,
    ) -> Result<NodeStatus, Failure> {
        let (mut session, _) = if sync_controllers {
            self.node_session(node)?
        } else {
            self.node_session_readonly(node)?
        };
        status_on(&mut session, toward)
    }

    /// Print every node of a cluster with its free cache space, controller-set revision, GPUs
    /// with their holders, and the groups it runs.
    pub fn status(&self, cluster: Option<&str>) -> Result<(), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let results = parallel(&nodes, |_, node| self.query_status(node, None));
        let rank_zero_sleep = rank_zero_sleep(&results);
        let width = nodes.iter().map(|n| n.name.len()).max().unwrap_or(0).max(4);
        println!("cluster {name}");
        println!(
            "{:<width$}  {:<12}  {:>8}  {:>8}  GROUPS",
            "NODE", "FINGERPRINT", "FREE GiB", "REVISION"
        );
        for (node, result) in nodes.iter().zip(results) {
            match result {
                Ok(status) => {
                    let running: Vec<String> = status
                        .running()
                        .map(|g| {
                            let (sleeping, sleep_level) =
                                effective_sleep_state(g, &rank_zero_sleep);
                            if sleeping {
                                match sleep_level {
                                    Some(level) => {
                                        format!("{} rank {} (sleeping L{level})", g.name, g.rank)
                                    }
                                    None => format!("{} rank {} (sleeping)", g.name, g.rank),
                                }
                            } else {
                                format!("{} rank {}", g.name, g.rank)
                            }
                        })
                        .collect();
                    println!(
                        "{:<width$}  {:<12}  {:>8.1}  {:>8}  {}",
                        node.name,
                        status.fingerprint.get(..12).unwrap_or(&status.fingerprint),
                        status.free_bytes as f64 / GIB,
                        status.controllers_revision,
                        if running.is_empty() {
                            describe_group(status.group.as_ref())
                        } else {
                            running.join(", ")
                        }
                    );
                    for gpu in &status.gpus {
                        let mut suffix = String::new();
                        let mut sleeping_groups = gpu.sleeping_groups.clone();
                        if let Some(holder) = gpu.group.as_deref() {
                            if rank_zero_sleep.contains_key(holder) {
                                if !sleeping_groups.iter().any(|id| id == holder) {
                                    sleeping_groups.push(holder.to_owned());
                                }
                            } else {
                                suffix.push_str(&format!(", held by {holder}"));
                            }
                        }
                        if !sleeping_groups.is_empty() {
                            suffix.push_str(&format!(
                                ", sleeping: {}",
                                sleeping_groups.join(",")
                            ));
                        }
                        println!(
                            "{:<width$}  gpu {} {} ({}) {:.1}/{:.1} GiB free{suffix}",
                            "",
                            gpu.index,
                            gpu.name,
                            gpu.revision,
                            gpu.memory_free as f64 / GIB,
                            gpu.memory_total as f64 / GIB,
                        );
                    }
                    if let Some(error) = &status.gpus_error {
                        println!("{:<width$}  gpus: {error}", "");
                    }
                    for core in &status.cores {
                        println!(
                            "{:<width$}  core {} {} files, {}, {}",
                            "",
                            core.name,
                            core.files.len(),
                            gib(core.bytes),
                            if core.verified {
                                "verified"
                            } else {
                                "unverified"
                            }
                        );
                    }
                }
                Err(error) => println!("{:<width$}  unreachable: {error}", node.name),
            }
        }
        Ok(())
    }

    /// Print every group on the cluster's nodes: name, identifier, node, rank, GPUs, state.
    pub fn ls(&self, cluster: Option<&str>) -> Result<(), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let results = parallel(&nodes, |_, node| self.query_status(node, None));
        let rank_zero_sleep = rank_zero_sleep(&results);
        println!("cluster {name}");
        for spec in &self.orbit.group {
            if !spec.nodes.is_empty() && !nodes.iter().any(|node| spec.nodes.contains(&node.name)) {
                continue;
            }
            let state = saved_group_state(spec, &results);
            println!("persistent {}: {state}; {}", spec.name, spec.core);
        }
        println!(
            "{:<16}  {:<36}  {:<10}  {:>4}  {:<24}  STATE",
            "NAME", "GROUP", "NODE", "RANK", "GPUS"
        );
        for (node, result) in nodes.iter().zip(results) {
            match result {
                Ok(status) => {
                    for g in &status.groups {
                        let gpus: Vec<String> = g
                            .gpus
                            .iter()
                            .map(|uuid| {
                                status
                                    .gpus
                                    .iter()
                                    .find(|gpu| &gpu.uuid == uuid)
                                    .map_or_else(|| uuid.clone(), |gpu| gpu.index.to_string())
                            })
                            .collect();
                        let (sleeping, sleep_level) = effective_sleep_state(g, &rank_zero_sleep);
                        println!(
                            "{:<16}  {:<36}  {:<10}  {:>4}  {:<24}  {}",
                            g.name,
                            g.id,
                            node.name,
                            g.rank,
                            if gpus.is_empty() {
                                "-".into()
                            } else {
                                gpus.join(",")
                            },
                            if g.running && sleeping {
                                match sleep_level {
                                    Some(level) => {
                                        format!("sleeping (L{level}) {}", uptime(g.uptime_seconds))
                                    }
                                    None => format!("sleeping {}", uptime(g.uptime_seconds)),
                                }
                            } else if g.running {
                                format!("running {}", uptime(g.uptime_seconds))
                            } else {
                                format!(
                                    "exited with status {}",
                                    g.exit.map_or_else(|| "unknown".into(), |c| c.to_string())
                                )
                            }
                        );
                    }
                }
                Err(error) => println!(
                    "{:<16}  {:<36}  {:<10}  unreachable: {error}",
                    "", "", node.name
                ),
            }
        }
        Ok(())
    }

    // ---- launching -----------------------------------------------------------------------------

    /// `flare orbit run`: launch a core on a cluster, then follow its output and stop the group
    /// on Ctrl-C, or, with `detach`, return once every rank has started.
    pub fn run(
        &mut self,
        core: Option<&str>,
        cluster: Option<&str>,
        mut options: RunOptions,
    ) -> Result<(), Failure> {
        // A [[group]] of the orbit file supplies what the command line leaves out: its core,
        // its serving and rank-zero options before the command line's, and
        // its node and GPU constraints.
        let spec = options
            .name
            .as_deref()
            .and_then(|name| self.orbit.group(name))
            .cloned();
        let core = match (core, &spec) {
            (Some(core), _) => core.to_owned(),
            (None, Some(spec)) => spec.core.clone(),
            (None, None) => {
                return Err(
                    "CORE is required unless --name names a [[group]] of the orbit file".into(),
                );
            }
        };
        let (label, candidates): (String, Vec<String>) = if !options.nodes.is_empty() {
            ("nodes".into(), options.nodes.clone())
        } else if let Some(cluster) = cluster {
            let (name, nodes) = self.cluster(Some(cluster))?;
            (name, nodes.into_iter().map(|n| n.name).collect())
        } else if let Some(spec) = spec.as_ref().filter(|s| !s.nodes.is_empty()) {
            (spec.name.clone(), spec.nodes.clone())
        } else {
            ("orbit".into(), Vec::new())
        };
        let name = options.name.clone().unwrap_or_else(|| {
            if cluster.is_some() {
                label.clone()
            } else {
                default_group_name(&core)
            }
        });
        let mut serving = group_serving(spec.as_ref(), &options.serving);
        let verify_weights = options.verify_weights
            || options.run_args.serving.verify_weights
            || serving.iter().any(|arg| arg == "--verify-weights");
        if verify_weights && !serving.iter().any(|a| a == "--verify-weights") {
            serving.push("--verify-weights".into());
        }
        // Apply host `[memory] reserve` into launch-time serving options before deployment
        // selection and placement planning while keeping `serving` free of config-derived limits
        // so `--persistent` never persists them into `GroupSpec.serving`.
        let launch_serving = apply_config_memory_limit(serving.clone(), options.config_memory_limit);
        merge_launch_serving_into_run_args(&mut options.run_args, &launch_serving)?;
        let mut rank_zero = spec.as_ref().map_or_else(Vec::new, |s| s.rank_zero.clone());
        rank_zero.extend(options.rank_zero.iter().cloned());
        let (roce_ring, roce_chain, roce_proxy) = group_shape(
            spec.as_ref(), options.roce_ring, options.roce_chain, options.roce_proxy,
            options.run_args.roce_hairpin,
        )?;
        let transfer_streams = options
            .transfer_streams
            .or_else(|| spec.as_ref().and_then(|s| s.transfer_streams));
        core_streams(transfer_streams)?;
        let gpus = if options.gpus.is_empty() {
            spec.as_ref().map_or_else(Vec::new, |s| s.gpus.clone())
        } else {
            options.gpus.clone()
        };

        if options.persistent
            && options
                .name
                .as_deref()
                .is_none_or(|name| name.trim().is_empty())
        {
            return Err("--persistent requires a nonempty --name".into());
        }
        if options.executable.is_none() {
            options.executable = spec.as_ref().and_then(|s| s.executable.clone());
        }
        if let Some(spec) = &spec {
            if options.run_args.serving.publisher_keys.is_empty() {
                options.run_args.serving.publisher_keys = spec.publisher_keys.clone();
            }
            if options.run_args.serving.trust_store.is_none() {
                options.run_args.serving.trust_store = spec.trust_store.clone();
            }
        }
        let executable = read_executable(options.executable.as_deref())?;
        let repository = crate::hub::is_repository(Path::new(&core));

        // The banner circles while the nodes are read and the group placed; nothing else is
        // printed until it has completed a revolution.
        let banner = super::banner::Banner::start();

        // The pool: the candidates in order, or every node of the orbit that answers.
        let pool: Vec<Node> = if candidates.is_empty() {
            self.orbit.node.clone()
        } else {
            candidates
                .iter()
                .map(|name| {
                    self.orbit
                        .node(name)
                        .cloned()
                        .ok_or_else(|| format!("the orbit file has no node named {name}").into())
                })
                .collect::<Result<_, Failure>>()?
        };
        if pool.is_empty() {
            return Err("the orbit file lists no nodes; pair some first".into());
        }
        let results = parallel(&pool, |_, node| self.query_status(node, None));
        let mut nodes = Vec::new();
        let mut statuses = Vec::new();
        let mut skipped = Vec::new();
        for (node, result) in pool.into_iter().zip(results) {
            match result {
                Ok(status) => {
                    nodes.push(node);
                    statuses.push(status);
                }
                Err(error) if candidates.is_empty() => {
                    skipped.push(format!("{}: not a candidate: {error}", node.name))
                }
                Err(error) => return Err(at(&node.name, error)),
            }
        }
        if (options.persistent || spec.is_some())
            && statuses
                .iter()
                .any(|status| status.running().any(|group| group.name == name))
        {
            return Err(format!(
                "persistent group {name} is already running; stop it before starting it again"
            )
            .into());
        }
        if let Some(banner) = banner {
            banner.finish();
        }
        let pool_ctx = PoolPlacementContext {
            nodes: &nodes,
            statuses: &statuses,
            candidates: &candidates,
            gpus: &gpus,
        };
        let resolved = if repository {
            self.resolve_repository(
                &core,
                &nodes,
                &statuses,
                &gpus,
                &candidates,
                &mut options.run_args,
                verify_weights,
            )?
        } else {
            self.resolve_core_with_pool(
                &core,
                &mut options.run_args,
                verify_weights,
                None,
                Some(&pool_ctx),
            )?
        };
        validate_roce_group(
            resolved.needs.multi_host,
            resolved.ranks.len(),
            roce_ring,
            roce_chain,
            roce_proxy,
            false,
            resolved.needs.requires_closed_ring_proxy,
        )?;
        if repository {
            statuses = all(parallel(&nodes, |_, node| self.query_status(node, None)))?;
        }
        let names: Vec<String> = nodes.iter().map(|n| n.name.clone()).collect();
        let length = resolved.files[0].size;
        let complete_directory = format!("{}-{length}", resolved.export);
        let rank_directories: Vec<String> = (0..resolved.needs.rank_bytes.len())
            .map(|rank| format!("{}-{length}-rank{rank}", resolved.export))
            .collect();
        let source_node = match &resolved.holder {
            Holder::Node { node, .. } => Some(node.name.clone()),
            Holder::Controller { .. } => None,
        };
        let constraints = plan::Constraints {
            nodes: candidates.clone(),
            gpus: gpus.clone(),
        };
        let load_options = options.run_args.load_options();
        let placements = plan_resolved_core(
            &resolved,
            &names,
            &statuses,
            &constraints,
            &load_options,
            complete_directory,
            rank_directories,
            source_node,
        );
        for line in &skipped {
            eprintln!("{line}");
        }
        let placements = placements?;
        eprintln!(
            "placement of {} ({}, {}):\n{}",
            name,
            resolved.needs.revision,
            if resolved.needs.multi_host {
                format!("{} hosts", resolved.needs.rank_bytes.len())
            } else {
                format!("{} GPUs on one host", resolved.needs.rank_bytes.len())
            },
            plan::describe(&placements, &names, &statuses)
        );
        if options.dry_run {
            eprintln!("dry run: nothing started");
            return Ok(());
        }
        if options.persistent {
            let core = match &resolved.holder {
                Holder::Controller { primary } => primary.to_string_lossy().into_owned(),
                Holder::Node { node, path } => format!("{}:{path}", node.name),
            };
            let saved = GroupSpec {
                name: name.clone(),
                core,
                serving: serving.clone(),
                rank_zero: rank_zero.clone(),
                nodes: candidates.clone(),
                gpus: gpus.clone(),
                roce_ring,
                transfer_streams,
                roce_chain,
                roce_hairpin: crate::cluster::Shape::from_flags(roce_ring, roce_chain, roce_proxy)
                    .is_hairpin(),
                executable: options
                    .executable
                    .as_deref()
                    .map(Path::canonicalize)
                    .transpose()?,
                publisher_keys: options
                    .run_args
                    .serving
                    .publisher_keys
                    .iter()
                    .map(|path| path.canonicalize())
                    .collect::<Result<_, _>>()?,
                trust_store: options
                    .run_args
                    .serving
                    .trust_store
                    .as_deref()
                    .map(absolute_path)
                    .transpose()?,
            };
            // Persist validated intent before RUN so a failed launch remains restartable.
            let persisted_digest = saved.digest();
            let lock = super::store::OrbitFileLock::acquire(&self.orbit_path)?;
            let mut orbit = Orbit::load(&self.orbit_path)?;
            orbit.save_group(saved);
            self.save_locked(orbit, &lock)?;
            eprintln!(
                "saved persistent group {name}; start it again with `flare orbit run --name {name}`"
            );
            options.spec_digest_override = Some(persisted_digest);
        }
        let spec_digest = if let Some(explicit) = options.spec_digest_override {
            Some(explicit)
        } else {
            spec.as_ref()
                .filter(|saved| {
                    let effective = GroupSpec {
                        name: saved.name.clone(),
                        core: core.clone(),
                        serving: serving.clone(),
                        rank_zero: rank_zero.clone(),
                        nodes: candidates.clone(),
                        gpus: gpus.clone(),
                        roce_ring,
                        transfer_streams,
                        roce_chain,
                        roce_hairpin: crate::cluster::Shape::from_flags(
                            roce_ring,
                            roce_chain,
                            roce_proxy,
                        )
                        .is_hairpin(),
                        executable: options.executable.clone(),
                        publisher_keys: options.run_args.serving.publisher_keys.clone(),
                        trust_store: options.run_args.serving.trust_store.clone(),
                    };
                    specs_match_for_digest(saved, &effective)
                })
                .map(GroupSpec::digest)
        };
        let members: Vec<Node> = placements.iter().map(|p| nodes[p.node].clone()).collect();
        let launch = self.launch(
            &label,
            &members,
            &resolved,
            executable.as_deref(),
            &LaunchOptions {
                name: name.clone(),
                placements: placements.iter().map(|p| p.gpus.clone()).collect(),
                serving: launch_serving,
                rank_zero: rank_zero.clone(),
                roce_ring,
                transfer_streams,
                stage_only: false,
                roce_chain,
                roce_proxy,
                spec_digest,
            },
        )?;
        eprintln!(
            "group {} started; once loaded, rank zero on {} serves {}",
            launch.grant.group,
            members[0].name,
            serving_url(&rank_zero, &members[0].address)
        );
        if options.detach {
            eprintln!(
                "`flare orbit attach {name}` follows its output; `flare orbit stop {name}` stops it"
            );
            return Ok(());
        }
        self.supervise(launch)
    }

    /// `flare orbit push`: place a core's ranks on nodes, in rank order, or stage rank-scoped
    /// or complete copies on specific target nodes without starting anything.
    pub fn push(
        &self,
        core: &str,
        to: &[String],
        rank_override: Option<usize>,
        run_args: &mut crate::cli::Run,
        transfer_streams: Option<u8>,
    ) -> Result<(), Failure> {
        core_streams(transfer_streams)?;
        let preferred_multi_host_tp = (run_args.deployment.is_none()
            && run_args.hub.tensor_parallel.is_empty()
            && rank_override.is_none()
            && to.len() > 1)
        .then(|| u32::try_from(to.len()).ok())
        .flatten();
        let resolved = self.resolve_core_with(
            core,
            run_args,
            ResolveCoreOptions {
                preferred_multi_host_tp,
                ..Default::default()
            },
        )?;
        let world = resolved.ranks.len();
        if let Some(rank) = rank_override {
            if rank >= world {
                return Err(format!("rank {rank} is out of range for a {world}-rank core").into());
            }
            if rank > 0 && !resolved.needs.multi_host {
                return Err("--rank > 0 requires a multi-host core".into());
            }
            if run_args.roce_ring || run_args.roce_chain {
                return Err(
                    "--rank cannot be combined with --roce-ring or --roce-chain push".into(),
                );
            }
        }
        let nodes: Vec<Node> = to
            .iter()
            .map(|name| {
                self.orbit
                    .node(name)
                    .cloned()
                    .ok_or_else(|| format!("the orbit file has no node named {name}").into())
            })
            .collect::<Result<_, Failure>>()?;
        let name = Path::new(core)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "core".into());
        let options = LaunchOptions {
            name: format!("push-{name}"),
            placements: vec![Vec::new(); world],
            stage_only: true,
            roce_ring: run_args.roce_ring,
            roce_chain: run_args.roce_chain,
            roce_proxy: run_args.roce_proxy,
            transfer_streams,
            ..LaunchOptions::default()
        };
        if rank_override.is_none() && nodes.len() == world {
            let launch = self.launch("push", &nodes, &resolved, None, &options)?;
            eprintln!(
                "{} staged on {}",
                launch.grant.name,
                nodes
                    .iter()
                    .enumerate()
                    .map(|(rank, n)| format!("{} (rank {rank})", n.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            return Ok(());
        }
        if run_args.roce_ring || run_args.roce_chain {
            return Err(
                "--roce-ring and --roce-chain push require one target node per core rank, in rank order"
                    .into(),
            );
        }
        let target_peer_rank = rank_override.filter(|&rank| rank > 0);
        let mut complete_state: Option<(ResolvedCore, LaunchOptions)> = None;
        for node in &nodes {
            if let Holder::Node { node: holder, .. } = &resolved.holder
                && holder.public_key == node.public_key
            {
                eprintln!("{}: holds the core", node.name);
                continue;
            }
            if let Some(rank) = target_peer_rank {
                self.stage_rank(node, rank, &resolved, &options.name)?;
                eprintln!("{}: rank {rank} staged", node.name);
            } else {
                let (complete, complete_options) = complete_state.get_or_insert_with(|| {
                    (
                        ResolvedCore {
                            ranks: vec![full_rank_files(&resolved.files)],
                            ..resolved.clone()
                        },
                        LaunchOptions {
                            placements: vec![Vec::new()],
                            ..options.clone()
                        },
                    )
                });
                self.launch(
                    "push",
                    std::slice::from_ref(node),
                    complete,
                    None,
                    complete_options,
                )?;
                eprintln!("{}: complete core staged", node.name);
            }
        }
        Ok(())
    }

    /// Stage only one peer rank's verified payload slice onto `node` without transferring or
    /// materializing sibling ranks' weights.
    fn stage_rank(
        &self,
        node: &Node,
        rank: usize,
        core: &ResolvedCore,
        name: &str,
    ) -> Result<(), Failure> {
        let grant_window = || {
            let issued = now();
            (issued, issued + GRANT_SECONDS)
        };
        self.stage_rank_with_window(node, rank, core, name, &grant_window)
    }

    fn stage_rank_with_window(
        &self,
        node: &Node,
        rank: usize,
        core: &ResolvedCore,
        name: &str,
        grant_window: &(dyn Fn() -> (u64, u64) + Sync),
    ) -> Result<(), Failure> {
        if let Holder::Node { node: source, .. } = &core.holder
            && source.public_key == node.public_key
        {
            return Ok(());
        }
        let files = core
            .ranks
            .get(rank)
            .ok_or_else(|| format!("core has no rank {rank}"))?;
        let (mut session, hello) = self.node_session(node).map_err(|e| at(&node.name, e))?;
        let has_sparse_digest_file = files.iter().any(|file| {
            !crate::distribution::ranges_cover(&file.ranges, &[(0, file.size)])
                && cache::is_content_addressed_name(&file.name)
        });
        if has_sparse_digest_file {
            hello
                .require_sparse_transfer()
                .map_err(|e| at(&node.name, e))?;
        }
        let status = status_on(&mut session, None).map_err(|e| at(&node.name, e))?;
        let grant_template = Grant {
            group: group_id(name, now(), &random(2)?),
            name: name.to_owned(),
            core: Core {
                export: core.export.clone(),
                length: core.files[0].size,
                files: core.files.iter().map(|f| f.name.clone()).collect(),
                source: match &core.holder {
                    Holder::Controller { .. } => None,
                    Holder::Node { node, path } => Some(Source {
                        public_key: node.public_key.clone(),
                        path: path.clone(),
                    }),
                },
                envelope_digest: core.envelope_digest,
                tensor_parallel: core.tensor_parallel,
                deployment_id: core.deployment_id.clone(),
            },
            members: vec![Member {
                rank,
                name: node.name.clone(),
                public_key: node.public_key.clone(),
                address: node.address.clone(),
                gpus: Vec::new(),
                rank_bytes: None,
            }],
            rendezvous: String::new(),
            serving: Vec::new(),
            rank_zero: Vec::new(),
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            issued: 0,
            expires: 0,
        };
        let directory = grant_template.cache_directory(rank);
        let expected_envelope = grant_template.core.expected_envelope();
        // Single-target staging has no fabric topology, so agent TRANSFER requires streams = 1.
        match &core.holder {
            Holder::Controller { primary } => {
                let skipped_all = upload_missing_core_files(
                    &mut session,
                    node,
                    &status,
                    primary,
                    &directory,
                    files,
                    true,
                    false,
                    expected_envelope,
                    core.tensor_parallel,
                    core.deployment_id.as_deref(),
                )
                .map_err(|e| at(&node.name, e))?;
                // Sign the transfer grant after uploads so slow links cannot expire it.
                let (issued, expires) = grant_window();
                let transfer_grant = self.sign_grant_window(&grant_template, issued, expires)?;
                match transfer(
                    &mut session,
                    node,
                    &status,
                    &transfer_grant,
                    &core.publisher,
                    node,
                    &directory,
                    files,
                    1,
                    expected_envelope,
                    core.tensor_parallel,
                    core.deployment_id.as_deref(),
                    true,
                ) {
                    Ok(()) => Ok(()),
                    Err(error) if skipped_all && is_disqualified_error(&error) => {
                        eprintln!(
                            "{}: cached core was disqualified; uploading clean copy",
                            node.name
                        );
                        let (reconnected, _) =
                            self.node_session(node).map_err(|e| at(&node.name, e))?;
                        session = reconnected;
                        upload_missing_core_files(
                            &mut session,
                            node,
                            &status,
                            primary,
                            &directory,
                            files,
                            true,
                            true,
                            expected_envelope,
                            core.tensor_parallel,
                            core.deployment_id.as_deref(),
                        )
                        .map_err(|e| at(&node.name, e))?;
                        let (issued, expires) = grant_window();
                        let retry_grant =
                            self.sign_grant_window(&grant_template, issued, expires)?;
                        transfer(
                            &mut session,
                            node,
                            &status,
                            &retry_grant,
                            &core.publisher,
                            node,
                            &directory,
                            files,
                            1,
                            expected_envelope,
                            core.tensor_parallel,
                            core.deployment_id.as_deref(),
                            true,
                        )
                        .map_err(|e| at(&node.name, e))
                    }
                    Err(error) => Err(at(&node.name, error)),
                }
            }
            Holder::Node { node: source, .. } => self
                .transfer_with_fresh_grant(
                    &mut session,
                    node,
                    &status,
                    &grant_template,
                    grant_window,
                    &core.publisher,
                    source,
                    &directory,
                    files,
                    1,
                    expected_envelope,
                    core.tensor_parallel,
                    core.deployment_id.as_deref(),
                    None,
                    true,
                )
                .map_err(|e| at(&node.name, e)),
        }
    }

    /// Print what every node of a cluster holds in its core cache.
    pub fn cores(&self, cluster: Option<&str>) -> Result<(), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let results = parallel(&nodes, |_, node| self.query_status(node, None));
        println!("cluster {name}");
        println!(
            "{:<10}  {:<52}  {:>5}  {:>10}  STATE",
            "NODE", "CORE", "FILES", "ON DISK"
        );
        for (node, result) in nodes.iter().zip(results) {
            match result {
                Ok(status) if status.cores.is_empty() => {
                    println!("{:<10}  -", node.name)
                }
                Ok(status) => {
                    for core in &status.cores {
                        println!(
                            "{:<10}  {:<52}  {:>5}  {:>10}  {}",
                            node.name,
                            core.name,
                            core.files.len(),
                            gib(core.bytes),
                            if core.verified {
                                "verified"
                            } else {
                                "unverified"
                            }
                        );
                    }
                }
                Err(error) => println!("{:<10}  unreachable: {error}", node.name),
            }
        }
        Ok(())
    }

    fn resolve_repository(
        &self,
        source: &str,
        nodes: &[Node],
        statuses: &[NodeStatus],
        gpus: &[u32],
        candidates: &[String],
        run_args: &mut crate::cli::Run,
        verify_weights: bool,
    ) -> Result<ResolvedCore, Failure> {
        let (cand_nodes, cand_statuses) = filter_candidate_pool(nodes, statuses, candidates)?;
        let options = &run_args.hub;
        let revision = repository_revision(source, options, &cand_statuses, gpus)?;
        let node = select_repository_node(&cand_nodes, &cand_statuses, gpus)?;
        let access_token = if options.offline {
            None
        } else {
            crate::hub::token(options).map_err(|e| e.to_string())?
        };
        let request = download_request(
            source,
            &revision,
            options,
            &run_args.serving.publisher_keys,
            run_args.serving.trust_store.as_deref(),
            access_token,
        )?;
        eprintln!(
            "{}: resolving and downloading {source} at revision {revision}",
            node.name
        );
        let (mut session, hello) = self.node_session(node)?;
        let request = serde_json::to_value(request)?;
        let reply = if hello.download_progress {
            let mut line = DownloadLine::new(&node.name);
            let result = session
                .request_with_progress(
                    frame::DOWNLOAD,
                    &request,
                    frame::DOWNLOAD_PROGRESS,
                    |body| line.update(body),
                )
                .map_err(|e| at(&node.name, e));
            let parsed: Result<Value, Failure> =
                result.and_then(|body| Ok(serde_json::from_slice(&body)?));
            line.finish(parsed.as_ref().ok());
            parsed?
        } else {
            serde_json::from_slice(
                &session
                    .request(frame::DOWNLOAD, &request)
                    .map_err(|e| at(&node.name, e))?,
            )?
        };
        let path = reply["path"]
            .as_str()
            .ok_or_else(|| at(&node.name, "DOWNLOAD reply lacks a path".into()))?;
        let candidate = Path::new(path);
        if !candidate.is_absolute()
            || candidate
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(at(
                &node.name,
                format!("DOWNLOAD reply path must be a clean absolute path: {path}").into(),
            ));
        }
        let reference = format!("{}:{path}", node.name);
        let (id, _) = crate::hub::repository(source).map_err(|e| e.to_string())?;
        let pool_ctx = PoolPlacementContext {
            nodes: &cand_nodes,
            statuses: &cand_statuses,
            candidates,
            gpus,
        };
        self.resolve_core_with_pool(
            &reference,
            run_args,
            verify_weights,
            Some(id),
            Some(&pool_ctx),
        )
    }

    fn resolve_core_with_pool(
        &self,
        reference: &str,
        run_args: &mut crate::cli::Run,
        verify_weights: bool,
        origin: Option<&str>,
        pool: Option<&PoolPlacementContext<'_>>,
    ) -> Result<ResolvedCore, Failure> {
        self.resolve_core_with(
            reference,
            run_args,
            ResolveCoreOptions {
                verify_weights,
                origin,
                pool,
                ..Default::default()
            },
        )
    }

    /// Resolve and verify a core reference, obtaining publisher acceptance at this terminal,
    /// and compute every rank's byte ranges. A node-held core is verified from a local mirror
    /// of its header, signed index, and companion headers; payload bytes stay holes there, so its
    /// stored data is verified only by ranks that load with `--verify-weights`.
    fn resolve_core_with(
        &self,
        reference: &str,
        run_args: &mut crate::cli::Run,
        options: ResolveCoreOptions<'_>,
    ) -> Result<ResolvedCore, Failure> {
        let ResolveCoreOptions {
            verify_weights,
            origin,
            pool,
            preferred_multi_host_tp,
            readonly,
        } = options;
        // The controller computes every rank's ranges, so it verifies every rank's index.
        run_args.rank = None;
        match parse_core_reference(reference, |name| self.orbit.node(name).is_some()) {
            CoreReference::Local(path) => {
                let primary = path.canonicalize().map_err(|e| {
                    format!("cannot access core {reference}: {e}; a node-held core is NODE:/ABSOLUTE/PATH with NODE an orbit node")
                })?;
                run_args.serving.verify_weights = verify_weights;
                let dep_id = match run_args.deployment.clone() {
                    Some(id) => Some(id),
                    None => select_pool_deployment(
                        &primary,
                        run_args,
                        pool,
                        preferred_multi_host_tp,
                    )?,
                };
                let (authorized, publisher) =
                    verify_mode(&primary, run_args, origin, false, dep_id.as_deref(), readonly)?;
                describe(
                    &authorized,
                    &primary,
                    publisher,
                    Holder::Controller {
                        primary: primary.clone(),
                    },
                )
            }
            CoreReference::Node { node, path } => {
                let node = self
                    .orbit
                    .node(&node)
                    .ok_or_else(|| format!("the orbit file has no node named {node}"))?
                    .clone();
                let mirror = Mirror::create()?;
                let primary = self
                    .mirror_core_with_sync(&node, &path, &mirror.0, !readonly)
                    .map_err(|e| at(&node.name, e))?;
                run_args.serving.verify_weights = false;
                let dep_id = match run_args.deployment.clone() {
                    Some(id) => Some(id),
                    None => select_pool_deployment(
                        &primary,
                        run_args,
                        pool,
                        preferred_multi_host_tp,
                    )?,
                };
                let (authorized, publisher) =
                    verify_mode(&primary, run_args, origin, true, dep_id.as_deref(), readonly)?;
                describe(
                    &authorized,
                    &primary,
                    publisher,
                    Holder::Node { node, path },
                )
            }
        }
    }

    /// Mirror a node-held core into `directory`: every file at its full length, holding only
    /// the primary's safetensors header and signed index and each companion's header. Returns the
    /// mirrored primary's path.
    #[cfg(test)]
    fn mirror_core(&self, node: &Node, path: &str, directory: &Path) -> Result<PathBuf, Failure> {
        self.mirror_core_with_sync(node, path, directory, true)
    }

    fn mirror_core_with_sync(
        &self,
        node: &Node,
        path: &str,
        directory: &Path,
        sync_controllers: bool,
    ) -> Result<PathBuf, Failure> {
        let remote = Path::new(path);
        if !remote.is_absolute() {
            return Err(format!("{path}: a node-held core needs an absolute path").into());
        }
        let primary_name = remote
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("{path} names no file"))?;
        let (mut session, _) = if sync_controllers {
            self.node_session(node)?
        } else {
            self.node_session_readonly(node)?
        };
        let stat: Value =
            serde_json::from_slice(&session.request(frame::STAT, &json!({"path": path}))?)?;
        let size = stat["size"].as_u64().ok_or("STAT reply lacks size")?;
        let primary = directory.join(primary_name);
        mirror_file(&mut session, path, &primary, size, true)?;
        for companion in stat["companions"]
            .as_array()
            .ok_or("STAT reply lacks companions")?
        {
            let name = companion["name"]
                .as_str()
                .ok_or("STAT companion lacks name")?;
            let size = companion["size"]
                .as_u64()
                .ok_or("STAT companion lacks size")?;
            if !companion_path_is_valid(name) {
                return Err(format!("invalid companion name {name:?}").into());
            }
            let root = remote.parent().unwrap_or_else(|| Path::new("/"));
            let companion_path = root.join(name);
            let companion_path = companion_path.to_str().ok_or("non-UTF-8 companion path")?;
            let local = directory.join(name);
            if let Some(parent) = local.parent() {
                fs::create_dir_all(parent)?;
            }
            mirror_file(&mut session, companion_path, &local, size, false)?;
        }
        Ok(primary)
    }

    /// Start a resolved core on `nodes`, given in rank order: check each node's STATUS, issue
    /// the grant, place the executable and core, and send RUN to rank zero and then to the
    /// peers. Returns the grant and each rank's session, which streams the rank's output.
    pub fn launch(
        &self,
        cluster: &str,
        nodes: &[Node],
        core: &ResolvedCore,
        executable: Option<&[u8]>,
        options: &LaunchOptions,
    ) -> Result<Launch, Failure> {
        self.launch_with_grant_window(cluster, nodes, core, executable, options, &|| {
            let issued = now();
            (issued, issued.saturating_add(GRANT_SECONDS))
        })
    }

    fn launch_with_grant_window(
        &self,
        cluster: &str,
        nodes: &[Node],
        core: &ResolvedCore,
        executable: Option<&[u8]>,
        options: &LaunchOptions,
        grant_window: &(dyn Fn() -> (u64, u64) + Sync),
    ) -> Result<Launch, Failure> {
        let world = core.ranks.len();
        if nodes.len() != world {
            return Err(format!(
                "cluster {cluster} lists {} nodes; the core has {world} ranks",
                nodes.len()
            )
            .into());
        }
        if options.placements.len() != world {
            return Err(
                format!("{} placements for {world} ranks", options.placements.len()).into(),
            );
        }
        validate_roce_group(
            core.needs.multi_host,
            world,
            options.roce_ring,
            options.roce_chain,
            options.roce_proxy,
            options.stage_only,
            core.needs.requires_closed_ring_proxy,
        )?;
        // Parallel streams require the signed fabric plan. A transfer from a source outside the
        // fabric membership, such as rank zero reading its own node-held core, uses one
        // stream over the agent session.
        let streams = if world > 1
            && (options.stage_only
                || matches!(&core.holder, Holder::Node { node, .. } if node.public_key != nodes[0].public_key))
        {
            core_streams(options.transfer_streams)?
        } else {
            1
        };

        // Every node must be free. Rank zero reports the address it routes toward its peers,
        // where they reach its rendezvous.
        let toward = nodes.get(1).unwrap_or(&nodes[0]).address.clone();
        let opened = parallel(nodes, |rank, node| {
            (|| -> Result<((Session, NodeStatus), bool), Failure> {
                let (mut session, hello) = self.node_session(node)?;
                if !options.stage_only && (options.roce_ring || options.roce_chain) {
                    hello.require_roce_hairpin()?;
                }
                if executable.is_none() && !options.stage_only {
                    let installed = hello.installed_executable()?;
                    eprintln!(
                        "{}: using installed flare {}",
                        node.name,
                        installed.display()
                    );
                }
                let status = status_on(&mut session, (rank == 0).then_some(toward.as_str()))?;
                Ok(((session, status), hello.sparse_transfer))
            })()
            .map_err(|e| at(&node.name, e))
        });
        let (session_statuses, sparse_support): (Vec<(Session, NodeStatus)>, Vec<bool>) =
            all(opened)?.into_iter().unzip();
        let (mut sessions, statuses): (Vec<Session>, Vec<NodeStatus>) =
            session_statuses.into_iter().unzip();
        let placements = &options.placements;
        for (rank, placement) in placements
            .iter()
            .enumerate()
            .filter(|_| !options.stage_only)
        {
            for uuid in placement {
                match statuses[rank].gpus.iter().find(|g| &g.uuid == uuid) {
                    Some(gpu) => {
                        if let Some(holder) = &gpu.group {
                            return Err(at(
                                &nodes[rank].name,
                                format!("GPU {} is held by group {holder}", gpu.index).into(),
                            ));
                        }
                    }
                    None => return Err(at(&nodes[rank].name, format!("no GPU {uuid}").into())),
                }
            }
        }
        let rendezvous = if core.needs.multi_host {
            let routed = statuses[0].address_toward.as_deref().ok_or_else(|| {
                format!(
                    "{}: STATUS reported no address toward {toward}",
                    nodes[0].name
                )
            })?;
            SocketAddr::new(routed.parse::<IpAddr>()?, RENDEZVOUS_PORT).to_string()
        } else {
            String::new()
        };

        let roce_hairpin = crate::cluster::Shape::from_flags(
            options.roce_ring,
            options.roce_chain,
            options.roce_proxy,
        )
        .is_hairpin();
        let (issued, expires) = grant_window();
        let transfer_fabric = if world > 1
            && (options.stage_only
                || matches!(&core.holder,
            Holder::Node { node, .. } if node.public_key != nodes[0].public_key))
        {
            let records = all(parallel_mut(&mut sessions, |rank, session| {
                session
                    .request(frame::FABRIC, &json!({}))
                    .map_err(|e| at(&nodes[rank].name, e))
            }))?;
            // Every rank receives the serving options; the transfer links follow the same choice.
            let switch_only = options
                .serving
                .iter()
                .any(|option| option == crate::cli::ROCE_SWITCH_ONLY);
            Some(super::fabric::plan(
                nodes,
                &records,
                options.roce_ring,
                options.roce_chain,
                roce_hairpin,
                switch_only,
            )?)
        } else {
            None
        };
        let mut grant = Grant {
            group: group_id(&options.name, issued, &random(2)?),
            name: options.name.clone(),
            core: Core {
                export: core.export.clone(),
                length: core.files[0].size,
                files: core.files.iter().map(|f| f.name.clone()).collect(),
                source: match &core.holder {
                    Holder::Controller { .. } => None,
                    Holder::Node { node, path } => Some(Source {
                        public_key: node.public_key.clone(),
                        path: path.clone(),
                    }),
                },
                envelope_digest: core.envelope_digest,
                tensor_parallel: core.tensor_parallel,
                deployment_id: core.deployment_id.clone(),
            },
            members: nodes
                .iter()
                .enumerate()
                .map(|(rank, node)| Member {
                    rank,
                    name: node.name.clone(),
                    public_key: node.public_key.clone(),
                    address: node.address.clone(),
                    gpus: placements[rank].clone(),
                    rank_bytes: core.needs.rank_bytes.get(rank).copied(),
                })
                .collect(),
            rendezvous,
            serving: options.serving.clone(),
            rank_zero: options.rank_zero.clone(),
            roce_ring: options.roce_ring,
            transfer_fabric,
            single_host: !core.needs.multi_host,
            roce_chain: options.roce_chain,
            roce_hairpin,
            spec_digest: options.spec_digest.clone(),
            issued,
            expires,
        };
        eprintln!(
            "group {}: {world} ranks, rendezvous {}",
            grant.group, grant.rendezvous
        );
        for (rank, node) in nodes.iter().enumerate() {
            eprintln!(
                "  rank {rank} on {}: {}",
                node.name,
                describe_gpus(&statuses[rank], &placements[rank])
            );
        }

        // Only an explicit override transfers an executable. With the core at the
        // controller, rank zero gets every file of it complete.
        let binary = executable.map(|bytes| (cache::binary_name(bytes), bytes));
        let complete = grant.complete_directory();
        all(parallel_mut(&mut sessions, |rank, session| {
            (|| -> Result<(), Failure> {
                let mut needed = 0;
                let send_binary = match &binary {
                    Some((name, bytes))
                        if !options.stage_only
                            && !have(session, "binary", name, bytes.len() as u64, None, None, None)? =>
                    {
                        needed += bytes.len() as u64;
                        Some((name, *bytes))
                    }
                    _ => None,
                };
                let full_files = if rank == 0 && matches!(&core.holder, Holder::Controller { .. }) {
                    full_rank_files(&core.files)
                } else {
                    Vec::new()
                };
                let sends = if let (0, Holder::Controller { primary }) = (rank, &core.holder) {
                    let expected_envelope = grant.core.expected_envelope();
                    let (sends, core_needed) = select_missing_core_files(
                        session,
                        primary,
                        &complete,
                        &full_files,
                        false,
                        false,
                        expected_envelope,
                        core.tensor_parallel,
                        core.deployment_id.as_deref(),
                    )?;
                    needed += core_needed;
                    sends
                } else {
                    Vec::new()
                };
                check_space(&statuses[rank], needed)?;
                if let Some((name, bytes)) = send_binary {
                    put(session, "binary", name, bytes.len() as u64, &mut &bytes[..])?;
                    eprintln!("{}: received flare executable {name}", nodes[rank].name);
                }
                send_core_files(session, &nodes[rank], sends)?;
                Ok(())
            })()
            .map_err(|e| at(&nodes[rank].name, e))
        }))?;

        // Controller-uploaded files on rank zero still need agent-side verification and
        // publication into the managed model cache before peers fetch or ranks launch.
        // Sign a fresh grant after controller uploads finish so slow cold-cache PUTs do not
        // consume the transfer grant window (#758).
        let expected_envelope = grant.core.expected_envelope();
        let binary_ref = binary.as_ref().map(|(name, bytes)| (name.as_str(), *bytes));
        if let Holder::Controller { primary } = &core.holder {
            let files = full_rank_files(&core.files);
            if let Err(error) = self.transfer_with_fresh_grant(
                &mut sessions[0],
                &nodes[0],
                &statuses[0],
                &grant,
                grant_window,
                &core.publisher,
                &nodes[0],
                &complete,
                &files,
                1,
                expected_envelope,
                core.tensor_parallel,
                core.deployment_id.as_deref(),
                binary_ref,
                options.stage_only,
            ) {
                if is_disqualified_error(&error) {
                    eprintln!(
                        "{}: cached core was disqualified; uploading clean copy",
                        nodes[0].name
                    );
                    let (reconnected, _) = self
                        .node_session(&nodes[0])
                        .map_err(|e| at(&nodes[0].name, e))?;
                    sessions[0] = reconnected;
                    // Re-pin any uploaded executable override on the new rank-zero session.
                    if let Some((bin_name, bin_bytes)) = &binary
                        && !options.stage_only
                        && !have(
                            &mut sessions[0],
                            "binary",
                            bin_name,
                            bin_bytes.len() as u64,
                            None,
                            None,
                            None,
                        )
                        .map_err(|e| at(&nodes[0].name, e))?
                    {
                        put(
                            &mut sessions[0],
                            "binary",
                            bin_name,
                            bin_bytes.len() as u64,
                            &mut &bin_bytes[..],
                        )
                        .map_err(|e| at(&nodes[0].name, e))?;
                    }
                    // Force a clean staged upload so recovery cannot hit a second corrupt
                    // same-envelope entry via HAVE.
                    upload_missing_core_files(
                        &mut sessions[0],
                        &nodes[0],
                        &statuses[0],
                        primary,
                        &complete,
                        &files,
                        false,
                        true,
                        expected_envelope,
                        core.tensor_parallel,
                        core.deployment_id.as_deref(),
                    )
                    .map_err(|e| at(&nodes[0].name, e))?;
                    self.transfer_with_fresh_grant(
                        &mut sessions[0],
                        &nodes[0],
                        &statuses[0],
                        &grant,
                        grant_window,
                        &core.publisher,
                        &nodes[0],
                        &complete,
                        &files,
                        1,
                        expected_envelope,
                        core.tensor_parallel,
                        core.deployment_id.as_deref(),
                        binary_ref,
                        options.stage_only,
                    )
                    .map_err(|e| at(&nodes[0].name, e))?;
                } else {
                    return Err(at(&nodes[0].name, error));
                }
            }
        }
        // Launch needs the complete source on rank zero. Prestaging also fetches peer ranges;
        // serving launches leave those ranges to the rank processes.
        let mut source = match &core.holder {
            Holder::Controller { .. } => nodes[0].clone(),
            Holder::Node { node, .. } => node.clone(),
        };
        // An outside source has no fabric links. Stage it once on rank zero before its peers fetch.
        if grant.transfer_fabric.is_some()
            && !nodes
                .iter()
                .any(|node| node.public_key == source.public_key)
        {
            let files = core
                .files
                .iter()
                .map(|f| RankFile {
                    name: f.name.clone(),
                    size: f.size,
                    ranges: vec![(0, f.size)],
                })
                .collect::<Vec<_>>();
            self.transfer_with_fresh_grant(
                &mut sessions[0],
                &nodes[0],
                &statuses[0],
                &grant,
                grant_window,
                &core.publisher,
                &source,
                &complete,
                &files,
                1,
                expected_envelope,
                core.tensor_parallel,
                core.deployment_id.as_deref(),
                binary_ref,
                options.stage_only,
            )
            .map_err(|e| at(&nodes[0].name, e))?;
            source = nodes[0].clone();
        }
        all(parallel_mut(&mut sessions, |rank, session| {
            if (rank > 0 && !options.stage_only) || nodes[rank].public_key == source.public_key {
                return Ok(());
            }
            let (directory, files) = if rank == 0 {
                (complete.clone(), full_rank_files(&core.files))
            } else {
                let mut rank_files = core.ranks[rank].clone();
                if !sparse_support[rank] {
                    widen_sparse_digest_files_for_legacy_v7(&mut rank_files);
                }
                (grant.cache_directory(rank), rank_files)
            };
            self.transfer_with_fresh_grant(
                session,
                &nodes[rank],
                &statuses[rank],
                &grant,
                grant_window,
                &core.publisher,
                &source,
                &directory,
                &files,
                streams,
                expected_envelope,
                core.tensor_parallel,
                core.deployment_id.as_deref(),
                binary_ref,
                options.stage_only,
            )
            .map_err(|e| at(&nodes[rank].name, e))
        }))?;

        if options.stage_only {
            return Ok(Launch {
                grant,
                ranks: Vec::new(),
            });
        }
        grant
            .serving
            .extend(["--transfer-streams".into(), streams.to_string()]);
        // Transfers can outlast a grant's launch window, so RUN carries a grant issued now.
        let (run_issued, run_expires) = grant_window();
        grant.issued = run_issued;
        grant.expires = run_expires;
        let signed = Signed::sign(&self.key, &grant)?;
        let publisher = serde_json::to_value(&core.publisher)?;
        for rank in 0..world {
            let request = json!({
                "grant": signed,
                "rank": rank,
                "binary": binary.as_ref().map(|(name, _)| name),
                "publisher": publisher,
            });
            if let Err(error) = sessions[rank].request(frame::RUN, &request) {
                let error = at(&nodes[rank].name, error);
                if rank > 0 {
                    eprintln!("{error}; stopping the ranks already started");
                    let started: Vec<(usize, Node)> =
                        (0..rank).map(|r| (r, nodes[r].clone())).collect();
                    if let Err(stop) = self.stop_group(&grant.group, &started) {
                        eprintln!("{stop}");
                    }
                }
                return Err(error);
            }
        }
        Ok(Launch {
            grant,
            ranks: nodes.iter().cloned().zip(sessions).collect(),
        })
    }

    fn sign_grant_window(
        &self,
        template: &Grant,
        issued: u64,
        expires: u64,
    ) -> Result<Signed, Failure> {
        let mut grant = template.clone();
        grant.issued = issued;
        grant.expires = expires;
        Signed::sign(&self.key, &grant)
    }

    /// Run one node's `TRANSFER` with a freshly signed grant.
    ///
    /// For peer transfers (`source != node`), if `TRANSFER` fails with [`GRANT_EXPIRED`]
    /// (propagated verbatim by `agent::transfer` and `core_cache::store_parallel`), reconnect,
    /// re-pin any uploaded executable override and staged files, and resume with a freshly
    /// signed grant only while the observed held-file count strictly increases (`held > prev_held`,
    /// bounded by `files.len()`). Starting `prev_held` at 0 avoids pre-transfer `HAVE` RPCs on
    /// the common path; with pre-existing stale staging under persistent clock skew, at most one
    /// extra attempt confirms no new progress before aborting.
    #[allow(clippy::too_many_arguments)]
    fn transfer_with_fresh_grant(
        &self,
        session: &mut Session,
        node: &Node,
        status: &NodeStatus,
        grant_template: &Grant,
        grant_window: &(dyn Fn() -> (u64, u64) + Sync),
        publisher: &Publisher,
        source: &Node,
        directory: &str,
        files: &[RankFile],
        streams: u8,
        expected_envelope: Option<[u8; 32]>,
        tensor_parallel: Option<u32>,
        deployment_id: Option<&str>,
        binary: Option<(&str, &[u8])>,
        stage_only: bool,
    ) -> Result<(), Failure> {
        let peer_transfer = source.public_key != node.public_key;
        let mut prev_held = 0usize;
        let mut check_preconditions = true;
        loop {
            let (issued, expires) = grant_window();
            let signed = self.sign_grant_window(grant_template, issued, expires)?;
            match transfer(
                session,
                node,
                status,
                &signed,
                publisher,
                source,
                directory,
                files,
                streams,
                expected_envelope,
                tensor_parallel,
                deployment_id,
                check_preconditions,
            ) {
                Ok(()) => return Ok(()),
                Err(error) if peer_transfer && error.to_string() == GRANT_EXPIRED => {
                    let (reconnected, _) = self.node_session(node)?;
                    *session = reconnected;
                    if let Some((bin_name, bin_bytes)) = binary
                        && !stage_only
                        && !have(
                            session,
                            "binary",
                            bin_name,
                            bin_bytes.len() as u64,
                            None,
                            None,
                            None,
                        )?
                    {
                        put(
                            session,
                            "binary",
                            bin_name,
                            bin_bytes.len() as u64,
                            &mut &bin_bytes[..],
                        )?;
                    }
                    let mut held = 0usize;
                    for file in files {
                        if have(
                            session,
                            "core",
                            &format!("{directory}/{}", file.name),
                            file.size,
                            None,
                            None,
                            None,
                        )? {
                            held += 1;
                        }
                    }
                    if held <= prev_held {
                        return Err(error);
                    }
                    eprintln!(
                        "{}: transfer grant expired after staging {held}/{} files; refreshing grant and resuming",
                        node.name,
                        files.len()
                    );
                    prev_held = held;
                    check_preconditions = false;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Print a launched group's output until every rank exits. The first Ctrl-C stops rank zero,
    /// a second stops every peer at once, and a third returns without waiting.
    fn supervise(&self, launch: Launch) -> Result<(), Failure> {
        let group = launch.grant.group;
        let nodes: Vec<Node> = launch.ranks.iter().map(|(node, _)| node.clone()).collect();
        let events = follow(
            launch
                .ranks
                .into_iter()
                .enumerate()
                .map(|(rank, (node, session))| (rank, node.name, session))
                .collect(),
        );
        catch_interrupts();
        let mut ended: BTreeMap<usize, Result<i32, String>> = BTreeMap::new();
        let mut rank_zero_exit: Option<Instant> = None;
        let mut interrupts = 0;
        let mut peers_stopped = false;
        while ended.len() < nodes.len() {
            match events.recv_timeout(Duration::from_millis(250)) {
                Ok(end) => {
                    report_end(&end);
                    if end.rank == 0 && end.result.is_ok() {
                        rank_zero_exit = Some(Instant::now());
                    }
                    ended.insert(end.rank, end.result);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            if interrupted() {
                interrupts += 1;
                match interrupts {
                    1 => {
                        eprintln!(
                            "stopping group {group}: rank 0 drains first; Ctrl-C again stops every rank now"
                        );
                        self.request_stop(&nodes[0], &group);
                    }
                    2 => {
                        eprintln!(
                            "stopping every rank of group {group}; Ctrl-C again leaves without waiting"
                        );
                        for (rank, node) in nodes.iter().enumerate().skip(1) {
                            if !ended.contains_key(&rank) {
                                self.request_stop(node, &group);
                            }
                        }
                        peers_stopped = true;
                    }
                    _ => {
                        return Err(format!("left group {group} before every rank exited").into());
                    }
                }
            }
            if !peers_stopped && rank_zero_exit.is_some_and(|t| t.elapsed() >= PEER_GRACE) {
                peers_stopped = true;
                for (rank, node) in nodes.iter().enumerate().skip(1) {
                    if !ended.contains_key(&rank) {
                        eprintln!(
                            "rank {rank} on {} still runs 30 seconds after rank 0 exited; stopping it",
                            node.name
                        );
                        self.request_stop(node, &group);
                    }
                }
            }
        }
        let failed: Vec<String> = nodes
            .iter()
            .enumerate()
            .filter_map(|(rank, node)| match ended.get(&rank) {
                Some(Ok(0)) => None,
                Some(Ok(code)) => Some(format!(
                    "rank {rank} on {} exited with status {code}",
                    node.name
                )),
                Some(Err(error)) => Some(format!("rank {rank} on {}: {error}", node.name)),
                None => Some(format!("rank {rank} on {}: exit not observed", node.name)),
            })
            .collect();
        if failed.is_empty() {
            eprintln!("group {group} exited");
            Ok(())
        } else {
            Err(format!("group {group}: {}", failed.join("; ")).into())
        }
    }

    // ---- attaching and stopping ----------------------------------------------------------------

    /// Remove a named definition and its stopped runs, or one exact run without its definition.
    pub fn remove(&mut self, name: &str) -> Result<(), Failure> {
        // Inspect every paired node before deleting anything. An unreachable node may still run
        // this name, so partial visibility cannot authorize forgetting its saved definition.
        let statuses = all(parallel(&self.orbit.node, |_, node| {
            self.node_status(node, None)
        }))?;
        let mut runs = Vec::new();
        for (node, status) in self.orbit.node.iter().zip(&statuses) {
            for group in status
                .groups
                .iter()
                .filter(|group| group.id == name || group.name == name)
            {
                if group.running {
                    return Err(format!(
                        "group {} is running on {}; stop it before removing it",
                        group.id, node.name
                    )
                    .into());
                }
                runs.push((node.clone(), group.id.clone()));
            }
        }
        if runs.is_empty() && self.orbit.group(name).is_none() {
            return Err(format!("no saved group or retained run named {name}").into());
        }
        for (node, id) in &runs {
            let (mut session, _) = self.node_session(node)?;
            session.request(frame::REMOVE, &json!({"group": id}))?;
        }
        let _lock = super::store::OrbitFileLock::acquire(&self.orbit_path)?;
        let mut orbit = Orbit::load(&self.orbit_path)?;
        let before = orbit.group.len();
        orbit.group.retain(|group| group.name != name);
        if before != orbit.group.len() {
            orbit.save(&self.orbit_path)?;
        }
        self.orbit = orbit;
        eprintln!("removed {name}; model cores remain cached");
        Ok(())
    }

    /// Follow the groups on a cluster's nodes, or the group named `group`: retained output,
    /// then live output until every rank exits. Ctrl-C detaches and leaves the groups running.
    pub fn attach(&self, cluster: Option<&str>, group: Option<&str>) -> Result<(), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let attached = parallel(&nodes, |_, node| {
            (|| -> Result<Vec<(usize, String, Session)>, Failure> {
                let status = self.query_status(node, None)?;
                let mut ranks = Vec::new();
                for g in status
                    .groups
                    .iter()
                    .filter(|g| group.is_none_or(|name| g.name == name || g.id == name))
                {
                    let (mut session, _) = self.node_session(node)?;
                    session.request(frame::ATTACH, &json!({"group": g.id}))?;
                    ranks.push((g.rank, node.name.clone(), session));
                }
                Ok(ranks)
            })()
            .map_err(|e| at(&node.name, e))
        });
        let mut ranks = Vec::new();
        for result in attached {
            match result {
                Ok(found) => ranks.extend(found),
                Err(error) => eprintln!("{error}"),
            }
        }
        if ranks.is_empty() {
            return Err(format!("no node of cluster {name} has run a group").into());
        }
        let count = ranks.len();
        let events = follow(ranks);
        catch_interrupts();
        let mut ended = 0;
        while ended < count {
            match events.recv_timeout(Duration::from_millis(250)) {
                Ok(end) => {
                    report_end(&end);
                    ended += 1;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if interrupted() {
                        eprintln!("detached from cluster {name}; its group keeps running");
                        return Ok(());
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(())
    }

    /// Stop the groups running on a cluster's nodes, or the group named `group`, rank zero
    /// first.
    pub fn stop(&self, cluster: Option<&str>, group: Option<&str>) -> Result<(), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let mut groups: BTreeMap<String, Vec<(usize, Node)>> = BTreeMap::new();
        let results = parallel(&nodes, |_, node| self.node_status(node, None));
        for (node, result) in nodes.iter().zip(results) {
            match result {
                Ok(status) => {
                    for g in status
                        .running()
                        .filter(|g| group.is_none_or(|name| g.name == name || g.id == name))
                    {
                        groups
                            .entry(g.id.clone())
                            .or_default()
                            .push((g.rank, node.clone()));
                    }
                }
                Err(error) => eprintln!("{error}"),
            }
        }
        if groups.is_empty() {
            eprintln!("no group runs on cluster {name}");
            return Ok(());
        }
        for (group, mut members) in groups {
            members.sort_by_key(|(rank, _)| *rank);
            self.stop_group(&group, &members)?;
            eprintln!("group {group} stopped");
        }
        Ok(())
    }

    /// Stop a group given its members as (rank, node): STOP rank zero and wait for it to exit,
    /// then STOP the peers still running 30 seconds later. Ctrl-C while rank zero drains stops
    /// the peers at once.
    pub fn stop_group(&self, group: &str, members: &[(usize, Node)]) -> Result<(), Failure> {
        catch_interrupts();
        let peers: Vec<&Node> = members
            .iter()
            .filter(|(rank, _)| *rank != 0)
            .map(|(_, node)| node)
            .collect();
        let mut grace = Duration::ZERO;
        if let Some((_, zero)) = members.iter().find(|(rank, _)| *rank == 0) {
            let stopping = self.send_stop(zero, group).unwrap_or_else(|error| {
                eprintln!("{error}");
                false
            });
            if stopping {
                eprintln!(
                    "stopping rank 0 on {}; waiting up to {}s for it to drain (Ctrl-C stops every rank now)",
                    zero.name,
                    RANK_ZERO_STOP_TIMEOUT.as_secs()
                );
                grace = PEER_GRACE;
                let deadline = Instant::now() + RANK_ZERO_STOP_TIMEOUT;
                loop {
                    match self.group_running(zero, group) {
                        Ok(true) => {}
                        Ok(false) => {
                            eprintln!("rank 0 on {} exited", zero.name);
                            break;
                        }
                        Err(error) => {
                            eprintln!("{error}");
                            break;
                        }
                    }
                    if interrupted() {
                        grace = Duration::ZERO;
                        break;
                    }
                    if Instant::now() >= deadline {
                        eprintln!(
                            "rank 0 on {} did not exit within {}s; stopping peers now",
                            zero.name,
                            RANK_ZERO_STOP_TIMEOUT.as_secs()
                        );
                        grace = Duration::ZERO;
                        break;
                    }
                    thread::sleep(Duration::from_secs(1));
                }
            }
        }
        let running = self.wait_for_exit(group, &peers, grace);
        for node in &running {
            self.request_stop(node, group);
        }
        let remaining = self.wait_for_exit(group, &running, PEER_GRACE);
        if remaining.is_empty() {
            Ok(())
        } else {
            let names: Vec<&str> = remaining.iter().map(|n| n.name.as_str()).collect();
            Err(format!("group {group} still runs on {}", names.join(", ")).into())
        }
    }

    /// Poll `nodes` until none runs `group`, `limit` passes, or Ctrl-C; returns those still
    /// running. A node that cannot be queried counts as not running.
    fn wait_for_exit<'a>(&self, group: &str, nodes: &[&'a Node], limit: Duration) -> Vec<&'a Node> {
        let deadline = Instant::now() + limit;
        let mut running = nodes.to_vec();
        loop {
            running.retain(|node| {
                self.group_running(node, group).unwrap_or_else(|error| {
                    eprintln!("{error}");
                    false
                })
            });
            if running.is_empty() || Instant::now() >= deadline || interrupted() {
                return running;
            }
            thread::sleep(Duration::from_secs(1));
        }
    }

    fn group_running(&self, node: &Node, group: &str) -> Result<bool, Failure> {
        Ok(self
            .node_status(node, None)?
            .running()
            .any(|g| g.id == group))
    }

    /// Send STOP for `group` to a node; whether the node's rank was running.
    pub fn send_stop(&self, node: &Node, group: &str) -> Result<bool, Failure> {
        (|| -> Result<bool, Failure> {
            let (mut session, _) = self.node_session(node)?;
            let reply: Value =
                serde_json::from_slice(&session.request(frame::STOP, &json!({"group": group}))?)?;
            Ok(reply["stopped"].as_bool().unwrap_or(false))
        })()
        .map_err(|e| at(&node.name, e))
    }

    fn request_stop(&self, node: &Node, group: &str) {
        if let Err(error) = self.send_stop(node, group) {
            eprintln!("{error}");
        }
    }

    /// Discover running rank-zero nodes matching `cluster` and optional `group` filter.
    fn running_group_rank_zeros(
        &self,
        cluster: Option<&str>,
        group: Option<&str>,
    ) -> Result<(String, Vec<(String, Node)>), Failure> {
        let (name, nodes) = self.cluster(cluster)?;
        let mut groups: BTreeMap<String, Vec<(usize, Node)>> = BTreeMap::new();
        let results = parallel(&nodes, |_, node| self.node_status(node, None));
        for (node, result) in nodes.iter().zip(results) {
            match result {
                Ok(status) => {
                    for g in status
                        .running()
                        .filter(|g| group.is_none_or(|target| g.name == target || g.id == target))
                    {
                        groups
                            .entry(g.id.clone())
                            .or_default()
                            .push((g.rank, node.clone()));
                    }
                }
                Err(error) => eprintln!("{error}"),
            }
        }
        if groups.is_empty() {
            if let Some(target) = group {
                return Err(format!("no running group {target:?} on cluster {name}").into());
            }
            return Ok((name, Vec::new()));
        }
        let mut rank_zeros = Vec::with_capacity(groups.len());
        for (group_id, members) in groups {
            let Some((_, zero)) = members.into_iter().find(|(rank, _)| *rank == 0) else {
                return Err(
                    format!("group {group_id} has no running rank 0 on cluster {name}").into(),
                );
            };
            rank_zeros.push((group_id, zero));
        }
        Ok((name, rank_zeros))
    }

    /// Put running groups on a cluster's nodes (or the matching `group`) to sleep via rank zero.
    pub fn sleep(
        &self,
        cluster: Option<&str>,
        group: Option<&str>,
        level: u8,
        timeout_seconds: u64,
    ) -> Result<(), Failure> {
        let (name, groups) = self.running_group_rank_zeros(cluster, group)?;
        if groups.is_empty() {
            eprintln!("no group runs on cluster {name}");
            return Ok(());
        }
        for (group_id, zero) in groups {
            let reply = self.send_sleep(&zero, &group_id, level, timeout_seconds)?;
            let reclaimed = reply["reclaimed_bytes"].as_u64().unwrap_or(0);
            let backup = reply["host_backup_bytes"].as_u64().unwrap_or(0);
            let elapsed = reply["elapsed_ms"].as_u64().unwrap_or(0);
            if backup > 0 {
                eprintln!(
                    "group {group_id} sleeping (level {level}): reclaimed {}, backed up {} to host RAM ({elapsed} ms)",
                    gib(reclaimed),
                    gib(backup),
                );
            } else {
                eprintln!(
                    "group {group_id} sleeping (level {level}): reclaimed {} ({elapsed} ms)",
                    gib(reclaimed),
                );
            }
        }
        Ok(())
    }

    /// Wake sleeping groups on a cluster's nodes (or the matching `group`) via rank zero.
    pub fn wake(&self, cluster: Option<&str>, group: Option<&str>) -> Result<(), Failure> {
        let (name, groups) = self.running_group_rank_zeros(cluster, group)?;
        if groups.is_empty() {
            eprintln!("no group runs on cluster {name}");
            return Ok(());
        }
        for (group_id, zero) in groups {
            let reply = self.send_wake(&zero, &group_id)?;
            let restored = reply["restored_bytes"].as_u64().unwrap_or(0);
            let elapsed = reply["elapsed_ms"].as_u64().unwrap_or(0);
            eprintln!(
                "group {group_id} awake: restored {} ({elapsed} ms)",
                gib(restored),
            );
        }
        Ok(())
    }

    /// Send SLEEP for `group` to its rank-zero node.
    pub fn send_sleep(
        &self,
        node: &Node,
        group: &str,
        level: u8,
        timeout_seconds: u64,
    ) -> Result<Value, Failure> {
        (|| -> Result<Value, Failure> {
            let (mut session, hello) = self.node_session(node)?;
            hello.require_sleep()?;
            let body = session.request(
                frame::SLEEP,
                &json!({
                    "group": group,
                    "level": level,
                    "timeout_seconds": timeout_seconds,
                }),
            )?;
            Ok(serde_json::from_slice(&body)?)
        })()
        .map_err(|e| at(&node.name, e))
    }

    /// Send WAKE for `group` to its rank-zero node.
    pub fn send_wake(&self, node: &Node, group: &str) -> Result<Value, Failure> {
        (|| -> Result<Value, Failure> {
            let (mut session, hello) = self.node_session(node)?;
            hello.require_sleep()?;
            let body = session.request(frame::WAKE, &json!({"group": group}))?;
            Ok(serde_json::from_slice(&body)?)
        })()
        .map_err(|e| at(&node.name, e))
    }

    /// Browse `_flare-agent._tcp.local.` for `timeout_secs` and print discovered agents.
    pub fn discover(timeout_secs: u64) -> Result<(), Failure> {
        let timeout = Duration::from_secs(timeout_secs.max(1));
        let agents = flare::mdns::discover_agents(timeout)
            .map_err(|error| Failure::from(format!("mDNS discovery failed: {error}")))?;
        println!("{}", super::phase2::format_discovered_agents(&agents));
        Ok(())
    }

    /// Check RoCE fabric routes and exercise planned rails across a cluster's idle agents.
    /// With `roce_ring`, proposes a physical ring order and (with `write`) stores it in the
    /// cluster definition of the orbit file.
    pub fn check(
        &mut self,
        cluster: Option<&str>,
        shape: crate::cluster::Shape,
        switch_only: bool,
        write: bool,
    ) -> Result<super::phase2::FabricPlan, Failure> {
        if write && !matches!(shape, crate::cluster::Shape::Ring | crate::cluster::Shape::HairpinRing) {
            return Err("--write requires --roce-ring".into());
        }
        let (cluster_name, nodes) = self.cluster(cluster)?;
        shape.validate_serving_world(nodes.len())?;
        let records = all(parallel(&nodes, |_, node| {
            let (mut session, _) = self.node_session(node)?;
            session.request(frame::FABRIC, &json!({}))
        }))?;
        let names: Vec<String> = nodes.iter().map(|n| n.name.clone()).collect();
        let plan = super::phase2::analyze_fabric(&names, &records, shape, switch_only)?;

        println!("cluster {cluster_name} ({})", shape.name());
        if let Some(proposed) = &plan.proposed_order {
            println!("proposed ring order: {}", proposed.join(" -> "));
        } else {
            println!("node order: {}", plan.order.join(" -> "));
        }
        if !plan.unlinked.is_empty() {
            println!("endpoints sharing no subnet:");
            for ep in &plan.unlinked {
                println!("  {} {} {}", ep.node, ep.device, ep.address);
            }
        }
        if !plan.planned.is_empty() {
            println!("planned rails ({}):", plan.planned.len());
            for rail in &plan.planned {
                println!(
                    "  r{} {} ({} {}) -> r{} {} ({} {})",
                    rail.from_rank,
                    rail.from_node,
                    rail.local_device,
                    rail.local_ip,
                    rail.to_rank,
                    rail.to_node,
                    rail.remote_device,
                    rail.remote_ip
                );
            }
        }
        if !plan.missing.is_empty() {
            println!("missing links ({}):", plan.missing.len());
            for miss in &plan.missing {
                println!(
                    "  r{} {} -> r{} {}: {}",
                    miss.from_rank, miss.from_node, miss.to_rank, miss.to_node, miss.reason
                );
            }
        }

        let write_note = if write {
            "; cluster order was not written"
        } else {
            ""
        };
        if let Some(error) = &plan.route_error {
            return Err(format!(
                "fabric check failed: {} routes on {cluster_name}: {error} ({} missing link(s)){write_note}",
                shape.name(),
                plan.missing.len()
            )
            .into());
        }
        if !plan.missing.is_empty() {
            return Err(format!(
                "fabric check found {} missing or unprobeable link(s) on cluster {cluster_name}{write_note}",
                plan.missing.len()
            )
            .into());
        }
        if plan.planned.is_empty() {
            return Err(format!(
                "fabric check planned zero probeable rails on cluster {cluster_name}{write_note}"
            )
            .into());
        }
        // Exercise planned rails via authenticated FABRIC_CHECK on idle nodes.
        let mut probe_failures = Vec::new();
        let ordered_nodes: Vec<Node> =
            plan.permutation.iter().map(|&i| nodes[i].clone()).collect();
        let token = hex(&random(32)?);

        let mut listen_ips_per_rank: Vec<std::collections::BTreeSet<String>> =
            vec![std::collections::BTreeSet::new(); ordered_nodes.len()];
        let mut expected_per_rank: Vec<BTreeMap<String, usize>> =
            vec![BTreeMap::new(); ordered_nodes.len()];
        let mut outgoing_per_rank = vec![0usize; ordered_nodes.len()];
        for rail in &plan.planned {
            let rip = rail.remote_ip.to_string();
            listen_ips_per_rank[rail.to_rank].insert(rip.clone());
            *expected_per_rank[rail.to_rank].entry(rip).or_insert(0) += 1;
            outgoing_per_rank[rail.from_rank] += 1;
        }
        let max_targets_per_rank = outgoing_per_rank.into_iter().max().unwrap_or(1);
        let listener_timeout_secs =
            super::phase2::probe_listener_timeout(max_targets_per_rank).as_secs();

        let release_listeners = || {
            let _ = parallel(&ordered_nodes, |rank, node| -> Result<(), Failure> {
                if listen_ips_per_rank[rank].is_empty() {
                    return Ok(());
                }
                if let Ok((mut session, _)) = self.node_session(node) {
                    let _ = session.request(
                        frame::FABRIC_CHECK,
                        &json!({
                            "action": "release",
                            "token": token,
                        }),
                    );
                }
                Ok(())
            });
        };
        let listener_maps: Vec<BTreeMap<String, u16>> =
            match all(parallel(&ordered_nodes, |rank, node| {
                let ips: Vec<String> = listen_ips_per_rank[rank].iter().cloned().collect();
                if ips.is_empty() {
                    return Ok(BTreeMap::new());
                }
                let (mut session, _) = self.node_session(node)?;
                let reply: Value = serde_json::from_slice(&session.request(
                    frame::FABRIC_CHECK,
                    &json!({
                        "action": "listen",
                        "token": token,
                        "ips": ips,
                        "expected": expected_per_rank[rank],
                        "timeout_secs": listener_timeout_secs,
                    }),
                )?)?;
                let map: BTreeMap<String, u16> =
                    serde_json::from_value(reply["listeners"].clone())?;
                Ok(map)
            })) {
                Ok(maps) => maps,
                Err(error) => {
                    release_listeners();
                    return Err(error);
                }
            };

        let mut targets_per_rank: Vec<Vec<super::phase2::RailProbeTarget>> =
            vec![Vec::new(); ordered_nodes.len()];
        for rail in &plan.planned {
            let rip = rail.remote_ip.to_string();
            let Some(&port) = listener_maps[rail.to_rank].get(&rip) else {
                probe_failures.push(format!(
                    "r{} {} -> r{} {} ({rip}): peer opened no probe listener",
                    rail.from_rank, rail.from_node, rail.to_rank, rail.to_node
                ));
                continue;
            };
            targets_per_rank[rail.from_rank].push(super::phase2::RailProbeTarget {
                from_rank: rail.from_rank,
                to_rank: rail.to_rank,
                from_node: rail.from_node.clone(),
                to_node: rail.to_node.clone(),
                local_device: rail.local_device.clone(),
                local_ip: rail.local_ip.to_string(),
                remote_device: rail.remote_device.clone(),
                remote_ip: rip,
                remote_port: port,
            });
        }

        let probe_result: Result<Vec<Vec<super::phase2::RailProbeOutcome>>, Failure> =
            all(parallel(&ordered_nodes, |rank, node| {
                if targets_per_rank[rank].is_empty() {
                    return Ok(Vec::new());
                }
                let (mut session, _) = self.node_session(node)?;
                let reply: Value = serde_json::from_slice(&session.request(
                    frame::FABRIC_CHECK,
                    &json!({
                        "action": "probe",
                        "token": token,
                        "targets": targets_per_rank[rank],
                    }),
                )?)?;
                let outcomes: Vec<super::phase2::RailProbeOutcome> =
                    serde_json::from_value(reply["results"].clone())?;
                Ok(outcomes)
            }));
        release_listeners();
        let probe_batches = probe_result?;

        let mut all_outcomes = Vec::new();
        println!("rail checks:");
        for batch in probe_batches {
            for outcome in batch {
                if outcome.ok {
                    println!(
                        "  ok   r{} {} ({} {}) -> r{} {} ({} {})  {:.2} ms",
                        outcome.from_rank,
                        outcome.from_node,
                        outcome.local_device,
                        outcome.local_ip,
                        outcome.to_rank,
                        outcome.to_node,
                        outcome.remote_device,
                        outcome.remote_ip,
                        outcome.latency_us.unwrap_or(0) as f64 / 1000.0
                    );
                } else {
                    let reason = outcome.error.as_deref().unwrap_or("probe failed");
                    println!(
                        "  fail r{} {} ({} {}) -> r{} {} ({} {}): {reason}",
                        outcome.from_rank,
                        outcome.from_node,
                        outcome.local_device,
                        outcome.local_ip,
                        outcome.to_rank,
                        outcome.to_node,
                        outcome.remote_device,
                        outcome.remote_ip,
                    );
                }
                all_outcomes.push(outcome);
            }
        }
        probe_failures.extend(super::phase2::verify_probe_completeness(
            &plan.planned,
            &all_outcomes,
        ));

        if !probe_failures.is_empty() {
            return Err(format!(
                "fabric rail probe failed: {}{write_note}",
                probe_failures.join("; ")
            )
            .into());
        }
        if write {
            let lock = super::store::OrbitFileLock::acquire(&self.orbit_path)?;
            let mut orbit = Orbit::load(&self.orbit_path)?;
            let current = orbit.cluster.get_mut(&cluster_name).ok_or_else(|| {
                Failure::from(format!(
                    "cluster {cluster_name:?} was removed while fabric check was running; refusing to recreate it"
                ))
            })?;
            if current.nodes != names {
                return Err(format!(
                    "cluster {cluster_name:?} membership changed during fabric check (expected {:?}, found {:?}); refusing to overwrite",
                    names, current.nodes
                )
                .into());
            }
            current.nodes = plan.order.clone();
            self.save_locked(orbit, &lock)?;
            println!(
                "wrote cluster {cluster_name} ring order: {}",
                plan.order.join(", ")
            );
        }
        Ok(plan)
    }

    /// Run `ignition export` on rank zero and `ignition join` on peer ranks through `PREPARE`.
    pub fn prepare(
        &self,
        recipe: &str,
        cluster: Option<&str>,
        gpu: Option<u32>,
        rendezvous_port: u16,
        export_options: &[String],
    ) -> Result<(), Failure> {
        super::phase2::validate_prepare_export_options(export_options, gpu)?;
        let (cluster_name, nodes) = self.cluster(cluster)?;
        if nodes.is_empty() {
            return Err(format!("cluster {cluster_name} has no nodes").into());
        }
        if nodes.len() > 1 && rendezvous_port == 0 {
            return Err("multi-node preparation requires a non-zero --rendezvous-port".into());
        }

        // 1. Check source identities across every node before launching anything.
        let identities: Vec<(String, String)> = all(parallel(&nodes, |_, node| {
            let (mut session, _) = self.node_session(node)?;
            let reply: Value = serde_json::from_slice(
                &session.request(frame::PREPARE, &json!({"action": "identity"}))?,
            )?;
            let id = reply["source_identity"]
                .as_str()
                .ok_or("PREPARE identity reply lacks source_identity")?
                .to_owned();
            Ok((node.name.clone(), id))
        }))?;
        let agreed = super::phase2::check_source_identities(&identities)?;
        eprintln!(
            "cluster {cluster_name}: preparation source identity verified ({})",
            agreed.get(..12).unwrap_or(&agreed)
        );

        // 2. Resolve rank zero's routable rendezvous address when multi-node.
        let rendezvous = if nodes.len() > 1 {
            let peer_addr = nodes[1].address.clone();
            let status = self.node_status(&nodes[0], Some(&peer_addr))?;
            let host = status.address_toward.unwrap_or_else(|| {
                nodes[0]
                    .address
                    .rsplit_once(':')
                    .map_or(nodes[0].address.as_str(), |(h, _)| h)
                    .to_owned()
            });
            Some(super::phase2::format_rendezvous(&host, rendezvous_port))
        } else {
            None
        };

        // 3. Generate one ephemeral 32-byte token for this preparation only.
        let token = hex(&random(32)?);
        let world = nodes.len();

        // 4. Start rank 0 first, then peer ranks (`ignition join` retries TCP connect to rank 0's
        //    rendezvous via `host_ranks.knock` until it listens). Each start frame binds the
        //    verified source identity so a checkout update between checks is rejected.
        let start_rank = |rank: usize, node: &Node| -> Result<(usize, String, Session), Failure> {
            let (mut session, _) = self.node_session(node)?;
            let request = json!({
                "action": "start",
                "rank": rank,
                "world": world,
                "recipe": if rank == 0 { recipe } else { "" },
                "rendezvous": rendezvous,
                "gpu": gpu,
                "token": token,
                "expected_source_identity": agreed,
                "export_options": if rank == 0 { export_options } else { &[] },
            });
            let _reply = session.request(frame::PREPARE, &request)?;
            Ok((rank, node.name.clone(), session))
        };

        let mut streams = Vec::with_capacity(world);
        streams.push(start_rank(0, &nodes[0]).map_err(|e| at(&nodes[0].name, e))?);
        if world > 1 {
            match all(parallel(&nodes[1..], |offset, node| {
                start_rank(offset + 1, node)
            })) {
                Ok(peers) => streams.extend(peers),
                Err(error) => {
                    // Close rank 0's session explicitly so its disconnect watchdog kills rank 0's
                    // preparation process group instead of leaving it orphaned.
                    drop(streams);
                    return Err(error);
                }
            }
        }

        let cancel_handles: Vec<std::net::TcpStream> = match streams
            .iter()
            .map(|(_, _, s)| s.shutdown_handle())
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(handles) => handles,
            Err(error) => {
                drop(streams);
                return Err(format!("cannot create prepare cancellation handle: {error}").into());
            }
        };
        let ended = follow(streams);
        let mut failed = Vec::new();
        let mut cancelled = false;
        for end in ended {
            match end.result {
                Ok(0) => {}
                Ok(code) => {
                    failed.push(format!(
                        "rank {} ({}) exited with {code}",
                        end.rank, end.node
                    ));
                    if !cancelled {
                        cancelled = true;
                        for handle in &cancel_handles {
                            let _ = handle.shutdown(std::net::Shutdown::Both);
                        }
                    }
                }
                Err(error) => {
                    if !cancelled {
                        failed.push(format!(
                            "rank {} ({}) stream error: {error}",
                            end.rank, end.node
                        ));
                        cancelled = true;
                        for handle in &cancel_handles {
                            let _ = handle.shutdown(std::net::Shutdown::Both);
                        }
                    }
                }
            }
        }
        if !failed.is_empty() {
            return Err(format!("preparation failed: {}", failed.join("; ")).into());
        }
        eprintln!(
            "preparation complete on cluster {cluster_name}; exported core stays on {}",
            nodes[0].name
        );
        Ok(())
    }

    /// Reconcile saved `[[group]]` definitions in the orbit file against live agent groups.
    /// Stops removed or changed groups before starting replacements so released GPUs are
    /// available to placement. With `dry_run`, prints the plan without stopping or starting.
    pub fn apply(
        &mut self,
        dry_run: bool,
        run_args: &crate::cli::Run,
    ) -> Result<super::phase2::ReconcilePlan, Failure> {
        self.apply_with_previews(dry_run, run_args)
            .map(|(plan, _)| plan)
    }

    fn apply_with_previews(
        &mut self,
        dry_run: bool,
        run_args: &crate::cli::Run,
    ) -> Result<
        (
            super::phase2::ReconcilePlan,
            Vec<(String, super::phase2::PlacementPreview)>,
        ),
        Failure,
    > {
        let _apply_lock = if !dry_run {
            let lock =
                super::store::OrbitFileLock::acquire_suffix(&self.orbit_path, ".apply.lock")?;
            self.orbit = Orbit::load(&self.orbit_path)?;
            Some(lock)
        } else {
            None
        };
        if self.orbit.node.is_empty() {
            return Err("the orbit file lists no paired nodes".into());
        }
        let nodes = self.orbit.node.clone();
        let statuses = all(parallel(&nodes, |_, node| {
            self.query_status_with_sync(node, None, !dry_run)
        }))?;
        let legacy_nodes: Vec<&str> = nodes
            .iter()
            .zip(&statuses)
            .filter(|(_, s)| !s.supports_spec_digest)
            .map(|(n, _)| n.name.as_str())
            .collect();
        if !dry_run && !legacy_nodes.is_empty() {
            return Err(format!(
                "live reconciliation requires agents reporting spec_digest; upgrade agents on: {}",
                legacy_nodes.join(", ")
            )
            .into());
        }
        let desired = self.orbit.group.clone();
        let plan = super::phase2::build_reconcile_plan(
            &desired,
            &nodes,
            &statuses,
            &self.key.public().to_hex(),
        );

        let stop_ids: std::collections::BTreeSet<String> =
            plan.stop.iter().map(|(g, _)| g.id.clone()).collect();
        let post_stop_display = super::phase2::simulate_post_stop_statuses(&statuses, &stop_ids);
        let node_names: Vec<String> = nodes.iter().map(|n| n.name.clone()).collect();

        // Abort live reconciliation on conflicts BEFORE resolving any cores or issuing DOWNLOADs.
        if !dry_run && !plan.conflicts.is_empty() {
            println!(
                "{}",
                super::phase2::format_reconcile_plan(&plan, &[], &node_names, &post_stop_display)
            );
            let conflicts: Vec<String> = plan
                .conflicts
                .iter()
                .map(|(g, reason)| format!("{} [{}]: {reason}", g.name, g.id))
                .collect();
            return Err(format!(
                "reconciliation aborted before stopping running groups: {}",
                conflicts.join("; ")
            )
            .into());
        }

        let mut simulated = post_stop_display.clone();

        // Compute placement preview on post-stop simulated statuses for every planned start.
        // During `--dry-run`, repository-backed specs validate candidate nodes and revision
        // inference from status alone without dispatching `frame::DOWNLOAD` RPCs, and local/node
        // cores verify without persisting publisher trust or pushing `CONTROLLERS` updates.
        let mut placements_preview: Vec<(String, super::phase2::PlacementPreview)> = Vec::new();
        for spec in &plan.start {
            if let Err(error) = read_executable(spec.executable.as_deref()) {
                placements_preview.push((
                    spec.name.clone(),
                    super::phase2::PlacementPreview::Failed(error.to_string()),
                ));
                continue;
            }
            let mut preview_args = run_args.clone();
            apply_spec_trust_options(&mut preview_args, spec);
            let overrides = preview_args.serving.rank_options(crate::cluster::Shape::Mesh);
            let serving = group_serving(Some(spec), &overrides);
            if let Err(error) = merge_launch_serving_into_run_args(&mut preview_args, &serving) {
                placements_preview.push((
                    spec.name.clone(),
                    super::phase2::PlacementPreview::Failed(error.to_string()),
                ));
                continue;
            }
            let (cand_nodes, cand_statuses) =
                match filter_candidate_pool(&nodes, &simulated, &spec.nodes) {
                    Ok(filtered) => filtered,
                    Err(error) => {
                        placements_preview.push((
                            spec.name.clone(),
                            super::phase2::PlacementPreview::Failed(error.to_string()),
                        ));
                        continue;
                    }
                };
            let verify_weights = preview_args.serving.verify_weights
                || serving.iter().any(|a| a == "--verify-weights");
            if crate::hub::is_repository(Path::new(&spec.core)) && dry_run {
                let preview = match repository_revision(
                    &spec.core,
                    &preview_args.hub,
                    &cand_statuses,
                    &spec.gpus,
                )
                .and_then(|revision| {
                    let target =
                        select_repository_node(&cand_nodes, &cand_statuses, &spec.gpus)?;
                    Ok((revision, target.name.clone()))
                }) {
                    Ok((revision, target_name)) => super::phase2::PlacementPreview::Deferred(
                        format!(
                            "deferred during --dry-run (would resolve {} at revision {} via {}; no download performed)",
                            spec.core, revision, target_name
                        ),
                    ),
                    Err(error) => super::phase2::PlacementPreview::Failed(error.to_string()),
                };
                placements_preview.push((spec.name.clone(), preview));
                continue;
            }
            let pool_ctx = PoolPlacementContext {
                nodes: &cand_nodes,
                statuses: &cand_statuses,
                gpus: &spec.gpus,
                candidates: &spec.nodes,
            };
            let resolved = if crate::hub::is_repository(Path::new(&spec.core)) {
                self.resolve_repository(
                    &spec.core,
                    &nodes,
                    &simulated,
                    &spec.gpus,
                    &spec.nodes,
                    &mut preview_args,
                    verify_weights,
                )
            } else {
                self.resolve_core_with(
                    &spec.core,
                    &mut preview_args,
                    ResolveCoreOptions {
                        verify_weights,
                        pool: Some(&pool_ctx),
                        readonly: dry_run,
                        ..Default::default()
                    },
                )
            };
            match resolved {
                Ok(core) => {
                    if let Err(error) = group_shape(Some(spec), false, false, false, false)
                        .and_then(|(ring, chain, proxy)| validate_roce_group(
                            core.needs.multi_host, core.ranks.len(), ring, chain, proxy,
                            false, core.needs.requires_closed_ring_proxy,
                        ))
                    {
                        placements_preview.push((spec.name.clone(), super::phase2::PlacementPreview::Failed(error.to_string())));
                        continue;
                    }
                    let length = core.files[0].size;
                    let complete_directory = format!("{}-{length}", core.export);
                    let rank_directories = (0..core.needs.rank_bytes.len())
                        .map(|rank| format!("{}-{length}-rank{rank}", core.export))
                        .collect();
                    let source_node = match &core.holder {
                        Holder::Node { node, .. } => Some(node.name.clone()),
                        Holder::Controller { .. } => None,
                    };
                    let constraints = plan::Constraints {
                        nodes: spec.nodes.clone(),
                        gpus: spec.gpus.clone(),
                    };
                    let preview_load_options = preview_args.load_options();
                    match plan_resolved_core(
                        &core,
                        &node_names,
                        &simulated,
                        &constraints,
                        &preview_load_options,
                        complete_directory,
                        rank_directories,
                        source_node,
                    ) {
                        Ok(placed) => {
                            let sim_id = format!("planned-{}", spec.name);
                            let host_debits = reserved_host_bytes_for_placement(
                                &core,
                                &placed,
                                &simulated,
                                &preview_load_options,
                            );
                            crate::orbit::phase2::simulate_reserve_placement(
                                &mut simulated,
                                &sim_id,
                                &spec.name,
                                &placed,
                                &host_debits,
                            );
                            placements_preview.push((
                                spec.name.clone(),
                                super::phase2::PlacementPreview::Planned(placed),
                            ));
                        }
                        Err(error) => {
                            placements_preview.push((
                                spec.name.clone(),
                                super::phase2::PlacementPreview::Failed(error.to_string()),
                            ));
                        }
                    }
                }
                Err(error) => {
                    placements_preview.push((
                        spec.name.clone(),
                        super::phase2::PlacementPreview::Failed(error.to_string()),
                    ));
                }
            }
        }

        println!(
            "{}",
            super::phase2::format_reconcile_plan(
                &plan,
                &placements_preview,
                &node_names,
                &post_stop_display
            )
        );
        if dry_run {
            return Ok((plan, placements_preview));
        }

        let placement_errors: Vec<String> = placements_preview
            .iter()
            .filter_map(|(name, res)| match res {
                super::phase2::PlacementPreview::Failed(e) => Some(format!("{name}: {e}")),
                _ => None,
            })
            .collect();
        if !placement_errors.is_empty() {
            return Err(format!(
                "reconciliation aborted before stopping running groups: {}",
                placement_errors.join("; ")
            )
            .into());
        }

        // Acquire OrbitFileLock and re-verify orbit.toml immediately before destructive actions,
        // holding the exclusive file lock across every STOP so no cooperating writer can mutate
        // orbit.toml between validation and STOP. Release before START (`self.run`).
        let stop_lock = if !plan.stop.is_empty() || !plan.start.is_empty() {
            let lock = super::store::OrbitFileLock::acquire(&self.orbit_path)?;
            let current = Orbit::load(&self.orbit_path)?;
            if current.group != desired || current.node != self.orbit.node {
                return Err(
                    "orbit.toml changed during apply; refusing to stop running groups (re-run `flare orbit apply`)"
                        .into(),
                );
            }
            Some(lock)
        } else {
            None
        };

        // 1. Stops always precede starts so released GPUs are free for replacement placement.
        for (group, _) in &plan.stop {
            let members: Vec<(usize, Node)> = group
                .members
                .iter()
                .map(|(rank, node, _)| (*rank, node.clone()))
                .collect();
            self.stop_group(&group.id, &members)?;
            eprintln!("group {} [{}] stopped", group.name, group.id);
        }
        drop(stop_lock);

        // 2. Start every missing or replaced saved group (detached so all groups reconcile).
        // Re-verify each spec against on-disk orbit.toml under OrbitFileLock immediately before
        // launch so a concurrent removal or edit cannot launch a stale definition.
        // Collect errors across specs so one transient failure does not leave later groups unstarted.
        let mut start_failures = Vec::new();
        for spec in &plan.start {
            let checked = (|| -> Result<Orbit, Failure> {
                let _check_lock = super::store::OrbitFileLock::acquire(&self.orbit_path)?;
                let current = Orbit::load(&self.orbit_path)?;
                if current.group.iter().find(|g| g.name == spec.name) != Some(spec) {
                    return Err(
                        "saved group definition changed or was removed during apply; skipping stale launch"
                            .into(),
                    );
                }
                Ok(current)
            })();
            match checked {
                Ok(current) => self.orbit = current,
                Err(error) => {
                    start_failures.push(format!("{}: {error}", spec.name));
                    continue;
                }
            }
            let mut launch_args = run_args.clone();
            apply_spec_trust_options(&mut launch_args, spec);
            let verify_weights = launch_args.serving.verify_weights
                || spec.serving.iter().any(|a| a == "--verify-weights");
            if let Err(error) = self.run(
                None,
                None,
                RunOptions {
                    name: Some(spec.name.clone()),
                    persistent: false,
                    nodes: Vec::new(),
                    dry_run: false,
                    gpus: Vec::new(),
                    serving: Vec::new(),
                    config_memory_limit: None,
                    rank_zero: Vec::new(),
                    roce_ring: false,
                    transfer_streams: None,
                    roce_chain: false,
                    roce_proxy: false,
                    executable: None,
                    detach: true,
                    verify_weights,
                    run_args: launch_args,
                    spec_digest_override: Some(spec.digest()),
                },
            ) {
                start_failures.push(format!("{}: {error}", spec.name));
            }
        }
        if !start_failures.is_empty() {
            return Err(format!(
                "reconciliation failed to start {} group(s): {}",
                start_failures.len(),
                start_failures.join("; ")
            )
            .into());
        }
        Ok((plan, placements_preview))
    }
}

/// Apply a saved `[[group]]` definition's trust configuration to `RunArgs` so `apply` dry-run
/// preview and live launch always evaluate identical publisher keys and trust store paths.
fn apply_spec_trust_options(args: &mut crate::cli::Run, spec: &GroupSpec) {
    if !spec.publisher_keys.is_empty() {
        args.serving.publisher_keys = spec.publisher_keys.clone();
    }
    if let Some(trust_store) = &spec.trust_store {
        args.serving.trust_store = Some(trust_store.clone());
    }
}

/// Merge the saved rank arguments and CLI overrides before parsing them for placement or launch.
fn group_serving(spec: Option<&GroupSpec>, overrides: &[String]) -> Vec<String> {
    let mut serving = spec.map_or_else(Vec::new, |s| s.serving.clone());
    serving.extend_from_slice(overrides);
    strip_shape_flags(&mut serving);
    deduplicate_tensor_parallel(&mut serving);
    deduplicate_option(&mut serving, "--deployment");
    deduplicate_option_pair(&mut serving, "--mtp-verification-token-budget", "--mtp-max-verification-token-budget");
    serving
}

fn strip_shape_flags(serving: &mut Vec<String>) {
    serving.retain(|arg| !matches!(arg.as_str(), "--roce-ring" | "--roce-chain" | "--roce-proxy" | "--roce-hairpin"));
}

/// A saved group's structured topology fields override any topology flags in its serving words.
fn group_shape(spec: Option<&GroupSpec>, ring: bool, chain: bool, proxy: bool, hairpin: bool)
    -> Result<(bool, bool, bool), Failure>
{
    let saved = spec.map(|s| crate::cluster::Shape::from_persisted(s.roce_ring, s.roce_chain, s.roce_hairpin)).transpose()?;
    let (ring, chain, proxy) = if ring || chain {
        (ring, chain, proxy)
    } else {
        (spec.is_some_and(|s| s.roce_ring), spec.is_some_and(|s| s.roce_chain),
         proxy || (!hairpin && saved.is_some_and(|s| s.relays())))
    };
    validate_roce_proxy(ring, chain, proxy)?;
    if hairpin && !ring && !chain {
        return Err("--roce-hairpin requires --roce-ring or --roce-chain".into());
    }
    Ok((ring, chain, proxy))
}

/// Compute per-rank async-transfer host reservation matching `helios::runtime_core::memory::async_transfer_device_reserve_from_specs`.
fn async_transfer_host_reserve_for_channels(
    channels: &[(u32, u64)],
    host_ram_available: u64,
    host_ram_total: u64,
    local_ranks: usize,
    pool_ram_limit: Option<runtime_core::PoolMemoryLimit>,
    integrated: bool,
) -> u64 {
    const MAX_BOUNCE_SLOT_BYTES: u64 = 32 << 20;
    const MAX_BOUNCE_POOL_BYTES: u64 = 16 * MAX_BOUNCE_SLOT_BYTES;
    const HOST_POOL_ALIGNMENT: u64 = 2 << 20;
    const ASYNC_TRANSFER_DEVICE_MARGIN_BYTES: u64 = 256 << 20;

    if channels.is_empty() {
        return 0;
    }
    let total_bounce = channels.iter().fold(0u64, |acc, &(alignment, _)| {
        let align = u64::from(alignment);
        let bounce = if align == 0 || !align.is_power_of_two() || align > MAX_BOUNCE_SLOT_BYTES {
            0
        } else {
            MAX_BOUNCE_POOL_BYTES
        };
        acc.saturating_add(bounce)
    });
    let cap_bytes = |limit: runtime_core::PoolMemoryLimit, avail: u64, total: u64| match limit.0 {
        MemoryLimit::Bytes(bytes) => bytes,
        MemoryLimit::Reserve(reserve) => avail.saturating_sub(reserve),
        MemoryLimit::Fraction(fraction) => ((total as f64) * fraction).floor().max(0.0) as u64,
    };
    let ranks = local_ranks.max(1) as u64;
    let cap = if integrated {
        match pool_ram_limit {
            None => 0,
            Some(limit) => {
                let fixed_cost = total_bounce
                    .saturating_add(total_bounce.div_ceil(512))
                    .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES);
                let max_host_dram = host_ram_available.saturating_sub(fixed_cost);
                let max_host_pool = ((u128::from(max_host_dram) * 512) / 513) as u64;
                cap_bytes(limit, host_ram_available, host_ram_total).min(max_host_pool)
            }
        }
    } else {
        let host_bounce = total_bounce.saturating_mul(ranks);
        let max_host_pool = (host_ram_available / ranks).saturating_sub(total_bounce);
        match pool_ram_limit {
            Some(limit) => {
                let host_cap = match limit.0 {
                    MemoryLimit::Reserve(reserve) => host_ram_available
                        .saturating_sub(host_bounce)
                        .saturating_sub(reserve),
                    _ => cap_bytes(limit, host_ram_available, host_ram_total),
                };
                (host_cap / ranks).min(max_host_pool)
            }
            None => max_host_pool,
        }
    };
    let mut remaining = cap;
    let mut host_pools = 0u64;
    for &(_, max_host_pool_bytes) in channels {
        let aligned = (remaining.min(max_host_pool_bytes) / HOST_POOL_ALIGNMENT)
            .saturating_mul(HOST_POOL_ALIGNMENT);
        remaining = remaining.saturating_sub(aligned);
        host_pools = host_pools.saturating_add(aligned);
    }
    let pinned = host_pools.saturating_add(total_bounce);
    if integrated {
        pinned
            .saturating_add(pinned.div_ceil(512))
            .saturating_add(ASYNC_TRANSFER_DEVICE_MARGIN_BYTES)
    } else {
        pinned
    }
}

/// Estimate the shared host RAM debited by each planned placement for sequential `apply()` preview
/// starts, mirroring runtime per-host `--pool-ram` division, bounce buffers, mapped host weights,
/// and integrated unified DRAM so multiple starts on one host cannot double-count shared RAM.
fn reserved_host_bytes_for_placement(
    core: &ResolvedCore,
    placements: &[plan::Placement],
    statuses: &[NodeStatus],
    options: &runtime_core::LoadOptions,
) -> Vec<u64> {
    placements
        .iter()
        .map(|member| {
            let status = statuses.get(member.node);
            let member_gpus: Vec<&GpuStatus> = status.map_or_else(Vec::new, |st| {
                member
                    .gpus
                    .iter()
                    .filter_map(|uuid| st.gpus.iter().find(|g| &g.uuid == uuid))
                    .collect()
            });
            let integrated = member_gpus.iter().any(|g| g.is_integrated());
            let host_ram = status
                .map(|st| node_host_ram(st, &member_gpus))
                .unwrap_or_default();
            let rank_indices: Vec<usize> =
                if placements.len() == 1 && core.needs.rank_bytes.len() > 1 {
                    (0..core.needs.rank_bytes.len()).collect()
                } else {
                    vec![member.rank]
                };
            let local_ranks = rank_indices.len().max(1);
            let fixed_mapped_total = rank_indices.iter().fold(0u64, |acc, &rank_idx| {
                let mapped = core
                    .capabilities
                    .as_ref()
                    .and_then(|cand| cand.ranks.get(rank_idx))
                    .map_or(0, |profile| profile.fixed_mapped_host_bytes);
                acc.saturating_add(mapped)
            });
            if integrated {
                // On integrated GPUs, `min_rank_device_bytes` already accounts for fixed device
                // weights, fixed mapped-host weights, pre-context overhead, minimum pools/cache,
                // and bounce/margin reserves (`host_ram_available = 0`). Add only the incremental
                // async host pool (and its page tables) over the remaining per-rank unified DRAM.
                let per_rank_dram = host_ram.free / (local_ranks as u64);
                let mut host_bytes = 0u64;
                for &rank_idx in &rank_indices {
                    if let Some(cand) = &core.capabilities
                        && let Some(profile) = cand.ranks.get(rank_idx)
                    {
                        let base_rank = cand
                            .min_rank_device_bytes(
                                profile,
                                options,
                                true,
                                local_ranks,
                                fixed_mapped_total,
                                runtime_core::MemorySnapshot::default(),
                            )
                            .unwrap_or_else(|_| {
                                core.needs.rank_bytes.get(rank_idx).copied().unwrap_or(0)
                            });
                        let extra_async_pool = if !profile.async_channels.is_empty() {
                            let base_async = async_transfer_host_reserve_for_channels(
                                &profile.async_channels,
                                0,
                                0,
                                1,
                                options.pool_ram_limit,
                                true,
                            );
                            let remaining_for_async = per_rank_dram
                                .saturating_sub(base_rank.saturating_sub(base_async));
                            let full_async = async_transfer_host_reserve_for_channels(
                                &profile.async_channels,
                                remaining_for_async,
                                host_ram.total,
                                1,
                                options.pool_ram_limit,
                                true,
                            );
                            full_async.saturating_sub(base_async)
                        } else {
                            0
                        };
                        host_bytes = host_bytes
                            .saturating_add(base_rank)
                            .saturating_add(extra_async_pool);
                    } else {
                        let dev_bytes = core.needs.rank_bytes.get(rank_idx).copied().unwrap_or(0);
                        host_bytes = host_bytes.saturating_add(dev_bytes);
                    }
                }
                host_bytes
            } else {
                let avail_for_async = host_ram.free.saturating_sub(fixed_mapped_total);
                let mut host_bytes = fixed_mapped_total;
                for &rank_idx in &rank_indices {
                    if let Some(cand) = &core.capabilities
                        && let Some(profile) = cand.ranks.get(rank_idx)
                        && !profile.async_channels.is_empty()
                    {
                        let reserve = async_transfer_host_reserve_for_channels(
                            &profile.async_channels,
                            avail_for_async,
                            host_ram.total,
                            local_ranks,
                            options.pool_ram_limit,
                            false,
                        );
                        host_bytes = host_bytes.saturating_add(reserve);
                    }
                }
                host_bytes
            }
        })
        .collect()
}

/// Restrict `(nodes, statuses)` to `candidates` in candidate order, rejecting unknown node names.
fn filter_candidate_pool(
    nodes: &[Node],
    statuses: &[NodeStatus],
    candidates: &[String],
) -> Result<(Vec<Node>, Vec<NodeStatus>), Failure> {
    if candidates.is_empty() {
        return Ok((nodes.to_vec(), statuses.to_vec()));
    }
    let mut filtered_nodes = Vec::with_capacity(candidates.len());
    let mut filtered_statuses = Vec::with_capacity(candidates.len());
    for name in candidates {
        let Some(index) = nodes.iter().position(|n| n.name == *name) else {
            return Err(format!("the orbit file has no node named {name}").into());
        };
        filtered_nodes.push(nodes[index].clone());
        filtered_statuses.push(statuses[index].clone());
    }
    Ok((filtered_nodes, filtered_statuses))
}

/// Select the first candidate node holding an available selected GPU for repository acquisition.
fn select_repository_node<'a>(
    nodes: &'a [Node],
    statuses: &[NodeStatus],
    gpus: &[u32],
) -> Result<&'a Node, Failure> {
    nodes
        .iter()
        .zip(statuses)
        .find(|(_, status)| {
            status
                .gpus
                .iter()
                .any(|gpu| gpu.group.is_none() && (gpus.is_empty() || gpus.contains(&gpu.index)))
        })
        .map(|(node, _)| node)
        .ok_or_else(|| "no candidate node has an available GPU for the repository core".into())
}

/// Normalize a `GroupSpec` so launch-time flag canonicalization and path canonicalization are
/// applied identically to both the saved specification and an effective launch before comparing
/// digests.
fn normalize_spec_for_matching(spec: &GroupSpec) -> GroupSpec {
    let serving = group_serving(Some(spec), &[]);
    GroupSpec {
        name: spec.name.clone(),
        core: spec.core.clone(),
        serving,
        rank_zero: spec.rank_zero.clone(),
        nodes: spec.nodes.clone(),
        gpus: spec.gpus.clone(),
        roce_ring: spec.roce_ring,
        transfer_streams: spec.transfer_streams,
        roce_chain: spec.roce_chain,
        roce_hairpin: spec.roce_hairpin,
        executable: spec
            .executable
            .as_ref()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone())),
        publisher_keys: spec
            .publisher_keys
            .iter()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
            .collect(),
        trust_store: spec
            .trust_store
            .as_ref()
            .map(|p| absolute_path(p).unwrap_or_else(|_| p.clone())),
    }
}

/// Whether an effective launch specification matches a saved `[[group]]` closely enough to tag
/// the running grant with `saved.digest()`, reusing `GroupSpec::digest()` on normalized specs.
fn specs_match_for_digest(saved: &GroupSpec, effective: &GroupSpec) -> bool {
    normalize_spec_for_matching(saved).digest() == normalize_spec_for_matching(effective).digest()
}

// ---- requests ----------------------------------------------------------------------------------

fn status_on(session: &mut Session, toward: Option<&str>) -> Result<NodeStatus, Failure> {
    let request = match toward {
        Some(toward) => json!({"toward": toward}),
        None => json!({}),
    };
    Ok(serde_json::from_slice(
        &session.request(frame::STATUS, &request)?,
    )?)
}

/// Whether the node's cache holds the entry at `size` bytes (and matching `expected_envelope`
/// when provided); a held entry stays pinned for the session.
fn have(
    session: &mut Session,
    kind: &str,
    name: &str,
    size: u64,
    expected_envelope: Option<[u8; 32]>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<bool, Failure> {
    let mut request = json!({"kind": kind, "name": name, "size": size});
    if let Some(digest) = expected_envelope {
        request["envelope_digest"] = json!(digest);
    }
    if let Some(tp) = tensor_parallel {
        request["tensor_parallel"] = json!(tp);
    }
    if let Some(id) = deployment_id {
        request["deployment_id"] = json!(id);
    }
    let reply = session.request(frame::HAVE, &request)?;
    Ok(reply == [1])
}

fn apply_config_memory_limit(
    mut serving: Vec<String>,
    config_memory_limit: Option<MemoryLimit>,
) -> Vec<String> {
    if let Some(limit) = config_memory_limit
        && !serving
            .iter()
            .any(|arg| arg == "--memory-limit" || arg.starts_with("--memory-limit="))
    {
        serving.push(format!("--memory-limit={limit}"));
    }
    serving
}

/// Retain only the final occurrence of a value-taking `--flag` in `args` and return its value.
fn deduplicate_option(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut last: Option<String> = None;
    let mut cleaned = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == flag {
            if let Some(value) = args.get(index + 1) {
                last = Some(value.clone());
                index += 2;
                continue;
            }
            index += 1;
            continue;
        }
        if let Some(value) = arg.strip_prefix(&prefix) {
            last = Some(value.to_owned());
            index += 1;
            continue;
        }
        cleaned.push(arg.clone());
        index += 1;
    }
    if let Some(value) = &last {
        cleaned.extend([flag.to_owned(), value.clone()]);
    }
    *args = cleaned;
    last
}

/// Retain only the final occurrence across two mutually exclusive value-taking flags so a CLI
/// override cleanly replaces a saved group option before clap re-parses the merged argv.
fn deduplicate_option_pair(args: &mut Vec<String>, first: &str, second: &str) {
    let first_prefix = format!("{first}=");
    let second_prefix = format!("{second}=");
    let mut last: Option<(&str, String)> = None;
    let mut cleaned = Vec::with_capacity(args.len());
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        if arg == first || arg == second {
            let chosen = if arg == first { first } else { second };
            if let Some(value) = args.get(index + 1) {
                last = Some((chosen, value.clone()));
                index += 2;
                continue;
            }
            index += 1;
            continue;
        }
        if let Some(value) = arg.strip_prefix(&first_prefix) {
            last = Some((first, value.to_owned()));
            index += 1;
            continue;
        }
        if let Some(value) = arg.strip_prefix(&second_prefix) {
            last = Some((second, value.to_owned()));
            index += 1;
            continue;
        }
        cleaned.push(arg.clone());
        index += 1;
    }
    if let Some((flag, value)) = last {
        cleaned.extend([flag.to_owned(), value]);
    }
    *args = cleaned;
}

/// Retain only the final `--tensor-parallel` occurrence in `args` and return its value.
fn deduplicate_tensor_parallel(args: &mut Vec<String>) -> Option<String> {
    deduplicate_option(args, "--tensor-parallel")
}

/// Parse merged launch-time serving argv (`spec.serving` + CLI overrides + `[memory] reserve`)
/// into `run_args.serving` so deployment selection and placement planning evaluate the exact
/// `LoadOptions`, `--tensor-parallel`, and `--deployment` values that ranks will launch with.
fn merge_launch_serving_into_run_args(
    run_args: &mut crate::cli::Run,
    launch_serving: &[String],
) -> Result<(), Failure> {
    use clap::Parser;
    let mut argv = Vec::with_capacity(launch_serving.len() + 3);
    argv.push("flare".to_owned());
    argv.push("run".to_owned());
    argv.push("core".to_owned());
    argv.extend(launch_serving.iter().cloned());
    let parsed = crate::cli::Cli::try_parse_from(argv)
        .map_err(|err| Failure::from(format!("invalid merged serving options: {err}")))?;
    let crate::cli::Command::Run(mut parsed_run) = parsed.command else {
        unreachable!("parsed `flare run` subcommand");
    };
    parsed_run.serving.publisher_keys = run_args.serving.publisher_keys.clone();
    parsed_run.serving.dangerously_approve_key = run_args.serving.dangerously_approve_key.clone();
    parsed_run.serving.dangerously_accept_publisher =
        run_args.serving.dangerously_accept_publisher.clone();
    parsed_run.serving.trust_store = run_args.serving.trust_store.clone();
    parsed_run.serving.gpus = run_args.serving.gpus.clone();
    let merged_tp = parsed_run.serving.hub.tensor_parallel;
    parsed_run.serving.hub = run_args.serving.hub.clone();
    if !merged_tp.is_empty() {
        parsed_run.serving.hub.tensor_parallel = merged_tp;
    }
    if parsed_run.serving.deployment.is_none() {
        parsed_run.serving.deployment = run_args.serving.deployment.clone();
    }
    run_args.serving = parsed_run.serving;
    Ok(())
}

/// Store `size` bytes read from `source` as a complete cache entry on the node.
type PendingCoreSend<'a> = (PathBuf, String, u64, Option<&'a [(u64, u64)]>, bool, bool);

/// Pre-sparse protocol-7 agents reject partial digest-named files (`blob_name`). Where whole-file
/// transfer is permitted (non-`--rank` multi-host staging), widen digest-named sparse files to
/// their full extent while keeping non-digest files sparse.
fn widen_sparse_digest_files_for_legacy_v7(rank_files: &mut [RankFile]) {
    for file in rank_files {
        if file.ranges != [(0, file.size)] && cache::is_content_addressed_name(&file.name) {
            file.ranges = vec![(0, file.size)];
        }
    }
}

fn full_rank_files(files: &[CoreEntry]) -> Vec<RankFile> {
    files
        .iter()
        .map(|f| RankFile {
            name: f.name.clone(),
            size: f.size,
            ranges: vec![(0, f.size)],
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn select_missing_core_files<'a>(
    session: &mut Session,
    primary: &Path,
    directory: &str,
    files: &'a [RankFile],
    ranged: bool,
    force_upload: bool,
    expected_envelope: Option<[u8; 32]>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<(Vec<PendingCoreSend<'a>>, u64), Failure> {
    let root = primary.parent().unwrap_or_else(|| Path::new("."));
    let primary_name = primary.file_name().and_then(|n| n.to_str());
    let mut needed = 0u64;
    let mut sends = Vec::new();
    for file in files {
        let name = format!("{directory}/{}", file.name);
        if force_upload
            || !have(
                session,
                "core",
                &name,
                file.size,
                expected_envelope,
                tensor_parallel,
                deployment_id,
            )?
        {
            let ranges = ranged.then_some(file.ranges.as_slice());
            let is_primary = primary_name == Some(file.name.as_str());
            let is_sparse = ranges.is_some_and(|r| !cache::is_whole_file(file.size, r));
            needed += ranges.map_or(file.size, cache::range_bytes);
            sends.push((
                root.join(&file.name),
                name,
                file.size,
                ranges,
                is_primary,
                is_sparse,
            ));
        }
    }
    // When `expected_envelope` is set, `HAVE` hits only published cache entries (never unverified
    // staging files). Any partial miss will create `staged_dir` on `PUT`, disabling published-entry
    // reuse in `TRANSFER`; upload the full requested file set so `staged_dir` is complete.
    if !force_upload && expected_envelope.is_some() && !sends.is_empty() && sends.len() < files.len() {
        sends.clear();
        needed = 0;
        for file in files {
            let name = format!("{directory}/{}", file.name);
            let ranges = ranged.then_some(file.ranges.as_slice());
            let is_primary = primary_name == Some(file.name.as_str());
            let is_sparse = ranges.is_some_and(|r| !cache::is_whole_file(file.size, r));
            needed += ranges.map_or(file.size, cache::range_bytes);
            sends.push((
                root.join(&file.name),
                name,
                file.size,
                ranges,
                is_primary,
                is_sparse,
            ));
        }
    }
    Ok((sends, needed))
}

fn send_core_files(
    session: &mut Session,
    node: &Node,
    sends: Vec<PendingCoreSend<'_>>,
) -> Result<(), Failure> {
    for (path, name, size, ranges, is_primary, is_sparse) in sends {
        let mut source =
            File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let send_bytes = ranges.map_or(size, cache::range_bytes);
        eprintln!(
            "{}: sending {} ({})",
            node.name,
            path.display(),
            gib(send_bytes)
        );
        let result = match ranges {
            Some(ranges) => {
                let mut reader = cache::RangeReader::new(&source, ranges);
                put_ranges(
                    session,
                    "core",
                    &name,
                    size,
                    Some(ranges),
                    is_primary,
                    is_sparse,
                    &mut reader,
                )
            }
            None => put_ranges(
                session,
                "core",
                &name,
                size,
                None,
                is_primary,
                false,
                &mut source,
            ),
        };
        flare_helios::release_page_cache(&source);
        result?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn upload_missing_core_files(
    session: &mut Session,
    node: &Node,
    status: &NodeStatus,
    primary: &Path,
    directory: &str,
    files: &[RankFile],
    ranged: bool,
    force_upload: bool,
    expected_envelope: Option<[u8; 32]>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<bool, Failure> {
    let (sends, needed) = select_missing_core_files(
        session,
        primary,
        directory,
        files,
        ranged,
        force_upload,
        expected_envelope,
        tensor_parallel,
        deployment_id,
    )?;
    let skipped_all = sends.is_empty();
    check_space(status, needed)?;
    send_core_files(session, node, sends)?;
    Ok(skipped_all)
}

fn put(
    session: &mut Session,
    kind: &str,
    name: &str,
    size: u64,
    source: &mut dyn Read,
) -> Result<(), Failure> {
    put_ranges(session, kind, name, size, None, false, false, source)
}

/// Store `ranges` (or the full file when `None`) of a `size`-byte entry on the node.
#[allow(clippy::too_many_arguments)]
fn put_ranges(
    session: &mut Session,
    kind: &str,
    name: &str,
    size: u64,
    ranges: Option<&[(u64, u64)]>,
    is_primary: bool,
    is_sparse: bool,
    source: &mut dyn Read,
) -> Result<(), Failure> {
    let mut request = json!({"kind": kind, "name": name, "size": size});
    if is_primary {
        request["primary"] = json!(true);
    }
    if is_sparse {
        request["sparse"] = json!(true);
    }
    let payload_len = match ranges {
        Some(ranges) => {
            request["ranges"] = json!(ranges);
            cache::range_bytes(ranges)
        }
        None => size,
    };
    let header = request.to_string();
    let mut prefix = (header.len() as u32).to_le_bytes().to_vec();
    prefix.extend(header.as_bytes());
    let length = prefix.len() as u64 + payload_len;
    let mut body = prefix.as_slice().chain(source);
    session.write_frame_from(frame::PUT, length, &mut body)?;
    session.expect(frame::OK)?;
    Ok(())
}

fn core_streams(selected: Option<u8>) -> Result<u8, Failure> {
    match selected {
        None => Ok(8),
        Some(streams @ 1..=64) => Ok(streams),
        Some(_) => Err("transfer streams must be in 1..=64".into()),
    }
}

/// Have the node fetch `files` from `source` into its cache under `directory`, skipping files it
/// already holds, and verify the directory's stored data unless it verified before.
#[allow(clippy::too_many_arguments)]
fn transfer(
    session: &mut Session,
    node: &Node,
    status: &NodeStatus,
    grant: &Signed,
    publisher: &Publisher,
    source: &Node,
    directory: &str,
    files: &[RankFile],
    streams: u8,
    expected_envelope: Option<[u8; 32]>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    check_preconditions: bool,
) -> Result<(), Failure> {
    if check_preconditions && source.public_key != node.public_key {
        let mut needed = 0;
        for file in files {
            if !have(
                session,
                "core",
                &format!("{directory}/{}", file.name),
                file.size,
                expected_envelope,
                tensor_parallel,
                deployment_id,
            )? {
                needed += cache::range_bytes(&file.ranges);
            }
        }
        check_space(status, needed)?;
        if needed > 0 {
            eprintln!(
                "{}: fetching {} from {}, then verifying",
                node.name,
                gib(needed),
                source.name
            );
        }
    }
    let request = json!({
        "grant": grant,
        "publisher": publisher,
        "source": {"public_key": source.public_key, "address": source.address},
        "directory": directory,
        "streams": streams,
        "files": files
            .iter()
            .map(|f| json!({"name": f.name, "size": f.size, "ranges": f.ranges, "sparse": !cache::is_whole_file(f.size, &f.ranges)}))
            .collect::<Vec<_>>(),
    });
    let reply: Value = serde_json::from_slice(&session.request(frame::TRANSFER, &request)?)?;
    let received = reply["received"].as_u64().unwrap_or(0);
    let verified = reply["verified"].as_bool().unwrap_or(false);
    match (received > 0, verified) {
        (true, _) => eprintln!("{}: received and verified {}", node.name, gib(received)),
        (false, true) => eprintln!("{}: verified the cached core", node.name),
        (false, false) => eprintln!("{}: holds the verified core", node.name),
    }
    Ok(())
}

fn check_space(status: &NodeStatus, needed: u64) -> Result<(), Failure> {
    if needed > status.free_bytes {
        return Err(format!(
            "{} free under the agent cache; this launch stores {} there",
            gib(status.free_bytes),
            gib(needed)
        )
        .into());
    }
    Ok(())
}

/// Read `nbytes` at `offset` of the node-local file `path` with GET.
fn get_bytes(
    session: &mut Session,
    path: &str,
    offset: u64,
    nbytes: u64,
) -> Result<Vec<u8>, Failure> {
    let mut bytes = Vec::with_capacity(nbytes as usize);
    let mut append = |chunk: &[u8], _: u64| -> Result<(), Failure> {
        bytes.extend_from_slice(chunk);
        Ok(())
    };
    get(session, path, offset, nbytes, &mut append)?;
    Ok(bytes)
}

/// Receives each chunk of a GET reply with its file offset.
type Sink<'a> = &'a mut dyn FnMut(&[u8], u64) -> Result<(), Failure>;

/// Read `nbytes` at `offset` of the node-local file `path` with GET, passing each chunk and its
/// file offset to `sink`.
fn get(
    session: &mut Session,
    path: &str,
    offset: u64,
    nbytes: u64,
    sink: Sink<'_>,
) -> Result<(), Failure> {
    session.write_frame(
        frame::GET,
        &serde_json::to_vec(&json!({"path": path, "offset": offset, "nbytes": nbytes}))?,
    )?;
    let (tag, length) = session.read_header()?;
    if tag == frame::ERROR {
        let message = session.read_body(length, FRAME_LIMIT)?;
        return Err(String::from_utf8_lossy(&message).into_owned().into());
    }
    if tag != frame::OK || length != nbytes {
        return Err(format!("unexpected reply to GET {path}").into());
    }
    let mut body = session.body();
    let mut buffer = vec![0u8; 1 << 20];
    let mut position = offset;
    loop {
        let count = body.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        sink(&buffer[..count], position)?;
        position += count as u64;
    }
    if position != offset + nbytes {
        return Err(format!("GET {path} ended early").into());
    }
    Ok(())
}

/// A companion name is a relative core path: nested components are allowed, traversal and
/// hidden entries are not.
fn companion_path_is_valid(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.contains('\\')
        && !name.contains('\0')
        && name.split('/').all(|part| {
            !part.is_empty()
                && !part.starts_with('.')
                && part.len() <= 128
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        })
}

/// Create `local` at `size` bytes holding the safetensors header of the node-local file `remote`
/// and, for a primary, its signed index; every other byte is a hole.
fn mirror_file(
    session: &mut Session,
    remote: &str,
    local: &Path,
    size: u64,
    primary: bool,
) -> Result<(), Failure> {
    let file = File::create(local)?;
    file.set_len(size)?;
    if size < 8 {
        return Err(format!("{remote} is too short for a core file").into());
    }
    let prefix = get_bytes(session, remote, 0, 8)?;
    let header_size = u64::from_le_bytes(prefix[..8].try_into().unwrap());
    if header_size == 0 || header_size > HEADER_LIMIT || 8 + header_size > size {
        return Err(format!("{remote} has an invalid safetensors header size").into());
    }
    let header = get_bytes(session, remote, 8, header_size)?;
    file.write_all_at(&prefix, 0)?;
    file.write_all_at(&header, 8)?;
    if primary {
        let header: Value = serde_json::from_slice(&header)
            .map_err(|e| format!("{remote}: invalid safetensors header: {e}"))?;
        let ranges = mirrored_ranges(&header, size, 8 + header_size)
            .map_err(|e| format!("{remote}: {e}"))?;
        for (offset, length) in ranges {
            let mut write = |chunk: &[u8], position: u64| -> Result<(), Failure> {
                Ok(file.write_all_at(chunk, position)?)
            };
            get(session, remote, offset, length, &mut write)?;
        }
    }
    Ok(())
}

/// The primary byte ranges a controller mirrors for a node-held core: the signed index for
/// either canonical form, never payload bytes. `start` is the first data byte after the
/// safetensors header.
fn mirrored_ranges(header: &Value, size: u64, start: u64) -> Result<Vec<(u64, u64)>, String> {
    const MAX_INDEX: u64 = 256 << 20;
    let offsets = |name: &str| -> Option<(u64, u64)> {
        let offsets = header.get(name)?.get("data_offsets")?;
        Some((offsets.get(0)?.as_u64()?, offsets.get(1)?.as_u64()?))
    };
    let bounded = |name: &str| -> Result<Option<(u64, u64)>, String> {
        let Some((begin, end)) = offsets(name) else {
            return Ok(None);
        };
        if end <= begin {
            return Ok(None);
        }
        if end - begin > MAX_INDEX {
            return Err(format!("{name} index exceeds {MAX_INDEX} bytes"));
        }
        if start.checked_add(end).is_none_or(|value| value > size) {
            return Err(format!("{name} index exceeds the core file"));
        }
        Ok(Some((start + begin, end - begin)))
    };
    match header["__metadata__"]["format"].as_str() {
        Some(format) if matches!(format, "flare" | "flare-staging" | "flare-snapshot") => {
            let (begin, mut end) = offsets("flare.metadata").ok_or("not a Flare core")?;
            if format == "flare-snapshot" {
                let (layout_begin, layout_end) =
                    offsets("flare.layout").ok_or("snapshot lacks layout metadata")?;
                if layout_begin != end {
                    return Err("snapshot layout must follow its signed metadata".into());
                }
                end = layout_end;
            }
            if end <= begin || end - begin > MAX_INDEX {
                return Err("invalid model index range".into());
            }
            if start.checked_add(end).is_none_or(|value| value > size) {
                return Err("invalid model index range".into());
            }
            Ok(vec![(start + begin, end - begin)])
        }
        Some(flare_helios::core::container::PAYLOAD_FORMAT) => {
            let mut ranges = Vec::new();
            for name in [
                flare_helios::core::reader::MANIFEST,
                flare_helios::core::reader::LOCATIONS,
                flare_helios::core::reader::LEGACY_DERIVATIONS,
            ] {
                if let Some(range) = bounded(name)? {
                    ranges.push(range);
                }
            }
            if ranges.is_empty() {
                return Err("not a Flare core".into());
            }
            if let Some(map) = header.as_object() {
                let mut external_total = 0u64;
                for name in map.keys() {
                    if name.starts_with(flare_helios::core::reader::EXTERNAL_BODY_PREFIX)
                        && let Some(range) = bounded(name)?
                    {
                        if range.1 > flare_helios::core::schema::MAX_BODY as u64 {
                            return Err(format!("{name} external body exceeds its limit"));
                        }
                        external_total = external_total
                            .checked_add(range.1)
                            .ok_or("external metadata body length overflow")?;
                        if external_total > flare_helios::core::schema::MAX_SELECTED_RANK_METADATA {
                            return Err("external metadata bodies exceed budget".into());
                        }
                        ranges.push(range);
                    }
                }
            }
            Ok(ranges)
        }
        _ => Err("not a Flare core".into()),
    }
}

// ---- following output --------------------------------------------------------------------------

/// Print each session's LOG lines as `[rank R name] line` on stderr until its EXIT, on a thread
/// per rank; each rank's end arrives on the returned channel.
pub fn follow(ranks: Vec<(usize, String, Session)>) -> mpsc::Receiver<RankEnd> {
    let (sender, receiver) = mpsc::channel();
    for (rank, node, mut session) in ranks {
        let sender = sender.clone();
        thread::spawn(move || {
            let result = read_output(&mut session, rank, &node);
            let _ = sender.send(RankEnd { rank, node, result });
        });
    }
    receiver
}

fn read_output(session: &mut Session, rank: usize, node: &str) -> Result<i32, String> {
    session
        .set_read_timeout(Some(ATTACH_TIMEOUT))
        .map_err(|e| e.to_string())?;
    loop {
        match session
            .read_frame()
            .map_err(|e| format!("output lost: {e}"))?
        {
            (frame::LOG, line) if line.is_empty() => {}
            (frame::LOG, line) => {
                eprintln!("[rank {rank} {node}] {}", String::from_utf8_lossy(&line))
            }
            (frame::EXIT, code) => {
                return <[u8; 4]>::try_from(code.as_slice())
                    .map(i32::from_le_bytes)
                    .map_err(|_| String::from("malformed EXIT frame"));
            }
            (frame::ERROR, message) => return Err(String::from_utf8_lossy(&message).into_owned()),
            (tag, _) => return Err(format!("unexpected frame {tag}")),
        }
    }
}

fn report_end(end: &RankEnd) {
    match &end.result {
        Ok(code) => eprintln!("[rank {} {}] exited with status {code}", end.rank, end.node),
        Err(error) => eprintln!("[rank {} {}] {error}", end.rank, end.node),
    }
}

// ---- cores ----------------------------------------------------------------------------------

fn default_group_name(core: &str) -> String {
    if crate::hub::is_repository(Path::new(core)) {
        let (id, _) = crate::hub::repository(core).unwrap();
        return id.rsplit('/').next().unwrap().into();
    }
    Path::new(core)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "group".into())
}

/// Explicit revisions win; otherwise infer one hardware revision from the candidate nodes.
fn repository_revision(
    source: &str,
    options: &crate::cli::HubOptions,
    statuses: &[NodeStatus],
    gpus: &[u32],
) -> Result<String, Failure> {
    let (_, suffix) = crate::hub::repository(source).map_err(|e| e.to_string())?;
    if let Some(revision) = options.revision.as_deref().or(suffix) {
        return Ok(revision.into());
    }
    let revisions: std::collections::BTreeSet<_> = statuses
        .iter()
        .flat_map(|status| &status.gpus)
        .filter(|gpu| gpu.group.is_none() && (gpus.is_empty() || gpus.contains(&gpu.index)))
        .map(|gpu| gpu.revision.as_str())
        .collect();
    if revisions.is_empty() {
        return Err("candidate nodes have no available selected GPUs".into());
    }
    if revisions.len() > 1 {
        return Err("candidate GPUs do not identify one hardware revision; specify --revision or constrain --nodes/--gpus".into());
    }
    Ok(revisions.into_iter().next().unwrap().into())
}

/// Parse `NODE:/ABSOLUTE/PATH`, where NODE is a node name `is_node` accepts; anything else is a
/// local path.
pub fn parse_core_reference(text: &str, is_node: impl Fn(&str) -> bool) -> CoreReference {
    match text.split_once(':') {
        Some((node, path))
            if !node.is_empty()
                && !node.contains('/')
                && path.starts_with('/')
                && is_node(node) =>
        {
            CoreReference::Node {
                node: node.to_owned(),
                path: path.to_owned(),
            }
        }
        _ => CoreReference::Local(PathBuf::from(text)),
    }
}

struct PoolPlacementContext<'a> {
    nodes: &'a [Node],
    statuses: &'a [NodeStatus],
    candidates: &'a [String],
    gpus: &'a [u32],
}

#[derive(Default)]
struct ResolveCoreOptions<'a> {
    verify_weights: bool,
    origin: Option<&'a str>,
    pool: Option<&'a PoolPlacementContext<'a>>,
    preferred_multi_host_tp: Option<u32>,
    readonly: bool,
}

fn apply_memory_limit_to_statuses(
    statuses: &[NodeStatus],
    limit: Option<MemoryLimit>,
) -> Vec<NodeStatus> {
    let mut adjusted = statuses.to_vec();
    for status in &mut adjusted {
        for gpu in &mut status.gpus {
            match limit {
                None if gpu.is_integrated() => {
                    let host_reserve =
                        runtime_core::integrated_host_reserve_bytes(gpu.memory_total);
                    gpu.memory_free = gpu.memory_free.saturating_sub(host_reserve);
                }
                Some(limit) => {
                    if let Some(cap) = limit.occupied_bytes(gpu.memory_total) {
                        gpu.memory_free = gpu.memory_free.min(cap);
                    }
                }
                None => {}
            }
        }
    }
    adjusted
}

fn gpu_device_capability(gpu: &GpuStatus, architecture: [i32; 2]) -> runtime_core::DeviceCapability {
    runtime_core::DeviceCapability {
        architecture,
        integrated: gpu.is_integrated(),
        memory: runtime_core::MemorySnapshot {
            free: gpu.memory_free,
            total: gpu.memory_total,
        },
        multi_processor_count: None,
    }
}

fn node_host_ram(status: &NodeStatus, gpus: &[&GpuStatus]) -> runtime_core::MemorySnapshot {
    let ram = status.host_ram();
    if ram.total > 0 {
        return ram;
    }
    // On integrated GPUs, an older agent that omits `host_memory_*` still reports host DRAM
    // in `gpu.memory_free` / `gpu.memory_total`.
    if let Some(gpu) = gpus.iter().find(|gpu| gpu.is_integrated()) {
        return runtime_core::MemorySnapshot {
            free: gpu.memory_free.min(gpu.memory_total),
            total: gpu.memory_total,
        };
    }
    runtime_core::MemorySnapshot::default()
}

fn verify_placement_feasibility(
    cand: &runtime_core::DeploymentCapabilities,
    placements: &[plan::Placement],
    statuses: &[NodeStatus],
    options: &runtime_core::LoadOptions,
) -> Result<std::result::Result<(), (usize, Vec<String>, String)>, Failure> {
    let multi_host = cand.cluster_world.is_some();
    if multi_host {
        for member in placements {
            let status = &statuses[member.node];
            let Some(uuid) = member.gpus.first() else {
                return Ok(Err((
                    member.node,
                    Vec::new(),
                    "placement assigned no GPU".into(),
                )));
            };
            let Some(gpu) = status.gpus.iter().find(|g| &g.uuid == uuid) else {
                return Ok(Err((
                    member.node,
                    member.gpus.clone(),
                    format!("GPU {uuid} is missing from node status"),
                )));
            };
            let dev = gpu_device_capability(gpu, cand.architecture);
            let host_ram = node_host_ram(status, &[gpu]);
            let rank_id = cand
                .ranks
                .get(member.rank)
                .map(|r| r.rank)
                .unwrap_or(member.rank as u32);
            if let runtime_core::Feasibility::Infeasible { scope, reason } = cand
                .check_feasibility(std::slice::from_ref(&dev), host_ram, Some(rank_id), options)
                .map_err(|e| e.to_string())?
            {
                let exclude = match scope {
                    runtime_core::InfeasibilityScope::Host => {
                        status.gpus.iter().map(|g| g.uuid.clone()).collect()
                    }
                    runtime_core::InfeasibilityScope::Device => member.gpus.clone(),
                };
                return Ok(Err((member.node, exclude, reason)));
            }
        }
        return Ok(Ok(()));
    }

    let Some(member) = placements.first() else {
        return Ok(Ok(()));
    };
    let status = &statuses[member.node];
    let mut gpus = Vec::with_capacity(member.gpus.len());
    let mut devs = Vec::with_capacity(member.gpus.len());
    for uuid in &member.gpus {
        let Some(gpu) = status.gpus.iter().find(|g| &g.uuid == uuid) else {
            return Ok(Err((
                member.node,
                member.gpus.clone(),
                format!("GPU {uuid} is missing from node status"),
            )));
        };
        gpus.push(gpu);
        devs.push(gpu_device_capability(gpu, cand.architecture));
    }
    let host_ram = node_host_ram(status, &gpus);
    if let runtime_core::Feasibility::Infeasible { scope, reason } = cand
        .check_feasibility(&devs, host_ram, None, options)
        .map_err(|e| e.to_string())?
    {
        let exclude = match scope {
            runtime_core::InfeasibilityScope::Host => {
                status.gpus.iter().map(|g| g.uuid.clone()).collect()
            }
            runtime_core::InfeasibilityScope::Device => {
                let failing: Vec<String> = member
                    .gpus
                    .iter()
                    .zip(devs.iter())
                    .zip(cand.ranks.iter())
                    .filter_map(|((uuid, dev), rank)| {
                        match cand.check_feasibility(
                            std::slice::from_ref(dev),
                            host_ram,
                            Some(rank.rank),
                            options,
                        ) {
                            Ok(runtime_core::Feasibility::Infeasible { .. }) => {
                                Some(uuid.clone())
                            }
                            _ => None,
                        }
                    })
                    .collect();
                if failing.is_empty() {
                    member.gpus.clone()
                } else {
                    failing
                }
            }
        };
        return Ok(Err((member.node, exclude, reason)));
    }
    Ok(Ok(()))
}

/// Plan `cand` on `(names, statuses)` under `constraints` and `options`, verifying pre-context
/// feasibility (host RAM, unified DRAM, async-transfer reserves, and `--pool-vram` minimums) and
/// retrying around excluded nodes or GPUs.
#[allow(clippy::too_many_arguments)]
fn plan_deployment_on_pool(
    cand: &runtime_core::DeploymentCapabilities,
    names: &[String],
    statuses: &[NodeStatus],
    adjusted_statuses: &[NodeStatus],
    constraints: &plan::Constraints,
    options: &runtime_core::LoadOptions,
    complete_directory: String,
    rank_directories: Vec<String>,
    source_node: Option<String>,
) -> Result<Vec<plan::Placement>, Failure> {
    let revision = super::gpu::core_revision(
        &cand.hardware_identity,
        cand.architecture[0],
        cand.architecture[1],
    );
    let mut matching_candidate_gpus = names
        .iter()
        .zip(statuses.iter())
        .filter(|(name, _)| constraints.nodes.is_empty() || constraints.nodes.contains(name))
        .flat_map(|(_, status)| status.gpus.iter())
        .filter(|gpu| {
            gpu.revision == revision
                && gpu.group.is_none()
                && (constraints.gpus.is_empty() || constraints.gpus.contains(&gpu.index))
        })
        .peekable();
    let integrated_pool = matching_candidate_gpus.peek().is_some()
        && matching_candidate_gpus.all(GpuStatus::is_integrated);
    let multi_host = cand.cluster_world.is_some();
    let local_ranks = if multi_host { 1 } else { cand.ranks.len().max(1) };
    let host_mapped_total = if multi_host {
        0
    } else {
        cand.ranks
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.fixed_mapped_host_bytes))
    };
    let single_host_engram_share = if integrated_pool && !multi_host {
        cand.engram_host_bytes(None, true, options)
            .map_err(|err| Failure::from(err.to_string()))?
            / (local_ranks as u64)
    } else {
        0
    };
    let mut rank_bytes = Vec::with_capacity(cand.ranks.len());
    for r in &cand.ranks {
        let mapped = if multi_host {
            r.fixed_mapped_host_bytes
        } else {
            host_mapped_total
        };
        let engram_share = if integrated_pool && multi_host {
            cand.engram_host_bytes(Some(r.rank), true, options)
                .map_err(|err| Failure::from(err.to_string()))?
        } else {
            single_host_engram_share
        };
        let need = cand
            .min_rank_device_bytes(
                r,
                options,
                integrated_pool,
                local_ranks,
                mapped,
                runtime_core::MemorySnapshot::default(),
            )
            .map_err(|err| Failure::from(err.to_string()))?;
        rank_bytes.push(need.saturating_add(engram_share));
    }
    let reserve_bytes = match options.memory_limit {
        None => cand.serving_headroom_bytes(),
        Some(MemoryLimit::Reserve(reserve)) => reserve,
        Some(_) => 0,
    };
    let needs = plan::Needs {
        revision,
        multi_host,
        rank_bytes,
        reserve_bytes,
        complete_directory,
        rank_directories,
        source_node,
    };
    let mut cand_statuses = adjusted_statuses.to_vec();
    let mut last_feasibility_err = None;
    loop {
        match plan::plan(&needs, names, &cand_statuses, constraints) {
            Ok(placements) => {
                match verify_placement_feasibility(cand, &placements, statuses, options)? {
                    Ok(()) => return Ok(placements),
                    Err((bad_node, excluded_uuids, reason)) => {
                        let mut excluded = 0usize;
                        for gpu in &mut cand_statuses[bad_node].gpus {
                            if gpu.group.is_none() && excluded_uuids.contains(&gpu.uuid) {
                                gpu.group = Some(cand.deployment_id.clone());
                                excluded += 1;
                            }
                        }
                        if excluded == 0 {
                            return Err(reason.into());
                        }
                        last_feasibility_err = Some(reason);
                    }
                }
            }
            Err(err) => {
                return Err(last_feasibility_err.map(Failure::from).unwrap_or(err));
            }
        }
    }
}

/// Place a resolved core on `(names, statuses)` using full pre-context feasibility verification
/// for payload cores and memory-limit-adjusted `CoreNeeds` placement for legacy cores.
#[allow(clippy::too_many_arguments)]
fn plan_resolved_core(
    resolved: &ResolvedCore,
    names: &[String],
    statuses: &[NodeStatus],
    constraints: &plan::Constraints,
    options: &runtime_core::LoadOptions,
    complete_directory: String,
    rank_directories: Vec<String>,
    source_node: Option<String>,
) -> Result<Vec<plan::Placement>, Failure> {
    let adjusted_statuses = apply_memory_limit_to_statuses(statuses, options.memory_limit);
    if let Some(cap) = &resolved.capabilities {
        return plan_deployment_on_pool(
            cap,
            names,
            statuses,
            &adjusted_statuses,
            constraints,
            options,
            complete_directory,
            rank_directories,
            source_node,
        );
    }
    let reserve_bytes = match options.memory_limit {
        None => resolved.needs.reserve_bytes,
        Some(MemoryLimit::Reserve(reserve)) => reserve,
        Some(_) => 0,
    };
    let needs = plan::Needs {
        revision: resolved.needs.revision.clone(),
        multi_host: resolved.needs.multi_host,
        rank_bytes: resolved.needs.rank_bytes.clone(),
        reserve_bytes,
        complete_directory,
        rank_directories,
        source_node,
    };
    plan::plan(&needs, names, &adjusted_statuses, constraints)
}

fn choose_pool_deployment(
    mut candidates: Vec<runtime_core::DeploymentCapabilities>,
    requested_tp: Option<u32>,
    options: &runtime_core::LoadOptions,
    pool: Option<&PoolPlacementContext<'_>>,
    preferred_multi_host_tp: Option<u32>,
) -> Result<Option<String>, Failure> {
    if let Some(tp) = requested_tp {
        candidates.retain(|c| c.tensor_parallel == tp);
    }
    if candidates.len() <= 1 {
        if let Some(only) = candidates.first()
            && options.mtp_draft_tokens == Some(0)
            && !only.has_decode_graph
        {
            return Err(format!(
                "{}: does not include non-speculative decode graphs (re-export with --include-no-mtp)",
                only.deployment_id
            )
            .into());
        }
        return Ok(None);
    }
    let mut cap_rejections = Vec::new();
    let mut capable = Vec::new();
    for cand in candidates {
        match cand.check_requested_capabilities(options) {
            Ok(()) => capable.push(cand),
            Err(reason) => cap_rejections.push(reason),
        }
    }
    if capable.is_empty() {
        return Err(format!(
            "no deployment in core satisfies the requested serving capabilities ({})",
            cap_rejections.join("; ")
        )
        .into());
    }
    let exact_target_tp = pool
        .and_then(|ctx| {
            if ctx.candidates.len() > 1 {
                Some((true, ctx.candidates.len() as u32))
            } else if !ctx.gpus.is_empty() {
                Some((false, ctx.gpus.len() as u32))
            } else {
                None
            }
        })
        .or_else(|| preferred_multi_host_tp.map(|tp| (true, tp)));
    capable.sort_by(|a, b| {
        let key = |c: &runtime_core::DeploymentCapabilities| {
            let (ext, async_t, pool_dev, mapped, _) = c.structural_rank();
            let is_multi_host = c.cluster_world.is_some();
            let misses_exact_target = match exact_target_tp {
                Some((target_multi_host, target_tp)) => {
                    !(is_multi_host == target_multi_host && c.tensor_parallel == target_tp)
                }
                None => false,
            };
            let multi_host_tp = if is_multi_host {
                std::cmp::Reverse(c.tensor_parallel)
            } else {
                std::cmp::Reverse(0)
            };
            (
                ext,
                async_t,
                pool_dev,
                mapped,
                misses_exact_target,
                multi_host_tp,
            )
        };
        key(a)
            .cmp(&key(b))
            .then_with(|| a.deployment_id.cmp(&b.deployment_id))
    });
    let Some(pool) = pool else {
        return Ok(Some(capable[0].deployment_id.clone()));
    };
    let names: Vec<String> = pool.nodes.iter().map(|n| n.name.clone()).collect();
    let constraints = plan::Constraints {
        nodes: pool.candidates.to_vec(),
        gpus: pool.gpus.to_vec(),
    };
    let adjusted_statuses = apply_memory_limit_to_statuses(pool.statuses, options.memory_limit);
    let mut failures = Vec::new();
    for cand in &capable {
        match plan_deployment_on_pool(
            cand,
            &names,
            pool.statuses,
            &adjusted_statuses,
            &constraints,
            options,
            String::new(),
            vec![String::new(); cand.ranks.len()],
            None,
        ) {
            Ok(_) => return Ok(Some(cand.deployment_id.clone())),
            Err(err) => failures.push(format!("{}: {err}", cand.deployment_id)),
        }
    }
    let mut reasons = cap_rejections;
    reasons.extend(failures);
    Err(format!(
        "no deployment in core fits the target pool ({})",
        reasons.join("; ")
    )
    .into())
}

/// For multi-deployment payload cores, evaluate candidate deployments in structural residency
/// order (`resident` before pooled offload), preferring exact matches to explicit `--nodes` /
/// `--gpus` / push target counts and wider fitting multi-host TP sizes when `--tensor-parallel`
/// is omitted.
fn select_pool_deployment(
    primary: &Path,
    args: &crate::cli::Run,
    pool: Option<&PoolPlacementContext<'_>>,
    preferred_multi_host_tp: Option<u32>,
) -> Result<Option<String>, Failure> {
    if !matches!(
        runtime_core::NativeResources::core_format(primary),
        Ok(runtime_core::CoreFormat::Payload)
    ) {
        return Ok(None);
    }
    let profiles =
        controller_publisher_profiles(&args.publisher_keys, args.trust_store.as_deref())?;
    let candidates = match runtime_core::VerifiedCore::deployment_capabilities(primary, &profiles, None) {
        Ok(candidates) => candidates,
        Err(_) => {
            let Ok(resolved) = flare::trust::resolve_identity(
                primary,
                &args.publisher_keys,
                &(&args.hub).into(),
                args.trust_store.as_deref(),
            ) else {
                return Ok(None);
            };
            let Ok(candidates) = runtime_core::VerifiedCore::deployment_capabilities(
                primary,
                &resolved.profiles,
                None,
            ) else {
                return Ok(None);
            };
            candidates
        }
    };
    let requested_tp = args.hub.tensor_parallel.first().copied();
    let options = args.load_options();
    choose_pool_deployment(
        candidates,
        requested_tp,
        &options,
        pool,
        preferred_multi_host_tp,
    )
}

/// Verify a core and obtain publisher acceptance as `flare run` does; when `readonly` is true,
/// skips interactive trust prompts and never writes to the persistent trust store.
fn verify_mode(
    primary: &Path,
    args: &crate::cli::Run,
    origin: Option<&str>,
    metadata_only: bool,
    deployment_id: Option<&str>,
    readonly: bool,
) -> Result<(AuthorizedCore, Publisher), Failure> {
    let mut progress = StartupProgress::silent();
    let loaded = match (metadata_only, readonly) {
        (true, false) => crate::trust::load_metadata_deployment(
            primary,
            args,
            &mut progress,
            origin,
            deployment_id,
        ),
        (true, true) => crate::trust::load_metadata_deployment_readonly(
            primary,
            args,
            &mut progress,
            origin,
            deployment_id,
        ),
        (false, false) => {
            crate::trust::load_deployment(primary, args, &mut progress, origin, deployment_id)
        }
        (false, true) => crate::trust::load_deployment_readonly(
            primary,
            args,
            &mut progress,
            origin,
            deployment_id,
        ),
    };
    loaded.map_err(|e| Failure::from(e.to_string()))
}

/// A verified core's files and every rank's byte ranges.
fn describe(
    authorized: &AuthorizedCore,
    primary: &Path,
    publisher: Publisher,
    holder: Holder,
) -> Result<ResolvedCore, Failure> {
    let rank_needs = runtime_core::rank_needs(authorized);
    let Some(first) = rank_needs.first() else {
        return Err(format!("{} holds no rank bundle", primary.display()).into());
    };
    if rank_needs
        .iter()
        .any(|r| r.architecture != first.architecture)
    {
        return Err(format!("{} mixes GPU architectures", primary.display()).into());
    }
    let primary_name = primary
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("the core path names no file")?
        .to_owned();
    let cluster = runtime_core::core_cluster(authorized);
    let identity = authorized.identity().map_err(|e| e.to_string())?;
    let envelope_digest = authorized.envelope_digest();
    let tensor_parallel = (identity.tensor_parallel > 0).then_some(identity.tensor_parallel);
    let deployment_id = authorized.deployment_id().map(str::to_owned);
    let capabilities = authorized
        .deployment_capabilities()
        .map_err(|e| e.to_string())?;
    let needs = CoreNeeds {
        revision: super::gpu::core_revision(
            &identity.hardware,
            first.architecture[0],
            first.architecture[1],
        ),
        multi_host: cluster.is_some(),
        rank_bytes: rank_needs.iter().map(|r| r.device_bytes).collect(),
        reserve_bytes: runtime_core::reserve_bytes(authorized),
        requires_closed_ring_proxy: runtime_core::core_requires_closed_ring_proxy(authorized),
    };
    let (world, export) = match cluster {
        Some((world, export)) => (world, export),
        None => {
            let stem: String = primary_name
                .trim_end_matches(".safetensors")
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let digest_prefix = hex(&envelope_digest[..8]);
            let export = if stem.is_empty() {
                digest_prefix
            } else {
                format!("{stem}-{digest_prefix}")
            };
            (1, export)
        }
    };
    let mut files = vec![CoreEntry {
        name: primary_name.clone(),
        size: fs::metadata(primary)?.len(),
    }];
    let root = primary.parent().unwrap_or_else(|| Path::new("."));
    for name in runtime_core::core_companions(primary).map_err(|e| e.to_string())? {
        let size = fs::metadata(root.join(&name))?.len();
        files.push(CoreEntry { name, size });
    }
    let mut ranks = Vec::with_capacity(world);
    if needs.multi_host {
        for rank in 0..world {
            let mut rank_files = Vec::new();
            for file in runtime_core::rank_ranges(authorized, rank).map_err(|e| e.to_string())? {
                rank_files.push(RankFile {
                    name: if file.filename.is_empty() {
                        primary_name.clone()
                    } else {
                        file.filename
                    },
                    size: file.file.metadata()?.len(),
                    ranges: file.ranges,
                });
            }
            ranks.push(rank_files);
        }
    } else {
        // One member runs every rank from the complete core.
        ranks.push(
            files
                .iter()
                .map(|f| RankFile {
                    name: f.name.clone(),
                    size: f.size,
                    ranges: vec![(0, f.size)],
                })
                .collect(),
        );
    }
    Ok(ResolvedCore {
        export,
        envelope_digest,
        tensor_parallel,
        deployment_id,
        files,
        ranks,
        needs,
        capabilities,
        publisher,
        holder,
    })
}

/// A private temporary directory, removed when dropped.
struct Mirror(PathBuf);

impl Mirror {
    fn create() -> Result<Self, Failure> {
        let path = std::env::temp_dir().join(format!(
            "flare-orbit-{}-{}",
            std::process::id(),
            hex(&random(4)?)
        ));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Read only an explicit override; the controller's own binary is never sent implicitly.
fn read_executable(path: Option<&Path>) -> Result<Option<Vec<u8>>, Failure> {
    path.map(|path| {
        fs::read(path).map_err(|e| format!("cannot read executable {}: {e}", path.display()).into())
    })
    .transpose()
}

// ---- formatting --------------------------------------------------------------------------------

/// A group identifier: the cluster name, the UTC launch time, and `suffix` as hex.
pub fn group_id(cluster: &str, seconds: u64, suffix: &[u8]) -> String {
    format!("{cluster}-{}-{}", compact_utc(seconds), hex(suffix))
}

/// `YYYYMMDDTHHMMSSZ` for seconds since the Unix epoch.
pub fn compact_utc(seconds: u64) -> String {
    let (days, time) = (seconds / 86_400, seconds % 86_400);
    // The civil date of a day count since 1970-01-01, in 400-year eras that start on March 1 so
    // that leap days fall at the end of each year.
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z",
        time / 3600,
        time % 3600 / 60,
        time % 60
    )
}

/// The URL rank zero serves, from its `--host` and `--port` options or `flare run`'s defaults;
/// an unspecified bind address is shown as its node's host.
pub fn serving_url(rank_zero: &[String], node_address: &str) -> String {
    let mut host = "127.0.0.1".to_owned();
    let mut port = "8000".to_owned();
    let mut arguments = rank_zero.iter();
    while let Some(argument) = arguments.next() {
        if let Some(value) = argument.strip_prefix("--host=") {
            host = value.to_owned();
        } else if let Some(value) = argument.strip_prefix("--port=") {
            port = value.to_owned();
        } else if argument == "--host" {
            if let Some(value) = arguments.next() {
                host = value.clone();
            }
        } else if argument == "--port"
            && let Some(value) = arguments.next()
        {
            port = value.clone();
        }
    }
    let host = match host.parse::<IpAddr>() {
        Ok(ip) if ip.is_unspecified() => node_address
            .rsplit_once(':')
            .map_or(node_address, |(host, _)| host)
            .to_owned(),
        Ok(IpAddr::V6(ip)) => format!("[{ip}]"),
        _ => host,
    };
    format!("http://{host}:{port}")
}

fn describe_gpus(status: &NodeStatus, uuids: &[String]) -> String {
    if uuids.is_empty() {
        return "the node's GPUs".into();
    }
    uuids
        .iter()
        .map(|uuid| {
            status
                .gpus
                .iter()
                .find(|g| &g.uuid == uuid)
                .map_or_else(|| uuid.clone(), |g| format!("gpu {} {}", g.index, g.name))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn describe_group(group: Option<&GroupStatus>) -> String {
    match group {
        None => "-".into(),
        Some(g) if g.running => format!(
            "{} rank {} running {}",
            g.id,
            g.rank,
            uptime(g.uptime_seconds)
        ),
        Some(g) => format!(
            "{} rank {} exited with status {}",
            g.id,
            g.rank,
            g.exit
                .map_or_else(|| "unknown".into(), |code| code.to_string())
        ),
    }
}

fn uptime(seconds: u64) -> String {
    match seconds {
        s if s >= 86_400 => format!("{}d{:02}h", s / 86_400, s % 86_400 / 3600),
        s if s >= 3600 => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
        s => format!("{}m{:02}s", s / 60, s % 60),
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB)
}

// ---- helpers -----------------------------------------------------------------------------------

fn absolute_path(path: &Path) -> Result<PathBuf, Failure> {
    Ok(if path.is_absolute() {
        path.to_owned()
    } else {
        std::env::current_dir()?.join(path)
    })
}

fn saved_group_state(spec: &GroupSpec, statuses: &[Result<NodeStatus, Failure>]) -> &'static str {
    if statuses
        .iter()
        .filter_map(|status| status.as_ref().ok())
        .any(|status| status.running().any(|group| group.name == spec.name))
    {
        "running"
    } else if statuses.iter().any(Result::is_err) {
        "unknown (node unreachable)"
    } else {
        "stopped"
    }
}

/// Map running group IDs whose rank zero reports sleeping to rank zero's sleep level.
/// Only rank zero serves `/metrics?format=json` and `/v1/sleep`, so peer ranks inherit its state.
fn rank_zero_sleep(statuses: &[Result<NodeStatus, Failure>]) -> BTreeMap<String, Option<u8>> {
    statuses
        .iter()
        .filter_map(|r| r.as_ref().ok())
        .flat_map(|s| s.groups.iter())
        .filter(|g| g.rank == 0 && g.running && g.sleeping)
        .map(|g| (g.id.clone(), g.sleep_level))
        .collect()
}

fn effective_sleep_state(
    group: &GroupStatus,
    rank_zero_sleep: &BTreeMap<String, Option<u8>>,
) -> (bool, Option<u8>) {
    if !group.running {
        (false, None)
    } else if group.sleeping {
        (true, group.sleep_level)
    } else if let Some(&level) = rank_zero_sleep.get(&group.id) {
        (true, level)
    } else {
        (false, None)
    }
}

fn is_disqualified_error(error: &Failure) -> bool {
    error.to_string().contains("disqualified")
}

/// Prefix an error with the node it concerns.
fn at(node: &str, error: Failure) -> Failure {
    format!("{node}: {error}").into()
}

/// Every value, or one error listing every failure.
fn all<T>(results: Vec<Result<T, Failure>>) -> Result<Vec<T>, Failure> {
    let mut values = Vec::with_capacity(results.len());
    let mut errors = Vec::new();
    for result in results {
        match result {
            Ok(value) => values.push(value),
            Err(error) => errors.push(error.to_string()),
        }
    }
    if errors.is_empty() {
        Ok(values)
    } else {
        Err(errors.join("; ").into())
    }
}

/// Apply `work` to every item, each on its own thread; results keep the items' order.
fn parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = items
            .iter()
            .enumerate()
            .map(|(index, item)| scope.spawn(move || work(index, item)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}

/// [`parallel`] with exclusive access to each item.
fn parallel_mut<T: Send, R: Send>(
    items: &mut [T],
    work: impl Fn(usize, &mut T) -> R + Sync,
) -> Vec<R> {
    thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = items
            .iter_mut()
            .enumerate()
            .map(|(index, item)| scope.spawn(move || work(index, item)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::agent::tests::{harness, pair_accept_first};
    use std::sync::Arc;

    #[test]
    fn download_rows_carry_the_node_and_honest_counters() {
        let rate = 2.0 * (1u64 << 20) as f64;
        let row = download_row("maxwell", 4 << 20, 0, None, rate);
        assert_eq!(row, "maxwell: 4.0 MiB  2.0 MiB/s");
        let row = download_row("maxwell", 4 << 20, 0, Some(8 << 20), rate);
        assert_eq!(row, "maxwell: 4.0 / 8.0 MiB  2.0 MiB/s  ETA 2s");
        let row = download_row("hertz", 0, 1 << 20, None, 0.0);
        assert_eq!(row, "hertz: 1.0 MiB");
        let row = download_row("maxwell", 8 << 20, 8 << 20, Some(8 << 20), rate);
        assert_eq!(row, "maxwell: 8.0 / 8.0 MiB  2.0 MiB/s  verified 8.0 MiB");
    }

    #[test]
    fn download_storage_advisory_keeps_unknown_values_distinct() {
        let storage = json!({
            "storage": {"transport_free": 3u64 << 30, "core_cache_free": 5u64 << 30}
        });
        assert_eq!(
            storage_estimate(&storage),
            Some(StorageEstimate {
                transport_free: Some(3u64 << 30),
                core_cache_free: Some(5u64 << 30),
            })
        );
        assert_eq!(
            storage_estimate(&json!({"storage": {"transport_free": 1, "core_cache_free": null}})),
            Some(StorageEstimate {
                transport_free: Some(1),
                core_cache_free: None,
            })
        );
        assert_eq!(storage_estimate(&json!({})), None);
    }

    #[test]
    fn staging_rejects_more_bytes_than_the_node_reports_free() {
        let status = NodeStatus {
            fingerprint: String::new(),
            free_bytes: 2 << 30,
            controllers_revision: 0,
            group: None,
            groups: Vec::new(),
            gpus: Vec::new(),
            gpus_error: None,
            cores: Vec::new(),
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        assert!(check_space(&status, 2 << 30).is_ok());
        let error = check_space(&status, 3 << 30).unwrap_err().to_string();
        assert!(error.contains("2.0 GiB free"), "{error}");
        assert!(error.contains("stores 3.0 GiB"), "{error}");
    }

    #[test]
    fn download_requests_carry_public_profiles_not_controller_paths() {
        use flare_helios::runtime_core::Publisher;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let temp = tempfile::tempdir().unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let publisher = Publisher {
            name: "Controller".into(),
            namespace: "local-development".into(),
            public_key: key.public_key().as_ref().try_into().unwrap(),
            development: true,
        };
        let profile = temp.path().join("publisher.json");
        fs::write(
            &profile,
            serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
        )
        .unwrap();
        let trusted_key = Ed25519KeyPair::from_pkcs8(
            Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        let trusted = Publisher {
            name: "Remembered".into(),
            namespace: "local-development".into(),
            public_key: trusted_key.public_key().as_ref().try_into().unwrap(),
            development: true,
        };
        let trust_store = temp.path().join("trust.toml");
        let public_key: String = trusted
            .public_key
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        fs::write(
            &trust_store,
            format!(
                "[[trusted]]\nfingerprint = \"{}\"\nnamespace = \"{}\"\npublic_key = \"{}\"\nname = \"{}\"\nidentity = \"profile\"\n",
                trusted.fingerprint(),
                trusted.namespace,
                public_key,
                trusted.name,
            ),
        )
        .unwrap();
        let controller_cache = temp.path().join("controller-cache");
        let controller_hf = temp.path().join("controller-hf");
        let options = crate::cli::HubOptions {
            cache_dir: Some(controller_hf.clone()),
            core_cache: Some(controller_cache.clone()),
            token_file: Some(temp.path().join("token")),
            ..Default::default()
        };
        let request = download_request(
            "owner/model",
            "gb202",
            &options,
            std::slice::from_ref(&profile),
            Some(&trust_store),
            None,
        )
        .unwrap();
        assert_eq!(request.profiles, vec![publisher.clone(), trusted]);
        let conflict_store = temp.path().join("conflicting-trust.toml");
        let conflict_key: String = publisher
            .public_key
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        fs::write(
            &conflict_store,
            format!(
                "[[trusted]]\nfingerprint = \"{}\"\nnamespace = \"{}\"\npublic_key = \"{}\"\nname = \"Remembered renamed\"\nidentity = \"profile\"\n",
                publisher.fingerprint(),
                publisher.namespace,
                conflict_key,
            ),
        )
        .unwrap();
        let conflict = download_request(
            "owner/model",
            "gb202",
            &options,
            std::slice::from_ref(&profile),
            Some(&conflict_store),
            None,
        )
        .unwrap();
        assert_eq!(
            conflict.profiles,
            vec![publisher.clone()],
            "fresh explicit profile must take precedence over a remembered entry"
        );
        assert!(request.options.cache_dir.is_none());
        assert!(request.options.core_cache.is_none());
        assert!(request.options.token_file.is_none());
        let encoded = serde_json::to_string(&request).unwrap();
        assert!(!encoded.contains(&*profile.to_string_lossy()));
        assert!(!encoded.contains(&*controller_cache.to_string_lossy()));
        assert!(!encoded.contains(&*controller_hf.to_string_lossy()));
        let decoded: super::super::agent::DownloadRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.profiles.len(), 2);
        assert!(decoded.options.revision.as_deref() == Some("gb202"));
    }

    #[test]
    fn reading_an_executable_requires_an_explicit_path_on_every_controller_platform() {
        assert!(read_executable(None).unwrap().is_none());
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("flare");
        assert!(read_executable(Some(&path)).is_err());
        fs::write(&path, b"chosen executable").unwrap();
        assert_eq!(
            read_executable(Some(&path)).unwrap().unwrap(),
            b"chosen executable"
        );
    }

    #[test]
    fn launching_uses_each_nodes_installed_executable_without_uploading_a_binary() {
        check_launch(None);
    }

    #[test]
    fn launching_uploads_and_runs_an_explicit_executable_override() {
        check_launch(Some(
            b"#!/bin/sh\necho \"$0\"\necho \"$@\"\nif [ -f \"$2\" ]; then od -An -tx1 -j 40000 -N 4 \"$2\"; fi\nexit 0\n",
        ));
    }

    /// A controller over two in-process agents paired with its key, scripts as the executables,
    /// and a two-rank core whose "primary" is a plain file: rank 0 reads all of it, rank 1
    /// two ranges. Launching exercises PUT, RUN and output following, while staging exercises
    /// TRANSFER and FETCH. The rank scripts report arguments without loading a model.
    fn check_launch(executable: Option<&[u8]>) {
        let zero = harness(21);
        let one = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[21; 32]).unwrap(),
            ..harness(22)
        };
        let record = {
            let mut session = pair_accept_first(&zero);
            session.request(frame::STATUS, &json!({})).unwrap();
            pair_accept_first(&one);
            crate::orbit::agent::tests::record(&zero.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let node = |h: &crate::orbit::agent::tests::Harness, name: &str| Node {
            name: name.into(),
            fingerprint: h.agent.key.public().fingerprint(),
            public_key: h.agent.key.public().to_hex(),
            address: h.address.clone(),
        };
        let nodes = vec![node(&zero, "zero"), node(&one, "one")];
        let mut orbit = Orbit {
            controllers: Some(record),
            node: nodes.clone(),
            cluster: Default::default(),
            group: Vec::new(),
        };
        orbit.cluster.insert(
            "pair".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["zero".into(), "one".into()],
            },
        );
        let mut controller = Controller::new(
            Key::from_seed(&[21; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let primary = temp.path().join("model.safetensors");
        let bytes: Vec<u8> = (0..50_000u32).map(|i| (i % 241) as u8).collect();
        fs::write(&primary, &bytes).unwrap();
        let core = ResolvedCore {
            export: "export".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: None,
            deployment_id: None,
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: bytes.len() as u64,
            }],
            ranks: vec![
                vec![RankFile {
                    name: "model.safetensors".into(),
                    size: bytes.len() as u64,
                    ranges: vec![(0, bytes.len() as u64)],
                }],
                vec![RankFile {
                    name: "model.safetensors".into(),
                    size: bytes.len() as u64,
                    ranges: vec![(0, 4096), (40_000, 8_000)],
                }],
            ],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test-publisher".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller {
                primary: primary.clone(),
            },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: true,
                rank_bytes: vec![1 << 30, 1 << 30],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };
        let single_host = ResolvedCore {
            ranks: vec![core.ranks[0].clone()],
            needs: CoreNeeds {
                multi_host: false,
                ..core.needs.clone()
            },
            ..core.clone()
        };
        let launch = controller
            .launch(
                "single",
                &nodes[..1],
                &single_host,
                executable,
                &LaunchOptions {
                    name: "single".into(),
                    placements: vec![vec![]],
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(launch.grant.single_host);
        assert!(launch.grant.rendezvous.is_empty());
        let events = follow(
            launch
                .ranks
                .into_iter()
                .map(|(node, session)| (0, node.name, session))
                .collect(),
        );
        assert_eq!(
            events
                .recv_timeout(Duration::from_secs(20))
                .unwrap()
                .result
                .unwrap(),
            0
        );
        controller.save().unwrap();
        controller.remove(&launch.grant.group).unwrap();

        let launch = controller
            .launch(
                "pair",
                &nodes,
                &core,
                executable,
                &LaunchOptions {
                    name: "pair".into(),
                    placements: vec![
                        vec!["GPU-aaaaaaaa-0000-0000-0000-000000000000".into()],
                        vec!["GPU-aaaaaaaa-0000-0000-0000-000000000000".into()],
                    ],
                    serving: vec![],
                    rank_zero: vec!["--port".into(), "8001".into()],
                    roce_ring: true,
                    transfer_streams: Some(8),
                    stage_only: false,
                    roce_chain: false,
                    roce_proxy: false,
                    spec_digest: None,
                },
            )
            .unwrap();
        assert_eq!(launch.grant.members.len(), 2);
        assert_eq!(launch.grant.rendezvous, "127.0.0.1:29800");
        assert_eq!(launch.grant.name, "pair");
        assert!(
            launch
                .grant
                .members
                .iter()
                .all(|m| m.gpus == ["GPU-aaaaaaaa-0000-0000-0000-000000000000"])
        );
        let events = follow(
            launch
                .ranks
                .into_iter()
                .enumerate()
                .map(|(rank, (node, session))| (rank, node.name, session))
                .collect(),
        );
        let mut exits = BTreeMap::new();
        for _ in 0..2 {
            let end = events.recv_timeout(Duration::from_secs(20)).unwrap();
            exits.insert(end.rank, end.result.unwrap());
        }
        assert_eq!(exits, BTreeMap::from([(0, 0), (1, 0)]));

        // Rank zero holds the complete core in its unified `helios::core::cache::Root`. Peer
        // processes fetch their own shards during serving bootstrap; the controller starts them
        // without a local core.
        let complete_entry = zero
            .agent
            .resolve_orbit_entry(&launch.grant.complete_directory())
            .unwrap()
            .expect("complete core published in rank zero Root");
        let complete = complete_entry.directory().join("model.safetensors");
        assert_eq!(fs::read(&complete).unwrap(), bytes);
        assert!(complete.with_file_name(".verified").is_file());
        assert!(
            one.agent
                .resolve_orbit_entry(&launch.grant.cache_directory(1))
                .unwrap()
                .is_none()
        );
        for harness in [&zero, &one] {
            let selected = match executable {
                Some(bytes) => {
                    let binary = harness
                        .agent
                        .cache
                        .join("bin")
                        .join(cache::binary_name(bytes));
                    assert_eq!(fs::read(&binary).unwrap(), bytes);
                    binary
                }
                None => {
                    assert_eq!(
                        fs::read_dir(harness.agent.cache.join("bin"))
                            .unwrap()
                            .count(),
                        0
                    );
                    harness.temp.path().join("installed-flare")
                }
            };
            let mut session = crate::orbit::agent::tests::connect(harness, &harness.controller);
            session
                .request(frame::ATTACH, &json!({"group": launch.grant.group}))
                .unwrap();
            let (lines, exit) = crate::orbit::agent::tests::collect(&mut session);
            assert_eq!(exit, 0);
            if std::ptr::eq(harness, &one) {
                assert!(
                    lines
                        .iter()
                        .any(|line| line.starts_with("run --core-cache ")
                            && line.contains("--rank 1 --rendezvous 127.0.0.1:29800")),
                    "{lines:?}"
                );
            }
            assert!(
                lines.contains(&selected.to_string_lossy().into_owned()),
                "{lines:?}"
            );
        }

        controller.orbit.save_group(GroupSpec {
            name: "pair".into(),
            core: primary.to_string_lossy().into_owned(),
            ..GroupSpec::default()
        });
        controller.save().unwrap();
        controller.remove(&launch.grant.group).unwrap();
        assert!(controller.orbit.group("pair").is_some());
        for node in &nodes {
            assert!(
                controller
                    .node_status(node, None)
                    .unwrap()
                    .groups
                    .is_empty()
            );
        }
        controller.remove("pair").unwrap();
        assert!(
            Orbit::load(&controller.orbit_path)
                .unwrap()
                .group
                .is_empty()
        );
        assert!(complete.is_file());
        assert!(
            one.agent
                .resolve_orbit_entry(&launch.grant.cache_directory(1))
                .unwrap()
                .is_none()
        );

        // Staging places and verifies the core on BOTH rank zero and peers without executables or ranks.
        let staged = ResolvedCore {
            export: "export2".into(),
            ..core.clone()
        };
        let launch = controller
            .launch(
                "push",
                &nodes,
                &staged,
                None,
                &LaunchOptions {
                    name: "push-model".into(),
                    placements: vec![vec![], vec![]],
                    stage_only: true,
                    ..LaunchOptions::default()
                },
            )
            .unwrap();
        assert!(launch.ranks.is_empty());
        assert_eq!(launch.grant.name, "push-model");
        let zero_staged = zero
            .agent
            .resolve_orbit_entry(&launch.grant.complete_directory())
            .unwrap()
            .expect("nodes[0] verified and published after orbit push");
        assert_eq!(
            fs::read(zero_staged.directory().join("model.safetensors")).unwrap(),
            bytes
        );
        assert!(zero_staged.directory().join(".verified").is_file());
        let staged_rank_entry = one
            .agent
            .resolve_orbit_entry(&launch.grant.cache_directory(1))
            .unwrap()
            .expect("peer rank published in helios::core::cache::Root");
        let staged_rank = staged_rank_entry.directory().join("model.safetensors");
        assert_eq!(
            fs::read(&staged_rank).unwrap()[40_000..48_000],
            bytes[40_000..48_000]
        );
        assert!(staged_rank.with_file_name(".verified").is_file());
        assert_eq!(one.verified.lock().unwrap().len(), 1);

        // A source outside the ring stages once on rank zero, which serves the peer over fabric.
        let outside = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[21; 32]).unwrap(),
            ..harness(23)
        };
        pair_accept_first(&outside);
        let external = ResolvedCore {
            export: "external".into(),
            holder: Holder::Node {
                node: node(&outside, "outside"),
                path: primary.to_string_lossy().into_owned(),
            },
            ..core.clone()
        };
        let staged = controller
            .launch(
                "push",
                &nodes,
                &external,
                None,
                &LaunchOptions {
                    name: "external".into(),
                    placements: vec![vec![], vec![]],
                    stage_only: true,
                    roce_ring: true,
                    ..LaunchOptions::default()
                },
            )
            .unwrap();
        let complete = zero
            .agent
            .resolve_orbit_entry(&staged.grant.complete_directory())
            .unwrap()
            .expect("external complete core published on rank zero")
            .directory()
            .join("model.safetensors");
        assert_eq!(fs::read(&complete).unwrap(), bytes);
        assert!(complete.with_file_name(".verified").is_file());
        let partial = one
            .agent
            .resolve_orbit_entry(&staged.grant.cache_directory(1))
            .unwrap()
            .expect("external peer rank published on rank one")
            .directory()
            .join("model.safetensors");
        assert_eq!(
            fs::read(&partial).unwrap()[40_000..48_000],
            bytes[40_000..48_000]
        );
        assert!(partial.with_file_name(".verified").is_file());

        // A second launch is refused while a group runs; after exit it reuses the cache.
        let again = controller
            .launch(
                "pair",
                &nodes,
                &core,
                executable,
                &LaunchOptions {
                    name: "pair".into(),
                    placements: vec![vec![], vec![]],
                    ..LaunchOptions::default()
                },
            )
            .unwrap();
        let (zero_session, one_session): (Vec<_>, Vec<_>) =
            again.ranks.into_iter().partition(|(n, _)| n.name == "zero");
        drop(zero_session);
        drop(one_session);
        let _ = Arc::clone(&zero.agent);
    }

    #[test]
    fn default_group_names_preserve_repository_names_and_omit_revisions() {
        assert_eq!(
            default_group_name("owner/Qwen3.8-Flash-Next-FLARE"),
            "Qwen3.8-Flash-Next-FLARE"
        );
        assert_eq!(
            default_group_name("owner/Qwen3.8-Flash-Next-FLARE@release/gb10"),
            "Qwen3.8-Flash-Next-FLARE"
        );
        assert_eq!(default_group_name("/models/qwen3.8.safetensors"), "qwen3.8");
    }

    #[test]
    fn repository_revisions_follow_candidate_gpus_and_explicit_values() {
        let status = |revision: &str, index: u32, group: Option<&str>| {
            serde_json::from_value::<NodeStatus>(json!({
                "fingerprint": "node", "free_bytes": 0, "controllers_revision": 1,
                "gpus": [{"index": index, "uuid": "GPU", "name": "GPU", "revision": revision,
                    "memory_total": 0, "memory_free": 0, "group": group}]
            }))
            .unwrap()
        };
        let options = crate::cli::HubOptions::default();
        let sparks = vec![status("gb10", 0, None), status("gb10", 0, None)];
        assert_eq!(
            repository_revision("owner/model", &options, &sparks, &[]).unwrap(),
            "gb10"
        );
        assert_eq!(
            repository_revision("owner/model@release", &options, &[], &[]).unwrap(),
            "release"
        );
        let explicit = crate::cli::HubOptions {
            revision: Some("chosen".into()),
            ..Default::default()
        };
        assert_eq!(
            repository_revision("owner/model@release", &explicit, &[], &[]).unwrap(),
            "chosen"
        );
        let mixed = vec![status("gb10", 0, None), status("gb202", 1, None)];
        assert!(repository_revision("owner/model", &options, &mixed, &[]).is_err());
        assert_eq!(
            repository_revision("owner/model", &options, &mixed, &[0]).unwrap(),
            "gb10"
        );
        let occupied = vec![status("gb202", 0, Some("running")), status("gb10", 0, None)];
        assert_eq!(
            repository_revision("owner/model", &options, &occupied, &[]).unwrap(),
            "gb10"
        );
        assert!(repository_revision("owner/model", &options, &[], &[]).is_err());
    }

    #[test]
    fn launch_times_format_as_compact_utc_in_group_identifiers() {
        assert_eq!(compact_utc(0), "19700101T000000Z");
        assert_eq!(compact_utc(951_782_400), "20000229T000000Z");
        assert_eq!(compact_utc(1_792_423_800), "20261019T153000Z");
        assert_eq!(compact_utc(4_107_628_799), "21000301T235959Z");
        assert_eq!(
            group_id("sparks", 1_792_423_800, &[0x3f, 0x9c]),
            "sparks-20261019T153000Z-3f9c"
        );
    }

    #[test]
    fn core_references_name_an_orbit_node_and_an_absolute_path() {
        let is_node = |name: &str| name == "maxwell";
        assert_eq!(
            parse_core_reference("maxwell:/data/glm.safetensors", is_node),
            CoreReference::Node {
                node: "maxwell".into(),
                path: "/data/glm.safetensors".into(),
            }
        );
        for local in [
            "/data/glm.safetensors",
            "glm.safetensors",
            "hertz:/data/glm.safetensors",
            "maxwell:glm.safetensors",
            "./maxwell:/glm.safetensors",
        ] {
            assert_eq!(
                parse_core_reference(local, is_node),
                CoreReference::Local(local.into())
            );
        }
    }

    #[test]
    fn rank_zero_urls_follow_its_bind_options() {
        let options = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(serving_url(&[], "maxwell:29900"), "http://127.0.0.1:8000");
        assert_eq!(
            serving_url(
                &options(&["--host", "0.0.0.0", "--port=8001"]),
                "maxwell:29900"
            ),
            "http://maxwell:8001"
        );
        assert_eq!(
            serving_url(&options(&["--host=::"]), "[fd00::1]:29900"),
            "http://[fd00::1]:8000"
        );
        assert_eq!(
            serving_url(
                &options(&["--host", "10.0.0.2", "--port", "9000"]),
                "maxwell:29900"
            ),
            "http://10.0.0.2:9000"
        );
    }

    #[test]
    fn mirrored_ranges_follow_each_core_carrier() {
        let payload = json!({
            "__metadata__": {"format": "flare-payload"},
            "flare.manifest": {"dtype": "U8", "shape": [10], "data_offsets": [0, 10]},
            "flare.locations": {"dtype": "U8", "shape": [20], "data_offsets": [10, 30]},
            "flare.derivations": {"dtype": "U8", "shape": [5], "data_offsets": [30, 35]},
            "flare.body.0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef": {
                "dtype": "U8", "shape": [15], "data_offsets": [35, 50]
            },
            "weights.layer-000": {"dtype": "U8", "shape": [100], "data_offsets": [50, 150]},
        });
        assert_eq!(
            mirrored_ranges(&payload, 1000, 8).unwrap(),
            vec![(8, 10), (18, 20), (38, 5), (43, 15)]
        );

        let packed = json!({
            "__metadata__": {"format": "flare"},
            "flare.metadata": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]},
        });
        assert_eq!(mirrored_ranges(&packed, 1000, 8).unwrap(), vec![(8, 16)]);

        let snapshot = json!({
            "__metadata__": {"format": "flare-snapshot"},
            "flare.metadata": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]},
            "flare.layout": {"dtype": "U8", "shape": [24], "data_offsets": [16, 40]},
        });
        assert_eq!(mirrored_ranges(&snapshot, 1000, 8).unwrap(), vec![(8, 40)]);

        let unknown = json!({"__metadata__": {"format": "other"}});
        assert!(mirrored_ranges(&unknown, 1000, 8).is_err());
        let empty = json!({"__metadata__": {"format": "flare-payload"}});
        assert!(mirrored_ranges(&empty, 1000, 8).is_err());
    }

    #[test]
    fn companion_paths_allow_nesting_but_not_traversal() {
        assert!(companion_path_is_valid(
            "weights/tp4/rank-0/layer.safetensors"
        ));
        assert!(companion_path_is_valid(
            "deployments/abc/rank-1/graphs.safetensors"
        ));
        assert!(!companion_path_is_valid(""));
        assert!(!companion_path_is_valid("/absolute.safetensors"));
        assert!(!companion_path_is_valid("../escape.safetensors"));
        assert!(!companion_path_is_valid("weights/../../escape.safetensors"));
        assert!(!companion_path_is_valid("weights//empty.safetensors"));
        assert!(!companion_path_is_valid(".hidden"));
    }

    #[test]
    fn mirror_core_reads_a_distributed_directory_core() {
        use flare_helios::core::{
            container::{PAYLOAD_FORMAT, Source, Writer},
            schema::{self, wire},
        };
        use prost::Message;

        let zero = harness(31);
        let record = {
            let mut session = pair_accept_first(&zero);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&zero.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let node = Node {
            name: "zero".into(),
            fingerprint: zero.agent.key.public().fingerprint(),
            public_key: zero.agent.key.public().to_hex(),
            address: zero.address.clone(),
        };
        let nodes = vec![node.clone()];
        let mut orbit = Orbit {
            controllers: Some(record),
            node: nodes.clone(),
            cluster: Default::default(),
            group: Vec::new(),
        };
        orbit.cluster.insert(
            "pair".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["zero".into()],
            },
        );
        let controller = Controller::new(
            Key::from_seed(&[31; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let core = temp.path().join("core");
        let nested = core.join("weights/tp4/rank-0/layer.safetensors");
        fs::create_dir_all(nested.parent().unwrap()).unwrap();
        let payload = b"layer payload".to_vec();
        let mut companion = Writer::new(File::create(&nested).unwrap(), PAYLOAD_FORMAT).unwrap();
        companion
            .add(
                "flare.payload",
                payload.len() as u64,
                Source::Bytes(payload),
            )
            .unwrap();
        companion.finish().unwrap();

        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![wire::PayloadLocation {
                payload_id: vec![7; 32],
                file: "weights/tp4/rank-0/layer.safetensors".into(),
                tensor: "flare.payload".into(),
                external_repository_id: 0,
            }],
            available_deployments: Vec::new(),
            external_repositories: Vec::new(),
        };
        let primary = core.join("model.safetensors");
        let mut writer = Writer::new(File::create(&primary).unwrap(), PAYLOAD_FORMAT).unwrap();
        writer
            .add("flare.manifest", 8, Source::Bytes(b"manifest".to_vec()))
            .unwrap();
        writer
            .add(
                "flare.locations",
                locations.encoded_len() as u64,
                Source::Bytes(locations.encode_to_vec()),
            )
            .unwrap();
        writer.finish().unwrap();

        let mirror = temp.path().join("mirror");
        fs::create_dir_all(&mirror).unwrap();
        let mirrored = controller
            .mirror_core(&node, primary.to_str().unwrap(), &mirror)
            .unwrap();
        assert_eq!(
            flare_helios::runtime_core::core_companions(&mirrored).unwrap(),
            vec!["weights/tp4/rank-0/layer.safetensors"]
        );
        assert!(
            mirror
                .join("weights/tp4/rank-0/layer.safetensors")
                .is_file()
        );
        assert_eq!(
            fs::metadata(mirror.join("weights/tp4/rank-0/layer.safetensors"))
                .unwrap()
                .len(),
            fs::metadata(&nested).unwrap().len()
        );
    }

    #[test]
    fn single_host_describe_derives_distinct_exports_from_envelope_digest() {
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let temp = tempfile::tempdir().unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[17u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Single".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let contract = flare_helios::runtime_core::wire::ServingContract {
            model_id: "single".into(),
            identity: "single-sm120".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let build = |name: &str, fill: u8, core_id_byte: u8| {
            let dir = temp.path().join(name);
            fs::create_dir_all(&dir).unwrap();
            let weights = vec![fill; 4096];
            let id = PayloadId::of(&weights);
            let raw = temp.path().join(format!("{name}-weights.bin"));
            fs::write(&raw, &weights).unwrap();
            let graph = temp.path().join(format!("{name}-graph.bin"));
            fs::write(&graph, b"graph-bytes").unwrap();
            let request = publish::PublishRequest {
                core: wire::CoreBody {
                    model_identity: "owner/single".into(),
                    hardware_identity: "sm120".into(),
                    frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                    sampling_defaults: Some(
                        flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                    ),
                    publisher: Some(wire::PublisherMetadata {
                        namespace: "local-development".into(),
                        official_source: "local-development".into(),
                        development: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                payloads: vec![],
                deployments: vec![publish::PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: "sm120-tp1".into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(contract.clone()),
                        cluster: None,
                        ..Default::default()
                    },
                    ranks: vec![publish::PublishRank {
                        body: wire::RankBody {
                            rank: 0,
                            deployment_id: "sm120-tp1".into(),
                            context: Some(Default::default()),
                            allocations: vec![wire::Allocation {
                                name: "device-0".into(),
                                nbytes: weights.len() as u64,
                                alignment: 4096,
                                ..Default::default()
                            }],
                            initializers: vec![wire::Initializer {
                                allocation: "device-0".into(),
                                destination_offset: 0,
                                source: Some(wire::PayloadUse {
                                    slice: Some(wire::PayloadSlice {
                                        payload_id: id.as_bytes().to_vec(),
                                        offset: 0,
                                        nbytes: weights.len() as u64,
                                    }),
                                    role: wire::PayloadRole::Weights as i32,
                                }),
                            }],
                            graphs: vec![wire::Graph {
                                name: "decode".into(),
                                resource: 0,
                                node_count: 1,
                                ..Default::default()
                            }],
                            ..Default::default()
                        },
                        payloads: vec![publish::PublishPayload {
                            role: wire::PayloadRole::Weights,
                            relative: "weights/layer-000.safetensors".into(),
                            source: container::Slice::new(
                                std::sync::Arc::new(File::open(&raw).unwrap()),
                                0,
                                weights.len() as u64,
                            )
                            .unwrap()
                            .into(),
                            id,
                            tensor: None,
                        }],
                        resources: vec![publish::PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph,
                            nbytes: 11,
                        }],
                    }],
                    payloads: vec![],
                }],
                core_id: [core_id_byte; 32],
                public_key,
                accepted: "local-development".into(),
                no_weights: false,
            };
            publish::publish(&request, &key, publish::Destination::Directory(&dir)).unwrap();
            let primary = dir.join("model.safetensors");
            let verified = flare_helios::runtime_core::VerifiedCore::open(
                &primary,
                std::slice::from_ref(&publisher),
                None,
            )
            .unwrap();
            let authorized = verified.authorize("local-development", false).unwrap();
            describe(
                &authorized,
                &primary,
                publisher.clone(),
                Holder::Controller {
                    primary: primary.clone(),
                },
            )
            .unwrap()
        };

        let first = build("v1", 0x11, 1);
        let second = build("v2", 0x22, 2);
        // Same-arch single-host Payload cores share `model.safetensors` and identical lengths.
        assert_eq!(first.files[0].name, "model.safetensors");
        assert_eq!(second.files[0].name, "model.safetensors");
        assert_eq!(first.files[0].size, second.files[0].size);
        assert_ne!(first.envelope_digest, second.envelope_digest);
        assert_ne!(
            first.export, second.export,
            "single-host Payload cores must not collide on export=\"model\""
        );
        assert!(
            first.export.starts_with("model-")
                && first.export.ends_with(&hex(&first.envelope_digest[..8])),
            "{}",
            first.export
        );
        assert_eq!(first.tensor_parallel, Some(1));
        assert_eq!(second.tensor_parallel, Some(1));

        // Saved `--tensor-parallel` overridden on the CLI keeps only the last value.
        let mut serving = vec![
            "--tensor-parallel".into(),
            "2".into(),
            "--max-concurrency".into(),
            "8".into(),
            "--tensor-parallel=4".into(),
        ];
        assert_eq!(deduplicate_tensor_parallel(&mut serving), Some("4".into()));
        assert_eq!(
            serving,
            vec!["--max-concurrency", "8", "--tensor-parallel", "4"]
        );
    }

    #[test]
    fn persistent_group_tracks_config_reserve_edits_and_preserves_explicit_limit() {
        use clap::{CommandFactory, FromArgMatches};

        let dir = tempfile::tempdir().unwrap();
        let orbit_path = dir.path().join("orbit.toml");
        let home = Path::new("/home/test-user");

        let parse_run = |args: &[&str], config_toml: &str| -> (Vec<String>, Option<MemoryLimit>) {
            let cfg = crate::config::Configuration::parse(config_toml).unwrap();
            let matches = crate::cli::Cli::command()
                .try_get_matches_from(args)
                .unwrap();
            let mut parsed = crate::cli::Cli::from_arg_matches(&matches).unwrap();
            cfg.apply(&mut parsed, &matches, home).unwrap();
            let crate::cli::Command::Orbit(orbit) = parsed.command else {
                panic!("expected orbit command");
            };
            let crate::cli::OrbitCommand::Run(run) = orbit.command else {
                panic!("expected orbit run");
            };
            let run_matches = matches
                .subcommand_matches("orbit")
                .unwrap()
                .subcommand_matches("run")
                .unwrap();
            (run.rank_options(run_matches), run.config_memory_limit)
        };

        // 1. Persist a group with [memory] reserve = "12 GiB" and no CLI --memory-limit.
        let (cli_serving, config_limit) = parse_run(
            &[
                "flare",
                "orbit",
                "run",
                "--name",
                "g",
                "--persistent",
                "model.safetensors",
                "--verify-weights",
            ],
            "[memory]\nreserve = '12 GiB'\n",
        );
        let mut orbit = Orbit::default();
        orbit.save_group(GroupSpec {
            name: "g".into(),
            core: "/models/model.safetensors".into(),
            serving: cli_serving.clone(),
            rank_zero: Vec::new(),
            nodes: Vec::new(),
            gpus: Vec::new(),
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: Vec::new(),
            trust_store: None,
        });
        orbit.save(&orbit_path).unwrap();
        let first_launch = apply_config_memory_limit(cli_serving, config_limit);
        assert_eq!(
            first_launch,
            vec![
                "--verify-weights".to_owned(),
                format!("--memory-limit={}", MemoryLimit::Reserve(12 << 30)),
            ]
        );

        // 2. Reload after changing [memory] reserve to "7 GiB": saved GroupSpec.serving must not
        //    contain --memory-limit, so the new 7 GiB reserve takes effect on launch.
        let reloaded = Orbit::load(&orbit_path).unwrap();
        let saved = reloaded.group("g").expect("saved group g");
        assert!(
            !saved
                .serving
                .iter()
                .any(|arg| arg == "--memory-limit" || arg.starts_with("--memory-limit=")),
            "config-derived --memory-limit must not be persisted: {:?}",
            saved.serving
        );
        let (cli_serving, config_limit) = parse_run(
            &["flare", "orbit", "run", "--name", "g"],
            "[memory]\nreserve = '7 GiB'\n",
        );
        let mut merged = saved.serving.clone();
        merged.extend(cli_serving);
        let second_launch = apply_config_memory_limit(merged, config_limit);
        assert_eq!(
            second_launch,
            vec![
                "--verify-weights".to_owned(),
                format!("--memory-limit={}", MemoryLimit::Reserve(7 << 30)),
            ]
        );

        // 3. Persist a group with an explicit CLI --memory-limit: it IS saved and wins over
        //    subsequent [memory] reserve edits.
        let (cli_serving, config_limit) = parse_run(
            &[
                "flare",
                "orbit",
                "run",
                "--name",
                "explicit",
                "--persistent",
                "model.safetensors",
                "--memory-limit=0.8",
            ],
            "[memory]\nreserve = '12 GiB'\n",
        );
        assert_eq!(config_limit, None);
        let mut orbit = Orbit::load(&orbit_path).unwrap();
        orbit.save_group(GroupSpec {
            name: "explicit".into(),
            core: "/models/model.safetensors".into(),
            serving: cli_serving,
            rank_zero: Vec::new(),
            nodes: Vec::new(),
            gpus: Vec::new(),
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: Vec::new(),
            trust_store: None,
        });
        orbit.save(&orbit_path).unwrap();

        let reloaded = Orbit::load(&orbit_path).unwrap();
        let saved = reloaded.group("explicit").expect("saved group explicit");
        assert_eq!(saved.serving, vec!["--memory-limit=0.8".to_owned()]);

        let (cli_serving, config_limit) = parse_run(
            &["flare", "orbit", "run", "--name", "explicit"],
            "[memory]\nreserve = '7 GiB'\n",
        );
        let mut merged = saved.serving.clone();
        merged.extend(cli_serving);
        assert_eq!(
            apply_config_memory_limit(merged, config_limit),
            vec!["--memory-limit=0.8".to_owned()]
        );

        // Two-token `--memory-limit <val>` form saved in orbit.toml is also respected.
        assert_eq!(
            apply_config_memory_limit(
                vec!["--memory-limit".into(), "0.8".into()],
                Some(MemoryLimit::Reserve(7 << 30)),
            ),
            vec!["--memory-limit".to_owned(), "0.8".to_owned()]
        );

        // Explicit CLI --memory-limit still overrides a saved group's stored limit.
        let (cli_serving, config_limit) = parse_run(
            &[
                "flare",
                "orbit",
                "run",
                "--name",
                "explicit",
                "--memory-limit=-4G",
            ],
            "[memory]\nreserve = '7 GiB'\n",
        );
        let mut merged = saved.serving.clone();
        merged.extend(cli_serving);
        assert_eq!(
            apply_config_memory_limit(merged, config_limit),
            vec![
                "--memory-limit=0.8".to_owned(),
                format!("--memory-limit={}", MemoryLimit::Reserve(4 << 30)),
            ]
        );
    }

    #[test]
    fn controller_put_outlasting_initial_grant_resigns_before_verification() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let zero = harness(41);
        let record = {
            let mut session = pair_accept_first(&zero);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&zero.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let node_zero = Node {
            name: "zero".into(),
            fingerprint: zero.agent.key.public().fingerprint(),
            public_key: zero.agent.key.public().to_hex(),
            address: zero.address.clone(),
        };
        let mut orbit = Orbit {
            controllers: Some(record),
            node: vec![node_zero.clone()],
            cluster: Default::default(),
            group: Vec::new(),
        };
        orbit.cluster.insert(
            "single".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["zero".into()],
            },
        );
        let controller = Controller::new(
            Key::from_seed(&[41; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let primary = temp.path().join("model.safetensors");
        let shard = temp.path().join("shard-0.safetensors");
        let primary_bytes = vec![0x5Au8; 4096];
        let shard_bytes = vec![0xA5u8; 8192];
        fs::write(&primary, &primary_bytes).unwrap();
        fs::write(&shard, &shard_bytes).unwrap();
        let core = ResolvedCore {
            export: "export-758".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: None,
            deployment_id: None,
            files: vec![
                CoreEntry {
                    name: "model.safetensors".into(),
                    size: primary_bytes.len() as u64,
                },
                CoreEntry {
                    name: "shard-0.safetensors".into(),
                    size: shard_bytes.len() as u64,
                },
            ],
            ranks: vec![vec![
                RankFile {
                    name: "model.safetensors".into(),
                    size: primary_bytes.len() as u64,
                    ranges: vec![(0, primary_bytes.len() as u64)],
                },
                RankFile {
                    name: "shard-0.safetensors".into(),
                    size: shard_bytes.len() as u64,
                    ranges: vec![(0, shard_bytes.len() as u64)],
                },
            ]],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test-publisher".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller {
                primary: primary.clone(),
            },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: false,
                rank_bytes: vec![1 << 30],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };

        // Call 0 (initial launch grant before PUT) returns an already-expired window
        // simulating a >600 s cold-cache upload; calls 1 (post-PUT verification) and
        // 2 (RUN) issue fresh windows.
        let calls = AtomicUsize::new(0);
        let launch = controller
            .launch_with_grant_window(
                "single",
                std::slice::from_ref(&node_zero),
                &core,
                None,
                &LaunchOptions {
                    name: "single-758".into(),
                    placements: vec![vec![]],
                    ..Default::default()
                },
                &|| {
                    let current = now();
                    match calls.fetch_add(1, Ordering::AcqRel) {
                        0 => (
                            current.saturating_sub(GRANT_SECONDS + 105),
                            current.saturating_sub(105),
                        ),
                        _ => (current, current + GRANT_SECONDS),
                    }
                },
            )
            .unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 3);
        assert!(launch.grant.expires >= now());
        let events = follow(
            launch
                .ranks
                .into_iter()
                .map(|(node, session)| (0, node.name, session))
                .collect(),
        );
        assert_eq!(
            events
                .recv_timeout(Duration::from_secs(20))
                .unwrap()
                .result
                .unwrap(),
            0
        );
    }

    struct FetchSourceGuard {
        address: String,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        accept_thread: Option<thread::JoinHandle<()>>,
    }

    impl Drop for FetchSourceGuard {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::Release);
            let _ = std::net::TcpStream::connect(&self.address);
            if let Some(handle) = self.accept_thread.take() {
                let _ = handle.join();
            }
        }
    }

    /// Spawn a local Orbit-protocol source listener serving `files` over `frame::FETCH`,
    /// invoking `on_fetch(name, &grant)` to inject deterministic grant expiry or I/O errors.
    /// Uses blocking accept with a RAII drop guard that wakes and joins all threads cleanly.
    fn spawn_fetch_source(
        source_seed: [u8; 32],
        controller_pub: super::super::identity::PublicKey,
        files: std::collections::BTreeMap<String, Vec<u8>>,
        on_fetch: impl Fn(&str, &Grant) -> Result<(), String> + Send + Sync + 'static,
    ) -> (Node, FetchSourceGuard) {
        use super::super::PROTOCOL_VERSION;
        use super::super::agent::{Hello, exchange_hello};
        use std::sync::atomic::{AtomicBool, Ordering};

        let source_key = Key::from_seed(&source_seed).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let node = Node {
            name: "source".into(),
            fingerprint: source_key.public().fingerprint(),
            public_key: source_key.public().to_hex(),
            address: address.clone(),
        };
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_thread = std::sync::Arc::clone(&stop);
        let on_fetch = std::sync::Arc::new(on_fetch);
        let accept_thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while let Ok((stream, _)) = listener.accept() {
                if stop_thread.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                let key = Key::from_seed(&source_seed).unwrap();
                let files = files.clone();
                let on_fetch = std::sync::Arc::clone(&on_fetch);
                workers.push(thread::spawn(move || {
                    let Ok(mut session) = Session::accept(stream, &key) else {
                        return;
                    };
                    let hello = Hello {
                        version: PROTOCOL_VERSION,
                        kind: "node".into(),
                        name: "source".into(),
                        public_key: key.public().to_hex(),
                        controllers_revision: 1,
                        free_bytes: 1 << 40,
                        executable: None,
                        download_progress: true,
                        roce_hairpin: true,
                        sleep: true,
                        sparse_transfer: true,
                    };
                    if exchange_hello(&mut session, &hello).is_err() {
                        return;
                    }
                    let Ok((tag, length)) = session.read_header() else {
                        return;
                    };
                    if tag != frame::FETCH {
                        let _ = session.error("unexpected frame");
                        return;
                    }
                    let Ok(body) = session.read_body(length, FRAME_LIMIT) else {
                        return;
                    };
                    let Ok(request) = serde_json::from_slice::<Value>(&body) else {
                        let _ = session.error("invalid fetch json");
                        return;
                    };
                    let Ok(signed) = serde_json::from_value::<Signed>(request["grant"].clone())
                    else {
                        let _ = session.error("missing grant");
                        return;
                    };
                    let Ok(grant) = signed.verify::<Grant>(|k| k == &controller_pub) else {
                        let _ = session.error("invalid grant signature");
                        return;
                    };
                    let name = request["name"].as_str().unwrap_or("");
                    if let Err(msg) = on_fetch(name, &grant) {
                        let _ = session.error(&msg);
                        return;
                    }
                    let Some(data) = files.get(name) else {
                        let _ = session.error("missing file");
                        return;
                    };
                    let _ = session.ok(data);
                }));
            }
            for worker in workers {
                let _ = worker.join();
            }
        });
        (
            node,
            FetchSourceGuard {
                address,
                stop,
                accept_thread: Some(accept_thread),
            },
        )
    }

    #[test]
    fn peer_transfer_refreshes_expired_grant_after_staging_progress() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let peer = harness(42);
        let record = {
            let mut session = pair_accept_first(&peer);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&peer.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let peer_node = Node {
            name: "peer".into(),
            fingerprint: peer.agent.key.public().fingerprint(),
            public_key: peer.agent.key.public().to_hex(),
            address: peer.address.clone(),
        };
        let source_seed = [43u8; 32];
        let primary_bytes = vec![0x11u8; 2048];
        let part_bytes = vec![0x22u8; 4096];
        let mut source_files = std::collections::BTreeMap::new();
        source_files.insert("model.safetensors".to_owned(), primary_bytes.clone());
        source_files.insert("part-1.safetensors".to_owned(), part_bytes.clone());

        let base_now = now();
        let first_expires = base_now + GRANT_SECONDS - 60;
        let second_expires = base_now + GRANT_SECONDS;
        let fetch_log: std::sync::Arc<Mutex<Vec<(String, u64)>>> =
            std::sync::Arc::new(Mutex::new(Vec::new()));
        let fetch_log_src = std::sync::Arc::clone(&fetch_log);
        let (source_node, stop_source) = spawn_fetch_source(
            source_seed,
            peer.controller.public(),
            source_files,
            move |name, grant| {
                fetch_log_src
                    .lock()
                    .unwrap()
                    .push((name.to_owned(), grant.expires));
                if name == "part-1.safetensors" && grant.expires == first_expires {
                    return Err(GRANT_EXPIRED.to_owned());
                }
                Ok(())
            },
        );

        let orbit = Orbit {
            controllers: Some(record),
            node: vec![source_node.clone(), peer_node.clone()],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[42; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let (mut session, _) = controller.node_session(&peer_node).unwrap();
        let status = status_on(&mut session, None).unwrap();
        let binary_bytes = b"#!/bin/sh\nexit 0\n";
        let binary_name = cache::binary_name(binary_bytes);
        put(
            &mut session,
            "binary",
            &binary_name,
            binary_bytes.len() as u64,
            &mut &binary_bytes[..],
        )
        .unwrap();

        let grant_template = Grant {
            group: "peer-refresh-group".into(),
            name: "peer-refresh".into(),
            core: Core {
                export: "export-peer-refresh".into(),
                length: primary_bytes.len() as u64,
                files: vec!["model.safetensors".into(), "part-1.safetensors".into()],
                source: Some(Source {
                    public_key: source_node.public_key.clone(),
                    path: "/unused/model.safetensors".into(),
                }),
                envelope_digest: [0u8; 32],
                tensor_parallel: None,
                deployment_id: None,
            },
            members: vec![
                Member {
                    rank: 0,
                    name: source_node.name.clone(),
                    public_key: source_node.public_key.clone(),
                    address: source_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
                Member {
                    rank: 1,
                    name: peer_node.name.clone(),
                    public_key: peer_node.public_key.clone(),
                    address: peer_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
            ],
            rendezvous: "127.0.0.1:29800".into(),
            serving: vec![],
            rank_zero: vec![],
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            issued: base_now,
            expires: first_expires,
        };
        let files = vec![
            RankFile {
                name: "model.safetensors".into(),
                size: primary_bytes.len() as u64,
                ranges: vec![(0, primary_bytes.len() as u64)],
            },
            RankFile {
                name: "part-1.safetensors".into(),
                size: part_bytes.len() as u64,
                ranges: vec![(0, part_bytes.len() as u64)],
            },
        ];
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test-publisher".into(),
            public_key: [1; 32],
            development: false,
        };
        let window_calls = AtomicUsize::new(0);
        controller
            .transfer_with_fresh_grant(
                &mut session,
                &peer_node,
                &status,
                &grant_template,
                &|| match window_calls.fetch_add(1, Ordering::AcqRel) {
                    0 => (base_now.saturating_sub(60), first_expires),
                    _ => (base_now, second_expires),
                },
                &publisher,
                &source_node,
                &grant_template.cache_directory(1),
                &files,
                1,
                None,
                None,
                None,
                Some((&binary_name, binary_bytes)),
                false,
            )
            .unwrap();
        drop(stop_source);

        assert_eq!(window_calls.load(Ordering::Acquire), 2);
        let log = fetch_log.lock().unwrap().clone();
        assert_eq!(
            log,
            vec![
                ("model.safetensors".to_owned(), first_expires),
                ("part-1.safetensors".to_owned(), first_expires),
                ("part-1.safetensors".to_owned(), second_expires),
            ],
            "model.safetensors must not be re-fetched after staging, and part-1 must resume with refreshed grant"
        );
        // Reconnected session stays live and still holds the binary override.
        assert!(
            have(
                &mut session,
                "binary",
                &binary_name,
                binary_bytes.len() as u64,
                None,
                None,
                None,
            )
            .unwrap()
        );
    }

    #[test]
    fn peer_transfer_does_not_loop_when_grant_expires_without_progress() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let peer = harness(44);
        let record = {
            let mut session = pair_accept_first(&peer);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&peer.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let peer_node = Node {
            name: "peer".into(),
            fingerprint: peer.agent.key.public().fingerprint(),
            public_key: peer.agent.key.public().to_hex(),
            address: peer.address.clone(),
        };
        let source_key = Key::from_seed(&[45; 32]).unwrap();
        let source_node = Node {
            name: "source".into(),
            fingerprint: source_key.public().fingerprint(),
            public_key: source_key.public().to_hex(),
            address: "127.0.0.1:1".into(),
        };
        let orbit = Orbit {
            controllers: Some(record),
            node: vec![source_node.clone(), peer_node.clone()],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[44; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let files = vec![
            RankFile {
                name: "model.safetensors".into(),
                size: 1024,
                ranges: vec![(0, 1024)],
            },
            RankFile {
                name: "part-1.safetensors".into(),
                size: 2048,
                ranges: vec![(0, 2048)],
            },
        ];
        let grant_template = Grant {
            group: "clock-skew-group".into(),
            name: "clock-skew".into(),
            core: Core {
                export: "export-skew".into(),
                length: 1024,
                files: vec!["model.safetensors".into(), "part-1.safetensors".into()],
                source: Some(Source {
                    public_key: source_node.public_key.clone(),
                    path: "/unused/model.safetensors".into(),
                }),
                envelope_digest: [0u8; 32],
                tensor_parallel: None,
                deployment_id: None,
            },
            members: vec![
                Member {
                    rank: 0,
                    name: source_node.name.clone(),
                    public_key: source_node.public_key.clone(),
                    address: source_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
                Member {
                    rank: 1,
                    name: peer_node.name.clone(),
                    public_key: peer_node.public_key.clone(),
                    address: peer_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
            ],
            rendezvous: "127.0.0.1:29800".into(),
            serving: vec![],
            rank_zero: vec![],
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            issued: 0,
            expires: 0,
        };
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test-publisher".into(),
            public_key: [1; 32],
            development: false,
        };
        let directory = grant_template.cache_directory(1);

        // Case A: 0 staged files + persistent clock skew -> fails after 1 attempt (0 retries).
        let (mut session, _) = controller.node_session(&peer_node).unwrap();
        let status = status_on(&mut session, None).unwrap();
        let calls = AtomicUsize::new(0);
        let err = controller
            .transfer_with_fresh_grant(
                &mut session,
                &peer_node,
                &status,
                &grant_template,
                &|| {
                    calls.fetch_add(1, Ordering::AcqRel);
                    let t = now();
                    (t.saturating_sub(120), t.saturating_sub(1))
                },
                &publisher,
                &source_node,
                &directory,
                &files,
                1,
                None,
                None,
                None,
                None,
                true,
            )
            .unwrap_err();
        assert_eq!(err.to_string(), GRANT_EXPIRED);
        assert_eq!(calls.load(Ordering::Acquire), 1);

        // Case B: pre-existing stale staged file + persistent clock skew -> bounded at 2 attempts.
        let (mut put_session, _) = controller.node_session(&peer_node).unwrap();
        let stale = vec![0x33u8; 1024];
        put(
            &mut put_session,
            "core",
            &format!("{directory}/model.safetensors"),
            stale.len() as u64,
            &mut &stale[..],
        )
        .unwrap();
        drop(put_session);

        let (mut session, _) = controller.node_session(&peer_node).unwrap();
        let calls = AtomicUsize::new(0);
        let err = controller
            .transfer_with_fresh_grant(
                &mut session,
                &peer_node,
                &status,
                &grant_template,
                &|| {
                    calls.fetch_add(1, Ordering::AcqRel);
                    let t = now();
                    (t.saturating_sub(120), t.saturating_sub(1))
                },
                &publisher,
                &source_node,
                &directory,
                &files,
                1,
                None,
                None,
                None,
                None,
                true,
            )
            .unwrap_err();
        assert_eq!(err.to_string(), GRANT_EXPIRED);
        assert_eq!(calls.load(Ordering::Acquire), 2);
    }

    #[test]
    fn peer_transfer_does_not_retry_non_expiry_errors() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let peer = harness(46);
        let record = {
            let mut session = pair_accept_first(&peer);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&peer.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let peer_node = Node {
            name: "peer".into(),
            fingerprint: peer.agent.key.public().fingerprint(),
            public_key: peer.agent.key.public().to_hex(),
            address: peer.address.clone(),
        };
        let source_seed = [47u8; 32];
        let mut source_files = std::collections::BTreeMap::new();
        source_files.insert("model.safetensors".to_owned(), vec![0x44u8; 1024]);
        source_files.insert("part-1.safetensors".to_owned(), vec![0x55u8; 2048]);
        let (source_node, stop_source) = spawn_fetch_source(
            source_seed,
            peer.controller.public(),
            source_files,
            |name, _| {
                if name == "part-1.safetensors" {
                    return Err("simulated source io error".to_owned());
                }
                Ok(())
            },
        );
        let orbit = Orbit {
            controllers: Some(record),
            node: vec![source_node.clone(), peer_node.clone()],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[46; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );
        let (mut session, _) = controller.node_session(&peer_node).unwrap();
        let status = status_on(&mut session, None).unwrap();
        let files = vec![
            RankFile {
                name: "model.safetensors".into(),
                size: 1024,
                ranges: vec![(0, 1024)],
            },
            RankFile {
                name: "part-1.safetensors".into(),
                size: 2048,
                ranges: vec![(0, 2048)],
            },
        ];
        let grant_template = Grant {
            group: "io-err-group".into(),
            name: "io-err".into(),
            core: Core {
                export: "export-io-err".into(),
                length: 1024,
                files: vec!["model.safetensors".into(), "part-1.safetensors".into()],
                source: Some(Source {
                    public_key: source_node.public_key.clone(),
                    path: "/unused/model.safetensors".into(),
                }),
                envelope_digest: [0u8; 32],
                tensor_parallel: None,
                deployment_id: None,
            },
            members: vec![
                Member {
                    rank: 0,
                    name: source_node.name.clone(),
                    public_key: source_node.public_key.clone(),
                    address: source_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
                Member {
                    rank: 1,
                    name: peer_node.name.clone(),
                    public_key: peer_node.public_key.clone(),
                    address: peer_node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                },
            ],
            rendezvous: "127.0.0.1:29800".into(),
            serving: vec![],
            rank_zero: vec![],
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            issued: 0,
            expires: 0,
        };
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test-publisher".into(),
            public_key: [1; 32],
            development: false,
        };
        let calls = AtomicUsize::new(0);
        let err = controller
            .transfer_with_fresh_grant(
                &mut session,
                &peer_node,
                &status,
                &grant_template,
                &|| {
                    calls.fetch_add(1, Ordering::AcqRel);
                    let t = now();
                    (t, t + GRANT_SECONDS)
                },
                &publisher,
                &source_node,
                &grant_template.cache_directory(1),
                &files,
                1,
                None,
                None,
                None,
                None,
                true,
            )
            .unwrap_err();
        drop(stop_source);
        assert_eq!(err.to_string(), "simulated source io error");
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn test_deployment_capabilities(
        index: usize,
        id: &str,
        hardware_identity: &str,
        architecture: [i32; 2],
        tensor_parallel: u32,
        cluster_world: Option<u32>,
        fixed_device_bytes: u64,
        fixed_mapped_host_bytes: u64,
        pooled: bool,
        has_decode_graph: bool,
        kv_unit_bytes: u64,
        state_row_unit_bytes: u64,
    ) -> runtime_core::DeploymentCapabilities {
        const GIB_U64: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;
        let ranks = (0..tensor_parallel)
            .map(|rank| runtime_core::RankMemoryProfile {
                rank,
                fixed_device_bytes,
                fixed_mapped_host_bytes,
                uses_tma: false,
                device_pools: if pooled {
                    vec![runtime_core::DevicePoolBounds {
                        min_bytes: 338 * MIB_U64,
                        max_bytes: 64 * GIB_U64,
                        alignment: 2 * MIB_U64,
                    }]
                } else {
                    vec![]
                },
                kv_planes: vec![runtime_core::KvPlaneBounds {
                    name: "kv".into(),
                    unit_bytes: kv_unit_bytes,
                    alignment: 2 * MIB_U64,
                    maximum: 65536,
                    pin_in_device: false,
                }],
                state_row_name: "state_pool".into(),
                state_row_unit_bytes,
                state_row_alignment: 2 * MIB_U64,
                state_row_maximum: 256,
                codec_fields: vec![],
                async_channels: if pooled {
                    vec![(4096, 64 * GIB_U64)]
                } else {
                    vec![]
                },
                has_external_extents: pooled,
                engram: runtime_core::EngramRankBytes::default(),
            })
            .collect();
        runtime_core::DeploymentCapabilities {
            index,
            deployment_id: id.into(),
            hardware_identity: hardware_identity.into(),
            architecture,
            tensor_parallel,
            cluster_world,
            has_device_pool: pooled,
            has_async_transfers: pooled,
            has_external_extents: pooled,
            has_mapped_host_weights: fixed_mapped_host_bytes >= GIB_U64,
            max_active: 16,
            speculative_widths: vec![1, 6],
            max_draft_tokens: 5,
            has_decode_graph,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            spec_draft_page_offset: 0,
            plain_draft_page_offset: 0,
            max_sequence_tokens: 262_144,
            page_tokens: 64,
            logical_page_tokens: 64,
            reserve_bytes: 2 * GIB_U64,
            engram: runtime_core::EngramMemoryProfile::default(),
            input_window_bytes: 0,
            source_window_bytes: 0,
            has_codec_layout: false,
            has_gpu_codec_module: false,
            ranks,
        }
    }

    #[test]
    fn choose_pool_deployment_checks_draft_depth_decode_sizing_and_failures() {
        const GIB_U64: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;

        let make_cap = |id: &str,
                        fixed_gib: u64,
                        pooled: bool,
                        has_decode: bool|
         -> runtime_core::DeploymentCapabilities {
            test_deployment_capabilities(
                0,
                id,
                "gb202",
                [12, 0],
                1,
                None,
                fixed_gib * GIB_U64,
                64 * MIB_U64,
                pooled,
                has_decode,
                128 * 1024,
                128 * MIB_U64,
            )
        };

        let make_pool = |free_gib: u64, total_gib: u64| -> (Vec<Node>, Vec<NodeStatus>) {
            let nodes = vec![Node {
                name: "node0".into(),
                fingerprint: "fp0".into(),
                public_key: String::new(),
                address: "127.0.0.1:9000".into(),
            }];
            let statuses = vec![NodeStatus {
                fingerprint: "fp0".into(),
                free_bytes: 500 * GIB_U64,
                controllers_revision: 1,
                group: None,
                groups: vec![],
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                    name: "RTX PRO 6000".into(),
                    revision: "gb202".into(),
                    memory_total: total_gib * GIB_U64,
                    memory_free: free_gib * GIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                gpus_error: None,
                cores: vec![],
                address_toward: None,
                host_memory_total: Some(256 * GIB_U64),
                host_memory_free: Some(200 * GIB_U64),
                supports_spec_digest: true,
            }];
            (nodes, statuses)
        };

        let resident = make_cap("dep-resident", 69, false, false);
        let pooled = make_cap("dep-pooled", 6, true, false);
        let (nodes_96, statuses_96) = make_pool(94, 96);
        let ctx_96 = PoolPlacementContext {
            nodes: &nodes_96,
            statuses: &statuses_96,
            candidates: &[],
            gpus: &[],
        };

        // `--mtp-draft-tokens 5` matches `max_draft_tokens == 5` (width 6 = draft + 1).
        let opts_draft5 = runtime_core::LoadOptions {
            mtp_draft_tokens: Some(5),
            ..Default::default()
        };
        assert_eq!(
            choose_pool_deployment(
                vec![pooled.clone(), resident.clone()],
                Some(1),
                &opts_draft5,
                Some(&ctx_96),
                None,
            )
            .unwrap(),
            Some("dep-resident".into())
        );

        // `--mtp-draft-tokens 0` rejects MTP-only deployments (both multi- and single-deployment).
        let opts_draft0 = runtime_core::LoadOptions {
            mtp_draft_tokens: Some(0),
            ..Default::default()
        };
        let multi_err = choose_pool_deployment(
            vec![resident.clone(), pooled.clone()],
            Some(1),
            &opts_draft0,
            Some(&ctx_96),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(multi_err.contains("--include-no-mtp"), "{multi_err}");
        let single_err = choose_pool_deployment(
            vec![resident.clone()],
            Some(1),
            &opts_draft0,
            Some(&ctx_96),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(single_err.contains("--include-no-mtp"), "{single_err}");

        // 72 GiB free covers `fixed_device_bytes (69 GiB) + reserve (2 GiB) = 71 GiB`,
        // but fails once state rows + KV cache + overhead (~4.8 GiB) are included -> picks pooled.
        let (nodes_72, statuses_72) = make_pool(72, 96);
        let ctx_72 = PoolPlacementContext {
            nodes: &nodes_72,
            statuses: &statuses_72,
            candidates: &[],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![resident.clone(), pooled.clone()],
                Some(1),
                &runtime_core::LoadOptions::default(),
                Some(&ctx_72),
                None,
            )
            .unwrap(),
            Some("dep-pooled".into())
        );

        // `--memory-limit 32G` on a 96 GiB pool GPU routes to pooled instead of resident.
        let opts_32g = runtime_core::LoadOptions {
            memory_limit: Some(MemoryLimit::Bytes(32 * GIB_U64)),
            ..Default::default()
        };
        assert_eq!(
            choose_pool_deployment(
                vec![resident.clone(), pooled.clone()],
                Some(1),
                &opts_32g,
                Some(&ctx_96),
                None,
            )
            .unwrap(),
            Some("dep-pooled".into())
        );

        // When every candidate fails placement (4 GiB free), return an error naming both.
        let (nodes_4, statuses_4) = make_pool(4, 32);
        let ctx_4 = PoolPlacementContext {
            nodes: &nodes_4,
            statuses: &statuses_4,
            candidates: &[],
            gpus: &[],
        };
        let fail_err = choose_pool_deployment(
            vec![resident, pooled],
            Some(1),
            &runtime_core::LoadOptions::default(),
            Some(&ctx_4),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            fail_err.contains("dep-resident") && fail_err.contains("dep-pooled"),
            "{fail_err}"
        );
    }

    #[test]
    fn choose_pool_deployment_prefers_matching_and_wider_multi_host_tp() {
        const GIB_U64: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;

        let make_spark_cluster = |index: usize, id: &str, tp: u32, fixed_gib: u64| {
            test_deployment_capabilities(
                index,
                id,
                "gb10",
                [12, 1],
                tp,
                Some(tp),
                fixed_gib * GIB_U64,
                0,
                false,
                true,
                128 * 1024,
                4 * MIB_U64,
            )
        };

        let tp3 = make_spark_cluster(0, "gb10-tp3-cluster", 3, 92);
        let tp4 = make_spark_cluster(1, "gb10-tp4-cluster", 4, 69);

        let make_pool = |count: usize, busy_last: bool| {
            let nodes: Vec<Node> = (0..count)
                .map(|i| Node {
                    name: format!("spark{i}"),
                    fingerprint: format!("fp{i}"),
                    public_key: String::new(),
                    address: format!("127.0.0.1:{}", 9200 + i),
                })
                .collect();
            let statuses: Vec<NodeStatus> = (0..count)
                .map(|i| NodeStatus {
                    fingerprint: format!("fp{i}"),
                    free_bytes: 500 * GIB_U64,
                    controllers_revision: 1,
                    group: None,
                    groups: vec![],
                    gpus: vec![GpuStatus {
                        index: 0,
                        uuid: format!("GPU-00000000-0000-0000-0000-00000000010{i}"),
                        name: "NVIDIA GB10".into(),
                        revision: "gb10".into(),
                        memory_total: 128 * GIB_U64,
                        memory_free: 120 * GIB_U64,
                        integrated: Some(true),
                        group: (busy_last && i + 1 == count).then(|| "other-group".into()),
                        sleeping_groups: Vec::new(),
                    }],
                    gpus_error: None,
                    cores: vec![],
                    address_toward: None,
                    host_memory_total: Some(128 * GIB_U64),
                    host_memory_free: Some(120 * GIB_U64),
                    supports_spec_digest: true,
                })
                .collect();
            (nodes, statuses)
        };

        // 4 free Sparks with no explicit --tensor-parallel selects TP4 (not lexicographical TP3).
        let (nodes4, statuses4) = make_pool(4, false);
        let ctx4 = PoolPlacementContext {
            nodes: &nodes4,
            statuses: &statuses4,
            candidates: &[],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![tp3.clone(), tp4.clone()],
                None,
                &runtime_core::LoadOptions::default(),
                Some(&ctx4),
                None,
            )
            .unwrap(),
            Some("gb10-tp4-cluster".into())
        );

        // Explicit 3-node --nodes list on a 4-Spark orbit selects TP3.
        let cands3 = vec!["spark0".into(), "spark1".into(), "spark2".into()];
        let ctx_cands3 = PoolPlacementContext {
            nodes: &nodes4,
            statuses: &statuses4,
            candidates: &cands3,
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![tp3.clone(), tp4.clone()],
                None,
                &runtime_core::LoadOptions::default(),
                Some(&ctx_cands3),
                None,
            )
            .unwrap(),
            Some("gb10-tp3-cluster".into())
        );

        // When one of 4 Sparks is busy, TP4 fails placement and falls through cleanly to TP3.
        let (nodes4_busy, statuses4_busy) = make_pool(4, true);
        let ctx4_busy = PoolPlacementContext {
            nodes: &nodes4_busy,
            statuses: &statuses4_busy,
            candidates: &[],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![tp3.clone(), tp4.clone()],
                None,
                &runtime_core::LoadOptions::default(),
                Some(&ctx4_busy),
                None,
            )
            .unwrap(),
            Some("gb10-tp3-cluster".into())
        );

        // Explicit --tensor-parallel 3 on a 4-Spark pool narrows to TP3 (single candidate -> None).
        assert_eq!(
            choose_pool_deployment(
                vec![tp3.clone(), tp4.clone()],
                Some(3),
                &runtime_core::LoadOptions::default(),
                Some(&ctx4),
                None,
            )
            .unwrap(),
            None
        );

        // Push hint without a live pool selects TP3 for 3 targets and TP4 for 4 targets.
        assert_eq!(
            choose_pool_deployment(
                vec![tp3.clone(), tp4.clone()],
                None,
                &runtime_core::LoadOptions::default(),
                None,
                Some(3),
            )
            .unwrap(),
            Some("gb10-tp3-cluster".into())
        );
        assert_eq!(
            choose_pool_deployment(
                vec![tp3, tp4],
                None,
                &runtime_core::LoadOptions::default(),
                None,
                Some(4),
            )
            .unwrap(),
            Some("gb10-tp4-cluster".into())
        );
    }

    #[test]
    fn choose_pool_deployment_handles_integrated_unified_dram_and_discrete_host_ram() {
        const GIB_U64: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;

        let make_spark_tp2 = |id: &str,
                              fixed_gib: u64,
                              mapped_gib: u64,
                              pooled: bool|
         -> runtime_core::DeploymentCapabilities {
            test_deployment_capabilities(
                usize::from(pooled),
                id,
                "gb10",
                [12, 1],
                2,
                Some(2),
                fixed_gib * GIB_U64,
                mapped_gib * GIB_U64,
                pooled,
                true,
                64 * 1024,
                4 * MIB_U64,
            )
        };

        let make_spark_pool = |free_gib: u64, integrated: Option<bool>| {
            let nodes: Vec<Node> = (0..2)
                .map(|i| Node {
                    name: format!("spark{i}"),
                    fingerprint: format!("fp{i}"),
                    public_key: String::new(),
                    address: format!("127.0.0.1:{}", 9000 + i),
                })
                .collect();
            let statuses: Vec<NodeStatus> = (0..2)
                .map(|i| NodeStatus {
                    fingerprint: format!("fp{i}"),
                    free_bytes: 500 * GIB_U64,
                    controllers_revision: 1,
                    group: None,
                    groups: vec![],
                    gpus: vec![GpuStatus {
                        index: 0,
                        uuid: format!("GPU-00000000-0000-0000-0000-00000000000{i}"),
                        name: "NVIDIA GB10".into(),
                        revision: "gb10".into(),
                        memory_total: 128 * GIB_U64,
                        memory_free: free_gib * GIB_U64,
                        integrated,
                        group: None,
                        sleeping_groups: Vec::new(),
                    }],
                    gpus_error: None,
                    cores: vec![],
                    address_toward: None,
                    host_memory_total: Some(128 * GIB_U64),
                    host_memory_free: Some(free_gib * GIB_U64),
                    supports_spec_digest: true,
                })
                .collect();
            (nodes, statuses)
        };

        // 96 GiB fixed + 8 GiB mapped_host + 0.5 GiB overhead + cache + headroom + 8.4 GiB Spark
        // host_reserve exceeds 112 GiB free unified DRAM (even though discrete sizing would have
        // charged only 8 GiB / 512 = 16 MiB and falsely picked resident). Must pick pooled for
        // both explicit `integrated: Some(true)` and older agents omitting `integrated` (`None`).
        let res = make_spark_tp2("gb10-tp2-fixed", 96, 8, false);
        let pooled = make_spark_tp2("gb10-tp2-pooled", 12, 0, true);
        for integrated_field in [Some(true), None] {
            let (nodes, statuses) = make_spark_pool(112, integrated_field);
            let ctx = PoolPlacementContext {
                nodes: &nodes,
                statuses: &statuses,
                candidates: &[],
                gpus: &[],
            };
            assert_eq!(
                choose_pool_deployment(
                    vec![res.clone(), pooled.clone()],
                    Some(2),
                    &runtime_core::LoadOptions::default(),
                    Some(&ctx),
                    None,
                )
                .unwrap(),
                Some("gb10-tp2-pooled".into())
            );
        }

        // `--pool-vram 100M` (below 338 MiB Sizing.minimum) must reject on GB10 clusters too.
        let (nodes, statuses) = make_spark_pool(112, Some(true));
        let ctx = PoolPlacementContext {
            nodes: &nodes,
            statuses: &statuses,
            candidates: &[],
            gpus: &[],
        };
        let err_pool_vram = choose_pool_deployment(
            vec![res.clone(), pooled.clone()],
            Some(2),
            &runtime_core::LoadOptions {
                pool_vram_limit: Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(
                    100 * MIB_U64,
                ))),
                ..Default::default()
            },
            Some(&ctx),
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_pool_vram.contains("device pool requires"),
            "{err_pool_vram}"
        );

        // `--memory-limit 40G --pool-ram 64G` on GB10 clamps the host pool inside the 40 GiB
        // unified budget and selects pooled cleanly.
        assert_eq!(
            choose_pool_deployment(
                vec![res, pooled],
                Some(2),
                &runtime_core::LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(40 * GIB_U64)),
                    pool_ram_limit: Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(
                        64 * GIB_U64
                    ))),
                    ..Default::default()
                },
                Some(&ctx),
                None,
            )
            .unwrap(),
            Some("gb10-tp2-pooled".into())
        );

        // Discrete GPU host-RAM check: mapped-host resident needs 250 GiB RAM.
        let mapped_disc = test_deployment_capabilities(
            0,
            "gb202-tp1-mapped",
            "gb202",
            [12, 0],
            1,
            None,
            20 * GIB_U64,
            250 * GIB_U64,
            false,
            true,
            64 * 1024,
            4 * MIB_U64,
        );
        let pooled_disc = test_deployment_capabilities(
            1,
            "gb202-tp1-pooled",
            "gb202",
            [12, 0],
            1,
            None,
            6 * GIB_U64,
            64 * MIB_U64,
            true,
            true,
            64 * 1024,
            4 * MIB_U64,
        );

        let disc_nodes = vec![
            Node {
                name: "a-low-ram".into(),
                fingerprint: "fp0".into(),
                public_key: String::new(),
                address: "127.0.0.1:9100".into(),
            },
            Node {
                name: "z-high-ram".into(),
                fingerprint: "fp1".into(),
                public_key: String::new(),
                address: "127.0.0.1:9101".into(),
            },
        ];
        let disc_statuses = vec![
            NodeStatus {
                fingerprint: "fp0".into(),
                free_bytes: 500 * GIB_U64,
                controllers_revision: 1,
                group: None,
                groups: vec![],
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-11111111-0000-0000-0000-000000000000".into(),
                    name: "RTX 5090".into(),
                    revision: "gb202".into(),
                    memory_total: 32 * GIB_U64,
                    memory_free: 31 * GIB_U64 + 512 * MIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                gpus_error: None,
                cores: vec![CoreStatus {
                    name: "mapped-export-123".into(),
                    bytes: 40 * GIB_U64,
                    verified: true,
                    files: vec![],
                }],
                address_toward: None,
                host_memory_total: Some(128 * GIB_U64),
                host_memory_free: Some(110 * GIB_U64),
                supports_spec_digest: true,
            },
            NodeStatus {
                fingerprint: "fp1".into(),
                free_bytes: 500 * GIB_U64,
                controllers_revision: 1,
                group: None,
                groups: vec![],
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-22222222-0000-0000-0000-000000000000".into(),
                    name: "RTX 5090".into(),
                    revision: "gb202".into(),
                    memory_total: 32 * GIB_U64,
                    memory_free: 31 * GIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                gpus_error: None,
                cores: vec![],
                address_toward: None,
                host_memory_total: Some(512 * GIB_U64),
                host_memory_free: Some(450 * GIB_U64),
                supports_spec_digest: true,
            },
        ];

        // Constrained to `a-low-ram` (110 GiB available RAM < 250 GiB mapped host) -> picks pooled.
        let low_only = PoolPlacementContext {
            nodes: &disc_nodes,
            statuses: &disc_statuses,
            candidates: &["a-low-ram".into()],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![mapped_disc.clone(), pooled_disc.clone()],
                Some(1),
                &runtime_core::LoadOptions::default(),
                Some(&low_only),
                None,
            )
            .unwrap(),
            Some("gb202-tp1-pooled".into())
        );

        // Verify raw `plan::plan` genuinely prefers `a-low-ram` (earlier lexical name, more free
        // VRAM, and cached files) so the feasibility exclusion/retry loop must actually fire.
        let disc_names: Vec<String> = disc_nodes.iter().map(|n| n.name.clone()).collect();
        let raw_needs = plan::Needs {
            revision: "gb202".into(),
            multi_host: false,
            rank_bytes: vec![20 * GIB_U64],
            reserve_bytes: 0,
            complete_directory: "mapped-export-123".into(),
            rank_directories: vec!["mapped-export-123-rank0".into()],
            source_node: None,
        };
        let raw_plan = plan::plan(
            &raw_needs,
            &disc_names,
            &disc_statuses,
            &plan::Constraints::default(),
        )
        .unwrap();
        assert_eq!(raw_plan[0].node, 0, "raw plan should prefer a-low-ram");

        // Unconstrained across both nodes -> retries past `a-low-ram` and selects mapped-host on `z-high-ram`.
        let both = PoolPlacementContext {
            nodes: &disc_nodes,
            statuses: &disc_statuses,
            candidates: &[],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![mapped_disc.clone(), pooled_disc.clone()],
                Some(1),
                &runtime_core::LoadOptions::default(),
                Some(&both),
                None,
            )
            .unwrap(),
            Some("gb202-tp1-mapped".into())
        );

        // Final launch placement via `plan_resolved_core` must also exclude `a-low-ram` even with
        // cached files and higher free VRAM, landing on `z-high-ram` instead.
        let resolved_mapped = ResolvedCore {
            export: "mapped-export".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: Some(1),
            deployment_id: Some("gb202-tp1-mapped".into()),
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 123,
            }],
            ranks: vec![vec![]],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller {
                primary: PathBuf::from("/tmp/model.safetensors"),
            },
            needs: CoreNeeds {
                revision: "gb202".into(),
                multi_host: false,
                rank_bytes: vec![20 * GIB_U64],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: Some(mapped_disc.clone()),
        };
        let final_plan = plan_resolved_core(
            &resolved_mapped,
            &disc_names,
            &disc_statuses,
            &plan::Constraints::default(),
            &runtime_core::LoadOptions::default(),
            "mapped-export-123".into(),
            vec!["mapped-export-123-rank0".into()],
            None,
        )
        .unwrap();
        assert_eq!(final_plan.len(), 1);
        assert_eq!(final_plan[0].node, 1, "must place on z-high-ram, not a-low-ram");
        assert_eq!(
            final_plan[0].gpus,
            vec!["GPU-22222222-0000-0000-0000-000000000000".to_string()]
        );

        // `--pool-vram 0.25` with `min_bytes = 5 GiB`: `a-small` (16 GiB total, cached -> 4 GiB
        // cap < 5 GiB) must be excluded at launch placement in favor of `z-large` (32 GiB -> 8 GiB).
        let mut pool_min_5g = pooled_disc.clone();
        pool_min_5g.ranks[0].device_pools[0].min_bytes = 5 * GIB_U64;
        let pool_vram_nodes = vec!["a-small".to_string(), "z-large".to_string()];
        let pool_vram_statuses = vec![
            NodeStatus {
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-small".into(),
                    name: "RTX 5080".into(),
                    revision: "gb202".into(),
                    memory_total: 16 * GIB_U64,
                    memory_free: 15 * GIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                cores: vec![CoreStatus {
                    name: "pooled-export-123".into(),
                    bytes: 40 * GIB_U64,
                    verified: true,
                    files: vec![],
                }],
                host_memory_total: Some(256 * GIB_U64),
                host_memory_free: Some(200 * GIB_U64),
                ..disc_statuses[0].clone()
            },
            NodeStatus {
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-large".into(),
                    name: "RTX 5090".into(),
                    revision: "gb202".into(),
                    memory_total: 32 * GIB_U64,
                    memory_free: 30 * GIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                cores: vec![],
                host_memory_total: Some(256 * GIB_U64),
                host_memory_free: Some(200 * GIB_U64),
                ..disc_statuses[1].clone()
            },
        ];
        let resolved_pooled = ResolvedCore {
            deployment_id: Some("gb202-tp1-pooled".into()),
            capabilities: Some(pool_min_5g),
            ..resolved_mapped.clone()
        };
        let pool_vram_plan = plan_resolved_core(
            &resolved_pooled,
            &pool_vram_nodes,
            &pool_vram_statuses,
            &plan::Constraints::default(),
            &runtime_core::LoadOptions {
                pool_vram_limit: Some(runtime_core::PoolMemoryLimit(MemoryLimit::Fraction(0.25))),
                ..Default::default()
            },
            "pooled-export-123".into(),
            vec!["pooled-export-123-rank0".into()],
            None,
        )
        .unwrap();
        assert_eq!(pool_vram_plan[0].node, 1, "must skip 16 GiB GPU failing --pool-vram 0.25");
        assert_eq!(pool_vram_plan[0].gpus, vec!["GPU-large".to_string()]);

        // Unrelated integrated node outside `--nodes` sharing a fallback `sm130` revision must not
        // flip discrete rank sizing when `--nodes` restricts placement to the discrete node.
        let mut sm130_mapped = mapped_disc;
        sm130_mapped.hardware_identity = "sm130".into();
        sm130_mapped.architecture = [13, 0];
        let mut sm130_pooled = pooled_disc;
        sm130_pooled.hardware_identity = "sm130".into();
        sm130_pooled.architecture = [13, 0];
        let mixed_nodes = vec![
            Node {
                name: "ignored-soc".into(),
                fingerprint: "fp-soc".into(),
                public_key: String::new(),
                address: "127.0.0.1:9102".into(),
            },
            Node {
                name: "target-discrete".into(),
                fingerprint: "fp-disc".into(),
                public_key: String::new(),
                address: "127.0.0.1:9103".into(),
            },
        ];
        let mixed_statuses = vec![
            NodeStatus {
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-soc".into(),
                    name: "Integrated SM130".into(),
                    revision: "sm130".into(),
                    memory_total: 128 * GIB_U64,
                    memory_free: 112 * GIB_U64,
                    integrated: Some(true),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                host_memory_total: Some(128 * GIB_U64),
                host_memory_free: Some(112 * GIB_U64),
                ..disc_statuses[0].clone()
            },
            NodeStatus {
                gpus: vec![GpuStatus {
                    index: 0,
                    uuid: "GPU-disc".into(),
                    name: "Discrete SM130".into(),
                    revision: "sm130".into(),
                    memory_total: 32 * GIB_U64,
                    memory_free: 31 * GIB_U64,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                }],
                host_memory_total: Some(512 * GIB_U64),
                host_memory_free: Some(450 * GIB_U64),
                ..disc_statuses[1].clone()
            },
        ];
        let discrete_only = PoolPlacementContext {
            nodes: &mixed_nodes,
            statuses: &mixed_statuses,
            candidates: &["target-discrete".into()],
            gpus: &[],
        };
        assert_eq!(
            choose_pool_deployment(
                vec![sm130_mapped, sm130_pooled],
                Some(1),
                &runtime_core::LoadOptions::default(),
                Some(&discrete_only),
                None,
            )
            .unwrap(),
            Some("gb202-tp1-mapped".into())
        );
    }

    // ---- Orbit Phase 2 end-to-end encrypted-session integration tests --------------------------

    fn spawn_phase2_agent(
        root: &Path,
        name: &str,
        configure: impl FnOnce(crate::orbit::agent::Agent) -> crate::orbit::agent::Agent,
    ) -> (Node, Arc<crate::orbit::agent::Agent>) {
        let dir = crate::orbit::store::AgentDir::new(root.join(format!("{name}-agent")));
        let cache = root.join(format!("{name}-cache"));
        let mut agent = crate::orbit::agent::Agent::with_fakes(
            dir,
            cache,
            Box::new(|_, _, _, _, _, _| Ok(None)),
            {
                let gpu_uuid = format!("GPU-{name}-0");
                Box::new(move || {
                    Ok(vec![crate::orbit::gpu::Gpu {
                        index: 0,
                        uuid: gpu_uuid.clone(),
                        name: "NVIDIA GB10".into(),
                        revision: "gb10".into(),
                        memory_total: 120 << 30,
                        memory_free: 120 << 30,
                        integrated: true,
                        utilization: None,
                        memory_utilization: None,
                        temperature: None,
                        clock_mhz: None,
                    }])
                })
            },
        )
        .unwrap();
        agent.name = name.to_owned();
        agent.dir.set_accept_first().unwrap();
        let agent = Arc::new(configure(agent));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let node = Node {
            name: name.to_owned(),
            fingerprint: agent.key.public().fingerprint(),
            public_key: agent.key.public().to_hex(),
            address: addr,
        };
        let served = agent.clone();
        std::thread::spawn(move || {
            let _ = crate::orbit::agent::serve_on(listener, served);
        });
        (node, agent)
    }

    #[test]
    fn phase2_discovery_pair_matches_identity_and_rejects_spoofed_fingerprint() {
        let temp = tempfile::tempdir().unwrap();
        let (node, _agent) = spawn_phase2_agent(temp.path(), "spark-alpha", |a| a);

        let orbit_path = temp.path().join("orbit.toml");
        let key = Key::generate().unwrap();
        let mut controller = Controller::new(key, Orbit::default(), orbit_path.clone());

        // Spoofed mDNS advertisement (valid 64-hex wrong fingerprint) must fail on handshake.
        let wrong_fp = "f".repeat(64);
        assert_ne!(wrong_fp, node.fingerprint);
        let spoofed = flare::mdns::DiscoveredAgent {
            name: "spark-alpha".into(),
            address: node.address.parse().unwrap(),
            version: Some(crate::orbit::PROTOCOL_VERSION),
            fingerprint: wrong_fp,
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: String::new(),
        };
        let err = controller
            .pair_with_discovered(&["spark-alpha".to_owned()], None, &[spoofed])
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("differing from mDNS advertisement"),
            "expected spoofed handshake rejection error, got: {err}"
        );
        assert!(controller.orbit.node.is_empty());

        // Matching mDNS advertisement pairs cleanly and records the authenticated node identity.
        let legitimate = flare::mdns::DiscoveredAgent {
            name: "spark-alpha".into(),
            address: node.address.parse().unwrap(),
            version: Some(crate::orbit::PROTOCOL_VERSION),
            fingerprint: node.fingerprint.clone(),
            paired: false,
            gpu: "NVIDIA GB10".into(),
            rails: String::new(),
        };
        controller
            .pair_with_discovered(&["spark-alpha".to_owned()], None, &[legitimate])
            .unwrap();
        let saved = Orbit::load(&orbit_path).unwrap();
        assert_eq!(saved.node.len(), 1);
        assert_eq!(saved.node[0].name, "spark-alpha");
        assert_eq!(saved.node[0].fingerprint, node.fingerprint);
        assert_eq!(saved.node[0].address, node.address);
    }

    #[test]
    fn check_matches_serving_world_and_required_rails_before_write() {
        use flare_helios::execution::roce_fabric::{self, Fabric, Links, Shape};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("orbit.toml");
        let mut controller = Controller::new(Key::generate().unwrap(), Orbit::default(), path.clone());
        for (world, narrow) in [(5, false), (4, true)] {
            let mut names = Vec::new();
            let mut inventory = Vec::new();
            for i in 1..=world {
                let name = format!("n{world}-{i}");
                let mut record = format!("a 127.20.0.{i}/24 -\n");
                if narrow { record.push_str(&format!("b 127.21.{i}.1/24 -\n")); }
                inventory.push(roce_fabric::decode(record.as_bytes()).unwrap());
                let (node, _) = spawn_phase2_agent(dir.path(), &name, |a| a.with_fabric_endpoints(record.into_bytes()));
                controller.pair(&[node.address], None).unwrap();
                names.push(name);
            }
            controller.orbit.cluster.insert("cluster".into(), super::super::store::Cluster { nodes: names });
            controller.save().unwrap();
            for (shape, ring, chain, proxy) in [(Shape::HairpinRing,true,false,false), (Shape::HairpinChain,false,true,false),
                (Shape::Ring,true,false,true), (Shape::Chain,false,true,true)] {
                let before = fs::read(&path).unwrap();
                let serving = validate_roce_group(true, world, ring, chain, proxy, false, false).is_ok() && inventory.iter().enumerate().all(|(rank, eps)| {
                    let fabric = Fabric { gid_indices: vec![0; eps.len()], traffic_class: 0, endpoints: eps.clone() };
                    fabric.topology(&inventory, rank, shape, Links::All).is_ok()
                });
                assert_eq!(serving, world == 5 && proxy);
                let check = controller.check(Some("cluster"), shape, false, ring);
                assert_eq!(check.is_ok(), serving, "{shape:?}: {check:?}");
                if !serving { assert_eq!(fs::read(&path).unwrap(), before); }
            }
        }
    }
    #[test]
    fn phase2_fabric_check_proposes_ring_writes_cluster_and_detects_missing_links() {
        let temp = tempfile::tempdir().unwrap();
        // Physical ring: a <-> b <-> c <-> d <-> a, listed scrambled as [a, c, b, d].
        let (names, records) = super::super::phase2::dual_rail_ring();
        let orbit_path = temp.path().join("orbit.toml");
        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            orbit_path.clone(),
        );
        for (name, record) in names.iter().zip(records) {
            let (node, _) = spawn_phase2_agent(temp.path(), name, |a| a.with_fabric_endpoints(record));
            controller.pair(&[node.address], None).unwrap();
        }
        controller.orbit.cluster.insert(
            "sparks".into(),
            crate::orbit::store::Cluster {
                nodes: names.to_vec(),
            },
        );
        controller.save().unwrap();

        // The hardware transit pairs are planned but only the 16 direct rails carry TCP.
        // reports the orphan interface, and persists the reordered cluster into orbit.toml.
        let plan = controller
            .check(Some("sparks"), crate::cluster::Shape::HairpinRing, false, true)
            .unwrap();
        assert!(plan.missing.is_empty());
        assert_eq!(plan.unlinked.len(), 1);
        assert_eq!(plan.unlinked[0].device, "orphan");
        let proposed = plan
            .proposed_order
            .expect("ring reordering should be proposed");
        assert!(proposed == ["a", "b", "c", "d"] || proposed == ["a", "d", "c", "b"]);
        assert_eq!(plan.planned.len(), 16);

        let reloaded = Orbit::load(&orbit_path).unwrap();
        assert_eq!(reloaded.cluster["sparks"].nodes, proposed);

        // Deliberately missing link on a 2-node cluster must fail before preparation.
        let (x, _) = spawn_phase2_agent(temp.path(), "x", |a| {
            a.with_fabric_endpoints(b"r0 10.20.0.1/24 -\n".to_vec())
        });
        let (y, _) = spawn_phase2_agent(temp.path(), "y", |a| {
            a.with_fabric_endpoints(b"r0 10.99.0.1/24 -\n".to_vec())
        });
        controller.pair(&[x.address, y.address], None).unwrap();
        controller.orbit.cluster.insert(
            "broken".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["x".into(), "y".into()],
            },
        );
        controller.save().unwrap();
        let err = controller
            .check(Some("broken"), crate::cluster::Shape::Ring, false, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing link"), "{err}");
    }

    #[test]
    fn phase2_prepare_checks_identities_shares_ephemeral_token_and_cleans_up() {
        let temp = tempfile::tempdir().unwrap();
        let observed = Arc::new(std::sync::Mutex::new(Vec::<(usize, String, PathBuf)>::new()));

        let make_runner = |obs: Arc<std::sync::Mutex<Vec<(usize, String, PathBuf)>>>| {
            move |rank: usize,
                  world: usize,
                  recipe: &str,
                  rendezvous: Option<&str>,
                  gpu: Option<u32>,
                  token_file: &Path,
                  export_options: &[String]| {
                assert_eq!(world, 2);
                assert!(rendezvous.is_some());
                assert_eq!(gpu, Some(0));
                if rank == 0 {
                    assert_eq!(recipe, "qwen3.8-27b");
                    assert_eq!(export_options, ["--autotune-effort", "off"]);
                } else {
                    assert_eq!(recipe, "");
                    assert!(export_options.is_empty());
                }
                let token_contents = fs::read_to_string(token_file).unwrap();
                assert_eq!(token_contents.trim().len(), 64);
                obs.lock().unwrap().push((
                    rank,
                    token_contents.trim().to_owned(),
                    token_file.to_path_buf(),
                ));
                Ok((vec![format!("prepared rank {rank}")], 0))
            }
        };

        let (n0, _) = spawn_phase2_agent(temp.path(), "prep0", |a| {
            a.with_prepare_hooks("src-id-abc123".into(), make_runner(observed.clone()))
        });
        let (n1, _) = spawn_phase2_agent(temp.path(), "prep1", |a| {
            a.with_prepare_hooks("src-id-abc123".into(), make_runner(observed.clone()))
        });
        let (n_bad, _) = spawn_phase2_agent(temp.path(), "prep-bad", |a| {
            a.with_prepare_hooks("src-id-MISMATCH".into(), make_runner(observed.clone()))
        });

        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller
            .pair(&[n0.address, n1.address, n_bad.address], None)
            .unwrap();
        controller.orbit.cluster.insert(
            "mismatch".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["prep0".into(), "prep-bad".into()],
            },
        );
        controller.orbit.cluster.insert(
            "matched".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["prep0".into(), "prep1".into()],
            },
        );
        controller.save().unwrap();

        // Source identity mismatch aborts before running any rank.
        let err = controller
            .prepare("qwen3.8-27b", Some("mismatch"), Some(0), 29600, &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("source identity mismatch"), "{err}");
        assert!(observed.lock().unwrap().is_empty());

        // Matching identities run both ranks with the same 32-byte token and delete both token files.
        controller
            .prepare(
                "qwen3.8-27b",
                Some("matched"),
                Some(0),
                29600,
                &["--autotune-effort".into(), "off".into()],
            )
            .unwrap();
        let records = observed.lock().unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(
            records[0].1, records[1].1,
            "both ranks must receive the same ephemeral token"
        );
        for (_, _, path) in records.iter() {
            assert!(
                !path.exists(),
                "ephemeral token file {path:?} must be cleaned up"
            );
        }
    }

    #[test]
    fn phase2_apply_dry_run_preserves_running_and_aborts_before_stops_on_unplaceable_spec() {
        let temp = tempfile::tempdir().unwrap();
        let (n0, _) = spawn_phase2_agent(temp.path(), "app0", |a| a);
        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller.pair(&[n0.address], None).unwrap();

        // Save a group pointing to a nonexistent core; dry-run prints the plan without error,
        // while live apply aborts BEFORE stopping any running groups.
        controller.orbit.save_group(GroupSpec {
            name: "broken-svc".into(),
            core: "/nonexistent/path/model.safetensors".into(),
            nodes: vec!["app0".into()],
            ..Default::default()
        });
        controller.save().unwrap();

        let defaults = crate::cli::Run::orbit_defaults();
        let dry = controller.apply(true, &defaults).unwrap();
        assert_eq!(dry.start.len(), 1);
        assert_eq!(dry.start[0].name, "broken-svc");
        assert!(dry.stop.is_empty());

        let live_err = controller.apply(false, &defaults).unwrap_err().to_string();
        assert!(
            live_err.contains("reconciliation aborted before stopping running groups"),
            "{live_err}"
        );
    }

    #[test]
    fn select_pool_deployment_verifies_remembered_third_party_publishers_from_trust_store() {
        use clap::Parser as _;
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let temp = tempfile::tempdir().unwrap();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Third Party Org".into(),
            namespace: "third-party-org".into(),
            public_key,
            development: false,
        };
        let pub_hex: String = public_key.iter().map(|b| format!("{b:02x}")).collect();
        let trust_path = temp.path().join("trust.toml");
        fs::write(
            &trust_path,
            format!(
                "[[trusted]]\nfingerprint = {:?}\nnamespace = {:?}\npublic_key = {:?}\nname = {:?}\nidentity = \"profile\"\n",
                publisher.fingerprint(),
                publisher.namespace,
                pub_hex,
                publisher.name,
            ),
        )
        .unwrap();

        let core_dir = temp.path().join("core");
        fs::create_dir_all(&core_dir).unwrap();
        let weights = b"shared-third-party-weights".repeat(16);
        let weights_path = temp.path().join("weights.bin");
        fs::write(&weights_path, &weights).unwrap();
        let weights_id = PayloadId::of(&weights);
        let graph_path = temp.path().join("graph.bin");
        fs::write(&graph_path, b"graph-bytes").unwrap();

        let contract = flare_helios::runtime_core::wire::ServingContract {
            model_id: "third-party-model".into(),
            identity: "third-party-sm120".into(),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            reserve_bytes: Some(2 << 30),
            model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let make_deployment = |id: &str, fixed_bytes: u64, pooled: bool| {
            let mut allocations = vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: fixed_bytes,
                alignment: 4096,
                ..Default::default()
            }];
            if pooled {
                allocations.push(wire::Allocation {
                    name: "pool-0".into(),
                    nbytes: 0,
                    alignment: 2 << 20,
                    address: Some(0x1_0000_0000),
                    sizing: Some(flare_helios::runtime_core::wire::Sizing {
                        capacity: flare_helios::runtime_core::wire::Capacity::DevicePool as i32,
                        unit_bytes: 2 << 20,
                        minimum: 16,
                        maximum: 1024,
                        pin_in_device: false,
                    }),
                    ..Default::default()
                });
            }
            let execution = if pooled {
                Some(flare_helios::runtime_core::wire::Execution {
                    async_transfers: vec![flare_helios::runtime_core::wire::AsyncTransfer {
                        alignment: 4096,
                        max_host_pool_bytes: 8 << 30,
                        ..Default::default()
                    }],
                    ..Default::default()
                })
            } else {
                None
            };
            publish::PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(contract.clone()),
                    ..Default::default()
                },
                ranks: vec![publish::PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: id.into(),
                        context: Some(Default::default()),
                        allocations,
                        initializers: vec![wire::Initializer {
                            allocation: "device-0".into(),
                            destination_offset: 0,
                            source: Some(wire::PayloadUse {
                                slice: Some(wire::PayloadSlice {
                                    payload_id: weights_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: weights.len() as u64,
                                }),
                                role: wire::PayloadRole::Weights as i32,
                            }),
                        }],
                        execution,
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                    payloads: vec![publish::PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: format!("weights/{id}/rank0.safetensors"),
                        source: container::Slice::new(
                            std::sync::Arc::new(fs::File::open(&weights_path).unwrap()),
                            0,
                            weights.len() as u64,
                        )
                        .unwrap()
                        .into(),
                        id: weights_id,
                        tensor: None,
                    }],
                    resources: vec![publish::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                }],
                payloads: vec![],
            }
        };

        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "third-party-org/model".into(),
                hardware_identity: "gb202".into(),
                frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: publisher.namespace.clone(),
                    official_source: "https://huggingface.co/third-party-org/model".into(),
                    development: false,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![
                make_deployment("gb202-tp1-fixed", 69 << 30, false),
                make_deployment("gb202-tp1-pooled", 6 << 30, true),
            ],
            core_id: [9u8; 32],
            public_key,
            accepted: publisher.namespace.clone(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let primary = core_dir.join("model.safetensors");

        // Supply ONLY `--trust-store` (no `--publisher-keys`) and `--offline`, proving
        // `select_pool_deployment` resolves remembered third-party publishers from `trust.toml`
        // instead of silently returning `Ok(None)`.
        let cli = crate::cli::Cli::try_parse_from([
            "flare",
            "run",
            primary.to_str().unwrap(),
            "--trust-store",
            trust_path.to_str().unwrap(),
            "--offline",
        ])
        .unwrap();
        let crate::cli::Command::Run(run_args) = cli.command else {
            panic!("expected run command");
        };

        let nodes = vec![Node {
            name: "node0".into(),
            fingerprint: "fp0".into(),
            public_key: String::new(),
            address: "127.0.0.1:9000".into(),
        }];
        let statuses = vec![NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 500 << 30,
            controllers_revision: 1,
            group: None,
            groups: vec![],
            gpus: vec![GpuStatus {
                index: 0,
                uuid: "GPU-33333333-0000-0000-0000-000000000000".into(),
                name: "RTX 5090".into(),
                revision: "gb202".into(),
                memory_total: 32 << 30,
                memory_free: 31 << 30,
                integrated: Some(false),
                group: None,
                sleeping_groups: Vec::new(),
            }],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(128 << 30),
            host_memory_free: Some(100 << 30),
            supports_spec_digest: true,
        }];
        let ctx = PoolPlacementContext {
            nodes: &nodes,
            statuses: &statuses,
            candidates: &[],
            gpus: &[],
        };
        assert_eq!(
            select_pool_deployment(&primary, &run_args, Some(&ctx), None).unwrap(),
            Some("gb202-tp1-pooled".into())
        );
    }

    #[test]
    fn launch_rejects_legacy_v7_agent_without_roce_hairpin_capability() {
        use super::super::PROTOCOL_VERSION;
        use super::super::agent::{Hello, exchange_hello};
        use std::sync::atomic::{AtomicBool, Ordering};

        let temp = tempfile::tempdir().unwrap();
        let controller_key = Key::from_seed(&[91; 32]).unwrap();
        let agent_key = Key::from_seed(&[92; 32]).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_thread = std::sync::Arc::clone(&stop);
        let accept_thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while let Ok((stream, _)) = listener.accept() {
                if stop_thread.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                let key = Key::from_seed(&[92; 32]).unwrap();
                workers.push(thread::spawn(move || {
                    let Ok(mut session) = Session::accept(stream, &key) else {
                        return;
                    };
                    let hello = Hello {
                        version: PROTOCOL_VERSION,
                        kind: "node".into(),
                        name: "legacy-node".into(),
                        public_key: key.public().to_hex(),
                        controllers_revision: 1,
                        free_bytes: 1 << 40,
                        executable: Some("/bin/true".into()),
                        download_progress: true,
                        roce_hairpin: false,
                        sleep: false,
                        sparse_transfer: false,
                    };
                    let _ = exchange_hello(&mut session, &hello);
                }));
            }
            for worker in workers {
                let _ = worker.join();
            }
        });

        let node0 = Node {
            name: "legacy-node-0".into(),
            fingerprint: agent_key.public().fingerprint(),
            public_key: agent_key.public().to_hex(),
            address: address.clone(),
        };
        let node1 = Node {
            name: "legacy-node-1".into(),
            fingerprint: agent_key.public().fingerprint(),
            public_key: agent_key.public().to_hex(),
            address: address.clone(),
        };
        let orbit = Orbit {
            controllers: Some(super::super::agent::tests::record(&controller_key)),
            node: vec![node0.clone(), node1.clone()],
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        let controller = Controller::new(controller_key, orbit, temp.path().join("orbit.toml"));
        let primary = temp.path().join("model.safetensors");
        fs::write(&primary, b"core-bytes").unwrap();
        let rank_files = vec![RankFile {
            name: "model.safetensors".into(),
            size: 10,
            ranges: vec![(0, 10)],
        }];
        let core = ResolvedCore {
            export: "export".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: None,
            deployment_id: None,
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 10,
            }],
            ranks: vec![rank_files.clone(), rank_files],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test-publisher".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller { primary },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: true,
                rank_bytes: vec![1 << 20, 1 << 20],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };

        for (roce_ring, roce_chain, roce_proxy) in [
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            let err = controller
                .launch(
                    "ring",
                    &[node0.clone(), node1.clone()],
                    &core,
                    None,
                    &LaunchOptions {
                        name: "ring".into(),
                        placements: vec![vec![], vec![]],
                        roce_ring,
                        roce_chain,
                        roce_proxy,
                        ..Default::default()
                    },
                )
                .err()
                .expect("legacy v7 agent must be rejected for ring/chain launches")
                .to_string();
            assert!(
                err.contains("Grant.roce_hairpin"),
                "ring={roce_ring} chain={roce_chain} proxy={roce_proxy}: {err}"
            );
        }

        stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(&address);
        let _ = accept_thread.join();
    }

    #[test]
    fn ring_push_succeeds_against_legacy_v7_agent_without_roce_hairpin_capability() {
        use super::super::PROTOCOL_VERSION;
        use super::super::agent::{Hello, exchange_hello};
        use std::sync::atomic::{AtomicBool, Ordering};

        let temp = tempfile::tempdir().unwrap();
        let controller_key = Key::from_seed(&[93; 32]).unwrap();
        let mut listeners = Vec::new();
        let mut keys = Vec::new();
        let mut nodes = Vec::new();
        for rank in 0..2u8 {
            let agent_key = Key::from_seed(&[94 + rank; 32]).unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap().to_string();
            nodes.push(Node {
                name: format!("legacy-push-{rank}"),
                fingerprint: agent_key.public().fingerprint(),
                public_key: agent_key.public().to_hex(),
                address,
            });
            listeners.push(listener);
            keys.push(agent_key);
        }
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for (rank, (listener, seed_key)) in listeners.into_iter().zip(keys).enumerate() {
            let stop_thread = std::sync::Arc::clone(&stop);
            let seed_bytes = [94 + rank as u8; 32];
            let node_name = format!("legacy-push-{rank}");
            let pub_hex = seed_key.public().to_hex();
            let fingerprint = seed_key.public().fingerprint();
            let fabric_record = format!("d0 10.1.0.{}/24 -\n", rank + 1);
            threads.push(thread::spawn(move || {
                let mut workers = Vec::new();
                while let Ok((stream, _)) = listener.accept() {
                    if stop_thread.load(Ordering::Acquire) {
                        drop(stream);
                        break;
                    }
                    let key = Key::from_seed(&seed_bytes).unwrap();
                    let name = node_name.clone();
                    let public_key = pub_hex.clone();
                    let fp = fingerprint.clone();
                    let fabric = fabric_record.clone();
                    workers.push(thread::spawn(move || {
                        let Ok(mut session) = Session::accept(stream, &key) else {
                            return;
                        };
                        let hello = Hello {
                            version: PROTOCOL_VERSION,
                            kind: "node".into(),
                            name,
                            public_key,
                            controllers_revision: 1,
                            free_bytes: 1 << 40,
                            executable: Some("/bin/true".into()),
                            download_progress: true,
                            roce_hairpin: false,
                            sleep: false,
                            sparse_transfer: false,
                        };
                        if exchange_hello(&mut session, &hello).is_err() {
                            return;
                        }
                        while let Ok((tag, _body)) = session.read_frame() {
                            match tag {
                                frame::STATUS => {
                                    let body = serde_json::to_vec(&json!({
                                        "fingerprint": fp,
                                        "free_bytes": 1u64 << 40,
                                        "controllers_revision": 1u64,
                                        "group": null,
                                        "gpus": [],
                                        "groups": [],
                                        "address_toward": "127.0.0.1",
                                    }))
                                    .unwrap();
                                    let _ = session.write_frame(frame::OK, &body);
                                }
                                frame::FABRIC => {
                                    let _ = session.write_frame(frame::OK, fabric.as_bytes());
                                }
                                frame::HAVE => {
                                    let _ = session.write_frame(frame::OK, &[1]);
                                }
                                frame::TRANSFER => {
                                    let body = serde_json::to_vec(
                                        &json!({"received": 0, "verified": true}),
                                    )
                                    .unwrap();
                                    let _ = session.write_frame(frame::OK, &body);
                                }
                                frame::RUN => {
                                    panic!("stage_only push must never send RUN to legacy agent");
                                }
                                _ => break,
                            }
                        }
                    }));
                }
                for worker in workers {
                    let _ = worker.join();
                }
            }));
        }

        let orbit = Orbit {
            controllers: Some(super::super::agent::tests::record(&controller_key)),
            node: nodes.clone(),
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        let controller = Controller::new(controller_key, orbit, temp.path().join("orbit.toml"));
        let primary = temp.path().join("model.safetensors");
        fs::write(&primary, b"core-bytes").unwrap();
        let rank_files = vec![RankFile {
            name: "model.safetensors".into(),
            size: 10,
            ranges: vec![(0, 10)],
        }];
        let core = ResolvedCore {
            export: "export".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: None,
            deployment_id: None,
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 10,
            }],
            ranks: vec![rank_files.clone(), rank_files],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test-publisher".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller { primary },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: true,
                rank_bytes: vec![1 << 20, 1 << 20],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };

        for (roce_ring, roce_chain, roce_proxy) in [
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            let launch = controller
                .launch(
                    "push",
                    &nodes,
                    &core,
                    None,
                    &LaunchOptions {
                        name: "push-ring".into(),
                        placements: vec![vec![], vec![]],
                        stage_only: true,
                        roce_ring,
                        roce_chain,
                        roce_proxy,
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "ring/chain push must succeed on legacy v7 agent (ring={roce_ring} chain={roce_chain} proxy={roce_proxy}): {e}"
                    )
                });
            assert!(launch.ranks.is_empty());
        }

        stop.store(true, Ordering::Release);
        for node in &nodes {
            let _ = std::net::TcpStream::connect(&node.address);
        }
        for handle in threads {
            let _ = handle.join();
        }
    }

    #[test]
    fn six_rank_hairpin_is_rejected_before_staging_while_proxy_and_push_are_allowed() {
        // Shared serving rank-count validation rejects 6-rank hairpin before transfer/persistence,
        // while retaining 6-rank CPU relay and 6-rank TCP-only staging.
        for (ring, chain) in [(true, false), (false, true)] {
            let err = validate_roce_group(true, 6, ring, chain, false, false, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("at most 4 ranks"), "{err}");
            assert!(validate_roce_group(true, 4, ring, chain, false, false, false).is_ok());
            assert!(validate_roce_group(true, 6, ring, chain, true, false, false).is_ok());
            assert!(validate_roce_group(true, 6, ring, chain, false, true, false).is_ok());
        }
        // Closed-ring 1-hop collective cores require `--roce-ring --roce-proxy` for serving,
        // while still allowing TCP-only staging.
        let closed_ring_err = validate_roce_group(true, 4, true, false, false, false, true)
            .unwrap_err()
            .to_string();
        assert!(closed_ring_err.contains("--roce-ring --roce-proxy"), "{closed_ring_err}");
        assert!(validate_roce_group(true, 4, true, false, true, false, true).is_ok());
        assert!(validate_roce_group(true, 4, true, false, false, true, true).is_ok());

        // Controller::launch must reject a 6-rank hairpin serving launch before connecting to any
        // node or uploading core files.
        let temp = tempfile::tempdir().unwrap();
        let controller_key = Key::from_seed(&[97; 32]).unwrap();
        let nodes: Vec<Node> = (0..6u8)
            .map(|rank| {
                let key = Key::from_seed(&[100 + rank; 32]).unwrap();
                Node {
                    name: format!("n{rank}"),
                    fingerprint: key.public().fingerprint(),
                    public_key: key.public().to_hex(),
                    address: "127.0.0.1:1".into(),
                }
            })
            .collect();
        let orbit_path = temp.path().join("orbit.toml");
        let orbit = Orbit {
            controllers: Some(super::super::agent::tests::record(&controller_key)),
            node: nodes.clone(),
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        orbit.save(&orbit_path).unwrap();
        let controller = Controller::new(controller_key, orbit, orbit_path.clone());
        let primary = temp.path().join("model.safetensors");
        fs::write(&primary, b"core-bytes").unwrap();
        let rank_files = vec![RankFile {
            name: "model.safetensors".into(),
            size: 10,
            ranges: vec![(0, 10)],
        }];
        let core = ResolvedCore {
            export: "export".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: None,
            deployment_id: None,
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 10,
            }],
            ranks: vec![rank_files; 6],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test-publisher".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller { primary },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: true,
                rank_bytes: vec![1 << 20; 6],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };
        for (roce_ring, roce_chain) in [(true, false), (false, true)] {
            let err = controller
                .launch(
                    "six",
                    &nodes,
                    &core,
                    None,
                    &LaunchOptions {
                        name: "six".into(),
                        placements: vec![vec![]; 6],
                        stage_only: false,
                        roce_ring,
                        roce_chain,
                        roce_proxy: false,
                        ..Default::default()
                    },
                )
                .err()
                .expect("6-rank hairpin serving launch must fail before connecting")
                .to_string();
            assert!(err.contains("at most 4 ranks"), "{err}");
        }
        // Confirm orbit.toml still has no saved groups.
        assert!(Orbit::load(&orbit_path).unwrap().group.is_empty());
    }

    #[test]
    fn merged_saved_serving_and_config_reserve_normalize_before_selection_and_planning() {
        use clap::{CommandFactory, FromArgMatches};

        let parse_orbit_run = |args: &[&str], config_toml: &str| -> (crate::cli::OrbitRun, Vec<String>) {
            let cfg = crate::config::Configuration::parse(config_toml).unwrap();
            let matches = crate::cli::Cli::command()
                .try_get_matches_from(args)
                .unwrap();
            let mut parsed = crate::cli::Cli::from_arg_matches(&matches).unwrap();
            cfg.apply(&mut parsed, &matches, Path::new("/home/test-user"))
                .unwrap();
            let crate::cli::Command::Orbit(orbit) = parsed.command else {
                panic!("expected orbit");
            };
            let crate::cli::OrbitCommand::Run(run) = orbit.command else {
                panic!("expected orbit run");
            };
            let run_matches = matches
                .subcommand_matches("orbit")
                .unwrap()
                .subcommand_matches("run")
                .unwrap();
            let cli_serving = run.rank_options(run_matches);
            (*run, cli_serving)
        };

        // Saved group specifies memory/pool/KV/concurrency/prefix-cache/Engram/deployment/budget flags.
        let saved_serving: Vec<String> = vec![
            "--memory-limit=32G".into(),
            "--pool-vram=16G".into(),
            "--pool-ram=48G".into(),
            "--kv-cache-limit".into(),
            "concurrency".into(),
            "--max-concurrency".into(),
            "8".into(),
            "--prefix-cache-memory".into(),
            "16G".into(),
            "--embedding-table-storage".into(),
            "ram".into(),
            "--deployment".into(),
            "dep-saved".into(),
            "--mtp-verification-token-budget".into(),
            "32".into(),
        ];

        // CLI restarts the saved group, overriding `--deployment` and verification budget mode,
        // while inheriting the saved memory/pool/KV/concurrency/prefix-cache/Engram flags.
        let (orbit_run, cli_serving) = parse_orbit_run(
            &[
                "flare",
                "orbit",
                "run",
                "--name",
                "saved-group",
                "--deployment",
                "dep-override",
                "--mtp-max-verification-token-budget",
                "64",
            ],
            "[memory]\nreserve = '20 GiB'\n",
        );
        let mut serving = saved_serving;
        serving.extend(cli_serving);
        deduplicate_option(&mut serving, "--deployment");
        deduplicate_option_pair(
            &mut serving,
            "--mtp-verification-token-budget",
            "--mtp-max-verification-token-budget",
        );
        let launch_serving = apply_config_memory_limit(serving.clone(), orbit_run.config_memory_limit);
        let mut run_args = orbit_run.run_args();
        run_args.serving.publisher_keys = vec![PathBuf::from("/tmp/pub.json")];
        run_args.serving.trust_store = Some(PathBuf::from("/tmp/trust.toml"));
        merge_launch_serving_into_run_args(&mut run_args, &launch_serving).unwrap();

        let opts = run_args.load_options();
        assert_eq!(opts.memory_limit, Some(MemoryLimit::Bytes(32 << 30)));
        assert_eq!(
            opts.pool_vram_limit,
            Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(16 << 30)))
        );
        assert_eq!(
            opts.pool_ram_limit,
            Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(48 << 30)))
        );
        assert_eq!(opts.kv_cache_limit, runtime_core::KvCacheLimit::Concurrency);
        assert_eq!(opts.max_concurrency, Some(8));
        assert_eq!(opts.prefix_cache.memory_bytes, Some(16 << 30));
        assert_eq!(
            opts.embedding_table_storage,
            Some(flare_helios::engram::Storage::Ram)
        );
        assert_eq!(opts.mtp_verification_token_budget, None);
        assert_eq!(opts.mtp_max_verification_token_budget, Some(64));
        assert_eq!(run_args.deployment.as_deref(), Some("dep-override"));
        assert_eq!(
            run_args.serving.publisher_keys,
            vec![PathBuf::from("/tmp/pub.json")]
        );
        assert_eq!(
            run_args.serving.trust_store,
            Some(PathBuf::from("/tmp/trust.toml"))
        );

        // When neither saved group nor CLI specifies `--memory-limit`, `[memory] reserve` enters
        // `launch_serving` and `run_args.load_options()` for deployment selection while staying
        // absent from `serving` (for GroupSpec persistence).
        let (reserve_run, cli_serving) = parse_orbit_run(
            &["flare", "orbit", "run", "model.safetensors"],
            "[memory]\nreserve = '24 GiB'\n",
        );
        let launch_serving =
            apply_config_memory_limit(cli_serving.clone(), reserve_run.config_memory_limit);
        assert!(
            !cli_serving
                .iter()
                .any(|a| a.starts_with("--memory-limit")),
            "GroupSpec.serving must stay free of config_memory_limit"
        );
        let mut reserve_args = reserve_run.run_args();
        merge_launch_serving_into_run_args(&mut reserve_args, &launch_serving).unwrap();
        assert_eq!(
            reserve_args.load_options().memory_limit,
            Some(MemoryLimit::Reserve(24 << 30))
        );
    }

    #[test]
    fn plan_resolved_core_enforces_memory_limit_and_integrated_reserve_on_legacy_cores() {
        const GIB_U64: u64 = 1 << 30;
        let resolved = ResolvedCore {
            export: "legacy-exp".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: Some(1),
            deployment_id: None,
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 1024,
            }],
            ranks: vec![vec![]],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller {
                primary: PathBuf::from("/tmp/model.safetensors"),
            },
            needs: CoreNeeds {
                revision: "gb10".into(),
                multi_host: false,
                rank_bytes: vec![100 * GIB_U64],
                reserve_bytes: 2 * GIB_U64,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
        };
        let names = vec!["spark0".to_owned()];
        let spark_statuses = vec![NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 500 * GIB_U64,
            controllers_revision: 1,
            group: None,
            groups: vec![],
            gpus: vec![GpuStatus {
                index: 0,
                uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                name: "NVIDIA GB10".into(),
                revision: "gb10".into(),
                memory_total: 128 * GIB_U64,
                // 105 GiB raw free covers 100 GiB + 2 GiB reserve = 102 GiB,
                // but after integrated host reserve (~8.4 GiB) only ~96.6 GiB remains.
                memory_free: 105 * GIB_U64,
                integrated: Some(true),
                group: None,
                sleeping_groups: Vec::new(),
            }],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(128 * GIB_U64),
            host_memory_free: Some(105 * GIB_U64),
            supports_spec_digest: false,
        }];
        let constraints = plan::Constraints {
            nodes: vec![],
            gpus: vec![],
        };

        // Default (no --memory-limit): integrated host reserve (~8.4 GiB) makes 105 GiB insufficient.
        assert!(
            plan_resolved_core(
                &resolved,
                &names,
                &spark_statuses,
                &constraints,
                &runtime_core::LoadOptions::default(),
                String::new(),
                vec![String::new()],
                None,
            )
            .is_err(),
            "legacy core must enforce integrated host reserve when no --memory-limit is set"
        );

        // Explicit occupied limit `--memory-limit 104G` drops implicit host reserve and fits 100 GiB.
        assert!(
            plan_resolved_core(
                &resolved,
                &names,
                &spark_statuses,
                &constraints,
                &runtime_core::LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(104 * GIB_U64)),
                    ..Default::default()
                },
                String::new(),
                vec![String::new()],
                None,
            )
            .is_ok()
        );

        // Explicit occupied limit `--memory-limit 90G` caps free memory below 100 GiB -> rejects.
        assert!(
            plan_resolved_core(
                &resolved,
                &names,
                &spark_statuses,
                &constraints,
                &runtime_core::LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(90 * GIB_U64)),
                    ..Default::default()
                },
                String::new(),
                vec![String::new()],
                None,
            )
            .is_err(),
            "legacy core must enforce explicit --memory-limit cap"
        );

        // Explicit reserve `--memory-limit -10G` overrides `resolved.needs.reserve_bytes` (2 GiB -> 10 GiB),
        // requiring 100 + 10 = 110 GiB > 105 GiB -> rejects.
        assert!(
            plan_resolved_core(
                &resolved,
                &names,
                &spark_statuses,
                &constraints,
                &runtime_core::LoadOptions {
                    memory_limit: Some(MemoryLimit::Reserve(10 * GIB_U64)),
                    ..Default::default()
                },
                String::new(),
                vec![String::new()],
                None,
            )
            .is_err(),
            "legacy core must honor explicit MemoryLimit::Reserve override"
        );
    }

    #[test]
    fn resolve_core_with_pool_honors_explicit_deployment_and_merged_saved_options() {
        use clap::Parser as _;
        use flare_helios::core::{export as publish, schema::wire};
        use flare_helios::runtime_core::wire as rwire;
        use ring::signature::{Ed25519KeyPair, KeyPair};

        const GIB_U64: u64 = 1 << 30;
        const MIB_U64: u64 = 1 << 20;

        let temp = tempfile::tempdir().unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[23u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Multi".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let profile_path = temp.path().join("pub.json");
        fs::write(&profile_path, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();
        let trust_store = temp.path().join("trust.toml");

        let graph_path = temp.path().join("graph.bin");
        fs::write(&graph_path, b"graph-bytes").unwrap();
        let contract = rwire::ServingContract {
            model_id: "owner/multi-dep-orbit".into(),
            identity: "multi-dep-orbit-gb202".into(),
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 64,
            pages: 1024,
            state_rows: 16,
            page_tokens: 64,
            max_active: Some(16),
            reserve_bytes: Some(2 * GIB_U64),
            model_contract: Some(rwire::ModelContract {
                vocabulary: 8,
                graphs: vec![rwire::GraphContract {
                    graph: "decode".into(),
                    kind: rwire::GraphOperation::Decode as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let make_dep = |id: &str, fixed_gib: u64, pooled: bool| -> publish::PublishDeployment {
            let mut allocations = vec![
                wire::Allocation {
                    name: "weights".into(),
                    nbytes: fixed_gib * GIB_U64,
                    alignment: 2 * MIB_U64,
                    memory: rwire::Memory::Device as i32,
                    ..Default::default()
                },
                wire::Allocation {
                    name: "state_pool".into(),
                    nbytes: 0,
                    alignment: 2 * MIB_U64,
                    address: Some(0x2000_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: Some(rwire::Sizing {
                        capacity: rwire::Capacity::StateRows as i32,
                        unit_bytes: 4 * MIB_U64,
                        minimum: 0,
                        maximum: 256,
                        pin_in_device: false,
                    }),
                    ..Default::default()
                },
                wire::Allocation {
                    name: "kv".into(),
                    nbytes: 0,
                    alignment: 2 * MIB_U64,
                    address: Some(0x3000_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: Some(rwire::Sizing {
                        capacity: rwire::Capacity::KvPages as i32,
                        unit_bytes: 64 * 1024,
                        minimum: 0,
                        maximum: 65_536,
                        pin_in_device: false,
                    }),
                    ..Default::default()
                },
            ];
            let mut async_transfers = Vec::new();
            if pooled {
                allocations.push(wire::Allocation {
                    name: "expert_pool".into(),
                    nbytes: 0,
                    alignment: 2 * MIB_U64,
                    address: Some(0x4000_0000_0000),
                    memory: rwire::Memory::Device as i32,
                    sizing: Some(rwire::Sizing {
                        capacity: rwire::Capacity::DevicePool as i32,
                        unit_bytes: 2 * MIB_U64,
                        minimum: 169,
                        maximum: 32_768,
                        pin_in_device: false,
                    }),
                    ..Default::default()
                });
                allocations.push(wire::Allocation {
                    name: "async_ctrl".into(),
                    nbytes: 64 * 1024,
                    alignment: 4096,
                    address: Some(0x5000_0000_0000),
                    memory: rwire::Memory::MappedHost as i32,
                    ..Default::default()
                });
                async_transfers.push(rwire::AsyncTransfer {
                    name: "experts".into(),
                    device_pool: "expert_pool".into(),
                    control: Some(rwire::Reference {
                        allocation: "async_ctrl".into(),
                        offset: 0,
                    }),
                    control_bytes: 64 * 1024,
                    ring_capacity: 64,
                    alignment: 4096,
                    max_host_pool_bytes: 64 * GIB_U64,
                    ..Default::default()
                });
            }
            publish::PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(contract.clone()),
                    ..Default::default()
                },
                ranks: vec![publish::PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: id.into(),
                        context: Some(Default::default()),
                        allocations,
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        execution: Some(rwire::Execution {
                            max_active: 16,
                            graphs: vec![rwire::ExecutionGraph {
                                name: "decode".into(),
                                kind: "decode".into(),
                                batch_capacity: 16,
                                token_capacity: 1,
                                ..Default::default()
                            }],
                            async_transfers,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    resources: vec![publish::PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path.clone(),
                        nbytes: 11,
                    }],
                    payloads: vec![],
                }],
                payloads: vec![],
            }
        };

        let core_dir = temp.path().join("multi-core");
        fs::create_dir_all(&core_dir).unwrap();
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/multi-dep-orbit".into(),
                hardware_identity: "gb202".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "local-development".into(),
                    official_source: "local-development".into(),
                    development: true,
                    ..Default::default()
                }),
                frontend: Some(rwire::FrontendSettings::default()),
                sampling_defaults: Some(rwire::DefaultSamplingParameters::default()),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![
                make_dep("gb202-tp1-pooled", 6, true),
                make_dep("gb202-tp1-fixed", 60, false),
            ],
            core_id: [0x55; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let primary = core_dir.join("model.safetensors");

        let orbit_path = temp.path().join("orbit.toml");
        Orbit::default().save(&orbit_path).unwrap();
        let key_path = temp.path().join("controller.key");
        let controller = Controller::open(Some(&orbit_path), Some(&key_path)).unwrap();

        let nodes = vec![Node {
            name: "node0".into(),
            fingerprint: "fp0".into(),
            public_key: String::new(),
            address: "127.0.0.1:9000".into(),
        }];
        let statuses = vec![NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 500 * GIB_U64,
            controllers_revision: 1,
            group: None,
            groups: vec![],
            gpus: vec![GpuStatus {
                index: 0,
                uuid: "GPU-00000000-0000-0000-0000-000000000000".into(),
                name: "RTX PRO 6000".into(),
                revision: "gb202".into(),
                memory_total: 96 * GIB_U64,
                memory_free: 94 * GIB_U64,
                integrated: Some(false),
                group: None,
                sleeping_groups: Vec::new(),
            }],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(256 * GIB_U64),
            host_memory_free: Some(200 * GIB_U64),
            supports_spec_digest: false,
        }];
        let pool_ctx = PoolPlacementContext {
            nodes: &nodes,
            statuses: &statuses,
            candidates: &[],
            gpus: &[],
        };

        let make_run_args = || {
            match crate::cli::Cli::try_parse_from([
                "flare",
                "run",
                primary.to_str().unwrap(),
                "--publisher-keys",
                profile_path.to_str().unwrap(),
                "--trust-store",
                trust_store.to_str().unwrap(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
                "--offline",
            ])
            .unwrap()
            .command
            {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            }
        };

        // 1. Default on 96 GiB GPU -> selects resident.
        let mut default_args = make_run_args();
        let resolved_default = controller
            .resolve_core_with_pool(
                primary.to_str().unwrap(),
                &mut default_args,
                false,
                None,
                Some(&pool_ctx),
            )
            .unwrap();
        assert_eq!(
            resolved_default.deployment_id.as_deref(),
            Some("gb202-tp1-fixed")
        );

        // 2. Explicit `--deployment gb202-tp1-pooled` on 96 GiB GPU -> pins pooled.
        let mut explicit_args = make_run_args();
        merge_launch_serving_into_run_args(
            &mut explicit_args,
            &["--deployment".into(), "gb202-tp1-pooled".into()],
        )
        .unwrap();
        let resolved_explicit = controller
            .resolve_core_with_pool(
                primary.to_str().unwrap(),
                &mut explicit_args,
                false,
                None,
                Some(&pool_ctx),
            )
            .unwrap();
        assert_eq!(
            resolved_explicit.deployment_id.as_deref(),
            Some("gb202-tp1-pooled")
        );

        // 3. Saved `spec.serving` with `--memory-limit=32G` normalized before selection -> picks pooled.
        let mut saved_args = make_run_args();
        merge_launch_serving_into_run_args(&mut saved_args, &["--memory-limit=32G".into()])
            .unwrap();
        let resolved_saved = controller
            .resolve_core_with_pool(
                primary.to_str().unwrap(),
                &mut saved_args,
                false,
                None,
                Some(&pool_ctx),
            )
            .unwrap();
        assert_eq!(
            resolved_saved.deployment_id.as_deref(),
            Some("gb202-tp1-pooled")
        );

        // 4. Inherited `[memory] reserve = 40 GiB` applied before selection -> 94 - 40 = 54 < 60 GiB -> picks pooled.
        let mut reserve_args = make_run_args();
        let launch_serving =
            apply_config_memory_limit(Vec::new(), Some(MemoryLimit::Reserve(40 * GIB_U64)));
        merge_launch_serving_into_run_args(&mut reserve_args, &launch_serving).unwrap();
        let resolved_reserve = controller
            .resolve_core_with_pool(
                primary.to_str().unwrap(),
                &mut reserve_args,
                false,
                None,
                Some(&pool_ctx),
            )
            .unwrap();
        assert_eq!(
            resolved_reserve.deployment_id.as_deref(),
            Some("gb202-tp1-pooled")
        );
    }

    #[test]
    fn orbit_push_single_peer_defaults_to_complete_and_explicit_rank_stages_peer_slice_with_dedup() {
        use crate::orbit::agent::tests::{
            build_signed_payload_core, pair_accept_first, real_agent_harness,
        };
        use crate::orbit::store::Cluster;
        use std::os::unix::fs::MetadataExt;

        let zero = real_agent_harness(51);
        let one = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[51; 32]).unwrap(),
            ..real_agent_harness(52)
        };
        pair_accept_first(&zero);
        pair_accept_first(&one);

        let (primary, publisher, envelope, files) = build_signed_payload_core(
            zero.temp.path(),
            "push-tp2",
            &[2],
            0x44,
            21,
            Some("exp-push-tp2"),
        );

        // Pre-populate peer blobs/ with rank-1 weight blob from an earlier version (different envelope).
        let (prior_primary, _, _, _) = build_signed_payload_core(
            one.temp.path(),
            "prior-tp2",
            &[2],
            0x44,
            22,
            Some("exp-prior-tp2"),
        );
        let peer_root = one.agent.core_root().unwrap();
        let prior_meta = flare_helios::core::reader::Metadata::open(&prior_primary).unwrap();
        let prior_selections = crate::core_cache::select_deployments(
            &prior_meta,
            std::slice::from_ref(&publisher),
            &[2],
        )
        .unwrap();
        let prior_source = flare_helios::core::cache::CoreSource::open(
            &prior_primary,
            std::slice::from_ref(&publisher),
            prior_selections[0],
        )
        .unwrap();
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let prior_entry = peer_root.install_core(prior_source, &model_key, "sm120-tp2-prior").unwrap();
        let prior_rank1_meta = fs::metadata(
            prior_entry.directory().join("weights/tp2/rank-1.safetensors"),
        )
        .unwrap();

        // Write publisher profile so Controller::push can verify the local core non-interactively.
        let profile = zero.temp.path().join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();

        let make_node = |h: &crate::orbit::agent::tests::Harness, name: &str| Node {
            name: name.into(),
            address: h.address.clone(),
            public_key: h.agent.key.public().to_hex(),
            fingerprint: h.agent.key.public().fingerprint(),
        };
        let mut orbit = Orbit::default();
        orbit.upsert(make_node(&zero, "zero"));
        orbit.upsert(make_node(&one, "one"));
        orbit.cluster.insert(
            "sparks".into(),
            Cluster {
                nodes: vec!["zero".into(), "one".into()],
            },
        );
        let controller = Controller::new(
            Key::from_seed(&[51; 32]).unwrap(),
            orbit,
            zero.temp.path().join("orbit.toml"),
        );

        let parse_run_args = |target: &Path| {
            let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
                "flare",
                "orbit",
                "push",
                &target.display().to_string(),
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // 1. Unflagged single-node push preserves documented complete-core staging even when the
        // target node belongs to a 2-node cluster in orbit.toml (no implicit rank inference).
        let (complete_primary, _, complete_envelope, complete_files) = build_signed_payload_core(
            zero.temp.path(),
            "push-complete-tp2",
            &[2],
            0x44,
            23,
            Some("exp-push-complete-tp2"),
        );
        controller
            .push(
                &complete_primary.display().to_string(),
                &["one".into()],
                None,
                &mut parse_run_args(&complete_primary),
                None,
            )
            .unwrap();
        let complete_primary_len = complete_files[0].1;
        let complete_only_dir = format!("exp-push-complete-tp2-{complete_primary_len}");
        let complete_only_entry = one
            .agent
            .resolve_orbit_entry_matching(&complete_only_dir, Some(complete_envelope))
            .unwrap()
            .expect("unflagged single-node push must stage the complete core");
        assert!(
            complete_only_entry
                .directory()
                .join("weights/tp2/rank-0.safetensors")
                .is_file(),
            "complete-core staging must include rank-0 weights"
        );
        assert!(
            complete_only_entry
                .directory()
                .join("weights/tp2/rank-1.safetensors")
                .is_file(),
            "complete-core staging must include rank-1 weights"
        );

        // 2. Explicit `--rank 1` stages ONLY rank 1's payload slice and deduplicates into blobs/.
        controller
            .push(
                &primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut parse_run_args(&primary),
                None,
            )
            .unwrap();

        let primary_len = files[0].1;
        let complete_dir = format!("exp-push-tp2-{primary_len}");
        let rank1_dir = format!("exp-push-tp2-{primary_len}-rank1");
        assert!(
            one.agent
                .resolve_orbit_entry_matching(&complete_dir, Some(envelope))
                .unwrap()
                .is_none(),
            "explicit --rank 1 push must not stage a complete rank-0+rank-1 replica"
        );
        let peer_entry = one
            .agent
            .resolve_orbit_entry_matching(&rank1_dir, Some(envelope))
            .unwrap()
            .expect("peer must publish a verified rank-1 entry");
        assert!(
            !peer_entry.directory().join("weights/tp2/rank-0.safetensors").exists(),
            "peer rank-1 staging must exclude rank-0 weights"
        );
        let staged_rank1_meta = fs::metadata(
            peer_entry.directory().join("weights/tp2/rank-1.safetensors"),
        )
        .unwrap();
        assert!(
            staged_rank1_meta.nlink() >= 3,
            "peer rank-1 weight file must be hardlinked into blobs/, got nlink={}",
            staged_rank1_meta.nlink()
        );
        assert_eq!(
            (staged_rank1_meta.dev(), staged_rank1_meta.ino()),
            (prior_rank1_meta.dev(), prior_rank1_meta.ino()),
            "peer rank-1 weight file must share its inode with blobs/"
        );
    }

    #[test]
    fn orbit_push_explicit_rank_and_full_node_list_deduplicate_and_enforce_bounds() {
        use crate::orbit::agent::tests::{
            build_signed_payload_core, pair_accept_first, real_agent_harness,
        };
        use std::os::unix::fs::MetadataExt;

        let zero = real_agent_harness(53);
        let one = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[53; 32]).unwrap(),
            ..real_agent_harness(54)
        };
        pair_accept_first(&zero);
        pair_accept_first(&one);

        let (primary, publisher, envelope, files) = build_signed_payload_core(
            zero.temp.path(),
            "push-explicit-tp2",
            &[2],
            0x55,
            23,
            Some("exp-explicit-tp2"),
        );
        let profile = zero.temp.path().join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();

        let make_node = |h: &crate::orbit::agent::tests::Harness, name: &str| Node {
            name: name.into(),
            address: h.address.clone(),
            public_key: h.agent.key.public().to_hex(),
            fingerprint: h.agent.key.public().fingerprint(),
        };
        // Intentionally define NO clusters so explicit --rank must drive rank selection.
        let mut orbit = Orbit::default();
        orbit.upsert(make_node(&zero, "zero"));
        orbit.upsert(make_node(&one, "one"));
        let controller = Controller::new(
            Key::from_seed(&[53; 32]).unwrap(),
            orbit,
            zero.temp.path().join("orbit.toml"),
        );

        let parse_push_args = || {
            let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
                "flare",
                "orbit",
                "push",
                &primary.display().to_string(),
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // Out-of-range --rank fails cleanly before contacting nodes.
        let err = controller
            .push(
                &primary.display().to_string(),
                &["one".into()],
                Some(2),
                &mut parse_push_args(),
                None,
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("out of range"), "{err}");

        // Explicit --rank 1 stages ONLY rank 1 on `one`, hardlinked into blobs/.
        controller
            .push(
                &primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut parse_push_args(),
                None,
            )
            .unwrap();
        let primary_len = files[0].1;
        let rank1_dir = format!("exp-explicit-tp2-{primary_len}-rank1");
        let peer_entry = one
            .agent
            .resolve_orbit_entry_matching(&rank1_dir, Some(envelope))
            .unwrap()
            .expect("peer rank-1 entry published via --rank 1");
        assert!(!peer_entry.directory().join("weights/tp2/rank-0.safetensors").exists());
        let peer_w1 =
            fs::metadata(peer_entry.directory().join("weights/tp2/rank-1.safetensors")).unwrap();
        assert!(
            peer_w1.nlink() >= 2,
            "cold peer rank-1 weight must be adopted into blobs/, got nlink={}",
            peer_w1.nlink()
        );

        // Full node-list push (`--to zero,one`) stages complete on rank 0 (deduped into blobs/)
        // and reuses rank 1 on `one` without adding rank-0 weights there.
        controller
            .push(
                &primary.display().to_string(),
                &["zero".into(), "one".into()],
                None,
                &mut parse_push_args(),
                None,
            )
            .unwrap();
        let complete_dir = format!("exp-explicit-tp2-{primary_len}");
        let zero_entry = zero
            .agent
            .resolve_orbit_entry_matching(&complete_dir, Some(envelope))
            .unwrap()
            .expect("rank-0 complete entry published");
        for rank in 0..2 {
            let meta = fs::metadata(
                zero_entry
                    .directory()
                    .join(format!("weights/tp2/rank-{rank}.safetensors")),
            )
            .unwrap();
            assert!(
                meta.nlink() >= 2,
                "rank-0 complete weight rank-{rank} must be adopted into blobs/, got nlink={}",
                meta.nlink()
            );
        }
        assert!(
            one.agent
                .resolve_orbit_entry_matching(&complete_dir, Some(envelope))
                .unwrap()
                .is_none(),
            "peer must still hold only rank 1"
        );
        let peer_model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        assert_eq!(
            one.agent.core_root().unwrap().versions(&peer_model_key).unwrap().len(),
            1,
            "second push to peer must reuse existing rank-1 entry without creating a second version"
        );
    }

    #[test]
    fn orbit_push_node_held_source_stages_only_peer_rank_and_deduplicates() {
        use crate::orbit::agent::tests::{
            build_signed_payload_core, pair_accept_first, real_agent_harness,
        };
        use crate::orbit::store::Cluster;
        use std::os::unix::fs::MetadataExt;

        let zero = real_agent_harness(55);
        let one = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[55; 32]).unwrap(),
            ..real_agent_harness(56)
        };
        pair_accept_first(&zero);
        pair_accept_first(&one);

        let (primary, publisher, envelope, files) = build_signed_payload_core(
            zero.temp.path(),
            "node-held-tp2",
            &[2],
            0x88,
            24,
            Some("exp-node-held"),
        );
        let profile = zero.temp.path().join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();

        let make_node = |h: &crate::orbit::agent::tests::Harness, name: &str| Node {
            name: name.into(),
            address: h.address.clone(),
            public_key: h.agent.key.public().to_hex(),
            fingerprint: h.agent.key.public().fingerprint(),
        };
        let mut orbit = Orbit::default();
        orbit.upsert(make_node(&zero, "zero"));
        orbit.upsert(make_node(&one, "one"));
        orbit.cluster.insert(
            "sparks".into(),
            Cluster {
                nodes: vec!["zero".into(), "one".into()],
            },
        );
        let controller = Controller::new(
            Key::from_seed(&[55; 32]).unwrap(),
            orbit,
            zero.temp.path().join("orbit.toml"),
        );

        let remote_ref = format!("zero:{}", primary.display());
        let parse_run_args = || {
            let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
                "flare",
                "orbit",
                "push",
                &remote_ref,
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        controller
            .push(&remote_ref, &["one".into()], Some(1), &mut parse_run_args(), None)
            .unwrap();
        // Targeting the core holder itself with --rank 0 or --rank 1 must skip cleanly without
        // attempting a self-TRANSFER failure.
        controller
            .push(&remote_ref, &["zero".into()], Some(0), &mut parse_run_args(), None)
            .unwrap();
        controller
            .push(&remote_ref, &["zero".into()], Some(1), &mut parse_run_args(), None)
            .unwrap();

        let primary_len = files[0].1;
        let complete_dir = format!("exp-node-held-{primary_len}");
        let rank1_dir = format!("exp-node-held-{primary_len}-rank1");
        assert!(
            one.agent
                .resolve_orbit_entry_matching(&complete_dir, Some(envelope))
                .unwrap()
                .is_none(),
            "peer must not receive complete replica"
        );
        let peer_entry = one
            .agent
            .resolve_orbit_entry_matching(&rank1_dir, Some(envelope))
            .unwrap()
            .expect("peer rank-1 entry published from node-held source");
        assert!(!peer_entry.directory().join("weights/tp2/rank-0.safetensors").exists());
        let w1 = fs::metadata(peer_entry.directory().join("weights/tp2/rank-1.safetensors"))
            .unwrap();
        assert!(w1.nlink() >= 2, "peer rank-1 weight must be hardlinked into blobs/");
    }

    #[test]
    fn orbit_push_reuses_canonical_across_ranks_and_recovers_from_corrupt_canonical() {
        use crate::orbit::agent::tests::{
            build_signed_payload_core, pair_accept_first, real_agent_harness,
        };
        use crate::orbit::store::Cluster;
        use std::os::unix::fs::PermissionsExt;

        let zero = real_agent_harness(57);
        let one = crate::orbit::agent::tests::Harness {
            controller: Key::from_seed(&[57; 32]).unwrap(),
            ..real_agent_harness(58)
        };
        pair_accept_first(&zero);
        pair_accept_first(&one);

        let (src_primary, publisher, envelope, _) = build_signed_payload_core(
            zero.temp.path(),
            "ctrl-canon-tp2",
            &[2],
            0x99,
            25,
            Some("exp-ctrl-canon"),
        );
        let profile = zero.temp.path().join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();

        // Install the canonical version into BOTH nodes' core caches so the source primary is
        // the exact installed canonical primary (as in issue #739).
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let install_on = |root: &flare_helios::core::cache::Root, id: &str| {
            let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
            let sel = crate::core_cache::select_deployments(
                &meta,
                std::slice::from_ref(&publisher),
                &[2],
            )
            .unwrap();
            let source = flare_helios::core::cache::CoreSource::open(
                &src_primary,
                std::slice::from_ref(&publisher),
                sel[0],
            )
            .unwrap();
            root.install_core(source, &model_key, id).unwrap()
        };
        let zero_root = zero.agent.core_root().unwrap();
        let one_root = one.agent.core_root().unwrap();
        let zero_canon = install_on(&zero_root, "sm120-tp2-canonical");
        let one_canon = install_on(&one_root, "sm120-tp2-canonical");
        let canon_primary = zero_canon.directory().join("model.safetensors");

        let make_node = |h: &crate::orbit::agent::tests::Harness, name: &str| Node {
            name: name.into(),
            address: h.address.clone(),
            public_key: h.agent.key.public().to_hex(),
            fingerprint: h.agent.key.public().fingerprint(),
        };
        let mut orbit = Orbit::default();
        orbit.upsert(make_node(&zero, "zero"));
        orbit.upsert(make_node(&one, "one"));
        orbit.cluster.insert(
            "sparks".into(),
            Cluster {
                nodes: vec!["zero".into(), "one".into()],
            },
        );
        let controller = Controller::new(
            Key::from_seed(&[57; 32]).unwrap(),
            orbit,
            zero.temp.path().join("orbit.toml"),
        );
        let make_args = |path: &Path| {
            let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
                "flare",
                "orbit",
                "push",
                &path.display().to_string(),
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // 1. Push rank 1 to `one` (which holds the canonical entry): reuses in place with zero
        // extra version dir.
        controller
            .push(
                &canon_primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut make_args(&canon_primary),
                None,
            )
            .unwrap();
        assert_eq!(
            one_root.versions(&model_key).unwrap(),
            vec!["sm120-tp2-canonical".to_owned()],
            "rank-1 canonical reuse must not create a second version dir"
        );
        // SF1: peer canonical reuse writes a rank-scoped verified marker without touching VERIFIED
        // or .flare-verified.json, and STATUS advertises verified == true for the rank-1 entry.
        assert!(
            one_canon.directory().join(".orbit-verified-rank1").is_file(),
            "rank-1 canonical reuse must record rank-scoped verification marker"
        );
        assert!(
            !one_canon.directory().join(".verified").is_file(),
            "rank-1 reuse must not stamp complete .verified marker"
        );
        let one_status = controller.query_status(controller.orbit.node("one").unwrap(), None).unwrap();
        let rank1_core_name = format!(
            "exp-ctrl-canon-{}-rank1",
            fs::metadata(&canon_primary).unwrap().len()
        );
        let rank1_inv = one_status
            .cores
            .iter()
            .find(|c| c.name == rank1_core_name)
            .expect("STATUS inventory must include the reused rank-1 core");
        assert!(
            rank1_inv.verified,
            "STATUS inventory must advertise verified == true after rank-1 canonical reuse"
        );

        // 1b (Blocker 2): Simulate peer serving bootstrap resolving `<export>-rank1` on `one`'s
        // canonical installation and recording its rank-1 verification marker between the rank-1
        // push and rank-0 push. Entry completeness must remain intact (no entry-wide incomplete
        // `.flare-verified.json`).
        let r1_weight_rel = "weights/tp2/rank-1.safetensors";
        let primary_len_canon = fs::metadata(&canon_primary).unwrap().len();
        let r1_len_canon = fs::metadata(one_canon.directory().join(r1_weight_rel))
            .unwrap()
            .len();
        crate::distribution::test_write_peer_bootstrap_marker(
            one_canon.directory(),
            envelope,
            "exp-ctrl-canon",
            "model.safetensors",
            1,
            2,
            None,
            &[
                (
                    "model.safetensors".into(),
                    primary_len_canon,
                    vec![(0, primary_len_canon)],
                ),
                (r1_weight_rel.into(), r1_len_canon, vec![(0, r1_len_canon)]),
            ],
        )
        .unwrap();
        assert!(
            !one_canon.directory().join(".flare-verified.json").exists(),
            "peer serving bootstrap on a canonical installation must not write an entry-wide incomplete marker"
        );

        // 2. Pushing rank 0 (complete) to `one` afterward must STILL find and reuse the complete
        // canonical entry even after rank-1 push + peer serving bootstrap.
        controller
            .push(
                &canon_primary.display().to_string(),
                &["one".into()],
                Some(0),
                &mut make_args(&canon_primary),
                None,
            )
            .unwrap();
        assert_eq!(
            one_root.versions(&model_key).unwrap(),
            vec!["sm120-tp2-canonical".to_owned()],
            "prior rank-1 reuse and peer bootstrap must not hide the complete canonical entry"
        );

        // 2b (Blocker 1): Replace a required companion on `one` with same-length corrupted bytes
        // AFTER the first successful rank-1 push to `one`. A subsequent rank-1 push MUST detect
        // the replacement (never returning a zero-byte warm reuse), upload clean bytes, and restore
        // verified rank-1 weights.
        let one_r1_path = one_canon.directory().join(r1_weight_rel);
        let original_r1_bytes = fs::read(&one_r1_path).unwrap();
        let mut tampered_r1 = original_r1_bytes.clone();
        let last_r1 = tampered_r1.len() - 1;
        tampered_r1[last_r1] ^= 0x55;
        let tmp_bad = one_canon.directory().join(".bad-replace-tmp");
        fs::write(&tmp_bad, &tampered_r1).unwrap();
        fs::set_permissions(&tmp_bad, fs::Permissions::from_mode(0o444)).unwrap();
        fs::rename(&tmp_bad, &one_r1_path).unwrap();
        assert_eq!(
            fs::metadata(&one_r1_path).unwrap().len(),
            original_r1_bytes.len() as u64,
            "replacement must preserve exact byte length"
        );
        controller
            .push(
                &canon_primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut make_args(&canon_primary),
                None,
            )
            .unwrap();
        let recovered_r1 = one
            .agent
            .resolve_orbit_entry_matching(&rank1_core_name, Some(envelope))
            .unwrap()
            .expect("rank-1 push must publish a clean verified entry after same-length companion replacement");
        assert_ne!(
            recovered_r1.id(),
            "sm120-tp2-canonical",
            "same-length tampered canonical entry must not be warmly reused"
        );
        assert_eq!(
            fs::read(recovered_r1.directory().join(r1_weight_rel)).unwrap(),
            original_r1_bytes,
            "re-uploaded rank-1 companion must match clean source bytes"
        );

        // 3. Corrupt `zero`'s canonical entry in place; pushing from a clean copy to `zero`
        // must disqualify the corrupt entry, reconnect, upload clean bytes, and succeed.
        let clean_copy_dir = zero.temp.path().join("clean-copy");
        fs::create_dir_all(&clean_copy_dir).unwrap();
        let mut stack = vec![(zero_canon.directory().to_path_buf(), PathBuf::new())];
        while let Some((src, rel)) = stack.pop() {
            for item in fs::read_dir(&src).unwrap() {
                let item = item.unwrap();
                let next = rel.join(item.file_name());
                if item.file_type().unwrap().is_dir() {
                    stack.push((item.path(), next));
                } else if !item.file_name().to_string_lossy().starts_with('.') {
                    let dst = clean_copy_dir.join(&next);
                    if let Some(parent) = dst.parent() {
                        fs::create_dir_all(parent).unwrap();
                    }
                    fs::copy(item.path(), &dst).unwrap();
                }
            }
        }
        let corrupt_weight = zero_canon
            .directory()
            .join("weights/tp2/rank-0.safetensors");
        let mut bad = fs::read(&corrupt_weight).unwrap();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        fs::set_permissions(&corrupt_weight, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&corrupt_weight, &bad).unwrap();

        let clean_primary = clean_copy_dir.join("model.safetensors");
        controller
            .push(
                &clean_primary.display().to_string(),
                &["zero".into()],
                Some(0),
                &mut make_args(&clean_primary),
                None,
            )
            .unwrap();
        let recovered_len = fs::metadata(&clean_primary).unwrap().len();
        let recovered = zero
            .agent
            .resolve_orbit_entry_matching(&format!("exp-ctrl-canon-{recovered_len}"), Some(envelope))
            .unwrap()
            .expect("controller retry must recover from corrupt canonical entry");
        assert_eq!(
            fs::read(recovered.directory().join("weights/tp2/rank-0.safetensors")).unwrap(),
            fs::read(clean_copy_dir.join("weights/tp2/rank-0.safetensors")).unwrap()
        );
        let _ = one_canon;
    }

    #[test]
    fn stage_rank_node_held_refreshes_expired_grant_and_resumes_unfinished_files() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let peer = harness(54);
        let record = {
            let mut session = pair_accept_first(&peer);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&peer.controller)
        };
        let temp = tempfile::tempdir().unwrap();
        let peer_node = Node {
            name: "peer".into(),
            fingerprint: peer.agent.key.public().fingerprint(),
            public_key: peer.agent.key.public().to_hex(),
            address: peer.address.clone(),
        };
        let source_seed = [55u8; 32];
        let primary_bytes = vec![0x31u8; 2048];
        let rank1_bytes = vec![0x42u8; 4096];
        let mut source_files = std::collections::BTreeMap::new();
        source_files.insert("model.safetensors".to_owned(), primary_bytes.clone());
        source_files.insert("rank-1.safetensors".to_owned(), rank1_bytes.clone());

        let base_now = now();
        let first_expires = base_now + GRANT_SECONDS - 60;
        let second_expires = base_now + GRANT_SECONDS;
        let fetch_log: std::sync::Arc<Mutex<Vec<(String, u64)>>> =
            std::sync::Arc::new(Mutex::new(Vec::new()));
        let fetch_log_src = std::sync::Arc::clone(&fetch_log);
        let (source_node, stop_source) = spawn_fetch_source(
            source_seed,
            peer.controller.public(),
            source_files,
            move |name, grant| {
                fetch_log_src
                    .lock()
                    .unwrap()
                    .push((name.to_owned(), grant.expires));
                if name == "rank-1.safetensors" && grant.expires == first_expires {
                    return Err(GRANT_EXPIRED.to_owned());
                }
                Ok(())
            },
        );

        let orbit = Orbit {
            controllers: Some(record),
            node: vec![source_node.clone(), peer_node.clone()],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[54; 32]).unwrap(),
            orbit,
            temp.path().join("orbit.toml"),
        );

        let rank1_files = vec![
            RankFile {
                name: "model.safetensors".into(),
                size: primary_bytes.len() as u64,
                ranges: vec![(0, primary_bytes.len() as u64)],
            },
            RankFile {
                name: "rank-1.safetensors".into(),
                size: rank1_bytes.len() as u64,
                ranges: vec![(0, rank1_bytes.len() as u64)],
            },
        ];
        let resolved = ResolvedCore {
            export: "export-stage-rank-resume".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: Some(2),
            deployment_id: None,
            files: vec![
                CoreEntry {
                    name: "model.safetensors".into(),
                    size: primary_bytes.len() as u64,
                },
                CoreEntry {
                    name: "rank-1.safetensors".into(),
                    size: rank1_bytes.len() as u64,
                },
            ],
            ranks: vec![rank1_files.clone(), rank1_files],
            needs: CoreNeeds {
                revision: "sm120".into(),
                multi_host: true,
                rank_bytes: vec![0, 0],
                reserve_bytes: 0,
                requires_closed_ring_proxy: false,
            },
            capabilities: None,
            publisher: Publisher {
                name: "test".into(),
                namespace: "local-development".into(),
                public_key: [1u8; 32],
                development: true,
            },
            holder: Holder::Node {
                node: source_node.clone(),
                path: "/unused/model.safetensors".into(),
            },
        };

        let window_calls = AtomicUsize::new(0);
        controller
            .stage_rank_with_window(
                &peer_node,
                1,
                &resolved,
                "push-rank1-resume",
                &|| match window_calls.fetch_add(1, Ordering::AcqRel) {
                    0 => (base_now.saturating_sub(60), first_expires),
                    _ => (base_now, second_expires),
                },
            )
            .unwrap();
        drop(stop_source);

        assert_eq!(window_calls.load(Ordering::Acquire), 2);
        let log = fetch_log.lock().unwrap().clone();
        assert_eq!(
            log,
            vec![
                ("model.safetensors".to_owned(), first_expires),
                ("rank-1.safetensors".to_owned(), first_expires),
                ("rank-1.safetensors".to_owned(), second_expires),
            ],
            "explicit node-held stage_rank must refresh expired grant and resume only unfinished files"
        );
    }

    #[test]
    fn phase2_fabric_check_and_prepare_reject_busy_node_and_unauthorized_controller() {
        let temp = tempfile::tempdir().unwrap();
        let (n0, agent0) = spawn_phase2_agent(temp.path(), "busy0", |a| {
            a.with_fabric_endpoints(b"r0 10.30.0.1/24 -\n".to_vec())
                .with_prepare_hooks("id-1".into(), |_, _, _, _, _, _, _| Ok((Vec::new(), 0)))
        });
        let (n1, _agent1) = spawn_phase2_agent(temp.path(), "busy1", |a| {
            a.with_fabric_endpoints(b"r0 10.30.0.2/24 -\n".to_vec())
                .with_prepare_hooks("id-1".into(), |_, _, _, _, _, _, _| Ok((Vec::new(), 0)))
        });

        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller
            .pair(&[n0.address.clone(), n1.address.clone()], None)
            .unwrap();
        controller.orbit.cluster.insert(
            "pair".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["busy0".into(), "busy1".into()],
            },
        );
        controller.save().unwrap();

        // Unauthorized controller must be rejected on both FABRIC_CHECK and PREPARE.
        let rogue_key = Key::generate().unwrap();
        let mut rogue_session =
            crate::orbit::session::Session::connect(&n0.address, &rogue_key).unwrap();
        let rogue_hello = crate::orbit::agent::tests::controller_hello(&rogue_key);
        let _ = crate::orbit::agent::exchange_hello(&mut rogue_session, &rogue_hello).unwrap();
        assert!(
            rogue_session
                .request(
                    frame::FABRIC_CHECK,
                    &json!({"action": "listen", "token": "00".repeat(32), "ips": ["127.0.0.1"]})
                )
                .is_err()
        );
        let mut rogue_session2 =
            crate::orbit::session::Session::connect(&n0.address, &rogue_key).unwrap();
        let _ = crate::orbit::agent::exchange_hello(&mut rogue_session2, &rogue_hello).unwrap();
        assert!(
            rogue_session2
                .request(frame::PREPARE, &json!({"action": "identity"}))
                .is_err()
        );

        // With a running group on busy0, both FABRIC_CHECK and PREPARE start are rejected.
        let running = agent0.spawn_test_group(
            "g-busy",
            "active",
            0,
            vec!["GPU-busy0-0".into()],
            None,
            None,
        );
        let check_err = controller
            .check(Some("pair"), crate::cluster::Shape::Mesh, false, false)
            .unwrap_err()
            .to_string();
        assert!(
            check_err.contains("no running group"),
            "expected busy-node error from check, got: {check_err}"
        );
        let prep_err = controller
            .prepare("qwen3.8-27b", Some("pair"), Some(0), 29600, &[])
            .unwrap_err()
            .to_string();
        assert!(
            prep_err.contains("no running group"),
            "expected busy-node error from prepare, got: {prep_err}"
        );
        // Clean up the spawned sleep group.
        controller.stop_group("g-busy", &[(0, n0)]).unwrap();
        assert!(!running.running());
    }

    #[test]
    fn phase2_apply_live_keeps_unchanged_and_stops_removed_releasing_gpus() {
        let temp = tempfile::tempdir().unwrap();
        let (n0, agent0) = spawn_phase2_agent(temp.path(), "rec0", |a| a);
        let (n1, agent1) = spawn_phase2_agent(temp.path(), "rec1", |a| a);

        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller
            .pair(&[n0.address.clone(), n1.address.clone()], None)
            .unwrap();

        let keep_spec = GroupSpec {
            name: "keep-svc".into(),
            core: "/models/keep.safetensors".into(),
            nodes: vec!["rec0".into()],
            ..Default::default()
        };
        controller.orbit.save_group(keep_spec.clone());
        controller.save().unwrap();

        let ctrl_owner = Some(controller.key.public().to_hex());
        let kept = agent0.spawn_test_group(
            "g-keep-1",
            "keep-svc",
            0,
            vec!["GPU-rec0-0".into()],
            Some(keep_spec.digest()),
            ctrl_owner.clone(),
        );
        let orphan = agent1.spawn_test_group(
            "g-orphan-1",
            "removed-svc",
            0,
            vec!["GPU-rec1-0".into()],
            Some("managed-removed-digest".into()),
            ctrl_owner,
        );
        let (n2, agent2) = spawn_phase2_agent(temp.path(), "rec2", |a| a);
        controller.pair(&[n2.address.clone()], None).unwrap();
        let adhoc = agent2.spawn_test_group(
            "g-adhoc-1",
            "manual-run",
            0,
            vec!["GPU-rec2-0".into()],
            None,
            None,
        );

        let defaults = crate::cli::Run::orbit_defaults();
        // Dry-run must leave all three running untouched, scheduling only the removed managed group.
        let dry = controller.apply(true, &defaults).unwrap();
        assert_eq!(dry.keep, ["keep-svc"]);
        assert_eq!(dry.unmanaged, ["manual-run"]);
        assert_eq!(dry.stop.len(), 1);
        assert_eq!(dry.stop[0].0.id, "g-orphan-1");
        assert!(dry.start.is_empty());
        assert!(kept.running());
        assert!(orphan.running());
        assert!(adhoc.running());

        // Live apply preserves keep-svc untouched and stops removed-svc, releasing GPU-rec1-0.
        let live = controller.apply(false, &defaults).unwrap();
        assert_eq!(live.keep, ["keep-svc"]);
        assert_eq!(live.stop.len(), 1);
        assert!(kept.running(), "unchanged group must remain running");
        assert!(!orphan.running(), "removed group must be stopped");

        let status1 = controller.node_status(&n1, None).unwrap();
        assert!(
            status1.gpus[0].group.is_none(),
            "GPU-rec1-0 must be released"
        );

        // Second live apply is an idempotent no-op.
        let second = controller.apply(false, &defaults).unwrap();
        assert_eq!(second.keep, ["keep-svc"]);
        assert!(second.stop.is_empty());
        assert!(second.start.is_empty());

        assert!(
            adhoc.running(),
            "unmanaged ad-hoc group must never be stopped by apply"
        );
        // Clean up remaining test sleep groups.
        controller.stop_group("g-keep-1", &[(0, n0)]).unwrap();
        controller.stop_group("g-adhoc-1", &[(0, n2)]).unwrap();
    }

    #[test]
    fn phase2_prepare_disconnect_kills_silent_subprocess_tree_and_blocks_concurrent_prepare() {
        let temp = tempfile::tempdir().unwrap();
        // Fake checkout whose `.venv/bin/python` reports a stable identity and whose
        // `.venv/bin/ignition` spawns a silent child process that outlives the parent unless the
        // whole process group is signaled.
        let checkout = temp.path().join("checkout");
        let bin_dir = checkout.join(".venv/bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let marker_pid = temp.path().join("child.pid");
        let py_bin = bin_dir.join("python");
        fs::write(&py_bin, "#!/bin/sh\necho fake-source-id-999\n").unwrap();
        fs::set_permissions(&py_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let ign_bin = bin_dir.join("ignition");
        fs::write(
            &ign_bin,
            format!(
                "#!/bin/sh\nsleep 60 &\necho $! > \"{}\"\nwait\n",
                marker_pid.display()
            ),
        )
        .unwrap();
        fs::set_permissions(
            &ign_bin,
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        )
        .unwrap();

        let (node, _agent) = spawn_phase2_agent(temp.path(), "subproc", move |a| {
            a.with_preparation_checkout(Some(checkout))
        });
        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller.pair(&[node.address.clone()], None).unwrap();

        let (mut session1, _) = controller.node_session(&node).unwrap();
        let _ok = session1
            .request(
                frame::PREPARE,
                &json!({
                    "action": "start",
                    "rank": 0,
                    "world": 1,
                    "recipe": "demo-model",
                    "rendezvous": null,
                    "gpu": null,
                    "token": "11".repeat(32),
                    "expected_source_identity": "fake-source-id-999",
                    "export_options": [],
                }),
            )
            .unwrap();

        // Wait until the descendant writes its PID.
        let deadline = Instant::now() + Duration::from_secs(3);
        while !marker_pid.is_file() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        let child_pid: i32 = fs::read_to_string(&marker_pid)
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        // Concurrent PREPARE on the same node must be rejected while session1 is active!
        let (mut session2, _) = controller.node_session(&node).unwrap();
        let overlap_err = session2
            .request(
                frame::PREPARE,
                &json!({
                    "action": "start",
                    "rank": 0,
                    "world": 1,
                    "recipe": "demo-model",
                    "rendezvous": null,
                    "gpu": null,
                    "token": "22".repeat(32),
                    "expected_source_identity": "fake-source-id-999",
                    "export_options": [],
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(overlap_err.contains("already active"), "{overlap_err}");

        // Source-identity mismatch on start must also be rejected once free; first close session1
        // and verify the silent descendant is terminated by the disconnect watchdog!
        drop(session1);
        let kill_deadline = Instant::now() + Duration::from_secs(3);
        let mut alive = true;
        while Instant::now() < kill_deadline {
            // SAFETY: kill(pid, 0) checks process existence without sending a signal.
            if unsafe { libc::kill(child_pid, 0) } != 0 {
                alive = false;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            !alive,
            "silent descendant pid {child_pid} must be killed on controller disconnect"
        );

        // Verify exclusive guard releases after disconnect teardown and source-identity TOCTOU
        // mismatch is rejected at start.
        let id_deadline = Instant::now() + Duration::from_secs(2);
        let mut id_err = String::new();
        while Instant::now() < id_deadline {
            let (mut session3, _) = controller.node_session(&node).unwrap();
            id_err = session3
                .request(
                    frame::PREPARE,
                    &json!({
                        "action": "start",
                        "rank": 0,
                        "world": 1,
                        "recipe": "demo-model",
                        "rendezvous": null,
                        "gpu": null,
                        "token": "33".repeat(32),
                        "expected_source_identity": "stale-identity",
                        "export_options": [],
                    }),
                )
                .unwrap_err()
                .to_string();
            if id_err.contains("source identity changed") {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(id_err.contains("source identity changed"), "{id_err}");
    }

    #[test]
    fn phase2_fabric_check_write_refuses_to_overwrite_concurrently_edited_cluster() {
        let temp = tempfile::tempdir().unwrap();
        let orbit_path = temp.path().join("orbit.toml");
        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            orbit_path.clone(),
        );
        let orbit_path_for_hook = orbit_path.clone();

        let (a, _) = spawn_phase2_agent(temp.path(), "cw-a", move |agent| {
            let p = orbit_path_for_hook.clone();
            agent
                .with_fabric_endpoints(b"r0 10.40.0.1/24 -\n".to_vec())
                .with_fabric_prober(move |targets, _| {
                    // Simulate concurrent cluster deletion mid-probe!
                    let mut on_disk = Orbit::load(&p).unwrap();
                    on_disk.cluster.remove("race");
                    on_disk.save(&p).unwrap();
                    targets
                        .iter()
                        .map(|t| super::super::phase2::RailProbeOutcome {
                            from_rank: t.from_rank,
                            to_rank: t.to_rank,
                            from_node: t.from_node.clone(),
                            to_node: t.to_node.clone(),
                            local_device: t.local_device.clone(),
                            local_ip: t.local_ip.clone(),
                            remote_device: t.remote_device.clone(),
                            remote_ip: t.remote_ip.clone(),
                            ok: true,
                            latency_us: Some(100),
                            error: None,
                        })
                        .collect()
                })
        });
        let (b, _) = spawn_phase2_agent(temp.path(), "cw-b", |agent| {
            agent
                .with_fabric_endpoints(b"r0 10.40.0.2/24 -\n".to_vec())
                .with_fabric_prober(|targets, _| {
                    targets
                        .iter()
                        .map(|t| super::super::phase2::RailProbeOutcome {
                            from_rank: t.from_rank,
                            to_rank: t.to_rank,
                            from_node: t.from_node.clone(),
                            to_node: t.to_node.clone(),
                            local_device: t.local_device.clone(),
                            local_ip: t.local_ip.clone(),
                            remote_device: t.remote_device.clone(),
                            remote_ip: t.remote_ip.clone(),
                            ok: true,
                            latency_us: Some(100),
                            error: None,
                        })
                        .collect()
                })
        });
        controller.pair(&[a.address, b.address], None).unwrap();
        controller.orbit.cluster.insert(
            "race".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["cw-a".into(), "cw-b".into()],
            },
        );
        controller.save().unwrap();

        let err = controller
            .check(Some("race"), crate::cluster::Shape::Ring, false, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("refusing to recreate"), "{err}");
        let on_disk = Orbit::load(&orbit_path).unwrap();
        assert!(!on_disk.cluster.contains_key("race"));
    }

    #[test]
    fn phase2_spec_digest_and_apply_honor_publisher_keys_and_trust_store() {
        let temp = tempfile::tempdir().unwrap();
        let key_a = temp.path().join("key-a.toml");
        let key_b = temp.path().join("key-b.toml");
        let trust_a = temp.path().join("trust-a.toml");
        let trust_b = temp.path().join("trust-b.toml");
        std::fs::write(&key_a, "k").unwrap();
        std::fs::write(&key_b, "k").unwrap();
        std::fs::write(&trust_a, "t").unwrap();
        std::fs::write(&trust_b, "t").unwrap();

        let saved = GroupSpec {
            name: "svc".into(),
            core: "/models/a".into(),
            serving: vec!["--verify-weights".into()],
            rank_zero: vec![],
            nodes: vec!["n0".into()],
            gpus: vec![],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: vec![key_a.canonicalize().unwrap()],
            trust_store: Some(absolute_path(&trust_a).unwrap()),
        };

        let matching = GroupSpec {
            publisher_keys: vec![key_a.clone()],
            trust_store: Some(trust_a.clone()),
            ..saved.clone()
        };
        assert!(specs_match_for_digest(&saved, &matching));
        let wrong_key = GroupSpec {
            publisher_keys: vec![key_b.clone()],
            trust_store: Some(trust_a.clone()),
            ..saved.clone()
        };
        assert!(!specs_match_for_digest(&saved, &wrong_key));
        let wrong_trust = GroupSpec {
            publisher_keys: vec![key_a.clone()],
            trust_store: Some(trust_b.clone()),
            ..saved.clone()
        };
        assert!(!specs_match_for_digest(&saved, &wrong_trust));

        let mut args = crate::cli::Run::orbit_defaults();
        args.serving.publisher_keys = vec![key_b];
        args.serving.trust_store = Some(trust_b);
        apply_spec_trust_options(&mut args, &saved);
        assert_eq!(args.serving.publisher_keys, saved.publisher_keys);
        assert_eq!(args.serving.trust_store, saved.trust_store);
    }

    #[test]
    fn phase2_fabric_check_listener_blocks_prepare_until_complete() {
        let temp = tempfile::tempdir().unwrap();
        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        let (node, _) = spawn_phase2_agent(temp.path(), "fc-hold", |agent| {
            agent.with_prepare_hooks("id-hold".into(), |_, _, _, _, _, _, _| {
                Ok((vec!["ok".into()], 0))
            })
        });
        controller.pair(&[node.address.clone()], None).unwrap();
        let paired = controller.orbit.node[0].clone();

        let token = hex(&random(32).unwrap());
        let (mut listen_session, _) = controller.node_session(&paired).unwrap();
        let resp: serde_json::Value = serde_json::from_slice(
            &listen_session
                .request(
                    frame::FABRIC_CHECK,
                    &json!({
                        "action": "listen",
                        "token": token,
                        "ips": ["127.0.0.1"],
                        "expected": {"127.0.0.1": 1},
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        let port = resp["listeners"]["127.0.0.1"].as_u64().unwrap() as u16;

        let prep_payload = json!({
            "action": "start",
            "rank": 0,
            "world": 1,
            "recipe": "owner/model",
            "rendezvous": null,
            "gpu": null,
            "export_options": [],
            "expected_source_identity": "id-hold",
            "token": token,
        });
        // While the background listener thread is waiting for its expected probe, PREPARE must be rejected.
        let (mut prep_session, _) = controller.node_session(&paired).unwrap();
        let busy = prep_session
            .request(frame::PREPARE, &prep_payload)
            .unwrap_err()
            .to_string();
        assert!(busy.contains("fabric check"), "{busy}");

        // Complete the 1 expected authenticated probe so the listener exits and releases its guard.
        let (mut probe_session, _) = controller.node_session(&paired).unwrap();
        let probe_resp: serde_json::Value = serde_json::from_slice(
            &probe_session
                .request(
                    frame::FABRIC_CHECK,
                    &json!({
                        "action": "probe",
                        "token": token,
                        "targets": [{
                            "from_rank": 0,
                            "to_rank": 0,
                            "from_node": "fc-hold",
                            "to_node": "fc-hold",
                            "local_device": "lo",
                            "local_ip": "127.0.0.1",
                            "remote_device": "lo",
                            "remote_ip": "127.0.0.1",
                            "remote_port": port,
                        }],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            probe_resp["results"][0]["ok"],
            serde_json::Value::Bool(true)
        );

        // Poll briefly for listener thread teardown and verify PREPARE is admitted again.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut admitted = false;
        while std::time::Instant::now() < deadline {
            let (mut s, _) = controller.node_session(&paired).unwrap();
            if s.request(frame::PREPARE, &prep_payload).is_ok() {
                admitted = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(
            admitted,
            "PREPARE was never admitted after FABRIC_CHECK listener completed"
        );
    }

    #[test]
    fn controller_push_recovery_bypasses_second_corrupt_same_envelope_entry() {
        use std::os::unix::fs::PermissionsExt;

        let zero = crate::orbit::agent::tests::real_agent_harness(56);
        let record = {
            let mut session = pair_accept_first(&zero);
            session.request(frame::STATUS, &json!({})).unwrap();
            crate::orbit::agent::tests::record(&zero.controller)
        };
        let (src_primary, publisher, envelope, _) =
            crate::orbit::agent::tests::build_signed_payload_core(
                zero.temp.path(),
                "dual-corrupt-tp2",
                &[2],
                0x81,
                25,
                Some("exp-dual-corrupt"),
            );

        // Install TWO canonical versions of the SAME envelope on `zero`, and corrupt weights in BOTH.
        let root = zero.agent.core_root().unwrap();
        let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
        let selections =
            crate::core_cache::select_deployments(&meta, std::slice::from_ref(&publisher), &[2])
                .unwrap();
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let mut installed = Vec::new();
        for ver in ["sm120-tp2-corrupt-a", "sm120-tp2-corrupt-b"] {
            let source = flare_helios::core::cache::CoreSource::open(
                &src_primary,
                std::slice::from_ref(&publisher),
                selections[0],
            )
            .unwrap();
            installed.push(root.install_core(source, &model_key, ver).unwrap());
        }
        // Corrupt both rank-0 and rank-1 weights in both installed versions.
        // Note: both versions share hardlinked blob inodes or distinct copies; replace each file
        // with a separate corrupted file so both entries are independently corrupt on disk.
        for entry in &installed {
            for rel in ["weights/tp2/rank-0.safetensors", "weights/tp2/rank-1.safetensors"] {
                let p = entry.directory().join(rel);
                let mut bad = fs::read(&p).unwrap();
                let last = bad.len() - 1;
                bad[last] ^= 0xFF;
                let _ = fs::remove_file(&p);
                fs::write(&p, &bad).unwrap();
                fs::set_permissions(&p, fs::Permissions::from_mode(0o444)).unwrap();
            }
        }

        let zero_node = Node {
            name: "zero".into(),
            fingerprint: zero.agent.key.public().fingerprint(),
            public_key: zero.agent.key.public().to_hex(),
            address: zero.address.clone(),
        };
        let orbit = Orbit {
            controllers: Some(record),
            node: vec![zero_node],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[56; 32]).unwrap(),
            orbit,
            zero.temp.path().join("orbit.toml"),
        );

        let profile = zero.temp.path().join("dual-corrupt-pub.json");
        fs::write(&profile, serde_json::to_vec(&vec![publisher.clone()]).unwrap()).unwrap();
        let make_args = || {
            use clap::Parser;
            let parsed = crate::cli::Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                &src_primary.display().to_string(),
                "--to",
                "zero",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // 1. Explicit rank-1 push recovers even though TWO corrupt same-envelope entries exist.
        controller
            .push(
                &src_primary.display().to_string(),
                &["zero".into()],
                Some(1),
                &mut make_args(),
                None,
            )
            .unwrap();
        let len = fs::metadata(&src_primary).unwrap().len();
        let recovered_r1 = zero
            .agent
            .resolve_orbit_entry_matching(&format!("exp-dual-corrupt-{len}-rank1"), Some(envelope))
            .unwrap()
            .expect("rank-1 push must recover cleanly despite two corrupt same-envelope entries");
        assert_eq!(
            fs::read(recovered_r1.directory().join("weights/tp2/rank-1.safetensors")).unwrap(),
            fs::read(src_primary.parent().unwrap().join("weights/tp2/rank-1.safetensors")).unwrap()
        );

        // 2. Complete push (rank 0) also recovers cleanly despite the two corrupt entries.
        controller
            .push(
                &src_primary.display().to_string(),
                &["zero".into()],
                Some(0),
                &mut make_args(),
                None,
            )
            .unwrap();
        let recovered_complete = zero
            .agent
            .resolve_orbit_entry_matching(&format!("exp-dual-corrupt-{len}"), Some(envelope))
            .unwrap()
            .expect("complete push must recover cleanly despite two corrupt same-envelope entries");
        assert_eq!(
            fs::read(recovered_complete.directory().join("weights/tp2/rank-0.safetensors")).unwrap(),
            fs::read(src_primary.parent().unwrap().join("weights/tp2/rank-0.safetensors")).unwrap()
        );
        drop(installed);
    }

    #[test]
    fn explicit_rank_push_stages_digest_named_packed_primary_sparsely_without_blob_pollution() {
        use clap::Parser;
        use sha2::{Digest, Sha256};

        let one = crate::orbit::agent::tests::real_agent_harness(57);
        let record = {
            crate::orbit::agent::tests::pair_accept_first(&one);
            crate::orbit::agent::tests::record(&one.controller)
        };
        let (src_primary, publisher, _env, _files) =
            crate::orbit::agent::tests::build_signed_payload_core(
                one.temp.path(),
                "digest-packed-tp2",
                &[2],
                0x79,
                26,
                Some("exp-digest-packed"),
            );
        let packed_tmp = one.temp.path().join("packed-tmp.safetensors");
        flare_helios::core::conversion::pack(src_primary.parent().unwrap(), &packed_tmp).unwrap();
        let packed_bytes = fs::read(&packed_tmp).unwrap();
        let packed_sha: String = Sha256::digest(&packed_bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let digest_dir = one.temp.path().join("digest-src");
        fs::create_dir_all(&digest_dir).unwrap();
        let digest_name = format!("{packed_sha}.safetensors");
        let digest_primary = digest_dir.join(&digest_name);
        fs::write(&digest_primary, &packed_bytes).unwrap();
        let meta = flare_helios::core::reader::Metadata::open(&digest_primary).unwrap();
        let envelope = flare_helios::core::protection::sha256(&meta.envelope);
        let primary_len = packed_bytes.len() as u64;

        let one_node = Node {
            name: "one".into(),
            fingerprint: one.agent.key.public().fingerprint(),
            public_key: one.agent.key.public().to_hex(),
            address: one.address.clone(),
        };
        let orbit = Orbit {
            controllers: Some(record),
            node: vec![one_node],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[57; 32]).unwrap(),
            orbit,
            one.temp.path().join("orbit.toml"),
        );
        let profile = one.temp.path().join("digest-packed-pub.json");
        fs::write(
            &profile,
            serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
        )
        .unwrap();
        let make_args = || {
            let parsed = crate::cli::Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                &digest_primary.display().to_string(),
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // 1. Controller-held explicit `--rank 1` push of a digest-named packed primary succeeds.
        controller
            .push(
                &digest_primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut make_args(),
                None,
            )
            .unwrap();
        let rank1_dir = format!("exp-digest-packed-{primary_len}-rank1");
        let peer_entry = one
            .agent
            .resolve_orbit_entry_matching(&rank1_dir, Some(envelope))
            .unwrap()
            .expect("digest-named packed primary must stage and verify sparsely for rank 1");
        let verified_r1 = flare_helios::runtime_core::VerifiedCore::open_tensor_parallel(
            &peer_entry.directory().join("model.safetensors"),
            std::slice::from_ref(&publisher),
            2,
            Some(1),
        )
        .unwrap();
        verified_r1
            .verify_stored_data()
            .expect("sparse rank-1 peer must verify cleanly");
        assert!(
            !one.agent
                .staging_root()
                .join("blobs")
                .join(&digest_name)
                .exists(),
            "sparse digest-named primary must NEVER be hardlinked into staging blobs/"
        );

        // 2. Non-primary content-addressed companion blobs STILL reject partial transfers.
        let blob_check = tempfile::tempdir().unwrap();
        let mut cursor = std::io::Cursor::new(&packed_bytes[..16]);
        let err = cache::store_core(
            blob_check.path(),
            &format!("dir/{digest_name}"),
            primary_len,
            &[(0, 16)],
            false,
            &mut cursor,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("content-addressed payloads must be transferred whole"),
            "non-primary digest-named companion must still require whole transfer, got: {err}"
        );
    }

    #[test]
    fn phase2_prepare_disconnect_kills_sigterm_trapping_descendant_and_releases_guard() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let checkout = temp.path().join("checkout");
        let venv_bin = checkout.join(".venv/bin");
        std::fs::create_dir_all(&venv_bin).unwrap();
        let descendant_pid_file = temp.path().join("descendant.pid");
        let python_stub = venv_bin.join("python");
        std::fs::write(&python_stub, "#!/bin/sh\necho id-kill\n").unwrap();
        std::fs::set_permissions(&python_stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let ignition_script = venv_bin.join("ignition");
        std::fs::write(
            &ignition_script,
            format!(
                "#!/bin/sh\n(trap '' TERM; sleep 60) &\necho $! > {}\necho READY\nwait\n",
                descendant_pid_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&ignition_script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        let (node, _) = spawn_phase2_agent(temp.path(), "prep-kill", |agent| {
            agent.with_preparation_checkout(Some(checkout.clone()))
        });
        controller.pair(&[node.address.clone()], None).unwrap();
        let paired = controller.orbit.node[0].clone();

        let prep_token = hex(&random(32).unwrap());
        let (mut session, _) = controller.node_session(&paired).unwrap();
        session
            .request(
                frame::PREPARE,
                &json!({
                    "action": "start",
                    "rank": 0,
                    "world": 1,
                    "recipe": "owner/model",
                    "rendezvous": null,
                    "gpu": null,
                    "export_options": [],
                    "expected_source_identity": "id-kill",
                    "token": prep_token,
                }),
            )
            .unwrap();
        loop {
            let (tag, body) = session.read_frame().unwrap();
            if tag == frame::LOG && body == b"READY" {
                break;
            }
        }
        let desc_pid: i32 = std::fs::read_to_string(&descendant_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(desc_pid > 0);
        drop(session);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
        let mut descendant_dead = false;
        while std::time::Instant::now() < deadline {
            let alive = unsafe { libc::kill(desc_pid, 0) == 0 };
            if !alive {
                descendant_dead = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            descendant_dead,
            "SIGTERM-trapping descendant pid {desc_pid} survived controller disconnect"
        );

        let token = hex(&random(32).unwrap());
        let mut guard_released = false;
        let guard_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < guard_deadline {
            let (mut s, _) = controller.node_session(&paired).unwrap();
            if s.request(
                frame::FABRIC_CHECK,
                &json!({
                    "action": "probe",
                    "token": token,
                    "targets": [],
                }),
            )
            .is_ok()
            {
                guard_released = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(
            guard_released,
            "exclusive prepare guard was not released after process group kill"
        );
    }

    #[test]
    fn explicit_rank_push_stages_digest_named_multi_tensor_companion_sparsely() {
        use clap::Parser;
        use flare_helios::core::{container, reader};
        use prost::Message as _;
        use sha2::{Digest, Sha256};
        use std::io::{Read, Seek, SeekFrom};

        let one = crate::orbit::agent::tests::real_agent_harness(58);
        let record = {
            crate::orbit::agent::tests::pair_accept_first(&one);
            crate::orbit::agent::tests::record(&one.controller)
        };
        let (src_primary, publisher, _env, _files) =
            crate::orbit::agent::tests::build_signed_payload_core(
                one.temp.path(),
                "digest-shared-comp-tp2",
                &[2],
                0x7B,
                27,
                Some("exp-digest-shared-comp"),
            );
        let core_dir = src_primary.parent().unwrap();
        let meta = reader::Metadata::open(&src_primary).unwrap();
        let w0_c =
            container::Container::open(&core_dir.join("weights/tp2/rank-0.safetensors")).unwrap();
        let w1_c =
            container::Container::open(&core_dir.join("weights/tp2/rank-1.safetensors")).unwrap();
        let s0 = w0_c
            .tensor(flare_helios::core::container::COMPANION_TENSOR)
            .unwrap();
        let s1 = w1_c
            .tensor(flare_helios::core::container::COMPANION_TENSOR)
            .unwrap();
        let mut r0_bytes = vec![0u8; s0.len() as usize];
        let mut r1_bytes = vec![0u8; s1.len() as usize];
        s0.read_at(0, &mut r0_bytes).unwrap();
        s1.read_at(0, &mut r1_bytes).unwrap();
        let r0_id = flare_helios::core::PayloadId::of(&r0_bytes);
        let r1_id = flare_helios::core::PayloadId::of(&r1_bytes);

        // Combine both rank weights into one shared external companion named by its whole-file SHA-256.
        let mut shared_buf = Vec::new();
        {
            let mut w = container::Writer::new(
                &mut shared_buf,
                flare_helios::core::container::PAYLOAD_FORMAT,
            )
            .unwrap();
            w.add(
                "rank0_w",
                r0_bytes.len() as u64,
                container::Source::Bytes(r0_bytes),
            )
            .unwrap();
            w.add(
                "rank1_w",
                r1_bytes.len() as u64,
                container::Source::Bytes(r1_bytes),
            )
            .unwrap();
            w.finish().unwrap();
        }
        let shared_sha: String = Sha256::digest(&shared_buf)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let shared_name = format!("{shared_sha}.safetensors");
        let shared_rel = format!("weights/tp2/{shared_name}");
        let shared_path = core_dir.join(&shared_rel);
        fs::write(&shared_path, &shared_buf).unwrap();
        fs::remove_file(core_dir.join("weights/tp2/rank-0.safetensors")).unwrap();
        fs::remove_file(core_dir.join("weights/tp2/rank-1.safetensors")).unwrap();

        let mut new_locations = meta.locations.clone();
        for loc in &mut new_locations.locations {
            if loc.payload_id == r0_id.as_bytes() {
                loc.file = shared_rel.clone();
                loc.tensor = "rank0_w".into();
            } else if loc.payload_id == r1_id.as_bytes() {
                loc.file = shared_rel.clone();
                loc.tensor = "rank1_w".into();
            }
        }
        let primary_c = meta.primary();
        let mut rebuilt_primary = Vec::new();
        {
            let mut w = container::Writer::new(
                &mut rebuilt_primary,
                flare_helios::core::container::PAYLOAD_FORMAT,
            )
            .unwrap();
            for name in primary_c.payload_names() {
                if name == reader::LOCATIONS {
                    let encoded = new_locations.encode_to_vec();
                    w.add(
                        name,
                        encoded.len() as u64,
                        container::Source::Bytes(encoded),
                    )
                    .unwrap();
                } else {
                    let slice = primary_c.tensor(name).unwrap();
                    let mut buf = vec![0u8; slice.len() as usize];
                    slice.read_at(0, &mut buf).unwrap();
                    w.add(name, buf.len() as u64, container::Source::Bytes(buf))
                        .unwrap();
                }
            }
            w.finish().unwrap();
        }
        fs::write(&src_primary, &rebuilt_primary).unwrap();
        let new_meta = reader::Metadata::open(&src_primary).unwrap();
        let envelope = flare_helios::core::protection::sha256(&new_meta.envelope);
        let primary_len = rebuilt_primary.len() as u64;

        let one_node = Node {
            name: "one".into(),
            fingerprint: one.agent.key.public().fingerprint(),
            public_key: one.agent.key.public().to_hex(),
            address: one.address.clone(),
        };
        let orbit = Orbit {
            controllers: Some(record),
            node: vec![one_node],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let controller = Controller::new(
            Key::from_seed(&[58; 32]).unwrap(),
            orbit,
            one.temp.path().join("orbit.toml"),
        );
        let profile = one.temp.path().join("digest-shared-comp-pub.json");
        fs::write(
            &profile,
            serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
        )
        .unwrap();
        let make_args = || {
            let parsed = crate::cli::Cli::try_parse_from([
                "flare",
                "orbit",
                "push",
                &src_primary.display().to_string(),
                "--to",
                "one",
                "--publisher-keys",
                &profile.display().to_string(),
                "--dangerously-approve-key",
                &publisher.fingerprint(),
                "--dangerously-accept-publisher",
                &publisher.namespace,
            ])
            .unwrap();
            let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
                command: crate::cli::OrbitCommand::Push(push_args),
                ..
            }) = parsed.command
            else {
                panic!("expected orbit push command");
            };
            push_args.run_args()
        };

        // Explicit `--rank 1` push transfers and publishes the digest-named shared companion
        // sparsely, leaving rank 0's tensor extent as zeros and keeping blobs/ unpolluted.
        controller
            .push(
                &src_primary.display().to_string(),
                &["one".into()],
                Some(1),
                &mut make_args(),
                None,
            )
            .unwrap();
        let rank1_dir = format!("exp-digest-shared-comp-{primary_len}-rank1");
        let peer_entry = one
            .agent
            .resolve_orbit_entry_matching(&rank1_dir, Some(envelope))
            .unwrap()
            .expect("peer rank-1 entry published with sparse digest-named shared companion");
        let verified_r1 = flare_helios::runtime_core::VerifiedCore::open_tensor_parallel(
            &peer_entry.directory().join("model.safetensors"),
            std::slice::from_ref(&publisher),
            2,
            Some(1),
        )
        .unwrap();
        verified_r1
            .verify_stored_data()
            .expect("peer rank-1 must verify cleanly over sparse shared companion");
        assert!(
            !one.agent
                .staging_root()
                .join("blobs")
                .join(&shared_name)
                .exists(),
            "sparse digest-named shared companion must never enter staging blobs/"
        );
        let src_shared_c = container::Container::open(&shared_path).unwrap();
        let r0_slice = src_shared_c.tensor("rank0_w").unwrap();
        let mut peer_r0_bytes = vec![0xFFu8; r0_slice.len() as usize];
        let mut peer_shared_f = fs::File::open(peer_entry.directory().join(&shared_rel)).unwrap();
        peer_shared_f
            .seek(SeekFrom::Start(r0_slice.offset()))
            .unwrap();
        peer_shared_f.read_exact(&mut peer_r0_bytes).unwrap();
        assert!(
            peer_r0_bytes.iter().all(|&b| b == 0),
            "rank 0 sibling tensor must remain sparse zeros on peer"
        );
    }

    #[test]
    fn mixed_version_v7_receiver_negotiates_sparse_digest_transfer() {
        use super::super::PROTOCOL_VERSION;
        use super::super::agent::{Hello, exchange_hello};
        use clap::Parser;
        use flare_helios::core::{container, reader};
        use prost::Message as _;
        use sha2::{Digest, Sha256};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let temp = tempfile::tempdir().unwrap();
        let controller_key = Key::from_seed(&[95; 32]).unwrap();
        let agent_key = Key::from_seed(&[96; 32]).unwrap();

        // Build a TP2 core with a digest-named multi-tensor shared companion so rank 1 needs
        // a sparse slice of a content-addressed filename.
        let (src_primary, publisher, _env, _files) =
            crate::orbit::agent::tests::build_signed_payload_core(
                temp.path(),
                "sf5-mixed-v7",
                &[2],
                0x7C,
                28,
                Some("exp-sf5-mixed"),
            );
        let core_dir = src_primary.parent().unwrap();
        let meta = reader::Metadata::open(&src_primary).unwrap();
        let w0_c =
            container::Container::open(&core_dir.join("weights/tp2/rank-0.safetensors")).unwrap();
        let w1_c =
            container::Container::open(&core_dir.join("weights/tp2/rank-1.safetensors")).unwrap();
        let s0 = w0_c
            .tensor(flare_helios::core::container::COMPANION_TENSOR)
            .unwrap();
        let s1 = w1_c
            .tensor(flare_helios::core::container::COMPANION_TENSOR)
            .unwrap();
        let mut r0_bytes = vec![0u8; s0.len() as usize];
        let mut r1_bytes = vec![0u8; s1.len() as usize];
        s0.read_at(0, &mut r0_bytes).unwrap();
        s1.read_at(0, &mut r1_bytes).unwrap();
        let r0_id = flare_helios::core::PayloadId::of(&r0_bytes);
        let r1_id = flare_helios::core::PayloadId::of(&r1_bytes);

        let mut shared_buf = Vec::new();
        {
            let mut w = container::Writer::new(
                &mut shared_buf,
                flare_helios::core::container::PAYLOAD_FORMAT,
            )
            .unwrap();
            w.add(
                "rank0_w",
                r0_bytes.len() as u64,
                container::Source::Bytes(r0_bytes),
            )
            .unwrap();
            w.add(
                "rank1_w",
                r1_bytes.len() as u64,
                container::Source::Bytes(r1_bytes),
            )
            .unwrap();
            w.finish().unwrap();
        }
        let shared_sha: String = Sha256::digest(&shared_buf)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let shared_rel = format!("weights/tp2/{shared_sha}.safetensors");
        assert!(
            cache::is_content_addressed_name(&shared_rel),
            "test companion {shared_rel} must be digest-named"
        );
        fs::write(core_dir.join(&shared_rel), &shared_buf).unwrap();
        fs::remove_file(core_dir.join("weights/tp2/rank-0.safetensors")).unwrap();
        fs::remove_file(core_dir.join("weights/tp2/rank-1.safetensors")).unwrap();

        let mut new_locations = meta.locations.clone();
        for loc in &mut new_locations.locations {
            if loc.payload_id == r0_id.as_bytes() {
                loc.file = shared_rel.clone();
                loc.tensor = "rank0_w".into();
            } else if loc.payload_id == r1_id.as_bytes() {
                loc.file = shared_rel.clone();
                loc.tensor = "rank1_w".into();
            }
        }
        let primary_c = meta.primary();
        let mut rebuilt_primary = Vec::new();
        {
            let mut w = container::Writer::new(
                &mut rebuilt_primary,
                flare_helios::core::container::PAYLOAD_FORMAT,
            )
            .unwrap();
            for name in primary_c.payload_names() {
                if name == reader::LOCATIONS {
                    let encoded = new_locations.encode_to_vec();
                    w.add(
                        name,
                        encoded.len() as u64,
                        container::Source::Bytes(encoded),
                    )
                    .unwrap();
                } else {
                    let slice = primary_c.tensor(name).unwrap();
                    let mut buf = vec![0u8; slice.len() as usize];
                    slice.read_at(0, &mut buf).unwrap();
                    w.add(name, buf.len() as u64, container::Source::Bytes(buf))
                        .unwrap();
                }
            }
            w.finish().unwrap();
        }
        fs::write(&src_primary, &rebuilt_primary).unwrap();
        let profile = temp.path().join("publisher.json");
        fs::write(&profile, serde_json::to_vec(&vec![&publisher]).unwrap()).unwrap();

        // Spawn a pre-sparse protocol-7 stub agent (`sparse_transfer: false`).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let put_frames = std::sync::Arc::new(AtomicUsize::new(0));
        let put_frames_bg = std::sync::Arc::clone(&put_frames);
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_bg = std::sync::Arc::clone(&stop);
        let server = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                let Ok((stream, _)) = listener.accept() else {
                    thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let key = Key::from_seed(&[96; 32]).unwrap();
                let puts = std::sync::Arc::clone(&put_frames_bg);
                workers.push(thread::spawn(move || {
                    let Ok(mut session) = Session::accept(stream, &key) else {
                        return;
                    };
                    let hello = Hello {
                        version: PROTOCOL_VERSION,
                        kind: "node".into(),
                        name: "legacy-v7".into(),
                        public_key: key.public().to_hex(),
                        controllers_revision: 1,
                        free_bytes: 1 << 40,
                        executable: Some("/bin/true".into()),
                        download_progress: true,
                        roce_hairpin: false,
                        sleep: false,
                        sparse_transfer: false,
                    };
                    if exchange_hello(&mut session, &hello).is_err() {
                        return;
                    }
                    while let Ok((tag, len)) = session.read_header() {
                        if tag == frame::PUT {
                            puts.fetch_add(1, Ordering::SeqCst);
                        }
                        let mut sink = vec![0u8; len.min(4096) as usize];
                        let _ = session.body().read(&mut sink);
                        break;
                    }
                }));
            }
            for w in workers {
                let _ = w.join();
            }
        });

        let mut orbit = Orbit::default();
        orbit.upsert(Node {
            name: "legacy-v7".into(),
            address: addr,
            public_key: agent_key.public().to_hex(),
            fingerprint: agent_key.public().fingerprint(),
        });
        let controller = Controller::new(controller_key, orbit, temp.path().join("orbit.toml"));
        let parsed = crate::cli::Cli::try_parse_from([
            "flare",
            "orbit",
            "push",
            &src_primary.display().to_string(),
            "--to",
            "legacy-v7",
            "--publisher-keys",
            &profile.display().to_string(),
            "--dangerously-approve-key",
            &publisher.fingerprint(),
            "--dangerously-accept-publisher",
            &publisher.namespace,
        ])
        .unwrap();
        let crate::cli::Command::Orbit(crate::cli::OrbitArgs {
            command: crate::cli::OrbitCommand::Push(push_args),
            ..
        }) = parsed.command
        else {
            panic!("expected orbit push command");
        };

        // 1. Explicit --rank 1 against a pre-sparse v7 agent fails on Hello negotiation with a
        // clear upgrade error before sending any PUT frame.
        let err = controller
            .push(
                &src_primary.display().to_string(),
                &["legacy-v7".into()],
                Some(1),
                &mut push_args.run_args(),
                None,
            )
            .expect_err("explicit --rank push with sparse digest companion must fail on legacy v7 agent");
        assert!(
            err.to_string().contains("sparse rank transfers"),
            "expected upgrade error mentioning sparse rank transfers, got: {err}"
        );
        assert_eq!(
            put_frames.load(Ordering::SeqCst),
            0,
            "controller must fail on Hello negotiation before sending any PUT frame"
        );
        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();

        // 2. Verify whole-file fallback helper widens digest-named sparse files for pre-sparse v7
        // receivers, preserves non-digest sparse files, and normalizes adjacent full coverage.
        let shared_len = fs::metadata(core_dir.join(&shared_rel)).unwrap().len();
        let half = shared_len / 2;
        let mut peer_files = vec![
            RankFile {
                name: shared_rel.clone(),
                size: shared_len,
                ranges: vec![(0, 64)],
            },
            RankFile {
                name: "weights/tp2/named.safetensors".into(),
                size: 4096,
                ranges: vec![(0, 128)],
            },
            RankFile {
                name: shared_rel.clone(),
                size: shared_len,
                ranges: vec![(0, half), (half, shared_len - half)],
            },
        ];
        widen_sparse_digest_files_for_legacy_v7(&mut peer_files);
        assert_eq!(peer_files[0].ranges, vec![(0, shared_len)]);
        assert_eq!(peer_files[1].ranges, vec![(0, 128)]);
        assert_eq!(peer_files[2].ranges, vec![(0, shared_len)]);

        // 3. Verify Should Fix 4: grouped canonical companion lookup opens each unique companion
        // file exactly once even when multiple located tensors share one companion container.
        let canon_node = crate::orbit::agent::tests::real_agent_harness(59);
        let root = canon_node.agent.core_root().unwrap();
        let new_meta = reader::Metadata::open(&src_primary).unwrap();
        let new_env = flare_helios::core::protection::sha256(&new_meta.envelope);
        let external_locations = new_meta
            .locations
            .locations
            .iter()
            .filter(|loc| !loc.file.is_empty())
            .count();
        let unique_companions: std::collections::BTreeSet<&str> = new_meta
            .locations
            .locations
            .iter()
            .filter(|loc| !loc.file.is_empty())
            .map(|loc| loc.file.as_str())
            .collect();
        assert!(
            external_locations > unique_companions.len(),
            "shared companion core must have more external tensor locations ({external_locations}) than unique companion files ({})",
            unique_companions.len()
        );
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let staging_shared = root.stage_named(&model_key, "shared-comp-v1").unwrap();
        let mut stack = vec![(core_dir.to_path_buf(), PathBuf::new())];
        while let Some((src, rel)) = stack.pop() {
            for item in fs::read_dir(&src).unwrap() {
                let item = item.unwrap();
                let next = rel.join(item.file_name());
                if item.file_type().unwrap().is_dir() {
                    stack.push((item.path(), next));
                } else {
                    let dst = if item.path() == src_primary {
                        staging_shared.directory().join("model.safetensors")
                    } else {
                        staging_shared.directory().join(&next)
                    };
                    if let Some(parent) = dst.parent() {
                        fs::create_dir_all(parent).unwrap();
                    }
                    fs::copy(item.path(), &dst).unwrap();
                }
            }
        }
        let installed = staging_shared.commit().unwrap();
        root.publish_entry(&installed).unwrap();
        let dir_label = format!("exp-sf5-mixed-{}", rebuilt_primary.len());
        let opens_before =
            super::super::agent::CANONICAL_COMPANION_OPENS.with(|c| c.get());
        let found = canon_node
            .agent
            .find_complete_entry_by_envelope(&dir_label, new_env, Some(2), None)
            .unwrap()
            .expect("grouped canonical lookup must find installed multi-tensor companion core");
        let opens_after =
            super::super::agent::CANONICAL_COMPANION_OPENS.with(|c| c.get());
        assert_eq!(found.id(), installed.id());
        assert_eq!(
            opens_after - opens_before,
            unique_companions.len(),
            "grouped canonical lookup must open each unique companion once, not once per tensor location"
        );
    }

    #[test]
    fn rank_zero_sleep_projects_to_running_peer_ranks_only() {
        let make_group = |id: &str, rank: usize, running: bool, sleeping: bool, level: Option<u8>| {
            GroupStatus {
                id: id.into(),
                name: id.into(),
                rank,
                gpus: vec!["GPU-0".into()],
                running,
                sleeping,
                sleep_level: level,
                exit: (!running).then_some(0),
                uptime_seconds: 10,
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
            }
        };
        let make_node = |groups: Vec<GroupStatus>| NodeStatus {
            fingerprint: "fp".into(),
            free_bytes: 0,
            controllers_revision: 1,
            group: None,
            groups,
            gpus: Vec::new(),
            gpus_error: None,
            cores: Vec::new(),
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        let r0_sleeping = make_group("grp-mh", 0, true, true, Some(2));
        let r1_running = make_group("grp-mh", 1, true, false, None);
        let r1_exited = make_group("grp-mh", 1, false, false, None);
        let r0_exited = make_group("grp-exited", 0, false, true, Some(1));
        let r1_for_exited = make_group("grp-exited", 1, true, false, None);
        let awake_solo = make_group("grp-awake", 0, true, false, None);

        let statuses = vec![
            Ok(make_node(vec![
                r0_sleeping.clone(),
                r0_exited,
                awake_solo.clone(),
            ])),
            Ok(make_node(vec![
                r1_running.clone(),
                r1_exited.clone(),
                r1_for_exited.clone(),
            ])),
            Err(Failure::from("unreachable")),
        ];
        let map = rank_zero_sleep(&statuses);
        assert_eq!(map.get("grp-mh"), Some(&Some(2)));
        assert!(!map.contains_key("grp-exited"));
        assert!(!map.contains_key("grp-awake"));

        assert_eq!(effective_sleep_state(&r0_sleeping, &map), (true, Some(2)));
        assert_eq!(effective_sleep_state(&r1_running, &map), (true, Some(2)));
        assert_eq!(effective_sleep_state(&r1_exited, &map), (false, None));
        assert_eq!(effective_sleep_state(&r1_for_exited, &map), (false, None));
        assert_eq!(effective_sleep_state(&awake_solo, &map), (false, None));
    }

    #[test]
    fn phase2_apply_aborts_before_stop_on_invalid_spec_or_unmanaged_name_collision() {
        let temp = tempfile::tempdir().unwrap();
        let (node, agent) = spawn_phase2_agent(temp.path(), "guard-node", |a| a);
        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        controller.pair(&[node.address.clone()], None).unwrap();

        let original = agent.spawn_test_group(
            "g-orig-1",
            "svc",
            0,
            vec!["GPU-0".to_owned()],
            Some("old-digest".to_owned()),
            Some(controller.key.public().to_hex()),
        );

        // Replacement spec has invalid --tensor-parallel: apply MUST abort BEFORE stopping `svc`.
        controller.orbit.save_group(GroupSpec {
            name: "svc".into(),
            core: "/nonexistent/core".into(),
            serving: vec!["--tensor-parallel=notanint".into()],
            rank_zero: vec![],
            nodes: vec!["guard-node".into()],
            gpus: vec![],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: vec![],
            trust_store: None,
        });
        controller.save().unwrap();
        let err = controller
            .apply(false, &crate::cli::Run::orbit_defaults())
            .unwrap_err()
            .to_string();
        assert!(err.contains("--tensor-parallel") && err.contains("notanint"), "{err}");
        assert!(
            original.running(),
            "original running group must remain alive when replacement preview fails"
        );

        // Missing spec.executable also aborts BEFORE stopping `svc`.
        controller.orbit.save_group(GroupSpec {
            name: "svc".into(),
            core: "/nonexistent/core".into(),
            serving: vec![],
            rank_zero: vec![],
            nodes: vec!["guard-node".into()],
            gpus: vec![],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: Some(temp.path().join("missing-flare-binary")),
            publisher_keys: vec![],
            trust_store: None,
        });
        controller.save().unwrap();
        let err2 = controller
            .apply(false, &crate::cli::Run::orbit_defaults())
            .unwrap_err()
            .to_string();
        assert!(
            err2.contains("missing-flare-binary"),
            "expected missing-executable error before core resolution, got: {err2}"
        );
        assert!(
            original.running(),
            "original running group must remain alive when spec.executable is missing"
        );

        // An unmanaged ad-hoc group sharing a saved spec name must abort as a conflict, NOT stop!
        let adhoc = agent.spawn_test_group("g-adhoc-col", "adhoc-collide", 0, vec![], None, None);
        controller.orbit.group.clear();
        controller.orbit.save_group(GroupSpec {
            name: "adhoc-collide".into(),
            core: "/nonexistent/core".into(),
            serving: vec![],
            rank_zero: vec![],
            nodes: vec!["guard-node".into()],
            gpus: vec![],
            roce_ring: false,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: None,
            publisher_keys: vec![],
            trust_store: None,
        });
        controller.save().unwrap();
        let err3 = controller
            .apply(false, &crate::cli::Run::orbit_defaults())
            .unwrap_err()
            .to_string();
        assert!(err3.contains("unmanaged ad-hoc group"), "{err3}");
        assert!(
            adhoc.running(),
            "unmanaged colliding group must NOT be stopped by apply"
        );
        // Clean up test groups before tempdir teardown.
        let paired = controller.orbit.node[0].clone();
        let _ = controller.stop_group("g-orig-1", &[(0, paired.clone())]);
        let _ = controller.stop_group("g-adhoc-col", &[(0, paired)]);
    }

    #[test]
    fn phase2_prepare_exits_cleanly_when_descendant_spams_logs_after_leader_exit() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let checkout = temp.path().join("checkout");
        let venv_bin = checkout.join(".venv/bin");
        std::fs::create_dir_all(&venv_bin).unwrap();
        let python_stub = venv_bin.join("python");
        std::fs::write(&python_stub, "#!/bin/sh\necho id-spam\n").unwrap();
        std::fs::set_permissions(&python_stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Leader spawns a continuously logging descendant then exits immediately with status 0.
        let ignition_script = venv_bin.join("ignition");
        std::fs::write(
            &ignition_script,
            "#!/bin/sh\n(trap '' TERM; while true; do echo spam; sleep 0.01; done) &\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&ignition_script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        let (node, _) = spawn_phase2_agent(temp.path(), "prep-spam", |agent| {
            agent.with_preparation_checkout(Some(checkout.clone()))
        });
        controller.pair(&[node.address.clone()], None).unwrap();
        let paired = controller.orbit.node[0].clone();

        let prep_token = hex(&random(32).unwrap());
        let (mut session, _) = controller.node_session(&paired).unwrap();
        session
            .request(
                frame::PREPARE,
                &json!({
                    "action": "start",
                    "rank": 0,
                    "world": 1,
                    "recipe": "owner/model",
                    "rendezvous": null,
                    "gpu": null,
                    "export_options": [],
                    "expected_source_identity": "id-spam",
                    "token": prep_token,
                }),
            )
            .unwrap();
        session
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut exit_code = None;
        for _ in 0..500 {
            match session.read_frame().unwrap() {
                (frame::LOG, _) => {}
                (frame::EXIT, code) => {
                    exit_code = Some(i32::from_le_bytes(code.try_into().unwrap()));
                    break;
                }
                (tag, body) => panic!("unexpected frame {tag}: {}", String::from_utf8_lossy(&body)),
            }
        }
        assert_eq!(
            exit_code,
            Some(0),
            "PREPARE did not terminate logging descendant and send EXIT"
        );
    }

    #[test]
    fn phase2_prepare_bounds_drain_and_releases_guard_when_setsid_descendant_holds_stdout() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let checkout = temp.path().join("checkout");
        let venv_bin = checkout.join(".venv/bin");
        std::fs::create_dir_all(&venv_bin).unwrap();
        let python_stub = venv_bin.join("python");
        std::fs::write(&python_stub, "#!/bin/sh\necho id-setsid\n").unwrap();
        std::fs::set_permissions(&python_stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        let setsid_pid_file = temp.path().join("setsid.pid");
        let ignition_script = venv_bin.join("ignition");
        std::fs::write(
            &ignition_script,
            format!(
                "#!/bin/sh\nsetsid sh -c 'echo $$ > {}; exec sleep 30' &\necho LEADER_DONE\nexit 0\n",
                setsid_pid_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&ignition_script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        let (node, agent) = spawn_phase2_agent(temp.path(), "prep-setsid", |agent| {
            agent.with_preparation_checkout(Some(checkout.clone()))
        });
        controller.pair(&[node.address.clone()], None).unwrap();
        let paired = controller.orbit.node[0].clone();

        let prep_token = hex(&random(32).unwrap());
        let (mut session, _) = controller.node_session(&paired).unwrap();
        let started = std::time::Instant::now();
        session
            .request(
                frame::PREPARE,
                &json!({
                    "action": "start",
                    "rank": 0,
                    "world": 1,
                    "recipe": "owner/model",
                    "rendezvous": null,
                    "gpu": null,
                    "export_options": [],
                    "expected_source_identity": "id-setsid",
                    "token": prep_token,
                }),
            )
            .unwrap();
        session
            .set_read_timeout(Some(std::time::Duration::from_secs(4)))
            .unwrap();
        let mut saw_exit = None;
        for _ in 0..100 {
            match session.read_frame().unwrap() {
                (frame::LOG, _) => {}
                (frame::EXIT, code) => {
                    saw_exit = Some(i32::from_le_bytes(code.try_into().unwrap()));
                    break;
                }
                (tag, body) => panic!("unexpected frame {tag}: {}", String::from_utf8_lossy(&body)),
            }
        }
        let exit_elapsed = started.elapsed();
        assert_eq!(saw_exit, Some(0));
        assert!(
            exit_elapsed < std::time::Duration::from_secs(3),
            "PREPARE EXIT waited too long ({exit_elapsed:?}) for 30s setsid descendant"
        );
        let setsid_pid: i32 = std::fs::read_to_string(&setsid_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // Verify the 30s setsid descendant is STILL alive when EXIT arrived and guard released.
        assert_eq!(
            unsafe { libc::kill(setsid_pid, 0) },
            0,
            "setsid descendant should still be running to prove bounded drain"
        );
        // Ephemeral token file must already be unlinked BEFORE EXIT arrived.
        let prep_dir = agent.dir.root.join("prepare");
        let leftovers: Vec<_> = std::fs::read_dir(&prep_dir)
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert!(leftovers.is_empty(), "token file leaked: {leftovers:?}");
        // Exclusive guard must release promptly while the 30s setsid child is still alive.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut admitted = false;
        while std::time::Instant::now() < deadline {
            let (mut s, _) = controller.node_session(&paired).unwrap();
            if s.request(
                frame::FABRIC_CHECK,
                &json!({
                    "action": "probe",
                    "token": hex(&random(32).unwrap()),
                    "targets": [],
                }),
            )
            .is_ok()
            {
                admitted = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        unsafe {
            libc::kill(setsid_pid, libc::SIGKILL);
        }
        assert!(
            admitted,
            "exclusive guard stayed wedged by setsid descendant"
        );
    }

    #[test]
    fn phase2_prepare_identity_kills_background_child_holding_stdout_without_wedging() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let checkout = temp.path().join("checkout");
        let venv_bin = checkout.join(".venv/bin");
        std::fs::create_dir_all(&venv_bin).unwrap();
        let python_stub = venv_bin.join("python");
        std::fs::write(
            &python_stub,
            "#!/bin/sh\n(trap '' TERM; sleep 30) &\necho id-bg-clean\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&python_stub, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        let (node, _) = spawn_phase2_agent(temp.path(), "prep-id-bg", |agent| {
            agent.with_preparation_checkout(Some(checkout.clone()))
        });
        controller.pair(&[node.address.clone()], None).unwrap();
        let paired = controller.orbit.node[0].clone();

        let started = std::time::Instant::now();
        let (mut session, _) = controller.node_session(&paired).unwrap();
        let resp: serde_json::Value = serde_json::from_slice(
            &session
                .request(frame::PREPARE, &json!({"action": "identity"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(resp["source_identity"], "id-bg-clean");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "identity query stalled on background child holding stdout ({:?})",
            started.elapsed()
        );
    }

    #[test]
    fn phase2_prepare_cancels_waiting_sibling_when_peer_exits_nonzero_after_ack() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let ck0 = temp.path().join("ck0");
        let ck1 = temp.path().join("ck1");
        std::fs::create_dir_all(ck0.join(".venv/bin")).unwrap();
        std::fs::create_dir_all(ck1.join(".venv/bin")).unwrap();
        for ck in [&ck0, &ck1] {
            let py = ck.join(".venv/bin/python");
            std::fs::write(&py, "#!/bin/sh\necho id-cancel-2n\n").unwrap();
            std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let ign0 = ck0.join(".venv/bin/ignition");
        std::fs::write(&ign0, "#!/bin/sh\necho RANK0_FAIL\nexit 2\n").unwrap();
        std::fs::set_permissions(&ign0, std::fs::Permissions::from_mode(0o755)).unwrap();
        let r1_pid_file = temp.path().join("rank1.pid");
        let ign1 = ck1.join(".venv/bin/ignition");
        std::fs::write(
            &ign1,
            format!("#!/bin/sh\necho $$ > {}\nsleep 60\n", r1_pid_file.display()),
        )
        .unwrap();
        std::fs::set_permissions(&ign1, std::fs::Permissions::from_mode(0o755)).unwrap();

        let (n0, _) = spawn_phase2_agent(temp.path(), "prep-c0", |a| {
            a.with_preparation_checkout(Some(ck0.clone()))
        });
        let (n1, _) = spawn_phase2_agent(temp.path(), "prep-c1", |a| {
            a.with_preparation_checkout(Some(ck1.clone()))
        });
        let mut controller = Controller::new(
            Key::generate().unwrap(),
            Orbit::default(),
            temp.path().join("orbit.toml"),
        );
        controller
            .pair(&[n0.address.clone(), n1.address.clone()], None)
            .unwrap();
        controller.orbit.cluster.insert(
            "two".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["prep-c0".into(), "prep-c1".into()],
            },
        );
        controller.save().unwrap();

        let started = std::time::Instant::now();
        let err = controller
            .prepare("owner/model", Some("two"), None, 29510, &[])
            .unwrap_err()
            .to_string();
        assert!(err.contains("exited with 2"), "{err}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(4),
            "prepare did not cancel waiting rank 1 promptly ({:?})",
            started.elapsed()
        );
        let paired1 = controller.orbit.node[1].clone();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut admitted = false;
        while std::time::Instant::now() < deadline {
            let (mut s, _) = controller.node_session(&paired1).unwrap();
            if s.request(
                frame::FABRIC_CHECK,
                &json!({
                    "action": "probe",
                    "token": hex(&random(32).unwrap()),
                    "targets": [],
                }),
            )
            .is_ok()
            {
                admitted = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert!(
            admitted,
            "rank 1 exclusive guard was not released after sibling cancellation"
        );
    }

    #[test]
    fn saved_rank_argv_round_trips_kv_and_roce_overrides() {
        use clap::{CommandFactory, FromArgMatches, Parser};
        use crate::cli::{Cli, Command, OrbitCommand};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("orbit.toml");
        let parse = |extra: &[&str]| {
            let matches = Cli::command().try_get_matches_from(
                ["flare", "orbit", "run", "--name", "svc"].into_iter().chain(extra.iter().copied())
            ).unwrap();
            let Command::Orbit(cmd) = Cli::from_arg_matches(&matches).unwrap().command else { panic!() };
            let OrbitCommand::Run(run) = cmd.command else { panic!() };
            let words = run.rank_options(matches.subcommand_matches("orbit").unwrap().subcommand_matches("run").unwrap());
            (run.run_args(), words)
        };
        for (topology, relay, saved_kv) in [("--roce-ring", "--roce-proxy", "ram"),
            ("--roce-chain", "--roce-hairpin", "512k")] {
            let (run, mut words) = parse(&["--persistent", topology, relay, "--kv-cache-extend", saved_kv]);
            // Hand-edited legacy words must not override the structured grant fields.
            words.extend(["--roce-ring", "--roce-chain", "--roce-proxy", "--roce-hairpin"].map(str::to_owned));
            let mut orbit = Orbit::default();
            orbit.save_group(GroupSpec { name: "svc".into(), core: "core".into(), serving: words,
                roce_ring: run.roce_ring, roce_chain: run.roce_chain, roce_hairpin: !run.roce_proxy,
                ..Default::default() });
            orbit.save(&path).unwrap();
            let orbit = Orbit::load(&path).unwrap();
            let spec = orbit.group("svc").unwrap();
            for (flags, ring, proxy, kv) in [
                (&[][..], run.roce_ring, run.roce_proxy, saved_kv),
                (&["--roce-ring", "--kv-cache-extend=off"][..], true, false, "off"),
                (&["--roce-chain", "--roce-proxy", "--kv-cache-extend=2M"][..], false, true, "2M"),
                (&["--roce-hairpin"][..], run.roce_ring, false, saved_kv),
                (&["--roce-proxy"][..], run.roce_ring, true, saved_kv),
            ] {
                let (mut args, words) = parse(flags);
                let serving = group_serving(Some(spec), &words);
                merge_launch_serving_into_run_args(&mut args, &serving).unwrap();
                assert_eq!(args.load_options().kv_cache_extend, kv.parse().unwrap());
                let (r, c, p) = group_shape(Some(spec), args.roce_ring, args.roce_chain, args.roce_proxy, args.roce_hairpin).unwrap();
                let mut command = std::process::Command::new("flare");
                command.args(["run", "core"]).args(&serving);
                super::super::agent::append_rank_shape(&mut command, r, c, !p);
                let Command::Run(rank) = Cli::try_parse_from(std::iter::once(command.get_program()).chain(command.get_args())).unwrap().command else { panic!() };
                assert_eq!((rank.roce_ring, rank.roce_chain, rank.roce_proxy, rank.roce_hairpin), (ring, !ring, proxy, !proxy));
                assert_eq!(rank.load_options().kv_cache_extend, args.load_options().kv_cache_extend);
            }
        }
    }
    #[test]
    fn merged_group_serving_applies_limits_and_preserves_cli_overrides() {
        let spec = GroupSpec { serving: vec![
            "--memory-limit=40G".to_owned(),
            "--pool-vram=512M".to_owned(),
            "--pool-ram=64G".to_owned(),
            "--max-concurrency".to_owned(),
            "8".to_owned(),
            "--verify-weights".to_owned(),
        ], ..Default::default() };
        let mut defaults = crate::cli::Run::orbit_defaults();
        merge_launch_serving_into_run_args(&mut defaults, &group_serving(Some(&spec), &[])).unwrap();
        let opts = defaults.load_options();
        assert_eq!(opts.memory_limit, Some(MemoryLimit::Bytes(40 << 30)));
        assert_eq!(
            opts.pool_vram_limit,
            Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(512 << 20)))
        );
        assert_eq!(
            opts.pool_ram_limit,
            Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(64 << 30)))
        );
        assert_eq!(opts.max_concurrency, Some(8));
        assert!(defaults.serving.verify_weights);

        // Caller-supplied CLI override wins over saved group option.
        let mut overridden = crate::cli::Run::orbit_defaults();
        let words = group_serving(Some(&spec), &["--memory-limit=80G".into()]);
        merge_launch_serving_into_run_args(&mut overridden, &words).unwrap();
        assert_eq!(
            overridden.load_options().memory_limit,
            Some(MemoryLimit::Bytes(80 << 30))
        );
        assert_eq!(
            overridden.load_options().pool_ram_limit,
            Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(64 << 30)))
        );
    }

    #[test]
    fn reserved_host_bytes_matches_runtime_pool_budget_across_sequential_placements() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let bounce = 512 * MIB;

        let make_rank = |rank: u32| runtime_core::RankMemoryProfile {
            rank,
            fixed_device_bytes: 8 * GIB,
            fixed_mapped_host_bytes: 2 * GIB,
            uses_tma: false,
            device_pools: vec![runtime_core::DevicePoolBounds {
                min_bytes: 256 * MIB,
                max_bytes: 16 * GIB,
                alignment: 2 * MIB,
            }],
            kv_planes: vec![runtime_core::KvPlaneBounds {
                name: "kv_cache".into(),
                unit_bytes: 64 * 1024,
                alignment: 2 * MIB,
                maximum: 65536,
                pin_in_device: false,
            }],
            state_row_name: "state".into(),
            state_row_unit_bytes: 4 * MIB,
            state_row_alignment: 2 * MIB,
            state_row_maximum: 256,
            codec_fields: vec![],
            async_channels: vec![(4096, 64 * GIB)],
            has_external_extents: true,
            engram: Default::default(),
        };
        let cap_tp2 = runtime_core::DeploymentCapabilities {
            index: 0,
            deployment_id: "gb202-tp2-pooled".into(),
            hardware_identity: "gb202".into(),
            architecture: [12, 0],
            tensor_parallel: 2,
            cluster_world: None,
            has_device_pool: true,
            has_async_transfers: true,
            has_external_extents: true,
            has_mapped_host_weights: true,
            max_active: 16,
            speculative_widths: vec![1],
            max_draft_tokens: 0,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            spec_draft_page_offset: 0,
            plain_draft_page_offset: 0,
            max_sequence_tokens: 4096,
            page_tokens: 64,
            logical_page_tokens: 64,
            reserve_bytes: 2 * GIB,
            engram: Default::default(),
            input_window_bytes: 0,
            source_window_bytes: 0,
            has_codec_layout: false,
            has_gpu_codec_module: false,
            ranks: vec![make_rank(0), make_rank(1)],
        };
        let core_tp2 = ResolvedCore {
            export: "exp".into(),
            envelope_digest: [0u8; 32],
            tensor_parallel: Some(2),
            deployment_id: Some("gb202-tp2-pooled".into()),
            files: vec![CoreEntry {
                name: "model.safetensors".into(),
                size: 128,
            }],
            ranks: vec![vec![], vec![]],
            publisher: Publisher {
                name: "Test".into(),
                namespace: "test".into(),
                public_key: [1; 32],
                development: false,
            },
            holder: Holder::Controller {
                primary: PathBuf::from("/tmp/model.safetensors"),
            },
            needs: CoreNeeds {
                revision: "gb202".into(),
                multi_host: false,
                requires_closed_ring_proxy: false,
                rank_bytes: vec![8 * GIB, 8 * GIB],
                reserve_bytes: 2 * GIB,
            },
            capabilities: Some(cap_tp2),
        };
        let mut statuses = vec![NodeStatus {
            fingerprint: "fp0".into(),
            free_bytes: 500 * GIB,
            controllers_revision: 1,
            group: None,
            groups: vec![],
            gpus: (0..4)
                .map(|i| GpuStatus {
                    index: i,
                    uuid: format!("GPU-{i}"),
                    name: "RTX 5090".into(),
                    revision: "gb202".into(),
                    memory_total: 32 * GIB,
                    memory_free: 30 * GIB,
                    integrated: Some(false),
                    group: None,
                    sleeping_groups: Vec::new(),
                })
                .collect(),
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(64 * GIB),
            host_memory_free: Some(50 * GIB),
            supports_spec_digest: true,
        }];
        let first_placement = vec![plan::Placement {
            rank: 0,
            node: 0,
            gpus: vec!["GPU-0".into(), "GPU-1".into()],
            cached: false,
        }];

        // --pool-ram=0: 2 ranks * (2 GiB mapped + 512 MiB bounce) = 5 GiB (0 pool bytes).
        let opts_zero = runtime_core::LoadOptions {
            pool_ram_limit: Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(0))),
            ..Default::default()
        };
        assert_eq!(
            reserved_host_bytes_for_placement(&core_tp2, &first_placement, &statuses, &opts_zero),
            vec![4 * GIB + 2 * bounce]
        );

        // --pool-ram=16G is per-host (8 GiB per rank), NOT 16 GiB per rank:
        // 4 GiB mapped + 16 GiB host pool + 2 * 512 MiB bounce = 21 GiB.
        let opts_16g = runtime_core::LoadOptions {
            pool_ram_limit: Some(runtime_core::PoolMemoryLimit(MemoryLimit::Bytes(16 * GIB))),
            ..Default::default()
        };
        let debits =
            reserved_host_bytes_for_placement(&core_tp2, &first_placement, &statuses, &opts_16g);
        assert_eq!(debits, vec![4 * GIB + 16 * GIB + 2 * bounce]);

        // Sequential reservation debits 50 GiB -> 29 GiB so a second identical TP2 start
        // (needing 21 GiB) still fits cleanly on GPU-2/GPU-3!
        crate::orbit::phase2::simulate_reserve_placement(
            &mut statuses,
            "planned-first",
            "first",
            &first_placement,
            &debits,
        );
        assert_eq!(statuses[0].host_memory_free, Some(50 * GIB - debits[0]));
        let second = plan_resolved_core(
            &core_tp2,
            &["n0".to_owned()],
            &statuses,
            &plan::Constraints::default(),
            &opts_16g,
            "exp-128".into(),
            vec!["exp-128-rank0".into(), "exp-128-rank1".into()],
            None,
        )
        .unwrap();
        assert_eq!(second[0].gpus, vec!["GPU-2".to_owned(), "GPU-3".to_owned()]);

        // Integrated TP2: min_rank_device_bytes already includes fixed_mapped_host_bytes and
        // bounce reserves (no double-counting), and --pool-ram=16G is NOT divided by local_ranks
        // (matching helios::runtime_core::memory::async_transfer_device_reserve_from_specs).
        let integrated_statuses = vec![NodeStatus {
            fingerprint: "fp-soc".into(),
            free_bytes: 500 * GIB,
            controllers_revision: 1,
            group: None,
            groups: vec![],
            gpus: (0..2)
                .map(|i| GpuStatus {
                    index: i,
                    uuid: format!("GPU-INT-{i}"),
                    name: "NVIDIA GB10".into(),
                    revision: "gb10".into(),
                    memory_total: 128 * GIB,
                    memory_free: 120 * GIB,
                    integrated: Some(true),
                    group: None,
                    sleeping_groups: Vec::new(),
                })
                .collect(),
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: Some(128 * GIB),
            host_memory_free: Some(120 * GIB),
            supports_spec_digest: true,
        }];
        let int_placement = vec![plan::Placement {
            rank: 0,
            node: 0,
            gpus: vec!["GPU-INT-0".into(), "GPU-INT-1".into()],
            cached: false,
        }];
        let cand_tp2 = core_tp2.capabilities.as_ref().unwrap();
        let expected_int_none: u64 = (0..2)
            .map(|r| {
                cand_tp2
                    .min_rank_device_bytes(
                        &cand_tp2.ranks[r],
                        &runtime_core::LoadOptions::default(),
                        true,
                        2,
                        4 * GIB,
                        runtime_core::MemorySnapshot::default(),
                    )
                    .unwrap()
            })
            .sum();
        let int_none = reserved_host_bytes_for_placement(
            &core_tp2,
            &int_placement,
            &integrated_statuses,
            &runtime_core::LoadOptions::default(),
        );
        assert_eq!(int_none, vec![expected_int_none]);

        // With --pool-ram=16G on integrated TP2 (60 GiB per-rank DRAM), each rank gets the full
        // 16 GiB pool cap (32 GiB pool total + page tables), NOT 8 GiB per rank.
        let int_16g = reserved_host_bytes_for_placement(
            &core_tp2,
            &int_placement,
            &integrated_statuses,
            &opts_16g,
        );
        let delta_pool = int_16g[0] - int_none[0];
        let expected_rank_pool_delta = (16 * GIB + bounce).div_ceil(512) - bounce.div_ceil(512) + 16 * GIB;
        assert_eq!(delta_pool, 2 * expected_rank_pool_delta);
    }

    #[test]
    fn apply_dry_run_and_conflict_abort_respect_pinned_nodes_without_downloading() {
        let temp = tempfile::tempdir().unwrap();
        // First node in orbit.toml is sm120; second node is gb10.
        let (other_node, other_agent) = {
            let dir = crate::orbit::store::AgentDir::new(temp.path().join("other-agent"));
            let cache = temp.path().join("other-cache");
            let mut agent = crate::orbit::agent::Agent::with_fakes(
                dir,
                cache,
                Box::new(|_, _, _, _, _, _| Ok(None)),
                Box::new(|| {
                    Ok(vec![crate::orbit::gpu::Gpu {
                        index: 0,
                        uuid: "GPU-other-0".into(),
                        name: "NVIDIA RTX 5090".into(),
                        revision: "sm120".into(),
                        memory_total: 32 << 30,
                        memory_free: 32 << 30,
                        integrated: false,
                        utilization: None,
                        memory_utilization: None,
                        temperature: None,
                        clock_mhz: None,
                    }])
                }),
            )
            .unwrap();
            agent.name = "other".to_owned();
            agent.dir.set_accept_first().unwrap();
            let agent = Arc::new(agent);
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            let served = Arc::clone(&agent);
            std::thread::spawn(move || {
                let _ = crate::orbit::agent::serve_on(listener, served);
            });
            let node = Node {
                name: "other".to_owned(),
                fingerprint: agent.key.public().fingerprint(),
                public_key: agent.key.public().to_hex(),
                address: addr,
            };
            (node, agent)
        };
        let (spark_node, spark_agent) = spawn_phase2_agent(temp.path(), "spark-1", |a| a);

        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path);
        controller
            .pair(
                &[other_node.address.clone(), spark_node.address.clone()],
                None,
            )
            .unwrap();

        // Pinned repository spec targeting only `spark-1` on a mixed-architecture orbit.
        controller.orbit.save_group(GroupSpec {
            name: "repo-svc".into(),
            core: "nvidia/nonexistent-offline-model".into(),
            nodes: vec!["spark-1".into()],
            ..Default::default()
        });
        controller.save().unwrap();

        // Dry-run must infer revision `gb10` strictly from pinned `spark-1`, return
        // `PlacementPreview::Deferred`, dispatch ZERO `frame::DOWNLOAD` RPCs to any agent,
        // and leave agent core caches completely untouched.
        let defaults = crate::cli::Run::orbit_defaults();
        let (dry, previews) = controller.apply_with_previews(true, &defaults).unwrap();
        assert_eq!(dry.start.len(), 1);
        assert_eq!(dry.start[0].name, "repo-svc");
        assert_eq!(other_agent.download_request_count(), 0);
        assert_eq!(spark_agent.download_request_count(), 0);
        assert_eq!(previews.len(), 1);
        match &previews[0] {
            (name, crate::orbit::phase2::PlacementPreview::Deferred(msg)) => {
                assert_eq!(name, "repo-svc");
                assert!(
                    msg.contains("revision gb10") && msg.contains("via spark-1"),
                    "expected pinned gb10/spark-1 deferred preview, got: {msg}"
                );
            }
            other => panic!("expected Deferred preview for dry-run repository spec, got: {other:?}"),
        }
        assert!(
            controller
                .node_status(&spark_node, None)
                .unwrap()
                .cores
                .is_empty(),
            "dry-run must not populate agent core cache"
        );

        // Verify candidate filtering directly: pinned `spark-1` ignores `other`'s sm120 GPU and
        // selects `spark-1` as the download target, while rejecting unknown node names.
        let all_nodes = controller.orbit.node.clone();
        let all_statuses = vec![
            controller.node_status(&other_node, None).unwrap(),
            controller.node_status(&spark_node, None).unwrap(),
        ];
        let (cand_nodes, cand_statuses) =
            filter_candidate_pool(&all_nodes, &all_statuses, &["spark-1".into()]).unwrap();
        assert_eq!(cand_nodes.len(), 1);
        assert_eq!(cand_nodes[0].name, "spark-1");
        let rev = repository_revision(
            "nvidia/nonexistent-offline-model",
            &defaults.hub,
            &cand_statuses,
            &[],
        )
        .unwrap();
        assert_eq!(rev, "gb10");
        let target = select_repository_node(&cand_nodes, &cand_statuses, &[]).unwrap();
        assert_eq!(target.name, "spark-1");
        assert!(filter_candidate_pool(&all_nodes, &all_statuses, &["ghost".into()]).is_err());

        // Live apply with an unmanaged conflict must abort BEFORE resolving or downloading any
        // repository spec, dispatching ZERO `frame::DOWNLOAD` RPCs.
        let adhoc = other_agent.spawn_test_group(
            "g-adhoc-conflict",
            "collide-svc",
            0,
            vec!["GPU-other-0".into()],
            None,
            None,
        );
        controller.orbit.save_group(GroupSpec {
            name: "collide-svc".into(),
            core: "/nonexistent/core".into(),
            nodes: vec!["other".into()],
            ..Default::default()
        });
        controller.save().unwrap();

        let err = controller.apply(false, &defaults).unwrap_err().to_string();
        assert!(
            err.contains("unmanaged ad-hoc group"),
            "expected conflict abort before repository resolution, got: {err}"
        );
        assert_eq!(
            other_agent.download_request_count(),
            0,
            "conflict abort must not dispatch DOWNLOAD to other_agent"
        );
        assert_eq!(
            spark_agent.download_request_count(),
            0,
            "conflict abort must not dispatch DOWNLOAD to spark_agent"
        );
        assert!(adhoc.running());

        let _ = controller.stop_group("g-adhoc-conflict", &[(0, other_node)]);
    }

    #[test]
    fn check_roce_ring_write_fails_closed_on_ipv4_less_rails_and_rejects_off_subnet_probe() {
        let temp = tempfile::tempdir().unwrap();
        let (n0, _a0) = spawn_phase2_agent(temp.path(), "noip0", |a| {
            a.with_fabric_endpoints(b"mlx5_0 - -\n".to_vec())
        });
        let (n1, _a1) = spawn_phase2_agent(temp.path(), "noip1", |a| {
            a.with_fabric_endpoints(b"mlx5_0 - -\n".to_vec())
        });

        let orbit_path = temp.path().join("orbit.toml");
        let mut controller =
            Controller::new(Key::generate().unwrap(), Orbit::default(), orbit_path.clone());
        controller
            .pair(&[n0.address.clone(), n1.address.clone()], None)
            .unwrap();
        controller.orbit.cluster.insert(
            "ring".into(),
            crate::orbit::store::Cluster {
                nodes: vec!["noip0".into(), "noip1".into()],
            },
        );
        controller.save().unwrap();
        let before_toml = fs::read_to_string(&orbit_path).unwrap();

        let err = controller
            .check(Some("ring"), crate::cluster::Shape::Ring, false, true)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unprobeable") && err.contains("cluster order was not written"),
            "expected fail-closed unprobeable error, got: {err}"
        );
        assert_eq!(fs::read_to_string(&orbit_path).unwrap(), before_toml);

        // Agent FABRIC_CHECK "probe" must reject off-subnet remote_ip and port 0.
        let (s0, _sa0) = spawn_phase2_agent(temp.path(), "sub0", |a| {
            a.with_fabric_endpoints(b"mlx5_0 10.40.0.1/24 -\n".to_vec())
        });
        controller.pair(&[s0.address.clone()], None).unwrap();
        let (mut session, _) = controller.node_session(&s0).unwrap();
        let bad_subnet = session.request(
            frame::FABRIC_CHECK,
            &json!({
                "action": "probe",
                "token": "11".repeat(32),
                "targets": [{
                    "from_rank": 0,
                    "to_rank": 1,
                    "local_device": "mlx5_0",
                    "local_ip": "10.40.0.1",
                    "remote_device": "mlx5_0",
                    "remote_ip": "192.168.99.2",
                    "remote_port": 40000
                }]
            }),
        );
        assert!(bad_subnet.is_err(), "off-subnet remote_ip must be rejected");
        let (mut session2, _) = controller.node_session(&s0).unwrap();
        let zero_port = session2.request(
            frame::FABRIC_CHECK,
            &json!({
                "action": "probe",
                "token": "22".repeat(32),
                "targets": [{
                    "from_rank": 0,
                    "to_rank": 1,
                    "local_device": "mlx5_0",
                    "local_ip": "10.40.0.1",
                    "remote_device": "mlx5_0",
                    "remote_ip": "10.40.0.2",
                    "remote_port": 0
                }]
            }),
        );
        assert!(zero_port.is_err(), "zero remote_port must be rejected");
    }

    #[test]
    fn specs_match_for_digest_normalizes_tp_equals_reordered_flags_roce_and_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let real_bin = temp.path().join("real-flare");
        let link_bin = temp.path().join("link-flare");
        let real_key = temp.path().join("real-pub.json");
        let link_key = temp.path().join("link-pub.json");
        let trust_file = temp.path().join("trust.toml");
        fs::write(&real_bin, "bin").unwrap();
        fs::write(&real_key, "{}").unwrap();
        fs::write(&trust_file, "").unwrap();
        std::os::unix::fs::symlink(&real_bin, &link_bin).unwrap();
        std::os::unix::fs::symlink(&real_key, &link_key).unwrap();

        // Hand-edited saved spec using `--tensor-parallel=2`, another flag after it, legacy
        // `--roce-ring`, and symlinked paths.
        let saved = GroupSpec {
            name: "svc".into(),
            core: "/models/a.safetensors".into(),
            serving: vec![
                "--tensor-parallel=2".into(),
                "--max-concurrency".into(),
                "8".into(),
                "--deployment=d1".into(),
                "--mtp-verification-token-budget=64".into(),
                "--roce-ring".into(),
            ],
            rank_zero: vec![],
            nodes: vec!["n0".into()],
            gpus: vec![],
            roce_ring: true,
            transfer_streams: None,
            roce_chain: false,
            roce_hairpin: false,
            executable: Some(link_bin),
            publisher_keys: vec![link_key],
            trust_store: Some(trust_file.clone()),
        };

        // Effective spec produced by `Controller::run` after stripping `--roce-ring`,
        // deduplicating `--tensor-parallel` to the end, and canonicalizing paths.
        let effective = GroupSpec {
            serving: vec![
                "--max-concurrency".into(),
                "8".into(),
                "--tensor-parallel".into(),
                "2".into(),
                "--deployment".into(),
                "d1".into(),
                "--mtp-verification-token-budget".into(),
                "64".into(),
            ],
            executable: Some(real_bin.canonicalize().unwrap()),
            publisher_keys: vec![real_key.canonicalize().unwrap()],
            trust_store: Some(absolute_path(&trust_file).unwrap()),
            ..saved.clone()
        };
        assert!(specs_match_for_digest(&saved, &effective));

        // Changing `--tensor-parallel` value must NOT match.
        let different_tp = GroupSpec {
            serving: vec![
                "--max-concurrency".into(),
                "8".into(),
                "--tensor-parallel".into(),
                "4".into(),
                "--deployment".into(),
                "d1".into(),
                "--mtp-verification-token-budget".into(),
                "64".into(),
            ],
            ..effective.clone()
        };
        assert!(!specs_match_for_digest(&saved, &different_tp));

        // Switching `--roce-proxy` vs hardware hairpin (`roce_hairpin`) must NOT match.
        let different_hairpin = GroupSpec {
            roce_hairpin: !saved.roce_hairpin,
            ..effective.clone()
        };
        assert!(!specs_match_for_digest(&saved, &different_hairpin));

        // Simulate `flare orbit run --name svc` tagging grant with `saved.digest()` -> subsequent
        // `build_reconcile_plan` keeps `svc` as managed without unmanaged collision.
        let node = Node {
            name: "n0".into(),
            fingerprint: "a".repeat(64),
            public_key: "b".repeat(64),
            address: "127.0.0.1:29901".into(),
        };
        let status = NodeStatus {
            fingerprint: "a".repeat(64),
            free_bytes: 0,
            controllers_revision: 1,
            group: None,
            groups: vec![GroupStatus {
                id: "g-run-1".into(),
                name: "svc".into(),
                rank: 0,
                gpus: vec!["GPU-0".into()],
                running: true,
                    sleeping: false,
                    sleep_level: None,
                exit: None,
                uptime_seconds: 5,
                spec_digest: specs_match_for_digest(&saved, &effective).then(|| saved.digest()),
                owner: Some("ctrl-pub".into()),
                world_size: Some(1),
                rank_bytes: None,
            }],
            gpus: vec![],
            gpus_error: None,
            cores: vec![],
            address_toward: None,
            host_memory_total: None,
            host_memory_free: None,
            supports_spec_digest: true,
        };
        let plan = crate::orbit::phase2::build_reconcile_plan(&[saved], &[node], &[status], "ctrl-pub");
        assert_eq!(plan.keep, ["svc"]);
        assert!(plan.conflicts.is_empty());
        assert!(plan.stop.is_empty());
        assert!(plan.start.is_empty());
    }
}
