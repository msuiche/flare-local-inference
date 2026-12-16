/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The resident agent: one per host, started by systemd as `flare agent`.
//!
//! The agent owns its node key, its authorized controller set, and a cache of executables and
//! core files. Over an authenticated session it pairs with a controller, receives files,
//! fetches files from other nodes under a grant, runs this host's rank of a group under a grant,
//! and streams the rank's output to whoever attaches. It supervises the rank for the process's
//! life: a controller going away neither stops the rank nor loses its output, and a STOP from an
//! authorized controller sends SIGTERM.
//!
//! Request bodies are JSON except PUT, whose body is a little-endian `u32` header length, the
//! JSON header, and the transferred bytes in range order.

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::net::{Ipv6Addr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use flare_helios::core::cache::{self as helios_cache, Entry as CacheEntry, Root as CacheRoot};
use flare_helios::execution::roce_fabric::Selection;
use flare_helios::runtime_core::{CoreFormat, NativeResources, Publisher, VerifiedCore};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::cache::{self, Pinned, Pins};
use super::gpu::{self, Gpu};
use super::grant::{GRANT_EXPIRED, Grant, Signed};
use super::identity::{Key, PublicKey};
use super::session::{FRAME_LIMIT, Role, Session};
use super::store::AgentDir;
use super::{Failure, PROTOCOL_VERSION, frame, hex, hmac_sha256, now};

#[cfg(test)]
thread_local! {
    pub(crate) static CANONICAL_COMPANION_OPENS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static COVERAGE_MARKER_DECODES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// The first frame each side sends: who it is and what it speaks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hello {
    pub version: u32,
    /// `controller` or `node`.
    pub kind: String,
    pub name: String,
    pub public_key: String,
    /// The controller-set revision the sender holds; 0 when unpaired or for a controller.
    pub controllers_revision: u64,
    #[serde(default)]
    pub free_bytes: u64,
    /// The node's installed Flare, used when RUN omits a cached binary name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable: Option<PathBuf>,
    /// The sender accepts live DOWNLOAD progress frames. The field is optional
    /// so protocol-6 peers that predate it keep the previous request/response
    /// behavior instead of receiving frames they do not expect.
    #[serde(default)]
    pub download_progress: bool,
    /// The sender understands `Grant.roce_hairpin` and emits `--roce-hairpin` for hairpin ring/chain
    /// grants and `--roce-proxy` for CPU-proxy ring/chain grants. Omitted by pre-hairpin protocol-7
    /// agents so controllers reject ring/chain rank launches rather than silently inverting
    /// transport modes.
    #[serde(default)]
    pub roce_hairpin: bool,
    /// The sender handles `frame::SLEEP` and `frame::WAKE` by forwarding authenticated requests to
    /// rank zero's HTTP administration endpoints.
    #[serde(default)]
    pub sleep: bool,
    /// The sender honors the optional `sparse` flag on `PUT` and `TRANSFER` so digest-named
    /// packed primaries and shared companions can transfer sparse rank byte ranges without
    /// triggering the legacy whole-file content-addressed blob check.
    #[serde(default)]
    pub sparse_transfer: bool,
}

impl Hello {
    pub fn installed_executable(&self) -> Result<&Path, Failure> {
        self.executable.as_deref().ok_or_else(|| {
            "agent does not advertise an installed Flare executable; update it with `flare agent install`, or supply a node-compatible build with --executable PATH"
                .into()
        })
    }

    pub fn require_roce_hairpin(&self) -> Result<(), Failure> {
        if self.roce_hairpin {
            Ok(())
        } else {
            Err(
                "agent does not support Grant.roce_hairpin (--roce-ring / --roce-chain); update it with `flare agent install`"
                    .into(),
            )
        }
    }

    pub fn require_sleep(&self) -> Result<(), Failure> {
        if self.sleep {
            Ok(())
        } else {
            Err(
                "agent does not support sleep/wake (`frame::SLEEP` / `frame::WAKE`); update it with `flare agent install`"
                    .into(),
            )
        }
    }

    pub fn require_sparse_transfer(&self) -> Result<(), Failure> {
        if self.sparse_transfer {
            Ok(())
        } else {
            Err(
                "agent does not support sparse rank transfers (--rank); update it with `flare agent install`"
                    .into(),
            )
        }
    }
}

/// A repository download on the node, using a controller-resolved revision and access token.
#[derive(Serialize, Deserialize)]
pub struct DownloadRequest {
    pub source: String,
    pub options: crate::cli::HubOptions,
    pub access_token: Option<String>,
    /// Public publisher profiles supplied by the controller. Never private
    /// material or controller-local paths.
    #[serde(default)]
    pub profiles: Vec<flare_helios::runtime_core::Publisher>,
}

/// Advisory free bytes for an acquisition's transport parent and model cache.
/// It is reported for sizing only; acquisition never rejects on these values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
struct StorageEstimate {
    /// `None` when the node cannot query that filesystem.
    transport_free: Option<u64>,
    core_cache_free: Option<u64>,
}

/// Replace any controller-supplied cache values with this node's configured caches.
/// Both fields are host-local and never controlled by a remote caller.
fn node_download_options(
    hub_cache: Option<&Path>,
    core_cache: &Path,
    mut options: crate::cli::HubOptions,
) -> crate::cli::HubOptions {
    options.hub_cache = hub_cache.map(Path::to_owned);
    options.core_cache = Some(core_cache.to_owned());
    options
}

fn storage_estimate(options: &crate::cli::HubOptions) -> StorageEstimate {
    let Ok(model_root) = crate::cache_support::model_root(options.core_cache.as_deref()) else {
        return StorageEstimate::default();
    };
    let transport = crate::hub::transport_root(&model_root, options.cache_dir.as_deref());
    StorageEstimate {
        transport_free: crate::hub::available_bytes(&transport),
        core_cache_free: crate::hub::available_bytes(&model_root),
    }
}

fn download(
    request: DownloadRequest,
    counters: Option<flare_helios::core::progress::AcquisitionProgress>,
) -> Result<(Vec<u8>, flare_helios::core::cache::Entry), Failure> {
    if request.options.revision.is_none() || request.options.token_file.is_some() {
        return Err(
            "DOWNLOAD requires an explicit revision; token-file paths stay on the controller"
                .into(),
        );
    }
    let path = crate::hub::download_watched(
        &request.source,
        &request.options,
        0,
        request.access_token,
        &[],
        None,
        &request.profiles,
        counters,
    )
    .map_err(|e| e.to_string())?;
    // The response names a cache entry the controller will transfer from, so the
    // lease must outlive this request rather than dropping with the Entry.
    let root = crate::cache_support::model_root(request.options.core_cache.as_deref())?;
    let primary = flare_helios::core::cache::Root::open(root)?.primary(&path)?;
    let parent = primary.parent().ok_or("core primary has no directory")?;
    let file_name = primary.file_name().ok_or("core primary has no file name")?;
    let primary = fs::canonicalize(parent)?.join(file_name);
    Ok((serde_json::to_vec(&json!({"path": primary}))?, path))
}

/// How often a watched download samples its counters. Progress is advisory and
/// must never slow the acquisition it observes.
const DOWNLOAD_REPORT_INTERVAL: Duration = Duration::from_millis(250);

/// Run `work` while sampling its counters for a progress observer. A failed
/// report stops further reports but never cancels the work: the acquisition
/// owns durable cache state, not the controller connection observing it.
fn watch_download<T: Send>(
    counters: &flare_helios::core::progress::AcquisitionProgress,
    work: impl FnOnce() -> Result<T, Failure> + Send,
    mut report: impl FnMut(&flare_helios::core::progress::AcquisitionSnapshot) -> Result<(), Failure>,
) -> Result<T, Failure> {
    std::thread::scope(|scope| {
        let worker = scope.spawn(work);
        let mut previous = counters.snapshot();
        let mut reporting = true;
        while !worker.is_finished() {
            thread::sleep(DOWNLOAD_REPORT_INTERVAL);
            let snapshot = counters.snapshot();
            if reporting
                && (snapshot.network_bytes != previous.network_bytes
                    || snapshot.network_total != previous.network_total
                    || snapshot.verification_bytes != previous.verification_bytes)
            {
                previous = snapshot;
                if report(&snapshot).is_err() {
                    reporting = false;
                }
            }
        }
        worker
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

/// Exchange HELLO frames: the initiator sends first. The peer's HELLO must name the key that
/// authenticated the session and speak the same protocol.
pub fn exchange_hello(session: &mut Session, mine: &Hello) -> Result<Hello, Failure> {
    let read = |session: &mut Session| -> Result<Hello, Failure> {
        let body = session.expect(frame::HELLO)?;
        let hello: Hello = serde_json::from_slice(&body)?;
        if hello.version != PROTOCOL_VERSION {
            return Err(format!(
                "peer speaks agent protocol {}; this flare speaks {PROTOCOL_VERSION}",
                hello.version
            )
            .into());
        }
        if PublicKey::from_hex(&hello.public_key)? != session.remote() {
            return Err("peer's HELLO names a key other than the one it authenticated".into());
        }
        Ok(hello)
    };
    let body = serde_json::to_vec(mine)?;
    match session.role() {
        Role::Initiator => {
            session.write_frame(frame::HELLO, &body)?;
            read(session)
        }
        Role::Responder => {
            let theirs = read(session)?;
            session.write_frame(frame::HELLO, &body)?;
            Ok(theirs)
        }
    }
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn option_value(args: &[String], name: &str) -> Option<String> {
    args.iter().enumerate().rev().find_map(|(i, argument)| {
        if argument == name {
            args.get(i + 1).cloned()
        } else {
            argument
                .strip_prefix(name)?
                .strip_prefix('=')
                .map(str::to_owned)
        }
    })
}

/// The base HTTP URL of rank zero for its last `--host` and `--port` options, falling back to
/// `config`'s `[server]` host/port and then `127.0.0.1:8000`; a wildcard bind is reached through
/// loopback in the same address family, since IPv6 listeners need not accept IPv4.
pub fn base_url_with_config(rank_zero: &[String], config: &crate::config::Configuration) -> String {
    let raw_host = option_value(rank_zero, "--host")
        .or_else(|| config.server.host.map(|h| h.to_string()));
    let host = match raw_host.as_deref() {
        None | Some("0.0.0.0") => "127.0.0.1".to_owned(),
        Some(host) if host.parse() == Ok(Ipv6Addr::UNSPECIFIED) => "[::1]".to_owned(),
        Some(host) if host.contains(':') => format!("[{host}]"),
        Some(host) => host.to_owned(),
    };
    let port = option_value(rank_zero, "--port")
        .or_else(|| config.server.port.map(|p| p.get().to_string()))
        .unwrap_or_else(|| "8000".into());
    format!("http://{host}:{port}")
}

fn resolve_rank_zero_base_url(rank_zero: &[String]) -> Result<String, Failure> {
    let home = super::home();
    let explicit = config_file(rank_zero);
    let config_path = explicit
        .as_deref()
        .map(|path| crate::config::expand(&home, path))
        .unwrap_or_else(|| home.join(".config/flare/config.toml"));
    let config = crate::config::Configuration::load(&config_path, explicit.is_some())?;
    Ok(base_url_with_config(rank_zero, &config))
}

fn gpus_overlap(left: &[String], right: &[String]) -> bool {
    left.is_empty() || right.is_empty() || left.iter().any(|held| right.contains(held))
}

fn api_key_file(rank_zero: &[String]) -> Option<PathBuf> {
    option_value(rank_zero, "--api-key-file").map(PathBuf::from)
}

fn config_file(rank_zero: &[String]) -> Option<PathBuf> {
    option_value(rank_zero, "--config").map(PathBuf::from)
}

/// Free bytes on the filesystem holding `path`.
pub fn free_bytes(path: &Path) -> u64 {
    let Ok(path) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
        return 0;
    };
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: path is a valid C string and stat is a valid out-pointer.
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return 0;
    }
    stat.f_bavail as u64 * stat.f_frsize as u64
}

/// The JSON body of a frame, read within [`FRAME_LIMIT`].
fn json_body(session: &mut Session, length: u64) -> Result<Value, Failure> {
    Ok(serde_json::from_slice(
        &session.read_body(length, FRAME_LIMIT)?,
    )?)
}

fn field<'a>(request: &'a Value, name: &str) -> Result<&'a str, Failure> {
    request[name]
        .as_str()
        .ok_or_else(|| format!("request lacks {name}").into())
}

// ---- groups ------------------------------------------------------------------------------------

enum Event {
    Line(String),
    Exit(i32),
}

struct Log {
    lines: VecDeque<String>,
    bytes: usize,
    exit: Option<(i32, Instant)>,
    subscribers: Vec<mpsc::Sender<Event>>,
    /// Cache pins held while the rank runs.
    pins: Option<Pinned>,
    /// Managed `helios::core::cache::Root` lease held while the rank runs.
    core_lease: Option<CacheEntry>,
    /// Shared staging-directory lock held when a rank runs directly from `staging/orbit`.
    staging_lease: Option<cache::Lease>,
}

const RETAINED_BYTES: usize = 64 << 10;
/// Maximum concurrent unauthenticated sessions awaiting handshake or authorization.
/// Sized above a 16-rank burst of 64-stream fabric transfers (15 peers x 64 streams = 960) while
/// still bounding pre-auth OS threads against connection floods.
const MAX_PREAUTH_SESSIONS: usize = 1024;
/// Maximum total concurrent agent session threads (fabric burst plus control/attach sessions).
const MAX_SESSIONS: usize = 1152;
/// Maximum time the rank reaper waits for stdout/stderr forwarders to reach EOF after the child
/// exits before releasing GPUs, pins, leases, and notifying attached subscribers.
const FORWARDER_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Bounded slot counter released on drop.
struct SlotGuard(Arc<AtomicUsize>);

impl SlotGuard {
    fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut current = counter.load(Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match counter.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Self(counter.clone())),
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupSleepState {
    Awake,
    Sleeping(u8),
    /// In-flight `/v1/wake_up`: reserves GPU exclusivity and serializes concurrent wake and
    /// sleep frames until the owning call finishes or rolls back. `observed_awake` records
    /// whether `/metrics` already reported the group awake (or failed closed) while the wake
    /// was in flight.
    Waking { observed_awake: bool },
}

/// A rank process this agent started and supervises.
pub struct Group {
    pub id: String,
    pub name: String,
    pub rank: usize,
    /// True when every rank of this group runs on this node (single-host standby overlap eligible).
    single_host: bool,
    pub core: String,
    pub spec_digest: Option<String>,
    /// Controller public key hex that signed the RUN grant (scopes declarative ownership).
    pub owner: Option<String>,
    pub world_size: Option<usize>,
    pub rank_bytes: Option<u64>,
    /// UUIDs of the GPUs the rank holds while it runs.
    pub gpus: Vec<String>,
    pub pid: i32,
    /// Coordinates process reaping with STOP so `kill()` never targets a reused PID.
    reap: Mutex<()>,
    /// Set under `reap` before reaping the child so STOP cannot signal a reused PID.
    exited: AtomicBool,
    /// Rank zero's metrics URL, derived from its HTTP bind options; None for a peer rank.
    pub metrics_url: Option<String>,
    /// Rank zero's base HTTP URL for administration calls; None for a peer rank.
    pub api_url: Option<String>,
    /// Optional `--api-key-file` passed to rank zero for authenticating administration calls.
    api_key_file: Option<PathBuf>,
    /// Optional `--config` passed to rank zero for resolving host-configured API keys.
    config_file: Option<PathBuf>,
    started: Instant,
    log: Mutex<Log>,
    /// The latest metrics document scraped from the rank, with the Unix millisecond it was read.
    metrics: Mutex<Option<(u64, Value)>>,
    /// Observed VMM sleep state for this group.
    sleep_state: Mutex<GroupSleepState>,
}

impl Group {
    fn push(&self, line: String) {
        let mut log = self.log.lock().unwrap();
        log.bytes += line.len();
        log.lines.push_back(line.clone());
        while log.bytes > RETAINED_BYTES && log.lines.len() > 1 {
            let dropped = log.lines.pop_front().unwrap();
            log.bytes -= dropped.len();
        }
        log.subscribers
            .retain(|s| s.send(Event::Line(line.clone())).is_ok());
    }

    fn finish(&self, code: i32) {
        let mut log = self.log.lock().unwrap();
        log.exit = Some((code, Instant::now()));
        log.subscribers
            .retain(|s| s.send(Event::Exit(code)).is_ok());
        log.subscribers.clear();
        log.pins = None;
        log.core_lease = None;
        log.staging_lease = None;
        *self.sleep_state.lock().unwrap() = GroupSleepState::Awake;
    }

    pub fn running(&self) -> bool {
        self.log.lock().unwrap().exit.is_none()
    }

    pub fn is_sleeping(&self) -> bool {
        self.running()
            && matches!(
                *self.sleep_state.lock().unwrap(),
                GroupSleepState::Sleeping(_)
            )
    }

    /// True when this group may share its assigned GPUs with another launch while sleeping.
    /// Scoped to single-host groups because multi-host peer agents have no local HTTP metrics
    /// surface to observe rank-zero sleep transitions symmetrically.
    fn can_share_standby_gpus(&self) -> bool {
        self.single_host && self.is_sleeping()
    }

    pub fn sleep_level(&self) -> Option<u8> {
        if self.running() {
            match *self.sleep_state.lock().unwrap() {
                GroupSleepState::Sleeping(level) => Some(level),
                GroupSleepState::Awake | GroupSleepState::Waking { .. } => None,
            }
        } else {
            None
        }
    }

    fn is_waking(&self) -> bool {
        matches!(
            *self.sleep_state.lock().unwrap(),
            GroupSleepState::Waking { .. }
        )
    }

    fn record_sleep(&self, level: u8) {
        let mut state = self.sleep_state.lock().unwrap();
        if !matches!(*state, GroupSleepState::Waking { .. }) {
            *state = GroupSleepState::Sleeping(level);
        }
    }

    fn begin_wake(&self) -> Result<Option<u8>, Failure> {
        let mut state = self.sleep_state.lock().unwrap();
        match *state {
            GroupSleepState::Sleeping(level) => {
                *state = GroupSleepState::Waking {
                    observed_awake: false,
                };
                Ok(Some(level))
            }
            GroupSleepState::Awake => {
                *state = GroupSleepState::Waking {
                    observed_awake: true,
                };
                Ok(None)
            }
            GroupSleepState::Waking { .. } => Err(format!(
                "group {} ({}) is already waking",
                self.id, self.name
            )
            .into()),
        }
    }

    fn finish_wake(&self, succeeded: bool, previous_level: Option<u8>) {
        let mut state = self.sleep_state.lock().unwrap();
        if succeeded {
            *state = GroupSleepState::Awake;
        } else if let GroupSleepState::Waking { observed_awake } = *state {
            *state = if observed_awake {
                GroupSleepState::Awake
            } else {
                previous_level.map_or(GroupSleepState::Awake, GroupSleepState::Sleeping)
            };
        }
    }

    pub fn exit(&self) -> Option<i32> {
        self.log.lock().unwrap().exit.map(|(code, _)| code)
    }

    fn retained_at(&self, now: Instant) -> bool {
        let log = self.log.lock().unwrap();
        match log.exit {
            None => true,
            Some((0, finished)) => now.saturating_duration_since(finished) < SUCCESS_RETENTION,
            Some(_) => true,
        }
    }

    /// Read the rank's metrics endpoint and keep the document.
    fn scrape(&self) {
        let Some(url) = &self.metrics_url else { return };
        static CLIENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
        let client = CLIENT.get_or_init(|| {
            ureq::Agent::config_builder()
                .timeout_global(Some(Duration::from_secs(2)))
                .build()
                .into()
        });
        let document = client
            .get(url)
            .call()
            .ok()
            .and_then(|mut response| response.body_mut().read_to_string().ok())
            .and_then(|text| serde_json::from_str::<Value>(&text).ok());
        match document {
            Some(document) => {
                let mut state = self.sleep_state.lock().unwrap();
                match document
                    .get("sleep")
                    .and_then(|sleep| sleep.get("is_sleeping").and_then(Value::as_bool))
                {
                    Some(true) => {
                        if !matches!(*state, GroupSleepState::Waking { .. }) {
                            let level = document
                                .get("sleep")
                                .and_then(|sleep| sleep.get("level"))
                                .and_then(Value::as_u64)
                                .and_then(|v| u8::try_from(v).ok())
                                .unwrap_or(1);
                            *state = GroupSleepState::Sleeping(level);
                        }
                    }
                    Some(false) => match &mut *state {
                        GroupSleepState::Waking { observed_awake } => {
                            *observed_awake = true;
                        }
                        _ => *state = GroupSleepState::Awake,
                    },
                    None => match &mut *state {
                        GroupSleepState::Sleeping(_) => *state = GroupSleepState::Awake,
                        GroupSleepState::Waking { observed_awake } => {
                            *observed_awake = true;
                        }
                        GroupSleepState::Awake => {}
                    },
                }
                drop(state);
                *self.metrics.lock().unwrap() = Some((now_millis(), document));
            }
            None => {
                // Fail closed for GPU exclusivity if a sleeping standby's metrics endpoint is
                // unreachable or malformed.
                let mut state = self.sleep_state.lock().unwrap();
                match &mut *state {
                    GroupSleepState::Sleeping(_) => *state = GroupSleepState::Awake,
                    GroupSleepState::Waking { observed_awake } => {
                        *observed_awake = true;
                    }
                    GroupSleepState::Awake => {}
                }
            }
        }
    }

    /// The retained output, the exit status if finished, and a receiver of later events.
    fn subscribe(&self) -> (Vec<String>, Option<i32>, mpsc::Receiver<Event>) {
        let mut log = self.log.lock().unwrap();
        let (sender, receiver) = mpsc::channel();
        if log.exit.is_none() {
            log.subscribers.push(sender);
        }
        (
            log.lines.iter().cloned().collect(),
            log.exit.map(|(code, _)| code),
            receiver,
        )
    }
}

// ---- state -------------------------------------------------------------------------------------

/// Authenticated metadata extracted from a verified core before publication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCoreMeta {
    pub model_id: String,
    pub hardware: String,
    pub tensor_parallel: u32,
    pub deployment_id: Option<String>,
    pub envelope: [u8; 32],
    pub verified_payloads: helios_cache::VerifiedStagedPayloads,
}

/// Verifies a core's stored data at `primary` for `rank` (None for a complete copy),
/// optional `tensor_parallel` deployment size, and optional `expected_envelope` against
/// the publisher's signing key.
pub type Verifier = Box<
    dyn Fn(
            &Path,
            Option<usize>,
            Option<u32>,
            Option<&str>,
            Option<[u8; 32]>,
            &Publisher,
        ) -> Result<Option<VerifiedCoreMeta>, Failure>
        + Send
        + Sync,
>;

/// The marker a core cache directory holds once its stored data verified.
const VERIFIED: &str = ".verified";
/// Successful runs retained for STATUS and ATTACH; failures require explicit removal.
const RETAINED_GROUPS: usize = 16;
const SUCCESS_RETENTION: Duration = Duration::from_secs(5 * 60);

/// Bound successful history by time since exit and count. Preserve running and failed ranks.
fn prune_groups(groups: &mut Vec<Arc<Group>>, now: Instant) {
    groups.retain(|group| group.retained_at(now));
    let mut excess = groups
        .iter()
        .filter(|group| group.exit() == Some(0))
        .count()
        .saturating_sub(RETAINED_GROUPS);
    groups.retain(|group| {
        if excess > 0 && group.exit() == Some(0) {
            excess -= 1;
            false
        } else {
            true
        }
    });
}

/// Enumerates the host's GPUs.
pub type Gpus = Box<dyn Fn() -> Result<Vec<Gpu>, Failure> + Send + Sync>;

fn open_verified_core(
    primary: &Path,
    publisher: &Publisher,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<VerifiedCore, Failure> {
    let publishers = std::slice::from_ref(publisher);
    match NativeResources::core_format(primary).map_err(|e| e.to_string())? {
        CoreFormat::Payload => {
            let rank_id = rank
                .map(|r| {
                    u32::try_from(r)
                        .map_err(|_| Failure::from("rank id exceeds the core rank domain"))
                })
                .transpose()?;
            if let Some(id) = deployment_id {
                VerifiedCore::open_deployment_id(primary, publishers, id, rank_id)
            } else if let Some(tp) = tensor_parallel {
                VerifiedCore::open_tensor_parallel(primary, publishers, tp, rank_id)
            } else {
                VerifiedCore::open(primary, publishers, rank)
            }
        }
        CoreFormat::Legacy => VerifiedCore::open(primary, publishers, rank),
    }
    .map_err(|e| Failure::from(e.to_string()))
}

fn verify_core(
    primary: &Path,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
) -> Result<Option<VerifiedCoreMeta>, Failure> {
    verify_core_inner(
        primary,
        rank,
        tensor_parallel,
        deployment_id,
        expected_envelope,
        publisher,
        false,
    )
}

fn verify_core_for_staging(
    primary: &Path,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
) -> Result<Option<VerifiedCoreMeta>, Failure> {
    verify_core_inner(
        primary,
        rank,
        tensor_parallel,
        deployment_id,
        expected_envelope,
        publisher,
        true,
    )
}

fn verify_core_inner(
    primary: &Path,
    rank: Option<usize>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
    private_staging: bool,
) -> Result<Option<VerifiedCoreMeta>, Failure> {
    let core = open_verified_core(primary, publisher, rank, tensor_parallel, deployment_id)?;
    let envelope = core.envelope_digest();
    if let Some(expected) = expected_envelope
        && envelope != expected
    {
        return Err("staged core signed envelope differs from the grant".into());
    }
    let verified_payloads = if private_staging {
        core.verify_stored_data_with_evidence(None)
            .map_err(|e| e.to_string())?
    } else {
        core.verify_stored_data().map_err(|e| e.to_string())?;
        helios_cache::VerifiedStagedPayloads::new()
    };
    let deployment_id = core.deployment_id().map(str::to_owned);
    let identity = core.identity().map_err(|e| e.to_string())?;
    Ok(Some(VerifiedCoreMeta {
        model_id: identity.model,
        hardware: identity.hardware,
        tensor_parallel: identity.tensor_parallel,
        deployment_id,
        envelope,
        verified_payloads,
    }))
}

type SpawnRequest = (
    Command,
    mpsc::SyncSender<std::io::Result<std::process::Child>>,
);

/// Persistent thread that forks rank processes on behalf of per-connection RPC handlers.
///
/// Linux `PR_SET_PDEATHSIG` fires when the spawning thread exits, not only when the parent
/// process exits. Spawning ranks from a dedicated thread owned by `Agent` keeps detached ranks
/// alive after the controller's `RUN` session disconnects while still delivering `SIGTERM` if
/// the agent process dies.
struct RankSpawner {
    state: Mutex<Option<(mpsc::Sender<SpawnRequest>, thread::JoinHandle<()>)>>,
}

impl RankSpawner {
    fn new() -> Self {
        Self {
            state: Mutex::new(None),
        }
    }

    fn spawn(&self, command: Command) -> std::io::Result<std::process::Child> {
        let tx = {
            let mut guard = self.state.lock().unwrap();
            if guard.is_none() {
                let (tx, rx) = mpsc::channel::<SpawnRequest>();
                let handle = thread::Builder::new()
                    .name("orbit-rank-spawner".into())
                    .spawn(move || {
                        while let Ok((mut command, reply)) = rx.recv() {
                            let _ = reply.send(command.spawn());
                        }
                    })?;
                *guard = Some((tx, handle));
            }
            guard.as_ref().unwrap().0.clone()
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send((command, reply_tx))
            .map_err(|_| std::io::Error::other("orbit rank spawner stopped"))?;
        reply_rx
            .recv()
            .map_err(|_| std::io::Error::other("orbit rank spawner exited"))?
    }
}

impl Drop for RankSpawner {
    fn drop(&mut self) {
        if let Some((tx, handle)) = self
            .state
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            drop(tx);
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct ExclusiveOps {
    prepares: usize,
    checks: usize,
    probe_listeners: usize,
    probe_cancels: Vec<(Vec<u8>, std::sync::Weak<std::sync::atomic::AtomicBool>)>,
}

#[derive(Clone, Copy)]
enum ExclusiveKind {
    Prepare,
    FabricCheck,
}

struct ExclusiveOpGuard {
    ops: Arc<Mutex<ExclusiveOps>>,
    kind: ExclusiveKind,
}

impl Drop for ExclusiveOpGuard {
    fn drop(&mut self) {
        let mut ops = self.ops.lock().unwrap();
        match self.kind {
            ExclusiveKind::Prepare => ops.prepares = ops.prepares.saturating_sub(1),
            ExclusiveKind::FabricCheck => ops.checks = ops.checks.saturating_sub(1),
        }
    }
}

/// Holds both one slot in the node-wide probe-listener budget and a reference to the parent
/// `FabricCheck` exclusive guard so admission stays held until every listener thread exits.
struct ProbeListenerHold {
    ops: Arc<Mutex<ExclusiveOps>>,
    _check_guard: Arc<ExclusiveOpGuard>,
}

impl Drop for ProbeListenerHold {
    fn drop(&mut self) {
        let mut ops = self.ops.lock().unwrap();
        ops.probe_listeners = ops.probe_listeners.saturating_sub(1);
        ops.probe_cancels.retain(|(_, w)| w.strong_count() > 0);
    }
}

pub struct Agent {
    pub dir: AgentDir,
    pub key: Key,
    /// Agent auxiliary cache (`bin/` executable overrides, `publishers/` profiles).
    pub cache: PathBuf,
    /// Managed `helios::core::cache::Root` shared with `flare run`, `flare download`, and
    /// `flare models`.
    pub core_cache: PathBuf,
    pub name: String,
    /// Host-local Hugging Face cache from this agent's configuration; never from a controller.
    hub_cache: Option<PathBuf>,
    /// The RoCE devices this agent's configuration admits for fabric transfers.
    roce: Selection,
    /// Checkout whose `.venv` runs `ignition` for Orbit-managed preparation (`[preparation] checkout`).
    preparation_checkout: Option<PathBuf>,
    /// The executable running this agent, also used for serving unless RUN overrides it.
    executable: PathBuf,
    pins: Pins,
    /// Groups started by this agent, oldest first; finished ones are retained up to a limit.
    groups: Mutex<Vec<Arc<Group>>>,
    /// Active exclusive Phase 2 operations (`PREPARE` / `FABRIC_CHECK`), serialized with `groups`.
    exclusive_ops: Arc<Mutex<ExclusiveOps>>,
    /// Active `_flare-agent._tcp.local.` advertisement and bound socket address, refreshed on
    /// pairing and controller-set updates so `flare orbit discover` reflects live pairing state.
    mdns: Mutex<Option<(std::net::SocketAddr, flare::mdns::AgentAdvertisement)>>,
    /// Short-lived fabric discovery snapshot shared by explicit fabric requests and mDNS refreshes.
    fabric_cache: Mutex<Option<(Instant, Vec<u8>)>>,
    spawner: RankSpawner,
    verifier: Verifier,
    /// True for production `Agent::new`; checks metadata envelope before launching `flare run`.
    verify_envelope_on_run: bool,
    gpus: Gpus,
    /// The GPU inventory the sampler last read, with the Unix millisecond it was read.
    sampled_gpus: Mutex<Option<(u64, Vec<Gpu>)>>,
    /// Canonical `models/<model>/<version>` entries whose reuse verification failed, keyed to the
    /// entry's on-disk identity at failure time so replaced/repaired entries recover automatically.
    unusable_canonical: Mutex<std::collections::HashMap<(String, String), EntryDiskIdentity>>,
    #[cfg(test)]
    fabric_endpoints: Option<Vec<u8>>,
    #[cfg(test)]
    prepare_identity: Option<String>,
    #[cfg(test)]
    prepare_runner: Option<
        Arc<
            dyn Fn(
                    usize,
                    usize,
                    &str,
                    Option<&str>,
                    Option<u32>,
                    &Path,
                    &[String],
                ) -> Result<(Vec<String>, i32), Failure>
                + Send
                + Sync,
        >,
    >,
    #[cfg(test)]
    fabric_prober: Option<
        Arc<
            dyn Fn(&[super::phase2::RailProbeTarget], &[u8]) -> Vec<super::phase2::RailProbeOutcome>
                + Send
                + Sync,
        >,
    >,
    #[cfg(test)]
    download_requests: Arc<std::sync::atomic::AtomicUsize>,
}

/// How often the sampler reads GPUs and scrapes running rank-zero groups.
const SAMPLE_PERIOD: Duration = Duration::from_secs(1);

/// On-disk identity of a published cache entry (directory, primary, and regular companion files),
/// used to scope canonical-reuse disqualifications so deleted/reinstalled or repaired entries
/// recover automatically without restarting the agent.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EntryDiskIdentity {
    dir_dev: u64,
    dir_ino: u64,
    tree_digest: [u8; 32],
}

fn entry_disk_identity(entry: &CacheEntry) -> Option<EntryDiskIdentity> {
    use std::os::unix::fs::MetadataExt;
    let root = entry.directory();
    let dir_meta = fs::metadata(root).ok()?;
    struct FileStat {
        rel: String,
        dev: u64,
        ino: u64,
        len: u64,
        mtime_secs: i64,
        mtime_nanos: i64,
    }
    let mut files = Vec::new();
    let mut stack = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        let entries = fs::read_dir(&dir).ok()?;
        for item in entries {
            let item = item.ok()?;
            let name = item.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            let meta = fs::symlink_metadata(item.path()).ok()?;
            if meta.is_dir() {
                stack.push((item.path(), rel));
            } else if meta.is_file() {
                files.push(FileStat {
                    rel,
                    dev: meta.dev(),
                    ino: meta.ino(),
                    len: meta.len(),
                    mtime_secs: meta.mtime(),
                    mtime_nanos: meta.mtime_nsec(),
                });
            }
        }
    }
    if !files.iter().any(|f| f.rel == "model.safetensors") {
        return None;
    }
    files.sort_by(|a, b| a.rel.cmp(&b.rel));
    let mut buf = Vec::with_capacity(files.len() * 80);
    for f in files {
        buf.extend_from_slice(&(f.rel.len() as u64).to_le_bytes());
        buf.extend_from_slice(f.rel.as_bytes());
        buf.extend_from_slice(&f.dev.to_le_bytes());
        buf.extend_from_slice(&f.ino.to_le_bytes());
        buf.extend_from_slice(&f.len.to_le_bytes());
        buf.extend_from_slice(&f.mtime_secs.to_le_bytes());
        buf.extend_from_slice(&f.mtime_nanos.to_le_bytes());
    }
    // Bind `.flare-verified.json` state (existence, metadata, and bounded content/readability)
    // into the entry identity so repairing a corrupt or unreadable verification marker on disk
    // clears a stale disqualification on the same running agent.
    let marker_path = root.join(".flare-verified.json");
    match fs::symlink_metadata(&marker_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => buf.push(0),
        Err(_) => buf.push(2),
        Ok(meta) => {
            buf.push(1);
            buf.extend_from_slice(&meta.dev().to_le_bytes());
            buf.extend_from_slice(&meta.ino().to_le_bytes());
            buf.extend_from_slice(&meta.len().to_le_bytes());
            buf.extend_from_slice(&meta.mtime().to_le_bytes());
            buf.extend_from_slice(&meta.mtime_nsec().to_le_bytes());
            buf.extend_from_slice(&meta.ctime().to_le_bytes());
            buf.extend_from_slice(&meta.ctime_nsec().to_le_bytes());
            if !meta.file_type().is_file() {
                buf.push(3);
            } else {
                match crate::distribution::read_regular_file_bounded(
                    &marker_path,
                    crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                ) {
                    Ok(data) => {
                        buf.push(1);
                        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
                        buf.extend_from_slice(&data);
                    }
                    Err(_) => buf.push(2),
                }
            }
        }
    }
    Some(EntryDiskIdentity {
        dir_dev: dir_meta.dev(),
        dir_ino: dir_meta.ino(),
        tree_digest: flare_helios::core::protection::sha256(&buf),
    })
}

/// Parsed Orbit cache directory `<export>-<len>` or `<export>-<len>-rank<R>`.
struct ParsedOrbitDirectory<'a> {
    export: &'a str,
    primary_length: u64,
    rank: Option<usize>,
}

/// Parse `<export>-rank<R>` selector (written by `distribution::receive_rank`) into `(<export>, R)`.
fn parse_rank_selector(selector: &str) -> Option<(&str, usize)> {
    let (export, rank_str) = selector.rsplit_once("-rank")?;
    if export.is_empty() {
        return None;
    }
    let rank: usize = rank_str.parse().ok()?;
    Some((export, rank))
}

/// Parse an Orbit cache directory name (`<export>-<len>` or `<export>-<len>-rank<R>`).
fn parse_orbit_directory(directory: &str) -> Option<ParsedOrbitDirectory<'_>> {
    let (base, rank) = match parse_rank_selector(directory) {
        Some((prefix, rank)) => (prefix, Some(rank)),
        None => (directory, None),
    };
    let (export, len_str) = base.rsplit_once('-')?;
    if export.is_empty() {
        return None;
    }
    Some(ParsedOrbitDirectory {
        export,
        primary_length: len_str.parse().ok()?,
        rank,
    })
}

/// Build a valid `helios::core::cache` entry ID (`1..=128` chars in `[A-Za-z0-9._+-]`).
fn orbit_entry_id(platform: &str, tensor_parallel: u32, directory: &str) -> String {
    let sanitized: String = directory
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '+' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = sanitized.trim_start_matches('.');
    let raw = if !platform.is_empty() && tensor_parallel > 0 {
        format!("{platform}-tp{tensor_parallel}-{trimmed}")
    } else if !trimmed.is_empty() {
        format!("orbit-{trimmed}")
    } else {
        "orbit-core".to_owned()
    };
    let mut id: String = raw.chars().take(112).collect();
    if id.is_empty() || id.starts_with('.') {
        id = "orbit-core".to_owned();
    }
    id
}

/// Move all non-hidden files from `source_root` into `dest_root`, renaming `primary_name` at the
/// root to `model.safetensors`, and return the sorted entry-relative filenames.
fn move_staged_tree(
    source_root: &Path,
    relative: &Path,
    dest_root: &Path,
    primary_name: &str,
    files: &mut Vec<String>,
) -> Result<(), Failure> {
    let current = if relative.as_os_str().is_empty() {
        source_root.to_path_buf()
    } else {
        source_root.join(relative)
    };
    for item in fs::read_dir(&current)? {
        let item = item?;
        let name = item.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let rel = if relative.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            relative.join(&name)
        };
        let src = item.path();
        if src.is_dir() {
            move_staged_tree(source_root, &rel, dest_root, primary_name, files)?;
        } else if src.is_file() {
            let dest_rel = if relative.as_os_str().is_empty() && name_str == primary_name {
                PathBuf::from("model.safetensors")
            } else {
                rel
            };
            let dst = dest_root.join(&dest_rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::rename(&src, &dst)?;
            files.push(dest_rel.to_string_lossy().into_owned());
        }
    }
    if relative.as_os_str().is_empty() {
        files.sort();
    }
    Ok(())
}

/// Collect regular non-hidden file entries and total allocated disk bytes under `root`.
fn entry_inventory(root: &Path, relative: &Path, files: &mut Vec<Value>, bytes: &mut u64) {
    use std::os::unix::fs::MetadataExt;
    let current = if relative.as_os_str().is_empty() {
        root.to_path_buf()
    } else {
        root.join(relative)
    };
    let Ok(entries) = fs::read_dir(&current) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            if !name.starts_with('.') {
                let rel = if relative.as_os_str().is_empty() {
                    PathBuf::from(&name)
                } else {
                    relative.join(&name)
                };
                entry_inventory(root, &rel, files, bytes);
            }
            continue;
        }
        *bytes += metadata.blocks() * 512;
        if !name.starts_with('.') {
            let display = if relative.as_os_str().is_empty() {
                name
            } else {
                relative.join(&name).to_string_lossy().into_owned()
            };
            files.push(json!({"name": display, "size": metadata.len()}));
        }
    }
}

fn canonical_core_cache(path: PathBuf) -> Result<PathBuf, Failure> {
    let _ = CacheRoot::open(&path).map_err(|e| Failure::from(e.to_string()))?;
    Ok(fs::canonicalize(&path)?)
}

fn entry_file_path(entry: &CacheEntry, primary: &str, name: &str) -> PathBuf {
    if name == primary {
        entry.directory().join("model.safetensors")
    } else {
        entry.directory().join(name)
    }
}

impl Agent {
    pub fn new(dir: AgentDir, cache: PathBuf) -> Result<Self, Failure> {
        let mut agent =
            Self::with_fakes(dir, cache, Box::new(verify_core), Box::new(gpu::enumerate))?;
        agent.verify_envelope_on_run = true;
        Ok(agent)
    }

    /// An agent verifying fetched cores with `verifier` and enumerating GPUs with `gpus`
    /// instead of Helios and NVML.
    pub fn with_fakes(
        dir: AgentDir,
        cache: PathBuf,
        verifier: Verifier,
        gpus: Gpus,
    ) -> Result<Self, Failure> {
        let key = dir.key()?;
        for directory in ["bin", "publishers"] {
            fs::create_dir_all(cache.join(directory))?;
        }
        let core_cache = canonical_core_cache(cache::cores_directory(&cache))?;
        let agent = Self {
            dir,
            key,
            cache,
            core_cache,
            name: super::hostname(),
            hub_cache: None,
            roce: Selection::default(),
            preparation_checkout: None,
            executable: std::env::current_exe()?,
            pins: Pins::default(),
            groups: Mutex::new(Vec::new()),
            exclusive_ops: Arc::new(Mutex::new(ExclusiveOps::default())),
            mdns: Mutex::new(None),
            fabric_cache: Mutex::new(None),
            spawner: RankSpawner::new(),
            verifier,
            verify_envelope_on_run: false,
            gpus,
            sampled_gpus: Mutex::new(None),
            unusable_canonical: Mutex::new(std::collections::HashMap::new()),
            #[cfg(test)]
            fabric_endpoints: None,
            #[cfg(test)]
            prepare_identity: None,
            #[cfg(test)]
            prepare_runner: None,
            #[cfg(test)]
            fabric_prober: None,
            #[cfg(test)]
            download_requests: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        agent.init_core_cache()?;
        Ok(agent)
    }

    /// Override the managed `helios::core::cache::Root` from `--core-cache` or `[paths].core_cache`.
    pub fn with_core_cache(mut self, core_cache: PathBuf) -> Result<Self, Failure> {
        self.core_cache = canonical_core_cache(core_cache)?;
        self.init_core_cache()?;
        Ok(self)
    }

    /// Set the host-local preparation checkout from `[preparation] checkout`.
    pub fn with_preparation_checkout(mut self, checkout: Option<PathBuf>) -> Self {
        self.preparation_checkout = checkout;
        self
    }

    #[cfg(test)]
    pub fn with_fabric_endpoints(mut self, endpoints: Vec<u8>) -> Self {
        self.fabric_endpoints = Some(endpoints);
        self
    }

    #[cfg(test)]
    pub fn with_prepare_hooks(
        mut self,
        identity: String,
        runner: impl Fn(
            usize,
            usize,
            &str,
            Option<&str>,
            Option<u32>,
            &Path,
            &[String],
        ) -> Result<(Vec<String>, i32), Failure>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.prepare_identity = Some(identity);
        self.prepare_runner = Some(Arc::new(runner));
        self
    }

    #[cfg(test)]
    pub fn download_request_count(&self) -> usize {
        self.download_requests
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    #[cfg(test)]
    pub fn with_fabric_prober(
        mut self,
        prober: impl Fn(
            &[super::phase2::RailProbeTarget],
            &[u8],
        ) -> Vec<super::phase2::RailProbeOutcome>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.fabric_prober = Some(Arc::new(prober));
        self
    }

    #[cfg(test)]
    pub fn spawn_test_group(
        self: &Arc<Self>,
        id: &str,
        name: &str,
        rank: usize,
        gpus: Vec<String>,
        spec_digest: Option<String>,
        owner: Option<String>,
    ) -> Arc<Group> {
        let mut command = Command::new("sleep");
        command
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        unsafe {
            command.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }
        let mut child = command.spawn().expect("spawn sleep");
        let group = Arc::new(Group {
            id: id.to_owned(),
            name: name.to_owned(),
            rank,
            single_host: true,
            core: "/test/model.safetensors".into(),
            spec_digest,
            owner,
            world_size: Some(1),
            rank_bytes: Some(40 << 30),
            gpus,
            pid: child.id() as i32,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: None,
            api_url: None,
            api_key_file: None,
            config_file: None,
            started: Instant::now(),
            metrics: Mutex::new(None),
            sleep_state: Mutex::new(GroupSleepState::Awake),
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
        });
        self.groups.lock().unwrap().push(group.clone());
        let watched = group.clone();
        thread::spawn(move || {
            let status = child.wait();
            let _reap = watched.reap.lock().unwrap();
            watched.exited.store(true, Ordering::Release);
            let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
            watched.finish(code);
        });
        group
    }

    fn fabric_record(&self) -> Result<Vec<u8>, Failure> {
        #[cfg(test)]
        if let Some(endpoints) = &self.fabric_endpoints {
            return Ok(endpoints.clone());
        }
        let now = Instant::now();
        if let Some((cached_at, raw)) = self.fabric_cache.lock().unwrap().as_ref()
            && now.saturating_duration_since(*cached_at) < Duration::from_secs(5)
        {
            return Ok(raw.clone());
        }
        let raw = super::fabric::discover(&self.roce)?;
        *self.fabric_cache.lock().unwrap() = Some((Instant::now(), raw.clone()));
        Ok(raw)
    }

    /// Atomically admit a Phase 2 exclusive operation (`PREPARE` or `FABRIC_CHECK`) under the
    /// `groups` lock so it cannot race with serving `RUN` or another exclusive operation.
    fn acquire_exclusive(&self, kind: ExclusiveKind) -> Result<ExclusiveOpGuard, Failure> {
        let groups = self.groups.lock().unwrap();
        if groups.iter().any(|group| group.running()) {
            return Err(match kind {
                ExclusiveKind::FabricCheck => {
                    "fabric check requires a node with no running group".into()
                }
                ExclusiveKind::Prepare => {
                    "preparation requires a node with no running group".into()
                }
            });
        }
        let mut ops = self.exclusive_ops.lock().unwrap();
        match kind {
            ExclusiveKind::Prepare => {
                if ops.prepares > 0 || ops.checks > 0 {
                    return Err(
                        "another preparation or fabric check is already active on this node".into(),
                    );
                }
                ops.prepares += 1;
            }
            ExclusiveKind::FabricCheck => {
                if ops.prepares > 0 {
                    return Err("fabric check cannot run while preparation is active".into());
                }
                ops.checks += 1;
            }
        }
        Ok(ExclusiveOpGuard {
            ops: self.exclusive_ops.clone(),
            kind,
        })
    }

    fn mdns_endpoint(&self, address: std::net::SocketAddr) -> flare::mdns::AgentEndpoint {
        let paired = self.dir.controllers().ok().flatten().is_some();
        let gpu = (self.gpus)()
            .ok()
            .and_then(|gpus| gpus.into_iter().next().map(|g| g.name))
            .unwrap_or_default();
        let rails = self
            .fabric_record()
            .map(|raw| flare::mdns::format_rails_txt(&raw))
            .unwrap_or_default();
        flare::mdns::AgentEndpoint {
            address,
            name: self.name.clone(),
            version: PROTOCOL_VERSION,
            fingerprint: self.key.public().fingerprint(),
            paired,
            gpu,
            rails,
        }
    }

    /// Refresh the live `_flare-agent._tcp.local.` TXT record (for example after pairing or
    /// controller-set changes) so `flare orbit discover` reflects the updated pairing state.
    pub fn refresh_mdns(&self) {
        let addr = {
            let guard = self.mdns.lock().unwrap();
            guard.as_ref().map(|(addr, _)| *addr)
        };
        let Some(addr) = addr else {
            return;
        };
        let endpoint = self.mdns_endpoint(addr);
        if let Some((_, adv)) = self.mdns.lock().unwrap().as_mut()
            && let Err(error) = adv.update(&endpoint)
        {
            eprintln!("could not refresh agent mDNS advertisement: {error}");
        }
    }

    fn init_core_cache(&self) -> Result<(), Failure> {
        let _ = self.core_root()?;
        let staging_cores = cache::cores_directory(&self.staging_root());
        fs::create_dir_all(&staging_cores)?;
        for removed in cache::evict(&staging_cores, &self.pins)? {
            eprintln!("removed abandoned staging {}", removed.display());
        }
        Ok(())
    }

    /// Isolated staging area on the same filesystem as `core_cache` for in-flight `PUT` and
    /// `TRANSFER` assembly before verification and publication into `helios::core::cache::Root`.
    pub(crate) fn staging_root(&self) -> PathBuf {
        self.core_cache.join("staging").join("orbit")
    }

    pub(crate) fn core_root(&self) -> Result<CacheRoot, Failure> {
        CacheRoot::open(&self.core_cache).map_err(|e| Failure::from(e.to_string()))
    }

    /// Resolve a published verified Orbit or serving-bootstrap entry in `core_cache`.
    #[cfg(test)]
    pub(crate) fn resolve_orbit_entry(
        &self,
        directory: &str,
    ) -> Result<Option<CacheEntry>, Failure> {
        self.resolve_orbit_entry_matching(directory, None)
    }

    /// Resolve a published verified Orbit or serving-bootstrap entry in `core_cache`, requiring
    /// its recorded signed envelope digest to match `expected_envelope` when provided.
    pub(crate) fn resolve_orbit_entry_matching(
        &self,
        directory: &str,
        expected_envelope: Option<[u8; 32]>,
    ) -> Result<Option<CacheEntry>, Failure> {
        let root = self.core_root()?;
        let matches = |record: &helios_cache::SourceRef| -> bool {
            match expected_envelope {
                None => true,
                Some(expected) => record.expected_envelope() == Some(expected),
            }
        };
        if let Some((record, entry)) = root
            .resolve_source_ref_record(&format!("orbit:{directory}"))
            .map_err(|e| Failure::from(e.to_string()))?
            && matches(&record)
            && !self.is_entry_disqualified(&entry)
        {
            return Ok(Some(entry));
        }
        if let Some(parsed) = parse_orbit_directory(directory)
            && let Some(rank) = parsed.rank
            && let Some((record, entry)) = root
                .resolve_source_ref_record(&format!("{}-rank{rank}", parsed.export))
                .map_err(|e| Failure::from(e.to_string()))?
            && matches(&record)
            && !self.is_entry_disqualified(&entry)
        {
            return Ok(Some(entry));
        }
        Ok(None)
    }

    fn is_entry_disqualified(&self, entry: &CacheEntry) -> bool {
        let key = (entry.model().to_owned(), entry.id().to_owned());
        let mut recorded = {
            let guard = self.unusable_canonical.lock().unwrap();
            let Some(rec) = guard.get(&key) else {
                return false;
            };
            rec.clone()
        };
        for _ in 0..2 {
            let Some(current) = entry_disk_identity(entry) else {
                return true;
            };
            if current == recorded {
                return true;
            }
            let mut guard = self.unusable_canonical.lock().unwrap();
            match guard.get(&key) {
                None => return false,
                Some(live) if *live == recorded => {
                    guard.remove(&key);
                    return false;
                }
                Some(live) if *live == current => return true,
                Some(live) => {
                    // Another thread updated the record while we walked the tree; re-sample
                    // against the newer identity outside the lock.
                    recorded = live.clone();
                }
            }
        }
        true
    }

    fn disqualify_entry(&self, entry: &CacheEntry) {
        if let Some(identity) = entry_disk_identity(entry) {
            self.unusable_canonical
                .lock()
                .unwrap()
                .insert((entry.model().to_owned(), entry.id().to_owned()), identity);
        }
    }

    /// Find an already-published complete payload-format entry in `core_cache/models/` whose
    /// signed envelope, primary byte length, and ready deployment closure match the request.
    ///
    /// Partial rank slices, entries disqualified by prior verification failures, and entries with
    /// missing or header-corrupt companions are excluded.
    pub(crate) fn find_complete_entry_by_envelope(
        &self,
        directory: &str,
        expected_envelope: [u8; 32],
        tensor_parallel: Option<u32>,
        deployment_id: Option<&str>,
    ) -> Result<Option<CacheEntry>, Failure> {
        let Some(expected_primary_len) =
            parse_orbit_directory(directory).map(|parsed| parsed.primary_length)
        else {
            return Ok(None);
        };
        let root = self.core_root()?;
        for model in root.models().map_err(|e| Failure::from(e.to_string()))? {
            for version in root.versions(&model).map_err(|e| Failure::from(e.to_string()))? {
                let Ok(entry) = root.entry(&model, &version) else {
                    continue;
                };
                if self.is_entry_disqualified(&entry) {
                    continue;
                }
                let primary = entry.directory().join("model.safetensors");
                if !fs::metadata(&primary)
                    .is_ok_and(|m| m.is_file() && m.len() == expected_primary_len)
                {
                    continue;
                }
                let Ok(metadata) = flare_helios::core::reader::Metadata::open(&primary) else {
                    continue;
                };
                if flare_helios::core::protection::sha256(&metadata.envelope) != expected_envelope {
                    continue;
                }
                // Guard against sparse peer slices across all payload layouts (packed primaries,
                // hybrid primaries, and multi-tensor external companions): fail closed on any
                // unreadable, non-regular, partial, or stale `.flare-verified.json`
                // marker and on unmarked peer-ref entries lacking a `-complete` ref.
                match fs::symlink_metadata(
                    entry
                        .directory()
                        .join(crate::distribution::RANK_SLICE_MARKER),
                ) {
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    _ => continue,
                }
                let marker_path = entry.directory().join(".flare-verified.json");
                match crate::distribution::read_regular_file_bounded(
                    &marker_path,
                    crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                ) {
                    Ok(bytes) => {
                        let Ok(marker) =
                            serde_json::from_slice::<crate::distribution::VerifiedMarker>(&bytes)
                        else {
                            continue;
                        };
                        let all_files_whole = !marker.files.is_empty()
                            && marker.files.iter().all(|file| {
                                file.ranges.as_deref().is_some_and(|cov| {
                                    crate::distribution::ranges_cover(cov, &[(0, file.size)])
                                })
                            });
                        if marker.version != 2
                            || marker.rank != 0
                            || !marker.complete
                            || !all_files_whole
                            || !crate::distribution::verified_marker_files_match_disk(
                                entry.directory(),
                                &marker,
                            )
                        {
                            continue;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        // A single-tensor-per-companion layout is never sparse (and
                        // `all_companions_valid` below proves every rank's companion file is
                        // present), so prior peer reuse on a canonical download must not hide it.
                        // Layouts with embedded payloads (packed/hybrid primaries) or shared
                        // multi-tensor external companions can be sparse, so fail closed on any
                        // unmarked peer-ref entry lacking a `-complete` ref.
                        let mut companion_counts: std::collections::HashMap<&str, usize> =
                            std::collections::HashMap::new();
                        let mut has_sparse_capable_file = false;
                        for location in &metadata.locations.locations {
                            if location.file.is_empty() {
                                has_sparse_capable_file = true;
                                break;
                            }
                            let count = companion_counts.entry(location.file.as_str()).or_insert(0);
                            *count += 1;
                            if *count > 1 {
                                has_sparse_capable_file = true;
                                break;
                            }
                        }
                        if has_sparse_capable_file {
                            let Ok(refs) = root.entry_source_refs(&entry) else {
                                continue;
                            };
                            let has_peer_ref = refs.iter().any(|r| {
                                parse_rank_selector(r.selector()).is_some()
                                    || r.selector()
                                        .strip_prefix("orbit:")
                                        .and_then(parse_orbit_directory)
                                        .and_then(|parsed| parsed.rank)
                                        .is_some_and(|rank| rank > 0)
                            });
                            let has_complete_ref =
                                refs.iter().any(|r| r.selector().ends_with("-complete"));
                            let entry_id_is_peer = entry.id().split('-').any(|seg| {
                                seg.strip_prefix("rank")
                                    .and_then(|n| n.parse::<usize>().ok())
                                    .is_some_and(|r| r > 0)
                            });
                            if (has_peer_ref || entry_id_is_peer) && !has_complete_ref {
                                continue;
                            }
                            let is_selected_default =
                                root.ref_entry(entry.model()).ok().flatten().as_deref()
                                    == Some(entry.id());
                            if !(has_complete_ref || !refs.is_empty() || is_selected_default) {
                                continue;
                            }
                        }
                    }
                    Err(_) => continue,
                }
                if !entry_matches_tensor_parallel(
                    &root,
                    &entry,
                    tensor_parallel,
                    deployment_id,
                    TensorParallelPolicy::RequirePayloadReady,
                ) {
                    continue;
                }
                // Group located tensors by companion path so each shared companion container header
                // is opened and decoded once per canonical lookup instead of once per tensor.
                let mut primary_tensors: Vec<&str> = Vec::new();
                let mut companion_tensors: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
                for location in &metadata.locations.locations {
                    if location.file.is_empty() {
                        primary_tensors.push(location.tensor.as_str());
                    } else {
                        companion_tensors
                            .entry(location.file.as_str())
                            .or_default()
                            .push(location.tensor.as_str());
                    }
                }
                let all_companions_valid = primary_tensors
                    .iter()
                    .all(|tensor| metadata.primary().tensor(tensor).is_ok())
                    && companion_tensors.into_iter().all(|(file, tensors)| {
                        let path = entry.directory().join(file);
                        #[cfg(test)]
                        CANONICAL_COMPANION_OPENS.with(|c| c.set(c.get() + 1));
                        let Ok(container) = flare_helios::core::container::Container::open(&path)
                        else {
                            return false;
                        };
                        tensors.iter().all(|tensor| container.tensor(tensor).is_ok())
                    });
                if all_companions_valid {
                    return Ok(Some(entry));
                }
            }
        }
        Ok(None)
    }

    fn publish_orbit_source_refs(
        root: &CacheRoot,
        entry: &CacheEntry,
        grant: &Grant,
        rank: usize,
        directory: &str,
        envelope: [u8; 32],
    ) -> Result<(), Failure> {
        root.publish_source_ref(
            &format!("orbit:{directory}"),
            &grant.core.export,
            entry,
            envelope,
        )
        .map_err(|e| Failure::from(e.to_string()))?;
        if rank > 0 {
            root.publish_source_ref(
                &format!("{}-rank{rank}", grant.core.export),
                &grant.core.export,
                entry,
                envelope,
            )
            .map_err(|e| Failure::from(e.to_string()))?;
        } else {
            root.publish_source_ref(
                &format!("{}-complete", grant.core.export),
                &grant.core.export,
                entry,
                envelope,
            )
            .map_err(|e| Failure::from(e.to_string()))?;
        }
        Ok(())
    }

    /// Move `staged_dir` into an exclusively-locked Helios staging tree, run `verify` in place
    /// (preserving `ctime` across verification and cold-adoption hardlinking), deduplicate
    /// companions into `blobs/`, commit, and publish Orbit + rank source refs.
    #[allow(clippy::too_many_arguments)]
    fn publish_verified_orbit_entry(
        &self,
        staged_dir: &Path,
        grant: &Grant,
        rank: usize,
        directory: &str,
        model_id: &str,
        hardware: &str,
        tensor_parallel: u32,
        envelope: [u8; 32],
        file_ranges: &BTreeMap<String, Vec<(u64, u64)>>,
        verify: impl FnOnce(&Path) -> Result<Option<VerifiedCoreMeta>, Failure>,
    ) -> Result<CacheEntry, Failure> {
        let root = self.core_root()?;
        let model_key =
            helios_cache::model_key(model_id).unwrap_or_else(|_| "orbit".to_owned());
        let base_id = orbit_entry_id(hardware, tensor_parallel, directory);
        let staging = match root.stage_named(&model_key, &base_id) {
            Ok(staging) => staging,
            Err(_) => {
                let suffix = hex(&super::random(4)?);
                let unique = format!("{base_id}-{suffix}");
                root.stage_named(&model_key, &unique)
                    .map_err(|e| Failure::from(e.to_string()))?
            }
        };
        let mut entry_files = Vec::new();
        if let Err(error) = move_staged_tree(
            staged_dir,
            Path::new(""),
            staging.directory(),
            grant.primary(),
            &mut entry_files,
        ) {
            staging.abort();
            return Err(error);
        }
        let staged_primary = staging.directory().join("model.safetensors");
        let verified_meta = match verify(&staged_primary) {
            Ok(Some(meta)) if meta.envelope == envelope => meta,
            Ok(Some(_)) => {
                staging.abort();
                return Err(
                    "staged core signed envelope changed during in-staging verification".into(),
                );
            }
            Ok(None) => {
                staging.abort();
                return Err("in-staging core verification returned no metadata".into());
            }
            Err(error) => {
                staging.abort();
                return Err(error);
            }
        };
        let verified_deployment = verified_meta
            .deployment_id
            .clone()
            .or_else(|| grant.core.deployment_id.clone());
        let verified_tp = (verified_meta.tensor_parallel > 0)
            .then_some(verified_meta.tensor_parallel)
            .or(grant.core.tensor_parallel);
        let verified_payloads = verified_meta.verified_payloads;
        if let Err(error) =
            root.deduplicate_staged_payloads_verified(&staging, &verified_payloads)
        {
            staging.abort();
            return Err(Failure::from(error.to_string()));
        }
        let marker_files: Vec<crate::distribution::VerifiedFileRanges> = entry_files
            .iter()
            .map(|name| (name.clone(), file_ranges.get(name).cloned()))
            .collect();
        let complete = rank == 0
            && !marker_files.is_empty()
            && marker_files.iter().all(|(name, ranges)| {
                fs::metadata(staging.directory().join(name))
                    .ok()
                    .is_some_and(|m| {
                        ranges.as_deref().is_some_and(|cov| {
                            crate::distribution::ranges_cover(cov, &[(0, m.len())])
                        })
                    })
            });
        if !complete
            && let Err(error) =
                crate::distribution::write_rank_slice_marker(staging.directory(), rank)
        {
            staging.abort();
            return Err(Failure::from(error.to_string()));
        }
        let entry = staging.commit().map_err(|e| Failure::from(e.to_string()))?;
        let _ = fs::remove_dir_all(staged_dir);
        let marker_result = (|| -> Result<(), Failure> {
            crate::distribution::write_metadata_file_atomic(
                entry.directory(),
                VERIFIED,
                format!("{} {}\n", grant.primary(), grant.core.length).as_bytes(),
            )?;
            crate::distribution::write_verified_marker_for(
                entry.directory(),
                envelope,
                &grant.core.export,
                rank,
                verified_deployment.as_deref(),
                verified_tp,
                complete,
                &marker_files,
            )?;
            Ok(())
        })();
        if let Err(error) = marker_result {
            let model = entry.model().to_owned();
            let id = entry.id().to_owned();
            drop(entry);
            let _ = root.remove(&model, &id, false);
            return Err(error);
        }
        if let Err(error) =
            Self::publish_orbit_source_refs(&root, &entry, grant, rank, directory, envelope)
        {
            let model = entry.model().to_owned();
            let id = entry.id().to_owned();
            drop(entry);
            let _ = root.remove(&model, &id, false);
            return Err(error);
        }
        Ok(entry)
    }

    /// Commit a verified staged directory into `helios::core::cache::Root` and publish lookup
    /// selectors shared with `distribution::receive_rank`, `orbit cores`, and placement.
    fn publish_orbit_entry(
        &self,
        staged_dir: &Path,
        grant: &Grant,
        rank: usize,
        directory: &str,
        file_ranges: &BTreeMap<String, Vec<(u64, u64)>>,
        verified_meta: Option<VerifiedCoreMeta>,
    ) -> Result<CacheEntry, Failure> {
        let root = self.core_root()?;
        let (
            model_key,
            platform,
            tensor_parallel,
            deployment_id,
            envelope,
            real_core,
            verified_payloads,
        ) = if let Some(verified) = verified_meta {
            let key =
                helios_cache::model_key(&verified.model_id).unwrap_or_else(|_| "orbit".to_owned());
            (
                key,
                verified.hardware,
                verified.tensor_parallel,
                verified
                    .deployment_id
                    .or_else(|| grant.core.deployment_id.clone()),
                verified.envelope,
                true,
                verified.verified_payloads,
            )
        } else {
            let fallback_model = if grant.name.is_empty() {
                grant.core.export.as_str()
            } else {
                grant.name.as_str()
            };
            let key =
                helios_cache::model_key(fallback_model).unwrap_or_else(|_| "orbit".to_owned());
            (
                key,
                String::new(),
                grant
                    .core
                    .tensor_parallel
                    .unwrap_or(grant.members.len() as u32),
                grant.core.deployment_id.clone(),
                grant.core.envelope_digest,
                false,
                helios_cache::VerifiedStagedPayloads::new(),
            )
        };

        let base_id = orbit_entry_id(&platform, tensor_parallel, directory);
        let staging = match root.stage_named(&model_key, &base_id) {
            Ok(staging) => staging,
            Err(_) => {
                let suffix = hex(&super::random(4)?);
                let unique = format!("{base_id}-{suffix}");
                root.stage_named(&model_key, &unique)
                    .map_err(|e| Failure::from(e.to_string()))?
            }
        };
        let mut entry_files = Vec::new();
        let move_result = move_staged_tree(
            staged_dir,
            Path::new(""),
            staging.directory(),
            grant.primary(),
            &mut entry_files,
        );
        if let Err(error) = move_result {
            staging.abort();
            return Err(error);
        }
        if real_core
            && let Err(error) =
                root.deduplicate_staged_payloads_verified(&staging, &verified_payloads)
        {
            staging.abort();
            return Err(Failure::from(error.to_string()));
        }
        let marker_files: Vec<crate::distribution::VerifiedFileRanges> = entry_files
            .iter()
            .map(|name| (name.clone(), file_ranges.get(name).cloned()))
            .collect();
        let complete = rank == 0
            && !marker_files.is_empty()
            && marker_files.iter().all(|(name, ranges)| {
                fs::metadata(staging.directory().join(name))
                    .ok()
                    .is_some_and(|m| {
                        ranges.as_deref().is_some_and(|cov| {
                            crate::distribution::ranges_cover(cov, &[(0, m.len())])
                        })
                    })
            });
        if !complete
            && let Err(error) =
                crate::distribution::write_rank_slice_marker(staging.directory(), rank)
        {
            staging.abort();
            return Err(Failure::from(error.to_string()));
        }
        let entry = staging.commit().map_err(|e| Failure::from(e.to_string()))?;
        let _ = fs::remove_dir_all(staged_dir);
        let marker_result = (|| -> Result<(), Failure> {
            crate::distribution::write_metadata_file_atomic(
                entry.directory(),
                VERIFIED,
                format!("{} {}\n", grant.primary(), grant.core.length).as_bytes(),
            )?;
            if real_core {
                crate::distribution::write_verified_marker_for(
                    entry.directory(),
                    envelope,
                    &grant.core.export,
                    rank,
                    deployment_id.as_deref(),
                    (tensor_parallel > 0).then_some(tensor_parallel),
                    complete,
                    &marker_files,
                )?;
            }
            Ok(())
        })();
        if let Err(error) = marker_result {
            let model = entry.model().to_owned();
            let id = entry.id().to_owned();
            drop(entry);
            let _ = root.remove(&model, &id, false);
            return Err(error);
        }
        Self::publish_orbit_source_refs(&root, &entry, grant, rank, directory, envelope)?;
        Ok(entry)
    }

    /// Select the host-local Hugging Face cache from the agent process's own configuration.
    fn with_hub_cache(mut self, hub_cache: Option<PathBuf>) -> Self {
        self.hub_cache = hub_cache;
        self
    }

    /// Select the RoCE devices for fabric transfers from the agent process's own configuration,
    /// the devices serving ranks on this host route over.
    fn with_roce(mut self, roce: Selection) -> Self {
        self.roce = roce;
        self
    }

    /// Read the GPUs and every running rank zero's metrics once.
    pub fn sample(&self) {
        if let Ok(gpus) = (self.gpus)() {
            *self.sampled_gpus.lock().unwrap() = Some((now_millis(), gpus));
        }
        for group in self.groups().iter().filter(|g| g.running()) {
            group.scrape();
        }
    }

    /// The METRICS reply: the sampled GPUs with their holders, and every group with its latest
    /// metrics document.
    fn metrics(&self) -> Value {
        let groups = self.groups();
        let (gpus_at, gpus) = self
            .sampled_gpus
            .lock()
            .unwrap()
            .clone()
            .unwrap_or((0, Vec::new()));
        json!({
            "at": now_millis(),
            "gpus_at": gpus_at,
            "gpus": gpus
                .iter()
                .map(|gpu| {
                    let holder = groups
                        .iter()
                        .find(|g| {
                            g.running()
                                && !g.can_share_standby_gpus()
                                && g.gpus.contains(&gpu.uuid)
                        })
                        .map(|g| g.id.clone());
                    let sleeping_groups: Vec<String> = groups
                        .iter()
                        .filter(|g| g.running() && g.is_sleeping() && g.gpus.contains(&gpu.uuid))
                        .map(|g| g.id.clone())
                        .collect();
                    let mut value = serde_json::to_value(gpu).unwrap_or(Value::Null);
                    value["group"] = holder.into();
                    value["sleeping_groups"] = sleeping_groups.into();
                    value
                })
                .collect::<Vec<_>>(),
            "groups": groups
                .iter()
                .map(|g| {
                    let (metrics_at, metrics) = g
                        .metrics
                        .lock()
                        .unwrap()
                        .clone()
                        .map_or((Value::Null, Value::Null), |(at, m)| (at.into(), m));
                    json!({
                        "id": g.id,
                        "name": g.name,
                        "rank": g.rank,
                        "gpus": g.gpus,
                        "running": g.running(),
                        "sleeping": g.is_sleeping(),
                        "sleep_level": g.sleep_level(),
                        "exit": g.exit(),
                        "uptime_seconds": g.started.elapsed().as_secs(),
                        "metrics_at": metrics_at,
                        "metrics": metrics,
                    })
                })
                .collect::<Vec<_>>(),
        })
    }

    pub fn hello(&self) -> Result<Hello, Failure> {
        Ok(Hello {
            version: PROTOCOL_VERSION,
            kind: "node".into(),
            name: self.name.clone(),
            public_key: self.key.public().to_hex(),
            controllers_revision: self.dir.controllers()?.map_or(0, |(_, set)| set.revision),
            free_bytes: free_bytes(&self.core_cache),
            executable: Some(self.executable.clone()),
            download_progress: true,
            roce_hairpin: true,
            sleep: true,
            sparse_transfer: true,
        })
    }

    fn is_controller(&self, key: &PublicKey) -> Result<bool, Failure> {
        Ok(self
            .dir
            .controllers()?
            .is_some_and(|(_, set)| set.contains(key)))
    }

    /// Verify a grant against this node's controllers and reject expired grants.
    fn grant(&self, signed: &Value) -> Result<Grant, Failure> {
        Ok(self.grant_with_signer(signed)?.0)
    }

    fn grant_with_signer(&self, signed: &Value) -> Result<(Grant, String), Failure> {
        let signed: Signed = serde_json::from_value(signed.clone())?;
        let Some((_, set)) = self.dir.controllers()? else {
            return Err("this node is not paired with any controller".into());
        };
        let grant: Grant = signed.verify(|k| set.contains(k))?;
        if grant.members.is_empty() || grant.core.files.is_empty() {
            return Err("grant names no members or files".into());
        }
        if !grant.current(now()) {
            return Err(GRANT_EXPIRED.into());
        }
        Ok((grant, signed.signer))
    }

    fn groups(&self) -> Vec<Arc<Group>> {
        let mut groups = self.groups.lock().unwrap();
        // The sampler calls this even when no controller is connected or launching work.
        prune_groups(&mut groups, Instant::now());
        groups.clone()
    }

    /// The group a request names, or the only group when it names none.
    fn find_group(&self, id: Option<&str>) -> Result<Arc<Group>, Failure> {
        let groups = self.groups();
        match id {
            Some(id) => groups
                .iter()
                .find(|g| g.id == id)
                .cloned()
                .ok_or_else(|| format!("group {id} is not on this node").into()),
            None => match groups.as_slice() {
                [] => Err("no group has run on this node".into()),
                [only] => Ok(only.clone()),
                several => Err(format!(
                    "several groups are on this node; name one: {}",
                    several
                        .iter()
                        .map(|g| g.id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
                .into()),
            },
        }
    }

    /// Verified Orbit and serving-bootstrap core entries in `core_cache`.
    fn cores(&self) -> Vec<Value> {
        let Ok(root) = self.core_root() else {
            return Vec::new();
        };
        let Ok(refs) = root.source_refs() else {
            return Vec::new();
        };
        let mut by_name: BTreeMap<String, CacheEntry> = BTreeMap::new();
        let mut orbit_entries: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        for reference in &refs {
            let Some(name) = reference.selector().strip_prefix("orbit:") else {
                continue;
            };
            if let Ok(Some((_, entry))) = root.resolve_source_ref_record(reference.selector()) {
                orbit_entries.insert((entry.model().to_owned(), entry.id().to_owned()));
                by_name.entry(name.to_owned()).or_insert(entry);
            }
        }
        for reference in &refs {
            if reference.selector().starts_with("orbit:") {
                continue;
            }
            let Some((export, rank)) = parse_rank_selector(reference.selector()) else {
                continue;
            };
            if let Ok(Some((_, entry))) = root.resolve_source_ref_record(reference.selector()) {
                if orbit_entries.contains(&(entry.model().to_owned(), entry.id().to_owned())) {
                    continue;
                }
                let Ok(meta) = fs::metadata(entry.directory().join("model.safetensors")) else {
                    continue;
                };
                let name = format!("{export}-{}-rank{rank}", meta.len());
                by_name.entry(name).or_insert(entry);
            }
        }
        let mut cores = Vec::with_capacity(by_name.len());
        for (name, entry) in &by_name {
            let directory = entry.directory();
            let mut files = Vec::new();
            let mut bytes = 0u64;
            entry_inventory(directory, Path::new(""), &mut files, &mut bytes);
            let rank_verified = parse_orbit_directory(name)
                .and_then(|parsed| parsed.rank)
                .filter(|&rank| rank > 0)
                .is_some_and(|rank| directory.join(rank_verified_marker(rank)).is_file());
            let verified = directory.join(VERIFIED).is_file()
                || directory.join(".flare-verified.json").is_file()
                || rank_verified;
            cores.push(json!({
                "name": name,
                "files": files,
                "verified": verified,
                "bytes": bytes,
            }));
        }
        // Also report unverified staged directories (e.g. after PUT, before TRANSFER verification).
        if let Ok(entries) = fs::read_dir(cache::cores_directory(&self.staging_root())) {
            let mut staged: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && !p
                            .file_name()
                            .is_none_or(|n| n.to_string_lossy().starts_with('.'))
                })
                .collect();
            staged.sort();
            for directory in staged {
                let name = directory
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                if by_name.contains_key(&name) {
                    continue;
                }
                let mut files = Vec::new();
                let mut bytes = 0u64;
                entry_inventory(&directory, Path::new(""), &mut files, &mut bytes);
                cores.push(json!({
                    "name": name,
                    "files": files,
                    "verified": false,
                    "bytes": bytes,
                }));
            }
        }
        cores
    }
}

/// Serve sessions on `listen` until killed.
pub fn serve(
    listen: &str,
    dir: AgentDir,
    cache: PathBuf,
    core_cache: PathBuf,
    hub_cache: PathBuf,
    roce: Selection,
    preparation_checkout: Option<PathBuf>,
    advertise_mdns: bool,
) -> Result<(), Failure> {
    let listener =
        TcpListener::bind(listen).map_err(|e| format!("cannot listen on {listen}: {e}"))?;
    let agent = Arc::new(
        Agent::new(dir, cache)?
            .with_core_cache(core_cache)?
            .with_hub_cache(Some(hub_cache))
            .with_roce(roce)
            .with_preparation_checkout(preparation_checkout),
    );
    let local_addr = listener.local_addr()?;
    if advertise_mdns {
        let endpoint = agent.mdns_endpoint(local_addr);
        match flare::mdns::AgentAdvertisement::register(&endpoint) {
            Ok(Some(adv)) => {
                *agent.mdns.lock().unwrap() = Some((local_addr, adv));
            }
            Ok(None) => {}
            Err(error) => {
                eprintln!("warning: mDNS agent advertisement disabled: {error}");
            }
        }
    }
    eprintln!(
        "flare agent {} ({}) listening on {}; core cache {}; {}",
        agent.name,
        agent.key.public().fingerprint(),
        local_addr,
        agent.core_cache.display(),
        match agent.dir.controllers()? {
            Some((_, set)) => format!("controller set revision {}", set.revision),
            None => "unpaired".to_owned(),
        }
    );
    serve_on(listener, agent)
}

pub fn serve_on(listener: TcpListener, agent: Arc<Agent>) -> Result<(), Failure> {
    {
        let agent = agent.clone();
        thread::spawn(move || {
            loop {
                agent.sample();
                thread::sleep(SAMPLE_PERIOD);
            }
        });
    }
    let active_sessions = Arc::new(AtomicUsize::new(0));
    let preauth_sessions = Arc::new(AtomicUsize::new(0));
    for connection in listener.incoming() {
        let Ok(stream) = connection else { continue };
        let Some(session_guard) = SlotGuard::try_acquire(&active_sessions, MAX_SESSIONS) else {
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            eprintln!(
                "shedding connection from {peer}: active session limit ({MAX_SESSIONS}) reached"
            );
            drop(stream);
            continue;
        };
        let Some(preauth_guard) = SlotGuard::try_acquire(&preauth_sessions, MAX_PREAUTH_SESSIONS)
        else {
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            eprintln!(
                "shedding connection from {peer}: pre-auth session limit ({MAX_PREAUTH_SESSIONS}) reached"
            );
            drop(stream);
            continue;
        };
        let agent = agent.clone();
        thread::spawn(move || {
            let _session_guard = session_guard;
            let peer = stream
                .peer_addr()
                .map(|a| a.to_string())
                .unwrap_or_default();
            if let Err(error) = session(&agent, stream, Some(preauth_guard)) {
                eprintln!("{peer}: {error}");
            }
        });
    }
    Ok(())
}

fn session(
    agent: &Arc<Agent>,
    stream: TcpStream,
    mut preauth_guard: Option<SlotGuard>,
) -> Result<(), Failure> {
    let mut session = Session::accept(stream, &agent.key)?;
    let hello = exchange_hello(&mut session, &agent.hello()?)?;
    let mut pinned = Pinned::new(&agent.pins);
    // Downloads and staged entries stay leased for this controller session, which is the window in
    // which its transfers read those entries, and drop when the session ends.
    let mut downloads: Vec<CacheEntry> = Vec::new();
    let mut staged_leases: BTreeMap<PathBuf, cache::Lease> = BTreeMap::new();
    let mut session_cache = SessionEntryCache::default();
    let mut timeouts_cleared = false;
    loop {
        if !timeouts_cleared && agent.is_controller(&session.remote())? {
            preauth_guard = None;
            session.clear_timeouts()?;
            timeouts_cleared = true;
        }
        let (tag, length) = match session.read_header() {
            Ok(header) => header,
            Err(_) => return Ok(()),
        };
        let authorized = agent.is_controller(&session.remote())?;
        if authorized && !timeouts_cleared {
            preauth_guard = None;
            session.clear_timeouts()?;
            timeouts_cleared = true;
        }
        let result = match tag {
            frame::PAIR => {
                let request = json_body(&mut session, length)?;
                let reply = pair(agent, &mut session, &hello, &request);
                if reply.is_ok() {
                    agent.refresh_mdns();
                }
                reply
            }
            frame::FETCH => {
                let request = json_body(&mut session, length)?;
                match fetch(
                    agent,
                    &mut session,
                    &mut pinned,
                    &mut preauth_guard,
                    &request,
                ) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            frame::FETCH_FABRIC => {
                let request = json_body(&mut session, length)?;
                match fetch_fabric(
                    agent,
                    &mut session,
                    &mut pinned,
                    &mut preauth_guard,
                    &request,
                ) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            _ if !authorized => Err(format!(
                "{} is not an authorized controller of this node",
                session.remote().fingerprint()
            )
            .into()),
            frame::CONTROLLERS => {
                let record: Signed = serde_json::from_value(json_body(&mut session, length)?)?;
                agent
                    .dir
                    .apply_controllers(&record)
                    .map(|set| json!({"revision": set.revision}).to_string().into_bytes())
            }
            frame::HAVE => {
                let request = json_body(&mut session, length)?;
                have(
                    agent,
                    &mut pinned,
                    &mut downloads,
                    &mut session_cache,
                    &request,
                )
            }
            frame::PUT => put(agent, &mut session, &mut pinned, &mut staged_leases, length),
            frame::TRANSFER => {
                let request = json_body(&mut session, length)?;
                transfer(
                    agent,
                    &mut pinned,
                    &mut downloads,
                    &mut staged_leases,
                    &mut session_cache,
                    &request,
                )
            }
            frame::RUN | frame::ATTACH => {
                let request = json_body(&mut session, length)?;
                let started = if tag == frame::RUN {
                    run(agent, &request)
                } else {
                    attach(agent, &request)
                };
                match started {
                    Ok(group) => {
                        session.ok(json!({"pid": group.pid, "group": group.id})
                            .to_string()
                            .as_bytes())?;
                        return stream_group(&mut session, &group);
                    }
                    Err(error) => Err(error),
                }
            }
            frame::STOP => {
                let request = json_body(&mut session, length)?;
                stop(agent, &request)
            }
            frame::SLEEP | frame::WAKE => {
                let request = json_body(&mut session, length)?;
                if !hello.sleep {
                    Err("controller did not negotiate sleep/wake".into())
                } else if tag == frame::SLEEP {
                    sleep_group(agent, &request)
                } else {
                    wake_group(agent, &request)
                }
            }
            frame::REMOVE => {
                let request = json_body(&mut session, length)?;
                remove(agent, &request)
            }
            frame::STATUS => {
                let request = json_body(&mut session, length)?;
                status(agent, &request)
            }
            frame::FABRIC => {
                session.read_body(length, FRAME_LIMIT)?;
                agent.fabric_record()
            }
            frame::FABRIC_CHECK => {
                let request = json_body(&mut session, length)?;
                fabric_check(agent, &request)
            }
            frame::PREPARE => {
                let request = json_body(&mut session, length)?;
                match request["action"].as_str() {
                    Some("identity") => prepare_identity(agent),
                    Some("start") => match prepare_start(agent, &mut session, &request) {
                        Ok(()) => return Ok(()),
                        Err(error) => Err(error),
                    },
                    other => Err(format!("unknown PREPARE action {other:?}").into()),
                }
            }
            frame::METRICS => {
                session.read_body(length, FRAME_LIMIT)?;
                Ok(agent.metrics().to_string().into_bytes())
            }
            frame::GET => {
                let request = json_body(&mut session, length)?;
                match get(&mut session, &request) {
                    Ok(()) => continue,
                    Err(error) => Err(error),
                }
            }
            frame::STAT => {
                let request = json_body(&mut session, length)?;
                stat(&request)
            }
            frame::DOWNLOAD => {
                #[cfg(test)]
                agent
                    .download_requests
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut request: DownloadRequest =
                    serde_json::from_value(json_body(&mut session, length)?)?;
                request.options = node_download_options(
                    agent.hub_cache.as_deref(),
                    &agent.core_cache,
                    request.options,
                );
                if hello.download_progress {
                    let storage = storage_estimate(&request.options);
                    let counters = flare_helios::core::progress::AcquisitionProgress::new();
                    let observed = counters.clone();
                    let result = watch_download(
                        &observed,
                        move || download(request, Some(counters)),
                        |snapshot| {
                            let body = json!({
                                "downloaded": snapshot.network_bytes,
                                "total": snapshot.network_total,
                                "verified": snapshot.verification_bytes,
                                "storage": storage,
                            });
                            session
                                .write_frame(frame::DOWNLOAD_PROGRESS, &serde_json::to_vec(&body)?)
                        },
                    );
                    match result {
                        Ok((reply, entry)) => {
                            let mut reply: Value = serde_json::from_slice(&reply)?;
                            let snapshot = observed.snapshot();
                            reply["downloaded"] = snapshot.network_bytes.into();
                            reply["total"] = snapshot.network_total.into();
                            reply["verified"] = snapshot.verification_bytes.into();
                            reply["storage"] = serde_json::to_value(storage)?;
                            downloads.push(entry);
                            Ok(serde_json::to_vec(&reply)?)
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    match download(request, None) {
                        Ok((reply, entry)) => {
                            downloads.push(entry);
                            Ok(reply)
                        }
                        Err(error) => Err(error),
                    }
                }
            }
            _ => Err(format!("unknown request {tag}").into()),
        };
        match result {
            Ok(reply) => session.ok(&reply)?,
            Err(error) => {
                session.error(&error.to_string())?;
                return Err(error);
            }
        }
    }
}

fn pair(
    agent: &Agent,
    session: &mut Session,
    hello: &Hello,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    if agent.dir.controllers()?.is_some() {
        return Err("this node is paired; add controllers with `flare orbit controllers add` or run `flare agent reset` on it".into());
    }
    let record: Signed = serde_json::from_value(request["controllers"].clone())
        .map_err(|_| "pairing needs the controller-set record")?;
    if record.signer()? != session.remote() {
        return Err("the controller-set record must be signed by the pairing controller".into());
    }
    let mut reply = json!({
        "name": agent.name,
        "public_key": agent.key.public().to_hex(),
        "fingerprint": agent.key.public().fingerprint(),
    });
    let hash = *session.handshake_hash();
    match (agent.dir.join_code()?, request["proof"].as_str()) {
        (Some(code), Some(proof)) => {
            let expected = hmac_sha256(&code.key, &[b"controller".as_slice(), &hash].concat());
            if !super::constant_time_equal(&super::unhex(proof)?, &expected) {
                return Err("join code proof rejected".into());
            }
            let set = agent.dir.apply_controllers(&record)?;
            agent.dir.consume_join_code()?;
            agent.dir.clear_accept_first();
            reply["proof"] = hex(&hmac_sha256(
                &code.key,
                &[b"node".as_slice(), &hash].concat(),
            ))
            .into();
            reply["revision"] = set.revision.into();
        }
        _ if agent.dir.accept_first() => {
            let set = agent.dir.apply_controllers(&record)?;
            agent.dir.clear_accept_first();
            agent.dir.consume_join_code()?;
            reply["revision"] = set.revision.into();
        }
        (Some(_), None) => return Err("this node requires its join code".into()),
        (None, _) => {
            return Err(
                "this node accepts no pairing: install it with a join code or --accept-first"
                    .into(),
            );
        }
    }
    eprintln!(
        "paired with controller {} ({})",
        hello.name,
        session.remote().fingerprint()
    );
    Ok(reply.to_string().into_bytes())
}

fn parse_expected_envelope(request: &Value) -> Result<Option<[u8; 32]>, Failure> {
    let Some(value) = request.get("envelope_digest").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let digest: [u8; 32] =
        serde_json::from_value(value.clone()).map_err(|_| "invalid envelope_digest")?;
    Ok((digest != [0u8; 32]).then_some(digest))
}

fn rank_verified_marker(rank: usize) -> String {
    format!(".orbit-verified-rank{rank}")
}

fn parse_tensor_parallel(request: &Value) -> Result<Option<u32>, Failure> {
    let Some(value) = request.get("tensor_parallel").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let tp = value
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .ok_or("invalid tensor_parallel")?;
    Ok(Some(tp))
}

fn parse_deployment_id(request: &Value) -> Result<Option<String>, Failure> {
    let Some(value) = request.get("deployment_id").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let id = value
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("invalid deployment_id")?;
    Ok(Some(id.to_owned()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TensorParallelPolicy {
    /// Direct `orbit:` / `<export>-rank<R>` refs: validate deployment/TP only when explicitly
    /// requested, and keep non-payload (legacy/test) entries compatible.
    ExplicitOnly,
    /// Canonical complete-entry lookup: require a payload-format entry whose requested deployment
    /// or TP deployment (or every declared deployment when omitted) is ready.
    RequirePayloadReady,
}

/// Verify that a cache entry satisfies the requested deployment / tensor-parallel policy.
fn entry_matches_tensor_parallel(
    root: &CacheRoot,
    entry: &CacheEntry,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    policy: TensorParallelPolicy,
) -> bool {
    let require_payload = policy == TensorParallelPolicy::RequirePayloadReady;
    if tensor_parallel.is_none() && deployment_id.is_none() && !require_payload {
        return true;
    }
    let primary = entry.directory().join("model.safetensors");
    let is_payload = flare_helios::core::reader::declared_format(&primary)
        .ok()
        .flatten()
        .as_deref()
        == Some(flare_helios::core::container::PAYLOAD_FORMAT);
    if !is_payload {
        return !require_payload;
    }
    let Ok(summary) = root.summarize_entry(entry) else {
        return false;
    };
    match (deployment_id, tensor_parallel) {
        (Some(id), tp) => summary
            .deployments
            .iter()
            .any(|d| d.id == id && tp.is_none_or(|t| d.tensor_parallel == t) && d.ready),
        (None, Some(tp)) => summary
            .deployments
            .iter()
            .any(|d| d.tensor_parallel == tp && d.ready),
        (None, None) => {
            !summary.deployments.is_empty() && summary.deployments.iter().all(|d| d.ready)
        }
    }
}

type FileRangeSpec = (String, Vec<(u64, u64)>);

/// Verify that a direct orbit-ref payload entry carries matching recorded coverage for
/// `(directory, tensor_parallel, deployment_id)` and (on warm `TRANSFER`) every requested file
/// range, so a packed or multi-tensor rank slice verified for deployment A can never satisfy a
/// warm request for deployment B.
///
/// When `allow_corrupt_marker_for_auth` is `true` (envelope-less warm `TRANSFER`), an unreadable
/// or malformed `.flare-verified.json` is passed through to `entry_trusted_envelope` so the warm
/// auth path fails closed and records a marker-bound disqualification.
#[allow(clippy::too_many_arguments)]
fn entry_matches_orbit_coverage(
    root: &CacheRoot,
    entry: &CacheEntry,
    directory: &str,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    requested_ranges: Option<&[FileRangeSpec]>,
    allow_corrupt_marker_for_auth: bool,
    for_transfer: bool,
) -> bool {
    if !entry_matches_tensor_parallel(
        root,
        entry,
        tensor_parallel,
        deployment_id,
        TensorParallelPolicy::ExplicitOnly,
    ) {
        return false;
    }
    let primary = entry.directory().join("model.safetensors");
    let is_payload = flare_helios::core::reader::declared_format(&primary)
        .ok()
        .flatten()
        .as_deref()
        == Some(flare_helios::core::container::PAYLOAD_FORMAT);
    let sentinel_path = entry
        .directory()
        .join(crate::distribution::RANK_SLICE_MARKER);
    let req_rank = parse_orbit_directory(directory).and_then(|p| p.rank);
    let peer_marker_name = req_rank
        .filter(|&r| r > 0)
        .map(|r| crate::distribution::peer_rank_marker_name(r, deployment_id));
    let marker_read = if let Some(ref peer_name) = peer_marker_name {
        let peer_path = entry.directory().join(peer_name);
        match crate::distribution::read_regular_file_bounded(
            &peer_path,
            crate::distribution::MAX_VERIFIED_MARKER_BYTES,
        ) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                crate::distribution::read_regular_file_bounded(
                    &entry.directory().join(".flare-verified.json"),
                    crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                )
            }
            other => other,
        }
    } else {
        crate::distribution::read_regular_file_bounded(
            &entry.directory().join(".flare-verified.json"),
            crate::distribution::MAX_VERIFIED_MARKER_BYTES,
        )
    };
    match marker_read {
        Ok(bytes) => {
            #[cfg(test)]
            COVERAGE_MARKER_DECODES.with(|c| c.set(c.get() + 1));
            if serde_json::from_slice::<Value>(&bytes).is_err() {
                return allow_corrupt_marker_for_auth;
            }
            let Ok(marker) = serde_json::from_slice::<crate::distribution::VerifiedMarker>(&bytes)
            else {
                return false;
            };
            if marker.version != 2 {
                return false;
            }
            if marker.complete {
                match fs::symlink_metadata(&sentinel_path) {
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    _ => return false,
                }
                if !marker.files.iter().all(|file| {
                    file.ranges.as_deref().is_some_and(|cov| {
                        crate::distribution::ranges_cover(cov, &[(0, file.size)])
                    })
                }) {
                    return false;
                }
            }
            // Warm TRANSFER defers every file-identity check until after
            // `authenticate_warm_primary`; HAVE validates those identities here. The deferred
            // post-authentication check covers both primary and companion files.
            let files_match = if for_transfer {
                true
            } else {
                crate::distribution::verified_marker_files_match_disk(entry.directory(), &marker)
            };
            if marker.files.is_empty()
                || !marker
                    .files
                    .iter()
                    .all(|file| file.ranges.as_deref().is_some_and(|cov| !cov.is_empty()))
                || !files_match
            {
                return false;
            }
            let req_rank = parse_orbit_directory(directory).and_then(|p| p.rank);
            if let Some(r) = req_rank
                && !marker.complete
                && marker.rank != r
            {
                return false;
            }
            if let Some(req_dep) = deployment_id {
                if marker.deployment_id.as_deref() != Some(req_dep) {
                    return false;
                }
            } else if let Some(req_tp) = tensor_parallel {
                if marker.tensor_parallel != Some(req_tp) {
                    return false;
                }
                if is_payload {
                    let Ok(summary) = root.summarize_entry(entry) else {
                        return false;
                    };
                    if summary
                        .deployments
                        .iter()
                        .filter(|d| d.tensor_parallel == req_tp)
                        .count()
                        > 1
                    {
                        return false;
                    }
                }
            } else if !marker.complete {
                return false;
            }
            if let Some(req_files) = requested_ranges {
                let by_name: BTreeMap<&str, &crate::distribution::VerifiedFile> = marker
                    .files
                    .iter()
                    .map(|f| (f.name.as_str(), f))
                    .collect();
                for (name, needed) in req_files {
                    let Some(recorded) = by_name.get(name.as_str()) else {
                        return false;
                    };
                    let Some(covered) = recorded.ranges.as_deref() else {
                        return false;
                    };
                    if !crate::distribution::ranges_cover(covered, needed) {
                        return false;
                    }
                }
            }
            true
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !is_payload => {
            match fs::symlink_metadata(&sentinel_path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
                Ok(meta) if meta.file_type().is_file() => {
                    let Ok(bytes) =
                        crate::distribution::read_regular_file_bounded(&sentinel_path, 64)
                    else {
                        return false;
                    };
                    let recorded_rank = std::str::from_utf8(&bytes)
                        .ok()
                        .and_then(|s| s.trim().strip_prefix("rank="))
                        .and_then(|r| r.parse::<usize>().ok());
                    let req_rank = parse_orbit_directory(directory).and_then(|p| p.rank);
                    recorded_rank.is_some() && recorded_rank == req_rank
                }
                _ => false,
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            match fs::symlink_metadata(&sentinel_path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                _ => return false,
            }
            // Canonical entries installed via `install_core` have no `.flare-verified.json` and
            // are never sparse. Reject unmarked peer-only entries (such as a `receive_rank` slice
            // whose marker write failed) unless canonical peer reuse explicitly stamped
            // `.orbit-verified-rank<R>`.
            let Ok(refs) = root.entry_source_refs(entry) else {
                return false;
            };
            let has_rank_scoped_ref = refs.iter().any(|r| {
                parse_rank_selector(r.selector()).is_some()
                    || r.selector()
                        .strip_prefix("orbit:")
                        .and_then(parse_orbit_directory)
                        .and_then(|parsed| parsed.rank)
                        .is_some_and(|rank| rank > 0)
            });
            let has_complete_ref = refs.iter().any(|r| r.selector().ends_with("-complete"));
            let entry_id_is_peer = entry.id().split('-').any(|seg| {
                seg.strip_prefix("rank")
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|r| r > 0)
            });
            let rank_ok = parse_orbit_directory(directory)
                .and_then(|p| p.rank)
                .is_some_and(|r| entry.directory().join(rank_verified_marker(r)).is_file());
            if (has_rank_scoped_ref || entry_id_is_peer) && !has_complete_ref && !rank_ok {
                return false;
            }
            let is_selected_default =
                root.ref_entry(entry.model()).ok().flatten().as_deref() == Some(entry.id());
            has_complete_ref || !refs.is_empty() || is_selected_default
        }
        Err(_) => allow_corrupt_marker_for_auth,
    }
}

/// Check whether `entry` holds `file` at `size` bytes. When `primary` is known (during `TRANSFER`),
/// primary files map strictly through `entry_file_path`; during `HAVE` (`primary == None`), a
/// top-level filename may alias `model.safetensors`.
fn entry_has_file(entry: &CacheEntry, primary: Option<&str>, file: &str, size: u64) -> bool {
    let matches_size =
        |path: PathBuf| fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == size);
    match primary {
        Some(primary_name) => matches_size(entry_file_path(entry, primary_name, file)),
        None => {
            matches_size(entry.directory().join(file))
                || (!file.contains('/')
                    && matches_size(entry.directory().join("model.safetensors")))
        }
    }
}

/// If `.flare-verified.json` is present on `entry`, confirm the specific file probed by `HAVE`
/// (resolved to `model.safetensors` for top-level primary names) appears in `marker.files` with
/// non-empty byte-range coverage.
#[derive(Clone, Copy, PartialEq, Eq)]
struct MarkerFileStat {
    dev: u64,
    ino: u64,
    len: u64,
    mtime_ns: u128,
    ctime_ns: u128,
}

fn marker_file_stat(meta: &fs::Metadata) -> MarkerFileStat {
    #[cfg(unix)]
    let (dev, ino, ctime_ns) = {
        use std::os::unix::fs::MetadataExt;
        let sec = meta.ctime();
        let nsec = meta.ctime_nsec();
        let ctime = if sec < 0 {
            0
        } else {
            sec as u128 * 1_000_000_000 + nsec.max(0) as u128
        };
        (meta.dev(), meta.ino(), ctime)
    };
    #[cfg(not(unix))]
    let (dev, ino, ctime_ns) = (0, 0, 0);
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    MarkerFileStat {
        dev,
        ino,
        len: meta.len(),
        mtime_ns,
        ctime_ns,
    }
}

fn snapshot_requested_file_stats(
    entry_dir: &Path,
    requested_file_ranges: &[(String, Vec<(u64, u64)>)],
) -> Option<Vec<(String, MarkerFileStat)>> {
    let mut out = Vec::with_capacity(requested_file_ranges.len());
    for (name, _) in requested_file_ranges {
        let meta = fs::symlink_metadata(entry_dir.join(name)).ok()?;
        if !meta.file_type().is_file() {
            return None;
        }
        out.push((name.clone(), marker_file_stat(&meta)));
    }
    Some(out)
}

fn requested_file_stats_unchanged(
    entry_dir: &Path,
    before: &[(String, MarkerFileStat)],
) -> bool {
    before.iter().all(|(name, expected)| {
        fs::symlink_metadata(entry_dir.join(name))
            .ok()
            .filter(|m| m.file_type().is_file())
            .is_some_and(|m| marker_file_stat(&m) == *expected)
    })
}

enum CachedMarkerState {
    Missing,
    Invalid(MarkerFileStat),
    Indexed {
        stat: MarkerFileStat,
        complete: bool,
        files: BTreeMap<String, Vec<(u64, u64)>>,
    },
}

fn entry_marker_covers_have_file(
    session_cache: &mut SessionEntryCache,
    entry: &CacheEntry,
    directory: &str,
    deployment_id: Option<&str>,
    file: &str,
    size: u64,
) -> bool {
    let req_rank = parse_orbit_directory(directory).and_then(|p| p.rank);
    let peer_marker = req_rank
        .filter(|&r| r > 0)
        .map(|r| crate::distribution::peer_rank_marker_name(r, deployment_id));
    let marker_name = if let Some(ref peer_name) = peer_marker
        && entry.directory().join(peer_name).is_file()
    {
        peer_name.as_str()
    } else {
        ".flare-verified.json"
    };
    let marker_path = entry.directory().join(marker_name);
    let key = (entry.directory().to_path_buf(), marker_name.to_owned());
    let disk_stat = match fs::symlink_metadata(&marker_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => return false,
        Ok(meta) if !meta.file_type().is_file() => return false,
        Ok(meta) => Some(marker_file_stat(&meta)),
    };
    let cache_hit = match (session_cache.markers.get(&key), disk_stat) {
        (Some(CachedMarkerState::Missing), None) => true,
        (Some(CachedMarkerState::Invalid(cached)), Some(cur)) => *cached == cur,
        (Some(CachedMarkerState::Indexed { stat, .. }), Some(cur)) => *stat == cur,
        _ => false,
    };
    if !cache_hit {
        let state = match disk_stat {
            None => CachedMarkerState::Missing,
            Some(stat) => {
                #[cfg(test)]
                {
                    session_cache.marker_decodes += 1;
                }
                match crate::distribution::read_regular_file_bounded(
                    &marker_path,
                    crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                )
                .ok()
                .and_then(|bytes| {
                    serde_json::from_slice::<crate::distribution::VerifiedMarker>(&bytes).ok()
                }) {
                    Some(marker) => {
                        let mut files = BTreeMap::new();
                        for recorded in marker.files {
                            if let Some(raw) = recorded.ranges.as_deref()
                                && let Some(intervals) =
                                    crate::distribution::coalesce_intervals(raw)
                            {
                                files.insert(recorded.name, intervals);
                            }
                        }
                        CachedMarkerState::Indexed {
                            stat,
                            complete: marker.complete,
                            files,
                        }
                    }
                    None => CachedMarkerState::Invalid(stat),
                }
            }
        };
        session_cache.markers.insert(key.clone(), state);
    }
    match session_cache.markers.get(&key) {
        Some(CachedMarkerState::Missing) => true,
        Some(CachedMarkerState::Invalid(_)) | None => false,
        Some(CachedMarkerState::Indexed {
            complete, files, ..
        }) => {
            let direct_matches = fs::symlink_metadata(entry.directory().join(file))
                .is_ok_and(|m| m.file_type().is_file() && m.len() == size);
            let resolved = if direct_matches {
                file
            } else if !file.contains('/') {
                "model.safetensors"
            } else {
                file
            };
            files.get(resolved).is_some_and(|intervals| {
                if *complete {
                    crate::distribution::intervals_cover(intervals, &[(0, size)])
                } else {
                    !intervals.is_empty()
                }
            })
        }
    }
}

enum WarmAuthFailure {
    /// Primary holds the expected signed envelope, but catalog authentication failed under the
    /// caller's publisher profile. Reject without disqualifying the healthy cached entry.
    PublisherMismatch(String),
    /// Primary is unreadable, truncated, or carries a different signed envelope digest than the
    /// grant requires. Disqualify this cached entry and recover cleanly.
    StaleOrCorrupt(String),
}

fn decode_ascii_hex_32(text: &str) -> Option<[u8; 32]> {
    let bytes = text.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let nibble = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut digest = [0u8; 32];
    for (i, slot) in digest.iter_mut().enumerate() {
        let hi = nibble(bytes[2 * i])?;
        let lo = nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    (digest != [0u8; 32]).then_some(digest)
}

/// Read the trusted signed envelope digest recorded when `entry` was published, from either its
/// `.flare-verified.json` marker or its managed source-ref records.
///
/// Returns `Err` if a `.flare-verified.json` marker exists but is unreadable/malformed or if
/// reading managed source refs fails, so warm authentication fails closed instead of silently
/// treating an error as a legacy/synthetic entry.
fn entry_trusted_envelope(
    root: &CacheRoot,
    entry: &CacheEntry,
) -> Result<Option<[u8; 32]>, String> {
    let marker_path = entry.directory().join(".flare-verified.json");
    match crate::distribution::read_regular_file_bounded(
        &marker_path,
        crate::distribution::MAX_VERIFIED_MARKER_BYTES,
    ) {
        Ok(bytes) => {
            let doc: Value = serde_json::from_slice(&bytes)
                .map_err(|e| format!("invalid .flare-verified.json marker: {e}"))?;
            let hex = doc
                .get("envelope")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing envelope in .flare-verified.json marker".to_owned())?;
            let digest = decode_ascii_hex_32(hex)
                .ok_or_else(|| "malformed envelope hex in .flare-verified.json marker".to_owned())?;
            return Ok(Some(digest));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!("read .flare-verified.json marker: {error}"));
        }
    }
    let refs = root
        .entry_source_refs(entry)
        .map_err(|e| format!("read managed source refs: {e}"))?;
    Ok(refs
        .into_iter()
        .find_map(|r| r.expected_envelope().filter(|d| *d != [0u8; 32])))
}

/// Positively authenticate a warm cached primary against `expected_envelope` (falling back to the
/// entry's trusted publication envelope when `expected_envelope` is `None`) and `publisher`.
///
/// Dispatches on the container's declared format so both payload cores (`PAYLOAD_FORMAT`) and
/// signed legacy cores (`"flare"` / `"flare-snapshot"`) verify their exact signed envelope digest
/// and publisher signature without opening companion files. Whenever an expected or trusted
/// envelope digest is known, unrecognized or non-core primaries fail closed as `StaleOrCorrupt`;
/// only synthetic envelope-less test fixtures bypass container checks when `expected_envelope` is
/// `None`.
fn authenticate_warm_primary(
    entry_primary: &Path,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
) -> Result<(), WarmAuthFailure> {
    let format = flare_helios::core::reader::declared_format(entry_primary)
        .map_err(|error| WarmAuthFailure::StaleOrCorrupt(error.to_string()))?;
    match format.as_deref() {
        Some(flare_helios::core::container::PAYLOAD_FORMAT) => {
            let metadata = flare_helios::core::reader::Metadata::open(entry_primary)
                .map_err(|error| WarmAuthFailure::StaleOrCorrupt(error.to_string()))?;
            if let Some(expected) = expected_envelope
                && flare_helios::core::protection::sha256(&metadata.envelope) != expected
            {
                return Err(WarmAuthFailure::StaleOrCorrupt(
                    "cached primary signed envelope differs from the grant".into(),
                ));
            }
            if let Err(error) = flare_helios::core::protection::envelope(&metadata.envelope) {
                return Err(WarmAuthFailure::StaleOrCorrupt(error.to_string()));
            }
            flare_helios::core::protection::verify(
                &metadata.envelope,
                std::slice::from_ref(publisher),
                flare_helios::core::protection::Selection::Catalog,
            )
            .map_err(|error| WarmAuthFailure::PublisherMismatch(error.to_string()))?;
            Ok(())
        }
        Some("flare" | "flare-snapshot") => {
            flare_helios::runtime_core::authenticate_legacy_envelope(
                entry_primary,
                expected_envelope,
                publisher,
            )
            .map(|_| ())
            .map_err(|error| match error {
                flare_helios::runtime_core::LegacyEnvelopeAuthError::StaleOrCorrupt(reason) => {
                    WarmAuthFailure::StaleOrCorrupt(reason)
                }
                flare_helios::runtime_core::LegacyEnvelopeAuthError::PublisherMismatch(reason) => {
                    WarmAuthFailure::PublisherMismatch(reason)
                }
            })
        }
        _ => {
            if expected_envelope.is_some() {
                return Err(WarmAuthFailure::StaleOrCorrupt(
                    "cached primary is not a recognized signed core format".into(),
                ));
            }
            Ok(())
        }
    }
}

/// Return `true` when `entry_primary` holds `expected_envelope` with a structurally valid envelope
/// whose catalog-level authentication fails under `publisher` (wrong key, namespace, or profile).
/// Such policy rejections must not poison a healthy canonical entry for other valid publishers.
fn failure_is_publisher_mismatch(
    entry_primary: &Path,
    expected_envelope: Option<[u8; 32]>,
    publisher: &Publisher,
) -> bool {
    matches!(
        authenticate_warm_primary(entry_primary, expected_envelope, publisher),
        Err(WarmAuthFailure::PublisherMismatch(_))
    )
}

/// Per-session memoization of verified orbit-ref and canonical-entry lookups so multi-file `HAVE`
/// sweeps perform O(1) manifest decodes and summary checks per session instead of O(N^2) `lstat`s.
type OrbitCacheKey = (
    String,
    Option<[u8; 32]>,
    Option<u32>,
    Option<String>,
    bool,
    bool,
);
type CanonicalCacheKey = (String, [u8; 32], Option<u32>, Option<String>);
type CachedEntryId = (String, String);

#[derive(Default)]
struct SessionEntryCache {
    orbit: BTreeMap<OrbitCacheKey, Option<CachedEntryId>>,
    canonical: BTreeMap<CanonicalCacheKey, Option<CachedEntryId>>,
    markers: BTreeMap<(PathBuf, String), CachedMarkerState>,
    #[cfg(test)]
    tp_checks: usize,
    #[cfg(test)]
    marker_decodes: usize,
}

impl SessionEntryCache {
    fn invalidate_directory(&mut self, directory: &str, envelope: Option<[u8; 32]>) {
        self.orbit
            .retain(|(dir, _, _, _, _, _), _| dir != directory);
        self.canonical
            .retain(|(dir, env, _, _), _| dir != directory && Some(*env) != envelope);
        self.markers.clear();
    }

    /// Clear cached misses for `directory` / `envelope` so `TRANSFER` observes entries published
    /// concurrently by another session since this session's `HAVE` sweep, without discarding hits.
    fn clear_misses_for(&mut self, directory: &str, envelope: Option<[u8; 32]>) {
        self.orbit
            .retain(|(dir, _, _, _, _, _), val| val.is_some() || dir != directory);
        self.canonical.retain(|(dir, env, _, _), val| {
            val.is_some() || (dir != directory && Some(*env) != envelope)
        });
    }

    fn evict_entry(&mut self, model: &str, version: &str) {
        self.orbit
            .retain(|_, val| !matches!(val, Some((m, v)) if m == model && v == version));
        self.canonical
            .retain(|_, val| !matches!(val, Some((m, v)) if m == model && v == version));
        self.markers.clear();
    }
}

fn find_pinned_index(downloads: &[CacheEntry], model: &str, version: &str) -> Option<usize> {
    downloads
        .iter()
        .position(|existing| existing.model() == model && existing.id() == version)
}

/// Retain at most one open `CacheEntry` lease handle per `(model, version)` in a session so
/// multi-file `HAVE` sweeps keep file-descriptor usage O(1).
fn pin_download(downloads: &mut Vec<CacheEntry>, entry: CacheEntry) -> usize {
    if let Some(idx) = find_pinned_index(downloads, entry.model(), entry.id()) {
        return idx;
    }
    downloads.push(entry);
    downloads.len() - 1
}

fn find_or_open_pinned(
    agent: &Agent,
    downloads: &mut Vec<CacheEntry>,
    model: &str,
    version: &str,
) -> Option<usize> {
    if let Some(idx) = find_pinned_index(downloads, model, version) {
        return (!agent.is_entry_disqualified(&downloads[idx])).then_some(idx);
    }
    let root = agent.core_root().ok()?;
    let entry = root.entry(model, version).ok()?;
    if agent.is_entry_disqualified(&entry) {
        return None;
    }
    Some(pin_download(downloads, entry))
}

fn cached_session_entry<K: Ord>(
    agent: &Agent,
    downloads: &mut Vec<CacheEntry>,
    cache: &mut BTreeMap<K, Option<CachedEntryId>>,
    key: K,
    resolve: impl FnOnce() -> Result<Option<CacheEntry>, Failure>,
) -> Result<Option<usize>, Failure> {
    if let Some(cached) = cache.get(&key).cloned() {
        let Some((model, version)) = cached else {
            return Ok(None);
        };
        if let Some(idx) = find_or_open_pinned(agent, downloads, &model, &version) {
            return Ok(Some(idx));
        }
        cache.remove(&key);
    }
    let found = resolve()?;
    cache.insert(
        key,
        found
            .as_ref()
            .map(|entry| (entry.model().to_owned(), entry.id().to_owned())),
    );
    Ok(found.map(|entry| pin_download(downloads, entry)))
}

#[allow(clippy::too_many_arguments)]
fn cached_orbit_entry(
    agent: &Agent,
    downloads: &mut Vec<CacheEntry>,
    session_cache: &mut SessionEntryCache,
    directory: &str,
    expected_envelope: Option<[u8; 32]>,
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
    allow_corrupt_marker_for_auth: bool,
    for_transfer: bool,
) -> Result<Option<usize>, Failure> {
    let key = (
        directory.to_owned(),
        expected_envelope,
        tensor_parallel,
        deployment_id.map(str::to_owned),
        allow_corrupt_marker_for_auth,
        for_transfer,
    );
    #[cfg(test)]
    let tp_checks = &mut session_cache.tp_checks;
    cached_session_entry(agent, downloads, &mut session_cache.orbit, key, || {
        match agent.resolve_orbit_entry_matching(directory, expected_envelope)? {
            Some(entry) => {
                #[cfg(test)]
                {
                    *tp_checks += 1;
                }
                Ok(entry_matches_orbit_coverage(
                    &agent.core_root()?,
                    &entry,
                    directory,
                    tensor_parallel,
                    deployment_id,
                    None,
                    allow_corrupt_marker_for_auth,
                    for_transfer,
                )
                .then_some(entry))
            }
            None => Ok(None),
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn cached_complete_entry(
    agent: &Agent,
    downloads: &mut Vec<CacheEntry>,
    session_cache: &mut SessionEntryCache,
    directory: &str,
    expected_envelope: [u8; 32],
    tensor_parallel: Option<u32>,
    deployment_id: Option<&str>,
) -> Result<Option<usize>, Failure> {
    let key = (
        directory.to_owned(),
        expected_envelope,
        tensor_parallel,
        deployment_id.map(str::to_owned),
    );
    #[cfg(test)]
    let tp_checks = &mut session_cache.tp_checks;
    cached_session_entry(agent, downloads, &mut session_cache.canonical, key, || {
        #[cfg(test)]
        {
            *tp_checks += 1;
        }
        agent.find_complete_entry_by_envelope(
            directory,
            expected_envelope,
            tensor_parallel,
            deployment_id,
        )
    })
}

fn have(
    agent: &Agent,
    pinned: &mut Pinned,
    downloads: &mut Vec<CacheEntry>,
    session_cache: &mut SessionEntryCache,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    let size = request["size"].as_u64().ok_or("request lacks size")?;
    let kind = field(request, "kind")?;
    let name = field(request, "name")?;
    if matches!(kind, "core" | "package") {
        let expected_envelope = parse_expected_envelope(request)?;
        let tensor_parallel = parse_tensor_parallel(request)?;
        let deployment_id = parse_deployment_id(request)?;
        if let Some((directory, file)) = name.split_once('/') {
            let staging = agent.staging_root();
            let staged_dir = cache::cores_directory(&staging).join(directory);
            if !staged_dir.exists() {
                if let Some(idx) = cached_orbit_entry(
                    agent,
                    downloads,
                    session_cache,
                    directory,
                    expected_envelope,
                    tensor_parallel,
                    deployment_id.as_deref(),
                    false,
                    false,
                )? && entry_has_file(&downloads[idx], None, file, size)
                    && entry_marker_covers_have_file(
                        session_cache,
                        &downloads[idx],
                        directory,
                        deployment_id.as_deref(),
                        file,
                        size,
                    )
                {
                    return Ok(vec![1]);
                }
                if let Some(expected) = expected_envelope
                    && let Some(idx) = cached_complete_entry(
                        agent,
                        downloads,
                        session_cache,
                        directory,
                        expected,
                        tensor_parallel,
                        deployment_id.as_deref(),
                    )?
                    && entry_has_file(&downloads[idx], None, file, size)
                {
                    return Ok(vec![1]);
                }
            }
        }
        // Unverified staging files carry no authenticated envelope digest; do not treat them
        // as cache hits when the caller binds the request to a specific signed envelope.
        if expected_envelope.is_some() {
            return Ok(vec![0]);
        }
        let staging = agent.staging_root();
        let held = cache::have(&staging, kind, name, size)?;
        if let Some(path) = &held {
            pinned.pin(cache::unit(&staging, path));
        }
        return Ok(vec![held.is_some() as u8]);
    }
    let held = cache::have(&agent.cache, kind, name, size)?;
    if let Some(path) = &held {
        pinned.pin(cache::unit(&agent.cache, path));
    }
    Ok(vec![held.is_some() as u8])
}

fn put(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    staged_leases: &mut BTreeMap<PathBuf, cache::Lease>,
    length: u64,
) -> Result<Vec<u8>, Failure> {
    let mut body = session.body();
    let mut prefix = [0u8; 4];
    body.read_exact(&mut prefix)?;
    let header_length = u32::from_le_bytes(prefix) as usize;
    if header_length as u64 + 4 > length || header_length > FRAME_LIMIT as usize {
        return Err("invalid PUT header".into());
    }
    let mut header = vec![0u8; header_length];
    body.read_exact(&mut header)?;
    let request: Value = serde_json::from_slice(&header)?;
    let kind = field(&request, "kind")?;
    let name = field(&request, "name")?;
    let size = request["size"].as_u64().ok_or("request lacks size")?;
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    if cache::range_bytes(&ranges) + 4 + header_length as u64 != length {
        return Err("PUT length does not match its ranges".into());
    }
    if matches!(kind, "core" | "package") {
        // Stage controller-uploaded core files in `core_cache/staging/orbit` until TRANSFER
        // verifies and publishes them into `helios::core::cache::Root`. Never run flat
        // `core_cache::evict` on `core_cache` or managed Helios directories.
        let staging = agent.staging_root();
        let entry = cache::entry(&staging, cache::kind_directory(kind)?, name)?;
        let unit = cache::unit(&staging, &entry);
        staged_leases.remove(&unit);
        let lease = cache::Lease::write(&unit)?;
        let allow_sparse = request
            .get("primary")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || request
                .get("sparse")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let path = cache::store_core(&staging, name, size, &ranges, allow_sparse, &mut body)?;
        let unit = cache::unit(&staging, &path);
        let _ = fs::remove_file(unit.join(VERIFIED));
        pinned.pin(unit.clone());
        staged_leases.insert(unit, lease.downgrade()?);
        for removed in cache::evict(&cache::cores_directory(&staging), &agent.pins)? {
            eprintln!("removed abandoned staging {}", removed.display());
        }
        return Ok(Vec::new());
    }
    let entry = cache::entry(&agent.cache, cache::kind_directory(kind)?, name)?;
    let _lease = cache::Lease::write(&cache::unit(&agent.cache, &entry))?;
    let path = cache::store(&agent.cache, kind, name, size, &ranges, &mut body)?;
    let unit = cache::unit(&agent.cache, &path);
    pinned.pin(unit.clone());
    for removed in cache::evict(unit.parent().unwrap(), &agent.pins)? {
        eprintln!("removed superseded {}", removed.display());
    }
    Ok(Vec::new())
}

/// Fetch the files of a core from another node under a grant, verify them, and publish the
/// verified entry into `helios::core::cache::Root`.
fn transfer(
    agent: &Agent,
    pinned: &mut Pinned,
    downloads: &mut Vec<CacheEntry>,
    staged_leases: &mut BTreeMap<PathBuf, cache::Lease>,
    session_cache: &mut SessionEntryCache,
    request: &Value,
) -> Result<Vec<u8>, Failure> {
    let grant = agent.grant(&request["grant"])?;
    let rank = grant
        .member(&agent.key.public())
        .map(|m| m.rank)
        .ok_or("this node is not a member of the grant")?;
    let publisher: Publisher = serde_json::from_value(request["publisher"].clone())
        .map_err(|_| "TRANSFER lacks the publisher profile")?;
    publisher.validate().map_err(|e| e.to_string())?;
    let source_key = PublicKey::from_hex(field(&request["source"], "public_key")?)?;
    let address = field(&request["source"], "address")?;
    let directory = field(request, "directory")?;
    let files = request["files"].as_array().ok_or("request lacks files")?;
    let staging = agent.staging_root();
    let primary = cache::entry(
        &staging,
        "cores",
        &format!("{directory}/{}", grant.primary()),
    )?;
    let staged_dir = primary.parent().unwrap();
    staged_leases.remove(staged_dir);
    let _lease = cache::Lease::write(staged_dir)?;
    // If a verified entry is already published in `helios::core::cache::Root` with a matching
    // signed envelope and holds every requested file at the expected size (and no fresh
    // unverified staging overwrote it), reuse it directly with zero bytes transferred.
    let expected_envelope = grant.core.expected_envelope();
    let mut requested_file_ranges: Vec<(String, Vec<(u64, u64)>)> = Vec::with_capacity(files.len());
    let mut requested_ranges_map: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for file in files {
        let name = field(file, "name")?;
        let size = file["size"].as_u64().ok_or("file lacks size")?;
        let ranges = cache::ranges_from_json(size, file.get("ranges"))?;
        let entry_name = if name == grant.primary() {
            "model.safetensors".to_owned()
        } else {
            name.to_owned()
        };
        requested_file_ranges.push((entry_name.clone(), ranges.clone()));
        requested_ranges_map.insert(entry_name, ranges);
    }
    let entry_has_all_files = |entry: &CacheEntry| -> Result<bool, Failure> {
        for file in files {
            let name = field(file, "name")?;
            let size = file["size"].as_u64().ok_or("file lacks size")?;
            if !entry_has_file(entry, Some(grant.primary()), name, size) {
                return Ok(false);
            }
        }
        Ok(true)
    };
    // Re-check any earlier HAVE misses so entries published concurrently by another session are
    // reused instead of duplicated as suffixed versions.
    session_cache.clear_misses_for(directory, expected_envelope);
    if !staged_dir.exists()
        && let Some(idx) = cached_orbit_entry(
            agent,
            downloads,
            session_cache,
            directory,
            expected_envelope,
            grant.core.tensor_parallel,
            grant.core.deployment_id.as_deref(),
            expected_envelope.is_none(),
            true,
        )?
        && entry_has_all_files(&downloads[idx])?
        && entry_matches_orbit_coverage(
            &agent.core_root()?,
            &downloads[idx],
            directory,
            grant.core.tensor_parallel,
            grant.core.deployment_id.as_deref(),
            Some(&requested_file_ranges),
            expected_envelope.is_none(),
            true,
        )
    {
        let entry_primary = downloads[idx].directory().join("model.safetensors");
        let warm_auth = match expected_envelope {
            Some(expected) => authenticate_warm_primary(&entry_primary, Some(expected), &publisher),
            None => match agent
                .core_root()
                .map_err(|e| e.to_string())
                .and_then(|root| entry_trusted_envelope(&root, &downloads[idx]))
            {
                Ok(trusted) => authenticate_warm_primary(&entry_primary, trusted, &publisher),
                Err(reason) => Err(WarmAuthFailure::StaleOrCorrupt(reason)),
            },
        };
        let warm_auth = warm_auth.and_then(|()| {
            let entry_dir = downloads[idx].directory();
            let complete = rank == 0;
            let peer_marker_name = (!complete).then(|| {
                crate::distribution::peer_rank_marker_name(rank, grant.core.deployment_id.as_deref())
            });
            let marker_read = if let Some(ref peer_name) = peer_marker_name {
                match crate::distribution::read_regular_file_bounded(
                    &entry_dir.join(peer_name),
                    crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                ) {
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => (
                        ".flare-verified.json".to_owned(),
                        crate::distribution::read_regular_file_bounded(
                            &entry_dir.join(".flare-verified.json"),
                            crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                        ),
                    ),
                    other => (peer_name.clone(), other),
                }
            } else {
                (
                    ".flare-verified.json".to_owned(),
                    crate::distribution::read_regular_file_bounded(
                        &entry_dir.join(".flare-verified.json"),
                        crate::distribution::MAX_VERIFIED_MARKER_BYTES,
                    ),
                )
            };
            match marker_read.1 {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    let is_signed_core = expected_envelope.is_some()
                        || flare_helios::core::reader::declared_format(&entry_primary)
                            .ok()
                            .flatten()
                            .is_some();
                    if !is_signed_core {
                        return Ok(());
                    }
                    let pre_stats =
                        snapshot_requested_file_stats(entry_dir, &requested_file_ranges);
                    match (agent.verifier)(
                        &entry_primary,
                        (!complete).then_some(rank),
                        grant.core.tensor_parallel,
                        grant.core.deployment_id.as_deref(),
                        expected_envelope,
                        &publisher,
                    ) {
                        Ok(Some(verified)) => {
                            let Some(before) = pre_stats.as_deref() else {
                                return Err(WarmAuthFailure::StaleOrCorrupt(
                                    "cached files disappeared before verification".to_owned(),
                                ));
                            };
                            if !requested_file_stats_unchanged(entry_dir, before) {
                                return Err(WarmAuthFailure::StaleOrCorrupt(
                                    "cached files changed during verification".to_owned(),
                                ));
                            }
                            let file_ranges: Vec<crate::distribution::VerifiedFileRanges> =
                                requested_file_ranges
                                    .iter()
                                    .map(|(n, r)| (n.clone(), Some(r.clone())))
                                    .collect();
                            let target_marker = peer_marker_name
                                .as_deref()
                                .unwrap_or(".flare-verified.json");
                            // Marker persistence is best-effort (a read-only or full cache still
                            // serves the verified files), but post-persistence stat stability is
                            // checked unconditionally so a concurrent file replacement never returns
                            // Ok(()). Never unlink a published marker on race so a concurrent
                            // winner's valid marker cannot be deleted; disqualifying the entry
                            // ensures this session fails closed.
                            let _ = crate::distribution::write_verified_marker_at(
                                entry_dir,
                                target_marker,
                                verified.envelope,
                                &grant.core.export,
                                rank,
                                grant.core.deployment_id.as_deref(),
                                grant.core.tensor_parallel,
                                complete,
                                &file_ranges,
                            );
                            if !requested_file_stats_unchanged(entry_dir, before) {
                                return Err(WarmAuthFailure::StaleOrCorrupt(
                                    "cached files changed or disappeared while persisting verification marker"
                                        .to_owned(),
                                ));
                            }
                            Ok(())
                        }
                        Ok(None) => Err(WarmAuthFailure::StaleOrCorrupt(
                            "cached files failed stored-data verification".to_owned(),
                        )),
                        Err(err) => {
                            if failure_is_publisher_mismatch(
                                &entry_primary,
                                expected_envelope,
                                &publisher,
                            ) {
                                Err(WarmAuthFailure::PublisherMismatch(err.to_string()))
                            } else {
                                Err(WarmAuthFailure::StaleOrCorrupt(err.to_string()))
                            }
                        }
                    }
                }
                Err(err) => Err(WarmAuthFailure::StaleOrCorrupt(format!(
                    "read {} marker: {err}",
                    marker_read.0
                ))),
                Ok(bytes) => {
                    let marker =
                        serde_json::from_slice::<crate::distribution::VerifiedMarker>(&bytes)
                            .map_err(|e| {
                                WarmAuthFailure::StaleOrCorrupt(format!(
                                    "invalid {} marker: {e}",
                                    marker_read.0
                                ))
                            })?;
                    let by_name: BTreeMap<&str, &crate::distribution::VerifiedFile> = marker
                        .files
                        .iter()
                        .map(|f| (f.name.as_str(), f))
                        .collect();
                    let all_requested_covered = requested_file_ranges.iter().all(|(name, needed)| {
                        by_name
                            .get(name.as_str())
                            .and_then(|f| f.ranges.as_deref())
                            .is_some_and(|cov| crate::distribution::ranges_cover(cov, needed))
                    });
                    if all_requested_covered
                        && crate::distribution::verified_marker_files_match_disk(entry_dir, &marker)
                    {
                        Ok(())
                    } else {
                        Err(WarmAuthFailure::StaleOrCorrupt(format!(
                            "cached files no longer match {}",
                            marker_read.0
                        )))
                    }
                }
            }
        });
        match warm_auth {
            Ok(()) => {
                return Ok(json!({"received": 0, "verified": false})
                    .to_string()
                    .into_bytes());
            }
            Err(WarmAuthFailure::PublisherMismatch(reason)) => {
                return Err(format!(
                    "{directory}: cached core rejected by publisher profile: {reason}"
                )
                .into());
            }
            Err(WarmAuthFailure::StaleOrCorrupt(reason)) => {
                let entry = downloads.swap_remove(idx);
                agent.disqualify_entry(&entry);
                session_cache.evict_entry(entry.model(), entry.id());
                drop(entry);
                if source_key == agent.key.public() {
                    return Err(format!(
                        "{directory}: cached core primary failed authentication ({reason}) and was disqualified"
                    )
                    .into());
                }
                eprintln!(
                    "{directory}: cached core primary failed authentication ({reason}); fetching fresh copy from {address}"
                );
            }
        }
    }
    if !staged_dir.exists()
        && let Some(expected) = expected_envelope
        && let Some(idx) = cached_complete_entry(
            agent,
            downloads,
            session_cache,
            directory,
            expected,
            grant.core.tensor_parallel,
            grant.core.deployment_id.as_deref(),
        )?
        && entry_has_all_files(&downloads[idx])?
    {
        let complete = rank == 0;
        let entry_primary = downloads[idx].directory().join("model.safetensors");
        let pre_stats =
            snapshot_requested_file_stats(downloads[idx].directory(), &requested_file_ranges);
        match (agent.verifier)(
            &entry_primary,
            (!complete).then_some(rank),
            grant.core.tensor_parallel,
            grant.core.deployment_id.as_deref(),
            expected_envelope,
            &publisher,
        ) {
            Ok(Some(verified)) => {
                let root = agent.core_root()?;
                let entry = &downloads[idx];
                let stats_stable = pre_stats
                    .as_deref()
                    .is_some_and(|before| requested_file_stats_unchanged(entry.directory(), before));
                if !stats_stable {
                    let entry = downloads.swap_remove(idx);
                    agent.disqualify_entry(&entry);
                    session_cache.evict_entry(entry.model(), entry.id());
                    drop(entry);
                    return Err(format!(
                        "{directory}: cached core files changed during verification and entry was disqualified"
                    )
                    .into());
                }
                let marker_name = if complete {
                    VERIFIED.to_owned()
                } else {
                    rank_verified_marker(rank)
                };
                if !entry.directory().join(&marker_name).is_file() {
                    crate::distribution::write_metadata_file_atomic(
                        entry.directory(),
                        &marker_name,
                        format!("{} {}\n", grant.primary(), grant.core.length).as_bytes(),
                    )?;
                }
                // Persist file-identity evidence for the verified rank so subsequent warm pushes
                // detect same-length companion replacement. Peer ranks write to an independent
                // per-rank marker so the underlying complete canonical entry stays discoverable.
                let file_ranges: Vec<crate::distribution::VerifiedFileRanges> =
                    requested_file_ranges
                        .iter()
                        .map(|(n, r)| (n.clone(), Some(r.clone())))
                        .collect();
                let target_verified_marker = if complete {
                    ".flare-verified.json".to_owned()
                } else {
                    crate::distribution::peer_rank_marker_name(
                        rank,
                        grant.core.deployment_id.as_deref(),
                    )
                };
                crate::distribution::write_verified_marker_at(
                    entry.directory(),
                    &target_verified_marker,
                    verified.envelope,
                    &grant.core.export,
                    if complete { 0 } else { rank },
                    grant.core.deployment_id.as_deref(),
                    grant.core.tensor_parallel,
                    complete,
                    &file_ranges,
                )?;
                if !pre_stats
                    .as_deref()
                    .is_some_and(|before| requested_file_stats_unchanged(entry.directory(), before))
                {
                    let entry = downloads.swap_remove(idx);
                    agent.disqualify_entry(&entry);
                    session_cache.evict_entry(entry.model(), entry.id());
                    drop(entry);
                    return Err(format!(
                        "{directory}: cached core files changed while persisting verification marker and entry was disqualified"
                    )
                    .into());
                }
                Agent::publish_orbit_source_refs(
                    &root,
                    entry,
                    &grant,
                    rank,
                    directory,
                    verified.envelope,
                )?;
                session_cache.invalidate_directory(directory, Some(verified.envelope));
                eprintln!("{directory}: verified existing cached core");
                return Ok(json!({"received": 0, "verified": true})
                    .to_string()
                    .into_bytes());
            }
            Ok(None) => {
                let entry = downloads.swap_remove(idx);
                agent.disqualify_entry(&entry);
                session_cache.evict_entry(entry.model(), entry.id());
                drop(entry);
                if source_key == agent.key.public() {
                    return Err(format!(
                        "{directory}: cached core verification returned no metadata and was disqualified"
                    )
                    .into());
                }
                eprintln!(
                    "{directory}: existing cached core verification returned no metadata; fetching fresh copy from {address}"
                );
            }
            Err(error) => {
                if failure_is_publisher_mismatch(&entry_primary, expected_envelope, &publisher) {
                    return Err(format!(
                        "{directory}: cached core rejected by publisher profile: {error}"
                    )
                    .into());
                }
                // Disqualify this on-disk entry identity so subsequent HAVE calls do not hit it
                // while it remains corrupted on disk, without poisoning unrelated cache entries.
                let entry = downloads.swap_remove(idx);
                agent.disqualify_entry(&entry);
                session_cache.evict_entry(entry.model(), entry.id());
                drop(entry);
                if source_key == agent.key.public() {
                    return Err(format!(
                        "{directory}: cached core failed verification and was disqualified: {error}"
                    )
                    .into());
                }
                eprintln!(
                    "{directory}: existing cached core failed verification ({error}); fetching fresh copy from {address}"
                );
            }
        }
    }
    let fabric_source = if grant.transfer_fabric.is_some() {
        super::fabric::topology(&grant)?;
        if let Some(member) = grant.member(&source_key) {
            if member.rank != super::fabric::source_rank(&grant) {
                return Err("transfer source differs from the fabric core source".into());
            }
            Some(member.rank)
        } else if rank == 0
            && grant
                .core
                .source
                .as_ref()
                .is_some_and(|s| s.public_key == source_key.to_hex())
        {
            None // The one ingress transfer from a source outside the fabric membership.
        } else {
            return Err("fabric transfer source must be a member, or ingress to rank zero".into());
        }
    } else {
        None
    };
    let streams = match request.get("streams") {
        None => 1,
        Some(value) => value
            .as_u64()
            .filter(|n| (1..=64).contains(n))
            .ok_or("transfer streams must be in 1..=64")? as usize,
    };
    if streams > 1 && fabric_source.is_none() {
        return Err("parallel core transfers require fabric endpoints".into());
    }
    let mut received = 0u64;
    for (file_index, file) in files.iter().enumerate() {
        let name = field(file, "name")?;
        let size = file["size"].as_u64().ok_or("file lacks size")?;
        let ranges = cache::ranges_from_json(size, file.get("ranges"))?;
        let entry = format!("{directory}/{name}");
        if let Some(path) = cache::have(&staging, "core", &entry, size)? {
            pinned.pin(cache::unit(&staging, &path));
            continue;
        }
        if source_key == agent.key.public() {
            return Err(
                format!("{directory}: staged file {name} is missing before verification").into(),
            );
        }
        let started = Instant::now();
        let path = if let Some(source) = fabric_source {
            let route = super::fabric::topology(&grant)?.path(source, rank)?;
            eprintln!(
                "{name}: fabric TCP {} ({streams} streams)",
                route
                    .iter()
                    .map(|r| grant.members[*r].name.as_str())
                    .collect::<Vec<_>>()
                    .join(" -> ")
            );
            let allow_sparse = name == grant.primary()
                || file.get("sparse").and_then(Value::as_bool).unwrap_or(false);
            cache::store_core_parallel(
                &staging,
                &entry,
                size,
                &ranges,
                allow_sparse,
                streams,
                |stream, part| {
                    let upstream = fabric_upstream(
                        agent,
                        &grant,
                        &json!({
                            "grant": request["grant"], "source_rank": source, "destination_rank": rank,
                            "rail": (file_index + stream) % 2,
                            "name": name, "size": size, "ranges": part,
                        }),
                        rank,
                    )?;
                    Ok(upstream.into_body())
                },
            )?
        } else {
            let mut session = Session::connect(address, &agent.key)?;
            authenticate_source(agent, &mut session, source_key)?;
            session.write_frame(
                frame::FETCH,
                &serde_json::to_vec(&json!({
                    "grant": request["grant"], "name": name, "ranges": ranges,
                }))?,
            )?;
            expect_bytes(&mut session, cache::range_bytes(&ranges))?;
            let allow_sparse = name == grant.primary()
                || file.get("sparse").and_then(Value::as_bool).unwrap_or(false);
            cache::store_core(
                &staging,
                &entry,
                size,
                &ranges,
                allow_sparse,
                &mut session.body(),
            )?
        };
        let length = cache::range_bytes(&ranges);
        pinned.pin(cache::unit(&staging, &path));
        received += length;
        eprintln!(
            "{name}: received {length} bytes in {:.2}s ({:.1} MiB/s)",
            started.elapsed().as_secs_f64(),
            length as f64 / (1 << 20) as f64 / started.elapsed().as_secs_f64()
        );
    }
    let complete = rank == 0;
    let published = if agent.verify_envelope_on_run {
        // Real payload cores: authenticate metadata first, move into the exclusively-locked
        // Helios staging tree, then run full stored-data verification in place so `ctime` stays
        // unchanged between verification and `deduplicate_staged_payloads_verified`.
        let published_res = (|| -> Result<CacheEntry, Failure> {
            let meta_core = open_verified_core(
                &primary,
                &publisher,
                (!complete).then_some(rank),
                grant.core.tensor_parallel,
                grant.core.deployment_id.as_deref(),
            )?;
            let envelope = meta_core.envelope_digest();
            if let Some(expected) = expected_envelope
                && envelope != expected
            {
                return Err("staged core signed envelope differs from the grant".into());
            }
            let identity = meta_core.identity().map_err(|e| Failure::from(e.to_string()))?;
            drop(meta_core);
            agent.publish_verified_orbit_entry(
                staged_dir,
                &grant,
                rank,
                directory,
                &identity.model,
                &identity.hardware,
                identity.tensor_parallel,
                envelope,
                &requested_ranges_map,
                |staged_primary| {
                    verify_core_for_staging(
                        staged_primary,
                        (!complete).then_some(rank),
                        grant.core.tensor_parallel,
                        grant.core.deployment_id.as_deref(),
                        Some(envelope),
                        &publisher,
                    )
                },
            )
        })();
        match published_res {
            Ok(entry) => entry,
            Err(error) => {
                let _ = fs::remove_dir_all(staged_dir);
                return Err(format!(
                    "{directory}: stored data fetched from {address} failed verification and was removed: {error}"
                )
                .into());
            }
        }
    } else {
        let verified_meta = match (agent.verifier)(
            &primary,
            (!complete).then_some(rank),
            grant.core.tensor_parallel,
            grant.core.deployment_id.as_deref(),
            expected_envelope,
            &publisher,
        ) {
            Ok(meta) => meta,
            Err(error) => {
                let _ = fs::remove_dir_all(staged_dir);
                return Err(format!(
                    "{directory}: stored data fetched from {address} failed verification and was removed: {error}"
                )
                .into());
            }
        };
        agent.publish_orbit_entry(
            staged_dir,
            &grant,
            rank,
            directory,
            &requested_ranges_map,
            verified_meta,
        )?
    };
    session_cache.invalidate_directory(directory, expected_envelope);
    pin_download(downloads, published);
    for removed in cache::evict(&cache::cores_directory(&staging), &agent.pins)? {
        eprintln!("removed abandoned staging {}", removed.display());
    }
    eprintln!("{directory}: stored data verified");
    Ok(json!({"received": received, "verified": true})
        .to_string()
        .into_bytes())
}

fn authenticate_source(
    agent: &Agent,
    session: &mut Session,
    expected: PublicKey,
) -> Result<(), Failure> {
    exchange_hello(session, &agent.hello()?)?;
    if session.remote() != expected {
        return Err(
            "transfer connection authenticated a different node than the grant names".into(),
        );
    }
    Ok(())
}

fn expect_bytes(session: &mut Session, expected: u64) -> Result<(), Failure> {
    let (tag, length) = session.read_header()?;
    if tag == frame::ERROR {
        return Err(
            String::from_utf8_lossy(&session.read_body(length, FRAME_LIMIT)?)
                .into_owned()
                .into(),
        );
    }
    if tag != frame::OK || length != expected {
        return Err("unexpected byte count or response to core FETCH".into());
    }
    Ok(())
}

fn fabric_request(grant: &Grant, request: &Value) -> Result<(Vec<usize>, usize, u64), Failure> {
    super::fabric::topology(grant)?;
    let rank = |field: &str| -> Result<usize, Failure> {
        let value = request[field]
            .as_u64()
            .ok_or("fabric FETCH lacks rank or rail")?;
        usize::try_from(value).map_err(|_| "fabric FETCH rank overflows".into())
    };
    let source = rank("source_rank")?;
    if source != super::fabric::source_rank(grant) {
        return Err("fabric FETCH source differs from the grant's core source".into());
    }
    let path = super::fabric::topology(grant)?.path(source, rank("destination_rank")?)?;
    let rail = rank("rail")?;
    if rail >= 2 {
        return Err("fabric FETCH rail is outside the fabric capacity".into());
    }
    let name = field(request, "name")?;
    if !grant.core.files.iter().any(|file| file == name) {
        return Err("fabric FETCH file is outside the grant's core".into());
    }
    let size = request["size"]
        .as_u64()
        .ok_or("fabric FETCH lacks file size")?;
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    Ok((path, rail, cache::range_bytes(&ranges)))
}

/// Pull from the preceding rank on the payload path. Every connection stays on one physical link.
fn fabric_upstream(
    agent: &Agent,
    grant: &Grant,
    request: &Value,
    rank: usize,
) -> Result<Session, Failure> {
    let (path, rail, length) = fabric_request(grant, request)?;
    let index = path
        .iter()
        .position(|r| *r == rank)
        .ok_or("node is outside the transfer path")?;
    let previous = *path
        .get(index.checked_sub(1).ok_or("source has no upstream hop")?)
        .ok_or("missing upstream hop")?;
    let (local, remote) = super::fabric::topology(grant)?.hop(rank, previous, rail)?;
    let mut upstream = Session::connect_from(local, remote, &agent.key)?;
    authenticate_source(
        agent,
        &mut upstream,
        PublicKey::from_hex(&grant.members[previous].public_key)?,
    )?;
    upstream.write_frame(frame::FETCH_FABRIC, &serde_json::to_vec(request)?)?;
    expect_bytes(&mut upstream, length)?;
    Ok(upstream)
}

fn fetch_fabric(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    preauth_guard: &mut Option<SlotGuard>,
    request: &Value,
) -> Result<(), Failure> {
    let grant = agent.grant(&request["grant"])?;
    let (path, rail, length) = fabric_request(&grant, request)?;
    let rank = grant
        .member(&agent.key.public())
        .ok_or("this relay is outside the grant")?
        .rank;
    let index = path
        .iter()
        .position(|r| *r == rank)
        .ok_or("this relay is outside the transfer path")?;
    let downstream = *path
        .get(index + 1)
        .ok_or("destination cannot relay its own FETCH")?;
    if session.remote() != PublicKey::from_hex(&grant.members[downstream].public_key)? {
        return Err("fabric FETCH did not arrive from the next member on its path".into());
    }
    let (from, to) = super::fabric::topology(&grant)?.hop(downstream, rank, rail)?;
    let (local, remote) = session.addresses()?;
    if local != std::net::SocketAddr::V4(to) || remote.ip() != std::net::IpAddr::V4(from) {
        return Err("fabric FETCH did not use the signed fabric interfaces".into());
    }
    *preauth_guard = None;
    session.transfer_timeout()?;
    if index == 0 {
        return fetch(agent, session, pinned, preauth_guard, request);
    }
    let mut upstream = fabric_upstream(agent, &grant, request, rank)?;
    // One encrypted record at a time; TCP backpressure bounds memory at every hop.
    session.write_frame_from(frame::OK, length, &mut upstream.body())
}

/// Serve byte ranges of a core file to a member of the grant.
fn fetch(
    agent: &Agent,
    session: &mut Session,
    pinned: &mut Pinned,
    preauth_guard: &mut Option<SlotGuard>,
    request: &Value,
) -> Result<(), Failure> {
    let grant = agent.grant(&request["grant"])?;
    if grant.member(&session.remote()).is_none() {
        return Err(format!(
            "{} is not a member of the grant",
            session.remote().fingerprint()
        )
        .into());
    }
    *preauth_guard = None;
    session.transfer_timeout()?;
    let name = field(request, "name")?;
    if !grant.core.files.iter().any(|f| f == name) {
        return Err(format!("{name} is not a file of the grant's core").into());
    }
    let mine = agent.key.public().to_hex();
    let mut _lease: Option<CacheEntry> = None;
    let staging = agent.staging_root();
    let path = match &grant.core.source {
        Some(source) if source.public_key == mine => Path::new(&source.path)
            .parent()
            .ok_or("source path has no directory")?
            .join(name),
        _ => {
            let expected_envelope = grant.core.expected_envelope();
            if let Some(entry) = agent
                .resolve_orbit_entry_matching(&grant.complete_directory(), expected_envelope)?
                && entry_file_path(&entry, grant.primary(), name).is_file()
            {
                let file_path = entry_file_path(&entry, grant.primary(), name);
                _lease = Some(entry);
                file_path
            } else if let Some(rank) = grant.member(&agent.key.public()).map(|m| m.rank)
                && let Some(entry) = agent
                    .resolve_orbit_entry_matching(&grant.cache_directory(rank), expected_envelope)?
                && entry_file_path(&entry, grant.primary(), name).is_file()
            {
                let file_path = entry_file_path(&entry, grant.primary(), name);
                _lease = Some(entry);
                file_path
            } else {
                let complete = cache::entry(
                    &staging,
                    "cores",
                    &format!("{}/{name}", grant.complete_directory()),
                )?;
                if complete.is_file() {
                    complete
                } else {
                    let rank = grant
                        .member(&agent.key.public())
                        .map(|m| m.rank)
                        .ok_or("this node holds no copy of the core")?;
                    cache::entry(
                        &staging,
                        "cores",
                        &format!("{}/{name}", grant.cache_directory(rank)),
                    )?
                }
            }
        }
    };
    let _staging_lease = if _lease.is_none() && path.starts_with(&staging) {
        let unit = cache::unit(&staging, &path);
        pinned.pin(unit.clone());
        Some(cache::Lease::shared(&unit)?)
    } else {
        None
    };
    let file = File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let size = file.metadata()?.len();
    let ranges = cache::ranges_from_json(size, request.get("ranges"))?;
    let mut reader = cache::RangeReader::new(&file, &ranges);
    let result = session.write_frame_from(frame::OK, cache::range_bytes(&ranges), &mut reader);
    for &(offset, nbytes) in &ranges {
        flare_helios::release_page_cache_range(&file, offset, nbytes);
    }
    result
}

/// Read a range of a node-local file: how a controller mirrors a core's header and index.
fn get(session: &mut Session, request: &Value) -> Result<(), Failure> {
    let path = Path::new(field(request, "path")?);
    if !path.is_absolute() {
        return Err("GET needs an absolute path".into());
    }
    let offset = request["offset"].as_u64().ok_or("request lacks offset")?;
    let nbytes = request["nbytes"].as_u64().ok_or("request lacks nbytes")?;
    if nbytes > 256 << 20 {
        return Err("GET reads at most 256 MiB".into());
    }
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let size = file.metadata()?.len();
    let ranges = [(offset, nbytes)];
    cache::validate_ranges(size, &ranges)?;
    let mut reader = cache::RangeReader::new(&file, &ranges);
    let result = session.write_frame_from(frame::OK, nbytes, &mut reader);
    flare_helios::release_page_cache_range(&file, offset, nbytes);
    result
}

/// A core's primary file size and its companions with their sizes.
fn stat(request: &Value) -> Result<Vec<u8>, Failure> {
    let path = Path::new(field(request, "path")?);
    if !path.is_absolute() {
        return Err("STAT needs an absolute path".into());
    }
    let size = core_file_size(path)?;
    let directory = path.parent().ok_or("path has no directory")?;
    let companions = flare_helios::runtime_core::core_companions(path)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|name| {
            let size = core_file_size(&directory.join(&name))?;
            Ok(json!({"name": name, "size": size}))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    Ok(json!({"size": size, "companions": companions})
        .to_string()
        .into_bytes())
}

fn core_file_size(path: &Path) -> Result<u64, Failure> {
    let info =
        fs::metadata(path).map_err(|e| format!("cannot stat core file {}: {e}", path.display()))?;
    if !info.is_file() {
        return Err(format!(
            "core file must resolve to a regular file: {}",
            path.display()
        )
        .into());
    }
    Ok(info.len())
}

fn run(agent: &Arc<Agent>, request: &Value) -> Result<Arc<Group>, Failure> {
    let (grant, owner) = agent.grant_with_signer(&request["grant"])?;
    let rank = request["rank"].as_u64().ok_or("request lacks rank")? as usize;
    let mine = agent.key.public();
    let member = grant
        .rank(rank)
        .ok_or_else(|| format!("the grant has no rank {rank}"))?;
    if member.public_key != mine.to_hex() {
        return Err(format!("the grant names another node at rank {rank}").into());
    }
    let mut pins = Pinned::new(&agent.pins);
    let binary = if request["binary"].is_null() {
        agent.executable.clone()
    } else {
        let binary_name = field(request, "binary")?;
        let binary = cache::entry(&agent.cache, "bin", binary_name)?;
        if !binary.is_file() {
            return Err(format!("executable {binary_name} is not cached").into());
        }
        pins.pin(binary.clone());
        binary
    };
    let publisher: Publisher = serde_json::from_value(request["publisher"].clone())?;
    publisher.validate().map_err(|e| e.to_string())?;
    let local_core = rank == 0
        || grant.single_host
        || grant
            .core
            .source
            .as_ref()
            .is_some_and(|source| source.public_key == mine.to_hex());
    let mut core_lease: Option<CacheEntry> = None;
    let mut staging_lease: Option<cache::Lease> = None;
    let expected_envelope = grant.core.expected_envelope();
    let core = if local_core {
        let path = match &grant.core.source {
            Some(source) if source.public_key == mine.to_hex() => {
                let path = PathBuf::from(&source.path);
                core_lease = agent
                    .core_root()
                    .ok()
                    .and_then(|root| root.entry_for_path(&path).ok().flatten());
                path
            }
            _ => {
                let directory = if rank == 0 {
                    grant.complete_directory()
                } else {
                    grant.cache_directory(rank)
                };
                if let Some(entry) =
                    agent.resolve_orbit_entry_matching(&directory, expected_envelope)?
                {
                    let path = entry.directory().join("model.safetensors");
                    core_lease = Some(entry);
                    path
                } else {
                    let staging = agent.staging_root();
                    let path = cache::entry(
                        &staging,
                        "cores",
                        &format!("{directory}/{}", grant.primary()),
                    )?;
                    let unit = cache::unit(&staging, &path);
                    pins.pin(unit.clone());
                    staging_lease = Some(cache::Lease::shared(&unit)?);
                    path
                }
            }
        };
        if !path.is_file() {
            return Err(format!("core {} is not on this node", path.display()).into());
        }
        if agent.verify_envelope_on_run
            && let Some(expected) = expected_envelope
        {
            let complete = rank == 0 || grant.single_host;
            let verified = open_verified_core(
                &path,
                &publisher,
                (!complete).then_some(rank),
                grant.core.tensor_parallel,
                grant.core.deployment_id.as_deref(),
            )?;
            if verified.envelope_digest() != expected {
                return Err(format!(
                    "core {} signed envelope differs from the grant",
                    path.display()
                )
                .into());
            }
        }
        Some(path)
    } else {
        None
    };
    let profile = agent
        .cache
        .join("publishers")
        .join(format!("{}.json", publisher.fingerprint()));
    fs::write(&profile, serde_json::to_vec(&vec![&publisher])?)?;
    let mut command = Command::new(&binary);
    command.arg("run");
    if let Some(core_path) = &core {
        command.arg(core_path);
    }
    command.arg("--core-cache").arg(&agent.core_cache);
    if !grant.single_host {
        let port = grant
            .rendezvous
            .rsplit_once(':')
            .map(|(_, port)| port)
            .ok_or("grant rendezvous lacks a port")?;
        command
            .arg("--rank")
            .arg(rank.to_string())
            .arg("--rendezvous")
            .arg(if rank == 0 {
                format!("0.0.0.0:{port}")
            } else {
                grant.rendezvous.clone()
            });
    }
    if grant.roce_ring && grant.roce_chain {
        return Err("grant selects both ring and chain".into());
    }
    if grant.roce_hairpin && !grant.roce_ring && !grant.roce_chain {
        return Err("grant hardware hairpin requires ring or chain".into());
    }
    let strip_tp = grant.core.tensor_parallel.is_some();
    let strip_deployment = grant.core.deployment_id.is_some();
    let mut skip_next = false;
    for arg in &grant.serving {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--roce-ring"
            || arg == "--roce-chain"
            || arg == "--roce-proxy"
            || arg == "--roce-hairpin"
        {
            continue;
        }
        if strip_tp {
            if arg == "--tensor-parallel" {
                skip_next = true;
                continue;
            }
            if arg.starts_with("--tensor-parallel=") {
                continue;
            }
        }
        if strip_deployment {
            if arg == "--deployment" {
                skip_next = true;
                continue;
            }
            if arg.starts_with("--deployment=") {
                continue;
            }
        }
        command.arg(arg);
    }
    if let Some(tp) = grant.core.tensor_parallel {
        command.arg("--tensor-parallel").arg(tp.to_string());
    }
    if let Some(deployment_id) = &grant.core.deployment_id {
        command.arg("--deployment").arg(deployment_id);
    }
    if rank == 0 {
        command.args(&grant.rank_zero);
    }
    append_rank_shape(&mut command, grant.roce_ring, grant.roce_chain, grant.roce_hairpin);
    // The controller accepted the publisher at its own terminal; the rank still verifies the
    // core and matches the exact key and namespace before loading.
    command
        .arg("--publisher-keys")
        .arg(&profile)
        .arg("--dangerously-approve-key")
        .arg(publisher.fingerprint())
        .arg("--dangerously-accept-publisher")
        .arg(&publisher.namespace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // The rank sees only its GPUs, in the grant's order; a member naming none takes the whole
    // node, as a rank started by hand would.
    let gpus = member.gpus.clone();
    if !gpus.is_empty() {
        let present = (agent.gpus)()?;
        for uuid in &gpus {
            if !present.iter().any(|g| &g.uuid == uuid) {
                return Err(format!("this node has no GPU {uuid}").into());
            }
        }
        command.env("CUDA_VISIBLE_DEVICES", gpu::visible_devices(&gpus));
        command.arg("--gpus").arg(
            (0..gpus.len())
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    let rank_zero_base = if rank == 0 {
        Some(resolve_rank_zero_base_url(&grant.rank_zero)?)
    } else {
        None
    };
    // Refresh overlapping single-host sleeping standbys synchronously before admitting a new
    // launch so a direct `/v1/wake_up` or `--wake-on-request` wake never lags behind the 1 s poll.
    let standbys_to_refresh: Vec<Arc<Group>> = {
        let groups = agent.groups.lock().unwrap();
        groups
            .iter()
            .filter(|g| {
                g.can_share_standby_gpus()
                    && g.metrics_url.is_some()
                    && gpus_overlap(&g.gpus, &gpus)
            })
            .cloned()
            .collect()
    };
    for standby in standbys_to_refresh {
        standby.scrape();
    }
    let mut groups = agent.groups.lock().unwrap();
    {
        let ops = agent.exclusive_ops.lock().unwrap();
        if ops.prepares > 0 || ops.checks > 0 {
            return Err(
                "cannot start a serving group while preparation or fabric check is active".into(),
            );
        }
    }
    for current in groups
        .iter()
        .filter(|g| g.running() && !g.can_share_standby_gpus())
    {
        if gpus_overlap(&current.gpus, &gpus) {
            return Err(format!(
                "group {} ({}) runs on this node as rank {} and holds {}",
                current.id,
                current.name,
                current.rank,
                if current.gpus.is_empty() {
                    "every GPU".to_owned()
                } else {
                    current.gpus.join(",")
                }
            )
            .into());
        }
    }
    let parent_pid = unsafe { libc::getpid() };
    // SAFETY: `pre_exec` calls only async-signal-safe syscalls (`setpgid`, `prctl`, `getppid`,
    // `_exit`) to isolate the rank in its own process group and deliver `SIGTERM` if the agent
    // dies unexpectedly.
    unsafe {
        command.pre_exec(move || {
            let _ = libc::setpgid(0, 0);
            #[cfg(target_os = "linux")]
            {
                let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = parent_pid;
            Ok(())
        });
    }
    let mut child = agent
        .spawner
        .spawn(command)
        .map_err(|e| format!("cannot start {}: {e}", binary.display()))?;
    let core_display = core
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| grant.primary().to_owned());
    let group = Arc::new(Group {
        id: grant.group.clone(),
        name: grant.name.clone(),
        rank,
        single_host: grant.members.len() == 1,
        core: core_display,
        spec_digest: grant.spec_digest.clone(),
        owner: Some(owner),
        world_size: Some(grant.members.len()),
        rank_bytes: member.rank_bytes,
        gpus,
        pid: child.id() as i32,
        reap: Mutex::new(()),
        exited: AtomicBool::new(false),
        metrics_url: rank_zero_base
            .as_ref()
            .map(|base| format!("{base}/metrics?format=json")),
        api_url: rank_zero_base,
        api_key_file: (rank == 0)
            .then(|| api_key_file(&grant.rank_zero))
            .flatten(),
        config_file: (rank == 0)
            .then(|| config_file(&grant.rank_zero))
            .flatten(),
        started: Instant::now(),
        metrics: Mutex::new(None),
        sleep_state: Mutex::new(GroupSleepState::Awake),
        log: Mutex::new(Log {
            lines: VecDeque::new(),
            bytes: 0,
            exit: None,
            subscribers: Vec::new(),
            pins: Some(pins),
            core_lease,
            staging_lease,
        }),
    });
    groups.push(group.clone());
    prune_groups(&mut groups, Instant::now());
    drop(groups);
    eprintln!(
        "group {} ({}) rank {rank}: started pid {} on {}",
        group.id,
        group.name,
        group.pid,
        if group.gpus.is_empty() {
            "the node's GPUs".to_owned()
        } else {
            group.gpus.join(",")
        }
    );
    let forwarder_state = Arc::new((Mutex::new(2usize), Condvar::new()));
    let mut forwarders = Vec::new();
    for output in [
        Box::new(child.stdout.take().unwrap()) as Box<dyn Read + Send>,
        Box::new(child.stderr.take().unwrap()),
    ] {
        let group = group.clone();
        let state = forwarder_state.clone();
        forwarders.push(thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                group.push(line);
            }
            let (lock, cvar) = &*state;
            let mut remaining = lock.lock().unwrap();
            *remaining -= 1;
            if *remaining == 0 {
                cvar.notify_all();
            }
        }));
    }
    let finished = group.clone();
    thread::spawn(move || {
        #[cfg(target_os = "linux")]
        let status = {
            // Wait for the child to exit without reaping so its PID stays reserved until `reap`
            // is locked and `exited` is published, preventing STOP from signaling a reused PID.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            loop {
                let rc = unsafe {
                    libc::waitid(
                        libc::P_PID,
                        finished.pid as libc::id_t,
                        &mut info,
                        libc::WEXITED | libc::WNOWAIT,
                    )
                };
                if rc == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break;
                }
            }
            let _reap = finished.reap.lock().unwrap();
            finished.exited.store(true, Ordering::Release);
            child.wait()
        };
        #[cfg(not(target_os = "linux"))]
        let status = {
            let status = child.wait();
            let _reap = finished.reap.lock().unwrap();
            finished.exited.store(true, Ordering::Release);
            status
        };
        let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
        let (lock, cvar) = &*forwarder_state;
        let deadline = Instant::now() + FORWARDER_DRAIN_TIMEOUT;
        let mut remaining = lock.lock().unwrap();
        while *remaining > 0 {
            let Some(wait) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (guard, result) = cvar.wait_timeout(remaining, wait).unwrap();
            remaining = guard;
            if result.timed_out() {
                break;
            }
        }
        let drained = *remaining == 0;
        drop(remaining);
        eprintln!(
            "group {} rank {}: exited with status {code}",
            finished.id, finished.rank
        );
        // Always finish the group so GPUs, pins, and cache leases release even if an orphaned
        // grandchild kept stdout/stderr open past `FORWARDER_DRAIN_TIMEOUT`.
        finished.finish(code);
        if drained {
            for forwarder in forwarders {
                let _ = forwarder.join();
            }
        }
    });
    Ok(group)
}

fn named_group(agent: &Agent, request: &Value) -> Result<Arc<Group>, Failure> {
    agent.find_group(request["group"].as_str())
}

fn attach(agent: &Agent, request: &Value) -> Result<Arc<Group>, Failure> {
    named_group(agent, request)
}

/// Send the group's retained output, then live output until it exits or the peer leaves.
fn stream_group(session: &mut Session, group: &Group) -> Result<(), Failure> {
    let (retained, exit, events) = group.subscribe();
    for line in retained {
        session.write_frame(frame::LOG, line.as_bytes())?;
    }
    if let Some(code) = exit {
        return session.write_frame(frame::EXIT, &code.to_le_bytes());
    }
    loop {
        match events.recv_timeout(Duration::from_secs(20)) {
            Ok(Event::Line(line)) => session.write_frame(frame::LOG, line.as_bytes())?,
            Ok(Event::Exit(code)) => return session.write_frame(frame::EXIT, &code.to_le_bytes()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // An empty LOG frame keeps a silent attachment alive and detects a departed peer.
                session.write_frame(frame::LOG, b"")?;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let code = group.exit().unwrap_or(-1);
                return session.write_frame(frame::EXIT, &code.to_le_bytes());
            }
        }
    }
}

fn resolve_group_api_key(group: &Group) -> Result<Option<String>, Failure> {
    let home = super::home();
    let config_path = group
        .config_file
        .as_deref()
        .map(|path| crate::config::expand(&home, path))
        .unwrap_or_else(|| home.join(".config/flare/config.toml"));
    let config = crate::config::Configuration::load(&config_path, group.config_file.is_some())?;
    let key = config.api_key(group.api_key_file.as_deref())?;
    Ok((!key.is_empty()).then_some(key))
}

fn post_rank_zero_admin(
    group: &Group,
    path: &str,
    body: &Value,
    timeout: Duration,
) -> Result<Vec<u8>, Failure> {
    if !group.running() {
        return Err(format!("group {} rank {} is not running", group.id, group.rank).into());
    }
    let Some(base) = group.api_url.as_deref() else {
        return Err(format!(
            "group {} rank {} is not rank 0; send administration requests to rank 0",
            group.id, group.rank
        )
        .into());
    };
    let url = format!("{base}{path}");
    let api_key = resolve_group_api_key(group)?;
    let client: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = client.post(&url).header("Content-Type", "application/json");
    if let Some(key) = api_key {
        request = request.header("Authorization", &format!("Bearer {key}"));
    }
    let mut response = request
        .send(serde_json::to_vec(body)?)
        .map_err(|error| format!("POST {url}: {error}"))?;
    let status = response.status().as_u16();
    let bytes = response
        .body_mut()
        .read_to_vec()
        .map_err(|error| format!("POST {url} response read failed: {error}"))?;
    if (200..300).contains(&status) {
        return Ok(bytes);
    }
    let detail = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes).trim().to_owned());
    Err(format!("POST {url} returned HTTP {status}: {detail}").into())
}

fn sleep_group(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    let level = request
        .get("level")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    if level != 1 && level != 2 {
        return Err(format!("invalid sleep level {level}: expected 1 or 2").into());
    }
    let timeout_seconds = request
        .get("timeout_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(30);
    if !(1..=3600).contains(&timeout_seconds) {
        return Err(
            format!("invalid timeout_seconds {timeout_seconds}: expected 1..=3600").into(),
        );
    }
    if group.is_waking() {
        return Err(format!("group {} ({}) is currently waking", group.id, group.name).into());
    }
    // Allow drain timeout plus time to back up weights to host RAM and unmap VMM allocations.
    let http_timeout = Duration::from_secs(timeout_seconds.saturating_add(300));
    let bytes = post_rank_zero_admin(
        &group,
        "/v1/sleep",
        &json!({
            "level": level,
            "timeout_seconds": timeout_seconds,
        }),
        http_timeout,
    )?;
    let recorded_level = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v.get("level").and_then(Value::as_u64))
        .and_then(|v| u8::try_from(v).ok())
        .unwrap_or(level as u8);
    group.record_sleep(recorded_level);
    Ok(bytes)
}

fn wake_group(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    if !group.running() {
        return Err(format!("group {} rank {} is not running", group.id, group.rank).into());
    }
    // Refresh overlapping sleeping groups synchronously before checking awake GPU holders so
    // an external wake never goes undetected behind the 1 s background metrics poll.
    let other_standbys: Vec<Arc<Group>> = {
        let groups = agent.groups.lock().unwrap();
        groups
            .iter()
            .filter(|other| {
                !Arc::ptr_eq(other, &group)
                    && other.running()
                    && other.is_sleeping()
                    && other.metrics_url.is_some()
                    && gpus_overlap(&other.gpus, &group.gpus)
            })
            .cloned()
            .collect()
    };
    for standby in other_standbys {
        standby.scrape();
    }
    let previous_level = {
        let groups = agent.groups.lock().unwrap();
        if !group.running() {
            return Err(format!("group {} rank {} is not running", group.id, group.rank).into());
        }
        for current in groups
            .iter()
            .filter(|other| !Arc::ptr_eq(other, &group) && other.running() && !other.is_sleeping())
        {
            if gpus_overlap(&current.gpus, &group.gpus) {
                return Err(format!(
                    "cannot wake group {} ({}): group {} ({}) runs on this node as rank {} and holds {}",
                    group.id,
                    group.name,
                    current.id,
                    current.name,
                    current.rank,
                    if current.gpus.is_empty() {
                        "every GPU".to_owned()
                    } else {
                        current.gpus.join(",")
                    }
                )
                .into());
            }
        }
        // Reserve GPU exclusivity atomically across the in-flight `/v1/wake_up` call.
        group.begin_wake()?
    };
    // Level-2 wake reloads weights from local core files before returning.
    match post_rank_zero_admin(&group, "/v1/wake_up", &json!({}), Duration::from_secs(600)) {
        Ok(bytes) => {
            group.finish_wake(true, previous_level);
            Ok(bytes)
        }
        Err(err) => {
            group.finish_wake(false, previous_level);
            Err(err)
        }
    }
}

fn stop(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let group = named_group(agent, request)?;
    let running = {
        let _reap = group.reap.lock().unwrap();
        let active = !group.exited.load(Ordering::Acquire) && group.running();
        if active {
            // Signal the child's process group (created via `setpgid(0, 0)`); fall back to the
            // child PID if the group leader already changed groups.
            // SAFETY: Holding `group.reap` prevents the reaper from reaping `group.pid` while
            // `exited` is false, so `group.pid` cannot have been recycled by the kernel.
            let rc = unsafe { libc::kill(-group.pid, libc::SIGTERM) };
            if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                unsafe { libc::kill(group.pid, libc::SIGTERM) };
            }
            eprintln!("group {} rank {}: stop requested", group.id, group.rank);
        }
        active
    };
    Ok(json!({"stopped": running}).to_string().into_bytes())
}

/// Forget completed runs selected by exact launch identifier; never stop a live process.
fn remove(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let id = field(request, "group")?;
    let mut groups = agent.groups.lock().unwrap();
    if groups.iter().any(|group| group.id == id && group.running()) {
        return Err(format!("group {id} is running; stop it before removing it").into());
    }
    let before = groups.len();
    groups.retain(|group| group.id != id);
    Ok(json!({"removed": before - groups.len()})
        .to_string()
        .into_bytes())
}

fn status(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let groups = agent.groups();
    let describe = |g: &Group| {
        json!({
            "id": g.id,
            "name": g.name,
            "rank": g.rank,
            "core": g.core,
            "gpus": g.gpus,
            "pid": g.pid,
            "running": g.running(),
            "sleeping": g.is_sleeping(),
            "sleep_level": g.sleep_level(),
            "exit": g.exit(),
            "uptime_seconds": g.started.elapsed().as_secs(),
            "spec_digest": g.spec_digest,
            "owner": g.owner,
            "world_size": g.world_size,
            "rank_bytes": g.rank_bytes,
        })
    };
    let (gpus, gpus_error) = match (agent.gpus)() {
        Ok(gpus) => (
            gpus.iter()
                .map(|gpu| {
                    let holder = groups
                        .iter()
                        .find(|g| {
                            g.running()
                                && !g.can_share_standby_gpus()
                                && g.gpus.contains(&gpu.uuid)
                        })
                        .map(|g| g.id.clone());
                    let sleeping_groups: Vec<String> = groups
                        .iter()
                        .filter(|g| g.running() && g.is_sleeping() && g.gpus.contains(&gpu.uuid))
                        .map(|g| g.id.clone())
                        .collect();
                    json!({
                        "index": gpu.index,
                        "uuid": gpu.uuid,
                        "name": gpu.name,
                        "revision": gpu.revision,
                        "memory_total": gpu.memory_total,
                        "memory_free": gpu.memory_free,
                        "integrated": gpu.integrated,
                        "group": holder,
                        "sleeping_groups": sleeping_groups,
                    })
                })
                .collect::<Vec<_>>(),
            Value::Null,
        ),
        Err(error) => (Vec::new(), error.to_string().into()),
    };
    let mut reply = json!({
        "name": agent.name,
        "public_key": agent.key.public().to_hex(),
        "fingerprint": agent.key.public().fingerprint(),
        "version": PROTOCOL_VERSION,
        "free_bytes": free_bytes(&agent.core_cache),
        "controllers_revision": agent.dir.controllers()?.map_or(0, |(_, s)| s.revision),
        "group": groups.last().map(|g| describe(g)),
        "groups": groups.iter().map(|g| describe(g)).collect::<Vec<_>>(),
        "gpus": gpus,
        "gpus_error": gpus_error,
        "cores": agent.cores(),
        "supports_spec_digest": true,
    });
    if let Ok(host) = gpu::host_memory() {
        reply["host_memory_total"] = host.total.into();
        reply["host_memory_free"] = host.free.into();
    }
    if let Some(toward) = request["toward"].as_str() {
        reply["address_toward"] = super::address_toward(toward)?.to_string().into();
    }
    Ok(reply.to_string().into_bytes())
}

pub(super) fn append_rank_shape(command: &mut Command, ring: bool, chain: bool, hairpin: bool) {
    if ring || chain {
        command.arg(if ring { "--roce-ring" } else { "--roce-chain" });
        command.arg(if hairpin { "--roce-hairpin" } else { "--roce-proxy" });
    }
}
fn ipv4_same_subnet(a: std::net::Ipv4Addr, b: std::net::Ipv4Addr, prefix: u8) -> bool {
    let mask = if prefix == 0 {
        0u32
    } else {
        !0u32 << (32 - prefix.min(32))
    };
    (u32::from(a) & mask) == (u32::from(b) & mask)
}

fn allowed_probe_subnets(agent: &Agent) -> BTreeMap<String, Vec<(std::net::Ipv4Addr, u8)>> {
    let mut allowed: BTreeMap<String, Vec<(std::net::Ipv4Addr, u8)>> = BTreeMap::new();
    if let Ok(raw) = agent.fabric_record()
        && let Ok(eps) = flare_helios::execution::roce_fabric::decode(&raw)
    {
        for ep in eps {
            if let Some((ip, prefix)) = ep.ipv4 {
                allowed
                    .entry(ip.to_string())
                    .or_default()
                    .push((ip, prefix));
            }
        }
    }
    #[cfg(test)]
    allowed
        .entry("127.0.0.1".to_owned())
        .or_default()
        .push((std::net::Ipv4Addr::LOCALHOST, 8));
    allowed
}

fn fabric_check(agent: &Agent, request: &Value) -> Result<Vec<u8>, Failure> {
    let token = super::unhex(
        request["token"]
            .as_str()
            .ok_or("FABRIC_CHECK requires a hex token")?,
    )?;
    if token.len() != 32 {
        return Err("FABRIC_CHECK token must be 32 bytes".into());
    }
    if request["action"].as_str() == Some("release") {
        let mut ops = agent.exclusive_ops.lock().unwrap();
        ops.probe_cancels.retain(|(entry_token, weak)| {
            let Some(cancel) = weak.upgrade() else {
                return false;
            };
            if entry_token == &token {
                cancel.store(true, std::sync::atomic::Ordering::Release);
                false
            } else {
                true
            }
        });
        return Ok(json!({"released": true}).to_string().into_bytes());
    }
    let guard = Arc::new(agent.acquire_exclusive(ExclusiveKind::FabricCheck)?);
    let allowed_subnets = allowed_probe_subnets(agent);
    match request["action"].as_str() {
        Some("listen") => {
            let raw_ips: Vec<String> = serde_json::from_value(request["ips"].clone())?;
            let mut ips = Vec::new();
            let mut seen = std::collections::BTreeSet::new();
            for ip in raw_ips {
                if seen.insert(ip.clone()) {
                    ips.push(ip);
                }
            }
            if ips.is_empty() {
                return Ok(json!({"listeners": {}}).to_string().into_bytes());
            }
            if ips.len() > super::phase2::MAX_FABRIC_CHECK_ITEMS {
                return Err("FABRIC_CHECK listen IP count exceeds limit".into());
            }
            for ip in &ips {
                if !allowed_subnets.contains_key(ip) {
                    return Err(format!(
                        "FABRIC_CHECK listen IP {ip:?} is not in this node's fabric inventory"
                    )
                    .into());
                }
            }
            let listener_specs: Vec<(String, usize)> = match &request["expected"] {
                Value::Null => ips.iter().map(|ip| (ip.clone(), 1usize)).collect(),
                other => {
                    let map: BTreeMap<String, usize> = serde_json::from_value(other.clone())
                        .map_err(|_| {
                            "FABRIC_CHECK expected must be a map of IP to connection count"
                        })?;
                    let mut specs = Vec::with_capacity(ips.len());
                    for ip in &ips {
                        let Some(&count) = map.get(ip) else {
                            return Err(format!(
                                "FABRIC_CHECK expected map is missing listen IP {ip:?}"
                            )
                            .into());
                        };
                        if count == 0 || count > super::phase2::MAX_FABRIC_CHECK_ITEMS {
                            return Err(format!(
                                "FABRIC_CHECK expected count for {ip:?} must be between 1 and {}",
                                super::phase2::MAX_FABRIC_CHECK_ITEMS
                            )
                            .into());
                        }
                        specs.push((ip.clone(), count));
                    }
                    specs
                }
            };
            let listener_timeout = match &request["timeout_secs"] {
                Value::Null => None,
                other => {
                    let secs = other.as_u64().ok_or(
                        "FABRIC_CHECK timeout_secs must be a positive integer number of seconds",
                    )?;
                    if secs == 0 {
                        return Err("FABRIC_CHECK timeout_secs must be nonzero".into());
                    }
                    Some(
                        Duration::from_secs(secs).clamp(
                            super::phase2::PROBE_LISTENER_MIN_TIMEOUT,
                            super::phase2::PROBE_LISTENER_MAX_TIMEOUT,
                        ),
                    )
                }
            };
            #[cfg(test)]
            if agent.fabric_prober.is_some() {
                let mut listeners = BTreeMap::new();
                for (i, ip) in ips.into_iter().enumerate() {
                    listeners.insert(ip, 40000 + i as u16);
                }
                return Ok(json!({"listeners": listeners}).to_string().into_bytes());
            }
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let holds = {
                let mut ops = agent.exclusive_ops.lock().unwrap();
                if ops.probe_listeners.saturating_add(listener_specs.len())
                    > super::phase2::MAX_FABRIC_CHECK_ITEMS
                {
                    return Err(
                        "node probe listener budget exhausted by active fabric checks".into(),
                    );
                }
                ops.probe_listeners += listener_specs.len();
                ops.probe_cancels
                    .push((token.clone(), Arc::downgrade(&cancel)));
                (0..listener_specs.len())
                    .map(|_| ProbeListenerHold {
                        ops: Arc::clone(&agent.exclusive_ops),
                        _check_guard: Arc::clone(&guard),
                    })
                    .collect::<Vec<_>>()
            };
            let listeners = super::phase2::spawn_probe_listeners(
                &listener_specs,
                &token,
                listener_timeout,
                holds,
                cancel,
            )?;
            Ok(json!({"listeners": listeners}).to_string().into_bytes())
        }
        Some("probe") => {
            let targets: Vec<super::phase2::RailProbeTarget> =
                serde_json::from_value(request["targets"].clone())?;
            if targets.len() > super::phase2::MAX_FABRIC_CHECK_ITEMS {
                return Err("FABRIC_CHECK target count exceeds limit".into());
            }
            for target in &targets {
                let Some(subnets) = allowed_subnets.get(&target.local_ip) else {
                    return Err(format!(
                        "FABRIC_CHECK local IP {:?} is not in this node's fabric inventory",
                        target.local_ip
                    )
                    .into());
                };
                if target.remote_port == 0 {
                    return Err("FABRIC_CHECK remote port must be nonzero".into());
                }
                let remote_ip: std::net::Ipv4Addr = target.remote_ip.parse().map_err(|_| {
                    Failure::from(format!(
                        "FABRIC_CHECK remote IP {:?} must be a valid IPv4 address",
                        target.remote_ip
                    ))
                })?;
                if remote_ip.is_unspecified()
                    || remote_ip.is_broadcast()
                    || remote_ip.is_multicast()
                {
                    return Err(format!(
                        "FABRIC_CHECK remote IP {remote_ip} is not a valid unicast target"
                    )
                    .into());
                }
                if !subnets
                    .iter()
                    .any(|&(local_ip, prefix)| ipv4_same_subnet(local_ip, remote_ip, prefix))
                {
                    return Err(format!(
                        "FABRIC_CHECK remote IP {remote_ip} does not share a fabric subnet with local IP {}",
                        target.local_ip
                    )
                    .into());
                }
            }
            #[cfg(test)]
            let results = if let Some(prober) = &agent.fabric_prober {
                prober(&targets, &token)
            } else {
                super::phase2::run_rail_probes(&targets, &token)
            };
            #[cfg(not(test))]
            let results = super::phase2::run_rail_probes(&targets, &token);
            Ok(json!({"results": results}).to_string().into_bytes())
        }
        other => Err(format!("unknown FABRIC_CHECK action {other:?}").into()),
    }
}

fn resolve_preparation_checkout(agent: &Agent) -> Result<PathBuf, Failure> {
    if let Some(checkout) = &agent.preparation_checkout {
        return Ok(checkout.clone());
    }
    let home = super::home();
    let cfg_path = home.join(".config/flare/config.toml");
    let config = flare::configuration::Configuration::load(&cfg_path, false)?;
    config.preparation_checkout(&home).ok_or_else(|| {
        format!(
            "node {} has no [preparation] checkout configured in {}",
            agent.name,
            cfg_path.display()
        )
        .into()
    })
}

fn query_checkout_source_identity(agent: &Agent) -> Result<(String, Option<PathBuf>), Failure> {
    #[cfg(test)]
    if let Some(identity) = &agent.prepare_identity {
        return Ok((identity.clone(), agent.preparation_checkout.clone()));
    }
    let checkout = resolve_preparation_checkout(agent)?;
    let python = checkout.join(".venv/bin/python");
    if !python.is_file() {
        return Err(format!(
            "preparation python {} not found under [preparation] checkout {}",
            python.display(),
            checkout.display()
        )
        .into());
    }
    let mut cmd = Command::new(&python);
    cmd.current_dir(&checkout)
        .args([
            "-c",
            "from ignition.preparation.host_ranks import source_identity; print(source_identity())",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("cannot query source identity via {}: {e}", python.display()))?;
    const MAX_QUERY_BYTES: usize = 4096;
    let (out_tx, out_rx) = mpsc::sync_channel::<Vec<u8>>(1);
    let (err_tx, err_rx) = mpsc::sync_channel::<Vec<u8>>(1);
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    if let Some(mut s) = stdout {
        let _ = thread::Builder::new()
            .name("prepare-id-stdout".into())
            .spawn(move || {
                let mut buf = Vec::new();
                let _ =
                    std::io::Read::take(&mut s, (MAX_QUERY_BYTES + 1) as u64).read_to_end(&mut buf);
                let _ = out_tx.send(buf);
            });
    } else {
        let _ = out_tx.send(Vec::new());
    }
    if let Some(mut s) = stderr {
        let _ = thread::Builder::new()
            .name("prepare-id-stderr".into())
            .spawn(move || {
                let mut buf = Vec::new();
                let _ =
                    std::io::Read::take(&mut s, (MAX_QUERY_BYTES + 1) as u64).read_to_end(&mut buf);
                let _ = err_tx.send(buf);
            });
    } else {
        let _ = err_tx.send(Vec::new());
    }

    let pgid = child.id() as i32;
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut timed_out = false;
    loop {
        if child_exited_unreaped(pgid) {
            break;
        }
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    // Always terminate the child's process group while the leader is unreaped (zero PID reuse)
    // so stray descendants cannot hold stdio pipes open past leader exit or timeout.
    let exit_code = terminate_unreaped_process_group_and_reap(&mut child);
    if timed_out {
        return Err(format!(
            "source identity query via {} timed out after 15s",
            python.display()
        )
        .into());
    }
    let drain_deadline = deadline.min(Instant::now() + Duration::from_secs(1));
    let out_buf = out_rx
        .recv_timeout(drain_deadline.saturating_duration_since(Instant::now()))
        .map_err(|_| "source identity stdout did not close after process group teardown")?;
    let err_buf = err_rx
        .recv_timeout(drain_deadline.saturating_duration_since(Instant::now()))
        .unwrap_or_default();
    if exit_code != 0 {
        let err_str = String::from_utf8_lossy(&err_buf);
        return Err(format!("source identity query failed: {}", err_str.trim()).into());
    }
    if out_buf.len() > MAX_QUERY_BYTES {
        return Err("preparation source identity query output exceeded 4096 bytes".into());
    }
    let identity = String::from_utf8_lossy(&out_buf).trim().to_owned();
    if identity.is_empty() {
        return Err("preparation source identity query returned empty output".into());
    }
    Ok((identity, Some(checkout)))
}

fn prepare_identity(agent: &Agent) -> Result<Vec<u8>, Failure> {
    let (identity, checkout) = query_checkout_source_identity(agent)?;
    Ok(json!({
        "node": agent.name,
        "source_identity": identity,
        "checkout": checkout,
    })
    .to_string()
    .into_bytes())
}

/// Observe whether the direct child `pid` has exited WITHOUT reaping it, so its PID and PGID
/// remain kernel-pinned until all process-group signaling finishes.
/// Uses POSIX `waitid(P_PID, pid, &mut info, WEXITED | WNOHANG | WNOWAIT)` across all Unix targets.
fn child_exited_unreaped(pid: i32) -> bool {
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: `info` is valid zeroed storage for POSIX `waitid`; `WNOWAIT` leaves `pid`
        // unreaped so its PID/PGID remains kernel-pinned until `child.wait()`.
        let rc = unsafe {
            libc::waitid(
                libc::P_PID,
                pid as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if rc == 0 {
            return info.si_signo == libc::SIGCHLD;
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR) => continue,
            Some(libc::ECHILD) => return true,
            _ => return false,
        }
    }
}

/// Signal the child's entire process group (`SIGTERM`, then `SIGKILL` after grace window) BEFORE
/// reaping the direct leader, guaranteeing the numeric PGID cannot be recycled while signaling.
fn terminate_unreaped_process_group_and_reap(child: &mut std::process::Child) -> i32 {
    let pid = child.id() as i32;
    if pid > 0 {
        // SAFETY: Child was placed into its own process group (`setpgid(0, 0)`) and has NOT been
        // reaped yet, so `pid` and PGID `-pid` are pinned by the kernel until `child.wait()`.
        unsafe {
            libc::kill(-pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(200);
        while Instant::now() < deadline {
            if child_exited_unreaped(pid) {
                thread::sleep(Duration::from_millis(50));
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    child.wait().ok().and_then(|s| s.code()).unwrap_or(-1)
}

const MAX_PREPARE_LOG_LINE_BYTES: usize = 8192;

fn forward_bounded_lines<R: std::io::Read>(mut stream: R, tx: mpsc::SyncSender<String>) {
    let mut read_buf = [0u8; 4096];
    let mut line_buf = Vec::<u8>::new();
    let flush = |buf: &mut Vec<u8>| -> bool {
        if buf.is_empty() {
            return true;
        }
        let text = String::from_utf8_lossy(buf).into_owned();
        buf.clear();
        tx.send(text).is_ok()
    };
    loop {
        let n = match stream.read(&mut read_buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        for &byte in &read_buf[..n] {
            if byte == b'\n' || byte == b'\r' {
                if !flush(&mut line_buf) {
                    return;
                }
                continue;
            }
            line_buf.push(byte);
            if line_buf.len() >= MAX_PREPARE_LOG_LINE_BYTES && !flush(&mut line_buf) {
                return;
            }
        }
    }
    let _ = flush(&mut line_buf);
}

fn prepare_start(agent: &Agent, session: &mut Session, request: &Value) -> Result<(), Failure> {
    let _guard = agent.acquire_exclusive(ExclusiveKind::Prepare)?;
    let rank = usize::try_from(
        request["rank"]
            .as_u64()
            .ok_or("PREPARE requires integer rank")?,
    )
    .map_err(|_| "PREPARE rank out of range")?;
    let world = usize::try_from(
        request["world"]
            .as_u64()
            .ok_or("PREPARE requires integer world")?,
    )
    .map_err(|_| "PREPARE world out of range")?;
    let recipe = request["recipe"].as_str().unwrap_or("");
    let rendezvous = request["rendezvous"].as_str();
    let gpu = match &request["gpu"] {
        Value::Null => None,
        Value::Number(n) => {
            let v = n
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or("PREPARE gpu must be a non-negative 32-bit integer")?;
            Some(v)
        }
        _ => return Err("PREPARE gpu must be an integer or null".into()),
    };
    let export_options: Vec<String> = match &request["export_options"] {
        Value::Null => Vec::new(),
        other => serde_json::from_value(other.clone())
            .map_err(|_| "PREPARE export_options must be an array of strings")?,
    };
    let expected_identity = request["expected_source_identity"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("PREPARE start requires expected_source_identity")?;
    let (actual_identity, resolved_checkout) = query_checkout_source_identity(agent)?;
    if actual_identity != expected_identity {
        return Err(format!(
            "node {} source identity changed before start (expected {expected_identity}, got {actual_identity})",
            agent.name
        )
        .into());
    }

    let token = super::unhex(
        request["token"]
            .as_str()
            .ok_or("PREPARE requires a 32-byte hex token")?,
    )?;
    let token_dir = agent.dir.root.join("prepare");
    let ephemeral = super::phase2::EphemeralTokenFile::create(&token_dir, &token)?;
    let args = super::phase2::build_prepare_command_args(
        rank,
        world,
        recipe,
        rendezvous,
        gpu,
        ephemeral.path(),
        &export_options,
    )?;

    #[cfg(test)]
    if let Some(runner) = &agent.prepare_runner {
        let (lines, code) = runner(
            rank,
            world,
            recipe,
            rendezvous,
            gpu,
            ephemeral.path(),
            &export_options,
        )?;
        // Unlink ephemeral token BEFORE sending terminal frames so callers never race with cleanup.
        drop(ephemeral);
        session.ok(json!({"started": true, "rank": rank})
            .to_string()
            .as_bytes())?;
        for line in lines {
            session.write_frame(frame::LOG, line.as_bytes())?;
        }
        session.write_frame(frame::EXIT, &code.to_le_bytes())?;
        return Ok(());
    }

    let checkout = match resolved_checkout {
        Some(path) => path,
        None => resolve_preparation_checkout(agent)?,
    };
    let ignition = checkout.join(".venv/bin/ignition");
    if !ignition.is_file() {
        return Err(format!(
            "ignition executable {} not found under [preparation] checkout {}",
            ignition.display(),
            checkout.display()
        )
        .into());
    }
    let mut command = Command::new(&ignition);
    command
        .current_dir(&checkout)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Put preparation in its own process group so disconnect or abort terminates the entire tree.
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", ignition.display()))?;

    let (tx, rx) = mpsc::sync_channel::<String>(256);
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let tx_out = tx.clone();
    let out_thread = match stdout {
        Some(stream) => match thread::Builder::new()
            .name("prepare-stdout".into())
            .spawn(move || forward_bounded_lines(stream, tx_out))
        {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = terminate_unreaped_process_group_and_reap(&mut child);
                drop(ephemeral);
                return Err(format!("cannot spawn prepare stdout reader: {error}").into());
            }
        },
        None => None,
    };
    let tx_err = tx.clone();
    let err_thread = match stderr {
        Some(stream) => match thread::Builder::new()
            .name("prepare-stderr".into())
            .spawn(move || forward_bounded_lines(stream, tx_err))
        {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = terminate_unreaped_process_group_and_reap(&mut child);
                drop(rx);
                drop(out_thread);
                drop(ephemeral);
                return Err(format!("cannot spawn prepare stderr reader: {error}").into());
            }
        },
        None => None,
    };
    drop(tx);

    if let Err(error) = session.ok(json!({"started": true, "pid": child.id(), "rank": rank})
        .to_string()
        .as_bytes())
    {
        let _ = terminate_unreaped_process_group_and_reap(&mut child);
        drop(rx);
        drop(out_thread);
        drop(err_thread);
        drop(ephemeral);
        return Err(error);
    }

    // Bound LOG and keepalive writes so a stalled controller cannot wedge teardown or admission,
    // while giving peer nodes headroom past the 15s source-identity check before streaming starts.
    let _ = session.set_write_timeout(Some(Duration::from_secs(30)));
    let pgid = child.id() as i32;
    let mut disconnected = false;
    let mut pipes_closed = false;
    let mut last_leader_check = Instant::now();
    loop {
        if !pipes_closed {
            match rx.recv_timeout(Duration::from_millis(250)) {
                Ok(line) => {
                    if session.write_frame(frame::LOG, line.as_bytes()).is_err() {
                        disconnected = true;
                        break;
                    }
                    if last_leader_check.elapsed() < Duration::from_millis(200) {
                        continue;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Keepalive LOG frame detects controller disconnect even when the child is silent.
                    if session.write_frame(frame::LOG, b"").is_err() {
                        disconnected = true;
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    pipes_closed = true;
                }
            }
        } else {
            // Keep monitoring child exit and controller liveness even if the child closed stdio.
            thread::sleep(Duration::from_millis(250));
            if session.write_frame(frame::LOG, b"").is_err() {
                disconnected = true;
                break;
            }
        }
        last_leader_check = Instant::now();
        if child_exited_unreaped(pgid) {
            break;
        }
    }
    let code = if disconnected {
        terminate_unreaped_process_group_and_reap(&mut child)
    } else {
        // Give reader threads a brief moment to hit EOF if no descendants hold stdio open.
        if !pipes_closed {
            let eof_deadline = Instant::now() + Duration::from_millis(100);
            while Instant::now() < eof_deadline {
                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(line) => {
                        if session.write_frame(frame::LOG, line.as_bytes()).is_err() {
                            disconnected = true;
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        pipes_closed = true;
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        }
        // Terminate any stray descendants while the leader is still unreaped (PGID pinned),
        // then reap the leader so its true exit code is preserved.
        let code = terminate_unreaped_process_group_and_reap(&mut child);
        // Drain remaining buffered log lines up to a bounded 1s window after process-group
        // teardown so a descendant that escaped via setsid/setpgid and still holds stdio open
        // cannot block EXIT, token unlinking, or exclusive-guard release forever.
        if !disconnected && !pipes_closed {
            let drain_deadline = Instant::now() + Duration::from_secs(1);
            while Instant::now() < drain_deadline {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(line) => {
                        if session.write_frame(frame::LOG, line.as_bytes()).is_err() {
                            disconnected = true;
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if session.write_frame(frame::LOG, b"").is_err() {
                            disconnected = true;
                            break;
                        }
                    }
                }
            }
        }
        code
    };
    // Drop receiver and detach stdio reader threads instead of blocking indefinitely on join():
    // any reader whose pipe is still held by a setsid-escaped process exits on its next write/EOF
    // without pinning the ephemeral token file or exclusive admission guard.
    drop(rx);
    drop(out_thread);
    drop(err_thread);
    // Unlink ephemeral token BEFORE sending EXIT so cleanup is complete when the controller wakes.
    drop(ephemeral);
    if !disconnected {
        let _ = session.write_frame(frame::EXIT, &code.to_le_bytes());
    }
    Ok(())
}
// ---- install -----------------------------------------------------------------------------------

/// Quote one argument for a systemd `ExecStart=` line, escaping `%` specifiers and quotes.
fn systemd_quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => quoted.push_str("\\\\"),
            '"' => quoted.push_str("\\\""),
            '%' => quoted.push_str("%%"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            _ => quoted.push(ch),
        }
    }
    quoted.push('"');
    quoted
}

fn systemd_unit(listen: &str, core_cache: Option<&Path>, no_mdns: bool) -> String {
    let cache_flag = core_cache
        .map(|path| format!(" --core-cache {}", systemd_quote(&path.to_string_lossy())))
        .unwrap_or_default();
    let mdns_flag = if no_mdns { " --no-mdns" } else { "" };
    format!(
        "[Unit]\nDescription=Flare agent: runs this host's rank of an orbit's serving group\nAfter=network-online.target\n\n[Service]\nExecStart=%h/.local/lib/flare-agent/flare agent --listen {listen}{cache_flag}{mdns_flag}\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n"
    )
}

/// Install this executable as the host's agent service and prepare pairing.
pub fn install(
    listen: &str,
    join_code: Option<&str>,
    accept_first: bool,
    core_cache: Option<&Path>,
    no_mdns: bool,
) -> Result<(), Failure> {
    let dir = AgentDir::new(AgentDir::default_root());
    let key = dir.key()?;
    let home = super::home();
    let destination = home.join(".local/lib/flare-agent/flare");
    fs::create_dir_all(destination.parent().unwrap())?;
    let source = std::env::current_exe()?;
    let temporary = destination.with_extension("tmp");
    fs::copy(&source, &temporary)?;
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o755))?;
    fs::rename(&temporary, &destination)?;
    let unit_dir = home.join(".config/systemd/user");
    fs::create_dir_all(&unit_dir)?;
    fs::write(
        unit_dir.join("flare-agent.service"),
        systemd_unit(listen, core_cache, no_mdns),
    )?;
    let code = if accept_first {
        dir.set_accept_first()?;
        None
    } else {
        let code = match join_code {
            Some(code) => super::normalize_code(code),
            None => super::store::new_join_code()?,
        };
        if code.len() < 16 {
            return Err("a join code needs at least 16 characters".into());
        }
        dir.set_join_code(&code, 24 * 3600)?;
        Some(code)
    };
    let mut service = Vec::new();
    for arguments in [
        ["systemctl", "--user", "daemon-reload"].as_slice(),
        &["systemctl", "--user", "enable", "flare-agent"],
        &["systemctl", "--user", "restart", "flare-agent"],
    ] {
        match Command::new(arguments[0]).args(&arguments[1..]).status() {
            Ok(status) if status.success() => {}
            Ok(status) => service.push(format!("{} exited with {status}", arguments.join(" "))),
            Err(error) => service.push(format!("{}: {error}", arguments.join(" "))),
        }
    }
    if let Ok(user) = std::env::var("USER") {
        let _ = Command::new("loginctl")
            .args(["enable-linger", &user])
            .status();
    }
    let name = super::hostname();
    println!("flare agent installed at {}", destination.display());
    println!("node name:        {name}");
    println!("node fingerprint: {}", key.public().fingerprint());
    println!("listening on:     {listen}");
    match code {
        Some(code) => println!(
            "join code:        {code}\n                  (valid 24 hours; from the controller: flare orbit pair {name} --code {code})"
        ),
        None => println!("pairing:          accepts the first controller that connects"),
    }
    if service.is_empty() {
        println!(
            "service:          flare-agent enabled and running (journalctl --user -u flare-agent)"
        );
        Ok(())
    } else {
        Err(format!(
            "agent files are installed, but the service could not be started: {}",
            service.join("; ")
        )
        .into())
    }
}

pub fn reset() -> Result<(), Failure> {
    let dir = AgentDir::new(AgentDir::default_root());
    dir.reset()?;
    println!(
        "node {} is unpaired; install the agent again to accept a controller",
        super::hostname()
    );
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::orbit::grant::{ControllerKey, ControllerSet, Core, Member, Source};
    use std::net::TcpListener;

    /// A real agent using an explicit identity directory, private cache, and fabric listener.
    #[test]
    #[ignore = "multi-host hardware fixture; runs until stopped"]
    fn serve_ring_transfer_fixture() {
        let root = PathBuf::from(std::env::var("FLARE_RING_TEST_ROOT").expect("fixture directory"));
        let listen = std::env::var("FLARE_RING_TEST_LISTEN").expect("fixture listen address");
        assert!(root.is_absolute());
        let identity = PathBuf::from(
            std::env::var("FLARE_RING_TEST_AGENT_DIR").expect("agent identity directory"),
        );
        assert!(identity.is_absolute() && identity.join("controllers.toml").is_file());
        let mut agent = Agent::new(AgentDir::new(identity), root.join("cache")).unwrap();
        agent.executable =
            PathBuf::from(std::env::var("FLARE_RING_TEST_EXECUTABLE").expect("serving executable"));
        assert!(agent.executable.is_absolute() && agent.executable.is_file());
        serve_on(TcpListener::bind(listen).unwrap(), Arc::new(agent)).unwrap();
    }

    #[test]
    fn repository_downloads_require_pairing_and_resolve_on_the_node() {
        let harness = harness(73);
        let cache = harness.temp.path().join("hub");
        let commit = "0123456789012345678901234567890123456789";
        let snapshot = cache.join("models--owner--model/snapshots").join(commit);
        fs::create_dir_all(&snapshot).unwrap();
        let primary = snapshot.join("model.safetensors");
        fs::write(&primary, crate::hub::tests::fixture(&[])).unwrap();
        let request = serde_json::to_value(DownloadRequest {
            source: "owner/model".into(),
            options: crate::cli::HubOptions {
                revision: Some(commit.into()),
                offline: true,
                ..Default::default()
            },
            access_token: None,
            profiles: Vec::new(),
        })
        .unwrap();
        let mut unauthorized = connect(&harness, &harness.controller);
        assert!(unauthorized.request(frame::DOWNLOAD, &request).is_err());
        let mut session = pair_accept_first(&harness);
        // Offline acquisition resolves only the Flare cache and its source
        // records; an HF snapshot alone must not satisfy the request.
        let error = session
            .request(frame::DOWNLOAD, &request)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("not available in the Flare cache"),
            "{error}"
        );
        assert_eq!(primary, snapshot.join("model.safetensors"));
        let mut invalid = request;
        invalid["options"]["token_file"] = json!("/node/secret");
        assert!(session.request(frame::DOWNLOAD, &invalid).is_err());
    }

    #[test]
    fn offline_repository_download_resolves_a_real_signed_flare_entry() {
        use flare_helios::core::cache::{self, CoreSource, Root};

        let harness = harness(74);
        let (core, _profile_path, publisher, commit) =
            crate::hub::tests::signed_payload_fixture(harness.temp.path());
        let model_root = harness.agent.core_cache.clone();
        let root = Root::open(&model_root).unwrap();
        let metadata = flare_helios::core::reader::Metadata::open(&core).unwrap();
        let selections = crate::core_cache::select_deployments(
            &metadata,
            std::slice::from_ref(&publisher),
            &[1],
        )
        .unwrap();
        let source = CoreSource::open(&core, std::slice::from_ref(&publisher), selections[0])
            .unwrap()
            .union(std::slice::from_ref(&publisher), &selections)
            .unwrap();
        let model_key = cache::model_key("owner/offline").unwrap();
        let expected_envelope = source.verified()[0].envelope_digest();
        let entry = root
            .install_core_staged(source, &model_key, "entry-tp1")
            .unwrap();
        let options = crate::cli::HubOptions {
            revision: Some(commit.clone()),
            core_cache: Some(model_root.clone()),
            cache_dir: Some(harness.temp.path().join("hub")),
            tensor_parallel: vec![1],
            offline: true,
            ..Default::default()
        };
        crate::hub::remember_download(
            &model_root,
            "owner/offline",
            &commit,
            &commit,
            "model.safetensors",
            &options,
            0,
            &entry,
            expected_envelope,
        )
        .unwrap();
        let request = serde_json::to_value(DownloadRequest {
            source: "owner/offline".into(),
            options,
            access_token: None,
            profiles: vec![publisher],
        })
        .unwrap();
        let mut session = pair_accept_first(&harness);
        let reply: Value =
            serde_json::from_slice(&session.request(frame::DOWNLOAD, &request).unwrap()).unwrap();
        let primary = root.primary(&entry).unwrap();
        assert_eq!(reply["path"], primary.to_str().unwrap());
        assert!(reply["downloaded"].is_u64());
        assert!(reply["verified"].is_u64());
        assert!(reply["total"].is_null());
        assert!(reply["storage"]["transport_free"].is_u64());
        assert!(reply["storage"]["core_cache_free"].is_u64());
        let stat: Value = serde_json::from_slice(
            &session
                .request(frame::STAT, &json!({"path": reply["path"]}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(stat["size"], fs::metadata(&primary).unwrap().len());
        let header = session
            .request(
                frame::GET,
                &json!({"path": reply["path"], "offset": 0, "nbytes": 8}),
            )
            .unwrap();
        assert_eq!(header, fs::read(&primary).unwrap()[..8]);
        assert!(u64::from_le_bytes(header.try_into().unwrap()) > 0);

        // A controller that does not negotiate progress receives the original
        // reply shape and no progress frames.
        let mut hello = controller_hello(&harness.controller);
        hello.download_progress = false;
        let mut legacy = Session::connect(&harness.address, &harness.controller).unwrap();
        exchange_hello(&mut legacy, &hello).unwrap();
        let old: Value =
            serde_json::from_slice(&legacy.request(frame::DOWNLOAD, &request).unwrap()).unwrap();
        assert_eq!(old["path"], primary.to_str().unwrap());
        assert!(old.get("downloaded").is_none());
    }

    #[test]
    fn core_stat_rejects_a_nonregular_primary_before_reading_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let error = stat(&json!({"path": temp.path()})).unwrap_err().to_string();
        assert!(error.contains("must resolve to a regular file"), "{error}");
        assert!(
            error.contains(&temp.path().display().to_string()),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn core_file_sizes_follow_links_and_reject_invalid_targets() {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("data.safetensors");
        fs::write(&file, b"payload").unwrap();
        let hardlink = temp.path().join("hardlink.safetensors");
        fs::hard_link(&file, &hardlink).unwrap();
        let link = temp.path().join("link.safetensors");
        symlink("data.safetensors", &link).unwrap();
        for path in [&file, &hardlink, &link] {
            assert_eq!(core_file_size(path).unwrap(), 7);
        }
        fs::remove_file(&link).unwrap();
        symlink(temp.path(), &link).unwrap();
        assert!(
            core_file_size(&link)
                .unwrap_err()
                .to_string()
                .contains("regular file")
        );
        fs::remove_file(&link).unwrap();
        symlink("missing.safetensors", &link).unwrap();
        assert!(core_file_size(&link).is_err());
        fs::remove_file(&link).unwrap();
        symlink("link.safetensors", &link).unwrap();
        assert!(core_file_size(&link).is_err());
    }

    pub type Verified = Arc<Mutex<Vec<(PathBuf, Option<usize>)>>>;

    /// An agent on a free port in a temporary directory, with its controller's key.
    pub struct Harness {
        pub address: String,
        pub agent: Arc<Agent>,
        pub controller: Key,
        pub temp: tempfile::TempDir,
        /// Cores the fake verifier accepted: the primary and the rank verified.
        pub verified: Verified,
    }

    pub fn harness(seed: u8) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let verified = Arc::new(Mutex::new(Vec::new()));
        let record = verified.clone();
        let mut agent = Agent::with_fakes(
            dir,
            temp.path().join("cache"),
            Box::new(move |primary, rank, _tp, _dep_id, _envelope, publisher| {
                if !primary.is_file() {
                    return Err(format!("{} is not a file", primary.display()).into());
                }
                if publisher.namespace == "reject" {
                    return Err("stored-data content verification failed".into());
                }
                record.lock().unwrap().push((primary.to_owned(), rank));
                Ok(None)
            }),
            Box::new(|| Ok(fake_gpus())),
        )
        .unwrap();
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, "#!/bin/sh\necho \"$0\"\necho \"$@\"\n").unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified,
        }
    }

    /// Like [`harness`], but backed by production [`Agent::new`] verification
    /// (`verify_envelope_on_run = true`), an optional core-cache override, and
    /// a caller-supplied rank script.
    pub(crate) fn real_harness_with_script(
        seed: u8,
        script: &str,
        core_cache: Option<PathBuf>,
    ) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let mut agent = Agent::new(dir, temp.path().join("cache")).unwrap();
        if let Some(core_cache) = core_cache {
            agent = agent.with_core_cache(core_cache).unwrap();
        }
        agent.gpus = Box::new(|| Ok(fake_gpus()));
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, script).unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Two GPUs every test agent reports.
    pub fn fake_gpus() -> Vec<Gpu> {
        [
            "GPU-aaaaaaaa-0000-0000-0000-000000000000",
            "GPU-bbbbbbbb-0000-0000-0000-000000000000",
        ]
        .iter()
        .enumerate()
        .map(|(index, uuid)| Gpu {
            index: index as u32,
            uuid: (*uuid).into(),
            name: "Fake GPU".into(),
            revision: "gb10".into(),
            memory_total: 128 << 30,
            memory_free: 100 << 30,
            integrated: true,
            utilization: Some(7),
            memory_utilization: Some(63),
            temperature: Some(41),
            clock_mhz: None,
        })
        .collect()
    }

    pub fn controller_hello(key: &Key) -> Hello {
        Hello {
            version: PROTOCOL_VERSION,
            kind: "controller".into(),
            name: "test-controller".into(),
            public_key: key.public().to_hex(),
            controllers_revision: 0,
            free_bytes: 0,
            executable: None,
            download_progress: true,
            roce_hairpin: true,
            sleep: true,
            sparse_transfer: true,
        }
    }

    pub fn connect(harness: &Harness, key: &Key) -> Session {
        let mut session = Session::connect(&harness.address, key).unwrap();
        exchange_hello(&mut session, &controller_hello(key)).unwrap();
        session
    }

    pub fn record(key: &Key) -> Signed {
        Signed::sign(
            key,
            &ControllerSet {
                revision: 1,
                keys: vec![ControllerKey {
                    name: "test-controller".into(),
                    public_key: key.public().to_hex(),
                }],
            },
        )
        .unwrap()
    }

    /// Pair through accept-first and return an authorized session.
    pub fn pair_accept_first(harness: &Harness) -> Session {
        harness.agent.dir.set_accept_first().unwrap();
        let mut session = connect(harness, &harness.controller);
        session
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .unwrap();
        session
    }

    pub fn put(
        session: &mut Session,
        kind: &str,
        name: &str,
        bytes: &[u8],
        ranges: Option<&[(u64, u64)]>,
    ) {
        let header =
            json!({"kind": kind, "name": name, "size": bytes.len(), "ranges": ranges}).to_string();
        let mut body = (header.len() as u32).to_le_bytes().to_vec();
        body.extend(header.as_bytes());
        for &(offset, nbytes) in ranges.unwrap_or(&[(0, bytes.len() as u64)]) {
            body.extend(&bytes[offset as usize..(offset + nbytes) as usize]);
        }
        session.write_frame(frame::PUT, &body).unwrap();
        session.expect(frame::OK).unwrap();
    }

    fn grant_for(harness: &Harness, rank: usize, source: Option<Source>) -> Signed {
        Signed::sign(
            &harness.controller,
            &Grant {
                group: "test-group".into(),
                name: "test".into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--max-concurrency".into(), "2".into()],
                rank_zero: vec!["--port".into(), "8001".into()],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap()
    }

    fn publisher() -> Publisher {
        Publisher {
            name: "Test".into(),
            namespace: "test-publisher".into(),
            public_key: [1; 32],
            development: false,
        }
    }

    fn run_request(grant: &Signed, rank: usize, binary: &str) -> Value {
        json!({"grant": grant, "rank": rank, "binary": binary, "publisher": publisher()})
    }

    #[test]
    fn peer_launch_fetches_missing_shards_and_preserves_an_in_place_source() {
        for local_source in [false, true] {
            let harness = harness(84);
            let mut session = pair_accept_first(&harness);
            let path = harness.temp.path().join("model.safetensors");
            let source = local_source.then(|| {
                fs::write(&path, b"core bytes").unwrap();
                Source {
                    public_key: harness.agent.key.public().to_hex(),
                    path: path.display().to_string(),
                }
            });
            let grant = grant_for(&harness, 1, source);
            session
                .request(
                    frame::RUN,
                    &json!({"grant": grant, "rank": 1, "publisher": publisher()}),
                )
                .unwrap();
            let (lines, code) = collect(&mut session);
            assert_eq!(code, 0);
            let command = lines.iter().find(|line| line.starts_with("run ")).unwrap();
            if local_source {
                assert!(command.starts_with(&format!("run {} --core-cache ", path.display())));
            } else {
                assert!(command.starts_with("run --core-cache "));
                assert!(!path.exists());
            }
            assert!(command.contains("--rank 1 --rendezvous 127.0.0.1:29800"));
        }
    }

    pub fn collect(session: &mut Session) -> (Vec<String>, i32) {
        let mut lines = Vec::new();
        loop {
            match session.read_frame().unwrap() {
                (frame::LOG, line) if line.is_empty() => {}
                (frame::LOG, line) => lines.push(String::from_utf8(line).unwrap()),
                (frame::EXIT, code) => {
                    return (lines, i32::from_le_bytes(code.try_into().unwrap()));
                }
                (tag, body) => panic!("unexpected frame {tag}: {}", String::from_utf8_lossy(&body)),
            }
        }
    }

    #[test]
    fn hello_advertises_the_installed_executable_and_detects_agents_without_it() {
        let harness = harness(44);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(
            hello.installed_executable().unwrap(),
            harness.agent.executable
        );
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("executable");
        let without_executable: Hello = serde_json::from_value(value).unwrap();
        let error = without_executable
            .installed_executable()
            .unwrap_err()
            .to_string();
        assert!(error.contains("flare agent install"), "{error}");
        assert!(error.contains("--executable PATH"), "{error}");
    }

    #[test]
    fn download_options_use_the_nodes_hub_cache_without_wire_paths() {
        let controller = Path::new("/controller/hf");
        let node = Path::new("/node/hf");
        let node_cores = Path::new("/node/cores");
        let options = crate::cli::HubOptions {
            hub_cache: Some(controller.to_owned()),
            ..Default::default()
        };
        let options = node_download_options(Some(node), node_cores, options);
        assert_eq!(options.hub_cache.as_deref(), Some(node));
        assert_eq!(options.core_cache.as_deref(), Some(node_cores));
        let wire = serde_json::to_value(&options).unwrap();
        assert!(wire.get("hub_cache").is_none(), "{wire}");
        assert!(!wire.to_string().contains("/node/hf"), "{wire}");
        assert!(!wire.to_string().contains("/controller/hf"), "{wire}");

        let cleared = node_download_options(
            None,
            node_cores,
            crate::cli::HubOptions {
                hub_cache: Some(controller.to_owned()),
                ..Default::default()
            },
        );
        assert!(cleared.hub_cache.is_none());
        assert_eq!(cleared.core_cache.as_deref(), Some(node_cores));
    }

    #[test]
    fn storage_estimate_reports_free_space_without_creating_paths() {
        let temp = tempfile::tempdir().unwrap();
        let model_root = temp.path().join("missing/model");
        let cache_parent = temp.path().join("missing/transport");
        let options = crate::cli::HubOptions {
            core_cache: Some(model_root.clone()),
            cache_dir: Some(cache_parent.clone()),
            ..Default::default()
        };
        let estimate = storage_estimate(&options);
        assert!(
            estimate.transport_free.is_some_and(|free| free > 0),
            "{estimate:?}"
        );
        assert!(
            estimate.core_cache_free.is_some_and(|free| free > 0),
            "{estimate:?}"
        );
        assert!(!temp.path().join("missing").exists());
    }

    #[test]
    fn download_progress_is_negotiated_within_protocol_six() {
        let harness = harness(46);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(hello.version, PROTOCOL_VERSION);
        assert!(hello.download_progress);
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("download_progress");
        let old: Hello = serde_json::from_value(value).unwrap();
        assert!(!old.download_progress);
    }

    #[test]
    fn roce_hairpin_is_negotiated_within_protocol_seven() {
        let harness = harness(47);
        let hello = harness.agent.hello().unwrap();
        assert_eq!(hello.version, PROTOCOL_VERSION);
        assert!(hello.roce_hairpin);
        hello.require_roce_hairpin().unwrap();
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("roce_hairpin");
        let old: Hello = serde_json::from_value(value).unwrap();
        assert!(!old.roce_hairpin);
        let err = old.require_roce_hairpin().unwrap_err().to_string();
        assert!(err.contains("Grant.roce_hairpin"), "{err}");
    }

    #[test]
    fn a_failed_progress_report_stops_reporting_but_not_the_download() {
        use flare_helios::core::progress::AcquisitionProgress;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let counters = AcquisitionProgress::new();
        let worker = counters.clone();
        let reports = Arc::new(AtomicUsize::new(0));
        let observed = reports.clone();
        let result = watch_download(
            &counters,
            move || {
                for _ in 0..7 {
                    worker.record_network_bytes(1 << 20);
                    thread::sleep(Duration::from_millis(60));
                }
                Ok::<_, Failure>(42)
            },
            move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                Err("controller disconnected".into())
            },
        );
        assert_eq!(result.unwrap(), 42);
        assert_eq!(counters.snapshot().network_bytes, 7 << 20);
        assert_eq!(reports.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_controller_disconnect_stops_reports_but_not_the_download() {
        use flare_helios::core::progress::AcquisitionProgress;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let peer_key = Key::from_seed(&[71; 32]).unwrap();
        let accept = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            Session::accept(stream, &peer_key).unwrap()
        });
        let mut session = Session::connect(&address, &Key::from_seed(&[72; 32]).unwrap()).unwrap();
        let _peer = accept.join().unwrap();

        let counters = AcquisitionProgress::new();
        let worker = counters.clone();
        let reports = Arc::new(AtomicUsize::new(0));
        let observed = reports.clone();
        let result = watch_download(
            &counters,
            move || {
                for _ in 0..7 {
                    worker.record_network_bytes(1 << 20);
                    thread::sleep(Duration::from_millis(60));
                }
                Ok::<_, Failure>(42)
            },
            move |_| {
                observed.fetch_add(1, Ordering::Relaxed);
                session
                    .try_clone_stream()?
                    .shutdown(std::net::Shutdown::Both)?;
                session.write_frame(frame::DOWNLOAD_PROGRESS, b"{}")
            },
        );
        assert_eq!(result.unwrap(), 42);
        assert_eq!(counters.snapshot().network_bytes, 7 << 20);
        assert_eq!(reports.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn run_defaults_to_the_installed_executable_only_when_no_override_is_named() {
        for binary in [None, Some(Value::Null)] {
            let harness = harness(45);
            let mut session = pair_accept_first(&harness);
            put(
                &mut session,
                "core",
                "export-13/model.safetensors",
                b"core bytes",
                None,
            );
            let grant = grant_for(&harness, 0, None);
            let mut request = run_request(&grant, 0, "missing-executable");
            let error = session
                .request(frame::RUN, &request)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("executable missing-executable is not cached"),
                "{error}"
            );
            let mut session = connect(&harness, &harness.controller);
            request["binary"] = json!(123);
            assert!(session.request(frame::RUN, &request).is_err());
            let mut session = connect(&harness, &harness.controller);
            if let Some(binary) = binary {
                request["binary"] = binary;
            } else {
                request.as_object_mut().unwrap().remove("binary");
            }
            session.request(frame::RUN, &request).unwrap();
            let (lines, exit) = collect(&mut session);
            assert_eq!(exit, 0);
            assert!(lines.contains(&harness.agent.executable.to_string_lossy().into_owned()));
            assert_eq!(
                fs::read_dir(harness.agent.cache.join("bin"))
                    .unwrap()
                    .count(),
                0
            );
        }
    }

    #[test]
    fn unpaired_nodes_refuse_requests_and_pair_through_their_join_code() {
        let harness = harness(1);
        let mut session = connect(&harness, &harness.controller);
        let refused = session
            .request(frame::STATUS, &json!({}))
            .err()
            .unwrap()
            .to_string();
        assert!(
            refused.contains("not an authorized controller"),
            "{refused}"
        );
        let mut session = connect(&harness, &harness.controller);
        let refused = session
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("accepts no pairing"), "{refused}");
        let mut session = connect(&harness, &harness.controller);
        session
            .write_frame(
                frame::CONTROLLERS,
                &serde_json::to_vec(&record(&harness.controller)).unwrap(),
            )
            .unwrap();
        assert!(
            session
                .expect(frame::OK)
                .err()
                .unwrap()
                .to_string()
                .contains("not an authorized")
        );

        harness
            .agent
            .dir
            .set_join_code("ABCD-EFGH-IJKL-MNOP", 60)
            .unwrap();
        let mut session = connect(&harness, &harness.controller);
        let wrong = hmac_sha256(&[0; 32], session.handshake_hash());
        let refused = session
            .request(
                frame::PAIR,
                &json!({"proof": hex(&wrong), "controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("proof rejected"), "{refused}");
        let other = Key::from_seed(&[9; 32]).unwrap();
        let mut session = connect(&harness, &harness.controller);
        assert!(
            session
                .request(frame::PAIR, &json!({"controllers": record(&other)}))
                .is_err()
        );

        let mut session = connect(&harness, &harness.controller);
        let key = crate::orbit::store::join_key("abcd efgh ijkl mnop");
        let proof = hmac_sha256(
            &key,
            &[b"controller".as_slice(), session.handshake_hash()].concat(),
        );
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::PAIR,
                    &json!({"proof": hex(&proof), "controllers": record(&harness.controller)}),
                )
                .unwrap(),
        )
        .unwrap();
        let expected = hmac_sha256(
            &key,
            &[b"node".as_slice(), session.handshake_hash()].concat(),
        );
        assert_eq!(reply["proof"], hex(&expected));
        assert_eq!(reply["public_key"], harness.agent.key.public().to_hex());
        assert!(harness.agent.dir.join_code().unwrap().is_none());

        let status: Value = serde_json::from_slice(
            &session
                .request(frame::STATUS, &json!({"toward": "127.0.0.1"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(status["controllers_revision"], 1);
        assert_eq!(status["address_toward"], "127.0.0.1");
        assert!(status["group"].is_null());
        let mut stranger = connect(&harness, &other);
        assert!(stranger.request(frame::STATUS, &json!({})).is_err());
        let mut again = connect(&harness, &harness.controller);
        let refused = again
            .request(
                frame::PAIR,
                &json!({"controllers": record(&harness.controller)}),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(refused.contains("is paired"), "{refused}");
    }

    #[test]
    fn accept_first_pairs_the_first_controller_only() {
        let harness = harness(2);
        pair_accept_first(&harness);
        assert!(!harness.agent.dir.accept_first());
        let other = Key::from_seed(&[8; 32]).unwrap();
        let mut late = connect(&harness, &other);
        assert!(
            late.request(frame::PAIR, &json!({"controllers": record(&other)}))
                .is_err()
        );
    }

    #[test]
    fn controllers_advance_through_signed_records_and_ranks_run_under_grants() {
        let harness = harness(3);
        let mut session = pair_accept_first(&harness);
        let second = Key::from_seed(&[4; 32]).unwrap();
        let revision2 = Signed::sign(
            &harness.controller,
            &ControllerSet {
                revision: 2,
                keys: vec![ControllerKey {
                    name: "second".into(),
                    public_key: second.public().to_hex(),
                }],
            },
        )
        .unwrap();
        session
            .write_frame(frame::CONTROLLERS, &serde_json::to_vec(&revision2).unwrap())
            .unwrap();
        session.expect(frame::OK).unwrap();
        assert!(session.request(frame::STATUS, &json!({})).is_err());
        let removed = Harness {
            address: harness.address.clone(),
            agent: harness.agent.clone(),
            controller: Key::from_seed(&[3; 32]).unwrap(),
            temp: tempfile::tempdir().unwrap(),
            verified: harness.verified.clone(),
        };
        let harness = Harness {
            controller: second,
            ..harness
        };
        let mut session = connect(&harness, &harness.controller);
        session.request(frame::STATUS, &json!({})).unwrap();

        let script = "#!/bin/sh\necho \"$@\"\necho err >&2\nexit 3\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        assert_eq!(
            session
                .request(
                    frame::HAVE,
                    &json!({"kind": "binary", "name": name, "size": script.len()})
                )
                .unwrap(),
            [1]
        );
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"core bytes",
            None,
        );
        let grant = grant_for(&harness, 0, None);
        let wrong_rank = session
            .request(frame::RUN, &run_request(&grant, 1, &name))
            .err()
            .unwrap()
            .to_string();
        assert!(wrong_rank.contains("no rank 1"), "{wrong_rank}");
        let mut session = connect(&harness, &harness.controller);
        let stale = grant_for(&removed, 0, None);
        assert!(
            session
                .request(frame::RUN, &run_request(&stale, 0, &name))
                .is_err()
        );
        let mut session = connect(&harness, &harness.controller);
        let reply: Value = serde_json::from_slice(
            &session
                .request(frame::RUN, &run_request(&grant, 0, &name))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["group"], "test-group");
        let (lines, code) = collect(&mut session);
        assert_eq!(code, 3);
        let command = lines.iter().find(|l| l.starts_with("run ")).unwrap();
        assert!(
            command.contains(
                "--rank 0 --rendezvous 0.0.0.0:29800 \
                 --max-concurrency 2 --port 8001 --publisher-keys"
            ),
            "{command}"
        );
        assert!(command.ends_with(&format!(
            "--dangerously-approve-key {} --dangerously-accept-publisher test-publisher",
            publisher().fingerprint()
        )));
        assert!(lines.contains(&"err".to_owned()));

        let mut session = connect(&harness, &harness.controller);
        session
            .request(frame::ATTACH, &json!({"group": "test-group"}))
            .unwrap();
        assert_eq!(collect(&mut session), (lines, 3));
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert_eq!(status["group"]["running"], false);
        assert_eq!(status["group"]["exit"], 3);
        assert_eq!(status["gpus"][0]["integrated"], true);
        let host_total = status["host_memory_total"]
            .as_u64()
            .expect("STATUS must report host_memory_total");
        let host_free = status["host_memory_free"]
            .as_u64()
            .expect("STATUS must report host_memory_free");
        assert!(host_total > 0 && host_free <= host_total);
        let stopped: Value = serde_json::from_slice(
            &session
                .request(frame::STOP, &json!({"group": "test-group"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(stopped["stopped"], false);
    }

    #[test]
    fn running_groups_are_stopped_and_outlive_their_controller_session() {
        let harness = harness(5);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho started\ntrap 'echo stopped; exit 7' TERM\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13-rank1/model.safetensors",
            b"fixture bytes",
            Some(&[(0, 5), (8, 5)]),
        );
        let grant = grant_for(&harness, 1, None);
        session
            .request(frame::RUN, &run_request(&grant, 1, &name))
            .unwrap();
        let first = loop {
            let (tag, body) = session.read_frame().unwrap();
            if tag == frame::LOG && !body.is_empty() {
                break String::from_utf8(body).unwrap();
            }
        };
        assert_eq!(first, "started");
        drop(session);
        thread::sleep(Duration::from_millis(300));
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert_eq!(status["group"]["running"], true);
        let busy = session
            .request(
                frame::RUN,
                &run_request(&grant_for(&harness, 1, None), 1, &name),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(busy.contains("runs on this node"), "{busy}");
        let mut attached = connect(&harness, &harness.controller);
        attached.request(frame::ATTACH, &json!({})).unwrap();
        let mut session = connect(&harness, &harness.controller);
        let stopped: Value =
            serde_json::from_slice(&session.request(frame::STOP, &json!({})).unwrap()).unwrap();
        assert_eq!(stopped["stopped"], true);
        let (lines, code) = collect(&mut attached);
        assert_eq!(code, 7);
        assert!(
            lines.contains(&"started".to_owned()) && lines.contains(&"stopped".to_owned()),
            "{lines:?}"
        );
        // The group's pins end with it, so a later core replaces it.
        put(
            &mut session,
            "core",
            "other-1/model.safetensors",
            b"x",
            None,
        );
        assert!(!harness.agent.cache.join("cores/export-13-rank1").exists());
    }

    fn grant_on_gpus(harness: &Harness, group: &str, gpus: &[&str]) -> Signed {
        Signed::sign(
            &harness.controller,
            &Grant {
                group: group.into(),
                name: group.into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: gpus.iter().map(|g| (*g).to_owned()).collect(),
                    rank_bytes: None,
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap()
    }

    #[test]
    fn groups_run_together_on_disjoint_gpus_and_status_lists_them() {
        let harness = harness(8);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho \"gpus=$CUDA_VISIBLE_DEVICES args=$*\"\ntrap 'exit 0' TERM\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let [a, b] = [
            "GPU-aaaaaaaa-0000-0000-0000-000000000000",
            "GPU-bbbbbbbb-0000-0000-0000-000000000000",
        ];
        let first = grant_on_gpus(&harness, "first", &[a]);
        let mut running_first = connect(&harness, &harness.controller);
        running_first
            .request(frame::RUN, &run_request(&first, 0, &name))
            .unwrap();
        let line = loop {
            let (tag, body) = running_first.read_frame().unwrap();
            if tag == frame::LOG && !body.is_empty() {
                break String::from_utf8(body).unwrap();
            }
        };
        assert!(
            line.starts_with(&format!("gpus={a} args=run ")) && line.ends_with("--gpus 0"),
            "{line}"
        );
        // A group on the held GPU, or on an unknown GPU, or on no GPU in particular, is refused.
        let mut session = connect(&harness, &harness.controller);
        let held = session
            .request(
                frame::RUN,
                &run_request(&grant_on_gpus(&harness, "clash", &[a]), 0, &name),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(held.contains("holds"), "{held}");
        let mut session = connect(&harness, &harness.controller);
        let unknown = session
            .request(
                frame::RUN,
                &run_request(
                    &grant_on_gpus(&harness, "where", &["GPU-cccccccc"]),
                    0,
                    &name,
                ),
            )
            .err()
            .unwrap()
            .to_string();
        assert!(unknown.contains("no GPU"), "{unknown}");
        let mut session = connect(&harness, &harness.controller);
        assert!(
            session
                .request(
                    frame::RUN,
                    &run_request(&grant_on_gpus(&harness, "all", &[]), 0, &name)
                )
                .is_err()
        );
        // A group on the other GPU runs beside the first.
        let mut running_second = connect(&harness, &harness.controller);
        running_second
            .request(
                frame::RUN,
                &run_request(&grant_on_gpus(&harness, "second", &[b]), 0, &name),
            )
            .unwrap();
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        let groups = status["groups"].as_array().unwrap();
        assert_eq!(
            groups
                .iter()
                .map(|g| g["id"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["first", "second"]
        );
        assert!(groups.iter().all(|g| g["running"] == true));
        let gpus = status["gpus"].as_array().unwrap();
        assert_eq!(gpus[0]["group"], "first");
        assert_eq!(gpus[1]["group"], "second");
        assert_eq!(gpus[1]["revision"], "gb10");
        let cores = status["cores"].as_array().unwrap();
        assert_eq!(cores[0]["name"], "export-13");
        assert_eq!(cores[0]["verified"], false);
        assert_eq!(cores[0]["files"][0]["size"], 13);
        // With several groups, STOP and ATTACH must name one.
        let ambiguous = session
            .request(frame::STOP, &json!({}))
            .err()
            .unwrap()
            .to_string();
        assert!(ambiguous.contains("several groups"), "{ambiguous}");
        for group in ["first", "second"] {
            let mut session = connect(&harness, &harness.controller);
            let stopped: Value = serde_json::from_slice(
                &session
                    .request(frame::STOP, &json!({"group": group}))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(stopped["stopped"], true);
        }
        assert_eq!(collect(&mut running_first).1, 0);
        assert_eq!(collect(&mut running_second).1, 0);
        let mut session = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        assert!(
            status["gpus"]
                .as_array()
                .unwrap()
                .iter()
                .all(|g| g["group"].is_null())
        );
    }

    fn history_group(id: &str, started: Instant) -> Arc<Group> {
        Arc::new(Group {
            id: id.into(),
            name: "history-test".into(),
            rank: 0,
            single_host: true,
            core: "model.safetensors".into(),
            spec_digest: None,
            owner: None,
            world_size: Some(1),
            rank_bytes: None,
            gpus: Vec::new(),
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: None,
            api_url: None,
            api_key_file: None,
            config_file: None,
            started,
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
            sleep_state: Mutex::new(GroupSleepState::Awake),
        })
    }

    #[test]
    fn history_retention_starts_at_exit_and_preserves_running_groups() {
        let started = Instant::now();
        let finished = started + SUCCESS_RETENTION * 2;
        let success = history_group("success", started);
        success.push("completed".into());
        success.log.lock().unwrap().exit = Some((0, finished));
        let failure = history_group("failure", started);
        failure.log.lock().unwrap().exit = Some((1, finished));
        let running = history_group("running", started);
        let mut groups = vec![success.clone(), failure, running];

        prune_groups(
            &mut groups,
            finished + SUCCESS_RETENTION - Duration::from_nanos(1),
        );
        assert_eq!(groups.len(), 3);
        prune_groups(&mut groups, finished + SUCCESS_RETENTION);
        assert_eq!(
            groups.iter().map(|g| g.id.as_str()).collect::<Vec<_>>(),
            ["failure", "running"]
        );
        // An attached session owns its group independently of the agent's history.
        let (lines, exit, _) = success.subscribe();
        assert_eq!(lines, ["completed"]);
        assert_eq!(exit, Some(0));
        prune_groups(&mut groups, finished + Duration::from_secs(365 * 86400));
        assert_eq!(
            groups.iter().map(|g| g.id.as_str()).collect::<Vec<_>>(),
            ["failure", "running"]
        );
    }

    #[test]
    fn completed_groups_are_count_bounded_without_another_launch() {
        let now = Instant::now();
        let mut groups = (0..RETAINED_GROUPS + 3)
            .map(|i| history_group(&format!("group-{i}"), now))
            .collect::<Vec<_>>();
        // No count limit applies while all the groups are running.
        prune_groups(&mut groups, now + SUCCESS_RETENTION);
        assert_eq!(groups.len(), RETAINED_GROUPS + 3);
        // The first launch remains active while every later launch finishes.
        for group in groups.iter().skip(1) {
            group.finish(0);
        }
        prune_groups(&mut groups, Instant::now());
        assert_eq!(groups.len(), RETAINED_GROUPS + 1);
        assert_eq!(groups[0].id, "group-0");
        assert!(groups[0].running());
        assert_eq!(groups[1].id, "group-3");
        for i in 0..RETAINED_GROUPS + 3 {
            let failure = history_group(&format!("failure-{i}"), now);
            failure.finish(1);
            groups.push(failure);
        }
        prune_groups(&mut groups, Instant::now());
        assert_eq!(
            groups
                .iter()
                .filter(|group| group.exit() == Some(1))
                .count(),
            RETAINED_GROUPS + 3
        );
        assert_eq!(
            groups
                .iter()
                .filter(|group| group.exit() == Some(0))
                .count(),
            RETAINED_GROUPS
        );
    }

    #[test]
    fn removing_history_requires_a_controller_and_preserves_live_groups() {
        let harness = harness(28);
        let now = Instant::now();
        let failed = history_group("failed", now);
        failed.push("failure detail".into());
        failed.finish(7);
        harness
            .agent
            .groups
            .lock()
            .unwrap()
            .extend([failed.clone(), history_group("live", now)]);
        // An unpaired controller cannot remove history.
        let mut stranger = connect(&harness, &harness.controller);
        assert!(
            stranger
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .is_err()
        );
        let mut session = pair_accept_first(&harness);
        assert!(
            session
                .request(frame::REMOVE, &json!({"group": "live"}))
                .is_err()
        );
        assert_eq!(harness.agent.groups().len(), 2);
        let mut session = connect(&harness, &harness.controller);
        let removed: Value = serde_json::from_slice(
            &session
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(removed["removed"], 1);
        assert_eq!(harness.agent.groups()[0].id, "live");
        assert_eq!(failed.subscribe().0, ["failure detail"]);
        // Retrying after another controller removed the same record is harmless.
        let removed: Value = serde_json::from_slice(
            &session
                .request(frame::REMOVE, &json!({"group": "failed"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(removed["removed"], 0);
    }

    #[test]
    fn sampler_and_queries_remove_expired_history() {
        let harness = harness(27);
        let now = Instant::now();
        let expired = history_group("expired", now - SUCCESS_RETENTION * 2);
        expired.log.lock().unwrap().exit = Some((0, now - SUCCESS_RETENTION));
        harness.agent.groups.lock().unwrap().push(expired.clone());
        harness.agent.sample();
        assert!(harness.agent.groups.lock().unwrap().is_empty());

        harness.agent.groups.lock().unwrap().push(expired.clone());
        assert!(
            harness.agent.metrics()["groups"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        harness.agent.groups.lock().unwrap().push(expired.clone());
        let state: Value =
            serde_json::from_slice(&status(&harness.agent, &json!({})).unwrap()).unwrap();
        assert!(state["groups"].as_array().unwrap().is_empty());
        assert!(state["group"].is_null());
        harness.agent.groups.lock().unwrap().push(expired);
        assert!(harness.agent.find_group(Some("expired")).is_err());
    }

    fn metrics_url(rank_zero: &[String]) -> String {
        format!(
            "{}/metrics?format=json",
            base_url_with_config(rank_zero, &crate::config::Configuration::default())
        )
    }

    #[test]
    fn base_url_with_config_honors_server_host_port_and_cli_overrides() {
        let cfg = crate::config::Configuration::parse("[server]\nhost = '10.0.0.5'\nport = 9123\n")
            .unwrap();
        assert_eq!(base_url_with_config(&[], &cfg), "http://10.0.0.5:9123");
        assert_eq!(
            base_url_with_config(&["--port".into(), "7777".into()], &cfg),
            "http://10.0.0.5:7777"
        );
        assert_eq!(
            base_url_with_config(&["--host".into(), "0.0.0.0".into()], &cfg),
            "http://127.0.0.1:9123"
        );
        let wildcard_cfg =
            crate::config::Configuration::parse("[server]\nhost = '0.0.0.0'\nport = 8081\n")
                .unwrap();
        assert_eq!(
            base_url_with_config(&[], &wildcard_cfg),
            "http://127.0.0.1:8081"
        );
    }

    #[test]
    fn ipv6_wildcard_uses_ipv6_loopback_for_rank_zero() {
        use crate::cli::{Cli, Command, OrbitCommand};
        use clap::Parser;

        let cfg =
            crate::config::Configuration::parse("[server]\nhost = '::'\nport = 9123\n").unwrap();
        assert_eq!(base_url_with_config(&[], &cfg), "http://[::1]:9123");

        let cli = Cli::try_parse_from(["flare", "orbit", "run", "model", "--host", "::"]).unwrap();
        let Command::Orbit(args) = cli.command else {
            panic!()
        };
        let OrbitCommand::Run(run) = args.command else {
            panic!()
        };
        assert_eq!(
            metrics_url(&run.rank_zero_options()),
            "http://[::1]:8000/metrics?format=json"
        );
    }

    #[test]
    fn metrics_urls_follow_rank_zero_bind_options() {
        assert_eq!(
            metrics_url(&[]),
            "http://127.0.0.1:8000/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&[
                "--host".into(),
                "0.0.0.0".into(),
                "--port".into(),
                "8001".into()
            ]),
            "http://127.0.0.1:8001/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&["--host".into(), "10.1.2.3".into()]),
            "http://10.1.2.3:8000/metrics?format=json"
        );
        assert_eq!(
            metrics_url(&["--host".into(), "::1".into(), "--port".into(), "9".into()]),
            "http://[::1]:9/metrics?format=json"
        );
    }

    #[test]
    fn metrics_urls_honor_bind_overrides() {
        let cases: &[(&[&str], &str)] = &[
            (
                &[
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8001",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                ],
                "http://127.0.0.1:8000/metrics?format=json",
            ),
            (
                &[
                    "--host",
                    "10.1.2.3",
                    "--port",
                    "8001",
                    "--host=::1",
                    "--port=9000",
                ],
                "http://[::1]:9000/metrics?format=json",
            ),
            (
                &[
                    "--host=10.1.2.3",
                    "--port=8001",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "8000",
                ],
                "http://127.0.0.1:8000/metrics?format=json",
            ),
            (
                &["--host=::", "--port=9000"],
                "http://[::1]:9000/metrics?format=json",
            ),
            (
                &["--host", "0:0:0:0:0:0:0:0", "--port", "9001"],
                "http://[::1]:9001/metrics?format=json",
            ),
        ];
        for (options, expected) in cases {
            let options = options.iter().map(|s| s.to_string()).collect::<Vec<_>>();
            assert_eq!(metrics_url(&options), *expected, "{options:?}");
        }
    }

    #[test]
    fn the_sampler_scrapes_rank_zero_metrics_and_reports_gpus_with_holders() {
        let harness = harness(9);
        let mut session = pair_accept_first(&harness);
        // A stand-in for rank zero's HTTP server: every request gets one JSON document.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buffer = [0u8; 1024];
                let _ = std::io::Read::read(&mut stream, &mut buffer);
                let body = r#"{"generated_tokens":1234,"active":2}"#;
                let _ = std::io::Write::write_all(
                    &mut stream,
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                );
            }
        });
        let script = "#!/bin/sh\ntrap 'exit 0' TERM\necho ready\nwhile true; do sleep 0.1; done\n";
        let name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"core bytes",
            None,
        );
        let a = "GPU-aaaaaaaa-0000-0000-0000-000000000000";
        let grant = Signed::sign(
            &harness.controller,
            &Grant {
                group: "serving".into(),
                name: "serving".into(),
                core: Core {
                    export: "export".into(),
                    length: 13,
                    files: vec!["model.safetensors".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: harness.agent.name.clone(),
                    public_key: harness.agent.key.public().to_hex(),
                    address: harness.address.clone(),
                    gpus: vec![a.into()],
                    rank_bytes: None,
                }],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![
                    "--host".into(),
                    "127.0.0.2".into(),
                    "--port".into(),
                    "0".into(),
                    "--host".into(),
                    "0.0.0.0".into(),
                    "--port".into(),
                    port.to_string(),
                ],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let mut running = connect(&harness, &harness.controller);
        running
            .request(frame::RUN, &run_request(&grant, 0, &name))
            .unwrap();
        loop {
            let (tag, body) = running.read_frame().unwrap();
            assert_eq!(tag, frame::LOG);
            if body == b"ready" {
                break;
            }
            assert!(body.is_empty(), "unexpected child output: {body:?}");
        }
        harness.agent.sample();
        let mut session = connect(&harness, &harness.controller);
        let metrics: Value =
            serde_json::from_slice(&session.request(frame::METRICS, &json!({})).unwrap()).unwrap();
        assert!(metrics["at"].as_u64().unwrap() > 0);
        let gpus = metrics["gpus"].as_array().unwrap();
        assert_eq!(gpus[0]["utilization"], 7);
        assert_eq!(gpus[0]["group"], "serving");
        assert!(gpus[1]["group"].is_null());
        let group = &metrics["groups"][0];
        assert_eq!(group["name"], "serving");
        assert_eq!(group["metrics"]["generated_tokens"], 1234);
        assert!(group["metrics_at"].as_u64().unwrap() > 0);
        let mut session = connect(&harness, &harness.controller);
        session
            .request(frame::STOP, &json!({"group": "serving"}))
            .unwrap();
        assert_eq!(collect(&mut running).1, 0);
    }

    #[test]
    fn fabric_transfers_stream_ranges_directly_or_through_relays() {
        for ring in [false, true] {
            use crate::orbit::{fabric, store::Node};
            let hosts = (80..86)
                .map(|seed| Harness {
                    controller: Key::from_seed(&[80; 32]).unwrap(),
                    ..harness(seed)
                })
                .collect::<Vec<_>>();
            for host in &hosts {
                pair_accept_first(host);
            }
            let nodes = hosts
                .iter()
                .enumerate()
                .map(|(rank, h)| Node {
                    name: format!("rank{rank}"),
                    address: h.address.clone(),
                    public_key: h.agent.key.public().to_hex(),
                    fingerprint: h.agent.key.public().fingerprint(),
                })
                .collect::<Vec<_>>();
            let records = hosts
                .iter()
                .map(|h| {
                    connect(h, &h.controller)
                        .request(frame::FABRIC, &json!({}))
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let bytes = (0..4_000_019).map(|i| (i % 251) as u8).collect::<Vec<_>>();
            let core = hosts[0].temp.path().join("model.safetensors");
            fs::write(&core, &bytes).unwrap();
            let mut grant = Grant {
                group: "ring".into(),
                name: "ring".into(),
                core: Core {
                    export: "ring".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: nodes[0].public_key.clone(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: nodes
                    .iter()
                    .enumerate()
                    .map(|(rank, node)| Member {
                        rank,
                        name: node.name.clone(),
                        public_key: node.public_key.clone(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    })
                    .collect(),
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: ring,
                roce_chain: false,
                roce_hairpin: false,
                transfer_fabric: Some(fabric::plan(&nodes, &records, ring, false, false, false).unwrap()),
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            };
            let ranges = [(0u64, 100_001u64), (1_000_000, 2_999_999)];
            let request = |grant: &Grant, rank: usize| {
                json!({
                    "grant": Signed::sign(&hosts[0].controller, grant).unwrap(), "publisher": publisher(),
                    "source": {"public_key": nodes[0].public_key, "address": "127.0.0.1:1"},
                    "directory": format!("ring-{}-rank{rank}", bytes.len()),
                    "streams": ([0, 4, 8, 16, 32, 64][rank]),
                    "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
                })
            };
            for count in [json!(0), json!(65), json!("8")] {
                let mut invalid = request(&grant, 1);
                invalid["streams"] = count;
                let error = connect(&hosts[1], &hosts[1].controller)
                    .request(frame::TRANSFER, &invalid)
                    .unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("transfer streams must be in 1..=64")
                );
            }
            // The unusable management address cannot carry payloads in either topology.
            thread::scope(|scope| {
                for rank in 1..hosts.len() {
                    let host = &hosts[rank];
                    let request = request(&grant, rank);
                    scope.spawn(move || {
                        let reply: Value = serde_json::from_slice(
                            &connect(host, &host.controller)
                                .request(frame::TRANSFER, &request)
                                .unwrap(),
                        )
                        .unwrap();
                        assert_eq!(reply["received"], cache::range_bytes(&ranges));
                        assert_eq!(reply["verified"], true);
                    });
                }
            });
            for rank in 1..hosts.len() {
                let dir_name = format!("ring-{}-rank{rank}", bytes.len());
                let entry = hosts[rank]
                    .agent
                    .resolve_orbit_entry(&dir_name)
                    .unwrap()
                    .expect("published entry in helios::core::cache::Root");
                let directory = entry.directory();
                let copy = fs::read(directory.join("model.safetensors")).unwrap();
                assert_eq!(copy.len(), bytes.len());
                for (offset, count) in ranges {
                    let span = offset as usize..(offset + count) as usize;
                    assert_eq!(copy[span.clone()], bytes[span]);
                }
                assert!(copy[100_001..1_000_000].iter().all(|&b| b == 0));
                assert!(directory.join(VERIFIED).exists());
                assert_eq!(hosts[rank].verified.lock().unwrap().len(), 1);
                // Verify the same entry is directly discoverable via `distribution::receive_rank`'s selector.
                let root = hosts[rank].agent.core_root().unwrap();
                let (_, via_rank_ref) = root
                    .resolve_source_ref(&format!("ring-rank{rank}"))
                    .unwrap()
                    .expect("rank source ref shared with distribution::receive_rank");
                assert_eq!(via_rank_ref.directory(), directory);
            }
            assert!(
                hosts[1]
                    .agent
                    .resolve_orbit_entry(&format!("ring-{}-rank2", bytes.len()))
                    .unwrap()
                    .is_none()
            );

            if !ring {
                continue;
            }

            // A node with the wrong identity cannot relay a member's request, even with its grant.
            let fetch = json!({"grant": Signed::sign(&hosts[0].controller, &grant).unwrap(),
            "source_rank": 0, "destination_rank": 2, "rail": 0,
            "name": "model.safetensors", "size": bytes.len(), "ranges": ranges});
            let mut stranger = connect(&hosts[1], &hosts[3].agent.key);
            assert!(
                stranger
                    .request(frame::FETCH_FABRIC, &fetch)
                    .unwrap_err()
                    .to_string()
                    .contains("next member")
            );

            // The right identity on an unsigned interface is rejected before forwarding.
            grant.transfer_fabric.as_mut().unwrap().links[1][2][0]
                .to
                .set_ip("127.0.0.2".parse().unwrap());
            grant.transfer_fabric.as_mut().unwrap().links[2][1][0]
                .from
                .set_ip("127.0.0.2".parse().unwrap());
            let mut fetch = fetch;
            fetch["grant"] =
                serde_json::to_value(Signed::sign(&hosts[0].controller, &grant).unwrap()).unwrap();
            let mut wrong_link = connect(&hosts[1], &hosts[2].agent.key);
            assert!(
                wrong_link
                    .request(frame::FETCH_FABRIC, &fetch)
                    .unwrap_err()
                    .to_string()
                    .contains("fabric interfaces")
            );

            // A dead next hop never falls back to the management address. Cache hits need no hop.
            grant.transfer_fabric =
                Some(fabric::plan(&nodes, &records, ring, false, false, false).unwrap());
            let closed = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = closed.local_addr().unwrap().port();
            drop(closed);
            grant.transfer_fabric.as_mut().unwrap().links[1][2][0]
                .from
                .set_port(port);
            grant.transfer_fabric.as_mut().unwrap().links[2][1][0]
                .to
                .set_port(port);
            let cached = request(&grant, 2);
            let reply: Value = serde_json::from_slice(
                &connect(&hosts[2], &hosts[2].controller)
                    .request(frame::TRANSFER, &cached)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(reply["received"], 0);
            assert_eq!(reply["verified"], false);
            let mut cold = cached;
            cold["directory"] = "cold-ring-rank2".into();
            assert!(
                connect(&hosts[2], &hosts[2].controller)
                    .request(frame::TRANSFER, &cold)
                    .is_err()
            );
            assert!(
                !hosts[2]
                    .agent
                    .cache
                    .join("cores/cold-ring-rank2/.verified")
                    .exists()
            );
        }
    }

    #[test]
    fn nodes_fetch_core_ranges_from_a_source_node_under_a_grant() {
        let source = harness(6);
        let peer = Harness {
            controller: Key::from_seed(&[6; 32]).unwrap(),
            ..harness(7)
        };
        pair_accept_first(&source);
        pair_accept_first(&peer);
        let core = source.temp.path().join("held/model.safetensors");
        fs::create_dir_all(core.parent().unwrap()).unwrap();
        let bytes: Vec<u8> = (0..100_000u32).map(|i| (i % 253) as u8).collect();
        fs::write(&core, &bytes).unwrap();
        let grant = Signed::sign(
            &source.controller,
            &Grant {
                group: "g".into(),
                name: "g".into(),
                core: Core {
                    export: "export".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: source.agent.key.public().to_hex(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let ranges = [(0u64, 4096u64), (50_000, 10_000)];
        let mut session = connect(&peer, &peer.controller);
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant,
                        "publisher": publisher(),
                        "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
                        "directory": "export-100000-rank1",
                        "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["received"], 14096);
        assert_eq!(reply["verified"], true);
        let entry = peer
            .agent
            .resolve_orbit_entry("export-100000-rank1")
            .unwrap()
            .expect("published entry in helios::core::cache::Root");
        let marker = entry.directory().join(VERIFIED);
        assert!(marker.is_file());
        let expected_staged = peer
            .agent
            .staging_root()
            .join("cores/export-100000-rank1/model.safetensors");
        assert_eq!(
            peer.verified.lock().unwrap().as_slice(),
            [(expected_staged, Some(1))]
        );
        // A repeated transfer of held files neither fetches nor verifies again.
        let request = json!({
            "grant": grant,
            "publisher": publisher(),
            "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
            "directory": "export-100000-rank1",
            "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": ranges}],
        });
        let again: Value =
            serde_json::from_slice(&session.request(frame::TRANSFER, &request).unwrap()).unwrap();
        assert_eq!(
            (again["received"].as_u64(), again["verified"].as_bool()),
            (Some(0), Some(false))
        );
        assert_eq!(peer.verified.lock().unwrap().len(), 1);
        // Bytes that fail verification are removed with their directory.
        let mut rejecting = request.clone();
        rejecting["directory"] = "export-100000-rank2".into();
        rejecting["publisher"] = serde_json::to_value(Publisher {
            namespace: "reject".into(),
            ..publisher()
        })
        .unwrap();
        let mut session = connect(&peer, &peer.controller);
        let error = session
            .request(frame::TRANSFER, &rejecting)
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("failed verification and was removed"),
            "{error}"
        );
        assert!(
            peer.agent
                .resolve_orbit_entry("export-100000-rank2")
                .unwrap()
                .is_none()
        );
        assert!(
            !peer
                .agent
                .staging_root()
                .join("cores/export-100000-rank2")
                .exists()
        );
        let copy = fs::read(entry.directory().join("model.safetensors")).unwrap();
        assert_eq!(copy.len(), bytes.len());
        for &(offset, nbytes) in &ranges {
            let span = offset as usize..(offset + nbytes) as usize;
            assert_eq!(copy[span.clone()], bytes[span]);
        }
        assert!(copy[4096..50_000].iter().all(|&b| b == 0));

        let stranger = Key::from_seed(&[9; 32]).unwrap();
        let mut session = Session::connect(&source.address, &stranger).unwrap();
        exchange_hello(&mut session, &controller_hello(&stranger)).unwrap();
        session
            .write_frame(
                frame::FETCH,
                &json!({"grant": grant, "name": "model.safetensors", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        assert!(
            session
                .expect(frame::OK)
                .err()
                .unwrap()
                .to_string()
                .contains("not a member")
        );
        let mut session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut session, &peer.agent.hello().unwrap()).unwrap();
        session
            .write_frame(
                frame::FETCH,
                &json!({"grant": grant, "name": "other", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        assert!(session.expect(frame::OK).is_err());

        let mut session = connect(&source, &source.controller);
        session
            .write_frame(
                frame::GET,
                &json!({"path": core, "offset": 50_000, "nbytes": 16})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        let (tag, length) = session.read_header().unwrap();
        assert_eq!((tag, length), (frame::OK, 16));
        assert_eq!(session.read_body(16, 16).unwrap(), bytes[50_000..50_016]);
        assert!(
            session
                .request(frame::STAT, &json!({"path": "relative"}))
                .is_err()
        );
    }

    #[test]
    fn put_and_transfer_preserve_managed_cache_and_enforce_grant_expiry() {
        let source = harness(31);
        let peer = Harness {
            controller: Key::from_seed(&[31; 32]).unwrap(),
            ..harness(32)
        };
        let _source_session = pair_accept_first(&source);
        let mut peer_session = pair_accept_first(&peer);
        // Seed a sentinel inside managed Helios cache directories in `peer.agent.core_cache`.
        let root = peer.agent.core_root().unwrap();
        let sentinel = peer.agent.core_cache.join("models/keep-sentinel");
        fs::create_dir_all(&sentinel).unwrap();
        fs::write(sentinel.join("data"), b"490gib-safe").unwrap();
        drop(root);

        let bytes = b"fixture core payload".to_vec();
        let core = source.temp.path().join("model.safetensors");
        fs::write(&core, &bytes).unwrap();
        // Controller PUT into peer must never evict managed Helios cache subdirs.
        put(
            &mut peer_session,
            "core",
            "put-check-20/model.safetensors",
            &bytes,
            None,
        );
        assert!(sentinel.join("data").is_file());

        // Expired grants must be rejected on TRANSFER, FETCH, FETCH_FABRIC, and RUN.
        let expired_grant = Signed::sign(
            &source.controller,
            &Grant {
                group: "expired".into(),
                name: "expired".into(),
                core: Core {
                    export: "exp".into(),
                    length: bytes.len() as u64,
                    files: vec!["model.safetensors".into()],
                    source: Some(Source {
                        public_key: source.agent.key.public().to_hex(),
                        path: core.display().to_string(),
                    }),
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                roce_chain: false,
                roce_hairpin: false,
                single_host: false,
                spec_digest: None,
                issued: now().saturating_sub(120),
                expires: now().saturating_sub(1),
            },
        )
        .unwrap();
        let err = connect(&peer, &peer.controller)
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": expired_grant,
                    "publisher": publisher(),
                    "source": {"public_key": source.agent.key.public().to_hex(), "address": source.address},
                    "directory": "exp-20-rank1",
                    "files": [{"name": "model.safetensors", "size": bytes.len(), "ranges": [[0, bytes.len()]]}],
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("expired"), "{err}");

        let mut fetch_session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut fetch_session, &peer.agent.hello().unwrap()).unwrap();
        fetch_session
            .write_frame(
                frame::FETCH,
                &json!({"grant": expired_grant, "name": "model.safetensors", "ranges": [[0, 10]]})
                    .to_string()
                    .into_bytes(),
            )
            .unwrap();
        let err = fetch_session.expect(frame::OK).unwrap_err().to_string();
        assert!(err.contains("expired"), "{err}");

        let mut fabric_session = Session::connect(&source.address, &peer.agent.key).unwrap();
        exchange_hello(&mut fabric_session, &peer.agent.hello().unwrap()).unwrap();
        fabric_session
            .write_frame(
                frame::FETCH_FABRIC,
                &json!({
                    "grant": expired_grant,
                    "source_rank": 0,
                    "destination_rank": 1,
                    "rail": 0,
                    "name": "model.safetensors",
                    "size": bytes.len(),
                    "ranges": [[0, 10]],
                })
                .to_string()
                .into_bytes(),
            )
            .unwrap();
        let err = fabric_session.expect(frame::OK).unwrap_err().to_string();
        assert!(err.contains("expired"), "{err}");

        let err = connect(&source, &source.controller)
            .request(frame::RUN, &run_request(&expired_grant, 0, "unused"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("expired"), "{err}");

        // Peer RUN (`local_core == false`) must accept `+` in Grant.core.files (multi-deployment
        // cache names), pass `--core-cache <agent.core_cache>`, and strip duplicate RoCE flags.
        let script = "#!/bin/sh\necho \"$*\"\n";
        let bin_name = cache::binary_name(script.as_bytes());
        put(
            &mut peer_session,
            "binary",
            &bin_name,
            script.as_bytes(),
            None,
        );
        let peer_grant = Signed::sign(
            &peer.controller,
            &Grant {
                group: "peer-plus".into(),
                name: "peer-plus".into(),
                core: Core {
                    export: "exp".into(),
                    length: 4096,
                    files: vec!["gb10-tp1+tp2-20261130".into()],
                    source: None,
                    envelope_digest: [0u8; 32],
                    tensor_parallel: None,
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "source".into(),
                        public_key: source.agent.key.public().to_hex(),
                        address: source.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--roce-ring".into(), "--max-concurrency".into(), "4".into()],
                rank_zero: vec![],
                roce_ring: false,
                roce_chain: true,
                roce_hairpin: false,
                transfer_fabric: None,
                single_host: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let mut run_sess = connect(&peer, &peer.controller);
        run_sess
            .request(frame::RUN, &run_request(&peer_grant, 1, &bin_name))
            .unwrap();
        let (lines, exit) = collect(&mut run_sess);
        assert_eq!(exit, 0);
        let joined = lines.join(" ");
        assert!(
            joined.contains(&format!("--core-cache {}", peer.agent.core_cache.display())),
            "{joined}"
        );
        assert!(!joined.contains("--roce-ring"), "{joined}");
        assert_eq!(joined.matches("--roce-chain").count(), 1, "{joined}");
        assert_eq!(joined.matches("--roce-proxy").count(), 1, "{joined}");
        assert!(!joined.contains("--roce-hairpin"), "{joined}");
    }

    #[test]
    fn hairpin_grant_passes_explicit_roce_hairpin_so_pre_hairpin_executable_fails() {
        let harness = harness(49);
        assert!(harness.agent.hello().unwrap().roce_hairpin);
        let mut session = pair_accept_first(&harness);
        // Simulate a pre-hairpin protocol-7 executable uploaded via --executable: accepts bare
        // --roce-ring/--roce-chain (interpreting them as CPU relay) but rejects --roce-hairpin
        // and --roce-proxy as unknown CLI flags.
        let pre_hairpin_bin = b"#!/bin/sh
for arg in \"$@\"; do
  case \"$arg\" in
    --roce-hairpin|--roce-proxy)
      echo \"error: unexpected argument '$arg' found\" >&2
      exit 2
      ;;
  esac
done
echo \"legacy-cpu-relay: $*\"
exit 0
";
        let bin_name = cache::binary_name(pre_hairpin_bin);
        put(&mut session, "binary", &bin_name, pre_hairpin_bin, None);
        let core_bytes = b"core";
        let core_name = format!("exp-{}/model.safetensors", core_bytes.len());
        put(&mut session, "core", &core_name, core_bytes, None);

        for (roce_ring, roce_chain) in [(true, false), (false, true)] {
            let grant = Signed::sign(
                &harness.controller,
                &Grant {
                    group: format!("hairpin-{roce_ring}-{roce_chain}"),
                    name: "hairpin".into(),
                    core: Core {
                        export: "exp".into(),
                        length: core_bytes.len() as u64,
                        files: vec!["model.safetensors".into()],
                        source: None,
                        envelope_digest: [0u8; 32],
                        tensor_parallel: None,
                        deployment_id: None,
                    },
                    members: vec![
                        Member {
                            rank: 0,
                            name: "n0".into(),
                            public_key: harness.agent.key.public().to_hex(),
                            address: harness.address.clone(),
                            gpus: vec![],
                            rank_bytes: None,
                        },
                        Member {
                            rank: 1,
                            name: "n1".into(),
                            public_key: "11".repeat(32),
                            address: "127.0.0.1:29901".into(),
                            gpus: vec![],
                            rank_bytes: None,
                        },
                    ],
                    rendezvous: "127.0.0.1:29800".into(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring,
                    roce_chain,
                    roce_hairpin: true,
                    spec_digest: None,
                    transfer_fabric: None,
                    single_host: false,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap();
            let mut run_sess = connect(&harness, &harness.controller);
            run_sess
                .request(frame::RUN, &run_request(&grant, 0, &bin_name))
                .unwrap();
            let (lines, exit) = collect(&mut run_sess);
            assert_eq!(exit, 2, "pre-hairpin executable must reject --roce-hairpin: {lines:?}");
            let joined = lines.join("\n");
            assert!(
                joined.contains("unexpected argument '--roce-hairpin'"),
                "{joined}"
            );
        }
    }

    #[test]
    fn reaper_finishes_group_even_when_grandchild_holds_stdio_open() {
        let harness = harness(33);
        let mut session = pair_accept_first(&harness);
        let pid_file = harness.temp.path().join("grandchild.pid");
        // Spawn a background grandchild inheriting stdout/stderr, then exit immediately.
        let script = format!(
            "#!/bin/sh\necho started\nsleep 30 &\necho $! > {}\nexit 0\n",
            pid_file.display()
        );
        let bin_name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &bin_name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let grant = grant_on_gpus(
            &harness,
            "leaked-fd",
            &["GPU-aaaaaaaa-0000-0000-0000-000000000000"],
        );
        let started = Instant::now();
        let mut run_sess = connect(&harness, &harness.controller);
        run_sess
            .request(frame::RUN, &run_request(&grant, 0, &bin_name))
            .unwrap();
        let (lines, exit) = collect(&mut run_sess);
        assert_eq!(exit, 0);
        assert!(lines.iter().any(|l| l == "started"), "{lines:?}");
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "reaper blocked on grandchild stdio for {:?}",
            started.elapsed()
        );
        // GPU must be free immediately after finish.
        let status: Value = serde_json::from_slice(
            &connect(&harness, &harness.controller)
                .request(frame::STATUS, &json!({}))
                .unwrap(),
        )
        .unwrap();
        assert!(
            status["gpus"]
                .as_array()
                .unwrap()
                .iter()
                .all(|g| g["group"].is_null())
        );
        if let Ok(pid_text) = fs::read_to_string(&pid_file)
            && let Ok(pid) = pid_text.trim().parse::<i32>()
        {
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
    }

    #[test]
    fn atomic_private_writes_create_owner_only_secrets() {
        let temp = tempfile::tempdir().unwrap();
        let key_path = temp.path().join("agent/node.key");
        let _ = Key::load_or_create(&key_path).unwrap();
        assert_eq!(
            fs::metadata(&key_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(key_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let dir = AgentDir::new(temp.path().join("agent2"));
        dir.set_join_code("ABCD-EFGH-IJKL-MNOP", 60).unwrap();
        assert_eq!(
            fs::metadata(temp.path().join("agent2/join-code"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        let orbit_path = temp.path().join("orbit.toml");
        crate::orbit::store::Orbit::default()
            .save(&orbit_path)
            .unwrap();
        assert_eq!(
            fs::metadata(&orbit_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn abandoned_orbit_staging_reclaimed_on_startup_and_put_while_live_session_preserved() {
        let harness = harness(34);
        let staging_cores = cache::cores_directory(&harness.agent.staging_root());

        // Startup (`init_core_cache`) reclaims unleased abandoned staging directories.
        let startup_abandoned = staging_cores.join("abandoned-startup");
        fs::create_dir_all(&startup_abandoned).unwrap();
        fs::write(startup_abandoned.join("model.safetensors"), b"stale").unwrap();
        harness.agent.init_core_cache().unwrap();
        assert!(!startup_abandoned.exists());

        // Live controller session A stages a core and stays connected; unleased `abandoned-put`
        // is reclaimed when session B uploads another core, while session A's staged dir stays.
        let mut session_a = pair_accept_first(&harness);
        put(
            &mut session_a,
            "core",
            "live-a/model.safetensors",
            b"live-a-bytes",
            None,
        );
        let abandoned_put = staging_cores.join("abandoned-put");
        fs::create_dir_all(&abandoned_put).unwrap();
        fs::write(abandoned_put.join("model.safetensors"), b"stale").unwrap();

        let mut session_b = connect(&harness, &harness.controller);
        put(
            &mut session_b,
            "core",
            "live-b/model.safetensors",
            b"live-b-bytes",
            None,
        );
        assert!(!abandoned_put.exists());
        assert!(staging_cores.join("live-a/model.safetensors").is_file());
        assert!(staging_cores.join("live-b/model.safetensors").is_file());

        // `Root::collect()` preserves both live-session staged directories, then reclaims `live-a`
        // once session A disconnects and drops its shared staging lease.
        let root = harness.agent.core_root().unwrap();
        assert_eq!(root.collect().unwrap().staging, 0);
        drop(session_a);
        // Wait briefly for the agent thread to observe EOF and drop `staged_leases`.
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if root.collect().unwrap().staging > 0 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!staging_cores.join("live-a").exists());
        assert!(staging_cores.join("live-b/model.safetensors").is_file());
    }

    #[test]
    fn systemd_unit_quotes_core_cache_with_spaces_and_percent() {
        let plain = systemd_unit("0.0.0.0:29900", None, false);
        assert!(plain.contains(
            "Description=Flare agent: runs this host's rank of an orbit's serving group\n"
        ));
        assert!(
            plain.contains(
                "ExecStart=%h/.local/lib/flare-agent/flare agent --listen 0.0.0.0:29900\n"
            )
        );
        assert!(!plain.contains("--core-cache"));

        let quoted = systemd_unit(
            "0.0.0.0:29900",
            Some(Path::new(r#"/data/my cores/%h/"quoted"\dir"#)),
            false,
        );
        assert!(
            quoted.contains(
                r#"ExecStart=%h/.local/lib/flare-agent/flare agent --listen 0.0.0.0:29900 --core-cache "/data/my cores/%%h/\"quoted\"\\dir""#
            ),
            "{quoted}"
        );
    }

    #[test]
    fn status_includes_fabric_only_when_explicitly_requested() {
        let temp = tempfile::tempdir().unwrap();
        let agent = Agent::with_fakes(
            crate::orbit::store::AgentDir::new(temp.path().join("agent")),
            temp.path().join("cache"),
            Box::new(|_, _, _, _, _, _| Ok(None)),
            Box::new(|| Ok(Vec::new())),
        )
        .unwrap()
        .with_fabric_endpoints(b"roce0 10.20.0.1/24 -\n".to_vec());
        let ordinary: Value = serde_json::from_slice(&status(&agent, &json!({})).unwrap()).unwrap();
        assert!(ordinary.get("fabric").is_none());
        let ignored: Value = serde_json::from_slice(
            &status(&agent, &json!({"fabric": true})).unwrap(),
        )
        .unwrap();
        assert!(ignored.get("fabric").is_none());
    }

    #[test]
    fn phase2_forward_bounded_lines_caps_newline_free_and_cr_output() {
        let (tx, rx) = mpsc::sync_channel::<String>(16);
        let mut input = vec![b'a'; MAX_PREPARE_LOG_LINE_BYTES + 17];
        input.extend_from_slice(b"\rprogress 50%\rprogress 100%\n");
        forward_bounded_lines(std::io::Cursor::new(input), tx);
        let lines: Vec<String> = rx.into_iter().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].len(), MAX_PREPARE_LOG_LINE_BYTES);
        assert_eq!(lines[1].len(), 17);
        assert_eq!(lines[2], "progress 50%");
        assert_eq!(lines[3], "progress 100%");
    }

    #[test]
    fn detached_rank_survives_controller_session_disconnect() {
        let harness = harness(35);
        let mut session = pair_accept_first(&harness);
        let script = "#!/bin/sh\necho ready\nexec sleep 30\n";
        let bin_name = cache::binary_name(script.as_bytes());
        put(&mut session, "binary", &bin_name, script.as_bytes(), None);
        put(
            &mut session,
            "core",
            "export-13/model.safetensors",
            b"fixture bytes",
            None,
        );
        let grant = grant_on_gpus(
            &harness,
            "detached-rank",
            &["GPU-aaaaaaaa-0000-0000-0000-000000000000"],
        );
        let mut run_sess = connect(&harness, &harness.controller);
        run_sess
            .request(frame::RUN, &run_request(&grant, 0, &bin_name))
            .unwrap();
        let (kind, body) = run_sess.read_frame().unwrap();
        assert_eq!(kind, frame::LOG);
        assert_eq!(String::from_utf8_lossy(&body).trim(), "ready");
        // Drop the RUN session so its per-connection agent thread exits.
        drop(run_sess);
        thread::sleep(Duration::from_millis(300));
        let mut check_sess = connect(&harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&check_sess.request(frame::STATUS, &json!({})).unwrap())
                .unwrap();
        let group = status["groups"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["name"] == "detached-rank")
            .expect("detached-rank group present");
        assert_eq!(group["running"], true, "{status}");
        assert!(group["exit"].is_null(), "{status}");
        check_sess
            .request(frame::STOP, &json!({"group": "detached-rank"}))
            .unwrap();
    }

    pub(crate) fn build_signed_payload_core(
        parent: &Path,
        name: &str,
        tensor_parallel: &[u32],
        weight_fill: u8,
        core_id_byte: u8,
        export_id: Option<&str>,
    ) -> (PathBuf, Publisher, [u8; 32], Vec<(String, u64)>) {
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let core_dir = parent.join(name);
        fs::create_dir_all(&core_dir).unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[29u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "OrbitTest".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let contract = flare_helios::runtime_core::wire::ServingContract {
            model_id: "owner/orbit-test".into(),
            identity: "orbit-test-sm120".into(),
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
        let graph = parent.join(format!("{name}-graph.bin"));
        fs::write(&graph, b"graph-bytes").unwrap();
        let deployments = tensor_parallel
            .iter()
            .map(|&tp| {
                let ranks = (0..tp)
                    .map(|rank| {
                        let mut weights = vec![weight_fill; 4096];
                        weights[0] = tp as u8;
                        weights[1] = rank as u8;
                        let id = PayloadId::of(&weights);
                        let raw = parent.join(format!("{name}-w-{tp}-{rank}.bin"));
                        fs::write(&raw, &weights).unwrap();
                        publish::PublishRank {
                            body: wire::RankBody {
                                rank,
                                deployment_id: format!("sm120-tp{tp}"),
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
                                relative: format!("weights/tp{tp}/rank-{rank}.safetensors"),
                                source: container::Slice::new(
                                    Arc::new(File::open(&raw).unwrap()),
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
                                path: graph.clone(),
                                nbytes: 11,
                            }],
                        }
                    })
                    .collect();
                publish::PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: format!("sm120-tp{tp}"),
                        architecture: vec![12, 0],
                        tensor_parallel: tp,
                        contract: Some(contract.clone()),
                        cluster: export_id.map(|id| flare_helios::runtime_core::wire::Cluster {
                            world: tp,
                            export_id: id.into(),
                        }),
                        ..Default::default()
                    },
                    ranks,
                    payloads: vec![],
                }
            })
            .collect();
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/orbit-test".into(),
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
            deployments,
            core_id: [core_id_byte; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let primary = core_dir.join("model.safetensors");
        let envelope = VerifiedCore::open_tensor_parallel(
            &primary,
            std::slice::from_ref(&publisher),
            *tensor_parallel.last().unwrap(),
            None,
        )
        .unwrap()
        .envelope_digest();
        let mut files = vec![(
            "model.safetensors".to_owned(),
            fs::metadata(&primary).unwrap().len(),
        )];
        for companion in flare_helios::runtime_core::core_companions(&primary).unwrap() {
            let size = fs::metadata(core_dir.join(&companion)).unwrap().len();
            files.push((companion, size));
        }
        (primary, publisher, envelope, files)
    }

    pub(crate) fn real_agent_harness(seed: u8) -> Harness {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let mut agent = Agent::new(dir, temp.path().join("cache")).unwrap();
        agent.gpus = Box::new(|| Ok(fake_gpus()));
        agent.executable = temp.path().join("installed-flare");
        agent.fabric_endpoints = Some(b"loopback 127.0.0.1/8 -\n".to_vec());
        fs::write(&agent.executable, "#!/bin/sh\necho \"$@\"\n").unwrap();
        fs::set_permissions(&agent.executable, fs::Permissions::from_mode(0o755)).unwrap();
        let agent = Arc::new(agent);
        {
            let agent = agent.clone();
            thread::spawn(move || serve_on(listener, agent));
        }
        Harness {
            address,
            agent,
            controller: Key::from_seed(&[seed; 32]).unwrap(),
            temp,
            verified: Arc::new(Mutex::new(Vec::new())),
        }
    }

    #[test]
    fn envelope_digest_blocks_stale_single_host_cache_hits_and_wrong_weights() {
        let node = real_agent_harness(41);
        let mut session = pair_accept_first(&node);
        let (primary_a, publisher, envelope_a, files_a) =
            build_signed_payload_core(node.temp.path(), "core-a", &[1], 0x11, 1, None);
        let (primary_b, _, envelope_b, files_b) =
            build_signed_payload_core(node.temp.path(), "core-b", &[1], 0x22, 2, None);
        assert_eq!(
            files_a, files_b,
            "same-arch checkpoints share filenames and lengths"
        );
        assert_ne!(envelope_a, envelope_b);

        // Simulate a colliding directory name (`model-<len>`) on disk.
        let dir = format!("model-{}", files_a[0].1);
        let root_a = primary_a.parent().unwrap();
        for (name, _) in &files_a {
            let bytes = fs::read(root_a.join(name)).unwrap();
            put(&mut session, "core", &format!("{dir}/{name}"), &bytes, None);
        }
        let make_grant = |envelope: [u8; 32], source: Option<Source>| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: "single".into(),
                    name: "single".into(),
                    core: Core {
                        export: "model".into(),
                        length: files_a[0].1,
                        files: files_a.iter().map(|(n, _)| n.clone()).collect(),
                        source,
                        envelope_digest: envelope,
                        tensor_parallel: Some(1),
                        deployment_id: None,
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: true,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        let grant_a = make_grant(envelope_a, None);
        let transfer_files: Vec<Value> = files_a
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant_a,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["verified"], true);

        // HAVE with matching envelope hits; HAVE with core_b's envelope misses despite identical
        // directory, filename, and byte length.
        let hit = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": files_a[0].1,
                    "envelope_digest": envelope_a,
                }),
            )
            .unwrap();
        assert_eq!(hit, vec![1]);
        let miss = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": files_b[0].1,
                    "envelope_digest": envelope_b,
                }),
            )
            .unwrap();
        assert_eq!(miss, vec![0]);

        // TRANSFER with core_b's envelope must NOT reuse core_a (`received:0, verified:false`),
        // and staging core_a's bytes under core_b's grant must fail verification.
        let grant_b = make_grant(envelope_b, None);
        for (name, _) in &files_a {
            let bytes = fs::read(root_a.join(name)).unwrap();
            put(&mut session, "core", &format!("{dir}/{name}"), &bytes, None);
        }
        let err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": grant_b,
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("signed envelope differs from the grant"),
            "{err}"
        );

        // RUN with core_b's grant pointing at core_a on disk must reject before spawning.
        let mismatched_run = make_grant(
            envelope_b,
            Some(Source {
                public_key: node.agent.key.public().to_hex(),
                path: primary_a.display().to_string(),
            }),
        );
        let mut run_session = connect(&node, &node.controller);
        let err = run_session
            .request(
                frame::RUN,
                &json!({"grant": mismatched_run, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("signed envelope differs from the grant"),
            "{err}"
        );
        let _ = primary_b;
    }

    #[test]
    fn multi_deployment_payload_core_verifies_publishes_and_launches_rank_zero_with_tp() {
        let zero = real_agent_harness(42);
        let peer = Harness {
            controller: Key::from_seed(&[42; 32]).unwrap(),
            ..real_agent_harness(43)
        };
        let mut zero_session = pair_accept_first(&zero);
        let mut peer_session = pair_accept_first(&peer);

        let (primary, publisher, envelope, files) = build_signed_payload_core(
            zero.temp.path(),
            "multi-tp",
            &[1, 2],
            0x33,
            3,
            Some("multi-export"),
        );
        // Confirm `VerifiedCore::open(..., None)` genuinely fails on this multi-deployment core.
        assert!(
            VerifiedCore::open(&primary, std::slice::from_ref(&publisher), None).is_err(),
            "multi-deployment core must require explicit tensor-parallel selection"
        );

        let grant = Signed::sign(
            &zero.controller,
            &Grant {
                group: "multi".into(),
                name: "multi".into(),
                core: Core {
                    export: "multi-export".into(),
                    length: files[0].1,
                    files: files.iter().map(|(n, _)| n.clone()).collect(),
                    source: Some(Source {
                        public_key: zero.agent.key.public().to_hex(),
                        path: primary.display().to_string(),
                    }),
                    envelope_digest: envelope,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "zero".into(),
                        public_key: zero.agent.key.public().to_hex(),
                        address: zero.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                ],
                rendezvous: "127.0.0.1:29800".into(),
                serving: vec!["--tensor-parallel".into(), "2".into()],
                rank_zero: vec!["--port".into(), "8011".into()],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();

        // 1. Peer TRANSFER verifies TP2 rank 1 and publishes with the real non-zero envelope.
        let peer_dir = format!("multi-export-{}-rank1", files[0].1);
        let transfer_files: Vec<Value> = files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply: Value = serde_json::from_slice(
            &peer_session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant,
                        "publisher": publisher,
                        "source": {"public_key": zero.agent.key.public().to_hex(), "address": zero.address},
                        "directory": peer_dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["verified"], true);
        let entry = peer
            .agent
            .resolve_orbit_entry_matching(&peer_dir, Some(envelope))
            .unwrap()
            .expect("peer entry published with real non-zero envelope digest");
        assert!(
            entry.directory().join(".flare-verified.json").is_file(),
            "publish_orbit_entry must write .flare-verified.json for multi-deployment cores"
        );

        // 2. Rank zero RUN forwards `--tensor-parallel 2` exactly once (not missing, not doubled).
        zero_session
            .request(
                frame::RUN,
                &json!({"grant": grant, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap();
        let (lines, code) = collect(&mut zero_session);
        assert_eq!(code, 0, "{lines:?}");
        let args = lines.join(" ");
        let tp_count = args.matches("--tensor-parallel").count();
        assert_eq!(
            tp_count, 1,
            "expected exactly one --tensor-parallel: {args}"
        );
        assert!(args.contains("--tensor-parallel 2"), "{args}");
        assert!(
            !args.contains("--deployment"),
            "omitted grant.core.deployment_id must not pass --deployment: {args}"
        );

        // 3. When grant.core.deployment_id is set, RUN forwards `--deployment <ID>` exactly once
        //    and strips any stale `--deployment` / `--deployment=` values from `grant.serving`.
        let pinned_grant = Signed::sign(
            &zero.controller,
            &Grant {
                group: "multi-pinned".into(),
                name: "multi-pinned".into(),
                core: Core {
                    export: "multi-export".into(),
                    length: files[0].1,
                    files: files.iter().map(|(n, _)| n.clone()).collect(),
                    source: Some(Source {
                        public_key: zero.agent.key.public().to_hex(),
                        path: primary.display().to_string(),
                    }),
                    envelope_digest: envelope,
                    tensor_parallel: Some(2),
                    deployment_id: Some("sm120-tp2".into()),
                },
                members: vec![
                    Member {
                        rank: 0,
                        name: "zero".into(),
                        public_key: zero.agent.key.public().to_hex(),
                        address: zero.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                    Member {
                        rank: 1,
                        name: "peer".into(),
                        public_key: peer.agent.key.public().to_hex(),
                        address: peer.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    },
                ],
                rendezvous: "127.0.0.1:29801".into(),
                serving: vec![
                    "--tensor-parallel=1".into(),
                    "--deployment".into(),
                    "stale-dep".into(),
                    "--deployment=other-stale".into(),
                    "--max-concurrency".into(),
                    "8".into(),
                ],
                rank_zero: vec!["--port".into(), "8012".into()],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                issued: now(),
                expires: now() + 60,
                spec_digest: None,
            },
        )
        .unwrap();
        let mut pinned_session = connect(&zero, &zero.controller);
        pinned_session
            .request(
                frame::RUN,
                &json!({"grant": pinned_grant, "rank": 0, "binary": Value::Null, "publisher": publisher}),
            )
            .unwrap();
        let (lines, code) = collect(&mut pinned_session);
        assert_eq!(code, 0, "{lines:?}");
        let pinned_args = lines.join(" ");
        assert_eq!(
            pinned_args.matches("--deployment").count(),
            1,
            "expected exactly one --deployment: {pinned_args}"
        );
        assert!(
            pinned_args.contains("--deployment sm120-tp2"),
            "{pinned_args}"
        );
        assert!(
            !pinned_args.contains("stale-dep") && !pinned_args.contains("other-stale"),
            "{pinned_args}"
        );
        assert_eq!(
            pinned_args.matches("--tensor-parallel").count(),
            1,
            "expected exactly one --tensor-parallel: {pinned_args}"
        );
        assert!(pinned_args.contains("--tensor-parallel 2"), "{pinned_args}");
        assert!(pinned_args.contains("--max-concurrency 8"), "{pinned_args}");
    }

    #[test]
    fn sleep_capability_is_negotiated_within_protocol_seven() {
        let harness = harness(97);
        let hello = harness.agent.hello().unwrap();
        assert!(hello.sleep);
        hello.require_sleep().unwrap();
        let mut value = serde_json::to_value(&hello).unwrap();
        value.as_object_mut().unwrap().remove("sleep");
        let legacy: Hello = serde_json::from_value(value).unwrap();
        assert!(!legacy.sleep);
        let err = legacy.require_sleep().unwrap_err().to_string();
        assert!(err.contains("sleep/wake"), "{err}");
    }

    #[test]
    fn unnegotiated_admin_frames_cannot_target_a_serving_group() {
        let harness = harness(97);
        drop(pair_accept_first(&harness));
        let key = &harness.controller;
        let mut hello = controller_hello(key);
        hello.sleep = false;
        for (tag, body) in [
            (24, json!({"action": "listen"})),
            (25, json!({"action": "identity"})),
        ] {
            let mut session = Session::connect(&harness.address, key).unwrap();
            exchange_hello(&mut session, &hello).unwrap();
            let err = session.request(tag, &body).unwrap_err().to_string();
            assert!(err.contains("did not negotiate sleep/wake"), "{err}");
        }
    }

    #[test]
    fn agent_forwards_sleep_and_wake_to_rank_zero_with_bearer_key() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = Arc::new(Mutex::new(Vec::<(String, String, String)>::new()));
        let recorded_thread = recorded.clone();
        let server = thread::spawn(move || {
            for response_body in [
                (
                    "200 OK",
                    r#"{"is_sleeping":true,"level":2,"reclaimed_bytes":1073741824,"host_backup_bytes":0,"elapsed_ms":12}"#,
                ),
                (
                    "200 OK",
                    r#"{"is_sleeping":false,"level":null,"restored_bytes":1073741824,"elapsed_ms":8}"#,
                ),
                (
                    "409 Conflict",
                    r#"{"error":{"message":"in-flight requests did not drain"}}"#,
                ),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let mut auth = String::new();
                let mut content_len = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    let lower = line.to_ascii_lowercase();
                    if let Some(val) = lower.strip_prefix("content-length:") {
                        content_len = val.trim().parse().unwrap_or(0);
                    }
                    if lower.starts_with("authorization:") {
                        auth = line.split_once(':').unwrap().1.trim().to_owned();
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    reader.read_exact(&mut body).unwrap();
                }
                recorded_thread.lock().unwrap().push((
                    request_line.trim().to_owned(),
                    auth,
                    String::from_utf8_lossy(&body).into_owned(),
                ));
                let reply = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    response_body.0,
                    response_body.1.len(),
                    response_body.1
                );
                use std::io::Write;
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });

        let harness = harness(98);
        let key_file = harness.temp.path().join("api.key");
        fs::write(&key_file, "orbit-secret-token\n").unwrap();
        let group = Arc::new(Group {
            id: "grp-sleep".into(),
            name: "sleep-test".into(),
            rank: 0,
            single_host: true,
            core: "model.safetensors".into(),
            spec_digest: None,
            owner: None,
            world_size: Some(1),
            rank_bytes: None,
            gpus: Vec::new(),
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: None,
            api_url: Some(format!("http://{addr}")),
            api_key_file: Some(key_file),
            config_file: None,
            started: Instant::now(),
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
            sleep_state: Mutex::new(GroupSleepState::Awake),
        });
        harness.agent.groups.lock().unwrap().push(group);

        let mut session = pair_accept_first(&harness);
        let slept: Value = serde_json::from_slice(
            &session
                .request(
                    frame::SLEEP,
                    &json!({"group": "grp-sleep", "level": 2, "timeout_seconds": 45}),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(slept["is_sleeping"], true);
        assert_eq!(slept["level"], 2);
        {
            let groups = harness.agent.groups();
            assert!(groups[0].is_sleeping());
            assert_eq!(groups[0].sleep_level(), Some(2));
        }

        let woken: Value = serde_json::from_slice(
            &session
                .request(frame::WAKE, &json!({"group": "grp-sleep"}))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(woken["is_sleeping"], false);
        {
            let groups = harness.agent.groups();
            assert!(!groups[0].is_sleeping());
            assert_eq!(groups[0].sleep_level(), None);
        }
        assert_eq!(woken["restored_bytes"], 1073741824);

        let err = session
            .request(frame::SLEEP, &json!({"group": "grp-sleep", "level": 1}))
            .unwrap_err()
            .to_string();
        assert!(err.contains("409") && err.contains("did not drain"), "{err}");

        server.join().unwrap();
        let seen = recorded.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen[0].0.starts_with("POST /v1/sleep "), "{:?}", seen[0]);
        assert_eq!(seen[0].1, "Bearer orbit-secret-token");
        let body0: Value = serde_json::from_str(&seen[0].2).unwrap();
        assert_eq!(body0["level"], 2);
        assert_eq!(body0["timeout_seconds"], 45);
        assert!(seen[1].0.starts_with("POST /v1/wake_up "), "{:?}", seen[1]);
        assert_eq!(seen[1].1, "Bearer orbit-secret-token");
    }

    #[test]
    fn wake_group_rejects_awake_overlap_and_reserves_gpus_while_waking() {
        let harness = harness(99);
        let make_group = |id: &str, gpu: &str, state: GroupSleepState, api_url: Option<String>| {
            Arc::new(Group {
                id: id.into(),
                name: id.into(),
                rank: 0,
                single_host: true,
                core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
                gpus: vec![gpu.into()],
                pid: 0,
                reap: Mutex::new(()),
                exited: AtomicBool::new(false),
                metrics_url: None,
                api_url,
                api_key_file: None,
                config_file: None,
                started: Instant::now(),
                log: Mutex::new(Log {
                    lines: VecDeque::new(),
                    bytes: 0,
                    exit: None,
                    subscribers: Vec::new(),
                    pins: None,
                    core_lease: None,
                    staging_lease: None,
                }),
                metrics: Mutex::new(None),
                sleep_state: Mutex::new(state),
            })
        };

        // 1. Waking standby A while awake B holds the same GPU must fail before hitting HTTP.
        let standby_a = make_group("grp-a", "GPU-0", GroupSleepState::Sleeping(2), None);
        let awake_b = make_group("grp-b", "GPU-0", GroupSleepState::Awake, None);
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.push(standby_a.clone());
            groups.push(awake_b.clone());
        }
        let err = wake_group(&harness.agent, &json!({"group": "grp-a"}))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cannot wake group grp-a") && err.contains("grp-b"),
            "{err}"
        );
        assert!(standby_a.is_sleeping());

        // 2. While grp-a's `/v1/wake_up` is in flight (Waking), a concurrent wake_group on
        //    overlapping standby grp-c must be rejected immediately, and scrape(is_sleeping:true)
        //    must not clobber the Waking reservation.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let wake_server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            let body = r#"{"is_sleeping":false,"level":null,"restored_bytes":1024,"elapsed_ms":5}"#;
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            use std::io::Write;
            stream.write_all(reply.as_bytes()).unwrap();
        });

        // Put grp-b to sleep and point grp-a at the blocking wake endpoint.
        awake_b.record_sleep(2);
        let waking_a = make_group(
            "grp-wake",
            "GPU-0",
            GroupSleepState::Sleeping(2),
            Some(format!("http://{addr}")),
        );
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.clear();
            groups.push(waking_a.clone());
            groups.push(awake_b.clone());
        }
        let agent_for_wake = harness.agent.clone();
        let wake_thread = thread::spawn(move || {
            wake_group(&agent_for_wake, &json!({"group": "grp-wake"}))
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(!waking_a.is_sleeping());

        let race_err = wake_group(&harness.agent, &json!({"group": "grp-b"}))
            .unwrap_err()
            .to_string();
        assert!(
            race_err.contains("cannot wake group grp-b") && race_err.contains("grp-wake"),
            "{race_err}"
        );

        release_tx.send(()).unwrap();
        let bytes = wake_thread.join().unwrap().unwrap();
        wake_server.join().unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed["is_sleeping"], false);
        assert!(!waking_a.is_sleeping());

        // 3. If standby B is still cached as Sleeping locally but woke directly (e.g. via
        //    --wake-on-request), wake_group on standby A synchronously refreshes B's /metrics
        //    endpoint before admitting the wake and rejects the overlap immediately.
        let metrics_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let metrics_addr = metrics_listener.local_addr().unwrap();
        let metrics_server = thread::spawn(move || {
            let (mut stream, _) = metrics_listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
            }
            let body = r#"{"sleep":{"is_sleeping":false,"level":null}}"#;
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            use std::io::Write;
            stream.write_all(reply.as_bytes()).unwrap();
        });
        let standby_target = make_group("grp-target", "GPU-0", GroupSleepState::Sleeping(2), None);
        let stale_woken = Arc::new(Group {
            id: "grp-stale-woken".into(),
            name: "stale-woken".into(),
            rank: 0,
            single_host: true,
            core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
            gpus: vec!["GPU-0".into()],
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: Some(format!("http://{metrics_addr}/metrics?format=json")),
            api_url: None,
            api_key_file: None,
            config_file: None,
            started: Instant::now(),
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
            sleep_state: Mutex::new(GroupSleepState::Sleeping(2)),
        });
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.clear();
            groups.push(standby_target.clone());
            groups.push(stale_woken.clone());
        }
        let refresh_err = wake_group(&harness.agent, &json!({"group": "grp-target"}))
            .unwrap_err()
            .to_string();
        metrics_server.join().unwrap();
        assert!(
            refresh_err.contains("cannot wake group grp-target")
                && refresh_err.contains("grp-stale-woken"),
            "{refresh_err}"
        );
        assert!(!stale_woken.is_sleeping());
        assert!(standby_target.is_sleeping());
    }

    #[test]
    fn wake_group_rejects_concurrent_same_group_wake_and_preserves_reservation() {
        let harness = harness(100);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let wake_posts = Arc::new(AtomicUsize::new(0));
        let wake_posts_server = wake_posts.clone();
        let wake_server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                wake_posts_server.fetch_add(1, Ordering::SeqCst);
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                }
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                let body = r#"{"error":{"message":"cuda OOM during wake"}}"#;
                let reply = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                use std::io::Write;
                stream.write_all(reply.as_bytes()).unwrap();
            }
        });

        let make_group = |id: &str, metrics_url: Option<String>, api_url: Option<String>| {
            Arc::new(Group {
                id: id.into(),
                name: id.into(),
                rank: 0,
                single_host: true,
                core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
                gpus: vec!["GPU-0".into()],
                pid: 0,
                reap: Mutex::new(()),
                exited: AtomicBool::new(false),
                metrics_url,
                api_url,
                api_key_file: None,
                config_file: None,
                started: Instant::now(),
                log: Mutex::new(Log {
                    lines: VecDeque::new(),
                    bytes: 0,
                    exit: None,
                    subscribers: Vec::new(),
                    pins: None,
                    core_lease: None,
                    staging_lease: None,
                }),
                metrics: Mutex::new(None),
                sleep_state: Mutex::new(GroupSleepState::Sleeping(2)),
            })
        };

        let waking_a = make_group("grp-same", None, Some(format!("http://{addr}")));
        let standby_b = make_group("grp-peer-standby", None, None);
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.push(waking_a.clone());
            groups.push(standby_b.clone());
        }

        // 1. Two concurrent wake_group calls targeting the same sleeping group: the second must
        //    fail fast before posting `/v1/wake_up`, leaving only the first call in flight. When
        //    the first call fails with HTTP 503, the group rolls back to Sleeping(2) with no
        //    second `/v1/wake_up` still running.
        let agent_for_first = harness.agent.clone();
        let first_wake = thread::spawn(move || {
            wake_group(&agent_for_first, &json!({"group": "grp-same"}))
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let dup_err = wake_group(&harness.agent, &json!({"group": "grp-same"}))
            .unwrap_err()
            .to_string();
        assert!(
            dup_err.contains("grp-same") && dup_err.contains("already waking"),
            "{dup_err}"
        );
        assert_eq!(wake_posts.load(Ordering::SeqCst), 1);
        assert!(!waking_a.is_sleeping());

        let overlap_err = wake_group(&harness.agent, &json!({"group": "grp-peer-standby"}))
            .unwrap_err()
            .to_string();
        assert!(
            overlap_err.contains("cannot wake group grp-peer-standby")
                && overlap_err.contains("grp-same"),
            "{overlap_err}"
        );

        release_tx.send(()).unwrap();
        let first_err = first_wake.join().unwrap().unwrap_err().to_string();
        assert!(first_err.contains("HTTP 503"), "{first_err}");
        assert_eq!(wake_posts.load(Ordering::SeqCst), 1);
        assert_eq!(waking_a.sleep_level(), Some(2));

        // 2. If a background scrape observes `is_sleeping: false` while a wake call is in flight,
        //    a second concurrent wake call still fails fast (`already waking`) instead of racing
        //    with the first session's rollback, and a subsequent HTTP error on the first call
        //    keeps the group Awake rather than regressing it to Sleeping(2).
        let metrics_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let metrics_addr = metrics_listener.local_addr().unwrap();
        let metrics_awake = Arc::new(AtomicBool::new(false));
        let metrics_stop = Arc::new(AtomicBool::new(false));
        let metrics_awake_server = metrics_awake.clone();
        let metrics_stop_server = metrics_stop.clone();
        let metrics_server = thread::spawn(move || {
            while let Ok((mut stream, _)) = metrics_listener.accept() {
                if metrics_stop_server.load(Ordering::SeqCst) {
                    break;
                }
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                let body = if metrics_awake_server.load(Ordering::SeqCst) {
                    r#"{"sleep":{"is_sleeping":false,"level":null}}"#
                } else {
                    r#"{"sleep":{"is_sleeping":true,"level":2}}"#
                };
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                use std::io::Write;
                let _ = stream.write_all(reply.as_bytes());
            }
        });

        let waking_b = make_group(
            "grp-same-awake",
            Some(format!("http://{metrics_addr}/metrics?format=json")),
            Some(format!("http://{addr}")),
        );
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.clear();
            groups.push(waking_b.clone());
        }

        let agent_for_second = harness.agent.clone();
        let second_wake = thread::spawn(move || {
            wake_group(&agent_for_second, &json!({"group": "grp-same-awake"}))
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        metrics_awake.store(true, Ordering::SeqCst);
        waking_b.scrape();
        let dup_after_scrape = wake_group(&harness.agent, &json!({"group": "grp-same-awake"}))
            .unwrap_err()
            .to_string();
        assert!(
            dup_after_scrape.contains("grp-same-awake")
                && dup_after_scrape.contains("already waking"),
            "{dup_after_scrape}"
        );
        assert_eq!(wake_posts.load(Ordering::SeqCst), 2);

        release_tx.send(()).unwrap();
        let second_err = second_wake.join().unwrap().unwrap_err().to_string();
        assert!(second_err.contains("HTTP 503"), "{second_err}");
        wake_server.join().unwrap();
        assert!(!waking_b.is_sleeping());
        assert_eq!(waking_b.sleep_level(), None);

        metrics_stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(metrics_addr);
        metrics_server.join().unwrap();
    }

    #[test]
    fn sleep_group_rejects_waking_group_and_preserves_inflight_wake_reservation() {
        // Construct the agent directly without `serve_on`'s 1 s background metrics scraper so
        // step 2's fail-closed `dead_metrics_port` is only scraped when step 3 invokes `scrape()`.
        let temp = tempfile::tempdir().unwrap();
        let agent = Arc::new(
            Agent::with_fakes(
                AgentDir::new(temp.path().join("agent")),
                temp.path().join("cache"),
                Box::new(|_, _, _, _, _, _| Ok(None)),
                Box::new(|| Ok(fake_gpus())),
            )
            .unwrap(),
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let (sleep_entered_tx, sleep_entered_rx) = mpsc::channel();
        let (sleep_release_tx, sleep_release_rx) = mpsc::channel::<()>();
        let sleep_release_rx = Arc::new(Mutex::new(sleep_release_rx));
        let (wake_entered_tx, wake_entered_rx) = mpsc::channel();
        let (wake_release_tx, wake_release_rx) = mpsc::channel::<()>();
        let wake_release_rx = Arc::new(Mutex::new(wake_release_rx));
        let sleep_posts = Arc::new(AtomicUsize::new(0));
        let wake_posts = Arc::new(AtomicUsize::new(0));
        let stop_server = Arc::new(AtomicBool::new(false));

        let sleep_posts_server = sleep_posts.clone();
        let wake_posts_server = wake_posts.clone();
        let stop_server_flag = stop_server.clone();
        let admin_server = thread::spawn(move || {
            let mut handlers = Vec::new();
            while let Ok((mut stream, _)) = listener.accept() {
                if stop_server_flag.load(Ordering::SeqCst) {
                    break;
                }
                let sleep_entered_tx = sleep_entered_tx.clone();
                let sleep_release_rx = sleep_release_rx.clone();
                let wake_entered_tx = wake_entered_tx.clone();
                let wake_release_rx = wake_release_rx.clone();
                let sleep_posts_server = sleep_posts_server.clone();
                let wake_posts_server = wake_posts_server.clone();
                handlers.push(thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut request_line = String::new();
                    reader.read_line(&mut request_line).unwrap();
                    let mut content_length = 0usize;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((name, value)) = line.split_once(':') {
                            if name.eq_ignore_ascii_case("content-length") {
                                content_length = value.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    if content_length > 0 {
                        let mut body = vec![0u8; content_length];
                        std::io::Read::read_exact(&mut reader, &mut body).unwrap();
                    }

                    let reply = if request_line.starts_with("POST /v1/sleep ") {
                        sleep_posts_server.fetch_add(1, Ordering::SeqCst);
                        sleep_entered_tx.send(()).unwrap();
                        sleep_release_rx.lock().unwrap().recv().unwrap();
                        let body = r#"{"is_sleeping":true,"level":2}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else if request_line.starts_with("POST /v1/wake_up ") {
                        wake_posts_server.fetch_add(1, Ordering::SeqCst);
                        wake_entered_tx.send(()).unwrap();
                        wake_release_rx.lock().unwrap().recv().unwrap();
                        let body = r#"{"error":{"message":"cuda OOM during wake"}}"#;
                        format!(
                            "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        panic!("unexpected request line: {request_line}");
                    };
                    use std::io::Write;
                    stream.write_all(reply.as_bytes()).unwrap();
                }));
            }
            for handler in handlers {
                handler.join().unwrap();
            }
        });

        let dead_metrics_port = {
            let dead = TcpListener::bind("127.0.0.1:0").unwrap();
            dead.local_addr().unwrap().port()
        };
        let make_group = |id: &str, state: GroupSleepState, metrics_url: Option<String>, api_url: Option<String>| {
            Arc::new(Group {
                id: id.into(),
                name: id.into(),
                rank: 0,
                single_host: true,
                core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
                gpus: vec!["GPU-0".into()],
                pid: 0,
                reap: Mutex::new(()),
                exited: AtomicBool::new(false),
                metrics_url,
                api_url,
                api_key_file: None,
                config_file: None,
                started: Instant::now(),
                log: Mutex::new(Log {
                    lines: VecDeque::new(),
                    bytes: 0,
                    exit: None,
                    subscribers: Vec::new(),
                    pins: None,
                    core_lease: None,
                    staging_lease: None,
                }),
                metrics: Mutex::new(None),
                sleep_state: Mutex::new(state),
            })
        };

        let target = make_group(
            "grp-race",
            GroupSleepState::Awake,
            Some(format!("http://127.0.0.1:{dead_metrics_port}/metrics?format=json")),
            Some(format!("http://{addr}")),
        );
        let peer_standby = make_group("grp-peer-standby", GroupSleepState::Sleeping(2), None, None);
        {
            let mut groups = agent.groups.lock().unwrap();
            groups.push(target.clone());
            groups.push(peer_standby.clone());
        }

        // 1. A normal sleep_group on an Awake group posts `/v1/sleep` and records Sleeping(2).
        let agent_for_initial_sleep = agent.clone();
        let initial_sleep = thread::spawn(move || {
            sleep_group(
                &agent_for_initial_sleep,
                &json!({"group": "grp-race", "level": 2}),
            )
        });
        sleep_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        sleep_release_tx.send(()).unwrap();
        initial_sleep.join().unwrap().unwrap();
        assert_eq!(sleep_posts.load(Ordering::SeqCst), 1);
        assert_eq!(target.sleep_level(), Some(2));

        // 2. While wake_group is in flight, a new sleep_group targeting the same group fails fast
        //    without posting `/v1/sleep`, and the Waking GPU reservation remains intact.
        let agent_for_wake = agent.clone();
        let inflight_wake = thread::spawn(move || {
            wake_group(&agent_for_wake, &json!({"group": "grp-race"}))
        });
        wake_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let sleep_err = sleep_group(&agent, &json!({"group": "grp-race", "level": 2}))
            .unwrap_err()
            .to_string();
        assert!(
            sleep_err.contains("grp-race") && sleep_err.contains("currently waking"),
            "{sleep_err}"
        );
        assert_eq!(sleep_posts.load(Ordering::SeqCst), 1);
        assert!(!target.is_sleeping());

        let overlap_err = wake_group(&agent, &json!({"group": "grp-peer-standby"}))
            .unwrap_err()
            .to_string();
        assert!(
            overlap_err.contains("cannot wake group grp-peer-standby")
                && overlap_err.contains("grp-race"),
            "{overlap_err}"
        );

        wake_release_tx.send(()).unwrap();
        let wake_err = inflight_wake.join().unwrap().unwrap_err().to_string();
        assert!(wake_err.contains("HTTP 503"), "{wake_err}");
        assert_eq!(target.sleep_level(), Some(2));

        // 3. An earlier-started sleep_group whose HTTP 200 arrives after a concurrent wake_group
        //    has entered Waking must not overwrite the Waking reservation or clear observed_awake.
        let agent_for_racing_sleep = agent.clone();
        let racing_sleep = thread::spawn(move || {
            sleep_group(
                &agent_for_racing_sleep,
                &json!({"group": "grp-race", "level": 2}),
            )
        });
        sleep_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let agent_for_racing_wake = agent.clone();
        let racing_wake = thread::spawn(move || {
            wake_group(&agent_for_racing_wake, &json!({"group": "grp-race"}))
        });
        wake_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Fail-closed scrape sets `observed_awake = true` while keeping the group in Waking.
        target.scrape();

        // Complete the earlier `/v1/sleep` call while `/v1/wake_up` is still in flight.
        sleep_release_tx.send(()).unwrap();
        racing_sleep.join().unwrap().unwrap();
        assert_eq!(sleep_posts.load(Ordering::SeqCst), 2);
        assert_eq!(wake_posts.load(Ordering::SeqCst), 2);

        // Reservation must remain active: not sleeping, peer wake blocked, duplicate wake/sleep
        // blocked.
        assert!(!target.is_sleeping());
        assert_eq!(target.sleep_level(), None);
        let peer_err = wake_group(&agent, &json!({"group": "grp-peer-standby"}))
            .unwrap_err()
            .to_string();
        assert!(
            peer_err.contains("cannot wake group grp-peer-standby")
                && peer_err.contains("grp-race"),
            "{peer_err}"
        );
        let dup_wake_err = wake_group(&agent, &json!({"group": "grp-race"}))
            .unwrap_err()
            .to_string();
        assert!(
            dup_wake_err.contains("grp-race") && dup_wake_err.contains("already waking"),
            "{dup_wake_err}"
        );
        let dup_sleep_err = sleep_group(&agent, &json!({"group": "grp-race", "level": 2}))
            .unwrap_err()
            .to_string();
        assert!(
            dup_sleep_err.contains("grp-race") && dup_sleep_err.contains("currently waking"),
            "{dup_sleep_err}"
        );
        assert_eq!(sleep_posts.load(Ordering::SeqCst), 2);

        // Completing the wake with HTTP 503 preserves `observed_awake` (fail-closed Awake rather
        // than regressing to Sleeping(2)).
        wake_release_tx.send(()).unwrap();
        let racing_wake_err = racing_wake.join().unwrap().unwrap_err().to_string();
        assert!(racing_wake_err.contains("HTTP 503"), "{racing_wake_err}");
        assert!(!target.is_sleeping());
        assert_eq!(target.sleep_level(), None);

        stop_server.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        admin_server.join().unwrap();
    }

    #[test]
    fn scrape_failure_clears_sleeping_state_and_multihost_standby_stays_exclusive() {
        // Bind then drop a listener to guarantee an unreachable local metrics port.
        let dead_port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let group = Group {
            id: "grp-stale".into(),
            name: "stale".into(),
            rank: 0,
            single_host: true,
            core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
            gpus: vec!["GPU-0".into()],
            pid: 0,
            reap: Mutex::new(()),
            exited: AtomicBool::new(false),
            metrics_url: Some(format!("http://127.0.0.1:{dead_port}/metrics?format=json")),
            api_url: None,
            api_key_file: None,
            config_file: None,
            started: Instant::now(),
            log: Mutex::new(Log {
                lines: VecDeque::new(),
                bytes: 0,
                exit: None,
                subscribers: Vec::new(),
                pins: None,
                core_lease: None,
                staging_lease: None,
            }),
            metrics: Mutex::new(None),
            sleep_state: Mutex::new(GroupSleepState::Sleeping(2)),
        };
        assert!(group.is_sleeping());
        assert!(group.can_share_standby_gpus());
        // Failed /metrics scrape fails closed to Awake so stale sleep state never leaks GPU claims.
        group.scrape();
        assert!(!group.is_sleeping());
        assert_eq!(group.sleep_level(), None);

        // Multi-host groups do not relax GPU exclusivity even when rank zero is sleeping.
        let multihost = Group {
            single_host: false,
            sleep_state: Mutex::new(GroupSleepState::Sleeping(2)),
            ..group
        };
        assert!(multihost.is_sleeping());
        assert!(!multihost.can_share_standby_gpus());
    }

    #[test]
    fn status_and_metrics_keep_multihost_sleeping_group_as_gpu_holder() {
        let harness = harness(101);
        let gpus = fake_gpus();
        let make_sleeping = |id: &str, single_host: bool, gpu_uuid: &str| {
            Arc::new(Group {
                id: id.into(),
                name: id.into(),
                rank: 0,
                single_host,
                core: "model.safetensors".into(),
                spec_digest: None,
                owner: None,
                world_size: None,
                rank_bytes: None,
                gpus: vec![gpu_uuid.into()],
                pid: 0,
                reap: Mutex::new(()),
                exited: AtomicBool::new(false),
                metrics_url: None,
                api_url: None,
                api_key_file: None,
                config_file: None,
                started: Instant::now(),
                log: Mutex::new(Log {
                    lines: VecDeque::new(),
                    bytes: 0,
                    exit: None,
                    subscribers: Vec::new(),
                    pins: None,
                    core_lease: None,
                    staging_lease: None,
                }),
                metrics: Mutex::new(None),
                sleep_state: Mutex::new(GroupSleepState::Sleeping(2)),
            })
        };
        {
            let mut groups = harness.agent.groups.lock().unwrap();
            groups.push(make_sleeping("grp-multihost", false, &gpus[0].uuid));
            groups.push(make_sleeping("grp-single", true, &gpus[1].uuid));
        }
        *harness.agent.sampled_gpus.lock().unwrap() = Some((1, gpus.clone()));

        let status_reply: Value =
            serde_json::from_slice(&status(&harness.agent, &json!({})).unwrap()).unwrap();
        let metrics_reply = harness.agent.metrics();
        for (label, reply) in [("STATUS", &status_reply), ("METRICS", &metrics_reply)] {
            let reported = reply["gpus"].as_array().unwrap();
            assert_eq!(reported.len(), 2, "{label}");
            assert_eq!(
                reported[0]["group"], "grp-multihost",
                "{label}: sleeping multi-host group must remain GPU holder so placement skips it"
            );
            assert_eq!(
                reported[0]["sleeping_groups"],
                json!(["grp-multihost"]),
                "{label}"
            );
            assert!(
                reported[1]["group"].is_null(),
                "{label}: sleeping single-host standby must clear gpu.group for standby sharing"
            );
            assert_eq!(
                reported[1]["sleeping_groups"],
                json!(["grp-single"]),
                "{label}"
            );
        }
    }

    #[test]
    fn resolve_rank_zero_base_url_rejects_missing_or_malformed_explicit_config() {
        let missing = resolve_rank_zero_base_url(&[
            "--config".into(),
            "/nonexistent-flare-orbit-test-config.toml".into(),
        ]);
        assert!(missing.is_err());

        let temp = tempfile::tempdir().unwrap();
        let bad_path = temp.path().join("bad.toml");
        fs::write(&bad_path, "[server]\nport = 'not-a-number'\n").unwrap();
        let malformed = resolve_rank_zero_base_url(&[
            "--config".into(),
            bad_path.display().to_string(),
        ]);
        assert!(malformed.is_err());
    }

    #[test]
    fn orbit_publish_deduplicates_staged_payloads_into_blobs_and_reuses_existing_envelope() {
        use std::os::unix::fs::MetadataExt;

        let node = real_agent_harness(43);
        let mut session = pair_accept_first(&node);
        let (primary_a, publisher, envelope_a, _files_a) = build_signed_payload_core(
            node.temp.path(),
            "core-dedup-a",
            &[2],
            0x33,
            10,
            Some("exp-dedup-a"),
        );
        // Install core_a as an existing canonical version in the node core cache.
        let root = node.agent.core_root().unwrap();
        let meta_a = flare_helios::core::reader::Metadata::open(&primary_a).unwrap();
        let selections_a = crate::core_cache::select_deployments(
            &meta_a,
            std::slice::from_ref(&publisher),
            &[2],
        )
        .unwrap();
        let source_a = flare_helios::core::cache::CoreSource::open(
            &primary_a,
            std::slice::from_ref(&publisher),
            selections_a[0],
        )
        .unwrap();
        let model_key = helios_cache::model_key("owner/orbit-test").unwrap();
        let canonical_entry = root.install_core(source_a, &model_key, "sm120-tp2-canonical").unwrap();
        let canonical_primary = canonical_entry.directory().join("model.safetensors");
        let canonical_files: Vec<(String, u64)> = {
            let mut out = vec![(
                "model.safetensors".to_owned(),
                fs::metadata(&canonical_primary).unwrap().len(),
            )];
            for companion in flare_helios::runtime_core::core_companions(&canonical_primary).unwrap() {
                let len = fs::metadata(canonical_entry.directory().join(&companion)).unwrap().len();
                out.push((companion, len));
            }
            out
        };
        let canonical_dir = format!("exp-dedup-a-{}", canonical_files[0].1);

        // 1. HAVE for the exact canonical entry must hit without re-uploading or creating a
        // duplicate version directory in models/.
        for (name, size) in &canonical_files {
            let hit = session
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{canonical_dir}/{name}"),
                        "size": size,
                        "envelope_digest": envelope_a,
                        "tensor_parallel": 2,
                    }),
                )
                .unwrap();
            assert_eq!(hit, vec![1], "canonical entry should satisfy HAVE for {name}");
        }
        let grant_a = Signed::sign(
            &node.controller,
            &Grant {
                group: "reuse-a".into(),
                name: "reuse-a".into(),
                core: Core {
                    export: "exp-dedup-a".into(),
                    length: canonical_files[0].1,
                    files: canonical_files.iter().map(|(n, _)| n.clone()).collect(),
                    source: None,
                    envelope_digest: envelope_a,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: node.agent.name.clone(),
                    public_key: node.agent.key.public().to_hex(),
                    address: node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let transfer_files_a: Vec<Value> = canonical_files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply_a: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant_a,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": canonical_dir,
                        "files": transfer_files_a,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply_a["received"], 0);
        assert_eq!(reply_a["verified"], true);
        assert_eq!(
            root.versions(&model_key).unwrap(),
            vec!["sm120-tp2-canonical".to_owned()],
            "reusing an already-cached canonical core must not create a second version dir"
        );

        // 2. A distinct signed core (different envelope, identical weight payloads) uploaded via
        // PUT + TRANSFER must hardlink its weight companions into blobs/ (nlink >= 3, shared inode).
        let (primary_b, _, envelope_b, files_b) = build_signed_payload_core(
            node.temp.path(),
            "core-dedup-b",
            &[2],
            0x33,
            11,
            Some("exp-dedup-b"),
        );
        assert_ne!(envelope_a, envelope_b);
        let dir_b = format!("exp-dedup-b-{}", files_b[0].1);
        let root_b = primary_b.parent().unwrap();
        for (name, _) in &files_b {
            let bytes = fs::read(root_b.join(name)).unwrap();
            put(&mut session, "core", &format!("{dir_b}/{name}"), &bytes, None);
        }
        let grant_b = Signed::sign(
            &node.controller,
            &Grant {
                group: "dedup-b".into(),
                name: "dedup-b".into(),
                core: Core {
                    export: "exp-dedup-b".into(),
                    length: files_b[0].1,
                    files: files_b.iter().map(|(n, _)| n.clone()).collect(),
                    source: None,
                    envelope_digest: envelope_b,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: node.agent.name.clone(),
                    public_key: node.agent.key.public().to_hex(),
                    address: node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let transfer_files_b: Vec<Value> = files_b
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply_b: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant_b,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir_b,
                        "files": transfer_files_b,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply_b["verified"], true);
        let entry_b = node
            .agent
            .resolve_orbit_entry_matching(&dir_b, Some(envelope_b))
            .unwrap()
            .expect("published entry_b");
        for rank in 0..2 {
            let rel = format!("weights/tp2/rank-{rank}.safetensors");
            let canon_meta = fs::metadata(canonical_entry.directory().join(&rel)).unwrap();
            let staged_meta = fs::metadata(entry_b.directory().join(&rel)).unwrap();
            assert!(
                staged_meta.nlink() >= 3,
                "{rel} must share its blob inode with blobs/ and canonical entry, got nlink={}",
                staged_meta.nlink()
            );
            assert_eq!(
                (staged_meta.dev(), staged_meta.ino()),
                (canon_meta.dev(), canon_meta.ino()),
                "{rel} must hardlink to the same blobs/ inode as the canonical version"
            );
        }
    }

    #[test]
    fn canonical_reuse_recovers_from_corrupt_entry_and_stale_staging_and_respects_tp_deployment() {
        let node = real_agent_harness(44);
        let mut session = pair_accept_first(&node);

        // 1. Multi-deployment TP1+TP2 core installed for TP2 only: matches TP2, does not match TP1.
        let (multi_primary, publisher, multi_envelope, _) = build_signed_payload_core(
            node.temp.path(),
            "core-multi-tp12",
            &[1, 2],
            0x66,
            12,
            Some("exp-multi-tp12"),
        );
        let root = node.agent.core_root().unwrap();
        let meta = flare_helios::core::reader::Metadata::open(&multi_primary).unwrap();
        let tp2_sel =
            crate::core_cache::select_deployments(&meta, std::slice::from_ref(&publisher), &[2])
                .unwrap();
        let tp2_source = flare_helios::core::cache::CoreSource::open(
            &multi_primary,
            std::slice::from_ref(&publisher),
            tp2_sel[0],
        )
        .unwrap();
        let model_key = helios_cache::model_key("owner/orbit-test").unwrap();
        let tp2_entry = root
            .install_core(tp2_source, &model_key, "sm120-tp2-only")
            .unwrap();
        let tp2_primary = tp2_entry.directory().join("model.safetensors");
        let tp2_primary_len = fs::metadata(&tp2_primary).unwrap().len();
        let tp2_dir = format!("exp-multi-tp12-{tp2_primary_len}");
        let hit_tp2 = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{tp2_dir}/model.safetensors"),
                    "size": tp2_primary_len,
                    "envelope_digest": multi_envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
        assert_eq!(hit_tp2, vec![1], "TP2-only canonical entry must match TP2 HAVE");
        let miss_tp1 = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{tp2_dir}/model.safetensors"),
                    "size": tp2_primary_len,
                    "envelope_digest": multi_envelope,
                    "tensor_parallel": 1,
                }),
            )
            .unwrap();
        assert_eq!(miss_tp1, vec![0], "TP2-only canonical entry must not match TP1 HAVE");

        // 2. Stale staging directory alongside canonical entry must suppress HAVE reuse so
        // upload + verification cleanly replaces it instead of failing on missing staged files.
        let stale_dir = cache::cores_directory(&node.agent.staging_root()).join(&tp2_dir);
        fs::create_dir_all(&stale_dir).unwrap();
        let miss_with_stale = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{tp2_dir}/model.safetensors"),
                    "size": tp2_primary_len,
                    "envelope_digest": multi_envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
        assert_eq!(
            miss_with_stale,
            vec![0],
            "stale staging directory must prevent canonical HAVE hit"
        );
        fs::remove_dir_all(&stale_dir).unwrap();

        // 3. Corrupt canonical entry: TRANSFER fails closed and disqualifies it, so the next HAVE
        // returns miss and a fresh clean PUT + TRANSFER succeeds.
        let (clean_primary, _, clean_envelope, clean_files) = build_signed_payload_core(
            node.temp.path(),
            "core-corrupt-canon",
            &[2],
            0x77,
            13,
            Some("exp-corrupt-canon"),
        );
        let clean_meta = flare_helios::core::reader::Metadata::open(&clean_primary).unwrap();
        let clean_sel = crate::core_cache::select_deployments(
            &clean_meta,
            std::slice::from_ref(&publisher),
            &[2],
        )
        .unwrap();
        let clean_source = flare_helios::core::cache::CoreSource::open(
            &clean_primary,
            std::slice::from_ref(&publisher),
            clean_sel[0],
        )
        .unwrap();
        let corrupt_entry = root
            .install_core(clean_source, &model_key, "sm120-tp2-corrupt")
            .unwrap();
        let corrupt_primary = corrupt_entry.directory().join("model.safetensors");
        let corrupt_files: Vec<(String, u64)> = {
            let mut out = vec![(
                "model.safetensors".to_owned(),
                fs::metadata(&corrupt_primary).unwrap().len(),
            )];
            for companion in flare_helios::runtime_core::core_companions(&corrupt_primary).unwrap()
            {
                let len = fs::metadata(corrupt_entry.directory().join(&companion))
                    .unwrap()
                    .len();
                out.push((companion, len));
            }
            out
        };
        let corrupt_dir = format!("exp-corrupt-canon-{}", corrupt_files[0].1);

        // Corrupt rank-0 weights in place inside corrupt_entry (same size).
        let target_weight = corrupt_entry
            .directory()
            .join("weights/tp2/rank-0.safetensors");
        let mut bad = fs::read(&target_weight).unwrap();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        fs::set_permissions(&target_weight, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&target_weight, &bad).unwrap();

        let grant = Signed::sign(
            &node.controller,
            &Grant {
                group: "corrupt-recover".into(),
                name: "corrupt-recover".into(),
                core: Core {
                    export: "exp-corrupt-canon".into(),
                    length: corrupt_files[0].1,
                    files: corrupt_files.iter().map(|(n, _)| n.clone()).collect(),
                    source: None,
                    envelope_digest: clean_envelope,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: node.agent.name.clone(),
                    public_key: node.agent.key.public().to_hex(),
                    address: node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let transfer_files: Vec<Value> = corrupt_files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": grant,
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": corrupt_dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("disqualified"), "{err}");

        // Agent closes the session after sending ERROR; reconnect and verify HAVE misses now.
        let mut session = connect(&node, &node.controller);
        let after_miss = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{corrupt_dir}/model.safetensors"),
                    "size": corrupt_files[0].1,
                    "envelope_digest": clean_envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
        assert_eq!(after_miss, vec![0]);

        // Clean upload + TRANSFER now succeeds and publishes a valid entry.
        let clean_root = clean_primary.parent().unwrap();
        let clean_dir = format!("exp-corrupt-canon-{}", clean_files[0].1);
        for (name, _) in &clean_files {
            let bytes = fs::read(clean_root.join(name)).unwrap();
            put(&mut session, "core", &format!("{clean_dir}/{name}"), &bytes, None);
        }
        let clean_grant = Signed::sign(
            &node.controller,
            &Grant {
                group: "corrupt-recover-2".into(),
                name: "corrupt-recover-2".into(),
                core: Core {
                    export: "exp-corrupt-canon".into(),
                    length: clean_files[0].1,
                    files: clean_files.iter().map(|(n, _)| n.clone()).collect(),
                    source: None,
                    envelope_digest: clean_envelope,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: node.agent.name.clone(),
                    public_key: node.agent.key.public().to_hex(),
                    address: node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let clean_transfer_files: Vec<Value> = clean_files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": clean_grant,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": clean_dir,
                        "files": clean_transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["verified"], true);
    }

    #[test]
    fn have_sweep_memoizes_orbit_and_canonical_tp_checks_per_session() {
        let node = real_agent_harness(47);
        let (src_primary, publisher, envelope, files) = build_signed_payload_core(
            node.temp.path(),
            "memo-tp2",
            &[2],
            0x61,
            17,
            Some("exp-memo-tp2"),
        );
        let root = node.agent.core_root().unwrap();
        let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
        let selections =
            crate::core_cache::select_deployments(&meta, std::slice::from_ref(&publisher), &[2])
                .unwrap();
        let source = flare_helios::core::cache::CoreSource::open(
            &src_primary,
            std::slice::from_ref(&publisher),
            selections[0],
        )
        .unwrap();
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let entry = root
            .install_core(source, &model_key, "sm120-tp2-memo")
            .unwrap();
        let dir = format!("exp-memo-tp2-{}", files[0].1);
        assert!(files.len() >= 3, "expected multi-file core for sweep test");

        // 1. Canonical fallback HAVE sweep across every file runs TP/manifest validation once.
        let mut pinned = Pinned::new(&node.agent.pins);
        let mut downloads = Vec::new();
        let mut session_cache = SessionEntryCache::default();
        for (name, size) in &files {
            let reply = have(
                &node.agent,
                &mut pinned,
                &mut downloads,
                &mut session_cache,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/{name}"),
                    "size": size,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
            assert_eq!(reply, vec![1], "canonical HAVE must hit for {name}");
        }
        assert_eq!(
            session_cache.tp_checks, 1,
            "canonical HAVE sweep must perform one manifest/TP check per session, not one per file"
        );
        assert_eq!(
            downloads.len(),
            1,
            "multi-file HAVE sweep must pin only one CacheEntry lease handle per distinct entry"
        );

        // 2. Warm orbit-ref HAVE sweep across every file also runs TP/manifest validation once.
        root.publish_source_ref(&format!("orbit:{dir}"), "exp-memo-tp2", &entry, envelope)
            .unwrap();
        let mut warm_cache = SessionEntryCache::default();
        for (name, size) in &files {
            let reply = have(
                &node.agent,
                &mut pinned,
                &mut downloads,
                &mut warm_cache,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/{name}"),
                    "size": size,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
            assert_eq!(reply, vec![1], "warm orbit HAVE must hit for {name}");
        }
        assert_eq!(
            warm_cache.tp_checks, 1,
            "warm orbit HAVE sweep must memoize TP/summary verification per session"
        );
        assert_eq!(
            downloads.len(),
            1,
            "warm orbit HAVE sweep must reuse the single pinned CacheEntry lease handle"
        );

        // 3. With a complete `.flare-verified.json` marker present, a multi-file warm HAVE sweep
        // must decode the marker at most once per pinned marker stat and reload after replacement.
        let file_ranges: Vec<crate::distribution::VerifiedFileRanges> = files
            .iter()
            .map(|(name, size)| {
                let entry_name = if name == &files[0].0 {
                    "model.safetensors".to_owned()
                } else {
                    name.clone()
                };
                (entry_name, Some(vec![(0, *size)]))
            })
            .collect();
        crate::distribution::write_verified_marker_for(
            entry.directory(),
            envelope,
            "exp-memo-tp2",
            0,
            None,
            Some(2),
            true,
            &file_ranges,
        )
        .unwrap();
        let cov_before = COVERAGE_MARKER_DECODES.with(|c| c.get());
        let mut marked_cache = SessionEntryCache::default();
        for (name, size) in &files {
            let reply = have(
                &node.agent,
                &mut pinned,
                &mut downloads,
                &mut marked_cache,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/{name}"),
                    "size": size,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
            assert_eq!(reply, vec![1], "marked warm HAVE must hit for {name}");
        }
        let cov_after = COVERAGE_MARKER_DECODES.with(|c| c.get());
        assert_eq!(
            cov_after - cov_before,
            1,
            "multi-file warm HAVE sweep must run coverage marker decode once per session, not once per file"
        );
        assert_eq!(
            marked_cache.marker_decodes, 1,
            "multi-file warm HAVE sweep must decode .flare-verified.json index once, not once per file"
        );
        // Replacing the marker file on disk invalidates the cached stat and triggers one reload.
        std::thread::sleep(std::time::Duration::from_millis(15));
        crate::distribution::write_verified_marker_for(
            entry.directory(),
            envelope,
            "exp-memo-tp2",
            0,
            None,
            Some(2),
            true,
            &file_ranges,
        )
        .unwrap();
        let reply = have(
            &node.agent,
            &mut pinned,
            &mut downloads,
            &mut marked_cache,
            &json!({
                "kind": "core",
                "name": format!("{dir}/{}", files[0].0),
                "size": files[0].1,
                "envelope_digest": envelope,
                "tensor_parallel": 2,
            }),
        )
        .unwrap();
        assert_eq!(reply, vec![1]);
        assert_eq!(
            marked_cache.marker_decodes, 2,
            "replacing .flare-verified.json must invalidate the cached marker index"
        );
    }

    #[test]
    fn canonical_disqualification_does_not_poison_on_publisher_mismatch_and_recovers_after_reinstall()
    {
        use std::os::unix::fs::PermissionsExt;

        let node = real_agent_harness(48);
        pair_accept_first(&node);
        let (src_primary, publisher, envelope, files) = build_signed_payload_core(
            node.temp.path(),
            "tombstone-tp2",
            &[2],
            0x62,
            18,
            Some("exp-tombstone"),
        );
        let install = |version: &str| {
            let root = node.agent.core_root().unwrap();
            let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
            let selections = crate::core_cache::select_deployments(
                &meta,
                std::slice::from_ref(&publisher),
                &[2],
            )
            .unwrap();
            let source = flare_helios::core::cache::CoreSource::open(
                &src_primary,
                std::slice::from_ref(&publisher),
                selections[0],
            )
            .unwrap();
            let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
            root.install_core(source, &model_key, version).unwrap()
        };

        let version = "sm120-tp2-reinstall";
        let entry = install(version);
        let dir = format!("exp-tombstone-{}", files[0].1);
        let transfer_files: Vec<Value> = files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let make_grant = |id: &str| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: id.into(),
                    name: id.into(),
                    core: Core {
                        export: "exp-tombstone".into(),
                        length: files[0].1,
                        files: files.iter().map(|(n, _)| n.clone()).collect(),
                        source: None,
                        envelope_digest: envelope,
                        tensor_parallel: Some(2),
                        deployment_id: None,
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: false,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        // 1. Mismatched publisher rejects TRANSFER without poisoning the healthy canonical entry.
        let mut bad_publisher = publisher.clone();
        bad_publisher.public_key[0] ^= 0xFF;
        let mut session = connect(&node, &node.controller);
        let err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("wrong-pub"),
                    "publisher": bad_publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err();
        assert!(
            !err.to_string().contains("disqualified"),
            "publisher mismatch must not disqualify a healthy canonical entry, got: {err}"
        );
        assert!(
            node.agent.unusable_canonical.lock().unwrap().is_empty(),
            "publisher mismatch must leave unusable_canonical empty"
        );

        // Immediately verify a valid publisher still hits HAVE and reuses the canonical entry.
        let mut session = connect(&node, &node.controller);
        assert_eq!(
            session
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/{}", files[0].0),
                        "size": files[0].1,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                    }),
                )
                .unwrap(),
            vec![1],
            "healthy canonical entry must still hit HAVE after a mismatched-publisher rejection"
        );

        // 2. Corrupt the entry on disk -> TRANSFER disqualifies this on-disk identity -> HAVE misses.
        let weight_path = entry.directory().join("weights/tp2/rank-0.safetensors");
        fs::set_permissions(entry.directory().join("weights/tp2"), fs::Permissions::from_mode(0o755))
            .unwrap();
        let mut bytes = fs::read(&weight_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        // Replace the entry file with a corrupted copy without mutating the shared blobs/ inode.
        fs::remove_file(&weight_path).unwrap();
        fs::write(&weight_path, &bytes).unwrap();
        let err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("corrupt-pub"),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("disqualified"),
            "corrupted payload must disqualify the entry, got: {err}"
        );
        let mut session = connect(&node, &node.controller);
        assert_eq!(
            session
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/{}", files[0].0),
                        "size": files[0].1,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                    }),
                )
                .unwrap(),
            vec![0],
            "corrupted entry must miss HAVE while its on-disk identity is unchanged"
        );

        // 3. Delete and reinstall a clean copy at the EXACT same (model, version) without
        // restarting the agent -> agent automatically recovers and reuses it.
        let model_key = entry.model().to_owned();
        drop(entry);
        let root = node.agent.core_root().unwrap();
        root.remove(&model_key, version, true).unwrap();
        let reinstalled = install(version);

        let mut session = connect(&node, &node.controller);
        assert_eq!(
            session
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/{}", files[0].0),
                        "size": files[0].1,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                    }),
                )
                .unwrap(),
            vec![1],
            "reinstalled entry at the same (model, version) must recover automatically on HAVE"
        );
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("reinstalled-ok"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["received"], 0);
        assert_eq!(reply["verified"], true);

        // 4. Even after `orbit:<dir>` is bound on the warm entry, a mismatched publisher profile
        // must still be rejected on TRANSFER.
        let mut session = connect(&node, &node.controller);
        let warm_bad_err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("warm-wrong-pub"),
                    "publisher": bad_publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err();
        assert!(
            warm_bad_err.to_string().contains("rejected by publisher profile"),
            "warm orbit ref must still reject mismatched publisher profile, got: {warm_bad_err}"
        );

        // 5. Replacing the warm entry's primary on disk with another valid signed primary of the
        // same length (different signed envelope) must NOT return Ok(received: 0, verified: false);
        // it must fail authentication and disqualify the tampered warm entry.
        let (other_primary, _, other_envelope, _) = build_signed_payload_core(
            node.temp.path(),
            "tombstone-tp2-other",
            &[2],
            0x63,
            19,
            Some("exp-tombstone"),
        );
        assert_ne!(other_envelope, envelope);
        let warm_primary = reinstalled.directory().join("model.safetensors");
        let orig_len = fs::metadata(&warm_primary).unwrap().len();
        let other_len = fs::metadata(&other_primary).unwrap().len();
        assert_eq!(orig_len, other_len, "replacement primary must match size");
        fs::set_permissions(&warm_primary, fs::Permissions::from_mode(0o644)).unwrap();
        fs::copy(&other_primary, &warm_primary).unwrap();
        let mut session = connect(&node, &node.controller);
        let swapped_err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("warm-swapped-primary"),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err();
        assert!(
            swapped_err.to_string().contains("disqualified"),
            "swapped warm primary must be rejected and disqualified, got: {swapped_err}"
        );
        // After disqualification, HAVE on a fresh session must miss the tampered entry.
        let mut session = connect(&node, &node.controller);
        let have_after = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": orig_len,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
        assert_eq!(
            have_after,
            vec![0],
            "disqualified warm entry with swapped primary must miss HAVE"
        );

        // 6. Replacing a published payload entry's primary with same-length non-payload bytes
        // must ALSO fail authentication and disqualify even when the incoming grant omits
        // `envelope_digest` (`[0u8; 32]`), because trusted publication metadata records the digest.
        let non_payload = vec![0x5Au8; orig_len as usize];
        fs::write(&warm_primary, &non_payload).unwrap();
        let mut no_env_grant_obj = Grant {
            group: "warm-no-env-non-payload".into(),
            name: "warm-no-env-non-payload".into(),
            core: Core {
                export: "exp-tombstone".into(),
                length: files[0].1,
                files: files.iter().map(|(n, _)| n.clone()).collect(),
                source: None,
                envelope_digest: [0u8; 32],
                tensor_parallel: None,
                deployment_id: None,
            },
            members: vec![Member {
                rank: 0,
                name: node.agent.name.clone(),
                public_key: node.agent.key.public().to_hex(),
                address: node.address.clone(),
                gpus: vec![],
                rank_bytes: None,
            }],
            rendezvous: String::new(),
            serving: vec![],
            rank_zero: vec![],
            roce_ring: false,
            transfer_fabric: None,
            single_host: false,
            roce_chain: false,
            roce_hairpin: false,
            spec_digest: None,
            issued: now(),
            expires: now() + 60,
        };
        no_env_grant_obj.core.envelope_digest = [0u8; 32];
        let no_env_grant = Signed::sign(&node.controller, &no_env_grant_obj).unwrap();
        let mut session = connect(&node, &node.controller);
        let non_payload_err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": no_env_grant,
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err();
        assert!(
            non_payload_err.to_string().contains("disqualified"),
            "non-payload replacement of published payload primary must fail auth even without grant envelope_digest, got: {non_payload_err}"
        );
        // Non-ASCII 64-byte string in `.flare-verified.json` must fail closed without panicking.
        assert!(decode_ascii_hex_32(&"é".repeat(32)).is_none());
    }

    #[test]
    fn transfer_rechecks_cached_have_misses_for_concurrent_publication() {
        let node = real_agent_harness(52);
        pair_accept_first(&node);
        let (src_primary, publisher, envelope, files) = build_signed_payload_core(
            node.temp.path(),
            "concurrent-pub-tp2",
            &[2],
            0x71,
            22,
            Some("exp-concurrent-pub"),
        );
        let dir = format!("exp-concurrent-pub-{}", files[0].1);
        let transfer_files: Vec<Value> = files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();

        // 1. Session A probes HAVE on a cold cache, memoizing a miss in its SessionEntryCache.
        let mut session = connect(&node, &node.controller);
        let cold_have = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": files[0].1,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                }),
            )
            .unwrap();
        assert_eq!(cold_have, vec![0]);

        // 2. Concurrently, another session publishes the canonical entry into core_cache.
        let root = node.agent.core_root().unwrap();
        let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
        let selections =
            crate::core_cache::select_deployments(&meta, std::slice::from_ref(&publisher), &[2])
                .unwrap();
        let source = flare_helios::core::cache::CoreSource::open(
            &src_primary,
            std::slice::from_ref(&publisher),
            selections[0],
        )
        .unwrap();
        let model_key = flare_helios::core::cache::model_key("owner/orbit-test").unwrap();
        let _installed = root
            .install_core(source, &model_key, "sm120-tp2-concurrent")
            .unwrap();

        // 3. Session A now sends TRANSFER: clear_misses_for must discover the concurrently
        // published canonical entry in place without creating a duplicate suffixed version.
        let grant = Signed::sign(
            &node.controller,
            &Grant {
                group: "concurrent-pub-group".into(),
                name: "concurrent-pub".into(),
                core: Core {
                    export: "exp-concurrent-pub".into(),
                    length: files[0].1,
                    files: files.iter().map(|(n, _)| n.clone()).collect(),
                    source: None,
                    envelope_digest: envelope,
                    tensor_parallel: Some(2),
                    deployment_id: None,
                },
                members: vec![Member {
                    rank: 0,
                    name: node.agent.name.clone(),
                    public_key: node.agent.key.public().to_hex(),
                    address: node.address.clone(),
                    gpus: vec![],
                    rank_bytes: None,
                }],
                rendezvous: String::new(),
                serving: vec![],
                rank_zero: vec![],
                roce_ring: false,
                transfer_fabric: None,
                single_host: false,
                roce_chain: false,
                roce_hairpin: false,
                spec_digest: None,
                issued: now(),
                expires: now() + 60,
            },
        )
        .unwrap();
        let reply: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": grant,
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply["received"], 0);
        assert_eq!(reply["verified"], true);
        assert_eq!(
            root.versions(&model_key).unwrap(),
            vec!["sm120-tp2-concurrent".to_owned()],
            "TRANSFER must reuse concurrently published canonical entry without duplicating it"
        );
    }

    #[test]
    fn same_tp_distinct_deployment_id_does_not_alias_in_have_or_transfer() {
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let node = real_agent_harness(53);
        pair_accept_first(&node);

        let core_dir = node.temp.path().join("dual-tp2-same-tp");
        fs::create_dir_all(&core_dir).unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[39u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "OrbitTest".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let graph = node.temp.path().join("dual-graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();
        let make_dep = |dep_id: &str, fill: u8| {
            let ranks = (0..2u32)
                .map(|rank| {
                    let mut weights = vec![fill; 4096];
                    weights[0] = rank as u8;
                    let id = PayloadId::of(&weights);
                    let raw = node.temp.path().join(format!("{dep_id}-w-{rank}.bin"));
                    fs::write(&raw, &weights).unwrap();
                    publish::PublishRank {
                        body: wire::RankBody {
                            rank,
                            deployment_id: dep_id.into(),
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
                            relative: format!("weights/{dep_id}/rank-{rank}.safetensors"),
                            source: container::Slice::new(
                                Arc::new(File::open(&raw).unwrap()),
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
                            path: graph.clone(),
                            nbytes: 11,
                        }],
                    }
                })
                .collect();
            publish::PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: dep_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 2,
                    cluster: Some(flare_helios::runtime_core::wire::Cluster {
                        world: 2,
                        export_id: "exp-same-tp".into(),
                    }),
                    contract: Some(flare_helios::runtime_core::wire::ServingContract {
                        model_id: "owner/same-tp".into(),
                        identity: format!("same-tp-{dep_id}"),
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
                    }),
                    ..Default::default()
                },
                ranks,
                payloads: vec![],
            }
        };
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/same-tp".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "local-development".into(),
                    official_source: "local-development".into(),
                    development: true,
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![
                make_dep("sm120-tp2-a", 0x31),
                make_dep("sm120-tp2-b", 0x32),
            ],
            core_id: [0x75; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let src_primary = core_dir.join("model.safetensors");
        let meta = flare_helios::core::reader::Metadata::open(&src_primary).unwrap();
        let envelope = flare_helios::core::protection::sha256(&meta.envelope);

        // Install ONLY deployment `sm120-tp2-a` (deployment index 0) into core_cache.
        let root = node.agent.core_root().unwrap();
        let source_a = flare_helios::core::cache::CoreSource::open(
            &src_primary,
            std::slice::from_ref(&publisher),
            flare_helios::core::protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let model_key = flare_helios::core::cache::model_key("owner/same-tp").unwrap();
        let entry_a = root
            .install_core(source_a, &model_key, "sm120-tp2-a-only")
            .unwrap();
        let installed_len = fs::metadata(entry_a.directory().join("model.safetensors"))
            .unwrap()
            .len();
        let dir = format!("exp-same-tp-{installed_len}");

        let mut session = connect(&node, &node.controller);
        let hit_a = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": installed_len,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                    "deployment_id": "sm120-tp2-a",
                }),
            )
            .unwrap();
        assert_eq!(hit_a, vec![1], "ready deployment sm120-tp2-a must hit HAVE");

        let miss_b = session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": installed_len,
                    "envelope_digest": envelope,
                    "tensor_parallel": 2,
                    "deployment_id": "sm120-tp2-b",
                }),
            )
            .unwrap();
        assert_eq!(
            miss_b,
            vec![0],
            "unready deployment sm120-tp2-b with same TP must not alias ready sm120-tp2-a"
        );

        let make_dep_grant = |group: &str, dep_id: &str| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: group.into(),
                    name: group.into(),
                    core: Core {
                        export: "exp-same-tp".into(),
                        length: installed_len,
                        files: vec!["model.safetensors".into()],
                        source: None,
                        envelope_digest: envelope,
                        tensor_parallel: Some(2),
                        deployment_id: Some(dep_id.into()),
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: false,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        // TRANSFER for unready `sm120-tp2-b` (self-source with no staged upload) must NOT alias
        // onto `sm120-tp2-a` and must fail on the missing staged file without poisoning A.
        let transfer_b_err = session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_dep_grant("same-tp-b-group", "sm120-tp2-b"),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": [{"name": "model.safetensors", "size": installed_len, "ranges": [[0, installed_len]]}],
                }),
            )
            .unwrap_err();
        assert!(
            transfer_b_err
                .to_string()
                .contains("staged file model.safetensors is missing before verification"),
            "TRANSFER for unready sm120-tp2-b must miss canonical reuse and fail on unstaged copy, got: {transfer_b_err}"
        );

        // An otherwise-equivalent TRANSFER for ready `sm120-tp2-a` succeeds cleanly via canonical
        // reuse, proving A remained healthy and only deployment selection distinguished B from A.
        let mut session_a = connect(&node, &node.controller);
        let reply_a: Value = serde_json::from_slice(
            &session_a
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_dep_grant("same-tp-a-group", "sm120-tp2-a"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": [{"name": "model.safetensors", "size": installed_len, "ranges": [[0, installed_len]]}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(reply_a["received"], 0);
        assert_eq!(reply_a["verified"], true);
    }

    #[test]
    fn warm_transfer_authenticates_signed_legacy_core_and_handles_mismatch_and_tamper() {
        use flare_helios::runtime_core::wire as rt_wire;
        use prost::Message as _;
        use ring::signature::{Ed25519KeyPair, KeyPair};
        use std::os::unix::fs::PermissionsExt;

        fn encode_fields(values: &[&[u8]]) -> Vec<u8> {
            let mut out = Vec::new();
            for value in values {
                out.extend_from_slice(&(value.len() as u64).to_le_bytes());
                out.extend_from_slice(value);
            }
            out
        }

        fn sha256_vec(bytes: &[u8]) -> Vec<u8> {
            ring::digest::digest(&ring::digest::SHA256, bytes)
                .as_ref()
                .to_vec()
        }

        let node = real_agent_harness(54);
        pair_accept_first(&node);

        // Build a real signed legacy ("flare") primary core file.
        let key = Ed25519KeyPair::from_seed_unchecked(&[71u8; 32]).unwrap();
        let publisher = Publisher {
            name: "Legacy orbit test publisher".into(),
            namespace: "flare-legacy-tests".into(),
            public_key: key.public_key().as_ref().try_into().unwrap(),
            development: false,
        };
        let core_id = vec![0x42u8; 32];
        let signer = sha256_vec(&publisher.public_key);
        let supporting = vec![0x33u8; 64];
        let supporting_hash = sha256_vec(&supporting);
        let support_hex: String = supporting_hash.iter().map(|b| format!("{b:02x}")).collect();
        let support_body = rt_wire::ResourceCatalog {
            resources: vec![rt_wire::ProtectedResource {
                offset: 0,
                stored_bytes: supporting.len() as u64,
                plain_bytes: supporting.len() as u64,
                sha256: vec![supporting_hash],
            }],
        }
        .encode_to_vec();
        let data = rt_wire::StoredData {
            sha256: sha256_vec(&[]),
            ..Default::default()
        };
        let data_body = data.encode_to_vec();
        let metadata = rt_wire::PublisherMetadata {
            index: Some(rt_wire::ModelIndex {
                version: 4,
                assets: vec![rt_wire::Asset {
                    name: "fixture.text".into(),
                    payload: Some(rt_wire::Span {
                        offset: 0,
                        nbytes: supporting.len() as u64,
                        filename: String::new(),
                    }),
                    sha256: support_hex,
                }],
                contract: Some(rt_wire::ServingContract {
                    model_id: "owner/legacy-warm".into(),
                    model_contract: Some(rt_wire::ModelContract::default()),
                    ..Default::default()
                }),
                frontend: Some(rt_wire::FrontendSettings::default()),
                sampling_defaults: Some(rt_wire::DefaultSamplingParameters::default()),
                ..Default::default()
            }),
            namespace: publisher.namespace.clone(),
            official_source: "https://huggingface.co/flare-legacy-tests/legacy-warm".into(),
            ranks: 1,
            group_hashes: vec![sha256_vec(&support_body), sha256_vec(&data_body)],
            ..Default::default()
        };
        let rank_body = rt_wire::RankProtection {
            bundle: Some(rt_wire::BundleIndex::default()),
            data: Some(data),
            ..Default::default()
        }
        .encode_to_vec();
        let mut envelope = rt_wire::ProtectedIndex {
            version: 4,
            core_id: core_id.clone(),
            signer: signer.clone(),
            groups: vec![
                (1u32, metadata.encode_to_vec()),
                (2u32, support_body),
                (3u32, data_body),
            ]
            .into_iter()
            .map(|(kind, body)| rt_wire::SignedGroup {
                kind,
                body,
                signature: Vec::new(),
            })
            .collect(),
            ranks: vec![rt_wire::SignedGroup {
                kind: 4,
                body: rank_body,
                signature: Vec::new(),
            }],
        };
        for group in envelope.groups.iter_mut().chain(&mut envelope.ranks) {
            let msg = encode_fields(&[
                b"flare-package-signature-v4",
                &4u32.to_le_bytes(),
                &core_id,
                &signer,
                &group.kind.to_le_bytes(),
                &group.body,
            ]);
            group.signature = key.sign(&msg).as_ref().to_vec();
        }
        let envelope_bytes = envelope.encode_to_vec();
        let envelope_digest: [u8; 32] = sha256_vec(&envelope_bytes).try_into().unwrap();
        let mut header = serde_json::to_vec(&json!({
            "__metadata__": {"format": "flare"},
            "flare.payload": {"dtype": "U8", "shape": [supporting.len()], "data_offsets": [0, supporting.len()]},
            "flare.metadata": {"dtype": "U8", "shape": [envelope_bytes.len()], "data_offsets": [supporting.len(), supporting.len() + envelope_bytes.len()]},
        }))
        .unwrap();
        header.resize(4088, b' ');
        let mut legacy_bytes = Vec::new();
        legacy_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        legacy_bytes.extend_from_slice(&header);
        legacy_bytes.extend_from_slice(&supporting);
        legacy_bytes.extend_from_slice(&envelope_bytes);
        let primary_len = legacy_bytes.len() as u64;
        let dir = format!("exp-legacy-{primary_len}");
        let transfer_files = vec![json!({
            "name": "model.safetensors",
            "size": primary_len,
            "ranges": [[0, primary_len]],
        })];
        let make_grant = |id: &str| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: id.into(),
                    name: id.into(),
                    core: Core {
                        export: "exp-legacy".into(),
                        length: primary_len,
                        files: vec!["model.safetensors".into()],
                        source: None,
                        envelope_digest,
                        tensor_parallel: None,
                        deployment_id: None,
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: true,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        // 1. Cold PUT + TRANSFER verifies and publishes the signed legacy core.
        let mut session = connect(&node, &node.controller);
        put(
            &mut session,
            "core",
            &format!("{dir}/model.safetensors"),
            &legacy_bytes,
            None,
        );
        let cold: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("legacy-cold"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold["received"], 0);
        assert_eq!(cold["verified"], true);

        let entry = node
            .agent
            .resolve_orbit_entry_matching(&dir, Some(envelope_digest))
            .unwrap()
            .expect("published legacy orbit entry");
        let versions_before = fs::read_dir(entry.directory().parent().unwrap())
            .unwrap()
            .count();

        // 2. Warm HAVE + TRANSFER must authenticate the signed legacy primary and reuse it
        // without disqualifying or duplicating the entry.
        let mut warm_session = connect(&node, &node.controller);
        let have_reply = warm_session
            .request(
                frame::HAVE,
                &json!({
                    "kind": "core",
                    "name": format!("{dir}/model.safetensors"),
                    "size": primary_len,
                    "envelope_digest": envelope_digest,
                }),
            )
            .unwrap();
        assert_eq!(have_reply, vec![1]);
        let warm: Value = serde_json::from_slice(
            &warm_session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("legacy-warm"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(warm["received"], 0);
        assert_eq!(warm["verified"], false);
        assert!(node.agent.unusable_canonical.lock().unwrap().is_empty());
        assert_eq!(
            fs::read_dir(entry.directory().parent().unwrap()).unwrap().count(),
            versions_before,
            "warm legacy reuse must not duplicate versions"
        );

        // 3. Mismatched publisher (wrong key and wrong namespace) rejects without disqualifying.
        let mut wrong_key = publisher.clone();
        wrong_key.public_key[0] ^= 0xFF;
        let mut wrong_ns = publisher.clone();
        wrong_ns.namespace = "other-namespace".into();
        for bad_pub in [wrong_key, wrong_ns] {
            let mut bad_session = connect(&node, &node.controller);
            let err = bad_session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("legacy-bad-pub"),
                        "publisher": bad_pub,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("rejected by publisher profile") && !err.contains("disqualified"),
                "mismatched publisher must reject without disqualifying, got: {err}"
            );
        }
        assert!(node.agent.unusable_canonical.lock().unwrap().is_empty());

        // Follow-up valid warm TRANSFER still reuses the healthy legacy entry.
        let mut retry_ok = connect(&node, &node.controller);
        let warm_after: Value = serde_json::from_slice(
            &retry_ok
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("legacy-warm-2"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(warm_after["received"], 0);
        assert_eq!(warm_after["verified"], false);

        // 4. Tampering the cached legacy primary fails warm authentication and disqualifies it.
        let cached_primary = entry.directory().join("model.safetensors");
        fs::set_permissions(&cached_primary, fs::Permissions::from_mode(0o644)).unwrap();
        let mut corrupted = fs::read(&cached_primary).unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        fs::write(&cached_primary, &corrupted).unwrap();
        let mut tamper_session = connect(&node, &node.controller);
        let tamper_err = tamper_session
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("legacy-tampered"),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(
            tamper_err.contains("disqualified"),
            "tampered legacy primary must be disqualified, got: {tamper_err}"
        );
        assert!(!node.agent.unusable_canonical.lock().unwrap().is_empty());
    }

    #[test]
    fn packed_peer_rank_slice_never_satisfies_other_same_tp_deployment() {
        use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
        use ring::signature::{Ed25519KeyPair, KeyPair};
        use std::io::{Read, Seek, SeekFrom};

        let node = real_agent_harness(55);
        pair_accept_first(&node);

        // Build a 2-deployment same-TP2 core sharing export ID with distinct rank-1 weights.
        let core_dir = node.temp.path().join("packed-same-tp-src");
        fs::create_dir_all(&core_dir).unwrap();
        let key = Ed25519KeyPair::from_seed_unchecked(&[41u8; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "OrbitTest".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let graph = node.temp.path().join("packed-dual-graph.bin");
        fs::write(&graph, b"graph-bytes").unwrap();
        let make_dep = |dep_id: &str, fill: u8| {
            let ranks = (0..2u32)
                .map(|rank| {
                    let mut weights = vec![fill; 4096];
                    weights[0] = rank as u8;
                    let id = PayloadId::of(&weights);
                    let raw = node.temp.path().join(format!("{dep_id}-w-{rank}.bin"));
                    fs::write(&raw, &weights).unwrap();
                    publish::PublishRank {
                        body: wire::RankBody {
                            rank,
                            deployment_id: dep_id.into(),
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
                            relative: format!("weights/{dep_id}/rank-{rank}.safetensors"),
                            source: container::Slice::new(
                                Arc::new(File::open(&raw).unwrap()),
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
                            path: graph.clone(),
                            nbytes: 11,
                        }],
                    }
                })
                .collect();
            publish::PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: dep_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 2,
                    cluster: Some(flare_helios::runtime_core::wire::Cluster {
                        world: 2,
                        export_id: "exp-packed-same-tp".into(),
                    }),
                    contract: Some(flare_helios::runtime_core::wire::ServingContract {
                        model_id: "owner/packed-same-tp".into(),
                        identity: format!("packed-same-tp-{dep_id}"),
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
                    }),
                    ..Default::default()
                },
                ranks,
                payloads: vec![],
            }
        };
        let request = publish::PublishRequest {
            core: wire::CoreBody {
                model_identity: "owner/packed-same-tp".into(),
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
            deployments: vec![make_dep("sm120-tp2-a", 0x31), make_dep("sm120-tp2-b", 0x52)],
            core_id: [0x71u8; 32],
            public_key,
            accepted: "local-development".into(),
            no_weights: false,
        };
        publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
        let src_primary = core_dir.join("model.safetensors");
        // Pack the 2-deployment same-TP2 core into a single packed primary container.
        let packed_primary = node.temp.path().join("packed-same-tp.safetensors");
        flare_helios::core::conversion::pack(src_primary.parent().unwrap(), &packed_primary)
            .unwrap();
        let packed_meta = flare_helios::core::reader::Metadata::open(&packed_primary).unwrap();
        let envelope = flare_helios::core::protection::sha256(&packed_meta.envelope);
        let packed_len = fs::metadata(&packed_primary).unwrap().len();
        let dir = format!("exp-packed-same-tp-{packed_len}-rank1");

        // Compute exact rank-1 packed ranges for deployment A and deployment B.
        let rank1_ranges = |dep_id: &str| -> Vec<(u64, u64)> {
            let verified = flare_helios::runtime_core::VerifiedCore::open_deployment_id(
                &packed_primary,
                std::slice::from_ref(&publisher),
                dep_id,
                None,
            )
            .unwrap();
            let authorized = verified.authorize(&publisher.namespace, true).unwrap();
            let files = flare_helios::runtime_core::rank_ranges(&authorized, 1).unwrap();
            assert_eq!(files.len(), 1, "packed core must have primary only");
            files[0].ranges.clone()
        };
        let ranges_a = rank1_ranges("sm120-tp2-a");
        let ranges_b = rank1_ranges("sm120-tp2-b");
        assert_ne!(
            ranges_a, ranges_b,
            "A and B must carry distinct rank-1 ranges"
        );

        let packed_bytes = fs::read(&packed_primary).unwrap();
        let make_rank1_grant = |group: &str, dep_id: &str| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: group.into(),
                    name: group.into(),
                    core: Core {
                        export: "exp-packed-same-tp".into(),
                        length: packed_len,
                        files: vec!["model.safetensors".into()],
                        source: None,
                        envelope_digest: envelope,
                        tensor_parallel: Some(2),
                        deployment_id: Some(dep_id.into()),
                    },
                    members: vec![
                        Member {
                            rank: 0,
                            name: "zero".into(),
                            public_key: Key::from_seed(&[99u8; 32]).unwrap().public().to_hex(),
                            address: "127.0.0.1:1".into(),
                            gpus: vec![],
                            rank_bytes: None,
                        },
                        Member {
                            rank: 1,
                            name: node.agent.name.clone(),
                            public_key: node.agent.key.public().to_hex(),
                            address: node.address.clone(),
                            gpus: vec![],
                            rank_bytes: None,
                        },
                    ],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: false,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        // 1. Stage rank 1 for deployment A (leaving B's rank-1 weights as sparse holes).
        let mut session = connect(&node, &node.controller);
        put(
            &mut session,
            "core",
            &format!("{dir}/model.safetensors"),
            &packed_bytes,
            Some(&ranges_a),
        );
        let cold_a: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_rank1_grant("packed-a-cold", "sm120-tp2-a"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": [{"name": "model.safetensors", "size": packed_len, "ranges": ranges_a}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold_a["verified"], true);

        // Warm HAVE + TRANSFER for deployment A hit cleanly.
        let mut warm_a_sess = connect(&node, &node.controller);
        assert_eq!(
            warm_a_sess
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": packed_len,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                        "deployment_id": "sm120-tp2-a",
                    }),
                )
                .unwrap(),
            vec![1]
        );
        let warm_a: Value = serde_json::from_slice(
            &warm_a_sess
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_rank1_grant("packed-a-warm", "sm120-tp2-a"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": [{"name": "model.safetensors", "size": packed_len, "ranges": ranges_a}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(warm_a["received"], 0);
        assert_eq!(warm_a["verified"], false);

        // 2. Request for deployment B on the SAME peer must miss HAVE and warm TRANSFER
        let mut miss_b_sess = connect(&node, &node.controller);
        assert_eq!(
            miss_b_sess
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": packed_len,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                        "deployment_id": "sm120-tp2-b",
                    }),
                )
                .unwrap(),
            vec![0],
            "packed peer rank-1 slice for deployment A must miss HAVE for deployment B"
        );
        let warm_b_err = miss_b_sess
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_rank1_grant("packed-b-miss", "sm120-tp2-b"),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": [{"name": "model.safetensors", "size": packed_len, "ranges": ranges_b}],
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(
            warm_b_err.contains("staged file model.safetensors is missing before verification"),
            "warm TRANSFER for deployment B must not reuse A's sparse packed slice, got: {warm_b_err}"
        );

        // 3. Stage B's actual packed rank-1 ranges; verify B succeeds AND actually obtains B's bytes.
        let mut stage_b_sess = connect(&node, &node.controller);
        put(
            &mut stage_b_sess,
            "core",
            &format!("{dir}/model.safetensors"),
            &packed_bytes,
            Some(&ranges_b),
        );
        let cold_b: Value = serde_json::from_slice(
            &stage_b_sess
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_rank1_grant("packed-b-cold", "sm120-tp2-b"),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": [{"name": "model.safetensors", "size": packed_len, "ranges": ranges_b}],
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold_b["verified"], true);

        let entry_b = node
            .agent
            .resolve_orbit_entry_matching(&dir, Some(envelope))
            .unwrap()
            .expect("published packed rank-1 entry for deployment B");
        let entry_b_primary = entry_b.directory().join("model.safetensors");
        let verified_b = flare_helios::runtime_core::VerifiedCore::open_deployment_id(
            &entry_b_primary,
            std::slice::from_ref(&publisher),
            "sm120-tp2-b",
            Some(1),
        )
        .unwrap();
        verified_b
            .verify_stored_data()
            .expect("published entry for deployment B must contain B's real verified bytes");
        // Directly compare B's transferred byte spans against the source packed file.
        let mut src_f = fs::File::open(&packed_primary).unwrap();
        let mut dst_f = fs::File::open(&entry_b_primary).unwrap();
        for &(off, len) in &ranges_b {
            let mut want = vec![0u8; len as usize];
            let mut got = vec![0u8; len as usize];
            src_f.seek(SeekFrom::Start(off)).unwrap();
            src_f.read_exact(&mut want).unwrap();
            dst_f.seek(SeekFrom::Start(off)).unwrap();
            dst_f.read_exact(&mut got).unwrap();
            assert_eq!(
                got,
                want,
                "range [{off}, {}) must hold B's exact bytes",
                off + len
            );
        }

        // 4. A v2 marker with matching deployment/rank but missing `ranges` must fail closed on
        //    HAVE so the controller cannot skip uploading missing ranges.
        let marker_path = entry_b.directory().join(".flare-verified.json");
        let good_b_marker = fs::read(&marker_path).unwrap();
        let mut marker_doc: Value = serde_json::from_slice(&good_b_marker).unwrap();
        for file in marker_doc["files"].as_array_mut().unwrap() {
            file.as_object_mut().unwrap().remove("ranges");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        fs::write(&marker_path, serde_json::to_vec(&marker_doc).unwrap()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
        }
        let mut no_ranges_have = connect(&node, &node.controller);
        assert_eq!(
            no_ranges_have
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": packed_len,
                        "envelope_digest": envelope,
                        "tensor_parallel": 2,
                        "deployment_id": "sm120-tp2-b",
                    }),
                )
                .unwrap(),
            vec![0],
            "HAVE must reject a v2 marker lacking per-file range coverage evidence"
        );

        // 5. Restore the valid marker, then verify unconstrained HAVE (omitting both
        //    deployment_id and tensor_parallel) and envelope-less HAVE over a corrupt marker
        //    both fail closed.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        fs::write(&marker_path, &good_b_marker).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
        }
        let mut unconstrained_have = connect(&node, &node.controller);
        assert_eq!(
            unconstrained_have
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": packed_len,
                        "envelope_digest": envelope,
                    }),
                )
                .unwrap(),
            vec![0],
            "unconstrained HAVE must reject a non-complete sparse rank slice"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        fs::write(&marker_path, b"{corrupt json").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
        }
        let mut envless_corrupt_have = connect(&node, &node.controller);
        assert_eq!(
            envless_corrupt_have
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": packed_len,
                        "tensor_parallel": 2,
                        "deployment_id": "sm120-tp2-b",
                    }),
                )
                .unwrap(),
            vec![0],
            "envelope-less HAVE must fail closed on a corrupt marker"
        );
    }

    #[test]
    fn marker_only_repair_clears_disqualification_on_same_agent() {
        use std::os::unix::fs::PermissionsExt;

        let node = real_agent_harness(56);
        pair_accept_first(&node);
        let (src_primary, publisher, envelope, files) = build_signed_payload_core(
            node.temp.path(),
            "marker-repair",
            &[1],
            0x73,
            25,
            Some("exp-marker-repair"),
        );
        let primary_len = files[0].1;
        let dir = format!("exp-marker-repair-{primary_len}");
        let transfer_files: Vec<Value> = files
            .iter()
            .map(|(n, s)| json!({"name": n, "size": s, "ranges": [[0, s]]}))
            .collect();
        let make_grant = |id: &str, env: [u8; 32]| {
            Signed::sign(
                &node.controller,
                &Grant {
                    group: id.into(),
                    name: id.into(),
                    core: Core {
                        export: "exp-marker-repair".into(),
                        length: primary_len,
                        files: files.iter().map(|(n, _)| n.clone()).collect(),
                        source: None,
                        envelope_digest: env,
                        tensor_parallel: Some(1),
                        deployment_id: None,
                    },
                    members: vec![Member {
                        rank: 0,
                        name: node.agent.name.clone(),
                        public_key: node.agent.key.public().to_hex(),
                        address: node.address.clone(),
                        gpus: vec![],
                        rank_bytes: None,
                    }],
                    rendezvous: String::new(),
                    serving: vec![],
                    rank_zero: vec![],
                    roce_ring: false,
                    transfer_fabric: None,
                    single_host: true,
                    roce_chain: false,
                    roce_hairpin: false,
                    spec_digest: None,
                    issued: now(),
                    expires: now() + 60,
                },
            )
            .unwrap()
        };

        // 1. Cold publish the real payload core.
        let mut session = connect(&node, &node.controller);
        for (rel, _) in &files {
            let bytes = fs::read(src_primary.parent().unwrap().join(rel)).unwrap();
            put(&mut session, "core", &format!("{dir}/{rel}"), &bytes, None);
        }
        let cold: Value = serde_json::from_slice(
            &session
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("repair-cold", envelope),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cold["verified"], true);

        let entry = node
            .agent
            .resolve_orbit_entry_matching(&dir, Some(envelope))
            .unwrap()
            .expect("published entry");
        let marker_path = entry.directory().join(".flare-verified.json");
        let good_marker = fs::read(&marker_path).unwrap();

        // 2. Corrupt ONLY `.flare-verified.json` -> envelope-less TRANSFER disqualifies entry.
        fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&marker_path, b"{not valid json").unwrap();
        let mut bad_sess = connect(&node, &node.controller);
        let err = bad_sess
            .request(
                frame::TRANSFER,
                &json!({
                    "grant": make_grant("repair-bad-json", [0u8; 32]),
                    "publisher": publisher,
                    "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                    "directory": dir,
                    "files": transfer_files,
                }),
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("disqualified"),
            "expected disqualification, got: {err}"
        );
        assert!(node.agent.is_entry_disqualified(&entry));

        // 3. Repair ONLY `.flare-verified.json` on disk -> SAME running agent clears tombstone
        //    and reuses the healthy entry on warm HAVE + TRANSFER!
        fs::write(&marker_path, &good_marker).unwrap();
        fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
        assert!(
            !node.agent.is_entry_disqualified(&entry),
            "repairing .flare-verified.json must clear disqualification on the same agent"
        );
        let mut repaired_sess = connect(&node, &node.controller);
        assert_eq!(
            repaired_sess
                .request(
                    frame::HAVE,
                    &json!({
                        "kind": "core",
                        "name": format!("{dir}/model.safetensors"),
                        "size": primary_len,
                        "envelope_digest": envelope,
                        "tensor_parallel": 1,
                    }),
                )
                .unwrap(),
            vec![1]
        );
        let warm: Value = serde_json::from_slice(
            &repaired_sess
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("repair-after-json", [0u8; 32]),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap(),
        )
        .unwrap();
        assert_eq!(warm["received"], 0);
        assert_eq!(warm["verified"], false);

        // 4. Make ONLY `.flare-verified.json` unreadable (`chmod 0o000`) -> disqualifies;
        //    restoring readability (`chmod 0o444`) recovers on the SAME running agent.
        fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o000)).unwrap();
        let non_root = unsafe { libc::geteuid() != 0 };
        if non_root {
            assert!(
                fs::read(&marker_path).is_err(),
                "chmod 000 marker must be unreadable for non-root users"
            );
        }
        if fs::read(&marker_path).is_err() {
            let mut unreadable_sess = connect(&node, &node.controller);
            let err2 = unreadable_sess
                .request(
                    frame::TRANSFER,
                    &json!({
                        "grant": make_grant("repair-unreadable", [0u8; 32]),
                        "publisher": publisher,
                        "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                        "directory": dir,
                        "files": transfer_files,
                    }),
                )
                .unwrap_err()
                .to_string();
            assert!(
                err2.contains("disqualified"),
                "expected disqualification, got: {err2}"
            );
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
            assert!(!node.agent.is_entry_disqualified(&entry));
            let mut recovered_sess = connect(&node, &node.controller);
            let warm2: Value = serde_json::from_slice(
                &recovered_sess
                    .request(
                        frame::TRANSFER,
                        &json!({
                            "grant": make_grant("repair-after-chmod", [0u8; 32]),
                            "publisher": publisher,
                            "source": {"public_key": node.agent.key.public().to_hex(), "address": node.address},
                            "directory": dir,
                            "files": transfer_files,
                        }),
                    )
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(warm2["received"], 0);
            assert_eq!(warm2["verified"], false);
        } else {
            fs::set_permissions(&marker_path, fs::Permissions::from_mode(0o444)).unwrap();
        }
    }
}
