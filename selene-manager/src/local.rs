/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared-memory regions and restart recovery for the manager.

use crate::{
    Result,
    arena::{Arena, Extent},
    invalid,
};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub const SHM_ROOT: &str = "/dev/shm/selene";
pub const PAGE_BYTES: u64 = 4096;
const PID_ZERO_HOLD: Duration = Duration::from_secs(60);
use flare_selene::shared::region::{ARENA_FILE, Region, STAGING_FILE};

/// Identity of a Linux PID namespace from `stat("/proc/self/ns/pid")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PidNamespace {
    dev: u64,
    ino: u64,
}

impl PidNamespace {
    fn current() -> Result<Self> {
        let meta = fs::metadata("/proc/self/ns/pid")
            .map_err(|error| step_error("stat", Path::new("/proc/self/ns/pid"), error))?;
        Ok(Self {
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
}

/// One manager instance's shared-memory regions and the windows granted from them.
pub struct Local {
    instance: String,
    directory: PathBuf,
    pid_ns: PidNamespace,
    _lock: File,
    arena: Arena,
    staging: Arena,
    arena_path: PathBuf,
    staging_path: PathBuf,
    arena_size: u64,
    staging_size: u64,
    region_files: [(u64, u64); 2],
    holders: HashMap<u64, (u32, u64, Option<u128>)>,
    pid_zero_holders: HashMap<u64, u128>,
    /// Identifies this set of region files. It changes exactly when the files are recreated, so
    /// a process that registered the old files can tell the new ones are different.
    regions_generation: u64,
    /// Processes of the previous run that may still access the reused regions.
    prior: Option<Prior>,
    /// True while `prior` holds the regions; the pool reads it to refuse claims distinctly.
    held: Arc<std::sync::atomic::AtomicBool>,
}

/// The reused regions' previous run: nothing in them is granted until every process that held
/// a session then has reconnected, exited, or reached the pid-zero bound in PROTOCOL.md 8.6.
struct PriorHolder {
    pidfd: Option<OwnedFd>,
    start: u64,
    /// True once `process_start(pid) == Some(start)` has been confirmed for `pidfd`.
    /// When false (for example `/proc/<pid>/stat` was transiently unreadable), `poll_prior_at`
    /// keeps re-checking `process_start(pid)` so PID reuse cannot stay pinned behind an
    /// unverified descriptor.
    verified: bool,
    /// True when this watch originated from a legacy 2-field row without `pidns=`. Such rows
    /// must never be re-tagged with `self.pid_ns` when persisting the snapshot.
    legacy: bool,
    nonce: Option<u128>,
}

/// A persisted visible-PID holder whose PID cannot be trusted in this manager's PID namespace
/// (either recorded in a different PID namespace or in a legacy 2-field snapshot without a
/// namespace tag). Held conservatively until `pid_zero_deadline` unless settled by reconnect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct OpaquePriorHolder {
    pid: u32,
    start: u64,
    pid_ns: Option<PidNamespace>,
    nonce: Option<u128>,
}

struct Prior {
    /// Same-namespace PID to its recorded start time and exit descriptor; `pidfd == None` when
    /// `pidfd_open` failed, in which case exit or pid reuse is detected via `process_start` and
    /// `pid_exited`.
    holders: HashMap<u32, PriorHolder>,
    opaque_holders: Vec<OpaquePriorHolder>,
    pid_zero_holders: HashSet<u128>,
    pid_zero_deadline: Instant,
    /// The whole of both regions, so no grant or store allocation can land in them.
    _extents: Vec<Extent>,
}

/// Fixed file names let a restart find the regions it left.
const GENERATION_FILE: &str = "generation";
const HOLDERS_FILE: &str = "holders";
const LOCK_FILE: &str = "lock";

/// Names the startup step and path an error came from.
fn step_error(step: &str, path: &Path, error: io::Error) -> io::Error {
    io::Error::new(error.kind(), format!("{step} {}: {error}", path.display()))
}

/// Keep one manager per pool name on this host, independently of its region namespace.
pub fn lock_pool(name: &str, socket: &Path) -> Result<File> {
    use std::os::unix::fs::MetadataExt;

    validate_instance(name)?;
    let root = Path::new(SHM_ROOT);
    create_private_directory(root).map_err(|error| step_error("create", root, error))?;
    let path = root.join(format!("{name}.lock"));
    check_owned_file(&path)?;
    let mut lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o660)
        .open(&path)
        .map_err(|error| step_error("open", &path, error))?;
    let metadata = lock.metadata()?;
    if !metadata.is_file() || metadata.uid() != unsafe { libc::geteuid() } {
        return Err(invalid(
            "pool name lock is not a regular file owned by this manager",
        ));
    }
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let error = io::Error::last_os_error();
        let mut holder = String::new();
        lock.read_to_string(&mut holder)?;
        return Err(io::Error::new(
            error.kind(),
            format!(
                "pool '{name}' is already in use by {}: {error}",
                holder.trim()
            ),
        ));
    }
    lock.set_len(0)?;
    writeln!(lock, "pid {} at {}", std::process::id(), socket.display())?;
    Ok(lock)
}

pub struct PreparedAccept {
    connection: u64,
    pid: u32,
    start: Option<u64>,
    nonce: Option<u128>,
}

enum StagedHolder {
    None,
    Accept {
        connection: u64,
        visible: Option<(u32, u64, Option<u128>)>,
        pid_zero: Option<u128>,
        clear_prior_pid: Option<u32>,
        clear_prior_nonce: Option<u128>,
    },
    SettlePrior {
        pid: Option<u32>,
        nonce: Option<u128>,
    },
}

impl Local {
    /// Owns `/dev/shm/selene/<instance>`: takes the exclusive lock, reclaims the debris a
    /// crashed owner left behind and reuses its arena and staging files when they have the
    /// configured sizes (same files, inodes and offsets), else creates fresh, preallocated
    /// ones under a new generation.
    pub fn open(instance: &str, arena_bytes: usize, staging_bytes: usize) -> Result<Self> {
        let pid_ns = PidNamespace::current()?;
        Self::open_with_pid_ns(instance, arena_bytes, staging_bytes, pid_ns)
    }

    fn open_with_pid_ns(
        instance: &str,
        arena_bytes: usize,
        staging_bytes: usize,
        pid_ns: PidNamespace,
    ) -> Result<Self> {
        let started = Instant::now();
        validate_instance(instance)?;
        let root = Path::new(SHM_ROOT);
        create_private_directory(root).map_err(|error| step_error("create", root, error))?;
        let directory = root.join(instance);
        create_private_directory(&directory)
            .map_err(|error| step_error("create", &directory, error))?;

        use std::os::unix::fs::MetadataExt;
        let metadata = fs::symlink_metadata(&directory)?;
        if !metadata.is_dir() || metadata.uid() != unsafe { libc::geteuid() } {
            return Err(invalid(
                "shared region directory is not owned by this manager",
            ));
        }

        let lock_path = directory.join(LOCK_FILE);
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(0o660)
            .open(&lock_path)
            .map_err(|error| step_error("open", &lock_path, error))?;
        if lock.metadata()?.uid() != unsafe { libc::geteuid() } {
            return Err(invalid("shared region lock belongs to another user"));
        }
        if unsafe { libc::fchmod(lock.as_raw_fd(), 0o660) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // The open flags already include O_CLOEXEC; set the descriptor flag as well so no child
        // can keep the instance lock alive across an exec.
        if unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } == -1 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = io::Error::last_os_error();
            return Err(io::Error::new(
                error.kind(),
                format!("instance '{instance}' is already in use: {error}"),
            ));
        }

        for name in [
            LOCK_FILE,
            ARENA_FILE,
            STAGING_FILE,
            GENERATION_FILE,
            HOLDERS_FILE,
            "last-shutdown",
        ] {
            check_owned_file(&directory.join(name))?;
        }
        let reclaimed = reclaim_stale(&directory)
            .map_err(|error| step_error("reclaim in", &directory, error))?;
        if reclaimed > 0 {
            eprintln!("selene: reclaimed stale instance '{instance}' ({reclaimed} files)");
        }

        let arena_size = region_size_of(ARENA_FILE, arena_bytes)?;
        let staging_size = region_size_of(STAGING_FILE, staging_bytes)?;
        let arena_path = directory.join(ARENA_FILE);
        let staging_path = directory.join(STAGING_FILE);
        // Only a definite mismatch recreates the regions; an unexpected error refuses to start
        // rather than destroy regions that running instances have registered.
        let reuse = reusable(&directory, arena_size, staging_size)
            .map_err(|error| step_error("check the shared regions in", &directory, error))?;
        let reused = match reuse {
            Regions::Reuse(generation) => Some(generation),
            Regions::Recreate(reason) => {
                let existed = arena_path.exists() || staging_path.exists();
                for name in [ARENA_FILE, STAGING_FILE, GENERATION_FILE, HOLDERS_FILE] {
                    let _ = fs::remove_file(directory.join(name));
                }
                if existed {
                    eprintln!(
                        "selene: instance '{instance}' recreated its shared regions ({reason}); \
                         running instances must restart to use the pool"
                    );
                }
                None
            }
        };
        let regions_generation = match reused {
            Some(generation) => generation,
            None => {
                create_region(&directory, ARENA_FILE, arena_size)
                    .map_err(|error| step_error("create the arena in", &directory, error))?;
                create_region(&directory, STAGING_FILE, staging_size)
                    .map_err(|error| step_error("create staging in", &directory, error))?;
                let generation = new_generation()?;
                write_atomically(
                    &directory.join(GENERATION_FILE),
                    format!("{generation:016x}\n").as_bytes(),
                )
                .map_err(|error| step_error("write the generation in", &directory, error))?;
                generation
            }
        };
        let arena = Arena::open(&arena_path, arena_size)?;
        let staging = Arena::open(&staging_path, staging_size)?;
        if reused.is_some() {
            eprintln!(
                "selene: instance '{instance}' reused its shared regions (generation \
                 {regions_generation:016x})"
            );
        }
        let prior = if reused.is_some() {
            Prior::read_with_pid_ns(&directory, &arena, &staging, instance, started, pid_ns)
                .map_err(|error| step_error("read previous holders in", &directory, error))?
        } else {
            None
        };

        let region_files = [&arena_path, &staging_path].map(|path| {
            fs::symlink_metadata(path).map(|metadata| (metadata.dev(), metadata.ino()))
        });
        let [arena_file, staging_file] = region_files;
        let local = Self {
            instance: instance.to_owned(),
            directory,
            pid_ns,
            _lock: lock,
            arena,
            staging,
            arena_path,
            staging_path,
            arena_size: arena_size as u64,
            staging_size: staging_size as u64,
            region_files: [arena_file?, staging_file?],
            holders: HashMap::new(),
            pid_zero_holders: HashMap::new(),
            regions_generation,
            held: Arc::new(std::sync::atomic::AtomicBool::new(prior.is_some())),
            prior,
        };
        local.persist_holders()?;
        Ok(local)
    }

    /// Identifies the region files. Equal values mean the same files at the same offsets; a
    /// process that mapped and registered them can keep using them.
    pub fn regions_generation(&self) -> u64 {
        self.regions_generation
    }

    /// The flag that is true while the regions are held for the previous run.
    pub fn held_flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.held.clone()
    }

    /// Whether the regions are still held for processes of the previous run.
    pub fn held_for_previous_run(&self) -> bool {
        self.prior.is_some()
    }

    fn opaque_matches_clear(holder: &OpaquePriorHolder, clear_nonce: Option<u128>) -> bool {
        // Only cross-namespace rows that carry a recorded process nonce can settle early by
        // nonce; namespace-unknown legacy 2-field rows (`pid_ns == None`) never settle early
        // from local `(pid, start)` matching.
        holder.pid_ns.is_some() && clear_nonce.is_some() && holder.nonce == clear_nonce
    }

    /// Persists visible pids (tagged with their PID namespace), opaque cross-namespace/legacy
    /// prior holders, and pid-zero process nonces so a restart knows whose copies could still
    /// be in flight.
    fn write_holders_snapshot(
        directory: &Path,
        pid_ns: PidNamespace,
        visible: &std::collections::BTreeMap<u32, (u64, Option<u128>)>,
        opaque: &[OpaquePriorHolder],
        pid_zero: &[u128],
    ) -> Result<()> {
        let mut text = String::new();
        for (pid, (start, nonce)) in visible {
            match nonce {
                Some(n) => text.push_str(&format!(
                    "{pid} {start} pidns={}:{} nonce={n:032x}\n",
                    pid_ns.dev, pid_ns.ino
                )),
                None => text.push_str(&format!(
                    "{pid} {start} pidns={}:{}\n",
                    pid_ns.dev, pid_ns.ino
                )),
            }
        }
        for holder in opaque {
            match (holder.pid_ns, holder.nonce) {
                (Some(ns), Some(n)) => text.push_str(&format!(
                    "{} {} pidns={}:{} nonce={n:032x}\n",
                    holder.pid, holder.start, ns.dev, ns.ino
                )),
                (Some(ns), None) => text.push_str(&format!(
                    "{} {} pidns={}:{}\n",
                    holder.pid, holder.start, ns.dev, ns.ino
                )),
                (None, _) => text.push_str(&format!("{} {}\n", holder.pid, holder.start)),
            }
        }
        for nonce in pid_zero {
            text.push_str(&format!("0 {nonce:032x}\n"));
        }
        write_atomically(&directory.join(HOLDERS_FILE), text.as_bytes())
    }

    fn build_holders_snapshot(
        &self,
        staged: StagedHolder,
    ) -> (
        std::collections::BTreeMap<u32, (u64, Option<u128>)>,
        Vec<OpaquePriorHolder>,
        Vec<u128>,
    ) {
        let (replace_conn, clear_prior_pid, clear_prior_nonce, add_visible, add_pid_zero) =
            match staged {
                StagedHolder::None => (None, None, None, None, None),
                StagedHolder::Accept {
                    connection,
                    visible,
                    pid_zero,
                    clear_prior_pid,
                    clear_prior_nonce,
                } => (
                    Some(connection),
                    clear_prior_pid,
                    clear_prior_nonce,
                    visible,
                    pid_zero,
                ),
                StagedHolder::SettlePrior { pid, nonce } => (None, pid, nonce, None, None),
            };
        let mut visible = std::collections::BTreeMap::new();
        let mut record_visible = |pid: u32, start: u64, nonce: Option<u128>| {
            // Preserve the newest observed start time per visible PID so a lingering exited
            // connection cannot overwrite a live process that recycled the same PID.
            visible
                .entry(pid)
                .and_modify(|existing: &mut (u64, Option<u128>)| {
                    if start > existing.0 {
                        *existing = (start, nonce);
                    } else if start == existing.0 && existing.1.is_none() {
                        existing.1 = nonce;
                    }
                })
                .or_insert((start, nonce));
        };
        let mut opaque_holders = Vec::new();
        if let Some(prior) = &self.prior {
            for (&prior_pid, holder) in &prior.holders {
                if clear_prior_pid != Some(prior_pid) {
                    if holder.legacy {
                        opaque_holders.push(OpaquePriorHolder {
                            pid: prior_pid,
                            start: holder.start,
                            pid_ns: None,
                            nonce: None,
                        });
                    } else {
                        record_visible(prior_pid, holder.start, holder.nonce);
                    }
                }
            }
        }
        for (&conn, &(live_pid, live_start, live_nonce)) in &self.holders {
            if replace_conn != Some(conn) {
                record_visible(live_pid, live_start, live_nonce);
            }
        }
        if let Some((pid, start, nonce)) = add_visible {
            record_visible(pid, start, nonce);
        }
        if let Some(prior) = &self.prior {
            for holder in &prior.opaque_holders {
                if !Self::opaque_matches_clear(holder, clear_prior_nonce) {
                    opaque_holders.push(*holder);
                }
            }
        }
        opaque_holders.sort_unstable();
        opaque_holders.dedup();

        let mut pid_zero_holders: Vec<u128> = self
            .pid_zero_holders
            .iter()
            .filter_map(|(&conn, &n)| (replace_conn != Some(conn)).then_some(n))
            .collect();
        if let Some(prior) = &self.prior {
            for &n in &prior.pid_zero_holders {
                if clear_prior_nonce != Some(n) {
                    pid_zero_holders.push(n);
                }
            }
        }
        if let Some(n) = add_pid_zero {
            pid_zero_holders.push(n);
        }
        pid_zero_holders.sort_unstable();
        pid_zero_holders.dedup();
        (visible, opaque_holders, pid_zero_holders)
    }

    fn persist_holders_with(&self, staged: StagedHolder) -> Result<()> {
        let (visible, opaque, pid_zero_holders) = self.build_holders_snapshot(staged);
        Self::write_holders_snapshot(&self.directory, self.pid_ns, &visible, &opaque, &pid_zero_holders)
    }

    pub(crate) fn persist_holders(&self) -> Result<()> {
        self.persist_holders_with(StagedHolder::None)
    }

    /// Releases the previous run's hold once all recorded holders are released.
    fn settle_prior(&mut self) {
        if self.prior.as_ref().is_some_and(|prior| {
            prior.holders.is_empty()
                && prior.opaque_holders.is_empty()
                && prior.pid_zero_holders.is_empty()
        }) {
            self.prior = None;
            self.held.store(false, std::sync::atomic::Ordering::Release);
            eprintln!(
                "selene: instance '{}' released the shared regions held for the previous run",
                self.instance
            );
        }
    }

    pub(crate) fn check_regions(&self) -> Result<()> {
        for ((path, size), identity) in [
            (&self.arena_path, self.arena_size),
            (&self.staging_path, self.staging_size),
        ]
        .into_iter()
        .zip(self.region_files)
        {
            let valid = fs::symlink_metadata(path).is_ok_and(|metadata| {
                metadata.is_file()
                    && metadata.len() == size
                    && (metadata.dev(), metadata.ino()) == identity
            });
            if !valid {
                return Err(invalid(format!(
                    "shared-memory region {} vanished or was replaced; systemd-logind RemoveIPC \
                     may have removed it; stopping the manager; use a system user/service or \
                     set RemoveIPC=no before restarting the manager and instances",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    pub fn instance(&self) -> &str {
        &self.instance
    }
    pub fn directory(&self) -> &Path {
        &self.directory
    }
    pub fn arena_path(&self) -> &Path {
        &self.arena_path
    }
    pub fn staging_path(&self) -> &Path {
        &self.staging_path
    }
    pub fn arena_size(&self) -> u64 {
        self.arena_size
    }
    pub fn staging_size(&self) -> u64 {
        self.staging_size
    }
    pub fn arena(&self) -> Arena {
        self.arena.clone()
    }
    pub fn staging(&self) -> Arena {
        self.staging.clone()
    }
    fn region_size(&self, region: Region) -> u64 {
        match region {
            Region::Arena => self.arena_size,
            Region::Staging => self.staging_size,
        }
    }
    pub fn arena_used(&self) -> usize {
        self.arena.used()
    }
    pub fn staging_used(&self) -> usize {
        self.staging.used()
    }

    /// Validates and prepares a holder acceptance without mutating in-memory or on-disk state.
    pub fn prepare_accept(
        &self,
        connection: u64,
        pid: u32,
        nonce: Option<[u8; 16]>,
    ) -> Result<PreparedAccept> {
        let nonce_u128 = nonce.map(u128::from_le_bytes);
        if pid == 0 && nonce_u128.is_none() {
            return Ok(PreparedAccept {
                connection,
                pid: 0,
                start: None,
                nonce: None,
            });
        }
        let start = if pid != 0 {
            Some(
                process_start(pid)
                    .ok_or_else(|| invalid(format!("cannot read start time for holder pid {pid}")))?,
            )
        } else {
            None
        };
        Ok(PreparedAccept {
            connection,
            pid,
            start,
            nonce: nonce_u128,
        })
    }

    /// Persists the post-accept holders snapshot on disk without mutating in-memory state.
    pub fn persist_prepared_accept(&self, prepared: &PreparedAccept) -> Result<()> {
        if prepared.pid == 0 && prepared.nonce.is_none() {
            return Ok(());
        }
        self.persist_holders_with(StagedHolder::Accept {
            connection: prepared.connection,
            visible: prepared.start.map(|s| (prepared.pid, s, prepared.nonce)),
            pid_zero: (prepared.pid == 0).then_some(prepared.nonce).flatten(),
            clear_prior_pid: (prepared.pid != 0).then_some(prepared.pid),
            clear_prior_nonce: prepared.nonce,
        })
    }

    /// Commits a prepared and persisted holder acceptance in memory (infallible).
    pub fn commit_accept(&mut self, prepared: PreparedAccept) {
        if prepared.pid == 0 && prepared.nonce.is_none() {
            return;
        }
        if let Some(start) = prepared.start {
            self.holders
                .insert(prepared.connection, (prepared.pid, start, prepared.nonce));
            self.pid_zero_holders.remove(&prepared.connection);
        } else if let Some(n) = prepared.nonce {
            self.pid_zero_holders.insert(prepared.connection, n);
            self.holders.remove(&prepared.connection);
        }
        // A reconnect follows drainage under the dead manager (PROTOCOL.md section 8.1).
        self.clear_prior_identity((prepared.pid != 0).then_some(prepared.pid), prepared.nonce);
    }

    /// Records a live pool process for restart recovery; the pool owns its pidfd.
    pub fn accept(&mut self, connection: u64, pid: u32, nonce: Option<[u8; 16]>) -> Result<()> {
        let prepared = self.prepare_accept(connection, pid, nonce)?;
        // Build and persist the post-accept holder set before mutating in-memory state so a
        // failed holders-file write fails closed without granting unrecorded shared access.
        self.persist_prepared_accept(&prepared)?;
        self.commit_accept(prepared);
        Ok(())
    }

    fn clear_prior_identity(&mut self, pid: Option<u32>, nonce: Option<u128>) {
        if let Some(prior) = &mut self.prior {
            if let Some(pid) = pid
                && prior.holders.remove(&pid).is_some()
            {
                eprintln!(
                    "selene: instance '{}': process {pid} of the previous run reconnected, {} left",
                    self.instance,
                    prior.holders.len()
                );
            }
            if let Some(n) = nonce {
                prior.pid_zero_holders.remove(&n);
            }
            prior
                .opaque_holders
                .retain(|holder| !Self::opaque_matches_clear(holder, nonce));
            self.settle_prior();
        }
    }

    /// Settles a previous-run hold for a process reattaching without shared-memory access
    /// (for example in data-channel mode) without recording a new shared-memory hold.
    pub fn settle_prior_holder(&mut self, pid: u32, nonce: Option<[u8; 16]>) -> Result<()> {
        let nonce_u128 = nonce.map(u128::from_le_bytes);
        let clear_pid = (pid != 0).then_some(pid);
        let matches = self.prior.as_ref().is_some_and(|prior| {
            clear_pid.is_some_and(|p| prior.holders.contains_key(&p))
                || nonce_u128.is_some_and(|n| prior.pid_zero_holders.contains(&n))
                || prior
                    .opaque_holders
                    .iter()
                    .any(|h| Self::opaque_matches_clear(h, nonce_u128))
        });
        if !matches {
            return Ok(());
        }
        self.persist_holders_with(StagedHolder::SettlePrior {
            pid: clear_pid,
            nonce: nonce_u128,
        })?;
        self.clear_prior_identity(clear_pid, nonce_u128);
        Ok(())
    }

    /// The pool has proved this process no longer accesses the regions.
    pub fn close(&mut self, connection: u64) {
        self.holders.remove(&connection);
        self.pid_zero_holders.remove(&connection);
        if let Err(error) = self.persist_holders() {
            eprintln!(
                "selene: instance '{}': cannot persist holders after closing connection {connection}: {error}",
                self.instance
            );
        }
    }

    pub fn poll_prior(&mut self) {
        self.poll_prior_at(Instant::now());
    }

    fn prior_without_pidfd_gone(
        recorded_start: u64,
        observed_start: Option<u64>,
        exited: bool,
    ) -> bool {
        // Only confirmed PID reuse (a successfully observed different start time) or confirmed
        // exit (`ESRCH`) releases a prior holder; an unreadable /proc/<pid>/stat keeps the hold.
        observed_start.is_some_and(|start| start != recorded_start) || exited
    }

    fn prior_holder_gone(
        pid: u32,
        holder: &mut PriorHolder,
        read_start: impl FnOnce(u32) -> Option<u64>,
    ) -> bool {
        if holder.verified
            && let Some(fd) = holder.pidfd.as_ref()
        {
            return pidfd_exited(fd);
        }
        let observed = read_start(pid);
        if observed.is_some_and(|start| start != holder.start) {
            return true;
        }
        if let Some(fd) = holder.pidfd.as_ref() {
            if observed == Some(holder.start) {
                holder.verified = true;
            }
            return pidfd_exited(fd);
        }
        if observed == Some(holder.start) {
            return false;
        }
        pid_exited(pid)
    }

    fn poll_prior_at(&mut self, now: Instant) {
        self.poll_prior_with(now, process_start);
    }

    fn poll_prior_with(&mut self, now: Instant, mut read_start: impl FnMut(u32) -> Option<u64>) {
        if let Some(prior) = &mut self.prior {
            let before =
                prior.holders.len() + prior.opaque_holders.len() + prior.pid_zero_holders.len();
            let instance = &self.instance;
            prior.holders.retain(|pid, holder| {
                let gone = Self::prior_holder_gone(*pid, holder, &mut read_start);
                if gone {
                    eprintln!(
                        "selene: instance '{instance}': process {pid} of the previous run exited"
                    );
                }
                !gone
            });
            if now >= prior.pid_zero_deadline {
                if !prior.pid_zero_holders.is_empty() {
                    let mut prefixes: Vec<_> = prior
                        .pid_zero_holders
                        .drain()
                        .map(|nonce| format!("{nonce:032x}")[..8].to_owned())
                        .collect();
                    prefixes.sort_unstable();
                    eprintln!(
                        "selene: instance '{instance}': released pid-zero holders after {} s: {}",
                        PID_ZERO_HOLD.as_secs(),
                        prefixes.join(", ")
                    );
                }
                if !prior.opaque_holders.is_empty() {
                    let count = prior.opaque_holders.len();
                    prior.opaque_holders.clear();
                    eprintln!(
                        "selene: instance '{instance}': released {count} cross-namespace/legacy holder(s) after {} s",
                        PID_ZERO_HOLD.as_secs()
                    );
                }
            }
            let after =
                prior.holders.len() + prior.opaque_holders.len() + prior.pid_zero_holders.len();
            if after != before {
                self.settle_prior();
                if let Err(error) = self.persist_holders() {
                    eprintln!(
                        "selene: instance '{}': cannot persist previous-run holder release: {error}",
                        self.instance
                    );
                }
            }
        }
    }

    /// Checks the view before exposing a stored buffer to the pool.
    pub fn offset(
        &self,
        region: Region,
        extent: &Extent,
        within: usize,
        length: u64,
        packed: bool,
    ) -> Result<u64> {
        let length = usize::try_from(length).map_err(|_| invalid("window length overflows"))?;
        if !packed && (!within.is_multiple_of(PAGE_BYTES as usize) || !length.is_multiple_of(PAGE_BYTES as usize)) {
            return Err(invalid("raw window is not page aligned"));
        }
        if within
            .checked_add(length)
            .is_none_or(|end| end > extent.bytes().len())
        {
            return Err(invalid("window exceeds its extent"));
        }
        let offset = extent
            .offset()
            .checked_add(within)
            .ok_or_else(|| invalid("window offset overflows"))? as u64;
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > self.region_size(region))
        {
            return Err(invalid("window exceeds its region"));
        }
        Ok(offset)
    }
}

/// Creates `directory` with mode 0770 when it is missing. An existing directory
/// keeps its mode and ownership: the manager only sets a mode on a directory it
/// created. A directory this process cannot write is reported with its path and
/// owner instead of a bare `EPERM`, which usually only says the caller is not
/// the owner.
fn create_private_directory(directory: &Path) -> Result<()> {
    match fs::create_dir(directory) {
        Ok(()) => return fs::set_permissions(directory, fs::Permissions::from_mode(0o770)),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    if directory_writable(directory) {
        return Ok(());
    }
    let owner = fs::metadata(directory)
        .map(|metadata| {
            use std::os::unix::fs::MetadataExt;
            format!(" (owned by uid {} gid {})", metadata.uid(), metadata.gid())
        })
        .unwrap_or_default();
    Err(invalid(format!(
        "{}: existing directory is not writable by this process{owner}",
        directory.display()
    )))
}

/// Whether this process may create files in `directory`, judged by its
/// effective uid and gid.
fn directory_writable(directory: &Path) -> bool {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let Ok(path) = CString::new(directory.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::faccessat(libc::AT_FDCWD, path.as_ptr(), libc::W_OK, libc::AT_EACCESS) == 0 }
}

fn validate_instance(instance: &str) -> Result<()> {
    if instance.is_empty()
        || instance == "."
        || instance == ".."
        || instance.contains('/')
        || instance.contains('\0')
    {
        return Err(invalid(format!("invalid instance name '{instance}'")));
    }
    Ok(())
}

/// Refuse foreign files before startup can replace or remove them.
fn check_owned_file(path: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && metadata.uid() == unsafe { libc::geteuid() } => {
            Ok(())
        }
        Ok(_) => Err(invalid(format!(
            "{} is not a regular file owned by this manager",
            path.display()
        ))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// With the instance lock held, remove only this manager's unfinished metadata writes.
fn reclaim_stale(directory: &Path) -> Result<usize> {
    let mut removed = 0;
    for name in ["generation.tmp", "holders.tmp", "last-shutdown.tmp"] {
        let path = directory.join(name);
        check_owned_file(&path)?;
        match fs::remove_file(path) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(removed)
}

/// A region's size: the configured bytes rounded down to a page.
fn region_size_of(name: &str, bytes: usize) -> Result<usize> {
    let size = bytes / PAGE_BYTES as usize * PAGE_BYTES as usize;
    if size == 0 {
        return Err(invalid(format!(
            "{name} region must hold at least {PAGE_BYTES} bytes"
        )));
    }
    Ok(size)
}

/// Creates a fresh region file, sets 0660 and `fallocate`s it to its full size.
fn create_region(directory: &Path, name: &str, size: usize) -> Result<PathBuf> {
    let path = directory.join(name);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o660)
        .open(&path)?;
    if unsafe { libc::fchmod(file.as_raw_fd(), 0o660) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if let Err(error) = retry_interrupted(|| unsafe {
        libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t)
    }) {
        let _ = fs::remove_file(&path);
        return Err(error);
    }
    Ok(path)
}

/// Runs a syscall that returns 0 on success, again while it fails with EINTR.
fn retry_interrupted(mut call: impl FnMut() -> libc::c_int) -> io::Result<()> {
    while call() != 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(())
}

/// What to do with the region files a previous run left.
enum Regions {
    /// Usable as they are, with this generation.
    Reuse(u64),
    /// Definitely unusable, for this reason.
    Recreate(String),
}

/// Whether the region files can be used as they are: regular files of this user, exactly the
/// configured sizes, with their memory reserved, and a readable generation. An unexpected I/O
/// error is the outer `Err`: it is not known that the files are unusable, so the caller must not
/// delete them.
fn reusable(directory: &Path, arena_size: usize, staging_size: usize) -> io::Result<Regions> {
    use std::os::unix::fs::MetadataExt;
    for (name, size) in [(ARENA_FILE, arena_size), (STAGING_FILE, staging_size)] {
        let path = directory.join(name);
        let named = |error: io::Error| io::Error::new(error.kind(), format!("{name}: {error}"));
        let missing = || Ok(Regions::Recreate(format!("no {name} file")));
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return missing(),
            Err(error) => return Err(named(error)),
        };
        if !metadata.is_file() {
            return Ok(Regions::Recreate(format!("{name} is not a regular file")));
        }
        if metadata.uid() != unsafe { libc::geteuid() } {
            return Ok(Regions::Recreate(format!("{name} belongs to another user")));
        }
        if metadata.len() != size as u64 {
            return Ok(Regions::Recreate(format!(
                "{name} is {} bytes and {size} are configured",
                metadata.len()
            )));
        }
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(&path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return missing(),
            Err(error) => return Err(named(error)),
        };
        if unsafe { libc::fchmod(file.as_raw_fd(), 0o660) } != 0 {
            return Err(named(io::Error::last_os_error()));
        }
        retry_interrupted(|| unsafe {
            libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t)
        })
        .map_err(named)?;
    }
    let text = match fs::read_to_string(directory.join(GENERATION_FILE)) {
        Ok(text) => text,
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
            ) =>
        {
            return Ok(Regions::Recreate(format!("generation: {error}")));
        }
        Err(error) => return Err(io::Error::new(error.kind(), format!("generation: {error}"))),
    };
    Ok(match u64::from_str_radix(text.trim(), 16) {
        Ok(generation) if generation != 0 => Regions::Reuse(generation),
        _ => Regions::Recreate("the generation file is unreadable".to_owned()),
    })
}

/// A random nonzero 64-bit identity for a new set of region files.
fn new_generation() -> Result<u64> {
    loop {
        let mut bytes = [0u8; 8];
        File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        let value = u64::from_le_bytes(bytes);
        if value != 0 {
            return Ok(value);
        }
    }
}

/// Replaces `path` with `contents` in one step, so a crash leaves the old file or the new one.
pub(crate) fn write_atomically(path: &Path, contents: &[u8]) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, contents)?;
    fs::set_permissions(&temporary, fs::Permissions::from_mode(0o660))?;
    fs::rename(&temporary, path)
}

/// When a process started, in clock ticks since boot: with its pid it names one process, so a
/// recycled pid is not mistaken for the one that held a session.
fn parse_proc_stat_start(bytes: &[u8]) -> Option<u64> {
    // The comm field may contain spaces, parentheses, or truncated non-UTF-8 bytes;
    // everything after the final ')' is ASCII.
    let after_comm = bytes.get(bytes.iter().rposition(|&b| b == b')')? + 1..)?;
    let rest = std::str::from_utf8(after_comm).ok()?;
    rest.split_whitespace().nth(19)?.parse().ok()
}

pub(crate) fn process_start(pid: u32) -> Option<u64> {
    let bytes = fs::read(format!("/proc/{pid}/stat")).ok()?;
    parse_proc_stat_start(&bytes)
}

enum ParsedHolderRow {
    PidZero(u128),
    Visible {
        pid: u32,
        start: u64,
        pid_ns: Option<PidNamespace>,
        nonce: Option<u128>,
    },
}

fn parse_hex_nonce(text: &str) -> Result<u128> {
    if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid(format!("malformed holder nonce '{text}'")));
    }
    u128::from_str_radix(text, 16)
        .map_err(|_| invalid(format!("malformed holder nonce '{text}'")))
}

fn parse_pid_ns(text: &str) -> Result<PidNamespace> {
    let Some((dev_s, ino_s)) = text.split_once(':') else {
        return Err(invalid(format!("malformed holder pidns '{text}'")));
    };
    if dev_s.is_empty()
        || ino_s.is_empty()
        || !dev_s.bytes().all(|b| b.is_ascii_digit())
        || !ino_s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid(format!("malformed holder pidns '{text}'")));
    }
    let dev = dev_s
        .parse::<u64>()
        .map_err(|_| invalid(format!("malformed holder pidns '{text}'")))?;
    let ino = ino_s
        .parse::<u64>()
        .map_err(|_| invalid(format!("malformed holder pidns '{text}'")))?;
    Ok(PidNamespace { dev, ino })
}

fn parse_holder_row(line: &str) -> Result<ParsedHolderRow> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.is_empty() {
        return Err(invalid("blank line in holders file"));
    }
    if fields[0] == "0" {
        if fields.len() != 2 {
            return Err(invalid(format!("malformed pid-zero holder row '{line}'")));
        }
        return Ok(ParsedHolderRow::PidZero(parse_hex_nonce(fields[1])?));
    }
    if fields.len() < 2 || fields.len() > 4 {
        return Err(invalid(format!("malformed holder row '{line}'")));
    }
    if !fields[0].bytes().all(|b| b.is_ascii_digit())
        || !fields[1].bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid(format!("malformed holder row '{line}'")));
    }
    let pid = fields[0]
        .parse::<u32>()
        .map_err(|_| invalid(format!("malformed holder pid in '{line}'")))?;
    if pid == 0 {
        return Err(invalid(format!("malformed holder pid in '{line}'")));
    }
    let start = fields[1]
        .parse::<u64>()
        .map_err(|_| invalid(format!("malformed holder start time in '{line}'")))?;
    let mut pid_ns = None;
    let mut nonce = None;
    for &field in &fields[2..] {
        if let Some(rest) = field.strip_prefix("pidns=") {
            if pid_ns.is_some() {
                return Err(invalid(format!("duplicate pidns in holder row '{line}'")));
            }
            pid_ns = Some(parse_pid_ns(rest)?);
        } else if let Some(rest) = field.strip_prefix("nonce=") {
            if nonce.is_some() {
                return Err(invalid(format!("duplicate nonce in holder row '{line}'")));
            }
            nonce = Some(parse_hex_nonce(rest)?);
        } else {
            return Err(invalid(format!(
                "unknown token '{field}' in holder row '{line}'"
            )));
        }
    }
    if nonce.is_some() && pid_ns.is_none() {
        return Err(invalid(format!(
            "holder row with nonce requires pidns: '{line}'"
        )));
    }
    Ok(ParsedHolderRow::Visible {
        pid,
        start,
        pid_ns,
        nonce,
    })
}

impl Prior {
    /// The processes the last run recorded that are still live (or cannot be proved exited in
    /// this PID namespace). `None` when there are none, so nothing needs holding.
    fn read_with_pid_ns(
        directory: &Path,
        arena: &Arena,
        staging: &Arena,
        instance: &str,
        started: Instant,
        current_pid_ns: PidNamespace,
    ) -> Result<Option<Self>> {
        Self::read_with_hooks(
            directory,
            arena,
            staging,
            instance,
            started,
            current_pid_ns,
            watch_pid,
            process_start,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn read_with_hooks(
        directory: &Path,
        arena: &Arena,
        staging: &Arena,
        instance: &str,
        started: Instant,
        current_pid_ns: PidNamespace,
        mut watch_fn: impl FnMut(u32) -> (Option<OwnedFd>, bool),
        mut read_start: impl FnMut(u32) -> Option<u64>,
    ) -> Result<Option<Self>> {
        let text = match fs::read_to_string(directory.join(HOLDERS_FILE)) {
            Ok(text) => text,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let mut parsed_rows = Vec::new();
        for line in text.lines() {
            parsed_rows.push(parse_holder_row(line)?);
        }
        let mut holders: HashMap<u32, PriorHolder> = HashMap::new();
        let mut opaque_holders = Vec::new();
        let mut pid_zero_holders = HashSet::new();
        for row in parsed_rows {
            match row {
                ParsedHolderRow::PidZero(nonce) => {
                    pid_zero_holders.insert(nonce);
                }
                ParsedHolderRow::Visible {
                    pid,
                    start,
                    pid_ns: Some(ns),
                    nonce,
                } if ns == current_pid_ns => {
                    let (pidfd, exited) = watch_fn(pid);
                    let observed = read_start(pid);
                    if Local::prior_without_pidfd_gone(start, observed, exited)
                        || pidfd.as_ref().is_some_and(pidfd_exited)
                    {
                        continue;
                    }
                    let verified = pidfd.is_some() && observed == Some(start);
                    match holders.entry(pid) {
                        std::collections::hash_map::Entry::Occupied(mut existing) => {
                            let cur = existing.get_mut();
                            if cur.legacy || start > cur.start {
                                *cur = PriorHolder {
                                    pidfd,
                                    start,
                                    verified,
                                    legacy: false,
                                    nonce,
                                };
                            } else if start == cur.start && cur.nonce.is_none() {
                                cur.nonce = nonce;
                            }
                        }
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(PriorHolder {
                                pidfd,
                                start,
                                verified,
                                legacy: false,
                                nonce,
                            });
                        }
                    }
                }
                ParsedHolderRow::Visible {
                    pid,
                    start,
                    pid_ns,
                    nonce,
                } => {
                    opaque_holders.push(OpaquePriorHolder {
                        pid,
                        start,
                        pid_ns,
                        nonce,
                    });
                    // For a legacy 2-field row without `pidns=`, also preserve unbounded local
                    // tracking whenever local identity has NOT been disproved (including when
                    // `pidfd_open` fails without `ESRCH` or `/proc/<pid>/stat` is transiently
                    // unreadable) so a same-namespace upgrade never releases a live holder early
                    // at 60 s, while `opaque_holders` still enforces the full 60 s floor and
                    // `legacy: true` prevents re-tagging the row with `pidns=<current>`.
                    if pid_ns.is_none() {
                        let (pidfd, exited) = watch_fn(pid);
                        let observed = read_start(pid);
                        if !Local::prior_without_pidfd_gone(start, observed, exited)
                            && !pidfd.as_ref().is_some_and(pidfd_exited)
                        {
                            let verified = pidfd.is_some() && observed == Some(start);
                            holders.entry(pid).or_insert(PriorHolder {
                                pidfd,
                                start,
                                verified,
                                legacy: true,
                                nonce: None,
                            });
                        }
                    }
                }
            }
        }
        opaque_holders.sort_unstable();
        opaque_holders.dedup();
        if holders.is_empty() && opaque_holders.is_empty() && pid_zero_holders.is_empty() {
            return Ok(None);
        }
        let mut pids: Vec<_> = holders.keys().copied().collect();
        pids.sort_unstable();
        let opaque_only = opaque_holders
            .iter()
            .filter(|o| o.pid_ns.is_some() || !holders.contains_key(&o.pid))
            .count();
        eprintln!(
            "selene: instance '{instance}' holds its shared regions for {} previous-run \
             process(es) (visible pids {pids:?}, {} cross-namespace/legacy, {} pid-zero holders held at most {} s)",
            holders.len() + opaque_only + pid_zero_holders.len(),
            opaque_holders.len(),
            pid_zero_holders.len(),
            PID_ZERO_HOLD.as_secs()
        );
        let mut extents = arena.reserve_all();
        extents.extend(staging.reserve_all());
        Ok(Some(Self {
            holders,
            opaque_holders,
            pid_zero_holders,
            pid_zero_deadline: started + PID_ZERO_HOLD,
            _extents: extents,
        }))
    }
}

/// A missing descriptor is not proof of exit unless pidfd_open (or kill(pid, 0)) returned ESRCH.
pub(crate) fn watch_pid(pid: u32) -> (Option<OwnedFd>, bool) {
    loop {
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0u32) } as i32;
        if fd >= 0 {
            return (Some(unsafe { OwnedFd::from_raw_fd(fd) }), false);
        }
        let err = io::Error::last_os_error().raw_os_error();
        if err == Some(libc::EINTR) {
            continue;
        }
        return (None, err == Some(libc::ESRCH) || pid_exited(pid));
    }
}

/// Fallback liveness probe when a pidfd could not be opened (for example EMFILE/ENOSYS).
pub(crate) fn pid_exited(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` only checks process existence and sends no signal.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

pub(crate) fn pidfd_exited(pidfd: &OwnedFd) -> bool {
    let mut poll = libc::pollfd {
        fd: pidfd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let result = unsafe { libc::poll(&mut poll, 1, 0) };
    result > 0 && poll.revents != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        os::unix::fs::PermissionsExt,
        process::{Child, Command},
        sync::atomic::{AtomicU64, Ordering},
        thread,
        time::{Duration, Instant},
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn instance(tag: &str) -> String {
        format!(
            "selene-local-{}-{tag}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn local(name: &str, arena: usize, staging: usize) -> (Local, Cleanup) {
        let local = Local::open(name, arena, staging).unwrap();
        let cleanup = Cleanup(local.directory().to_path_buf());
        (local, cleanup)
    }

    /// Reopening an instance right after its owner was dropped can transiently observe the
    /// lock still held by a child this process spawned for another test: the child inherits
    /// the lock descriptor and keeps the flock until its exec closes it (CLOEXEC). Retry that
    /// window instead of assuming close and release are the same instant.
    fn reopen(name: &str) -> Local {
        reopen_sized(name, 64 * 1024, 64 * 1024)
    }

    fn reopen_result(name: &str, arena: usize, staging: usize) -> io::Result<Local> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match Local::open(name, arena, staging) {
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(5));
                }
                result => return result,
            }
        }
    }

    fn reopen_with_pid_ns(name: &str, arena: usize, staging: usize, pid_ns: PidNamespace) -> Local {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match Local::open_with_pid_ns(name, arena, staging, pid_ns) {
                Ok(local) => return local,
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) => panic!("reopening instance '{name}' failed: {error}"),
            }
        }
    }

    fn reopen_sized(name: &str, arena: usize, staging: usize) -> Local {
        reopen_result(name, arena, staging)
            .unwrap_or_else(|error| panic!("reopening instance '{name}' failed: {error}"))
    }

    struct ChildGuard(Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn spawn_sleeper() -> ChildGuard {
        ChildGuard(
            Command::new("/bin/sh")
                .args(["-c", "sleep 30"])
                .spawn()
                .unwrap(),
        )
    }

    #[test]
    fn the_same_instance_cannot_be_opened_twice() {
        let name = instance("lock");
        let (first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let error = Local::open(&name, 64 * 1024, 64 * 1024).err().unwrap();
        assert!(
            error.to_string().contains("already in use"),
            "unexpected error: {error}"
        );
        drop(first);
        let second = reopen(&name);
        drop(second);
    }

    #[test]
    fn vanished_or_replaced_regions_are_reported() {
        for name in [ARENA_FILE, STAGING_FILE] {
            let instance = instance("removed-region");
            let (local, _cleanup) = local(&instance, 64 * 1024, 64 * 1024);
            local.check_regions().unwrap();
            let path = local.directory().join(name);
            fs::remove_file(&path).unwrap();
            assert!(
                local
                    .check_regions()
                    .unwrap_err()
                    .to_string()
                    .contains("RemoveIPC")
            );
            create_region(local.directory(), name, 64 * 1024).unwrap();
            assert!(
                local.check_regions().is_err(),
                "a replacement is not the mapped file"
            );
        }
    }

    #[test]
    fn stale_region_debris_is_removed() {
        let name = instance("stale");
        let directory;
        {
            let first = Local::open(&name, 64 * 1024, 64 * 1024).unwrap();
            directory = first.directory().to_path_buf();
            assert!(first.arena_path().exists());
            assert!(first.staging_path().exists());
        }
        fs::write(directory.join("generation.tmp"), b"stale").unwrap();
        fs::write(directory.join("holders.tmp"), b"stale").unwrap();
        fs::write(directory.join("last-shutdown.tmp"), b"stale").unwrap();
        fs::write(directory.join("leftover.tmp"), b"stale").unwrap();
        let second = reopen(&name);
        let _cleanup = Cleanup(directory.clone());
        assert!(!directory.join("generation.tmp").exists());
        assert!(!directory.join("holders.tmp").exists());
        assert!(!directory.join("last-shutdown.tmp").exists());
        assert!(directory.join("leftover.tmp").exists());
        assert!(directory.join("lock").exists());
        assert!(second.arena_path().exists());
        assert_eq!(
            fs::metadata(second.arena_path()).unwrap().len(),
            second.arena_size()
        );
        assert_eq!(
            fs::metadata(second.staging_path()).unwrap().len(),
            second.staging_size()
        );
        let mode = fs::metadata(second.arena_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o660);
    }

    #[test]
    fn an_existing_instance_directory_keeps_its_mode() {
        let name = instance("mode");
        let directory = Path::new(SHM_ROOT).join(&name);
        fs::create_dir_all(&directory).unwrap();
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o755)).unwrap();
        let local = Local::open(&name, 64 * 1024, 64 * 1024).unwrap();
        let _cleanup = Cleanup(directory.clone());
        let mode = fs::metadata(local.directory())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o755, "an existing directory keeps its mode");
    }

    #[test]
    fn an_unwritable_instance_directory_names_itself() {
        if unsafe { libc::geteuid() } == 0 {
            // Root may write any directory, so this failure cannot be staged.
            return;
        }
        let name = instance("unwritable");
        let directory = Path::new(SHM_ROOT).join(&name);
        fs::create_dir_all(&directory).unwrap();
        let _cleanup = Cleanup(directory.clone());
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o500)).unwrap();
        let error = Local::open(&name, 64 * 1024, 64 * 1024)
            .err()
            .unwrap()
            .to_string();
        fs::set_permissions(&directory, fs::Permissions::from_mode(0o700)).unwrap();
        assert!(
            error.contains(&directory.display().to_string()) && error.contains("uid"),
            "{error}"
        );
    }

    fn inode(path: &Path) -> u64 {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).unwrap().ino()
    }

    #[test]
    fn a_restart_reuses_the_same_files_and_offsets() {
        let name = instance("reuse");
        let (first, cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let mut first = first;
        first.accept(1, std::process::id(), None).unwrap();
        let grant = first.staging().allocate(4096).unwrap();
        let offset = grant.offset();
        drop(grant);
        let (arena, staging) = (
            first.arena_path().to_path_buf(),
            first.staging_path().to_path_buf(),
        );
        let (generation, inodes) = (first.regions_generation(), (inode(&arena), inode(&staging)));
        assert_ne!(generation, 0);
        // The window is still granted when the manager goes away.
        drop(first);

        let mut second = reopen(&name);
        assert_eq!(second.arena_path(), arena);
        assert_eq!(second.staging_path(), staging);
        assert_eq!(
            (inode(&arena), inode(&staging)),
            inodes,
            "the files were reused"
        );
        assert_eq!(second.regions_generation(), generation);
        // The test process is the holder that was recorded, so it is held until it reconnects.
        assert!(second.held_for_previous_run());
        second.accept(1, std::process::id(), None).unwrap();
        assert!(!second.held_for_previous_run());
        let again = second.staging().allocate(4096).unwrap();
        assert_eq!(again.offset(), offset, "regions keep the same offsets");
        drop(cleanup);
    }

    #[test]
    fn an_interrupted_syscall_is_retried_but_other_errors_are_not() {
        let mut calls = 0;
        let result = retry_interrupted(|| {
            calls += 1;
            if calls < 3 {
                unsafe { *libc::__errno_location() = libc::EINTR };
                -1
            } else {
                0
            }
        });
        assert!(result.is_ok());
        assert_eq!(calls, 3, "EINTR is retried until the call succeeds");

        let result = retry_interrupted(|| {
            unsafe { *libc::__errno_location() = libc::ENOSPC };
            -1
        });
        assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::ENOSPC));
    }

    #[test]
    fn a_changed_size_recreates_the_files_under_a_new_generation() {
        let name = instance("resize");
        let (first, cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let generation = first.regions_generation();
        let directory = first.directory().to_path_buf();
        drop(first);

        let second = reopen_sized(&name, 64 * 1024, 128 * 1024);
        let resized = second.regions_generation();
        assert_ne!(resized, generation);
        assert_eq!(second.staging_size(), 128 * 1024);
        assert_eq!(
            fs::metadata(second.staging_path()).unwrap().len(),
            128 * 1024
        );
        assert_eq!(
            fs::read_to_string(directory.join("generation"))
                .unwrap()
                .trim(),
            format!("{:016x}", second.regions_generation())
        );
        assert!(
            !second.held_for_previous_run(),
            "new files have no previous holders"
        );
        drop(second);
        // The same size again is a plain reuse.
        let third = reopen_sized(&name, 64 * 1024, 128 * 1024);
        assert_eq!(third.regions_generation(), resized);
        drop(cleanup);
    }

    #[test]
    fn an_unusable_file_is_recreated_under_a_new_generation() {
        let name = instance("unusable");
        let (first, cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let generation = first.regions_generation();
        let staging = first.staging_path().to_path_buf();
        drop(first);
        // Truncated behind the manager's back.
        fs::OpenOptions::new()
            .write(true)
            .open(&staging)
            .unwrap()
            .set_len(4096)
            .unwrap();
        let second = reopen(&name);
        assert_ne!(second.regions_generation(), generation);
        assert_eq!(fs::metadata(&staging).unwrap().len(), 64 * 1024);
        drop(second);

        // A generation nobody can read is as unusable as a missing file.
        let directory = cleanup.0.clone();
        let second_generation = fs::read_to_string(directory.join("generation")).unwrap();
        fs::write(directory.join("generation"), b"not a number").unwrap();
        let third = reopen(&name);
        assert_ne!(
            format!("{:016x}\n", third.regions_generation()),
            second_generation
        );
        drop(third);
        fs::remove_file(directory.join("generation")).unwrap();
        let fourth = reopen(&name);
        assert!(directory.join("generation").exists());
        drop(fourth);
    }

    #[test]
    fn cleanup_never_removes_reused_or_live_or_another_instances_files() {
        let name = instance("clean-a");
        let other = instance("clean-b");
        let (first, cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let (neighbour, other_cleanup) = local(&other, 64 * 1024, 64 * 1024);
        let directory = first.directory().to_path_buf();
        let (arena, staging) = (
            first.arena_path().to_path_buf(),
            first.staging_path().to_path_buf(),
        );
        let inodes = (inode(&arena), inode(&staging));

        // A second manager of the same instance is refused and touches nothing.
        fs::write(directory.join("holders.tmp"), b"x").unwrap();
        let refused = Local::open(&name, 64 * 1024, 64 * 1024).err().unwrap();
        assert!(refused.to_string().contains("already in use"));
        assert!(
            directory.join("holders.tmp").exists(),
            "a live instance is not reclaimed"
        );
        assert_eq!((inode(&arena), inode(&staging)), inodes);

        // After it stops, the debris goes and the reused files stay.
        drop(first);
        let second = reopen(&name);
        assert!(!directory.join("holders.tmp").exists());
        assert_eq!((inode(&arena), inode(&staging)), inodes);
        // The neighbour, live throughout, kept every file.
        for file in ["arena", "staging", "generation", "lock"] {
            assert!(neighbour.directory().join(file).exists(), "{file}");
        }
        drop(second);
        drop(neighbour);
        drop(cleanup);
        drop(other_cleanup);
    }

    #[test]
    fn startup_refuses_a_region_linked_from_another_manager() {
        let name = instance("foreign");
        let (first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let (neighbour, _other_cleanup) = local(&instance("owner"), 64 * 1024, 64 * 1024);
        let path = first.arena_path().to_path_buf();
        let other = neighbour.arena_path();
        let original = inode(other);
        drop(first);
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(other, &path).unwrap();
        let error = reopen_result(&name, 64 * 1024, 64 * 1024).err().unwrap();
        assert!(error.to_string().contains("not a regular file owned"));
        assert!(fs::symlink_metadata(path).unwrap().file_type().is_symlink());
        assert_eq!(inode(other), original);
    }

    #[test]
    fn a_previous_runs_live_holder_keeps_the_regions_until_it_reconnects_or_exits() {
        let mut gone = spawn_sleeper();
        let mut back = spawn_sleeper();
        let name = instance("prior");
        let (mut first, cleanup) = local(&name, 64 * 1024, 64 * 1024);
        first.accept(1, gone.0.id(), None).unwrap();
        first.accept(2, back.0.id(), None).unwrap();
        // The manager dies without closing anything.
        drop(first);

        let mut second = reopen(&name);
        assert!(second.held_for_previous_run());
        let flag = second.held_flag();
        assert!(flag.load(std::sync::atomic::Ordering::Acquire));
        second.poll_prior_at(Instant::now() + PID_ZERO_HOLD);
        assert!(
            second.held_for_previous_run(),
            "visible pids have no timeout"
        );
        second.accept(9, std::process::id(), None).unwrap();
        assert!(second.staging().allocate(4096).is_none());
        assert!(second.arena().allocate(4096).is_none());
        // One holder reconnects: it drained before it did, but the other has not been heard from.
        second.accept(3, back.0.id(), None).unwrap();
        assert!(second.held_for_previous_run());
        // The other exits.
        gone.0.kill().unwrap();
        gone.0.wait().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while second.held_for_previous_run() {
            second.poll_prior();
            assert!(Instant::now() < deadline, "the exit was never seen");
            thread::sleep(Duration::from_millis(2));
        }
        assert!(!flag.load(std::sync::atomic::Ordering::Acquire));
        assert!(second.staging().allocate(4096).is_some());
        assert!(second.arena().allocate(4096).is_some());
        drop(second);
        let _ = back.0.kill();
        let _ = back.0.wait();
        drop(cleanup);
    }

    #[test]
    fn pid_zero_live_holder_releases_after_restart_bound() {
        let mut client = spawn_sleeper();
        let name = instance("pid-zero-timeout");
        let (mut first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        first.accept(1, 0, Some([1; 16])).unwrap();
        first.accept(2, 0, Some([2; 16])).unwrap();
        drop(first);
        let started = Instant::now();
        let mut second = reopen(&name);
        let after_open = Instant::now();
        let flag = second.held_flag();
        second.poll_prior_at(started + Duration::from_secs(59));
        assert!(second.held_for_previous_run());
        assert!(second.staging().allocate(4096).is_none());
        assert!(second.arena().allocate(4096).is_none());
        second.poll_prior_at(after_open + Duration::from_secs(60));
        assert!(
            client.0.try_wait().unwrap().is_none(),
            "the client is alive"
        );
        assert!(!second.held_for_previous_run());
        assert!(!flag.load(std::sync::atomic::Ordering::Acquire));
        assert!(second.staging().allocate(4096).is_some());
        assert!(second.arena().allocate(4096).is_some());
        second.poll_prior_at(after_open + Duration::from_secs(61));
        drop(second);
        assert!(
            !reopen(&name).held_for_previous_run(),
            "expired holders stay cleared"
        );
    }

    #[test]
    fn pid_zero_restart_holds_until_each_nonce_reconnects() {
        let name = instance("pid-zero-prior");
        let (mut first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        first.accept(1, 0, Some([1; 16])).unwrap();
        first.accept(2, 0, Some([2; 16])).unwrap();
        drop(first);
        let mut second = reopen(&name);
        assert!(second.held_for_previous_run());
        second.poll_prior();
        assert!(second.staging().allocate(4096).is_none());
        assert!(second.arena().allocate(4096).is_none());
        second.accept(3, 0, Some([3; 16])).unwrap();
        assert!(
            second.held_for_previous_run(),
            "another process cannot clear a holder"
        );
        second.close(3);
        // Unresolved nonces survive another manager restart.
        drop(second);
        let mut third = reopen(&name);
        // A nonce reconnect also resolves a hold when its pid has become visible.
        third.accept(4, std::process::id(), Some([1; 16])).unwrap();
        assert!(third.held_for_previous_run());
        third.accept(5, 0, Some([2; 16])).unwrap();
        assert!(!third.held_for_previous_run());
        assert_eq!(
            third.pid_zero_holders.values().copied().collect::<Vec<_>>(),
            vec![u128::from_le_bytes([2; 16])],
            "only pid-zero peers are recorded by nonce"
        );
        assert!(third.staging().allocate(4096).is_some());
        assert!(third.arena().allocate(4096).is_some());
        third.close(4);
        third.close(5);
        drop(third);
        assert!(!reopen(&name).held_for_previous_run());
    }

    #[test]
    fn buffer_views_are_bounds_checked_and_hold_the_allocation() {
        let name = instance("views");
        let (local, _cleanup) = local(&name, 8192, 8192);
        let extent = Arc::new(local.staging().allocate(4096).unwrap());
        assert_eq!(
            local.offset(Region::Staging, &extent, 0, 4096, false).unwrap(),
            extent.offset() as u64
        );
        assert!(local.offset(Region::Staging, &extent, 1, 4095, false).is_err());
        assert!(local.offset(Region::Staging, &extent, 1, 4095, true).is_ok());
        assert!(local.offset(Region::Staging, &extent, 1, 4096, true).is_err());
        assert!(local.offset(Region::Staging, &extent, 1, 4096, false).is_err());
        assert!(local.offset(Region::Staging, &extent, 0, 4097, false).is_err());
        assert!(local.offset(Region::Staging, &extent, 4096, 4096, false).is_err());
        let hold = extent.clone();
        drop(extent);
        assert_eq!(local.staging_used(), 4096);
        drop(hold);
        assert_eq!(local.staging_used(), 0);
    }

    #[test]
    fn prior_holder_preserves_recorded_start_time_and_detects_pid_reuse_without_pidfd() {
        let name = instance("prior-pid-reuse");
        let (mut local, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        let self_pid = std::process::id();
        let actual_start = process_start(self_pid).unwrap();
        let stale_start = actual_start.wrapping_add(1);
        let mut holders = HashMap::new();
        holders.insert(
            self_pid,
            PriorHolder {
                pidfd: None,
                start: stale_start,
                verified: false,
                legacy: false,
                nonce: None,
            },
        );
        let mut extents = local.arena.reserve_all();
        extents.extend(local.staging.reserve_all());
        local.prior = Some(Prior {
            holders,
            opaque_holders: Vec::new(),
            pid_zero_holders: HashSet::new(),
            pid_zero_deadline: Instant::now() + PID_ZERO_HOLD,
            _extents: extents,
        });
        local
            .held
            .store(true, std::sync::atomic::Ordering::Release);

        // Unavailable /proc start time must fail closed (keep the hold) when exit is not confirmed.
        assert!(!Local::prior_without_pidfd_gone(stale_start, None, false));
        // Confirmed exit or confirmed PID reuse releases the hold.
        assert!(Local::prior_without_pidfd_gone(stale_start, None, true));
        assert!(Local::prior_without_pidfd_gone(
            stale_start,
            Some(actual_start),
            false
        ));
        assert!(!Local::prior_without_pidfd_gone(
            actual_start,
            Some(actual_start),
            false
        ));

        // Persisting holders must keep the recorded prior start time, never overwriting it
        // with a recycled process's new /proc/<pid>/stat start time.
        local.persist_holders().unwrap();
        let persisted = fs::read_to_string(local.directory().join(HOLDERS_FILE)).unwrap();
        assert_eq!(persisted, format!("{self_pid} {stale_start} pidns={}:{}\n", local.pid_ns.dev, local.pid_ns.ino));

        // Polling without a pidfd must detect the start-time mismatch as PID reuse and
        // release the hold immediately even though the PID itself is alive.
        local.poll_prior();
        assert!(!local.held_for_previous_run());
        assert!(!local.held.load(std::sync::atomic::Ordering::Acquire));
        assert!(local.staging().allocate(4096).is_some());
    }

    #[test]
    fn accept_fails_closed_without_mutating_state_when_holders_write_fails() {
        let name = instance("accept-persist-fail");
        let (mut first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        first.accept(1, std::process::id(), None).unwrap();
        drop(first);

        let mut second = reopen(&name);
        assert!(second.held_for_previous_run());
        // Obstruct holders.tmp with a directory so write_atomically fails deterministically.
        let tmp_dir = second.directory().join("holders.tmp");
        fs::create_dir(&tmp_dir).unwrap();
        assert!(second.accept(2, std::process::id(), None).is_err());
        assert!(
            second.held_for_previous_run(),
            "failed accept must not clear prior hold"
        );
        assert!(!second.holders.contains_key(&2));
        fs::remove_dir(&tmp_dir).unwrap();
        second.accept(2, std::process::id(), None).unwrap();
        assert!(!second.held_for_previous_run());
    }

    #[test]
    fn accept_fails_closed_when_start_time_unavailable_and_preserves_existing_live_holders() {
        let name = instance("accept-start-fail");
        let (mut local, _cleanup) = local(&name, 64 * 1024, 64 * 1024);

        // An exited child has no /proc/<pid>/stat entry; accept must fail closed without
        // mutating in-memory state.
        let mut dead = spawn_sleeper();
        let dead_pid = dead.0.id();
        dead.0.kill().unwrap();
        dead.0.wait().unwrap();
        let err = local.accept(1, dead_pid, None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!local.holders.contains_key(&1));

        // An already-accepted live holder retains its captured (pid, start) across later
        // accepts even if its /proc entry is no longer readable.
        local.holders.insert(10, (dead_pid, 4242, None));
        local.accept(2, std::process::id(), None).unwrap();
        let persisted = fs::read_to_string(local.directory().join(HOLDERS_FILE)).unwrap();
        assert!(
            persisted.contains(&format!("{dead_pid} 4242 pidns={}:{}\n", local.pid_ns.dev, local.pid_ns.ino)),
            "captured live holder must not be dropped on subsequent accept: {persisted}"
        );
    }

    #[test]
    fn reopen_fails_closed_when_holders_file_cannot_be_read() {
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let name = instance("holders-unreadable");
        let (mut first, _cleanup) = local(&name, 64 * 1024, 64 * 1024);
        first.accept(1, std::process::id(), None).unwrap();
        let holders_path = first.directory().join(HOLDERS_FILE);
        drop(first);

        fs::set_permissions(&holders_path, fs::Permissions::from_mode(0o000)).unwrap();
        let res = reopen_result(&name, 64 * 1024, 64 * 1024);
        fs::set_permissions(&holders_path, fs::Permissions::from_mode(0o660)).unwrap();
        assert!(
            res.is_err(),
            "unreadable holders file must fail startup rather than silently dropping holds"
        );
        // Original holders file was not overwritten.
        let preserved = fs::read_to_string(&holders_path).unwrap();
        assert!(preserved.contains(&format!("{} ", std::process::id())));
    }

    #[test]
    fn parse_proc_stat_start_handles_invalid_utf8_comm_and_rejects_truncated() {
        // 19 fields after ')': state(0), ppid(1), ..., start_time is index 19 (field 22).
        let mut raw = Vec::new();
        raw.extend_from_slice(b"12345 (worker)name\xff\xfe) S ");
        for i in 0..18 {
            raw.extend_from_slice(format!("{i} ").as_bytes());
        }
        raw.extend_from_slice(b"987654321 0 0
");
        assert_eq!(parse_proc_stat_start(&raw), Some(987654321));
        assert_eq!(parse_proc_stat_start(b"12345 (no-close-paren S 1 2"), None);
        assert_eq!(parse_proc_stat_start(b"12345 (short) S 1 2 3
"), None);
    }

    #[test]
    fn pid_reuse_preserves_newest_start_across_unrelated_snapshot_and_restart() {
        let name = instance("pid-reuse-merge");
        let (mut first, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let dir = first.directory().to_path_buf();
        let live_pid = std::process::id();
        let live_start = process_start(live_pid).expect("live process start time");
        let stale_start = live_start.saturating_sub(500);
        assert_ne!(stale_start, live_start);

        // Simulate lingering exited connections with older starts alongside a live connection
        // that recycled the same PID (multiple keys guarantee both iteration orders in HashMap).
        for conn in 10..20 {
            first.holders.insert(conn, (live_pid, stale_start, None));
        }
        first.holders.insert(2, (live_pid, live_start, None));
        first.accept(3, 0, Some([0x77; 16])).unwrap();
        let (vis, _, _) = first.build_holders_snapshot(StagedHolder::None);
        assert_eq!(vis.get(&live_pid), Some(&(live_start, None)));

        // Close the unrelated pid-zero holder before restart so the restart hold assertion
        // proves the visible-PID row specifically survived.
        first.close(3);
        let text = fs::read_to_string(dir.join(HOLDERS_FILE)).unwrap();
        assert_eq!(text.trim(), format!("{live_pid} {live_start} pidns={}:{}", first.pid_ns.dev, first.pid_ns.ino));
        drop(first);

        // Restart must recognize the live visible-PID process and keep the shared regions held.
        let second = reopen(&name);
        assert!(
            second.held_for_previous_run(),
            "restart must retain hold for live recycled PID"
        );
    }

    #[test]
    fn prior_rejects_malformed_rows_without_overwriting_holders() {
        let name = instance("malformed-holders");
        let (first, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let dir = first.directory().to_path_buf();
        let ns = first.pid_ns;
        drop(first);

        let pid = std::process::id();
        let start = process_start(pid).unwrap();
        let valid_row = format!("{pid} {start} pidns={}:{}", ns.dev, ns.ino);

        for (label, content) in [
            ("bad-pid-zero-short", "0 deadbeef\n".to_owned()),
            ("bad-pid-zero-extra", format!("0 {:032x} extra\n", 7u128)),
            ("bad-pid-zero-nonhex", format!("0 {}\n", "g".repeat(32))),
            ("garbage-only", "not-a-valid-row\n".to_owned()),
            ("blank-line", "\n".to_owned()),
            ("bad-pidns", format!("{pid} {start} pidns=notnum\n")),
            ("unknown-token", format!("{pid} {start} pidns={}:{} bogus=1\n", ns.dev, ns.ino)),
            ("mixed-valid-and-corrupt", format!("{valid_row}\n0 badnonce\n")),
        ] {
            fs::write(dir.join(HOLDERS_FILE), &content).unwrap();
            let err = reopen_result(&name, 64 << 10, 64 << 10).err().unwrap_or_else(|| {
                panic!("case '{label}' must fail closed on malformed holders file")
            });
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "case '{label}': {err}");
            assert_eq!(
                fs::read_to_string(dir.join(HOLDERS_FILE)).unwrap(),
                content,
                "case '{label}' must not overwrite holders file on error"
            );
        }

        // Empty file remains valid (no prior holders).
        fs::write(dir.join(HOLDERS_FILE), "").unwrap();
        let clean = reopen(&name);
        assert!(!clean.held_for_previous_run());
    }

    #[test]
    fn cross_pid_namespace_and_legacy_rows_stay_held_until_reconnect_or_deadline() {
        let name = instance("cross-pidns");
        let (mut first, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let dir = first.directory().to_path_buf();
        let orig_ns = first.pid_ns;
        let other_ns = PidNamespace {
            dev: orig_ns.dev,
            ino: orig_ns.ino.wrapping_add(1),
        };
        let nonce = [0xab; 16];
        let mut dead = spawn_sleeper();
        let dead_pid = dead.0.id();
        let dead_start = process_start(dead_pid).unwrap();
        first.accept(1, dead_pid, Some(nonce)).unwrap();
        dead.0.kill().unwrap();
        dead.0.wait().unwrap();
        drop(first);

        // Reopening in a DIFFERENT PID namespace must NOT trust local ESRCH for `dead_pid`.
        let mut cross = reopen_with_pid_ns(&name, 64 << 10, 64 << 10, other_ns);
        assert!(
            cross.held_for_previous_run(),
            "different PID namespace must hold prior visible row conservatively"
        );
        // Polling before deadline keeps the hold active even though `dead_pid` is ESRCH locally.
        cross.poll_prior();
        assert!(cross.held_for_previous_run());
        // Persisted snapshot retains the original PID namespace tag and nonce.
        let snap = fs::read_to_string(dir.join(HOLDERS_FILE)).unwrap();
        assert!(
            snap.contains(&format!(
                "{dead_pid} {dead_start} pidns={}:{} nonce={:032x}",
                orig_ns.dev,
                orig_ns.ino,
                u128::from_le_bytes(nonce)
            )),
            "persisted snapshot lost original pidns/nonce: {snap}"
        );
        // Reconnecting with the holder's process nonce settles it immediately even across pidns.
        cross.settle_prior_holder(0, Some(nonce)).unwrap();
        assert!(!cross.held_for_previous_run());
        drop(cross);

        // Cross-namespace row without nonce releases only at pid_zero_deadline.
        fs::write(
            dir.join(HOLDERS_FILE),
            format!("{dead_pid} {dead_start} pidns={}:{}\n", orig_ns.dev, orig_ns.ino),
        )
        .unwrap();
        let mut cross2 = reopen_with_pid_ns(&name, 64 << 10, 64 << 10, other_ns);
        assert!(cross2.held_for_previous_run());
        cross2.poll_prior_at(Instant::now() + PID_ZERO_HOLD - Duration::from_secs(1));
        assert!(cross2.held_for_previous_run());
        cross2.poll_prior_at(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1));
        assert!(!cross2.held_for_previous_run());
        drop(cross2);

        // Legacy 2-field row (`<pid> <start>` without pidns) does NOT release on local ESRCH
        // or mismatched start time, and releases after PID_ZERO_HOLD.
        fs::write(dir.join(HOLDERS_FILE), format!("{dead_pid} {dead_start}\n")).unwrap();
        let mut legacy = reopen(&name);
        assert!(legacy.held_for_previous_run());
        legacy.poll_prior();
        assert!(
            legacy.held_for_previous_run(),
            "legacy 2-field row must not release on local ESRCH"
        );
        legacy.poll_prior_at(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1));
        assert!(!legacy.held_for_previous_run());
        drop(legacy);

        // Legacy 2-field row matching a live local `(pid, start)` MUST NOT settle early before
        // `PID_ZERO_HOLD` (protecting against cross-namespace collisions) AND MUST stay held
        // past `PID_ZERO_HOLD` while the matching local process remains alive (preserving
        // unbounded holds across same-namespace upgrades).
        let my_pid = std::process::id();
        let my_start = process_start(my_pid).unwrap();
        fs::write(dir.join(HOLDERS_FILE), format!("{my_pid} {my_start}\n")).unwrap();
        let mut legacy_live = reopen(&name);
        assert!(legacy_live.held_for_previous_run());
        // Before 60 s: local reconnect cannot drop the opaque legacy floor early.
        legacy_live.settle_prior_holder(my_pid, None).unwrap();
        assert!(
            legacy_live.held_for_previous_run(),
            "legacy row without pidns must not clear before PID_ZERO_HOLD on local (pid, start)"
        );
        // After 60 s: once the local process had already reconnected above, the hold releases.
        legacy_live.poll_prior_at(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1));
        assert!(!legacy_live.held_for_previous_run());
        drop(legacy_live);

        // If the matching live local process has NOT reconnected or exited after 60 s, the
        // verified local watch keeps the hold active past `PID_ZERO_HOLD`.
        fs::write(dir.join(HOLDERS_FILE), format!("{my_pid} {my_start}\n")).unwrap();
        let mut legacy_unbounded = reopen(&name);
        assert!(legacy_unbounded.held_for_previous_run());
        legacy_unbounded.poll_prior_at(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1));
        assert!(
            legacy_unbounded.held_for_previous_run(),
            "live locally verified legacy holder must stay held past PID_ZERO_HOLD"
        );
        legacy_unbounded.settle_prior_holder(my_pid, None).unwrap();
        assert!(!legacy_unbounded.held_for_previous_run());
        drop(legacy_unbounded);

        // Same-namespace visible holder MUST NOT be cleared by a DIFFERENT PID presenting its nonce.
        let holder_child = spawn_sleeper();
        let holder_pid = holder_child.0.id();
        let holder_start = process_start(holder_pid).unwrap();
        let holder_nonce = [0xcd; 16];
        fs::write(
            dir.join(HOLDERS_FILE),
            format!(
                "{holder_pid} {holder_start} pidns={}:{} nonce={:032x}\n",
                orig_ns.dev,
                orig_ns.ino,
                u128::from_le_bytes(holder_nonce)
            ),
        )
        .unwrap();
        let mut same_ns = reopen(&name);
        assert!(same_ns.held_for_previous_run());
        // Different PID (`my_pid != holder_pid`) with matching nonce must NOT clear `holder_pid`.
        same_ns.settle_prior_holder(my_pid, Some(holder_nonce)).unwrap();
        assert!(
            same_ns.held_for_previous_run(),
            "different PID presenting the same nonce must not clear a same-namespace visible holder"
        );
        // Same PID DOES settle it.
        same_ns.settle_prior_holder(holder_pid, Some(holder_nonce)).unwrap();
        assert!(!same_ns.held_for_previous_run());
    }

    #[test]
    fn legacy_row_keeps_unbounded_watch_without_pidfd_or_readable_start_and_never_retags() {
        let name = instance("legacy-inconclusive");
        let (mut local, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let dir = local.directory().to_path_buf();
        let ns = local.pid_ns;
        let my_pid = std::process::id();
        let my_start = process_start(my_pid).unwrap();
        let legacy_text = format!("{my_pid} {my_start}\n");
        fs::write(dir.join(HOLDERS_FILE), &legacy_text).unwrap();

        // Case 1: pidfd_open fails (e.g. EMFILE/ENOSYS -> `(None, false)`) while process is alive
        // and `/proc/<pid>/stat` matches. Must stay held PAST 60 s and must NOT re-tag with `pidns=`.
        let prior_no_pidfd = Prior::read_with_hooks(
            &dir,
            &local.arena,
            &local.staging,
            &name,
            Instant::now(),
            ns,
            |_| (None, false),
            |_| Some(my_start),
        )
        .unwrap()
        .expect("prior hold active");
        assert!(prior_no_pidfd.holders.contains_key(&my_pid));
        assert!(prior_no_pidfd.holders[&my_pid].legacy);
        local.prior = Some(prior_no_pidfd);
        local.held.store(true, std::sync::atomic::Ordering::Release);
        local.persist_holders().unwrap();
        assert_eq!(
            fs::read_to_string(dir.join(HOLDERS_FILE)).unwrap(),
            legacy_text,
            "legacy row must NOT be re-tagged with current pidns on persist"
        );
        local.poll_prior_with(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1), |_| {
            Some(my_start)
        });
        assert!(
            local.held_for_previous_run(),
            "live legacy holder without pidfd must remain held past PID_ZERO_HOLD"
        );
        // Once start-time mismatch proves PID reuse after the 60 s floor, the hold releases.
        local.poll_prior_with(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(2), |_| {
            Some(my_start.wrapping_add(5))
        });
        assert!(!local.held_for_previous_run());

        // Case 2: `/proc/<pid>/stat` transiently unreadable (`None`) at startup while `!exited`.
        // Must stay held PAST 60 s while still unreadable, then release if reuse is later observed.
        fs::write(dir.join(HOLDERS_FILE), &legacy_text).unwrap();
        let prior_unreadable = Prior::read_with_hooks(
            &dir,
            &local.arena,
            &local.staging,
            &name,
            Instant::now(),
            ns,
            watch_pid,
            |_| None,
        )
        .unwrap()
        .expect("prior hold active");
        assert!(prior_unreadable.holders.contains_key(&my_pid));
        assert!(!prior_unreadable.holders[&my_pid].verified);
        assert!(prior_unreadable.holders[&my_pid].legacy);
        local.prior = Some(prior_unreadable);
        local.held.store(true, std::sync::atomic::Ordering::Release);
        local.poll_prior_with(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(1), |_| None);
        assert!(
            local.held_for_previous_run(),
            "legacy holder with transiently unreadable /proc must stay held past PID_ZERO_HOLD"
        );
        local.poll_prior_with(Instant::now() + PID_ZERO_HOLD + Duration::from_secs(2), |_| {
            Some(my_start.wrapping_add(9))
        });
        assert!(!local.held_for_previous_run());
    }

    #[test]
    fn unverified_pidfd_retries_process_start_and_releases_on_pid_reuse() {
        let name = instance("unverified-pidfd");
        let (mut local, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let self_pid = std::process::id();
        let actual_start = process_start(self_pid).unwrap();
        let stale_start = actual_start.wrapping_sub(17);
        let (pidfd, exited) = watch_pid(self_pid);
        assert!(!exited);
        let pidfd = pidfd.expect("pidfd_open for live self");

        let mut extents = local.arena.reserve_all();
        extents.extend(local.staging.reserve_all());
        local.prior = Some(Prior {
            holders: HashMap::from([(
                self_pid,
                PriorHolder {
                    pidfd: Some(pidfd),
                    start: stale_start,
                    verified: false,
                    legacy: false,
                    nonce: None,
                },
            )]),
            opaque_holders: Vec::new(),
            pid_zero_holders: HashSet::new(),
            pid_zero_deadline: Instant::now() + PID_ZERO_HOLD,
            _extents: extents,
        });
        local.held.store(true, std::sync::atomic::Ordering::Release);

        // While /proc/<pid>/stat remains transiently unreadable, keep the hold and stay unverified.
        local.poll_prior_with(Instant::now(), |_| None);
        assert!(local.held_for_previous_run());
        assert!(!local.prior.as_ref().unwrap().holders[&self_pid].verified);

        // Once /proc/<pid>/stat becomes readable and reports a different start time, release the hold
        // even though the live pidfd has not exited.
        local.poll_prior_with(Instant::now(), |_| Some(actual_start));
        assert!(
            !local.held_for_previous_run(),
            "unverified pidfd must release hold once PID reuse is observed"
        );

        // Verified pidfd stays on the fast pidfd_exited path without re-reading /proc/<pid>/stat.
        let (pidfd2, _) = watch_pid(self_pid);
        let mut holder = PriorHolder {
            pidfd: pidfd2,
            start: actual_start,
            verified: false,
            legacy: false,
            nonce: None,
        };
        assert!(!Local::prior_holder_gone(self_pid, &mut holder, |_| Some(actual_start)));
        assert!(holder.verified);
        let mut called = false;
        assert!(!Local::prior_holder_gone(self_pid, &mut holder, |_| {
            called = true;
            Some(stale_start)
        }));
        assert!(!called, "verified pidfd must not re-read /proc/<pid>/stat");
    }

    #[test]
    fn settle_prior_holder_noop_when_absent_and_fails_closed_on_write_error() {
        let name = instance("settle-prior-only");
        let pid = std::process::id();
        let (mut first, _cleanup) = local(&name, 64 << 10, 64 << 10);
        let dir = first.directory().to_path_buf();
        // Non-prior channel-only settle must be a no-op and leave holders untouched.
        first.settle_prior_holder(pid, None).unwrap();
        assert_eq!(fs::read_to_string(dir.join(HOLDERS_FILE)).unwrap(), "");
        // Now record a real shared-memory holder and crash.
        first.accept(1, pid, None).unwrap();
        drop(first);

        let mut second = reopen(&name);
        assert!(second.held_for_previous_run());

        // Obstruct holders.tmp so settlement write fails closed without releasing the hold.
        let holders_tmp = dir.join("holders.tmp");
        fs::create_dir(&holders_tmp).unwrap();
        assert!(second.settle_prior_holder(pid, None).is_err());
        assert!(second.held_for_previous_run());
        fs::remove_dir(&holders_tmp).unwrap();

        // Retry settles the prior hold WITHOUT recording pid as a new shm holder.
        second.settle_prior_holder(pid, None).unwrap();
        assert!(!second.held_for_previous_run());
        drop(second);

        // Second restart while the same live process is still running must NOT hold regions.
        let third = reopen(&name);
        assert!(!third.held_for_previous_run());
    }
}
