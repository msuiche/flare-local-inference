/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Files that hold orbit state: the agent's directory on a node and the controller's orbit file.
//!
//! Node side, under `~/.config/flare/agent/`: `node.key` (the identity), `controllers.toml`
//! (the signed controller-set record; absent on an unpaired node), `join-code` (the SHA-256 of
//! an active join code and its expiry), and `accept-first` (a marker admitting the first
//! controller without a code).
//!
//! Controller side: `~/.config/flare/orbit/controller.key` and `~/.config/flare/orbit.toml`,
//! which lists the controller set, the paired nodes, and named clusters in rank order.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::grant::{ControllerSet, Signed, verify_controller_set};
use super::identity::{Key, PublicKey};
use super::{Failure, hex, home, now, sha256};

// ---- agent -------------------------------------------------------------------------------------

pub struct AgentDir {
    pub root: PathBuf,
}

/// An active join code: the HMAC key both sides derive from it, and when it stops working.
pub struct JoinCode {
    pub key: [u8; 32],
    pub expires: u64,
}

/// Atomically create a secret file with mode `0600` before writing any bytes, eliminating any
/// window where another local user could open the temporary file before `chmod`.
pub(crate) fn atomic_write_private(
    path: &Path,
    contents: &[u8],
    protect_parent: bool,
) -> Result<(), Failure> {
    use std::io::Write as _;
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};

    let parent = path.parent().ok_or("secret path has no parent directory")?;
    if protect_parent {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)?;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    } else {
        fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("secret path has no filename")?;
    let nonce = hex(&super::random(8)?);
    let temporary = parent.join(format!(".{name}.tmp.{}.{nonce}", std::process::id()));
    let write_result = (|| -> Result<(), Failure> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temporary)?;
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    write_result
}

impl AgentDir {
    pub fn default_root() -> PathBuf {
        home().join(".config/flare/agent")
    }

    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn key(&self) -> Result<Key, Failure> {
        Key::load_or_create(&self.root.join("node.key"))
    }

    fn private_write(&self, path: &Path, text: &str) -> Result<(), Failure> {
        atomic_write_private(path, text.as_bytes(), true)
    }

    /// The stored controller-set record and its verified set, or None on an unpaired node.
    pub fn controllers(&self) -> Result<Option<(Signed, ControllerSet)>, Failure> {
        let path = self.root.join("controllers.toml");
        match fs::read_to_string(&path) {
            Ok(text) => {
                let record: Signed = toml::from_str(&text)
                    .map_err(|e| format!("invalid {}: {e}", path.display()))?;
                // The stored record was verified when written; its signer is its own witness.
                let set: ControllerSet = record.verify(|_| true)?;
                Ok(Some((record, set)))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("cannot read {}: {error}", path.display()).into()),
        }
    }

    /// Apply a controller-set record: the first on an unpaired node, or a later revision signed
    /// by a current member.
    pub fn apply_controllers(&self, record: &Signed) -> Result<ControllerSet, Failure> {
        let stored = self.controllers()?;
        let set = verify_controller_set(record, stored.as_ref().map(|(_, set)| set))?;
        self.private_write(
            &self.root.join("controllers.toml"),
            &toml::to_string(record)?,
        )?;
        Ok(set)
    }

    pub fn reset(&self) -> Result<(), Failure> {
        for name in ["controllers.toml", "join-code", "accept-first"] {
            match fs::remove_file(self.root.join(name)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    /// Install `code` (as typed) as the active join code for `seconds`.
    pub fn set_join_code(&self, code: &str, seconds: u64) -> Result<(), Failure> {
        let key = join_key(code);
        self.private_write(
            &self.root.join("join-code"),
            &format!("{} {}\n", hex(&key), now() + seconds),
        )
    }

    pub fn join_code(&self) -> Result<Option<JoinCode>, Failure> {
        let path = self.root.join("join-code");
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut parts = text.split_whitespace();
        let (Some(key), Some(expires)) = (parts.next(), parts.next()) else {
            return Err(format!("invalid join code file {}", path.display()).into());
        };
        let code = JoinCode {
            key: super::unhex32(key)?,
            expires: expires.parse()?,
        };
        if now() > code.expires {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        Ok(Some(code))
    }

    pub fn consume_join_code(&self) -> Result<(), Failure> {
        let _ = fs::remove_file(self.root.join("join-code"));
        Ok(())
    }

    pub fn set_accept_first(&self) -> Result<(), Failure> {
        self.private_write(&self.root.join("accept-first"), "")
    }

    pub fn accept_first(&self) -> bool {
        self.root.join("accept-first").is_file()
    }

    pub fn clear_accept_first(&self) {
        let _ = fs::remove_file(self.root.join("accept-first"));
    }
}

/// The HMAC key a join code yields: the SHA-256 of its normalized text.
pub fn join_key(code: &str) -> [u8; 32] {
    sha256(super::normalize_code(code).as_bytes())
}

/// A fresh join code: 20 random bytes as eight groups of four base32 characters.
pub fn new_join_code() -> Result<String, Failure> {
    let text = super::base32(&super::random(20)?);
    Ok(text
        .as_bytes()
        .chunks(4)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>()
        .join("-"))
}

// ---- controller --------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub name: String,
    pub fingerprint: String,
    pub public_key: String,
    pub address: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cluster {
    pub nodes: Vec<String>,
}

/// A group the operator wants: `flare orbit run --name NAME` takes its core and options
/// from here, and the fields are constraints for placement.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupSpec {
    pub name: String,
    /// A local path on the controller or `NODE:/absolute/path`.
    #[serde(alias = "package")]
    pub core: String,
    /// Serving options every rank loads with, as command-line words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub serving: Vec<String>,
    /// Rank zero's HTTP bind and request options, as command-line words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rank_zero: Vec<String>,
    /// Candidate nodes in rank order; empty lets placement choose from the pool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<String>,
    /// NVML indices every member uses on its node; empty lets placement choose.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub roce_ring: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_streams: Option<u8>,
    /// Serve over a chain in rank order; exclusive with `roce_ring`. A record without the field
    /// loads as not a chain.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub roce_chain: bool,
    /// Use NIC hardware hairpinning for `roce_ring` or `roce_chain` instead of host CPU proxy
    /// relaying. A record without the field preserves legacy CPU-proxy relaying.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub roce_hairpin: bool,
    /// Controller-local executable override; absent sends the controller's running binary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable: Option<PathBuf>,
    /// Controller-local publisher profiles used to verify the core before each launch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub publisher_keys: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_store: Option<PathBuf>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Orbit {
    /// The signed controller-set record every paired node holds.
    pub controllers: Option<Signed>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node: Vec<Node>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cluster: BTreeMap<String, Cluster>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub group: Vec<GroupSpec>,
}

impl GroupSpec {
    /// Canonical SHA-256 hex digest of this saved group definition for drift detection.
    pub fn digest(&self) -> String {
        let canonical = serde_json::json!({
            "name": &self.name,
            "core": &self.core,
            "serving": &self.serving,
            "rank_zero": &self.rank_zero,
            "nodes": &self.nodes,
            "gpus": &self.gpus,
            "roce_ring": self.roce_ring,
            "transfer_streams": self.transfer_streams,
            "roce_chain": self.roce_chain,
            "roce_hairpin": self.roce_hairpin,
            "executable": self.executable.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "publisher_keys": self
                .publisher_keys
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>(),
            "trust_store": self.trust_store.as_ref().map(|p| p.to_string_lossy().into_owned()),
        });
        super::hex(&super::sha256(canonical.to_string().as_bytes()))
    }
}

impl Node {
    pub fn key(&self) -> Result<PublicKey, Failure> {
        PublicKey::from_hex(&self.public_key)
    }
}

impl Orbit {
    pub fn default_path() -> PathBuf {
        home().join(".config/flare/orbit.toml")
    }

    pub fn default_key_path() -> PathBuf {
        home().join(".config/flare/orbit/controller.key")
    }

    pub fn load(path: &Path) -> Result<Self, Failure> {
        match fs::read_to_string(path) {
            Ok(text) => {
                let mut orbit: Self = toml::from_str(&text)
                    .map_err(|e| format!("invalid {}: {e}", path.display()))?;
                for group in &mut orbit.group {
                    let (serving, dropped_serving) =
                        flare_helios::runtime_core::policy::strip_retired_cli_flags(&group.serving);
                    let (rank_zero, dropped_rank_zero) =
                        flare_helios::runtime_core::policy::strip_retired_cli_flags(
                            &group.rank_zero,
                        );
                    let mut dropped = dropped_serving;
                    dropped.extend(dropped_rank_zero);
                    if !dropped.is_empty() {
                        eprintln!(
                            "warning: saved orbit group {:?} in {} contained retired CLI flags that were ignored: {}",
                            group.name,
                            path.display(),
                            dropped.join(", ")
                        );
                        group.serving = serving;
                        group.rank_zero = rank_zero;
                    }
                }
                Ok(orbit)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(format!("cannot read {}: {error}", path.display()).into()),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), Failure> {
        atomic_write_private(path, toml::to_string(self)?.as_bytes(), false)
    }

    pub fn controller_set(&self) -> Result<Option<ControllerSet>, Failure> {
        self.controllers
            .as_ref()
            .map(|record| record.verify(|_| true))
            .transpose()
    }

    pub fn node(&self, name: &str) -> Option<&Node> {
        self.node.iter().find(|n| n.name == name)
    }

    pub fn group(&self, name: &str) -> Option<&GroupSpec> {
        self.group.iter().find(|g| g.name == name)
    }

    pub fn save_group(&mut self, spec: GroupSpec) {
        if let Some(existing) = self.group.iter_mut().find(|group| group.name == spec.name) {
            *existing = spec;
        } else {
            self.group.push(spec);
        }
    }

    /// Record or update a node; a node is identified by its key.
    pub fn upsert(&mut self, node: Node) {
        if let Some(existing) = self
            .node
            .iter_mut()
            .find(|n| n.public_key == node.public_key)
        {
            *existing = node;
        } else {
            self.node.push(node);
        }
    }

    /// The nodes of a named cluster, in rank order; with no name, the orbit's only cluster.
    pub fn cluster(&self, name: Option<&str>) -> Result<(String, Vec<&Node>), Failure> {
        let (name, cluster) = match name {
            Some(name) => (
                name.to_owned(),
                self.cluster
                    .get(name)
                    .ok_or_else(|| format!("no cluster named {name} in the orbit file"))?,
            ),
            None if self.cluster.len() == 1 => {
                let (name, cluster) = self.cluster.iter().next().unwrap();
                (name.clone(), cluster)
            }
            None if self.cluster.is_empty() => {
                return Err(
                    "the orbit file defines no cluster; add [cluster.NAME] nodes = [...]".into(),
                );
            }
            None => {
                return Err("the orbit file defines several clusters; pass --cluster NAME".into());
            }
        };
        let nodes = cluster
            .nodes
            .iter()
            .map(|n| {
                self.node(n)
                    .ok_or_else(|| format!("cluster {name} names unknown node {n}").into())
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        if nodes.is_empty() {
            return Err(format!("cluster {name} lists no nodes").into());
        }
        Ok((name, nodes))
    }
}

/// Advisory exclusive sidecar lock guarding read-modify-write transactions on `orbit.toml`.
pub(crate) struct OrbitFileLock {
    _file: std::fs::File,
}

impl OrbitFileLock {
    pub(crate) fn acquire(orbit_path: &Path) -> Result<Self, Failure> {
        Self::acquire_suffix(orbit_path, ".lock")
    }

    pub(crate) fn acquire_suffix(orbit_path: &Path, suffix: &str) -> Result<Self, Failure> {
        Self::acquire_suffix_with(orbit_path, suffix, &super::INTERRUPTED)
    }

    fn acquire_suffix_with(
        orbit_path: &Path,
        suffix: &str,
        interrupted: &std::sync::atomic::AtomicBool,
    ) -> Result<Self, Failure> {
        use std::os::unix::fs::OpenOptionsExt;
        use std::os::unix::io::AsRawFd;

        if let Some(parent) = orbit_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut lock_os = orbit_path.as_os_str().to_os_string();
        lock_os.push(suffix);
        let lock_path = PathBuf::from(lock_os);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(&lock_path)?;
        let fd = file.as_raw_fd();
        let mut first_attempt = true;
        loop {
            // SAFETY: `fd` is an open file descriptor owned by `file`.
            // Non-blocking flock + short poll aborts cleanly even when signal handlers set SA_RESTART.
            let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                return Ok(Self { _file: file });
            }
            let err = std::io::Error::last_os_error();
            if first_attempt {
                first_attempt = false;
            } else if interrupted.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!(
                    "interrupted while waiting for lock {}",
                    lock_path.display()
                )
                .into());
            }
            if matches!(
                err.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) {
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            return Err(format!("cannot lock {}: {err}", lock_path.display()).into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_group_core_references_accept_the_legacy_field() {
        let group: GroupSpec =
            toml::from_str("name='saved'\npackage='/existing/model.safetensors'\n").unwrap();
        assert_eq!(group.core, "/existing/model.safetensors");
        let serialized = toml::to_string(&group).unwrap();
        assert!(serialized.contains("core ="));
        assert!(!serialized.contains("package ="));
    }

    #[test]
    fn join_codes_are_grouped_base32_and_expire() {
        let code = new_join_code().unwrap();
        assert_eq!(code.len(), 8 * 4 + 7, "{code}");
        assert!(code.split('-').all(|g| g.len() == 4));
        assert_eq!(
            join_key(&code),
            join_key(&code.to_lowercase().replace('-', " "))
        );
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        dir.set_join_code(&code, 60).unwrap();
        assert_eq!(dir.join_code().unwrap().unwrap().key, join_key(&code));
        dir.set_join_code(&code, 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(1100));
        assert!(dir.join_code().unwrap().is_none());
        assert_eq!(
            fs::metadata(&dir.root).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[test]
    fn orbit_files_round_trip_and_resolve_clusters() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("orbit.toml");
        let mut orbit = Orbit::load(&path).unwrap();
        assert!(orbit.node.is_empty());
        assert!(orbit.cluster(None).is_err());
        for name in ["a", "b"] {
            orbit.upsert(Node {
                name: name.into(),
                fingerprint: format!("f{name}"),
                public_key: name.repeat(64),
                address: format!("{name}:29900"),
            });
        }
        orbit.cluster.insert(
            "pair".into(),
            Cluster {
                nodes: vec!["b".into(), "a".into()],
            },
        );
        orbit.save(&path).unwrap();
        let loaded = Orbit::load(&path).unwrap();
        assert_eq!(loaded, orbit);
        let (name, nodes) = loaded.cluster(None).unwrap();
        assert_eq!(name, "pair");
        assert_eq!(
            nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(),
            ["b", "a"]
        );
        assert!(loaded.cluster(Some("other")).is_err());
    }

    #[test]
    fn persistent_group_definitions_survive_reload_and_update_by_name() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("orbit.toml");
        let mut orbit = Orbit::default();
        let mut group = GroupSpec {
            name: "service".into(),
            core: "node:/models/model.safetensors".into(),
            serving: vec!["--mtp-draft-tokens".into(), "5".into()],
            rank_zero: vec![
                "--host".into(),
                "0.0.0.0".into(),
                "--port".into(),
                "8001".into(),
            ],
            nodes: vec!["node".into()],
            gpus: vec![0],
            roce_ring: true,
            transfer_streams: Some(8),
            roce_chain: false,
            roce_hairpin: true,
            executable: Some("/bin/flare-pinned".into()),
            publisher_keys: vec!["/keys/publisher.json".into()],
            trust_store: Some("/keys/trust.toml".into()),
        };
        orbit.save_group(group.clone());
        orbit.save(&path).unwrap();
        let mut reloaded = Orbit::load(&path).unwrap();
        assert_eq!(reloaded.group("service"), Some(&group));
        group.serving = vec!["--mtp-draft-tokens".into(), "0".into()];
        reloaded.save_group(group.clone());
        reloaded.save(&path).unwrap();
        let reloaded = Orbit::load(&path).unwrap();
        assert_eq!(reloaded.group.len(), 1);
        assert_eq!(reloaded.group("service"), Some(&group));
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let manual: GroupSpec =
            toml::from_str("name = 'manual'\ncore = '/model.safetensors'").unwrap();
        assert!(manual.executable.is_none());
        let legacy_ring: GroupSpec =
            toml::from_str("name = 'legacy'\ncore = '/model.safetensors'\nroce_ring = true")
                .unwrap();
        assert!(legacy_ring.roce_ring && !legacy_ring.roce_hairpin);
    }

    #[test]
    fn orbit_file_lock_takes_uncontended_lock_before_honoring_interrupt() {
        let temp = tempfile::tempdir().unwrap();
        let orbit_path = temp.path().join("orbit.toml");
        let interrupted = std::sync::atomic::AtomicBool::new(true);
        let lock = OrbitFileLock::acquire_suffix_with(&orbit_path, ".lock", &interrupted)
            .expect("an uncontended lock succeeds before the pending interrupt is observed");
        drop(lock);
    }

    #[test]
    fn orbit_file_lock_aborts_while_waiting_when_interrupted() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let temp = tempfile::tempdir().unwrap();
        let orbit_path = temp.path().join("orbit.toml");
        let flag = Arc::new(AtomicBool::new(false));
        let held = OrbitFileLock::acquire_suffix_with(&orbit_path, ".lock", &flag).unwrap();
        let wait_path = orbit_path.clone();
        let wait_flag = Arc::clone(&flag);
        let started = Arc::new(std::sync::Barrier::new(2));
        let started_child = Arc::clone(&started);
        let waiter = std::thread::spawn(move || {
            started_child.wait();
            OrbitFileLock::acquire_suffix_with(&wait_path, ".lock", &wait_flag)
        });
        started.wait();
        std::thread::sleep(std::time::Duration::from_millis(30));
        flag.store(true, Ordering::Relaxed);
        let result = waiter.join().unwrap();
        drop(held);
        let err = match result {
            Ok(_) => panic!("lock wait must abort when interrupted"),
            Err(err) => err.to_string(),
        };
        assert!(err.contains("interrupted"), "unexpected error: {err}");
    }

    #[test]
    fn orbit_load_strips_retired_cli_flags_from_saved_groups_preserving_live_options() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("orbit.toml");
        fs::write(
            &path,
            r#"
[[group]]
name = "legacy-service"
core = "/models/demo.safetensors"
serving = ["--max-concurrency", "8", "--mtp-verification-token-budget", "32", "--mtp-adaptive-verification-alpha=0.8", "--kv-cache-limit", "concurrency"]
rank_zero = ["--port", "8080", "--scheduler-terminal-value", "256", "--scheduler-prefill-tail-merge=true", "--host", "0.0.0.0"]
"#,
        )
        .unwrap();
        let loaded = Orbit::load(&path).unwrap();
        let group = loaded.group("legacy-service").unwrap();
        assert_eq!(
            group.serving,
            vec!["--max-concurrency", "8", "--kv-cache-limit", "concurrency"]
        );
        assert_eq!(
            group.rank_zero,
            vec!["--port", "8080", "--host", "0.0.0.0"]
        );
    }
}
