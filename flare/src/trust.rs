/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Publisher acceptance and the persistent signing-key trust store.
//!
//! Core review reads its claim, resolves the signer through the publisher repository,
//! verifies signatures, and returns the publisher, source, and license for disclosure.
//! Explicit consent must match the signed fingerprint and publisher namespace. Remembered
//! acceptance suppresses first-use prompting; it never skips the repository check.

#[cfg(unix)]
use std::fs::OpenOptions;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use flare_helios::runtime_core::{AuthorizedCore, CoreClaim, Publisher, VerifiedCore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::identity::{self, Resolution};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SLOT_SIZE: usize = 65536;

pub fn publishers(
    paths: &[PathBuf],
    development: bool,
    home: impl FnOnce() -> io::Result<PathBuf>,
) -> Result<Vec<Publisher>> {
    let default;
    let paths = if development && paths.is_empty() {
        default = home()?.join(".config/flare/development-publisher.json");
        if !default.try_exists()? {
            return Ok(Vec::new());
        }
        std::slice::from_ref(&default)
    } else {
        paths
    };
    let mut publishers = Vec::new();
    for path in paths {
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|error| format!("cannot read publisher profile {}: {error}", path.display()))?
            .take((SLOT_SIZE + 1) as u64)
            .read_to_end(&mut bytes)?;
        if bytes.len() > SLOT_SIZE {
            return Err(
                format!("publisher profile file exceeds 64 KiB: {}", path.display()).into(),
            );
        }
        publishers.extend(
            serde_json::from_slice::<Vec<Publisher>>(&bytes).map_err(|error| {
                format!("invalid publisher profile {}: {error}", path.display())
            })?,
        );
    }
    unique_profiles(publishers)
}

fn unique_profiles(publishers: Vec<Publisher>) -> Result<Vec<Publisher>> {
    // One key may be listed under several namespaces: a publisher promoting a core keeps the
    // key and changes the namespace. Identity is the (key, namespace) pair, so a differing display
    // name for the same pair is the only real conflict; namespaces never merge into one another.
    let mut unique = std::collections::HashMap::new();
    let mut result = Vec::new();
    for publisher in publishers {
        publisher.validate()?;
        let identity = (publisher.fingerprint(), publisher.namespace.clone());
        if let Some(previous) = unique.insert(identity, publisher.clone()) {
            if previous != publisher {
                return Err(
                    "conflicting identities for the same publisher key and namespace".into(),
                );
            }
        } else {
            result.push(publisher);
        }
    }
    Ok(result)
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Store {
    trusted: Vec<Entry>,
    /// Imported verification profiles do not grant execution acceptance or establish identity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    imported: Vec<Publisher>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    fingerprint: String,
    namespace: String,
    /// The verification key, remembered so later loads verify signatures without a profile or
    /// a network request. Entries recorded before it was stored lack it and use profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    public_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    /// How the key's identity was established at acceptance: `huggingface.co` when the
    /// publisher's repository listed it, otherwise `profile`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    identity: Option<String>,
}
impl Entry {
    fn profile(&self) -> Option<Publisher> {
        let key = self.public_key.as_deref()?;
        let mut public_key = [0u8; 32];
        for (byte, pair) in public_key.iter_mut().zip(key.as_bytes().chunks(2)) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
        }
        Some(Publisher {
            name: self
                .name
                .clone()
                .unwrap_or_else(|| "Remembered signer".into()),
            namespace: self.namespace.clone(),
            public_key,
            development: self.namespace == "local-development",
        })
    }
}
/// Imported and accepted public profiles. Acceptance entries without a stored key are omitted.
pub fn trusted_profiles(store: Option<&Path>) -> Result<Vec<Publisher>> {
    let store = load_store(&store_path(store)?)?;
    let mut profiles = store.imported;
    for profile in store.trusted.iter().filter_map(Entry::profile) {
        if !profiles.iter().any(|imported| {
            imported.fingerprint() == profile.fingerprint()
                && imported.namespace == profile.namespace
        }) {
            profiles.push(profile);
        }
    }
    Ok(profiles)
}

/// A stored verification profile for the claim's signer and namespace, including imports
/// that have not been accepted for execution.
pub fn remembered_profile(claim: &CoreClaim, store: Option<&Path>) -> Result<Option<Publisher>> {
    let store = load_store(&store_path(store)?)?;
    Ok(store
        .trusted
        .iter()
        .find(|e| e.fingerprint == claim.signer && e.namespace == claim.namespace)
        .and_then(Entry::profile)
        .or_else(|| {
            store.imported.into_iter().find(|profile| {
                profile.fingerprint() == claim.signer && profile.namespace == claim.namespace
            })
        }))
}
fn fingerprint_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[cfg(unix)]
fn format_home_directory_error(error: io::Error) -> String {
    if error.raw_os_error().is_some() {
        format!("cannot resolve home directory: {error}; specify --trust-store")
    } else {
        format!("{error}; specify --trust-store")
    }
}
fn store_path(given: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = given {
        return Ok(path.to_owned());
    }
    #[cfg(windows)]
    return Ok(crate::windows::trust_path()?);
    #[cfg(unix)]
    {
        let home =
            crate::environment::home_directory().map_err(format_home_directory_error)?;
        Ok(home.join(".config/flare/trust.toml"))
    }
}
fn load_store(path: &Path) -> Result<Store> {
    let bytes = match fs::read_to_string(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Store::default()),
        Err(error) => return Err(error.into()),
    };
    let store: Store = toml::from_str(&bytes)?;
    if store.imported.len() > 256 {
        return Err("the publisher-profile limit has been reached".into());
    }
    let mut imported = std::collections::HashSet::new();
    for profile in &store.imported {
        profile.validate()?;
        if !imported.insert((profile.fingerprint(), &profile.namespace)) {
            return Err("duplicate imported publisher profile".into());
        }
    }
    let mut seen = std::collections::HashSet::new();
    for entry in &store.trusted {
        if !fingerprint_valid(&entry.fingerprint)
            || !seen.insert((&entry.fingerprint, &entry.namespace))
            || entry
                .identity
                .as_deref()
                .is_some_and(|i| !matches!(i, "huggingface.co" | "profile"))
        {
            return Err("invalid or duplicate trust-store entry".into());
        }
        match entry.profile() {
            Some(profile) => {
                profile.validate()?;
                // The remembered key must be the one the fingerprint names.
                if hex(&Sha256::digest(profile.public_key)) != entry.fingerprint {
                    return Err("trust-store entry key does not match its fingerprint".into());
                }
            }
            None if entry.public_key.is_some() => {
                return Err("invalid trust-store entry key".into());
            }
            None => Publisher {
                development: false,
                name: "trust entry".into(),
                namespace: entry.namespace.clone(),
                public_key: [1; 32],
            }
            .validate()?,
        }
    }
    Ok(store)
}
fn modify(path: &Path, update: impl FnOnce(&mut Store) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut lock_name = path.as_os_str().to_owned();
    lock_name.push(".lock");
    // The lock serializes read/modify/rename across concurrent startup processes.
    let _lock = crate::file_lock::FileLock::exclusive(Path::new(&lock_name))?;
    let mut store = load_store(path)?;
    update(&mut store)?;
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    #[cfg(windows)]
    let mut output = crate::windows::private_file(&temporary, true)?;
    #[cfg(unix)]
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        output.write_all(toml::to_string(&store)?.as_bytes())?;
        output.sync_all()?;
        drop(output);
        #[cfg(unix)]
        {
            fs::rename(&temporary, path)?;
            File::open(parent)?.sync_all()?;
        }
        #[cfg(windows)]
        crate::windows::replace(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub(crate) fn import_profile(profile: &Publisher, given: Option<&Path>) -> Result<()> {
    profile.validate()?;
    modify(&store_path(given)?, |store| {
        store.imported.retain(|previous| {
            previous.fingerprint() != profile.fingerprint()
                || previous.namespace != profile.namespace
        });
        if store.imported.len() >= 256 {
            return Err("the publisher-profile limit has been reached".into());
        }
        store.imported.push(profile.clone());
        Ok(())
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// How the signing key's identity was established for the disclosure.
#[derive(Debug, Clone, Serialize)]
pub enum Identity {
    /// The publisher's repository lists this key under the claimed namespace.
    Verified,
    /// Signatures verify against a local profile; the publisher's repository did not confirm it.
    Unverified(String),
    Development,
}

/// Everything a core claim establishes before acceptance: the exact claim, the profiles that
/// can verify its signatures, the resolved publisher identity (including revocation), and the
/// remembered trust entry. Acquisition uses this to authenticate a core and bind its metadata
/// without accepting terms or decoding executables; acceptance requires `Review::accept`.
pub struct ResolvedIdentity {
    pub claim: CoreClaim,
    pub profiles: Vec<Publisher>,
    identity: Identity,
    remembered: Option<Entry>,
    /// Trust store this resolution read, where acceptance is recorded.
    pub store_path: PathBuf,
}

pub fn resolve_identity(
    root: &Path,
    publisher_keys: &[PathBuf],
    hub: &crate::options::HubOptions,
    trust_store: Option<&Path>,
) -> Result<ResolvedIdentity> {
    resolve_identity_with(root, publisher_keys, &[], hub, trust_store)
}

/// Resolve identity with profiles carried in an authenticated request. Profiles
/// are public keys, never private material or controller-local paths.
pub fn resolve_identity_with(
    root: &Path,
    publisher_keys: &[PathBuf],
    supplied: &[Publisher],
    hub: &crate::options::HubOptions,
    trust_store: Option<&Path>,
) -> Result<ResolvedIdentity> {
    let claim = CoreClaim::read(root)?;
    resolve_identity_for_claim(claim, publisher_keys, supplied, hub, trust_store)
}

/// Resolve publisher identity from a claim already extracted from primary metadata.
pub fn resolve_identity_for_claim(
    claim: CoreClaim,
    publisher_keys: &[PathBuf],
    supplied: &[Publisher],
    hub: &crate::options::HubOptions,
    trust_store: Option<&Path>,
) -> Result<ResolvedIdentity> {
    let path = store_path(trust_store)?;
    let store = load_store(&path)?;
    let remembered = store
        .trusted
        .iter()
        .find(|e| e.fingerprint == claim.signer && e.namespace == claim.namespace)
        .cloned();
    let mut profiles = publishers(
        publisher_keys,
        claim.development,
        crate::environment::home_directory,
    )?;
    profiles.extend(supplied.iter().cloned());
    let mut profiles = unique_profiles(profiles)?;
    for profile in &store.imported {
        if !profiles.iter().any(|existing| {
            existing.fingerprint() == profile.fingerprint()
                && existing.namespace == profile.namespace
        }) {
            profiles.push(profile.clone());
        }
    }
    // The publisher's repository is consulted on every load that is not offline, so a key the
    // publisher removed from publisher.json stops loading everywhere, remembered or not. When it
    // cannot be consulted, a previously confirmed identity stands.
    let confirmed_earlier = remembered
        .as_ref()
        .is_some_and(|e| e.identity.as_deref() == Some("huggingface.co"));
    let identity = if claim.development {
        Identity::Development
    } else {
        match identity::resolve(&claim, hub)? {
            Resolution::Verified(profile) => {
                profiles.push(profile);
                Identity::Verified
            }
            _ if confirmed_earlier => Identity::Verified,
            Resolution::Absent => {
                Identity::Unverified(format!("no publisher.json at {}", claim.official_source))
            }
            Resolution::Unreachable(reason) => Identity::Unverified(format!(
                "{}: {reason}",
                identity::profile_url(&claim.official_source)
            )),
        }
    };
    // The remembered key verifies signatures only when no fresher profile names the same key and
    // namespace, so a publisher changing its display name does not conflict with what was
    // remembered, and a key promoted to another namespace still needs a profile for that
    // namespace.
    if !profiles
        .iter()
        .any(|p| p.fingerprint() == claim.signer && p.namespace == claim.namespace)
    {
        if let Some(profile) = remembered.as_ref().and_then(Entry::profile) {
            profiles.push(profile);
        }
    }
    Ok(ResolvedIdentity {
        claim,
        profiles,
        identity,
        remembered,
        store_path: path,
    })
}

/// Metadata and publisher identity retained until the caller makes a trust decision.
pub struct Review {
    core: VerifiedCore,
    resolved: ResolvedIdentity,
    pub disclosure: Disclosure,
    pub selected_deployment: Option<flare_helios::runtime_core::SelectedDeployment>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Disclosure {
    pub fingerprint: String,
    pub namespace: String,
    pub publisher: String,
    pub official_source: String,
    pub license_name: Option<String>,
    pub license_url: Option<String>,
    pub identity: Identity,
    pub remembered: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ReviewOptions {
    pub publisher_keys: Vec<PathBuf>,
    pub profiles: Vec<Publisher>,
    pub hub: crate::options::HubOptions,
    pub trust_store: Option<PathBuf>,
    pub rank: Option<usize>,
    pub tensor_parallel: Option<u32>,
    pub deployment_id: Option<String>,
    pub capability_selection: Option<flare_helios::runtime_core::CapabilitySelection>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Acceptance {
    pub fingerprint: String,
    pub namespace: String,
}

/// Authenticate signed metadata and disclose identity without accepting terms or reading stdin.
pub(crate) fn review_key_profile(root: &Path, options: &ReviewOptions) -> Result<Disclosure> {
    use flare_helios::core::{protection, reader};
    use flare_helios::runtime_core::{CoreFormat, NativeResources, verify_legacy_metadata};
    let format = NativeResources::core_format(root)?;
    let resolved = resolve_identity_with(
        root,
        &options.publisher_keys,
        &options.profiles,
        &options.hub,
        options.trust_store.as_deref(),
    )?;
    match format {
        CoreFormat::Payload => {
            let metadata = reader::Metadata::open(root)?;
            let verified = protection::verify_metadata(
                &metadata,
                &resolved.profiles,
                protection::Selection::Catalog,
            )?;
            let publisher = verified
                .core()
                .publisher
                .as_ref()
                .ok_or("core has no publisher metadata")?;
            Ok(Disclosure {
                fingerprint: verified.publisher().fingerprint(),
                namespace: publisher.namespace.clone(),
                publisher: verified.publisher().name.clone(),
                official_source: publisher.official_source.clone(),
                license_name: (!publisher.license_name.is_empty())
                    .then(|| publisher.license_name.clone()),
                license_url: (!publisher.license_link.is_empty())
                    .then(|| publisher.license_link.clone()),
                identity: resolved.identity,
                remembered: resolved.remembered.is_some(),
            })
        }
        CoreFormat::Legacy => {
            let verified = verify_legacy_metadata(root, &resolved.profiles, options.rank)?;
            Ok(Disclosure {
                fingerprint: verified.publisher.fingerprint(),
                namespace: verified.publisher.namespace.clone(),
                publisher: verified.publisher.name,
                official_source: verified.official_source,
                license_name: verified
                    .license
                    .as_ref()
                    .and_then(|license| (!license.name.is_empty()).then(|| license.name.clone())),
                license_url: verified
                    .license
                    .as_ref()
                    .and_then(|license| (!license.link.is_empty()).then(|| license.link.clone())),
                identity: resolved.identity,
                remembered: resolved.remembered.is_some(),
            })
        }
    }
}

/// Read the authenticated model ID and serving aliases from a core's catalog before
/// selecting a deployment so model-scoped configuration defaults can apply first.
pub fn catalog_model_names(root: &Path, options: &ReviewOptions) -> Result<Vec<String>> {
    let resolved = resolve_identity_with(
        root,
        &options.publisher_keys,
        &options.profiles,
        &options.hub,
        options.trust_store.as_deref(),
    )?;
    VerifiedCore::catalog_model_names(root, &resolved.profiles).map_err(|e| e.to_string().into())
}

/// Authenticate the selected core, retaining its resource owners until consent.
pub fn review(root: &Path, options: &ReviewOptions) -> Result<Review> {
    let resolved = resolve_identity_with(
        root,
        &options.publisher_keys,
        &options.profiles,
        &options.hub,
        options.trust_store.as_deref(),
    )?;
    let is_payload = matches!(
        flare_helios::runtime_core::NativeResources::core_format(root),
        Ok(flare_helios::runtime_core::CoreFormat::Payload)
    );
    let rank_u32 = options
        .rank
        .map(u32::try_from)
        .transpose()
        .map_err(|_| "rank exceeds the core rank domain")?;
    let (core, selected_deployment) = if let Some(deployment_id) = &options.deployment_id {
        if !is_payload {
            return Err("--deployment applies only to payload-format cores".into());
        }
        let verified =
            VerifiedCore::open_deployment_id(root, &resolved.profiles, deployment_id, rank_u32)?;
        if let Some(expected_tp) = options.tensor_parallel {
            let actual_tp = verified
                .identity()
                .map_err(|e| e.to_string())?
                .tensor_parallel;
            if actual_tp > 0 && actual_tp != expected_tp {
                return Err(format!(
                    "deployment {deployment_id:?} has tensor-parallel size {actual_tp}, but --tensor-parallel requested {expected_tp}"
                )
                .into());
            }
        }
        (verified, None)
    } else if let Some(selection) = &options.capability_selection {
        VerifiedCore::open_for_capabilities(
            root,
            &resolved.profiles,
            selection,
            options.tensor_parallel,
            options.rank,
        )?
    } else if let Some(size) = options.tensor_parallel
        && is_payload
    {
        (
            VerifiedCore::open_tensor_parallel(root, &resolved.profiles, size, rank_u32)?,
            None,
        )
    } else {
        (VerifiedCore::open(root, &resolved.profiles, options.rank)?, None)
    };
    let disclosure = Disclosure {
        fingerprint: resolved.claim.signer.clone(),
        namespace: resolved.claim.namespace.clone(),
        publisher: core.publisher().name.clone(),
        official_source: core.official_source().to_owned(),
        license_name: core.license().map(|license| license.name.clone()),
        license_url: core.license().map(|license| license.link.clone()),
        identity: resolved.identity.clone(),
        remembered: resolved.remembered.is_some(),
    };
    Ok(Review {
        core,
        resolved,
        disclosure,
        selected_deployment,
    })
}

impl Review {
    pub fn core(&self) -> &VerifiedCore {
        &self.core
    }

    /// Verify and authorize a reviewed core without writing to the persistent trust store.
    pub fn authorize_without_persisting(
        self,
        acceptance: &Acceptance,
        verify_weights: bool,
        verify_payloads: bool,
        progress: Option<&flare_helios::startup::StartupProgress>,
    ) -> Result<(AuthorizedCore, Publisher)> {
        if acceptance.fingerprint != self.resolved.claim.signer
            || acceptance.namespace != self.resolved.claim.namespace
        {
            return Err("publisher acceptance must exactly match the authenticated fingerprint and namespace".into());
        }
        let publisher = self.core.publisher().clone();
        let authorized = self.core.authorize_with_progress(
            &acceptance.namespace,
            verify_weights,
            verify_payloads,
            progress,
        )?;
        Ok((authorized, publisher))
    }

    /// Bind explicit consent to the authenticated fingerprint and exact signed namespace.
    pub fn accept(
        self,
        acceptance: &Acceptance,
        verify_weights: bool,
        verify_payloads: bool,
        progress: Option<&flare_helios::startup::StartupProgress>,
    ) -> Result<(AuthorizedCore, Publisher)> {
        let (authorized, publisher, pending) =
            self.accept_deferred(acceptance, verify_weights, verify_payloads, progress)?;
        pending.persist()?;
        Ok((authorized, publisher))
    }

    /// Verify the same consent and payloads as `accept`, deferring only the store update.
    /// Drop the pending acceptance if the rest of the deployment fails validation.
    pub fn accept_deferred(
        self,
        acceptance: &Acceptance,
        verify_weights: bool,
        verify_payloads: bool,
        progress: Option<&flare_helios::startup::StartupProgress>,
    ) -> Result<(AuthorizedCore, Publisher, PendingAcceptance)> {
        let identity_label = match self.resolved.identity {
            Identity::Verified => "huggingface.co",
            _ => "profile",
        };
        let remembered = self.resolved.remembered.clone();
        let store_path = self.resolved.store_path.clone();
        let (authorized, publisher) = self.authorize_without_persisting(
            acceptance,
            verify_weights,
            verify_payloads,
            progress,
        )?;
        let entry = Entry {
            fingerprint: acceptance.fingerprint.clone(),
            namespace: acceptance.namespace.clone(),
            public_key: Some(hex(&publisher.public_key)),
            name: Some(publisher.name.clone()),
            identity: Some(identity_label.into()),
        };
        let current = remembered.as_ref().is_some_and(|previous| {
            previous.public_key == entry.public_key
                && previous.name == entry.name
                && previous.identity == entry.identity
        });
        let pending = PendingAcceptance {
            store_path,
            entry: (!current).then_some(entry),
        };
        Ok((authorized, publisher, pending))
    }
}

/// A verified publisher acceptance bound to its original trust store.
#[must_use]
pub struct PendingAcceptance {
    store_path: PathBuf,
    entry: Option<Entry>,
}

impl PendingAcceptance {
    /// Record the verified acceptance if the store needs an update.
    pub fn persist(self) -> Result<()> {
        if let Some(entry) = self.entry {
            modify(&self.store_path, |store| {
                store.trusted.retain(|previous| {
                    !(previous.fingerprint == entry.fingerprint
                        && previous.namespace == entry.namespace)
                });
                store.trusted.push(entry);
                Ok(())
            })?;
        }
        Ok(())
    }
}

pub fn revoke(fingerprint: &str, given: Option<&Path>) -> Result<()> {
    if !fingerprint_valid(fingerprint) {
        return Err("a full lowercase SHA-256 fingerprint is required".into());
    }
    modify(&store_path(given)?, |store| {
        store
            .trusted
            .retain(|entry| entry.fingerprint != fingerprint);
        store
            .imported
            .retain(|profile| profile.fingerprint() != fingerprint);
        Ok(())
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn development_publisher() -> Publisher {
        Publisher {
            name: "Local development signer".into(),
            namespace: "local-development".into(),
            public_key: [7; 32],
            development: true,
        }
    }

    #[test]
    fn imported_profiles_are_deduplicated_and_revoked_without_accepting_execution() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trust.toml");
        let publisher = development_publisher();
        fs::write(&path, "trusted = []\n").unwrap();
        assert!(trusted_profiles(Some(&path)).unwrap().is_empty());
        import_profile(&publisher, Some(&path)).unwrap();
        import_profile(&publisher, Some(&path)).unwrap();
        let store = load_store(&path).unwrap();
        assert!(store.trusted.is_empty());
        assert_eq!(store.imported, vec![publisher.clone()]);
        assert_eq!(
            trusted_profiles(Some(&path)).unwrap(),
            vec![publisher.clone()]
        );
        revoke(&publisher.fingerprint(), Some(&path)).unwrap();
        assert!(trusted_profiles(Some(&path)).unwrap().is_empty());
        assert!(load_store(&path).unwrap().trusted.is_empty());
    }

    #[test]
    fn supplied_profiles_take_precedence_over_imported_display_names() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("trust.toml");
        let publisher = development_publisher();
        import_profile(&publisher, Some(&path)).unwrap();
        let empty = directory.path().join("empty.json");
        fs::write(&empty, "[]").unwrap();
        let claim = CoreClaim {
            signer: publisher.fingerprint(),
            namespace: publisher.namespace.clone(),
            official_source: "local-development".into(),
            development: true,
        };
        let mut supplied = publisher;
        supplied.name = "Preparation host signer".into();
        let resolved = resolve_identity_for_claim(
            claim,
            &[empty],
            std::slice::from_ref(&supplied),
            &crate::options::HubOptions {
                offline: true,
                ..Default::default()
            },
            Some(&path),
        )
        .unwrap();
        assert_eq!(resolved.profiles, vec![supplied]);
        assert!(resolved.remembered.is_none());
    }

    #[test]
    fn development_cores_find_the_default_public_profile() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join(".config/flare/development-publisher.json");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let publisher = development_publisher();
        fs::write(&path, serde_json::to_vec(&[&publisher]).unwrap()).unwrap();
        assert_eq!(
            publishers(&[], true, || Ok(home.path().to_owned())).unwrap(),
            vec![publisher]
        );
    }

    #[test]
    fn one_key_may_hold_several_namespaces_but_not_conflicting_identities() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("publisher.json");
        let mut second = development_publisher();
        second.name = "Example".into();
        second.namespace = "example".into();
        second.development = false;
        let mut promoted = second.clone();
        promoted.namespace = "example-next".into();
        fs::write(&path, serde_json::to_vec(&[&second, &promoted]).unwrap()).unwrap();
        assert_eq!(
            publishers(std::slice::from_ref(&path), false, || unreachable!()).unwrap(),
            vec![second.clone(), promoted]
        );
        // The same key and namespace with different attributes is one ambiguity, not two profiles.
        let mut renamed = second.clone();
        renamed.name = "Someone Else".into();
        fs::write(&path, serde_json::to_vec(&[&second, &renamed]).unwrap()).unwrap();
        assert!(publishers(std::slice::from_ref(&path), false, || unreachable!()).is_err());
    }

    #[test]
    fn explicit_profiles_and_production_cores_skip_the_default_lookup() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("publisher.json");
        let publisher = development_publisher();
        fs::write(&path, serde_json::to_vec(&[&publisher]).unwrap()).unwrap();
        for development in [false, true] {
            assert_eq!(
                publishers(std::slice::from_ref(&path), development, || {
                    panic!("explicit profiles must not resolve the default directory")
                })
                .unwrap(),
                vec![publisher.clone()]
            );
        }
        assert!(
            publishers(&[], false, || {
                panic!("production cores must not resolve the default directory")
            })
            .unwrap()
            .is_empty()
        );
        fs::write(&path, b"[]").unwrap();
        assert!(
            publishers(std::slice::from_ref(&path), true, || {
                panic!("an empty explicit profile must not trigger the default lookup")
            })
            .unwrap()
            .is_empty()
        );
        fs::remove_file(&path).unwrap();
        assert!(
            publishers(&[path], true, || {
                panic!("a missing explicit profile must not trigger the default lookup")
            })
            .is_err()
        );
    }

    #[test]
    fn a_missing_development_profile_leaves_other_keys_available() {
        let home = tempfile::tempdir().unwrap();
        assert!(
            publishers(&[], true, || Ok(home.path().to_owned()))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn malformed_and_oversized_defaults_report_the_profile_path() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join(".config/flare/development-publisher.json");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        for (bytes, message) in [
            (b"not json".to_vec(), "invalid publisher profile"),
            (vec![b' '; SLOT_SIZE + 1], "exceeds 64 KiB"),
        ] {
            fs::write(&path, bytes).unwrap();
            let error = publishers(&[], true, || Ok(home.path().to_owned()))
                .unwrap_err()
                .to_string();
            assert!(error.contains(message), "{error}");
            assert!(error.contains(path.to_str().unwrap()), "{error}");
        }
    }

    #[test]
    fn default_profiles_validate_keys_and_reject_conflicting_identities() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join(".config/flare/development-publisher.json");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let publisher = development_publisher();
        let mut invalid = publisher.clone();
        invalid.public_key = [0; 32];
        fs::write(&path, serde_json::to_vec(&[invalid]).unwrap()).unwrap();
        assert!(publishers(&[], true, || Ok(home.path().to_owned())).is_err());
        let mut conflicting = publisher.clone();
        conflicting.name = "Another signer".into();
        fs::write(
            &path,
            serde_json::to_vec(&[publisher, conflicting]).unwrap(),
        )
        .unwrap();
        let error = publishers(&[], true, || Ok(home.path().to_owned()))
            .unwrap_err()
            .to_string();
        assert!(error.contains("conflicting identities"), "{error}");
    }

    #[test]
    fn review_key_profile_rejects_unknown_container_format() {
        use std::io::Write as _;
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("model.safetensors");
        let mut header = serde_json::to_vec(&serde_json::json!({
            "__metadata__": {"format": "unknown-format"},
            "flare.payload": {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]},
        }))
        .unwrap();
        header.resize(4088, b' ');
        let mut file = std::fs::File::create(&file_path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        drop(file);
        let options = ReviewOptions {
            trust_store: Some(dir.path().join("trust.toml")),
            ..Default::default()
        };
        for root in [file_path.as_path(), dir.path()] {
            let err = review_key_profile(root, &options).unwrap_err();
            assert!(
                err.to_string().contains("not a Flare safetensors core"),
                "{err}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn format_home_directory_error_handles_os_and_validation_errors() {
        let os_msg = format_home_directory_error(io::Error::from_raw_os_error(libc::EMFILE));
        assert!(
            os_msg.starts_with("cannot resolve home directory: "),
            "unexpected OS error format: {os_msg}"
        );
        assert!(os_msg.ends_with("; specify --trust-store"));
        assert!(!os_msg.contains("(("));

        let val_msg = format_home_directory_error(io::Error::other(
            "cannot resolve home directory for UID 65432: missing",
        ));
        assert_eq!(
            val_msg,
            "cannot resolve home directory for UID 65432: missing; specify --trust-store"
        );
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn concurrent_updates_preserve_entries_and_replace_existing_files() {
        let directory =
            std::env::temp_dir().join(format!("flare-trust-用户-{}", std::process::id()));
        let path = directory.join("trust.toml");
        std::thread::scope(|scope| {
            for index in 0..8 {
                let path = &path;
                scope.spawn(move || {
                    modify(path, |store| {
                        store.trusted.push(Entry {
                            fingerprint: format!("{index:064x}"),
                            namespace: "test-publisher".into(),
                            public_key: None,
                            name: None,
                            identity: None,
                        });
                        Ok(())
                    })
                    .unwrap()
                });
            }
        });
        assert_eq!(load_store(&path).unwrap().trusted.len(), 8);
        modify(&path, |store| {
            store.trusted.clear();
            Ok(())
        })
        .unwrap();
        assert!(load_store(&path).unwrap().trusted.is_empty());
        fs::remove_dir_all(directory).unwrap();
    }

}
