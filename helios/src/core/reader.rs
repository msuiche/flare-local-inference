/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pinned primary metadata and payload resolution for selected deployments.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

use prost::Message;

use super::{
    PayloadId,
    container::{self, Container, Slice},
    invalid,
    protection::{BodyStore, VerifiedCore},
    schema::{self, Catalog, wire},
};
use crate::Result;
use ring::digest;

pub const MANIFEST: &str = "flare.manifest";
pub const LOCATIONS: &str = "flare.locations";
/// Reserved legacy primary tensor name ignored on read and omitted on assembly.
pub const LEGACY_DERIVATIONS: &str = "flare.derivations";
/// Prefix for external zstd-compressed signed metadata body tensors in the primary container.
pub const EXTERNAL_BODY_PREFIX: &str = "flare.body.";

/// True when `name` is reserved for primary container metadata or alignment padding.
pub fn is_reserved_primary_tensor(name: &str) -> bool {
    name == MANIFEST
        || name == LOCATIONS
        || name == LEGACY_DERIVATIONS
        || name.starts_with(EXTERNAL_BODY_PREFIX)
        || name.starts_with(container::ALIGNMENT_PREFIX)
}

/// Deterministic primary tensor name for one SHA-256-referenced external metadata body.
pub fn external_body_tensor(sha256: &[u8; 32]) -> String {
    format!("{EXTERNAL_BODY_PREFIX}{}", PayloadId::from_bytes(*sha256))
}

impl BodyStore for Container {
    fn read_body(&self, sha256: &[u8; 32], stored_nbytes: u64) -> Result<Vec<u8>> {
        if stored_nbytes == 0 || stored_nbytes > schema::MAX_BODY as u64 {
            return Err(invalid("external metadata body length exceeds its limit"));
        }
        let name = external_body_tensor(sha256);
        let slice = self.tensor(&name)?;
        if slice.len() != stored_nbytes {
            return Err(invalid(
                "external metadata body tensor length differs from its declaration",
            ));
        }
        let mut bytes = vec![0u8; stored_nbytes as usize];
        slice.read_at(0, &mut bytes)?;
        Ok(bytes)
    }
}

/// Primary metadata is untrusted until its envelope has been authenticated.
pub struct Metadata {
    pub path: PathBuf,
    pub envelope: Vec<u8>,
    pub locations: wire::LocationSet,
    primary: Arc<Container>,
}

/// The declared `__metadata__.format` of a safetensors header, read leniently within the largest
/// header this crate supports. Format dispatch uses this hint; the selected parser still validates
/// the complete framing and applies its own limits. Returns `None` for a header that cannot be
/// read or parsed, leaving the error to that parser.
pub fn declared_format(path: &Path) -> Result<Option<String>> {
    use std::io::{ErrorKind, Read as _};
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut prefix = [0u8; 8];
    if let Err(error) = file.read_exact(&mut prefix) {
        return if error.kind() == ErrorKind::UnexpectedEof {
            Ok(None)
        } else {
            Err(error.to_string().into())
        };
    }
    let length = u64::from_le_bytes(prefix);
    if length == 0 || length > container::MAX_HEADER {
        return Ok(None);
    }
    let mut header = vec![0u8; length as usize];
    if let Err(error) = file.read_exact(&mut header) {
        return if error.kind() == ErrorKind::UnexpectedEof {
            Ok(None)
        } else {
            Err(error.to_string().into())
        };
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&header) else {
        return Ok(None);
    };
    Ok(value
        .get("__metadata__")
        .and_then(|metadata| metadata.get("format"))
        .and_then(|format| format.as_str())
        .map(str::to_owned))
}

impl Metadata {
    pub fn open(path: &Path) -> Result<Self> {
        let path = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        let primary = Arc::new(Container::open(&path)?);
        if primary.format() != container::PAYLOAD_FORMAT {
            return Err(invalid("expected a payload-format model core"));
        }
        let envelope = read_metadata(&primary.tensor(MANIFEST)?)?;
        let locations =
            wire::LocationSet::decode(read_metadata(&primary.tensor(LOCATIONS)?)?.as_slice())
                .map_err(|e| invalid(format!("invalid payload locations: {e}")))?;
        schema::validate_locations(&locations)?;
        Ok(Self {
            path,
            envelope,
            locations,
            primary,
        })
    }

    pub fn primary(&self) -> &Container {
        &self.primary
    }

    /// Pinned reader for external signed metadata body tensors stored in this primary container.
    pub fn body_store(&self) -> Arc<dyn BodyStore> {
        Arc::clone(&self.primary) as Arc<dyn BodyStore>
    }

    /// Open only the requested payloads, checking lengths against authenticated descriptors.
    pub fn payloads<'a>(
        &self,
        catalog: &Catalog,
        ids: impl IntoIterator<Item = &'a [u8]>,
    ) -> Result<PayloadFiles> {
        let locations: BTreeMap<_, _> = self
            .locations
            .locations
            .iter()
            .map(|location| (location.payload_id.as_slice(), location))
            .collect();
        let root = self
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut containers = BTreeMap::new();
        let mut payloads = BTreeMap::new();
        for id in ids {
            if payloads.contains_key(id) {
                continue;
            }
            let expected = catalog.length(id)?;
            let location = locations
                .get(id)
                .ok_or_else(|| invalid("selected deployment is missing a payload location"))?;
            let source = if location.file.is_empty() {
                self.primary.tensor(&location.tensor)?
            } else {
                if !containers.contains_key(&location.file) {
                    let (_, file) = container::open_relative(root, &location.file).map_err(
                        |error| {
                            if location.external_repository_id != 0 {
                                invalid(format!(
                                    "external payload companion {} (repository hint {}) is not materialized locally: {error}",
                                    location.file, location.external_repository_id
                                ))
                            } else {
                                error
                            }
                        },
                    )?;
                    containers.insert(location.file.clone(), Container::open_pinned(file)?);
                }
                let companion = &containers[&location.file];
                if companion.format() != container::PAYLOAD_FORMAT {
                    return Err(invalid("invalid payload companion format"));
                }
                companion.tensor(&location.tensor)?
            };
            if source.len() != expected {
                return Err(invalid(
                    "payload tensor length differs from its signed descriptor",
                ));
            }
            payloads.insert(id.to_vec(), source);
        }
        Ok(PayloadFiles { payloads })
    }
}

/// Payloads consumed by the authenticated deployment and ranks, excluding acquisition hints.
pub fn required_payloads(core: &VerifiedCore) -> Result<BTreeSet<Vec<u8>>> {
    if !core.is_executable() {
        return Err(invalid(
            "select a prepared deployment before resolving its payloads",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut add = |source: Option<&wire::PayloadUse>| -> Result<()> {
        let slice = source
            .and_then(|source| source.slice.as_ref())
            .ok_or_else(|| invalid("payload consumer has no source slice"))?;
        core.catalog().check_slice(slice)?;
        ids.insert(slice.payload_id.clone());
        Ok(())
    };
    for asset in &core.core().assets {
        add(asset.payload.as_ref())?;
    }
    if let Some(engram) = core
        .deployment()
        .and_then(|deployment| deployment.engram.as_ref())
    {
        for table in &engram.tables {
            let has_scales = super::schema::engram_encoding_has_scales(table.encoding)?;
            if table.shards.is_empty() {
                add(table.weights.as_ref())?;
                if has_scales {
                    add(table.scales.as_ref())?;
                }
            } else {
                for shard in &table.shards {
                    if core.rank(shard.rank).is_some() {
                        add(shard.weights.as_ref())?;
                        if has_scales {
                            add(shard.scales.as_ref())?;
                        }
                    }
                }
            }
        }
    }
    for rank in core.ranks() {
        rank.try_visit_payload_uses(|use_| -> Result<()> {
            let slice = use_.slice().ok_or_else(|| {
                invalid(match use_ {
                    schema::RankPayloadUse::ExecutableResource(..) => {
                        "executable resource has no stored slice"
                    }
                    schema::RankPayloadUse::Initializer(..)
                    | schema::RankPayloadUse::StridedInitializer(..)
                    | schema::RankPayloadUse::ModuleGlobal(..)
                    | schema::RankPayloadUse::ExternalExtentDirectory(..)
                    | schema::RankPayloadUse::ExternalExtentSegment(..) => {
                        "payload consumer has no source slice"
                    }
                })
            })?;
            core.catalog().check_slice(slice)?;
            ids.insert(slice.payload_id.clone());
            Ok(())
        })?;
    }
    Ok(ids)
}

/// Every slice owns its file handle independently of directory paths and metadata objects.
pub struct PayloadFiles {
    payloads: BTreeMap<Vec<u8>, Slice>,
}

impl PayloadFiles {
    pub(crate) fn from_slices(payloads: BTreeMap<Vec<u8>, Slice>) -> Self {
        Self { payloads }
    }

    pub fn get(&self, id: &[u8]) -> Result<&Slice> {
        self.payloads
            .get(id)
            .ok_or_else(|| invalid("payload is not in the selected closure"))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &Slice)> {
        self.payloads
            .iter()
            .map(|(id, slice)| (id.as_slice(), slice))
    }

    pub fn slice(&self, source: &wire::PayloadSlice) -> Result<Slice> {
        let payload = self.get(&source.payload_id)?;
        if source
            .offset
            .checked_add(source.nbytes)
            .is_none_or(|end| end > payload.len())
        {
            return Err(invalid("source slice exceeds payload tensor"));
        }
        Slice::new(
            payload.file().clone(),
            payload.offset() + source.offset,
            source.nbytes,
        )
    }

    pub fn verify(&self) -> Result<()> {
        self.verify_with_progress(&|_| Ok(()))
    }

    pub(crate) fn verify_with_progress(&self, progress: &(dyn Fn(u64) -> Result<()> + Sync)) -> Result<()> {
        self.verify_with_workers_and_progress(verification_workers(self.payloads.len()), progress)
    }

    #[cfg(test)]
    fn verify_with_workers(&self, workers: usize) -> Result<()> {
        self.verify_with_workers_and_progress(workers, &|_| Ok(()))
    }

    fn verify_with_workers_and_progress(
        &self,
        workers: usize,
        progress: &(dyn Fn(u64) -> Result<()> + Sync),
    ) -> Result<()> {
        let ids: Vec<&[u8]> = self.payloads.keys().map(Vec::as_slice).collect();
        if ids.is_empty() {
            return Ok(());
        }
        let workers = workers.max(1).min(ids.len());
        if workers == 1 {
            let mut buffer = vec![0u8; container::IO_CHUNK];
            for id in ids {
                verify_payload(self.payloads.get(id).expect("payload id from map"), id, &mut buffer, progress)?;
            }
            return Ok(());
        }

        use std::sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        };

        let cursor = AtomicUsize::new(0);
        let results = Mutex::new(
            (0..ids.len())
                .map(|_| None)
                .collect::<Vec<Option<Result<()>>>>(),
        );
        let mut spawn_error = None;
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                    let mut buffer = vec![0u8; container::IO_CHUNK];
                    loop {
                        let index = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(id) = ids.get(index) else {
                            break;
                        };
                        let source = self.payloads.get(*id).expect("payload id from map");
                        let result = verify_payload(source, id, &mut buffer, progress);
                        let failed = result.is_err();
                        results.lock().expect("verification result mutex")[index] = Some(result);
                        if failed {
                            break;
                        }
                    }
                });
                if let Err(error) = worker {
                    spawn_error = Some(error);
                    break;
                }
            }
        });
        if let Some(error) = spawn_error {
            return Err(invalid(format!("spawn payload verifier: {error}")));
        }
        // Indices are claimed in order. After joining, any unclaimed suffix follows
        // a recorded error, which we return before reaching that suffix.
        for result in results.into_inner().expect("verification result mutex") {
            result
                .expect("missing verification result before the first error")?;
        }
        Ok(())
    }
}

const MAX_VERIFY_WORKERS: usize = 8;

fn verification_workers(payloads: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |workers| workers.get())
        .min(MAX_VERIFY_WORKERS)
        .min(payloads)
}

fn verify_payload(
    source: &Slice,
    id: &[u8],
    buffer: &mut [u8],
    progress: &(dyn Fn(u64) -> Result<()> + Sync),
) -> Result<()> {
    let mut context = digest::Context::new(&digest::SHA256);
    let mut offset = 0u64;
    while offset < source.len() {
        let count = (source.len() - offset).min(buffer.len() as u64) as usize;
        source.read_at(offset, &mut buffer[..count])?;
        context.update(&buffer[..count]);
        offset += count as u64;
        progress(count as u64)?;
    }
    if context.finish().as_ref() != id {
        return Err(invalid(
            "payload content does not match its signed identity",
        ));
    }
    Ok(())
}

fn read_metadata(source: &Slice) -> Result<Vec<u8>> {
    if source.is_empty() || source.len() > schema::MAX_BODY as u64 {
        return Err(invalid("invalid core metadata tensor length"));
    }
    let mut bytes = vec![0; source.len() as usize];
    source.read_at(0, &mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        PayloadId,
        container::{Source, Writer},
    };
    use std::{
        fs::{self, File},
        sync::atomic::{AtomicU64, Ordering},
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "flare-payload-reader-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn declared_format_leaves_truncated_prefix_header_and_oversized_headers_to_selected_parser() {
        let directory = Directory::new();
        let prefix = directory.0.join("prefix.safetensors");
        fs::write(&prefix, b"short").unwrap();
        assert_eq!(declared_format(&prefix).unwrap(), None);

        let header = directory.0.join("header.safetensors");
        let mut truncated = 128u64.to_le_bytes().to_vec();
        truncated.extend_from_slice(b"{}");
        fs::write(&header, truncated).unwrap();
        assert_eq!(declared_format(&header).unwrap(), None);

        let oversized = directory.0.join("oversized.safetensors");
        fs::write(&oversized, (container::MAX_HEADER + 1).to_le_bytes()).unwrap();
        assert_eq!(declared_format(&oversized).unwrap(), None);

        let missing = directory.0.join("missing-parent").join("core.safetensors");
        assert!(declared_format(&missing).is_err());
        assert!(
            declared_format(&directory.0).is_err(),
            "a real read error must not be treated as an unknown format"
        );
    }

    fn write(path: &Path, tensors: Vec<(&str, Vec<u8>)>) {
        let mut writer =
            Writer::new(File::create(path).unwrap(), container::PAYLOAD_FORMAT).unwrap();
        for (name, bytes) in tensors {
            writer
                .add(name, bytes.len() as u64, Source::Bytes(bytes))
                .unwrap();
        }
        writer.finish().unwrap();
    }

    fn primary(path: &Path, locations: Vec<wire::PayloadLocation>, payload: Option<Vec<u8>>) {
        let mut tensors = vec![
            (
                MANIFEST,
                wire::ProtectedCore {
                    version: schema::FORMAT_VERSION,
                    ..Default::default()
                }
                .encode_to_vec(),
            ),
            (
                LOCATIONS,
                wire::LocationSet {
                    version: schema::FORMAT_VERSION,
                    locations,
                    available_deployments: vec![],
                    external_repositories: vec![],
                }
                .encode_to_vec(),
            ),
        ];
        if let Some(bytes) = payload {
            tensors.push(("weights.layer-000", bytes));
        }
        write(path, tensors);
    }

    fn payload_files(
        directory: &Directory,
        entries: &[(PayloadId, Vec<u8>, bool)],
    ) -> PayloadFiles {
        let mut payloads = BTreeMap::new();
        for (index, (id, bytes, truncate)) in entries.iter().enumerate() {
            let path = directory.0.join(format!("payload-{index}.bin"));
            fs::write(&path, bytes).unwrap();
            let slice = Slice::new(
                std::sync::Arc::new(File::open(&path).unwrap()),
                0,
                bytes.len() as u64,
            )
            .unwrap();
            if *truncate {
                fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
            }
            payloads.insert(id.as_bytes().to_vec(), slice);
        }
        PayloadFiles { payloads }
    }

    fn sorted_payloads(count: u8) -> Vec<(PayloadId, Vec<u8>, bool)> {
        let mut entries: Vec<_> = (0..count)
            .map(|byte| {
                let bytes = vec![byte; 32];
                (PayloadId::of(&bytes), bytes, false)
            })
            .collect();
        entries.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        entries
    }

    #[test]
    fn verification_reports_exact_bytes_with_bounded_chunks() {
        let directory = Directory::new();
        let entries: Vec<_> = (0..4u8).map(|byte| {
            let bytes = vec![byte; container::IO_CHUNK + 17];
            (PayloadId::of(&bytes), bytes, false)
        }).collect();
        let files = payload_files(&directory, &entries);
        for workers in [1, 4] {
            let completed = AtomicU64::new(0);
            files.verify_with_workers_and_progress(workers, &|bytes| {
                assert!(bytes > 0 && bytes <= container::IO_CHUNK as u64);
                completed.fetch_add(bytes, Ordering::Relaxed);
                Ok(())
            }).unwrap();
            assert_eq!(completed.load(Ordering::Relaxed), 4 * (container::IO_CHUNK as u64 + 17));
        }
    }

    #[test]
    fn cancelled_verification_stops_readers_before_the_next_chunk() {
        let directory = Directory::new();
        let entries: Vec<_> = (0..5u8).map(|byte| {
            let bytes = vec![byte; container::IO_CHUNK + 1];
            (PayloadId::of(&bytes), bytes, false)
        }).collect();
        let files = payload_files(&directory, &entries);
        for workers in [1, 4] {
            let completed = AtomicU64::new(0);
            let result = files.verify_with_workers_and_progress(workers, &|bytes| {
                completed.fetch_add(bytes, Ordering::Relaxed);
                Err(crate::ExecutionError::LoadCancelled.into())
            });
            assert!(matches!(result, Err(crate::Error::Execution(crate::ExecutionError::LoadCancelled))));
            assert_eq!(completed.load(Ordering::Relaxed), (workers * container::IO_CHUNK) as u64);
        }
        files.verify().unwrap();
    }

    #[test]
    fn parallel_verification_rejects_nonfirst_corrupt_payload() {
        let directory = Directory::new();
        let mut entries = sorted_payloads(8);
        entries[3].1[0] ^= 0xff;
        let error = payload_files(&directory, &entries)
            .verify_with_workers(4)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("payload content does not match its signed identity"));
    }

    #[test]
    fn parallel_verification_rejects_nonfirst_truncated_payload() {
        let directory = Directory::new();
        let mut entries = sorted_payloads(8);
        entries[3].2 = true;
        let error = payload_files(&directory, &entries)
            .verify_with_workers(4)
            .unwrap_err();
        assert!(error.to_string().contains("read payload bytes"));
    }

    #[test]
    fn parallel_verification_checks_every_valid_payload() {
        let directory = Directory::new();
        let entries = sorted_payloads(8);
        payload_files(&directory, &entries)
            .verify_with_workers(4)
            .unwrap();
        for index in 0..entries.len() {
            let mut corrupt = entries.clone();
            corrupt[index].1[0] ^= 0xff;
            assert!(
                payload_files(&directory, &corrupt)
                    .verify_with_workers(4)
                    .is_err(),
                "payload {index} was not verified"
            );
        }
    }

    #[test]
    fn packed_payload_hash_and_slice_exclude_container_framing() {
        let directory = Directory::new();
        let bytes = b"prepared weights".to_vec();
        let id = PayloadId::of(&bytes);
        let path = directory.0.join("model.safetensors");
        primary(
            &path,
            vec![wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: String::new(),
                tensor: "weights.layer-000".into(),
                external_repository_id: 0,
            }],
            Some(bytes.clone()),
        );
        let metadata = Metadata::open(&directory.0).unwrap();
        let mut catalog = Catalog::new();
        catalog
            .insert(&wire::PayloadDescriptor {
                id: id.as_bytes().to_vec(),
                nbytes: bytes.len() as u64,
            })
            .unwrap();
        let files = metadata
            .payloads(&catalog, [id.as_bytes().as_slice()])
            .unwrap();
        files.verify().unwrap();
        let slice = files
            .slice(&wire::PayloadSlice {
                payload_id: id.as_bytes().to_vec(),
                offset: 9,
                nbytes: 7,
            })
            .unwrap();
        let mut output = [0; 7];
        slice.read_at(0, &mut output).unwrap();
        assert_eq!(&output, b"weights");
        assert!(
            files
                .slice(&wire::PayloadSlice {
                    payload_id: id.as_bytes().to_vec(),
                    offset: u64::MAX,
                    nbytes: 1
                })
                .is_err()
        );
    }

    #[test]
    fn selected_closure_pins_companions_and_does_not_open_unselected_files() {
        let directory = Directory::new();
        let bytes = b"layer data".to_vec();
        let id = PayloadId::of(&bytes);
        let missing = PayloadId::of(b"absent deployment");
        let companion = directory.0.join("layer.safetensors");
        write(
            &companion,
            vec![(container::COMPANION_TENSOR, bytes.clone())],
        );
        primary(
            &directory.0.join("model.safetensors"),
            vec![
                wire::PayloadLocation {
                    payload_id: id.as_bytes().to_vec(),
                    file: "layer.safetensors".into(),
                    tensor: container::COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
                wire::PayloadLocation {
                    payload_id: missing.as_bytes().to_vec(),
                    file: "missing.safetensors".into(),
                    tensor: container::COMPANION_TENSOR.into(),
                    external_repository_id: 0,
                },
            ],
            None,
        );
        let metadata = Metadata::open(&directory.0).unwrap();
        let mut catalog = Catalog::new();
        catalog
            .insert(&wire::PayloadDescriptor {
                id: id.as_bytes().to_vec(),
                nbytes: bytes.len() as u64,
            })
            .unwrap();
        catalog
            .insert(&wire::PayloadDescriptor {
                id: missing.as_bytes().to_vec(),
                nbytes: 17,
            })
            .unwrap();
        let files = metadata
            .payloads(&catalog, [id.as_bytes().as_slice()])
            .unwrap();
        assert!(
            metadata
                .payloads(&catalog, [missing.as_bytes().as_slice()])
                .is_err()
        );
        fs::rename(&companion, directory.0.join("retained.safetensors")).unwrap();
        write(
            &companion,
            vec![(container::COMPANION_TENSOR, b"wrong data".to_vec())],
        );
        files.verify().unwrap();
        assert!(
            metadata
                .payloads(&catalog, [id.as_bytes().as_slice()])
                .unwrap()
                .verify()
                .is_err()
        );
    }

    #[test]
    fn core_companions_lists_nested_payload_files() {
        let directory = Directory::new();
        let bytes = b"nested layer".to_vec();
        let id = PayloadId::of(&bytes);
        let nested = directory.0.join("weights/tp4/rank-0/layer.safetensors");
        fs::create_dir_all(nested.parent().unwrap()).unwrap();
        write(
            &nested,
            vec![(container::COMPANION_TENSOR, bytes.clone())],
        );
        primary(
            &directory.0.join("model.safetensors"),
            vec![wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: "weights/tp4/rank-0/layer.safetensors".into(),
                tensor: container::COMPANION_TENSOR.into(),
                external_repository_id: 0,
            }],
            None,
        );
        assert_eq!(
            crate::runtime_core::core_companions(&directory.0).unwrap(),
            vec!["weights/tp4/rank-0/layer.safetensors"]
        );
    }
}
