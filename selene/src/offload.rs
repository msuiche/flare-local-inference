/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preparation and assembly of local and pooled checkpoint stores.
pub mod sharded;
use crate::{
    CacheGeometry, HostStore, Layout, Result, composite, disk, disk_store, geometry, input, memory,
    pool, pool::PoolOptions, record, shard, slab,
};
use std::{
    num::NonZeroU64,
    path::PathBuf,
    time::{Duration, Instant},
};

/// The host supplies CUDA copy engines after the final cache geometry is known.
pub trait CopierFactory {
    /// Profiles the mapped disk copier will accept. Rank zero agrees on recovered files
    /// before starting its transfers. Override this for copiers with a different read set.
    fn codec_receive_profiles(&self, geometry: &[CacheGeometry]) -> Vec<[u8; 32]> {
        crate::codec_copy::receive_profiles(geometry)
    }

    fn mapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        slots: &slab::SlabPool,
    ) -> Result<crate::SharedCopier>;
    fn unmapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn crate::PageCopier>>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCompression {
    Cpu,
    Gpu,
    #[default]
    Off,
}

impl std::str::FromStr for KvCompression {
    type Err = &'static str;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "off" => Ok(Self::Off),
            _ => Err("expected cpu, gpu, or off"),
        }
    }
}

impl std::fmt::Display for KvCompression {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Off => "off",
        })
    }
}

/// Offload settings as the command line and configuration file supply them.
/// `None` selects the default: no memory store and no disk store until the
/// isolation measurements in `docs/prefix-cache-offload.md` enable derived
/// sizes, one tenth of the directory's free space as the disk limit, and the
/// staged transport.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefixCacheOffload {
    pub compression: KvCompression,
    /// Host retention budget shared by registered checkpoints and ordinary CPU inputs.
    /// Zero selects no memory retention.
    pub memory_bytes: Option<u64>,
    /// Directory under which the model's record directory is created.
    pub disk: Option<PathBuf>,
    /// Bytes of record files kept on disk; zero selects no disk store.
    pub disk_limit: Option<u64>,
    /// Zero disables shutdown persistence; MAX drains without a time limit.
    pub drain_on_shutdown: Duration,
    pub max_age: Duration,
    /// Pool manager through which this instance shares prefix checkpoints.
    pub pool: Option<PoolOptions>,
}

impl PrefixCacheOffload {
    pub fn validate_compression(&self) -> Result<()> {
        if self.compression != KvCompression::Off && !self.enabled() {
            return Err(
                "--lossless-kv-compression requires an offload tier (--prefix-cache-memory, --prefix-cache-disk, or --prefix-cache-pool)"
                    .into(),
            );
        }
        Ok(())
    }

    /// Validate multi-host (`--rank`) offload topology settings.
    /// Multi-host `--rank` serving supports `--lossless-kv-compression cpu|gpu` with
    /// `--prefix-cache-pool` (both pool-only and with local `--prefix-cache-disk`);
    /// host DRAM prefix caching (`--prefix-cache-memory > 0`) remains single-host only.
    pub fn validate_topology(&self, multi_host: bool) -> Result<()> {
        if multi_host && self.memory_bytes.unwrap_or(0) != 0 {
            return Err(
                "a multi-host core keeps host prefix records on disk only; set --prefix-cache-memory 0"
                    .into(),
            );
        }
        Ok(())
    }

    fn disk_enabled(&self) -> bool {
        self.disk.is_some() && self.disk_limit != Some(0)
    }

    pub fn enabled(&self) -> bool {
        self.memory_bytes.unwrap_or(0) != 0 || self.disk_enabled() || self.pool.is_some()
    }

    pub fn pool_only(&self) -> bool {
        self.pool.is_some() && self.memory_bytes.unwrap_or(0) == 0 && !self.disk_enabled()
    }

    /// Local retention uses disk staging with zero warm memory (whether or not a pool is attached).
    pub fn disk_only(&self) -> bool {
        self.memory_bytes.unwrap_or(0) == 0 && self.disk_enabled()
    }

    /// `local_pages` is the largest GPU page capacity when all ranks share this process.
    pub fn headroom_with_inputs(
        &self,
        ranks: usize,
        layout: &Layout,
        inputs: PrepareInputs,
        local_pages: Option<u64>,
    ) -> Result<(u64, u64)> {
        self.headroom_inner(ranks, layout, inputs, local_pages, None)
    }

    /// Like [`Self::headroom_with_inputs`], using a caller-supplied host budget
    /// (bytes available beyond `memory_bytes` for intake, or total host bytes for
    /// a pool-only capture buffer) instead of re-reading system memory.
    pub fn headroom_with_inputs_for_budget(
        &self,
        ranks: usize,
        layout: &Layout,
        inputs: PrepareInputs,
        local_pages: Option<u64>,
        host_budget: u64,
    ) -> Result<(u64, u64)> {
        self.headroom_inner(ranks, layout, inputs, local_pages, Some(host_budget))
    }

    fn headroom_inner(
        &self,
        ranks: usize,
        layout: &Layout,
        inputs: PrepareInputs,
        local_pages: Option<u64>,
        budget_override: Option<u64>,
    ) -> Result<(u64, u64)> {
        if !self.enabled() {
            return Ok((0, 0));
        }
        let memory = self.memory_bytes.unwrap_or(0);
        let disk = self.disk_enabled();
        let capture = local_pages.filter(|_| self.pool_only());
        let intake = if let Some(pages) = capture {
            let chain_pages = inputs
                .max_sequence_pages
                .map_or(pages, |limit| pages.min(limit.get()));
            let chain = chain_pages
                .checked_add(layout.row_slots() as u64)
                .ok_or("pool capture slot count overflow")?;
            let budget = match budget_override {
                Some(budget) => budget,
                None => host_pool_budget(0)?,
            } / layout.page_record_bytes;
            if chain > budget {
                return Err(crate::Error::caused_by(
                    "host budget cannot hold a full pool capture",
                    std::io::Error::from(std::io::ErrorKind::OutOfMemory),
                ));
            }
            chain
                .max(intake_slots(layout, inputs.max_active) as u64)
                .min(budget)
        } else if disk {
            let budget = match budget_override {
                Some(budget) => budget,
                None => host_pool_budget(memory)?,
            } / layout.page_record_bytes;
            (target_intake_slots(
                layout,
                inputs.max_active,
                inputs.integrated,
            ) as u64)
                .min(budget)
                .max(intake_slots(layout, 1) as u64)
        } else {
            0
        };
        let intake = intake
            .checked_mul(layout.page_record_bytes)
            .ok_or("prefix cache intake memory overflows the device budget")?;
        let host = memory
            .checked_add(intake)
            .ok_or("prefix cache host memory overflows the device budget")?;
        let pinned = memory - input_memory_bytes(memory, inputs.input_staging != 0);
        let mapped = if disk || self.pool.is_some() {
            pinned + intake
        } else {
            (pinned + intake).div_ceil(ranks.max(1) as u64)
        };
        // Pool copy streams and events are fixed headroom. Hello's shared regions or
        // remote data staging are budgeted separately before sizing GPU caches.
        let margin = self.store_device_margin_bytes();
        let tiers = if capture.is_some() || memory != 0 || disk {
            mapped.div_ceil(512) + margin
        } else {
            0
        };
        let pool = if self.pool.is_some() { margin } else { 0 };
        Ok((tiers + pool, host))
    }

    fn store_device_margin_bytes(&self) -> u64 {
        match self.compression {
            KvCompression::Gpu => GPU_CODEC_STORE_DEVICE_MARGIN_BYTES,
            KvCompression::Off | KvCompression::Cpu => STORE_DEVICE_MARGIN_BYTES,
        }
    }
}

/// Slots for two publication bursts and two streaming windows (the non-borrowable
/// disk streaming reserve when local disk is configured).
pub fn intake_slots(layout: &Layout, max_active: usize) -> usize {
    2 * max_active * layout.row_slots() + 2 * slab::WINDOW_PAGES
}

/// Bounded foreground capture headroom inside the warm retention region
/// (`slot_count - intake_slots`).
///
/// Separating this from the non-borrowable disk streaming reserve (`intake_slots`)
/// keeps warm L1 retention from being squeezed by a `2 × intake_slots` maintenance
/// target while still keeping bounded room ahead of concurrent captures.
pub fn capture_headroom_slots(layout: &Layout, retention_slots: usize) -> usize {
    crate::store::headroom(retention_slots as u64, layout.row_slots().max(1) as u64) as usize
}

/// Target intake slot count for local tiers before clamping to the host budget
/// and the `intake_slots(layout, 1)` two-window floor.
///
/// Local offload tiers on an integrated-memory device (`CU_DEVICE_ATTRIBUTE_INTEGRATED`)
/// share physical RAM with the GPU KV cache, so they target two streaming windows and
/// two continuation rows (`intake_slots(layout, 1)`) rather than scaling with `max_active`,
/// whether warm host memory is zero or positive.
fn target_intake_slots(
    layout: &Layout,
    max_active: usize,
    integrated: bool,
) -> usize {
    if integrated {
        intake_slots(layout, 1)
    } else {
        intake_slots(layout, max_active)
    }
}

/// Per-owner headroom for transfer streams, events, and their driver allocations on each GPU
/// for uncompressed or CPU-compressed offload (`RankWorker::open` creates one stream and one
/// event per rank per copier: 1 per GPU for a single local store or pool, 2 per GPU for a local
/// `CompositeStore`). `headroom_inner()` / `headroom_with_inputs()` charge this margin once for
/// local tiers and once for the remote pool when both are enabled (`2 owners × 6 MiB = 12 MiB`
/// total per GPU, vs `2 × 16 MiB = 32 MiB` for GPU-compressed offload).
const STORE_DEVICE_MARGIN_BYTES: u64 = 6 << 20;

/// GPU-codec offload retains a wider per-owner GPU margin for codec scratch, streams, and
/// driver allocations (`16 MiB` per owner; `2 × 16 MiB = 32 MiB` total per GPU when both local
/// tiers and a remote pool are enabled in `headroom_inner()` / `headroom_with_inputs()`).
const GPU_CODEC_STORE_DEVICE_MARGIN_BYTES: u64 = 16 << 20;

/// Parse a byte count with an optional binary K, M, G, or T suffix, with or
/// without a trailing `B` or `iB`, as the Ignition configuration does.
pub fn parse_size(text: &str) -> std::result::Result<u64, String> {
    let text = text.trim();
    let digits = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, suffix) = text.split_at(digits);
    let suffix = suffix.trim().to_ascii_uppercase();
    let shift = match suffix.as_str() {
        "" => 0,
        "K" | "KB" | "KIB" => 10,
        "M" | "MB" | "MIB" => 20,
        "G" | "GB" | "GIB" => 30,
        "T" | "TB" | "TIB" => 40,
        _ => return Err(invalid_size(text)),
    };
    if number.is_empty() || number.chars().filter(|c| *c == '.').count() > 1 {
        return Err(invalid_size(text));
    }
    let value: f64 = number.parse().map_err(|_| invalid_size(text))?;
    let bytes = value * (1u64 << shift) as f64;
    if !bytes.is_finite() || bytes < 0.0 || bytes >= u64::MAX as f64 {
        return Err(invalid_size(text));
    }
    Ok(bytes as u64)
}

/// Parse on, off, or a positive shutdown persistence duration.
pub fn parse_drain_on_shutdown(text: &str) -> std::result::Result<Duration, String> {
    let text = text.trim();
    match text {
        "on" => return Ok(Duration::MAX),
        "off" | "0" => return Ok(Duration::ZERO),
        _ => {}
    }
    let (number, scale) = [("ms", 0.001), ("s", 1.0), ("m", 60.0), ("h", 3600.0)]
        .into_iter()
        .find_map(|(suffix, scale)| text.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((text, 1.0));
    let seconds = number.parse::<f64>().unwrap_or(f64::NAN) * scale;
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero() && d.as_secs() < (1 << 63))
        .ok_or_else(|| "shutdown drain must be on, off, or a positive duration such as 90s".into())
}

pub fn parse_max_age(text: &str) -> std::result::Result<Duration, String> {
    parse_drain_on_shutdown(text)
        .ok()
        .filter(|d| *d != Duration::MAX && (!d.is_zero() || text.trim() == "off"))
        .ok_or_else(|| "max age must be off or a positive duration such as 2h".into())
}

fn invalid_size(text: &str) -> String {
    format!("size {text:?} must be a number with an optional K, M, G, or T suffix, such as \"16G\"")
}

/// Settings after defaults are applied and the record directory is resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub memory_bytes: u64,
    /// The model's record directory, or `None` for no disk store.
    pub directory: Option<PathBuf>,
    pub disk_limit: u64,
}

/// Runtime sizing and topology inputs for [`prepare_with_inputs`].
#[derive(Clone, Copy, Debug)]
pub struct PrepareInputs {
    /// Maximum concurrent active sequences (`max_active`) for intake row sizing.
    pub max_active: usize,
    /// Bounded ordinary-memory bytes reserved for serialized prepared inputs (`0` when text-only).
    pub input_staging: u64,
    /// Local `(rank, world)` identity when multi-host ranks run in separate processes.
    pub shard: Option<(usize, usize)>,
    /// Whether any local rank's device reports integrated memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED`);
    /// bounds disk-only intake on shared-memory GPUs.
    pub integrated: bool,
    /// Optional single-sequence page ceiling (`max_sequence_tokens.div_ceil(page_tokens)`).
    /// When `Some(limit)`, `headroom_inner` bounds `pool_only()`'s capture chain to
    /// `local_pages.min(limit.get())` because no single sequence chain exceeds `limit` pages.
    pub max_sequence_pages: Option<NonZeroU64>,
}

/// Elapsed durations for host prefix-cache startup sub-steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrepareTimings {
    /// Time spent allocating a split pool or populating a contiguous host slab.
    pub slab_populate: Option<Duration>,
    /// Time spent registering a contiguous host slab with CUDA.
    pub cuda_register: Option<Duration>,
    /// Time spent scanning existing disk records.
    pub disk_scan: Option<Duration>,
}

/// Host resources the loader prepares once per process and the model worker
/// turns into a store: registered pools, the scanned record directory, and
/// every rank's geometry and CUDA context.
pub struct Prepared {
    pub inputs: Option<input::InputStore>,
    pub disk_budget: std::sync::Arc<input::DiskBudget>,
    pub resolved: Resolved,
    pub identity: [u8; 32],
    pub fingerprint: [u8; 16],
    pub geometry: Vec<CacheGeometry>,
    pub layout: Layout,
    /// Each rank's CUDA context handle and local device ordinal.
    pub contexts: Vec<(usize, i32)>,
    pub memory_pool: Option<slab::SlabPool>,
    pub warm_bytes: u64,
    required_intake: usize,
    sized_concurrency: usize,
    shard_rank: Option<usize>,
    shard_receive_profiles: Option<Vec<[u8; 32]>>,
    pub scanned: Vec<record::Scanned>,
    pub directory_lock: Option<record::DirectoryLock>,
    /// Rank zero's record connection to each peer rank, ranks 1 onward, when the ranks run as
    /// separate processes; see [`shard`].
    pub shards: Vec<crate::shard::Link>,
    /// Shard-wide packed summaries from multi-process startup agreement.
    pub shard_packed: std::collections::HashMap<crate::PrefixKey, crate::shared::packed::ShardPacked>,
    pub(crate) pool_joined: bool,
    pub pool: Option<pool::PreparedPool>,
    pub drain_on_shutdown: Duration,
    pub max_age: Duration,
    pub timings: PrepareTimings,
}

/// The loader's result: either prepared resources or the reason no store exists.
pub enum Preparation {
    Store(Box<Prepared>),
    None(String),
}

impl Preparation {
    pub fn summary(&self) -> String {
        match self {
            Self::Store(prepared) => prepared.summary(),
            Self::None(reason) => reason.clone(),
        }
    }

    pub fn into_shared(self) -> Option<std::sync::Arc<Shared>> {
        match self {
            Self::Store(prepared) => Some(std::sync::Arc::new(Shared {
                summary: prepared.summary(),
                inputs: prepared.inputs.clone(),
                prepared: std::sync::Mutex::new(Some(*prepared)),
            })),
            Self::None(_) => None,
        }
    }
}

impl Prepared {
    pub fn intake_warning(&self) -> Option<String> {
        let pool = self.memory_pool.as_ref()?;
        if pool.intake_slots() == 0 {
            return None;
        }
        let required = self.required_intake;
        let max_concurrency = self.sized_concurrency;
        (pool.intake_slots() < required).then(|| {
            let bytes = required as u64 * self.layout.page_record_bytes;
            format!(
                "host prefix intake shrunk to {} slots to fit the host budget; \
                 full intake at max concurrency {max_concurrency} needs {bytes} bytes ({}) of host memory",
                pool.intake_slots(), gibibytes(bytes)
            )
        })
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(pool) = &self.memory_pool {
            let mut details = vec![format!("{} slots", pool.slot_count())];
            if pool.rank_parts().is_some() {
                details.push("split by rank".to_owned());
                if let Some(allocate) = self.timings.slab_populate {
                    details.push(format!("allocate {}", elapsed_seconds(allocate)));
                }
            } else {
                if let Some(populate) = self.timings.slab_populate {
                    details.push(format!("populate {}", elapsed_seconds(populate)));
                }
                if let Some(register) = self.timings.cuda_register {
                    details.push(format!("register {}", elapsed_seconds(register)));
                }
            }
            parts.push(format!(
                "{} {} ({})",
                if self.warm_bytes != 0 {
                    "memory"
                } else if pool.intake_slots() == 0 {
                    "pool only: capture buffer"
                } else {
                    "intake"
                },
                gibibytes(pool.bytes()),
                details.join(", "),
            ));
        } else {
            let mode = if self.shard_rank.is_some() {
                "pool only across rank processes: restores only"
            } else {
                "no local prefix cache available: restores only"
            };
            parts.push(mode.to_owned());
        }
        if let Some(inputs) = &self.inputs {
            parts.push(format!(
                "CPU inputs {} limit, {} staging",
                gibibytes(inputs.stats().memory_limit),
                gibibytes(inputs.stats().staging_limit)
            ));
        }
        if let Some(directory) = &self.resolved.directory {
            let mut details = vec![
                format!("limit {}", gibibytes(self.resolved.disk_limit)),
                format!("{} records", self.scanned.len()),
                "staged".to_owned(),
            ];
            if let Some(scan) = self.timings.disk_scan {
                details.push(format!("scan {}", elapsed_seconds(scan)));
            }
            parts.push(format!(
                "disk {} ({})",
                directory.display(),
                details.join(", "),
            ));
        }
        parts.join(" · ")
    }
}

fn elapsed_seconds(duration: Duration) -> String {
    format!("{:.1}s", duration.as_secs_f64())
}

pub fn gibibytes(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Shared ownership of prepared resources across rank manifests; the model
/// worker takes them once when it opens the store.
pub struct Shared {
    inputs: Option<input::InputStore>,
    prepared: std::sync::Mutex<Option<Prepared>>,
    pub summary: String,
}

impl Shared {
    pub fn lock(&self) -> std::sync::MutexGuard<'_, Option<Prepared>> {
        self.prepared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn take(&self) -> Option<Prepared> {
        self.lock().take()
    }
}

/// A rank's handle on the shared prepared resources.
#[derive(Clone)]
pub struct Binding {
    shared: std::sync::Arc<Shared>,
    rank: usize,
}

impl Binding {
    pub fn new(shared: std::sync::Arc<Shared>, rank: usize) -> Self {
        Self { shared, rank }
    }

    pub fn inputs(&self) -> Option<input::InputStore> {
        self.shared.inputs.clone()
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn summary(&self) -> &str {
        &self.shared.summary
    }

    /// Both bindings name the same prepared resources.
    pub fn shares(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.shared, &other.shared)
    }

    /// The prepared resources, once; later calls return `None`.
    pub fn take(&self) -> Option<Prepared> {
        self.shared.take()
    }

    /// The store's records are mirrored onto peer rank processes; see [`shard`].
    pub fn sharded(&self) -> bool {
        self.shared
            .lock()
            .as_ref()
            .is_some_and(|prepared| !prepared.shards.is_empty())
    }

    /// Whether this prepared store can serve ranks running in separate processes:
    /// either mirrored disk shards or a joined multi-host pool-only client with
    /// the exact expected number of peer ranks.
    pub fn supports_rank_processes(&self, peer_count: usize) -> bool {
        self.shared.lock().as_ref().is_some_and(|prepared| {
            (peer_count > 0 && prepared.shards.len() == peer_count)
                || (prepared.pool_joined
                    && prepared.pool.as_ref().is_some_and(|pool| {
                        pool.client.is_some()
                            && pool.peer_count() > 0
                            && pool.peer_count() == peer_count
                    }))
        })
    }
}

impl std::fmt::Debug for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Binding")
            .field("rank", &self.rank)
            .field("summary", &self.shared.summary)
            .finish()
    }
}

/// Resolve the settings against the geometry and host, map and register the
/// pools with rank zero's context current, and scan the record directory.
/// Without a disk or pool tier (and with compression `off`) the CPU never reads
/// a record, so the memory pool is split by rank and each device maps only its part.
pub fn prepare_with_inputs(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    registrar: &dyn crate::HostRegistrar,
) -> Result<Preparation> {
    prepare_with_inputs_budget(options, identity, geometry, contexts, inputs, None, registrar)
}

pub fn prepare_with_inputs_budget(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    registrar: &dyn crate::HostRegistrar,
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        registrar,
        |_| {},
    )
}

pub use crate::shared::record::ScanObserver;

#[allow(clippy::too_many_arguments)]
pub fn prepare_with_inputs_budget_with_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    registrar: &dyn crate::HostRegistrar,
    on_step: impl FnMut(&str),
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_scan_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        registrar,
        on_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_with_inputs_budget_with_scan_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    mut geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    registrar: &dyn crate::HostRegistrar,
    mut on_step: impl FnMut(&str),
    scan_observer: Option<std::sync::Arc<dyn ScanObserver>>,
) -> Result<Preparation> {
    let PrepareInputs {
        max_active,
        input_staging,
        shard,
        integrated,
        ..
    } = inputs;
    options.validate_compression()?;
    if !options.enabled() {
        return Ok(Preparation::None("disabled".to_owned()));
    }
    for rank in &mut geometry {
        rank.placement = options.compression;
    }
    let layout = Layout::new(&geometry)?;
    let fingerprint = match (shard, geometry.as_slice()) {
        (None, _) => geometry::fingerprint(&geometry),
        (Some((rank, world)), [local]) => geometry::shard_fingerprint(local, rank, world),
        (Some(_), _) => {
            return Err("a rank process of a multi-host core holds exactly one rank".into());
        }
    };
    let memory_bytes = options.memory_bytes.unwrap_or(0);
    if shard.is_some() && memory_bytes != 0 {
        return Err("a multi-host core keeps host prefix records on disk only; set --prefix-cache-memory 0".into());
    }
    options.validate_topology(shard.is_some())?;
    let mut notes = Vec::new();
    let directory = match options.disk.as_ref().filter(|_| options.disk_enabled()) {
        None => None,
        Some(base) => {
            let directory = base.join(record::directory_name(&identity, &fingerprint));
            match std::fs::create_dir_all(&directory) {
                Ok(()) => Some(directory),
                Err(error) => {
                    notes.push(format!(
                        "no disk store: cannot create {}: {error}",
                        directory.display()
                    ));
                    None
                }
            }
        }
    };
    let disk_limit = match &directory {
        None => 0,
        Some(directory) => match options.disk_limit {
            Some(limit) => limit,
            None => free_space(directory)? / 10,
        },
    };
    let directory = directory.filter(|_| disk_limit != 0);
    if memory_bytes == 0 && directory.is_none() && options.pool.is_none() {
        notes.insert(0, "disabled".to_owned());
        return Ok(Preparation::None(notes.join("; ")));
    }
    let effective = PrefixCacheOffload {
        disk: directory.clone(),
        disk_limit: Some(disk_limit),
        ..options.clone()
    };
    let sized_concurrency = if integrated { 1 } else { max_active };
    let required_intake = if directory.is_some() {
        target_intake_slots(&layout, max_active, integrated)
    } else {
        0
    };
    let directory_lock = directory
        .as_deref()
        .map(record::DirectoryLock::acquire)
        .transpose()?;
    let context = contexts
        .first()
        .ok_or("the host prefix store requires at least one rank")?
        .0;
    let input_memory = input_memory_bytes(memory_bytes, input_staging != 0);
    let checkpoint_memory = memory_bytes - input_memory;
    let local_pages = geometry.iter().map(|rank| rank.page_capacity).max().filter(|_| shard.is_none());
    let capture = local_pages.is_some() && options.pool_only();
    let mut timings = PrepareTimings::default();
    let memory_pool = if capture || checkpoint_memory != 0 || directory.is_some() {
        let (_, host) = effective.headroom_inner(
            contexts.len(),
            &layout,
            inputs,
            local_pages,
            host_budget,
        )?;
        let transfer_slots = (host - memory_bytes) / layout.page_record_bytes;
        let intake = if capture { 0 } else { transfer_slots as usize };
        let bytes = (checkpoint_memory / layout.page_record_bytes + transfer_slots)
            * layout.page_record_bytes;
        if bytes == 0 {
            return Err(format!(
                "prefix cache memory of {checkpoint_memory} bytes is smaller than one {}-byte page record",
                layout.page_record_bytes
            )
            .into());
        }
        let size_label = gibibytes(bytes);
        // Shared and compressed records must be readable by the CPU.
        // Memory-only pools split by rank through HOST_NUMA VMM where the driver
        // supports it, and fall back to a registered anonymous mapping on hosts
        // without HOST_NUMA VMM (such as GA10B or Windows).
        let split = if directory.is_none()
            && effective.pool.is_none()
            && effective.compression == KvCompression::Off
        {
            on_step(&format!("allocating {size_label} split host slab"));
            let started = Instant::now();
            slab::SlabPool::try_sized_by_rank(&layout, bytes, intake, &contexts, registrar)?
                .map(|pool| {
                    timings.slab_populate = Some(started.elapsed());
                    pool
                })
        } else {
            None
        };
        let pool = match split {
            Some(pool) => pool,
            None => {
                on_step(&format!("populating {size_label} host slab"));
                let started = Instant::now();
                let mut pool = slab::SlabPool::sized(&layout, bytes, intake)?;
                timings.slab_populate = Some(started.elapsed());
                on_step(&format!("registering {size_label} host slab with CUDA"));
                let started = Instant::now();
                pool.register(registrar, context)?;
                timings.cuda_register = Some(started.elapsed());
                pool
            }
        };
        Some(pool)
    } else {
        None
    };
    let scanned = match &directory_lock {
        Some(directory) => {
            on_step("scanning disk records");
            let started = Instant::now();
            let records = record::scan_with_progress(
                directory,
                &identity,
                &fingerprint,
                geometry[0].page_tokens,
                &record::rank_sizes(&geometry),
                scan_observer.as_deref(),
            )?;
            timings.disk_scan = Some(started.elapsed());
            records
        }
        None => Vec::new(),
    };
    let disk_budget = input::DiskBudget::new(disk_limit, scanned.iter().map(|r| r.bytes).sum());
    let inputs = (input_staging != 0)
        .then(|| {
            input::InputStore::start_bounded_with_progress(
                input_memory,
                directory.clone(),
                disk_budget.clone(),
                input_staging,
                scan_observer.clone(),
            )
        })
        .transpose()?;
    if let (Some(inputs), Some(guard)) = (&inputs, &directory_lock) {
        inputs.retain_directory(guard.clone());
    }
    Ok(Preparation::Store(Box::new(Prepared {
        inputs,
        drain_on_shutdown: options.drain_on_shutdown,
        max_age: options.max_age,
        disk_budget,
        resolved: Resolved {
            memory_bytes,
            directory,
            disk_limit,
        },
        identity,
        fingerprint,
        geometry,
        layout,
        contexts,
        memory_pool,
        warm_bytes: checkpoint_memory,
        required_intake,
        sized_concurrency,
        shard_rank: shard.map(|(rank, _)| rank),
        shard_receive_profiles: None,
        scanned,
        directory_lock,
        shards: Vec::new(),
        shard_packed: std::collections::HashMap::new(),
        pool_joined: false,
        pool: None,
        timings,
    })))
}

/// Ordinary CPU retention leaves enough registered memory for checkpoint transfers.
pub fn input_memory_bytes(memory: u64, enabled: bool) -> u64 {
    if !enabled {
        return 0;
    }
    (memory / 8) / 4096 * 4096
}

/// Free bytes on the filesystem holding `path`.
#[cfg(unix)]
fn free_space(path: &std::path::Path) -> Result<u64> {
    flare_eos::free_space(path).map_err(|e| e.to_string().into())
}

/// Open the configured store over the prepared resources, starting its
/// transfer threads on every rank's context.
pub fn open(prepared: Prepared, factory: &dyn CopierFactory) -> Result<Box<dyn HostStore>> {
    let Prepared {
        inputs: _,
        drain_on_shutdown,
        max_age,
        disk_budget,
        resolved,
        identity,
        fingerprint,
        geometry,
        layout: _,
        contexts,
        memory_pool,
        warm_bytes,
        required_intake: _,
        sized_concurrency: _,
        shard_rank: _,
        shard_receive_profiles: _,
        scanned,
        directory_lock,
        shards,
        shard_packed,
        pool_joined: _,
        pool,
        timings: _,
    } = prepared;
    if let Some(pool) = &pool {
        pool.start_copies(&contexts, geometry.clone(), factory)?;
    }
    // Inside a composite the disk index owns the tree; memory nodes are flat.
    let capture = pool.is_some() && warm_bytes == 0 && directory_lock.is_none();
    let memory = memory_pool
        .as_ref()
        .filter(|_| warm_bytes != 0 || capture)
        .map(|pool| {
            let transfers = factory.mapped(&contexts, geometry.clone(), pool)?;
            let mut store = memory::MemoryStore::open(
                identity, pool.clone(), transfers, directory_lock.is_some(), capture,
            )?;
            store.index_mut().max_age = max_age;
            Ok::<_, crate::Error>(store)
        })
        .transpose()?;
    let disk = directory_lock
        .map(|directory| {
            let disk_transfers = factory.mapped(
                &contexts,
                geometry.clone(),
                memory_pool
                    .as_ref()
                    .ok_or("disk transfers require a slot pool")?,
            )?;
            let transport: Box<dyn disk_store::DiskTransport> = if !shards.is_empty() {
                shard::transport(memory_pool.clone(), disk_transfers, shards)?
            } else {
                Box::new(disk_store::Staged::new(
                    memory_pool.clone(),
                    disk_transfers,
                    disk::DiskThread::start("flare-offload-disk")?,
                ))
            };
            let mut store = disk_store::DiskStore::new(
                directory,
                identity,
                fingerprint,
                resolved.disk_limit,
                geometry,
                scanned,
                transport,
            )?;
            store.set_shard_packed(shard_packed);
            store.index_mut().max_age = max_age;
            store.share_budget(disk_budget.clone());
            Ok::<_, crate::Error>(store)
        })
        .transpose()?;
    let local: Option<Box<dyn crate::store::TierStore>> = match (memory, disk) {
        (Some(memory), Some(disk)) => {
            let mut store = composite::CompositeStore::new(memory, disk)?;
            store.drain_on_shutdown = drain_on_shutdown;
            Some(Box::new(store))
        }
        (Some(memory), None) => Some(Box::new(memory)),
        (None, Some(disk)) => Some(Box::new(disk)),
        (None, None) => None,
    };
    match pool {
        Some(pool) => pool.attach(local, drain_on_shutdown),
        None => {
            let store = local.ok_or("no prefix store tier is configured")?;
            Ok(store)
        }
    }
}

#[cfg(windows)]
fn free_space(path: &std::path::Path) -> Result<u64> {
    flare_eos::free_space(path).map_err(|e| format!("inspect disk capacity: {e}").into())
}

#[cfg(test)]
mod tests;

pub const HOST_SERVICE_HEADROOM_BYTES: u64 = 2 << 30;
pub const HOST_SYSTEM_SHARE: u64 = 20;

/// Service headroom kept for later host allocations on a host with `total` bytes of RAM.
/// Small unified-memory SoCs (<= 16 GiB) scale down to 64 MiB; larger hosts scale up to
/// `min(2 GiB, total / 32)`, matching integrated GPU cache planning.
pub fn host_service_headroom_bytes(total: u64) -> u64 {
    if total <= (16u64 << 30) {
        64 << 20
    } else {
        HOST_SERVICE_HEADROOM_BYTES.min(total / 32)
    }
}

/// Implicit host reserve (service headroom plus the system share) when no explicit
/// memory limit overrides it.
pub fn host_reserve_bytes(total: u64) -> u64 {
    host_service_headroom_bytes(total) + total / HOST_SYSTEM_SHARE
}

/// Available host memory for prefix-cache pools after reserving `future` bytes and,
/// when `apply_reserve` is true, the scaled host service and system reserves.
pub fn host_pool_budget_from(
    available: u64,
    total: u64,
    future: u64,
    apply_reserve: bool,
) -> u64 {
    let reserve = if apply_reserve {
        host_reserve_bytes(total)
    } else {
        0
    };
    available.saturating_sub(future).saturating_sub(reserve)
}

pub fn available_memory(meminfo: &str, total: usize) -> Result<usize> {
    let available = meminfo.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? != "MemAvailable:" {
            return None;
        }
        let kib = fields.next()?.parse::<usize>().ok()?;
        (fields.next()? == "kB").then_some(kib)?.checked_mul(1024)
    });
    available.map(|n| n.min(total)).ok_or_else(|| {
        crate::Error::new("Linux MemAvailable is required to size integrated GPU memory")
    })
}
/// Keep the same scaled server allowance and system share as integrated GPU planning.
pub fn host_pool_budget(future: u64) -> Result<u64> {
    host_pool_budget_with_reserve(future, true)
}

/// Like [`host_pool_budget`], returning `(budget_bytes, total_host_ram_bytes)`.
pub fn host_pool_budget_and_total(future: u64) -> Result<(u64, u64)> {
    host_pool_budget_and_total_with_reserve(future, true)
}

/// Like [`host_pool_budget_and_total`], allowing callers with an explicit host pool limit
/// to omit the implicit service and system reserves.
pub fn host_pool_budget_and_total_with_reserve(future: u64, apply_reserve: bool) -> Result<(u64, u64)> {
    let (available, total) = host_memory_bytes()?;
    Ok((host_pool_budget_from(available, total, future, apply_reserve), total))
}

/// Like [`host_pool_budget`], allowing callers with an explicit unified-memory limit
/// to omit the implicit service and system reserves.
pub fn host_pool_budget_with_reserve(future: u64, apply_reserve: bool) -> Result<u64> {
    let (available, total) = host_memory_bytes()?;
    Ok(host_pool_budget_from(available, total, future, apply_reserve))
}

fn host_memory_bytes() -> Result<(u64, u64)> {
    #[cfg(unix)]
    {
        let info = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
        let total = info
            .lines()
            .find_map(|line| {
                let mut fields = line.split_whitespace();
                (fields.next()? == "MemTotal:").then_some(())?;
                let kib = fields.next()?.parse::<u64>().ok()?;
                (fields.next()? == "kB").then_some(kib)?.checked_mul(1024)
            })
            .ok_or_else(|| {
                crate::Error::new("Linux MemTotal is required to budget local intake memory")
            })?;
        let available = available_memory(&info, usize::MAX)? as u64;
        Ok(flare_eos::clamp_cgroup_memory(available, total))
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut memory: MEMORYSTATUSEX = std::mem::zeroed();
        memory.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut memory) == 0 {
            return Err(std::io::Error::last_os_error().to_string().into());
        }
        Ok((memory.ullAvailPhys, memory.ullTotalPhys))
    }
}

/// Resources retained from pre-sizing registration through the worker's store attachment.
#[derive(Default)]
pub struct Startup {
    pool: Option<pool::PreparedPool>,
    shared: Option<std::sync::Arc<Shared>>,
}
impl Startup {
    pub fn start_pool(
        &mut self,
        builder: pool::PoolBuilder<'_>,
        registrar: std::sync::Arc<dyn crate::HostRegistrar + Send + Sync>,
        approve: impl FnOnce(bool) -> Result<bool>,
    ) -> Result<(String, Vec<u64>)> {
        let prepared = builder.start(registrar);
        let approved = approve(prepared.as_ref().is_ok_and(|(pool, _)| pool.approved()));
        let (mut pool, charges) = prepared?;
        if !approved? {
            if let Err(error) = pool.close() {
                eprintln!("warning: cannot close the failed pool: {error}");
            }
            return Err(pool::startup::attachment_error(
                "a rank could not attach; check that rank's startup error",
            ));
        }
        let summary = pool.summary()?;
        self.pool = Some(pool);
        Ok((summary, charges))
    }
    pub fn attach(
        &mut self,
        mut preparation: Preparation,
        factory: &dyn CopierFactory,
    ) -> Result<String> {
        if let Preparation::Store(store) = &mut preparation {
            if let Some(mut pool) = self.pool.take() {
                pool.prepare_peer(store, factory)?;
                store.pool = Some(pool);
            }
            if store.shard_rank == Some(0)
                && store.scanned.iter().any(|r| r.header.packed.is_some())
            {
                store.shard_receive_profiles =
                    Some(factory.codec_receive_profiles(&store.geometry));
            }
        }
        let summary = preparation.summary();
        self.shared = preparation.into_shared();
        Ok(summary)
    }
    pub fn binding(&self, rank: usize) -> Option<Binding> {
        self.shared
            .as_ref()
            .map(|shared| Binding::new(shared.clone(), rank))
    }
    pub fn shared(&self) -> Option<&Shared> {
        self.shared.as_deref()
    }
    pub fn reset(&mut self) {
        self.shared.take();
        self.pool.take();
    }
}
