/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native HTTP admission, bounded generation streams and direct graph scheduling.

mod config;
mod dashboard;
pub(crate) mod diffusion_runtime;
mod http;
mod images;
mod inference;
mod listener;
mod latency;
pub use latency::FirstResponseSnapshot;
mod metrics;
mod models;
mod observation;
mod process;
pub(crate) mod output;
mod logprobs;
mod protocol;
mod request;
pub use request::{PreparedRequest, prepare as prepare_request};
mod responses;
mod runtime;
mod stops;
mod audio;
mod tokenize;
mod videos;
mod websocket;
#[cfg(feature = "runtime-core")]
mod session;
#[cfg(feature = "runtime-core")]
pub use session::{LoadedSession, ServingSession};
pub(crate) mod token_spans;
pub use config::Bootstrap;
#[cfg(feature = "runtime-core")]
pub(crate) use config::{PreloadedFrontend, preload_frontend};
pub use dashboard::view;
pub use diffusion_runtime::{
    DecodedAudio, DecodedImage, DecodedVideo, DiffusionEvent, DiffusionGeneration,
    DiffusionRequest, DiffusionRuntime,
};
pub use videos::{VideoJobError, VideoJobRecord, VideoJobStatus};
pub use metrics::Snapshot;
pub use runtime::{Generation, GenerationEvent, ModelRuntime, Prompt, SleepReport, WakeReport};
pub use crate::execution::{
    CacheResetReport, IdleSleepLevel, PersistentWorkerSnapshot, SleepController, SleepLevel,
    SleepOutcome, SleepStatus, WakeOutcome, WorkerState,
};

/// Read-only JSON payload served by `GET /v1/worker`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WorkerTelemetryResponse {
    pub name: String,
    pub worker_sm_count: u32,
    pub state: WorkerState,
    pub counters: Vec<u64>,
    pub uptime_secs: f64,
    pub timestamp_ms: u64,
}

impl WorkerTelemetryResponse {
    pub fn from_snapshot(
        snapshot: PersistentWorkerSnapshot,
        uptime: Duration,
        now: SystemTime,
    ) -> Self {
        let timestamp_ms = now
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        Self {
            name: snapshot.name,
            worker_sm_count: snapshot.worker_sm_count,
            state: snapshot.state,
            counters: snapshot.counters,
            uptime_secs: uptime.as_secs_f64(),
            timestamp_ms,
        }
    }

    pub fn snapshot(&self) -> PersistentWorkerSnapshot {
        PersistentWorkerSnapshot {
            name: self.name.clone(),
            worker_sm_count: self.worker_sm_count,
            state: self.state,
            counters: self.counters.clone(),
        }
    }
}

pub fn restore_terminal_for_exit() {
    dashboard::restore_for_exit();
}

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    execution::ExecutionManifest,
    frontend::{Frontend, images::ImageProcessor},
    model::ModelConfig,
};
use axum::{
    Extension, Json, Router,
    extract::{DefaultBodyLimit, Request, State},
    handler::Handler,
    http::{HeaderMap, StatusCode, Uri, header},
    middleware::{self, Next},
    response::{IntoResponse, Response, Sse, sse::KeepAlive},
    routing::{MethodRouter, delete, get, post},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot, watch};

#[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
type GraphCostCacheLocation = (std::path::PathBuf, [u8; 32]);

pub struct ServerConfig {
    /// Write operational diagnostics to stderr for command-line callers.
    pub log_to_stderr: bool,
    pub bind: SocketAddr,
    pub queue_capacity: usize,
    /// Minimum event capacity; each response also reserves its complete output budget.
    pub event_capacity: usize,
    pub frontend_workers: usize,
    pub max_body_bytes: usize,
    /// Serving key; Messages also accepts `x-api-key`. `/health` and `/metrics`
    /// are unauthenticated.
    pub api_key: Option<String>,
    /// Names requests may use for the model in addition to its identifier.
    pub served_names: Vec<String>,
    /// Default reasoning-token cap for conversational requests without a budget.
    pub thinking_token_budget: Option<u32>,
    /// Setting that raises the per-request context, appended to context rejections.
    pub context_hint: String,
    /// Setting that raises request or page capacity, appended to capacity rejections.
    pub capacity_hint: String,
    /// Directory storing `/v1/videos` job records and completed MP4 clips.
    /// Defaults to a per-process temporary directory when unset by the caller.
    pub video_dir: Option<std::path::PathBuf>,
    /// Directory storing `/v1/audio/voices` uploaded reference audio and metadata.
    /// Defaults to a per-process temporary directory when unset by the caller.
    pub audio_voices_dir: Option<std::path::PathBuf>,
    pub scheduling_policy: crate::scheduler::PolicyConfig,
    pub diffusion_scheduling_policy: crate::scheduler::DiffusionPolicyConfig,
    /// Put the server to sleep automatically after this idle duration with no active requests.
    pub sleep_on_idle: Option<Duration>,
    /// Sleep level used by automatic idle sleep (`Auto` selects level 2 on integrated GPUs and
    /// level 1 on discrete GPUs).
    pub sleep_on_idle_level: IdleSleepLevel,
    /// Automatically wake a sleeping server when an inference HTTP request arrives.
    pub wake_on_request: bool,
}
impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            log_to_stderr: true,
            bind: "127.0.0.1:8000".parse().unwrap(),
            queue_capacity: 16,
            event_capacity: 128,
            frontend_workers: 2,
            max_body_bytes: 32 * 1024 * 1024,
            api_key: None,
            served_names: Vec::new(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            video_dir: None,
            audio_voices_dir: None,
            scheduling_policy: crate::scheduler::PolicyConfig::default(),
            diffusion_scheduling_policy: crate::scheduler::DiffusionPolicyConfig::default(),
            sleep_on_idle: None,
            sleep_on_idle_level: IdleSleepLevel::Auto,
            wake_on_request: false,
        }
    }
}
#[derive(Clone)]
pub(crate) enum ServingRuntime {
    Text {
        model: Arc<ModelRuntime>,
        grammar: Option<Arc<crate::grammar::GrammarCompiler>>,
    },
    Diffusion(Arc<DiffusionRuntime>),
}

impl ServingRuntime {
    #[cfg(test)]
    pub(crate) fn as_text(&self) -> Option<&Arc<ModelRuntime>> {
        match self {
            Self::Text { model, .. } => Some(model),
            Self::Diffusion(_) => None,
        }
    }

    fn config(&self) -> &ModelConfig {
        match self {
            Self::Text { model, .. } => model.config(),
            Self::Diffusion(diffusion) => diffusion.config(),
        }
    }

    fn healthy(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.healthy(),
            Self::Diffusion(diffusion) => diffusion.healthy(),
        }
    }

    fn metrics(&self) -> &metrics::Metrics {
        match self {
            Self::Text { model, .. } => model.metrics(),
            Self::Diffusion(diffusion) => diffusion.metrics(),
        }
    }

    fn metrics_handle(&self) -> Arc<metrics::Metrics> {
        match self {
            Self::Text { model, .. } => model.metrics_handle(),
            Self::Diffusion(diffusion) => diffusion.metrics_handle(),
        }
    }

    fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        match self {
            Self::Text { model, .. } => model.persistent_worker_snapshot(),
            Self::Diffusion(diffusion) => diffusion.persistent_worker_snapshot(),
        }
    }

    #[cfg(feature = "runtime-core")]
    fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        match self {
            Self::Text { model, .. } => model.attach_async_transfers(channels),
            Self::Diffusion(diffusion) => diffusion.attach_async_transfers(channels),
        }
    }

    fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        match self {
            Self::Text { model, .. } => model.input_store(),
            Self::Diffusion(_) => None,
        }
    }

    fn diffusion_catalog(&self) -> Option<&crate::scheduler::DiffusionCatalog> {
        match self {
            Self::Text { model, .. } => model.diffusion_catalog(),
            Self::Diffusion(diffusion) => Some(diffusion.catalog()),
        }
    }

    fn request_stop(&self) {
        match self {
            Self::Text { model, .. } => model.request_stop(),
            Self::Diffusion(diffusion) => diffusion.request_stop(),
        }
    }

    fn wait(&self, timeout: Duration) -> bool {
        match self {
            Self::Text { model, .. } => model.wait(timeout),
            Self::Diffusion(diffusion) => diffusion.wait(timeout),
        }
    }

    fn close(&self) -> Shutdown {
        match self {
            Self::Text { model, .. } => model.close(),
            Self::Diffusion(diffusion) => diffusion.close(),
        }
    }

    fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        match self {
            Self::Text { model, .. } => model.attach_sleep_controller(controller),
            Self::Diffusion(diffusion) => diffusion.attach_sleep_controller(controller),
        }
    }

    fn sleep_status(&self) -> SleepStatus {
        match self {
            Self::Text { model, .. } => model.sleep_status(),
            Self::Diffusion(diffusion) => diffusion.sleep_status(),
        }
    }

    fn sleep_or_transitioning(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.sleep_or_transitioning(),
            Self::Diffusion(diffusion) => diffusion.sleep_or_transitioning(),
        }
    }

    fn has_sleep_controller(&self) -> bool {
        match self {
            Self::Text { model, .. } => model.has_sleep_controller(),
            Self::Diffusion(_) => false,
        }
    }

    fn default_sleep_level(&self) -> SleepLevel {
        match self {
            Self::Text { model, .. } => model.default_sleep_level(),
            Self::Diffusion(_) => SleepLevel::Level1,
        }
    }

    fn validate_sleep(&self, level: SleepLevel) -> Result<()> {
        match self {
            Self::Text { model, .. } => model.validate_sleep(level),
            Self::Diffusion(diffusion) => diffusion.validate_sleep(level),
        }
    }

    fn sleep(&self, level: SleepLevel, timeout: Duration) -> Result<SleepReport> {
        match self {
            Self::Text { model, .. } => model.sleep(level, timeout),
            Self::Diffusion(diffusion) => diffusion.sleep(level, timeout),
        }
    }

    fn validate_wake(&self) -> Result<()> {
        match self {
            Self::Text { model, .. } => {
                if !model.healthy() {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "prepared model runtime is unavailable",
                    ));
                }
                Ok(())
            }
            Self::Diffusion(diffusion) => diffusion.validate_wake(),
        }
    }

    fn wake_up(&self) -> Result<WakeReport> {
        match self {
            Self::Text { model, .. } => model.wake_up(),
            Self::Diffusion(diffusion) => diffusion.wake_up(),
        }
    }

    fn reset_cache(&self) -> Result<CacheResetReport> {
        match self {
            Self::Text { model, .. } => model.reset_cache(),
            Self::Diffusion(_) => Err(Error::admission(
                AdmissionError::Feature,
                "prefix cache reset is not supported for diffusion-only runtimes",
            )),
        }
    }
}

const GENERATED_WINDOW: Duration = Duration::from_secs(60);
const GENERATED_SAMPLE_PERIOD: Duration = Duration::from_secs(5);
struct HttpState {
    first_response: Arc<latency::FirstResponseSamples>,
    log_to_stderr: bool,
    runtime: ServingRuntime,
    capabilities: Arc<crate::model::CoreCapabilities>,
    frontend: Arc<Frontend>,
    images: Option<Arc<ImageProcessor>>,
    frontend_slots: Arc<Semaphore>,
    ingress_slots: Arc<Semaphore>,
    max_body_bytes: usize,
    frontend_capacity: usize,
    ingress_capacity: usize,
    /// Keeps request and tool-call IDs unique across restarts and hosts.
    run: u64,
    ids: AtomicU64,
    api_key: Option<String>,
    videos: Option<Arc<videos::VideoStore>>,
    voice_store: Option<Arc<audio::VoiceStore>>,
    responses: Arc<responses::ResponseStore>,
    thinking_token_budget: Option<u32>,
    context_hint: String,
    capacity_hint: String,
    response_model: String,
    started: Instant,
    generated: Mutex<VecDeque<(Instant, u64)>>,
    accepting: Mutex<bool>,
    /// True only when `sleep_handler` or idle auto-sleep paused admission, so `wake_up_handler`
    /// and wake-on-request never override an explicit operator `Server::pause_admission()`.
    sleep_paused_admission: AtomicBool,
    sleep_on_idle: Option<Duration>,
    sleep_on_idle_level: IdleSleepLevel,
    wake_on_request: bool,
    /// Monotonic milliseconds since `started` of the most recent request activity or wake.
    last_activity_ms: AtomicU64,
    shutdown_tx: watch::Sender<bool>,
    admin_lock: Arc<tokio::sync::Mutex<()>>,
    /// Shared in-flight auto-wake handle so concurrent callers coalesce onto one
    /// detached wake task and cancelling any caller never drops admission restoration.
    in_flight_wake: Mutex<Option<AutoWakeReceiver>>,
    chat_prefixes: Mutex<http::ChatPrefixCache>,
}

type AutoWakeResult = std::result::Result<(), (StatusCode, String)>;
type AutoWakeReceiver = watch::Receiver<Option<AutoWakeResult>>;
/// Distinguishes one server start from another; the standard hasher's keys are random.
fn run_id() -> u64 {
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(0u8)
}

impl HttpState {
    fn touch_activity(&self) {
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_activity_ms.fetch_max(now_ms, Ordering::AcqRel);
    }

    fn idle_elapsed(&self) -> Duration {
        let now_ms = self.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let last_ms = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }

    fn text_runtime(
        &self,
    ) -> std::result::Result<(&Arc<ModelRuntime>, &Arc<crate::grammar::GrammarCompiler>), Error> {
        if !self.capabilities.produces(crate::model::Modality::Text) {
            return Err(Error::admission(
                AdmissionError::Feature,
                "text generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Text {
                model,
                grammar: Some(grammar),
            } => Ok((model, grammar)),
            ServingRuntime::Text { grammar: None, .. } | ServingRuntime::Diffusion(_) => {
                Err(Error::admission(
                    AdmissionError::Feature,
                    "text generation is not supported by this model core",
                ))
            }
        }
    }

    fn supports_diffusion(&self) -> std::result::Result<(), Error> {
        if !self.capabilities.produces(crate::model::Modality::Image) {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Diffusion(_) => Ok(()),
            ServingRuntime::Text { model, .. } if model.supports_diffusion() => Ok(()),
            ServingRuntime::Text { .. } => Err(Error::admission(
                AdmissionError::Feature,
                "image generation is not supported by this model core",
            )),
        }
    }

    fn supports_image_editing(&self) -> std::result::Result<&Arc<ImageProcessor>, Error> {
        if !self.capabilities.image_editing {
            return Err(Error::admission(
                AdmissionError::Feature,
                "image editing is not supported by this model core",
            ));
        }
        self.supports_diffusion()?;
        self.images.as_ref().ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "image editing is not supported by this model core",
            )
        })
    }

    fn generate_diffusion(
        &self,
        requests: Vec<DiffusionRequest>,
    ) -> std::result::Result<Vec<DiffusionGeneration>, Error> {
        self.supports_diffusion()?;
        match &self.runtime {
            ServingRuntime::Diffusion(diffusion) => diffusion.generate(requests),
            ServingRuntime::Text { model, .. } => model.generate_diffusion(requests),
        }
    }

    fn supports_video_diffusion(&self) -> std::result::Result<(), Error> {
        if !self.capabilities.serves_video() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "video generation is not supported by this model core",
            ));
        }
        match &self.runtime {
            ServingRuntime::Diffusion(_) => Ok(()),
            ServingRuntime::Text { model, .. } if model.supports_diffusion() => Ok(()),
            ServingRuntime::Text { .. } => Err(Error::admission(
                AdmissionError::Feature,
                "video generation is not supported by this model core",
            )),
        }
    }

    fn generate_video_diffusion(
        &self,
        request: DiffusionRequest,
    ) -> std::result::Result<DiffusionGeneration, Error> {
        self.supports_video_diffusion()?;
        let mut gens = match &self.runtime {
            ServingRuntime::Diffusion(diffusion) => diffusion.generate(vec![request])?,
            ServingRuntime::Text { model, .. } => model.generate_diffusion(vec![request])?,
        };
        gens.pop().ok_or_else(|| {
            Error::execution(
                ExecutionError::Worker,
                "diffusion runtime returned no generation handle for video request",
            )
        })
    }

    /// Records the generated-token counter, retaining one sample at or before the window start.
    fn sample_generated(&self) {
        let now = Instant::now();
        let tokens = self.runtime.metrics().snapshot(false).generated_tokens;
        let mut samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        samples.push_back((now, tokens));
        while samples.len() > 2 && now.duration_since(samples[1].0) >= GENERATED_WINDOW {
            samples.pop_front();
        }
    }

    fn generated_last_minute(&self) -> u64 {
        let samples = self.generated.lock().unwrap_or_else(|e| e.into_inner());
        match (samples.front(), samples.back()) {
            (Some(first), Some(last)) => last.1.saturating_sub(first.1),
            _ => 0,
        }
    }
}

pub struct Server {
    address: SocketAddr,
    runtime: ServingRuntime,
    control: Mutex<HttpControl>,
    shutdown: Mutex<Option<Shutdown>>,
    dashboard: Mutex<Option<dashboard::Dashboard>>,
    state: Arc<HttpState>,
    http_alive: Arc<AtomicBool>,
}

/// Serving state and bounded HTTP metrics sampled without querying the GPU.
#[derive(Clone, Debug)]
pub struct ServerSnapshot {
    pub first_response: FirstResponseSnapshot,
    pub session_id: u64,
    pub sampled_at_ns: u64,
    pub uptime: Duration,
    pub healthy: bool,
    pub ready: bool,
    pub accepting: bool,
    pub ingress_active: usize,
    pub ingress_capacity: usize,
    pub frontend_active: usize,
    pub frontend_capacity: usize,
    pub model: Snapshot,
}
struct HttpControl {
    stop: Option<oneshot::Sender<()>>,
    thread: Option<JoinHandle<Result<()>>>,
}

/// Readiness must disappear before HTTP runtime cleanup can wait on other work.
struct HttpLifetime(Arc<AtomicBool>);
impl Drop for HttpLifetime {
    fn drop(&mut self) { self.0.store(false, Ordering::Release); }
}

#[derive(Debug)]
pub struct StartFailure {
    pub message: Error,
    pub drained: bool,
}
impl From<Error> for StartFailure {
    fn from(message: Error) -> Self {
        Self {
            message,
            drained: true,
        }
    }
}
impl From<&str> for StartFailure {
    fn from(message: &str) -> Self {
        Error::from(message).into()
    }
}
impl Server {
    /// # Safety
    /// The caller owns stable, exclusive prepared resources until close confirms
    /// both CUDA streams drained. No Python code runs on either native worker.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        model: ModelConfig,
        frontend: Frontend,
        images: Option<ImageProcessor>,
        config: ServerConfig,
        peers: Option<crate::execution::RankPeers>,
    ) -> std::result::Result<Self, StartFailure> {
        unsafe {
            Self::start_with_graph_cost_cache(manifest, model, frontend, images, config, peers, None)
        }
    }

    /// The same exclusive resource and drain contract as `start` applies.
    #[cfg_attr(not(feature = "runtime-core"), allow(dead_code))]
    unsafe fn start_with_graph_cost_cache(
        manifest: ExecutionManifest,
        model: ModelConfig,
        frontend: Frontend,
        mut images: Option<ImageProcessor>,
        config: ServerConfig,
        peers: Option<crate::execution::RankPeers>,
        graph_cost_cache: Option<GraphCostCacheLocation>,
    ) -> std::result::Result<Self, StartFailure> {
        if model.contract.vision.enabled() != images.is_some() {
            return Err("image processor must match prepared vision capabilities".into());
        }
        if let Some(processor) = images.as_mut() {
            crate::server::config::validate_loaded_image_processor(
                &model,
                processor,
                Some(&frontend),
            )?;
        }
        if !(1..=64).contains(&config.frontend_workers)
            || config.max_body_bytes == 0
            || config.max_body_bytes > 256 * 1024 * 1024
        {
            return Err("invalid HTTP admission limits".into());
        }
        let manifest_has_diffusion = manifest.graphs.iter().any(|g| g.kind.is_diffusion());
        let manifest_has_text = manifest.graphs.iter().any(|g| g.kind.is_text_forward());
        let has_diffusion = model.contract.has_diffusion();
        let has_text = model.contract.has_text();
        if manifest_has_diffusion != has_diffusion || manifest_has_text != has_text {
            return Err(
                "execution manifest graph families must match prepared contract modalities".into(),
            );
        }
        let diffusion_only = has_diffusion && !has_text;
        let capabilities = Arc::new(crate::model::CoreCapabilities::from_contract(
            &model.contract,
            &manifest,
        )?);
        for variant in &capabilities.video_outputs {
            if !manifest.is_video_output(variant.graph_index, &variant.buffer) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "VIDEO_NV12_U8 output {:?} in graph {} is not bound in ExecutionManifest",
                        variant.buffer, variant.graph_name
                    ),
                )
                .into());
            }
        }
        for variant in &capabilities.audio_outputs {
            if variant.streaming && !manifest.allows_audio_output_samples(variant.graph_index) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "AUDIO_PCM_F32 output {:?} in graph {} is not bound in ExecutionManifest",
                        variant.buffer, variant.graph_name
                    ),
                )
                .into());
            }
        }
        let run = run_id();
        let video_store = if capabilities.serves_video() {
            let dir = config.video_dir.clone().unwrap_or_else(|| {
                std::env::temp_dir().join(format!("flare-videos-{}-{run:x}", std::process::id()))
            });
            Some(Arc::new(videos::VideoStore::open(dir)?))
        } else {
            None
        };
        let voice_store = if capabilities.speech.as_ref().is_some_and(|s| s.voice_cloning) {
            let dir = config.audio_voices_dir.clone().unwrap_or_else(|| {
                std::env::temp_dir().join(format!("flare-voices-{}-{run:x}", std::process::id()))
            });
            Some(Arc::new(audio::VoiceStore::new(dir)?))
        } else {
            None
        };
        config.validate_thinking_budget(&frontend, &model)?;
        let ingress_capacity = config
            .queue_capacity
            .checked_add(model.limits.max_active)
            .ok_or("HTTP request capacity overflows")?;
        let max_encode_threads = config
            .frontend_workers
            .min(frontend.max_encode_threads());
        let frontend = Arc::new(frontend.with_max_encode_threads(max_encode_threads));
        // SAFETY: The caller grants exclusive graph/storage access and retains
        // their owners until drain. This server propagates that obligation to the
        // native worker and reports uncertain drain through StartFailure or close.
        let runtime = if diffusion_only {
            let _ = graph_cost_cache;
            ServingRuntime::Diffusion(Arc::new(unsafe {
                DiffusionRuntime::start_retaining_drain(
                    manifest,
                    model,
                    config.queue_capacity,
                    config.event_capacity,
                    peers,
                    config.diffusion_scheduling_policy,
                )?
            }))
        } else {
            let grammar = if capabilities.produces(crate::model::Modality::Text) {
                let delimiters =
                    crate::model::reasoning_delimiter_tokens(&frontend, &model.contract.frontend)?;
                Some(Arc::new(crate::grammar::GrammarCompiler::new(
                    frontend.tokenizer(),
                    model.contract.vocabulary,
                    &model.eos_token_ids,
                    &delimiters,
                )?))
            } else {
                None
            };
            let runtime = Arc::new(unsafe {
                ModelRuntime::start_with_graph_cost_cache(
                    manifest,
                    model,
                    config.queue_capacity,
                    config.event_capacity,
                    frontend.clone(),
                    peers,
                    config.scheduling_policy,
                    config.diffusion_scheduling_policy,
                    config.log_to_stderr,
                    graph_cost_cache,
                )?
            });
            ServingRuntime::Text {
                model: runtime,
                grammar,
            }
        };
        let (shutdown_watch_tx, _) = watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(latency::FirstResponseSamples::default()),
            log_to_stderr: config.log_to_stderr,
            runtime: runtime.clone(),
            capabilities,
            frontend,
            images: images.map(Arc::new),
            frontend_slots: Arc::new(Semaphore::new(config.frontend_workers)),
            ingress_slots: Arc::new(Semaphore::new(ingress_capacity)),
            max_body_bytes: config.max_body_bytes,
            frontend_capacity: config.frontend_workers,
            ingress_capacity,
            run,
            ids: AtomicU64::new(1),
            api_key: config.api_key.clone(),
            videos: video_store,
            voice_store,
            responses: Arc::new(responses::ResponseStore::default()),
            thinking_token_budget: config.thinking_token_budget,
            context_hint: config.context_hint.clone(),
            capacity_hint: config.capacity_hint.clone(),
            response_model: models::response_name(runtime.config(), &config.served_names).to_owned(),
            started: Instant::now(),
            generated: Mutex::new(VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: config.sleep_on_idle,
            sleep_on_idle_level: config.sleep_on_idle_level,
            wake_on_request: config.wake_on_request,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: shutdown_watch_tx,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(http::ChatPrefixCache::default()),
        });
        let server_state = state.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let runtime_model = runtime.clone();
        let http_alive = Arc::new(AtomicBool::new(false));
        let worker_alive = http_alive.clone();
        let thread = match thread::Builder::new()
            .name("flare-http".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                    .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot create HTTP runtime: {error}"), error))))?;
                runtime.block_on(async move {
                    let _lifetime = HttpLifetime(worker_alive.clone());
                    let shutdown_state = state.clone();
                    let sampler = state.clone();
                    tokio::spawn(async move {
                        let mut ticks = tokio::time::interval(GENERATED_SAMPLE_PERIOD);
                        loop {
                            ticks.tick().await;
                            sampler.sample_generated();
                        }
                    });
                    if let Some(idle_timeout) = state.sleep_on_idle
                        && !matches!(state.runtime, ServingRuntime::Diffusion(_))
                    {
                        let idle_state = state.clone();
                        tokio::spawn(async move {
                            idle_sleep_loop(idle_state, idle_timeout).await;
                        });
                    }
                    let router = router(state, &config.served_names, config.max_body_bytes);
                    let listener = match tokio::net::TcpListener::bind(config.bind).await {
                        Ok(listener) => listener,
                        Err(error) => {
                            let error = Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot bind HTTP listener: {error}"), error)));
                            let _ = ready_tx.send(Err(error.clone()));
                            return Err(error);
                        }
                    };
                    let address = listener.local_addr().map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?;
                    let max_connections = ingress_capacity
                        .max(64)
                        .saturating_mul(4)
                        .min(4096);
                    let listener = listener::HttpListener::with_limits(
                        listener,
                        config.log_to_stderr,
                        max_connections,
                    );
                    worker_alive.store(true, Ordering::Release);
                    let _ = ready_tx.send(Ok(address));
                    let (drain_tx, drain_rx) = oneshot::channel();
                    let mut serving = tokio::spawn(async move {
                        axum::serve(listener, router)
                            .with_graceful_shutdown(async {
                                let _ = drain_rx.await;
                            })
                            .await
                    });
                    tokio::select! {
                        result=&mut serving=>{runtime_model.request_stop();return result.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?.map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))));},
                        _=shutdown_rx=>{}
                    }
                    shutdown_state.frontend_slots.close();
                    shutdown_state.ingress_slots.close();
                    let _ = shutdown_state.shutdown_tx.send(true);
                    let _ = drain_tx.send(());
                    match tokio::time::timeout(Duration::from_secs(5), &mut serving).await {
                        Ok(result) => result
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error))))?
                            .map_err(|error| Error::Execution(ExecutionError::Worker(Failure::caused_by(error.to_string(), error)))),
                        Err(_) => {
                            serving.abort();
                            let _ = serving.await;
                            Ok(())
                        }
                    }
                })
            }) {
            Ok(thread) => thread,
            Err(error) => {
                let shutdown = runtime.close();
                return Err(StartFailure {
                    message: Error::Execution(ExecutionError::Worker(Failure::caused_by(format!("cannot start HTTP thread: {error}"), error))),
                    drained: shutdown.drained,
                });
            }
        };
        match ready_rx.recv() {
            Ok(Ok(address)) => Ok(Self {
                address,
                runtime,
                control: Mutex::new(HttpControl {
                    stop: Some(shutdown_tx),
                    thread: Some(thread),
                }),
                shutdown: Mutex::new(None),
                dashboard: Mutex::new(None),
                state: server_state,
                http_alive,
            }),
            result => {
                let returned = thread.join().ok().and_then(Result::err);
                let shutdown = runtime.close();
                Err(StartFailure {
                    message: match result {
                        Ok(Err(error)) => error,
                        Err(disconnected) => readiness_failure(
                            "HTTP thread exited before readiness",
                            disconnected,
                            returned,
                        ),
                        Ok(Ok(_)) => unreachable!("ready success handled above"),
                    },
                    drained: shutdown.drained,
                })
            }
        }
    }
    pub fn address(&self) -> SocketAddr {
        self.address
    }
    /// Whether the authenticated routes require the serving key.
    pub fn requires_api_key(&self) -> bool {
        self.state.api_key.is_some()
    }
    /// Structural input/output capabilities derived from the loaded model core.
    pub fn capabilities(&self) -> &crate::model::CoreCapabilities {
        &self.state.capabilities
    }
    /// Both the HTTP serving loop and the native model worker remain live.
    pub fn healthy(&self) -> bool {
        self.http_alive.load(Ordering::Acquire) && self.runtime.healthy()
    }
    /// Lock-free telemetry snapshot from the core's persistent worker, when present.
    pub fn persistent_worker_snapshot(&self) -> Option<PersistentWorkerSnapshot> {
        self.runtime.persistent_worker_snapshot()
    }
    /// Attach lock-free `AsyncTransfer` channel handles for Prometheus telemetry reporting.
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        self.runtime.attach_async_transfers(channels);
    }
    /// Attach a VMM sleep/wake controller owned by the loaded model.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn SleepController>) {
        self.runtime.attach_sleep_controller(controller);
    }
    /// Current VMM sleep state.
    pub fn sleep_status(&self) -> SleepStatus {
        self.runtime.sleep_status()
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<CacheResetReport> {
        self.runtime.reset_cache()
    }
    pub fn snapshot(&self) -> ServerSnapshot {
        let accepting = *self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        let healthy = self.healthy();
        ServerSnapshot {
            first_response: self.state.first_response.snapshot(),
            session_id: self.state.run,
            sampled_at_ns: observation::monotonic_ns(),
            uptime: self.state.started.elapsed(),
            healthy,
            ready: healthy && accepting && !self.state.ingress_slots.is_closed(),
            accepting,
            ingress_active: self.state.ingress_capacity.saturating_sub(self.state.ingress_slots.available_permits()),
            ingress_capacity: self.state.ingress_capacity,
            frontend_active: self.state.frontend_capacity.saturating_sub(self.state.frontend_slots.available_permits()),
            frontend_capacity: self.state.frontend_capacity,
            model: self.runtime.metrics().snapshot(self.runtime.config().has_learned_drafts()),
        }
    }
    /// Rejects subsequent HTTP generation requests while admitted responses finish.
    pub fn pause_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = false;
    }
    pub fn resume_admission(&self) {
        let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if !self.healthy() || self.state.ingress_slots.is_closed() {
            self.state
                .sleep_paused_admission
                .store(false, Ordering::Release);
            return;
        }
        if self.runtime.sleep_or_transitioning() {
            // Defer reopening HTTP admission until the sleep lifecycle returns to awake.
            self.state
                .sleep_paused_admission
                .store(true, Ordering::Release);
            return;
        }
        self.state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = true;
    }
    /// Waits for HTTP preparation and response owners after admission is paused.
    /// A timed-out wait leaves the server paused and permits resuming admission.
    pub fn wait_for_requests(&self, timeout: Duration) -> bool {
        let started = Instant::now();
        loop {
            match ingress_drain_poll(&self.state) {
                Some(true) => return true,
                None => return false,
                Some(false) => {}
            }
            if !self.healthy() || started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())));
        }
    }
    pub fn wait(&self, timeout: Duration) -> bool {
        self.runtime.wait(timeout) && self.healthy()
    }
    pub fn start_dashboard(&self) -> std::io::Result<bool> {
        let _control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        let mut dashboard = self.dashboard.lock().unwrap_or_else(|e| e.into_inner());
        if dashboard.is_none() && self.healthy() {
            *dashboard = dashboard::Dashboard::start(
                self.runtime.metrics_handle(),
                format!("{} · {}", self.runtime.config().model_id, self.address),
                self.runtime.config().has_learned_drafts(),
            )?;
        }
        Ok(dashboard.is_some())
    }
    pub fn stop_dashboard(&self) {
        self.dashboard
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
    pub fn close(&self) -> Shutdown {
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        self.stop_dashboard();
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        {
            let mut accepting = self.state.accepting.lock().unwrap_or_else(|e| e.into_inner());
            *accepting = false;
            // Closing retains admitted permits but permanently prevents resume,
            // before the HTTP worker can observe its shutdown signal.
            self.state.ingress_slots.close();
            let _ = self.state.shutdown_tx.send(true);
        }
        if let Some(stop) = control.stop.take() {
            let _ = stop.send(());
        }
        let mut http_error = None;
        if let Some(thread) = control.thread.take() {
            match thread.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    http_error = Some(error);
                }
                Err(_) => {
                    http_error = Some(Error::execution(
                        ExecutionError::Worker,
                        "HTTP thread panicked",
                    ));
                }
            }
        }
        let mut shutdown = self.runtime.close();
        if shutdown.error.is_none() { shutdown.error = http_error; }
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.close();
    }
}

/// Routes generation and model discovery behind API-key authentication; health
/// and metrics expose no request content and stay unauthenticated.
fn router(state: Arc<HttpState>, served_names: &[String], max_body_bytes: usize) -> Router {
    let tokenizer_names: Arc<[String]> = models::model_names(state.runtime.config(), served_names).into();
    let model_catalog = Arc::new(models::ModelCatalog::new(
        state.runtime.config(),
        &state.capabilities,
        served_names,
        state.thinking_token_budget,
    ));
    Router::new()
        .merge(models::router_with_catalog(model_catalog.clone()))
        .route("/v1/images/generations", post(images::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/images/edits", post(images::edit).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/tokenize", post(tokenize::handle).layer(Extension(tokenizer_names)).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route(
            "/v1/videos",
            MethodRouter::new()
                .post(
                    videos::create
                        .layer(Extension(model_catalog.clone()))
                        .layer(middleware::from_fn_with_state(state.clone(), admit_http)),
                )
                .get(videos::list),
        )
        .route("/v1/videos/{id}", get(videos::retrieve).delete(videos::delete))
        .route("/v1/videos/{id}/content", get(videos::content))
        .route(
            "/v1/audio/speech",
            post(audio::create_speech)
                .layer(Extension(model_catalog))
                .layer(middleware::from_fn_with_state(state.clone(), admit_http)),
        )
        .route(
            "/v1/audio/voices",
            MethodRouter::new()
                .get(audio::list_voices)
                .post(audio::create_voice),
        )
        .route("/v1/audio/voices/{voice_id}", delete(audio::delete_voice))
        .route("/v1/chat/completions", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/completions", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/messages", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/messages/count_tokens", post(http::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route(
            "/v1/responses",
            MethodRouter::new()
                .post(http::generate.layer(middleware::from_fn_with_state(state.clone(), admit_http)))
                .get(websocket::responses_websocket),
        )
        .route(
            "/v1/responses/{id}",
            get(responses::retrieve).delete(responses::delete),
        )
        .route("/v1/systemone", post(protocol::decisions::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/decisions", post(protocol::decisions::generate).layer(middleware::from_fn_with_state(state.clone(), admit_http)))
        .route("/v1/sleep", get(sleep_status_handler).post(sleep_handler))
        .route("/v1/wake_up", post(wake_up_handler))
        .route("/v1/cache/reset", post(cache_reset_handler))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/worker", get(worker_telemetry))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .with_state(state)
}

async fn health(State(state): State<Arc<HttpState>>) -> Response {
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let sleep = state.runtime.sleep_status();
    if sleep.is_sleeping {
        Json(json!({"status": "sleeping", "level": sleep.level})).into_response()
    } else {
        Json(json!({"status": "ok"})).into_response()
    }
}

const DEFAULT_SLEEP_TIMEOUT_SECS: u64 = 30;
const MAX_SLEEP_TIMEOUT_SECS: u64 = 3600;

#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct SleepRequestBody {
    level: Option<u8>,
    timeout_seconds: Option<u64>,
}

fn parse_sleep_params(
    query: Option<&str>,
    body: &[u8],
) -> std::result::Result<(SleepLevel, Duration), String> {
    let mut query_level: Option<u8> = None;
    let mut query_timeout: Option<u64> = None;
    if let Some(query) = query {
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            let (key, val) = pair
                .split_once('=')
                .ok_or_else(|| format!("malformed query parameter {pair:?}"))?;
            match key {
                "level" => {
                    let parsed = val
                        .parse::<u8>()
                        .map_err(|_| format!("invalid sleep level {val:?}"))?;
                    query_level = Some(parsed);
                }
                "timeout_seconds" => {
                    let parsed = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid timeout_seconds {val:?}"))?;
                    query_timeout = Some(parsed);
                }
                other => return Err(format!("unknown query parameter {other:?}")),
            }
        }
    }
    let body_req: SleepRequestBody = if body.iter().all(u8::is_ascii_whitespace) {
        SleepRequestBody::default()
    } else {
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON body: {e}"))?
    };
    if let (Some(q), Some(b)) = (query_level, body_req.level)
        && q != b
    {
        return Err(format!(
            "conflicting sleep level between query ({q}) and body ({b})"
        ));
    }
    if let (Some(q), Some(b)) = (query_timeout, body_req.timeout_seconds)
        && q != b
    {
        return Err(format!(
            "conflicting timeout_seconds between query ({q}) and body ({b})"
        ));
    }
    let raw_level = query_level.or(body_req.level).unwrap_or(1);
    let level = SleepLevel::from_u8(raw_level).map_err(|e| e.to_string())?;
    let timeout_secs = query_timeout
        .or(body_req.timeout_seconds)
        .unwrap_or(DEFAULT_SLEEP_TIMEOUT_SECS);
    if !(1..=MAX_SLEEP_TIMEOUT_SECS).contains(&timeout_secs) {
        return Err(format!(
            "timeout_seconds must be between 1 and {MAX_SLEEP_TIMEOUT_SECS}"
        ));
    }
    Ok((level, Duration::from_secs(timeout_secs)))
}

/// Poll whether paused HTTP ingress has drained:
/// - `None`: admission was resumed while waiting (abort drain).
/// - `Some(true)`: all ingress permits are free.
/// - `Some(false)`: at least one HTTP generation request is still active.
fn ingress_drain_poll(state: &HttpState) -> Option<bool> {
    let accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if *accepting {
        return None;
    }
    Some(state.ingress_slots.available_permits() == state.ingress_capacity)
}

async fn wait_for_ingress_drain(state: &HttpState, timeout: Duration) -> bool {
    let started = Instant::now();
    loop {
        match ingress_drain_poll(state) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if !state.runtime.healthy() || started.elapsed() >= timeout {
            return false;
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        tokio::time::sleep(Duration::from_millis(10).min(remaining)).await;
    }
}

fn restore_sleep_paused_admission(state: &HttpState) {
    let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
    if state.runtime.sleep_or_transitioning() {
        return;
    }
    if state
        .sleep_paused_admission
        .swap(false, Ordering::AcqRel)
        && state.runtime.healthy()
        && !state.ingress_slots.is_closed()
    {
        *accepting = true;
    }
}

struct RestoreAdmissionOnDrop {
    state: Arc<HttpState>,
    armed: bool,
}

impl Drop for RestoreAdmissionOnDrop {
    fn drop(&mut self) {
        if self.armed {
            restore_sleep_paused_admission(&self.state);
        }
    }
}

async fn execute_wake_locked(
    state: &Arc<HttpState>,
) -> std::result::Result<WakeReport, (StatusCode, String)> {
    let runtime = state.runtime.clone();
    match tokio::task::spawn_blocking(move || runtime.wake_up()).await {
        Ok(Ok(report)) => {
            state.touch_activity();
            restore_sleep_paused_admission(state);
            Ok(report)
        }
        Ok(Err(err)) => Err((status(&err), err.to_string())),
        Err(_) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "wake task panicked before completion".to_owned(),
        )),
    }
}

async fn sleep_status_handler(State(state): State<Arc<HttpState>>) -> Response {
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    Json(state.runtime.sleep_status()).into_response()
}

async fn sleep_handler(
    State(state): State<Arc<HttpState>>,
    uri: Uri,
    body: axum::body::Bytes,
) -> Response {
    let (level, timeout) = match parse_sleep_params(uri.query(), &body) {
        Ok(parsed) => parsed,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let admin = state.admin_lock.clone().lock_owned().await;
    if *state.shutdown_tx.borrow() || !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    if let Err(err) = state.runtime.validate_sleep(level) {
        return error(status(&err), err);
    }
    let started = Instant::now();
    let already_sleeping = state.runtime.sleep_status().is_sleeping;
    let mut rollback_on_cancel = RestoreAdmissionOnDrop {
        state: state.clone(),
        armed: false,
    };
    if !already_sleeping {
        let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
        if *accepting {
            *accepting = false;
            state.sleep_paused_admission.store(true, Ordering::Release);
            rollback_on_cancel.armed = true;
        }
    }
    if !already_sleeping && !wait_for_ingress_drain(&state, timeout).await {
        return error(
            StatusCode::CONFLICT,
            "timed out waiting for active requests to finish before sleep",
        );
    }
    // Native sleep is now starting and cannot be cancelled; transfer admin_lock
    // and failure-rollback ownership into a detached task so client disconnect
    // cannot drop admin_lock early or wedge admission on failure.
    rollback_on_cancel.armed = false;
    let remaining = timeout.saturating_sub(started.elapsed()).max(Duration::from_secs(1));
    let sleep_state = state.clone();
    let result = tokio::spawn(async move {
        let _admin = admin;
        let runtime = sleep_state.runtime.clone();
        match tokio::task::spawn_blocking(move || runtime.sleep(level, remaining)).await {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(err)) => {
                restore_sleep_paused_admission(&sleep_state);
                Err((status(&err), err.to_string()))
            }
            Err(_) => {
                restore_sleep_paused_admission(&sleep_state);
                Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "sleep task panicked before completion".to_owned(),
                ))
            }
        }
    })
    .await;
    match result {
        Ok(Ok(report)) => Json(json!({
            "is_sleeping": true,
            "level": report.level,
            "reclaimed_bytes": report.reclaimed_bytes,
            "kept_mapped_bytes": report.kept_mapped_bytes,
            "host_backup_bytes": report.host_backup_bytes,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "elapsed_ms": started.elapsed().as_millis() as u64,
        }))
        .into_response(),
        Ok(Err((code, message))) => error(code, message),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "sleep task panicked before completion",
        ),
    }
}

async fn wake_up_handler(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    if !body.iter().all(u8::is_ascii_whitespace) {
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let wake_state = state.clone();
    let result = tokio::spawn(async move {
        let _admin = wake_state.admin_lock.clone().lock_owned().await;
        if *wake_state.shutdown_tx.borrow() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".to_owned(),
            ));
        }
        if let Err(err) = wake_state.runtime.validate_wake() {
            return Err((status(&err), err.to_string()));
        }
        let started = Instant::now();
        execute_wake_locked(&wake_state)
            .await
            .map(|report| (report, started.elapsed()))
    })
    .await;
    match result {
        Ok(Ok((report, elapsed))) => Json(json!({
            "is_sleeping": false,
            "level": Value::Null,
            "restored_bytes": report.restored_bytes,
            "elapsed_ms": elapsed.as_millis() as u64,
        }))
        .into_response(),
        Ok(Err((code, message))) => error(code, message),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "wake task panicked before completion",
        ),
    }
}

async fn idle_sleep_loop(state: Arc<HttpState>, idle_timeout: Duration) {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let poll = (idle_timeout / 4)
        .max(Duration::from_millis(25))
        .min(Duration::from_secs(1));
    loop {
        tokio::select! {
            _ = tokio::time::sleep(poll) => {}
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    return;
                }
            }
        }
        if *shutdown_rx.borrow() || !state.runtime.healthy() {
            return;
        }
        // Any active HTTP request (including long-lived SSE streams) keeps the idle clock reset.
        if state.ingress_slots.available_permits() < state.ingress_capacity {
            state.touch_activity();
            continue;
        }
        if !state.runtime.has_sleep_controller()
            || state.runtime.sleep_or_transitioning()
            || state.idle_elapsed() < idle_timeout
        {
            continue;
        }
        let _admin = tokio::select! {
            guard = state.admin_lock.lock() => guard,
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    return;
                }
                continue;
            }
        };
        if !state.runtime.healthy()
            || !state.runtime.has_sleep_controller()
            || state.runtime.sleep_or_transitioning()
        {
            continue;
        }
        if state.ingress_slots.available_permits() < state.ingress_capacity
            || state.idle_elapsed() < idle_timeout
        {
            continue;
        }
        let level = state
            .sleep_on_idle_level
            .resolve(state.runtime.default_sleep_level());
        if let Err(err) = state.runtime.validate_sleep(level) {
            if state.log_to_stderr {
                eprintln!("warning: idle sleep (level {}) skipped: {err}", level.as_u8());
            }
            if matches!(err, Error::Admission(AdmissionError::Feature(_))) {
                return;
            }
            state.touch_activity();
            continue;
        }
        {
            let mut accepting = state.accepting.lock().unwrap_or_else(|e| e.into_inner());
            if !*accepting {
                // Respect explicit operator admission pause instead of overriding it.
                continue;
            }
            if state.ingress_slots.available_permits() < state.ingress_capacity {
                state.touch_activity();
                continue;
            }
            if state.idle_elapsed() < idle_timeout {
                continue;
            }
            *accepting = false;
            state.sleep_paused_admission.store(true, Ordering::Release);
        }
        let drain_timeout = Duration::from_secs(DEFAULT_SLEEP_TIMEOUT_SECS);
        if !wait_for_ingress_drain(&state, drain_timeout).await {
            restore_sleep_paused_admission(&state);
            state.touch_activity();
            continue;
        }
        let runtime = state.runtime.clone();
        let result = tokio::task::spawn_blocking(move || runtime.sleep(level, drain_timeout)).await;
        match result {
            Ok(Ok(_report)) => {}
            Ok(Err(err)) => {
                if !state.runtime.sleep_status().is_sleeping {
                    restore_sleep_paused_admission(&state);
                }
                if state.log_to_stderr {
                    eprintln!("warning: idle sleep (level {}) failed: {err}", level.as_u8());
                }
                if matches!(err, Error::Admission(AdmissionError::Feature(_))) {
                    return;
                }
                state.touch_activity();
            }
            Err(_) => {
                if !state.runtime.sleep_status().is_sleeping {
                    restore_sleep_paused_admission(&state);
                }
                state.touch_activity();
            }
        }
    }
}

struct ClearInFlightWake {
    state: Arc<HttpState>,
    cleared: bool,
}

impl ClearInFlightWake {
    fn clear(&mut self) {
        if !self.cleared {
            self.cleared = true;
            *self
                .state
                .in_flight_wake
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
    }
}

impl Drop for ClearInFlightWake {
    fn drop(&mut self) {
        self.clear();
    }
}

async fn run_detached_auto_wake(
    state: &Arc<HttpState>,
    clear_guard: &mut ClearInFlightWake,
) -> AutoWakeResult {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let admin = loop {
        if *shutdown_rx.borrow() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "prepared model runtime is unavailable".into(),
            ));
        }
        tokio::select! {
            guard = state.admin_lock.clone().lock_owned() => break guard,
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        "prepared model runtime is unavailable".into(),
                    ));
                }
            }
        }
    };
    let outcome = if *shutdown_rx.borrow() || !state.runtime.healthy() {
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ))
    } else if !state.runtime.sleep_or_transitioning() {
        restore_sleep_paused_admission(state);
        Ok(())
    } else if !state.sleep_paused_admission.load(Ordering::Acquire) {
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "HTTP admission is paused".into(),
        ))
    } else {
        execute_wake_locked(state).await.map(|_| ())
    };
    // Clear the singleflight slot before releasing admin_lock so awakened waiters
    // observe restored admission and an uncontended lock, while post-failure
    // arrivals can initiate a fresh wake attempt.
    clear_guard.clear();
    drop(admin);
    outcome
}

fn start_or_join_auto_wake(state: &Arc<HttpState>) -> AutoWakeReceiver {
    let mut slot = state
        .in_flight_wake
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(rx) = slot.as_ref() {
        return rx.clone();
    }
    let (tx, rx) = watch::channel(None);
    *slot = Some(rx.clone());
    drop(slot);

    let wake_state = state.clone();
    tokio::spawn(async move {
        let mut clear_guard = ClearInFlightWake {
            state: wake_state.clone(),
            cleared: false,
        };
        let outcome = run_detached_auto_wake(&wake_state, &mut clear_guard).await;
        clear_guard.clear();
        let _ = tx.send(Some(outcome));
    });

    rx
}

async fn wake_for_request(state: &Arc<HttpState>) -> AutoWakeResult {
    let mut shutdown_rx = state.shutdown_tx.subscribe();
    if *shutdown_rx.borrow() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    let mut rx = start_or_join_auto_wake(state);
    loop {
        if let Some(outcome) = rx.borrow_and_update().clone() {
            return outcome;
        }
        tokio::select! {
            changed = rx.changed() => {
                if let Some(outcome) = rx.borrow_and_update().clone() {
                    return outcome;
                }
                if changed.is_err() {
                    return Err((
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "wake task exited before completion".into(),
                    ));
                }
            }
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        "prepared model runtime is unavailable".into(),
                    ));
                }
            }
        }
    }
}

async fn cache_reset_handler(
    State(state): State<Arc<HttpState>>,
    body: axum::body::Bytes,
) -> Response {
    if !body.iter().all(u8::is_ascii_whitespace) {
        let parsed: std::result::Result<serde_json::Map<String, Value>, _> =
            serde_json::from_slice(&body);
        if let Err(err) = parsed {
            return error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    }
    let _admin = state.admin_lock.lock().await;
    if !state.runtime.healthy() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let runtime = state.runtime.clone();
    match tokio::task::spawn_blocking(move || runtime.reset_cache()).await {
        Ok(Ok(report)) => Json(json!({
            "reset": true,
            "evicted_checkpoints": report.evicted_checkpoints,
            "evicted_pages": report.evicted_pages,
            "evicted_snapshots": report.evicted_snapshots,
            "remaining_checkpoints": report.remaining_checkpoints,
        }))
        .into_response(),
        Ok(Err(err)) => error(status(&err), err),
        Err(_) => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "cache reset task panicked before completion",
        ),
    }
}
async fn worker_telemetry(State(state): State<Arc<HttpState>>) -> Response {
    worker_telemetry_response(
        state.runtime.persistent_worker_snapshot(),
        state.started.elapsed(),
        SystemTime::now(),
    )
}
fn worker_telemetry_response(
    snapshot: Option<PersistentWorkerSnapshot>,
    uptime: Duration,
    now: SystemTime,
) -> Response {
    match snapshot {
        Some(snapshot) => {
            Json(WorkerTelemetryResponse::from_snapshot(snapshot, uptime, now)).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": "no persistent worker is configured for this model",
                    "type": "not_found_error"
                }
            })),
        )
            .into_response(),
    }
}
async fn metrics(State(state): State<Arc<HttpState>>, uri: Uri, headers: HeaderMap) -> Response {
    let first_response = state.first_response.snapshot();
    let accept = headers.get(header::ACCEPT).and_then(|value| value.to_str().ok());
    let format = match metrics::Format::negotiate(uri.query(), accept) {
        Ok(format) => format,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let input_metrics = metrics::input_metrics(
        state.runtime.input_store().map(|store| store.stats()).unwrap_or_default(),
        state.images.as_ref().map(|processor| processor.preparation_counts()).unwrap_or_default(),
    );
    if format == metrics::Format::Json {
        let learned_drafter = state.runtime.config().has_learned_drafts();
        let snapshot = state.runtime.metrics().snapshot(learned_drafter);
        let mut value = snapshot.json(learned_drafter);
        if let Some(object) = value.as_object_mut() {
            object.insert("first_response".into(), serde_json::to_value(first_response).unwrap());
            for (name, _, _, count) in input_metrics {
                object.insert(name.into(), count.into());
            }
            if let Some(worker) = state.runtime.persistent_worker_snapshot() {
                object.insert("persistent_worker".into(), serde_json::to_value(worker).unwrap());
            }
            let sleep = state.runtime.sleep_status();
            object.insert(
                "sleep".into(),
                json!({
                    "is_sleeping": sleep.is_sleeping,
                    "level": sleep.level,
                }),
            );
        }
        return ([(header::VARY, "accept")], Json(value)).into_response();
    }
    let mut text = state.runtime.metrics().render();
    process::append(&mut text).await;
    for (name, help, value) in [
        ("first_response_samples", "Retained eligible server-side first-response samples in the rolling window.", first_response.samples),
        ("first_response_window_seconds", "Retention window for first-response observations.", first_response.window_seconds),
        ("first_response_capacity", "Maximum retained first-response observations.", first_response.capacity as u64),
        ("first_response_truncated", "Eligible observations were evicted before their window expired.", u64::from(first_response.truncated)),
    ] { metrics::metric(&mut text, name, "gauge", help, value); }
    if let Some(median) = first_response.median_seconds {
        use std::fmt::Write;
        let _ = writeln!(text, "# HELP flare_first_response_median_seconds Server-side HTTP admission to first offered answer or reasoning text.\n# TYPE flare_first_response_median_seconds gauge\nflare_first_response_median_seconds {median}");
    }
    for (name, kind, help, value) in input_metrics {
        metrics::metric(&mut text, name, kind, help, value);
    }
    for (name, help, value) in [
        (
            "http_inflight_requests",
            "Reserved HTTP admission slots; a batch holds one slot per generation.",
            state.ingress_capacity - state.ingress_slots.available_permits(),
        ),
        (
            "http_request_capacity",
            "Maximum simultaneous reserved HTTP generation slots.",
            state.ingress_capacity,
        ),
        (
            "frontend_active_workers",
            "CPU workers preparing tokenizer, image and grammar inputs.",
            state.frontend_capacity - state.frontend_slots.available_permits(),
        ),
        (
            "frontend_worker_capacity",
            "Maximum simultaneous CPU preparation workers.",
            state.frontend_capacity,
        ),
        (
            "uptime_seconds",
            "Seconds since the HTTP listener started.",
            state.started.elapsed().as_secs() as usize,
        ),
        (
            "generated_tokens_last_minute",
            "Committed generated tokens during the most recent minute, sampled every five seconds.",
            state.generated_last_minute() as usize,
        ),
        (
            "sleeping",
            "Whether GPU VMM physical backing is currently released for sleep (1=sleeping, 0=awake).",
            usize::from(state.runtime.sleep_status().is_sleeping),
        ),
    ] {
        metrics::metric(&mut text, name, "gauge", help, value as u64);
    }
    (
        [
            (header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8"),
            (header::VARY, "accept"),
        ],
        text,
    )
        .into_response()
}
fn readiness_failure(
    message: &'static str,
    disconnected: std::sync::mpsc::RecvError,
    returned: Option<Error>,
) -> Error {
    let cause = match returned {
        Some(error) => Failure::caused_by(message, error),
        None => Failure::caused_by(message, disconnected),
    };
    ExecutionError::Worker(cause).into()
}

fn status(failure: &Error) -> StatusCode {
    match failure {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        Error::Admission(AdmissionError::Conflict(_)) => StatusCode::CONFLICT,
        Error::Admission(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_code(failure: &Error) -> &'static str {
    match failure {
        Error::Admission(AdmissionError::Capacity(_)) => "capacity_exhausted",
        Error::Admission(AdmissionError::Unavailable(_)) => "server_unavailable",
        Error::Admission(AdmissionError::Conflict(_)) => "conflict",
        Error::Admission(AdmissionError::Context(_)) => "context_length_exceeded",
        Error::Admission(AdmissionError::Feature(_)) => "unsupported_feature",
        Error::Admission(AdmissionError::Grammar(_)) => "invalid_grammar",
        Error::Admission(AdmissionError::Image(_)) => "invalid_image",
        Error::Admission(AdmissionError::Invalid(_)) => "invalid_request",
        Error::Execution(ExecutionError::Capacity(_)) => "execution_capacity_exceeded",
        _ => "server_error",
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

async fn authorize(State(state): State<Arc<HttpState>>, request: Request, next: Next) -> Response {
    let protocol = protocol::Protocol::from_path(request.uri().path());
    if let Some(key) = &state.api_key {
        let authorization = request.headers().get(axum::http::header::AUTHORIZATION);
        let bearer = authorization.and_then(|value| value.as_bytes().strip_prefix(b"Bearer "));
        let anthropic = (protocol == protocol::Protocol::Messages)
            .then(|| request.headers().get("x-api-key"))
            .flatten()
            .map(|v| v.as_bytes());
        let valid = (authorization.is_none() || bearer.is_some())
            && bearer
                .or(anthropic)
                .is_some_and(|v| constant_time_eq(v, key.as_bytes()))
            && bearer
                .into_iter()
                .chain(anthropic)
                .all(|v| constant_time_eq(v, key.as_bytes()));
        if !valid {
            return http::error(
                protocol,
                StatusCode::UNAUTHORIZED,
                "missing or invalid API key",
            );
        }
    }
    next.run(request).await
}

fn error(status: StatusCode, message: impl std::fmt::Display) -> Response {
    (
        status,
        Json(json!({"error":{"message":message.to_string(),"type":"invalid_request_error"}})),
    )
        .into_response()
}

enum AdmitOutcome {
    Admitted(Arc<OwnedSemaphorePermit>),
    SleepPaused((StatusCode, String)),
    Rejected((StatusCode, String)),
}

fn try_admit_generation(state: &HttpState) -> AdmitOutcome {
    if !state.runtime.healthy() {
        return AdmitOutcome::Rejected((
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable".into(),
        ));
    }
    let result = acquire_ingress_checked(
        &state.accepting,
        &state.sleep_paused_admission,
        &state.ingress_slots,
    );
    match result {
        Ok(permit) => AdmitOutcome::Admitted(Arc::new(permit)),
        Err((IngressRejection::Paused, sleep_paused)) => {
            let message = if state.runtime.sleep_status().is_sleeping {
                "server is sleeping"
            } else {
                "HTTP admission is paused"
            };
            let err = (StatusCode::SERVICE_UNAVAILABLE, message.into());
            if sleep_paused {
                AdmitOutcome::SleepPaused(err)
            } else {
                AdmitOutcome::Rejected(err)
            }
        }
        Err((IngressRejection::Full, _)) => {
            state
                .runtime
                .metrics()
                .admission_rejected(metrics::AdmissionLimit::HttpSlots);
            let mut message = format!(
                "native HTTP admission is full: {} requests are active or queued",
                state.ingress_capacity
            );
            if !state.capacity_hint.is_empty() {
                message = format!("{message}; {}", state.capacity_hint);
            }
            AdmitOutcome::Rejected((StatusCode::TOO_MANY_REQUESTS, message))
        }
    }
}

fn admit_generation(
    state: &HttpState,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    match try_admit_generation(state) {
        AdmitOutcome::Admitted(permit) => Ok(permit),
        AdmitOutcome::SleepPaused(err) | AdmitOutcome::Rejected(err) => Err(err),
    }
}

async fn admit_generation_with_wake(
    state: &Arc<HttpState>,
) -> std::result::Result<Arc<OwnedSemaphorePermit>, (StatusCode, String)> {
    let permit = match try_admit_generation(state) {
        AdmitOutcome::Admitted(permit) => permit,
        AdmitOutcome::SleepPaused(_) if state.wake_on_request && state.runtime.healthy() => {
            wake_for_request(state).await?;
            admit_generation(state)?
        }
        AdmitOutcome::SleepPaused(err) | AdmitOutcome::Rejected(err) => return Err(err),
    };
    state.touch_activity();
    Ok(permit)
}

async fn admit_http(
    State(state): State<Arc<HttpState>>,
    mut request: Request,
    next: Next,
) -> Response {
    let protocol = protocol::Protocol::from_path(request.uri().path());
    let ingress = match admit_generation_with_wake(&state).await {
        Ok(permit) => permit,
        Err((status, message)) => return http::error(protocol, status, message),
    };
    request.extensions_mut().insert(ingress);
    request.extensions_mut().insert(AdmittedAt(Instant::now()));
    let response = next.run(request).await;
    state.touch_activity();
    response
}

enum IngressRejection { Paused, Full }
#[derive(Clone, Copy)]
struct AdmittedAt(Instant);

fn acquire_ingress_checked(
    accepting: &Mutex<bool>,
    sleep_paused_admission: &AtomicBool,
    slots: &Arc<Semaphore>,
) -> std::result::Result<OwnedSemaphorePermit, (IngressRejection, bool)> {
    let accepting = accepting.lock().unwrap_or_else(|e| e.into_inner());
    if !*accepting {
        return Err((
            IngressRejection::Paused,
            sleep_paused_admission.load(Ordering::Acquire),
        ));
    }
    slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| (IngressRejection::Full, false))
}

#[cfg(test)]
fn acquire_ingress(
    accepting: &Mutex<bool>,
    slots: &Arc<Semaphore>,
) -> std::result::Result<OwnedSemaphorePermit, IngressRejection> {
    acquire_ingress_checked(accepting, &AtomicBool::new(false), slots).map_err(|(err, _)| err)
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn pausing_preserves_admitted_permits_and_resuming_reopens_capacity() {
        let accepting = Mutex::new(true);
        let slots = Arc::new(Semaphore::new(2));
        let admitted = acquire_ingress(&accepting, &slots).unwrap_or_else(|_| panic!("initial admission failed"));
        *accepting.lock().unwrap() = false;
        assert!(matches!(acquire_ingress(&accepting, &slots), Err(IngressRejection::Paused)));
        assert_eq!(slots.available_permits(), 1);
        drop(admitted);
        assert_eq!(slots.available_permits(), 2);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }

    #[test]
    fn pause_barrier_prevents_concurrent_admissions_until_resume() {
        let accepting = Arc::new(Mutex::new(true));
        let slots = Arc::new(Semaphore::new(128));
        let begin = Arc::new(std::sync::Barrier::new(2));
        let worker_accepting = accepting.clone();
        let worker_slots = slots.clone();
        let worker_begin = begin.clone();
        let worker = thread::spawn(move || {
            worker_begin.wait();
            for _ in 0..10_000 {
                assert!(matches!(acquire_ingress(&worker_accepting, &worker_slots), Err(IngressRejection::Paused)));
            }
        });
        *accepting.lock().unwrap() = false;
        begin.wait();
        worker.join().unwrap();
        assert_eq!(slots.available_permits(), 128);
        *accepting.lock().unwrap() = true;
        assert!(acquire_ingress(&accepting, &slots).is_ok());
    }
}

#[cfg(test)]
fn chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish: Value,
    include_usage: bool,
) -> Value {
    chunk_for_index(id, created, model, 0, delta, finish, include_usage)
}

fn chunk_for_index(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    delta: Value,
    finish: Value,
    include_usage: bool,
) -> Value {
    let mut value = json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":index,"delta":delta,"finish_reason":finish}]});
    if include_usage {
        value["usage"] = Value::Null;
    }
    value
}

fn observed_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    token: u32,
    timestamp_ns: Option<u64>,
    include_usage: bool,
) -> Value {
    let mut value = chunk_for_index(id, created, model, index, json!({}), Value::Null, include_usage);
    value["choices"][0]["token_ids"] = json!([token]);
    if let Some(timestamp) = timestamp_ns {
        value["choices"][0]["token_timestamps_ns"] = json!([timestamp]);
    }
    value
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn readiness_failure_keeps_worker_cause_with_unchanged_fallback_message() {
        use std::error::Error as _;
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let joined = std::thread::spawn(move || -> Result<()> {
            drop(tx);
            Err(ExecutionError::Worker(Failure::caused_by(
                "cannot create HTTP runtime: denied",
                std::io::Error::from_raw_os_error(13),
            ))
            .into())
        });
        let disconnected = rx.recv().unwrap_err();
        let returned = joined.join().unwrap().err();
        let error = readiness_failure(
            "HTTP thread exited before readiness",
            disconnected,
            returned,
        );
        assert!(matches!(error, Error::Execution(ExecutionError::Worker(_))));
        assert_eq!(error.to_string(), "HTTP thread exited before readiness");
        let worker = error.source().unwrap().downcast_ref::<Error>().unwrap();
        assert_eq!(
            worker
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(13)
        );
    }

    #[tokio::test]
    async fn typed_status_and_wire_messages_preserve_admission_and_execution_boundaries() {
        let cases = [
            (
                Error::admission(AdmissionError::Invalid, "invalid sampling parameters"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Feature,
                    "parallel_tool_calls=false is not implemented",
                ),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "invalid grammar"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "invalid image base64"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "native request queue is full"),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Context, "prompt exceeds the context"),
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(
                    AdmissionError::Unavailable,
                    "prepared model runtime is unavailable",
                ),
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::execution(ExecutionError::Poisoned, "executor failed"),
                StatusCode::INTERNAL_SERVER_ERROR,
            ),
        ];
        for (failure, status) in cases {
            let message = failure.to_string();
            let response = error(super::status(&failure), failure);
            assert_eq!(response.status(), status);
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["message"], message);
        }
    }

    #[test]
    fn raw_metadata_chunks_never_duplicate_text_or_hide_eos() {
        let ordinary = chunk(
            "x",
            1,
            "model",
            json!({"content":"answer"}),
            Value::Null,
            false,
        );
        assert!(ordinary.get("usage").is_none());
        assert!(ordinary["choices"][0].get("token_ids").is_none());
        let observed = observed_chunk("x", 1, "model", 2, 248046, Some(42), true);
        assert_eq!(observed["choices"][0]["index"], 2);
        assert_eq!(observed["choices"][0]["delta"], json!({}));
        assert_eq!(observed["choices"][0]["token_ids"], json!([248046]));
        assert_eq!(observed["choices"][0]["token_timestamps_ns"], json!([42]));
        assert!(observed["choices"][0]["finish_reason"].is_null());
        assert!(observed["usage"].is_null());
        let ids_only = observed_chunk("x", 1, "model", 0, 7, None, false);
        assert_eq!(ids_only["choices"][0]["index"], 0);
        assert!(ids_only["choices"][0].get("token_timestamps_ns").is_none());
    }

    #[tokio::test]
    async fn worker_telemetry_endpoint_serializes_snapshot_and_returns_not_found_when_absent() {
        let missing = worker_telemetry_response(None, Duration::from_secs(5), UNIX_EPOCH);
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_bytes = axum::body::to_bytes(missing.into_body(), 4096)
            .await
            .unwrap();
        let missing_json: Value = serde_json::from_slice(&missing_bytes).unwrap();
        assert_eq!(missing_json["error"]["type"], "not_found_error");

        let snapshot = PersistentWorkerSnapshot {
            name: "sm103_expert_mover".into(),
            worker_sm_count: 8,
            state: WorkerState::Running,
            counters: vec![42, 8_000_000_000, 2, 10, (9u64 << 32) | 123, 980, 20, 55],
        };
        let now = UNIX_EPOCH + Duration::from_millis(1_700_000_000_123);
        let present = worker_telemetry_response(
            Some(snapshot.clone()),
            Duration::from_millis(12_500),
            now,
        );
        assert_eq!(present.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(present.into_body(), 4096)
            .await
            .unwrap();
        let parsed: WorkerTelemetryResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed.snapshot(), snapshot);
        assert_eq!(parsed.state, WorkerState::Running);
        assert_eq!(parsed.timestamp_ms, 1_700_000_000_123);
        assert!((parsed.uptime_secs - 12.5).abs() < 1e-6);

        let raw: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(raw["name"], "sm103_expert_mover");
        assert_eq!(raw["worker_sm_count"], 8);
        assert_eq!(raw["state"], "running");
        assert_eq!(raw["counters"].as_array().unwrap().len(), 8);
    }

    #[test]
    fn parse_sleep_params_rejects_conflicting_level_and_timeout_seconds() {
        let err = parse_sleep_params(Some("level=1"), br#"{"level":2}"#).unwrap_err();
        assert!(err.contains("conflicting sleep level"), "{err}");

        let err = parse_sleep_params(Some("timeout_seconds=10"), br#"{"timeout_seconds":20}"#)
            .unwrap_err();
        assert!(err.contains("conflicting timeout_seconds"), "{err}");

        let (level, timeout) = parse_sleep_params(
            Some("level=2&timeout_seconds=45"),
            br#"{"level":2,"timeout_seconds":45}"#,
        )
        .unwrap();
        assert_eq!(level, SleepLevel::Level2);
        assert_eq!(timeout, Duration::from_secs(45));
    }
}
