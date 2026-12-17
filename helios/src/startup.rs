/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Static startup banner and loading rows with measured progress and elapsed time.

mod banner;

use std::{
    io::{IsTerminal, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Displays one loading stage at a time on stderr; redirected output is plain text.
pub struct StartupProgress {
    enabled: bool,
    terminal: bool,
    output: Arc<Mutex<Output>>,
    observation: Option<StartupObservation>,
    started: Instant,
}

/// Stable identifiers for core loading stages; labels are presentation text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupStage {
    Other,
    VerifyStoredData,
    PrepareModel,
    InitializeGpu,
    PlanCache,
    AllocateCache,
    AllocateModelMemory,
    ReachPrefixCachePool,
    LoadWeights,
    PrepareKernels,
    PrepareExecution,
    PrepareEmbeddingTables,
    PrepareHostPrefixCache,
    LoadTokenizer,
    StartServer,
    ShutdownServer,
}

impl StartupStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Other => "other",
            Self::VerifyStoredData => "verify_stored_data",
            Self::PrepareModel => "prepare_model",
            Self::InitializeGpu => "initialize_gpu",
            Self::PlanCache => "plan_cache",
            Self::AllocateCache => "allocate_cache",
            Self::AllocateModelMemory => "allocate_model_memory",
            Self::ReachPrefixCachePool => "reach_prefix_cache_pool",
            Self::LoadWeights => "load_weights",
            Self::PrepareKernels => "prepare_kernels",
            Self::PrepareExecution => "prepare_execution",
            Self::PrepareEmbeddingTables => "prepare_embedding_tables",
            Self::PrepareHostPrefixCache => "prepare_host_prefix_cache",
            Self::LoadTokenizer => "load_tokenizer",
            Self::StartServer => "start_server",
            Self::ShutdownServer => "shutdown_server",
        }
    }

    fn from_label(label: &str) -> Self {
        match label {
            "Verify stored data" => Self::VerifyStoredData,
            "Prepare model" => Self::PrepareModel,
            "Initialize GPU" | "Initialize GPUs" => Self::InitializeGpu,
            "Plan cache" => Self::PlanCache,
            "Allocate cache" => Self::AllocateCache,
            "Allocate model memory" => Self::AllocateModelMemory,
            "Reach prefix cache pool" => Self::ReachPrefixCachePool,
            "Load weights" => Self::LoadWeights,
            "Prepare kernels" => Self::PrepareKernels,
            "Prepare execution" => Self::PrepareExecution,
            "Prepare embedding tables" => Self::PrepareEmbeddingTables,
            "Prepare host prefix cache" => Self::PrepareHostPrefixCache,
            "Load tokenizer" => Self::LoadTokenizer,
            "Start server" => Self::StartServer,
            "Shut down server" => Self::ShutdownServer,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupStatus { Running, Complete, Failed }

/// Latest startup update, retaining at most 512 characters in each text field.
#[derive(Clone, Debug)]
pub struct StartupSnapshot {
    pub sequence: u64,
    pub stage: StartupStage,
    pub status: StartupStatus,
    pub label: String,
    pub detail: String,
    pub completed: u64,
    pub total: Option<u64>,
    pub elapsed: Duration,
}

/// A bounded observation independent of terminal rendering or event consumers.
#[derive(Clone, Default)]
pub struct StartupObservation {
    cancel: Arc<AtomicBool>,
    latest: Arc<Mutex<Option<StartupSnapshot>>>,
    /// The final snapshot of every phase that completed, oldest first.
    completed: Arc<Mutex<Vec<StartupSnapshot>>>,
}

impl StartupObservation {
    fn check_cancelled(observation: Option<&Self>) -> crate::Result<()> {
        if observation.is_some_and(|o| o.cancel.load(Ordering::Acquire)) {
            return Err(crate::ExecutionError::LoadCancelled.into());
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Option<StartupSnapshot> {
        self.latest.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The final snapshots of the phases that completed, in completion order.
    /// A phase dropped without finishing is absent; `snapshot` shows it as a
    /// failure.
    pub(crate) fn completed_phases(&self) -> Vec<StartupSnapshot> {
        self.completed.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn publish(&self, state: &State, status: StartupStatus) {
        let mut latest = self.latest.lock().unwrap_or_else(|e| e.into_inner());
        let sequence = latest.as_ref().map_or(1, |last| last.sequence.saturating_add(1));
        let snapshot = StartupSnapshot {
            sequence, stage: state.stage, status,
            label: state.label.chars().take(512).collect(),
            detail: state.detail.chars().take(512).collect(),
            completed: state.completed, total: state.total, elapsed: state.elapsed.unwrap_or_else(|| state.started.elapsed()),
        };
        if status == StartupStatus::Complete {
            self.completed.lock().unwrap_or_else(|e| e.into_inner()).push(snapshot.clone());
        }
        *latest = Some(snapshot);
    }
}

impl StartupProgress {
    pub fn stderr() -> Self {
        let progress = Self::stderr_rows();
        progress.show_banner();
        progress
    }

    /// Displays progress rows without the Flare startup banner.
    pub fn stderr_rows() -> Self {
        Self {
            enabled: true,
            terminal: std::io::stderr().is_terminal()
                && !std::env::var("TERM").is_ok_and(|term| term == "dumb"),
            output: Arc::new(Mutex::new(Output)),
            observation: None,
            started: Instant::now(),
        }
    }

    pub fn silent() -> Self {
        Self {
            enabled: false,
            terminal: false,
            output: Arc::new(Mutex::new(Output)),
            observation: None,
            started: Instant::now(),
        }
    }

    /// Observes loading without writing stderr or starting terminal workers.
    pub fn observed() -> (Self, StartupObservation) {
        Self::observed_with_cancel(Arc::default())
    }

    /// Share the caller's cancellation flag across verification and native load workers.
    pub fn observed_with_cancel(cancel: Arc<AtomicBool>) -> (Self, StartupObservation) {
        let observation = StartupObservation {
            cancel,
            ..Default::default()
        };
        let mut progress = Self::silent();
        progress.observation = Some(observation.clone());
        (progress, observation)
    }

    pub fn check_cancelled(&self) -> crate::Result<()> {
        StartupObservation::check_cancelled(self.observation.as_ref())
    }

    /// Overlapped phases record separate snapshots but belong to the same load.
    #[cfg(feature = "runtime-core")]
    pub(crate) fn background(&self) -> (Self, StartupObservation) {
        match &self.observation {
            Some(observation) => Self::observed_with_cancel(observation.cancel.clone()),
            None => Self::observed(),
        }
    }

    /// Replay phases completed in a background overlapped worker onto this progress sink.
    pub(crate) fn replay_completed(&self, snapshots: &[StartupSnapshot]) {
        for snapshot in snapshots {
            let state = State {
                stage: snapshot.stage,
                label: snapshot.label.clone(),
                detail: if snapshot.detail.is_empty() {
                    "overlapped".to_owned()
                } else {
                    format!("{} · overlapped", snapshot.detail)
                },
                started: Instant::now(),
                elapsed: Some(snapshot.elapsed),
                completed: snapshot.completed,
                total: snapshot.total,
            };
            if let Some(observation) = &self.observation {
                observation.publish(&state, StartupStatus::Complete);
            }
            if self.enabled {
                self.output
                    .lock()
                    .unwrap()
                    .write(&state, self.terminal, Status::Ok);
            }
        }
    }

    /// Replay a failed phase from a background overlapped worker onto this progress sink.
    pub(crate) fn replay_failed(&self, snapshot: &StartupSnapshot) {
        let state = State {
            stage: snapshot.stage,
            label: snapshot.label.clone(),
            detail: if snapshot.detail.is_empty() {
                "overlapped".to_owned()
            } else {
                format!("{} · overlapped", snapshot.detail)
            },
            started: Instant::now(),
            elapsed: Some(snapshot.elapsed),
            completed: snapshot.completed,
            total: snapshot.total,
        };
        if let Some(observation) = &self.observation {
            observation.publish(&state, StartupStatus::Failed);
        }
        if self.enabled {
            self.output
                .lock()
                .unwrap()
                .write(&state, self.terminal, Status::Failed);
        }
    }

    /// Whether phases write anything at all.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Whether stderr is a terminal that can redraw in place.
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    fn show_banner(&self) {
        if !self.terminal {
            return;
        }
        let (width, _) = terminal_size();
        let mut out = std::io::stderr().lock();
        let _ = out.write_all(banner::render(width).as_bytes());
        let _ = out.flush();
    }

    /// Runs an operation between startup phases.
    pub fn with_animation_paused<T>(&mut self, operation: impl FnOnce() -> T) -> T {
        operation()
    }

    /// Hook called before another terminal UI takes ownership of stderr.
    ///
    /// The startup banner is static, so no background worker needs to settle.
    pub fn finish_animation(&mut self) {}

    /// Emit the final wall-clock startup row after the server is ready.
    pub fn complete(&self) {
        let elapsed = self.started.elapsed();
        let state = State {
            stage: StartupStage::Other,
            label: "Startup complete".into(),
            detail: String::new(),
            started: self.started,
            elapsed: Some(elapsed),
            completed: 0,
            total: None,
        };
        if let Some(observation) = &self.observation {
            observation.publish(&state, StartupStatus::Complete);
        }
        if self.enabled {
            self.output
                .lock()
                .unwrap()
                .write(&state, self.terminal, Status::Ok);
        }
    }

    pub fn phase(&self, label: &str, total: Option<u64>) -> Phase {
        self.phase_named(StartupStage::from_label(label), label, total)
    }

    pub fn phase_named(&self, stage: StartupStage, label: &str, total: Option<u64>) -> Phase {
        let state = Arc::new(Mutex::new(State {
            stage,
            label: label.to_owned(),
            detail: String::new(),
            started: Instant::now(),
            elapsed: None,
            completed: 0,
            total,
        }));
        let mut phase = Phase {
            state: state.clone(),
            enabled: self.enabled,
            terminal: self.terminal,
            output: self.output.clone(),
            finished: false,
            animation: None,
            observation: self.observation.clone(),
        };
        phase.publish(StartupStatus::Running);
        if self.enabled {
            self.output.lock().unwrap().write(
                &state.lock().unwrap(),
                self.terminal,
                Status::Running,
            );
        }
        if self.enabled {
            let (stop, receiver) = mpsc::channel();
            let output = self.output.clone();
            let terminal = self.terminal;
            // A terminal redraws smoothly. Redirected output (an agent's retained log, or
            // `flare orbit attach`) cannot redraw, so it reports a progress line periodically
            // instead of staying on a bare PENDING row for minutes.
            let interval = if terminal {
                Duration::from_millis(125)
            } else {
                Duration::from_secs(10)
            };
            let worker = thread::spawn(move || {
                while matches!(
                    receiver.recv_timeout(interval),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    output
                        .lock()
                        .unwrap()
                        .write(&state.lock().unwrap(), terminal, Status::Running);
                }
            });
            phase.animation = Some((stop, worker));
        }
        phase
    }
}

impl Drop for StartupProgress {
    fn drop(&mut self) {
        self.finish_animation();
    }
}

/// A stage prints FAILED if dropped without an explicit successful finish.
pub struct Phase {
    state: Arc<Mutex<State>>,
    enabled: bool,
    terminal: bool,
    output: Arc<Mutex<Output>>,
    finished: bool,
    animation: Option<(mpsc::Sender<()>, JoinHandle<()>)>,
    observation: Option<StartupObservation>,
}

impl Phase {
    #[cfg(feature = "runtime-core")]
    pub(crate) fn check_cancelled(&self) -> crate::Result<()> {
        StartupObservation::check_cancelled(self.observation.as_ref())
    }

    fn publish(&self, status: StartupStatus) {
        if let Some(observation) = &self.observation {
            observation.publish(&self.state.lock().unwrap(), status);
        }
    }

    pub fn advance(&self, count: u64) {
        let mut state = self.state.lock().unwrap();
        state.completed = state.completed.saturating_add(count);
        drop(state);
        self.publish(StartupStatus::Running);
    }

    pub fn advance_bytes(&self, count: u64) {
        let mut state = self.state.lock().unwrap();
        state.completed = state.completed.saturating_add(count);
        let completed = state.completed as f64 / (1u64 << 30) as f64;
        state.detail = match state.total {
            Some(total) => format!("{completed:.1} / {:.1} GiB", total as f64 / (1u64 << 30) as f64),
            None => format!("{completed:.1} GiB"),
        };
        drop(state);
        self.publish(StartupStatus::Running);
    }

    pub fn set_total(&self, total: Option<u64>) {
        let mut state = self.state.lock().unwrap();
        if state.total == total {
            return;
        }
        state.total = total;
        drop(state);
        self.publish(StartupStatus::Running);
    }

    pub(crate) fn completed(&self) -> u64 {
        self.state.lock().unwrap().completed
    }

    pub fn detail(&self, detail: impl Into<String>) {
        self.state.lock().unwrap().detail = detail.into();
        self.publish(StartupStatus::Running);
    }

    /// Returns a `Send + Sync` progress handle for reporting sub-steps and
    /// counted progress from worker threads while this phase is active.
    pub fn reporter(&self) -> PhaseReporter {
        PhaseReporter {
            state: self.state.clone(),
            observation: self.observation.clone(),
        }
    }

    pub fn finish(mut self, detail: impl Into<String>) {
        self.detail(detail);
        self.finished = true;
    }
}

/// Thread-safe handle for updating an active [`Phase`] from worker threads.
#[derive(Clone)]
pub struct PhaseReporter {
    state: Arc<Mutex<State>>,
    observation: Option<StartupObservation>,
}

impl PhaseReporter {
    fn publish(&self, state: &State) {
        if let Some(observation) = &self.observation {
            observation.publish(state, StartupStatus::Running);
        }
    }

    /// Switches the phase to an indeterminate sub-step with `detail`.
    pub fn step(&self, detail: impl Into<String>) {
        let mut state = self.state.lock().unwrap();
        state.completed = 0;
        state.total = None;
        state.detail = detail.into();
        self.publish(&state);
    }

    /// Starts a determinate counted sub-step with `total` items and initial `detail`.
    pub fn start_progress(&self, total: u64, detail: impl Into<String>) {
        let mut state = self.state.lock().unwrap();
        state.completed = 0;
        state.total = Some(total);
        state.detail = detail.into();
        self.publish(&state);
    }

    /// Monotonically advances the current counted sub-step by `delta` items
    /// and formats its updated detail text from `(completed, total)`.
    pub fn advance_progress(&self, delta: u64, detail: impl FnOnce(u64, u64) -> String) {
        let mut state = self.state.lock().unwrap();
        state.completed = state.completed.saturating_add(delta);
        let total = state.total.unwrap_or(state.completed);
        let completed = state.completed.min(total);
        state.completed = completed;
        state.detail = detail(completed, total);
        self.publish(&state);
    }
}

impl Drop for Phase {
    fn drop(&mut self) {
        self.publish(if self.finished { StartupStatus::Complete } else { StartupStatus::Failed });
        if let Some((stop, worker)) = self.animation.take() {
            let _ = stop.send(());
            let _ = worker.join();
        }
        if self.enabled {
            self.output.lock().unwrap().write(
                &self.state.lock().unwrap(),
                self.terminal,
                if self.finished {
                    Status::Ok
                } else {
                    Status::Failed
                },
            );
        }
    }
}

#[derive(Clone)]
struct State {
    stage: StartupStage,
    label: String,
    detail: String,
    started: Instant,
    elapsed: Option<Duration>,
    completed: u64,
    total: Option<u64>,
}

#[derive(Clone, Copy)]
enum Status {
    Running,
    Ok,
    Failed,
}

impl State {
    fn bar(&self, elapsed: f64) -> String {
        use std::fmt::Write;

        let mut bar = String::new();
        if let Some(total) = self.total {
            let halves = if total == 0 {
                20
            } else {
                (20.0 * self.completed.min(total) as f64 / total as f64) as usize
            };
            let full = halves / 2;
            let half = halves % 2;
            let color = if self.completed >= total { 32 } else { 36 };
            let _ = write!(bar, "\x1b[{color}m{}", "━".repeat(full));
            if half != 0 {
                bar.push('╸');
            }
            let mut remaining = 10 - full - half;
            if remaining != 0 {
                bar.push_str("\x1b[38;2;58;58;58m");
                if half == 0 && full != 0 {
                    bar.push('╺');
                    remaining -= 1;
                }
                bar.push_str(&"━".repeat(remaining));
            }
        } else {
            let offset = (20 - (elapsed * 15.0) as usize % 20) % 20;
            for index in offset..offset + 10 {
                let fade = 0.5 + (index as f64 / 20.0 * std::f64::consts::TAU).cos() / 2.0;
                let red = (58.0 * fade) as u8;
                let cyan = (128.0 * (1.0 - fade) + 58.0 * fade) as u8;
                let _ = write!(bar, "\x1b[38;2;{red};{cyan};{cyan}m━");
            }
        }
        bar
    }

    fn render(&self, terminal: bool, status: Status) -> String {
        use std::fmt::Write;
        let elapsed = self
            .elapsed
            .unwrap_or_else(|| self.started.elapsed())
            .as_secs_f64();
        let status_text = match status {
            Status::Ok => "    OK    ".to_owned(),
            Status::Failed => "  FAILED  ".to_owned(),
            Status::Running if terminal => self.bar(elapsed),
            Status::Running => " PENDING  ".to_owned(),
        };
        let label = format!("] {}.", self.label);
        let detail = if self.detail.is_empty() {
            String::new()
        } else {
            format!("  {}", self.detail)
        };
        let timing = format!("  {elapsed:.1}s");
        let width = if terminal {
            terminal_width()
        } else {
            usize::MAX
        };
        let available = width.saturating_sub(11 + timing.chars().count());
        let body = truncate(&(label.clone() + &detail), available);
        let label_end = body
            .char_indices()
            .nth(label.chars().count())
            .map_or(body.len(), |(i, _)| i);
        let (label, detail) = body.split_at(label_end);
        let padding = if terminal {
            available.saturating_sub(body.chars().count())
        } else {
            0
        };
        let mut out = String::new();
        if terminal {
            let color = match status {
                Status::Running => "36",
                Status::Ok => "1;32",
                Status::Failed => "1;31",
            };
            let _ = write!(
                out,
                "\r\x1b[2K[\x1b[{color}m{status_text}\x1b[0m{label}\x1b[2m{detail}{:padding$}{timing}\x1b[0m",
                ""
            );
        } else {
            let _ = write!(out, "[{status_text}{label}{detail}{timing}");
        }
        out
    }
}

#[derive(Default)]
struct Output;

impl Output {
    fn write(&mut self, state: &State, terminal: bool, status: Status) {
        let mut out = std::io::stderr().lock();
        let _ = out.write_all(state.render(terminal, status).as_bytes());
        if !terminal || !matches!(status, Status::Running) {
            let _ = writeln!(out);
        }
        let _ = out.flush();
    }
}

fn truncate(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    if width == 0 {
        return String::new();
    }
    text.chars().take(width - 1).collect::<String>() + "…"
}

fn terminal_width() -> usize {
    terminal_size().0
}

fn terminal_size() -> (usize, usize) {
    crate::os::terminal_size()
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn observed_stages_publish_counts_and_terminal_status_without_terminal_workers() {
        let (progress, observation) = StartupProgress::observed();
        assert!(!progress.is_enabled());
        assert!(!progress.is_terminal());
        let phase = progress.phase("Load weights", Some(10));
        assert!(phase.animation.is_none());
        let first = observation.snapshot().unwrap();
        assert_eq!(first.stage, StartupStage::LoadWeights);
        assert_eq!(first.status, StartupStatus::Running);
        phase.advance_bytes(4);
        assert_eq!(observation.snapshot().unwrap().completed, 4);
        phase.finish("loaded");
        let last = observation.snapshot().unwrap();
        assert_eq!(last.total, Some(10));
        assert_eq!(last.status, StartupStatus::Complete);
        assert!(last.sequence > first.sequence);
        assert_eq!(last.detail, "loaded");
        drop(progress.phase_named(StartupStage::StartServer, "Listen", None));
        assert_eq!(observation.snapshot().unwrap().status, StartupStatus::Failed);
    }

    #[test]
    fn observer_retains_one_bounded_update_and_survives_producer_drop() {
        let (progress, observation) = StartupProgress::observed();
        let phase = progress.phase_named(StartupStage::Other, &"λ".repeat(2000), None);
        for _ in 0..100 { phase.advance(1); }
        phase.finish("δ".repeat(2000));
        drop(progress);
        let snapshot = observation.snapshot().unwrap();
        assert_eq!(snapshot.label.chars().count(), 512);
        assert_eq!(snapshot.detail.chars().count(), 512);
        assert_eq!(snapshot.completed, 100);
    }

    #[test]
    fn phase_reporter_tracks_counted_progress_monotonically_across_threads() {
        let (progress, observation) = StartupProgress::observed();
        let phase = progress.phase("Prepare host prefix cache", None);
        let reporter = phase.reporter();
        reporter.step("scanning disk records");
        let s0 = observation.snapshot().unwrap();
        assert_eq!(s0.total, None);
        assert_eq!(s0.detail, "scanning disk records");

        reporter.start_progress(64, "scanning disk records (0/64)");
        let s1 = observation.snapshot().unwrap();
        assert_eq!(s1.completed, 0);
        assert_eq!(s1.total, Some(64));

        std::thread::scope(|scope| {
            for _ in 0..8 {
                let rep = reporter.clone();
                scope.spawn(move || {
                    rep.advance_progress(8, |done, total| {
                        format!("scanning disk records ({done}/{total})")
                    });
                });
            }
        });
        let s2 = observation.snapshot().unwrap();
        assert_eq!(s2.completed, 64);
        assert_eq!(s2.total, Some(64));
        assert_eq!(s2.detail, "scanning disk records (64/64)");

        reporter.step("attaching store");
        let s3 = observation.snapshot().unwrap();
        assert_eq!(s3.completed, 0);
        assert_eq!(s3.total, None);
        assert_eq!(s3.detail, "attaching store");
        phase.finish("ready");
    }

    #[test]
    fn complete_publishes_the_final_startup_total() {
        let (progress, observation) = StartupProgress::observed();
        progress.phase("Start server", None).finish("ready");
        progress.complete();
        let snapshot = observation.snapshot().unwrap();
        assert_eq!(snapshot.stage, StartupStage::Other);
        assert_eq!(snapshot.status, StartupStatus::Complete);
        assert_eq!(snapshot.label, "Startup complete");
        assert!(snapshot.detail.is_empty());
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn static_banner_hooks_forward_results_without_background_animation() {
        let mut progress = StartupProgress::silent();
        assert_eq!(progress.with_animation_paused(|| 42), 42);
        let err: Result<(), &str> = progress.with_animation_paused(|| Err("configuration failed"));
        assert_eq!(err, Err("configuration failed"));
        progress.finish_animation();
    }
}
