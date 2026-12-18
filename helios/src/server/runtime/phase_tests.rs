/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    cache::Fence,
    execution::{CompletionRecord, FrameCompletion},
    frontend::{Asset, Frontend, FrontendAssets},
    model::PromptData,
    scheduler::SchedulerLimits,
};
use sha2::{Digest, Sha256};
use std::ops::ControlFlow;
use std::sync::atomic::AtomicUsize;

#[cfg(target_os = "linux")]
#[path = "capture_pressure_tests.rs"]
mod capture_pressure_tests;

#[path = "response_lifecycle_tests.rs"]
mod response_lifecycle_tests;
#[path = "responses_websocket_tests.rs"]
mod responses_websocket_tests;

struct Fixture {
    config: ModelConfig,
    frontend: Frontend,
    stop: AtomicBool,
    metrics: Arc<super::super::metrics::Metrics>,
}

impl Fixture {
    fn new() -> Self {
        Self::with_template(b"{% mark %}{{ messages[0].content }}", &["<eos>"], &[])
    }

    fn reasoning() -> Self {
        let mut fixture = Self::with_template(
            b"a{% mark %}assistant<think>",
            &[
                "<eos>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</function>",
                "</tool_call>",
                "<parameter=n>",
                "</parameter>",
            ],
            &["<function=lookup>"],
        );
        fixture.config.contract.frontend.assistant_marker = "assistant".into();
        fixture.config.contract.frontend.reasoning =
            Some(crate::model::contract::ReasoningParser {
                kind: crate::model::contract::ReasoningParserKind::ThinkTags,
                open: "<think>".into(),
                close: "</think>".into(),
                wrapping_newlines: 0,
                terminal_markers: vec![],
            });
        // Prepared text prompts have no image arrays or image graph inputs.
        for graph in &mut fixture.config.contract.graphs {
            graph.inputs.retain(|binding| {
                !matches!(
                    binding.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
        }
        fixture
    }

    fn with_template(template: &[u8], special_tokens: &[&str], text_tokens: &[&str]) -> Self {
        Self::with_template_and_bos(template, special_tokens, text_tokens, false)
    }

    fn with_template_and_bos(template: &[u8], special_tokens: &[&str], text_tokens: &[&str], bos: bool) -> Self {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "flare-worker-phase-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&directory).unwrap();
        let vocabulary: tokenizers::models::bpe::Vocab = ["a", "b", "c", "d", "x"]
            .into_iter()
            .chain(text_tokens.iter().copied())
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocabulary, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens(
                special_tokens
                    .iter()
                    .map(|&text| tokenizers::AddedToken::from(text, true)),
            )
            .unwrap();
        let eos = tokenizer.token_to_id("<eos>").unwrap();
        if bos {
            tokenizer.add_special_tokens([tokenizers::AddedToken::from("<bos>", true)]).unwrap();
            let id = tokenizer.token_to_id("<bos>").unwrap();
            let processor = tokenizers::processors::template::TemplateProcessing::builder()
                .try_single("<bos> $A").unwrap()
                .special_tokens(vec![("<bos>", id)])
                .build().unwrap();
            tokenizer.with_post_processor(Some(processor));
        }
        let asset = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat.jinja", template)),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(directory).unwrap();
        Self {
            config: ModelConfig {
                completion_token_capacity: 16,
                max_top_logprobs: 0,
                logprob_token_id_capacity: 0,
                prepared_sequence_tokens: 128,
                contract: crate::model::testing::metadata(),
                identity: [23; 32],
                model_id: "qwen-worker-phases".into(),
                limits: SchedulerLimits {
                    request_slots: 4,
                    max_active: 4,
                    max_sequence_tokens: 128,
                    prefill_chunk_size: 64,
                    pages: 16,
                    snapshots: 16,
                },
                eos_token_ids: vec![eos],
                sampling_ranges: Default::default(),
                sampling_defaults: SamplingParameters::default(),
                max_new_tokens: 16,
                speculative_widths: vec![],
                speculative_fixed_width: None,
                speculative_token_capacity: 512,
                decode_weight_bytes: 0,
                device_pages: None,
            },
            frontend,
            stop: AtomicBool::new(false),
            metrics: Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16)),
        }
    }

    fn worker(&self, receiver: mpsc::Receiver<WorkerMessage>) -> Worker<'_> {
        self.worker_for(receiver)
    }

    fn worker_for(&self, receiver: mpsc::Receiver<WorkerMessage>) -> Worker<'_> {
        let manifest = crate::model::testing::manifest(&self.config);
        let mut scheduler = RequestScheduler::new(
            self.config.identity,
            self.config.limits,
            crate::model::scheduler_capabilities_with_manifest(&self.config, &manifest).unwrap(),
        ).unwrap();
        let mut graphs = manifest.graphs.clone();
        for graph in &mut graphs {
            graph.estimated_duration_ns = 1000;
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        let (_admin_tx, admin_rx) = mpsc::channel();
        let mut worker = Worker::new(
            &self.config,
            &self.frontend,
            &self.stop,
            &self.metrics,
            scheduler,
            receiver,
            admin_rx,
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            4,
        );
        worker.inputs = Some(
            crate::model::Inputs::new(&self.config, &crate::model::testing::manifest(&self.config))
                .unwrap(),
        );
        worker
    }

    fn incoming(&self, tokens: Vec<u32>, limit: u32) -> (Incoming, Generation) {
        let length = tokens.len();
        self.incoming_for(
            tokens,
            limit,
            PromptData {
                positions: (0..length).map(|n| [n as i64; 3]).collect(),
                vision_token_indices: vec![-1; length],
                ..Default::default()
            },
        )
    }

    fn prompt_for(tokens: Vec<u32>, limit: u32, data: PromptData) -> Prompt {
        Prompt {
            tokens,
            message_boundaries: vec![],
            data,
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: limit,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
            defer_uneconomical_anchor: false,
            ignore_eos: false,
            cache_salt: None,
            grammar: None,
            tml_guard: None,
        }
    }

    fn incoming_for(
        &self,
        tokens: Vec<u32>,
        limit: u32,
        data: crate::model::PromptData,
    ) -> (Incoming, Generation) {
        let (events, receiver) = async_mpsc::channel(64);
        let (admission, admitted) = oneshot::channel();
        let (first_token, first_token_ready) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let outcome = RequestOutcome::new(self.metrics.clone(), false);
        let prompt = Self::prompt_for(tokens, limit, data);
        let derived_cache_salt = prompt.derive_cache_salt();
        (
            Incoming {
                _capacity: None,
                arrival_ns: super::super::observation::monotonic_ns(),
                publications: Default::default(),
                prompt,
                derived_cache_salt,
                events,
                admission: Mutex::new(Some(admission)),
                first_token: std::cell::Cell::new(Some(first_token)),
                cancelled: cancelled.clone(),
                failure: failure.clone(),
                outcome: outcome.clone(),
                metrics: self.metrics.clone(),
                observation: Some(false),
                timings: Default::default(),
                record: Default::default(),
                host_lookup: true,
                readmitted: false,
                prompt_score_end: 0,
                prompt_scored: 0,
                blocked: None,
                pool_lookup: None,
                pool_lookup_started: None,
                pool_lookup_reissued: false,
                host_lookup_outcome: None,
                pool_plan: None,
                restore_wait: RestoreWait::default(),
                one_shot_mask: None,
                fanout_leader: None,
            },
            Generation {
                events: receiver,
                _capacity: None,
                admission: admitted,
                admission_resolved: false,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns: None,
            },
        )
    }
}

#[test]
fn image_admission_queues_excess_images_and_admits_text() {
    use crate::frontend::images::{
        ImageDescription, ImageGeometry, ImageInput, ImageLimits, ImageProcessor, ImageSettings,
        ImageSource, PreparedImageInput, RgbImage,
    };
    let mut fixture = Fixture::new();
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 64,
        max_images: 1,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    let vision_contract: crate::model::contract::PreparedContract =
        serde_json::from_str(include_str!("../../../tests/support/contracts/qwen38.json")).unwrap();
    fixture.config.contract.frontend = vision_contract.frontend;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let image = || {
        let (mut incoming, generation) = fixture.incoming(vec![0, 1], 1);
        let geometry = ImageGeometry {
            height: 32,
            width: 32,
            grid_thw: [1, 16, 16],
            patches: 256,
            tokens: 64,
        };
        incoming.prompt.conditioned_inputs = vec![PreparedImageInput::new(
            ImageInput {
                description: ImageDescription {
                    identity: [7; 32],
                    width: 32,
                    height: 32,
                    geometry,
                },
                source: ImageSource::Decoded(Arc::new(
                    RgbImage::new(32, 32, vec![0; 32 * 32 * 3]).unwrap(),
                )),
            },
            0..2,
            0..64,
            Arc::new(
                ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
            ),
        )];
        (incoming, generation)
    };
    let (first, first_generation) = image();
    let (waiting, waiting_generation) = image();
    let (text, text_generation) = fixture.incoming(vec![2, 3], 1);
    sender.send(WorkerMessage::Text(vec![first, waiting, text])).unwrap();
    assert!(matches!(
        worker.admit().unwrap(),
        ControlFlow::Continue(true)
    ));
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(
        worker
            .active
            .iter()
            .flatten()
            .any(|r| r.incoming.prompt.conditioned_inputs.is_empty())
    );
    assert!(!worker.scheduler.has_available_image_slot());
    first_generation.cancelled.store(true, Ordering::Release);
    assert!(matches!(
        worker.admit().unwrap(),
        ControlFlow::Continue(true)
    ));
    assert!(worker.pending.is_empty());
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert!(!worker.scheduler.has_available_image_slot());
    waiting_generation.cancelled.store(true, Ordering::Release);
    assert!(matches!(
        worker.admit().unwrap(),
        ControlFlow::Continue(true)
    ));
    assert!(worker.scheduler.has_available_image_slot());
    assert_eq!(worker.active.iter().flatten().count(), 1);
    drop(text_generation);
}

fn planned(worker: &mut Worker<'_>, kind: GraphKind, sequence: u64) -> ScheduledPlan {
    let (step, _) = worker.plan().unwrap();
    let step = step.unwrap();
    assert_eq!(step.kind, kind);
    worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
    step
}

fn completion(
    worker: &Worker<'_>,
    step: &ScheduledStep,
    sequence: u64,
    sampled: Option<u32>,
) -> FrameCompletion {
    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let live = worker.scheduler.request(lane.request).unwrap();
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
            generated_tokens: live.generated_tokens as i64 + i64::from(sampled.is_some()),
            token_id: sampled.map_or(-1, i64::from),
            status: 1,
            ..Default::default()
        };
    }
    FrameCompletion {
        logprobs: None,
        prompt_logprobs: None,
        proposal_confidence: None,
        speculative_survival: None,
        outputs: Vec::new(),
        video_outputs: Vec::new(),
        fence: Fence(sequence),
        graph_index: 0,
        timing: Default::default(),
        records: records.into(),
    }
}

fn advance(worker: &mut Worker<'_>, kind: GraphKind, sequence: u64, token: Option<u32>) {
    let step = planned(worker, kind, sequence);
    let frame = completion(worker, &step, sequence, token);
    worker.complete(kind, frame).unwrap();
}

struct TimingStubExecutor {
    manifest: ExecutionManifest,
    next_fence: u64,
}

impl TimingStubExecutor {
    fn new(config: &ModelConfig) -> Self {
        Self {
            manifest: crate::model::testing::manifest(config),
            next_fence: 1,
        }
    }
}

impl RuntimeExecutor for TimingStubExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
        true
    }

    fn next_fence(&self) -> Result<Fence> {
        Ok(Fence(self.next_fence))
    }

    fn submit_step(
        &mut self,
        _graph: usize,
        _uploads: &[crate::execution::Upload<'_>],
        _empty: bool,
        _feedback: bool,
    ) -> Result<Option<Fence>> {
        let fence = Fence(self.next_fence);
        self.next_fence += 1;
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        Ok(None)
    }

    fn park(&self) -> bool {
        false
    }

    fn outstanding(&self) -> usize {
        0
    }

    fn has_copy_gate(&self) -> bool {
        false
    }

    fn set_offload_background_urgent(&self, _urgent: bool) {}

    fn close(&mut self) -> Shutdown {
        Shutdown { drained: true, error: None }
    }
}

fn submit_and_complete(
    worker: &mut Worker<'_>,
    executor: &mut TimingStubExecutor,
    expected: GraphKind,
    token: Option<u32>,
) -> crate::scheduler::ScheduledPlan {
    let step = worker.plan().unwrap().0.expect("planned step");
    assert_eq!(step.kind, expected);
    let fence = executor.next_fence().unwrap().0;
    assert!(worker.submit(executor, &step).unwrap());
    let frame = completion(worker, &step, fence, token);
    worker.complete(expected, frame).unwrap();
    step
}

#[test]
fn worker_complete_records_request_timing_snapshot() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let mut executor = TimingStubExecutor::new(&fixture.config);
    let (sender, receiver) = mpsc::channel();
    let (incoming, generation) = fixture.incoming(vec![0; 13], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.inputs = Some(crate::model::Inputs::new(worker.config, executor.manifest()).unwrap());
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let _ = worker.admit().unwrap();

    // Init is not a forward graph and must not stamp first_step_ns.
    submit_and_complete(&mut worker, &mut executor, GraphKind::Init, None);
    assert_eq!(
        worker.active[0].as_ref().unwrap().incoming.timings.get().first_step_ns,
        None
    );

    // Prefill stamps first_step_ns and commits the first token.
    let before_prefill = super::super::observation::monotonic_ns();
    submit_and_complete(&mut worker, &mut executor, GraphKind::Prefill, Some(1));
    let first_step_ns = worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .timings
        .get()
        .first_step_ns
        .expect("prefill submission stamped");
    assert!(first_step_ns >= before_prefill);

    submit_and_complete(&mut worker, &mut executor, GraphKind::Snapshot, None);
    let step = worker.plan().unwrap().0.expect("speculative step");
    assert_eq!(step.kind, GraphKind::Speculative);
    let fence = executor.next_fence().unwrap().0;
    assert!(worker.submit(&mut executor, &step).unwrap());
    let mut frame = completion(&worker, &step, fence, None);
    let record = &mut frame.records[step.lanes[0].request.slot as usize];
    record.consumed_tokens = 16;
    record.generated_tokens = 4;
    record.token_id = 1;
    record.vector = Some(crate::execution::TokenVector {
        emitted_count: 3,
        offered_drafts: 2,
        accepted_drafts: 2,
        verification_width: 4,
        draft_cache_consumed: 15,
        tokens: vec![1, 1, 1, -1, -1, -1, -1, -1],
        ..Default::default()
    });
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(generation.request_timings(), RequestTimings::default());
    assert!(worker.publish().unwrap());
    let timings = generation.request_timings();
    assert_eq!(timings.first_step_ns, Some(first_step_ns));
    assert!(timings.first_token_ns.is_some_and(|first| first >= first_step_ns));
    assert!(timings.last_token_ns >= timings.first_token_ns);
    assert_eq!(timings.offered_drafts, 2);
    assert_eq!(timings.accepted_drafts, 2);
}

#[test]
fn worker_submit_filters_graph_kinds_and_requeue_resets_pre_token_submission() {
    let fixture = Fixture::new();
    let mut executor = TimingStubExecutor::new(&fixture.config);
    let (sender, receiver) = mpsc::channel();
    // 80 prompt tokens span two 64-token prefill chunks so chunk 1 finishes before first token.
    let (incoming, generation) = fixture.incoming(vec![0; 80], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.inputs = Some(crate::model::Inputs::new(worker.config, executor.manifest()).unwrap());
    let _ = worker.admit().unwrap();

    // Non-forward Init must not stamp first_step_ns.
    let handle = worker.active[0].as_ref().unwrap().request;
    submit_and_complete(&mut worker, &mut executor, GraphKind::Init, None);
    assert_eq!(worker.active(handle).unwrap().incoming.timings.get().first_step_ns, None);

    // Pre-token Prefill chunk stamps first_step_ns; requeue before first token clears it.
    submit_and_complete(&mut worker, &mut executor, GraphKind::Prefill, None);
    let first_attempt_ns = worker
        .active(handle)
        .unwrap()
        .incoming
        .timings
        .get()
        .first_step_ns
        .expect("prefill stamped");
    assert_eq!(worker.active(handle).unwrap().incoming.timings.get().first_token_ns, None);
    worker.scheduler.cancel(handle).unwrap();
    worker.requeue(handle, true);
    assert_eq!(worker.parked.front().unwrap().0.timings.get().first_step_ns, None);

    assert!(worker.metrics.render().contains("\nflare_swapped_requests 0\n"));

    // Re-admission submits Init (still None), then two Prefill chunks ending in the first token.
    let _ = worker.admit().unwrap();
    let readmitted = worker.active.iter().flatten().next().unwrap().request;
    assert_ne!(readmitted, handle);
    submit_and_complete(&mut worker, &mut executor, GraphKind::Init, None);
    assert_eq!(worker.active(readmitted).unwrap().incoming.timings.get().first_step_ns, None);
    submit_and_complete(&mut worker, &mut executor, GraphKind::Prefill, None);
    submit_and_complete(&mut worker, &mut executor, GraphKind::Prefill, Some(1));
    let stamped = worker.active(readmitted).unwrap().incoming.timings.get();
    assert!(stamped.first_step_ns.is_some_and(|ns| ns >= first_attempt_ns));
    assert!(stamped.first_token_ns.is_some_and(|ns| ns >= stamped.first_step_ns.unwrap()));

    // Requeue after first token preserves first_step_ns and first_token_ns.
    worker.scheduler.cancel(readmitted).unwrap();
    worker.requeue(readmitted, false);
    let parked_timings = worker.parked.front().unwrap().0.timings.get();
    assert_eq!(parked_timings.first_step_ns, stamped.first_step_ns);
    assert_eq!(parked_timings.first_token_ns, stamped.first_token_ns);

    // Cancelled completion publishes RequestTimings so tool-limit stops can still report it.
    let (parked_incoming, parked) = worker.parked.pop_front().unwrap();
    parked_incoming.finish_cancelled(parked.carried);
    assert_eq!(generation.request_timings(), parked_timings);
}

fn budget_cut(close: u32, after: u32) -> ReasoningCut {
    let close_text = ["a", "b", "c", "d", "x"][close as usize];
    let mut syntax = crate::model::testing::metadata().frontend;
    syntax.reasoning = Some(crate::model::contract::ReasoningParser {
        kind: crate::model::contract::ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: close_text.into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    ReasoningCut {
        close: vec![close],
        after,
        output: Some(crate::output::OutputConfig {
            syntax,
            content: crate::output::tagged::OutputConfig {
                structured: false,
                start: crate::output::tagged::OutputStart::Reasoning,
                tools: vec![],
            },
            control_tokens: vec![(close, close_text.into())],
        }),
    }
}

// Drive the worker's normal completion and terminal-checkpoint phases without CUDA.
fn budget_pass(worker: &mut Worker<'_>, sequence: &mut u64, samples: &[u32]) {
    let steps = samples.len() + 40;
    let mut samples = samples.iter().copied();
    for _ in 0..steps {
        if worker.active.iter().all(Option::is_none) {
            assert!(samples.next().is_none());
            return;
        }
        let step = worker
            .plan()
            .unwrap()
            .0
            .expect("budget pass must progress");
        *sequence += 1;
        worker.reserve_and_pack(&step, Fence(*sequence)).unwrap();
        let lane = &step.lanes[0];
        let live = worker.scheduler.request(lane.request).unwrap();
        let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
            || (step.kind == GraphKind::Prefill
                && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
        let token = generates.then(|| samples.next().expect("unexpected generation"));
        let mut frame = completion(worker, &step, *sequence, token);
        if token.is_some_and(|token| worker.config.eos_token_ids.contains(&token))
            && !worker.active[lane.request.slot as usize]
                .as_ref()
                .unwrap()
                .incoming
                .prompt
                .ignore_eos
        {
            frame.records[lane.request.slot as usize].status = 2;
        }
        if let Some(token) = token
            && worker.active[lane.request.slot as usize]
                .as_ref()
                .unwrap()
                .incoming
                .prompt
                .logprobs
        {
            let mut values = vec![vec![None; 16]; 4];
            values[lane.request.slot as usize][0] = Some(crate::execution::TokenLogprobs {
                token,
                logprob: -1.,
                top: vec![],
            });
            frame.logprobs = Some(values);
        }
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
    }
    panic!("budget pass did not finish");
}

fn budget_events(
    generation: &mut Generation,
) -> (Vec<u32>, Vec<(usize, u32, &'static str)>, Vec<u32>) {
    let mut tokens = vec![];
    let mut finished = vec![];
    let mut logprobs = vec![];
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Token(token) => tokens.push(token),
            GenerationEvent::LogprobToken(value) => {
                tokens.push(value.token);
                logprobs.push(value.token);
            }
            GenerationEvent::Protocol(pieces) => {
                for piece in pieces {
                    match piece {
                        crate::output::Piece::Token(token) => tokens.push(token),
                        crate::output::Piece::Logprob(entry) => logprobs.push(entry.value.token),
                        _ => {}
                    }
                }
            }
            GenerationEvent::Finished {
                prompt_tokens,
                generated_tokens,
                reason,
                ..
            } => {
                finished.push((prompt_tokens, generated_tokens, reason));
            }
            GenerationEvent::Error(error) | GenerationEvent::AdmissionRejected(error) => {
                panic!("{error}")
            }
            _ => {}
        }
    }
    (tokens, finished, logprobs)
}

#[test]
fn reasoning_budget_cuts_or_plainly_continues_with_exact_history_and_usage() {
    for close_at in [None, Some(1), Some(2)] {
        for after in [1, 4] {
            let fixture = Fixture::new();
            let (sender, receiver) = mpsc::channel();
            let (mut incoming, mut generation) = fixture.incoming(vec![0], 3);
            incoming.prompt.reasoning_cut = Some(budget_cut(4, after));
            sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
            let mut worker = fixture.worker(receiver);
            let _ = worker.admit().unwrap();
            let mut first = [1; 3];
            if let Some(at) = close_at {
                first[at] = 4;
            }
            let mut sequence = 0;
            budget_pass(&mut worker, &mut sequence, &first);
            let (mut tokens, mut finished, _) = budget_events(&mut generation);
            let forced = close_at.is_none();
            let mut expected = first.to_vec();
            if forced {
                expected.push(4);
            }
            assert_eq!(tokens, expected);
            assert_eq!(
                worker.metrics.snapshot(false).reasoning_budget_cuts,
                u64::from(forced)
            );
            if after > u32::from(forced) {
                assert!(finished.is_empty());
                assert_eq!(worker.metrics.completed.load(Ordering::Relaxed), 0);
                let (incoming, parked) = worker.parked.front().unwrap();
                assert_eq!(incoming.prompt.tokens, [vec![0], expected.clone()].concat());
                assert!(incoming.prompt.reasoning_cut.is_none());
                assert_eq!(incoming.prompt.max_new_tokens, after - u32::from(forced));
                assert_eq!(parked.carried.generated_tokens, expected.len() as u32);
                assert!(parked.reasoning.is_none());
                assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
                budget_pass(
                    &mut worker,
                    &mut sequence,
                    &vec![2; after as usize - usize::from(forced)],
                );
                let (tail, terminal, _) = budget_events(&mut generation);
                tokens.extend(tail);
                finished.extend(terminal);
            }
            assert_eq!(tokens.len(), 3 + after as usize);
            assert_eq!(tokens.iter().filter(|&&token| token == 4).count(), 1);
            assert_eq!(finished, vec![(1, 3 + after, "length")]);
            assert_eq!(worker.metrics.completed.load(Ordering::Relaxed), 1);
            let text = worker.metrics.render();
            for expected in [
                "\nflare_request_queue_seconds_count 1\n",
                "\nflare_request_prefill_seconds_count 1\n",
                "\nflare_request_prompt_tokens_sum 1\n",
            ] {
                assert!(text.contains(expected), "missing {expected}");
            }
            assert_eq!(worker.metrics.admitted.load(Ordering::Relaxed), 1);
            assert_eq!(
                worker.metrics.snapshot(false).generated_tokens,
                (3 + after) as u64
            );
            assert!(worker.parked.is_empty());
        }
    }
}

#[test]
fn reasoning_budget_cuts_when_ignored_eos_is_the_last_pass_token() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], 3);
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
    incoming.prompt.ignore_eos = true;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let _ = worker.admit().unwrap();
    let mut sequence = 0;
    budget_pass(&mut worker, &mut sequence, &[1, 1, 5]);
    let (incoming, parked) = worker.parked.front().unwrap();
    assert_eq!(incoming.prompt.tokens, vec![0, 1, 1, 5, 4]);
    assert_eq!(incoming.prompt.max_new_tokens, 2);
    assert_eq!(parked.carried.generated_tokens, 4);
    assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, 1);
    let _ = worker.admit().unwrap();
    budget_pass(&mut worker, &mut sequence, &[2, 2]);
    assert_eq!(
        budget_events(&mut generation),
        (vec![1, 1, 5, 4, 2, 2], vec![(1, 6, "length")], vec![])
    );
}

#[test]
fn a_forced_reasoning_close_without_a_later_step_records_no_decode() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], 1);
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 1));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let _ = worker.admit().unwrap();
    let mut sequence = 0;
    // One prefill step commits the only generated token; the budget then forces
    // the reasoning close, which counts a second token without running a step.
    budget_pass(&mut worker, &mut sequence, &[1]);
    assert_eq!(
        budget_events(&mut generation),
        (vec![1, 4], vec![(1, 2, "length")], vec![])
    );
    assert_eq!(fixture.metrics.snapshot(false).reasoning_budget_cuts, 1);
    let text = fixture.metrics.render();
    for expected in [
        "\nflare_request_decode_seconds_count 0\n",
        "\nflare_time_per_output_token_seconds_count 0\n",
        "\nflare_inter_token_latency_seconds_count 0\n",
        "\nflare_request_generated_tokens_sum 2\n",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
}

#[test]
fn reasoning_budget_cuts_after_a_multi_token_speculative_completion() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0; 13], 4);
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 2));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    let _ = worker.admit().unwrap();
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.token_capacity, 4);
    assert_eq!(step.lanes[0].tokens, 3);
    let mut frame = completion(&worker, &step, 4, None);
    let record = &mut frame.records[step.lanes[0].request.slot as usize];
    record.consumed_tokens = 16;
    record.generated_tokens = 4;
    record.token_id = 1;
    record.vector = Some(crate::execution::TokenVector {
        emitted_count: 3,
        offered_drafts: 2,
        accepted_drafts: 2,
        verification_width: 4,
        draft_cache_consumed: 15,
        tokens: vec![1, 1, 1, -1, -1, -1, -1, -1],
        ..Default::default()
    });
    worker.complete(GraphKind::Speculative, frame).unwrap();
    worker.publish().unwrap();
    let mut sequence = 4;
    budget_pass(&mut worker, &mut sequence, &[]);
    assert_eq!(
        budget_events(&mut generation),
        (vec![1, 1, 1, 1, 4], vec![], vec![])
    );
    let (incoming, parked) = worker.parked.front().unwrap();
    assert_eq!(
        incoming.prompt.tokens,
        [vec![0; 13], vec![1, 1, 1, 1, 4]].concat()
    );
    assert_eq!(incoming.prompt.max_new_tokens, 1);
    assert_eq!(parked.carried.generated_tokens, 5);
    assert!(
        worker
            .metrics
            .render()
            .contains("flare_reasoning_budget_cuts_total 1\n")
    );
    let _ = worker.admit().unwrap();
    budget_pass(&mut worker, &mut sequence, &[2]);
    assert_eq!(
        budget_events(&mut generation),
        (vec![2], vec![(13, 6, "length")], vec![])
    );
    // Committing steps: the prefill token, the three-token speculative round, and
    // the token after readmission; the forced close is no model step. The reasoning
    // park is not a preemption, and the output limit spans budget and remainder.
    let text = worker.metrics.render();
    for expected in [
        "\nflare_inter_token_latency_seconds_count 2\n",
        "\nflare_time_to_first_token_seconds_count 1\n",
        "\nflare_request_inference_seconds_count 1\n",
        "\nflare_request_generated_tokens_sum 6\n",
        "\nflare_request_max_tokens_sum 6\n",
        "\nflare_request_prefill_computed_tokens_sum 13\n",
        "\nflare_request_preemptions_bucket{le=\"0\"} 1\n",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
}

#[test]
fn reasoning_budget_injects_content_headers_close_tail_and_accounts_for_capacity() {
    use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind};
    use crate::output::tagged::OutputStart;

    let fixture = Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &[
            "<eos>",
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|end_message|>",
        ],
        &[],
    );
    let tok = |name| fixture.frontend.tokenizer().token_to_id(name).unwrap();
    let model_tok = tok("<|message_model|>");
    let think_tok = tok("<|content_thinking|>");
    let text_tok = tok("<|content_text|>");
    let end_tok = tok("<|end_message|>");
    let make_cut = |after: u32| {
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ContentHeaders,
            open: "<|content_thinking|>".into(),
            close: "<|end_message|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        ReasoningCut {
            close: vec![end_tok, model_tok, text_tok],
            after,
            output: Some(crate::output::OutputConfig {
                syntax,
                content: crate::output::tagged::OutputConfig {
                    structured: false,
                    start: OutputStart::RecipientFrame,
                    tools: vec![],
                },
                control_tokens: vec![
                    (model_tok, "<|message_model|>".into()),
                    (think_tok, "<|content_thinking|>".into()),
                    (text_tok, "<|content_text|>".into()),
                    (end_tok, "<|end_message|>".into()),
                ],
            }),
        }
    };

    // Case 1: reasoning still open at budget -> injects [end, model, text] and enters Body::Text.
    {
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 3);
        let cut = make_cut(5);
        let output_cfg = cut.output.clone();
        incoming.prompt.reasoning_cut = Some(cut);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[model_tok, think_tok, 0]);
        let (mut tokens, finished, _) = budget_events(&mut generation);
        assert!(finished.is_empty());
        assert_eq!(tokens, vec![model_tok, think_tok, 0, end_tok, model_tok, text_tok]);
        let (parked_in, parked) = worker.parked.front().unwrap();
        assert_eq!(
            parked_in.prompt.tokens,
            vec![0, model_tok, think_tok, 0, end_tok, model_tok, text_tok]
        );
        assert_eq!(parked_in.prompt.max_new_tokens, 2);
        assert_eq!(parked.carried.generated_tokens, 6);
        assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, 1);
        let _ = worker.admit().unwrap();
        budget_pass(&mut worker, &mut sequence, &[1, 2]);
        let (tail, finished, _) = budget_events(&mut generation);
        tokens.extend(tail);
        assert_eq!(finished, vec![(1, 8, "length")]);

        let mut decoder = super::super::output::Decoder::<crate::output::OutputPipeline>::new(
            &fixture.frontend,
            &fixture.config.eos_token_ids,
            output_cfg,
        );
        let mut out = crate::server::output::Accumulator::new("tml".into());
        for token in tokens {
            out.apply(decoder.push(token).unwrap()).unwrap();
        }
        out.apply(
            decoder
                .finish(crate::output::Termination::OutputLimit)
                .unwrap(),
        )
        .unwrap();
        out.finish().unwrap();
        assert_eq!(out.message()["reasoning_content"], "a");
        assert_eq!(out.message()["content"], "bc");
    }

    // Case 2: reasoning already closed before budget -> no close tokens injected.
    {
        let cuts_before = fixture.metrics.snapshot(false).reasoning_budget_cuts;
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 3);
        incoming.prompt.reasoning_cut = Some(make_cut(5));
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[model_tok, think_tok, end_tok]);
        let (tokens, finished, _) = budget_events(&mut generation);
        assert!(finished.is_empty());
        assert_eq!(tokens, vec![model_tok, think_tok, end_tok]);
        let (parked_in, parked) = worker.parked.front().unwrap();
        assert_eq!(parked_in.prompt.max_new_tokens, 5);
        assert_eq!(parked.carried.generated_tokens, 3);
        assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, cuts_before);
    }
}

#[test]
fn reasoning_budget_park_trims_incomplete_utf8_tail_without_affecting_plain_continuation() {
    // ByteLevel identity bytes 0xE2 ('â'), 0xAC ('¬'), 0xA2 ('¢') form '⬢' (U+2B22),
    // and "\u{00EF}\u{00BF}\u{00BD}" encodes a valid literal U+FFFD ([0xEF, 0xBF, 0xBD]).
    let fixture = Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        &["<eos>"],
        &["\u{00E2}", "\u{00AC}", "\u{00A2}", "\u{00EF}\u{00BF}\u{00BD}"],
    );
    fixture.frontend.prepare_token_bytes().unwrap();
    let e2 = fixture.frontend.tokenizer().token_to_id("\u{00E2}").unwrap();
    let ac = fixture.frontend.tokenizer().token_to_id("\u{00AC}").unwrap();
    let a2 = fixture.frontend.tokenizer().token_to_id("\u{00A2}").unwrap();
    let literal_fffd = fixture
        .frontend
        .tokenizer()
        .token_to_id("\u{00EF}\u{00BF}\u{00BD}")
        .unwrap();
    assert_eq!(fixture.frontend.token_bytes(literal_fffd).unwrap(), "\u{FFFD}".as_bytes());
    assert_eq!(fixture.frontend.decode(&[0, e2, ac, a2], false).unwrap(), "a\u{2B22}");

    // Incomplete 1-byte and 2-byte tails (including small generated_len <= 2) are trimmed;
    // complete multi-byte characters and literal U+FFFD tokens are preserved.
    for (first_pass, expected_parked_prompt) in [
        (vec![0, 1, e2], vec![0, 0, 1, 4]),
        (vec![0, e2, ac], vec![0, 0, 4]),
        (vec![e2, ac], vec![0, 4]),
        (vec![e2], vec![0, 4]),
        (vec![0, 1, literal_fffd], vec![0, 0, 1, literal_fffd, 4]),
        (vec![0, e2, ac, a2], vec![0, 0, e2, ac, a2, 4]),
    ] {
        let (sender, receiver) = mpsc::channel();
        let budget = first_pass.len() as u32;
        let (mut incoming, mut generation) = fixture.incoming(vec![0], budget);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &first_pass);
        let (parked_in, parked) = worker.parked.front().unwrap();
        assert_eq!(parked_in.prompt.tokens, expected_parked_prompt, "pass={first_pass:?}");
        assert_eq!(parked_in.prompt.data.positions.len(), expected_parked_prompt.len());
        assert_eq!(parked_in.prompt.max_new_tokens, 2);
        assert_eq!(parked.carried.generated_tokens, budget + 1);
        let _ = worker.admit().unwrap();
        budget_pass(&mut worker, &mut sequence, &[2, 2]);
        let (_, finished, _) = budget_events(&mut generation);
        assert_eq!(finished, vec![(1, budget + 3, "length")]);
    }

    // When no close tokens are injected (`appended` is empty), incomplete UTF-8 tails are preserved untouched.
    {
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, _generation) = fixture.incoming(vec![0], 3);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[4, 1, e2]);
        let (parked_in, _) = worker.parked.front().unwrap();
        assert_eq!(parked_in.prompt.tokens, vec![0, 4, 1, e2]);
        assert_eq!(parked_in.prompt.max_new_tokens, 3);
    }
}

fn prepared_budget_request(
    fixture: &Fixture,
    protocol: crate::server::protocol::Protocol,
    body: serde_json::Value,
) -> (
    Incoming,
    Generation,
    super::super::output::Decoder<'_, crate::output::OutputPipeline>,
    usize,
) {
    let decoded = crate::server::protocol::decode(protocol, body, false).unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let prepared = crate::server::request::prepare_inference(
        &fixture.frontend,
        None,
        &compiler,
        &fixture.config,
        &decoded.request,
        0,
        false,
    )
    .unwrap();
    let prompt_tokens = prepared.prompt.tokens.len();
    let decoder = super::super::output::Decoder::new(
        &fixture.frontend,
        &fixture.config.eos_token_ids,
        prepared.output,
    );
    let (mut incoming, generation) = fixture.incoming(vec![], 0);
    incoming.prompt = prepared.prompt;
    (incoming, generation, decoder, prompt_tokens)
}

#[test]
fn reasoning_budget_does_not_inject_a_close_inside_a_tool_call() {
    use crate::model::contract::{ToolParser, ToolParserKind};
    use crate::server::protocol::Protocol;
    use serde_json::json;
    for (budget, constrained) in [(2, false), (2, true), (4, false), (4, true)] {
        let mut fixture = Fixture::reasoning();
        fixture
            .config
            .contract
            .frontend
            .reasoning
            .as_mut()
            .unwrap()
            .terminal_markers = vec!["<tool_call>".into()];
        fixture.config.contract.frontend.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let mut body = json!({"messages":[{"role":"user","content":"a"}],
            "max_tokens":8,"thinking_token_budget":budget,"add_generation_prompt":true,
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{
                "type":"object","properties":{"n":{"type":"string"}}}}}]});
        if constrained {
            body["response_format"] = json!({"type":"json_object"});
        }
        let (incoming, mut generation, mut decoder, prompt_tokens) =
            prepared_budget_request(&fixture, Protocol::Chat, body);
        let (sender, receiver) = mpsc::channel();
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        let token = |text| fixture.frontend.tokenizer().token_to_id(text).unwrap();
        let samples = [
            token("b"),
            token("<tool_call>"),
            token("<function=lookup>"),
            token("<parameter=n>"),
            token("c"),
            token("</parameter>"),
            token("</function>"),
            token("</tool_call>"),
        ];
        let park_at = budget;
        let first = &samples[..park_at];
        budget_pass(&mut worker, &mut sequence, first);
        let (mut tokens, finished, _) = budget_events(&mut generation);
        assert!(finished.is_empty());
        let (incoming, parked) = worker.parked.front().unwrap();
        assert_eq!(&incoming.prompt.tokens[prompt_tokens..], first);
        assert_eq!(incoming.prompt.max_new_tokens, (8 - park_at) as u32);
        assert_eq!(parked.carried.generated_tokens, park_at as u32);
        assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, 0);
        let _ = worker.admit().unwrap();
        if constrained {
            let handle = worker.active.iter().flatten().next().unwrap().request;
            assert!(worker.scheduler.request(handle).unwrap().grammar_constrained);
        }
        budget_pass(&mut worker, &mut sequence, &samples[park_at..]);
        let (tail, finished, _) = budget_events(&mut generation);
        tokens.extend(tail);
        assert!(!tokens.contains(&token("</think>")));
        assert_eq!(finished, vec![(prompt_tokens, 8, "length")]);
        let mut output = crate::server::output::Accumulator::new("tool".into());
        for token in tokens {
            output.apply(decoder.push(token).unwrap()).unwrap();
        }
        output
            .apply(
                decoder
                    .finish(crate::output::Termination::OutputLimit)
                    .unwrap(),
            )
            .unwrap();
        output.finish().unwrap();
        assert_eq!(output.message()["reasoning_content"], "b");
        assert_eq!(
            output.message()["tool_calls"][0]["function"]["arguments"],
            "{\"n\":\"c\"}"
        );
    }
}

#[test]
fn reasoning_budget_streams_reasoning_then_content_on_chat_and_messages() {
    use crate::server::protocol::{Encoder, PromptUsage, Protocol};
    use serde_json::json;
    for protocol in [Protocol::Chat, Protocol::Messages] {
        let fixture = Fixture::reasoning();
        let (incoming, mut generation, mut decoder, prompt_tokens) = prepared_budget_request(
            &fixture,
            protocol,
            json!({"messages":[{"role":"user","content":"a"}],
            "max_tokens":5,"thinking_token_budget":2,"add_generation_prompt":true,"stream":true}),
        );
        let mut encoder = Encoder::new(
            protocol,
            "cut".into(),
            "local".into(),
            0,
            1,
            vec![PromptUsage {
                tokens: prompt_tokens,
                image_tokens: 0,
            }],
            vec![],
            crate::server::inference::ToolChoice::Auto,
            true,
            true,
            json!({}),
        );
        let mut frames = encoder.start();
        let (sender, receiver) = mpsc::channel();
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[1, 1]);
        let _ = worker.admit().unwrap();
        budget_pass(&mut worker, &mut sequence, &[2, 2]);
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::Token(token) => {
                    frames.extend(encoder.apply(0, decoder.push(token).unwrap()).unwrap())
                }
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    ..
                } => {
                    frames.extend(
                        encoder
                            .apply(0, decoder.finish(termination).unwrap())
                            .unwrap(),
                    );
                    frames.extend(
                        encoder
                            .finish(0, termination, generated_tokens, reused_prompt_tokens, None)
                            .unwrap(),
                    );
                }
                GenerationEvent::Error(error) => panic!("{error}"),
                _ => {}
            }
        }
        let (reasoning, content) = if protocol == Protocol::Chat {
            (
                frames
                    .iter()
                    .filter_map(|f| f.data["choices"][0]["delta"]["reasoning_content"].as_str())
                    .collect::<String>(),
                frames
                    .iter()
                    .filter_map(|f| f.data["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>(),
            )
        } else {
            (
                frames
                    .iter()
                    .filter_map(|f| f.data["delta"]["thinking"].as_str())
                    .collect::<String>(),
                frames
                    .iter()
                    .filter_map(|f| f.data["delta"]["text"].as_str())
                    .collect::<String>(),
            )
        };
        assert_eq!((reasoning.as_str(), content.as_str()), ("bb", "cc"));
        assert_eq!(
            encoder.usage_value()[if protocol == Protocol::Chat {
                "completion_tokens"
            } else {
                "output_tokens"
            }],
            5
        );
    }
}

#[test]
fn reasoning_budget_does_not_readmit_eos_or_user_stops() {
    for (strings, sequences, samples, generated) in [
        (vec![], vec![], vec![5], 1),
        (vec!["b".into()], vec![], vec![1], 1),
        (vec![], vec![vec![1]], vec![1], 1),
        (vec![], vec![], vec![1, 1, 5], 3),
    ] {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 3);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 4));
        incoming.prompt.stop_strings = strings;
        incoming.prompt.stop_sequences = sequences;
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        budget_pass(&mut worker, &mut 0, &samples);
        assert_eq!(
            budget_events(&mut generation).1,
            vec![(1, generated, "stop")]
        );
        assert!(worker.parked.is_empty());
        assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, 0);
        // EOS, a text stop, and a token stop each complete normally.
        let text = worker.metrics.render();
        assert!(text.contains("\nflare_requests_completed_total 1\n"));
    }
}

#[test]
fn forced_reasoning_close_obeys_text_stops_and_park_cancellation() {
    for mode in 0..3 {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 2);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 4));
        incoming.prompt.stop_strings = vec![if mode == 0 { "bx" } else { "xc" }.into()];
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[1, 1]);
        let (tokens, finished, _) = budget_events(&mut generation);
        if mode == 0 {
            assert_eq!(finished, vec![(1, 3, "stop")]);
            assert!(!tokens.contains(&4));
            assert!(worker.parked.is_empty());
        } else {
            assert!(finished.is_empty());
            assert_eq!(worker.parked.len(), 1);
            assert!(worker.metrics.render().contains("\nflare_swapped_requests 0\n"));
            if mode == 1 {
                let carried = worker.parked[0].1.carried;
                generation.cancel();
                let _ = worker.admit().unwrap();
                let event = generation.events.try_recv().unwrap();
                assert!(matches!(event, GenerationEvent::Finished {
                    prompt_tokens: 1, generated_tokens: 3, reused_prompt_tokens,
                    termination: crate::output::Termination::Cancelled, stop_sequence: None, ..
                } if reused_prompt_tokens == carried.reused_prompt_tokens.unwrap_or(0)));
                let _ = worker.admit().unwrap();
                assert!(generation.events.try_recv().is_err(), "duplicate terminal event");
                assert!(worker.parked.is_empty());
                assert!(worker.active.iter().all(Option::is_none));
                assert_eq!(worker.metrics.cancelled.load(Ordering::Relaxed), 1);
            } else {
                let _ = worker.admit().unwrap();
                budget_pass(&mut worker, &mut sequence, &[2]);
                assert_eq!(budget_events(&mut generation).1, vec![(1, 4, "stop")]);
                assert!(worker.parked.is_empty());
            }
        }
    }
}

#[test]
fn reasoning_budget_only_injects_a_close_allowed_by_the_grammar() {
    for allows_close in [false, true] {
        let fixture = Fixture::new();
        let compiler = crate::grammar::GrammarCompiler::new(
            fixture.frontend.tokenizer(),
            fixture.config.contract.vocabulary,
            &fixture.config.eos_token_ids,
            &[],
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 2);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
        incoming.prompt.grammar = Some(
            compiler
                .compile_lark(if allows_close {
                    "start: \"bbxcc\""
                } else {
                    "start: \"bbccc\""
                })
                .unwrap(),
        );
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[1, 1]);
        if allows_close {
            let grammar = worker
                .parked
                .front()
                .unwrap()
                .0
                .prompt
                .grammar
                .as_ref()
                .unwrap();
            assert!(grammar.allows(2));
            let _ = worker.admit().unwrap();
            budget_pass(&mut worker, &mut sequence, &[2, 2]);
            assert_eq!(
                budget_events(&mut generation),
                (vec![1, 1, 4, 2, 2], vec![(1, 5, "length")], vec![])
            );
        } else {
            let (incoming, parked) = worker.parked.front().unwrap();
            assert_eq!(incoming.prompt.tokens, vec![0, 1, 1]);
            assert_eq!(incoming.prompt.max_new_tokens, 3);
            assert_eq!(parked.carried.generated_tokens, 2);
            assert_eq!(worker.metrics.snapshot(false).reasoning_budget_cuts, 0);
            let _ = worker.admit().unwrap();
            budget_pass(&mut worker, &mut sequence, &[2, 2, 2]);
            assert_eq!(
                budget_events(&mut generation),
                (vec![1, 1, 2, 2, 2], vec![(1, 5, "length")], vec![])
            );
        }
    }
}

#[test]
fn reasoning_budget_omits_only_the_forced_tokens_logprob() {
    for text_stops in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.max_top_logprobs = 20;
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 2);
        incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
        incoming.prompt.logprobs = true;
        if text_stops {
            incoming.prompt.stop_strings = vec!["dx".into()];
        }
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let _ = worker.admit().unwrap();
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &[1, 1]);
        let _ = worker.admit().unwrap();
        budget_pass(&mut worker, &mut sequence, &[2, 2]);
        let (tokens, finished, logprobs) = budget_events(&mut generation);
        assert_eq!(finished, vec![(1, 5, "length")]);
        assert_eq!(tokens, vec![1, 1, 4, 2, 2]);
        assert_eq!(logprobs, vec![1, 1, 2, 2]);
    }
}

#[test]
fn all_lanes_validate_before_scheduler_or_observation_mutation() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (first, mut first_generation) = fixture.incoming(vec![0], 8);
    let (second, mut second_generation) = fixture.incoming(vec![1], 8);
    sender.send(WorkerMessage::Text(vec![first])).unwrap();
    sender.send(WorkerMessage::Text(vec![second])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let step = planned(&mut worker, GraphKind::Init, 1);
    assert_eq!(step.lanes.len(), 2);
    let mut frame = completion(&worker, &step, 1, None);
    frame.records[step.lanes[1].request.slot as usize].token_id =
        fixture.config.contract.vocabulary as i64;
    assert!(matches!(
        worker.complete(GraphKind::Init, frame),
        Err(Error::Execution(ExecutionError::Completion(_)))
    ));
    assert_eq!(worker.scheduler.completed(), Fence(0));
    assert_eq!(worker.scheduler.estimated_duration_ns(&step), Some(1000));
    assert_eq!(worker.scheduler.submitted_step(Fence(1)).unwrap(), &*step);
    for lane in &step.lanes {
        let live = worker.scheduler.request(lane.request).unwrap();
        assert_eq!(live.phase, RequestPhase::Initialize);
        assert_eq!((live.consumed_tokens, live.generated_tokens), (0, 0));
    }
    assert!(first_generation.events.try_recv().is_err());
    assert!(second_generation.events.try_recv().is_err());
    worker
        .complete(GraphKind::Init, completion(&worker, &step, 1, None))
        .unwrap();
    assert_eq!(worker.scheduler.completed(), Fence(1));
    assert_eq!(worker.scheduler.estimated_duration_ns(&step), Some(1000));
}

#[test]
fn worker_observes_prefill_decode_and_prerequisite_timings() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 13], 8);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    for (kind, fence, token) in [
        (GraphKind::Init, 1, None),
        (GraphKind::Prefill, 2, Some(1)),
        (GraphKind::Snapshot, 3, None),
        (GraphKind::Decode, 4, Some(2)),
    ] {
        let step = planned(&mut worker, kind, fence);
        let mut frame = completion(&worker, &step, fence, token);
        frame.timing.gpu_ns = [
            Some(100),
            Some(200),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ];
        frame.timing.wall_ns = 350;
        worker.complete(kind, frame).unwrap();
        if kind == GraphKind::Prefill {
            // The 13-token tail (200 ns) inside capacity 64 (seeded 1000 ns at full fill)
            // fits its own fill-ratio regime instead of averaging into the full-chunk cost.
            let est = worker.scheduler.estimated_duration_ns(&step).unwrap();
            assert!((195..=210).contains(&est), "partial prefill estimate={est}");
        } else {
            assert_eq!(worker.scheduler.estimated_duration_ns(&step), Some(600));
        }
        let metrics = fixture.metrics.snapshot(false);
        assert_eq!(metrics.verification_drafts, 0);
        assert_eq!(
            metrics.verification_rounds,
            u64::from(kind == GraphKind::Decode)
        );
    }
}

#[test]
fn worker_discovers_indeterminate_costs_and_records_actual_progress() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 13], 8);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker
        .scheduler
        .graph_durations(&crate::scheduler::tests::duration_graphs(4))
        .unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h = worker.active[0].as_ref().unwrap().request;
    for (kind, fence, token) in [
        (GraphKind::Init, 1, None),
        (GraphKind::Prefill, 2, Some(1)),
        (GraphKind::Snapshot, 3, None),
        (GraphKind::Decode, 4, Some(2)),
    ] {
        let step = planned(&mut worker, kind, fence);
        assert_eq!(step.estimated_duration_ns(), 0);
        assert!(step.requires_feedback);
        let mut frame = completion(&worker, &step, fence, token);
        frame.timing.gpu_ns = [
            Some(100),
            Some(200),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ];
        worker.complete(kind, frame).unwrap();
        assert_eq!(worker.scheduler.estimated_duration_ns(&step), Some(200));
    }
    let accounting = worker.scheduler.request(h).unwrap().accounting();
    assert_eq!(accounting.committed_prefill_tokens, 13);
    assert_eq!(accounting.committed_output_tokens, 2);
}

#[test]
fn output_clock_advances_only_after_stop_buffering_releases_tokens() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], 8);
    let arrival = incoming.arrival_ns;
    incoming.prompt.stop_sequences = vec![vec![1, 2]];
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h = worker.active[0].as_ref().unwrap().request;
    assert_eq!(
        worker.scheduler.request(h).unwrap().accounting().arrival_ns,
        arrival
    );
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .published_deliveries,
        0
    );
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .last_output_ns,
        None
    );
    assert!(matches!(
        generation.events.try_recv(),
        Ok(GenerationEvent::ObservedToken { token: 1, .. })
    ));
    assert!(generation.events.try_recv().is_err());
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .last_output_ns,
        None
    );
    advance(&mut worker, GraphKind::Decode, 4, Some(3));
    let published = worker
        .scheduler
        .request(h)
        .unwrap()
        .accounting()
        .last_output_ns;
    assert!(published.is_some());
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .published_deliveries,
        1
    );
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .last_output_fence,
        Some(Fence(4))
    );
    assert!(matches!(
        generation.events.try_recv(),
        Ok(GenerationEvent::ObservedToken { token: 3, .. })
    ));
    assert!(matches!(
        generation.events.try_recv(),
        Ok(GenerationEvent::Token(1))
    ));
    assert!(matches!(
        generation.events.try_recv(),
        Ok(GenerationEvent::Token(3))
    ));
    advance(&mut worker, GraphKind::Decode, 5, Some(1));
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .published_deliveries,
        1
    );
    assert_eq!(
        worker
            .scheduler
            .request(h)
            .unwrap()
            .accounting()
            .last_output_ns,
        published
    );
}

#[test]
fn packing_sees_reserved_pages_and_pack_failure_retains_submission_until_drain() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 65], 8);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(&mut worker, GraphKind::Init, 1, None);
    let handle = worker.active[0].as_ref().unwrap().request;
    assert_eq!(worker.scheduler.request(handle).unwrap().pages().count(), 0);
    let step = planned(&mut worker, GraphKind::Prefill, 2);
    let pages: Vec<_> = worker.scheduler.request(handle).unwrap().pages().collect();
    assert_eq!(pages.len(), 1);
    let uploads = crate::model::Inputs::uploads(worker.inputs.as_ref().unwrap());
    let page_upload = uploads
        .iter()
        .find(|upload| upload.buffer == "page_tables")
        .unwrap();
    assert_eq!(page_upload.offset, 0);
    assert_eq!(page_upload.bytes, (pages[0].0 as i32).to_le_bytes());
    worker
        .complete(GraphKind::Prefill, completion(&worker, &step, 2, None))
        .unwrap();
    let step = worker.plan().unwrap().0.unwrap();
    assert_eq!(
        (step.kind, step.lanes[0].start_position),
        (GraphKind::Prefill, 64)
    );
    worker.admissions[handle.slot as usize] = None;
    assert!(worker.reserve_and_pack(&step, Fence(3)).is_err());
    assert_eq!(worker.scheduler.submitted_step(Fence(3)).unwrap(), &*step);
    assert_eq!(worker.scheduler.request(handle).unwrap().pages().count(), 2);
    assert_eq!(
        worker.scheduler.request(handle).unwrap().last_use(),
        Fence(3)
    );
    let free = worker.scheduler.free_page_count();
    worker.retire(&[handle]).unwrap();
    assert_eq!(worker.scheduler.free_page_count(), free);
    worker
        .scheduler
        .release_after_shutdown(&Shutdown {
            drained: true,
            error: None,
        })
        .unwrap();
    assert_eq!(
        worker.scheduler.free_page_count(),
        fixture.config.limits.pages as usize
    );
}

#[test]
fn exact_system_and_prompt_checkpoints_publish_only_after_snapshot_completion() {
    let fixture = Fixture::new();
    let boundary = fixture.config.limits.prefill_chunk_size;
    let prompt_len = boundary + 3;
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0; prompt_len], 2);
    incoming.prompt.message_boundaries = vec![boundary];
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Snapshot { 10 } else { 1000 };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, None);
    assert_eq!(
        worker.scheduler.request(handle).unwrap().consumed_tokens,
        boundary as u64
    );
    assert_eq!(worker.scheduler.stats().message_checkpoints, 0);
    assert!(!worker.publish().unwrap());
    let snapshot = planned(&mut worker, GraphKind::Snapshot, 3);
    let uploads = crate::model::Inputs::uploads(worker.inputs.as_ref().unwrap());
    let expected = uploads
        .iter()
        .find(|u| u.buffer == "state_expected_consumed")
        .unwrap();
    assert_eq!(&expected.bytes[..8], &(boundary as i64).to_le_bytes());
    assert_eq!(worker.scheduler.stats().message_checkpoints, 0);
    worker
        .complete(GraphKind::Snapshot, completion(&worker, &snapshot, 3, None))
        .unwrap();
    assert_eq!(worker.scheduler.stats().message_checkpoints, 1);
    assert_eq!(
        worker
            .scheduler
            .request(handle)
            .unwrap()
            .reused_prompt_tokens(),
        0
    );
    advance(&mut worker, GraphKind::Prefill, 4, Some(1));
    assert_eq!(
        worker.scheduler.request(handle).unwrap().consumed_tokens,
        prompt_len as u64
    );
    assert_eq!(worker.scheduler.stats().prompt_checkpoints, 0);
    assert!(!worker.publish().unwrap());
    advance(&mut worker, GraphKind::Snapshot, 5, None);
    assert_eq!(worker.scheduler.stats().prompt_checkpoints, 1);
    advance(&mut worker, GraphKind::Decode, 6, Some(2));
    assert!(!worker.publish().unwrap());
    advance(&mut worker, GraphKind::Snapshot, 7, None);
    assert!(worker.publish().unwrap());
    assert!(!worker.publish().unwrap());
    assert_eq!(worker.scheduler.stats().snapshot_publications, 3);
    let metrics = fixture.metrics.snapshot(false);
    assert_eq!(
        (metrics.prefill_tokens, metrics.generated_tokens),
        (prompt_len as u64, 2)
    );
    let mut finished = 0;
    while let Ok(event) = generation.events.try_recv() {
        if let GenerationEvent::Finished {
            generated_tokens,
            reused_prompt_tokens,
            reason,
            ..
        } = event
        {
            assert_eq!(
                (generated_tokens, reused_prompt_tokens, reason),
                (2, 0, "length")
            );
            finished += 1;
        }
    }
    assert_eq!(finished, 1);
    let (repeat, _generation) = fixture.incoming(vec![0; prompt_len], 2);
    sender.send(WorkerMessage::Text(vec![repeat])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let live = worker
        .scheduler
        .request(worker.active[0].as_ref().unwrap().request)
        .unwrap();
    assert_eq!(
        (live.phase, live.reused_prompt_tokens()),
        (RequestPhase::Restore, prompt_len as u64)
    );
    advance(&mut worker, GraphKind::Restore, 8, None);
    advance(&mut worker, GraphKind::Resume, 9, Some(1));
    let metrics = fixture.metrics.snapshot(false);
    assert_eq!((metrics.prefill_tokens, metrics.generated_tokens), (prompt_len as u64, 3));
}

#[test]
fn ignored_eos_at_the_output_limit_finishes_for_length() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], 2);
    incoming.prompt.ignore_eos = true;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(5));
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    advance(&mut worker, GraphKind::Decode, 4, Some(5));
    assert!(worker.publish().unwrap());
    let mut finished = Vec::new();
    while let Ok(event) = generation.events.try_recv() {
        if let GenerationEvent::Finished {
            generated_tokens,
            reason,
            termination,
            ..
        } = event
        {
            finished.push((generated_tokens, reason, termination));
        }
    }
    assert_eq!(
        finished,
        vec![(2, "length", crate::output::Termination::OutputLimit)]
    );
    assert_finish_counts(&worker.metrics.render(), &[("length", 1)]);
    // The prefill step computes one prompt token and commits one generated token,
    // the decode step commits one; initialization and snapshots are no text steps.
    let text = fixture.metrics.render();
    for expected in [
        "\nflare_model_step_tokens_count 2\n",
        "\nflare_model_step_tokens_sum 3\n",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
}

#[test]
fn prefill_computed_tokens_exclude_the_prefix_reused_at_admission() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut sequence = 0;
    let mut reused = vec![];
    for token in [1, 2] {
        let (incoming, mut generation) = fixture.incoming(vec![0; 13], 1);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let handle = worker.active.iter().flatten().next().unwrap().request;
        reused.push(worker.scheduler.request(handle).unwrap().reused_prompt_tokens());
        budget_pass(&mut worker, &mut sequence, &[token]);
        assert_eq!(budget_events(&mut generation).1, vec![(13, 1, "length")]);
    }
    // The second request restores the first one's terminal checkpoint.
    assert_eq!(reused, [0, 13]);
    let text = fixture.metrics.render();
    for expected in [
        "\nflare_request_prompt_tokens_sum 26\n",
        "\nflare_request_prefill_computed_tokens_bucket{le=\"1\"} 1\n",
        "\nflare_request_prefill_computed_tokens_sum 13\n",
        "\nflare_request_prefill_computed_tokens_count 2\n",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
}

#[test]
fn disabled_host_store_preserves_decode_prefix_reuse_and_cancellation() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, mut generation) = fixture.incoming(vec![0; 13], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert!(worker.store.is_none());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    for (kind, fence, token) in [
        (GraphKind::Init, 1, None),
        (GraphKind::Prefill, 2, Some(1)),
        (GraphKind::Snapshot, 3, None),
    ] {
        advance(&mut worker, kind, fence, token);
        assert!(!worker.service_store().unwrap());
        assert!(worker.scheduler.take_publications().is_empty());
    }
    assert!(worker.publish().unwrap());
    assert!(worker.scheduler.take_publications().is_empty());
    assert!(matches!(
        generation.events.try_recv().unwrap(),
        GenerationEvent::ObservedToken { token: 1, .. }
    ));
    let mut finished = false;
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Finished {
                generated_tokens: 1,
                reused_prompt_tokens: 0,
                ..
            } => finished = true,
            GenerationEvent::Error(error) => panic!("{error}"),
            _ => {}
        }
    }
    assert!(finished);
    let (incoming, mut generation) = fixture.incoming(vec![0; 13], 2);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let request = worker.scheduler.request(handle).unwrap();
    assert_eq!(
        (request.phase, request.reused_prompt_tokens()),
        (RequestPhase::Restore, 13)
    );
    assert!(matches!(
        generation.first_token.as_mut().unwrap().try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    advance(&mut worker, GraphKind::Restore, 4, None);
    assert!(matches!(
        generation.first_token.as_mut().unwrap().try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    advance(&mut worker, GraphKind::Resume, 5, Some(2));
    assert_eq!(
        generation
            .first_token
            .as_mut()
            .unwrap()
            .try_recv()
            .unwrap()
            .unwrap(),
        13
    );
    assert!(matches!(
        generation.events.try_recv().unwrap(),
        GenerationEvent::ObservedToken { token: 2, .. }
    ));
    generation.cancelled.store(true, Ordering::Release);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.scheduler.request(handle).is_err());
    assert!(!worker.service_store().unwrap());
    assert_eq!(fixture.metrics.cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(worker.prefill_rate, flare_selene::INITIAL_PREFILL_RATE);
    let stats = worker.scheduler.stats();
    assert_eq!((stats.cache_hits, stats.reused_tokens), (1, 13));
    assert_eq!(
        (stats.host_lookups, stats.host_hits, stats.inbound_waiting),
        (0, 0, 0)
    );
    let metrics = fixture.metrics.snapshot(false);
    assert_eq!((metrics.prefill_tokens, metrics.generated_tokens), (13, 2));
    assert_eq!(
        (metrics.host_memory_records, metrics.host_disk_records),
        (0, 0)
    );
    assert_eq!((metrics.host_bytes_out, metrics.host_bytes_in), (0, 0));
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    worker.close_store(&mut shutdown);
    assert!(shutdown.drained);
    assert!(shutdown.error.is_none());
}

#[test]
fn speculative_dashboard_counts_live_rounds_and_batched_forward_passes() {
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = vec![1, 4];
    fixture.config.speculative_fixed_width = Some(4);
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 13], 8);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.scheduler.enable_speculation(&[1, 4]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(4)).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.token_capacity, 4);
    let mut frame = completion(&worker, &step, 4, None);
    frame.timing.gpu_ns[0] = Some(1000);
    frame.timing.wall_ns = 1500;
    let record = &mut frame.records[step.lanes[0].request.slot as usize];
    record.consumed_tokens = 16;
    record.generated_tokens = 4;
    record.token_id = 2;
    record.vector = Some(crate::execution::TokenVector {
        emitted_count: 3,
        offered_drafts: 3,
        accepted_drafts: 2,
        copy_offered_mask: 0,
        verification_width: 4,
        draft_cache_consumed: 15,
        tokens: vec![1, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        ..Default::default()
    });
    let mut invalid = frame.records.clone();
    invalid[step.lanes[0].request.slot as usize].generated_tokens = 20;
    assert!(
        worker
            .complete(
                GraphKind::Speculative,
                FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    outputs: Vec::new(),
                    video_outputs: Vec::new(),
                    records: invalid,
                    ..frame
                }
            )
            .is_err()
    );
    assert_eq!(fixture.metrics.snapshot(true).generated_tokens, 1);
    assert_eq!(fixture.metrics.snapshot(true).verification_rounds, 0);
    assert_eq!(fixture.metrics.snapshot(true).verification_drafts, 0);
    worker.complete(GraphKind::Speculative, frame).unwrap();
    let profile = worker
        .scheduler
        .request(step.lanes[0].request)
        .unwrap()
        .acceptance();
    assert!(profile.prefix_probability(0).unwrap() > 0.5);
    assert!(profile.prefix_probability(2).unwrap() < profile.prefix_probability(1).unwrap() * 0.5);
    assert_eq!(worker.scheduler.estimated_duration_ns(&step), Some(1000));
    let metrics = fixture.metrics.snapshot(true);
    assert_eq!((metrics.prefill_tokens, metrics.generated_tokens), (13, 4));
    assert_eq!((metrics.accepted_drafts, metrics.draft_rounds), (2, 1));
    assert_eq!(
        (metrics.verification_drafts, metrics.verification_rounds),
        (3, 1)
    );
    assert_eq!(metrics.verify_steps, 1);
    assert_eq!(metrics.draft_steps, 3);
}

#[test]
fn packed_dashboard_depth_uses_allocated_prefixes_and_live_request_count() {
    use crate::model::contract::{GraphOperation, ValueSource};
    let mut fixture = Fixture::new();
    fixture.config.speculative_widths = (1..=8).collect();
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    let name = "Speculative-4-8";
    let graph = manifest.graphs.iter_mut().find(|g| g.name == name).unwrap();
    graph.kind = GraphKind::Speculative;
    graph.draft_tokens = 7;
    graph.confidence_width = 7;
    graph.packed_token_capacity = 9;
    let contract = fixture
        .config
        .contract
        .graphs
        .iter_mut()
        .find(|g| g.graph == name)
        .unwrap();
    contract.kind = GraphOperation::Speculative;
    for input in &mut contract.inputs {
        if input.source == ValueSource::QueryLength {
            input.source = ValueSource::SpeculativePrefixLimit;
        }
    }
    let mut scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities_with_manifest(&fixture.config, &manifest).unwrap(),
    )
    .unwrap();
    let graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|g| g.kind != GraphKind::Speculative || g.token_capacity == 1 || g.name == name)
        .cloned()
        .map(|mut g| {
            g.estimated_duration_ns = if g.name == name { 10_000 } else {
                match g.kind {
                    GraphKind::Speculative | GraphKind::Decode => 100_000,
                    _ => 100,
                }
            };
            g
        })
        .collect();
    scheduler.measured_graph_durations(&graphs).unwrap();
    scheduler
        .enable_speculation(&(1..=8).collect::<Vec<_>>())
        .unwrap();
    let (sender, receiver) = mpsc::channel();
    let mut generations = Vec::new();
    for token in 0..3 {
        let (incoming, generation) = fixture.incoming(vec![token; 13], 16);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        generations.push(generation);
    }
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let mut sequence = 0;
    let step = loop {
        sequence += 1;
        assert!(sequence < 20);
        let (plan, _) = worker.plan().unwrap();
        let step = plan.unwrap();
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        if step.kind == GraphKind::Speculative {
            break step;
        }
        let frame = completion(
            &worker,
            &step,
            sequence,
            step.kind.is_prefill().then_some(0),
        );
        worker.complete(step.kind, frame).unwrap();
    };
    assert_eq!(
        (step.batch_capacity, step.token_capacity, step.lanes.len()),
        (4, 8, 3)
    );
    let mut frame = completion(&worker, &step, sequence, Some(1));
    frame.proposal_confidence = Some(vec![vec![0.5; 15]; crate::execution::REQUEST_LANES]);
    for (lane, offered) in step.lanes.iter().zip([5, 1, 0]) {
        let record = &mut frame.records[lane.request.slot as usize];
        record.consumed_tokens = lane.start_position as i64 + 1;
        record.vector = Some(crate::execution::TokenVector {
            emitted_count: 1,
            offered_drafts: offered,
            accepted_drafts: 0,
            verification_width: 8,
            draft_cache_consumed: lane.start_position as i64,
            tokens: vec![1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            ..Default::default()
        });
    }
    worker
        .complete(GraphKind::Speculative, frame)
        .unwrap();
    let metrics = fixture.metrics.snapshot(true);
    assert_eq!(
        (metrics.verification_drafts, metrics.verification_rounds),
        (6, 3)
    );
    assert_eq!((metrics.accepted_drafts, metrics.draft_rounds), (0, 2));
    assert_eq!((metrics.draft_steps, metrics.verify_steps), (7, 1));
    let start = std::time::Instant::now();
    let mut history = super::super::dashboard::History::new(start, Default::default());
    history.sample(start + std::time::Duration::from_secs(1), metrics);
    assert_eq!(history.rates().depth, Some(2.0));
    assert_eq!(history.rates().acceptance, Some(0.0));
}

#[test]
fn observations_precede_grammar_failures_and_token_stop_completion() {
    for invalid in [false, true] {
        let fixture = Fixture::new();
        let compiler = crate::grammar::GrammarCompiler::new(
            fixture.frontend.tokenizer(),
            fixture.config.contract.vocabulary,
            &[5],
            &[],
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 8);
        if invalid {
            incoming.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
        } else {
            incoming.prompt.stop_sequences = vec![vec![0]];
        }
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(
            &mut worker,
            GraphKind::Prefill,
            2,
            Some(if invalid { 4 } else { 0 }),
        );
        assert!(
            matches!(generation.events.try_recv().unwrap(), GenerationEvent::ObservedToken { token, timestamp_ns: None } if token == if invalid { 4 } else { 0 })
        );
        match generation.events.try_recv().unwrap() {
            GenerationEvent::Error(Error::Execution(ExecutionError::Completion(_))) if invalid => {
                assert_eq!(fixture.metrics.failed.load(Ordering::Relaxed), 1);
            }
            GenerationEvent::Finished {
                reason: "stop",
                termination: crate::output::Termination::UserStop,
                ..
            } if !invalid => {
                assert_eq!(fixture.metrics.completed.load(Ordering::Relaxed), 1);
            }
            event => panic!("unexpected completion event: {event:?}"),
        }
        assert!(generation.events.try_recv().is_err());
        assert_eq!(worker.scheduler.stats().active_requests, 0);
        assert!(worker.active.iter().all(Option::is_none));
        assert!(worker.admissions.iter().all(Option::is_none));
    }
}

#[test]
fn fatal_broadcast_preserves_first_failure_and_reaches_pending_and_ingress() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (first, first_generation) = fixture.incoming(vec![0], 8);
    first.fail(Error::execution(
        ExecutionError::Completion,
        "first completion failure",
    ));
    sender.send(WorkerMessage::Text(vec![first])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let (pending, pending_generation) = fixture.incoming(vec![1], 8);
    worker.pending.push_back(pending);
    let (queued, queued_generation) = fixture.incoming(vec![2], 8);
    sender.send(WorkerMessage::Text(vec![queued])).unwrap();
    worker.fail_all(&Error::execution(ExecutionError::Worker, "worker failed"));
    assert_eq!(
        first_generation.failure().to_string(),
        "first completion failure"
    );
    assert!(matches!(
        first_generation.failure(),
        Error::Execution(ExecutionError::Completion(_))
    ));
    for generation in [pending_generation, queued_generation] {
        assert_eq!(generation.failure().to_string(), "worker failed");
        assert!(matches!(
            generation.failure(),
            Error::Execution(ExecutionError::Worker(_))
        ));
    }
    assert_eq!(fixture.metrics.failed.load(Ordering::Relaxed), 3);
    assert_eq!(worker.scheduler.stats().active_requests, 1);
}

/// A host store that answers lookups from a script and reports completions on demand.
struct FakeStore {
    copies: std::collections::HashSet<crate::cache::PrefixKey>,
    hit: Option<flare_selene::HostHit>,
    pool_hit: Option<flare_selene::HostHit>,
    reject_fetch: bool,
    max_inbound: Option<usize>,
    lookup_calls: usize,
    store_outcomes: VecDeque<flare_selene::StoreOutcome>,
    progress: u64,
    inbound_in_flight: usize,
    outbound_in_flight: usize,
    stored: Vec<flare_selene::PublishedCheckpoint>,
    fetched: Vec<(flare_selene::HostHit, flare_selene::InboundTicket)>,
    events: VecDeque<flare_selene::StoreEvent>,
    close_error: Option<Error>,
    poll_error: Option<Error>,
    close_panics: bool,
    close_calls: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
    /// Shares prefixes through a pool: lookups begin at arrival and evictions are reported.
    pooled: bool,
    /// Token counts of the histories `begin_lookup` received.
    begun: Vec<u64>,
    /// Resident token counts `begin_lookup` received.
    begun_residents: Vec<u64>,
    reused: Vec<crate::cache::PrefixKey>,
    /// Whether each `lookup_for` call carried a ticket.
    tickets_seen: Vec<bool>,
    /// Tickets released by their request.
    withdrawn: Arc<AtomicUsize>,
    active_lookups: Arc<AtomicUsize>,
    max_lookups: Option<usize>,
    exports: Vec<(flare_selene::ExportId, flare_selene::ExportChain)>,
    refused: Vec<(flare_selene::ExportId, flare_selene::ExportRefusal)>,
    reject_export: bool,
    evictions_lost: usize,
    /// Tickets stay unanswered instead of answering with nothing.
    pending_tickets: bool,
    refused_lookups: usize,
    /// Each eviction notice with the number of `store` calls made before it.
    evicted: Vec<(
        crate::cache::PrefixKey,
        Option<flare_selene::PublishedCheckpoint>,
        usize,
    )>,
    pool_candidates: Vec<flare_selene::pool::PoolCandidate>,
    /// Optional set of checkpoint IDs allowed to retry after `StoreReason::Slabs`.
    retry_slabs_ready: Option<std::collections::HashSet<crate::cache::CheckpointId>>,
    inbound_rate: f64,
    active_inbound_rate: f64,
}

impl FakeStore {
    fn new(hit: Option<flare_selene::HostHit>) -> Self {
        Self {
            hit,
            pool_hit: None,
            copies: Default::default(),
            reject_fetch: false,
            max_inbound: None,
            lookup_calls: 0,
            store_outcomes: VecDeque::new(),
            progress: 0,
            inbound_in_flight: 0,
            outbound_in_flight: 0,
            stored: Vec::new(),
            fetched: Vec::new(),
            events: VecDeque::new(),
            close_error: None,
            poll_error: None,
            close_panics: false,
            close_calls: Arc::new(AtomicUsize::new(0)),
            drops: Arc::new(AtomicUsize::new(0)),
            pooled: false,
            begun: Vec::new(),
            begun_residents: Vec::new(),
            reused: Vec::new(),
            tickets_seen: Vec::new(),
            withdrawn: Arc::new(AtomicUsize::new(0)),
            active_lookups: Arc::new(AtomicUsize::new(0)),
            max_lookups: None,
            exports: Vec::new(),
            refused: Vec::new(),
            reject_export: false,
            evictions_lost: 0,
            pending_tickets: false,
            refused_lookups: 0,
            evicted: Vec::new(),
            pool_candidates: Vec::new(),
            retry_slabs_ready: None,
            inbound_rate: 0.0,
            active_inbound_rate: 0.0,
        }
    }
}

impl flare_selene::HostStore for FakeStore {
    fn reused(&mut self, key: crate::cache::PrefixKey) {
        self.reused.push(key);
    }
    fn pooled(&self) -> bool {
        self.pooled
    }
    fn begin_lookup(
        &mut self,
        history: &dyn flare_selene::History,
        resident: u64,
    ) -> Option<flare_selene::pool::LookupTicket> {
        self.begun.push(history.token_count());
        self.begun_residents.push(resident);
        if self.refused_lookups != 0 {
            self.refused_lookups -= 1;
            return Some(flare_selene::pool::LookupTicket::none());
        }
        if let Some(max) = self.max_lookups
            && self.active_lookups.load(Ordering::Relaxed) >= max
        {
            return Some(flare_selene::pool::LookupTicket::none());
        }
        self.active_lookups.fetch_add(1, Ordering::Relaxed);
        let active = self.active_lookups.clone();
        let withdrawn = self.withdrawn.clone();
        Some(flare_selene::pool::LookupTicket::watched_at(
            if self.pending_tickets {
                flare_selene::pool::LookupState::Pending
            } else {
                flare_selene::pool::LookupState::Ready(Arc::new(flare_selene::pool::Answer {
                    candidates: self.pool_candidates.clone(),
                }))
            },
            resident,
            move || {
                active.fetch_sub(1, Ordering::Relaxed);
                withdrawn.fetch_add(1, Ordering::Relaxed);
            },
        ))
    }
    fn lookup_for(
        &mut self,
        ticket: Option<&flare_selene::pool::LookupTicket>,
        history: &dyn flare_selene::History,
        resident: u64,
        before: u64,
    ) -> Option<flare_selene::HostHit> {
        self.tickets_seen.push(ticket.is_some());
        if ticket.is_some()
            && let Some(hit) = self.pool_hit.clone().filter(|hit| {
                history.key_at(hit.consumed_tokens) == Some(hit.key)
                    && hit.consumed_tokens > resident
                    && hit.consumed_tokens <= history.token_count()
                    && hit.consumed_tokens < before
            })
        {
            return Some(hit);
        }
        self.lookup(history, resident, before)
    }
    fn export_pinned(
        &mut self,
        export: flare_selene::ExportId,
        chain: flare_selene::ExportChain,
    ) -> flare_selene::Result<()> {
        if self.reject_export {
            return Err("export rejected".into());
        }
        self.exports.push((export, chain));
        Ok(())
    }
    fn export_refused(
        &mut self,
        export: flare_selene::ExportId,
        reason: flare_selene::ExportRefusal,
    ) {
        self.refused.push((export, reason));
    }
    fn evicted(
        &mut self,
        key: crate::cache::PrefixKey,
        heir: Option<&flare_selene::PublishedCheckpoint>,
    ) {
        self.evicted
            .push((key, heir.cloned(), self.stored.len()));
    }
    fn evictions_lost(&mut self) {
        self.evictions_lost += 1;
    }
    fn lookup(
        &mut self,
        history: &dyn flare_selene::History,
        resident: u64,
        before: u64,
    ) -> Option<flare_selene::HostHit> {
        self.lookup_calls += 1;
        self.hit.clone().filter(|hit| {
            history.key_at(hit.consumed_tokens) == Some(hit.key)
                && hit.consumed_tokens > resident
                && hit.consumed_tokens <= history.token_count()
                && hit.consumed_tokens < before
        })
    }
    fn store(
        &mut self,
        checkpoint: &flare_selene::PublishedCheckpoint,
    ) -> flare_selene::Result<flare_selene::StoreOutcome> {
        self.stored.push(checkpoint.clone());
        let outcome = self
            .store_outcomes
            .pop_front()
            .unwrap_or(flare_selene::StoreOutcome::Present);
        if outcome == flare_selene::StoreOutcome::Present {
            self.copies.insert(checkpoint.key);
        }
        Ok(outcome)
    }
    fn can_retry_slabs(&self, checkpoint: &flare_selene::PublishedCheckpoint) -> bool {
        self.retry_slabs_ready
            .as_ref()
            .is_none_or(|ready| ready.contains(&checkpoint.id))
    }
    fn can_fetch(&self, _hit: &flare_selene::HostHit) -> bool {
        self.max_inbound
            .is_none_or(|limit| self.inbound_in_flight < limit)
    }
    fn inbound_in_flight(&self) -> usize {
        self.inbound_in_flight
    }
    fn fetch(
        &mut self,
        hit: flare_selene::HostHit,
        ticket: flare_selene::InboundTicket,
    ) -> flare_selene::Result<()> {
        if self.reject_fetch || !self.can_fetch(&hit) {
            return Err("fetch rejected".into());
        }
        self.fetched.push((hit, ticket));
        Ok(())
    }
    fn poll(&mut self, events: &mut Vec<flare_selene::StoreEvent>) -> flare_selene::Result<()> {
        if let Some(error) = &self.poll_error {
            return Err(error.clone().into());
        }
        for event in self.events.drain(..) {
            if let flare_selene::StoreEvent::Stored { key, result: Ok(_), .. } = &event {
                self.copies.insert(*key);
            }
            events.push(event);
        }
        Ok(())
    }
    fn stats(&self) -> flare_selene::StoreStats {
        flare_selene::StoreStats {
            progress: self.progress,
            inbound_in_flight: self.inbound_in_flight,
            outbound_in_flight: self.outbound_in_flight,
            inbound_rate: self.inbound_rate,
            active_inbound_rate: self.active_inbound_rate,
            ..Default::default()
        }
    }
    fn close(&mut self) -> flare_selene::Result<()> {
        self.close_calls.fetch_add(1, Ordering::Relaxed);
        assert!(!self.close_panics, "transfer drain panicked");
        self.close_error.clone().map_or(Ok(()), |error| Err(error.into()))
    }
}

impl Drop for FakeStore {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn shutdown_releases_the_store_after_both_drains_complete() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let store = FakeStore::new(None);
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    worker.attach_store(Some(Box::new(store)));
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    worker.close_store(&mut shutdown);
    assert!(shutdown.drained);
    assert!(shutdown.error.is_none());
    assert!(worker.store.is_none());
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    worker.close_store(&mut shutdown);
    drop(worker);
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
}

#[test]
fn shutdown_retains_the_store_when_its_drain_fails() {
    for previous_error in [None, Some(Error::from("model failed"))] {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.close_error = Some("transfer drain failed".into());
        let close_calls = store.close_calls.clone();
        let drops = store.drops.clone();
        worker.attach_store(Some(Box::new(store)));
        let expected_error = previous_error
            .clone()
            .unwrap_or_else(|| "transfer drain failed".into());
        let mut shutdown = Shutdown {
            drained: true,
            error: previous_error,
        };
        worker.close_store(&mut shutdown);
        assert!(!shutdown.drained);
        assert_eq!(
            shutdown.error.unwrap().to_string(),
            expected_error.to_string()
        );
        assert!(worker.store.is_none());
        drop(worker);
        assert_eq!(close_calls.load(Ordering::Relaxed), 1);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn shutdown_retains_the_store_without_closing_when_the_executor_did_not_drain() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let store = FakeStore::new(None);
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    worker.attach_store(Some(Box::new(store)));
    let mut shutdown = Shutdown {
        drained: false,
        error: Some("model drain failed".into()),
    };
    worker.close_store(&mut shutdown);
    assert!(!shutdown.drained);
    assert_eq!(shutdown.error.unwrap().to_string(), "model drain failed");
    assert!(worker.store.is_none());
    drop(worker);
    assert_eq!(close_calls.load(Ordering::Relaxed), 0);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
}

#[test]
fn shutdown_retains_the_store_when_its_drain_panics() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.close_panics = true;
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    worker.attach_store(Some(Box::new(store)));
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        worker.close_store(&mut shutdown);
    }));
    assert!(result.is_err());
    assert!(!shutdown.drained);
    assert!(worker.store.is_none());
    drop(worker);
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
}

#[test]
fn early_startup_close_store_preserves_drain_and_slab_retention_contract() {
    // 1. Clean drain closes and drops the pre-opened store.
    let store = FakeStore::new(None);
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    let mut shutdown = Shutdown {
        drained: true,
        error: Some(Error::from("executor startup failed")),
    };
    close_store(Some(Box::new(store)), &mut shutdown);
    assert!(shutdown.drained);
    assert_eq!(shutdown.error.unwrap().to_string(), "executor startup failed");
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // 2. Store drain error marks shutdown undrained and retains the store.
    let mut store = FakeStore::new(None);
    store.close_error = Some("offload thread stuck".into());
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    let mut shutdown = Shutdown {
        drained: true,
        error: Some(Error::from("executor startup failed")),
    };
    close_store(Some(Box::new(store)), &mut shutdown);
    assert!(!shutdown.drained);
    assert_eq!(shutdown.error.unwrap().to_string(), "executor startup failed");
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // 3. Undrained executor skips store.close() and retains the store.
    let store = FakeStore::new(None);
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    let mut shutdown = Shutdown {
        drained: false,
        error: Some(Error::from("executor drain failed")),
    };
    close_store(Some(Box::new(store)), &mut shutdown);
    assert!(!shutdown.drained);
    assert_eq!(shutdown.error.unwrap().to_string(), "executor drain failed");
    assert_eq!(close_calls.load(Ordering::Relaxed), 0);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // 4. Panic inside store.close() leaves drained=false and retains the store.
    let mut store = FakeStore::new(None);
    store.close_panics = true;
    let close_calls = store.close_calls.clone();
    let drops = store.drops.clone();
    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        close_store(Some(Box::new(store)), &mut shutdown);
    }));
    assert!(result.is_err());
    assert!(!shutdown.drained);
    assert_eq!(close_calls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
}

/// A store that cannot account for its transfers stops the worker, so ids and
/// pins held by those transfers are never reused or released.
#[test]
fn a_store_that_cannot_report_completions_stops_the_worker() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.poll_error = Some("rank 1's prefix record connection failed".into());
    worker.attach_store(Some(Box::new(store)));
    let error = worker.service_store().unwrap_err();
    assert!(
        error.to_string().contains("prefix record connection"),
        "{error}"
    );
    assert!(
        worker.store.is_some(),
        "the worker keeps the store it cannot drain"
    );
}

fn host_hit(history: &crate::cache::PrefixHistory, consumed: u64) -> flare_selene::HostHit {
    let key = history.key_at(consumed).unwrap();
    flare_selene::HostHit {
        key,
        consumed_tokens: consumed,
        resident_tokens: 0,
        pages: (consumed / 64) as usize,
        bytes: 1 << 20,
        tier: flare_selene::Tier::Dram,
        pooled: false,
        estimated_seconds: 0.0,
        chain: flare_selene::index::Match {
            key,
            consumed_tokens: consumed,
            resident_tokens: 0,
            nodes: vec![key],
            skip_pages: 0,
            pages: (consumed / 64) as usize,
        },
    }
}

fn fake_store<'w>(worker: &'w mut Worker<'_>) -> &'w mut FakeStore {
    let store = worker.store.as_mut().unwrap().as_mut() as *mut dyn flare_selene::HostStore;
    // SAFETY: The worker holds the only store and it was constructed as a FakeStore.
    unsafe { &mut *(store as *mut FakeStore) }
}

fn set_measured_prefill_ns(fixture: &Fixture, worker: &mut Worker<'_>, nanos: u64) {
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind.is_prefill() { nanos } else { 1000 };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
}

fn incoming_with_hit(
    fixture: &Fixture,
    tokens: Vec<u32>,
    max_new_tokens: u32,
    consumed: u64,
) -> (Incoming, Generation, flare_selene::HostHit) {
    let (incoming, generation) = fixture.incoming(tokens, max_new_tokens);
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&incoming.prompt.tokens, &[]).unwrap();
    let hit = host_hit(&history, consumed);
    (incoming, generation, hit)
}

fn pool_dram_candidate(key: crate::cache::PrefixKey) -> flare_selene::pool::PoolCandidate {
    flare_selene::pool::PoolCandidate {
        plan: flare_selene::plan::Candidate {
            level: flare_selene::levels::Level::HostDram,
            source: flare_selene::plan::SourceId(1),
            key,
            begin_tokens: 0,
            skip_pages: 0,
            nodes: vec![flare_selene::plan::ChainNode { key, tail_pages: 0 }],
        },
        source: flare_selene::pool::SourceRef {
            instance: vec![1],
            session_incarnation: 1,
        },
        tier: flare_selene::Tier::Dram,
    }
}

fn observe_row_samples(worker: &mut Worker<'_>, source: RowRestoreSource, samples: &[f64]) {
    for &seconds in samples {
        worker.row_restore_latency.observe(source, seconds);
    }
}

fn evict_with_prompt(worker: &mut Worker<'_>, prompt: Vec<u32>) {
    let handle = worker
        .scheduler
        .admit(RequestSpec {
            prompt,
            message_boundaries: vec![],
            preserve_message_anchor: false,
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
        })
        .unwrap();
    worker.scheduler.cancel(handle).unwrap();
}

fn observe_prefill(worker: &mut Worker<'_>, cap: usize, work: usize, pos: u64, ns: u64) {
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(ns);
    worker.scheduler.observe_execution(
        &crate::scheduler::ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Prefill,
            batch_capacity: 1,
            token_capacity: cap,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![crate::scheduler::ScheduledLane {
                request: RequestHandle {
                    slot: 0,
                    generation: 1,
                },
                start_position: pos,
                tokens: work,
            }],
            requires_feedback: true,
        },
        crate::execution::ExecutionTiming {
            gpu_ns,
            wall_ns: ns,
            queued: false,
            readiness: None,
            grammar_wait_ns: None,
        },
    );
}

#[test]
fn a_gpu_hit_refreshes_the_host_record_at_admission() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let checkpoint = unpinned_checkpoint(&mut worker, 0, 64);
    let key = worker.scheduler.publication(checkpoint).unwrap().key;
    worker.attach_store(Some(Box::new(FakeStore::new(None))));
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert!(worker.active[0].is_some());
    assert_eq!(fake_store(&mut worker).reused, [key]);
}

fn two_prompt_store(identity: [u8; 32]) -> flare_selene::memory::MemoryStore {
    use flare_selene::{Layout, memory::MemoryStore, slab::SlabPool, testing::{SimulatedGpu, geometry}};
    let geometry = [geometry(64, &[("kv", 4096)], 4096)];
    let layout = Layout::new(&geometry).unwrap();
    let (copier, gpu) = SimulatedGpu::shared_mapped(&geometry).unwrap();
    for (buffers, bytes) in [(&gpu.pages, layout.page_record_bytes), (&gpu.rows, layout.row_record_bytes)] {
        buffers.lock().unwrap().extend((0..64).map(|id| (id, vec![0; bytes as usize])));
    }
    // Each independent prompt occupies one page slot and one row slot.
    let pool = SlabPool::new(layout.page_record_bytes, 4, 0).unwrap();
    MemoryStore::new(identity, pool, copier).unwrap()
}

fn prompt_capture_worker<'a>(fixture: &'a Fixture, receiver: mpsc::Receiver<WorkerMessage>) -> Worker<'a> {
    let mut worker = fixture.worker(receiver);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Snapshot { 10 } else { 1000 };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    worker
}

fn capture_store_prompt(fixture: &Fixture, worker: &mut Worker<'_>, sender: &mpsc::Sender<WorkerMessage>, token: u32, limit: u32, fence: u64) -> Generation {
    let (incoming, generation) = fixture.incoming(vec![token; 64], limit);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(worker, GraphKind::Init, fence, None);
    advance(worker, GraphKind::Prefill, fence + 1, Some(1));
    advance(worker, GraphKind::Snapshot, fence + 2, None);
    generation
}

#[test]
fn completion_refreshes_resident_host_endpoint_after_interleaved_store() {
    fn run_interleaved(forward_completion_reused: bool) -> (bool, bool) {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = prompt_capture_worker(&fixture, receiver);
        let store = two_prompt_store(fixture.config.identity);
        worker.attach_store(Some(Box::new(store)));
        let prompt_hit = |worker: &mut Worker<'_>, token| {
            let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
            history.append(&[token; 64], &[]).unwrap();
            worker.store.as_mut().unwrap().lookup(&history, 0, 65)
                .is_some_and(|hit| Some(hit.key) == history.key_at(64))
        };
        let settle = |worker: &mut Worker<'_>| {
            assert!(worker.service_store().unwrap()); // submit the copy
            assert!(worker.service_store().unwrap()); // consume its completion
        };

        let _long = capture_store_prompt(&fixture, &mut worker, &sender, 3, 2, 1);
        settle(&mut worker);
        assert!(prompt_hit(&mut worker, 3));
        let _short = capture_store_prompt(&fixture, &mut worker, &sender, 2, 1, 4);
        assert!(worker.publish().unwrap());
        settle(&mut worker);
        assert!(prompt_hit(&mut worker, 2));

        advance(&mut worker, GraphKind::Decode, 7, Some(2));
        advance(&mut worker, GraphKind::Snapshot, 8, None);
        assert!(worker.publish().unwrap());
        if !forward_completion_reused {
            let _ = worker.scheduler.take_reused();
        }
        worker.service_store().unwrap();

        let _evictor = capture_store_prompt(&fixture, &mut worker, &sender, 4, 1, 9);
        assert!(worker.publish().unwrap());
        settle(&mut worker);
        assert!(prompt_hit(&mut worker, 4));
        (prompt_hit(&mut worker, 3), prompt_hit(&mut worker, 2))
    }
    assert_eq!(run_interleaved(false), (false, true));
    assert_eq!(run_interleaved(true), (true, false));
}

#[test]
fn completion_reuse_follows_copy_settlement_and_precedes_store_submission() {
    use flare_selene::{History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, Result as StoreResult, StoreEvent, StoreOutcome, StoreStats, memory::MemoryStore};
    struct OrderStore(MemoryStore, mpsc::Sender<(&'static str, PrefixKey)>);
    impl HostStore for OrderStore {
        fn lookup(&mut self, h: &dyn History, r: u64, b: u64) -> Option<HostHit> { self.0.lookup(h, r, b) }
        fn can_fetch(&self, h: &HostHit) -> bool { self.0.can_fetch(h) }
        fn fetch(&mut self, h: HostHit, t: InboundTicket) -> StoreResult<()> { self.0.fetch(h, t) }
        fn stats(&self) -> StoreStats { self.0.stats() }
        fn close(&mut self) -> StoreResult<()> { self.0.close() }
        fn reused(&mut self, k: PrefixKey) { self.1.send(("reuse", k)).unwrap(); self.0.reused(k); }
        fn store(&mut self, p: &PublishedCheckpoint) -> StoreResult<StoreOutcome> {
            self.1.send(("store", p.key)).unwrap(); self.0.store(p)
        }
        fn poll(&mut self, events: &mut Vec<StoreEvent>) -> StoreResult<()> {
            self.0.poll(events)?;
            for event in events {
                if let StoreEvent::Stored { key, result: Ok(_), .. } = event { self.1.send(("settled", *key)).unwrap(); }
            }
            Ok(())
        }
    }
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (log, calls) = mpsc::channel();
    let mut worker = prompt_capture_worker(&fixture, receiver);
    worker.attach_store(Some(Box::new(OrderStore(two_prompt_store(fixture.config.identity), log))));
    let _first = capture_store_prompt(&fixture, &mut worker, &sender, 3, 1, 1);
    assert!(worker.service_store().unwrap());
    let (submitted, first) = calls.try_recv().unwrap();
    assert_eq!(submitted, "store");
    assert!(worker.publish().unwrap());
    let _second = capture_store_prompt(&fixture, &mut worker, &sender, 4, 1, 4);
    assert!(worker.service_store().unwrap());
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&[4; 64], &[]).unwrap();
    assert_eq!(calls.try_iter().collect::<Vec<_>>(), [("settled", first), ("reuse", first), ("store", history.key_at(64).unwrap())]);
    assert!(worker.service_store().unwrap());
}

#[test]
fn host_hit_holds_the_request_inbound_until_the_restore_completes() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let expected_key = hit.key;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let live = worker.scheduler.request(handle).unwrap();
    assert_eq!(
        (
            live.phase,
            live.consumed_tokens,
            live.reused_prompt_tokens()
        ),
        (RequestPhase::Inbound, 70, 70)
    );
    assert!(worker.plan().unwrap().0.is_none());
    assert_eq!(worker.scheduler.stats().inbound_waiting, 1);
    assert_eq!(
        (
            worker.scheduler.stats().host_lookups,
            worker.scheduler.stats().host_hits
        ),
        (1, 0)
    );
    let (hit, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
    assert_eq!((ticket.key, ticket.pages.len()), (hit.key, 1));
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: ticket.key,
            result: Ok(1 << 20),
        });
    assert!(worker.service_store().unwrap());
    let stats = worker.scheduler.stats();
    assert_eq!((stats.host_hits, stats.host_reused_tokens), (1, 70));
    let live = worker.scheduler.request(handle).unwrap();
    assert_eq!(
        (live.phase, live.pages().count()),
        (RequestPhase::Restore, 1)
    );
    let restored = live.prefix().unwrap();
    // Polling the restore publishes it without an eager copy-out.
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    let publication = fake_store(&mut worker).stored[0].clone();
    assert_eq!(
        (
            publication.id,
            publication.chain_pages.len(),
            publication.tail_pages
        ),
        (restored, 1, 1)
    );
    assert_eq!(publication.key, expected_key);
    assert_eq!(pins(&worker, restored), 1);
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    advance(&mut worker, GraphKind::Restore, 1, None);
    advance(&mut worker, GraphKind::Resume, 2, Some(1));
    assert_eq!(
        worker.scheduler.request(handle).unwrap().phase,
        RequestPhase::Decode
    );
    assert_eq!(fixture.metrics.snapshot(false).prefill_tokens, 0);
}

#[test]
fn host_hit_recomputes_when_snapshot_backing_would_prevent_admission() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker
        .scheduler
        .share_snapshot_pages(&vec![0..16; 16])
        .unwrap();
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    assert_eq!(
        worker.scheduler.request(handle).unwrap().phase,
        RequestPhase::Initialize
    );
    assert_eq!(worker.scheduler.free_page_count(), 14);
    assert_eq!(worker.scheduler.free_snapshot_count(), 16);
    assert!(fake_store(&mut worker).fetched.is_empty());
}

#[test]
fn host_hit_waits_for_snapshot_backing_held_by_a_running_request() {
    for pooled in [false, true] {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
        // Every snapshot row aliases pages reserved by the running request.
        worker
            .scheduler
            .share_snapshot_pages(&vec![0..2; 16])
            .unwrap();
        let (running, running_generation) = fixture.incoming(vec![7; 70], 4);
        sender.send(WorkerMessage::Text(vec![running])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let (req0, _g0, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
        let (req1, _g1) = fixture.incoming(vec![0; 70], 4);
        let mut store = FakeStore::new(Some(hit));
        store.pooled = pooled;
        worker.attach_store(Some(Box::new(store)));
        // Two independent client requests arriving concurrently for the same host-cached prefix.
        sender.send(WorkerMessage::Text(vec![req0])).unwrap();
        sender.send(WorkerMessage::Text(vec![req1])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.pending.len(), 2);
        assert_eq!(worker.scheduler.stats().host_lookups, 0);
        assert!(fake_store(&mut worker).fetched.is_empty());
        for incoming in &worker.pending {
            assert!(incoming.restore_wait.started.is_some());
            assert_eq!(incoming.pool_plan.is_some(), pooled);
        }
        let attempts = fake_store(&mut worker).tickets_seen.len();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
        assert_eq!(fake_store(&mut worker).tickets_seen.len(), attempts);

        running_generation.cancelled.store(true, Ordering::Release);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(worker.pending.is_empty());
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            assert_eq!(
                (
                    live.phase,
                    live.consumed_tokens,
                    live.reused_prompt_tokens()
                ),
                (RequestPhase::Inbound, 70, 70)
            );
            assert!(active.incoming.restore_wait.started.is_none());
        }
        assert_eq!(worker.scheduler.stats().host_lookups, 2);
        assert_eq!(worker.scheduler.stats().inbound_waiting, 2);
        let store = fake_store(&mut worker);
        assert_eq!(store.fetched.len(), 1);
        assert!(store.tickets_seen.iter().all(|seen| *seen == pooled));
        assert_eq!(store.begun.len(), if pooled { 2 } else { 0 });
    }
}

#[test]
fn host_restore_wait_expires_without_a_resource_change() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    worker
        .scheduler
        .share_snapshot_pages(&vec![0..2; 16])
        .unwrap();
    let (running, _running_generation) = fixture.incoming(vec![7; 70], 4);
    sender.send(WorkerMessage::Text(vec![running])).unwrap();
    let _ = worker.admit().unwrap();
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 1);
    let expired = std::time::Instant::now() - std::time::Duration::from_secs(60);
    worker.pending[0].restore_wait.started = Some(expired);
    worker.pending[0].restore_wait.retry_at = Some(expired);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    let active = worker.active[1].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active.request).unwrap().phase,
        RequestPhase::Initialize
    );
    assert!(matches!(
        active.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CapacityRejected)
    ));
    assert!(fake_store(&mut worker).fetched.is_empty());
}

#[test]
fn host_restore_waits_for_free_inbound_slot_and_restores() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (first, _g0, hit0) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let (second, _g1, hit1) = incoming_with_hit(&fixture, vec![1; 70], 4, 70);
    let (unrelated, _g2) = fixture.incoming(vec![2; 70], 4);
    let mut store = FakeStore::new(Some(hit0.clone()));
    store.max_inbound = Some(1);
    worker.attach_store(Some(Box::new(store)));

    // First request fills the single inbound restore slot.
    sender.send(WorkerMessage::Text(vec![first])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    fake_store(&mut worker).inbound_in_flight = 1;
    fake_store(&mut worker).hit = Some(hit1.clone());

    // Second request sees the busy store, defers without blocking unrelated work,
    // and does not consume a lookup count or scheduler slot while waiting.
    sender.send(WorkerMessage::Text(vec![second, unrelated])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].restore_wait.started.is_some());
    assert!(worker.pending[0].restore_wait.retry_at.is_some());
    // Lookup count reflects `first` (Admitted) + `unrelated` (NoMatch), not the deferred `second`.
    assert_eq!(worker.scheduler.stats().host_lookups, 2);
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    assert!(worker.active.iter().flatten().any(|a| a.incoming.prompt.tokens == vec![2; 70]));

    // Completing the first inbound restore frees the slot and wakes the waiting request.
    {
        let store = fake_store(&mut worker);
        store.inbound_in_flight = 0;
        store.events.push_back(flare_selene::StoreEvent::Fetched {
            key: hit0.key,
            result: Ok(hit0.bytes),
        });
    }
    worker.service_store().unwrap();
    assert!(worker.pending[0].blocked.is_none());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(fake_store(&mut worker).fetched.len(), 2);
    assert_eq!(fake_store(&mut worker).fetched[1].0.key, hit1.key);
    assert_eq!(worker.scheduler.stats().host_lookups, 3);
    let restored = worker
        .active
        .iter()
        .flatten()
        .find(|a| a.incoming.prompt.tokens == vec![1; 70])
        .unwrap();
    assert_eq!(
        worker.scheduler.request(restored.request).unwrap().phase,
        RequestPhase::Inbound
    );
    assert!(matches!(
        restored.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::Admitted)
    ));
}

#[test]
fn host_restore_inbound_slot_wait_expires_to_enqueue_rejected() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let mut store = FakeStore::new(Some(hit));
    store.max_inbound = Some(1);
    store.inbound_in_flight = 1;
    worker.attach_store(Some(Box::new(store)));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.scheduler.stats().host_lookups, 0);

    let expired = std::time::Instant::now() - std::time::Duration::from_secs(60);
    worker.pending[0].restore_wait.started = Some(expired);
    worker.pending[0].restore_wait.retry_at = Some(expired);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    let active = worker.active[0].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active.request).unwrap().phase,
        RequestPhase::Initialize
    );
    assert!(matches!(
        active.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::EnqueueRejected)
    ));
    assert_eq!(worker.scheduler.stats().host_lookups, 1);
    assert!(fake_store(&mut worker).fetched.is_empty());
}

#[test]
fn host_restore_does_not_wait_when_store_is_busy_with_zero_in_flight() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let mut store = FakeStore::new(Some(hit));
    store.max_inbound = Some(0);
    store.inbound_in_flight = 0;
    worker.attach_store(Some(Box::new(store)));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    let active = worker.active[0].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active.request).unwrap().phase,
        RequestPhase::Initialize
    );
    assert!(matches!(
        active.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::EnqueueRejected)
    ));
}

#[test]
fn host_restore_same_key_waiter_attaches_when_inbound_slots_full() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (first, _g0, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let (second, _g1) = fixture.incoming(vec![0; 70], 4);
    let mut store = FakeStore::new(Some(hit));
    store.max_inbound = Some(1);
    worker.attach_store(Some(Box::new(store)));
    sender.send(WorkerMessage::Text(vec![first])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    fake_store(&mut worker).inbound_in_flight = 1;

    // A second request for the same in-flight prefix attaches to the existing ticket
    // without needing another inbound fetch slot.
    sender.send(WorkerMessage::Text(vec![second])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    let waiter = worker.active[1].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(waiter.request).unwrap().phase,
        RequestPhase::Inbound
    );
    assert!(matches!(
        waiter.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::Admitted)
    ));
}

#[test]
fn host_restore_store_inbound_waiter_stays_blocked_across_gpu_steps_and_stores() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (first, _g0, hit0) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let (waiter, _g1, hit1) = incoming_with_hit(&fixture, vec![1; 70], 4, 70);
    let (runner, _g2) = fixture.incoming(vec![2; 70], 4);
    let mut store = FakeStore::new(Some(hit0.clone()));
    store.max_inbound = Some(1);
    worker.attach_store(Some(Box::new(store)));

    sender.send(WorkerMessage::Text(vec![first])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    fake_store(&mut worker).inbound_in_flight = 1;
    fake_store(&mut worker).hit = Some(hit1.clone());

    sender.send(WorkerMessage::Text(vec![waiter, runner])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::StoreInbound)
    ));
    let lookups_after_defer = fake_store(&mut worker).lookup_calls;
    let cost_samples = || -> u64 {
        fixture
            .metrics
            .render()
            .lines()
            .find_map(|line| {
                line.strip_prefix("flare_host_cache_missing_tokens_count ")
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .unwrap()
    };
    // Only `first` (Admitted) recorded a lookup cost sample; `waiter` deferred and `runner` missed.
    assert_eq!(cost_samples(), 1);

    // Advance GPU steps on the unrelated running request until it publishes a checkpoint:
    // `scheduler.completed()` increments must NOT wake or re-probe the store-inbound waiter.
    let completed_before = worker.scheduler.completed();
    let mut seq = 0u64;
    for _ in 0..8 {
        fake_store(&mut worker)
            .store_outcomes
            .push_back(flare_selene::StoreOutcome::Queued);
        let step = worker.plan().unwrap().0.expect("runner step must plan");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let token = matches!(step.kind, GraphKind::Decode | GraphKind::Resume).then_some(7);
        let frame = completion(&worker, &step, seq, token);
        worker.complete(step.kind, frame).unwrap();
        worker.service_store().unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
        if !fake_store(&mut worker).stored.is_empty() {
            break;
        }
    }
    assert!(worker.scheduler.completed() > completed_before);
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::StoreInbound)
    ));
    assert_eq!(fake_store(&mut worker).lookup_calls, lookups_after_defer);
    assert_eq!(cost_samples(), 1);

    // An unrelated StoreEvent::Stored unpin for a real copy-out checkpoint must NOT wake
    // the store-inbound waiter.
    let stored = fake_store(&mut worker)
        .stored
        .pop()
        .expect("runner must publish a checkpoint for copy-out");
    fake_store(&mut worker).events.push_back(flare_selene::StoreEvent::Stored {
        checkpoint: stored.id,
        key: stored.key,
        result: Ok(0),
    });
    worker.service_store().unwrap();
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::StoreInbound)
    ));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
    assert_eq!(fake_store(&mut worker).lookup_calls, lookups_after_defer);
    assert_eq!(cost_samples(), 1);

    // Completing the in-flight fetch wakes the store-inbound waiter, restores it, and records
    // its host_lookup_cost sample exactly once.
    {
        let store = fake_store(&mut worker);
        store.inbound_in_flight = 0;
        store.events.push_back(flare_selene::StoreEvent::Fetched {
            key: hit0.key,
            result: Ok(hit0.bytes),
        });
    }
    worker.service_store().unwrap();
    assert!(worker.pending[0].blocked.is_none());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(fake_store(&mut worker).fetched.len(), 2);
    assert_eq!(fake_store(&mut worker).fetched[1].0.key, hit1.key);
    assert_eq!(cost_samples(), 2);
}

#[test]
fn host_restore_wait_does_not_block_other_requests_or_cancellation() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    worker
        .scheduler
        .share_snapshot_pages(&vec![0..2; 16])
        .unwrap();
    let (running, _running_generation) = fixture.incoming(vec![7; 70], 4);
    sender.send(WorkerMessage::Text(vec![running])).unwrap();
    let _ = worker.admit().unwrap();
    let (waiting, waiting_generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let (unrelated, _unrelated_generation) = fixture.incoming(vec![1; 70], 4);
    let mut store = FakeStore::new(Some(hit));
    store.pooled = true;
    let withdrawn = store.withdrawn.clone();
    worker.attach_store(Some(Box::new(store)));
    sender.send(WorkerMessage::Text(vec![waiting, unrelated])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.scheduler.stats().active_requests, 2);
    assert_eq!(withdrawn.load(Ordering::Relaxed), 1);
    waiting_generation.cancelled.store(true, Ordering::Release);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(withdrawn.load(Ordering::Relaxed), 2);
    assert_eq!(worker.scheduler.stats().active_requests, 2);
    assert!(fake_store(&mut worker).fetched.is_empty());
}

#[test]
fn host_restore_wait_expires_once_when_recomputation_also_needs_capacity() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (running, _running_generation) = fixture.incoming(vec![7; 70], 4);
    sender.send(WorkerMessage::Text(vec![running])).unwrap();
    let _ = worker.admit().unwrap();
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    let expired = std::time::Instant::now() - std::time::Duration::from_secs(60);
    worker.pending[0].restore_wait.started = Some(expired);
    worker.pending[0].restore_wait.retry_at = Some(expired);
    let attempts = fake_store(&mut worker).tickets_seen.len();
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).tickets_seen.len(), attempts + 1);
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].restore_wait.retry_at.is_none());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
    assert_eq!(fake_store(&mut worker).tickets_seen.len(), attempts + 1);
}

#[test]
fn host_restore_waits_for_a_transfer_after_its_last_waiter_is_cancelled() {
    for success in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.limits.snapshots = 1;
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let (first, first_generation, first_hit) = incoming_with_hit(&fixture, vec![1; 70], 4, 70);
        worker.attach_store(Some(Box::new(FakeStore::new(Some(first_hit)))));
        set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
        sender.send(WorkerMessage::Text(vec![first])).unwrap();
        let _ = worker.admit().unwrap();
        let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
        first_generation.cancelled.store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.scheduler.stats().active_requests, 0);
        assert_eq!(worker.scheduler.free_snapshot_count(), 0);

        let (incoming, _generation, second_hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
        fake_store(&mut worker).hit = Some(second_hit);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.pending.len(), 1);
        assert_eq!(worker.scheduler.stats().active_requests, 0);
        fake_store(&mut worker)
            .events
            .push_back(flare_selene::StoreEvent::Fetched {
                key: ticket.key,
                result: if success {
                    Ok(1 << 20)
                } else {
                    Err("transfer failed".into())
                },
            });
        worker.service_store().unwrap();
        let _ = worker.admit().unwrap();
        assert!(worker.pending.is_empty());
        assert_eq!(worker.scheduler.stats().inbound_waiting, 1);
        assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    }
}

#[test]
fn host_restore_waits_for_a_copyout_pin_without_live_requests() {
    let mut fixture = Fixture::new();
    fixture.config.limits.snapshots = 1;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store
        .store_outcomes
        .push_back(flare_selene::StoreOutcome::Queued);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 1, 64);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 1);
    assert_eq!(worker.scheduler.stats().active_requests, 0);
    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    fake_store(&mut worker).hit = Some(hit);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 1);
    assert!(fake_store(&mut worker).fetched.is_empty());
    complete_store(&mut worker, id, true);
    worker.service_store().unwrap();
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert_eq!(worker.scheduler.stats().inbound_waiting, 1);
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
}

#[test]
fn failed_restores_readmit_the_request_without_the_host_store() {
    for reject_at_fetch in [false, true] {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(Some(hit));
        store.reject_fetch = reject_at_fetch;
        worker.attach_store(Some(Box::new(store)));
        let free_pages = worker.scheduler.free_page_count();
        let free_snapshots = worker.scheduler.free_snapshot_count();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        if !reject_at_fetch {
            let handle = worker.active[0].as_ref().unwrap().request;
            assert_eq!(
                worker.scheduler.request(handle).unwrap().phase,
                RequestPhase::Inbound
            );
            let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
            fake_store(&mut worker)
                .events
                .push_back(flare_selene::StoreEvent::Fetched {
                    key: ticket.key,
                    result: Err("transfer failed".into()),
                });
            assert!(worker.service_store().unwrap());
            assert!(worker.active[0].is_none());
            assert_eq!(worker.parked.len(), 1);
            assert!(!worker.parked[0].0.host_lookup);
            assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        }
        let handle = worker.active[0].as_ref().unwrap().request;
        let live = worker.scheduler.request(handle).unwrap();
        assert_eq!(
            (
                live.phase,
                live.consumed_tokens,
                live.reused_prompt_tokens()
            ),
            (RequestPhase::Initialize, 0, 0)
        );
        assert_eq!(fixture.metrics.admitted.load(Ordering::Relaxed), 1);
        assert_eq!(worker.scheduler.stats().inbound_waiting, 0);
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, None);
        advance(&mut worker, GraphKind::Prefill, 3, Some(1));
        assert_eq!(
            worker.scheduler.request(handle).unwrap().consumed_tokens,
            70
        );
        worker.retire(&[handle]).unwrap();
        worker
            .scheduler
            .release_after_shutdown(&Shutdown {
                drained: true,
                error: None,
            })
            .unwrap();
        assert_eq!(worker.scheduler.free_page_count(), free_pages);
        assert_eq!(worker.scheduler.free_snapshot_count(), free_snapshots);
    }
}

/// A worker over a pooled fake store whose scripted hit restores a 70-token prompt,
/// leaving a GPU-ready one-page checkpoint. Returns the sender that keeps the
/// worker's channel open, the request's handle, the checkpoint and its key.
fn worker_with_checkpoint(
    fixture: &Fixture,
    pooled: bool,
) -> (
    Worker<'_>,
    mpsc::Sender<WorkerMessage>,
    RequestHandle,
    crate::cache::CheckpointId,
    crate::cache::PrefixKey,
) {
    let (sender, receiver) = mpsc::channel();
    let (incoming, generation) = fixture.incoming(vec![0; 70], 4);
    std::mem::forget(generation);
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&incoming.prompt.tokens, &[]).unwrap();
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(Some(host_hit(&history, 70)));
    store.pooled = pooled;
    worker.attach_store(Some(Box::new(store)));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: ticket.key,
            result: Ok(1 << 20),
        });
    assert!(worker.service_store().unwrap());
    let id = worker.scheduler.request(handle).unwrap().prefix().unwrap();
    (worker, sender, handle, id, history.key_at(70).unwrap())
}

fn pins(worker: &Worker<'_>, id: crate::cache::CheckpointId) -> u64 {
    worker.scheduler.cache().checkpoint(id).unwrap().pin_count()
}

fn export_request(
    export: u64,
    key: crate::cache::PrefixKey,
    _generation: u64,
    begin_tokens: u64,
) -> flare_selene::StoreEvent {
    flare_selene::StoreEvent::ExportRequested {
        export: flare_selene::ExportId(export),
        key,
        begin_tokens,
        want_row: true,
        reserved_bytes: 1 << 20,
    }
}

fn export_ended(export: u64) -> flare_selene::StoreEvent {
    flare_selene::StoreEvent::ExportEnded {
        export: flare_selene::ExportId(export),
    }
}

#[test]
fn an_export_pins_its_checkpoint_until_it_ends_and_releases_once() {
    let fixture = Fixture::new();
    let (mut worker, _sender, _handle, id, key) = worker_with_checkpoint(&fixture, true);
    let base = pins(&worker, id);
    fake_store(&mut worker)
        .events
        .push_back(export_request(7, key, id.value(), 0));
    worker.service_store().unwrap();
    // The answer comes in the iteration of the request, after the pin.
    assert_eq!(pins(&worker, id), base + 1);
    let store = fake_store(&mut worker);
    assert!(store.refused.is_empty());
    let (export, chain) = store.exports.pop().unwrap();
    assert_eq!(export, flare_selene::ExportId(7));
    assert_eq!(chain.nodes.len(), 1);
    assert_eq!(chain.nodes[0].key, key);
    assert!(chain.row.is_some());
    assert_eq!(worker.exports.len(), 1);
    // A duplicate end for the same export finds nothing: one unpin.
    fake_store(&mut worker).events.push_back(export_ended(7));
    fake_store(&mut worker).events.push_back(export_ended(7));
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), base);
    assert!(worker.exports.is_empty());
}

#[test]
fn an_export_without_an_end_keeps_its_pin() {
    // A quarantined export never reports an end: its pin must outlive everything else.
    let fixture = Fixture::new();
    let (mut worker, _sender, handle, id, key) = worker_with_checkpoint(&fixture, true);
    let store = fake_store(&mut worker);
    store
        .events
        .push_back(export_request(1, key, id.value(), 0));
    worker.service_store().unwrap();
    worker.retire(&[handle]).unwrap();
    for _ in 0..3 {
        worker.service_store().unwrap();
    }
    // The request's pin is gone; the export's remains.
    assert_eq!(pins(&worker, id), 1);
    assert_eq!(worker.exports.len(), 1);
}

#[test]
fn exports_that_cannot_be_served_are_refused_without_a_pin() {
    use flare_selene::ExportRefusal::*;
    let fixture = Fixture::new();
    let (mut worker, _sender, _handle, id, key) = worker_with_checkpoint(&fixture, true);
    let base = pins(&worker, id);
    let mut other = crate::cache::PrefixHistory::new(fixture.config.identity);
    other.append(&[9; 70], &[]).unwrap();
    let store = fake_store(&mut worker);
    store
        .events
        .push_back(export_request(1, other.key_at(70).unwrap(), id.value(), 0));
    store
        .events
        .push_back(export_request(3, key, id.value(), 10_000));
    store
        .events
        .push_back(export_request(4, key, id.value(), 0));
    store
        .events
        .push_back(export_request(4, key, id.value(), 0));
    worker.service_store().unwrap();
    let store = fake_store(&mut worker);
    let refused: Vec<_> = store.refused.iter().map(|(e, r)| (e.0, *r)).collect();
    assert_eq!(
        refused,
        [
            (1, NotFound),
            (3, ChainGap),
            (4, Busy)
        ]
    );
    assert_eq!(store.exports.len(), 1);
    assert_eq!(pins(&worker, id), base + 1);
}

#[test]
fn a_store_that_rejects_a_pinned_export_gets_the_pin_back() {
    let fixture = Fixture::new();
    let (mut worker, _sender, _handle, id, key) = worker_with_checkpoint(&fixture, true);
    let base = pins(&worker, id);
    let store = fake_store(&mut worker);
    store.reject_export = true;
    store
        .events
        .push_back(export_request(1, key, id.value(), 0));
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), base);
    assert!(worker.exports.is_empty());
}

#[test]
fn an_export_is_refused_when_the_next_admission_would_no_longer_fit() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    fixture.config.limits.max_sequence_tokens = 192;
    let (mut worker, _sender, _handle, id, key) = worker_with_checkpoint(&fixture, true);
    let base = pins(&worker, id);
    // With nothing queued the export fits.
    fake_store(&mut worker)
        .events
        .push_back(export_request(1, key, id.value(), 0));
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), base + 1);
    fake_store(&mut worker).events.push_back(export_ended(1));
    worker.service_store().unwrap();
    // A queued three-page request would not fit, once the checkpoint's page is protected.
    let (queued, _generation) = fixture.incoming(vec![9; 150], 4);
    std::mem::forget(_generation);
    worker.pending.push_back(queued);
    fake_store(&mut worker)
        .events
        .push_back(export_request(2, key, id.value(), 0));
    worker.service_store().unwrap();
    assert_eq!(
        fake_store(&mut worker)
            .refused
            .last()
            .map(|(e, r)| (e.0, *r)),
        Some((2, flare_selene::ExportRefusal::NoHeadroom))
    );
    assert_eq!(pins(&worker, id), base);
}

#[test]
fn attached_stores_hear_of_evictions_whether_pooled_or_local() {
    for pooled in [true, false] {
        let mut fixture = Fixture::new();
        fixture.config.limits.pages = 3;
        fixture.config.limits.max_sequence_tokens = 192;
        let (mut worker, _sender, handle, _id, key) = worker_with_checkpoint(&fixture, pooled);
        worker.retire(&[handle]).unwrap();
        let publication = fake_store(&mut worker).stored[0].clone();
        let (queued, generation) = fixture.incoming(vec![9; 150], 4);
        std::mem::forget(generation);
        worker.pending.push_back(queued);
        let _ = worker.admit().unwrap();
        worker.service_store().unwrap();
        let evicted = &fake_store(&mut worker).evicted;
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].0, key);
        assert!(evicted[0].1.is_none());
        assert_eq!(publication.key, key);
    }
}

#[test]
fn a_pooled_lookup_starts_at_arrival_and_ends_at_admission() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    let withdrawn = store.withdrawn.clone();
    worker.attach_store(Some(Box::new(store)));
    // Five requests arrive for four slots; the fifth keeps waiting.
    let mut generations = Vec::new();
    let mut group = Vec::new();
    for fill in 0..5 {
        let (incoming, generation) = fixture.incoming(vec![fill; 70], 4);
        generations.push(generation);
        group.push(incoming);
    }
    sender.send(WorkerMessage::Text(group)).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun, [70; 5]);
    // Admission consulted the ticket and then released it.
    assert_eq!(fake_store(&mut worker).tickets_seen, [true; 4]);
    assert_eq!(withdrawn.load(Ordering::Relaxed), 4);
    assert!(
        worker
            .active
            .iter()
            .flatten()
            .all(|a| a.incoming.pool_lookup.is_none())
    );
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].pool_lookup.is_some());
    // Cancelling the waiting request withdraws its lookup with it.
    generations[4].cancelled.store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert_eq!(withdrawn.load(Ordering::Relaxed), 5);
}

#[test]
fn a_full_gpu_hit_starts_no_pool_lookup_or_admission_hold() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let checkpoint = unpinned_checkpoint(&mut worker, 0, 70);
    let key = worker.scheduler.publication(checkpoint).unwrap().key;
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    worker.attach_store(Some(Box::new(store)));
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    worker.enqueue(vec![incoming]);
    assert!(fake_store(&mut worker).begun.is_empty());
    assert!(worker.pending[0].pool_lookup.is_none());
    assert_eq!(worker.pending[0].pool_plan.as_ref().unwrap().history().token_count(), 70);
    let _ = worker.admit().unwrap();
    assert!(worker.active[0].is_some());
    assert!(fake_store(&mut worker).tickets_seen.is_empty());
    assert_eq!(fake_store(&mut worker).reused, [key]);
}

#[test]
fn a_refused_pool_lookup_retries_only_when_admission_is_eligible() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    worker.scheduler.share_snapshot_pages(&vec![0..2; 16]).unwrap();
    let (running, running_generation) = fixture.incoming(vec![7; 70], 4);
    worker.enqueue(vec![running]);
    let _ = worker.admit().unwrap();

    let (incoming, _generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    let mut store = FakeStore::new(Some(hit));
    store.pooled = true;
    store.refused_lookups = 2;
    worker.attach_store(Some(Box::new(store)));
    worker.enqueue(vec![incoming]);
    assert_eq!(fake_store(&mut worker).begun, [70]);

    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun, [70; 2]);
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].blocked.is_some());
    assert!(worker.pending[0].pool_lookup_started.is_none());
    assert!(matches!(
        worker.pending[0].pool_lookup.as_ref().unwrap().state(),
        flare_selene::pool::LookupState::None
    ));
    assert_eq!(worker.scheduler.stats().host_lookups, 0);

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
    assert_eq!(fake_store(&mut worker).begun, [70; 2]);
    assert_eq!(fake_store(&mut worker).tickets_seen.len(), 1);
    assert_eq!(worker.scheduler.stats().cache_lookups, 1);

    running_generation.cancelled.store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert_eq!(fake_store(&mut worker).begun, [70; 3]);
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    assert_eq!(worker.scheduler.stats().host_lookups, 1);
    assert_eq!(worker.scheduler.stats().cache_lookups, 2);
    assert_eq!(fixture.metrics.admitted.load(Ordering::Relaxed), 2);
    let active = worker.active.iter().flatten().next().unwrap();
    assert_eq!(
        worker.scheduler.request(active.request).unwrap().phase,
        RequestPhase::Inbound
    );
    drop(worker);
    assert!(fixture.metrics.render().contains(
        "flare_host_cache_lookup_outcomes_total{reason=\"admitted\"} 1\n"
    ));
}

#[test]
fn refused_pool_lookups_retry_only_for_selected_requests() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.refused_lookups = usize::MAX;
    worker.attach_store(Some(Box::new(store)));
    let mut generations = Vec::new();
    let mut group = Vec::new();
    for fill in 0..6 {
        let (incoming, generation) = fixture.incoming(vec![fill; 70], 4);
        generations.push(generation);
        group.push(incoming);
    }
    worker.enqueue(group);
    assert_eq!(fake_store(&mut worker).begun, [70; 6]);
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active.iter().flatten().count(), 4);
    assert_eq!(worker.pending.len(), 2);
    assert_eq!(fake_store(&mut worker).begun, [70; 10]);
    assert_eq!(fake_store(&mut worker).tickets_seen, [true; 4]);
}

// Retry on selection itself is covered by refused_pool_lookups_retry_only_for_selected_requests.
#[test]
fn a_first_pool_lookup_starts_while_blocked_and_retries_when_selected() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.refused_lookups = 1;
    worker.attach_store(Some(Box::new(store)));
    let (mut incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    incoming.prompt_score_end = 70;
    let stats = worker.scheduler.stats();
    incoming.blocked = Some(AdmissionBlock::Capacity((
        worker.scheduler.completed(),
        stats.free_pages,
        worker.scheduler.free_writable_page_count(),
        stats.free_snapshots,
        stats.free_slots,
        worker.scheduler.free_audio_slot_count(),
    )));
    worker.enqueue(vec![incoming]);
    assert!(fake_store(&mut worker).begun.is_empty());
    worker.pending[0].prompt_scored = 70;
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
    assert_eq!(fake_store(&mut worker).begun, [70]);
    assert!(worker.pending[0].blocked.is_some());
    assert!(worker.pending[0].pool_lookup_started.is_none());

    fake_store(&mut worker).pending_tickets = true;
    worker.pending[0].blocked = None;
    let mut incoming = worker.pending.pop_front().unwrap();
    begin_pool_lookup(
        &mut worker.scheduler,
        worker.store.as_mut().unwrap().as_mut(),
        &mut incoming,
    );
    incoming.pool_lookup_started =
        Some(std::time::Instant::now() + std::time::Duration::from_secs(60));
    worker.pending.push_back(incoming);
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun, [70; 2]);
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
    assert_eq!(fake_store(&mut worker).begun, [70; 2]);
    worker.pending[0].pool_lookup.as_ref().unwrap().set_state(
        flare_selene::pool::LookupState::Ready(Arc::new(flare_selene::pool::Answer {
            candidates: vec![],
        })),
    );
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun, [70; 2]);
    assert!(worker.pending.is_empty());
    assert!(worker.active[0].is_some());
}

#[test]
fn gpu_residency_is_rechecked_using_the_queued_history() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.refused_lookups = 1;
    worker.attach_store(Some(Box::new(store)));
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    worker.enqueue(vec![incoming]);
    assert_eq!(worker.pending[0].pool_plan.as_ref().unwrap().resident_tokens(), 0);
    let checkpoint = unpinned_checkpoint(&mut worker, 0, 70);
    let _ = worker.admit().unwrap();
    let handle = worker.active[0].as_ref().unwrap().request;
    assert_eq!(worker.scheduler.request(handle).unwrap().prefix(), Some(checkpoint));
    assert_eq!(fake_store(&mut worker).begun, [70]);
    assert!(fake_store(&mut worker).tickets_seen.is_empty());
}

#[test]
fn pooled_lookup_passes_resident_tokens_and_bounds_stale_ticket_reissues() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    fixture.config.limits.max_sequence_tokens = 256;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let parent = unpinned_checkpoint(&mut worker, 0, 64);
    let _leaf = unpinned_checkpoint(&mut worker, 0, 128);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    worker.attach_store(Some(Box::new(store)));

    // Enqueue a prompt extending the 128-token GPU prefix; arrival lookup receives resident=128.
    let (incoming, _generation) = fixture.incoming(vec![0; 192], 4);
    worker.enqueue(vec![incoming]);
    assert_eq!(fake_store(&mut worker).begun_residents, [128]);
    assert_eq!(
        worker.pending[0].pool_lookup.as_ref().unwrap().resident(),
        128
    );
    assert!(!worker.pending[0].pool_lookup_reissued);

    // Pin the 64-token parent while admitting a 3-page evictor on a 4-page cache so only
    // the 128-token leaf is evicted, leaving resident=64.
    worker.scheduler.pin_checkpoint(parent).unwrap();
    evict_with_prompt(&mut worker, vec![9; 150]);
    worker.scheduler.unpin_checkpoint(parent).unwrap();

    // First shrink (128 -> 64): begin_pool_lookup reissues once with resident=64.
    let mut queued = worker.pending.pop_front().unwrap();
    begin_pool_lookup(
        &mut worker.scheduler,
        worker.store.as_mut().unwrap().as_mut(),
        &mut queued,
    );
    assert!(queued.pool_lookup_reissued);
    assert_eq!(fake_store(&mut worker).begun_residents, [128, 64]);
    assert_eq!(queued.pool_lookup.as_ref().unwrap().resident(), 64);
    assert_eq!(queued.pool_plan.as_ref().unwrap().resident_tokens(), 64);

    // Second shrink (64 -> 0): evict the remaining 64-token parent with a 4-page request.
    evict_with_prompt(&mut worker, vec![8; 200]);

    // Re-admission must NOT reissue a second time: it drops the stale ticket and proceeds
    // immediately via local lookup.
    worker.pending.push_front(queued);
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun_residents, [128, 64]);
    assert_eq!(fake_store(&mut worker).tickets_seen, [false]);
    assert!(worker.pending.is_empty());
    assert!(worker.active.iter().flatten().count() == 1);
}

#[test]
fn stale_pending_ticket_is_dropped_before_replacement_lookup_in_full_registry() {
    use flare_selene::pool::{Answer, LookupState};

    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    fixture.config.limits.max_sequence_tokens = 256;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let parent = unpinned_checkpoint(&mut worker, 0, 64);
    let _leaf = unpinned_checkpoint(&mut worker, 0, 128);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    store.max_lookups = Some(1);
    let active_lookups = store.active_lookups.clone();
    let withdrawn = store.withdrawn.clone();
    worker.attach_store(Some(Box::new(store)));

    // Enqueue with resident=128; this fills the 1-slot lookup registry with a Pending ticket.
    let (incoming, _generation) = fixture.incoming(vec![0; 192], 4);
    worker.enqueue(vec![incoming]);
    assert_eq!(fake_store(&mut worker).begun_residents, [128]);
    assert_eq!(active_lookups.load(Ordering::Relaxed), 1);
    assert!(matches!(
        worker.pending[0].pool_lookup.as_ref().unwrap().state(),
        LookupState::Pending
    ));

    // Expire the lookup grace window and shrink GPU residency from 128 -> 64.
    worker.pending[0].pool_lookup_started =
        Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
    worker.scheduler.pin_checkpoint(parent).unwrap();
    evict_with_prompt(&mut worker, vec![9; 150]);
    worker.scheduler.unpin_checkpoint(parent).unwrap();

    // admit() must drop/cancel the stale pending ticket BEFORE calling begin_lookup(64)
    // so the 1-slot registry accepts the replacement instead of returning LookupState::None.
    let _ = worker.admit().unwrap();
    assert_eq!(withdrawn.load(Ordering::Relaxed), 1);
    assert_eq!(active_lookups.load(Ordering::Relaxed), 1);
    assert_eq!(fake_store(&mut worker).begun_residents, [128, 64]);
    assert_eq!(worker.pending.len(), 1);
    {
        let ticket = worker.pending[0].pool_lookup.as_ref().unwrap();
        assert_eq!(ticket.resident(), 64);
        assert!(
            matches!(ticket.state(), LookupState::Pending),
            "replacement lookup must not be refused by the stale ticket's slot"
        );
    }
    assert!(worker.pending[0].pool_lookup_reissued);
    assert!(fake_store(&mut worker).tickets_seen.is_empty());

    // Once the replacement answers, the request admits cleanly.
    worker.pending[0]
        .pool_lookup
        .as_ref()
        .unwrap()
        .set_state(LookupState::Ready(Arc::new(Answer {
            candidates: vec![],
        })));
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert_eq!(fake_store(&mut worker).tickets_seen, [true]);
}

#[test]
fn late_pool_replies_retry_all_capacity_blocked_requests() {
    use flare_selene::pool::{Answer, LookupState};
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    let (first, _first_generation) = fixture.incoming(vec![0; 70], 4);
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&first.prompt.tokens, &[]).unwrap();
    let hit = host_hit(&history, 70);
    let mut store = FakeStore::new(Some(hit.clone()));
    store.pooled = true;
    worker.attach_store(Some(Box::new(store)));
    worker.enqueue(vec![first]);
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    fake_store(&mut worker).hit = None;
    fake_store(&mut worker).pending_tickets = true;
    let (requests, _generations): (Vec<_>, Vec<_>) =
        (0..3).map(|_| fixture.incoming(vec![0; 70], 4)).unzip();
    // Enqueue three independent client requests arriving for the same prefix.
    for request in requests {
        worker.enqueue(vec![request]);
    }
    for incoming in &mut worker.pending {
        incoming.pool_lookup_started =
            Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
    }
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 3);
    let stats = worker.scheduler.stats();
    let resources = (
        worker.scheduler.completed(),
        stats.free_pages,
        worker.scheduler.free_writable_page_count(),
        stats.free_snapshots,
        stats.free_slots,
        worker.scheduler.free_audio_slot_count(),
    );
    for incoming in &worker.pending {
        assert_eq!(incoming.blocked, Some(AdmissionBlock::Capacity(resources)));
        incoming
            .pool_lookup
            .as_ref()
            .unwrap()
            .set_state(LookupState::Ready(Arc::new(Answer {
                candidates: vec![],
            })));
    }
    fake_store(&mut worker).hit = Some(hit);
    let attempts = fake_store(&mut worker).tickets_seen.len();
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).tickets_seen.len(), attempts + 3);
    assert_eq!(worker.pending.len(), 2);
    assert!(
        worker
            .pending
            .iter()
            .all(|incoming| incoming.pool_lookup_started.is_none())
    );
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
}

#[test]
fn a_local_store_builds_no_lookup_and_a_failed_restore_starts_none() {
    let fixture = Fixture::new();
    let (mut worker, _sender, _handle, _id, _key) = worker_with_checkpoint(&fixture, false);
    assert!(fake_store(&mut worker).begun.is_empty());
    assert_eq!(fake_store(&mut worker).tickets_seen, [false]);

    // A pooled request whose restore fails is readmitted without the store, and
    // without a new lookup.
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&incoming.prompt.tokens, &[]).unwrap();
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(Some(host_hit(&history, 70)));
    store.pooled = true;
    worker.attach_store(Some(Box::new(store)));
    let _ = worker.admit().unwrap();
    let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: ticket.key,
            result: Err("transfer failed".into()),
        });
    worker.service_store().unwrap();
    assert_eq!(worker.parked.len(), 1);
    assert!(worker.parked[0].0.pool_lookup.is_none());
    assert_eq!(fake_store(&mut worker).begun, [70]);
}

fn complete_pool_answer(worker: &mut Worker<'_>, slot: usize, key: crate::cache::PrefixKey) {
    use flare_selene::{
        levels::Level,
        plan,
        pool::{Answer, LookupState, PoolCandidate, SourceRef, Tier},
    };
    let answer = Answer {
        candidates: vec![PoolCandidate {
            plan: plan::Candidate {
                level: Level::HostNvme,
                source: plan::SourceId(1),
                key,
                begin_tokens: 0,
                skip_pages: 0,
                nodes: vec![plan::ChainNode {
                    key,
                    tail_pages: (key.consumed_tokens / 64) as usize,
                }],
            },
            source: SourceRef {
                instance: vec![1; 16],
                session_incarnation: 1,
            },
            tier: Tier::Nvme,
        }],
    };
    worker.active[slot]
        .as_ref()
        .unwrap()
        .incoming
        .pool_lookup
        .as_ref()
        .unwrap()
        .set_state(LookupState::Ready(Arc::new(answer)));
}

#[test]
fn a_late_pool_answer_retries_admission_only_before_prefill_and_after_drain() {
    use std::time::{Duration, Instant};
    for phase in 0..5 {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.pooled = true;
        store.pending_tickets = true;
        worker.attach_store(Some(Box::new(store)));
        let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
        worker.enqueue(vec![incoming]);
        let hit = host_hit(worker.pending[0].pool_plan.as_ref().unwrap().history(), 70);
        worker.pending[0].pool_lookup_started = Some(Instant::now() - Duration::from_secs(1));
        let _ = worker.admit().unwrap();
        let handle = worker.active[0].as_ref().unwrap().request;
        let mut in_flight = None;
        if phase > 0 {
            let step = planned(&mut worker, GraphKind::Init, 1);
            if phase == 1 {
                in_flight = Some(step);
            } else {
                worker
                    .complete(GraphKind::Init, completion(&worker, &step, 1, None))
                    .unwrap();
            }
        }
        if phase >= 3 {
            let step = planned(&mut worker, GraphKind::Prefill, 2);
            if phase == 3 {
                in_flight = Some(step);
            } else {
                worker
                    .complete(GraphKind::Prefill, completion(&worker, &step, 2, None))
                    .unwrap();
            }
        }
        complete_pool_answer(&mut worker, 0, hit.key);
        fake_store(&mut worker).hit = Some(hit);
        if let Some(step) = in_flight {
            assert!(
                !worker.retry_late_pool_answers().unwrap(),
                "in-flight slot stays owned"
            );
            assert_eq!(worker.active[0].as_ref().unwrap().request, handle);
            worker
                .complete(
                    step.kind,
                    completion(&worker, &step, if phase == 1 { 1 } else { 2 }, None),
                )
                .unwrap();
        }
        if phase < 3 {
            let (step, progress) = worker.plan().unwrap();
            assert!(step.is_none() && progress);
            assert!(worker.scheduler.request(handle).is_err());
            let _ = worker.admit().unwrap();
            let next = worker.active[0].as_ref().unwrap().request;
            assert_ne!(next, handle);
            assert_eq!(
                worker.scheduler.request(next).unwrap().phase,
                RequestPhase::Inbound
            );
            assert_eq!(fake_store(&mut worker).fetched.len(), 1);
            assert_eq!(fake_store(&mut worker).begun, [70]);
            assert_eq!(fixture.metrics.admitted.load(Ordering::Relaxed), 1);
            let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
            fake_store(&mut worker)
                .events
                .push_back(flare_selene::StoreEvent::Fetched {
                    key: ticket.key,
                    result: Ok(1 << 20),
                });
            worker.service_store().unwrap();
            let fence = if phase == 0 { 1 } else { 2 };
            advance(&mut worker, GraphKind::Restore, fence, None);
            advance(&mut worker, GraphKind::Resume, fence + 1, Some(1));
            assert_eq!(fixture.metrics.snapshot(false).prefill_tokens, 0);
        } else {
            assert!(!worker.retry_late_pool_answers().unwrap());
            assert_eq!(worker.active[0].as_ref().unwrap().request, handle);
            assert!(
                worker.active[0]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .pool_lookup
                    .is_none()
            );
            assert!(fake_store(&mut worker).fetched.is_empty());
        }
        drop(worker);
        let text = fixture.metrics.render();
        for (outcome, count) in [
            ("no_match", u64::from(phase >= 3)),
            ("admitted", u64::from(phase < 3)),
        ] {
            let line = format!("flare_host_cache_lookup_outcomes_total{{reason=\"{outcome}\"}} {count}\n");
            assert!(text.contains(&line), "missing {line}");
        }
    }
}

#[test]
fn an_idle_worker_holds_a_pending_pool_lookup_until_answer_or_deadline() {
    use flare_selene::pool::{Answer, LookupState};
    use std::time::{Duration, Instant};

    for answer in [
        Some(LookupState::Ready(Arc::new(Answer {
            candidates: vec![],
        }))),
        Some(LookupState::None),
        None,
    ] {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.pooled = true;
        store.pending_tickets = true;
        let withdrawn = store.withdrawn.clone();
        worker.attach_store(Some(Box::new(store)));
        worker.enqueue(vec![incoming]);
        // Hold the observation fixed even if the test thread is descheduled.
        let started = Instant::now() + Duration::from_secs(60);
        worker.pending[0].pool_lookup_started = Some(started);
        let grace = worker.pending[0].pool_lookup.as_ref().unwrap().grace();
        assert_eq!(grace, Duration::from_millis(2));
        assert!(worker.pending[0].awaits_pool(started + grace - Duration::from_nanos(1)));
        assert!(!worker.pending[0].awaits_pool(started + grace));
        let _ = worker.admit().unwrap();
        assert!(worker.active.iter().all(Option::is_none));
        assert_eq!(worker.pending.len(), 1);
        assert_eq!(worker.idle_wait(), Duration::from_micros(100));
        assert_eq!(withdrawn.load(Ordering::Relaxed), 0);

        let pending = answer.is_none();
        let retry = matches!(&answer, Some(LookupState::None));
        if retry {
            fake_store(&mut worker).pending_tickets = false;
        }
        if let Some(answer) = answer {
            worker.pending[0]
                .pool_lookup
                .as_ref()
                .unwrap()
                .set_state(answer);
        } else {
            worker.pending[0].pool_lookup_started = Some(Instant::now() - grace);
        }
        let _ = worker.admit().unwrap();
        assert!(worker.active[0].is_some());
        assert!(worker.pending.is_empty());
        assert_eq!(worker.idle_wait(), Duration::from_millis(2));
        assert_eq!(withdrawn.load(Ordering::Relaxed), usize::from(!pending) + usize::from(retry));
        assert_eq!(fake_store(&mut worker).begun.len(), 1 + usize::from(retry));
        if pending {
            assert!(worker.active[0].as_ref().unwrap().incoming.pool_lookup.is_some());
            advance(&mut worker, GraphKind::Init, 1, None);
            let step = planned(&mut worker, GraphKind::Prefill, 2);
            let _ = worker.plan().unwrap();
            assert_eq!(withdrawn.load(Ordering::Relaxed), 1);
            assert!(worker.active[0].as_ref().unwrap().incoming.pool_lookup.is_none());
            worker
                .complete(GraphKind::Prefill, completion(&worker, &step, 2, None))
                .unwrap();
        }
    }
}

#[test]
fn requeued_request_reports_queue_time_through_its_readmission() {
    use std::time::{Duration, Instant};
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    worker.attach_store(Some(Box::new(store)));
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    worker.enqueue(vec![incoming]);
    let hit = host_hit(worker.pending[0].pool_plan.as_ref().unwrap().history(), 70);
    worker.pending[0].pool_lookup_started = Some(Instant::now() - Duration::from_secs(1));
    let _ = worker.admit().unwrap();

    // The discarded Init step stamps the first scheduled instant for a request
    // that generates no token; the late host answer then requeues it.
    advance(&mut worker, GraphKind::Init, 1, None);
    let discarded = worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .record
        .times
        .first_scheduled_ns
        .expect("a scheduled step stamps the first scheduled instant");
    complete_pool_answer(&mut worker, 0, hit.key);
    fake_store(&mut worker).hit = Some(hit);
    let (step, progress) = worker.plan().unwrap();
    assert!(step.is_none() && progress);
    assert_eq!(
        worker.parked.front().unwrap().0.record.times.first_scheduled_ns,
        None,
        "requeueing clears the discarded step's scheduled instant"
    );

    // Readmission waits for the host restore; the Restore step that consumes it
    // stamps a new first scheduled instant, so the wait is queue time.
    let _ = worker.admit().unwrap();
    let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: ticket.key,
            result: Ok(1 << 20),
        });
    worker.service_store().unwrap();
    std::thread::sleep(Duration::from_millis(1));
    advance(&mut worker, GraphKind::Restore, 2, None);
    let handle = worker.active[0].as_ref().unwrap().request;
    let restamped = worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .record
        .times
        .first_scheduled_ns
        .unwrap();
    assert!(restamped >= discarded + 1_000_000);

    advance(&mut worker, GraphKind::Resume, 3, Some(1));
    advance(&mut worker, GraphKind::Decode, 4, Some(2));
    let step = planned(&mut worker, GraphKind::Decode, 5);
    let mut frame = completion(&worker, &step, 5, Some(fixture.config.eos_token_ids[0]));
    frame.records[handle.slot as usize].status = 2;
    worker.complete(GraphKind::Decode, frame).unwrap();
    worker.publish().unwrap();
    assert!(worker.scheduler.request(handle).is_err());

    let text = fixture.metrics.render();
    for expected in [
        "\nflare_request_queue_seconds_count 1\n",
        "\nflare_request_prefill_seconds_count 1\n",
        "\nflare_request_inference_seconds_count 1\n",
    ] {
        assert!(text.contains(expected), "missing {expected}");
    }
    let queue: f64 = text
        .lines()
        .find_map(|line| line.strip_prefix("flare_request_queue_seconds_sum "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        queue >= 0.001,
        "queue time {queue}s must cover the wait after the discarded step"
    );
}

#[test]
fn a_pending_pool_lookup_does_not_hold_other_requests() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    worker.attach_store(Some(Box::new(store)));
    let (waiting, _waiting_generation) = fixture.incoming(vec![0; 70], 4);
    worker.enqueue(vec![waiting]);
    worker.pending[0].pool_lookup_started =
        Some(std::time::Instant::now() + std::time::Duration::from_secs(60));
    let (ready, _ready_generation) = fixture.incoming(vec![1; 70], 4);
    worker.enqueue(vec![ready]);
    worker.pending[1].pool_lookup.as_ref().unwrap().set_state(
        flare_selene::pool::LookupState::Ready(Arc::new(flare_selene::pool::Answer {
            candidates: vec![],
        })),
    );
    let _ = worker.admit().unwrap();
    assert!(worker.active[0].is_some());
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].pool_lookup.is_some());
}

#[test]
fn idle_wait_uses_short_interval_during_active_inbound_restore() {
    use std::time::Duration;

    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.idle_wait(), Duration::from_millis(2));

    let store = FakeStore::new(None);
    worker.attach_store(Some(Box::new(store)));
    assert_eq!(worker.idle_wait(), Duration::from_millis(2));

    // Background outbound writes alone keep the 2 ms idle interval.
    fake_store(&mut worker).outbound_in_flight = 2;
    assert_eq!(worker.idle_wait(), Duration::from_millis(2));

    // Active inbound restores use the 50 us handoff wait.
    fake_store(&mut worker).inbound_in_flight = 1;
    assert_eq!(worker.idle_wait(), Duration::from_micros(50));

    // Completing the restore returns to the 2 ms idle interval.
    fake_store(&mut worker).inbound_in_flight = 0;
    assert_eq!(worker.idle_wait(), Duration::from_millis(2));
}

fn group_runtime(
    fixture: &Fixture,
    capacity: usize,
) -> (ModelRuntime, mpsc::Receiver<WorkerMessage>) {
    let (sender, receiver) = mpsc::sync_channel(2);
    let (admin_tx, _admin_rx) = mpsc::sync_channel(4);
    (
        ModelRuntime {
            sender,
            admin_tx,
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            sleep_controller: Arc::new(Mutex::new(None)),
            sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            config: Arc::new(fixture.config.clone()),
            diffusion_catalog: None,
            event_capacity: 16,
            capacity: Arc::new(tokio::sync::Semaphore::new(capacity)),
            thread: Mutex::new(None),
            shutdown: Mutex::new(None),
            finished: Arc::new((Mutex::new(false), Condvar::new())),
            metrics: fixture.metrics.clone(),
            input_store: None,
        },
        receiver,
    )
}
#[test]
fn unread_responses_finish_and_release_model_resources_but_retain_admission_capacity() {
    for logprobs in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.prepared_sequence_tokens = 1024;
        fixture.config.limits.max_sequence_tokens = 1024;
        fixture.config.limits.pages = 64;
        fixture.config.max_top_logprobs = 20;
        let (runtime, receiver) = group_runtime(&fixture, 2);
        let prompt = |limit| Fixture::prompt_for(vec![0], limit, PromptData {
            positions: vec![[0; 3]], vision_token_indices: vec![-1], ..Default::default()
        });
        let mut slow_prompt = prompt(512);
        slow_prompt.logprobs = logprobs;
        slow_prompt.stop_sequences = vec![vec![2, 3]];
        let mut slow = runtime.generate_observed(slow_prompt, true).unwrap();
        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let mut tokens = vec![1; 512];
        tokens[511] = 2; // An unfinished stop prefix must flush before Finished.
        let mut sequence = 0;
        budget_pass(&mut worker, &mut sequence, &tokens);
        assert!(worker.active.iter().all(Option::is_none));
        assert!(worker.admissions.iter().all(Option::is_none));
        assert!(!slow.cancelled.load(Ordering::Acquire));
        assert_eq!(runtime.capacity.available_permits(), 1);

        // A completed response whose reader is paused cannot hold a model slot
        // or prevent another admitted request from producing its answer.
        let mut fast = runtime.generate(prompt(2)).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        budget_pass(&mut worker, &mut sequence, &[3, 1]);
        assert_eq!(budget_events(&mut fast).0, vec![3, 1]);
        assert!(runtime.generate(prompt(1)).is_err());
        drop(fast);
        assert_eq!(runtime.capacity.available_permits(), 1);

        let mut presented = Vec::new();
        let mut observed = Vec::new();
        let mut finished = false;
        while let Ok(event) = slow.events.try_recv() {
            assert!(!finished, "event after terminal completion");
            match event {
                GenerationEvent::Token(token) => presented.push(token),
                GenerationEvent::LogprobToken(value) => presented.push(value.token),
                GenerationEvent::ObservedToken { token, timestamp_ns: Some(_) } => observed.push(token),
                GenerationEvent::Finished { generated_tokens: 512, reason: "length", .. } => finished = true,
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(finished);
        assert_eq!(presented, tokens);
        assert_eq!(observed, tokens);
        assert_eq!(fixture.metrics.failed.load(Ordering::Relaxed), 0);
        drop(slow);
        assert_eq!(runtime.capacity.available_permits(), 2);
    }
}

#[test]
fn unread_response_keeps_its_budget_through_a_reasoning_continuation() {
    let mut fixture = Fixture::new();
    fixture.config.prepared_sequence_tokens = 256;
    fixture.config.limits.max_sequence_tokens = 256;
    let (runtime, receiver) = group_runtime(&fixture, 1);
    let mut prompt = Fixture::prompt_for(vec![0], 80, PromptData {
        positions: vec![[0; 3]], vision_token_indices: vec![-1], ..Default::default()
    });
    prompt.reasoning_cut = Some(budget_cut(4, 81));
    let mut generation = runtime.generate_observed(prompt, false).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let mut sequence = 0;
    budget_pass(&mut worker, &mut sequence, &[1; 80]);
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    budget_pass(&mut worker, &mut sequence, &[2; 80]);
    let (tokens, finished, _) = budget_events(&mut generation);
    assert_eq!(tokens, [vec![1; 80], vec![4], vec![2; 80]].concat());
    assert_eq!(finished, vec![(1, 161, "length")]);
    assert_eq!(fixture.metrics.failed.load(Ordering::Relaxed), 0);
    assert!(!generation.cancelled.load(Ordering::Acquire));
}

#[test]
fn full_runtime_queue_limits_count_admission_rejections() {
    let fixture = Fixture::new();
    let (runtime, _receiver) = group_runtime(&fixture, 3);
    let prompt = || {
        Fixture::prompt_for(
            vec![1, 2],
            4,
            PromptData {
                positions: vec![[0; 3], [1; 3]],
                vision_token_indices: vec![-1; 2],
                ..Default::default()
            },
        )
    };
    // The worker channel holds two groups; the third is refused at the channel and
    // releases its capacity, after which two choices exceed the one free permit.
    let held = (0..2)
        .map(|_| runtime.generate(prompt()).unwrap())
        .collect::<Vec<_>>();
    assert!(runtime.generate(prompt()).is_err());
    assert_eq!(runtime.capacity.available_permits(), 1);
    assert!(runtime.generate_many(vec![prompt(), prompt()]).is_err());
    let text = fixture.metrics.render();
    for line in [
        "flare_admission_rejections_total{reason=\"http_slots\"} 0",
        "flare_admission_rejections_total{reason=\"generation_capacity\"} 1",
        "flare_admission_rejections_total{reason=\"request_queue\"} 1",
    ] {
        assert!(text.lines().any(|value| value == line), "{line}");
    }
    drop(held);
}

#[test]
fn grouped_submission_validates_all_children_before_enqueue_and_releases_capacity() {
    let fixture = Fixture::new();
    let (runtime, receiver) = group_runtime(&fixture, 4);
    let prompt = || {
        Fixture::prompt_for(
            vec![1, 2],
            4,
            PromptData {
                positions: vec![[0; 3], [1; 3]],
                vision_token_indices: vec![-1; 2],
                ..Default::default()
            },
        )
    };
    let good = prompt();
    let mut bad = prompt();
    bad.tokens.clear();
    assert!(runtime.generate_many(vec![good, bad]).is_err());
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert_eq!(runtime.capacity.available_permits(), 4);
    let prompts = (0..3).map(|_| prompt()).collect();
    let generations = runtime.generate_many(prompts).unwrap();
    let group = receiver.try_recv().unwrap().into_text();
    assert_eq!(group.len(), 3);
    assert_eq!(runtime.capacity.available_permits(), 1);
    let prompts = (0..2).map(|_| prompt()).collect();
    assert!(runtime.generate_many(prompts).is_err());
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    drop(generations);
    assert!(group.iter().all(|r| r.cancelled.load(Ordering::Acquire)));
    drop(group);
    assert_eq!(runtime.capacity.available_permits(), 4);
}

fn exercise_text_preemption(
    metadata: crate::model::PreparedContract,
    data: impl Fn(usize) -> crate::model::PromptData,
    evict_checkpoint: bool,
    reasoning_cut: Option<ReasoningCut>,
) {
    let mut fixture = Fixture::new();
    fixture.config.contract = metadata;
    fixture.config.prepared_sequence_tokens = 4096;
    fixture.config.limits.max_sequence_tokens = 4096;
    fixture.config.limits.pages = 6;
    fixture.config.limits.max_active = 2;
    let page_tokens = crate::model::scheduler_capabilities(&fixture.config).page_tokens;
    let budget = (page_tokens * 4) as u32;
    let (sender, receiver) = mpsc::channel();
    let (mut first, mut first_generation) = fixture.incoming_for(vec![0; 60], budget, data(60));
    let (mut second, mut second_generation) = fixture.incoming_for(vec![2; 60], budget, data(60));
    first.prompt.message_boundaries = vec![32];
    second.prompt.message_boundaries = vec![32];
    first.prompt.reasoning_cut = reasoning_cut.clone();
    second.prompt.reasoning_cut = reasoning_cut.clone();
    sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
    let mut worker = fixture.worker_for(receiver);
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Snapshot { 10 } else { 1000 };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    worker
        .scheduler
        .configure_policy(crate::scheduler::PolicyConfig {
            checkpoint_extra_work_fraction: 1.0,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert_eq!(worker.scheduler.free_page_count(), 2);
    let mut sequence = 0;
    let mut emitted = [vec![], vec![]];
    while worker.parked.is_empty() {
        sequence += 1;
        assert!(sequence < (page_tokens * 8) as u64, "no request was parked");
        let step = worker
            .plan()
            .unwrap()
            .0
            .expect("page pressure must make progress");
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let sample = match step.kind {
            GraphKind::Decode | GraphKind::Resume => Some(1),
            GraphKind::Prefill => {
                let lane = &step.lanes[0];
                let live = worker.scheduler.request(lane.request).unwrap();
                (lane.start_position as usize + lane.tokens == live.prompt_tokens).then_some(1)
            }
            _ => None,
        };
        let mut frame = completion(&worker, &step, sequence, sample);
        frame.timing.gpu_ns[0] = Some(if step.kind == GraphKind::Snapshot { 10 } else { 1000 });
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
        for (index, generation) in [&mut first_generation, &mut second_generation]
            .into_iter()
            .enumerate()
        {
            let (tokens, finished, _) = budget_events(generation);
            assert!(finished.is_empty());
            emitted[index].extend(tokens);
        }
    }
    assert!(worker.scheduler.stats().preemptions > 0);
    assert!(worker.metrics.render().contains("\nflare_swapped_requests 1\n"));
    let (incoming, parked) = worker.parked.front_mut().unwrap();
    assert!(parked.carried.generated_tokens > 0);
    assert_eq!(incoming.record.preemptions, 1);
    worker.update_metrics();
    let text = worker.metrics.render();
    assert!(text.contains("\nflare_parked_requests 1\n"));
    assert!(text.contains("\nflare_pending_requests 0\n"));
    let (incoming, parked) = worker.parked.front_mut().unwrap();
    assert_eq!(
        incoming
            .prompt
            .reasoning_cut
            .as_ref()
            .map(|cut| (cut.close.as_slice(), cut.after)),
        reasoning_cut
            .as_ref()
            .map(|cut| (cut.close.as_slice(), cut.after))
    );
    assert_eq!(
        parked
            .reasoning
            .as_ref()
            .is_some_and(|parser| parser.reasoning_open()),
        reasoning_cut.as_ref().is_some_and(|cut| cut.close != [1])
    );
    let index = usize::from(incoming.prompt.tokens[0] == 2);
    let checkpoint_accounting = parked.checkpoint_accounting.clone();
    assert!(checkpoint_accounting.initial_prefill_ns.is_some());
    assert!(checkpoint_accounting.productive_decode_ns > 0);
    assert!(checkpoint_accounting.extra_spent_ns > 0);
    let history_len = incoming.prompt.tokens.len();
    assert_eq!(history_len, 60 + parked.carried.generated_tokens as usize);
    assert_eq!(
        incoming.prompt.max_new_tokens + parked.carried.generated_tokens,
        budget
    );
    crate::model::validate_prompt_data(
        &fixture.config,
        &incoming.prompt.tokens,
        &incoming.prompt.data,
    )
    .unwrap();
    let metadata = crate::model::prompt_metadata(&mut incoming.prompt.data);
    if let Some(positions) = metadata.positions {
        assert_eq!(positions.last(), Some(&[history_len as i64 - 1; 3]));
    }
    if let Some(indices) = metadata.vision_token_indices {
        assert_eq!(indices, &vec![-1; history_len]);
    }
    let running = worker.active.iter().flatten().map(|active| active.request).collect::<Vec<_>>();
    assert_eq!(running.len(), 1);
    worker.retire(&running).unwrap();
    if evict_checkpoint {
        let pressure = worker
            .scheduler
            .admit(RequestSpec {
                prompt: vec![3; page_tokens * 5],
                max_new_tokens: 1,
                growable_output: false,
                preserve_message_anchor: false,
                message_boundaries: vec![],
                conditioning: vec![],
                grammar_constrained: false,
                prompt_logprobs: false,
            })
            .unwrap();
        worker.scheduler.cancel(pressure).unwrap();
    }
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.parked.is_empty());
    assert!(worker.metrics.render().contains("\nflare_swapped_requests 0\n"));
    let resumed = worker.active.iter().flatten().next().unwrap().request;
    let live = worker.scheduler.request(resumed).unwrap();
    let resumed_accounting = live.checkpoint_accounting();
    assert_eq!(resumed_accounting.demand_epoch, checkpoint_accounting.demand_epoch);
    assert_eq!(resumed_accounting.initial_prefill_ns, checkpoint_accounting.initial_prefill_ns);
    assert_eq!(resumed_accounting.productive_decode_ns, checkpoint_accounting.productive_decode_ns);
    assert_eq!(resumed_accounting.extra_spent_ns, checkpoint_accounting.extra_spent_ns);
    if evict_checkpoint {
        assert!(live.consumed_tokens < history_len as u64 - 1);
    } else {
        assert_eq!(live.phase, RequestPhase::Restore);
        assert_eq!(live.consumed_tokens, history_len as u64 - 1);
    }
    let mut recomputed = false;
    let mut generated_once = false;
    for _ in 0..budget as usize + history_len / 64 + 40 {
        sequence += 1;
        let step = worker.plan().unwrap().0.unwrap();
        recomputed |= step.kind == GraphKind::Prefill
            && step.lanes[0].start_position < history_len as u64 - 1;
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let sample = match step.kind {
            GraphKind::Decode | GraphKind::Resume => Some(1),
            GraphKind::Prefill => {
                let lane = &step.lanes[0];
                (lane.start_position as usize + lane.tokens == history_len).then_some(1)
            }
            _ => None,
        };
        let frame = completion(&worker, &step, sequence, sample);
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
        if !generated_once && worker.scheduler.request(resumed).unwrap().generated_tokens > 0 {
            assert_eq!(recomputed, evict_checkpoint);
            assert!(
                worker.active[resumed.slot as usize]
                    .as_ref()
                    .unwrap()
                    .carried
                    .generated_tokens
                    > 0
            );
            if reasoning_cut.is_none() {
                return;
            }
            generated_once = true;
        }
        let generation = if index == 0 {
            &mut first_generation
        } else {
            &mut second_generation
        };
        let (tokens, finished, _) = budget_events(generation);
        assert!(finished.is_empty());
        emitted[index].extend(tokens);
        if worker.active.iter().all(Option::is_none) {
            let cut = reasoning_cut.as_ref().unwrap();
            let forced = cut.close != [1];
            let forced_tokens = if forced { cut.close.len() as u32 } else { 0 };
            let mut expected = vec![1; budget as usize];
            if forced {
                expected.extend_from_slice(&cut.close);
            }
            let _ = worker.admit().unwrap();
            budget_pass(
                &mut worker,
                &mut sequence,
                &vec![2; (cut.after - forced_tokens) as usize],
            );
            let (tokens, finished, _) = budget_events(generation);
            emitted[index].extend(tokens);
            expected.extend(vec![2; (cut.after - forced_tokens) as usize]);
            assert_eq!(emitted[index], expected);
            assert_eq!(finished, vec![(60, budget + cut.after, "length")]);
            assert!(worker.parked.is_empty());
            // The count taken at the park reaches the completed request's histogram.
            let text = worker.metrics.render();
            for expected in [
                "\nflare_request_preemptions_bucket{le=\"0\"} 0\n",
                "\nflare_request_preemptions_bucket{le=\"1\"} 1\n",
                "\nflare_request_preemptions_count 1\n",
                format!("\nflare_request_max_tokens_sum {}\n", budget + cut.after).as_str(),
            ] {
                assert!(text.contains(expected), "missing {expected}");
            }
            return;
        }
    }
    panic!("readmitted request did not generate output");
}

#[test]
fn text_preemption_restores_or_recomputes_every_attention_contract() {
    for page_tokens in [64, 128, 256] {
        for evict in [false, true] {
            let mut metadata = crate::model::testing::metadata();
            metadata.cache.page_tokens = page_tokens;
            exercise_text_preemption(
                metadata,
                |n| PromptData {
                    positions: (0..n).map(|p| [p as i64; 3]).collect(),
                    vision_token_indices: vec![-1; n],
                    ..Default::default()
                },
                evict,
                None,
            );
        }
    }
}

#[test]
fn reasoning_budget_survives_preemption_and_checkpoint_recomputation() {
    for evict in [false, true] {
        for close in [1, 4] {
            exercise_text_preemption(
                crate::model::testing::metadata(),
                |n| PromptData {
                    positions: (0..n).map(|p| [p as i64; 3]).collect(),
                    vision_token_indices: vec![-1; n],
                    ..Default::default()
                },
                evict,
                Some(budget_cut(close, 16)),
            );
        }
    }
}

#[test]
fn text_and_conditioned_admission_reserve_prompt_and_initial_output_pages() {
    let mut fixture = Fixture::new();
    fixture.config.prepared_sequence_tokens = 2048;
    fixture.config.limits.max_sequence_tokens = 2048;
    fixture.config.limits.pages = 4;
    let (sender, receiver) = mpsc::channel();
    let (first, _first_generation) = fixture.incoming(vec![0; 60], 1024);
    let (second, _second_generation) = fixture.incoming(vec![1; 60], 1024);
    let (third, mut third_generation) = fixture.incoming(vec![2; 60], 1024);
    sender.send(WorkerMessage::Text(vec![first, second, third])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert_eq!(worker.pending.len(), 1);
    assert!(third_generation.events.try_recv().is_err());
    let first = worker.active[0].as_ref().unwrap().request;
    worker.retire(&[first]).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(worker.active.iter().flatten().count(), 2);

    let (sender, receiver) = mpsc::channel();
    let (mut conditioned, mut generation) = fixture.incoming(vec![0; 60], 1024);
    conditioned.prompt.conditioning.push(ConditioningEvent {
        position: 0,
        identity: [3; 32],
    });
    sender.send(WorkerMessage::Text(vec![conditioned])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert_eq!(worker.scheduler.free_page_count(), 2);
    assert!(generation.events.try_recv().is_err());
    assert!(generation.admission.try_recv().unwrap().is_ok());
}

#[test]
fn prompt_reservations_wait_for_capacity_without_blocking_smaller_requests() {
    for page_tokens in [64, 128, 256] {
        let mut fixture = Fixture::new();
        fixture.config.contract.cache.page_tokens = page_tokens;
        fixture.config.prepared_sequence_tokens = 2048;
        fixture.config.limits.max_sequence_tokens = 2048;
        fixture.config.limits.pages = 4;
        let (sender, receiver) = mpsc::channel();
        let (first, mut first_generation) = fixture.incoming(vec![0; 60], 1024);
        let (mut waiting, mut waiting_generation) =
            fixture.incoming(vec![1; page_tokens * 2 - 1], (page_tokens * 2) as u32);
        waiting.prompt.conditioning.push(ConditioningEvent {
            position: 0,
            identity: [3; 32],
        });
        let (small, mut small_generation) = fixture.incoming(vec![2], 1);
        sender.send(WorkerMessage::Text(vec![first, waiting, small])).unwrap();
        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 2);
        assert_eq!(worker.pending.len(), 1);
        assert_eq!(worker.scheduler.free_page_count(), 1);
        assert!(first_generation.admission.try_recv().unwrap().is_ok());
        assert!(small_generation.admission.try_recv().unwrap().is_ok());
        assert!(matches!(
            waiting_generation.admission.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        assert!(waiting_generation.events.try_recv().is_err());
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(false));
        let first = worker.active[0].as_ref().unwrap().request;
        worker.retire(&[first]).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(worker.pending.is_empty());
        assert!(waiting_generation.admission.try_recv().unwrap().is_ok());
        assert_eq!(worker.scheduler.free_page_count(), 0);
        assert_eq!(worker.metrics.failed.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn cancelling_a_capacity_waiter_releases_it_without_admission() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (sender, receiver) = mpsc::channel();
    let (first, _first_generation) = fixture.incoming(vec![0; 60], 60);
    let (waiting, waiting_generation) = fixture.incoming(vec![1], 1);
    sender.send(WorkerMessage::Text(vec![first, waiting])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    drop(waiting_generation);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(worker.metrics.admitted.load(Ordering::Relaxed), 1);
    assert_eq!(worker.metrics.cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(worker.metrics.failed.load(Ordering::Relaxed), 0);
}

/// HTTP state over an idle model runtime whose requests arrive on `sender`.
fn http_state(
    sender: mpsc::SyncSender<WorkerMessage>,
    api_key: Option<String>,
) -> Arc<super::super::HttpState> {
    http_state_for(Fixture::new(), sender, api_key, &[])
}

fn http_state_for(
    fixture: Fixture,
    sender: mpsc::SyncSender<WorkerMessage>,
    api_key: Option<String>,
    served_names: &[String],
) -> Arc<super::super::HttpState> {
    http_state_for_manifest(fixture, None, sender, api_key, served_names)
}

fn http_state_for_manifest(
    mut fixture: Fixture,
    manifest: Option<crate::execution::ExecutionManifest>,
    sender: mpsc::SyncSender<WorkerMessage>,
    api_key: Option<String>,
    served_names: &[String],
) -> Arc<super::super::HttpState> {
    use super::super::HttpState;
    use tokio::sync::Semaphore;
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    fixture.config.sampling_defaults.top_k = -1;
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let (admin_tx, _admin_rx) = mpsc::sync_channel(4);
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(Some(Shutdown {
            drained: true,
            error: None,
        })),
        finished: Arc::new((Mutex::new(true), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    let response_model =
        super::super::models::response_name(model.config(), served_names).to_owned();
    let manifest = manifest.unwrap_or_else(|| crate::model::testing::manifest(model.config()));
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&model.config().contract, &manifest)
            .unwrap(),
    );
    Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: super::super::ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(1)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        max_body_bytes: 65536,
        frontend_capacity: 1,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key,
        videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        started: std::time::Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
    })
}

#[test]
fn server_snapshot_and_request_drain_preserve_pause_resume_state() {
    use super::super::{Server, HttpControl, IngressRejection};
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let server = Server {
        address: "127.0.0.1:0".parse().unwrap(),
        runtime: state.runtime.clone(),
        control: Mutex::new(HttpControl { stop: None, thread: None }),
        shutdown: Mutex::new(None),
        dashboard: Mutex::new(None),
        state: state.clone(),
        http_alive: Arc::new(AtomicBool::new(true)),
    };
    let admitted = super::super::acquire_ingress(&state.accepting, &state.ingress_slots)
        .unwrap_or_else(|_| panic!("admission failed"));
    let before = server.snapshot();
    assert!(before.ready);
    assert_eq!(before.ingress_active, 1);
    server.pause_admission();
    assert!(!server.snapshot().ready);
    assert!(!server.wait_for_requests(std::time::Duration::ZERO));
    assert!(matches!(super::super::acquire_ingress(&state.accepting, &state.ingress_slots), Err(IngressRejection::Paused)));
    drop(admitted);
    assert!(server.wait_for_requests(std::time::Duration::ZERO));
    server.resume_admission();
    let after = server.snapshot();
    assert!(after.ready);
    assert_eq!(after.ingress_active, 0);
    assert_eq!(after.session_id, before.session_id);
    assert!(after.sampled_at_ns >= before.sampled_at_ns);
}

#[tokio::test]
async fn images_generations_on_text_core_returns_unsupported_feature() {
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let ingress = Arc::new(
        state
            .ingress_slots
            .clone()
            .try_acquire_owned()
            .unwrap(),
    );
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            serde_json::json!({"prompt": "a cat"}).to_string(),
        ))
        .unwrap();
    let response = super::super::images::generate(
        axum::extract::State(state),
        axum::Extension(ingress),
        request,
    )
    .await;
    assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["error"]["code"], "unsupported_feature");
}

async fn http_generation(
    stream: bool,
    choices: usize,
) -> (
    tokio::task::JoinHandle<axum::response::Response>,
    Vec<Incoming>,
) {
    http_generation_request(
        "/v1/completions",
        serde_json::json!({
            "model": "qwen-worker-phases", "prompt": "a", "max_tokens": 2,
            "stream": stream, "n": choices,
        }),
    )
    .await
}

#[test]
fn http_worker_exit_or_panic_invalidates_readiness_while_model_stays_healthy() {
    use super::super::{HttpControl, HttpLifetime, Server};
    use std::time::{Duration, Instant};
    for panic in [false, true] {
        let (sender, _receiver) = mpsc::sync_channel(4);
        let state = http_state(sender, None);
        let alive = Arc::new(AtomicBool::new(false));
        let worker_alive = alive.clone();
        let (ready, ready_rx) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        let worker = thread::spawn(move || -> Result<()> {
            let _lifetime = HttpLifetime(worker_alive.clone());
            worker_alive.store(true, Ordering::Release);
            ready.send(()).unwrap();
            released.recv().unwrap();
            if panic { panic!("HTTP worker panicked after readiness"); }
            Ok(())
        });
        let server = Server {
            address: "127.0.0.1:0".parse().unwrap(), runtime: state.runtime.clone(),
            control: Mutex::new(HttpControl { stop: None, thread: Some(worker) }),
            shutdown: Mutex::new(None), dashboard: Mutex::new(None), state: state.clone(), http_alive: alive.clone(),
        };
        ready_rx.recv().unwrap();
        let before = server.snapshot();
        release.send(()).unwrap();
        let started = Instant::now();
        while alive.load(Ordering::Acquire) && started.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(1));
        }
        let after = server.snapshot();
        let model_healthy = state.runtime.healthy();
        let wait_healthy = server.wait(Duration::ZERO);
        let shutdown = server.close();
        assert!(before.ready);
        assert!(model_healthy);
        assert!(after.accepting);
        assert!(!after.healthy);
        assert!(!after.ready);
        assert!(!wait_healthy);
        assert_eq!(shutdown.error.is_some(), panic);
    }
}

#[test]
fn server_snapshot_does_not_wait_for_http_shutdown_join() {
    use super::super::{HttpControl, HttpLifetime, Server};
    use std::time::Duration;
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let alive = Arc::new(AtomicBool::new(true));
    let worker_alive = alive.clone();
    let (stop, stopped) = oneshot::channel();
    let (joining, joining_rx) = mpsc::sync_channel(1);
    let (release, released) = mpsc::sync_channel(1);
    let worker = thread::spawn(move || -> Result<()> {
        let _lifetime = HttpLifetime(worker_alive);
        let _ = stopped.blocking_recv();
        joining.send(()).unwrap();
        released.recv().unwrap();
        Ok(())
    });
    let server = Arc::new(Server {
        address: "127.0.0.1:0".parse().unwrap(), runtime: state.runtime.clone(),
        control: Mutex::new(HttpControl { stop: Some(stop), thread: Some(worker) }),
        shutdown: Mutex::new(None), dashboard: Mutex::new(None), state, http_alive: alive,
    });
    let closing = server.clone();
    let admitted = super::super::acquire_ingress(&server.state.accepting, &server.state.ingress_slots)
        .unwrap_or_else(|_| panic!("initial admission failed"));
    let inflight = server.state.ingress_slots.available_permits();
    let closer = thread::spawn(move || closing.close());
    joining_rx.recv().unwrap();
    let control_locked = server.control.try_lock().is_err();
    // The HTTP thread is held after receiving stop, with its lifetime flag and
    // model health still true. Resume must not reopen admission during this gap.
    server.resume_admission();
    let sampling = server.clone();
    let (sample, sampled) = mpsc::sync_channel(1);
    let sampler = thread::spawn(move || { sample.send(sampling.snapshot()).unwrap(); });
    let snapshot = sampled.recv_timeout(Duration::from_secs(1));
    // Always release the join before assertions so a failed check cannot strand a worker.
    release.send(()).unwrap();
    let shutdown = closer.join().unwrap();
    sampler.join().unwrap();
    assert!(control_locked);
    let snapshot = snapshot.expect("snapshot waited for HTTP thread join");
    assert!(!snapshot.ready);
    assert!(!snapshot.accepting);
    assert_eq!(server.state.ingress_slots.available_permits(), inflight);
    assert!(server.state.ingress_slots.is_closed());
    assert!(matches!(
        super::super::acquire_ingress(&server.state.accepting, &server.state.ingress_slots),
        Err(super::super::IngressRejection::Paused)
    ));
    drop(admitted);
    assert_eq!(server.state.ingress_slots.available_permits(), server.state.ingress_capacity);
    assert!(shutdown.drained);
    assert!(!server.healthy());
}

async fn http_generation_request(
    path: &str,
    body: serde_json::Value,
) -> (
    tokio::task::JoinHandle<axum::response::Response>,
    Vec<Incoming>,
) {
    let (response, incoming, _) = http_generation_request_observed(path, body, &[]).await;
    (response, incoming)
}

async fn http_generation_request_observed(
    path: &str,
    body: serde_json::Value,
    served_names: &[String],
) -> (
    tokio::task::JoinHandle<axum::response::Response>,
    Vec<Incoming>,
    Arc<super::super::HttpState>,
) {
    use super::super::http;
    use axum::{Extension, extract::State};
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(Fixture::new(), sender, None, served_names);
    let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
    let request = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = tokio::spawn(http::generate(State(state.clone()), Extension(ingress), request));
    let incoming = tokio::task::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .into_text()
    })
    .await
    .unwrap();
    (response, incoming, state)
}

#[tokio::test]
async fn first_response_http_stream_excludes_pretext_failures_and_unpolled_bodies() {
    for (emit_text, poll_body) in [(false, true), (true, false), (true, true)] {
        let (response, incoming, state) = http_generation_request_observed(
            "/v1/completions",
            serde_json::json!({"prompt":"a", "max_tokens":2, "stream":true}),
            &[],
        ).await;
        let response = response.await.unwrap();
        incoming[0].notify_admission(Ok(()));
        if emit_text { incoming[0].emit_token(1); }
        incoming[0].fail(Error::execution(ExecutionError::Worker, "fixture failure"));
        assert_eq!(state.first_response.snapshot().samples, 0);
        if poll_body {
            let body = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
            assert!(std::str::from_utf8(&body).unwrap().contains("fixture failure"));
        } else {
            drop(response);
        }
        let snapshot = state.first_response.snapshot();
        assert_eq!(snapshot.samples, u64::from(emit_text && poll_body));
        assert_eq!(snapshot.median_seconds.is_some(), emit_text && poll_body);
        // A failed response records no end-to-end observation in any case.
        assert!(state
            .runtime
            .metrics()
            .render()
            .contains("\nflare_request_e2e_seconds_count 0\n"));
    }
}

#[tokio::test]
async fn first_response_http_nonstream_records_only_when_completed_body_is_offered() {
    for poll_body in [false, true] {
        let (response, incoming, state) = http_generation_request_observed(
            "/v1/completions",
            serde_json::json!({"prompt":"a", "max_tokens":2, "stream":false}),
            &[],
        ).await;
        incoming[0].notify_admission(Ok(()));
        incoming[0].emit_token(1);
        incoming[0].emit(GenerationEvent::Finished {
            prompt_tokens: incoming[0].prompt.tokens.len(), generated_tokens: 1,
            reused_prompt_tokens: 0, reason: "length", stop_sequence: None,
            termination: crate::output::Termination::OutputLimit,
        });
        let response = response.await.unwrap();
        assert_eq!(state.first_response.snapshot().samples, 0);
        if poll_body {
            let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["choices"][0]["text"], "b");
        } else {
            drop(response);
        }
        assert_eq!(state.first_response.snapshot().samples, u64::from(poll_body));
        assert!(state
            .runtime
            .metrics()
            .render()
            .contains("\nflare_request_e2e_seconds_count 1\n"));
    }
}

#[tokio::test]
async fn unread_http_stream_preserves_all_tokens_and_its_terminal_event() {
    for fail in [false, true] {
        let request = serde_json::json!({
            "messages": [{"role": "user", "content": "a"}],
            "max_tokens": 100, "stream": true, "return_token_ids": true,
        });
        let (response, incoming) = http_generation_request("/v1/chat/completions", request).await;
        let response = response.await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        incoming[0].notify_admission(Ok(()));
        // An unpolled response body models socket backpressure without relying on
        // kernel send-buffer sizes or wall-clock delays to make the test fail.
        let expected = (0..100).map(|i| 1 + i % 3).collect::<Vec<_>>();
        for &token in &expected {
            incoming[0].observe_token(token, 0);
            incoming[0].emit_token(token);
        }
        if fail {
            incoming[0].fail(Error::execution(ExecutionError::Worker, "test worker failure"));
        } else {
            incoming[0].emit(GenerationEvent::Finished {
                prompt_tokens: incoming[0].prompt.tokens.len(), generated_tokens: 100,
                reused_prompt_tokens: 0, reason: "length", stop_sequence: None,
                termination: crate::output::Termination::OutputLimit,
            });
        }
        assert!(!incoming[0].cancelled.load(Ordering::Acquire));
        drop(incoming);
        let bytes = axum::body::to_bytes(response.into_body(), 131072).await.unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        let events = body.lines().filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        let observed = events.iter().filter_map(|event| event["choices"][0]["token_ids"].as_array())
            .flatten().map(|token| token.as_u64().unwrap() as u32).collect::<Vec<_>>();
        assert_eq!(observed, expected);
        let text = events.iter().filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect::<String>();
        assert_eq!(text, "bcd".repeat(33) + "b");
        if fail {
            assert_eq!(events.last().unwrap()["error"]["message"], "test worker failure");
            assert!(!body.contains("[DONE]"));
        } else {
            assert_eq!(events.last().unwrap()["choices"][0]["finish_reason"], "length");
            assert!(body.ends_with("data: [DONE]\n\n"));
        }
    }
}

#[tokio::test]
async fn disabled_parallel_calls_complete_http_and_stop_decoding() {
    use axum::{Extension, extract::State};
    use crate::model::contract::{ToolParser, ToolParserKind};
    use serde_json::{Value, json};
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        for stream in [false, true] {
            let mut fixture = Fixture::reasoning();
            fixture.config.contract.frontend.tools = Some(ToolParser {
                kind: ToolParserKind::QwenCoder, wrapping_newlines: 0, tag_separator: String::new(),
                open: String::new(),
                close: String::new(),
                args_marker: String::new(),
                call_id_marker: String::new(),
            });
            let samples = ["</think>", "<tool_call>", "<function=lookup>",
                "<parameter=n>", "c", "</parameter>", "</function>", "</tool_call>",
                "<tool_call>", "<function=lookup>", "<parameter=n>", "d",
                "</parameter>", "</function>", "</tool_call>"]
                .map(|text| fixture.frontend.tokenizer().token_to_id(text).unwrap());
            let (sender, receiver) = mpsc::sync_channel(4);
            let state = http_state_for(fixture, sender, None, &[]);
            let mut body = json!({"messages":[{"role":"user","content":"a"}],
                "max_tokens":64, "stream":stream, "parallel_tool_calls":false,
                "stream_options":{"include_usage":true},
                "tools":[{"type":"function","function":{"name":"lookup","parameters":{
                    "type":"object","properties":{"n":{"type":"string"}}}}}]});
            if path == "/v1/messages" {
                body["tools"] = json!([{"name":"lookup","input_schema":{"type":"object",
                    "properties":{"n":{"type":"string"}}}}]);
                body["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":true});
            } else if path == "/v1/responses" {
                body["input"] = json!("a");
                body.as_object_mut().unwrap().remove("messages");
                body["tools"] = json!([{"type":"function","name":"lookup","parameters":{
                    "type":"object","properties":{"n":{"type":"string"}}}}]);
            }
            let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
            let request = axum::http::Request::builder().method("POST").uri(path)
                .header("content-type", "application/json").header("anthropic-version", "2023-06-01")
                .body(axum::body::Body::from(body.to_string())).unwrap();
            let response = tokio::spawn(super::super::http::generate(State(state.clone()), Extension(ingress), request));
            let mut incoming = tokio::task::spawn_blocking(move || {
                receiver
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
                    .into_text()
            })
            .await
            .unwrap();
            let cancellation = incoming[0].cancelled.clone();
            let fixture = Fixture::reasoning();
            // The worker consumes the prepared HTTP prompt through the ordinary scheduler.
            let (worker_tx, worker_rx) = mpsc::channel();
            incoming[0].prompt.data.vision_token_indices = vec![-1; incoming[0].prompt.tokens.len()];
            worker_tx.send(WorkerMessage::Text(incoming)).unwrap();
            let mut worker = fixture.worker(worker_rx);
            assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
            let reader = tokio::spawn(async move {
                let response = response.await.unwrap();
                assert_eq!(response.status(), axum::http::StatusCode::OK);
                axum::body::to_bytes(response.into_body(), 65536).await.unwrap()
            });
            let mut generated = 0;
            for sequence in 1..64 {
                if generated == samples.len() { break; }
                let step = worker.plan().unwrap().0.unwrap();
                worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
                let lane = &step.lanes[0];
                let live = worker.scheduler.request(lane.request).unwrap();
                let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                    || (step.kind == GraphKind::Prefill
                        && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
                let token = generates.then(|| { let token = samples[generated]; generated += 1; token });
                let frame = completion(&worker, &step, sequence, token);
                worker.complete(step.kind, frame).unwrap();
                worker.publish().unwrap();
            }
            assert_eq!(generated, samples.len());
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while !cancellation.load(Ordering::Acquire) { tokio::task::yield_now().await; }
            }).await.unwrap();
            assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
            assert!(worker.active.iter().all(Option::is_none));
            assert!(worker.plan().unwrap().0.is_none(), "request must not keep decoding");
            let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), reader).await.unwrap().unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            // A tool-limit cancellation completes delivery but is not a successful
            // generation, so it records no end-to-end observation.
            assert!(
                state
                    .runtime
                    .metrics()
                    .render()
                    .contains("\nflare_request_e2e_seconds_count 0\n"),
                "{path} {stream}"
            );
            assert!(!text.contains(r#""d""#) && !text.contains(r#"\"d\""#), "{text}");
            let frames: Vec<Value> = if stream {
                text.lines().filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]").map(|data| serde_json::from_str(data).unwrap()).collect()
            } else { vec![serde_json::from_slice(&bytes).unwrap()] };
            assert!(frames.iter().all(|v| v["error"].is_null()), "{text}");
            let last = frames.last().unwrap();
            let response = if stream && path == "/v1/responses" { &last["response"] } else { last };
            if path == "/v1/chat/completions" {
                assert_eq!(response["usage"]["completion_tokens"], generated);
                if stream {
                    assert!(text.ends_with("data: [DONE]\n\n"));
                    assert!(frames.iter().any(|v| v["choices"][0]["finish_reason"] == "tool_calls"));
                    let calls: Vec<_> = frames.iter().filter_map(|v| v["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
                    assert_eq!(calls.iter().filter(|v| v["id"].is_string()).count(), 1);
                    assert!(calls.iter().all(|v| v["index"] == 0));
                    assert_eq!(calls.iter().filter_map(|v| v["function"]["arguments"].as_str()).collect::<String>(), "{\"n\":\"c\"}");
                } else {
                    assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
                    assert_eq!(response["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(), 1);
                    assert_eq!(response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"n\":\"c\"}");
                }
            } else if path == "/v1/messages" {
                if stream {
                    assert_eq!(last["type"], "message_stop");
                    let delta = frames.iter().find(|v| v["type"] == "message_delta").unwrap();
                    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
                    assert_eq!(delta["usage"]["output_tokens"], generated);
                    assert_eq!(frames.iter().filter(|v| v["type"] == "content_block_start" && v["content_block"]["type"] == "tool_use").count(), 1);
                } else {
                    assert_eq!(response["stop_reason"], "tool_use");
                    assert_eq!(response["usage"]["output_tokens"], generated);
                    let calls: Vec<_> = response["content"].as_array().unwrap().iter().filter(|v| v["type"] == "tool_use").collect();
                    assert_eq!(calls.len(), 1);
                    assert_eq!(calls[0]["input"], json!({"n":"c"}));
                }
            } else {
                assert_eq!(response["status"], "completed");
                assert_eq!(response["usage"]["output_tokens"], generated);
                let calls: Vec<_> = response["output"].as_array().unwrap().iter().filter(|v| v["type"] == "function_call").collect();
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0]["arguments"], "{\"n\":\"c\"}");
                if stream {
                    assert_eq!(last["type"], "response.completed");
                    assert_eq!(frames.iter().filter(|v| v["type"] == "response.output_item.added" && v["item"]["type"] == "function_call").count(), 1);
                }
            }
        }
    }
}

#[tokio::test]
async fn responses_http_generate_echoes_tools_and_text_format_across_lifecycle() {
    use axum::{Extension, extract::State};
    use serde_json::{Value, json};

    let json_schema_format = json!({
        "type": "json_schema",
        "name": "answer",
        "description": "Structured answer",
        "strict": true,
        "schema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        }
    });
    let declared_tools = json!([
        {
            "type": "function",
            "name": "lookup",
            "description": "Find record",
            "parameters": {"type": "object", "properties": {"a": {"type": "string"}}},
            "strict": false
        },
        {
            "type": "custom",
            "name": "note",
            "description": "Write note",
            "format": {"type": "text"}
        },
        {
            "type": "namespace",
            "name": "db",
            "description": "DB tools",
            "tools": [
                {"type": "function", "name": "get", "parameters": null, "strict": false}
            ]
        }
    ]);
    let make_state = || {
        use crate::model::contract::{ToolParser, ToolParserKind};
        let mut fixture = Fixture::with_template(
            b"a{% mark %}a",
            &["<eos>"],
            &["{", "}", "\"", ":", "1"],
        );
        fixture.config.contract.frontend.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        for graph in &mut fixture.config.contract.graphs {
            graph.inputs.retain(|binding| {
                !matches!(
                    binding.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
        }
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(fixture, sender, None, &[]);
        (state, receiver)
    };
    let send = |state: Arc<super::super::HttpState>, body: Value| async move {
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/responses")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        super::super::http::generate(State(state), Extension(ingress), request).await
    };

    // Invalid text.format returns HTTP 400 without admitting work to the model queue.
    {
        let (state, receiver) = make_state();
        let response = send(
            state,
            json!({
                "input": "a",
                "tools": declared_tools,
                "text": {"format": {"type": "json_schema", "schema": 123}}
            }),
        )
        .await;
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 16384).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(receiver.try_recv().is_err());
    }

    // Completed (json_object and json_schema), incomplete (max_output_tokens), and failed (unsatisfied required tool_choice).
    for (label, text_format, tool_choice, termination, expected_terminal_event) in [
        (
            "completed_json_object",
            json!({"type": "json_object"}),
            json!("auto"),
            crate::output::Termination::Eos,
            "response.completed",
        ),
        (
            "completed_json_schema",
            json_schema_format.clone(),
            json!("auto"),
            crate::output::Termination::Eos,
            "response.completed",
        ),
        (
            "incomplete_json_schema",
            json_schema_format.clone(),
            json!("auto"),
            crate::output::Termination::OutputLimit,
            "response.incomplete",
        ),
        (
            "failed_required_tool_choice",
            json!({"type": "json_object"}),
            json!("required"),
            crate::output::Termination::Eos,
            "response.failed",
        ),
    ] {
        for stream in [false, true] {
            let (state, receiver) = make_state();
            let open_tok = state.frontend.tokenizer().token_to_id("{").unwrap();
            let full_tokens: Vec<u32> = ["{", "\"", "a", "\"", ":", "1", "}"]
                .into_iter()
                .map(|text| state.frontend.tokenizer().token_to_id(text).unwrap())
                .collect();
            let body = json!({
                "input": "a",
                "stream": stream,
                "max_output_tokens": if termination == crate::output::Termination::OutputLimit { 1 } else { 16 },
                "tools": declared_tools,
                "tool_choice": tool_choice,
                "text": {"format": text_format}
            });
            let handle = tokio::spawn(send(state, body));
            let incoming = match tokio::task::spawn_blocking(move || {
                receiver.recv_timeout(std::time::Duration::from_secs(5))
            })
            .await
            .unwrap()
            {
                Ok(incoming) => incoming.into_text(),
                Err(err) => {
                    let response = handle.await.unwrap();
                    let status = response.status();
                    let bytes = axum::body::to_bytes(response.into_body(), 16384)
                        .await
                        .unwrap();
                    panic!(
                        "{label} stream={stream}: queue recv failed ({err}): status={status} body={}",
                        String::from_utf8_lossy(&bytes)
                    );
                }
            };
            incoming[0].notify_admission(Ok(()));
            if termination == crate::output::Termination::OutputLimit {
                incoming[0].emit_token(open_tok);
                incoming[0].emit(GenerationEvent::Finished {
                    prompt_tokens: incoming[0].prompt.tokens.len(),
                    generated_tokens: 1,
                    reused_prompt_tokens: 0,
                    reason: "length",
                    stop_sequence: None,
                    termination,
                });
            } else {
                for tok in full_tokens {
                    incoming[0].emit_token(tok);
                }
                incoming[0].emit(GenerationEvent::Finished {
                    prompt_tokens: incoming[0].prompt.tokens.len(),
                    generated_tokens: 7,
                    reused_prompt_tokens: 0,
                    reason: "stop",
                    stop_sequence: None,
                    termination,
                });
            }
            drop(incoming);

            let response = handle.await.unwrap();
            let is_failed = expected_terminal_event == "response.failed";
            if !stream && is_failed {
                assert_eq!(
                    response.status(),
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    "{label}"
                );
                let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
                let err: Value = serde_json::from_slice(&bytes).unwrap();
                assert!(
                    err["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("did not produce a completed tool call")
                );
                continue;
            }
            assert_eq!(response.status(), axum::http::StatusCode::OK, "{label}");
            let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
            if stream {
                let text = std::str::from_utf8(&bytes).unwrap();
                let events: Vec<Value> = text
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str(data).unwrap())
                    .collect();
                assert_eq!(events[0]["type"], "response.created", "{label}");
                assert_eq!(events[1]["type"], "response.in_progress", "{label}");
                let last = events.last().unwrap();
                assert_eq!(last["type"], expected_terminal_event, "{label}");
                for event in [&events[0], &events[1], last] {
                    assert_eq!(event["response"]["tools"], declared_tools, "{label}");
                    assert_eq!(event["response"]["tool_choice"], tool_choice, "{label}");
                    assert_eq!(event["response"]["text"]["format"], text_format, "{label}");
                }
            } else {
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    body["status"],
                    if termination == crate::output::Termination::OutputLimit {
                        "incomplete"
                    } else {
                        "completed"
                    },
                    "{label}"
                );
                assert_eq!(body["tools"], declared_tools, "{label}");
                assert_eq!(body["tool_choice"], tool_choice, "{label}");
                assert_eq!(body["text"]["format"], text_format, "{label}");
            }
        }
    }
}

#[tokio::test]
async fn paused_http_bodies_preserve_output_and_completion_for_every_protocol() {
    use axum::{Extension, extract::State};
    use futures_util::StreamExt;
    use serde_json::json;
    for (path, mut body, terminal) in [
        (
            "/v1/chat/completions",
            json!({"messages":[{"role":"user","content":"a"}], "max_tokens":3000}),
            "\"finish_reason\":\"length\"",
        ),
        (
            "/v1/completions",
            json!({"prompt":"a", "max_tokens":3000}),
            "\"finish_reason\":\"length\"",
        ),
        (
            "/v1/messages",
            json!({"messages":[{"role":"user","content":"a"}], "max_tokens":3000}),
            "message_stop",
        ),
        (
            "/v1/responses",
            json!({"input":"a", "max_output_tokens":3000}),
            "response.incomplete",
        ),
    ] {
        let (sender, receiver) = mpsc::sync_channel(4);
        let mut fixture = Fixture::new();
        fixture.config.limits.max_sequence_tokens = 4096;
        fixture.config.prepared_sequence_tokens = 4096;
        let state = http_state_for(fixture, sender, None, &[]);
        body["model"] = json!("qwen-worker-phases");
        body["stream"] = json!(true);
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let request = axum::http::Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let response =
            super::super::http::generate(State(state.clone()), Extension(ingress), request).await;
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
        let incoming = receiver.try_recv().unwrap().into_text().remove(0);
        incoming.notify_admission(Ok(()));
        incoming.observe_token(1, 0);
        incoming.emit_token(1);
        let mut reader = response.into_body().into_data_stream();
        let first = reader.next().await.unwrap().unwrap();
        // Not polling the body reproduces transport backpressure deterministically,
        // without depending on the OS TCP send-buffer size or a timed sleep.
        for _ in 1..3000 {
            incoming.observe_token(1, 0);
            incoming.emit_token(1);
        }
        incoming.emit(GenerationEvent::Finished {
            prompt_tokens: incoming.prompt.tokens.len(),
            generated_tokens: 3000,
            reused_prompt_tokens: 0,
            reason: "length",
            termination: crate::output::Termination::OutputLimit,
            stop_sequence: None,
        });
        assert!(!incoming.cancelled.load(Ordering::Acquire));
        assert_eq!(incoming.publications.get(), 3000);
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 0);
        drop(incoming);
        // The unread response body still holds its native admission permit.
        assert_eq!(state.runtime.as_text().unwrap().capacity.available_permits(), 3);
        let mut bytes = first.to_vec();
        while let Some(chunk) = reader.next().await {
            bytes.extend_from_slice(&chunk.unwrap());
        }
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.contains(terminal), "{path}: missing {terminal}");
        let mut content = String::new();
        for value in text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        {
            assert!(value["error"].is_null(), "{path}: {value}");
            assert_ne!(value["type"], "error", "{path}: {value}");
            let delta = match path {
                "/v1/chat/completions" => value["choices"][0]["delta"]["content"].as_str(),
                "/v1/completions" => value["choices"][0]["text"].as_str(),
                "/v1/messages" => value["delta"]["text"].as_str(),
                _ if value["type"] == "response.output_text.delta" => value["delta"].as_str(),
                _ => None,
            };
            if let Some(delta) = delta {
                content.push_str(delta);
            }
        }
        assert_eq!(content, "b".repeat(3000), "{path}");
        assert_eq!(state.runtime.as_text().unwrap().capacity.available_permits(), 4);
    }
}

#[tokio::test]
async fn http_operator_thinking_budget_defaults_and_request_overrides() {
    use super::super::http;
    use axum::{Extension, extract::State};
    use serde_json::json;
    for path in [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/completions",
    ] {
        for explicit in [None, Some(3)] {
            let fixture = Fixture::reasoning();
            let (sender, receiver) = mpsc::sync_channel(4);
            let mut state = http_state_for(fixture, sender, None, &[]);
            Arc::get_mut(&mut state).unwrap().thinking_token_budget = Some(2);
            let mut body = json!({"model":"qwen-worker-phases", "max_tokens":8,
                "max_output_tokens":8, "add_generation_prompt":true});
            match path {
                "/v1/responses" => body["input"] = json!("a"),
                "/v1/completions" => body["prompt"] = json!("a"),
                _ => body["messages"] = json!([{"role":"user","content":"a"}]),
            }
            if path == "/v1/messages" {
                if let Some(budget) = explicit {
                    body["thinking"] = json!({"type":"enabled", "budget_tokens":budget});
                }
            } else if path != "/v1/completions" {
                body["thinking_token_budget"] = json!(explicit);
            }
            let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
            let request = axum::http::Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(axum::body::Body::from(body.to_string()))
                .unwrap();
            let response = tokio::spawn(http::generate(State(state), Extension(ingress), request));
            let incoming = tokio::task::spawn_blocking(move || {
                receiver
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
                    .into_text()
            })
            .await
            .unwrap();
            let prompt = &incoming[0].prompt;
            if path == "/v1/completions" {
                assert_eq!(prompt.max_new_tokens, 8);
                assert!(prompt.reasoning_cut.is_none());
            } else {
                let budget = explicit.unwrap_or(2);
                assert_eq!(prompt.max_new_tokens, budget);
                assert_eq!(prompt.reasoning_cut.as_ref().unwrap().after, 8 - budget);
            }
            response.abort();
        }
    }
}

#[tokio::test]
async fn http_admission_rejections_use_json_or_terminal_stream_errors() {
    use axum::http::StatusCode;
    for stream in [false, true] {
        for (error, status, code) in [
            (
                Error::admission(AdmissionError::Capacity, "full"),
                StatusCode::SERVICE_UNAVAILABLE,
                "capacity_exhausted",
            ),
            (
                Error::admission(AdmissionError::Unavailable, "stopped"),
                StatusCode::SERVICE_UNAVAILABLE,
                "server_unavailable",
            ),
            (
                Error::admission(AdmissionError::Context, "too long"),
                StatusCode::BAD_REQUEST,
                "context_length_exceeded",
            ),
        ] {
            let (mut response, incoming) = http_generation(stream, 1).await;
            let streaming_response = if stream {
                Some(
                    tokio::time::timeout(std::time::Duration::from_secs(5), &mut response)
                        .await
                        .unwrap()
                        .unwrap(),
                )
            } else {
                assert!(futures_util::poll!(&mut response).is_pending());
                None
            };
            incoming[0].reject_admission(error);
            let response = match streaming_response {
                Some(response) => response,
                None => response.await.unwrap(),
            };
            assert_eq!(
                response.status(),
                if stream { StatusCode::OK } else { status }
            );
            assert_eq!(
                response.headers()["content-type"],
                if stream {
                    "text/event-stream"
                } else {
                    "application/json"
                }
            );
            assert!(
                response.headers()["x-request-id"]
                    .to_str()
                    .unwrap()
                    .starts_with("cmpl-")
            );
            let bytes = axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap();
            let body = std::str::from_utf8(&bytes).unwrap();
            let body: serde_json::Value = if stream {
                assert!(!body.contains("[DONE]"), "{body}");
                serde_json::from_str(
                    body.lines()
                        .find_map(|line| line.strip_prefix("data: "))
                        .unwrap(),
                )
                .unwrap()
            } else {
                serde_json::from_str(body).unwrap()
            };
            assert_eq!(body["error"]["code"], code);
            assert!(body["error"]["param"].is_null());
            assert!(incoming[0].cancelled.load(Ordering::Acquire));
        }
    }
}

#[tokio::test]
async fn http_stream_headers_precede_admission_and_late_failure_has_no_success_terminal() {
    let (response, incoming) = http_generation(true, 2).await;
    let response = tokio::time::timeout(std::time::Duration::from_secs(5), response)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert!(!incoming[1].cancelled.load(Ordering::Acquire));
    incoming[0].notify_admission(Ok(()));
    incoming[0].emit_token(1);
    incoming[1].reject_admission(Error::admission(
        AdmissionError::Unavailable,
        "worker stopped",
    ));
    let bytes = axum::body::to_bytes(response.into_body(), 65536)
        .await
        .unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(body.contains("\"text\":\"b\""), "{body}");
    assert!(body.contains("\"code\":\"server_unavailable\""), "{body}");
    assert!(!body.contains("[DONE]"), "{body}");
    assert!(!body.contains("\"finish_reason\":\"stop\""), "{body}");
    assert!(incoming.iter().all(|i| i.cancelled.load(Ordering::Acquire)));
}

#[tokio::test]
async fn responses_carry_the_first_non_empty_served_name() {
    let aliased = vec![String::new(), "served-alias".to_owned()];
    let (response, incoming, _state) = http_generation_request_observed(
        "/v1/chat/completions",
        serde_json::json!({"messages":[{"role":"user","content":"a"}], "max_tokens":4,
            "stream":true, "return_token_ids":true}),
        &aliased,
    ).await;
    let response = tokio::time::timeout(std::time::Duration::from_secs(5), response)
        .await.unwrap().unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    incoming[0].notify_admission(Ok(()));
    incoming[0].observe_token(1, 0);
    incoming[0].emit_token(1);
    incoming[0].emit(GenerationEvent::Finished {
        prompt_tokens: incoming[0].prompt.tokens.len(), generated_tokens: 1,
        reused_prompt_tokens: 0, reason: "stop", stop_sequence: None,
        termination: crate::output::Termination::OutputLimit,
    });
    let bytes = axum::body::to_bytes(response.into_body(), 131072).await.unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    let events = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert!(!events.is_empty());
    assert!(events.iter().all(|event| event["model"] == "served-alias"));
    // The token-id observation chunk carries the same name as the text chunks.
    assert!(
        events
            .iter()
            .any(|event| event["choices"][0]["token_ids"].is_array())
    );

    // A non-streaming body carries the same name.
    let (response, incoming, _state) = http_generation_request_observed(
        "/v1/chat/completions",
        serde_json::json!({"messages":[{"role":"user","content":"a"}], "max_tokens":2}),
        &aliased,
    ).await;
    incoming[0].notify_admission(Ok(()));
    incoming[0].emit_token(1);
    incoming[0].emit(GenerationEvent::Finished {
        prompt_tokens: incoming[0].prompt.tokens.len(), generated_tokens: 1,
        reused_prompt_tokens: 0, reason: "length", stop_sequence: None,
        termination: crate::output::Termination::OutputLimit,
    });
    let response = response.await.unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["model"], "served-alias");

    // An empty served name falls back to the loaded model's identifier.
    let (response, incoming, state) = http_generation_request_observed(
        "/v1/chat/completions",
        serde_json::json!({"messages":[{"role":"user","content":"a"}], "max_tokens":2}),
        &[String::new()],
    ).await;
    incoming[0].notify_admission(Ok(()));
    incoming[0].emit_token(1);
    incoming[0].emit(GenerationEvent::Finished {
        prompt_tokens: incoming[0].prompt.tokens.len(), generated_tokens: 1,
        reused_prompt_tokens: 0, reason: "length", stop_sequence: None,
        termination: crate::output::Termination::OutputLimit,
    });
    let response = response.await.unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["model"].as_str(), Some(state.runtime.config().model_id.as_str()));
}

#[tokio::test]
async fn request_ids_differ_across_server_starts() {
    let mut ids = vec![];
    for _ in 0..2 {
        let request = serde_json::json!({
            "messages": [{"role": "user", "content": "a"}],
            "max_tokens": 4, "stream": true,
        });
        let (response, _incoming) = http_generation_request("/v1/chat/completions", request).await;
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), response)
            .await
            .unwrap()
            .unwrap();
        ids.push(response.headers()["x-request-id"].to_str().unwrap().to_owned());
    }
    assert_ne!(ids[0], ids[1]);
}

#[tokio::test]
async fn chat_stream_role_waits_for_final_prefill_even_when_stop_matching_hides_tokens() {
    use futures_util::StreamExt;
    for (hidden, eos) in [(false, false), (true, false), (false, true)] {
        let mut request = serde_json::json!({
            "messages": [{"role": "user", "content": "a".repeat(70)}],
            "max_tokens": 4, "stream": true,
        });
        if hidden {
            request["stop_token_sequences"] = serde_json::json!([[1, 2]]);
        }
        let (response, mut incoming, state) =
            http_generation_request_observed("/v1/chat/completions", request, &[]).await;
        let response = tokio::time::timeout(std::time::Duration::from_secs(5), response)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        assert!(futures_util::poll!(body.next()).is_pending());

        let fixture = Fixture::new();
        // The fixture's graph bindings include an image-index view for text rows.
        incoming[0].prompt.data.vision_token_indices = vec![-1; incoming[0].prompt.tokens.len()];
        let (sender, receiver) = mpsc::channel();
        sender.send(WorkerMessage::Text(incoming)).unwrap();
        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(futures_util::poll!(body.next()).is_pending());
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, None);
        assert!(futures_util::poll!(body.next()).is_pending());
        let step = planned(&mut worker, GraphKind::Prefill, 3);
        let mut frame = completion(&worker, &step, 3, Some(if eos { 5 } else { 1 }));
        if eos {
            frame.records[0].status = 2;
        }
        worker.complete(GraphKind::Prefill, frame).unwrap();

        let role = tokio::time::timeout(std::time::Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let role: serde_json::Value = serde_json::from_str(
            std::str::from_utf8(&role)
                .unwrap()
                .trim()
                .strip_prefix("data: ")
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            role["choices"][0]["delta"],
            serde_json::json!({"role":"assistant","content":""})
        );
        assert_eq!(state.first_response.snapshot().samples, 0);
        if hidden || eos {
            assert!(futures_util::poll!(body.next()).is_pending());
        } else {
            let text = body.next().await.unwrap().unwrap();
            assert!(
                std::str::from_utf8(&text)
                    .unwrap()
                    .contains("\"content\":\"b\"")
            );
        }
        let cancelled = worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .clone();
        drop(body);
        assert!(cancelled.load(Ordering::Acquire));
        assert_eq!(state.first_response.snapshot().samples, u64::from(!hidden && !eos));
    }
}

#[tokio::test]
async fn chat_stream_failure_before_first_token_emits_only_error() {
    for admission in [false, true] {
        let (response, incoming) = http_generation_request(
            "/v1/chat/completions",
            serde_json::json!({
                "messages": [{"role": "user", "content": "a"}],
                "max_tokens": 2, "stream": true,
            }),
        )
        .await;
        let response = response.await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        if admission {
            incoming[0].reject_admission(Error::admission(
                AdmissionError::Unavailable,
                "worker stopped",
            ));
        } else {
            incoming[0].notify_admission(Ok(()));
            incoming[0].fail(Error::execution(ExecutionError::Worker, "worker stopped"));
        }
        let bytes = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            axum::body::to_bytes(response.into_body(), 65536),
        )
        .await
        .unwrap()
        .unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        assert!(body.contains("worker stopped"), "{body}");
        assert_eq!(
            body.lines()
                .filter(|line| line.starts_with("data:"))
                .count(),
            1
        );
        assert!(!body.contains("\"role\""), "{body}");
        assert!(!body.contains("[DONE]"), "{body}");
        assert!(incoming[0].cancelled.load(Ordering::Acquire));
    }
}

#[tokio::test]
async fn chat_stream_disconnect_before_first_token_cancels_generation() {
    use futures_util::StreamExt;
    let (response, incoming) = http_generation_request(
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": "a"}], "max_tokens": 2, "stream": true,
        }),
    )
    .await;
    let mut body = response.await.unwrap().into_body().into_data_stream();
    assert!(futures_util::poll!(body.next()).is_pending());
    drop(body);
    assert!(incoming[0].cancelled.load(Ordering::Acquire));
}

#[tokio::test]
async fn chat_stream_flushes_headers_over_tcp_before_admission_or_tokens() {
    use std::io::{Read, Write};
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = super::super::router(state, &[], 65536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = tokio::task::spawn_blocking(move || {
        let mut socket = std::net::TcpStream::connect(address).unwrap();
        socket
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "a"}], "max_tokens": 2, "stream": true,
        })
        .to_string();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut headers = Vec::new();
        while !headers.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            socket.read_exact(&mut byte).unwrap();
            headers.push(byte[0]);
        }
        let headers = std::str::from_utf8(&headers).unwrap();
        assert!(headers.starts_with("HTTP/1.1 200 OK\r\n"), "{headers}");
        assert!(headers.contains("text/event-stream"), "{headers}");
        socket
            .set_read_timeout(Some(std::time::Duration::from_millis(100)))
            .unwrap();
        let error = socket.read(&mut [0]).unwrap_err();
        assert!(matches!(
            error.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ));
        socket
    });
    let incoming = tokio::task::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .into_text()
    })
    .await
    .unwrap();
    let mut socket = client.await.unwrap();
    incoming[0].notify_admission(Ok(()));
    incoming[0].observe_token(1, 0);
    incoming[0].emit_token(1);
    tokio::task::spawn_blocking(move || {
        socket
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let mut body = String::new();
        while !body.contains("\"content\":\"b\"") {
            let mut bytes = [0; 4096];
            let length = socket.read(&mut bytes).unwrap();
            assert_ne!(length, 0, "{body}");
            body.push_str(std::str::from_utf8(&bytes[..length]).unwrap());
        }
        let role = body.find("\"role\":\"assistant\"").unwrap();
        assert!(role < body.find("\"content\":\"b\"").unwrap(), "{body}");
    })
    .await
    .unwrap();
    server.abort();
}

#[tokio::test]
async fn http_pause_rejects_before_body_preparation_and_resume_restores_validation() {
    use std::io::{Read, Write};
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = super::super::router(state.clone(), &[], 65536);
    let serving = tokio::spawn(async move { axum::serve(listener, router).await });
    for (accepting, expected) in [(false, "503"), (true, "400")] {
        *state.accepting.lock().unwrap() = accepting;
        let response = tokio::task::spawn_blocking(move || {
            let mut socket = std::net::TcpStream::connect(address).unwrap();
            socket.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            socket.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 1\r\n\r\n{").unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            response
        }).await.unwrap();
        assert!(response.starts_with(&format!("HTTP/1.1 {expected}")), "{response}");
        assert_eq!(state.ingress_slots.available_permits(), state.ingress_capacity);
    }
    serving.abort();
}

#[tokio::test]
async fn http_disconnect_while_waiting_cancels_queued_generation() {
    let (response, incoming) = http_generation(true, 1).await;
    drop(response.await.unwrap());
    assert!(incoming[0].cancelled.load(Ordering::Acquire));
}

#[tokio::test]
async fn ollama_discovery_uses_bearer_auth_without_generation_admission() {
    use std::io::{Read, Write};
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, Some("serving-key".into()));
    let permits = state
        .ingress_slots
        .clone()
        .acquire_many_owned(4)
        .await
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = super::super::router(state, &["discovery-model".into()], 1024);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let result = tokio::task::spawn_blocking(move || {
        for (method, path, body) in [
            ("GET", "/api/tags", ""),
            ("POST", "/api/show", r#"{"model":"discovery-model"}"#),
        ] {
            for (auth, expected) in [
                ("", 401),
                ("Authorization: Bearer wrong-key\r\n", 401),
                ("x-api-key: serving-key\r\n", 401),
                ("Authorization: Bearer serving-key\r\n", 200),
            ] {
                let mut stream = std::net::TcpStream::connect(address).unwrap();
                stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                write!(stream,
                    "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len(),
                ).unwrap();
                let mut response = String::new();
                stream.read_to_string(&mut response).unwrap();
                let (head, body) = response.split_once("\r\n\r\n").unwrap();
                let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
                assert_eq!(status, expected, "{path}: {body}");
                let value: serde_json::Value = serde_json::from_str(body).unwrap();
                if status == 200 {
                    if path == "/api/tags" {
                        assert_eq!(value["models"][0]["model"], "discovery-model");
                    } else {
                        assert_eq!(value["model_info"]["general.name"], "discovery-model");
                    }
                }
            }
        }
        assert!(receiver.try_recv().is_err());
    }).await;
    server.abort();
    drop(permits);
    result.unwrap();
}

#[tokio::test]
async fn full_http_admission_counts_a_queue_limit_rejection() {
    use std::io::{Read, Write};
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let held = state
        .ingress_slots
        .clone()
        .acquire_many_owned(state.ingress_capacity as u32)
        .await
        .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = super::super::router(state.clone(), &[], 65536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let status = tokio::task::spawn_blocking(move || {
        let body = r#"{"prompt":"a","max_tokens":1}"#;
        let mut stream = std::net::TcpStream::connect(address).unwrap();
        write!(
            stream,
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response.split(' ').nth(1).unwrap().parse::<u16>().unwrap()
    })
    .await
    .unwrap();
    assert_eq!(status, 429);
    assert!(state
        .runtime
        .metrics()
        .render()
        .lines()
        .any(|line| line == "flare_admission_rejections_total{reason=\"http_slots\"} 1"));
    server.abort();
    drop(held);
}

#[tokio::test]
async fn metrics_route_serves_prometheus_or_json_without_the_api_key() {
    use std::io::{Read, Write};
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, Some("serving-key".into()));
    state.runtime.metrics().progress(10, 3, 0, 0, 0, 0);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = super::super::router(state.clone(), &[], 65536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let get = |path: &'static str, accept: Option<&'static str>| {
        tokio::task::spawn_blocking(move || {
            let mut stream = std::net::TcpStream::connect(address).unwrap();
            let accept = accept.map_or_else(String::new, |accept| format!("Accept: {accept}\r\n"));
            write!(
                stream,
                "GET {path} HTTP/1.1\r\nHost: localhost\r\n{accept}Connection: close\r\n\r\n"
            )
            .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            let status: u16 = head.split(' ').nth(1).unwrap().parse().unwrap();
            let content_type = head
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-type: ")
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            (status, content_type, body.to_owned())
        })
    };
    let (status, content_type, body) = get("/metrics", None).await.unwrap();
    assert_eq!(status, 200);
    assert!(
        content_type.starts_with("text/plain; version=0.0.4"),
        "{content_type}"
    );
    assert!(
        body.contains("\nflare_generated_tokens_total 3\n"),
        "{body}"
    );
    assert!(body.contains("\nflare_prefill_tokens_total 10\n"));
    assert!(body.contains("\nflare_first_response_samples 0\n"));
    assert!(!body.contains("flare_first_response_median_seconds"));
    #[cfg(target_os = "linux")]
    {
        let process = flare_eos::process_metrics();
        for (name, available) in [
            ("process_cpu_seconds_total", process.cpu_seconds.is_some()),
            ("process_resident_memory_bytes", process.resident_memory_bytes.is_some()),
            ("process_open_fds", process.open_fds.is_some()),
            ("process_start_time_seconds", process.start_time_seconds.is_some()),
        ] {
            if available {
                let prefix = format!("{name} ");
                let mut samples = body.lines().filter_map(|line| line.strip_prefix(&prefix));
                assert!(samples.next().unwrap().parse::<f64>().unwrap().is_finite());
                assert_eq!(samples.next(), None, "duplicate {name}");
            }
        }
    }
    for (path, accept) in [
        ("/metrics", Some("application/json")),
        ("/metrics?format=json", Some("text/plain")),
    ] {
        let (status, content_type, body) = get(path, accept).await.unwrap();
        assert_eq!(
            (status, content_type.as_str()),
            (200, "application/json"),
            "{path}"
        );
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["learned_drafter"], false);
        assert!(value["first_response"]["median_seconds"].is_null());
        assert!(!value.as_object().unwrap().keys().any(|key| key.starts_with("process_")));
        assert_eq!(value["first_response"]["samples"], 0);
        assert_eq!(value["first_response"]["window_seconds"], 60);
        let snapshot: super::super::Snapshot = serde_json::from_value(value).unwrap();
        assert_eq!(
            (snapshot.prefill_tokens, snapshot.generated_tokens),
            (10, 3)
        );
    }
    state
        .first_response
        .observe(std::time::Instant::now(), state.runtime.metrics_handle())
        .output();
    let (_, _, body) = get("/metrics?format=json", None).await.unwrap();
    let value: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(value["first_response"]["samples"], 1);
    assert!(value["first_response"]["median_seconds"].is_number());
    let (_, _, body) = get("/metrics", None).await.unwrap();
    assert!(body.contains("\nflare_first_response_median_seconds "));
    assert!(
        body.contains("\nflare_time_to_first_response_seconds_count 1\n"),
        "{body}"
    );
    assert!(
        body.contains("\nflare_request_e2e_seconds_bucket{le=\"+Inf\"} 0\n"),
        "{body}"
    );
    assert_eq!(get("/metrics?format=yaml", None).await.unwrap().0, 400);
    assert_eq!(get("/health", None).await.unwrap().0, 200);
    assert_eq!(get("/v1/models", None).await.unwrap().0, 401);
    server.abort();
}

fn described_image(
    span: std::ops::Range<usize>,
    features: std::ops::Range<usize>,
) -> crate::frontend::images::PreparedImageInput {
    use crate::frontend::images::{
        ImageDescription, ImageEncoding, ImageGeometry, ImageInput, ImageLimits, ImageProcessor,
        ImageSettings, PreparedImageInput,
    };
    let geometry = ImageGeometry {
        height: 112,
        width: 112,
        grid_thw: [1, 8, 8],
        patches: 64,
        tokens: 16,
    };
    let processor =
        Arc::new(ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap());
    PreparedImageInput::new(
        ImageInput {
            description: ImageDescription {
                identity: [span.start as u8; 32],
                width: 112,
                height: 112,
                geometry,
            },
            source: processor.encoded_source(
                ImageEncoding::Png,
                Arc::from(&b"invalid PNG must stay unprocessed on a prefix hit"[..]),
                None,
            ),
        },
        span,
        features,
        processor,
    )
}

#[test]
fn host_prefix_selects_whole_required_images_and_compacts_feature_indices() {
    for (consumed, expected) in [(18, 2), (26, 1), (55, 1), (56, 0), (100, 0)] {
        let mut fixture = Fixture::new();
        fixture.config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 1,
            features_per_request: 64,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![256],
            patch_features: 0,
        };
        fixture.config.contract.frontend =
            serde_json::from_str::<crate::model::contract::PreparedContract>(include_str!(
                "../../../tests/support/contracts/qwen38.json"
            ))
            .unwrap()
            .frontend;
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, _generation) = fixture.incoming(vec![0; 100], 4);
        incoming.prompt.conditioned_inputs = vec![
            described_image(10..26, 0..16),
            described_image(40..56, 16..32),
        ];
        let canonical = incoming.prompt.data.vision_token_indices.clone();
        let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
        history.append(&incoming.prompt.tokens, &[]).unwrap();
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        // Observe a fill-proportional prefill slope so partial-chunk prefix hits save positive work.
        for (work, ns) in [(16, 500_000), (64, 2_000_000), (64, 2_000_000)] {
            observe_prefill(&mut worker, 64, work, 0, ns);
        }
        if expected == 0 {
            let occupied = worker
                .scheduler
                .admit(RequestSpec {
                    prompt: vec![1; 2],
                    message_boundaries: vec![],
                    conditioning: vec![],
                    max_new_tokens: 1,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: true,
                    preserve_message_anchor: false,
                })
                .unwrap();
            worker.scheduler.set_vision_images(occupied, &[64]).unwrap();
            assert!(!worker.scheduler.has_available_image_slot());
        }
        worker.attach_store(Some(Box::new(FakeStore::new(Some(host_hit(
            &history, consumed,
        ))))));
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let active = worker.active.iter().flatten().next().unwrap();
        let live = worker.scheduler.request(active.request).unwrap();
        assert_eq!(live.consumed_tokens, consumed);
        assert_eq!(active.selected_images.len(), expected);
        assert_eq!(live.image_slot.is_some(), expected != 0);
        assert_eq!(active.incoming.prompt.data.vision_token_indices, canonical);
        if expected == 1 {
            assert_eq!(active.selected_images[0].feature_range, 16..32);
            assert_eq!(live.feature_index(16).unwrap(), 0);
            assert_eq!(live.feature_index(31).unwrap(), 15);
        }
        if expected == 0 {
            assert!(active.prepared_image.is_none());
            assert!(worker.image_preparation.is_none());
        }
    }
}

#[test]
fn failed_host_restore_replans_all_images_from_the_shallower_prefix() {
    let mut fixture = Fixture::new();
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend =
        serde_json::from_str::<crate::model::contract::PreparedContract>(include_str!(
            "../../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0; 100], 4);
    incoming.prompt.conditioned_inputs = vec![
        described_image(10..26, 0..16),
        described_image(40..56, 16..32),
    ];
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&incoming.prompt.tokens, &[]).unwrap();
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(host_hit(
        &history, 100,
    ))))));
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active[0].as_ref().unwrap().selected_images.len(), 0);
    worker.active[0].as_mut().unwrap().carried = Carried {
        prompt_tokens: Some(90),
        reused_prompt_tokens: Some(56),
        generated_tokens: 7,
        seed: Some(99),
        last_output_ns: None,
    };
    worker.active[0].as_mut().unwrap().last_token = Some(2);
    let (_, ticket) = fake_store(&mut worker).fetched.pop().unwrap();
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: ticket.key,
            result: Err("restore transfer failed".into()),
        });
    worker.service_store().unwrap();
    let _ = worker.admit().unwrap();
    let active = worker.active.iter().flatten().next().unwrap();
    assert_eq!(
        worker
            .scheduler
            .request(active.request)
            .unwrap()
            .consumed_tokens,
        0
    );
    assert_eq!(active.selected_images.len(), 2);
    assert_eq!(active.next_image, 0);
    assert!(active.incoming.readmitted);
    assert!(!active.incoming.host_lookup);
    assert_eq!(active.carried.prompt_tokens, Some(90));
    assert_eq!(active.carried.reused_prompt_tokens, Some(56));
    assert_eq!(active.carried.generated_tokens, 7);
    assert_eq!(active.carried.seed, Some(99));
    assert_eq!(active.last_token, Some(2));
}

#[test]
fn image_materialization_failure_retires_only_its_request() {
    let mut fixture = Fixture::new();
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend =
        serde_json::from_str::<crate::model::contract::PreparedContract>(include_str!(
            "../../../tests/support/contracts/qwen38.json"
        ))
        .unwrap()
        .frontend;
    let (sender, receiver) = mpsc::channel();
    let (mut image, mut image_generation) = fixture.incoming(vec![0; 30], 4);
    image.prompt.conditioned_inputs = vec![described_image(10..26, 0..16)];
    let (text, _text_generation) = fixture.incoming(vec![1; 30], 4);
    sender.send(WorkerMessage::Text(vec![image, text])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.image_preparation = Some(ImagePreparation::new(None));
    let _ = worker.admit().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while worker.active.iter().flatten().count() != 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "image preparation did not return its failure"
        );
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    let text = worker.active.iter().flatten().next().unwrap();
    assert!(text.incoming.prompt.conditioned_inputs.is_empty());
    assert!(worker.scheduler.has_available_image_slot());
    assert!(matches!(
        image_generation.events.try_recv().unwrap(),
        GenerationEvent::Error(_)
    ));
    assert_eq!(worker.metrics.failed.load(Ordering::Relaxed), 1);
}

#[test]
fn prepared_image_window_stays_global_until_pack_or_cancellation() {
    use crate::frontend::images::{
        ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource, PreparedImageInput,
        RgbImage,
    };
    let mut fixture = Fixture::new();
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 2,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
        include_str!("../../../tests/support/contracts/qwen38.json"),
    )
    .unwrap()
    .frontend;
    let processor =
        Arc::new(ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap());
    let pixels = Arc::new(RgbImage::new(112, 112, vec![42; 112 * 112 * 3]).unwrap());
    let descriptor = PreparedImageInput::new(
        ImageInput {
            description: processor.describe_image(&pixels).unwrap(),
            source: ImageSource::Decoded(pixels),
        },
        10..26,
        0..16,
        processor.clone(),
    );
    let (sender, receiver) = mpsc::channel();
    let (mut first, first_generation) = fixture.incoming(vec![0; 30], 4);
    first.prompt.conditioned_inputs = vec![descriptor.clone()];
    let (mut second, _second_generation) = fixture.incoming(vec![1; 30], 4);
    second.prompt.conditioned_inputs = vec![descriptor];
    sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.image_preparation = Some(ImagePreparation::new(None));
    let _ = worker.admit().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while worker.active[0].as_ref().unwrap().prepared_image.is_none() {
        assert!(std::time::Instant::now() < deadline);
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    for _ in 0..10 {
        let _ = worker.admit().unwrap();
    }
    assert_eq!(processor.preparation_counts().prepared_images, 1);
    assert!(worker.active[1].as_ref().unwrap().prepared_image.is_none());
    first_generation.cancelled.store(true, Ordering::Release);
    while worker.active[1].as_ref().unwrap().prepared_image.is_none() {
        assert!(std::time::Instant::now() < deadline);
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    assert!(worker.active[0].is_none());
    assert_eq!(processor.preparation_counts().prepared_images, 2);
    assert_eq!(
        worker.preparing_image,
        Some(worker.active[1].as_ref().unwrap().request)
    );
}

#[test]
fn park_and_device_error_teardown_release_prepared_image_slot_for_next_request() {
    use crate::frontend::images::{
        ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource, PreparedImageInput,
        RgbImage,
    };
    let make_worker = || {
        let mut fixture = Fixture::new();
        fixture.config.contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: 64,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![256],
            patch_features: 0,
        };
        fixture.config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
            include_str!("../../../tests/support/contracts/qwen38.json"),
        )
        .unwrap()
        .frontend;
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
        );
        let pixels = Arc::new(RgbImage::new(112, 112, vec![42; 112 * 112 * 3]).unwrap());
        let descriptor = PreparedImageInput::new(
            ImageInput {
                description: processor.describe_image(&pixels).unwrap(),
                source: ImageSource::Decoded(pixels),
            },
            10..26,
            0..16,
            processor.clone(),
        );
        (fixture, processor, descriptor)
    };

    // Case 1: parking an active request that already holds `prepared_image` must release
    // `worker.preparing_image` so the second multimodal request proceeds.
    let (fixture, processor, descriptor) = make_worker();
    let (sender, receiver) = mpsc::channel();
    let (mut first, _first_generation) = fixture.incoming(vec![0; 30], 4);
    first.prompt.conditioned_inputs = vec![descriptor.clone()];
    let (mut second, _second_generation) = fixture.incoming(vec![1; 30], 4);
    second.prompt.conditioned_inputs = vec![descriptor.clone()];
    sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.image_preparation = Some(ImagePreparation::new(None));
    let _ = worker.admit().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while worker.active[0].as_ref().unwrap().prepared_image.is_none() {
        assert!(std::time::Instant::now() < deadline);
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    let first_handle = worker.active[0].as_ref().unwrap().request;
    let second_handle = worker.active[1].as_ref().unwrap().request;
    assert_eq!(worker.preparing_image, Some(first_handle));
    assert!(worker.active[1].as_ref().unwrap().prepared_image.is_none());

    // Move slot 0 into Finishing via a completed Init step so `worker.park` executes cleanly
    // while `active[0].prepared_image` is populated.
    let step = worker.scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Init);
    assert!(step.lanes.iter().any(|lane| lane.request == first_handle));
    worker.scheduler.commit(&step, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            status: if lane.request == first_handle { 3 } else { 1 },
            error_code: if lane.request == first_handle { 1 } else { 0 },
            ..Default::default()
        };
    }
    worker
        .scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();

    worker.park(0, &[], 4).unwrap();
    assert!(worker.active[0].is_none());
    assert!(worker.admissions[0].is_none());
    assert_eq!(worker.preparing_image, None);

    while worker.active[1].as_ref().unwrap().prepared_image.is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "second VLM request deadlocked after park()"
        );
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    assert_eq!(worker.preparing_image, Some(second_handle));
    assert_eq!(processor.preparation_counts().prepared_images, 2);

    // Case 2: device error teardown in `publish()` while holding `prepared_image` must
    // release `worker.preparing_image` so the second multimodal request proceeds.
    let (fixture, processor, descriptor) = make_worker();
    let (sender, receiver) = mpsc::channel();
    let (mut first, mut first_generation) = fixture.incoming(vec![0; 30], 4);
    first.prompt.conditioned_inputs = vec![descriptor.clone()];
    let (mut second, _second_generation) = fixture.incoming(vec![1; 30], 4);
    second.prompt.conditioned_inputs = vec![descriptor];
    sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.image_preparation = Some(ImagePreparation::new(None));
    let _ = worker.admit().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while worker.active[0].as_ref().unwrap().prepared_image.is_none() {
        assert!(std::time::Instant::now() < deadline);
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    let first_handle = worker.active[0].as_ref().unwrap().request;
    let second_handle = worker.active[1].as_ref().unwrap().request;
    assert_eq!(worker.preparing_image, Some(first_handle));

    // Drive an Initialize step for slot 0 that completes with a device error (status = 3).
    let step = worker.scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Init);
    assert!(step.lanes.iter().any(|lane| lane.request == first_handle));
    worker.scheduler.commit(&step, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            status: if lane.request == first_handle { 3 } else { 1 },
            error_code: if lane.request == first_handle { 77 } else { 0 },
            ..Default::default()
        };
    }
    worker
        .scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();
    assert!(worker.publish().unwrap());
    assert!(worker.active[0].is_none());
    assert!(worker.admissions[0].is_none());
    assert_eq!(worker.preparing_image, None);
    assert!(matches!(
        first_generation.events.try_recv().unwrap(),
        GenerationEvent::Error(Error::Execution(ExecutionError::Device { code: 77 }))
    ));

    while worker.active[1].as_ref().unwrap().prepared_image.is_none() {
        assert!(
            std::time::Instant::now() < deadline,
            "second VLM request deadlocked after publish() error teardown"
        );
        let _ = worker.admit().unwrap();
        std::thread::yield_now();
    }
    assert_eq!(worker.preparing_image, Some(second_handle));
    assert_eq!(processor.preparation_counts().prepared_images, 2);
}

#[test]
fn clear_active_slot_retains_in_flight_preparing_image_until_stale_reply_arrives() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 8], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let _ = worker.admit().unwrap();
    let handle = worker.active[0].as_ref().unwrap().request;
    let (_job_tx, _job_rx) = mpsc::sync_channel::<ImagePreparationJob>(1);
    let (res_tx, res_rx) = mpsc::sync_channel::<ImagePreparationResult>(1);
    worker.image_preparation = Some(ImagePreparation {
        sender: Some(_job_tx),
        receiver: Some(res_rx),
        stop: Arc::new(AtomicBool::new(false)),
        thread: None,
    });
    // Simulate a job currently in flight on the background thread (prepared_image is None).
    worker.preparing_image = Some(handle);
    assert!(worker.active[0].as_ref().unwrap().prepared_image.is_none());
    worker.clear_active_slot(0);
    assert_eq!(worker.preparing_image, Some(handle));

    // When the stale reply finally arrives, complete_image_preparation clears preparing_image.
    res_tx
        .send((
            handle,
            Ok(Some(crate::frontend::images::ProcessedImages::default())),
        ))
        .unwrap();
    worker.complete_image_preparation().unwrap();
    assert_eq!(worker.preparing_image, None);
}

#[test]
fn worker_restores_conditioned_windows_with_fresh_generation_and_unchanged_sampling() {
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode};
    use crate::frontend::images::{
        ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource, PreparedImageInput,
        QwenImageSettings, RgbImage,
    };
    use crate::model::contract::{GraphContract, GraphOperation, InputIndexing, ValueSource};
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 512;
    fixture.config.prepared_sequence_tokens = 512;
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 1,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
        include_str!("../../../tests/support/contracts/qwen38.json"),
    )
    .unwrap()
    .frontend;
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    let mut bindings = vec![];
    let mut semantic = vec![];
    for (index, (name, source, dtype)) in [
        ("window_vision_slot", ValueSource::RequestSlot, Dtype::Int64),
        (
            "window_vision_generation",
            ValueSource::RequestGeneration,
            Dtype::Int64,
        ),
        (
            "window_vision_feature_slot",
            ValueSource::ImageFeatureSlot,
            Dtype::Int32,
        ),
        (
            "window_vision_feature_offset",
            ValueSource::ImageTensor,
            Dtype::Int32,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut binding = crate::model::testing::binding(name, source, InputIndexing::Scalar, 0, 0);
        if source == ValueSource::ImageTensor {
            binding.tensor = "vision_feature_offset".into();
        }
        semantic.push(binding);
        let nbytes = dtype.size();
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            address: 1_000_000 + index * 16,
            nbytes,
            dtype,
            shape: vec![1],
            strides: vec![1],
        });
        bindings.push(InputBinding {
            buffer_name: name.into(),
            host_offset: manifest.input_frame_bytes,
            nbytes,
        });
        manifest.input_frame_bytes += 16;
    }
    fixture.config.contract.graphs.push(GraphContract { tuned_bindings: vec![],
        graph: "Vision-1-256".into(),
        kind: GraphOperation::Vision,
        inputs: semantic,
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        outputs: vec![],
    });
    manifest.graphs.push(GraphDescriptor { grammar_delivery: false, tuned_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        name: "Vision-1-256".into(),
        kind: GraphKind::Vision,
        handle: 1,
        batch_capacity: 1,
        token_capacity: 256,
        prefill_capacity: 0,
        estimated_duration_ns: 1000,
        input_bindings: bindings,
        packed_token_capacity: 0,
        output_bindings: vec![],
        sampling_mode: SamplingMode::General,
    });
    let processor = Arc::new(
        ImageProcessor::load(
            ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 1024,
                max_pixels: 1024,
                position_side: 48,
                image_token_id: 248056,
                video_token_id: 248057,
            }),
            ImageLimits {
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut tokens = vec![0; 100];
    let mut data = PromptData {
        positions: (0..100).map(|n| [n; 3]).collect(),
        vision_token_indices: vec![-1; 100],
        ..Default::default()
    };
    let mut images = vec![];
    for (index, position) in [10, 40, 70].into_iter().enumerate() {
        let source = Arc::new(RgbImage::new(32, 32, vec![index as u8; 32 * 32 * 3]).unwrap());
        images.push(PreparedImageInput::new(
            ImageInput {
                description: processor.describe_image(&source).unwrap(),
                source: ImageSource::Decoded(source),
            },
            position..position + 1,
            index..index + 1,
            processor.clone(),
        ));
        tokens[position] = 248056;
        data.vision_token_indices[position] = index as i32;
    }
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming_for(tokens, 1, data);
    incoming.prompt.conditioned_inputs = images;
    incoming.prompt.sampling.seed = 1234567;
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities(&fixture.config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest.graphs)
        .unwrap();
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());
    worker.image_preparation = Some(ImagePreparation::new(None));
    let _ = worker.admit().unwrap();
    let original = worker.active[0].as_ref().unwrap().request;
    let mut sequence = 0;
    let mut rollovers = 0;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let _ = worker.admit().unwrap();
        assert!(
            std::time::Instant::now() < deadline,
            "conditioned worker stopped progressing"
        );
        let Some(step) = worker.scheduler.plan() else {
            std::thread::yield_now();
            continue;
        };
        sequence += 1;
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        if step.kind == GraphKind::Vision {
            let uploads = worker.inputs.as_ref().unwrap().uploads();
            assert_eq!(
                uploads
                    .iter()
                    .find(|upload| upload.buffer == "window_vision_feature_offset")
                    .unwrap()
                    .bytes,
                0i32.to_le_bytes()
            );
        }
        let sampled = (step.kind == GraphKind::Prefill
            && step.lanes[0].start_position + step.lanes[0].tokens as u64 == 100)
            .then_some(1);
        let frame = completion(&worker, &step, sequence, sampled);
        worker.complete(step.kind, frame).unwrap();
        let ready = worker.active[0].as_ref().is_some_and(|active| {
            worker
                .scheduler
                .request(active.request)
                .unwrap()
                .conditioned_window_ready()
        });
        worker.publish().unwrap();
        if ready {
            rollovers += 1;
            let active = worker.active[0].as_ref().unwrap();
            assert_eq!(active.request.generation, original.generation + rollovers);
            assert_eq!(
                worker.admissions[0].as_ref().unwrap().handle,
                active.request
            );
            assert_eq!(active.incoming.prompt.sampling.seed, 1234567);
            assert_eq!(active.carried.generated_tokens, 0);
            assert_eq!(
                worker
                    .scheduler
                    .request(active.request)
                    .unwrap()
                    .reused_prompt_tokens(),
                0
            );
            assert!(generation.events.try_recv().is_err());
        }
        if worker.active[0].is_none() {
            break;
        }
    }
    assert_eq!(rollovers, 2);
    assert_eq!(processor.preparation_counts().prepared_images, 3);
    assert_eq!(fixture.metrics.admitted.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.metrics.snapshot(false).prefill_tokens, 100);
}

#[test]
fn zero_output_budget_requires_prompt_scoring_at_both_admission_checks() {
    let fixture = Fixture::new();
    let (mut incoming, _generation) = fixture.incoming(vec![0, 1], 0);
    let config = &fixture.config;
    incoming.prompt.max_new_tokens = 0;
    assert!(crate::model::admission::validate_prompt(config, &incoming.prompt).is_err());
    incoming.prompt.prompt_logprobs = true;
    crate::model::admission::validate_prompt(config, &incoming.prompt).unwrap();
    let mut admission = crate::model::Admission::from_prompt(
        config,
        RequestHandle {
            slot: 0,
            generation: 1,
        },
        &incoming.prompt,
        false,
        false,
    )
    .unwrap();
    admission.prompt_logprobs = false;
    assert!(admission.validate(config).is_err());
}

#[test]
fn completed_copyout_retries_capacity_waiters_without_a_new_model_fence() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (sender, receiver) = mpsc::channel();
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 1);
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&incoming.prompt.tokens, &[]).unwrap();
    let mut worker = fixture.worker(receiver);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(host_hit(&history, 64))))));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Fetched {
            key: history.key_at(64).unwrap(),
            result: Ok(4096),
        });
    fake_store(&mut worker)
        .store_outcomes
        .push_back(flare_selene::StoreOutcome::Queued);
    worker.service_store().unwrap();
    let publication = fake_store(&mut worker).stored[0].clone();
    worker.scheduler.cancel(handle).unwrap();
    worker.active[0] = None;
    worker.service_store().unwrap();
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    let (incoming, _other_generation) = fixture.incoming(vec![1; 64], 1);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].blocked.is_some());
    let fence = worker.scheduler.completed();
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Stored {
            checkpoint: publication.id,
            key: publication.key,
            result: Ok(4096),
        });
    worker.service_store().unwrap();
    assert_eq!(worker.scheduler.completed(), fence);
    assert!(worker.pending[0].blocked.is_none());
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.pending.is_empty());
    assert_eq!(worker.scheduler.stats().active_requests, 1);
}

#[test]
fn native_prompt_rejects_invalid_requested_logprob_ids() {
    let mut fixture = Fixture::new();
    let (mut incoming, _generation) = fixture.incoming(vec![0, 1], 1);
    incoming.prompt.logprobs = true;
    incoming.prompt.logprob_token_ids = vec![0, 1];
    let validate = |config: &ModelConfig, prompt: &Prompt| {
        crate::model::admission::validate_prompt(config, prompt)
    };
    assert!(
        validate(&fixture.config, &incoming.prompt)
            .unwrap_err()
            .to_string()
            .contains("re-export")
    );
    fixture.config.logprob_token_id_capacity = crate::execution::MAX_LOGPROB_TOKEN_IDS;
    validate(&fixture.config, &incoming.prompt).unwrap();
    for ids in [
        vec![0, 0],
        vec![fixture.config.contract.vocabulary as u32],
        vec![0; 129],
    ] {
        incoming.prompt.logprob_token_ids = ids;
        assert!(validate(&fixture.config, &incoming.prompt).is_err());
    }
    incoming.prompt.logprob_token_ids = vec![0];
    incoming.prompt.logprobs = false;
    assert!(validate(&fixture.config, &incoming.prompt).is_err());
}

/// Create a ready checkpoint through the scheduler's inbound publication path,
/// then release its request so eviction policy can consider it.
fn unpinned_checkpoint(
    worker: &mut Worker<'_>,
    token: u32,
    end: usize,
) -> crate::cache::CheckpointId {
    let spec = RequestSpec {
        prompt: vec![token; end + 1],
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: 1,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let plan = worker.scheduler.plan_admission(&spec).unwrap();
    let key = plan.history().key_at(end as u64).unwrap();
    let pages = (end as u64 - plan.resident_tokens()) as usize / 64;
    let admitted = worker
        .scheduler
        .admit_planned(
            spec,
            plan,
            Some(crate::scheduler::InboundRequest {
                key,
                consumed_tokens: end as u64,
                pages,
            }),
        )
        .unwrap();
    worker.scheduler.finish_inbound(key, true).unwrap();
    let id = worker
        .scheduler
        .request(admitted.handle)
        .unwrap()
        .prefix()
        .unwrap();
    worker.scheduler.cancel(admitted.handle).unwrap();
    id
}

fn complete_store(worker: &mut Worker<'_>, id: crate::cache::CheckpointId, success: bool) {
    let key = worker.scheduler.cache().checkpoint(id).unwrap().prefix();
    fake_store(worker)
        .events
        .push_back(flare_selene::StoreEvent::Stored {
            checkpoint: id,
            key,
            result: if success {
                Ok(1)
            } else {
                Err("copy failed".into())
            },
        });
}

#[test]
fn queued_publication_copies_release_one_pin_on_success_or_failure() {
    for success in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.limits.pages = 128;
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store
            .store_outcomes
            .push_back(flare_selene::StoreOutcome::Queued);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 1);
        assert!(!has_copy(&mut worker, id));
        complete_store(&mut worker, id, success);
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
        assert_eq!(
            has_copy(&mut worker, id),
            success
        );
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
    }
}

#[test]
fn admission_proceeds_while_a_publication_copy_is_in_flight() {
    use flare_selene::StoreOutcome::*;
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.push_back(Queued);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 1);
    let (incoming, generation) = fixture.incoming(vec![1; 70], 4);
    worker.pending.push_back(incoming);
    let _ = worker.admit().unwrap();
    assert_eq!(worker.scheduler.stats().active_requests, 1);
    assert_eq!(pins(&worker, id), 1);
    complete_store(&mut worker, id, true);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 0);
    drop(generation);
}

#[test]
fn publication_copy_and_export_release_their_own_pins_in_either_completion_order() {
    use flare_selene::StoreOutcome::*;
    for export_first in [false, true] {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.pooled = true;
        store.store_outcomes.push_back(Queued);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        let key = worker.scheduler.cache().checkpoint(id).unwrap().prefix();
        fake_store(&mut worker)
            .events
            .push_back(export_request(1, key, id.value(), 0));
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 2);
        if export_first {
            fake_store(&mut worker).events.push_back(export_ended(1));
        } else {
            complete_store(&mut worker, id, true);
        }
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 1);
        if export_first {
            complete_store(&mut worker, id, true);
        } else {
            fake_store(&mut worker).events.push_back(export_ended(1));
        }
        fake_store(&mut worker).events.push_back(export_ended(1));
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
        assert!(has_copy(&mut worker, id));
        assert_eq!(fake_store(&mut worker).stored.len(), 1);
    }
}

#[test]
fn publication_copy_pins_survive_ancestor_compaction() {
    use flare_selene::StoreOutcome::*;
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 256;
    fixture.config.limits.snapshots = 2;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    worker.attach_store(Some(Box::new(store)));
    let a = unpinned_checkpoint(&mut worker, 0, 64);
    let b = unpinned_checkpoint(&mut worker, 0, 128);
    fake_store(&mut worker)
        .store_outcomes
        .extend([Present, Queued]);
    worker.service_store().unwrap();
    let original = fake_store(&mut worker).stored[1].clone();
    assert_eq!(original.id, b);
    assert_eq!(pins(&worker, b), 1);
    let (incoming, generation) = fixture.incoming(vec![1; 70], 4);
    let spec = RequestSpec {
        prompt: incoming.prompt.tokens.clone(),
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: 4,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let plan = worker.scheduler.plan_admission(&spec).unwrap();
    let key = plan.history().key_at(64).unwrap();
    worker
        .scheduler
        .admit_planned(
            spec,
            plan,
            Some(crate::scheduler::InboundRequest {
                key,
                consumed_tokens: 64,
                pages: 1,
            }),
        )
        .unwrap();
    assert!(worker.scheduler.cache().checkpoint(a).is_err());
    assert_eq!(pins(&worker, b), 1);
    assert_eq!(
        worker.scheduler.cache().page_chain(b).unwrap(),
        original.chain_pages
    );
    complete_store(&mut worker, b, true);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, b), 0);
    let notice = &fake_store(&mut worker).evicted[0];
    assert_eq!(notice.1.as_ref().unwrap().id, b);
    drop(generation);
}

#[test]
fn reoffer_counters_count_actual_store_calls_and_present_replies() {
    use flare_selene::StoreOutcome;
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([
        StoreOutcome::Present,
        StoreOutcome::Present,
        StoreOutcome::Queued,
    ]);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    worker.service_store().unwrap();
    for _ in 0..2 {
        worker.scheduler.reoffer_publication(id);
        worker.scheduler.reoffer_publication(id);
        worker.service_store().unwrap();
    }
    let metrics = worker.metrics.render();
    assert!(metrics.contains("flare_host_cache_reoffer_calls_total 2\n"));
    assert!(metrics.contains("flare_host_cache_reoffer_present_total 1\n"));
}

#[test]
fn a_present_publication_takes_no_pin() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store
        .store_outcomes
        .push_back(flare_selene::StoreOutcome::Present);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 0);
    assert!(has_copy(&mut worker, id));
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
}

fn has_copy(worker: &mut Worker<'_>, id: crate::cache::CheckpointId) -> bool {
    let key = worker.scheduler.cache().checkpoint(id).unwrap().prefix();
    fake_store(worker).copies.contains(&key)
}

#[test]
fn losing_a_host_copy_does_not_recopy_a_gpu_checkpoint() {
    use flare_selene::StoreOutcome;
    for outcome in [StoreOutcome::Present, StoreOutcome::Queued] {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.store_outcomes.push_back(outcome);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        if outcome == StoreOutcome::Queued {
            complete_store(&mut worker, id, true);
            worker.service_store().unwrap();
        }
        assert!(has_copy(&mut worker, id));
        fake_store(&mut worker).copies.clear();
        assert!(!worker.service_store().unwrap());
        assert!(!worker.service_store().unwrap());
        assert_eq!(fake_store(&mut worker).stored.len(), 1);
        assert_eq!(pins(&worker, id), 0);
    }
}

#[test]
fn publications_copy_immediately_even_without_gpu_pressure() {
    for pooled in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.limits.pages = 256;
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.pooled = pooled;
        store
            .store_outcomes
            .push_back(flare_selene::StoreOutcome::Queued);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        assert_eq!(fake_store(&mut worker).stored[0].id, id);
        assert_eq!(pins(&worker, id), 1);
        assert!(!worker.service_store().unwrap());
        assert_eq!(fake_store(&mut worker).stored.len(), 1);
        complete_store(&mut worker, id, true);
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
    }
}

#[test]
fn publication_retries_wait_for_progress_and_abandon_evicted_ids() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    for reason in [
        StoreReason::Inflight,
        StoreReason::Slabs,
        StoreReason::Queue,
        StoreReason::Budget,
    ] {
        let mut fixture = Fixture::new();
        fixture.config.limits.pages = 2;
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.store_outcomes.extend([Retry(reason), Queued]);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
        assert_eq!(worker.deferred_stores, [(id, reason)]);
        assert!(!worker.service_store().unwrap());
        assert_eq!(fake_store(&mut worker).stored.len(), 1);
        fake_store(&mut worker).progress += 1;
        worker.service_store().unwrap();
        assert!(worker.deferred_stores.is_empty());
        assert_eq!(pins(&worker, id), 1);
        assert_eq!(
            fixture.metrics.host_retry_success.load(Ordering::Relaxed),
            1
        );
        fake_store(&mut worker)
            .events
            .push_back(flare_selene::StoreEvent::Deferred {
                checkpoint: id,
                reason: reason,
            });
        worker.service_store().unwrap();
        assert_eq!(pins(&worker, id), 0);
        assert_eq!(worker.deferred_stores, [(id, reason)]);
        let spec = RequestSpec {
            prompt: vec![1; 70],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
        };
        worker.scheduler.admit(spec).unwrap();
        worker.service_store().unwrap();
        assert!(worker.deferred_stores.is_empty());
        assert_eq!(
            fixture.metrics.host_retry_abandoned[reason as usize].load(Ordering::Relaxed),
            1
        );
    }
}

#[test]
fn offload_gate_urgency_promotes_on_queue_slabs_and_pool_exports_only() {
    use flare_selene::{ExportId, StoreOutcome::*, StoreReason};
    use std::cell::RefCell;

    struct UrgencyProbeExecutor {
        manifest: ExecutionManifest,
        transitions: RefCell<Vec<bool>>,
    }

    impl RuntimeExecutor for UrgencyProbeExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool {
            false
        }
        fn next_fence(&self) -> Result<crate::cache::Fence> {
            Ok(crate::cache::Fence(1))
        }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<crate::cache::Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
            Ok(None)
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            0
        }
        fn has_copy_gate(&self) -> bool {
            true
        }
        fn set_offload_background_urgent(&self, urgent: bool) {
            self.transitions.borrow_mut().push(urgent);
        }
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 64;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let exec = UrgencyProbeExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
        transitions: RefCell::new(Vec::new()),
    };

    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Budget),
    ]);
    worker.attach_store(Some(Box::new(store)));

    // 1. Single active outbound capture with no queue/slab/export/VRAM pressure stays non-urgent
    //    (preserves low-concurrency decode isolation).
    let in_flight = unpinned_checkpoint(&mut worker, 0, 64);
    worker.service_store().unwrap();
    fake_store(&mut worker).outbound_in_flight = 1;
    assert_eq!(pins(&worker, in_flight), 1);
    assert_eq!(worker.store_outbound_in_flight, 1);
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    assert!(exec.transitions.borrow().is_empty());

    // 2. StoreReason::Queue backlog promotes urgency immediately while in_flight is pinned.
    let queued_retry = unpinned_checkpoint(&mut worker, 1, 64);
    worker.service_store().unwrap();
    assert_eq!(worker.deferred_stores, [(queued_retry, StoreReason::Queue)]);
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true]);

    // 3. Hysteresis: once promoted by queue saturation, urgency stays active while
    //    saturated outbound captures drain (store_outbound_in_flight > 0) and demotes
    //    cleanly once in-flight outbound captures finish draining (0), even if only
    //    Budget deferrals remain.
    worker.store_outbound_in_flight = 4;
    worker.deferred_stores.clear();
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true]);

    worker.store_outbound_in_flight = 1;
    let budget_retry = unpinned_checkpoint(&mut worker, 2, 64);
    worker.service_store().unwrap();
    assert_eq!(worker.deferred_stores, [(budget_retry, StoreReason::Budget)]);
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true]);

    worker.store_outbound_in_flight = 0;
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true, false]);

    // 4. Budget-only deferral while outbound_in_flight > 0 never promotes urgency,
    //    whereas StoreReason::Slabs while GPU D2H is actively pinned promotes urgency.
    worker.store_outbound_in_flight = 1;
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    worker.deferred_stores = vec![(budget_retry, StoreReason::Slabs)];
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true, false, true]);

    // 5. Draining in-flight outbound captures demotes; an active remote pool export
    //    promotes urgency even when store_outbound_in_flight == 0.
    worker.deferred_stores.clear();
    worker.store_outbound_in_flight = 0;
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    worker.exports.insert(ExportId(1), in_flight);
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true, false, true, false, true]);

    // 6. Once the export ends and the pinned copy finishes, urgency demotes cleanly.
    worker.exports.clear();
    worker.scheduler.unpin_checkpoint(in_flight).unwrap();
    worker.store_outbound_in_flight = 0;
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    assert_eq!(
        *exec.transitions.borrow(),
        vec![true, false, true, false, true, false]
    );
}

#[test]
fn offload_gate_urgency_releases_after_background_demotion_without_host_store() {
    use std::cell::RefCell;

    struct UrgencyProbeExecutor {
        manifest: ExecutionManifest,
        transitions: RefCell<Vec<bool>>,
    }

    impl RuntimeExecutor for UrgencyProbeExecutor {
        fn manifest(&self) -> &ExecutionManifest { &self.manifest }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool { false }
        fn next_fence(&self) -> Result<Fence> { Ok(Fence(1)) }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> { Ok(None) }
        fn park(&self) -> bool { false }
        fn outstanding(&self) -> usize { 0 }
        fn has_copy_gate(&self) -> bool { true }
        fn set_offload_background_urgent(&self, urgent: bool) {
            self.transitions.borrow_mut().push(urgent);
        }
        fn close(&mut self) -> Shutdown { Shutdown { drained: true, error: None } }
    }

    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    assert!(worker.store.is_none());
    worker.scheduler.set_device_pages(4);
    let exec = UrgencyProbeExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
        transitions: RefCell::new(Vec::new()),
    };
    let cp = unpinned_checkpoint(&mut worker, 3, 64);

    // Idle gate stays non-urgent.
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);

    // A background demotion pins `cp` while an admission waits on it: urgency rises.
    let batch = worker
        .scheduler
        .begin_device_demotion_batch_excluding(1, None)
        .unwrap()
        .unwrap();
    assert_eq!(batch.plans[0].checkpoint, cp);
    worker.kv_migration = Some(InFlightKvMigration::Demotion {
        batch,
        priority: crate::offload::OffloadPriority::Background,
    });
    let (mut waiting, _generation) = fixture.incoming(vec![5; 64], 1);
    waiting.blocked = Some(AdmissionBlock::KvMigration);
    worker.pending.push_back(waiting);
    worker.update_offload_gate_urgency(&exec);
    assert!(worker.offload_background_urgent);

    // Once the demotion commits and nothing else is in flight, urgency must fall again.
    let Some(InFlightKvMigration::Demotion { batch, .. }) = worker.kv_migration.take() else {
        unreachable!();
    };
    assert_eq!(worker.scheduler.commit_device_demotion_batch_lenient(batch).unwrap(), 1);
    worker.clear_kv_migration_blocks();
    worker.update_offload_gate_urgency(&exec);
    assert!(!worker.offload_background_urgent);
    assert_eq!(*exec.transitions.borrow(), vec![true, false]);
}

#[test]
fn queue_retry_promotion_preserves_ancestor_order_and_reoffers() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 1024;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 16;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    // Defer a shared-prefix parent (64t) and child (256t) on Queue.
    // Because `parent` returns Retry(Queue), `child` is transitively deferred in
    // the same pass without calling `store.store(&child)` ahead of its parent.
    store.store_outcomes.push_back(Retry(StoreReason::Queue));
    worker.attach_store(Some(Box::new(store)));
    let parent = unpinned_checkpoint(&mut worker, 7, 64);
    let child = unpinned_checkpoint(&mut worker, 7, 256);
    let child_pub = worker.scheduler.publication(child).unwrap();
    let parent_key = worker.scheduler.cache().checkpoint(parent).unwrap().prefix();
    assert!(child_pub.ancestors.contains(&parent_key));
    worker.service_store().unwrap();
    assert_eq!(
        fake_store(&mut worker)
            .stored
            .iter()
            .map(|p| p.id)
            .collect::<Vec<_>>(),
        [parent]
    );
    assert_eq!(
        worker.deferred_stores,
        [(parent, StoreReason::Queue), (child, StoreReason::Queue)]
    );

    // Next progress tick: an unrelated fresh arrival joins the queue.
    // Promotion targets the 256t chain but resolves to its rootmost pending
    // ancestor (`parent`) so `parent` runs first, strictly before `child`.
    fake_store(&mut worker).stored.clear();
    fake_store(&mut worker).progress += 1;
    fake_store(&mut worker).store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Queue),
    ]);
    let fresh1 = unpinned_checkpoint(&mut worker, 2, 128);
    worker.service_store().unwrap();
    let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted, [parent, fresh1, child]);
    assert_eq!(pins(&worker, parent), 1);
    assert_eq!(pins(&worker, child), 0);

    // Alternation fairness: after promoting `parent`, the next slot goes to an
    // ordinary publication (`fresh2`), which re-arms promotion.
    fake_store(&mut worker).stored.clear();
    fake_store(&mut worker).progress += 1;
    fake_store(&mut worker).store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Queue),
    ]);
    let fresh2 = unpinned_checkpoint(&mut worker, 3, 64);
    worker.service_store().unwrap();
    let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted[0], fresh2);

    // Re-armed promotion now picks `child` (256t, no pending ancestor left)
    // ahead of `fresh3` and `fresh1` (128t).
    fake_store(&mut worker).stored.clear();
    fake_store(&mut worker).progress += 1;
    fake_store(&mut worker).store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Queue),
    ]);
    let fresh3 = unpinned_checkpoint(&mut worker, 4, 64);
    worker.service_store().unwrap();
    let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted[0], child);
    assert_eq!(pins(&worker, child), 1);
    let _ = fresh3;
}

#[test]
fn reoffered_queue_retry_keeps_ancestor_order_and_beats_shallower_retry() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 1024;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 16;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store
        .store_outcomes
        .extend([Retry(StoreReason::Queue), Retry(StoreReason::Queue)]);
    worker.attach_store(Some(Box::new(store)));
    let deep = unpinned_checkpoint(&mut worker, 11, 256);
    let shallow = unpinned_checkpoint(&mut worker, 12, 64);
    worker.service_store().unwrap();
    assert_eq!(
        worker.deferred_stores,
        [(deep, StoreReason::Queue), (shallow, StoreReason::Queue)]
    );

    // Re-offering `deep` sets `fresh = true` while preserving `prior_retry = Some(Queue)`.
    // Promotion must not exclude `deep` or let `shallow` preempt it.
    worker.scheduler.reoffer_publication(deep);
    fake_store(&mut worker).stored.clear();
    fake_store(&mut worker).progress += 1;
    fake_store(&mut worker).store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Queue),
    ]);
    let fresh_other = unpinned_checkpoint(&mut worker, 13, 64);
    worker.service_store().unwrap();
    let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted[0], deep);
    let _ = fresh_other;

    // Now simulate a fresh parent (like a compaction heir) published in the same
    // tick ahead of a re-offered child that already has `prior_retry = Some(Queue)`:
    // the parent must still be submitted before its child.
    let mut worker2 = fixture.worker(mpsc::channel().1);
    let mut store2 = FakeStore::new(None);
    store2.store_outcomes.push_back(Retry(StoreReason::Queue));
    worker2.attach_store(Some(Box::new(store2)));
    let heir = unpinned_checkpoint(&mut worker2, 15, 64);
    let heir_child = unpinned_checkpoint(&mut worker2, 15, 256);
    worker2.service_store().unwrap();
    // Keep only `heir_child` in deferred_stores and publish `fresh_unrelated` + re-offer
    // `heir` (fresh, no prior_retry) before `heir_child` (fresh + prior_retry=Queue).
    worker2.deferred_stores = vec![(heir_child, StoreReason::Queue)];
    let fresh_unrelated = unpinned_checkpoint(&mut worker2, 16, 64);
    worker2.scheduler.reoffer_publication(heir);
    worker2.scheduler.reoffer_publication(heir_child);
    fake_store(&mut worker2).stored.clear();
    fake_store(&mut worker2).progress += 1;
    fake_store(&mut worker2).store_outcomes.extend([
        Queued,
        Retry(StoreReason::Queue),
        Retry(StoreReason::Queue),
    ]);
    worker2.service_store().unwrap();
    let submitted2: Vec<_> = fake_store(&mut worker2).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted2, [heir, fresh_unrelated, heir_child]);
}

#[test]
fn three_level_chain_child_only_reoffer_preserves_full_ancestor_order() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 1024;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 16;
    for yield_latch in [false, true] {
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.store_outcomes.push_back(Retry(StoreReason::Queue));
        worker.attach_store(Some(Box::new(store)));
        let a = unpinned_checkpoint(&mut worker, 21, 64);
        let b = unpinned_checkpoint(&mut worker, 21, 128);
        let c = unpinned_checkpoint(&mut worker, 21, 256);
        worker.service_store().unwrap();
        assert_eq!(
            worker.deferred_stores,
            [
                (a, StoreReason::Queue),
                (b, StoreReason::Queue),
                (c, StoreReason::Queue),
            ]
        );

        // First, re-offer ONLY `c` WITHOUT advancing store progress (`retry == false`):
        // its deferred parents `a` and `b` stay carried over in `waiting`, so `c` must
        // NOT reach `store.store` and must remain unpinned.
        worker.yield_capture_priority = yield_latch;
        worker.scheduler.reoffer_publication(c);
        fake_store(&mut worker).stored.clear();
        worker.service_store().unwrap();
        assert!(
            fake_store(&mut worker).stored.is_empty(),
            "child-only reoffer without store progress must not submit ahead of deferred ancestors (yield_latch={yield_latch})"
        );
        assert_eq!(pins(&worker, c), 0);
        assert_eq!(
            worker.deferred_stores,
            [
                (a, StoreReason::Queue),
                (b, StoreReason::Queue),
                (c, StoreReason::Queue),
            ]
        );

        // Next, re-offer ONLY `c` WITH store progress (`retry == true`) so
        // `take_publications()` produces `[c]` before `deferred_stores` adds `[a, b]`.
        // Regardless of whether the fairness latch is armed, the store must receive
        // `[a, b, c]` in strict topological order.
        worker.yield_capture_priority = yield_latch;
        worker.scheduler.reoffer_publication(c);
        fake_store(&mut worker).stored.clear();
        fake_store(&mut worker).progress += 1;
        fake_store(&mut worker)
            .store_outcomes
            .extend([Queued, Queued, Queued]);
        worker.service_store().unwrap();
        let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
        assert_eq!(submitted, [a, b, c], "yield_latch={yield_latch}");
    }
}

#[test]
fn slabs_blocked_parent_defers_descendant_in_same_pass() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 1024;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 16;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.push_back(Retry(StoreReason::Slabs));
    worker.attach_store(Some(Box::new(store)));
    let parent = unpinned_checkpoint(&mut worker, 25, 64);
    let child = unpinned_checkpoint(&mut worker, 25, 256);
    worker.service_store().unwrap();
    assert_eq!(
        worker.deferred_stores,
        [(parent, StoreReason::Slabs), (child, StoreReason::Slabs)]
    );

    // Block `parent` at `can_retry_slabs` and give `child` a Queue retry reason
    // alongside an unrelated fresh arrival. `parent` and `child` must stay
    // deferred while only `unrelated` reaches `store.store`.
    worker.deferred_stores = vec![(parent, StoreReason::Slabs), (child, StoreReason::Queue)];
    fake_store(&mut worker).retry_slabs_ready = Some(HashSet::new());
    fake_store(&mut worker).stored.clear();
    fake_store(&mut worker).progress += 1;
    fake_store(&mut worker).store_outcomes.push_back(Queued);
    let unrelated = unpinned_checkpoint(&mut worker, 26, 64);
    worker.service_store().unwrap();
    let submitted: Vec<_> = fake_store(&mut worker).stored.iter().map(|p| p.id).collect();
    assert_eq!(submitted, [unrelated]);
    assert_eq!(
        worker.deferred_stores,
        [(parent, StoreReason::Slabs), (child, StoreReason::Queue)]
    );
}

#[test]
fn publication_losses_classify_oversize_and_copy_failure() {
    use flare_selene::StoreOutcome;
    for (outcome, reason) in [(StoreOutcome::Oversize, 4), (StoreOutcome::Queued, 5)] {
        let fixture = Fixture::new();
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let mut store = FakeStore::new(None);
        store.store_outcomes.push_back(outcome);
        worker.attach_store(Some(Box::new(store)));
        let id = unpinned_checkpoint(&mut worker, 0, 64);
        worker.service_store().unwrap();
        if outcome == StoreOutcome::Queued {
            complete_store(&mut worker, id, false);
            worker.service_store().unwrap();
        }
        assert_eq!(
            fixture.metrics.host_retry_abandoned[reason].load(Ordering::Relaxed),
            1
        );
        assert_eq!(pins(&worker, id), 0);
    }
}

#[test]
fn unprofitable_store_outcome_unpins_without_deferring_and_populates_prefill_saved_ns() {
    use flare_selene::StoreOutcome;
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // Seed a measured prefill duration and poison the cold EMA fallback so the test proves
    // publication uses `estimate_prefill_delta_ns` rather than `worker.prefill_rate`.
    set_measured_prefill_ns(&fixture, &mut worker, 12_345_678);
    worker.prefill_rate = 0.001;
    let expected_saved_ns = worker
        .scheduler
        .estimate_prefill_delta_ns(64, 0, 64, false, &[], &[])
        .expect("measured prefill timing must produce an exact delta");
    assert_eq!(expected_saved_ns, 12_345_678);
    let mut store = FakeStore::new(None);
    store.store_outcomes.push_back(StoreOutcome::Unprofitable);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 0);
    assert!(worker.deferred_stores.is_empty());
    let stored = &fake_store(&mut worker).stored;
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].prefill_saved_ns, expected_saved_ns);
    for abandoned in &fixture.metrics.host_retry_abandoned {
        assert_eq!(abandoned.load(Ordering::Relaxed), 0);
    }
    let rendered = fixture.metrics.render();
    assert!(rendered.contains("flare_host_cache_store_reasons_total{reason=\"unprofitable\"} 1\n"));
}


#[test]
fn local_copyout_defers_without_a_pin_until_pending_admission_headroom_returns() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    fixture.config.limits.max_sequence_tokens = 192;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.push_back(flare_selene::StoreOutcome::Queued);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    let (incoming, _generation) = fixture.incoming(vec![9; 150], 4);
    worker.pending.push_back(incoming);
    assert!(worker.service_store().unwrap());
    assert!(fake_store(&mut worker).stored.is_empty());
    assert_eq!(pins(&worker, id), 0);
    assert_eq!(worker.deferred_copyouts, [id]);
    assert_eq!(fixture.metrics.copyout_headroom_deferrals.load(Ordering::Relaxed), 1);
    assert!(!worker.service_store().unwrap());
    assert_eq!(fixture.metrics.copyout_headroom_deferrals.load(Ordering::Relaxed), 1);
    worker.pending.clear();
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    assert_eq!(pins(&worker, id), 1);
    assert!(worker.deferred_copyouts.is_empty());
    complete_store(&mut worker, id, true);
    worker.service_store().unwrap();
    assert_eq!(pins(&worker, id), 0);
}

#[test]
fn local_copyout_discards_an_evicted_unpinned_deferral() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    fixture.config.limits.max_sequence_tokens = 192;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker.attach_store(Some(Box::new(FakeStore::new(None))));
    let id = unpinned_checkpoint(&mut worker, 0, 64);
    let (incoming, _generation) = fixture.incoming(vec![9; 150], 4);
    worker.pending.push_back(incoming);
    worker.service_store().unwrap();
    assert_eq!(worker.deferred_copyouts, [id]);
    let _ = worker.admit().unwrap();
    assert!(worker.scheduler.cache().checkpoint(id).is_err());
    worker.service_store().unwrap();
    assert!(worker.deferred_copyouts.is_empty());
    assert!(fake_store(&mut worker).stored.is_empty());
}


#[test]
fn local_copyout_rechecks_headroom_after_each_queued_pin() {
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 3;
    fixture.config.limits.max_sequence_tokens = 192;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([flare_selene::StoreOutcome::Queued; 2]);
    worker.attach_store(Some(Box::new(store)));
    let first = unpinned_checkpoint(&mut worker, 0, 64);
    let second = unpinned_checkpoint(&mut worker, 1, 64);
    let (incoming, _generation) = fixture.incoming(vec![9; 70], 1);
    worker.pending.push_back(incoming);
    worker.service_store().unwrap();
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    assert_eq!(fake_store(&mut worker).stored[0].id, first);
    assert_eq!(pins(&worker, first), 1);
    assert_eq!(pins(&worker, second), 0);
    assert_eq!(worker.deferred_copyouts, [second]);
    // Queuing `first` mutated observational cached_pages_pinned/cached_pages_idle
    // counters, which must not invalidate copyout_resources or spuriously retry
    // `deferred_copyouts` before any real headroom changes.
    assert_eq!(worker.scheduler.stats().cached_pages_pinned, 1);
    let saved_resources = worker.copyout_resources;
    assert_eq!(
        saved_resources,
        Some(CopyoutResources::capture(
            &worker.scheduler,
            worker.exports.len(),
            &worker.parked,
            &worker.pending,
        ))
    );
    worker.service_store().unwrap();
    assert_eq!(worker.copyout_resources, saved_resources);
    assert_eq!(fake_store(&mut worker).stored.len(), 1);
    assert_eq!(pins(&worker, second), 0);
    assert_eq!(worker.deferred_copyouts, [second]);
    complete_store(&mut worker, first, true);
    worker.service_store().unwrap();
    assert_eq!(fake_store(&mut worker).stored.len(), 2);
    assert_eq!(pins(&worker, second), 1);
}

fn enable_core_parameter(config: &mut ModelConfig) {
    config.contract.core_parameters = vec![crate::model::contract::CoreParameter {
        name: "gain".into(),
        default_value: 0.,
        range: Some(crate::model::contract::CoreParameterRange {
            min: 0.,
            max: 1.,
        }),
    }];
    for graph in &mut config.contract.graphs {
        if !matches!(
            graph.kind,
            crate::model::contract::GraphOperation::Prefill
                | crate::model::contract::GraphOperation::TerminalPrefill
                | crate::model::contract::GraphOperation::ScoredPrefill
                | crate::model::contract::GraphOperation::Resume
                | crate::model::contract::GraphOperation::Decode
                | crate::model::contract::GraphOperation::Speculative
                | crate::model::contract::GraphOperation::Mixed
        ) {
            continue;
        }
        let mut binding = crate::model::testing::binding(
            "request_gain",
            crate::model::contract::ValueSource::CoreParameter,
            crate::model::contract::InputIndexing::RequestRow,
            0,
            0,
        );
        binding.parameter = "gain".into();
        graph.inputs.push(binding);
    }
}

#[test]
fn core_parameter_pool_lookup_retry_preserves_declared_history_and_value() {
    let mut fixture = Fixture::new();
    fixture.config.contract = crate::model::testing::metadata();
    enable_core_parameter(&mut fixture.config);
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![7; 70], 2);
    incoming.prompt.core_parameters =
        std::collections::BTreeMap::from([("gain".into(), 0.75)]);

    let mut parameter_history = crate::cache::PrefixHistory::with_core_parameters(
        fixture.config.identity,
        [("gain", 0.75)],
    );
    parameter_history.append(&incoming.prompt.tokens, &[]).unwrap();
    let mut default_history = crate::cache::PrefixHistory::new(fixture.config.identity);
    default_history.append(&incoming.prompt.tokens, &[]).unwrap();
    assert_ne!(parameter_history.key_at(64), default_history.key_at(64));

    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(Some(host_hit(&parameter_history, 64)));
    store.pooled = true;
    store.refused_lookups = 1;
    worker.attach_store(Some(Box::new(store)));

    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let live = worker.scheduler.request(handle).unwrap();
    assert_eq!(
        (live.phase, live.reused_prompt_tokens()),
        (RequestPhase::Inbound, 64)
    );
    assert_eq!(live.core_parameters()["gain"], 0.75);
    let store = fake_store(&mut worker);
    assert_eq!(store.begun, vec![70, 70]);
    assert_eq!(store.tickets_seen, vec![true]);
    assert_eq!(store.fetched.len(), 1);
}

#[test]
fn core_parameter_preemption_preserves_prefix_identity_and_packed_value_on_forward_step() {
    let mut fixture = Fixture::new();
    fixture.config.contract = crate::model::testing::metadata();
    enable_core_parameter(&mut fixture.config);
    fixture.config.prepared_sequence_tokens = 4096;
    fixture.config.limits.max_sequence_tokens = 4096;
    fixture.config.limits.pages = 6;
    fixture.config.limits.max_active = 2;
    let page_tokens = crate::model::scheduler_capabilities(&fixture.config).page_tokens;
    let budget = (page_tokens * 4) as u32;
    let data = |count: usize| PromptData {
        positions: (0..count).map(|position| [position as i64; 3]).collect(),
        vision_token_indices: vec![-1; count],
        ..Default::default()
    };
    let (sender, receiver) = mpsc::channel();
    let (mut first, mut first_generation) = fixture.incoming_for(vec![3; 60], budget, data(60));
    let (mut second, mut second_generation) = fixture.incoming_for(vec![5; 60], budget, data(60));
    let parameters = std::collections::BTreeMap::from([("gain".into(), 0.75)]);
    first.prompt.core_parameters = parameters.clone();
    second.prompt.core_parameters = parameters.clone();
    sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
    let mut worker = fixture.worker_for(receiver);
    let manifest = crate::model::testing::manifest(&fixture.config);
    worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());
    let mut graphs = manifest.graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if graph.kind == GraphKind::Snapshot {
            10
        } else {
            1000
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));

    let mut sequence = 0;
    while worker.parked.is_empty() {
        sequence += 1;
        assert!(sequence < (page_tokens * 8) as u64);
        let step = worker.plan().unwrap().0.unwrap();
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let sample = match step.kind {
            GraphKind::Decode | GraphKind::Resume => Some(1),
            GraphKind::Prefill => {
                let lane = &step.lanes[0];
                let live = worker.scheduler.request(lane.request).unwrap();
                (lane.start_position as usize + lane.tokens == live.prompt_tokens).then_some(1)
            }
            _ => None,
        };
        let mut frame = completion(&worker, &step, sequence, sample);
        frame.timing.gpu_ns[0] = Some(if step.kind == GraphKind::Snapshot {
            10
        } else {
            1000
        });
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
        while first_generation.events.try_recv().is_ok() {}
        while second_generation.events.try_recv().is_ok() {}
    }
    let (parked_incoming, _) = worker.parked.front().unwrap();
    assert_eq!(parked_incoming.prompt.core_parameters, parameters);
    let parked_tokens = parked_incoming.prompt.tokens.clone();

    let request = RequestSpec {
        prompt: parked_tokens,
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: 1,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let running = worker
        .active
        .iter()
        .flatten()
        .map(|active| active.request)
        .collect::<Vec<_>>();
    worker.retire(&running).unwrap();
    assert!(worker.scheduler.plan_admission(&request).is_err());
    let other_parameters = std::collections::BTreeMap::from([("gain".into(), 0.25f32)]);
    assert_eq!(
        worker
            .scheduler
            .plan_admission_with_core_parameters(&request, &other_parameters)
            .unwrap()
            .resident_tokens(),
        0
    );
    assert!(
        worker
            .scheduler
            .plan_admission_with_core_parameters(&request, &parameters)
            .unwrap()
            .resident_tokens()
            > 0
    );

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.parked.is_empty());
    let active = worker.active.iter().flatten().next().unwrap();
    let readmitted = active.request;
    assert!(worker.scheduler.request(readmitted).unwrap().reused_prompt_tokens() > 0);
    sequence += 1;
    let restore = worker.plan().unwrap().0.unwrap();
    assert_eq!(restore.kind, GraphKind::Restore);
    worker.reserve_and_pack(&restore, Fence(sequence)).unwrap();
    assert!(
        !worker
            .inputs
            .as_ref()
            .unwrap()
            .uploads()
            .iter()
            .any(|upload| upload.buffer == "request_gain")
    );
    let mut frame = completion(&worker, &restore, sequence, None);
    frame.timing.gpu_ns[0] = Some(1000);
    worker.complete(restore.kind, frame).unwrap();
    worker.publish().unwrap();

    sequence += 1;
    let forward = worker.plan().unwrap().0.unwrap();
    assert!(matches!(
        forward.kind,
        GraphKind::Resume | GraphKind::Prefill | GraphKind::Decode
    ));
    worker.reserve_and_pack(&forward, Fence(sequence)).unwrap();
    let upload = worker
        .inputs
        .as_ref()
        .unwrap()
        .uploads()
        .into_iter()
        .find(|upload| {
            upload.buffer == "request_gain" && upload.offset == readmitted.slot as usize * 4
        })
        .unwrap();
    assert_eq!(upload.bytes, 0.75f32.to_le_bytes());
}

#[test]
fn worker_park_clears_stale_pool_plan_and_lookup() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    let withdrawn = store.withdrawn.clone();
    worker.attach_store(Some(Box::new(store)));

    let (mut incoming, _generation) = fixture.incoming(vec![1, 2], 1);
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 2));
    worker.enqueue(vec![incoming]);
    assert_eq!(worker.pending.len(), 1);
    assert!(worker.pending[0].pool_plan.is_some());
    assert!(worker.pending[0].pool_lookup.is_some());
    assert_eq!(
        worker.pending[0]
            .pool_plan
            .as_ref()
            .unwrap()
            .history()
            .token_count(),
        2
    );

    // Expire the lookup grace window so the request admits while its pending ticket stays attached.
    worker.pending[0].pool_lookup_started =
        Some(std::time::Instant::now() - std::time::Duration::from_secs(60));
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let slot = worker
        .active
        .iter()
        .position(Option::is_some)
        .expect("request admitted");
    assert!(
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .pool_plan
            .is_some(),
        "precondition: pending pool plan survives admission"
    );
    assert!(
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .pool_lookup
            .is_some(),
        "precondition: pending pool lookup survives admission"
    );

    // Drive the single-token reasoning pass so publish() triggers a forced reasoning cut and
    // calls Worker::park while the pre-admission pending pool_plan/pool_lookup are still attached.
    let mut sequence = 0;
    budget_pass(&mut worker, &mut sequence, &[3]);
    assert_eq!(worker.parked.len(), 1);
    let parked_incoming = &worker.parked[0].0;
    assert_eq!(parked_incoming.prompt.tokens, vec![1, 2, 3, 4]);
    assert_eq!(
        parked_incoming
            .pool_plan
            .as_ref()
            .expect("fresh pool plan for extended prompt")
            .history()
            .token_count(),
        4,
        "parked request must not retain the pre-park 2-token PrefixHistory"
    );
    assert_eq!(
        withdrawn.load(Ordering::Relaxed),
        1,
        "stale pre-park lookup ticket must be dropped on park"
    );
}

#[test]
fn speculative_host_stop_truncates_burst_and_reports_observed_token_count() {
    for (stop_string, output_limit) in [(false, 16), (true, 16), (false, 5), (true, 5)] {
        let mut fixture = Fixture::new();
        fixture.config.speculative_widths = vec![1, 8];
        fixture.config.speculative_fixed_width = Some(8);
        let (sender, receiver) = mpsc::channel();
        // Fixture vocabulary: 0="a", 1="b", 2="c", 3="d", 4="x", 5="<eos>".
        let (mut incoming, mut generation) = fixture.incoming(vec![0, 1, 2, 3], output_limit);
        if stop_string {
            incoming.prompt.stop_strings = vec!["ab".to_owned()];
        } else {
            incoming.prompt.stop_sequences = vec![vec![1]];
        }
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.enable_speculation(&[1, 8]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(8)).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(2));
        advance(&mut worker, GraphKind::Snapshot, 3, None);

        let step = planned(&mut worker, GraphKind::Speculative, 4);
        assert_eq!(step.token_capacity, 8);
        assert_eq!(step.lanes[0].tokens, if output_limit == 5 { 4 } else { 8 });
        assert!(!step.requires_feedback);

        let live = worker.scheduler.request(step.lanes[0].request).unwrap();
        let mut frame = completion(&worker, &step, 4, Some(3));
        let record = &mut frame.records[live.handle.slot as usize];
        record.consumed_tokens = live.consumed_tokens as i64 + 4;
        record.generated_tokens = live.generated_tokens as i64 + 4;
        record.status = if output_limit == 5 { 2 } else { 1 };
        let mut burst = vec![-1; 16];
        burst[..4].copy_from_slice(&[0, 1, 2, 3]);
        record.vector = Some(crate::execution::TokenVector {
            verification_width: step.token_capacity as i64,
            offered_drafts: step.lanes[0].tokens as i64 - 1,
            emitted_count: 4,
            accepted_drafts: 3,
            draft_cache_consumed: record.consumed_tokens - 1,
            tokens: burst,
            ..Default::default()
        });
        worker.complete(GraphKind::Speculative, frame).unwrap();

        let mut observed = Vec::new();
        let mut emitted_tokens = Vec::new();
        let mut emitted_pieces = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::ObservedToken { token, .. } => observed.push(token),
                GenerationEvent::Token(token) => emitted_tokens.push(token),
                GenerationEvent::Protocol(pieces) => emitted_pieces.extend(pieces),
                GenerationEvent::Finished {
                    generated_tokens,
                    reason,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    assert!(finished.is_none(), "duplicate Finished event");
                    finished = Some((generated_tokens, reason, termination, stop_sequence));
                }
                other => panic!("unexpected generation event: {other:?}"),
            }
        }
        assert_eq!(observed, vec![2, 0, 1]);
        if stop_string {
            assert_eq!(
                emitted_pieces,
                vec![
                    crate::output::Piece::Token(2),
                    crate::output::Piece::Text("c".to_owned()),
                ]
            );
            assert!(emitted_tokens.is_empty());
        } else {
            assert_eq!(emitted_tokens, vec![2, 0]);
            assert!(emitted_pieces.is_empty());
        }
        assert_eq!(
            finished,
            Some((
                3,
                "stop",
                crate::output::Termination::UserStop,
                if stop_string {
                    Some("ab".to_owned())
                } else {
                    None
                },
            ))
        );
        assert_finish_counts(&worker.metrics.render(), &[("stop_sequence", 1)]);
        assert!(worker.active.iter().all(Option::is_none));
        assert_eq!(worker.scheduler.stats().active_requests, 0);
        assert!(worker.plan().unwrap().0.is_none());
    }
}

#[test]
fn pipelined_speculative_host_stop_retires_in_flight_frame_without_leaking_output_or_snapshot() {
    for stop_string in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.speculative_widths = vec![1, 8];
        fixture.config.speculative_fixed_width = Some(8);
        let (sender, receiver) = mpsc::channel();
        // Fixture vocabulary: 0="a", 1="b", 2="c", 3="d", 4="x", 5="<eos>".
        let (mut incoming, mut generation) = fixture.incoming(vec![0, 1, 2, 3], 32);
        if stop_string {
            incoming.prompt.stop_strings = vec!["ab".to_owned()];
        } else {
            incoming.prompt.stop_sequences = vec![vec![1]];
        }
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
        let mut worker = fixture.worker(receiver);
        let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
        for graph in &mut graphs {
            graph.estimated_duration_ns = 10_000_000_000;
        }
        worker.scheduler.measured_graph_durations(&graphs).unwrap();
        worker.scheduler.enable_speculation(&[1, 8]).unwrap();
        worker.scheduler.fixed_speculative_width(Some(8)).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(2));
        advance(&mut worker, GraphKind::Snapshot, 3, None);

        // Two speculative frames pipeline concurrently for a host-stop request.
        let first = planned(&mut worker, GraphKind::Speculative, 4);
        assert_eq!(first.token_capacity, 8);
        assert_eq!(first.lanes[0].tokens, 8);
        assert!(!first.requires_feedback);

        let second = planned(&mut worker, GraphKind::Speculative, 5);
        assert_eq!(second.token_capacity, 8);
        assert_eq!(second.lanes[0].tokens, 8);
        assert!(!second.requires_feedback);
        let free_while_active = worker.scheduler.free_page_count();

        let live = worker.scheduler.request(first.lanes[0].request).unwrap();
        let slot = live.handle.slot as usize;
        let consumed_before = live.consumed_tokens as i64;
        let generated_before = live.generated_tokens as i64;

        // Frame 1 hits the host stop mid-burst (at token 2 of 4) while Frame 2 is in flight.
        let mut frame1 = completion(&worker, &first, 4, Some(3));
        let record1 = &mut frame1.records[slot];
        record1.consumed_tokens = consumed_before + 4;
        record1.generated_tokens = generated_before + 4;
        record1.status = 1;
        let mut burst1 = vec![-1; 16];
        burst1[..4].copy_from_slice(&[0, 1, 2, 3]);
        record1.vector = Some(crate::execution::TokenVector {
            verification_width: first.token_capacity as i64,
            offered_drafts: first.lanes[0].tokens as i64 - 1,
            emitted_count: 4,
            accepted_drafts: 3,
            draft_cache_consumed: record1.consumed_tokens - 1,
            tokens: burst1,
            ..Default::default()
        });
        let mut frame2 = completion(&worker, &second, 5, Some(3));
        let record2 = &mut frame2.records[slot];
        record2.consumed_tokens = consumed_before + 6;
        record2.generated_tokens = generated_before + 6;
        record2.status = 1;
        let mut burst2 = vec![-1; 16];
        burst2[..2].copy_from_slice(&[2, 3]);
        record2.vector = Some(crate::execution::TokenVector {
            verification_width: second.token_capacity as i64,
            offered_drafts: second.lanes[0].tokens as i64 - 1,
            emitted_count: 2,
            accepted_drafts: 1,
            draft_cache_consumed: record2.consumed_tokens - 1,
            tokens: burst2,
            ..Default::default()
        });

        worker.complete(GraphKind::Speculative, frame1).unwrap();
        assert!(worker.active.iter().all(Option::is_none));
        assert_eq!(worker.scheduler.stats().active_requests, 0);
        // Pages remain retained while Frame 2 still references the retired slot.
        assert_eq!(worker.scheduler.free_page_count(), free_while_active);

        let mut observed = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::ObservedToken { token, .. } => observed.push(token),
                GenerationEvent::Finished {
                    generated_tokens,
                    reason,
                    termination,
                    stop_sequence,
                    ..
                } => finished = Some((generated_tokens, reason, termination, stop_sequence)),
                GenerationEvent::Token(_) | GenerationEvent::Protocol(_) => {}
                other => panic!("unexpected generation event: {other:?}"),
            }
        }
        assert_eq!(observed, vec![2, 0, 1]);
        assert_eq!(
            finished,
            Some((
                3,
                "stop",
                crate::output::Termination::UserStop,
                if stop_string {
                    Some("ab".to_owned())
                } else {
                    None
                },
            ))
        );
        assert_finish_counts(&worker.metrics.render(), &[("stop_sequence", 1)]);

        // Frame 2 completes cleanly: no extra events, no snapshot, pages reclaimed.
        worker.complete(GraphKind::Speculative, frame2).unwrap();
        assert!(generation.events.try_recv().is_err());
        assert!(worker.plan().unwrap().0.is_none());
        assert!(worker.scheduler.free_page_count() > free_while_active);
    }
}

fn speculative_reasoning_fixture() -> (Fixture, crate::grammar::GrammarCompiler, u32, u32) {
    let mut fixture = Fixture::reasoning();
    fixture.config.speculative_widths = vec![1, 8];
    fixture.config.speculative_fixed_width = Some(8);
    let eos = fixture.frontend.tokenizer().token_to_id("<eos>").unwrap();
    let think_end = fixture.frontend.tokenizer().token_to_id("</think>").unwrap();
    let delimiters = vec![(think_end, "</think>".to_owned())];
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &[eos],
        &delimiters,
    )
    .unwrap();
    (fixture, compiler, eos, think_end)
}

fn reasoning_output_config(
    fixture: &Fixture,
    start: crate::output::tagged::OutputStart,
) -> crate::output::OutputConfig {
    let think_open = fixture.frontend.tokenizer().token_to_id("<think>").unwrap();
    let think_end = fixture.frontend.tokenizer().token_to_id("</think>").unwrap();
    crate::output::OutputConfig {
        syntax: fixture.config.contract.frontend.clone(),
        control_tokens: vec![
            (think_open, "<think>".to_owned()),
            (think_end, "</think>".to_owned()),
        ],
        content: crate::output::tagged::OutputConfig {
            structured: true,
            start,
            tools: vec![],
        },
    }
}

fn speculative_burst_frame(
    worker: &Worker<'_>,
    step: &ScheduledPlan,
    sequence: u64,
    slot: usize,
    consumed_before: i64,
    generated_before: i64,
    tokens: &[u32],
    finished: bool,
) -> FrameCompletion {
    let mut frame = completion(worker, step, sequence, Some(*tokens.last().unwrap()));
    let record = &mut frame.records[slot];
    let count = tokens.len() as i64;
    record.consumed_tokens = consumed_before + count;
    record.generated_tokens = generated_before + count;
    record.status = if finished { 2 } else { 1 };
    let mut burst = vec![-1; 16];
    for (index, &token) in tokens.iter().enumerate() {
        burst[index] = token as i64;
    }
    record.vector = Some(crate::execution::TokenVector {
        verification_width: step.token_capacity as i64,
        offered_drafts: step.lanes[0].tokens as i64 - 1,
        emitted_count: count,
        accepted_drafts: (count - 1).max(0),
        draft_cache_consumed: record.consumed_tokens - 1,
        tokens: burst,
        ..Default::default()
    });
    frame
}

fn enable_speculative_worker(worker: &mut Worker<'_>, config: &ModelConfig) {
    let mut graphs = crate::model::testing::manifest(config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = 10_000_000_000;
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    worker.scheduler.enable_speculation(&[1, 8]).unwrap();
    worker.scheduler.fixed_speculative_width(Some(8)).unwrap();
}

#[test]
fn grammar_with_reasoning_stays_device_constrained_and_integrates_with_thinking_budget() {
    let (fixture, compiler, eos, think_end) = speculative_reasoning_fixture();
    let output_cfg = reasoning_output_config(&fixture, crate::output::tagged::OutputStart::Reasoning);
    let envelope = crate::output::OutputPipeline::grammar_envelope(&output_cfg).unwrap();
    let grammar = compiler
        .compile_lark_in("start: \"cd\"", Some(&envelope))
        .unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, 1, 0, 1], 2);
    incoming.prompt.grammar = Some(grammar);
    incoming.prompt.reasoning_cut = Some(ReasoningCut {
        close: vec![think_end],
        after: 4,
        output: Some(output_cfg),
    });
    assert!(incoming.spec().grammar_constrained);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let slot = handle.slot as usize;
    assert!(worker.scheduler.request(handle).unwrap().grammar_constrained);
    assert!(worker.admissions[slot].as_ref().unwrap().grammar.mask().is_some());

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0)); // "a" (reasoning)
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 1);
    let live = worker.scheduler.request(handle).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[1], // "b" hits thinking budget cap (2) while reasoning is open
        true,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert!(worker.publish().unwrap());
    assert_eq!(worker.parked.len(), 1);
    let (parked_in, _) = worker.parked.front().unwrap();
    assert_eq!(parked_in.prompt.tokens, vec![0, 1, 0, 1, 0, 1, think_end]);
    assert!(parked_in.prompt.grammar.as_ref().unwrap().allows(2)); // "c" allowed after </think>
    assert!(!parked_in.prompt.grammar.as_ref().unwrap().allows(think_end));

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let next = worker.active.iter().flatten().next().unwrap().request;
    let next_slot = next.slot as usize;
    advance(&mut worker, GraphKind::Restore, 5, None);
    advance(&mut worker, GraphKind::Prefill, 6, Some(2)); // "c"
    advance(&mut worker, GraphKind::Snapshot, 7, None);
    let step = planned(&mut worker, GraphKind::Speculative, 8);
    let live = worker.scheduler.request(next).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        8,
        next_slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[3], // "d"
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    let step = planned(&mut worker, GraphKind::Speculative, 9);
    let live = worker.scheduler.request(next).unwrap();
    let eos_frame = speculative_burst_frame(
        &worker,
        &step,
        9,
        next_slot,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[eos],
        true,
    );
    worker.complete(GraphKind::Speculative, eos_frame).unwrap();
    let (next_step, _) = worker.plan().unwrap();
    if let Some(snap) = next_step {
        assert_eq!(snap.kind, GraphKind::Snapshot);
        worker.reserve_and_pack(&snap, Fence(10)).unwrap();
        let snap_frame = completion(&worker, &snap, 10, None);
        worker.complete(GraphKind::Snapshot, snap_frame).unwrap();
    }
    assert!(worker.publish().unwrap());
    let (tokens, finished, _) = budget_events(&mut generation);
    assert_eq!(tokens, vec![0, 1, think_end, 2, 3, eos]);
    assert_eq!(finished, vec![(4, 6, "stop")]);
}

#[cfg(feature = "runtime-core")]
#[test]
fn async_grammar_reclaims_and_advances_grammar_across_thinking_budget_cut() {
    if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return;
    }
    let driver = crate::runtime_core::driver::Driver::load().expect("load CUDA driver");
    let mut device = 0i32;
    let mut context = std::ptr::null_mut();
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        driver.check("cuDeviceGet", (driver.device)(&mut device, 0)).unwrap();
        driver
            .check("cuCtxCreate_v2", (driver.context_create)(&mut context, 0, device))
            .unwrap();
    }
    {
        let (fixture, compiler, _eos, think_end) = speculative_reasoning_fixture();
        let vocab_words = fixture.config.contract.vocabulary.div_ceil(32);
        let controller = crate::grammar_delivery::Controller::new(
            crate::grammar_delivery::Descriptor {
                mailbox_buffer: "grammar_proposal_mailbox".into(),
                row_mask_index_buffer: "grammar_row_mask_index".into(),
                masks_buffer: "grammar_masks".into(),
                ready_event: "grammar_ready".into(),
                max_packed_rows: 16,
                mask_words: vocab_words,
                commit_token_capacity: 8,
                readiness_interval: None,
            },
            fixture.config.limits.request_capacity(),
            8,
            context as usize,
            device,
        )
        .unwrap();
        let output_cfg =
            reasoning_output_config(&fixture, crate::output::tagged::OutputStart::Reasoning);
        let envelope = crate::output::OutputPipeline::grammar_envelope(&output_cfg).unwrap();
        let grammar = compiler
            .compile_lark_in("start: \"cd\"", Some(&envelope))
            .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, _generation) = fixture.incoming(vec![0, 1, 0, 1], 2);
        incoming.prompt.grammar = Some(grammar);
        incoming.prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![think_end],
            after: 4,
            output: Some(output_cfg),
        });
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        worker.grammar_delivery = Some(controller.clone());
        worker.async_grammar_covers_standard = true;
        worker.async_grammar_covers_scored = true;
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let handle = worker.active[0].as_ref().unwrap().request;
        let slot = handle.slot as usize;
        assert!(worker.active[slot].as_ref().unwrap().async_grammar);
        assert!(worker.active[slot].as_ref().unwrap().incoming.prompt.grammar.is_none());

        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(0)); // "a"
        advance(&mut worker, GraphKind::Snapshot, 3, None);
        advance_eos(&mut worker, GraphKind::Decode, 4, 1); // "b" hits thinking budget cap (2)
        assert!(worker.publish().unwrap());
        assert_eq!(worker.parked.len(), 1);
        let (parked_in, _) = worker.parked.front().unwrap();
        assert_eq!(parked_in.prompt.tokens, vec![0, 1, 0, 1, 0, 1, think_end]);
        let reclaimed = parked_in
            .prompt
            .grammar
            .as_ref()
            .expect("reasoning_cut must reclaim RequestGrammar from grammar_delivery");
        assert!(
            reclaimed.allows(2),
            "advanced grammar must allow \"c\" after forced </think>"
        );
        assert!(
            !reclaimed.allows(think_end),
            "advanced grammar must not expect a second </think>"
        );
        assert_eq!(controller.active_slot_mask(), 0);
        drop(worker);
        controller.cancel();
        drop(controller);
    }
    unsafe {
        driver
            .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
            .unwrap();
    }
}

#[test]
fn async_grammar_rekeys_controller_slot_on_conditioned_window_resume() {
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode};
    use crate::frontend::images::{
        ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource, PreparedImageInput,
        QwenImageSettings, RgbImage,
    };
    use crate::model::PromptData;
    use crate::model::contract::{GraphContract, GraphOperation, InputIndexing, ValueSource};

    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 512;
    fixture.config.prepared_sequence_tokens = 512;
    fixture.config.contract.input_vocabulary = 250_000;
    fixture.config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 1,
        features_per_request: 1,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
        patch_features: 0,
    };
    fixture.config.contract.frontend = serde_json::from_str::<crate::model::PreparedContract>(
        include_str!("../../../tests/support/contracts/qwen38.json"),
    )
    .unwrap()
    .frontend;
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    let mut bindings = vec![];
    let mut semantic = vec![];
    for (index, (name, source, dtype)) in [
        ("window_vision_slot", ValueSource::RequestSlot, Dtype::Int64),
        (
            "window_vision_generation",
            ValueSource::RequestGeneration,
            Dtype::Int64,
        ),
        (
            "window_vision_feature_slot",
            ValueSource::ImageFeatureSlot,
            Dtype::Int32,
        ),
        (
            "window_vision_feature_offset",
            ValueSource::ImageTensor,
            Dtype::Int32,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut binding = crate::model::testing::binding(name, source, InputIndexing::Scalar, 0, 0);
        if source == ValueSource::ImageTensor {
            binding.tensor = "vision_feature_offset".into();
        }
        semantic.push(binding);
        let nbytes = dtype.size();
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            address: 1_000_000 + index * 16,
            nbytes,
            dtype,
            shape: vec![1],
            strides: vec![1],
        });
        bindings.push(InputBinding {
            buffer_name: name.into(),
            host_offset: manifest.input_frame_bytes,
            nbytes,
        });
        manifest.input_frame_bytes += 16;
    }
    fixture.config.contract.graphs.push(GraphContract {
        tuned_bindings: vec![],
        graph: "Vision-1-256".into(),
        kind: GraphOperation::Vision,
        inputs: semantic,
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        outputs: vec![],
    });
    manifest.graphs.push(GraphDescriptor {
        grammar_delivery: false,
        tuned_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        name: "Vision-1-256".into(),
        kind: GraphKind::Vision,
        handle: 1,
        batch_capacity: 1,
        token_capacity: 256,
        prefill_capacity: 0,
        estimated_duration_ns: 1000,
        input_bindings: bindings,
        packed_token_capacity: 0,
        output_bindings: vec![],
        sampling_mode: SamplingMode::General,
    });
    let processor = Arc::new(
        ImageProcessor::load(
            ImageSettings::Qwen(QwenImageSettings {
                min_pixels: 1024,
                max_pixels: 1024,
                position_side: 48,
                image_token_id: 248056,
                video_token_id: 248057,
            }),
            ImageLimits {
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut tokens = vec![0; 100];
    let mut data = PromptData {
        positions: (0..100).map(|n| [n; 3]).collect(),
        vision_token_indices: vec![-1; 100],
        ..Default::default()
    };
    let mut images = vec![];
    for (index, position) in [10, 40, 70].into_iter().enumerate() {
        let source = Arc::new(RgbImage::new(32, 32, vec![index as u8; 32 * 32 * 3]).unwrap());
        images.push(PreparedImageInput::new(
            ImageInput {
                description: processor.describe_image(&source).unwrap(),
                source: ImageSource::Decoded(source),
            },
            position..position + 1,
            index..index + 1,
            processor.clone(),
        ));
        tokens[position] = 248056;
        data.vision_token_indices[position] = index as i32;
    }

    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 16,
            mask_words: fixture.config.contract.vocabulary.div_ceil(32),
            commit_token_capacity: 8,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        8,
    )
    .unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();

    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming_for(tokens, 1, data);
    incoming.prompt.conditioned_inputs = images;
    incoming.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities(&fixture.config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest.graphs)
        .unwrap();
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());
    worker.image_preparation = Some(ImagePreparation::new(None));
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.async_grammar_covers_scored = true;

    let _ = worker.admit().unwrap();
    let original = worker.active[0].as_ref().unwrap().request;
    let slot = original.slot as usize;
    assert!(worker.active[slot].as_ref().unwrap().async_grammar);

    let mut sequence = 0;
    let mut saw_rollover = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !saw_rollover {
        let _ = worker.admit().unwrap();
        assert!(std::time::Instant::now() < deadline);
        let Some(step) = worker.scheduler.plan() else {
            std::thread::yield_now();
            continue;
        };
        sequence += 1;
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let frame = completion(&worker, &step, sequence, None);
        worker.complete(step.kind, frame).unwrap();
        let ready = worker.active[slot].as_ref().is_some_and(|active| {
            worker
                .scheduler
                .request(active.request)
                .unwrap()
                .conditioned_window_ready()
        });
        worker.publish().unwrap();
        if ready {
            saw_rollover = true;
            let resumed = worker.active[slot].as_ref().unwrap().request;
            assert_eq!(resumed.generation, original.generation + 1);
            assert!(worker.active[slot].as_ref().unwrap().async_grammar);
            assert_eq!(controller.active_slot_mask(), 1u64 << slot);
            // Controller slot must now be keyed under the new generation, not the old one.
            assert!(controller.take_slot(slot, original.generation).unwrap().is_none());
            let reclaimed = controller.take_slot(slot, resumed.generation).unwrap();
            assert!(reclaimed.is_some());
        }
    }
}

#[test]
fn async_grammar_preemption_error_isolates_affected_request_without_crashing_worker() {
    let (fixture, compiler, _eos, _think_end) = speculative_reasoning_fixture();
    let vocab_words = fixture.config.contract.vocabulary.div_ceil(32);
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 16,
            mask_words: vocab_words,
            commit_token_capacity: 8,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        8,
    )
    .unwrap();
    let grammar_a = compiler.compile_lark("start: \"a\"").unwrap();
    let grammar_b = compiler.compile_lark("start: \"b\"").unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut req_a, mut gen_a) = fixture.incoming(vec![0, 1], 4);
    req_a.prompt.grammar = Some(grammar_a);
    let (mut req_b, _gen_b) = fixture.incoming(vec![0, 2], 4);
    req_b.prompt.grammar = Some(grammar_b);
    sender.send(WorkerMessage::Text(vec![req_a, req_b])).unwrap();

    let mut worker = fixture.worker(receiver);
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.async_grammar_covers_scored = true;
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle_a = worker.active[0].as_ref().unwrap().request;
    let handle_b = worker.active[1].as_ref().unwrap().request;

    // Latch an evaluator error on slot 0 by confirming an illegal token ("b" = token 1 when only "a" = token 0 is valid).
    controller
        .confirm_committed(0, handle_a.generation, 1, vec![1])
        .unwrap();

    // Parking slot 0 must isolate the error to request A without returning Err to worker.run,
    // and must leave slot 1 active and healthy.
    worker
        .park_with_tokens_and_mask(0, vec![0, 1], 0, 4, false, None)
        .unwrap();
    assert!(worker.active[0].is_none());
    assert!(worker.parked.is_empty());
    assert!(worker.active[1].as_ref().is_some_and(|a| a.request == handle_b));
    let outcome = gen_a.events.try_recv();
    assert!(
        matches!(outcome, Ok(GenerationEvent::Error(_))),
        "expected Error event for request A, got {outcome:?}"
    );
}

#[test]
fn async_grammar_missing_evaluator_fails_closed_on_preemption_and_reasoning_cut() {
    let (fixture, compiler, _eos, think_end) = speculative_reasoning_fixture();
    let vocab_words = fixture.config.contract.vocabulary.div_ceil(32);
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 16,
            mask_words: vocab_words,
            commit_token_capacity: 8,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        8,
    )
    .unwrap();

    // Case 1: missing evaluator on park_with_tokens_and_mask fails closed instead of parking unconstrained.
    let (sender, receiver) = mpsc::channel();
    let (mut req, mut gen1) = fixture.incoming(vec![0, 1], 4);
    req.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    sender.send(WorkerMessage::Text(vec![req])).unwrap();

    let mut worker = fixture.worker(receiver);
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.async_grammar_covers_scored = true;
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    controller.unregister_slot(0, handle.generation);

    worker
        .park_with_tokens_and_mask(0, vec![0, 1], 0, 4, false, None)
        .unwrap();
    assert!(worker.active[0].is_none());
    assert!(worker.parked.is_empty());
    assert!(matches!(gen1.events.try_recv(), Ok(GenerationEvent::Error(_))));

    // Case 2: missing evaluator on reasoning_cut fails closed instead of continuing unconstrained.
    let output_cfg =
        reasoning_output_config(&fixture, crate::output::tagged::OutputStart::Reasoning);
    let envelope = crate::output::OutputPipeline::grammar_envelope(&output_cfg).unwrap();
    let grammar = compiler
        .compile_lark_in("start: \"cd\"", Some(&envelope))
        .unwrap();
    let (mut req2, mut gen2) = fixture.incoming(vec![0, 1, 0, 1], 2);
    req2.prompt.grammar = Some(grammar);
    req2.prompt.reasoning_cut = Some(ReasoningCut {
        close: vec![think_end],
        after: 4,
        output: Some(output_cfg),
    });
    sender.send(WorkerMessage::Text(vec![req2])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle2 = worker.active[0].as_ref().unwrap().request;
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(0));
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    advance_eos(&mut worker, GraphKind::Decode, 4, 1);
    controller.unregister_slot(0, handle2.generation);

    assert!(worker.publish().unwrap());
    assert!(worker.active[0].is_none());
    assert!(worker.parked.is_empty());
    let mut saw_failed = false;
    while let Ok(ev) = gen2.events.try_recv() {
        if matches!(ev, GenerationEvent::Error(_)) {
            saw_failed = true;
        }
    }
    assert!(saw_failed, "missing evaluator on reasoning_cut must fail request closed");
}

#[test]
fn partial_grammar_delivery_core_disables_async_grammar_for_uncovered_requests() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let fixture = Fixture::new();
    let vocab_words = fixture.config.contract.vocabulary.div_ceil(32);
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 16,
            mask_words: vocab_words,
            commit_token_capacity: 8,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        8,
    )
    .unwrap();

    // Build a manifest where Prefill/Decode have grammar_delivery=true but ScoredPrefill has false.
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    manifest.grammar_delivery = Some(crate::grammar_delivery::Binding {
        controller: controller.clone(),
        event: 0x1,
    });
    for g in &mut manifest.graphs {
        if matches!(
            g.kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::Resume
                | GraphKind::Decode
                | GraphKind::Speculative
        ) {
            g.grammar_delivery = true;
        }
    }
    manifest.graphs.push(GraphDescriptor {
        grammar_delivery: false,
        tuned_bindings: vec![],
        output_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        packed_token_capacity: 0,
        name: "scored_prefill".into(),
        kind: GraphKind::ScoredPrefill,
        sampling_mode: SamplingMode::General,
        batch_capacity: 1,
        token_capacity: 8,
        prefill_capacity: 0,
        input_bindings: vec![],
        handle: 99,
        estimated_duration_ns: 1_000,
    });
    assert_eq!(async_grammar_coverage(&manifest), (true, false));

    // When ScoredPrefill also declares grammar_delivery=true, both standard and scored are covered.
    manifest.graphs.last_mut().unwrap().grammar_delivery = true;
    assert_eq!(async_grammar_coverage(&manifest), (true, true));

    // If a Decode graph lacks grammar_delivery, neither standard nor scored uses async grammar,
    // ensuring GrammarEnabled is never left frozen at token 0.
    for g in &mut manifest.graphs {
        if g.kind == GraphKind::Decode {
            g.grammar_delivery = false;
        }
    }
    assert_eq!(async_grammar_coverage(&manifest), (false, false));

    // Per-shape Prefill <-> TerminalPrefill pairing check:
    // Re-enable Decode grammar_delivery and test paired vs unpaired solo/packed Prefill shapes.
    for g in &mut manifest.graphs {
        if matches!(
            g.kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::Resume
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::ScoredPrefill
        ) {
            g.grammar_delivery = true;
        }
    }
    let mk_prefill = |name: &str,
                      kind: GraphKind,
                      batch: usize,
                      tokens: usize,
                      packed: usize,
                      gd: bool,
                      handle: usize| GraphDescriptor {
        grammar_delivery: gd,
        tuned_bindings: vec![],
        output_bindings: vec![],
        confidence_width: 0,
        draft_tokens: 0,
        packed_token_capacity: packed,
        name: name.into(),
        kind,
        sampling_mode: SamplingMode::General,
        batch_capacity: batch,
        token_capacity: tokens,
        prefill_capacity: 0,
        input_bindings: vec![],
        handle,
        estimated_duration_ns: 1_000,
    };
    // Add a paired solo TerminalPrefill(1, 512, 0) + non-terminal Prefill(1, 512, 0) without
    // grammar_delivery: the paired Prefill never samples, so standard coverage stays true.
    manifest.graphs.push(mk_prefill(
        "terminal_prefill_512",
        GraphKind::TerminalPrefill,
        1,
        512,
        0,
        true,
        100,
    ));
    manifest.graphs.push(mk_prefill(
        "prefill_512_paired",
        GraphKind::Prefill,
        1,
        512,
        0,
        false,
        101,
    ));
    assert_eq!(async_grammar_coverage(&manifest), (true, true));

    // An unpaired solo Prefill(1, 256, 0) without grammar_delivery remains terminal-capable even
    // though TerminalPrefill(1, 512, 0) exists, so coverage must fail closed to (false, false).
    manifest.graphs.push(mk_prefill(
        "prefill_256_unpaired",
        GraphKind::Prefill,
        1,
        256,
        0,
        false,
        102,
    ));
    assert_eq!(async_grammar_coverage(&manifest), (false, false));
    manifest.graphs.pop();
    assert_eq!(async_grammar_coverage(&manifest), (true, true));

    // An unpaired packed Prefill(4, 128, 512) without grammar_delivery must also disable coverage
    // until paired with TerminalPrefill(4, 128, 512, grammar_delivery=true).
    manifest.graphs.push(mk_prefill(
        "packed_prefill_4x128x512",
        GraphKind::Prefill,
        4,
        128,
        512,
        false,
        103,
    ));
    assert_eq!(async_grammar_coverage(&manifest), (false, false));
    manifest.graphs.push(mk_prefill(
        "packed_terminal_4x128x512",
        GraphKind::TerminalPrefill,
        4,
        128,
        512,
        true,
        104,
    ));
    assert_eq!(async_grammar_coverage(&manifest), (true, true));

    // Verify admission behavior: standard request gets async grammar (GrammarEnabled=0) while
    // prompt_logprobs request on (true, false) core falls back to sync grammar (GrammarEnabled=1).
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut std_req, _std_gen) = fixture.incoming(vec![0, 1], 4);
    std_req.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    let (mut scored_req, _scored_gen) = fixture.incoming(vec![0, 1], 4);
    scored_req.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    scored_req.prompt.prompt_logprobs = true;
    sender
        .send(WorkerMessage::Text(vec![std_req, scored_req]))
        .unwrap();

    let mut worker = fixture.worker(receiver);
    worker.scheduler.scored_prefill_graphs(&[64]).unwrap();
    worker.scheduler.enable_speculation(&[1, 2, 4]).unwrap();
    let spec_geom = (GraphKind::Speculative, 1, 3, 4, 4, 0);
    worker.scheduler.set_async_grammar_graphs_for_test(vec![
        (GraphKind::Prefill, 1, 0, 64, 0, 0),
        (GraphKind::Decode, 1, 0, 1, 0, 0),
        spec_geom,
    ]);
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.async_grammar_covers_scored = false;

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let std_handle = worker.active[0].as_ref().unwrap().request;
    let scored_handle = worker.active[1].as_ref().unwrap().request;
    assert!(worker.active[0].as_ref().unwrap().async_grammar);
    assert!(!worker.admissions[0].as_ref().unwrap().grammar.is_enabled());
    assert!(worker.scheduler.request(std_handle).unwrap().async_grammar);
    assert!(
        !worker
            .scheduler
            .requires_sync_grammar_for_test(std_handle, spec_geom)
            .unwrap()
    );

    // Uncovered prompt_logprobs request must demote LiveRequest.async_grammar to false so the
    // scheduler retains synchronous width-1 clamping and feedback barriers.
    assert!(!worker.active[1].as_ref().unwrap().async_grammar);
    assert!(worker.admissions[1].as_ref().unwrap().grammar.is_enabled());
    assert!(worker.active[1].as_ref().unwrap().incoming.prompt.grammar.is_some());
    assert!(!worker.scheduler.request(scored_handle).unwrap().async_grammar);
    assert!(
        worker
            .scheduler
            .requires_sync_grammar_for_test(scored_handle, spec_geom)
            .unwrap()
    );
}

#[test]
fn async_grammar_admits_selene_inbound_prefix_hit_and_preserves_grammar_across_requeue() {
    let fixture = Fixture::new();
    let vocab_words = fixture.config.contract.vocabulary.div_ceil(32);
    let controller = crate::grammar_delivery::Controller::new_for_test(
        crate::grammar_delivery::Descriptor {
            mailbox_buffer: "mb".into(),
            row_mask_index_buffer: "rmi".into(),
            masks_buffer: "masks".into(),
            ready_event: "ev".into(),
            max_packed_rows: 16,
            mask_words: vocab_words,
            commit_token_capacity: 8,
            readiness_interval: None,
        },
        fixture.config.limits.request_capacity(),
        8,
    )
    .unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();

    // 1. Admitting a constrained async-grammar request on a Selene host prefix hit enters
    // RequestPhase::Inbound without aborting Worker::admit.
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation, hit) = incoming_with_hit(&fixture, vec![0; 70], 4, 70);
    incoming.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    worker.grammar_delivery = Some(controller.clone());
    worker.async_grammar_covers_standard = true;
    worker.async_grammar_covers_scored = true;

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    let live = worker.scheduler.request(handle).unwrap();
    assert_eq!(live.phase, RequestPhase::Inbound);
    assert!(live.grammar_constrained);
    assert!(live.async_grammar);
    assert!(worker.active[0].as_ref().unwrap().async_grammar);
    assert!(worker.active[0].as_ref().unwrap().incoming.prompt.grammar.is_none());
    assert_ne!(controller.active_slot_mask(), 0);
    // Lifecycle.tla parity: set_grammar_constrained still rejects RequestPhase::Inbound.
    assert!(worker.scheduler.set_grammar_constrained(handle, false).is_err());

    // 2. Worker::requeue (e.g., failed inbound fetch or late pool answer) reclaims the registered
    // RequestGrammar back onto incoming.prompt.grammar instead of dropping it unconstrained.
    worker.scheduler.cancel(handle).unwrap();
    worker.requeue(handle, false);
    assert!(worker.active[0].is_none());
    assert_eq!(worker.parked.len(), 1);
    assert!(worker.parked[0].0.prompt.grammar.is_some());
    assert_eq!(controller.active_slot_mask(), 0);

    // Re-admitting the requeued request re-registers async grammar cleanly.
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let readmitted_handle = worker.active[0].as_ref().unwrap().request;
    assert_ne!(readmitted_handle.generation, handle.generation);
    assert!(worker.active[0].as_ref().unwrap().async_grammar);
    assert!(worker.scheduler.request(readmitted_handle).unwrap().async_grammar);
    assert!(worker.active[0].as_ref().unwrap().incoming.prompt.grammar.is_none());
    assert_ne!(controller.active_slot_mask(), 0);

    // 3. If reclamation fails inside Worker::requeue (missing evaluator), the request fails closed
    // instead of re-entering parked unconstrained.
    controller.unregister_slot(readmitted_handle.slot as usize, readmitted_handle.generation);
    worker.scheduler.cancel(readmitted_handle).unwrap();
    worker.requeue(readmitted_handle, false);
    assert!(worker.active[0].is_none());
    assert!(worker.parked.is_empty());
    let mut saw_failed = false;
    while let Ok(event) = generation.events.try_recv() {
        if matches!(event, GenerationEvent::Error(_)) {
            saw_failed = true;
            break;
        }
    }
    assert!(
        saw_failed,
        "missing evaluator during requeue must fail request closed instead of requeuing unconstrained"
    );
}

#[test]
fn prefix_invariant_reasoning_template_clears_preserve_message_anchor_and_passes_admission() {
    use crate::model::contract::{ReasoningParser, ReasoningParserKind};
    use crate::output::tagged::OutputStart;
    use crate::server::protocol::{Protocol, decode};
    use serde_json::json;

    let invariant_tpl = concat!(
        "{%- for m in messages -%}",
        "{{- '<|s|>' + m.role + '\n' -}}",
        "{%- if m.role == 'assistant' -%}",
        "{{- '<think>' + (m.reasoning_content | default('')) + '</think>' + m.content -}}",
        "{%- else -%}{{- m.content -}}{%- endif -%}",
        "{{- '<|e|>\n' -}}{%- mark -%}{%- endfor -%}",
        "{%- if add_generation_prompt -%}{{- '<|s|>assistant\n<think>' -}}{%- endif -%}",
    );
    let mut fixture = Fixture::with_template(
        invariant_tpl.as_bytes(),
        &["<eos>", "<|s|>", "<|e|>", "<think>", "</think>"],
        &[],
    );
    fixture.config.contract.frontend.assistant_marker = "<|s|>assistant".into();
    fixture.config.contract.frontend.reasoning = Some(ReasoningParser {
        kind: ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|b| !b.buffer.contains("image") && !b.buffer.contains("vision"));
    }

    let decoded = decode(
        Protocol::Chat,
        json!({
            "model": "qwen-worker-phases",
            "messages": [
                {"role": "system", "content": "a"},
                {"role": "user", "content": "b"}
            ],
            "add_generation_prompt": true,
            "max_tokens": 4
        }),
        false,
    )
    .unwrap();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let prepared = crate::server::request::prepare_inference(
        &fixture.frontend,
        None,
        &compiler,
        &fixture.config,
        &decoded.request,
        0,
        false,
    )
    .unwrap();
    assert_eq!(
        prepared.output.as_ref().unwrap().content.start,
        OutputStart::Reasoning
    );
    assert!(
        !prepared.prompt.preserve_message_anchor,
        "prefix-invariant reasoning generation prompt must not force interior anchor split"
    );
    assert!(
        prepared
            .prompt
            .message_boundaries
            .iter()
            .all(|&b| b > 0 && b < prepared.prompt.tokens.len()),
        "message boundaries must remain strictly within prompt token range"
    );
    crate::model::admission::validate_prompt(&fixture.config, &prepared.prompt)
        .expect("prepared prompt must pass model contract admission validation");
}

#[test]
fn chat_prefix_cache_promotes_lru_and_enforces_budgets() {
    let fixture = Fixture::new();
    let make_prefix = |s: &str| {
        let msgs = [serde_json::json!({"role": "user", "content": s})];
        Arc::new(
            fixture
                .frontend
                .render_chat_with_prefix(&msgs, &serde_json::Map::new(), None)
                .unwrap()
                .1
                .unwrap(),
        )
    };
    let mut cache = crate::server::http::ChatPrefixCache::default();
    for i in 0..16u64 {
        cache.store(i, 100 + i, make_prefix("hello"));
    }
    // Lookup promotes entry 0 to MRU; entry 1 becomes LRU.
    assert!(cache.lookup(0, 9999).is_some());
    cache.store(999, 1999, make_prefix("world"));
    assert!(cache.lookup(0, 9999).is_some(), "MRU entry 0 must survive capacity eviction");
    assert!(cache.lookup(1, 101).is_none(), "LRU entry 1 must be evicted");
    // Head-key fallback matches when full_key differs.
    assert!(cache.lookup(7777, 1999).is_some());
}

#[test]
fn trailing_message_mutated_pops_only_final_message_boundary_when_generation_prompt_follows() {
    use crate::server::protocol::{Protocol, decode};
    use serde_json::json;

    let tpl = concat!(
        "{%- for m in messages -%}",
        "{{- '<|s|>' + m.role + '\n' + m.content + '<|e|>\n' -}}{%- mark -%}",
        "{%- endfor -%}",
        "{%- if add_generation_prompt -%}{{- '<|s|>assistant\n' -}}{%- endif -%}",
    );
    let mut fixture = Fixture::with_template(tpl.as_bytes(), &["<eos>", "<|s|>", "<|e|>"], &[]);
    for graph in &mut fixture.config.contract.graphs {
        graph
            .inputs
            .retain(|b| !b.buffer.contains("image") && !b.buffer.contains("vision"));
    }
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();

    let turn0_msgs = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U0"},
        {"role": "user", "content": "E0"}
    ]);
    let turn1_msgs = json!([
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U0"},
        {"role": "assistant", "content": "A0"},
        {"role": "user", "content": "U1"},
        {"role": "user", "content": "E1"}
    ]);

    for add_gen in [false, true] {
        let d0 = decode(
            Protocol::Chat,
            json!({"model": "m", "messages": turn0_msgs, "add_generation_prompt": add_gen, "max_tokens": 2}),
            false,
        )
        .unwrap();
        let d1 = decode(
            Protocol::Chat,
            json!({"model": "m", "messages": turn1_msgs, "add_generation_prompt": add_gen, "max_tokens": 2}),
            false,
        )
        .unwrap();
        let p0 = crate::server::request::prepare_validated_inference_with_prefix(
            &fixture.frontend,
            None,
            &compiler,
            &fixture.config,
            &d0.request,
            0,
            false,
            None,
            None,
            true,
        )
        .unwrap();
        let p1_plain = crate::server::request::prepare_validated_inference_with_prefix(
            &fixture.frontend,
            None,
            &compiler,
            &fixture.config,
            &d1.request,
            0,
            false,
            None,
            None,
            false,
        )
        .unwrap();
        let p1_mut = crate::server::request::prepare_validated_inference_with_prefix(
            &fixture.frontend,
            None,
            &compiler,
            &fixture.config,
            &d1.request,
            0,
            false,
            None,
            p0.prefix.as_ref(),
            true,
        )
        .unwrap();
        assert!(p1_mut.prompt.preserve_message_anchor);
        assert!(p1_mut.prompt.defer_uneconomical_anchor);
        if add_gen {
            assert_eq!(
                p1_mut.prompt.message_boundaries.len(),
                p1_plain.prompt.message_boundaries.len() - 1,
                "with add_generation_prompt=true, ephemeral trailing boundary must be popped"
            );
        } else {
            assert_eq!(
                p1_mut.prompt.message_boundaries, p1_plain.prompt.message_boundaries,
                "with add_generation_prompt=false, durable penultimate boundary must remain"
            );
        }
    }
}

#[test]
fn prepare_inference_sets_preserve_message_anchor_and_preserves_across_readmission() {
    use crate::model::contract::{ReasoningParser, ReasoningParserKind, ToolParser, ToolParserKind};
    use crate::output::tagged::OutputStart;
    use crate::server::protocol::{Protocol, decode};
    use serde_json::json;

    let prepare = |fixture: &Fixture, protocol: Protocol, body: serde_json::Value| {
        let decoded = decode(protocol, body, false).unwrap();
        let compiler = crate::grammar::GrammarCompiler::new(
            fixture.frontend.tokenizer(),
            fixture.config.contract.vocabulary,
            &fixture.config.eos_token_ids,
            &[],
        )
        .unwrap();
        crate::server::request::prepare_inference(
            &fixture.frontend,
            None,
            &compiler,
            &fixture.config,
            &decoded.request,
            0,
            false,
        )
        .unwrap()
    };

    // 1. OutputStart::Reasoning sets preserve_message_anchor = true and carries it through readmission.
    let reasoning_fixture = Fixture::reasoning();
    let reasoning_body = json!({
        "model": "qwen-worker-phases",
        "messages": [{"role": "user", "content": "a"}],
        "add_generation_prompt": true,
        "max_tokens": 1
    });
    let prepared_reasoning = prepare(&reasoning_fixture, Protocol::Chat, reasoning_body.clone());
    assert_eq!(
        prepared_reasoning.output.as_ref().unwrap().content.start,
        OutputStart::Reasoning
    );
    assert!(prepared_reasoning.prompt.preserve_message_anchor);
    let (incoming, _generation, _, _) =
        prepared_budget_request(&reasoning_fixture, Protocol::Chat, reasoning_body);
    assert!(incoming.prompt.preserve_message_anchor);
    assert!(incoming.spec().preserve_message_anchor);
    let (sender, receiver) = mpsc::channel();
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = reasoning_fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let handle = worker.active[0].as_ref().unwrap().request;
    assert!(worker.scheduler.request(handle).unwrap().preserve_message_anchor);
    let mut seq = 1u64;
    while worker.scheduler.request(handle).unwrap().phase != RequestPhase::Finishing {
        let step = worker.scheduler.plan().unwrap();
        let kind = step.kind;
        let prompt_tokens = worker.scheduler.request(handle).unwrap().prompt_tokens as u64;
        let emits = match kind {
            GraphKind::Prefill => {
                step.lanes[0].start_position + step.lanes[0].tokens as u64 == prompt_tokens
            }
            GraphKind::Decode => true,
            _ => false,
        };
        advance(&mut worker, kind, seq, emits.then_some(1));
        seq += 1;
    }
    assert!(
        !prepared_reasoning.prompt.message_boundaries.is_empty(),
        "reasoning fixture must emit an interior message boundary before <think>"
    );
    let anchor_end = *prepared_reasoning.prompt.message_boundaries.last().unwrap();
    let mut anchor_hist = crate::cache::PrefixHistory::new(reasoning_fixture.config.identity);
    anchor_hist
        .append(&prepared_reasoning.prompt.tokens[..anchor_end], &[])
        .unwrap();
    let anchor_key = anchor_hist.key_at(anchor_end as u64).unwrap();
    let anchor_id = worker
        .scheduler
        .cache()
        .ready_by_prefix(&anchor_key)
        .expect("reasoning worker run must publish interior boundary anchor");
    assert!(
        worker
            .scheduler
            .cache()
            .checkpoint(anchor_id)
            .unwrap()
            .preserves_boundary(),
        "prepared OutputStart::Reasoning boundary checkpoint must set preserve_boundary"
    );
    worker.park(0, &[], 6).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let readmitted = worker.active.iter().flatten().next().unwrap().request;
    assert!(worker.scheduler.request(readmitted).unwrap().preserve_message_anchor);

    // 2. OutputStart::Content sets preserve_message_anchor = false (both plain and closed-think templates).
    let content_fixture = Fixture::new();
    let prepared_plain = prepare(
        &content_fixture,
        Protocol::Chat,
        json!({
            "model": "qwen-worker-phases",
            "messages": [{"role": "user", "content": "a"}],
            "add_generation_prompt": true,
            "max_tokens": 8
        }),
    );
    assert!(!prepared_plain.prompt.preserve_message_anchor);
    let mut closed_think_fixture = Fixture::with_template(
        b"a{% mark %}assistant<think></think>",
        &["<eos>", "<think>", "</think>"],
        &["assistant"],
    );
    closed_think_fixture.config.contract.frontend.assistant_marker = "assistant".into();
    closed_think_fixture.config.contract.frontend.reasoning = Some(ReasoningParser {
        kind: ReasoningParserKind::ThinkTags,
        open: "<think>".into(),
        close: "</think>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    let prepared_content = prepare(
        &closed_think_fixture,
        Protocol::Chat,
        json!({
            "model": "qwen-worker-phases",
            "messages": [{"role": "user", "content": "a"}],
            "add_generation_prompt": true,
            "max_tokens": 8
        }),
    );
    assert_eq!(
        prepared_content.output.as_ref().unwrap().content.start,
        OutputStart::Content
    );
    assert!(!prepared_content.prompt.preserve_message_anchor);

    // 3. OutputStart::RecipientHeader (normal ATEM chat turn) sets preserve_message_anchor = false.
    let mut atem_fixture = Fixture::with_template(
        b"a<|eot|>{% mark %}{% if add_generation_prompt %}<|start|>assistant{% endif %}",
        &["<eos>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        &["assistant"],
    );
    atem_fixture.config.contract.frontend.assistant_marker = "<|start|>assistant".into();
    atem_fixture.config.contract.frontend.message_end_markers =
        vec!["<|eom|>".into(), "<|eot|>".into()];
    atem_fixture.config.contract.frontend.tools = Some(ToolParser {
        kind: ToolParserKind::Atem,
        wrapping_newlines: 0,
        tag_separator: String::new(),
        open: String::new(),
        close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    atem_fixture.config.contract.frontend.reasoning = Some(ReasoningParser {
        kind: ReasoningParserKind::RecipientHeaders,
        open: "<|start|>assistant to=self<|message|>".into(),
        close: "<|eom|>".into(),
        wrapping_newlines: 0,
        terminal_markers: vec![],
    });
    let prepared_recipient_header = prepare(
        &atem_fixture,
        Protocol::Chat,
        json!({
            "model": "qwen-worker-phases",
            "messages": [{"role": "user", "content": "a"}],
            "add_generation_prompt": true,
            "max_tokens": 8
        }),
    );
    assert_eq!(
        prepared_recipient_header.output.as_ref().unwrap().content.start,
        OutputStart::RecipientHeader
    );
    assert!(!prepared_recipient_header.prompt.preserve_message_anchor);

    // 4. OutputStart::RecipientFrame (ATEM add_generation_prompt=false and normal TMLv0 chat turn)
    //    sets preserve_message_anchor = false.
    let prepared_atem_frame = prepare(
        &atem_fixture,
        Protocol::Chat,
        json!({
            "model": "qwen-worker-phases",
            "messages": [{"role": "user", "content": "a"}],
            "chat_template_kwargs": {"add_generation_prompt": false},
            "max_tokens": 8
        }),
    );
    assert_eq!(
        prepared_atem_frame.output.as_ref().unwrap().content.start,
        OutputStart::RecipientFrame
    );
    assert!(!prepared_atem_frame.prompt.preserve_message_anchor);

    // 4b & 5. TML RecipientFrame and ToolBody prompt prefixes set preserve_message_anchor = false.
    for (template, expected_start) in [
        (
            &b"<|begin_of_text|><|message_user|><|content_text|>a<|end_message|>{% mark %}"[..],
            OutputStart::RecipientFrame,
        ),
        (
            &b"<|begin_of_text|><|message_user|><|content_text|>a<|end_message|>{% mark %}<|message_model|><|content_invoke_tool_json|>"[..],
            OutputStart::ToolBody,
        ),
    ] {
        let mut tml_fixture = Fixture::with_template(
            template,
            &[
                "<eos>",
                "<|message_model|>",
                "<|message_user|>",
                "<|message_system|>",
                "<|message_tool|>",
                "<|content_text|>",
                "<|content_thinking|>",
                "<|content_invoke_tool_json|>",
                "<|content_invoke_tool_text|>",
                "<|content_tool_error|>",
                "<|content_xml|>",
                "<|content_image|>",
                "<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|begin_of_text|>",
            ],
            &[],
        );
        tml_fixture.config.contract.frontend.assistant_marker = "<|message_model|>".into();
        tml_fixture.config.contract.frontend.message_end_markers = vec![
            "<|end_message|>".into(),
            "<|content_model_end_sampling|>".into(),
        ];
        tml_fixture.config.contract.frontend.tools = Some(ToolParser {
            kind: ToolParserKind::TmlJson,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        tml_fixture.config.contract.frontend.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ContentHeaders,
            open: "<|content_thinking|>".into(),
            close: "<|end_message|>".into(),
            wrapping_newlines: 0,
            terminal_markers: vec![],
        });
        let prepared_tml = prepare(
            &tml_fixture,
            Protocol::Chat,
            json!({
                "model": "qwen-worker-phases",
                "messages": [{"role": "user", "content": "a"}],
                "add_generation_prompt": true,
                "max_tokens": 8
            }),
        );
        assert_eq!(
            prepared_tml.output.as_ref().unwrap().content.start,
            expected_start
        );
        assert!(!prepared_tml.prompt.preserve_message_anchor);
    }

    // 6. Raw completions prompt (no output config) sets preserve_message_anchor = false.
    let prepared_completions = prepare(
        &reasoning_fixture,
        Protocol::Completions,
        json!({
            "model": "qwen-worker-phases",
            "prompt": "a",
            "max_tokens": 8
        }),
    );
    assert!(prepared_completions.output.is_none());
    assert!(!prepared_completions.prompt.preserve_message_anchor);
}

#[test]
fn forced_reasoning_close_readmission_anchors_first_output_wait_with_and_without_prior_publication() {
    // Case 1: With a prior graph publication, host-published close tokens advance
    // `first_output_wait_ns` on readmission to at least the later host publication time.
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0], 2);
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let _ = worker.admit().unwrap();
    let handle = worker.active[0].as_ref().unwrap().request;
    let arrival_ns = worker.scheduler.request(handle).unwrap().accounting().arrival_ns;
    let mut seq = 1;
    advance(&mut worker, GraphKind::Init, seq, None);
    seq += 1;
    advance(&mut worker, GraphKind::Prefill, seq, Some(1));
    seq += 1;
    if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Snapshot {
        advance(&mut worker, GraphKind::Snapshot, seq, None);
        seq += 1;
    }
    let prior_graph_pub = worker
        .scheduler
        .request(handle)
        .unwrap()
        .accounting()
        .last_output_ns
        .expect("prefill should record a prior graph publication");
    advance(&mut worker, GraphKind::Decode, seq, Some(1));
    seq += 1;
    if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Snapshot {
        advance(&mut worker, GraphKind::Snapshot, seq, None);
    }
    std::thread::sleep(std::time::Duration::from_millis(2));
    let before_host_close = crate::server::observation::monotonic_ns();
    assert!(worker.publish().unwrap());
    let (_, parked) = worker.parked.front().unwrap();
    let carried_last_output = parked
        .carried
        .last_output_ns
        .expect("forced reasoning close must carry host publication timestamp");
    assert!(
        carried_last_output >= before_host_close && carried_last_output > prior_graph_pub,
        "expected carried last_output_ns ({carried_last_output}) >= before_host_close ({before_host_close}) > prior_graph_pub ({prior_graph_pub})"
    );
    let _ = worker.admit().unwrap();
    let readmitted = worker.active[0].as_ref().unwrap().request;
    let readmitted_acc = worker.scheduler.request(readmitted).unwrap().accounting();
    assert_eq!(readmitted_acc.arrival_ns, arrival_ns);
    assert_eq!(readmitted_acc.first_output_wait_ns, carried_last_output);

    // Case 2: Without any prior graph publication (token held in stop buffer until
    // forced close flushes/emits on host), readmission still anchors to host publication
    // rather than stale original arrival time.
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, _generation) = fixture.incoming(vec![0], 1);
    incoming.prompt.stop_sequences = vec![vec![1, 9]];
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    let _ = worker.admit().unwrap();
    let handle = worker.active[0].as_ref().unwrap().request;
    let arrival_ns = worker.scheduler.request(handle).unwrap().accounting().arrival_ns;
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(1));
    if worker.scheduler.request(handle).unwrap().phase == RequestPhase::Snapshot {
        advance(&mut worker, GraphKind::Snapshot, 3, None);
    }
    assert_eq!(
        worker.scheduler.request(handle).unwrap().accounting().last_output_ns,
        None,
        "held stop-prefix token must not have recorded a prior graph publication"
    );
    std::thread::sleep(std::time::Duration::from_millis(2));
    let before_host_close = crate::server::observation::monotonic_ns();
    assert!(worker.publish().unwrap());
    let (_, parked) = worker.parked.front().unwrap();
    let carried_last_output = parked
        .carried
        .last_output_ns
        .expect("host-published close token must populate carried last_output_ns");
    assert!(
        carried_last_output >= before_host_close && carried_last_output > arrival_ns,
        "expected carried last_output_ns ({carried_last_output}) >= before_host_close ({before_host_close}) > arrival_ns ({arrival_ns})"
    );
    let _ = worker.admit().unwrap();
    let readmitted = worker.active[0].as_ref().unwrap().request;
    let readmitted_acc = worker.scheduler.request(readmitted).unwrap().accounting();
    assert_eq!(readmitted_acc.arrival_ns, arrival_ns);
    assert_eq!(readmitted_acc.first_output_wait_ns, carried_last_output);
}

#[tokio::test]
async fn http_preparation_failures_preserve_typed_error_codes_and_protocol_envelopes() {
    use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
    use axum::http::StatusCode;
    use serde_json::{Value, json};

    let make_state = |with_images: bool, context_hint: &str| {
        let mut fixture = Fixture::with_template(
            b"{% mark %}{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% else %}a{% endif %}{% endfor %}{% endif %}{% endfor %}",
            &["<eos>"],
            &[],
        );
        fixture.config.limits.max_sequence_tokens = 8;
        let (sender, receiver) = mpsc::sync_channel(4);
        let mut state = http_state_for(fixture, sender, None, &[]);
        {
            let s = Arc::get_mut(&mut state).unwrap();
            s.images = with_images.then(|| {
                Arc::new(
                    ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default())
                        .unwrap(),
                )
            });
            s.max_body_bytes = 4096;
            s.context_hint = context_hint.to_owned();
        }
        (state, receiver)
    };

    async fn send_raw(
        state: Arc<super::super::HttpState>,
        path: &str,
        encoding: Option<&str>,
        payload: String,
    ) -> (axum::http::StatusCode, serde_json::Value) {
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let mut builder = axum::http::Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json");
        if path.starts_with("/v1/messages") {
            builder = builder.header("anthropic-version", "2023-06-01");
        }
        if let Some(encoding) = encoding {
            builder = builder.header("content-encoding", encoding);
        }
        let request = builder.body(axum::body::Body::from(payload)).unwrap();
        let response = super::super::http::generate(
            axum::extract::State(state),
            axum::Extension(ingress),
            request,
        )
        .await;
        let status = response.status();
        assert!(
            response.headers().get("x-request-id").is_none(),
            "{path} preparation failure should not set x-request-id"
        );
        let bytes = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        (status, body)
    }

    let assert_envelope = |path: &str, body: &Value, expected_type: &str, expected_code: &str| {
        assert_eq!(body["error"]["type"], expected_type, "{path}: {body}");
        assert!(
            body["error"]["message"].as_str().is_some_and(|m| !m.is_empty()),
            "{path}: {body}"
        );
        if path.starts_with("/v1/messages") {
            assert_eq!(body["type"], "error", "{path}: {body}");
            assert!(body["error"].get("code").is_none(), "{path}: {body}");
            assert!(body["error"].get("param").is_none(), "{path}: {body}");
        } else {
            assert_eq!(body["error"]["code"], expected_code, "{path}: {body}");
            assert_eq!(
                body["error"].get("param"),
                Some(&Value::Null),
                "{path}: {body}"
            );
        }
    };

    // 1. context_length_exceeded across all protocols (including count_tokens and stream=true),
    // preserving context_hint in the rendered message.
    for stream in [false, true] {
        for (path, payload) in [
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 32, "stream": stream}),
            ),
            (
                "/v1/completions",
                json!({"prompt": "a", "max_tokens": 32, "stream": stream}),
            ),
            (
                "/v1/responses",
                json!({"input": "a", "max_output_tokens": 32, "stream": stream}),
            ),
            (
                "/v1/messages",
                json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 32, "stream": stream}),
            ),
        ] {
            let (state, receiver) = make_state(false, "increase --max-context");
            let (status, body) = send_raw(state, path, None, payload.to_string()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{path} stream={stream}");
            assert_envelope(path, &body, "invalid_request_error", "context_length_exceeded");
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("increase --max-context"),
                "{path}: {body}"
            );
            assert!(receiver.try_recv().is_err(), "{path}");
        }
    }
    {
        let (state, receiver) = make_state(false, "increase --max-context");
        let (status, body) = send_raw(
            state,
            "/v1/messages/count_tokens",
            None,
            json!({"messages": [{"role": "user", "content": "a a a a a a a a a a"}]}).to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_envelope(
            "/v1/messages/count_tokens",
            &body,
            "invalid_request_error",
            "context_length_exceeded",
        );
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("increase --max-context"),
            "{body}"
        );
        assert!(receiver.try_recv().is_err());
    }

    // 2. unsupported_feature from both protocol::decode and prepare_validated_inference
    // (image input on a text-only runtime).
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "a"}], "logit_bias": {"0": 1}}),
        ),
        (
            "/v1/completions",
            json!({"prompt": "a", "suffix": "b"}),
        ),
        (
            "/v1/responses",
            json!({"input": "a", "background": true}),
        ),
        (
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 4, "logprobs": true}),
        ),
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]}),
        ),
        (
            "/v1/responses",
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}]}),
        ),
        (
            "/v1/responses",
            json!({"input": [{"type": "agent_message", "author": "/root", "recipient": "/root/worker", "content": [{"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\n"}, {"type": "encrypted_content", "encrypted_content": "opaque"}]}]}),
        ),
        (
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}], "max_tokens": 4}),
        ),
    ] {
        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, None, payload.to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "unsupported_feature");
        assert!(receiver.try_recv().is_err(), "{path}");
    }

    // 3. invalid_grammar across response/output schema compilation, strict tool schema validation,
    // and custom tool grammar compilation.
    let invalid_schema = json!({"type": "not-a-valid-json-schema-type"});
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "a"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": invalid_schema}}
            }),
        ),
        (
            "/v1/completions",
            json!({
                "prompt": "a",
                "response_format": {"type": "json_schema", "schema": invalid_schema}
            }),
        ),
        (
            "/v1/responses",
            json!({
                "input": "a",
                "text": {"format": {"type": "json_schema", "schema": invalid_schema}}
            }),
        ),
        (
            "/v1/messages",
            json!({
                "messages": [{"role": "user", "content": "a"}],
                "max_tokens": 4,
                "output_config": {"format": {"type": "json_schema", "schema": invalid_schema}}
            }),
        ),
        // compile_strict_validators path (strict tool schema without additionalProperties: false)
        (
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "a"}],
                "tools": [{"type": "function", "function": {"name": "lookup", "strict": true, "parameters": {"type": "object"}}}]
            }),
        ),
        // compile_text path (invalid regex custom tool grammar on Responses)
        (
            "/v1/responses",
            json!({
                "input": "a",
                "tools": [{"type": "custom", "name": "sql", "format": {"type": "grammar", "syntax": "regex", "definition": "["}}]
            }),
        ),
    ] {
        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, None, payload.to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "invalid_grammar");
        assert!(receiver.try_recv().is_err(), "{path}");
    }

    // 4. invalid_image on a vision-enabled runtime (invalid base64 and corrupt PNG bytes).
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not-valid-base64!!!"}}]}]}),
        ),
        (
            "/v1/responses",
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}]}),
        ),
        (
            "/v1/messages",
            json!({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}], "max_tokens": 4}),
        ),
    ] {
        let (state, receiver) = make_state(true, "");
        let (status, body) = send_raw(state, path, None, payload.to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "invalid_image");
        assert!(receiver.try_recv().is_err(), "{path}");
    }

    // 4b. General invalid-request 400s (both AdmissionError::Invalid and untyped checks)
    // emit HTTP 400 with invalid_request_error.
    for payload in [
        json!({
            "messages": [{"role": "user", "content": "a"}],
            "stop": ["a", "b", "c", "d", "e"]
        }),
        json!({
            "messages": [{"role": "user", "content": "a"}],
            "max_tokens": 0
        }),
    ] {
        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(
            state,
            "/v1/chat/completions",
            None,
            payload.to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_envelope(
            "/v1/chat/completions",
            &body,
            "invalid_request_error",
            "invalid_request_error",
        );
        assert!(receiver.try_recv().is_err());
    }

    // 5. Non-typed HTTP validation errors return their status-derived error codes.
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
    ] {
        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, None, "{".into()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "invalid_request_error");
        assert!(receiver.try_recv().is_err(), "{path}");

        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, None, "{}".into()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "invalid_request_error");
        assert!(receiver.try_recv().is_err(), "{path}");

        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, Some("unknown"), "{}".into()).await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "{path}: {body}");
        assert_envelope(path, &body, "invalid_request_error", "invalid_request_error");
        assert!(receiver.try_recv().is_err(), "{path}");

        let (state, receiver) = make_state(false, "");
        let (status, body) = send_raw(state, path, None, "x".repeat(4200)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}: {body}");
        assert_envelope(path, &body, "request_too_large", "request_too_large");
        assert!(receiver.try_recv().is_err(), "{path}");
    }
}

#[test]
fn host_restore_pricing_uses_scheduler_prefill_delta_instead_of_noisy_ema() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 10 ms per 64-token chunk => 70-token prompt takes 20 ms (worth_restore threshold = 10 ms).
    set_measured_prefill_ns(&fixture, &mut worker, 10_000_000);
    // Poison the wall-clock EMA to 0.5 tok/s (which would falsely estimate 140 seconds!).
    worker.prefill_rate = 0.5;

    let (rejected_incoming, _g1, mut expensive_hit) =
        incoming_with_hit(&fixture, vec![1; 70], 4, 70);
    expensive_hit.estimated_seconds = 0.015; // 15 ms >= 10 ms threshold
    worker.attach_store(Some(Box::new(FakeStore::new(Some(expensive_hit)))));
    sender.send(WorkerMessage::Text(vec![rejected_incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(
        fake_store(&mut worker).fetched.is_empty(),
        "poisoned EMA must not falsely admit a 15 ms restore against a 20 ms prefill"
    );
    let active0 = worker.active[0].as_ref().unwrap();
    assert_eq!(
        active0.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );
    assert_eq!(
        worker.scheduler.request(active0.request).unwrap().phase,
        RequestPhase::Initialize
    );

    // A 5 ms restore (< 10 ms threshold) IS admitted.
    let (admitted_incoming, _g2, mut cheap_hit) = incoming_with_hit(&fixture, vec![2; 70], 4, 70);
    cheap_hit.estimated_seconds = 0.005;
    fake_store(&mut worker).hit = Some(cheap_hit);
    sender.send(WorkerMessage::Text(vec![admitted_incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    let active1 = worker.active[1].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active1.request).unwrap().phase,
        RequestPhase::Inbound
    );
}

#[test]
fn host_restore_same_chunk_zero_delta_is_rejected_without_ema_fallback() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 10_000_000);
    worker.prefill_rate = 1.0;

    // 100-token prompt with flat 64-token chunks: both [0..100) and [18..100) take 2 chunks -> 0 ns saved.
    let (incoming, _gen, mut zero_savings_hit) = incoming_with_hit(&fixture, vec![3; 100], 4, 18);
    zero_savings_hit.estimated_seconds = 0.0;
    worker.attach_store(Some(Box::new(FakeStore::new(Some(zero_savings_hit)))));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(fake_store(&mut worker).fetched.is_empty());
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );
}

#[test]
fn host_restore_cold_fallback_works_when_prefill_costs_are_unmeasured() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let manifest = crate::model::testing::manifest(&fixture.config);
    let scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities_with_manifest(&fixture.config, &manifest).unwrap(),
    )
    .unwrap();
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    assert_eq!(
        worker
            .scheduler
            .estimate_prefill_delta_ns(70, 0, 70, false, &[], &[]),
        None
    );
    // Cold fallback uses worker.prefill_rate (8000 tok/s => 70 / 8000 = 8.75 ms, half = 4.375 ms).
    let (incoming1, _g1, mut slow_hit) = incoming_with_hit(&fixture, vec![4; 70], 4, 70);
    slow_hit.estimated_seconds = 0.010;
    worker.attach_store(Some(Box::new(FakeStore::new(Some(slow_hit)))));
    sender.send(WorkerMessage::Text(vec![incoming1])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(fake_store(&mut worker).fetched.is_empty());

    let (incoming2, _g2, mut fast_hit) = incoming_with_hit(&fixture, vec![5; 70], 4, 70);
    fast_hit.estimated_seconds = 0.002;
    fake_store(&mut worker).hit = Some(fast_hit);
    sender.send(WorkerMessage::Text(vec![incoming2])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
}

#[test]
fn host_restore_bounded_wait_uses_same_scheduler_prefill_delta_as_fetch_gating() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    worker
        .scheduler
        .share_snapshot_pages(&vec![0..2; 16])
        .unwrap();
    // 100 ms per 64-token chunk => 70 tokens saves 200 ms (half = 100 ms).
    set_measured_prefill_ns(&fixture, &mut worker, 100_000_000);
    // Poison EMA to 0.001 tok/s (would produce a 35,000-second wait deadline if used!).
    worker.prefill_rate = 0.001;

    let (running, _running_gen) = fixture.incoming(vec![7; 70], 4);
    sender.send(WorkerMessage::Text(vec![running])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));

    let (waiting, _waiting_gen, mut hit) = incoming_with_hit(&fixture, vec![8; 70], 4, 70);
    hit.estimated_seconds = 0.050; // 50 ms transfer => remaining wait budget = 50 ms
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    sender.send(WorkerMessage::Text(vec![waiting])).unwrap();
    let before = std::time::Instant::now();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 1);
    let retry_at = worker.pending[0]
        .restore_wait
        .retry_at
        .expect("bounded wait must be armed");
    let wait_budget = retry_at.saturating_duration_since(before);
    assert!(
        wait_budget <= std::time::Duration::from_millis(100),
        "bounded wait {wait_budget:?} must reflect 50 ms scheduler delta budget, not poisoned EMA"
    );
}

#[test]
fn row_only_restore_latency_is_measured_separately_from_bulk_page_transfers() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 40 ms per 64-token chunk => threshold = 20 ms for a 1-chunk (32-token) full-prompt hit.
    set_measured_prefill_ns(&fixture, &mut worker, 40_000_000);

    // Failed row-only restores do not record a latency sample.
    let local_dram = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Dram,
    };
    let dummy_key = crate::cache::PrefixKey {
        consumed_tokens: 32,
        digest: [9; 16],
    };
    worker.row_restore_latency.start(dummy_key, local_dram);
    worker.row_restore_latency.finish(&dummy_key, false);
    assert_eq!(worker.row_restore_latency.estimate_seconds(local_dram), 0.0);

    // Record 3 row-only restore samples (median = 50 ms) separately from bulk bandwidth.
    observe_row_samples(&mut worker, local_dram, &[0.045, 0.055, 0.050]);
    assert!(worker.row_restore_latency.estimate_seconds(local_dram) >= 0.045);

    // Failed row-only restores must NOT reset the decay clock of an aged median.
    if let Some((_, last)) = worker
        .row_restore_latency
        .buckets
        .get_mut(&local_dram)
        .and_then(|bucket| bucket.last_median.as_mut())
    {
        *last = std::time::Instant::now() - std::time::Duration::from_secs(30);
    }
    let decayed_before = worker.row_restore_latency.estimate_seconds(local_dram);
    assert!(
        decayed_before < 0.010,
        "30s aged 50ms median should decay below 10ms, got {decayed_before}"
    );
    worker.row_restore_latency.start(dummy_key, local_dram);
    // While in flight, estimate holds the undecayed median.
    assert!(worker.row_restore_latency.estimate_seconds(local_dram) >= 0.045);
    worker.row_restore_latency.finish(&dummy_key, false);
    let decayed_after = worker.row_restore_latency.estimate_seconds(local_dram);
    assert!(
        decayed_after <= decayed_before,
        "failed row-only fetch must preserve decay clock ({decayed_after} <= {decayed_before})"
    );

    // Refresh the median for the admission-gating check below.
    observe_row_samples(&mut worker, local_dram, &[0.045, 0.055, 0.050]);
    assert!(worker.row_restore_latency.estimate_seconds(local_dram) >= 0.045);

    // Row-only candidate (pages == 0, consumed == 32) is gated by the 50 ms row-only latency
    // (>= 20 ms threshold) even though its raw byte/bandwidth estimate is 1 ms.
    let (row_only_req, _g1, mut row_hit) = incoming_with_hit(&fixture, vec![1; 32], 4, 32);
    assert_eq!(row_hit.pages, 0);
    row_hit.estimated_seconds = 0.001;
    worker.attach_store(Some(Box::new(FakeStore::new(Some(row_hit)))));
    sender.send(WorkerMessage::Text(vec![row_only_req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(fake_store(&mut worker).fetched.is_empty());
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );

    // Bulk page restore (pages == 1, consumed == 70 => 80 ms prefill, 40 ms threshold) is
    // unaffected by row-only latency and uses its bulk transfer estimate (2 ms < 40 ms).
    let (bulk_req, _g2, mut bulk_hit) = incoming_with_hit(&fixture, vec![2; 70], 4, 70);
    assert_eq!(bulk_hit.pages, 1);
    bulk_hit.estimated_seconds = 0.002;
    fake_store(&mut worker).hit = Some(bulk_hit);
    sender.send(WorkerMessage::Text(vec![bulk_req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
}

#[test]
fn slow_nvme_and_pool_row_restore_latency_does_not_reject_local_dram_row_hit() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 40 ms per 64-token chunk => 20 ms admission threshold for a 32-token full-prompt hit.
    set_measured_prefill_ns(&fixture, &mut worker, 40_000_000);

    let local_dram = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Dram,
    };
    let local_nvme = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Nvme,
    };
    let pool_dram = RowRestoreSource {
        pooled: true,
        tier: flare_selene::Tier::Dram,
    };
    for source in [local_nvme, pool_dram] {
        observe_row_samples(&mut worker, source, &[0.050, 0.055, 0.045]);
        assert!(worker.row_restore_latency.estimate_seconds(source) >= 0.045);
    }
    assert_eq!(worker.row_restore_latency.estimate_seconds(local_dram), 0.0);

    // 1. Slow local NVMe row-only hit is gated by the local NVMe latency bucket.
    let (nvme_req, _g1, mut nvme_hit) = incoming_with_hit(&fixture, vec![1; 32], 4, 32);
    nvme_hit.tier = flare_selene::Tier::Nvme;
    nvme_hit.estimated_seconds = 0.001;
    worker.attach_store(Some(Box::new(FakeStore::new(Some(nvme_hit)))));
    sender.send(WorkerMessage::Text(vec![nvme_req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(fake_store(&mut worker).fetched.is_empty());
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );

    // 2. Slow pool DRAM row-only hit is gated by the pooled DRAM latency bucket.
    let (pool_req, _g2, mut pool_hit) = incoming_with_hit(&fixture, vec![2; 32], 4, 32);
    pool_hit.tier = flare_selene::Tier::Dram;
    pool_hit.pooled = true;
    pool_hit.estimated_seconds = 0.001;
    let pool_key = pool_hit.key;
    let store = fake_store(&mut worker);
    store.pooled = true;
    store.pool_candidates = vec![pool_dram_candidate(pool_key)];
    store.hit = Some(pool_hit);
    sender.send(WorkerMessage::Text(vec![pool_req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(fake_store(&mut worker).fetched.is_empty());
    assert_eq!(
        worker.active[1]
            .as_ref()
            .unwrap()
            .incoming
            .host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );

    // 3. Fast local DRAM row-only hit (not in pool) is unaffected and IS admitted.
    let (dram_req, _g3, mut dram_hit) = incoming_with_hit(&fixture, vec![3; 32], 4, 32);
    dram_hit.tier = flare_selene::Tier::Dram;
    dram_hit.estimated_seconds = 0.001;
    let store = fake_store(&mut worker);
    store.pool_candidates.clear();
    store.hit = Some(dram_hit);
    sender.send(WorkerMessage::Text(vec![dram_req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    let active2 = worker.active[2].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active2.request).unwrap().phase,
        RequestPhase::Inbound
    );
}

#[test]
fn local_dram_hit_with_same_key_in_pool_ticket_charges_local_dram_row_latency() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 40 ms per 64-token chunk => 20 ms admission threshold for a 32-token full-prompt hit.
    set_measured_prefill_ns(&fixture, &mut worker, 40_000_000);

    let local_dram = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Dram,
    };
    let pool_dram = RowRestoreSource {
        pooled: true,
        tier: flare_selene::Tier::Dram,
    };
    // Poison pooled DRAM row latency (50 ms >> 20 ms threshold) while local DRAM has no slow samples.
    observe_row_samples(&mut worker, pool_dram, &[0.050, 0.055, 0.045]);
    assert!(worker.row_restore_latency.estimate_seconds(pool_dram) >= 0.045);
    assert_eq!(worker.row_restore_latency.estimate_seconds(local_dram), 0.0);

    let (req, _guard, mut hit) = incoming_with_hit(&fixture, vec![7; 32], 4, 32);
    assert_eq!(hit.pages, 0);
    hit.tier = flare_selene::Tier::Dram;
    // PooledStore::lookup_for selected local DRAM (`pooled: false`) despite the pool lookup ticket
    // also advertising a candidate with the exact same key.
    hit.pooled = false;
    hit.estimated_seconds = 0.001;
    let key = hit.key;

    let mut fake = FakeStore::new(Some(hit));
    fake.pooled = true;
    fake.pool_candidates = vec![pool_dram_candidate(key)];
    worker.attach_store(Some(Box::new(fake)));

    sender.send(WorkerMessage::Text(vec![req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(
        fake_store(&mut worker).fetched.len(),
        1,
        "local DRAM hit must not be rejected by slow pooled DRAM row latency"
    );
    let active0 = worker.active[0].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active0.request).unwrap().phase,
        RequestPhase::Inbound
    );

    // Verify in-flight tracking and completion charge the local DRAM bucket, not pooled DRAM.
    assert_eq!(
        worker
            .row_restore_latency
            .in_flight
            .get(&key)
            .map(|(source, _)| *source),
        Some(local_dram)
    );
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&local_dram)
            .map(|b| b.in_flight),
        Some(1)
    );
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&pool_dram)
            .map(|b| b.in_flight),
        Some(0)
    );
    worker.row_restore_latency.finish(&key, true);
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&local_dram)
            .map(|b| b.count),
        Some(1)
    );
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&pool_dram)
            .map(|b| b.count),
        Some(3)
    );
}

#[test]
fn rejected_slow_pooled_row_hit_falls_back_to_affordable_local_dram_at_same_endpoint() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 40 ms per 64-token chunk => 20 ms admission threshold for a 32-token full-prompt hit.
    set_measured_prefill_ns(&fixture, &mut worker, 40_000_000);

    let local_dram = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Dram,
    };
    let pool_dram = RowRestoreSource {
        pooled: true,
        tier: flare_selene::Tier::Dram,
    };
    // Poison pooled DRAM row latency (50 ms >> 20 ms threshold) while local DRAM is fast.
    observe_row_samples(&mut worker, pool_dram, &[0.050, 0.055, 0.045]);
    assert!(worker.row_restore_latency.estimate_seconds(pool_dram) >= 0.045);
    assert_eq!(worker.row_restore_latency.estimate_seconds(local_dram), 0.0);

    let (req, _guard, mut local_hit) = incoming_with_hit(&fixture, vec![9; 32], 4, 32);
    assert_eq!(local_hit.pages, 0);
    local_hit.tier = flare_selene::Tier::Dram;
    local_hit.pooled = false;
    local_hit.estimated_seconds = 0.001;
    let key = local_hit.key;

    let mut pooled_hit = local_hit.clone();
    pooled_hit.pooled = true;

    let mut fake = FakeStore::new(Some(local_hit));
    fake.pooled = true;
    fake.pool_candidates = vec![pool_dram_candidate(key)];
    // `lookup_for` returns the slow pooled candidate first, while local `lookup` holds
    // the affordable local DRAM copy at the exact same endpoint.
    fake.pool_hit = Some(pooled_hit);
    worker.attach_store(Some(Box::new(fake)));

    sender.send(WorkerMessage::Text(vec![req])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let fetched = &fake_store(&mut worker).fetched;
    assert_eq!(
        fetched.len(),
        1,
        "affordable local DRAM copy at the same endpoint must be admitted after slow pooled row rejection"
    );
    assert!(!fetched[0].0.pooled);
    assert_eq!(fetched[0].0.consumed_tokens, 32);
    assert_eq!(fetched[0].0.key, key);
    let active0 = worker.active[0].as_ref().unwrap();
    assert_eq!(
        worker.scheduler.request(active0.request).unwrap().phase,
        RequestPhase::Inbound
    );
    assert_eq!(
        worker
            .row_restore_latency
            .in_flight
            .get(&key)
            .map(|(source, _)| *source),
        Some(local_dram)
    );
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&local_dram)
            .map(|b| b.in_flight),
        Some(1)
    );
    assert_eq!(
        worker
            .row_restore_latency
            .buckets
            .get(&pool_dram)
            .map(|b| b.in_flight),
        Some(0)
    );

    // When BOTH the pooled copy and the local copy are slow at the same endpoint,
    // admission rejects and advances `before` without looping.
    observe_row_samples(&mut worker, local_dram, &[0.050, 0.055, 0.045]);
    let (req2, _guard2, mut local_hit2) = incoming_with_hit(&fixture, vec![11; 32], 4, 32);
    local_hit2.tier = flare_selene::Tier::Dram;
    local_hit2.pooled = false;
    local_hit2.estimated_seconds = 0.001;
    let key2 = local_hit2.key;
    let mut pooled_hit2 = local_hit2.clone();
    pooled_hit2.pooled = true;
    let store = fake_store(&mut worker);
    store.pool_candidates = vec![pool_dram_candidate(key2)];
    store.pool_hit = Some(pooled_hit2);
    store.hit = Some(local_hit2);

    sender.send(WorkerMessage::Text(vec![req2])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(fake_store(&mut worker).fetched.len(), 1);
    assert_eq!(
        worker.active[1]
            .as_ref()
            .unwrap()
            .incoming
            .host_lookup_outcome,
        Some(crate::offload::LookupOutcome::CostRejected)
    );
}

#[test]
fn observe_prefill_rate_updates_on_half_filled_single_lane_prefill_and_skips_partial_or_multi_lane()
{
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let initial = worker.prefill_rate;
    let lane = |slot: u32, tokens: usize| crate::scheduler::ScheduledLane {
        request: RequestHandle {
            slot,
            generation: 1,
        },
        start_position: 0,
        tokens,
    };
    let make_step =
        |kind: GraphKind, token_capacity: usize, lanes: Vec<crate::scheduler::ScheduledLane>| {
            crate::scheduler::ScheduledStep {
                draft_tokens: 0,
                kind,
                batch_capacity: lanes.len().max(1),
                token_capacity,
                packed_token_capacity: 0,
                mixed: None,
                lanes,
                requires_feedback: true,
            }
        };
    let mut gpu_ns = [None; 16];
    gpu_ns[0] = Some(10_000_000); // 10 ms
    let timing = crate::execution::ExecutionTiming {
        gpu_ns,
        wall_ns: 10_000_000,
        queued: false,
        readiness: None,
        grammar_wait_ns: None,
    };

    // Under 50% fill (31 * 2 < 64) must be ignored.
    worker.observe_prefill_rate(&make_step(GraphKind::Prefill, 64, vec![lane(0, 31)]), 31, timing);
    assert_eq!(worker.prefill_rate, initial);

    // Multi-lane steps must be ignored even when each lane is >= 50% full.
    worker.observe_prefill_rate(
        &make_step(GraphKind::Prefill, 64, vec![lane(0, 32), lane(1, 32)]),
        64,
        timing,
    );
    assert_eq!(worker.prefill_rate, initial);

    // Non-prefill steps must be ignored.
    worker.observe_prefill_rate(&make_step(GraphKind::Decode, 1, vec![lane(0, 1)]), 1, timing);
    assert_eq!(worker.prefill_rate, initial);

    // Single-lane pure prefill at exactly 50% fill (32 / 64) updates the EMA.
    worker.observe_prefill_rate(&make_step(GraphKind::Prefill, 64, vec![lane(0, 32)]), 32, timing);
    let expected_first = 0.8 * initial + 0.2 * 3_200.0;
    assert!(
        (worker.prefill_rate - expected_first).abs() < 1e-6,
        "expected {expected_first}, got {}",
        worker.prefill_rate
    );

    // Single-lane terminal prefill at 100% fill (64 / 64) also updates the EMA.
    worker.observe_prefill_rate(
        &make_step(GraphKind::TerminalPrefill, 64, vec![lane(0, 64)]),
        64,
        timing,
    );
    let expected_second = 0.8 * expected_first + 0.2 * 6_400.0;
    assert!(
        (worker.prefill_rate - expected_second).abs() < 1e-6,
        "expected {expected_second}, got {}",
        worker.prefill_rate
    );
}

#[test]
fn row_restore_latency_recovers_on_first_fast_probe_after_single_slow_spike() {
    let fixture = Fixture::new();
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let local_dram = RowRestoreSource {
        pooled: false,
        tier: flare_selene::Tier::Dram,
    };

    // Single 500 ms spike (count == 1).
    worker.row_restore_latency.observe(local_dram, 0.500);
    assert!(worker.row_restore_latency.estimate_seconds(local_dram) >= 0.45);

    // Age last_median by 60 s so the estimate decays well below threshold.
    worker
        .row_restore_latency
        .buckets
        .get_mut(&local_dram)
        .unwrap()
        .last_median
        .as_mut()
        .unwrap()
        .1 = std::time::Instant::now() - std::time::Duration::from_secs(60);
    assert!(worker.row_restore_latency.estimate_seconds(local_dram) < 0.010);

    // Fast 2 ms recovery probe (count == 2): lower median must drop to ~2 ms, NOT jump back to 500 ms.
    worker.row_restore_latency.observe(local_dram, 0.002);
    let estimate = worker.row_restore_latency.estimate_seconds(local_dram);
    assert!(
        estimate <= 0.0025,
        "fast recovery probe must clear single slow spike (got {estimate:.6}s)"
    );
}

#[test]
fn full_gpu_hit_evicted_while_queued_issues_pool_lookup_on_next_admission() {
    use flare_selene::pool::{Answer, LookupState};

    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    fixture.config.limits.max_sequence_tokens = 256;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let _checkpoint = unpinned_checkpoint(&mut worker, 0, 70);
    let mut store = FakeStore::new(None);
    store.pooled = true;
    store.pending_tickets = true;
    worker.attach_store(Some(Box::new(store)));

    // Enqueue a prompt that starts as a full GPU hit: arrival skips pool lookup.
    let (incoming, _generation) = fixture.incoming(vec![0; 70], 4);
    worker.enqueue(vec![incoming]);
    assert!(fake_store(&mut worker).begun.is_empty());
    assert!(worker.pending[0].pool_lookup.is_none());
    assert_eq!(
        worker.pending[0]
            .pool_plan
            .as_ref()
            .unwrap()
            .resident_tokens(),
        70
    );

    // While the request is queued, evict its GPU checkpoint.
    evict_with_prompt(&mut worker, vec![9; 200]);

    // Next admission attempt must refresh pool_plan, issue a pool lookup from resident=0,
    // and hold the request while the lookup ticket is pending.
    let _ = worker.admit().unwrap();
    assert_eq!(fake_store(&mut worker).begun, [70]);
    assert_eq!(fake_store(&mut worker).begun_residents, [0]);
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(
        worker.pending[0]
            .pool_plan
            .as_ref()
            .unwrap()
            .resident_tokens(),
        0
    );
    assert!(matches!(
        worker.pending[0].pool_lookup.as_ref().unwrap().state(),
        LookupState::Pending
    ));
    assert!(fake_store(&mut worker).tickets_seen.is_empty());

    // Once the pool lookup answers, admission completes with the pool ticket.
    worker.pending[0]
        .pool_lookup
        .as_ref()
        .unwrap()
        .set_state(LookupState::Ready(Arc::new(Answer {
            candidates: vec![],
        })));
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert_eq!(worker.active.iter().flatten().count(), 1);
    assert_eq!(fake_store(&mut worker).tickets_seen, [true]);
}

fn enable_vlm_image_tokens(
    config: &mut ModelConfig,
    feature_token: u32,
    span: Option<crate::model::contract::ImageSpan>,
) {
    config.contract.vision = crate::model::VisionCapabilities {
        feature_slots: 4,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_features: 0,
        patch_capacities: vec![256],
    };
    config.contract.frontend.image_preparation =
        Some(crate::model::contract::ImagePreparationKind::Qwen);
    config.contract.frontend.image_layout = Some(crate::model::contract::ImageLayoutKind::Qwen);
    config.contract.frontend.image_tokens = Some(crate::model::contract::ImageTokenLayout {
        feature_token,
        span,
    });
}

#[test]
fn vlm_feature_token_survives_preemption_and_thinking_budget_readmission() {
    let feature_token = 18u32;
    let prompt_data = |n: usize| PromptData {
        positions: (0..n).map(|p| [p as i64; 3]).collect(),
        vision_token_indices: vec![-1; n],
        spans: vec![],
            ..PromptData::default()
    };

    // 1. KV preemption after decoding in-vocab feature_token (both with and without checkpoint
    // eviction, plus a second park/readmit round preserving the original prompt boundary).
    for evict_checkpoint in [false, true] {
        let mut fixture = Fixture::new();
        enable_vlm_image_tokens(&mut fixture.config, feature_token, None);
        fixture.config.prepared_sequence_tokens = 4096;
        fixture.config.limits.max_sequence_tokens = 4096;
        fixture.config.limits.pages = 6;
        fixture.config.limits.max_active = 2;
        let page_tokens = crate::model::scheduler_capabilities(&fixture.config).page_tokens;
        let budget = (page_tokens * 4) as u32;
        let (sender, receiver) = mpsc::channel();
        let (first, mut first_generation) = fixture.incoming_for(vec![0; 60], budget, prompt_data(60));
        let (second, mut second_generation) =
            fixture.incoming_for(vec![2; 60], budget, prompt_data(60));
        sender.send(WorkerMessage::Text(vec![first, second])).unwrap();
        let mut worker = fixture.worker_for(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let mut sequence = 0;
        while worker.parked.is_empty() {
            sequence += 1;
            assert!(sequence < (page_tokens * 8) as u64, "no request was parked");
            let step = worker.plan().unwrap().0.expect("page pressure must make progress");
            worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
            let sample = match step.kind {
                GraphKind::Decode | GraphKind::Resume => Some(feature_token),
                GraphKind::Prefill => {
                    let lane = &step.lanes[0];
                    let live = worker.scheduler.request(lane.request).unwrap();
                    (lane.start_position as usize + lane.tokens == live.prompt_tokens)
                        .then_some(feature_token)
                }
                _ => None,
            };
            let frame = completion(&worker, &step, sequence, sample);
            worker.complete(step.kind, frame).unwrap();
            worker.publish().unwrap();
            let _ = budget_events(&mut first_generation);
            let _ = budget_events(&mut second_generation);
        }
        let (parked_in, parked_state) = worker.parked.front().unwrap();
        assert_eq!(parked_state.carried.prompt_tokens, Some(60));
        assert!(parked_in.prompt.tokens[60..].contains(&feature_token));
        assert!(parked_in.prompt.data.vision_token_indices[60..].iter().all(|&i| i == -1));

        let running = worker
            .active
            .iter()
            .flatten()
            .map(|active| active.request)
            .collect::<Vec<_>>();
        worker.retire(&running).unwrap();
        if evict_checkpoint {
            let pressure = worker
                .scheduler
                .admit(RequestSpec {
                    prompt: vec![3; page_tokens * 5],
                    max_new_tokens: 1,
                    growable_output: false,
                    preserve_message_anchor: false,
                    message_boundaries: vec![],
                    conditioning: vec![],
                    grammar_constrained: false,
                    prompt_logprobs: false,
                })
                .unwrap();
            worker.scheduler.cancel(pressure).unwrap();
        }
        // Readmission succeeds without killing the worker thread.
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(worker.parked.is_empty());
        assert_eq!(worker.active.iter().flatten().count(), 1);
        let resumed_slot = worker
            .active
            .iter()
            .position(Option::is_some)
            .unwrap();
        // Drive prefill/restore and one decode step emitting feature_token again, then pack and verify.
        let mut saw_prefill = false;
        let mut decoded_after_readmit = false;
        for _ in 0..16 {
            let Some(step) = worker.plan().unwrap().0 else {
                break;
            };
            sequence += 1;
            worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
            if step.kind == GraphKind::Prefill {
                saw_prefill = true;
                let uploads = crate::model::Inputs::uploads(worker.inputs.as_ref().unwrap());
                let indices = uploads
                    .iter()
                    .find(|upload| upload.buffer == "vision_token_indices")
                    .unwrap()
                    .bytes;
                assert!(
                    indices
                        .chunks_exact(4)
                        .all(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()) == -1),
                    "decoded feature_token continuation must pack -1 vision_token_indices"
                );
            }
            let sample = match step.kind {
                GraphKind::Decode | GraphKind::Resume => {
                    decoded_after_readmit = true;
                    Some(feature_token)
                }
                GraphKind::Prefill => {
                    let lane = &step.lanes[0];
                    let live = worker.scheduler.request(lane.request).unwrap();
                    (lane.start_position as usize + lane.tokens == live.prompt_tokens)
                        .then_some(feature_token)
                }
                _ => None,
            };
            let frame = completion(&worker, &step, sequence, sample);
            worker.complete(step.kind, frame).unwrap();
            worker.publish().unwrap();
            if decoded_after_readmit {
                break;
            }
        }
        assert!(saw_prefill, "evict_checkpoint={evict_checkpoint}");
        assert!(decoded_after_readmit, "evict_checkpoint={evict_checkpoint}");

        // Trigger a second park (via non-terminal park_with_tokens)
        // and verify carried.prompt_tokens remains anchored at the original 60 prompt tokens.
        let live = worker
            .scheduler
            .request(worker.active[resumed_slot].as_ref().unwrap().request)
            .unwrap();
        let tokens = live.tokens().to_vec();
        let generated = live.generated_tokens;
        let remaining = worker.active[resumed_slot]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .max_new_tokens
            .saturating_sub(generated)
            .max(1);
        worker
            .park_with_tokens(resumed_slot, tokens, generated, remaining, false)
            .unwrap();
        assert_eq!(worker.parked.front().unwrap().1.carried.prompt_tokens, Some(60));
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 1);
    }

    // 2. thinking_token_budget park + readmit after decoding feature_token.
    let mut fixture = Fixture::new();
    enable_vlm_image_tokens(&mut fixture.config, feature_token, None);
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming_for(vec![0; 4], 2, prompt_data(4));
    incoming.prompt.reasoning_cut = Some(budget_cut(4, 3));
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker_for(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let mut sequence = 0;
    budget_pass(&mut worker, &mut sequence, &[feature_token, feature_token]);
    assert_eq!(worker.parked.len(), 1);
    assert_eq!(worker.parked.front().unwrap().1.carried.prompt_tokens, Some(4));
    assert_eq!(
        worker.parked.front().unwrap().0.prompt.tokens,
        vec![0, 0, 0, 0, feature_token, feature_token, 4]
    );
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert!(worker.parked.is_empty());
    budget_pass(&mut worker, &mut sequence, &[2, 2]);
    let (tokens, finished, _) = budget_events(&mut generation);
    assert_eq!(tokens, vec![feature_token, feature_token, 4, 2, 2]);
    assert_eq!(finished, vec![(4, 5, "length")]);
}

#[test]
fn worker_admit_isolates_admission_and_stop_matcher_failures_without_killing_worker() {
    #[derive(Clone, Copy)]
    enum FailureKind {
        FromPrompt,
        TokenStops,
        TextStops,
    }

    for kind in [
        FailureKind::FromPrompt,
        FailureKind::TokenStops,
        FailureKind::TextStops,
    ] {
        let mut fixture = Fixture::new();
        enable_vlm_image_tokens(&mut fixture.config, 18, None);
        let (sender, receiver) = mpsc::channel();
        let good_data = PromptData {
            positions: vec![[0; 3], [1; 3]],
            vision_token_indices: vec![-1, -1],
            spans: vec![],
            ..PromptData::default()
        };
        let (mut bad, mut bad_generation) = fixture.incoming_for(vec![1, 2], 4, good_data.clone());
        match kind {
            FailureKind::FromPrompt => {
                // Initial prompt places feature_token with -1 index so Admission::from_continuation fails.
                bad.prompt.tokens = vec![1, 18];
            }
            FailureKind::TokenStops => {
                bad.prompt.stop_sequences = vec![vec![fixture.config.contract.vocabulary as u32]];
            }
            FailureKind::TextStops => {
                bad.prompt.stop_strings = vec![String::new()];
            }
        }
        let (healthy, mut healthy_generation) = fixture.incoming_for(vec![1, 2], 4, good_data);
        sender.send(WorkerMessage::Text(vec![bad, healthy])).unwrap();

        let mut worker = fixture.worker_for(receiver);
        let initial_pages = worker.scheduler.free_page_count();
        let initial_slots = worker.scheduler.free_slot_count();

        // Worker::admit must succeed, fail only the malformed request, and admit the healthy peer.
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(matches!(
            bad_generation.events.try_recv(),
            Ok(GenerationEvent::Error(_))
        ));
        assert!(bad_generation.failure.lock().unwrap().is_some());
        assert_eq!(worker.active.iter().flatten().count(), 1);
        assert_eq!(worker.admissions.iter().flatten().count(), 1);
        assert!(healthy_generation.events.try_recv().is_err());

        // Retiring the healthy request must return every scheduler slot and page cleanly.
        let handle = worker.active.iter().flatten().next().unwrap().request;
        worker.retire(&[handle]).unwrap();
        assert_eq!(worker.scheduler.free_slot_count(), initial_slots);
        assert_eq!(worker.scheduler.free_page_count(), initial_pages);
        assert!(worker.admissions.iter().all(Option::is_none));
    }
}

fn text_http_fixture() -> Fixture {
    let mut fixture = Fixture::new();
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    fixture
}

fn chatml_tool_fixture() -> Fixture {
    let mut fixture = Fixture::reasoning();
    fixture.config.contract.frontend.tools = Some(crate::model::contract::ToolParser {
        kind: crate::model::contract::ToolParserKind::QwenCoder,
        wrapping_newlines: 0,
        tag_separator: String::new(),
        open: String::new(),
        close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    fixture
}

fn assert_finish_counts(text: &str, expected: &[(&str, u64)]) {
    let mut counts = std::collections::BTreeMap::new();
    for line in text.lines() {
        if let Some(sample) = line.strip_prefix("flare_requests_finished_total{finish_reason=\"") {
            let (label, count) = sample.split_once("\"} ").unwrap();
            assert!(counts.insert(label, count.parse::<u64>().unwrap()).is_none());
        }
    }
    for label in [
        "stop", "length", "stop_sequence", "tool_calls", "protocol_stop", "abort", "error",
    ] {
        let count = expected
            .iter()
            .find(|(reason, _)| *reason == label)
            .map_or(0, |&(_, n)| n);
        assert_eq!(counts.remove(label), Some(count), "{label}");
    }
    assert!(counts.is_empty(), "unexpected finish labels: {counts:?}");
}

fn worker_for_http_state<'a>(
    state: &'a super::super::HttpState,
    stop: &'a AtomicBool,
    receiver: mpsc::Receiver<WorkerMessage>,
) -> Worker<'a> {
    let config = state.runtime.config();
    let manifest = crate::model::testing::manifest(config);
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        crate::model::scheduler_capabilities_with_manifest(config, &manifest).unwrap(),
    )
    .unwrap();
    let mut graphs = manifest.graphs.clone();
    for graph in &mut graphs {
        graph.estimated_duration_ns = 1000;
    }
    scheduler.measured_graph_durations(&graphs).unwrap();
    let (_admin_tx, admin_rx) = mpsc::channel();
    let mut worker = Worker::new(
        config,
        &state.frontend,
        stop,
        state.runtime.metrics(),
        scheduler,
        receiver,
        admin_rx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.inputs = Some(crate::model::Inputs::new(config, &manifest).unwrap());
    worker
}

fn emit_worker_tokens(worker: &mut Worker<'_>, sequence: &mut u64, tokens: &[u32]) {
    let mut iter = tokens.iter().copied().peekable();
    for _ in 0..(tokens.len() * 4 + 32) {
        let Some(step) = worker.plan().unwrap().0 else {
            break;
        };
        let lane = &step.lanes[0];
        let live = worker.scheduler.request(lane.request).unwrap();
        let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
            || (step.kind == GraphKind::Prefill
                && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
        let token = if generates {
            match iter.next() {
                Some(token) => Some(token),
                None => break,
            }
        } else {
            None
        };
        *sequence += 1;
        worker.reserve_and_pack(&step, Fence(*sequence)).unwrap();
        let mut frame = completion(worker, &step, *sequence, token);
        let slot = lane.request.slot as usize;
        if token.is_some_and(|t| worker.config.eos_token_ids.contains(&t))
            && !worker.active[slot].as_ref().unwrap().incoming.prompt.ignore_eos
        {
            frame.records[slot].status = 2;
        }
        worker.complete(step.kind, frame).unwrap();
        worker.publish().unwrap();
    }
    assert!(iter.peek().is_none(), "worker did not consume all scripted tokens");
}

fn tool_request_body(path: &str, stream: bool, max_tokens: u32) -> serde_json::Value {
    match path {
        "/v1/chat/completions" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "a"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"n": {"type": "string"}}
                    }
                }
            }]
        }),
        "/v1/messages" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "a"}],
            "tools": [{
                "name": "lookup",
                "input_schema": {
                    "type": "object",
                    "properties": {"n": {"type": "string"}}
                }
            }]
        }),
        "/v1/responses" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_output_tokens": max_tokens,
            "input": "a",
            "tools": [{
                "type": "function",
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "string"}}
                }
            }]
        }),
        "/v1/completions" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_tokens": max_tokens,
            "prompt": "a"
        }),
        _ => panic!("unexpected path: {path}"),
    }
}

fn plain_request_body(path: &str, stream: bool, max_tokens: u32) -> serde_json::Value {
    match path {
        "/v1/chat/completions" | "/v1/messages" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "a"}]
        }),
        "/v1/responses" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_output_tokens": max_tokens,
            "input": "a"
        }),
        "/v1/completions" => serde_json::json!({
            "model": "qwen-worker-phases",
            "stream": stream,
            "max_tokens": max_tokens,
            "prompt": "a"
        }),
        _ => panic!("unexpected path: {path}"),
    }
}

#[tokio::test]
async fn http_final_responses_carry_request_timings_for_every_protocol() {
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    ] {
        for (stream, include_usage) in [(false, false), (true, true), (true, false)] {
            let has_usage_option = matches!(path, "/v1/chat/completions" | "/v1/completions");
            if stream && !include_usage && !has_usage_option {
                continue;
            }
            let (sender, receiver) = mpsc::sync_channel(4);
            let state = http_state_for(Fixture::new(), sender, None, &[]);
            let mut body = plain_request_body(path, stream, 1);
            if include_usage && has_usage_option {
                body["stream_options"] = serde_json::json!({"include_usage": true});
            }
            let response_task = send_http_generate(&state, path, body).await;
            let incoming = tokio::task::spawn_blocking(move || {
                receiver
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap()
                    .into_text()
            })
            .await
            .unwrap();
            incoming[0].record_submission(1_000_000);
            incoming[0].record_generated(11_000_000);
            incoming[0].record_drafts(2, 1);
            incoming[0].notify_admission(Ok(()));
            incoming[0].observe_token(1, 1);
            incoming[0].emit_token(1);
            let expected_prompt = incoming[0].prompt.tokens.len() as u64;
            incoming[0].emit_finished(GenerationEvent::Finished {
                prompt_tokens: incoming[0].prompt.tokens.len(),
                generated_tokens: 1,
                reused_prompt_tokens: 1,
                reason: "stop",
                stop_sequence: None,
                termination: crate::output::Termination::Eos,
            });
            let response = response_task.await.unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
            let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
            let frames: Vec<serde_json::Value> = if stream {
                std::str::from_utf8(&bytes)
                    .unwrap()
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str(data).unwrap())
                    .collect()
            } else {
                vec![serde_json::from_slice(&bytes).unwrap()]
            };
            let terminal = if stream {
                match path {
                    "/v1/messages" => frames.iter().find(|frame| frame["type"] == "message_delta").unwrap(),
                    "/v1/responses" => frames.iter().find(|frame| frame["type"] == "response.completed").unwrap(),
                    _ => frames.last().unwrap(),
                }
            } else {
                &frames[0]
            };
            assert_eq!(frames.iter().filter(|f| f.get("timings").is_some()).count(), 1);
            let timings = &terminal["timings"];
            assert_eq!(timings["cache_n"], 1, "{path} stream={stream}");
            assert_eq!(timings["prompt_ms"], 10.0, "{path} stream={stream}");
            assert_eq!(timings["predicted_n"], 1, "{path} stream={stream}");
            assert_eq!(timings["predicted_ms"], 0.0, "{path} stream={stream}");
            assert_eq!(timings["predicted_per_token_ms"], 0.0);
            assert_eq!(timings["predicted_per_second"], 0.0);
            assert_eq!(timings["draft_n"], 2);
            assert_eq!(timings["draft_n_accepted"], 1);
            for key in ["prompt_per_token_ms", "prompt_per_second"] {
                assert!(timings[key].as_f64().is_some_and(f64::is_finite));
            }
            let prompt_tokens = match (path, stream) {
                ("/v1/messages", _) => terminal["usage"]["input_tokens"].as_u64().unwrap()
                    + terminal["usage"]["cache_read_input_tokens"].as_u64().unwrap(),
                ("/v1/responses", true) => terminal["response"]["usage"]["input_tokens"].as_u64().unwrap(),
                ("/v1/responses", false) => terminal["usage"]["input_tokens"].as_u64().unwrap(),
                (_, true) if !include_usage => {
                    assert!(terminal.get("usage").is_none_or(serde_json::Value::is_null));
                    assert!(terminal["choices"][0]["finish_reason"].is_string());
                    expected_prompt
                }
                _ => terminal["usage"]["prompt_tokens"].as_u64().unwrap(),
            };
            assert_eq!(timings["prompt_n"].as_u64().unwrap() + 1, prompt_tokens);
            if path == "/v1/responses" {
                assert!(terminal["response"].get("timings").is_none());
            }
        }
    }
}

async fn send_http_generate(
    state: &Arc<super::super::HttpState>,
    path: &str,
    body: serde_json::Value,
) -> tokio::task::JoinHandle<axum::response::Response> {
    use axum::{Extension, extract::State};
    let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
    let request = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    tokio::spawn(super::super::http::generate(
        State(state.clone()),
        Extension(ingress),
        request,
    ))
}

#[tokio::test]
async fn tokenize_matches_prepared_chat_prompt() {
    use crate::model::contract::{ToolParser, ToolParserKind};
    use axum::{
        Extension,
        body::{Body, to_bytes},
        extract::State,
        http::{Request, StatusCode},
    };
    use serde_json::json;

    let mut fixture = Fixture::with_template(
        br#"{%- for m in messages -%}
            {%- if 'JSON schema:' in m.content -%}cccccc{%- else -%}a{%- endif -%}{%- mark -%}
        {%- endfor -%}
        {%- if tools -%}bbb{%- endif -%}
        {%- if enable_thinking == false -%}dd{%- endif -%}"#,
        &["<eos>", "<tool_call>", "</tool_call>", "</function>"],
        &["{", "}", "\"", ":", "1"],
    );
    fixture.config.contract.frontend.tools = Some(ToolParser {
        kind: ToolParserKind::QwenCoder,
        wrapping_newlines: 0,
        tag_separator: String::new(),
        open: String::new(),
        close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(fixture, sender, None, &[]);
    let (model, grammar) = state.text_runtime().unwrap();
    let messages = json!([{"role":"user","content":"a"}]);
    let tools = json!([{
        "type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}
    }]);
    let response_format = json!({
        "type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}
    });
    let cases = [
        (json!({"messages":messages}), 1),
        (json!({"messages":messages,"response_format":response_format}), 7),
        (json!({"messages":messages,"tools":tools}), 4),
        (json!({"messages":messages,"tools":tools,"tool_choice":"none"}), 1),
        (json!({"messages":messages,"reasoning_effort":"none"}), 3),
    ];
    for (body, expected_count) in cases {
        let response = super::super::tokenize::handle(
            State(state.clone()),
            Extension(Arc::from([model.config().model_id.clone()])),
            Extension(Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap())),
            Request::post("/tokenize")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let actual: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, StatusCode::OK, "{body}: {actual}");
        let decoded =
            super::super::protocol::decode(super::super::protocol::Protocol::Chat, body.clone(), false)
                .unwrap();
        let chat = super::super::request::prepare_inference_cached(
            &state.frontend,
            None,
            grammar,
            model.config(),
            &decoded.request,
            0,
            true,
            model.input_store(),
        )
        .unwrap_or_else(|error| panic!("chat preparation failed for {body}: {error}"));
        assert_eq!(actual["tokens"], json!(chat.prompt.tokens), "{body}");
        assert_eq!(actual["count"], json!(expected_count), "{body}");
    }
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
}

#[tokio::test]
async fn tokenize_continuation_and_strict_tool_validation() {
    use axum::{Extension, body::{Body, to_bytes}, extract::State, http::{Request, StatusCode}};
    use crate::model::contract::{ToolParser, ToolParserKind};
    let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter().filter(|ch| !matches!(ch, 'a' | 'b' | 'c' | 'd' | 'x'))
        .map(|ch| ch.to_string()).collect::<Vec<_>>();
    alphabet.sort();
    let alphabet_refs = alphabet.iter().map(String::as_str).collect::<Vec<_>>();
    let mut fixture = Fixture::with_template(
        br#"{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}{% if add_generation_prompt %}b{% endif %}"#,
        &["<eos>", "<tool_call>", "</tool_call>", "</function>"], &alphabet_refs,
    );
    fixture.config.limits.max_sequence_tokens = 1;
    fixture.config.contract.frontend.tools = Some(ToolParser {
        kind: ToolParserKind::QwenCoder, wrapping_newlines: 0,
        tag_separator: String::new(), open: String::new(), close: String::new(),
        args_marker: String::new(),
        call_id_marker: String::new(),
    });
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(fixture, sender, None, &[]);
    let messages = serde_json::json!([{"role":"assistant","content":"aaa"}]);
    let user = serde_json::json!([{"role":"user","content":"aaa"}]);
    let tool = |schema| serde_json::json!([{"type":"function","function":{
        "name":"lookup","strict":true,"parameters":schema
    }}]);
    let cases = [
        (serde_json::json!({"messages":messages,"chat_template_kwargs":{"continue_final_message":true}}), StatusCode::OK),
        (serde_json::json!({"messages":messages,"continue_final_message":"content"}), StatusCode::OK),
        (serde_json::json!({"messages":messages,"continue_final_message":true,"add_generation_prompt":true}), StatusCode::BAD_REQUEST),
        (serde_json::json!({"messages":messages,"continue_final_message":true,"response_format":{"type":"json_object"}}), StatusCode::BAD_REQUEST),
        (serde_json::json!({"messages":user,"tools":tool(serde_json::json!({"type":"object","properties":{},"required":[],"additionalProperties":false}))}), StatusCode::OK),
        (serde_json::json!({"messages":user,"tools":tool(serde_json::json!({"type":"object"}))}), StatusCode::BAD_REQUEST),
        (serde_json::json!({"messages":user,"truncate_prompt_tokens":1}), StatusCode::BAD_REQUEST),
        (serde_json::json!({"messages":user,"media_io_kwargs":{"image":{"timeout":1}}}), StatusCode::BAD_REQUEST),
    ];
    for (body, expected) in cases {
        let response = super::super::tokenize::handle(
            State(state.clone()), Extension(Arc::from([state.runtime.config().model_id.clone()])),
            Extension(Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap())),
            Request::post("/tokenize").body(Body::from(body.to_string())).unwrap(),
        ).await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
        let actual: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, expected, "{body}: {actual}");
        if status == StatusCode::OK {
            assert!(actual["count"].as_u64().unwrap() > 1, "{body}: {actual}");
            assert_eq!(actual["max_model_len"], 1);
        }
    }
    assert!(receiver.try_recv().is_err());
}

#[tokio::test]
async fn tokenize_chat_rejects_special_tokens_even_with_bos_template() {
    use axum::{Extension, body::{Body, to_bytes}, extract::State, http::{Request, StatusCode}};
    for bos in [false, true] {
        let fixture = Fixture::with_template_and_bos(
            b"{% mark %}{{ messages[0].content }}", &["<eos>"], &[], bos,
        );
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(fixture, sender, None, &[]);
        let (model, grammar) = state.text_runtime().unwrap();
        let call = |body: serde_json::Value| {
            let state = state.clone();
            let names = Extension(Arc::from([state.runtime.config().model_id.clone()]));
            async move {
                let ingress = Extension(Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap()));
                super::super::tokenize::handle(
                    State(state), names, ingress,
                    Request::post("/tokenize").body(Body::from(body.to_string())).unwrap(),
                ).await
            }
        };
        let response = call(serde_json::json!({"messages":[{"role":"user","content":"aaa"}],"add_special_tokens":true})).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(value["error"]["message"].as_str().unwrap().contains("add_special_tokens"), "{value}");
        // Chat matches the shared preparation pipeline exactly: no BOS is
        // prepended even when the tokenizer post-processor injects one.
        let body = serde_json::json!({"messages":[{"role":"user","content":"aaa"}],"add_special_tokens":false});
        let response = call(body.clone()).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let decoded = super::super::protocol::decode(
            super::super::protocol::Protocol::Chat, body, false).unwrap();
        let chat = super::super::request::prepare_inference_cached(
            &state.frontend, None, grammar, model.config(), &decoded.request, 0, true,
            model.input_store()).unwrap();
        assert_eq!(value["tokens"], serde_json::json!(chat.prompt.tokens), "{value}");
        // Raw control on the same fixture: the post-processor is live, so a
        // chat path that had run it would have gained a leading BOS.
        for add in [true, false] {
            let response = call(serde_json::json!({"prompt":"ab","add_special_tokens":add})).await;
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["count"].as_u64().unwrap(), 2 + u64::from(add && bos), "{value}");
        }
        assert!(receiver.try_recv().is_err());
    }
}

#[tokio::test]
async fn tokenize_caps_over_context_prompts_and_enforces_rejected_tokens() {
    use axum::{Extension, body::{Body, to_bytes}, extract::State, http::{Request, StatusCode}};
    let mut fixture = Fixture::with_template(b"{% mark %}{{ messages[0].content }}", &["<eos>"], &[]);
    fixture.config.limits.max_sequence_tokens = 1;
    // Fixture vocabulary: a=0, b=1, c=2, d=3, x=4.
    fixture.config.contract.frontend.rejected_tokens = vec![1];
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(fixture, sender, None, &[]);
    let cases = [
        // Exactly four times the context stays countable; one more does not.
        (r#"{"prompt":"acdx","add_special_tokens":false}"#, StatusCode::OK, None),
        (r#"{"prompt":"acdxa","add_special_tokens":false}"#, StatusCode::BAD_REQUEST, Some("tokenization limit")),
        // The raw path is the only one the frontend contract guards itself.
        (r#"{"prompt":"cab","add_special_tokens":false}"#, StatusCode::BAD_REQUEST, Some("outside the prepared frontend contract")),
    ];
    for (body, expected, message) in cases {
        let response = super::super::tokenize::handle(
            State(state.clone()), Extension(Arc::from([state.runtime.config().model_id.clone()])),
            Extension(Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap())),
            Request::post("/tokenize").body(Body::from(body)).unwrap(),
        ).await;
        assert_eq!(response.status(), expected, "{body}");
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        if let Some(message) = message {
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert!(value["error"]["message"].as_str().unwrap().contains(message), "{body}: {value}");
        }
    }
    assert!(receiver.try_recv().is_err());
}

#[tokio::test]
async fn tokenize_router_validates_requests_and_authentication() {
    use std::io::{Read, Write};
    let (sender, receiver) = mpsc::sync_channel(4);
    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 1;
    let state = http_state_for(fixture, sender, Some("serving-key".into()), &[]);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let counted = state.clone();
    let router = super::super::router(state, &["alias".into()], 65536);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let result = tokio::task::spawn_blocking(move || {
        let cases = [
            ("", r#"{"prompt":"aaa"}"#, 401, Some("authentication_error")),
            ("Authorization: Bearer serving-key\r\n", r#"{"model":"missing","prompt":"a"}"#, 404, Some("model_not_found")),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","messages":[]}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","truncation":true}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","max_length":1}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","chat_template":"x"}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","mm_processor_kwargs":{"x":1}}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","media_io_kwargs":{"image":{"timeout":1}}}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"prompt":"a","unknown":true}"#, 400, None),
            ("Authorization: Bearer serving-key\r\n", r#"{"model":"alias","prompt":"aaa","return_token_strs":true}"#, 200, None),
        ];
        for (auth, body, expected, code) in cases {
            let mut stream = std::net::TcpStream::connect(address).unwrap();
            stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            write!(stream, "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
            assert_eq!(status, expected, "{body}");
            let value: serde_json::Value = serde_json::from_str(body).unwrap();
            if let Some(code) = code { assert_eq!(value["error"]["code"], code); }
            if status == 200 {
                assert_eq!(value["max_model_len"], 1);
                assert!(value["count"].as_u64().unwrap() > 1, "{value}");
                assert_eq!(value["tokens"].as_array().unwrap().len(), value["token_strs"].as_array().unwrap().len());
            }
        }
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut encoder, br#"{"prompt":"aaa"}"#).unwrap();
        let compressed = encoder.finish().unwrap();
        let mut stream = std::net::TcpStream::connect(address).unwrap();
        stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        write!(stream, "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer serving-key\r\nContent-Encoding: gzip\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", compressed.len()).unwrap();
        stream.write_all(&compressed).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        assert_eq!(head.split_whitespace().nth(1).unwrap(), "200", "{body}");
        assert!(body.contains("\"count\":3"), "{body}");
        // Every request that reached the handler counted: all cases except
        // the unauthenticated one, which the router layer rejects first.
        assert_eq!(
            counted.runtime.metrics().http_requests[super::super::metrics::Metrics::HTTP_REQUEST_TOKENIZE]
                .load(std::sync::atomic::Ordering::Relaxed),
            10
        );
        assert!(receiver.try_recv().is_err());
    }).await;
    server.abort();
    result.unwrap();
}

async fn wait_for_admitted(worker: &mut Worker<'_>, count: usize) {
    for _ in 0..1000 {
        let _ = worker.admit().unwrap();
        if worker.active.iter().filter(|slot| slot.is_some()).count() == count {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!(
        "timed out waiting for {count} admitted request(s); active={}",
        worker.active.iter().filter(|slot| slot.is_some()).count()
    );
}

async fn scrape_metrics(state: &Arc<super::super::HttpState>) -> String {
    let response = super::super::metrics(
        axum::extract::State(state.clone()),
        "/metrics".parse().unwrap(),
        axum::http::HeaderMap::new(),
    )
    .await;
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    assert_eq!(
        response.headers()["content-type"],
        "text/plain; version=0.0.4; charset=utf-8"
    );
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.into()).unwrap()
}

#[tokio::test]
async fn metrics_scrape_reports_configured_draft_depth_before_the_first_round() {
    for (enabled, fixed, expected) in [(false, None, 0), (true, None, 7), (true, Some(2), 5)] {
        let mut fixture = Fixture::new();
        if enabled {
            fixture.config.speculative_widths = (1..=8).collect();
            fixture.config.speculative_fixed_width = fixed;
        }
        let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
        // A width-two target can verify a prefix of a longer proposal.
        for graph in &mut graphs {
            if graph.kind == GraphKind::Speculative && graph.token_capacity == 2 {
                graph.draft_tokens = 5;
            }
        }
        fixture.metrics = Arc::new(
            super::super::metrics::Metrics::new(0, 0, 0, fixture.config.completion_token_capacity)
                .with_speculation(&fixture.config, &graphs),
        );
        let (sender, _receiver) = mpsc::sync_channel(4);
        let state = http_state_for(fixture, sender, None, &[]);
        let text = scrape_metrics(&state).await;
        for (name, kind) in [
            ("speculative_draft_tokens", "gauge"),
            ("swapped_requests", "gauge"),
            ("requests_finished_total", "counter"),
        ] {
            assert_eq!(text.matches(&format!("# HELP flare_{name} ")).count(), 1);
            assert_eq!(text.matches(&format!("# TYPE flare_{name} {kind}\n")).count(), 1);
        }
        assert!(text.contains(&format!("\nflare_speculative_draft_tokens {expected}\n")));
        assert!(text.contains("\nflare_swapped_requests 0\n"));
        assert_finish_counts(&text, &[]);
        assert!(text.contains("flare_speculative_drafts_total{depth=\"15\",source=\"mtp\",outcome=\"offered\"} 0\n"));
    }
}

#[tokio::test]
async fn metrics_scrape_tracks_preemption_through_blocked_readmission_and_abort() {
    for shutdown in [false, true] {
        let mut fixture = Fixture::new();
        fixture.config.prepared_sequence_tokens = 512;
        fixture.config.limits.max_sequence_tokens = 512;
        fixture.config.limits.pages = 4;
        fixture.config.limits.max_active = 2;
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(fixture, sender, None, &[]);
        let model = state.runtime.as_text().unwrap();
        let prompt = |token| {
            let data = PromptData {
                positions: (0..64).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; 64],
                ..Default::default()
            };
            let mut prompt = Fixture::prompt_for(vec![token; 64], 192, data);
            prompt.sampling = model.config().sampling_defaults.clone();
            prompt
        };
        let generations = model.generate_many(vec![prompt(0), prompt(2)]).unwrap();
        let stop = AtomicBool::new(false);
        let mut worker = worker_for_http_state(&state, &stop, receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.scheduler.stats().active_requests, 2);
        let mut seq = 0;
        while worker.parked.is_empty() {
            assert!(seq < 256, "expected page pressure");
            emit_worker_tokens(&mut worker, &mut seq, &[1]);
        }
        // Both decoders can run out of pages before either checkpoint retires.
        // Readmission leaves only one request waiting, regardless of which won.
        let _ = worker.admit().unwrap();
        assert_eq!(worker.parked.len(), 1);
        let waiting = &worker.parked[0].0;
        assert!(waiting.blocked.is_some());
        let reader = generations
            .iter()
            .find(|g| Arc::ptr_eq(&g.cancelled, &waiting.cancelled))
            .unwrap();
        let preemptions = worker.scheduler.stats().preemptions;
        assert!(preemptions > 0);
        let events = format!("\nflare_preemptions_total {preemptions}\n");
        worker.update_metrics();
        let parked = scrape_metrics(&state).await;
        assert!(parked.contains("\nflare_swapped_requests 1\n"));
        assert!(parked.contains(&events));
        assert_finish_counts(&parked, &[]);
        if shutdown {
            worker.fail_all(&Error::execution(ExecutionError::Worker, "worker stopped"));
        } else {
            reader.cancel();
            let _ = worker.admit().unwrap();
            assert!(worker.parked.is_empty());
        }
        worker.update_metrics();
        let terminal = scrape_metrics(&state).await;
        assert!(terminal.contains("\nflare_swapped_requests 0\n"));
        assert!(terminal.contains(&events));
        if shutdown {
            assert_finish_counts(&terminal, &[("error", 2)]);
        } else {
            assert_finish_counts(&terminal, &[("abort", 1)]);
        }
    }
}

#[tokio::test]
async fn metrics_scrape_counts_validated_tool_calls_but_not_truncated_or_stopped_calls() {
    for reason in ["tool_calls", "length", "stop_sequence"] {
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(chatml_tool_fixture(), sender, None, &[]);
        let stop = AtomicBool::new(false);
        let path = "/v1/chat/completions";
        let mut body = tool_request_body(path, true, 9);
        let mut tokens = [
            "</think>", "<tool_call>", "<function=lookup>", "<parameter=n>", "a",
            "</parameter>", "</function>", "</tool_call>", "<eos>",
        ].map(|s| state.frontend.tokenizer().token_to_id(s).unwrap());
        if reason != "tool_calls" {
            tokens[8] = state.frontend.tokenizer().token_to_id("b").unwrap();
        }
        if reason == "stop_sequence" {
            body["stop"] = serde_json::json!("b");
        }
        let response = send_http_generate(&state, path, body).await;
        let mut worker = worker_for_http_state(&state, &stop, receiver);
        wait_for_admitted(&mut worker, 1).await;
        emit_worker_tokens(&mut worker, &mut 0, &tokens);
        assert!(worker.active.iter().all(Option::is_none));
        let response = response.await.unwrap();
        assert_finish_counts(&scrape_metrics(&state).await, &[]);
        let bytes = axum::body::to_bytes(response.into_body(), 65536)
            .await
            .unwrap();
        let wire_reason = if reason == "stop_sequence" { "stop" } else { reason };
        assert!(
            std::str::from_utf8(&bytes)
                .unwrap()
                .contains(&format!("\"finish_reason\":\"{wire_reason}\""))
        );
        let text = scrape_metrics(&state).await;
        assert_finish_counts(&text, &[(reason, 1)]);
        assert!(text.contains("\nflare_requests_completed_total 1\n"));
    }
}

#[test]
fn validated_native_output_keeps_the_worker_finish_reason() {
    let fixture = Fixture::new();
    let (runtime, receiver) = group_runtime(&fixture, 1);
    let data = PromptData {
        positions: vec![[0; 3]],
        vision_token_indices: vec![-1],
        ..Default::default()
    };
    let prompt = Fixture::prompt_for(vec![0], 1, data);
    let mut generation = runtime
        .generate_for_output(vec![prompt], None)
        .unwrap()
        .remove(0);
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    budget_pass(&mut worker, &mut 0, &[1]);
    assert_eq!(budget_events(&mut generation).1, [(1, 1, "length")]);
    assert_finish_counts(&worker.metrics.render(), &[]);
    generation.complete_output();
    drop(generation);
    assert_finish_counts(&worker.metrics.render(), &[("length", 1)]);
}

#[tokio::test]
async fn output_stream_tool_call_parse_failure_counts_as_failed_not_cancelled() {
    use futures_util::StreamExt;
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(chatml_tool_fixture(), sender, None, &[]);
        let stop = AtomicBool::new(false);
        let tok = |text: &str| state.frontend.tokenizer().token_to_id(text).unwrap();
        let response_task = send_http_generate(&state, path, tool_request_body(path, true, 20)).await;
        let mut worker = worker_for_http_state(&state, &stop, receiver);
        // Wait for the HTTP task to enqueue the request, then admit and emit a
        // malformed ChatML tool call with duplicate parameter names while keeping
        // the request active in the worker.
        wait_for_admitted(&mut worker, 1).await;
        let mut seq = 1;
        emit_worker_tokens(
            &mut worker,
            &mut seq,
            &[
                tok("</think>"),
                tok("<tool_call>"),
                tok("<function=lookup>"),
                tok("<parameter=n>"),
                tok("a"),
                tok("</parameter>"),
                tok("<parameter=n>"),
                tok("b"),
                tok("</parameter>"),
                tok("</function>"),
                tok("</tool_call>"),
            ],
        );
        assert!(
            worker.active[0].is_some(),
            "{path}: worker should still hold active slot before stream aborts"
        );
        let response = response_task.await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
        let mut body_bytes = Vec::new();
        let mut stream = response.into_body().into_data_stream();
        while let Some(chunk) = stream.next().await {
            body_bytes.extend_from_slice(&chunk.unwrap());
        }
        let payload = String::from_utf8(body_bytes).unwrap();
        assert!(
            payload.contains("tool parameter names must be nonempty and unique"),
            "{path}: expected SSE parse error frame, got {payload:?}"
        );
        // Worker observes the closed channel / cancellation on the next decode
        // step and admit pass; the request must stay failed, never cancelled.
        emit_worker_tokens(&mut worker, &mut seq, &[tok("a")]);
        let _ = worker.admit().unwrap();
        assert!(worker.active.iter().all(Option::is_none), "{path}");
        assert_eq!(worker.scheduler.stats().active_requests, 0, "{path}");
        assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 1, "{path}");
        assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 0, "{path}");
        assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0, "{path}");
    }
}

#[tokio::test]
async fn output_failure_after_worker_completion_counts_as_failed_without_double_counting() {
    use futures_util::StreamExt;
    for (stream_mode, incomplete_at_eos) in [(true, false), (true, true), (false, true)] {
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(chatml_tool_fixture(), sender, None, &[]);
        let stop = AtomicBool::new(false);
        let tok = |text: &str| state.frontend.tokenizer().token_to_id(text).unwrap();
        let response_task = send_http_generate(
            &state,
            "/v1/chat/completions",
            tool_request_body("/v1/chat/completions", stream_mode, 20),
        )
        .await;
        let mut worker = worker_for_http_state(&state, &stop, receiver);
        wait_for_admitted(&mut worker, 1).await;
        let mut seq = 1;
        let tokens = if incomplete_at_eos {
            vec![tok("</think>"), tok("<tool_call>"), tok("<function=lookup>"), tok("<eos>")]
        } else {
            vec![
                tok("</think>"),
                tok("<tool_call>"),
                tok("<function=lookup>"),
                tok("<parameter=n>"),
                tok("a"),
                tok("</parameter>"),
                tok("<parameter=n>"),
                tok("b"),
                tok("</parameter>"),
                tok("</function>"),
                tok("</tool_call>"),
                tok("<eos>"),
            ]
        };
        emit_worker_tokens(&mut worker, &mut seq, &tokens);
        // Drain terminal checkpoint / publish phases so the worker finishes and
        // retires the active slot before HTTP decodes the buffered output.
        for _ in 0..16 {
            if worker.active.iter().all(Option::is_none) {
                break;
            }
            emit_worker_tokens(&mut worker, &mut seq, &[]);
            worker.publish().unwrap();
        }
        assert!(worker.active.iter().all(Option::is_none));
        let response = response_task.await.unwrap();
        if stream_mode {
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            let mut body_bytes = Vec::new();
            let mut stream = response.into_body().into_data_stream();
            while let Some(chunk) = stream.next().await {
                body_bytes.extend_from_slice(&chunk.unwrap());
            }
            let payload = String::from_utf8(body_bytes).unwrap();
            assert!(
                payload.contains("\"error\""),
                "expected SSE error frame for incomplete_at_eos={incomplete_at_eos}, got {payload:?}"
            );
        } else {
            assert_eq!(response.status(), axum::http::StatusCode::INTERNAL_SERVER_ERROR);
        }
        assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 1);
        assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0);
        assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 0);
        assert_finish_counts(&state.runtime.metrics().render(), &[("error", 1)]);
    }
}

#[tokio::test]
async fn http_client_disconnect_without_output_error_still_counts_as_cancelled() {
    use futures_util::StreamExt;
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    ] {
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(text_http_fixture(), sender, None, &[]);
        let stop = AtomicBool::new(false);
        let tok = |text: &str| state.frontend.tokenizer().token_to_id(text).unwrap();
        let response_task = send_http_generate(&state, path, plain_request_body(path, true, 10)).await;
        let mut worker = worker_for_http_state(&state, &stop, receiver);
        wait_for_admitted(&mut worker, 1).await;
        let mut seq = 1;
        emit_worker_tokens(&mut worker, &mut seq, &[tok("a")]);
        let response = response_task.await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK, "{path}");
        let mut stream = response.into_body().into_data_stream();
        assert!(stream.next().await.unwrap().is_ok(), "{path}");
        // Drop the HTTP response stream without any output failure.
        drop(stream);
        emit_worker_tokens(&mut worker, &mut seq, &[tok("b")]);
        let _ = worker.admit().unwrap();
        assert!(worker.active.iter().all(Option::is_none), "{path}");
        assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 1, "{path}");
        assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 0, "{path}");
        assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0, "{path}");
    }
}

#[tokio::test]
async fn http_normal_completion_and_multichoice_output_failure_accounting() {
    use futures_util::StreamExt;
    // Normal streaming and non-streaming completions across all protocols.
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/responses",
    ] {
        for stream_mode in [false, true] {
            let (sender, receiver) = mpsc::sync_channel(4);
            let state = http_state_for(text_http_fixture(), sender, None, &[]);
            let stop = AtomicBool::new(false);
            let tok = |text: &str| state.frontend.tokenizer().token_to_id(text).unwrap();
            let response_task =
                send_http_generate(&state, path, plain_request_body(path, stream_mode, 2)).await;
            let mut worker = worker_for_http_state(&state, &stop, receiver);
            wait_for_admitted(&mut worker, 1).await;
            let mut seq = 1;
            emit_worker_tokens(&mut worker, &mut seq, &[tok("a"), tok("<eos>")]);
            for _ in 0..16 {
                if worker.active.iter().all(Option::is_none) {
                    break;
                }
                emit_worker_tokens(&mut worker, &mut seq, &[]);
                worker.publish().unwrap();
            }
            let response = response_task.await.unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK, "{path} stream={stream_mode}");
            let mut stream = response.into_body().into_data_stream();
            while let Some(chunk) = stream.next().await {
                assert!(chunk.is_ok(), "{path} stream={stream_mode}");
            }
            assert_eq!(
                state.runtime.metrics().completed.load(Ordering::Relaxed),
                1,
                "{path} stream={stream_mode}"
            );
            assert_eq!(
                state.runtime.metrics().cancelled.load(Ordering::Relaxed),
                0,
                "{path} stream={stream_mode}"
            );
            assert_eq!(
                state.runtime.metrics().failed.load(Ordering::Relaxed),
                0,
                "{path} stream={stream_mode}"
            );
            assert_finish_counts(&state.runtime.metrics().render(), &[("stop", 1)]);
        }
    }

    // Multi-choice (n = 2): choice 0 fails in output decoding while choice 1 is
    // still active in the worker; choice 0 counts as failed and choice 1 cancels.
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(text_http_fixture(), sender, None, &[]);
    let stop = AtomicBool::new(false);
    let body = serde_json::json!({
        "model": "qwen-worker-phases",
        "prompt": "a",
        "max_tokens": 6,
        "stream": true,
        "n": 2
    });
    let response_task = send_http_generate(&state, "/v1/completions", body).await;
    let mut worker = worker_for_http_state(&state, &stop, receiver);
    wait_for_admitted(&mut worker, 2).await;
    // Mix token and protocol events on choice 0 so Decoder::push_protocol returns
    // an output-layer error while choice 1 remains live in the worker.
    worker.active[0].as_ref().unwrap().incoming.emit_token(0);
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .emit(GenerationEvent::Protocol(vec![crate::output::Piece::Text("bad".into())]));
    let response = response_task.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let mut body_bytes = Vec::new();
    let mut stream = response.into_body().into_data_stream();
    while let Some(chunk) = stream.next().await {
        body_bytes.extend_from_slice(&chunk.unwrap());
    }
    let payload = String::from_utf8(body_bytes).unwrap();
    assert!(
        payload.contains("cannot mix token decoding with worker-decoded protocol pieces"),
        "expected output error frame, got {payload:?}"
    );
    let _ = worker.admit().unwrap();
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0);

    // Multi-choice (n = 2): sibling choice 1 already finished generating in the
    // worker (`GENERATED`) before choice 0 fails in output decoding on its first
    // polled event. Because choice 1's buffered output was never delivered or
    // validated, dropping it counts as cancelled rather than completed.
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(text_http_fixture(), sender, None, &[]);
    let stop = AtomicBool::new(false);
    let body = serde_json::json!({
        "model": "qwen-worker-phases",
        "prompt": "a",
        "max_tokens": 6,
        "stream": true,
        "n": 2
    });
    let response_task = send_http_generate(&state, "/v1/completions", body).await;
    let mut worker = worker_for_http_state(&state, &stop, receiver);
    wait_for_admitted(&mut worker, 2).await;
    // Finish choice 1 on the worker side first so its outcome parks in GENERATED.
    let choice1 = worker.clear_active_slot(1).unwrap();
    worker.scheduler.cancel(choice1.request).unwrap();
    choice1.incoming.emit_finished(GenerationEvent::Finished {
        prompt_tokens: 1,
        generated_tokens: 0,
        reused_prompt_tokens: 0,
        reason: "stop",
        stop_sequence: None,
        termination: crate::output::Termination::Eos,
    });
    drop(choice1);
    // Fail choice 0 on its first event (cursor starts at 0) while choice 1's
    // buffered Finished remains unread in `generations[1]`.
    worker.active[0].as_ref().unwrap().incoming.emit(
        GenerationEvent::LogprobToken(crate::execution::TokenLogprobs {
            token: 0,
            logprob: 0.0,
            top: vec![],
        }),
    );
    let response = response_task.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let mut body_bytes = Vec::new();
    let mut stream = response.into_body().into_data_stream();
    while let Some(chunk) = stream.next().await {
        body_bytes.extend_from_slice(&chunk.unwrap());
    }
    let payload = String::from_utf8(body_bytes).unwrap();
    assert!(
        payload.contains("logprob decoder was not initialized"),
        "expected output error frame, got {payload:?}"
    );
    let _ = worker.admit().unwrap();
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0);

    assert_finish_counts(&state.runtime.metrics().render(), &[("error", 1), ("abort", 1)]);

    // Deferred client disconnect after the worker already finished generating
    // (`GENERATED`) and retired the active slot, before the HTTP stream reads
    // or validates the terminal event, counts as cancelled rather than completed.
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for(text_http_fixture(), sender, None, &[]);
    let stop = AtomicBool::new(false);
    let tok = |text: &str| state.frontend.tokenizer().token_to_id(text).unwrap();
    let response_task = send_http_generate(
        &state,
        "/v1/completions",
        plain_request_body("/v1/completions", true, 4),
    )
    .await;
    let mut worker = worker_for_http_state(&state, &stop, receiver);
    wait_for_admitted(&mut worker, 1).await;
    let mut seq = 1;
    emit_worker_tokens(&mut worker, &mut seq, &[tok("a"), tok("<eos>")]);
    for _ in 0..16 {
        if worker.active.iter().all(Option::is_none) {
            break;
        }
        emit_worker_tokens(&mut worker, &mut seq, &[]);
        worker.publish().unwrap();
    }
    assert!(worker.active.iter().all(Option::is_none));
    let response = response_task.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    // Drop the unread SSE stream without consuming or validating `Finished`.
    assert_finish_counts(&state.runtime.metrics().render(), &[]);
    drop(response);
    assert_finish_counts(&state.runtime.metrics().render(), &[("abort", 1)]);
    assert_eq!(state.runtime.metrics().cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(state.runtime.metrics().completed.load(Ordering::Relaxed), 0);
    assert_eq!(state.runtime.metrics().failed.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn continuous_usage_streams_report_reused_prompt_tokens_and_preserve_messages() {
    use axum::{Extension, extract::State};
    use serde_json::{Value, json};

    fn parse_sse_json(text: &str) -> Vec<(Option<String>, Value)> {
        let mut events = Vec::new();
        let mut current_event: Option<String> = None;
        for line in text.lines() {
            if let Some(name) = line.strip_prefix("event:") {
                current_event = Some(name.trim().to_owned());
            } else if let Some(data) = line.strip_prefix("data:") {
                let payload = data.trim();
                if payload != "[DONE]" {
                    events.push((
                        current_event.take(),
                        serde_json::from_str::<Value>(payload).unwrap(),
                    ));
                }
            }
        }
        events
    }

    // Drive requests through a single Worker so the scheduler publishes and
    // reuses a real prefix checkpoint across requests.
    let (http_tx, http_rx) = mpsc::sync_channel(8);
    let mut fixture = Fixture::new();
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    let state = http_state_for(fixture, http_tx, None, &[]);
    let (worker_tx, worker_rx) = mpsc::channel();
    let mut worker_fixture = Fixture::new();
    for graph in &mut worker_fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    let mut worker = worker_fixture.worker(worker_rx);
    let mut fence = 1u64;

    // Warm the prefix cache with a 13-token prompt of token 0 ("a").
    let (warm_incoming, _warm_generation) = worker_fixture.incoming(vec![0; 13], 1);
    worker_tx.send(WorkerMessage::Text(vec![warm_incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    for (kind, token) in [
        (GraphKind::Init, None),
        (GraphKind::Prefill, Some(1)),
        (GraphKind::Snapshot, None),
    ] {
        advance(&mut worker, kind, fence, token);
        fence += 1;
    }
    assert!(worker.publish().unwrap());
    assert!(worker.active.iter().all(Option::is_none));

    async fn run_http_with_worker(
        state: &Arc<super::super::HttpState>,
        http_rx: &mpsc::Receiver<WorkerMessage>,
        worker_tx: &mpsc::Sender<WorkerMessage>,
        worker: &mut Worker<'_>,
        fence: &mut u64,
        path: &str,
        body: Value,
        samples: &[u32],
    ) -> (Vec<(Option<String>, Value)>, Vec<u64>) {
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let request = axum::http::Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let response = tokio::spawn(super::super::http::generate(
            State(state.clone()),
            Extension(ingress),
            request,
        ));
        let mut incoming = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match http_rx.try_recv() {
                    Ok(incoming) => return incoming.into_text(),
                    Err(mpsc::TryRecvError::Empty) => tokio::task::yield_now().await,
                    Err(error) => panic!("{error}"),
                }
            }
        })
        .await
        .unwrap();
        for item in &mut incoming {
            item.prompt.data.vision_token_indices = vec![-1; item.prompt.tokens.len()];
        }
        worker_tx.send(WorkerMessage::Text(incoming)).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let reused_per_slot: Vec<u64> = worker
            .active
            .iter()
            .flatten()
            .map(|active| {
                worker
                    .scheduler
                    .request(active.request)
                    .unwrap()
                    .reused_prompt_tokens()
            })
            .collect();
        let reader = tokio::spawn(async move {
            let response = response.await.unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap()
        });
        let mut generated_per_slot = [0usize; 4];
        for _ in 0..64 {
            let _ = worker.admit().unwrap();
            let Some(step) = worker.plan().unwrap().0 else {
                if worker.active.iter().all(Option::is_none) {
                    break;
                }
                let _ = worker.publish().unwrap();
                continue;
            };
            let seq = *fence;
            *fence += 1;
            worker.reserve_and_pack(&step, Fence(seq)).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            for lane in &step.lanes {
                let live = worker.scheduler.request(lane.request).unwrap();
                let slot = lane.request.slot as usize;
                let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                    || (step.kind == GraphKind::Prefill
                        && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
                let token = generates.then(|| {
                    let idx = generated_per_slot[slot];
                    generated_per_slot[slot] += 1;
                    samples[idx.min(samples.len() - 1)]
                });
                records[slot] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: seq as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: live.generated_tokens as i64 + i64::from(token.is_some()),
                    token_id: token.map_or(-1, i64::from),
                    status: 1,
                    ..Default::default()
                };
            }
            let frame = FrameCompletion {
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs: Vec::new(), video_outputs: Vec::new(),
                fence: Fence(seq),
                graph_index: 0,
                timing: Default::default(),
                records: records.into(),
            };
            worker.complete(step.kind, frame).unwrap();
            let _ = worker.publish().unwrap();
            if worker.active.iter().all(Option::is_none) {
                break;
            }
        }
        assert!(worker.active.iter().all(Option::is_none));
        let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), reader)
            .await
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        (parse_sse_json(text), reused_per_slot)
    }

    // 1. Chat streaming with prefix reuse and continuous_usage_stats=true:
    // every chunk (initial role, intermediate content, finish, final usage)
    // must report the real reused prompt token count.
    let (chat_hit_events, chat_hit_reused) = run_http_with_worker(
        &state,
        &http_rx,
        &worker_tx,
        &mut worker,
        &mut fence,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "aaaaaaaaaaaaa"}],
            "max_tokens": 3,
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
        &[1, 2, 3],
    )
    .await;
    assert_eq!(chat_hit_reused, vec![13]);
    assert!(chat_hit_events.len() >= 5, "{chat_hit_events:?}");
    let final_cached = chat_hit_events
        .last()
        .unwrap()
        .1["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert_eq!(final_cached, 13);
    for (_, chunk) in &chat_hit_events {
        assert_eq!(
            chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 13,
            "chunk={chunk}"
        );
    }

    // 2. Chat streaming with zero prefix reuse still reports cached_tokens=0.
    let (chat_miss_events, chat_miss_reused) = run_http_with_worker(
        &state,
        &http_rx,
        &worker_tx,
        &mut worker,
        &mut fence,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "bbbbbbbbbbbbb"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
        &[2, 3],
    )
    .await;
    assert_eq!(chat_miss_reused, vec![0]);
    assert!(chat_miss_events.len() >= 4, "{chat_miss_events:?}");
    for (_, chunk) in &chat_miss_events {
        assert_eq!(
            chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
            "chunk={chunk}"
        );
    }

    // 3. Completions streaming with n=2 and prefix reuse reports the first
    // choice's cached_tokens on intermediate chunks and matches final usage.
    let (cmpl_events, cmpl_reused) = run_http_with_worker(
        &state,
        &http_rx,
        &worker_tx,
        &mut worker,
        &mut fence,
        "/v1/completions",
        json!({
            "prompt": "aaaaaaaaaaaaa",
            "n": 2,
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
        &[1, 2],
    )
    .await;
    assert_eq!(cmpl_reused, vec![13, 13]);
    assert!(cmpl_events.len() >= 5, "{cmpl_events:?}");
    for (_, chunk) in &cmpl_events {
        assert_eq!(
            chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 13,
            "chunk={chunk}"
        );
    }

    // 4. Anthropic Messages streaming preserves message_start=0 cache reads
    // and reports the actual cache_read_input_tokens on message_delta.
    let (msg_events, msg_reused) = run_http_with_worker(
        &state,
        &http_rx,
        &worker_tx,
        &mut worker,
        &mut fence,
        "/v1/messages",
        json!({
            "messages": [{"role": "user", "content": "aaaaaaaaaaaaa"}],
            "max_tokens": 2,
            "stream": true,
        }),
        &[1, 2],
    )
    .await;
    assert_eq!(msg_reused, vec![13]);
    let message_start = msg_events
        .iter()
        .find(|(name, _)| name.as_deref() == Some("message_start"))
        .expect("missing message_start");
    assert_eq!(message_start.1["message"]["usage"]["cache_read_input_tokens"], 0);
    assert_eq!(message_start.1["message"]["usage"]["input_tokens"], 13);
    let message_delta = msg_events
        .iter()
        .find(|(name, _)| name.as_deref() == Some("message_delta"))
        .expect("missing message_delta");
    assert_eq!(message_delta.1["usage"]["cache_read_input_tokens"], 13);
    assert_eq!(message_delta.1["usage"]["input_tokens"], 0);
}


#[tokio::test]
async fn completions_continuous_usage_tracks_staggered_first_choice_readiness() {
    use serde_json::{Value, json};

    let (response, incoming) = http_generation_request(
        "/v1/completions",
        json!({
            "prompt": ["aaaaaaaaaaaaa", "bbbbbbbbbbbbb"],
            "n": 2,
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
    )
    .await;
    assert_eq!(incoming.len(), 4);
    for item in &incoming {
        item.notify_admission(Ok(()));
    }

    let response = response.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let mut body = response.into_body().into_data_stream();

    async fn next_chunk(
        body: &mut (impl futures_util::Stream<Item = std::result::Result<axum::body::Bytes, axum::Error>> + Unpin),
    ) -> Value {
        use futures_util::StreamExt;
        loop {
            let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), body.next())
                .await
                .unwrap()
                .expect("stream ended unexpectedly")
                .unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            for line in text.lines() {
                if let Some(payload) = line.strip_prefix("data:") {
                    let payload = payload.trim();
                    if payload != "[DONE]" {
                        return serde_json::from_str(payload).unwrap();
                    }
                }
            }
        }
    }

    // Choice 1 (sibling of prompt 0) emits before prompt 0's first choice (index 0)
    // has reached its first token: sibling reuse (9) must not populate prompt 0.
    incoming[1].observe_token(1, 9);
    incoming[1].emit_token(1);
    let c1 = next_chunk(&mut body).await;
    assert_eq!(c1["choices"][0]["index"], 1);
    assert_eq!(c1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Prompt 0's first choice (index 0) reaches its first token with reused=5.
    incoming[0].observe_token(1, 5);
    incoming[0].emit_token(1);
    let c0 = next_chunk(&mut body).await;
    assert_eq!(c0["choices"][0]["index"], 0);
    assert_eq!(c0["usage"]["prompt_tokens_details"]["cached_tokens"], 5);

    // Prompt 1's first choice (index 2) reaches its first token with reused=3,
    // followed by sibling choice 3 with reused=7. Cumulative cached count is 5 + 3 = 8.
    incoming[2].observe_token(2, 3);
    incoming[2].emit_token(2);
    let c2 = next_chunk(&mut body).await;
    assert_eq!(c2["choices"][0]["index"], 2);
    assert_eq!(c2["usage"]["prompt_tokens_details"]["cached_tokens"], 8);

    incoming[3].observe_token(2, 7);
    incoming[3].emit_token(2);
    let c3 = next_chunk(&mut body).await;
    assert_eq!(c3["choices"][0]["index"], 3);
    assert_eq!(c3["usage"]["prompt_tokens_details"]["cached_tokens"], 8);

    for (idx, reused) in [(0, 5), (1, 9), (2, 3), (3, 7)] {
        incoming[idx].emit(GenerationEvent::Finished {
            prompt_tokens: incoming[idx].prompt.tokens.len(),
            generated_tokens: 1,
            reused_prompt_tokens: reused,
            reason: "stop",
            termination: crate::output::Termination::Eos,
            stop_sequence: None,
        });
    }
    let mut final_usage = None;
    use futures_util::StreamExt;
    while let Some(bytes) = tokio::time::timeout(std::time::Duration::from_secs(5), body.next())
        .await
        .unwrap()
    {
        let bytes = bytes.unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        for line in text.lines() {
            if let Some(payload) = line.strip_prefix("data:") {
                let payload = payload.trim();
                if payload != "[DONE]" {
                    let value: Value = serde_json::from_str(payload).unwrap();
                    assert_eq!(value["usage"]["prompt_tokens_details"]["cached_tokens"], 8);
                    if value["choices"].as_array().is_some_and(Vec::is_empty) {
                        final_usage = Some(value);
                    }
                }
            }
        }
    }
    assert_eq!(
        final_usage.expect("missing final usage chunk")["usage"]["prompt_tokens_details"]
            ["cached_tokens"],
        8
    );
}

#[tokio::test]
async fn chat_continuous_usage_preserves_initial_cached_tokens_across_preemption() {
    use axum::{Extension, extract::State};
    use serde_json::{Value, json};

    // Exercise both an initial prefix hit (13) and an initial prefix miss (0)
    // followed by preemption after token 1, checkpoint publication, and
    // readmission where the continuation prompt hits the newly published prefix.
    for (prompt_text, expected_cached) in [("aaaaaaaaaaaaa", 13u64), ("bbbbbbbbbbbbb", 0u64)] {
        let (http_tx, http_rx) = mpsc::sync_channel(8);
        let mut fixture = Fixture::new();
        for graph in &mut fixture.config.contract.graphs {
            graph.inputs.retain(|binding| {
                !matches!(
                    binding.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
        }
        let state = http_state_for(fixture, http_tx, None, &[]);
        let (worker_tx, worker_rx) = mpsc::channel();
        let mut worker_fixture = Fixture::new();
        for graph in &mut worker_fixture.config.contract.graphs {
            graph.inputs.retain(|binding| {
                !matches!(
                    binding.source,
                    crate::model::contract::ValueSource::ImageFeatureIndex
                        | crate::model::contract::ValueSource::ImageFeatureSlot
                )
            });
        }
        let mut worker = worker_fixture.worker(worker_rx);
        let mut fence = 1u64;

        // Warm prefix cache with 13 tokens of "a" so "aaaaaaaaaaaaa" hits (13)
        // while "bbbbbbbbbbbbb" misses (0).
        let (warm_incoming, _warm_generation) = worker_fixture.incoming(vec![0; 13], 1);
        worker_tx.send(WorkerMessage::Text(vec![warm_incoming])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        for (kind, token) in [
            (GraphKind::Init, None),
            (GraphKind::Prefill, Some(1)),
            (GraphKind::Snapshot, None),
        ] {
            advance(&mut worker, kind, fence, token);
            fence += 1;
        }
        assert!(worker.publish().unwrap());

        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(
                json!({
                    "messages": [{"role": "user", "content": prompt_text}],
                    "max_tokens": 3,
                    "stream": true,
                    "stream_options": {"include_usage": true, "continuous_usage_stats": true},
                })
                .to_string(),
            ))
            .unwrap();
        let response = tokio::spawn(super::super::http::generate(
            State(state.clone()),
            Extension(ingress),
            request,
        ));
        let mut incoming = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                match http_rx.try_recv() {
                    Ok(incoming) => return incoming.into_text(),
                    Err(mpsc::TryRecvError::Empty) => tokio::task::yield_now().await,
                    Err(error) => panic!("{error}"),
                }
            }
        })
        .await
        .unwrap();
        incoming[0].prompt.data.vision_token_indices = vec![-1; incoming[0].prompt.tokens.len()];
        worker_tx.send(WorkerMessage::Text(incoming)).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let handle = worker.active[0].as_ref().unwrap().request;
        assert_eq!(
            worker.scheduler.request(handle).unwrap().reused_prompt_tokens(),
            expected_cached
        );

        let reader = tokio::spawn(async move {
            let response = response.await.unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::OK);
            axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap()
        });

        // Generate token 1 before parking/preemption.
        let mut generated = 0usize;
        let samples = [1u32, 2, 3];
        while generated == 0 {
            let step = worker.plan().unwrap().0.unwrap();
            let seq = fence;
            fence += 1;
            worker.reserve_and_pack(&step, Fence(seq)).unwrap();
            let lane = &step.lanes[0];
            let live = worker.scheduler.request(lane.request).unwrap();
            let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                || (step.kind == GraphKind::Prefill
                    && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
            let token = generates.then(|| {
                let t = samples[generated];
                generated += 1;
                t
            });
            let frame = completion(&worker, &step, seq, token);
            worker.complete(step.kind, frame).unwrap();
            let _ = worker.publish().unwrap();
        }

        // Park the active request mid-decode (preserving carried.reused_prompt_tokens),
        // warm a checkpoint for the continuation prefix so readmission sees a different
        // live.reused_prompt_tokens() in the initial-miss case, then readmit and finish.
        let continuation = worker.scheduler.request(handle).unwrap().tokens().to_vec();
        worker
            .park_with_tokens(0, continuation.clone(), 1, 2, false)
            .unwrap();
        if expected_cached == 0 {
            let (warm_cont, _warm_cont_gen) = worker_fixture.incoming(vec![1; 13], 1);
            let saved_parked = worker.parked.pop_front().unwrap();
            worker_tx.send(WorkerMessage::Text(vec![warm_cont])).unwrap();
            assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
            for (kind, token) in [
                (GraphKind::Init, None),
                (GraphKind::Prefill, Some(2)),
                (GraphKind::Snapshot, None),
            ] {
                advance(&mut worker, kind, fence, token);
                fence += 1;
            }
            assert!(worker.publish().unwrap());
            worker.parked.push_front(saved_parked);
        }
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let readmitted = worker.active[0].as_ref().unwrap();
        assert_eq!(readmitted.carried.reused_prompt_tokens, Some(expected_cached));
        if expected_cached == 0 {
            assert_eq!(
                worker
                    .scheduler
                    .request(readmitted.request)
                    .unwrap()
                    .reused_prompt_tokens(),
                13
            );
        }

        for _ in 0..32 {
            let Some(step) = worker.plan().unwrap().0 else {
                if worker.active.iter().all(Option::is_none) {
                    break;
                }
                let _ = worker.publish().unwrap();
                continue;
            };
            let seq = fence;
            fence += 1;
            worker.reserve_and_pack(&step, Fence(seq)).unwrap();
            let lane = &step.lanes[0];
            let live = worker.scheduler.request(lane.request).unwrap();
            let generates = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                || (step.kind == GraphKind::Prefill
                    && lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64);
            let token = generates.then(|| {
                let t = samples[generated.min(samples.len() - 1)];
                generated += 1;
                t
            });
            let frame = completion(&worker, &step, seq, token);
            worker.complete(step.kind, frame).unwrap();
            let _ = worker.publish().unwrap();
            if worker.active.iter().all(Option::is_none) {
                break;
            }
        }
        assert!(worker.active.iter().all(Option::is_none));
        let bytes = tokio::time::timeout(std::time::Duration::from_secs(5), reader)
            .await
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let chunks: Vec<Value> = text
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .filter(|payload| *payload != "[DONE]")
            .map(|payload| serde_json::from_str::<Value>(payload).unwrap())
            .collect();
        assert!(chunks.len() >= 5, "{chunks:?}");
        for chunk in &chunks {
            assert_eq!(
                chunk["usage"]["prompt_tokens_details"]["cached_tokens"], expected_cached,
                "prompt={prompt_text} chunk={chunk}"
            );
        }
        assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 3);
    }
}

#[test]
fn repeated_deferred_store_retry_does_not_report_worker_progress() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store
        .store_outcomes
        .extend([Retry(StoreReason::Slabs), Retry(StoreReason::Slabs), Queued]);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);

    // First deferral enters deferred_stores -> genuine state transition.
    assert!(worker.service_store().unwrap());
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Slabs)]);

    // Progress bumps, store still returns Retry(Slabs) -> no state change, must not spin.
    fake_store(&mut worker).progress += 1;
    assert!(
        !worker.service_store().unwrap(),
        "repeated identical Retry(Slabs) must not report worker progress"
    );
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Slabs)]);

    // Progress bumps again, store accepts -> genuine progress and retry success.
    fake_store(&mut worker).progress += 1;
    assert!(worker.service_store().unwrap());
    assert!(worker.deferred_stores.is_empty());
    assert_eq!(
        fixture.metrics.host_retry_success.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn service_store_skips_unready_slab_retries_without_starving_ready_ones() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 4;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([
        Retry(StoreReason::Slabs),
        Retry(StoreReason::Slabs),
        Queued,
        Queued,
    ]);
    worker.attach_store(Some(Box::new(store)));
    let large = unpinned_checkpoint(&mut worker, 0, 64);
    let small = unpinned_checkpoint(&mut worker, 1, 64);

    // First pass defers both with StoreReason::Slabs.
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 2);
    assert_eq!(
        worker.deferred_stores,
        [(large, StoreReason::Slabs), (small, StoreReason::Slabs)]
    );

    // Mark only `small` as fitting in slabs and advance progress:
    // `large` must NOT be passed to store() (or export_fits()), while `small` succeeds.
    fake_store(&mut worker).retry_slabs_ready = Some([small].into_iter().collect());
    fake_store(&mut worker).progress += 1;
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 3);
    assert_eq!(fake_store(&mut worker).stored[2].id, small);
    assert_eq!(worker.deferred_stores, [(large, StoreReason::Slabs)]);
    assert_eq!(pins(&worker, small), 1);

    // Another progress tick while `large` still does not fit must skip export_fits()
    // (proven because a huge pending admission does NOT move `large` to deferred_copyouts)
    // and return Ok(false) so the worker can park instead of spinning.
    let (incoming, _generation) = fixture.incoming(vec![9; 240], 4);
    worker.pending.push_back(incoming);
    fake_store(&mut worker).progress += 1;
    assert!(!worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 3);
    assert!(worker.deferred_copyouts.is_empty());
    assert_eq!(worker.deferred_stores, [(large, StoreReason::Slabs)]);

    // Once slabs free up and headroom returns, `large` wakes up and succeeds.
    worker.pending.clear();
    fake_store(&mut worker).retry_slabs_ready = Some([large].into_iter().collect());
    fake_store(&mut worker).progress += 1;
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 4);
    assert_eq!(fake_store(&mut worker).stored[3].id, large);
    assert!(worker.deferred_stores.is_empty());
    assert_eq!(
        fixture.metrics.host_retry_success.load(Ordering::Relaxed),
        2
    );
}

#[test]
fn fresh_and_deferred_collision_without_progress_updates_reason_and_clears_waiter() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([
        Retry(StoreReason::Slabs),
        Retry(StoreReason::Inflight),
        Queued,
    ]);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);

    // Initial publication defers into `deferred_stores` with `Slabs`.
    assert!(worker.service_store().unwrap());
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Slabs)]);
    assert_eq!(fake_store(&mut worker).stored.len(), 1);

    // Same ID re-appears in `take_publications()` while `retry == false` (no progress bump)
    // and fails with a NEW reason (`Inflight`): must be processed once and replace the old reason.
    worker.scheduler.reoffer_publication(id);
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 2);
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Inflight)]);

    // Same ID re-appears in `take_publications()` while `retry == false` and succeeds (`Queued`):
    // must NOT leave a zombie waiter in `deferred_stores` and MUST credit `host_retry_success`.
    worker.scheduler.reoffer_publication(id);
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 3);
    assert!(
        worker.deferred_stores.is_empty(),
        "successful fresh attempt for previously deferred ID must not leave a zombie waiter"
    );
    assert_eq!(
        fixture.metrics.host_retry_success.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn fresh_and_deferred_collision_with_progress_processes_once_and_credits_retry_success() {
    use flare_selene::{StoreOutcome::*, StoreReason};
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 2;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    store.store_outcomes.extend([
        Retry(StoreReason::Slabs),
        Retry(StoreReason::Inflight),
        Queued,
    ]);
    worker.attach_store(Some(Box::new(store)));
    let id = unpinned_checkpoint(&mut worker, 0, 64);

    // Initial publication defers into `deferred_stores` with `Slabs`.
    assert!(worker.service_store().unwrap());
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Slabs)]);
    assert_eq!(fake_store(&mut worker).stored.len(), 1);

    // Mark `can_retry_slabs` false so only a fresh publication may bypass it, then
    // reoffer `id` AND bump `progress` (`retry == true`): must attempt `store()`
    // exactly once and update the deferred reason to `Inflight`.
    fake_store(&mut worker).retry_slabs_ready = Some(std::collections::HashSet::new());
    fake_store(&mut worker).progress += 1;
    worker.scheduler.reoffer_publication(id);
    assert!(worker.service_store().unwrap());
    assert_eq!(
        fake_store(&mut worker).stored.len(),
        2,
        "colliding fresh + deferred ID must be submitted at most once"
    );
    assert_eq!(worker.deferred_stores, [(id, StoreReason::Inflight)]);

    // Reoffer `id` again with `retry == true` and succeed (`Queued`):
    // must submit once, empty `deferred_stores`, and increment `host_retry_success`.
    fake_store(&mut worker).progress += 1;
    worker.scheduler.reoffer_publication(id);
    assert!(worker.service_store().unwrap());
    assert_eq!(fake_store(&mut worker).stored.len(), 3);
    assert!(worker.deferred_stores.is_empty());
    assert_eq!(
        fixture.metrics.host_retry_success.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn grammar_constrained_request_honors_string_stops_and_flushes_on_eos() {
    let fixture = Fixture::new();
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();

    let drive = |worker: &mut Worker<'_>, tokens: &[u32]| {
        let mut seq = 0u64;
        let mut emitted = 0usize;
        while let Some(step) = worker.plan().unwrap().0 {
            seq += 1;
            let token = match step.kind {
                GraphKind::Prefill | GraphKind::Decode => {
                    let next = tokens[emitted];
                    emitted += 1;
                    Some(next)
                }
                _ => None,
            };
            let step = planned(worker, step.kind, seq);
            let mut frame = completion(worker, &step, seq, token);
            if token == Some(5) {
                frame.records[step.lanes[0].request.slot as usize].status = 2;
            }
            worker.complete(step.kind, frame).unwrap();
        }
        assert_eq!(emitted, tokens.len());
    };

    // Case 1: Grammar allows "abcd" (tokens 0, 1, 2, 3) with string stop "bc".
    // Prefill emits 0 ("a"), decode emits 1 ("b", buffered prefix), decode emits 2 ("c") -> stops with "bc".
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0], 8);
    incoming.prompt.grammar = Some(compiler.compile_lark("start: \"abcd\"").unwrap());
    incoming.prompt.stop_strings = vec!["bc".to_owned()];
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    drive(&mut worker, &[0, 1, 2]);
    assert!(worker.active.iter().all(Option::is_none));

    let mut pieces = Vec::new();
    let mut finished = None;
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Protocol(chunk) => pieces.extend(chunk),
            GenerationEvent::Finished {
                generated_tokens,
                reason,
                termination,
                stop_sequence,
                ..
            } => {
                finished = Some((generated_tokens, reason, termination, stop_sequence));
            }
            GenerationEvent::ObservedToken { .. } => {}
            other => panic!("unexpected generation event: {other:?}"),
        }
    }
    assert_eq!(
        pieces,
        vec![
            crate::output::Piece::Token(0),
            crate::output::Piece::Text("a".to_owned()),
        ]
    );
    assert_eq!(
        finished,
        Some((
            3,
            "stop",
            crate::output::Termination::UserStop,
            Some("bc".to_owned()),
        ))
    );

    // Case 2: Grammar allows "ab" (tokens 0, 1) with string stop "bc".
    // Prefill emits 0 ("a"), decode emits 1 ("b", held as prefix of "bc"), decode emits 5 (<eos>) -> flushes "b".
    let (sender2, receiver2) = mpsc::channel();
    let (mut incoming2, mut generation2) = fixture.incoming(vec![0], 8);
    incoming2.prompt.grammar = Some(compiler.compile_lark("start: \"ab\"").unwrap());
    incoming2.prompt.stop_strings = vec!["bc".to_owned()];
    sender2.send(WorkerMessage::Text(vec![incoming2])).unwrap();
    let mut worker2 = fixture.worker(receiver2);
    assert_eq!(worker2.admit().unwrap(), ControlFlow::Continue(true));
    drive(&mut worker2, &[0, 1, 5]);
    worker2.publish().unwrap();
    assert!(worker2.active.iter().all(Option::is_none));

    let mut pieces2 = Vec::new();
    let mut finished2 = None;
    while let Ok(event) = generation2.events.try_recv() {
        match event {
            GenerationEvent::Protocol(chunk) => pieces2.extend(chunk),
            GenerationEvent::Finished {
                generated_tokens,
                reason,
                termination,
                stop_sequence,
                ..
            } => {
                finished2 = Some((generated_tokens, reason, termination, stop_sequence));
            }
            GenerationEvent::ObservedToken { .. } => {}
            other => panic!("unexpected generation event: {other:?}"),
        }
    }
    assert_eq!(
        pieces2,
        vec![
            crate::output::Piece::Token(0),
            crate::output::Piece::Text("a".to_owned()),
            crate::output::Piece::Token(1),
            crate::output::Piece::Text("b".to_owned()),
            crate::output::Piece::Token(5),
        ]
    );
    assert_eq!(
        finished2,
        Some((3, "stop", crate::output::Termination::Eos, None))
    );
}

const TML_TEST_SPECIALS: &[&str] = &[
    "<eos>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|content_tool_error|>",
    "<|content_xml|>",
    "<|content_image|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|begin_of_text|>",
];

struct TmlTestIds {
    eos: u32,
    model: u32,
    text: u32,
    think: u32,
    json_call: u32,
    end: u32,
    controls: Vec<(u32, String)>,
}

fn tml_test_fixture(speculative: bool, bind_grammar_enabled: bool) -> (Fixture, TmlTestIds) {
    use crate::model::contract::{GraphOperation, InputIndexing, ValueBinding, ValueSource};

    let mut fixture = Fixture::with_template(
        b"{% mark %}{{ messages[0].content }}",
        TML_TEST_SPECIALS,
        &[],
    );
    if speculative {
        fixture.config.speculative_widths = vec![1, 8];
        fixture.config.speculative_fixed_width = Some(8);
    }
    if bind_grammar_enabled {
        for graph in &mut fixture.config.contract.graphs {
            if matches!(
                graph.kind,
                GraphOperation::Prefill
                    | GraphOperation::TerminalPrefill
                    | GraphOperation::ScoredPrefill
                    | GraphOperation::Decode
                    | GraphOperation::Speculative
                    | GraphOperation::Mixed
                    | GraphOperation::Resume
            ) {
                graph.inputs.push(ValueBinding {
                    buffer: "sampling_grammar_enabled".into(),
                    source: ValueSource::GrammarEnabled,
                    indexing: InputIndexing::RequestRow,
                    value_offset: 0,
                    padding: 0,
                    tensor: String::new(),
                    parameter: String::new(),
                });
            }
        }
    }
    let tok = fixture.frontend.tokenizer();
    let id = |s: &str| tok.token_to_id(s).unwrap();
    let controls = TML_TEST_SPECIALS[1..]
        .iter()
        .map(|&s| (id(s), s.to_owned()))
        .collect();
    let ids = TmlTestIds {
        eos: id("<eos>"),
        model: id("<|message_model|>"),
        text: id("<|content_text|>"),
        think: id("<|content_thinking|>"),
        json_call: id("<|content_invoke_tool_json|>"),
        end: id("<|end_message|>"),
        controls,
    };
    (fixture, ids)
}

fn advance_eos(worker: &mut Worker<'_>, kind: GraphKind, sequence: u64, eos: u32) {
    let step = planned(worker, kind, sequence);
    let mut frame = completion(worker, &step, sequence, Some(eos));
    frame.records[step.lanes[0].request.slot as usize].status = 2;
    worker.complete(kind, frame).unwrap();
}

#[test]
fn tml_frame_guard_injects_text_and_recovers_from_bash_invoke_burst() {
    let (fixture, ids) = tml_test_fixture(true, false);
    let guard = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        false,
    )
    .unwrap();

    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 24);
    incoming.prompt.tml_guard = Some(guard);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);

    // Starts unconstrained (grammar_constrained == false, full speculative width).
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h0 = worker.active[0].as_ref().unwrap().request;
    let s0 = h0.slot as usize;
    assert!(!worker.scheduler.request(h0).unwrap().grammar_constrained);
    assert!(matches!(
        worker.admissions[s0].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    // Frame 1: model attempts THINK in a speculative burst -> caught, TEXT injected!
    let step = planned(&mut worker, GraphKind::Speculative, 4);
    assert_eq!(step.lanes[0].tokens, 8);
    let live = worker.scheduler.request(h0).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        s0,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[ids.think, 1, 2],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(worker.parked.len(), 1);
    let (parked_in, _) = worker.parked.front().unwrap();
    assert_eq!(parked_in.prompt.tokens, vec![0, ids.end, ids.model, ids.text]);
    assert!(parked_in.one_shot_mask.is_none());

    // Readmits unconstrained!
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h1 = worker.active.iter().flatten().next().unwrap().request;
    let s1 = h1.slot as usize;
    assert!(!worker.scheduler.request(h1).unwrap().grammar_constrained);
    assert!(matches!(
        worker.admissions[s1].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));

    advance(&mut worker, GraphKind::Restore, 5, None);
    advance(&mut worker, GraphKind::Prefill, 6, Some(1));
    if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 7, None);
    }

    // Frame 2: preface ends, model emits END, MODEL, then hallucinates 'Bash' (4) + JSON_CALL loop!
    let step = planned(&mut worker, GraphKind::Speculative, 8);
    assert_eq!(step.lanes[0].tokens, 8);
    let live = worker.scheduler.request(h1).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        8,
        s1,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[ids.end, ids.model, 4, ids.json_call, ids.json_call],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(worker.parked.len(), 1);
    let (parked_in, _) = worker.parked.front().unwrap();
    assert_eq!(
        parked_in.prompt.tokens,
        vec![0, ids.end, ids.model, ids.text, 1, ids.end, ids.model, ids.text]
    );
    assert!(parked_in.one_shot_mask.is_none());

    // Readmits unconstrained and completes cleanly.
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h2 = worker.active.iter().flatten().next().unwrap().request;
    let s2 = h2.slot as usize;
    assert!(!worker.scheduler.request(h2).unwrap().grammar_constrained);
    advance(&mut worker, GraphKind::Restore, 9, None);
    advance(&mut worker, GraphKind::Prefill, 10, Some(2));
    if worker.scheduler.request(h2).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 11, None);
    }
    let step = planned(&mut worker, GraphKind::Speculative, 12);
    let live = worker.scheduler.request(h2).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        12,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[ids.end, ids.eos],
        true,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    if worker.scheduler.request(h2).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 13, None);
    }
    assert!(worker.publish().unwrap());

    let mut tokens = Vec::new();
    let mut finished = None;
    while let Ok(event) = generation.events.try_recv() {
        match event {
            GenerationEvent::Token(t) => tokens.push(t),
            GenerationEvent::ObservedToken { .. } => {}
            GenerationEvent::Finished { generated_tokens, reason, .. } => {
                finished = Some((generated_tokens, reason))
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert_eq!(
        tokens,
        vec![ids.model, ids.text, 1, ids.end, ids.model, ids.text, 2, ids.end, ids.eos]
    );
    assert_eq!(finished, Some((9, "stop")));
}

#[test]
fn tml_frame_guard_one_shot_mask_clears_in_place_on_non_speculative_and_bound_speculative_cores() {
    // 1. Non-speculative core: one-shot mask clears in place without parking.
    {
        let (fixture, ids) = tml_test_fixture(false, false);
        let guard = crate::output::tml::TmlFrameGuard::new(
            crate::output::tagged::OutputStart::RecipientFrame,
            &ids.controls,
            &[ids.eos],
            fixture.config.contract.vocabulary,
            false,
            true,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 16);
        incoming.prompt.tml_guard = Some(guard);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        assert!(worker.can_toggle_grammar_in_place);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
        advance(&mut worker, GraphKind::Snapshot, 3, None);
        // Illegal header token 4 triggers MaskSingleStep({TEXT, THINK}).
        advance(&mut worker, GraphKind::Decode, 4, Some(4));
        assert_eq!(worker.parked.len(), 1);
        assert!(worker.parked.front().unwrap().0.one_shot_mask.is_some());

        // Readmit constrained for 1 token; Prefill emits TEXT and clears in place!
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let h1 = worker.active.iter().flatten().next().unwrap().request;
        let s1 = h1.slot as usize;
        assert!(worker.scheduler.request(h1).unwrap().grammar_constrained);
        assert!(matches!(
            worker.admissions[s1].as_ref().unwrap().grammar,
            crate::model::AdmissionGrammar::Masked(_)
        ));
        advance(&mut worker, GraphKind::Restore, 5, None);
        advance(&mut worker, GraphKind::Prefill, 6, Some(ids.text));
        assert!(worker.parked.is_empty(), "non-speculative core must clear one-shot mask in place");
        assert!(!worker.scheduler.request(h1).unwrap().grammar_constrained);
        assert!(matches!(
            worker.admissions[s1].as_ref().unwrap().grammar,
            crate::model::AdmissionGrammar::Disabled
        ));
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 7, None);
        }
        advance(&mut worker, GraphKind::Decode, 8, Some(2));
        advance(&mut worker, GraphKind::Decode, 9, Some(ids.end));
        advance_eos(&mut worker, GraphKind::Decode, 10, ids.eos);
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 11, None);
        }
        assert!(worker.publish().unwrap());
        let mut tokens = Vec::new();
        while let Ok(event) = generation.events.try_recv() {
            if let GenerationEvent::Token(t) = event {
                tokens.push(t);
            }
        }
        assert_eq!(tokens, vec![ids.model, ids.text, 2, ids.end, ids.eos]);
    }

    // 2. Speculative core binding ValueSource::GrammarEnabled: clears in place and immediately
    //    resumes full width-8 speculative decode without parking.
    {
        let (fixture, ids) = tml_test_fixture(true, true);
        let guard = crate::output::tml::TmlFrameGuard::new(
            crate::output::tagged::OutputStart::RecipientFrame,
            &ids.controls,
            &[ids.eos],
            fixture.config.contract.vocabulary,
            false,
            true,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 16);
        incoming.prompt.tml_guard = Some(guard);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        enable_speculative_worker(&mut worker, &fixture.config);
        assert!(worker.can_toggle_grammar_in_place);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let h0 = worker.active[0].as_ref().unwrap().request;
        let s0 = h0.slot as usize;

        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
        advance(&mut worker, GraphKind::Snapshot, 3, None);

        let step = planned(&mut worker, GraphKind::Speculative, 4);
        let live = worker.scheduler.request(h0).unwrap();
        let frame = speculative_burst_frame(
            &worker,
            &step,
            4,
            s0,
            live.consumed_tokens as i64,
            live.generated_tokens as i64,
            &[4, ids.json_call],
            false,
        );
        worker.complete(GraphKind::Speculative, frame).unwrap();
        assert_eq!(worker.parked.len(), 1);
        let mask = worker.parked.front().unwrap().0.one_shot_mask.as_ref().unwrap();
        assert_eq!(((mask[ids.text as usize / 32] as u32) >> (ids.text % 32)) & 1, 1);
        assert_eq!(((mask[ids.think as usize / 32] as u32) >> (ids.think % 32)) & 1, 1);
        assert_eq!(((mask[4 / 32] as u32) >> (4 % 32)) & 1, 0);

        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let h1 = worker.active.iter().flatten().next().unwrap().request;
        let s1 = h1.slot as usize;
        assert!(worker.scheduler.request(h1).unwrap().grammar_constrained);
        assert!(matches!(
            worker.admissions[s1].as_ref().unwrap().grammar,
            crate::model::AdmissionGrammar::Masked(_)
        ));
        advance(&mut worker, GraphKind::Restore, 5, None);
        advance(&mut worker, GraphKind::Prefill, 6, Some(ids.text));
        assert!(worker.parked.is_empty(), "bound speculative core must clear one-shot mask in place");
        assert!(!worker.scheduler.request(h1).unwrap().grammar_constrained);
        assert!(matches!(
            worker.admissions[s1].as_ref().unwrap().grammar,
            crate::model::AdmissionGrammar::Disabled
        ));
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 7, None);
        }
        let step = planned(&mut worker, GraphKind::Speculative, 8);
        assert_eq!(step.lanes[0].tokens, 8);
        let live = worker.scheduler.request(h1).unwrap();
        let frame = speculative_burst_frame(
            &worker,
            &step,
            8,
            s1,
            live.consumed_tokens as i64,
            live.generated_tokens as i64,
            &[2, ids.end, ids.eos],
            true,
        );
        worker.complete(GraphKind::Speculative, frame).unwrap();
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 9, None);
        }
        assert!(worker.publish().unwrap());

        let mut tokens = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::Token(t) => tokens.push(t),
                GenerationEvent::ObservedToken { .. } => {}
                GenerationEvent::Finished { generated_tokens, reason, .. } => {
                    finished = Some((generated_tokens, reason))
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(tokens, vec![ids.model, ids.text, 2, ids.end, ids.eos]);
        assert_eq!(finished, Some((5, "stop")));
    }
}

#[test]
fn tml_frame_guard_one_shot_mask_checkpoint_parks_when_in_place_toggle_unavailable() {
    let (fixture, ids) = tml_test_fixture(true, false);
    let guard = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        true,
    )
    .unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 16);
    incoming.prompt.tml_guard = Some(guard);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    assert!(!worker.can_toggle_grammar_in_place);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h0 = worker.active[0].as_ref().unwrap().request;
    let s0 = h0.slot as usize;

    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
    advance(&mut worker, GraphKind::Snapshot, 3, None);

    let step = planned(&mut worker, GraphKind::Speculative, 4);
    let live = worker.scheduler.request(h0).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        4,
        s0,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[4, ids.json_call],
        false,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert_eq!(worker.parked.len(), 1);

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h1 = worker.active.iter().flatten().next().unwrap().request;
    let s1 = h1.slot as usize;
    advance(&mut worker, GraphKind::Restore, 5, None);
    advance(&mut worker, GraphKind::Prefill, 6, Some(ids.text));
    // Without ValueSource::GrammarEnabled, one-shot mask exit parks through a terminal snapshot
    // so KV state is preserved before readmitting unconstrained.
    assert!(worker.active[s1].as_ref().unwrap().pending_one_shot_park.is_some());
    if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 7, None);
    }
    assert!(worker.publish().unwrap());
    assert_eq!(worker.parked.len(), 1);
    assert!(worker.parked.front().unwrap().0.one_shot_mask.is_none());

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h2 = worker.active.iter().flatten().next().unwrap().request;
    let s2 = h2.slot as usize;
    assert!(!worker.scheduler.request(h2).unwrap().grammar_constrained);
    assert!(matches!(
        worker.admissions[s2].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
    advance(&mut worker, GraphKind::Restore, 8, None);
    advance(&mut worker, GraphKind::Prefill, 9, Some(2));
    if worker.scheduler.request(h2).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 10, None);
    }
    let step = planned(&mut worker, GraphKind::Speculative, 11);
    assert_eq!(step.lanes[0].tokens, 8);
    let live = worker.scheduler.request(h2).unwrap();
    let frame = speculative_burst_frame(
        &worker,
        &step,
        11,
        s2,
        live.consumed_tokens as i64,
        live.generated_tokens as i64,
        &[ids.end, ids.eos],
        true,
    );
    worker.complete(GraphKind::Speculative, frame).unwrap();
    if worker.scheduler.request(h2).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 12, None);
    }
    assert!(worker.publish().unwrap());

    let mut tokens = Vec::new();
    while let Ok(event) = generation.events.try_recv() {
        if let GenerationEvent::Token(t) = event {
            tokens.push(t);
        }
    }
    assert_eq!(tokens, vec![ids.model, ids.text, 2, ids.end, ids.eos]);
}

#[test]
fn tml_frame_guard_preemption_coincident_with_one_shot_mask_does_not_crash_worker() {
    // Under zero-free-page pressure, h0 and h1 both decode with 0 free pages. When h0 crosses
    // into page 3 on the exact step h1 completes a `one_shot_mask` token (`pending == 0`,
    // `skipped == 0`, `can_toggle_in_place == true`), `complete_inner` -> `refill_reservations()`
    // -> `preempt_newest()` transitions h1 to preempted Finishing/Snapshot before Worker::complete
    // clears the mask. Worker::complete must skip `set_grammar_constrained` rather than failing.
    let (mut fixture, ids) = tml_test_fixture(false, false);
    let caps = crate::model::scheduler_capabilities(&fixture.config);
    let page_tokens = caps.page_tokens;
    fixture.config.prepared_sequence_tokens = page_tokens * 8;
    fixture.config.limits.max_sequence_tokens = page_tokens * 8;
    fixture.config.limits.pages = 4;

    let guard = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        true,
    )
    .unwrap();
    let mut mask = vec![0i32; fixture.config.contract.vocabulary.div_ceil(32)];
    mask[ids.text as usize / 32] |= (1u32 << (ids.text % 32)) as i32;
    mask[ids.think as usize / 32] |= (1u32 << (ids.think % 32)) as i32;

    let (sender, receiver) = mpsc::channel();
    let (older, _older_gen) = fixture.incoming(vec![0; page_tokens], (page_tokens * 2) as u32);
    let (mut newer, mut newer_gen) = fixture.incoming(vec![1; page_tokens], (page_tokens * 2) as u32);
    newer.prompt.tml_guard = Some(guard);
    sender.send(WorkerMessage::Text(vec![older, newer])).unwrap();

    let mut worker = fixture.worker(receiver);
    assert!(worker.can_toggle_grammar_in_place);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.active.iter().flatten().count(), 2);
    assert_eq!(worker.scheduler.free_page_count(), 0);
    let h0 = worker.active[0].as_ref().unwrap().request;
    let h1 = worker.active[1].as_ref().unwrap().request;

    // Advance both into Decode (h1 emits MODEL on Prefill -> guard is in ModelHeaderStart).
    let begin = fixture
        .frontend
        .tokenizer()
        .token_to_id("<|begin_of_text|>")
        .unwrap();
    let mut seq = 1u64;
    for _ in 0..16 {
        if worker.scheduler.request(h0).unwrap().phase == RequestPhase::Decode
            && worker.scheduler.request(h1).unwrap().phase == RequestPhase::Decode
        {
            break;
        }
        let step = worker.plan().unwrap().0.expect("warmup step");
        let kind = step.kind;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let token = (kind.is_prefill() || kind == GraphKind::Decode).then_some(0);
        let mut frame = completion(&worker, &step, seq, token);
        if token.is_some() {
            for lane in &step.lanes {
                if lane.request == h1 {
                    frame.records[h1.slot as usize].token_id = i64::from(if kind.is_prefill() {
                        ids.model
                    } else {
                        begin
                    });
                }
            }
        }
        worker.complete(kind, frame).unwrap();
        seq += 1;
    }
    assert_eq!(worker.scheduler.request(h0).unwrap().phase, RequestPhase::Decode);
    assert_eq!(worker.scheduler.request(h1).unwrap().phase, RequestPhase::Decode);

    // Decode both together until the step where h0 crossing page 2 preempts h1; on that exact
    // step, arm `one_shot_mask` on h1 so `was_one_shot_mask` coincides with `live.preempted()`.
    let mut tokens = Vec::new();
    let mut drain_tokens = |gen_events: &mut Generation| {
        while let Ok(event) = gen_events.events.try_recv() {
            if let GenerationEvent::Token(t) = event {
                tokens.push(t);
            }
        }
    };
    let mut saw_preempt = false;
    for _ in 0..page_tokens * 2 {
        let r0 = worker.scheduler.request(h0).unwrap();
        let will_preempt = r0.consumed_tokens as usize + 1 + 2 > page_tokens * 2;
        if will_preempt {
            worker.scheduler.set_grammar_constrained(h1, true).unwrap();
            worker.active[h1.slot as usize]
                .as_mut()
                .unwrap()
                .incoming
                .one_shot_mask = Some(mask.clone());
            worker.admissions[h1.slot as usize]
                .as_mut()
                .unwrap()
                .set_grammar(crate::model::AdmissionGrammar::Masked(mask.clone()));
        }
        let step = worker.plan().unwrap().0.expect("decode step");
        let kind = step.kind;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let mut frame = completion(&worker, &step, seq, Some(0));
        for lane in &step.lanes {
            if lane.request == h1 {
                frame.records[h1.slot as usize].token_id =
                    i64::from(if will_preempt { ids.text } else { begin });
            }
        }
        // Must NOT return Err from set_grammar_constrained when h1 is preempted!
        worker.complete(kind, frame).unwrap();
        drain_tokens(&mut newer_gen);
        seq += 1;
        if worker.scheduler.request(h1).is_ok_and(|r| r.preempted()) {
            saw_preempt = true;
            break;
        }
    }
    assert!(saw_preempt, "test setup must preempt h1 on its one-shot masked Prefill token");
    assert!(
        worker.active[h1.slot as usize]
            .as_ref()
            .unwrap()
            .pending_one_shot_park
            .is_none(),
        "preempted one-shot mask request must not schedule a one-shot park"
    );

    if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, seq, None);
        seq += 1;
    }
    assert!(worker.publish().unwrap());
    assert_eq!(worker.parked.len(), 1);
    let (parked_h1, _) = worker.parked.front().unwrap();
    assert!(parked_h1.one_shot_mask.is_none(), "preempted request must readmit unconstrained");

    // Finish h0 so pages free up, then verify h1 readmits unconstrained and completes cleanly.
    worker.scheduler.cancel(h0).unwrap();
    worker.clear_active_slot(h0.slot as usize);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h1_resumed = worker.active.iter().flatten().next().unwrap().request;
    let s1_resumed = h1_resumed.slot as usize;
    assert!(!worker.scheduler.request(h1_resumed).unwrap().grammar_constrained);
    assert!(matches!(
        worker.admissions[s1_resumed].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
    advance(&mut worker, GraphKind::Restore, seq, None);
    advance_eos(&mut worker, GraphKind::Prefill, seq + 1, ids.eos);
    if worker.scheduler.request(h1_resumed).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, seq + 2, None);
    }
    assert!(worker.publish().unwrap());
    drain_tokens(&mut newer_gen);
    assert_eq!(tokens.first(), Some(&ids.model));
    assert!(tokens.ends_with(&[ids.text, ids.eos]));
}

#[test]
fn tml_frame_guard_allow_tools_recovers_repeated_json_call_in_place() {
    let (fixture, ids) = tml_test_fixture(false, false);
    let guard = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        true,
        true,
    )
    .unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 16);
    incoming.prompt.tml_guard = Some(guard);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

    let mut worker = fixture.worker(receiver);
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(&mut worker, GraphKind::Init, 1, None);
    advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    // Tool name token (1) + JSON_CALL allowed when allow_tools == true.
    advance(&mut worker, GraphKind::Decode, 4, Some(1));
    advance(&mut worker, GraphKind::Decode, 5, Some(ids.json_call));
    assert!(worker.parked.is_empty());
    // Repeated JSON_CALL inside Body::Call triggers MaskSingleStep banning JSON_CALL.
    advance(&mut worker, GraphKind::Decode, 6, Some(ids.json_call));
    assert_eq!(worker.parked.len(), 1);
    let mask = worker.parked.front().unwrap().0.one_shot_mask.as_ref().unwrap();
    assert_eq!(((mask[ids.json_call as usize / 32] as u32) >> (ids.json_call % 32)) & 1, 0);
    assert_eq!(((mask[2 / 32] as u32) >> (2 % 32)) & 1, 1);

    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h1 = worker.active.iter().flatten().next().unwrap().request;
    let s1 = h1.slot as usize;
    advance(&mut worker, GraphKind::Restore, 7, None);
    advance(&mut worker, GraphKind::Prefill, 8, Some(2));
    assert!(worker.parked.is_empty());
    assert!(!worker.scheduler.request(h1).unwrap().grammar_constrained);
    assert!(matches!(
        worker.admissions[s1].as_ref().unwrap().grammar,
        crate::model::AdmissionGrammar::Disabled
    ));
    if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 9, None);
    }
    advance(&mut worker, GraphKind::Decode, 10, Some(ids.end));
    advance_eos(&mut worker, GraphKind::Decode, 11, ids.eos);
    if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
        advance(&mut worker, GraphKind::Snapshot, 12, None);
    }
    assert!(worker.publish().unwrap());
    let mut tokens = Vec::new();
    while let Ok(event) = generation.events.try_recv() {
        if let GenerationEvent::Token(t) = event {
            tokens.push(t);
        }
    }
    assert_eq!(tokens, vec![ids.model, 1, ids.json_call, 2, ids.end, ids.eos]);
}

#[test]
fn tml_frame_guard_flushes_text_stops_and_continues_thinking_budget_on_inject() {
    // 1. Output-limit guard termination must flush buffered TextStops prefix ("b" held for "bc").
    {
        let (fixture, ids) = tml_test_fixture(false, false);
        let guard = crate::output::tml::TmlFrameGuard::new(
            crate::output::tagged::OutputStart::Content,
            &ids.controls,
            &[ids.eos],
            fixture.config.contract.vocabulary,
            false,
            false,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        // max_new_tokens = 4: emit "b" (1), END, MODEL -> 3 emitted (remaining=1), then illegal
        // THINK triggers InjectToken with remaining == 1 and no reasoning_cut -> OutputLimit flush!
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 4);
        incoming.prompt.stop_strings = vec!["bc".to_owned()];
        incoming.prompt.tml_guard = Some(guard);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(1)); // "b" held as prefix of "bc"
        advance(&mut worker, GraphKind::Snapshot, 3, None);
        advance(&mut worker, GraphKind::Decode, 4, Some(ids.end));
        advance(&mut worker, GraphKind::Decode, 5, Some(ids.model));
        advance(&mut worker, GraphKind::Decode, 6, Some(ids.think));

        let mut pieces = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::Protocol(chunk) => pieces.extend(chunk),
                GenerationEvent::Finished { generated_tokens, reason, termination, .. } => {
                    finished = Some((generated_tokens, reason, termination));
                }
                GenerationEvent::ObservedToken { .. } => {}
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(
            pieces.iter().any(|p| matches!(p, crate::output::Piece::Text(t) if t.contains('b'))),
            "held TextStops prefix 'b' must be flushed on OutputLimit guard termination: {pieces:?}"
        );
        assert_eq!(finished, Some((3, "length", crate::output::Termination::OutputLimit)));
    }

    // 2. Guard Terminate (8 empty frames) also flushes buffered TextStops and emits stop/Eos.
    {
        let (fixture, ids) = tml_test_fixture(false, false);
        let guard = crate::output::tml::TmlFrameGuard::new(
            crate::output::tagged::OutputStart::Content,
            &ids.controls,
            &[ids.eos],
            fixture.config.contract.vocabulary,
            false,
            false,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        let (mut incoming, mut generation) = fixture.incoming(vec![0], 32);
        incoming.prompt.stop_strings = vec!["bc".to_owned()];
        incoming.prompt.tml_guard = Some(guard);
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(1)); // "b" buffered
        advance(&mut worker, GraphKind::Snapshot, 3, None);
        advance(&mut worker, GraphKind::Decode, 4, Some(ids.end)); // closes non-empty body
        // 8 consecutive empty END frames trigger Terminate.
        for i in 0..8u64 {
            advance(&mut worker, GraphKind::Decode, 5 + i, Some(ids.end));
        }

        let mut pieces = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::Protocol(chunk) => pieces.extend(chunk),
                GenerationEvent::Finished { generated_tokens, reason, termination, .. } => {
                    finished = Some((generated_tokens, reason, termination));
                }
                GenerationEvent::ObservedToken { .. } => {}
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(
            pieces.iter().any(|p| matches!(p, crate::output::Piece::Text(t) if t.contains('b'))),
            "held TextStops prefix 'b' must be flushed on Terminate: {pieces:?}"
        );
        assert_eq!(finished, Some((9, "stop", crate::output::Termination::ProtocolStop)));
        assert_finish_counts(&worker.metrics.render(), &[("protocol_stop", 1)]);
    }

    // 3. InjectToken on the final token (remaining == 1) of a thinking_token_budget pass must
    //    consume reasoning_cut and continue into cut.after answer tokens instead of aborting.
    {
        let (fixture, ids) = tml_test_fixture(false, false);
        let guard = crate::output::tml::TmlFrameGuard::new(
            crate::output::tagged::OutputStart::RecipientFrame,
            &ids.controls,
            &[ids.eos],
            fixture.config.contract.vocabulary,
            false,
            false,
        )
        .unwrap();
        let (sender, receiver) = mpsc::channel();
        // Budget pass has max_new_tokens = 2: token 1 is MODEL (remaining=1), token 2 is illegal
        // THINK -> InjectToken(TEXT) must transition into cut.after = 6 answer tokens!
        let (mut incoming, mut generation) = fixture.incoming(vec![0, ids.end], 2);
        incoming.prompt.tml_guard = Some(guard);
        incoming.prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![ids.end, ids.model, ids.text],
            after: 6,
            output: None,
        });
        sender.send(WorkerMessage::Text(vec![incoming])).unwrap();

        let mut worker = fixture.worker(receiver);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        advance(&mut worker, GraphKind::Init, 1, None);
        advance(&mut worker, GraphKind::Prefill, 2, Some(ids.model));
        advance(&mut worker, GraphKind::Snapshot, 3, None);
        advance(&mut worker, GraphKind::Decode, 4, Some(ids.think));

        assert_eq!(worker.parked.len(), 1, "must park into cut.after answer budget");
        let (parked_in, _) = worker.parked.front().unwrap();
        assert_eq!(parked_in.prompt.tokens, vec![0, ids.end, ids.model, ids.text]);
        assert_eq!(parked_in.prompt.max_new_tokens, 6);
        assert!(parked_in.prompt.reasoning_cut.is_none());

        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        let h1 = worker.active.iter().flatten().next().unwrap().request;
        advance(&mut worker, GraphKind::Restore, 5, None);
        advance(&mut worker, GraphKind::Prefill, 6, Some(2));
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 7, None);
        }
        advance(&mut worker, GraphKind::Decode, 8, Some(ids.end));
        advance_eos(&mut worker, GraphKind::Decode, 9, ids.eos);
        if worker.scheduler.request(h1).is_ok_and(|r| r.phase == RequestPhase::Snapshot) {
            advance(&mut worker, GraphKind::Snapshot, 10, None);
        }
        assert!(worker.publish().unwrap());

        let mut tokens = Vec::new();
        let mut finished = None;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::Token(t) => tokens.push(t),
                GenerationEvent::Finished { generated_tokens, reason, .. } => {
                    finished = Some((generated_tokens, reason));
                }
                GenerationEvent::ObservedToken { .. } => {}
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(tokens, vec![ids.model, ids.text, 2, ids.end, ids.eos]);
        assert_eq!(finished, Some((5, "stop")));
    }
}

#[test]
fn tml_frame_guard_multi_slot_concurrent_transitions_and_validate_prompt_rejection() {
    let (fixture, ids) = tml_test_fixture(true, true);

    // validate_prompt must reject combining request grammar with tml_guard.
    let compiler = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let (mut invalid, _) = fixture.incoming(vec![0], 8);
    invalid.prompt.grammar = Some(compiler.compile_lark("start: \"a\"").unwrap());
    invalid.prompt.tml_guard = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        true,
    );
    let err = crate::model::admission::validate_prompt(&fixture.config, &invalid.prompt)
        .err()
        .expect("grammar + tml_guard must be rejected");
    assert!(err.to_string().contains("TMLv0 frame guarding"), "{err}");

    // Two slots in the same speculative step: slot 0 triggers InjectToken(TEXT) while slot 1
    // triggers MaskSingleStep({TEXT, THINK}). Both must park independently and resume cleanly.
    let guard0 = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        false,
    )
    .unwrap();
    let guard1 = crate::output::tml::TmlFrameGuard::new(
        crate::output::tagged::OutputStart::RecipientFrame,
        &ids.controls,
        &[ids.eos],
        fixture.config.contract.vocabulary,
        false,
        true,
    )
    .unwrap();
    let (sender, receiver) = mpsc::channel();
    let (mut req0, mut gen0) = fixture.incoming(vec![0, ids.end], 16);
    let (mut req1, mut gen1) = fixture.incoming(vec![1, ids.end], 16);
    req0.prompt.tml_guard = Some(guard0);
    req1.prompt.tml_guard = Some(guard1);
    sender.send(WorkerMessage::Text(vec![req0, req1])).unwrap();

    let mut worker = fixture.worker(receiver);
    enable_speculative_worker(&mut worker, &fixture.config);
    // Prefer Init/Prefill/Snapshot over Speculative so both slots reach Decode together.
    let mut graphs = crate::model::testing::manifest(&fixture.config).graphs;
    for graph in &mut graphs {
        graph.estimated_duration_ns = if matches!(
            graph.kind,
            GraphKind::Init | GraphKind::Prefill | GraphKind::Snapshot
        ) {
            1_000
        } else {
            10_000_000_000
        };
    }
    worker.scheduler.measured_graph_durations(&graphs).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let h0 = worker.active[0].as_ref().unwrap().request;
    let h1 = worker.active[1].as_ref().unwrap().request;

    let begin = fixture
        .frontend
        .tokenizer()
        .token_to_id("<|begin_of_text|>")
        .unwrap();
    let mut seq = 1u64;
    for _ in 0..32 {
        if worker.scheduler.request(h0).unwrap().phase == RequestPhase::Decode
            && worker.scheduler.request(h1).unwrap().phase == RequestPhase::Decode
        {
            break;
        }
        let step = worker.plan().unwrap().0.expect("warmup step");
        let kind = step.kind;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let token = kind.is_prefill().then_some(ids.model);
        let frame = if kind == GraphKind::Speculative {
            let lane = &step.lanes[0];
            let r = worker.scheduler.request(lane.request).unwrap();
            speculative_burst_frame(
                &worker,
                &step,
                seq,
                lane.request.slot as usize,
                r.consumed_tokens as i64,
                r.generated_tokens as i64,
                &[begin],
                false,
            )
        } else {
            completion(&worker, &step, seq, token)
        };
        worker.complete(kind, frame).unwrap();
        seq += 1;
    }
    assert_eq!(worker.scheduler.request(h0).unwrap().phase, RequestPhase::Decode);
    assert_eq!(worker.scheduler.request(h1).unwrap().phase, RequestPhase::Decode);

    // One speculative step where BOTH slots violate concurrently.
    let step = planned(&mut worker, GraphKind::Speculative, seq);
    assert_eq!(step.lanes.len(), 2);
    let mut frame = completion(&worker, &step, seq, Some(0));
    for (lane_idx, lane) in step.lanes.iter().enumerate() {
        let r = worker.scheduler.request(lane.request).unwrap();
        let burst: &[u32] = if lane.request == h0 {
            &[ids.think, 2]
        } else {
            &[4, ids.json_call]
        };
        let count = burst.len() as i64;
        let rec = &mut frame.records[lane.request.slot as usize];
        rec.consumed_tokens = r.consumed_tokens as i64 + count;
        rec.generated_tokens = i64::from(r.generated_tokens) + count;
        rec.token_id = i64::from(*burst.last().unwrap());
        rec.status = 1;
        let mut vec_tokens = vec![-1i64; 16];
        for (i, &t) in burst.iter().enumerate() {
            vec_tokens[i] = i64::from(t);
        }
        rec.vector = Some(crate::execution::TokenVector {
            verification_width: step.token_capacity as i64,
            offered_drafts: step.lanes[lane_idx].tokens as i64 - 1,
            emitted_count: count,
            accepted_drafts: (count - 1).max(0),
            draft_cache_consumed: rec.consumed_tokens - 1,
            tokens: vec_tokens,
            ..Default::default()
        });
    }
    worker.complete(GraphKind::Speculative, frame).unwrap();
    assert!(worker.active.iter().all(Option::is_none));
    assert_eq!(worker.parked.len(), 2);
    // Slot 0 injected TEXT (unconstrained); Slot 1 parked with one_shot_mask ({TEXT, THINK}).
    let p0 = worker
        .parked
        .iter()
        .find(|(inc, _)| inc.prompt.tokens.first() == Some(&0))
        .unwrap();
    let p1 = worker
        .parked
        .iter()
        .find(|(inc, _)| inc.prompt.tokens.first() == Some(&1))
        .unwrap();
    assert_eq!(p0.0.prompt.tokens.last(), Some(&ids.text));
    assert!(!p0.0.prompt.tokens.contains(&ids.think));
    assert!(p0.0.one_shot_mask.is_none());
    assert!(!p1.0.prompt.tokens.contains(&4));
    assert!(!p1.0.prompt.tokens.contains(&ids.json_call));
    assert!(p1.0.one_shot_mask.is_some());

    // Confirm slot 0 emitted injected TEXT without any leaked THINK token, and slot 1 leaked neither 4 nor JSON_CALL.
    let mut t0 = Vec::new();
    while let Ok(event) = gen0.events.try_recv() {
        if let GenerationEvent::Token(t) = event {
            t0.push(t);
        }
    }
    let mut t1 = Vec::new();
    while let Ok(event) = gen1.events.try_recv() {
        if let GenerationEvent::Token(t) = event {
            t1.push(t);
        }
    }
    assert_eq!(t0.first(), Some(&ids.model));
    assert_eq!(t0.last(), Some(&ids.text));
    assert!(!t0.contains(&ids.think));
    assert_eq!(t1.first(), Some(&ids.model));
    assert!(!t1.contains(&4));
    assert!(!t1.contains(&ids.json_call));
}

#[test]
fn worker_complete_and_health_fail_active_request_on_faulted_async_transfer() {
    use crate::async_transfer::{ChannelState, ErrorCode, validate_channel_health};
    use crate::execution::{AsyncTransferHealth, RankPeers};
    use std::sync::atomic::AtomicU32;

    let fault = Arc::new(AtomicU32::new(ErrorCode::Ok as u32));
    let fault_check = fault.clone();
    let health_hook = AsyncTransferHealth::new(Arc::new(move || {
        let raw = fault_check.load(Ordering::Acquire);
        let code = ErrorCode::from_u32(raw).filter(|c| c.is_fatal_transfer_fault());
        let state = if code.is_some() {
            ChannelState::Stopped
        } else {
            ChannelState::Running
        };
        validate_channel_health("experts", 1, state, code)
    }));

    // Verify collect_async_transfer_health aggregates rank 0 and threaded peer manifests.
    let mut fixture = Fixture::new();
    let mut rank0 = crate::model::testing::manifest(&fixture.config);
    let mut rank1 = rank0.clone();
    rank0.async_transfers = Some(AsyncTransferHealth::new(Arc::new(|| Ok(()))));
    rank1.async_transfers = Some(health_hook.clone());
    let peers = RankPeers::Threads(vec![rank1]);
    let collected = collect_async_transfer_health(&rank0, Some(&peers));
    assert_eq!(collected.len(), 2);

    Arc::get_mut(&mut fixture.metrics)
        .unwrap()
        .async_transfer_health = collected;
    assert!(check_async_transfers_health(&fixture.metrics).is_ok());

    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    let (incoming, mut generation) = fixture.incoming(vec![0, 1], 4);
    worker.enqueue(vec![incoming]);
    assert!(matches!(worker.admit().unwrap(), ControlFlow::Continue(true)));

    // Healthy channel allows Init + Prefill completion and emits the first token.
    let init = planned(&mut worker, GraphKind::Init, 1);
    let init_frame = completion(&worker, &init, 1, None);
    worker.complete(GraphKind::Init, init_frame).unwrap();

    let prefill = planned(&mut worker, GraphKind::Prefill, 2);
    let prefill_frame = completion(&worker, &prefill, 2, Some(2));
    worker.complete(GraphKind::Prefill, prefill_frame).unwrap();
    let mut emitted_before_fault = Vec::new();
    while let Ok(event) = generation.events.try_recv() {
        if let GenerationEvent::Token(token) = event {
            emitted_before_fault.push(token);
        }
    }
    assert_eq!(emitted_before_fault, vec![2]);

    // Complete the post-prefill Snapshot, then schedule Decode and fault the peer async transfer
    // channel before the decode completion arrives.
    advance(&mut worker, GraphKind::Snapshot, 3, None);
    let decode = planned(&mut worker, GraphKind::Decode, 4);
    let decode_frame = completion(&worker, &decode, 4, Some(3));
    fault.store(ErrorCode::IoFailure as u32, Ordering::Release);

    // Health check degrades immediately (driving /health -> 503 and admission rejection).
    let health_err = check_async_transfers_health(&fixture.metrics)
        .expect_err("faulted async transfer channel must degrade runtime health");
    assert!(health_err.to_string().contains("IoFailure"));

    // Worker::complete must reject the completion BEFORE publishing token 3.
    let err = worker
        .complete(GraphKind::Decode, decode_frame)
        .expect_err("Worker::complete must fail when an async transfer channel faulted");
    assert!(err.to_string().contains("IoFailure"));
    assert!(
        generation.events.try_recv().is_err(),
        "corrupted decode token must not be published after channel fault"
    );

    // Worker::run teardown fails all active requests with GenerationEvent::Error instead of tokens.
    worker.fail_all(&err);
    let terminal = generation
        .events
        .try_recv()
        .expect("failed request must deliver GenerationEvent::Error");
    assert!(
        matches!(terminal, GenerationEvent::Error(ref e) if e.to_string().contains("IoFailure")),
        "expected GenerationEvent::Error with IoFailure, got {terminal:?}"
    );
    assert!(
        generation.events.try_recv().is_err(),
        "failed request must not emit further events"
    );
    let recorded = generation.failure.lock().unwrap().clone();
    assert!(
        recorded
            .as_ref()
            .is_some_and(|e| e.to_string().contains("IoFailure")),
        "active request must record the async transfer fault: {recorded:?}"
    );
    assert!(rank0.check_async_transfers().is_ok());
}

#[test]
fn async_transfer_health_during_sleep_transition_allows_draining_and_idle_but_fails_stopped_or_fault()
{
    use crate::async_transfer::{
        ChannelState, ErrorCode, validate_channel_health, validate_channel_health_paused,
    };
    use crate::execution::AsyncTransferHealth;
    use std::sync::atomic::AtomicU32;

    let state = Arc::new(AtomicU32::new(ChannelState::Running as u32));
    let fault = Arc::new(AtomicU32::new(ErrorCode::Ok as u32));
    let hook = {
        let state = state.clone();
        let fault = fault.clone();
        AsyncTransferHealth::with_pause_mode(Arc::new(move |allow_paused| {
            let st = ChannelState::from_u32(state.load(Ordering::Acquire));
            let code = ErrorCode::from_u32(fault.load(Ordering::Acquire))
                .filter(|c| c.is_fatal_transfer_fault());
            if allow_paused {
                validate_channel_health_paused("experts", 0, st, code)
            } else {
                validate_channel_health("experts", 0, st, code)
            }
        }))
    };

    let mut fixture = Fixture::new();
    Arc::get_mut(&mut fixture.metrics)
        .unwrap()
        .async_transfer_health = vec![hook];

    let (sender, _rx) = mpsc::sync_channel(4);
    let (admin_tx, _admin_rx) = mpsc::sync_channel(4);
    let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
    let sleep_transitioning = Arc::new(AtomicBool::new(false));
    let model = ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(None)),
        sleep_state: sleep_state.clone(),
        sleep_transitioning: sleep_transitioning.clone(),
        config: Arc::new(fixture.config.clone()),
        diffusion_catalog: None,
        event_capacity: 16,
        capacity: Arc::new(tokio::sync::Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(Some(Shutdown {
            drained: true,
            error: None,
        })),
        finished: Arc::new((Mutex::new(true), Condvar::new())),
        metrics: fixture.metrics.clone(),
        input_store: None,
    };

    // Running is healthy in both awake and paused checks.
    assert!(check_async_transfers_health(&fixture.metrics).is_ok());
    assert!(check_async_transfers_fatal_only(&fixture.metrics).is_ok());
    assert!(model.healthy());

    // Draining and Idle fail the awake check but stay healthy while sleep_transitioning is set
    // (before sleep_state.is_sleeping becomes true) and while is_sleeping is true.
    for paused_state in [ChannelState::Draining, ChannelState::Idle] {
        state.store(paused_state as u32, Ordering::Release);
        assert!(check_async_transfers_health(&fixture.metrics).is_err());
        assert!(check_async_transfers_fatal_only(&fixture.metrics).is_ok());
        assert!(!model.healthy());
        {
            let _guard = SleepTransitionGuard::new(Some(&sleep_transitioning));
            assert!(model.healthy());
            let err = model
                .generate(Fixture::prompt_for(vec![1], 1, PromptData::default()))
                .err()
                .expect("in-process generate must reject synchronously during sleep transitions");
            assert!(
                matches!(err, Error::Admission(AdmissionError::Unavailable(_))),
                "{err:?}"
            );
        }
        assert!(!model.healthy());
        sleep_state.lock().unwrap().is_sleeping = true;
        assert!(model.healthy());
        sleep_state.lock().unwrap().is_sleeping = false;
    }

    // Stopped and FailedDrain fail both checks even during sleep or transition.
    for terminal_state in [ChannelState::Stopped, ChannelState::FailedDrain] {
        state.store(terminal_state as u32, Ordering::Release);
        assert!(check_async_transfers_health(&fixture.metrics).is_err());
        assert!(check_async_transfers_fatal_only(&fixture.metrics).is_err());
        let _guard = SleepTransitionGuard::new(Some(&sleep_transitioning));
        assert!(!model.healthy());
    }

    // A latched fatal error fails both checks even if state reports Idle while sleeping.
    state.store(ChannelState::Idle as u32, Ordering::Release);
    fault.store(ErrorCode::IoFailure as u32, Ordering::Release);
    sleep_state.lock().unwrap().is_sleeping = true;
    assert!(check_async_transfers_fatal_only(&fixture.metrics).is_err());
    assert!(!model.healthy());
}

#[tokio::test]
async fn http_sleep_wake_and_cache_reset_enforce_auth_state_transitions_and_drain_rollback() {
    use super::super::HttpState;
    use tokio::sync::Semaphore;

    struct MockSleep {
        status: Mutex<crate::execution::SleepStatus>,
        calls: Mutex<Vec<&'static str>>,
    }

    impl MockSleep {
        fn new() -> Self {
            Self {
                status: Mutex::new(crate::execution::SleepStatus::default()),
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl crate::execution::SleepController for MockSleep {
        fn validate(&self, level: crate::execution::SleepLevel) -> Result<()> {
            let status = self.status.lock().unwrap();
            if status.is_sleeping
                && status.level == Some(2)
                && level == crate::execution::SleepLevel::Level1
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "cannot transition from sleep level 2 to level 1",
                ));
            }
            Ok(())
        }

        fn sleep(
            &self,
            level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            self.validate(level)?;
            let mut status = self.status.lock().unwrap();
            let mut calls = self.calls.lock().unwrap();
            match level {
                crate::execution::SleepLevel::Level1 => {
                    calls.push("sleep_l1");
                    status.is_sleeping = true;
                    status.level = Some(1);
                    status.reclaimed_bytes = 8 << 30;
                    status.kept_mapped_bytes = 32 << 20;
                    status.host_backup_bytes = 6 << 30;
                }
                crate::execution::SleepLevel::Level2 => {
                    calls.push("sleep_l2");
                    status.is_sleeping = true;
                    status.level = Some(2);
                    status.reclaimed_bytes = 8 << 30;
                    status.kept_mapped_bytes = 32 << 20;
                    status.host_backup_bytes = 0;
                }
            }
            Ok(crate::execution::SleepOutcome {
                level: status.level.unwrap(),
                reclaimed_bytes: status.reclaimed_bytes,
                kept_mapped_bytes: status.kept_mapped_bytes,
                host_backup_bytes: status.host_backup_bytes,
            })
        }

        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            let mut status = self.status.lock().unwrap();
            if !status.is_sleeping {
                return Ok(crate::execution::WakeOutcome { restored_bytes: 0 });
            }
            self.calls.lock().unwrap().push("wake");
            *status = crate::execution::SleepStatus::default();
            Ok(crate::execution::WakeOutcome {
                restored_bytes: 8 << 30,
            })
        }

        fn status(&self) -> crate::execution::SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let fixture = Fixture::new();
    let (sender, _receiver) = mpsc::sync_channel(4);
    let (admin_tx, admin_rx) = mpsc::sync_channel(4);
    let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
        Arc::new(Mutex::new(None));
    let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
    let mock_sleep = Arc::new(MockSleep::new());
    let controller_for_worker: Arc<dyn crate::execution::SleepController> = mock_sleep.clone();
    let state_for_worker = sleep_state.clone();
    let worker_handle = std::thread::spawn(move || {
        while let Ok(command) = admin_rx.recv() {
            match command {
                AdminCommand::CacheReset(reply) => {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport {
                        evicted_checkpoints: 3,
                        evicted_pages: 12,
                        evicted_snapshots: 3,
                        remaining_checkpoints: 1,
                    }));
                }
                AdminCommand::Sleep {
                    level,
                    timeout: _,
                    reply,
                } => {
                    let result = controller_for_worker.sleep(level).map(|outcome| {
                        let status = controller_for_worker.status();
                        *state_for_worker.lock().unwrap() = status;
                        SleepReport {
                            level: outcome.level,
                            reclaimed_bytes: outcome.reclaimed_bytes,
                            kept_mapped_bytes: outcome.kept_mapped_bytes,
                            host_backup_bytes: outcome.host_backup_bytes,
                            evicted_checkpoints: 2,
                            evicted_pages: 8,
                        }
                    });
                    let _ = reply.send(result);
                }
                AdminCommand::Wake(reply) => {
                    let result = controller_for_worker.wake().map(|outcome| {
                        let status = controller_for_worker.status();
                        *state_for_worker.lock().unwrap() = status;
                        WakeReport {
                            restored_bytes: outcome.restored_bytes,
                        }
                    });
                    let _ = reply.send(result);
                }
            }
        }
    });

    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(crate::model::CoreCapabilities::from_contract(
        &fixture.config.contract,
        &crate::model::testing::manifest(&fixture.config),
    ).unwrap());
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller,
        sleep_state,
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    model.attach_sleep_controller(mock_sleep.clone());
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: super::super::ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(1)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        max_body_bytes: 65536,
        frontend_capacity: 1,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: Some("secret-admin-key".into()),
        videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: std::time::Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
    });
    let app = super::super::router(state.clone(), &[], 65536);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let send = move |method: &'static str,
                     path: &'static str,
                     auth: Option<&'static str>,
                     body: &'static str| async move {
        tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
            if let Some(token) = auth {
                req.push_str(&format!("Authorization: Bearer {token}\r\n"));
            }
            if !body.is_empty() {
                req.push_str("Content-Type: application/json\r\n");
            }
            req.push_str(&format!("Content-Length: {}\r\n\r\n{body}", body.len()));
            stream.write_all(req.as_bytes()).unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (head, payload) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            let json: serde_json::Value = serde_json::from_str(payload).unwrap();
            (status, json)
        })
        .await
        .unwrap()
    };

    // 1. Admin routes enforce API key authentication while /health remains unauthenticated.
    let (code, body) = send("GET", "/health", None, "").await;
    assert_eq!(code, 200);
    assert_eq!(body["status"], "ok");

    for (method, uri) in [
        ("GET", "/v1/sleep"),
        ("POST", "/v1/sleep"),
        ("POST", "/v1/wake_up"),
        ("POST", "/v1/cache/reset"),
    ] {
        let (code, _) = send(method, uri, None, "").await;
        assert_eq!(code, 401, "{method} {uri} must require auth");
    }

    // 2. GET /v1/sleep reports awake state and POST /v1/cache/reset reports eviction counts.
    let (code, body) = send("GET", "/v1/sleep", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200);
    assert_eq!(body["is_sleeping"], false);
    assert!(body.get("sleeping").is_none());
    assert_eq!(body["host_backup_bytes"], 0);
    assert!(body["level"].is_null());

    let (code, body) = send("POST", "/v1/cache/reset", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200);
    assert_eq!(body["reset"], true);
    assert_eq!(body["evicted_checkpoints"], 3);
    assert_eq!(body["evicted_pages"], 12);
    assert_eq!(body["remaining_checkpoints"], 1);

    // 3. Active ingress permit causes POST /v1/sleep to time out with 409 and resume admission.
    let held_permit = state.ingress_slots.clone().try_acquire_owned().unwrap();
    let (code, body) = send(
        "POST",
        "/v1/sleep",
        Some("secret-admin-key"),
        r#"{"level":1,"timeout_seconds":1}"#,
    )
    .await;
    assert_eq!(code, 409, "{body}");
    assert!(
        *state.accepting.lock().unwrap(),
        "admission must resume after timeout rollback"
    );
    assert!(!state.runtime.sleep_status().is_sleeping);
    drop(held_permit);

    // 4. POST /v1/sleep (level 1) succeeds, pauses admission, updates /health, and blocks completions with 503.
    let (code, body) = send(
        "POST",
        "/v1/sleep",
        Some("secret-admin-key"),
        r#"{"level":1}"#,
    )
    .await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(body["is_sleeping"], true);
    assert_eq!(body["level"], 1);
    assert_eq!(body["reclaimed_bytes"], 8u64 << 30);
    assert_eq!(body["host_backup_bytes"], 6u64 << 30);

    let (code, body) = send("GET", "/health", None, "").await;
    assert_eq!(code, 200);
    assert_eq!(body["status"], "sleeping");
    assert_eq!(body["level"], 1);

    let (code, body) = send(
        "POST",
        "/v1/completions",
        Some("secret-admin-key"),
        r#"{"prompt":"a","max_tokens":1}"#,
    )
    .await;
    assert_eq!(code, 503, "{body}");
    assert!(body["error"]["message"].as_str().unwrap().contains("sleeping"));

    // 5. Downgrade level 1 -> level 2 succeeds; upgrade level 2 -> level 1 returns 400.
    let (code, body) = send("POST", "/v1/sleep?level=2", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(body["level"], 2);

    let (code, body) = send(
        "POST",
        "/v1/sleep",
        Some("secret-admin-key"),
        r#"{"level":1}"#,
    )
    .await;
    assert_eq!(code, 400, "{body}");

    // 6. POST /v1/wake_up restores state and resumes admission; second wake is idempotent.
    let (code, body) = send("POST", "/v1/wake_up", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(body["is_sleeping"], false);
    assert_eq!(body["restored_bytes"], 8u64 << 30);
    assert!(*state.accepting.lock().unwrap());

    let (code, body) = send("GET", "/health", None, "").await;
    assert_eq!(code, 200);
    assert_eq!(body["status"], "ok");

    let (code, body) = send("POST", "/v1/wake_up", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200, "{body}");
    assert_eq!(body["is_sleeping"], false);
    assert_eq!(body["restored_bytes"], 0);

    // 7. Operator pause_admission() must NOT be overridden by POST /v1/wake_up (idempotent or after sleep).
    *state.accepting.lock().unwrap() = false;
    state.sleep_paused_admission.store(false, Ordering::Release);
    let (code, _) = send("POST", "/v1/wake_up", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200);
    assert!(
        !*state.accepting.lock().unwrap(),
        "idempotent wake_up must preserve explicit operator pause_admission()"
    );
    let (code, _) = send("POST", "/v1/sleep", Some("secret-admin-key"), r#"{"level":1}"#).await;
    assert_eq!(code, 200);
    let (code, _) = send("POST", "/v1/wake_up", Some("secret-admin-key"), "").await;
    assert_eq!(code, 200);
    assert!(
        !*state.accepting.lock().unwrap(),
        "wake_up after sleep must preserve pre-existing explicit operator pause_admission()"
    );

    assert_eq!(
        *mock_sleep.calls.lock().unwrap(),
        vec!["sleep_l1", "sleep_l2", "wake", "sleep_l1", "wake"]
    );
    serving.abort();
    let _ = serving.await;
    drop(state);
    worker_handle.join().unwrap();
}

#[tokio::test]
async fn http_sleep_worker_conflict_returns_409_and_capacity_preserves_state() {
    use super::super::HttpState;
    use crate::error::{AdmissionError, Failure};
    use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
    use tokio::sync::Semaphore;

    struct FaultySleep {
        status: Mutex<SleepStatus>,
        next_sleep_error: Mutex<Option<AdmissionError>>,
        next_wake_error: Mutex<Option<AdmissionError>>,
    }

    impl SleepController for FaultySleep {
        fn validate(&self, _level: SleepLevel) -> Result<()> {
            Ok(())
        }

        fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
            if let Some(err) = self.next_sleep_error.lock().unwrap().take() {
                return Err(Error::Admission(err));
            }
            let mut status = self.status.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 4 << 30;
            status.host_backup_bytes = if level == SleepLevel::Level1 { 2 << 30 } else { 0 };
            Ok(SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: status.reclaimed_bytes,
                kept_mapped_bytes: 0,
                host_backup_bytes: status.host_backup_bytes,
            })
        }

        fn wake(&self) -> Result<WakeOutcome> {
            if let Some(err) = self.next_wake_error.lock().unwrap().take() {
                return Err(Error::Admission(err));
            }
            *self.status.lock().unwrap() = SleepStatus::default();
            Ok(WakeOutcome {
                restored_bytes: 4 << 30,
            })
        }

        fn status(&self) -> SleepStatus {
            *self.status.lock().unwrap()
        }
    }

    let fixture = Fixture::new();
    let (sender, _receiver) = mpsc::sync_channel(4);
    let (admin_tx, admin_rx) = mpsc::sync_channel(4);
    let sleep_controller: Arc<Mutex<Option<Arc<dyn SleepController>>>> = Arc::new(Mutex::new(None));
    let sleep_state = Arc::new(Mutex::new(SleepStatus::default()));
    let faulty = Arc::new(FaultySleep {
        status: Mutex::new(SleepStatus::default()),
        next_sleep_error: Mutex::new(Some(AdmissionError::Conflict(Failure::new(
            "injected drain timeout",
        )))),
        next_wake_error: Mutex::new(Some(AdmissionError::Capacity(Failure::new(
            "injected wake OOM",
        )))),
    });
    let ctrl_worker: Arc<dyn SleepController> = faulty.clone();
    let state_worker = sleep_state.clone();
    let worker_handle = std::thread::spawn(move || {
        while let Ok(command) = admin_rx.recv() {
            match command {
                AdminCommand::CacheReset(reply) => {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                }
                AdminCommand::Sleep {
                    level,
                    timeout: _,
                    reply,
                } => {
                    let result = ctrl_worker.sleep(level).map(|outcome| {
                        *state_worker.lock().unwrap() = ctrl_worker.status();
                        SleepReport {
                            level: outcome.level,
                            reclaimed_bytes: outcome.reclaimed_bytes,
                            kept_mapped_bytes: outcome.kept_mapped_bytes,
                            host_backup_bytes: outcome.host_backup_bytes,
                            evicted_checkpoints: 0,
                            evicted_pages: 0,
                        }
                    });
                    let _ = reply.send(result);
                }
                AdminCommand::Wake(reply) => {
                    let result = ctrl_worker.wake().map(|outcome| {
                        *state_worker.lock().unwrap() = ctrl_worker.status();
                        WakeReport {
                            restored_bytes: outcome.restored_bytes,
                        }
                    });
                    let _ = reply.send(result);
                }
            }
        }
    });

    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(crate::model::CoreCapabilities::from_contract(
        &fixture.config.contract,
        &crate::model::testing::manifest(&fixture.config),
    ).unwrap());
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller,
        sleep_state,
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    model.attach_sleep_controller(faulty.clone());
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: super::super::ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(1)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        max_body_bytes: 65536,
        frontend_capacity: 1,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: std::time::Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
    });
    let app = super::super::router(state.clone(), &[], 65536);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let send = move |method: &'static str, path: &'static str, body: &'static str| async move {
        tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
            if !body.is_empty() {
                req.push_str("Content-Type: application/json\r\n");
            }
            req.push_str(&format!("Content-Length: {}\r\n\r\n{body}", body.len()));
            stream.write_all(req.as_bytes()).unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (head, payload) = raw.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            let json: serde_json::Value = serde_json::from_str(payload).unwrap();
            (status, json)
        })
        .await
        .unwrap()
    };

    // 1. Worker-side AdmissionError::Conflict (e.g., Selene drain timeout) maps to HTTP 409 and resumes admission.
    let (code, body) = send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(code, 409, "{body}");
    assert!(*state.accepting.lock().unwrap());
    assert!(!state.runtime.sleep_status().is_sleeping);

    // 2. Worker-side AdmissionError::Capacity (host OOM) maps to HTTP 503 and leaves server healthy and awake.
    *faulty.next_sleep_error.lock().unwrap() =
        Some(AdmissionError::Capacity(Failure::new("injected host OOM")));
    let (code, body) = send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(code, 503, "{body}");
    assert!(*state.accepting.lock().unwrap());
    assert!(!state.runtime.sleep_status().is_sleeping);

    // 3. Subsequent sleep succeeds.
    let (code, body) = send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(code, 200, "{body}");
    assert!(state.runtime.sleep_status().is_sleeping);
    assert!(!*state.accepting.lock().unwrap());

    // 4. Worker-side wake OOM (AdmissionError::Capacity) returns HTTP 503 while preserving sleeping state for retry.
    let (code, body) = send("POST", "/v1/wake_up", "").await;
    assert_eq!(code, 503, "{body}");
    assert!(state.runtime.sleep_status().is_sleeping);
    assert!(!*state.accepting.lock().unwrap());

    // 5. Retry wake succeeds and resumes admission.
    let (code, body) = send("POST", "/v1/wake_up", "").await;
    assert_eq!(code, 200, "{body}");
    assert!(!state.runtime.sleep_status().is_sleeping);
    assert!(*state.accepting.lock().unwrap());

    serving.abort();
    let _ = serving.await;
    drop(state);
    worker_handle.join().unwrap();
}

#[test]
fn sleep_step_breaks_on_request_or_admin_channel_disconnect() {
    let fixture = Fixture::new();
    let manifest = crate::model::testing::manifest(&fixture.config);
    let make_worker = |receiver: mpsc::Receiver<WorkerMessage>,
                       admin_rx: mpsc::Receiver<AdminCommand>| {
        let mut scheduler = RequestScheduler::new(
            fixture.config.identity,
            fixture.config.limits,
            crate::model::scheduler_capabilities_with_manifest(&fixture.config, &manifest).unwrap(),
        )
        .unwrap();
        let mut graphs = manifest.graphs.clone();
        for graph in &mut graphs {
            graph.estimated_duration_ns = 1000;
        }
        scheduler.measured_graph_durations(&graphs).unwrap();
        let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus {
            is_sleeping: true,
            level: Some(1),
            reclaimed_bytes: 1 << 30,
            kept_mapped_bytes: 0,
            host_backup_bytes: 1 << 30,
        }));
        Worker::new(
            &fixture.config,
            &fixture.frontend,
            &fixture.stop,
            &fixture.metrics,
            scheduler,
            receiver,
            admin_rx,
            Arc::new(Mutex::new(None)),
            sleep_state,
            4,
        )
    };

    // 1. Disconnected request channel rejects buffered stray requests and breaks the sleep loop.
    let (sender, receiver) = mpsc::channel();
    let (admin_tx, admin_rx) = mpsc::channel();
    let (incoming, mut generation) = fixture.incoming(vec![1, 2], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    drop(sender);
    let mut worker = make_worker(receiver, admin_rx);
    let flow = worker
        .poll_sleep_channels(|_, _| panic!("admin handler must not run after request disconnect"))
        .unwrap();
    assert_eq!(flow, ControlFlow::Break(()));
    let rejected = generation
        .admission
        .try_recv()
        .expect("buffered request must be rejected before exit");
    assert!(
        matches!(rejected, Err(Error::Admission(AdmissionError::Unavailable(_)))),
        "expected Unavailable sleeping rejection, got {rejected:?}"
    );
    drop(admin_tx);

    // 2. Disconnected admin channel breaks the sleep loop immediately without spinning.
    let (sender, receiver) = mpsc::channel();
    let (admin_tx, admin_rx) = mpsc::channel();
    drop(admin_tx);
    let mut worker = make_worker(receiver, admin_rx);
    let flow = worker
        .poll_sleep_channels(|_, _| panic!("admin handler must not run on disconnected admin_rx"))
        .unwrap();
    assert_eq!(flow, ControlFlow::Break(()));
    drop(sender);

    // 3. Connected channels with an admin command invoke the handler and keep looping.
    let (sender, receiver) = mpsc::channel();
    let (admin_tx, admin_rx) = mpsc::channel();
    let (reply_tx, _reply_rx) = mpsc::sync_channel(1);
    admin_tx.send(AdminCommand::Wake(reply_tx)).unwrap();
    let mut worker = make_worker(receiver, admin_rx);
    let mut handled = false;
    let flow = worker
        .poll_sleep_channels(|_, command| {
            assert!(matches!(command, AdminCommand::Wake(_)));
            handled = true;
            Ok(())
        })
        .unwrap();
    assert!(handled);
    assert_eq!(flow, ControlFlow::Continue(()));
    drop(sender);
    drop(admin_tx);
}

#[test]
fn server_resume_admission_while_sleeping_defers_until_wake() {
    use super::super::{HttpControl, IngressRejection, Server};
    let (sender, _receiver) = mpsc::sync_channel(4);
    let state = http_state(sender, None);
    let server = Server {
        address: "127.0.0.1:0".parse().unwrap(),
        runtime: state.runtime.clone(),
        control: Mutex::new(HttpControl {
            stop: None,
            thread: None,
        }),
        shutdown: Mutex::new(None),
        dashboard: Mutex::new(None),
        state: state.clone(),
        http_alive: Arc::new(AtomicBool::new(true)),
    };

    // Enter sleeping state with sleep-owned admission pause.
    *state.accepting.lock().unwrap() = false;
    state.sleep_paused_admission.store(true, Ordering::Release);
    *state.runtime.as_text().unwrap().sleep_state.lock().unwrap() = crate::execution::SleepStatus {
        is_sleeping: true,
        level: Some(1),
        reclaimed_bytes: 4 << 30,
        kept_mapped_bytes: 0,
        host_backup_bytes: 2 << 30,
    };

    // Cancelled model switch calls pause_admission() then resume_admission() while sleeping.
    server.pause_admission();
    server.resume_admission();
    let sleeping_snap = server.snapshot();
    assert!(sleeping_snap.healthy);
    assert!(!sleeping_snap.accepting);
    assert!(!sleeping_snap.ready);
    assert!(matches!(
        super::super::acquire_ingress(&state.accepting, &state.ingress_slots),
        Err(IngressRejection::Paused)
    ));
    assert!(
        state.sleep_paused_admission.load(Ordering::Acquire),
        "resume_admission while sleeping must defer admission restore until wake"
    );

    // Completing wake restores admission because resume_admission requested it.
    *state.runtime.as_text().unwrap().sleep_state.lock().unwrap() = crate::execution::SleepStatus::default();
    super::super::restore_sleep_paused_admission(&state);
    let awake_snap = server.snapshot();
    assert!(awake_snap.healthy);
    assert!(awake_snap.accepting);
    assert!(awake_snap.ready);

    // Explicitly pausing while sleeping without calling resume_admission stays paused on wake.
    *state.accepting.lock().unwrap() = false;
    state.sleep_paused_admission.store(true, Ordering::Release);
    *state.runtime.as_text().unwrap().sleep_state.lock().unwrap() = crate::execution::SleepStatus {
        is_sleeping: true,
        level: Some(1),
        reclaimed_bytes: 4 << 30,
        kept_mapped_bytes: 0,
        host_backup_bytes: 2 << 30,
    };
    server.pause_admission();
    *state.runtime.as_text().unwrap().sleep_state.lock().unwrap() = crate::execution::SleepStatus::default();
    super::super::restore_sleep_paused_admission(&state);
    let paused_snap = server.snapshot();
    assert!(paused_snap.healthy);
    assert!(!paused_snap.accepting);
    assert!(!paused_snap.ready);
}

#[test]
fn apply_sleep_undrained_shutdown_marks_shutdown_undrained_when_controller_flags_leaked_work() {
    struct UndrainedMock(bool);

    impl crate::execution::SleepController for UndrainedMock {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            crate::execution::SleepStatus::default()
        }
        fn sleep(
            &self,
            _level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            Ok(crate::execution::SleepOutcome::default())
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            Ok(crate::execution::WakeOutcome::default())
        }
        fn has_undrained_work(&self) -> bool {
            self.0
        }
    }

    let mut shutdown = Shutdown {
        drained: true,
        error: None,
    };
    apply_sleep_undrained_shutdown(&mut shutdown, None);
    assert!(shutdown.drained);

    let clean: Arc<dyn crate::execution::SleepController> = Arc::new(UndrainedMock(false));
    apply_sleep_undrained_shutdown(&mut shutdown, Some(&clean));
    assert!(shutdown.drained);

    let undrained: Arc<dyn crate::execution::SleepController> = Arc::new(UndrainedMock(true));
    apply_sleep_undrained_shutdown(&mut shutdown, Some(&undrained));
    assert!(!shutdown.drained);
}

#[tokio::test]
async fn wake_on_request_coalesces_concurrent_requests_and_idle_sleep_uses_default_level() {
    use super::super::{HttpState, ServingRuntime};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::Semaphore;

    struct CoalescedSleepMock {
        integrated: bool,
        wake_calls: AtomicUsize,
        sleep_levels: Mutex<Vec<u8>>,
        state: Mutex<crate::execution::SleepStatus>,
    }

    impl crate::execution::SleepController for CoalescedSleepMock {
        fn validate(&self, level: crate::execution::SleepLevel) -> Result<()> {
            if self.integrated && level == crate::execution::SleepLevel::Level1 {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "level-1 sleep unsupported on integrated GPU",
                ));
            }
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            *self.state.lock().unwrap()
        }
        fn default_sleep_level(&self) -> crate::execution::SleepLevel {
            if self.integrated {
                crate::execution::SleepLevel::Level2
            } else {
                crate::execution::SleepLevel::Level1
            }
        }
        fn sleep(
            &self,
            level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            self.sleep_levels.lock().unwrap().push(level.as_u8());
            let mut status = self.state.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            status.reclaimed_bytes = 4u64 << 30;
            Ok(crate::execution::SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 4u64 << 30,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
            })
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            self.wake_calls.fetch_add(1, Ordering::AcqRel);
            // Hold briefly so concurrent callers overlap on admin_lock and coalesce.
            std::thread::sleep(Duration::from_millis(40));
            let mut status = self.state.lock().unwrap();
            if !status.is_sleeping {
                return Ok(crate::execution::WakeOutcome { restored_bytes: 0 });
            }
            *status = crate::execution::SleepStatus::default();
            Ok(crate::execution::WakeOutcome {
                restored_bytes: 4u64 << 30,
            })
        }
    }

    let fixture = Fixture::new();
    let (sender, _receiver) = mpsc::sync_channel(4);
    let (admin_tx, admin_rx) = mpsc::sync_channel(4);
    let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
        Arc::new(Mutex::new(None));
    let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
    let mock_sleep = Arc::new(CoalescedSleepMock {
        integrated: true,
        wake_calls: AtomicUsize::new(0),
        sleep_levels: Mutex::new(Vec::new()),
        state: Mutex::new(crate::execution::SleepStatus::default()),
    });
    let controller_for_worker: Arc<dyn crate::execution::SleepController> = mock_sleep.clone();
    let state_for_worker = sleep_state.clone();
    let worker_handle = std::thread::spawn(move || {
        while let Ok(command) = admin_rx.recv() {
            match command {
                AdminCommand::CacheReset(reply) => {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                }
                AdminCommand::Sleep {
                    level,
                    timeout: _,
                    reply,
                } => {
                    let result = controller_for_worker.sleep(level).map(|outcome| {
                        let status = controller_for_worker.status();
                        *state_for_worker.lock().unwrap() = status;
                        SleepReport {
                            level: outcome.level,
                            reclaimed_bytes: outcome.reclaimed_bytes,
                            kept_mapped_bytes: outcome.kept_mapped_bytes,
                            host_backup_bytes: outcome.host_backup_bytes,
                            evicted_checkpoints: 0,
                            evicted_pages: 0,
                        }
                    });
                    let _ = reply.send(result);
                }
                AdminCommand::Wake(reply) => {
                    let result = controller_for_worker.wake().map(|outcome| {
                        let status = controller_for_worker.status();
                        *state_for_worker.lock().unwrap() = status;
                        WakeReport {
                            restored_bytes: outcome.restored_bytes,
                        }
                    });
                    let _ = reply.send(result);
                }
            }
        }
    });

    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(
            &fixture.config.contract,
            &crate::model::testing::manifest(&fixture.config),
        )
        .unwrap(),
    );
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller,
        sleep_state,
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    model.attach_sleep_controller(mock_sleep.clone());

    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: model.clone(),
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(4)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        max_body_bytes: 65536,
        frontend_capacity: 4,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: Some(Duration::from_millis(80)),
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: true,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: shutdown_tx.clone(),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
    });

    let idle_state = state.clone();
    let idle_task = tokio::spawn(async move {
        super::super::idle_sleep_loop(idle_state, Duration::from_millis(80)).await;
    });

    let router = super::super::router(state.clone(), &[], 65536);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let send = |method: &'static str, path: &'static str, body: &'static str| async move {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let text = String::from_utf8_lossy(&resp).into_owned();
        let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: serde_json::Value =
            serde_json::from_str(body_part).unwrap_or(serde_json::Value::Null);
        (code, json)
    };

    // 1. Wait for idle_sleep_loop to automatically sleep at level 2 (integrated Auto).
    let deadline = Instant::now() + Duration::from_secs(3);
    while !model.sleep_status().is_sleeping && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        model.sleep_status().is_sleeping,
        "idle_sleep_loop must sleep after idle timeout"
    );
    assert_eq!(model.sleep_status().level, Some(2));
    assert_eq!(*mock_sleep.sleep_levels.lock().unwrap(), vec![2]);

    // 2. /metrics?format=json reports live sleeping state.
    let (code, metrics_json) = send("GET", "/metrics?format=json", "").await;
    assert_eq!(code, 200);
    assert_eq!(metrics_json["sleep"]["is_sleeping"], true);
    assert_eq!(metrics_json["sleep"]["level"], 2);

    // 3. Two concurrent requests hitting admit_http coalesce onto a single wake_up().
    let req_body = r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#;
    let (r1, r2) = tokio::join!(
        send("POST", "/v1/messages/count_tokens", req_body),
        send("POST", "/v1/messages/count_tokens", req_body),
    );
    assert_ne!(r1.0, 503, "first coalesced request should wake instead of 503: {:?}", r1);
    assert_ne!(r2.0, 503, "second coalesced request should wake instead of 503: {:?}", r2);
    assert!(!model.sleep_status().is_sleeping);
    assert_eq!(
        mock_sleep.wake_calls.load(Ordering::Acquire),
        1,
        "concurrent arriving requests must coalesce onto exactly one wake_up() call"
    );

    // 4. Explicit operator pause_admission() must NOT be bypassed by wake_on_request.
    *state.accepting.lock().unwrap() = false;
    state.sleep_paused_admission.store(false, Ordering::Release);
    let (code, body) = send("POST", "/v1/messages/count_tokens", req_body).await;
    assert_eq!(code, 503, "{body}");
    assert!(body["error"]["message"].as_str().unwrap().contains("paused"));

    let _ = shutdown_tx.send(true);
    let _ = idle_task.await;
    serving.abort();
    let _ = serving.await;
    drop(state);
    drop(model);
    let _ = worker_handle.join();
}

#[test]
fn sleep_drain_does_not_resubmit_deferred_stores_or_publications() {
    use flare_selene::StoreReason;

    let fixture = Fixture::new();
    let scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities(&fixture.config),
    )
    .unwrap();
    let (_tx, rx) = mpsc::sync_channel(4);
    let (_atx, arx) = mpsc::sync_channel(4);
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        rx,
        arx,
        Arc::new(Mutex::new(None)),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    let mut store = FakeStore::new(None);
    store.progress = 1;
    worker.attach_store(Some(Box::new(store)));
    worker
        .deferred_stores
        .push((crate::cache::CheckpointId::new(1), StoreReason::Queue));
    worker
        .deferred_copyouts
        .push(crate::cache::CheckpointId::new(2));
    worker.draining_for_sleep = true;

    let _ = worker.service_store().unwrap();
    assert_eq!(
        worker.store_outbound_in_flight, 0,
        "service_store() must not submit deferred stores or copyouts while draining_for_sleep"
    );
}

#[tokio::test]
async fn websocket_responses_wakes_sleeping_server_and_tracks_activity() {
    use super::super::{HttpState, ServingRuntime};
    use futures_util::{SinkExt, StreamExt};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};
    use tokio::sync::Semaphore;
    use tokio_tungstenite::tungstenite::Message;

    struct WsSleepMock {
        wake_calls: AtomicUsize,
        state: Mutex<crate::execution::SleepStatus>,
    }

    impl crate::execution::SleepController for WsSleepMock {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            *self.state.lock().unwrap()
        }
        fn sleep(
            &self,
            level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            let mut status = self.state.lock().unwrap();
            status.is_sleeping = true;
            status.level = Some(level.as_u8());
            Ok(crate::execution::SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: 1024,
                kept_mapped_bytes: 0,
                host_backup_bytes: 0,
            })
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            self.wake_calls.fetch_add(1, Ordering::AcqRel);
            *self.state.lock().unwrap() = crate::execution::SleepStatus::default();
            Ok(crate::execution::WakeOutcome {
                restored_bytes: 1024,
            })
        }
    }

    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::sync_channel::<WorkerMessage>(4);
    let (admin_tx, admin_rx) = mpsc::sync_channel::<AdminCommand>(4);
    let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
        Arc::new(Mutex::new(None));
    let initial_status = crate::execution::SleepStatus {
        is_sleeping: true,
        level: Some(2),
        reclaimed_bytes: 1024,
        kept_mapped_bytes: 0,
        host_backup_bytes: 0,
    };
    let sleep_state = Arc::new(Mutex::new(initial_status));
    let mock_sleep = Arc::new(WsSleepMock {
        wake_calls: AtomicUsize::new(0),
        state: Mutex::new(initial_status),
    });
    let controller_for_worker: Arc<dyn crate::execution::SleepController> = mock_sleep.clone();
    let state_for_worker = sleep_state.clone();
    let admin_worker = std::thread::spawn(move || {
        while let Ok(command) = admin_rx.recv() {
            match command {
                AdminCommand::CacheReset(reply) => {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                }
                AdminCommand::Sleep { level, reply, .. } => {
                    let result = controller_for_worker.sleep(level).map(|o| {
                        *state_for_worker.lock().unwrap() = controller_for_worker.status();
                        SleepReport {
                            level: o.level,
                            reclaimed_bytes: o.reclaimed_bytes,
                            kept_mapped_bytes: o.kept_mapped_bytes,
                            host_backup_bytes: o.host_backup_bytes,
                            evicted_checkpoints: 0,
                            evicted_pages: 0,
                        }
                    });
                    let _ = reply.send(result);
                }
                AdminCommand::Wake(reply) => {
                    let result = controller_for_worker.wake().map(|o| {
                        *state_for_worker.lock().unwrap() = controller_for_worker.status();
                        WakeReport {
                            restored_bytes: o.restored_bytes,
                        }
                    });
                    let _ = reply.send(result);
                }
            }
        }
    });
    let gen_worker = std::thread::spawn(move || {
        while let Ok(msg) = receiver.recv() {
            if let WorkerMessage::Text(group) = msg {
                for incoming in group {
                    incoming.notify_admission(Ok(()));
                    incoming.emit_token(1);
                    incoming.emit(GenerationEvent::Finished {
                        prompt_tokens: incoming.prompt.tokens.len(),
                        generated_tokens: 1,
                        reused_prompt_tokens: 0,
                        reason: "stop",
                        stop_sequence: None,
                        termination: crate::output::Termination::Eos,
                    });
                }
                break;
            }
        }
    });

    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(
            &fixture.config.contract,
            &crate::model::testing::manifest(&fixture.config),
        )
        .unwrap(),
    );
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller,
        sleep_state,
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    model.attach_sleep_controller(mock_sleep.clone());

    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: model.clone(),
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(4)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        max_body_bytes: 65536,
        frontend_capacity: 4,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: Instant::now() - Duration::from_secs(10),
        generated: Default::default(),
        accepting: Mutex::new(false),
        sleep_paused_admission: AtomicBool::new(true),
        sleep_on_idle: Some(Duration::from_secs(60)),
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: true,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: shutdown_tx.clone(),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
    });

    let router = super::super::router(state.clone(), &[], 65536);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let before_activity = state.last_activity_ms.load(Ordering::Acquire);
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .unwrap();
    ws.send(Message::Text(
        serde_json::json!({
            "type": "response.create",
            "model": "test-model",
            "input": "a",
            "max_output_tokens": 4
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut completed = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while let Ok(Some(Ok(frame))) = tokio::time::timeout_at(deadline, ws.next()).await {
        if let Message::Text(text) = frame {
            let value: serde_json::Value = serde_json::from_str(&text).unwrap();
            if value["type"] == "response.completed" {
                completed = true;
                break;
            }
            if value["type"] == "error" {
                panic!("unexpected WebSocket error while waking: {value}");
            }
        }
    }
    assert!(completed, "WebSocket response.create must wake and complete");
    assert!(!model.sleep_status().is_sleeping);
    assert_eq!(mock_sleep.wake_calls.load(Ordering::Acquire), 1);
    assert!(
        state.last_activity_ms.load(Ordering::Acquire) > before_activity,
        "WebSocket turn must advance last_activity_ms"
    );

    // Explicit operator pause must still return a 503 WebSocket error event.
    *state.accepting.lock().unwrap() = false;
    state.sleep_paused_admission.store(false, Ordering::Release);
    ws.send(Message::Text(
        serde_json::json!({
            "type": "response.create",
            "model": "test-model",
            "input": "blocked",
            "max_output_tokens": 4
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let msg = ws.next().await.unwrap().unwrap();
    let Message::Text(text) = msg else {
        panic!("expected text error frame");
    };
    let err_value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(err_value["type"], "error");
    assert_eq!(err_value["status"], 503);

    let _ = ws.close(None).await;
    let _ = shutdown_tx.send(true);
    serving.abort();
    let _ = serving.await;
    drop(state);
    drop(model);
    let _ = admin_worker.join();
    let _ = gen_worker.join();
}

#[tokio::test]
async fn idle_sleep_loop_exits_once_on_permanent_feature_error() {
    use super::super::{HttpState, ServingRuntime};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};
    use tokio::sync::Semaphore;

    struct FeatureRejectSleep(AtomicUsize);
    impl crate::execution::SleepController for FeatureRejectSleep {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            self.0.fetch_add(1, Ordering::AcqRel);
            Err(Error::admission(
                AdmissionError::Feature,
                "level-1 sleep unsupported on integrated GPU",
            ))
        }
        fn status(&self) -> crate::execution::SleepStatus {
            crate::execution::SleepStatus::default()
        }
        fn sleep(
            &self,
            _level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            unreachable!("sleep should not run when validate rejects")
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            Ok(crate::execution::WakeOutcome::default())
        }
    }

    let fixture = Fixture::new();
    let (sender, _rx) = mpsc::sync_channel(4);
    let (admin_tx, _arx) = mpsc::sync_channel(4);
    let mock = Arc::new(FeatureRejectSleep(AtomicUsize::new(0)));
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(Some(mock.clone()))),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config.clone()),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(
            &fixture.config.contract,
            &crate::model::testing::manifest(&fixture.config),
        )
        .unwrap(),
    );
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(4)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        max_body_bytes: 65536,
        frontend_capacity: 4,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: Instant::now() - Duration::from_secs(5),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: Some(Duration::from_millis(50)),
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
    });

    tokio::time::timeout(
        Duration::from_secs(2),
        super::super::idle_sleep_loop(state, Duration::from_millis(50)),
    )
    .await
    .expect("idle_sleep_loop must exit after permanent Feature rejection");
    assert_eq!(mock.0.load(Ordering::Acquire), 1);
}

#[test]
fn handle_sleep_downgrade_preserves_reclaimed_bytes_and_wake_oom_stays_sleeping() {
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;

    struct DowngradeAndOomSleep {
        fail_next_wake_oom: AtomicBool,
        state: Mutex<crate::execution::SleepStatus>,
    }

    impl crate::execution::SleepController for DowngradeAndOomSleep {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            *self.state.lock().unwrap()
        }
        fn sleep(
            &self,
            level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            let mut status = self.state.lock().unwrap();
            // Simulate 4 GiB VMM + 64 MiB codec scratch preserved across Level 1 -> Level 2.
            let reclaimed = (4u64 << 30) + (64u64 << 20);
            let backup = if level == crate::execution::SleepLevel::Level1 {
                2u64 << 30
            } else {
                0
            };
            *status = crate::execution::SleepStatus {
                is_sleeping: true,
                level: Some(level.as_u8()),
                reclaimed_bytes: reclaimed,
                kept_mapped_bytes: 0,
                host_backup_bytes: backup,
            };
            Ok(crate::execution::SleepOutcome {
                level: level.as_u8(),
                reclaimed_bytes: reclaimed,
                kept_mapped_bytes: 0,
                host_backup_bytes: backup,
            })
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            if self.fail_next_wake_oom.swap(false, Ordering::AcqRel) {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    "simulated CUDA OOM on wake",
                ));
            }
            let reclaimed = self.state.lock().unwrap().reclaimed_bytes;
            *self.state.lock().unwrap() = crate::execution::SleepStatus::default();
            Ok(crate::execution::WakeOutcome {
                restored_bytes: reclaimed,
            })
        }
    }

    let fixture = Fixture::new();
    let scheduler = RequestScheduler::new(
        fixture.config.identity,
        fixture.config.limits,
        crate::model::scheduler_capabilities(&fixture.config),
    )
    .unwrap();
    let (_tx, rx) = mpsc::sync_channel(4);
    let (_atx, arx) = mpsc::sync_channel(4);
    let mock = Arc::new(DowngradeAndOomSleep {
        fail_next_wake_oom: AtomicBool::new(true),
        state: Mutex::new(crate::execution::SleepStatus::default()),
    });
    let health = AtomicBool::new(true);
    let mut worker = Worker::new(
        &fixture.config,
        &fixture.frontend,
        &fixture.stop,
        &fixture.metrics,
        scheduler,
        rx,
        arx,
        Arc::new(Mutex::new(Some(mock.clone()))),
        Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        4,
    );
    worker.attach_health(&health);
    struct IdleExecutor(ExecutionManifest);
    impl RuntimeExecutor for IdleExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.0
        }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool {
            false
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(1))
        }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(None)
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            0
        }
        fn has_copy_gate(&self) -> bool {
            false
        }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
    }
    let mut executor = IdleExecutor(crate::model::testing::manifest(&fixture.config));
    let expected_reclaimed = (4u64 << 30) + (64u64 << 20);

    // Level 1 sleep -> Level 1->2 downgrade keeps full VMM + codec reclaimed_bytes.
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    worker
        .handle_admin_command(
            &mut executor,
            AdminCommand::Sleep {
                level: crate::execution::SleepLevel::Level1,
                timeout: Duration::from_secs(5),
                reply: reply_tx,
            },
        )
        .unwrap();
    let l1 = reply_rx.recv().unwrap().unwrap();
    assert_eq!(l1.reclaimed_bytes, expected_reclaimed);
    assert_eq!(l1.host_backup_bytes, 2u64 << 30);

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    worker
        .handle_admin_command(
            &mut executor,
            AdminCommand::Sleep {
                level: crate::execution::SleepLevel::Level2,
                timeout: Duration::from_secs(5),
                reply: reply_tx,
            },
        )
        .unwrap();
    let l2 = reply_rx.recv().unwrap().unwrap();
    assert_eq!(l2.level, 2);
    assert_eq!(l2.reclaimed_bytes, expected_reclaimed);
    assert_eq!(l2.host_backup_bytes, 0);

    // Recoverable wake OOM leaves worker healthy and sleeping, and retry succeeds.
    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    worker
        .handle_admin_command(&mut executor, AdminCommand::Wake(reply_tx))
        .unwrap();
    let oom_err = reply_rx.recv().unwrap().unwrap_err();
    assert!(matches!(oom_err, Error::Admission(AdmissionError::Capacity(_))));
    assert!(health.load(Ordering::Acquire));
    assert_eq!(worker.sleeping_level(), Some(crate::execution::SleepLevel::Level2));

    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
    worker
        .handle_admin_command(&mut executor, AdminCommand::Wake(reply_tx))
        .unwrap();
    let woken = reply_rx.recv().unwrap().unwrap();
    assert_eq!(woken.restored_bytes, expected_reclaimed);
    assert_eq!(worker.sleeping_level(), None);
    assert!(health.load(Ordering::Acquire));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_sleep_loop_rechecks_ingress_and_activity_inside_accepting_lock() {
    use super::super::{HttpState, ServingRuntime, admit_generation_with_wake};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};
    use tokio::sync::Semaphore;

    struct GateValidateSleep {
        entered_tx: Mutex<mpsc::Sender<()>>,
        release_rx: Mutex<mpsc::Receiver<()>>,
        sleep_calls: AtomicUsize,
    }
    impl crate::execution::SleepController for GateValidateSleep {
        fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
            let _ = self.entered_tx.lock().unwrap().send(());
            let _ = self.release_rx.lock().unwrap().recv();
            Ok(())
        }
        fn status(&self) -> crate::execution::SleepStatus {
            crate::execution::SleepStatus::default()
        }
        fn sleep(
            &self,
            _level: crate::execution::SleepLevel,
        ) -> Result<crate::execution::SleepOutcome> {
            self.sleep_calls.fetch_add(1, Ordering::AcqRel);
            Ok(crate::execution::SleepOutcome::default())
        }
        fn wake(&self) -> Result<crate::execution::WakeOutcome> {
            Ok(crate::execution::WakeOutcome::default())
        }
    }

    let fixture = Fixture::new();
    let (sender, _rx) = mpsc::sync_channel(4);
    let (admin_tx, admin_rx) = mpsc::sync_channel(4);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mock = Arc::new(GateValidateSleep {
        entered_tx: Mutex::new(entered_tx),
        release_rx: Mutex::new(release_rx),
        sleep_calls: AtomicUsize::new(0),
    });
    let model = Arc::new(ModelRuntime {
        sender,
        admin_tx,
        stop: Arc::new(AtomicBool::new(false)),
        healthy: Arc::new(AtomicBool::new(true)),
        sleep_controller: Arc::new(Mutex::new(Some(mock.clone()))),
        sleep_state: Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
        sleep_transitioning: Arc::new(AtomicBool::new(false)),
        config: Arc::new(fixture.config.clone()),
        diffusion_catalog: None,
        event_capacity: 64,
        capacity: Arc::new(Semaphore::new(4)),
        thread: Mutex::new(None),
        shutdown: Mutex::new(None),
        finished: Arc::new((Mutex::new(false), Condvar::new())),
        metrics: fixture.metrics,
        input_store: None,
    });
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(
            &fixture.config.contract,
            &crate::model::testing::manifest(&fixture.config),
        )
        .unwrap(),
    );
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    let idle_timeout = Duration::from_millis(400);
    let state = Arc::new(HttpState {
        first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model,
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend: Arc::new(fixture.frontend),
        images: None,
        frontend_slots: Arc::new(Semaphore::new(4)),
        ingress_slots: Arc::new(Semaphore::new(4)),
        max_body_bytes: 65536,
        frontend_capacity: 4,
        ingress_capacity: 4,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "test-model".into(),
        started: Instant::now() - Duration::from_secs(5),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: Some(idle_timeout),
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Level1,
        wake_on_request: true,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: shutdown_tx.clone(),
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
    });

    let loop_task = tokio::spawn(super::super::idle_sleep_loop(state.clone(), idle_timeout));

    // 1. A request arriving during `validate_sleep` and still holding an ingress permit must
    //    prevent admission pause and idle sleep.
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("idle_sleep_loop must enter validate_sleep");
    let permit = admit_generation_with_wake(&state)
        .await
        .expect("request arriving during validate_sleep must be admitted");
    release_tx.send(()).unwrap();
    let admin = tokio::time::timeout(Duration::from_secs(1), state.admin_lock.lock())
        .await
        .expect("idle_sleep_loop must release admin_lock without draining active request");
    assert!(*state.accepting.lock().unwrap());
    assert!(!state.sleep_paused_admission.load(Ordering::Acquire));
    assert!(matches!(admin_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(mock.sleep_calls.load(Ordering::Acquire), 0);
    drop(permit);
    // Reset activity timestamp so the next poll immediately enters `validate_sleep` for case 2.
    state.last_activity_ms.store(0, Ordering::Release);
    drop(admin);

    // 2. A request arriving and completing during `validate_sleep` (leaving permits full but
    //    refreshing `last_activity_ms`) must also prevent admission pause and idle sleep.
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("idle_sleep_loop must enter validate_sleep a second time");
    let completed_permit = admit_generation_with_wake(&state)
        .await
        .expect("second request arriving during validate_sleep must be admitted");
    drop(completed_permit);
    release_tx.send(()).unwrap();
    let admin = tokio::time::timeout(Duration::from_secs(1), state.admin_lock.lock())
        .await
        .expect("idle_sleep_loop must release admin_lock without sleeping after fresh activity");
    assert!(*state.accepting.lock().unwrap());
    assert!(!state.sleep_paused_admission.load(Ordering::Acquire));
    assert!(matches!(admin_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(mock.sleep_calls.load(Ordering::Acquire), 0);
    drop(admin);

    let _ = shutdown_tx.send(true);
    let _ = release_tx.send(());
    tokio::time::timeout(Duration::from_secs(2), loop_task)
        .await
        .expect("idle_sleep_loop must exit on shutdown")
        .unwrap();
}

#[test]
fn concurrent_burst_under_gate_contention_admits_restores_via_restore_wait_without_cost_rejection() {
    use flare_selene::{
        HostStore, InboundTicket, Layout, PageId, StateSlotId, StoreOutcome,
        copier::{Direction, Job, PageCopier, Reply},
        memory::MemoryStore,
        slab::SlabPool,
        testing::{Ids, checkpoint},
    };
    use std::sync::Mutex;
    use std::time::Duration;

    struct ContendedCopier {
        layout: Layout,
        pending: Vec<Job>,
        hold_inbound: bool,
        wall_elapsed: Duration,
        active_elapsed: Duration,
    }

    impl PageCopier for ContendedCopier {
        fn layout(&self) -> &Layout {
            &self.layout
        }
        fn submit(&mut self, job: Job) -> flare_selene::Result<()> {
            self.pending.push(job);
            Ok(())
        }
        fn poll(&mut self, out: &mut Vec<Reply>) {
            let mut remaining = Vec::new();
            for job in self.pending.drain(..) {
                if job.direction == Direction::In && self.hold_inbound {
                    remaining.push(job);
                    continue;
                }
                let bytes = job.pages.len() as u64 * self.layout.page_record_bytes
                    + if job.row.is_some() {
                        self.layout.row_record_bytes
                    } else {
                        0
                    };
                out.push(Reply {
                    id: job.id,
                    window: job.window,
                    direction: job.direction,
                    result: Ok(()),
                    bytes,
                    elapsed: self.wall_elapsed,
                    active_elapsed: Some(self.active_elapsed),
                });
            }
            self.pending = remaining;
        }
        fn in_flight(&self) -> usize {
            self.pending.len()
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            Ok(())
        }
    }

    struct BoundedMemoryStore {
        inner: MemoryStore,
        max_inbound: usize,
    }

    impl HostStore for BoundedMemoryStore {
        fn lookup(
            &mut self,
            history: &dyn flare_selene::History,
            resident: u64,
            before: u64,
        ) -> Option<flare_selene::HostHit> {
            self.inner.lookup(history, resident, before)
        }
        fn store(
            &mut self,
            checkpoint: &flare_selene::PublishedCheckpoint,
        ) -> flare_selene::Result<StoreOutcome> {
            self.inner.store(checkpoint)
        }
        fn can_fetch(&self, _hit: &flare_selene::HostHit) -> bool {
            self.inner.inbound_in_flight() < self.max_inbound
        }
        fn inbound_in_flight(&self) -> usize {
            self.inner.inbound_in_flight()
        }
        fn reused(&mut self, key: crate::cache::PrefixKey) {
            self.inner.reused(key);
        }
        fn fetch(
            &mut self,
            hit: flare_selene::HostHit,
            ticket: InboundTicket,
        ) -> flare_selene::Result<()> {
            if !self.can_fetch(&hit) {
                return Err("inbound slot limit reached".into());
            }
            self.inner.fetch(hit, ticket)
        }
        fn poll(
            &mut self,
            events: &mut Vec<flare_selene::StoreEvent>,
        ) -> flare_selene::Result<()> {
            self.inner.poll(events)
        }
        fn stats(&self) -> flare_selene::StoreStats {
            self.inner.stats()
        }
        fn close(&mut self) -> flare_selene::Result<()> {
            self.inner.close()
        }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.request_slots = 12;
    fixture.config.limits.max_active = 12;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 24;
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    // 200 ms per 64-token chunk => 70-token prompt saves 400 ms prefill (worth_restore threshold = 200 ms).
    set_measured_prefill_ns(&fixture, &mut worker, 200_000_000);

    let geom = vec![flare_selene::testing::geometry(
        64,
        &[("kv", 64 << 10)],
        64 << 10,
    )];
    let layout = Layout::new(&geom).unwrap();
    let pool = SlabPool::new(layout.page_record_bytes, 128, 0).unwrap();
    let copier = Arc::new(Mutex::new(ContendedCopier {
        layout: layout.clone(),
        pending: Vec::new(),
        hold_inbound: false,
        wall_elapsed: Duration::from_millis(500),
        active_elapsed: Duration::from_micros(500),
    }));
    let mut mem = MemoryStore::new(fixture.config.identity, pool, copier.clone()).unwrap();

    // Populate 12 distinct cached prompts in MemoryStore.
    let mut ids = Ids::new();
    let mut prompts = Vec::new();
    let mut events = Vec::new();
    for idx in 0..12u32 {
        let mut tokens = vec![idx % 5; 70];
        tokens[0] = idx % 5;
        tokens[1] = (idx / 5) % 5;
        tokens[2] = idx;
        let mut hist = crate::cache::PrefixHistory::new(fixture.config.identity);
        hist.append(&tokens, &[]).unwrap();
        let cp = checkpoint(
            &mut ids,
            &hist,
            70,
            None,
            vec![PageId(idx + 1)],
            1,
            StateSlotId(idx + 1),
        );
        assert_eq!(mem.store(&cp).unwrap(), StoreOutcome::Queued);
        events.clear();
        mem.poll(&mut events).unwrap();
        assert!(matches!(
            events.as_slice(),
            [flare_selene::StoreEvent::Stored { result: Ok(_), .. }]
        ));
        prompts.push((tokens, hist, cp.key));
    }

    // Train MemoryStore with one contended restore (500 ms wall vs 500 us active):
    // wall-clock transfer (500 ms) exceeds 0.5 * 400 ms prefill, while active transfer (500 us) is fast.
    let warmup_hit = mem.lookup(&prompts[0].1, 0, u64::MAX).unwrap();
    mem.fetch(
        warmup_hit,
        InboundTicket {
            key: prompts[0].2,
            pages: vec![PageId(50)],
            slot: StateSlotId(20),
        },
    )
    .unwrap();
    events.clear();
    mem.poll(&mut events).unwrap();
    assert!(matches!(
        events.as_slice(),
        [flare_selene::StoreEvent::Fetched { result: Ok(_), .. }]
    ));
    let trained = mem.stats();
    let sample = mem.lookup(&prompts[0].1, 0, u64::MAX).unwrap();
    assert!(
        !flare_selene::worth_restore(sample.bytes as f64 / trained.inbound_rate.max(1.0), 0.400),
        "expected depressed wall-clock inbound_rate to exceed worth_restore threshold"
    );
    assert!(
        flare_selene::worth_restore(sample.estimated_seconds, 0.400),
        "expected active_inbound_rate pricing to remain affordable under gate contention"
    );

    // Hold inbound replies so the 12-request burst saturates max_inbound=4 and queues 8 waiters.
    copier.lock().unwrap().hold_inbound = true;
    worker.attach_store(Some(Box::new(BoundedMemoryStore {
        inner: mem,
        max_inbound: 4,
    })));

    let mut guards = Vec::new();
    let mut incoming_burst = Vec::new();
    for (tokens, _, _) in &prompts {
        let (inc, guard) = fixture.incoming(tokens.clone(), 4);
        incoming_burst.push(inc);
        guards.push(guard);
    }
    sender.send(WorkerMessage::Text(incoming_burst)).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    assert_eq!(worker.pending.len(), 8);
    assert!(
        worker
            .pending
            .iter()
            .all(|inc| matches!(inc.blocked, Some(AdmissionBlock::StoreInbound))),
        "remaining 8 burst requests should defer via RestoreWait into StoreInbound"
    );

    // Drain all 3 waves of 4 restores.
    for wave in 0..3 {
        copier.lock().unwrap().hold_inbound = false;
        assert!(worker.service_store().unwrap());
        copier.lock().unwrap().hold_inbound = true;
        if wave < 2 {
            assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        }
    }
    assert!(worker.pending.is_empty());
    // Cancel active handles so Incoming drops record their host_lookup_outcome metrics.
    for slot in 0..worker.active.len() {
        if let Some(entry) = worker.active[slot].take() {
            worker.scheduler.cancel(entry.request).unwrap();
        }
    }
    // Poll once more so metrics export the store's depressed wall-clock inbound_rate gauge.
    let _ = worker.service_store().unwrap();

    let rendered = fixture.metrics.render();
    let metric_val = |name: &str| -> u64 {
        rendered
            .lines()
            .find_map(|line| line.strip_prefix(name).and_then(|v| v.trim().parse::<u64>().ok()))
            .unwrap_or(0)
    };
    assert_eq!(
        metric_val("flare_host_cache_lookup_outcomes_total{reason=\"cost_rejected\"} "),
        0,
        "burst under CopyEngineGate contention must have zero cost_rejected refusals:\n{rendered}"
    );
    assert_eq!(
        metric_val("flare_host_cache_lookup_outcomes_total{reason=\"admitted\"} "),
        12,
        "all 12 burst requests should admit restores via RestoreWait:\n{rendered}"
    );
    let wall_gauge = metric_val("flare_host_cache_inbound_bytes_per_second ");
    assert!(
        wall_gauge > 0 && (wall_gauge as f64) < trained.active_inbound_rate / 100.0,
        "inbound_bytes_per_second gauge ({wall_gauge}) must continue reporting wall-clock contention"
    );
}

#[test]
fn gdsf_host_restore_hint_uses_active_inbound_rate_under_contention() {
    let fixture = Fixture::new();
    let (sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let mut store = FakeStore::new(None);
    // Wall-clock rate crashed to 1 MiB/s under CopyEngineGate contention while active DMA is 10 GiB/s.
    store.inbound_rate = 1_000_000.0;
    store.active_inbound_rate = 10_000_000_000.0;
    store.store_outcomes.push_back(flare_selene::StoreOutcome::Queued);
    worker.attach_store(Some(Box::new(store)));

    let (incoming, _guard) = fixture.incoming(vec![0; 70], 4);
    sender.send(WorkerMessage::Text(vec![incoming])).unwrap();
    assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
    let mut seq = 0u64;
    for _ in 0..8 {
        let step = worker.plan().unwrap().0.expect("step must plan");
        seq += 1;
        worker.reserve_and_pack(&step, Fence(seq)).unwrap();
        let token = matches!(step.kind, GraphKind::Decode | GraphKind::Resume).then_some(7);
        let frame = completion(&worker, &step, seq, token);
        worker.complete(step.kind, frame).unwrap();
        worker.service_store().unwrap();
        if !fake_store(&mut worker).stored.is_empty() {
            break;
        }
    }
    let stored = fake_store(&mut worker)
        .stored
        .pop()
        .expect("expected checkpoint to publish for copy-out");
    // 100_000_000-byte checkpoint: at 10e9 B/s active -> ~12 ms hint (2 ms + 10 ms);
    // at 1e6 B/s wall -> ~100 s.
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Stored {
            checkpoint: stored.id,
            key: stored.key,
            result: Ok(100_000_000),
        });
    worker.service_store().unwrap();

    let hint_ns = worker
        .scheduler
        .cache()
        .checkpoint(stored.id)
        .unwrap()
        .host_restore_ns()
        .expect("stored checkpoint should carry host_restore_ns hint");
    assert!(
        hint_ns < 50_000_000,
        "GDSF host_restore_ns hint ({hint_ns} ns) should use active_inbound_rate (~12 ms), not contended wall rate (~100 s)"
    );

    // If active_inbound_rate is unset (0.0), estimate_restore_ns falls back directly to
    // INITIAL_STAGED_DISK_RATE (3e9 B/s -> ~35.3 ms) rather than wall-clock inbound_rate (~100 s).
    fake_store(&mut worker).active_inbound_rate = 0.0;
    fake_store(&mut worker)
        .events
        .push_back(flare_selene::StoreEvent::Stored {
            checkpoint: stored.id,
            key: stored.key,
            result: Ok(100_000_000),
        });
    worker.service_store().unwrap();

    let fallback_hint_ns = worker
        .scheduler
        .cache()
        .checkpoint(stored.id)
        .unwrap()
        .host_restore_ns()
        .expect("stored checkpoint should retain host_restore_ns hint on active-rate fallback");
    assert!(
        fallback_hint_ns > 20_000_000 && fallback_hint_ns < 60_000_000,
        "unset active_inbound_rate should fall back to INITIAL_STAGED_DISK_RATE (~35 ms), not wall inbound_rate (~100 s), got {fallback_hint_ns} ns"
    );
}


struct ControlledWakeMock {
    wake_calls: std::sync::atomic::AtomicUsize,
    sleep_calls: std::sync::atomic::AtomicUsize,
    entered_tx: std::sync::mpsc::SyncSender<()>,
    release_rx: Mutex<std::sync::mpsc::Receiver<()>>,
    sleep_gate: Mutex<Option<(std::sync::mpsc::SyncSender<()>, std::sync::mpsc::Receiver<()>)>>,
    fail_next_sleep: Mutex<Option<String>>,
    fail_next_wake: Mutex<Option<String>>,
    state: Mutex<crate::execution::SleepStatus>,
}

impl crate::execution::SleepController for ControlledWakeMock {
    fn validate(&self, _level: crate::execution::SleepLevel) -> Result<()> {
        Ok(())
    }

    fn status(&self) -> crate::execution::SleepStatus {
        *self.state.lock().unwrap()
    }

    fn sleep(
        &self,
        level: crate::execution::SleepLevel,
    ) -> Result<crate::execution::SleepOutcome> {
        self.sleep_calls.fetch_add(1, Ordering::AcqRel);
        if let Some((entered_tx, release_rx)) = self.sleep_gate.lock().unwrap().as_ref() {
            let _ = entered_tx.try_send(());
            let _ = release_rx.recv();
        }
        if let Some(message) = self.fail_next_sleep.lock().unwrap().clone() {
            return Err(Error::admission(AdmissionError::Capacity, message));
        }
        let mut status = self.state.lock().unwrap();
        status.is_sleeping = true;
        status.level = Some(level.as_u8());
        status.reclaimed_bytes = 4u64 << 30;
        Ok(crate::execution::SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes: 4u64 << 30,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
        })
    }

    fn wake(&self) -> Result<crate::execution::WakeOutcome> {
        self.wake_calls.fetch_add(1, Ordering::AcqRel);
        let _ = self.entered_tx.try_send(());
        let _ = self.release_rx.lock().unwrap().recv();
        if let Some(message) = self.fail_next_wake.lock().unwrap().clone() {
            return Err(Error::admission(AdmissionError::Capacity, message));
        }
        let mut status = self.state.lock().unwrap();
        if !status.is_sleeping {
            return Ok(crate::execution::WakeOutcome { restored_bytes: 0 });
        }
        *status = crate::execution::SleepStatus::default();
        Ok(crate::execution::WakeOutcome {
            restored_bytes: 4u64 << 30,
        })
    }
}

struct ControlledWakeHarness {
    state: Arc<super::super::HttpState>,
    model: Arc<ModelRuntime>,
    mock: Arc<ControlledWakeMock>,
    entered_rx: std::sync::mpsc::Receiver<()>,
    release_tx: std::sync::mpsc::SyncSender<()>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    addr: std::net::SocketAddr,
    serving: tokio::task::JoinHandle<()>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
}

impl ControlledWakeHarness {
    async fn start(wake_on_request: bool) -> Self {
        use super::super::{HttpState, ServingRuntime};
        use std::sync::atomic::AtomicUsize;
        use std::time::Instant;
        use tokio::sync::Semaphore;

        let fixture = Fixture::new();
        let (sender, _receiver) = mpsc::sync_channel(4);
        let (admin_tx, admin_rx) = mpsc::sync_channel(4);
        let (entered_tx, entered_rx) = mpsc::sync_channel(8);
        let (release_tx, release_rx) = mpsc::sync_channel(8);
        let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
            Arc::new(Mutex::new(None));
        let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
        let mock = Arc::new(ControlledWakeMock {
            wake_calls: AtomicUsize::new(0),
            sleep_calls: AtomicUsize::new(0),
            entered_tx,
            release_rx: Mutex::new(release_rx),
            sleep_gate: Mutex::new(None),
            fail_next_sleep: Mutex::new(None),
            fail_next_wake: Mutex::new(None),
            state: Mutex::new(crate::execution::SleepStatus::default()),
        });
        let controller_for_worker: Arc<dyn crate::execution::SleepController> = mock.clone();
        let state_for_worker = sleep_state.clone();
        let worker_handle = std::thread::spawn(move || {
            while let Ok(command) = admin_rx.recv() {
                match command {
                    AdminCommand::CacheReset(reply) => {
                        let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                    }
                    AdminCommand::Sleep {
                        level,
                        timeout: _,
                        reply,
                    } => {
                        let result = controller_for_worker.sleep(level).map(|outcome| {
                            let status = controller_for_worker.status();
                            *state_for_worker.lock().unwrap() = status;
                            SleepReport {
                                level: outcome.level,
                                reclaimed_bytes: outcome.reclaimed_bytes,
                                kept_mapped_bytes: outcome.kept_mapped_bytes,
                                host_backup_bytes: outcome.host_backup_bytes,
                                evicted_checkpoints: 0,
                                evicted_pages: 0,
                            }
                        });
                        let _ = reply.send(result);
                    }
                    AdminCommand::Wake(reply) => {
                        let result = controller_for_worker.wake().map(|outcome| {
                            let status = controller_for_worker.status();
                            *state_for_worker.lock().unwrap() = status;
                            WakeReport {
                                restored_bytes: outcome.restored_bytes,
                            }
                        });
                        let _ = reply.send(result);
                    }
                }
            }
        });

        let grammar = crate::grammar::GrammarCompiler::new(
            fixture.frontend.tokenizer(),
            fixture.config.contract.vocabulary,
            &fixture.config.eos_token_ids,
            &[],
        )
        .unwrap();
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(
                &fixture.config.contract,
                &crate::model::testing::manifest(&fixture.config),
            )
            .unwrap(),
        );
        let model = Arc::new(ModelRuntime {
            sender,
            admin_tx,
            stop: Arc::new(AtomicBool::new(false)),
            healthy: Arc::new(AtomicBool::new(true)),
            sleep_controller,
            sleep_state,
            sleep_transitioning: Arc::new(AtomicBool::new(false)),
            config: Arc::new(fixture.config),
            diffusion_catalog: None,
            event_capacity: 64,
            capacity: Arc::new(Semaphore::new(4)),
            thread: Mutex::new(None),
            shutdown: Mutex::new(None),
            finished: Arc::new((Mutex::new(false), Condvar::new())),
            metrics: fixture.metrics,
            input_store: None,
        });
        model.attach_sleep_controller(mock.clone());

        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: model.clone(),
                grammar: Some(Arc::new(grammar)),
            },
            capabilities,
            frontend: Arc::new(fixture.frontend),
            images: None,
            frontend_slots: Arc::new(Semaphore::new(4)),
            ingress_slots: Arc::new(Semaphore::new(4)),
            max_body_bytes: 65536,
            frontend_capacity: 4,
            ingress_capacity: 4,
            run: crate::server::run_id(),
            ids: Default::default(),
            api_key: None,
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model: "test-model".into(),
            started: Instant::now(),
            generated: Default::default(),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request,
            last_activity_ms: std::sync::atomic::AtomicU64::new(0),
            shutdown_tx: shutdown_tx.clone(),
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        });

        let router = super::super::router(state.clone(), &[], 65536);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        Self {
            state,
            model,
            mock,
            entered_rx,
            release_tx,
            shutdown_tx,
            addr,
            serving,
            worker_handle: Some(worker_handle),
        }
    }

    async fn send(&self, method: &str, path: &str, body: &str) -> (u16, serde_json::Value) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(self.addr).await.unwrap();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let text = String::from_utf8_lossy(&resp).into_owned();
        let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let json: serde_json::Value =
            serde_json::from_str(body_part).unwrap_or(serde_json::Value::Null);
        (code, json)
    }

    async fn send_without_reading(&self, method: &str, path: &str, body: &str) -> tokio::net::TcpStream {
        use tokio::io::AsyncWriteExt;
        let mut stream = tokio::net::TcpStream::connect(self.addr).await.unwrap();
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        stream
    }

    async fn shutdown(mut self) {
        let _ = self.shutdown_tx.send(true);
        self.serving.abort();
        let _ = self.serving.await;
        drop(self.state);
        drop(self.model);
        drop(self.release_tx);
        if let Some(worker) = self.worker_handle.take() {
            let _ = worker.join();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wake_on_request_client_disconnect_mid_wake_restores_admission() {
    use std::time::{Duration, Instant};

    let harness = ControlledWakeHarness::start(true).await;
    let req_body = r#"{"model":"test-model","messages":[]}"#;

    let (sleep_code, sleep_body) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200, "{sleep_body}");
    assert!(harness.model.sleep_status().is_sleeping);

    // Trigger auto-wake and disconnect the initiating TCP client while native wake is in flight.
    let initiating_stream = harness
        .send_without_reading("POST", "/v1/chat/completions", req_body)
        .await;
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("initiating request must enter native wake_up()");

    drop(initiating_stream);
    tokio::time::sleep(Duration::from_millis(80)).await;

    // The detached wake task must retain admin_lock until native wake completes.
    assert!(
        harness.state.admin_lock.try_lock().is_err(),
        "admin_lock must remain held while detached native wake is still running"
    );

    // Release native wake and wait for it to finish.
    harness.release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while (harness.model.sleep_status().is_sleeping
        || harness.state.admin_lock.try_lock().is_err())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!harness.model.sleep_status().is_sleeping);
    assert!(harness.state.admin_lock.try_lock().is_ok());

    let (health_code, _) = harness.send("GET", "/health", "").await;
    assert_eq!(health_code, 200);
    let (status_code, status_body) = harness.send("GET", "/v1/sleep", "").await;
    assert_eq!(status_code, 200);
    assert_eq!(status_body["is_sleeping"], false);

    // Subsequent inference request must pass admission instead of wedging with 503 "HTTP admission is paused".
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));
    let (next_code, next_body) = harness
        .send("POST", "/v1/chat/completions", req_body)
        .await;
    // Empty messages passes admit_http and fails request validation with 400 (whereas wedged admission returns 503).
    assert_eq!(
        next_code, 400,
        "subsequent request after mid-wake client disconnect must pass admission into validation, got {next_code}: {next_body}"
    );
    let permit = super::super::admit_generation(&harness.state)
        .expect("admit_generation must grant an ingress permit after mid-wake disconnect");
    drop(permit);
    assert_eq!(harness.mock.wake_calls.load(Ordering::Acquire), 1);

    harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wake_on_request_initiator_disconnect_preserves_waiter_and_coalesces_failure() {
    use std::time::Duration;

    let harness = ControlledWakeHarness::start(true).await;
    let req_body = r#"{"model":"test-model","messages":[]}"#;

    // Part A: Initiator disconnects while a second caller is waiting; waiter succeeds on single wake.
    let (sleep_code, _) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200);

    let initiator = harness
        .send_without_reading("POST", "/v1/chat/completions", req_body)
        .await;
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("initiator must enter native wake_up()");

    let addr = harness.addr;
    let waiter = tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
            req_body.len()
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let text = String::from_utf8_lossy(&resp).into_owned();
        let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
        let code: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        (code, body_part.to_owned())
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(initiator);
    tokio::time::sleep(Duration::from_millis(50)).await;
    harness.release_tx.send(()).unwrap();

    let (waiter_code, waiter_body) = waiter.await.unwrap();
    // Empty messages passes admit_http and fails validation with 400 rather than 503.
    assert_eq!(
        waiter_code, 400,
        "coalesced waiter must pass admission when initiator disconnects mid-wake: {waiter_body}"
    );
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));
    assert_eq!(harness.mock.wake_calls.load(Ordering::Acquire), 1);

    // Part B: Failing wake delivers shared failure to all concurrent waiters without retrying.
    let (sleep_code, _) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200);
    *harness.mock.fail_next_wake.lock().unwrap() =
        Some("simulated CUDA OOM during wake".to_owned());

    let state_a = harness.state.clone();
    let state_b = harness.state.clone();
    let state_c = harness.state.clone();
    let caller_a = tokio::spawn(async move { super::super::admit_generation_with_wake(&state_a).await });
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("caller_a must enter failing wake_up()");

    let caller_b = tokio::spawn(async move { super::super::admit_generation_with_wake(&state_b).await });
    let caller_c = tokio::spawn(async move { super::super::admit_generation_with_wake(&state_c).await });
    // Ensure caller_b and caller_c have both attached to the shared in-flight wake receiver.
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Cancel the initiator mid-failing-wake too.
    caller_a.abort();
    let _ = caller_a.await;
    tokio::time::sleep(Duration::from_millis(30)).await;

    harness.release_tx.send(()).unwrap();
    let res_b = caller_b.await.unwrap();
    let res_c = caller_c.await.unwrap();

    let err_b = res_b.expect_err("caller_b must receive shared wake failure");
    let err_c = res_c.expect_err("caller_c must receive shared wake failure");
    assert_eq!(err_b.0, axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(err_c.0, axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(err_b.1.contains("simulated CUDA OOM during wake"), "{err_b:?}");
    assert!(err_c.1.contains("simulated CUDA OOM during wake"), "{err_c:?}");
    assert_eq!(
        harness.mock.wake_calls.load(Ordering::Acquire),
        2,
        "concurrent waiters must share the failed wake outcome instead of triggering duplicate wakes"
    );
    assert!(harness.model.sleep_status().is_sleeping);
    assert!(harness.state.sleep_paused_admission.load(Ordering::Acquire));

    // After the transient failure clears, a subsequent arrival starts a fresh wake and succeeds.
    *harness.mock.fail_next_wake.lock().unwrap() = None;
    let state_d = harness.state.clone();
    let caller_d = tokio::spawn(async move { super::super::admit_generation_with_wake(&state_d).await });
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("fresh post-failure request must initiate a new wake");
    harness.release_tx.send(()).unwrap();
    let permit_d = caller_d
        .await
        .unwrap()
        .expect("post-failure retry after OOM clears must succeed");
    drop(permit_d);
    assert_eq!(harness.mock.wake_calls.load(Ordering::Acquire), 3);
    assert!(!harness.model.sleep_status().is_sleeping);

    harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wake_on_request_respects_operator_pause_and_shutdown_during_inflight_wake() {
    use std::time::{Duration, Instant};

    let harness = ControlledWakeHarness::start(true).await;
    let req_body = r#"{"model":"test-model","messages":[]}"#;

    // Part A: Explicit operator pause during an in-flight auto-wake must NOT be overridden.
    let (sleep_code, _) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200);

    let initiator = harness
        .send_without_reading("POST", "/v1/chat/completions", req_body)
        .await;
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("initiator must enter wake_up()");

    {
        let mut accepting = harness.state.accepting.lock().unwrap();
        harness
            .state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = false;
    }
    drop(initiator);
    harness.release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while harness.model.sleep_status().is_sleeping && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!harness.model.sleep_status().is_sleeping);
    let (paused_code, paused_body) = harness
        .send("POST", "/v1/chat/completions", req_body)
        .await;
    assert_eq!(paused_code, 503, "{paused_body}");
    assert!(
        paused_body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("paused"),
        "{paused_body}"
    );

    // Part B: Explicit operator pause while auto-wake is queued on admin_lock must skip wake_up().
    *harness.state.accepting.lock().unwrap() = true;
    let (sleep_code, _) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200);
    let wake_calls_before = harness.mock.wake_calls.load(Ordering::Acquire);
    let admin_hold = harness.state.admin_lock.clone().lock_owned().await;
    let state_queued = harness.state.clone();
    let queued =
        tokio::spawn(async move { super::super::admit_generation_with_wake(&state_queued).await });
    tokio::time::sleep(Duration::from_millis(40)).await;
    {
        let mut accepting = harness.state.accepting.lock().unwrap();
        harness
            .state
            .sleep_paused_admission
            .store(false, Ordering::Release);
        *accepting = false;
    }
    drop(admin_hold);
    let queued_err = tokio::time::timeout(Duration::from_secs(2), queued)
        .await
        .expect("queued auto-wake must finish after admin_lock release")
        .unwrap()
        .expect_err("explicit operator pause before wake_up() must reject with 503");
    assert_eq!(queued_err.0, axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(queued_err.1.contains("paused"), "{queued_err:?}");
    assert_eq!(
        harness.mock.wake_calls.load(Ordering::Acquire),
        wake_calls_before,
        "operator pause while waiting on admin_lock must prevent native wake_up()"
    );

    // Part C: Re-arm sleep_paused_admission and verify shutdown unblocks waiters immediately.
    harness
        .state
        .sleep_paused_admission
        .store(true, Ordering::Release);

    let state_waiter = harness.state.clone();
    let waiter =
        tokio::spawn(async move { super::super::admit_generation_with_wake(&state_waiter).await });
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("waiter must enter wake_up()");

    let _ = harness.shutdown_tx.send(true);
    let err = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("shutdown must unblock waiter without waiting on blocked wake")
        .unwrap()
        .expect_err("waiter must return 503 on shutdown");
    assert_eq!(err.0, axum::http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(err.1.contains("unavailable"), "{err:?}");

    // Unblock the mock wake thread so worker thread joins cleanly.
    let _ = harness.release_tx.send(());
    harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manual_wake_up_client_disconnect_mid_wake_restores_admission() {
    use std::time::{Duration, Instant};

    let harness = ControlledWakeHarness::start(false).await;
    let req_body = r#"{"model":"test-model","messages":[]}"#;

    let (sleep_code, _) = harness.send("POST", "/v1/sleep", r#"{"level":1}"#).await;
    assert_eq!(sleep_code, 200);
    assert!(harness.model.sleep_status().is_sleeping);

    let wake_stream = harness.send_without_reading("POST", "/v1/wake_up", "{}").await;
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("POST /v1/wake_up must enter native wake_up()");

    drop(wake_stream);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        harness.state.admin_lock.try_lock().is_err(),
        "admin_lock must remain held while detached manual wake is still running"
    );

    harness.release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(3);
    while (harness.model.sleep_status().is_sleeping
        || harness.state.admin_lock.try_lock().is_err())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!harness.model.sleep_status().is_sleeping);

    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));
    let (next_code, next_body) = harness
        .send("POST", "/v1/chat/completions", req_body)
        .await;
    assert_eq!(
        next_code, 400,
        "subsequent request after mid-POST /v1/wake_up disconnect must pass admission into validation, got {next_code}: {next_body}"
    );
    let permit = super::super::admit_generation(&harness.state)
        .expect("admit_generation must grant an ingress permit after mid-POST /v1/wake_up disconnect");
    drop(permit);
    assert_eq!(harness.mock.wake_calls.load(Ordering::Acquire), 1);

    harness.shutdown().await;
}


#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sleep_handler_client_disconnect_mid_drain_and_mid_sleep_preserve_admission() {
    use std::time::{Duration, Instant};

    let harness = ControlledWakeHarness::start(true).await;
    let req_body = r#"{"model":"test-model","messages":[]}"#;

    // Part A: Client disconnects while POST /v1/sleep is waiting on ingress drain.
    // Admission must immediately roll back to accepting without wedging.
    let active_permit = harness.state.ingress_slots.clone().try_acquire_owned().unwrap();
    let drain_sleep_stream = harness
        .send_without_reading("POST", "/v1/sleep", r#"{"level":1,"timeout_seconds":30}"#)
        .await;
    let deadline = Instant::now() + Duration::from_secs(3);
    while *harness.state.accepting.lock().unwrap() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!*harness.state.accepting.lock().unwrap());
    assert!(harness.state.sleep_paused_admission.load(Ordering::Acquire));

    drop(drain_sleep_stream);
    let deadline = Instant::now() + Duration::from_secs(3);
    while (!*harness.state.accepting.lock().unwrap()
        || harness.state.admin_lock.try_lock().is_err())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));
    assert!(!harness.model.sleep_status().is_sleeping);
    assert_eq!(harness.mock.sleep_calls.load(Ordering::Acquire), 0);
    drop(active_permit);

    // Part B: Client disconnects mid-native-sleep while a --wake-on-request caller arrives.
    // Detached sleep_handler must keep admin_lock held until native sleep completes so the
    // arriving request queues cleanly and wakes the server afterwards without corrupting admission.
    let (sleep_entered_tx, sleep_entered_rx) = std::sync::mpsc::sync_channel(4);
    let (sleep_release_tx, sleep_release_rx) = std::sync::mpsc::sync_channel(4);
    *harness.mock.sleep_gate.lock().unwrap() = Some((sleep_entered_tx, sleep_release_rx));

    let sleep_stream = harness
        .send_without_reading("POST", "/v1/sleep", r#"{"level":1}"#)
        .await;
    sleep_entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("POST /v1/sleep must enter native sleep()");
    drop(sleep_stream);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        harness.state.admin_lock.try_lock().is_err(),
        "admin_lock must remain held while detached native sleep is in flight"
    );

    // Concurrent auto-wake arrival must wait behind the detached sleep instead of restoring early.
    let wake_state = harness.state.clone();
    let wake_waiter =
        tokio::spawn(async move { super::super::admit_generation_with_wake(&wake_state).await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !*harness.state.accepting.lock().unwrap(),
        "concurrent auto-wake must not reopen accepting while native sleep is in flight"
    );
    assert!(
        harness.state.sleep_paused_admission.load(Ordering::Acquire),
        "sleep_paused_admission must not be erased while native sleep is in flight"
    );
    assert_eq!(harness.mock.wake_calls.load(Ordering::Acquire), 0);

    // Finish native sleep -> queued auto-wake now enters native wake_up() and restores admission.
    sleep_release_tx.send(()).unwrap();
    harness
        .entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("queued auto-wake must enter native wake_up() after detached sleep finishes");
    harness.release_tx.send(()).unwrap();
    let permit = tokio::time::timeout(Duration::from_secs(3), wake_waiter)
        .await
        .expect("queued auto-wake must complete")
        .unwrap()
        .expect("queued auto-wake must obtain ingress permit");
    drop(permit);
    assert!(!harness.model.sleep_status().is_sleeping);
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));

    // Part C: Client disconnects mid-native-sleep and native sleep fails; detached task must
    // still restore sleep-paused admission so subsequent requests are not wedged with 503.
    *harness.mock.fail_next_sleep.lock().unwrap() = Some("simulated sleep failure".to_owned());
    let failing_sleep_stream = harness
        .send_without_reading("POST", "/v1/sleep", r#"{"level":1}"#)
        .await;
    sleep_entered_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("failing POST /v1/sleep must enter native sleep()");
    drop(failing_sleep_stream);
    tokio::time::sleep(Duration::from_millis(80)).await;
    sleep_release_tx.send(()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(3);
    while (!*harness.state.accepting.lock().unwrap()
        || harness.state.admin_lock.try_lock().is_err())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));
    assert!(!harness.model.sleep_status().is_sleeping);
    let (code, body) = harness
        .send("POST", "/v1/chat/completions", req_body)
        .await;
    assert_eq!(
        code, 400,
        "subsequent request after failed detached sleep must pass admission, got {code}: {body}"
    );

    *harness.mock.sleep_gate.lock().unwrap() = None;
    drop(sleep_release_tx);
    harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn restore_sleep_paused_admission_preserves_flag_while_sleep_transitioning() {
    let harness = ControlledWakeHarness::start(true).await;
    {
        let mut accepting = harness.state.accepting.lock().unwrap();
        *accepting = false;
        harness
            .state
            .sleep_paused_admission
            .store(true, Ordering::Release);
    }
    harness
        .model
        .sleep_transitioning
        .store(true, Ordering::Release);

    super::super::restore_sleep_paused_admission(&harness.state);
    assert!(
        !*harness.state.accepting.lock().unwrap(),
        "accepting must remain false while sleep_transitioning is true"
    );
    assert!(
        harness.state.sleep_paused_admission.load(Ordering::Acquire),
        "sleep_paused_admission must not be cleared while sleep_transitioning is true"
    );

    harness
        .model
        .sleep_transitioning
        .store(false, Ordering::Release);
    super::super::restore_sleep_paused_admission(&harness.state);
    assert!(*harness.state.accepting.lock().unwrap());
    assert!(!harness.state.sleep_paused_admission.load(Ordering::Acquire));

    harness.shutdown().await;
}

#[tokio::test]
async fn http_sampling_clamps_record_only_after_admission_and_once_per_request() {
    use super::super::http;
    use axum::{Extension, extract::State, http::StatusCode};

    let clamp_counts = |state: &Arc<super::super::HttpState>| -> Vec<u64> {
        let (model, _) = state.text_runtime().unwrap();
        let rendered = model.metrics().render();
        [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        ]
        .into_iter()
        .map(|name| {
            let prefix = format!(
                "flare_sampling_parameter_clamped_total{{parameter=\"{name}\"}} "
            );
            rendered
                .lines()
                .find_map(|line| line.strip_prefix(&prefix))
                .unwrap_or_else(|| panic!("missing metric {prefix} in:\n{rendered}"))
                .parse::<u64>()
                .unwrap()
        })
        .collect()
    };

    // 1. Post-preparation generate_for_output rejection (worker unavailable -> HTTP 503)
    // must NOT increment flare_sampling_parameter_clamped_total.
    {
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(Fixture::new(), sender, None, &[]);
        drop(receiver);
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let body = serde_json::json!({
            "model": "qwen-worker-phases",
            "prompt": "a",
            "max_tokens": 2,
            "stream": false,
            "temperature": 0.0,
            "top_k": 1,
        });
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let resp = http::generate(State(state.clone()), Extension(ingress), req).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(clamp_counts(&state), vec![0; 7]);
    }

    // 2. Post-preparation await_admission rejection (non-streaming capacity -> HTTP 503)
    // must NOT increment flare_sampling_parameter_clamped_total.
    {
        let (response, incoming, state) = http_generation_request_observed(
            "/v1/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "prompt": "a",
                "max_tokens": 2,
                "stream": false,
                "temperature": 0.0,
                "top_k": 1,
            }),
            &[],
        )
        .await;
        incoming[0].reject_admission(Error::admission(AdmissionError::Capacity, "full"));
        let resp = response.await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(clamp_counts(&state), vec![0; 7]);
    }

    // 3. Admitted multi-choice request (n = 2) records each clamped parameter ONCE,
    // and zero-limit completions (max_tokens: 0) leave counters unchanged.
    {
        let (response, incoming, state) = http_generation_request_observed(
            "/v1/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "prompt": "a",
                "max_tokens": 2,
                "n": 2,
                "stream": false,
                "temperature": 0.0,
                "top_k": 1,
            }),
            &[],
        )
        .await;
        for req in &incoming {
            req.notify_admission(Ok(()));
            req.observe_token(1, 0);
            req.emit_token(1);
            req.emit(GenerationEvent::Finished {
                prompt_tokens: req.prompt.tokens.len(),
                generated_tokens: 1,
                reused_prompt_tokens: 0,
                reason: "length",
                stop_sequence: None,
                termination: crate::output::Termination::OutputLimit,
            });
        }
        let resp = response.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(clamp_counts(&state), vec![1, 0, 1, 0, 0, 0, 0]);

        // Follow-up zero-limit completion on the same server leaves counters untouched.
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let zero_body = serde_json::json!({
            "model": "qwen-worker-phases",
            "prompt": "a",
            "max_tokens": 0,
            "stream": false,
            "temperature": 0.0,
            "top_k": 1,
        });
        let zero_req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(zero_body.to_string()))
            .unwrap();
        let zero_resp = http::generate(State(state.clone()), Extension(ingress), zero_req).await;
        assert_eq!(zero_resp.status(), StatusCode::OK);
        assert_eq!(clamp_counts(&state), vec![1, 0, 1, 0, 0, 0, 0]);
    }

    // 4. Streaming SSE (Completions and Chat) post-enqueue reject_admission must NOT
    // increment flare_sampling_parameter_clamped_total even though HTTP 200 headers
    // were sent before worker admission.
    for (path, body) in [
        (
            "/v1/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "prompt": "a",
                "max_tokens": 2,
                "stream": true,
                "temperature": 0.0,
                "top_k": 1,
            }),
        ),
        (
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "messages": [{"role": "user", "content": "a"}],
                "max_tokens": 2,
                "stream": true,
                "temperature": 0.0,
                "top_k": 1,
            }),
        ),
    ] {
        let (response, incoming, state) =
            http_generation_request_observed(path, body, &[]).await;
        let resp = tokio::time::timeout(std::time::Duration::from_secs(5), response)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(clamp_counts(&state), vec![0; 7]);
        incoming[0].reject_admission(Error::admission(AdmissionError::Capacity, "full"));
        let _ = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(clamp_counts(&state), vec![0; 7], "path={path}");
    }

    // 5. Streaming SSE pre-admission client disconnect leaves counters at zero.
    {
        let (response, _incoming, state) = http_generation_request_observed(
            "/v1/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "prompt": "a",
                "max_tokens": 2,
                "stream": true,
                "temperature": 0.0,
                "top_k": 1,
            }),
            &[],
        )
        .await;
        let resp = response.await.unwrap();
        drop(resp);
        assert_eq!(clamp_counts(&state), vec![0; 7]);
    }

    // 6. Admitted streaming SSE (multi-choice Completions n=2 and Chat) records
    // each clamped parameter ONCE upon admission.
    for (path, body) in [
        (
            "/v1/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "prompt": "a",
                "max_tokens": 2,
                "n": 2,
                "stream": true,
                "temperature": 0.0,
                "top_k": 1,
            }),
        ),
        (
            "/v1/chat/completions",
            serde_json::json!({
                "model": "qwen-worker-phases",
                "messages": [{"role": "user", "content": "a"}],
                "max_tokens": 2,
                "stream": true,
                "temperature": 0.0,
                "top_k": 1,
            }),
        ),
    ] {
        let (response, incoming, state) =
            http_generation_request_observed(path, body, &[]).await;
        let resp = response.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(clamp_counts(&state), vec![0; 7]);
        for req in &incoming {
            req.notify_admission(Ok(()));
            req.observe_token(1, 0);
            req.emit_token(1);
            req.emit(GenerationEvent::Finished {
                prompt_tokens: req.prompt.tokens.len(),
                generated_tokens: 1,
                reused_prompt_tokens: 0,
                reason: "length",
                stop_sequence: None,
                termination: crate::output::Termination::OutputLimit,
            });
        }
        let _ = axum::body::to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(clamp_counts(&state), vec![1, 0, 1, 0, 0, 0, 0], "path={path}");
    }
}

#[tokio::test]
async fn chat_multi_choice_http_buffered_streaming_observation_and_prompt_logprobs() {
    use axum::{Extension, extract::State};
    use serde_json::{Value, json};

    // 1. Buffered Chat n = 3 with seed advancement, token observation, and sibling reuse.
    let (response, incoming) = http_generation_request(
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 4,
            "n": 3,
            "seed": 42,
            "stream": false,
            "return_token_ids": true,
            "return_token_timestamps": true,
        }),
    )
    .await;
    assert_eq!(incoming.len(), 3);
    let prompt_tokens = incoming[0].prompt.tokens.clone();
    assert!(prompt_tokens.len() >= 2);
    for (i, item) in incoming.iter().enumerate() {
        assert_eq!(item.prompt.tokens, prompt_tokens);
        assert_eq!(item.prompt.sampling.seed, 42 + i as u64);
        assert!(!item.prompt.prompt_logprobs);
        item.notify_admission(Ok(()));
    }
    let choice_tokens = [[1u32, 2], [2, 3], [3, 1]];
    for (i, tokens) in choice_tokens.iter().enumerate() {
        // Choice 0 was cold (0 cached); siblings 1 and 2 reused all prompt tokens.
        let reused = if i == 0 { 0 } else { prompt_tokens.len() as u64 };
        for &tok in tokens {
            incoming[i].observe_token(tok, reused);
            incoming[i].emit_token(tok);
        }
        incoming[i].emit_finished(GenerationEvent::Finished {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: tokens.len() as u32,
            reused_prompt_tokens: reused,
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        });
    }
    drop(incoming);
    let response = response.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["prompt_token_ids"], json!(prompt_tokens));
    assert_eq!(body["reused_prompt_tokens"], 0);
    assert_eq!(body["performance"]["reused_prompt_tokens"], 0);
    assert!(body.get("timings").is_none());
    assert_eq!(body["usage"]["prompt_tokens"], prompt_tokens.len());
    assert_eq!(body["usage"]["completion_tokens"], 6);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let choices = body["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    for (i, (expected_text, expected_ids)) in
        [("bc", [1u32, 2]), ("cd", [2, 3]), ("db", [3, 1])].iter().enumerate()
    {
        assert_eq!(choices[i]["index"], i);
        assert_eq!(choices[i]["message"]["content"], *expected_text);
        assert_eq!(choices[i]["finish_reason"], "stop");
        assert_eq!(choices[i]["token_ids"], json!(expected_ids));
        assert_eq!(
            choices[i]["token_timestamps_ns"].as_array().unwrap().len(),
            expected_ids.len()
        );
    }

    // 2. Streaming Chat n = 2 with per-choice role headers, observed chunks, and continuous usage.
    let (response, incoming) = http_generation_request(
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 4,
            "n": 2,
            "stream": true,
            "return_token_ids": true,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }),
    )
    .await;
    assert_eq!(incoming.len(), 2);
    let response = response.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    for item in &incoming {
        item.notify_admission(Ok(()));
    }
    let prompt_len = incoming[0].prompt.tokens.len();
    incoming[0].observe_token(1, 0);
    incoming[0].emit_token(1);
    incoming[1].observe_token(2, prompt_len as u64);
    incoming[1].emit_token(2);
    incoming[0].emit_finished(GenerationEvent::Finished {
        prompt_tokens: prompt_len,
        generated_tokens: 1,
        reused_prompt_tokens: 0,
        reason: "stop",
        stop_sequence: None,
        termination: crate::output::Termination::Eos,
    });
    incoming[1].emit_finished(GenerationEvent::Finished {
        prompt_tokens: prompt_len,
        generated_tokens: 1,
        reused_prompt_tokens: prompt_len as u64,
        reason: "stop",
        stop_sequence: None,
        termination: crate::output::Termination::Eos,
    });
    drop(incoming);
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    let events: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events[0]["choices"][0]["index"], 0);
    assert_eq!(
        events[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    assert_eq!(events[0]["prompt_token_ids"], json!(prompt_tokens));
    let choice1_first_pos = events
        .iter()
        .position(|e| e["choices"].as_array().is_some_and(|c| !c.is_empty() && c[0]["index"] == 1))
        .expect("choice 1 must emit SSE chunks");
    assert_eq!(
        events[choice1_first_pos]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""}),
        "choice 1 must emit its role header before content or observed chunks"
    );
    let observed_by_choice: Vec<(u64, u64)> = events
        .iter()
        .filter_map(|e| {
            let c = e["choices"].as_array()?.first()?;
            let id = c.get("token_ids")?.as_array()?.first()?.as_u64()?;
            Some((c["index"].as_u64()?, id))
        })
        .collect();
    assert_eq!(observed_by_choice, vec![(0, 1), (1, 2)]);
    let finish_events: Vec<&Value> = events
        .iter()
        .filter(|e| {
            e["choices"]
                .as_array()
                .and_then(|c| c.first())
                .is_some_and(|c| c["finish_reason"].is_string())
        })
        .collect();
    assert_eq!(finish_events.len(), 2);
    assert!(
        finish_events[0].get("reused_prompt_tokens").is_none(),
        "intermediate choice finish must not attach terminal observation"
    );
    assert_eq!(finish_events[1]["reused_prompt_tokens"], 0);
    let usage_chunk = events.last().unwrap();
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], prompt_len);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 2);
    assert_eq!(usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // 3. Streaming Chat n = 2 pre-first-token failure emits no role chunks and cancels choice 1.
    let (response, incoming) = http_generation_request(
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 4,
            "n": 2,
            "stream": true,
        }),
    )
    .await;
    assert_eq!(incoming.len(), 2);
    let c1_cancelled = incoming[1].cancelled.clone();
    let response = response.await.unwrap();
    incoming[0].notify_admission(Ok(()));
    incoming[0].fail(Error::execution(ExecutionError::Worker, "prefill boom"));
    drop(incoming);
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("prefill boom"), "{text}");
    assert!(!text.contains(r#""role":"assistant""#), "{text}");
    assert!(!text.contains("[DONE]"), "{text}");
    assert!(c1_cancelled.load(Ordering::Acquire));

    // 4. Buffered Chat n = 2 with prompt_logprobs runs scoring only on choice 0.
    let mut scored_fixture = Fixture::new();
    let vocabulary = scored_fixture.frontend.tokenizer().get_vocab_size(true);
    scored_fixture.config.contract.vocabulary = vocabulary;
    scored_fixture.config.contract.input_vocabulary = vocabulary;
    scored_fixture.config.max_top_logprobs = crate::execution::MAX_TOP_LOGPROBS;
    let mut scored_graph = scored_fixture
        .config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == crate::model::contract::GraphOperation::Prefill)
        .unwrap()
        .clone();
    scored_graph.graph = "ScoredPrefill-1-1".into();
    scored_graph.kind = crate::model::contract::GraphOperation::ScoredPrefill;
    scored_graph
        .inputs
        .push(crate::model::contract::ValueBinding {
            buffer: "prompt_target_tokens".into(),
            source: crate::model::contract::ValueSource::PromptTargetToken,
            indexing: crate::model::contract::InputIndexing::PackedToken,
            value_offset: 0,
            padding: -1,
            tensor: String::new(),
            parameter: String::new(),
        });
    scored_graph.outputs = vec![
        crate::model::contract::OutputBinding {
            buffer: "completion_records".into(),
            kind: crate::model::contract::OutputKind::TextTokens,
            rate_hz: 0,
            default_variant: false,
        },
        crate::model::contract::OutputBinding {
            buffer: "completion_logprobs".into(),
            kind: crate::model::contract::OutputKind::Logprobs,
            rate_hz: 0,
            default_variant: false,
        },
        crate::model::contract::OutputBinding {
            buffer: "prompt_logprobs".into(),
            kind: crate::model::contract::OutputKind::PromptLogprobs,
            rate_hz: 0,
            default_variant: false,
        },
    ];
    scored_fixture.config.contract.graphs.push(scored_graph);
    let mut scored_manifest = crate::model::testing::manifest(&scored_fixture.config);
    let prompt_cap = scored_fixture.config.limits.prefill_chunk_size;
    let next_addr = scored_manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(8);
    let target_buf = scored_manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "prompt_target_tokens")
        .unwrap();
    target_buf.dtype = crate::execution::Dtype::Int32;
    target_buf.nbytes = prompt_cap * 4;
    for graph in &mut scored_manifest.graphs {
        if graph.kind == GraphKind::ScoredPrefill {
            graph.token_capacity = prompt_cap;
            if let Some(binding) = graph
                .input_bindings
                .iter_mut()
                .find(|b| b.buffer_name == "prompt_target_tokens")
            {
                binding.nbytes = prompt_cap * 4;
            }
        }
    }
    let prompt_fields = crate::execution::PROMPT_FIELDS;
    scored_manifest.buffers.push(crate::execution::BufferDescriptor {
        name: "prompt_logprobs".into(),
        address: next_addr,
        nbytes: 2 * prompt_cap * prompt_fields * 4,
        dtype: crate::execution::Dtype::Int32,
        shape: vec![2, prompt_cap, prompt_fields],
        strides: vec![prompt_cap * prompt_fields, prompt_fields, 1],
    });
    for (index, graph) in scored_manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    let (sender, receiver) = mpsc::sync_channel(4);
    let state = http_state_for_manifest(scored_fixture, Some(scored_manifest), sender, None, &[]);
    assert!(state.capabilities.prompt_logprobs);
    let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({
                "messages": [{"role": "user", "content": "ab"}],
                "max_tokens": 2,
                "n": 2,
                "prompt_logprobs": 1,
                "stream": false,
            })
            .to_string(),
        ))
        .unwrap();
    let response = tokio::spawn(super::super::http::generate(
        State(state.clone()),
        Extension(ingress),
        req,
    ));
    let incoming = tokio::task::spawn_blocking(move || {
        receiver
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap()
            .into_text()
    })
    .await
    .unwrap();
    assert_eq!(incoming.len(), 2);
    assert!(incoming[0].prompt.prompt_logprobs);
    assert!(
        !incoming[1].prompt.prompt_logprobs,
        "Chat siblings must omit prompt_logprobs so they reuse choice 0's scored checkpoint"
    );
    for (i, item) in incoming.iter().enumerate() {
        item.notify_admission(Ok(()));
        if i == 0 {
            item.emit(GenerationEvent::PromptLogprobs {
                start: 0,
                tokens: item.prompt.tokens.clone(),
                values: vec![None; item.prompt.tokens.len()],
            });
        }
        item.emit_token(1 + i as u32);
        item.emit_finished(GenerationEvent::Finished {
            prompt_tokens: item.prompt.tokens.len(),
            generated_tokens: 1,
            reused_prompt_tokens: if i == 0 { 0 } else { item.prompt.tokens.len() as u64 },
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        });
    }
    drop(incoming);
    let response = response.await.unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 65536).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["prompt_logprobs"].as_array().unwrap().len(),
        prompt_tokens.len()
    );
    assert_eq!(body["choices"].as_array().unwrap().len(), 2);
    assert_eq!(body["choices"][0]["message"]["content"], "b");
    assert_eq!(body["choices"][1]["message"]["content"], "c");
}

#[tokio::test]
async fn chat_multi_choice_parallel_tool_limit_isolates_per_choice() {
    use axum::{Extension, extract::State};
    use crate::model::contract::{ToolParser, ToolParserKind};
    use serde_json::{Value, json};

    for stream in [false, true] {
        let mut fixture = Fixture::reasoning();
        fixture.config.contract.frontend.tools = Some(ToolParser {
            kind: ToolParserKind::QwenCoder,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        let tok = |text: &str| fixture.frontend.tokenizer().token_to_id(text).unwrap();
        let c0_samples = [
            "</think>",
            "<tool_call>",
            "<function=lookup>",
            "<parameter=n>",
            "c",
            "</parameter>",
            "</function>",
            "</tool_call>",
            "<tool_call>",
            "<function=lookup>",
            "<parameter=n>",
            "d",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]
        .map(tok);
        let c1_samples = ["</think>", "b", "<eos>"].map(tok);
        let (sender, receiver) = mpsc::sync_channel(4);
        let state = http_state_for(fixture, sender, None, &[]);
        let body = json!({
            "messages": [{"role": "user", "content": "ab"}],
            "max_tokens": 64,
            "n": 2,
            "stream": stream,
            "add_generation_prompt": true,
            "parallel_tool_calls": false,
            "tools": [{"type": "function", "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"n": {"type": "string"}}}
            }}],
        });
        let ingress = Arc::new(state.ingress_slots.clone().acquire_owned().await.unwrap());
        let request = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let response = tokio::spawn(async move {
            let response = super::super::http::generate(
                State(state.clone()),
                Extension(ingress),
                request,
            )
            .await;
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap();
            (status, bytes)
        });
        let incoming = tokio::task::spawn_blocking(move || {
            receiver
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
                .into_text()
        })
        .await
        .unwrap();
        assert_eq!(incoming.len(), 2);
        let c0_cancel = incoming[0].cancelled.clone();
        let c1_cancel = incoming[1].cancelled.clone();
        let prompt_len = incoming[0].prompt.tokens.len();
        for item in &incoming {
            item.notify_admission(Ok(()));
        }
        for &t in &c0_samples {
            incoming[0].observe_token(t, 0);
            incoming[0].emit_token(t);
        }
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !c0_cancel.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(
            !c1_cancel.load(Ordering::Acquire),
            "choice 0's tool-call limit must not cancel sibling choice 1 (stream={stream})"
        );
        incoming[0].emit_finished(GenerationEvent::Finished {
            prompt_tokens: prompt_len,
            generated_tokens: c0_samples.len() as u32,
            reused_prompt_tokens: 0,
            reason: "cancelled",
            stop_sequence: None,
            termination: crate::output::Termination::Cancelled,
        });
        for &t in &c1_samples[..2] {
            incoming[1].emit_token(t);
        }
        incoming[1].emit_finished(GenerationEvent::Finished {
            prompt_tokens: prompt_len,
            generated_tokens: 3,
            reused_prompt_tokens: prompt_len as u64,
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        });
        drop(incoming);
        let (status, bytes) = response.await.unwrap();
        assert_eq!(status, axum::http::StatusCode::OK);
        if !stream {
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
            assert_eq!(
                body["choices"][0]["message"]["tool_calls"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(body["choices"][1]["finish_reason"], "stop");
            assert_eq!(body["choices"][1]["message"]["content"], "b");
        } else {
            let text = std::str::from_utf8(&bytes).unwrap();
            let chunks: Vec<Value> = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str::<Value>(data).unwrap())
                .collect();
            let c0_finish = chunks
                .iter()
                .filter_map(|c| c["choices"].as_array())
                .flatten()
                .find(|ch| ch["index"] == 0 && !ch["finish_reason"].is_null())
                .unwrap();
            assert_eq!(c0_finish["finish_reason"], "tool_calls");
            let c1_finish = chunks
                .iter()
                .filter_map(|c| c["choices"].as_array())
                .flatten()
                .find(|ch| ch["index"] == 1 && !ch["finish_reason"].is_null())
                .unwrap();
            assert_eq!(c1_finish["finish_reason"], "stop");
            let c1_content: String = chunks
                .iter()
                .filter_map(|c| c["choices"].as_array())
                .flatten()
                .filter(|ch| ch["index"] == 1)
                .filter_map(|ch| ch["delta"]["content"].as_str())
                .collect();
            assert_eq!(c1_content, "b");
        }
    }
}

#[test]
fn intra_batch_fanout_reuses_prompt_checkpoint_across_anchor_budget_and_failure_modes() {
    let run_until = |worker: &mut Worker<'_>,
                     seq: &mut u64,
                     max_steps: usize,
                     stop_when: &dyn Fn(&Worker<'_>) -> bool| {
        for _ in 0..max_steps {
            if stop_when(worker) {
                return;
            }
            let _ = worker.admit().unwrap();
            if stop_when(worker) {
                return;
            }
            let Some(step) = worker.plan().unwrap().0 else {
                panic!("worker stalled before reaching target state");
            };
            *seq += 1;
            worker.reserve_and_pack(&step, Fence(*seq)).unwrap();
            let emits = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                || (step.kind.is_prefill()
                    && step.lanes.iter().all(|lane| {
                        let live = worker.scheduler.request(lane.request).unwrap();
                        lane.start_position + lane.tokens as u64 == live.prompt_tokens as u64
                    }));
            let frame = completion(worker, &step, *seq, emits.then_some(1));
            worker.complete(step.kind, frame).unwrap();
            worker.publish().unwrap();
        }
        assert!(stop_when(worker), "exceeded step ceiling");
    };

    // 1. Cold prompt n = 3: only leader admits first; after leader runs Init -> Prefill -> Snapshot,
    //    both siblings admit directly into Restore with 100% prompt reuse (0 prefill tokens).
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![0u32; 24];
        let (c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 4);
        let (c2, _g2) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1, c2])).unwrap();

        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 1);
        assert_eq!(worker.pending.len(), 2);
        assert!(worker.pending.iter().all(|r| {
            matches!(r.blocked, Some(AdmissionBlock::GroupLeader(_)))
                && !r.blocked.unwrap().is_resource_pressure()
        }));

        let mut seq = 0u64;
        run_until(&mut worker, &mut seq, 16, &|w| {
            w.active.iter().flatten().count() == 3
        });
        assert!(worker.pending.is_empty());
        let reused: Vec<u64> = worker
            .active
            .iter()
            .flatten()
            .map(|a| w_reused(&worker, a.request))
            .collect();
        assert_eq!(reused.iter().filter(|&&r| r == 0).count(), 1);
        assert_eq!(reused.iter().filter(|&&r| r == 24).count(), 2);
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == 24 {
                assert_eq!(live.phase, RequestPhase::Restore);
            }
        }
    }

    // 2. Thinking-model prompt (preserve_message_anchor = true, interior boundary < prompt_tokens)
    //    on a cold server with checkpoint_extra_work_fraction = 0.0 and unmeasured Snapshot copy cost:
    //    leader still captures prompt_tokens Endpoint and sibling restores at 100%.
    {
        let fixture = Fixture::new();
        let manifest = crate::model::testing::manifest(&fixture.config);
        let mut scheduler = RequestScheduler::new(
            fixture.config.identity,
            fixture.config.limits,
            crate::model::scheduler_capabilities_with_manifest(&fixture.config, &manifest).unwrap(),
        )
        .unwrap();
        scheduler.graph_durations(&manifest.graphs).unwrap();
        scheduler
            .configure_policy(crate::scheduler::PolicyConfig {
                checkpoint_extra_work_fraction: 0.0,
                ..Default::default()
            })
            .unwrap();
        let (_admin_tx, admin_rx) = mpsc::channel();
        let (sender, receiver) = mpsc::channel();
        let mut worker = Worker::new(
            &fixture.config,
            &fixture.frontend,
            &fixture.stop,
            &fixture.metrics,
            scheduler,
            receiver,
            admin_rx,
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
            4,
        );
        worker.inputs = Some(crate::model::Inputs::new(&fixture.config, &manifest).unwrap());

        let prompt = vec![2u32; 24];
        let (mut c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (mut c1, _g1) = fixture.incoming(prompt.clone(), 4);
        c0.prompt.message_boundaries = vec![12];
        c0.prompt.preserve_message_anchor = true;
        c1.prompt.message_boundaries = vec![12];
        c1.prompt.preserve_message_anchor = true;
        sender.send(WorkerMessage::Text(vec![c0, c1])).unwrap();

        let mut seq = 0u64;
        run_until(&mut worker, &mut seq, 24, &|w| {
            w.active.iter().flatten().count() == 2
        });
        let sibling_reused = worker
            .active
            .iter()
            .flatten()
            .map(|a| w_reused(&worker, a.request))
            .max()
            .unwrap();
        assert_eq!(
            sibling_reused, 24,
            "fanout leader must capture prompt_tokens even with preserve_message_anchor, fraction=0, and unmeasured copy_ns"
        );
    }

    // 3. Warm GPU cache hit n = 3: all 3 choices admit in the very same admit() pass.
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![3u32; 20];
        let (warm, _gw) = fixture.incoming(prompt.clone(), 2);
        sender.send(WorkerMessage::Text(vec![warm])).unwrap();
        let mut seq = 0u64;
        run_until(&mut worker, &mut seq, 16, &|w| {
            w.active.iter().flatten().any(|a| {
                let live = w.scheduler.request(a.request).unwrap();
                live.consumed_tokens >= 20 && live.phase != RequestPhase::Snapshot
            })
        });
        let warm_handle = worker.active.iter().flatten().next().unwrap().request;
        worker.scheduler.cancel(warm_handle).unwrap();
        let _ = worker.clear_active_slot(warm_handle.slot as usize);

        let (c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 4);
        let (c2, _g2) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1, c2])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 3);
        assert!(worker.pending.is_empty());
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            assert_eq!(live.phase, RequestPhase::Restore);
            assert_eq!(live.reused_prompt_tokens(), 20);
        }
    }

    // 4. snapshots == 0: no fan-out serialization; all 3 choices admit immediately.
    {
        let mut fixture = Fixture::new();
        fixture.config.limits.snapshots = 0;
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![4u32; 20];
        let (c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 4);
        let (c2, _g2) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1, c2])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 3);
        assert!(worker.pending.is_empty());
    }

    // 5. max_active == 1: leader finishes and publishes prompt checkpoint; sibling then restores at 100%.
    {
        let mut fixture = Fixture::new();
        fixture.config.limits.max_active = 1;
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![5u32; 20];
        let (c0, _g0) = fixture.incoming(prompt.clone(), 1);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 2);
        sender.send(WorkerMessage::Text(vec![c0, c1])).unwrap();

        let mut seq = 0u64;
        run_until(&mut worker, &mut seq, 24, &|w| {
            w.pending.is_empty() && w.active.iter().flatten().count() == 1
        });
        let sibling = worker.active.iter().flatten().next().unwrap();
        let live = worker.scheduler.request(sibling.request).unwrap();
        assert_eq!(live.phase, RequestPhase::Restore);
        assert_eq!(live.reused_prompt_tokens(), 20);
    }

    // 6. Leader cancelled while active during prefill immediately releases siblings (no deadlock).
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![6u32; 20];
        let (c0, g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 1);
        assert_eq!(worker.pending.len(), 1);
        g0.cancelled.store(true, Ordering::Release);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(worker.pending.is_empty());
        assert_eq!(worker.active.iter().flatten().count(), 1);
    }

    // 7. snapshots == 1 with preserve_message_anchor == true: leader captures interior anchor,
    //    skips prompt-end capture without hanging, and follower restores from the anchor.
    {
        let mut fixture = Fixture::new();
        fixture.config.limits.snapshots = 1;
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![7u32; 24];
        let (mut c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (mut c1, _g1) = fixture.incoming(prompt.clone(), 4);
        c0.prompt.message_boundaries = vec![12];
        c0.prompt.preserve_message_anchor = true;
        c1.prompt.message_boundaries = vec![12];
        c1.prompt.preserve_message_anchor = true;
        sender.send(WorkerMessage::Text(vec![c0, c1])).unwrap();

        let mut seq = 0u64;
        run_until(&mut worker, &mut seq, 24, &|w| {
            w.active.iter().flatten().count() == 2
        });
        assert!(worker.pending.is_empty());
        let max_reused = worker
            .active
            .iter()
            .flatten()
            .map(|a| w_reused(&worker, a.request))
            .max()
            .unwrap();
        assert!(max_reused >= 12, "follower should reuse at least the interior anchor");
    }

    // 8. Individually cancelled follower while leader is still prefilling releases and is reaped
    //    immediately on admit(), while remaining uncancelled sibling stays blocked behind leader.
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![8u32; 24];
        let (c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, g1) = fixture.incoming(prompt.clone(), 4);
        let (c2, _g2) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1, c2])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 1);
        assert_eq!(worker.pending.len(), 2);

        g1.cancelled.store(true, Ordering::Release);
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(
            worker.active.iter().flatten().count(),
            1,
            "leader remains active during prefill"
        );
        assert_eq!(
            worker.pending.len(),
            1,
            "cancelled follower must be reaped immediately while uncancelled sibling stays blocked"
        );
        assert!(worker.pending[0].is_group_follower());
    }

    // 9. Leader entering park_with_tokens_and_mask clears fanout_leader and releases waiting
    //    followers without requiring a prompt-end capture on the extended continuation prompt.
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let prompt = vec![9u32; 20];
        let (c0, _g0) = fixture.incoming(prompt.clone(), 4);
        let (c1, _g1) = fixture.incoming(prompt.clone(), 4);
        sender.send(WorkerMessage::Text(vec![c0, c1])).unwrap();
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert_eq!(worker.active.iter().flatten().count(), 1);
        assert_eq!(worker.pending.len(), 1);
        let leader_slot = worker
            .active
            .iter()
            .position(Option::is_some)
            .unwrap();
        let mut extended = prompt.clone();
        extended.push(1);
        worker
            .park_with_tokens_and_mask(leader_slot, extended, 1, 3, false, None)
            .unwrap();
        assert_eq!(worker.parked.len(), 1);
        assert!(
            worker.parked[0].0.fanout_leader.is_none(),
            "extended-token parking must clear fanout_leader"
        );
        assert_eq!(worker.admit().unwrap(), ControlFlow::Continue(true));
        assert!(worker.pending.is_empty());
        assert_eq!(worker.active.iter().flatten().count(), 2);
    }

    // 10. Hash-indexed fan-out grouping separates distinct prompts and distinct core_parameters,
    //     while matching identical prompts with canonical -0.0 == +0.0 core_parameters.
    {
        let fixture = Fixture::new();
        let (sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        let p_a = vec![1u32; 16];
        let mut p_b = vec![1u32; 16];
        p_b[15] = 2;
        let (mut a0, _ga0) = fixture.incoming(p_a.clone(), 2);
        let (mut a1, _ga1) = fixture.incoming(p_a.clone(), 2);
        let (mut a_diff_param, _gap) = fixture.incoming(p_a.clone(), 2);
        let (b0, _gb0) = fixture.incoming(p_b, 2);
        a0.prompt.core_parameters.insert("scale".into(), 0.0f32);
        a1.prompt.core_parameters.insert("scale".into(), -0.0f32);
        a_diff_param
            .prompt
            .core_parameters
            .insert("scale".into(), 1.0f32);
        let mut batch = vec![a0, a1, a_diff_param, b0];
        worker.group_fanout_batch(&mut batch);
        assert!(batch[0].fanout_leader.is_some());
        assert!(batch[1].is_group_follower());
        assert!(batch[2].fanout_leader.is_none() && !batch[2].is_group_follower());
        assert!(batch[3].fanout_leader.is_none() && !batch[3].is_group_follower());
        drop(sender);
    }
}

#[test]
fn prepare_request_rejects_multi_choice_chat() {
    use serde_json::json;

    let mut fixture = Fixture::new();
    let vocabulary = fixture.frontend.tokenizer().get_vocab_size(true);
    fixture.config.contract.vocabulary = vocabulary;
    fixture.config.contract.input_vocabulary = vocabulary;
    let grammar = crate::grammar::GrammarCompiler::new(
        fixture.frontend.tokenizer(),
        vocabulary,
        &fixture.config.eos_token_ids,
        &[],
    )
    .unwrap();
    let body = json!({
        "model": fixture.config.model_id,
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 4,
        "n": 2,
    });
    let err = crate::server::prepare_request(
        &fixture.frontend,
        None,
        &grammar,
        &fixture.config,
        body,
    )
    .err()
    .expect("prepare_request must reject n > 1 instead of silently ignoring extra choices");
    assert!(
        err.to_string().contains("n must be 1"),
        "unexpected error: {err}"
    );
    let single = json!({
        "model": fixture.config.model_id,
        "messages": [{"role": "user", "content": "ab"}],
        "max_tokens": 4,
        "n": 1,
    });
    assert!(
        crate::server::prepare_request(
            &fixture.frontend,
            None,
            &grammar,
            &fixture.config,
            single,
        )
        .is_ok()
    );
}

fn w_reused(worker: &Worker<'_>, handle: RequestHandle) -> u64 {
    worker.scheduler.request(handle).unwrap().reused_prompt_tokens()
}

#[test]
fn cache_salt_isolates_fanout_gpu_and_host_store_prefix_reuse() {
    use crate::server::protocol::{Protocol, decode};
    use serde_json::json;

    // 1. Protocol decode parses cache_salt across all four generation protocols,
    //    normalizing "" and null to None and rejecting non-string values.
    let cases = [
        (Protocol::Completions, json!({"prompt": "ab", "max_tokens": 2})),
        (Protocol::Chat, json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 2})),
        (Protocol::Messages, json!({"messages": [{"role": "user", "content": "ab"}], "max_tokens": 2})),
        (Protocol::Responses, json!({"input": "ab", "max_output_tokens": 2})),
    ];
    for (protocol, base) in cases {
        let mut with_salt = base.clone();
        with_salt["cache_salt"] = json!("cold-run-1");
        let decoded = decode(protocol, with_salt, false).unwrap();
        assert_eq!(
            decoded.request.options.cache_salt.as_deref(),
            Some("cold-run-1"),
            "{protocol:?}"
        );

        for absent in [json!(""), json!(null)] {
            let mut body = base.clone();
            body["cache_salt"] = absent;
            let decoded = decode(protocol, body, false).unwrap();
            assert_eq!(decoded.request.options.cache_salt, None, "{protocol:?}");
        }

        let mut bad = base.clone();
        bad["cache_salt"] = json!(42);
        assert!(decode(protocol, bad, false).is_err(), "{protocol:?}");
    }

    // 2. group_fanout_batch separates identical prompts with distinct cache_salt values
    //    while matching identical salts and normalizing Some("") to None.
    let mut fixture = Fixture::new();
    fixture.config.limits.pages = 16;
    fixture.config.limits.snapshots = 4;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    let tokens = vec![1u32; 32];
    let (mut s_a1, _g1) = fixture.incoming(tokens.clone(), 2);
    let (mut s_a2, _g2) = fixture.incoming(tokens.clone(), 2);
    let (mut s_b, _g3) = fixture.incoming(tokens.clone(), 2);
    let (mut s_none, _g4) = fixture.incoming(tokens.clone(), 2);
    let (mut s_empty, _g5) = fixture.incoming(tokens.clone(), 2);
    s_a1.prompt.cache_salt = Some("salt-a".into());
    s_a2.prompt.cache_salt = Some("salt-a".into());
    s_b.prompt.cache_salt = Some("salt-b".into());
    s_none.prompt.cache_salt = None;
    s_empty.prompt.cache_salt = Some(String::new());
    let mut batch = vec![s_a1, s_a2, s_b, s_none, s_empty];
    worker.group_fanout_batch(&mut batch);
    assert!(batch[0].fanout_leader.is_some());
    assert!(batch[1].is_group_follower());
    assert!(batch[2].fanout_leader.is_none() && !batch[2].is_group_follower());
    assert!(batch[3].fanout_leader.is_some());
    assert!(batch[4].is_group_follower());

    // 3. GPU prefix cache reuse matches same salt and misses different or absent salt.
    let page_tokens = fixture.config.contract.cache.page_tokens as usize;
    let spec_publish = RequestSpec {
        prompt: vec![1u32; page_tokens],
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: 1,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    let h1 = admit_with_checkpoint_accounting(
        &mut worker.scheduler,
        spec_publish,
        &Default::default(),
        Some("salt-a"),
        None,
    )
    .unwrap();
    assert_eq!(w_reused(&worker, h1), 0);
    let init = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&init, Fence(1)).unwrap();
    worker
        .scheduler
        .complete(
            Fence(1),
            &completion(&worker, &init, 1, None).records,
            Default::default(),
        )
        .unwrap();
    let prefill = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&prefill, Fence(2)).unwrap();
    for out in worker
        .scheduler
        .complete(
            Fence(2),
            &completion(&worker, &prefill, 2, Some(2)).records,
            Default::default(),
        )
        .unwrap()
    {
        worker.scheduler.published_output(out.request, Fence(2)).unwrap();
    }
    let snap = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&snap, Fence(3)).unwrap();
    worker
        .scheduler
        .complete(
            Fence(3),
            &completion(&worker, &snap, 3, None).records,
            Default::default(),
        )
        .unwrap();
    assert!(worker.scheduler.finish(h1).unwrap().is_some());

    let probe = RequestSpec {
        prompt: vec![1u32; page_tokens + 1],
        message_boundaries: vec![],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    let plan_same = worker
        .scheduler
        .plan_admission_with_core_parameters_and_salt(&probe, &Default::default(), Some("salt-a"))
        .unwrap();
    assert_eq!(plan_same.resident_tokens(), page_tokens as u64);
    let plan_other = worker
        .scheduler
        .plan_admission_with_core_parameters_and_salt(&probe, &Default::default(), Some("salt-b"))
        .unwrap();
    assert_eq!(plan_other.resident_tokens(), 0);
    let plan_unsalted = worker
        .scheduler
        .plan_admission_with_core_parameters_and_salt(&probe, &Default::default(), None)
        .unwrap();
    assert_eq!(plan_unsalted.resident_tokens(), 0);

    // 4. MemoryStore host-store publication and lookup stay isolated per cache_salt.
    let store_fixture = Fixture::new();
    let (store_tx, store_rx) = mpsc::channel();
    let mut store_worker = prompt_capture_worker(&store_fixture, store_rx);
    store_worker.attach_store(Some(Box::new(two_prompt_store(
        store_fixture.config.identity,
    ))));
    let (mut salted_in, _salted_gen) = store_fixture.incoming(vec![7u32; 64], 2);
    salted_in.prompt.cache_salt = Some("tenant-a".into());
    store_tx.send(WorkerMessage::Text(vec![salted_in])).unwrap();
    assert_eq!(store_worker.admit().unwrap(), ControlFlow::Continue(true));
    advance(&mut store_worker, GraphKind::Init, 1, None);
    advance(&mut store_worker, GraphKind::Prefill, 2, Some(1));
    advance(&mut store_worker, GraphKind::Snapshot, 3, None);
    assert!(store_worker.service_store().unwrap());
    assert!(store_worker.service_store().unwrap());

    let lookup_hit = |worker: &mut Worker<'_>, salt: Option<&str>| {
        let mut history = crate::cache::PrefixHistory::with_core_parameters_and_salt(
            store_fixture.config.identity,
            [],
            salt,
        );
        history.append(&[7u32; 64], &[]).unwrap();
        worker
            .store
            .as_mut()
            .unwrap()
            .lookup(&history, 0, 65)
            .is_some_and(|hit| Some(hit.key) == history.key_at(64))
    };
    assert!(lookup_hit(&mut store_worker, Some("tenant-a")));
    assert!(!lookup_hit(&mut store_worker, Some("tenant-b")));
    assert!(!lookup_hit(&mut store_worker, None));
}

#[test]
fn async_kv_migration_promotes_and_proactively_demotes_under_continuous_active_load() {
    use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
    use crate::offload::OffloadPriority;

    struct AsyncKvExecutor {
        manifest: ExecutionManifest,
        outstanding_frames: usize,
        started: Vec<(Vec<(crate::cache::PageId, crate::cache::PageId)>, OffloadPriority, Fence)>,
        pending: bool,
        ready: bool,
    }

    impl RuntimeExecutor for AsyncKvExecutor {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
            true
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(100))
        }
        fn submit_step(
            &mut self,
            _graph: usize,
            _uploads: &[crate::execution::Upload<'_>],
            _empty: bool,
            _feedback: bool,
        ) -> Result<Option<Fence>> {
            Ok(Some(Fence(100)))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            Ok(None)
        }
        fn park(&self) -> bool {
            false
        }
        fn outstanding(&self) -> usize {
            self.outstanding_frames
        }
        fn has_copy_gate(&self) -> bool {
            true
        }
        fn set_offload_background_urgent(&self, _urgent: bool) {}
        fn supports_kv_page_migration(&self) -> bool {
            true
        }
        fn start_kv_migration(
            &mut self,
            pairs: &[(crate::cache::PageId, crate::cache::PageId)],
            priority: OffloadPriority,
            required_fence: Fence,
        ) -> Result<KvMigrationStart> {
            assert!(!self.pending, "overlapping migration submitted");
            self.started.push((pairs.to_vec(), priority, required_fence));
            self.pending = true;
            self.ready = false;
            Ok(KvMigrationStart::Pending)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
            if self.pending && self.ready {
                self.pending = false;
                return Ok(Some(KvMigrationOutcome::ok()));
            }
            Ok(None)
        }
        fn close(&mut self) -> Shutdown {
            Shutdown { drained: true, error: None }
        }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 512;
    let (_sender, receiver) = mpsc::channel();
    let mut worker = fixture.worker(receiver);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    // 16 total pages: [0..4) device VRAM, [4..16) host VMM.
    worker.scheduler.set_device_pages(4);

    // Publish cold session A (64 tokens = 1 page) and demote it to host VMM.
    let mut fence = 1u64;
    let mut publish_req = |worker: &mut Worker<'_>, tok: u32, len: usize| -> crate::cache::CheckpointId {
        let h = worker
            .scheduler
            .admit(RequestSpec {
                prompt: vec![tok; len],
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 1,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let init = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&init, Fence(fence)).unwrap();
        worker
            .scheduler
            .complete(Fence(fence), &completion(worker, &init, fence, None).records, Default::default())
            .unwrap();
        fence += 1;
        let prefill = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&prefill, Fence(fence)).unwrap();
        for out in worker
            .scheduler
            .complete(
                Fence(fence),
                &completion(worker, &prefill, fence, Some(2)).records,
                Default::default(),
            )
            .unwrap()
        {
            worker.scheduler.published_output(out.request, Fence(fence)).unwrap();
        }
        fence += 1;
        let snap = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&snap, Fence(fence)).unwrap();
        worker
            .scheduler
            .complete(Fence(fence), &completion(worker, &snap, fence, None).records, Default::default())
            .unwrap();
        fence += 1;
        worker.scheduler.finish(h).unwrap().unwrap()
    };

    let cp_a = publish_req(&mut worker, 1, 64);
    let demote_a = worker.scheduler.begin_device_demotion(1).unwrap().unwrap();
    assert_eq!(demote_a.checkpoint, cp_a);
    worker.scheduler.commit_device_demotion(demote_a).unwrap();
    assert_eq!(worker.scheduler.free_device_page_count(), 4);

    // Publish 3 cold single-page sessions in VRAM (`free_device == 1`) and admit an active
    // decoding request C taking the last device page (`free_device == 0` -> below 10% watermark)
    // with 2 GPU frames simulated in flight (`outstanding_frames == 2`).
    let cp_b1 = publish_req(&mut worker, 7, 64);
    let cp_b2 = publish_req(&mut worker, 8, 64);
    let cp_b3 = publish_req(&mut worker, 11, 64);
    assert_eq!(worker.scheduler.free_device_page_count(), 1);
    let active_c = worker
        .scheduler
        .admit(RequestSpec {
            prompt: vec![9; 64],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    assert_eq!(worker.scheduler.free_device_page_count(), 0);

    let mut exec = AsyncKvExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
        outstanding_frames: 2,
        started: Vec::new(),
        pending: false,
        ready: false,
    };

    // 0. Below the watermark with free host pages but every device checkpoint pinned, an
    //    attempt finds no batch. While frames are in flight and the worker makes no progress,
    //    later attempts skip the prefix-tree scan even once the pins drop; the next progressing
    //    loop iteration clears the exhaustion and demotion starts.
    for cp in [cp_b1, cp_b2, cp_b3] {
        worker.scheduler.pin_checkpoint(cp).unwrap();
    }
    assert!(!worker.maybe_start_proactive_demotion(&mut exec).unwrap());
    for cp in [cp_b1, cp_b2, cp_b3] {
        worker.scheduler.unpin_checkpoint(cp).unwrap();
    }
    assert!(
        !worker.maybe_start_proactive_demotion(&mut exec).unwrap() && exec.started.is_empty(),
        "proactive demotion rescanned the prefix tree without worker progress"
    );
    worker.proactive_demotion_exhausted = false;

    // 1. Proactive background demotion runs at OffloadPriority::Background EVEN WHILE active_c
    //    is decoding and 2 frames are outstanding (`outstanding() == 2`).
    assert!(worker.maybe_start_proactive_demotion(&mut exec).unwrap());
    assert_eq!(exec.started.len(), 1);
    assert_eq!(exec.started[0].1, OffloadPriority::Background);
    assert!(exec.started[0].0.iter().all(|&(src, dst)| src.0 < 4 && dst.0 >= 4));
    assert!(worker.kv_migration.is_some());
    assert!(!worker.poll_kv_migration(&mut exec).unwrap());

    // Complete background demotion event -> frees 1 device VRAM page with zero decode drain.
    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert!(worker.kv_migration.is_none());
    assert_eq!(worker.scheduler.free_device_page_count(), 1);

    // 2. Returning multi-turn hit on session A needs 2 device pages (1 promoted + 1 tail).
    //    First admit_waiting starts non-blocking Urgent demotion (freeing page 2) while
    //    active_c + 2 frames remain in flight.
    let (incoming_a, _gen_a) = fixture.incoming(vec![1; 65], 16);
    worker.pending.push_back(incoming_a);

    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(worker.pending[0].blocked, Some(AdmissionBlock::KvMigration)));
    let urgent_demote = exec.started.last().unwrap();
    assert_eq!(urgent_demote.1, OffloadPriority::Urgent);
    assert!(urgent_demote.0.iter().all(|&(src, dst)| src.0 < 4 && dst.0 >= 4));

    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert_eq!(worker.scheduler.free_device_page_count(), 2);

    // 3. Second admit_waiting starts non-blocking Urgent promotion of cp_a from host -> device.
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(worker.pending[0].blocked, Some(AdmissionBlock::KvMigration)));
    let urgent_promote = exec.started.last().unwrap();
    assert_eq!(urgent_promote.1, OffloadPriority::Urgent);
    assert!(urgent_promote.0.iter().all(|&(src, dst)| src.0 >= 4 && dst.0 < 4));

    // Completing the async promotion unblocks incoming_a and admits it on promoted VRAM pages.
    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert!(worker.pending[0].blocked.is_none());
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert!(worker.pending.is_empty());
    assert_eq!(worker.scheduler.active_request_count(), 2);
    let promoted_handle = worker
        .active
        .iter()
        .flatten()
        .map(|a| a.request)
        .find(|&h| h != active_c)
        .expect("returning session A must be admitted");
    let promoted_req = worker.scheduler.request(promoted_handle).unwrap();
    assert_eq!(promoted_req.reused_prompt_tokens(), 64);
    assert!(
        promoted_req.pages().all(|p| p.0 < 4),
        "returning session A must bind promoted VRAM pages under continuous active load"
    );
    worker.scheduler.cancel(promoted_handle).unwrap();
    worker.scheduler.cancel(active_c).unwrap();
}


#[test]
fn prefix_promotion_keeps_full_generation_writable_under_shared_host_kv() {
    use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
    use crate::offload::OffloadPriority;

    struct RecordingMigrationExecutor {
        manifest: ExecutionManifest,
        started: Vec<Vec<(crate::cache::PageId, crate::cache::PageId)>>,
    }
    impl RuntimeExecutor for RecordingMigrationExecutor {
        fn manifest(&self) -> &ExecutionManifest { &self.manifest }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool { true }
        fn next_fence(&self) -> Result<Fence> { Ok(Fence(100)) }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(Some(Fence(100)))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> { Ok(None) }
        fn park(&self) -> bool { false }
        fn outstanding(&self) -> usize { 0 }
        fn has_copy_gate(&self) -> bool { true }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn supports_kv_page_migration(&self) -> bool { true }
        fn start_kv_migration(
            &mut self,
            pairs: &[(crate::cache::PageId, crate::cache::PageId)],
            _: OffloadPriority,
            _: Fence,
        ) -> Result<KvMigrationStart> {
            self.started.push(pairs.to_vec());
            Ok(KvMigrationStart::Pending)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> { Ok(None) }
        fn close(&mut self) -> Shutdown { Shutdown { drained: true, error: None } }
    }

    // 16 pages with device pages [0..4). A one-page prefix sits in the host tier, and a
    // returning growable request (65 prompt tokens, 192 new tokens) needs every device page
    // for its full generation (257 tokens span 5 pages, one of them the cached prefix).
    let promotions = |shared_host_kv: bool| {
        let mut fixture = Fixture::new();
        fixture.config.limits.max_sequence_tokens = 512;
        let (_sender, receiver) = mpsc::channel();
        let mut worker = fixture.worker(receiver);
        worker.scheduler.set_device_pages(4);
        worker.scheduler.set_shared_host_kv(shared_host_kv);
        let h = worker
            .scheduler
            .admit(RequestSpec {
                prompt: vec![1; 64],
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 1,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let init = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&init, Fence(1)).unwrap();
        worker
            .scheduler
            .complete(Fence(1), &completion(&worker, &init, 1, None).records, Default::default())
            .unwrap();
        let prefill = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&prefill, Fence(2)).unwrap();
        for out in worker
            .scheduler
            .complete(Fence(2), &completion(&worker, &prefill, 2, Some(2)).records, Default::default())
            .unwrap()
        {
            worker.scheduler.published_output(out.request, Fence(2)).unwrap();
        }
        let snap = worker.scheduler.plan().unwrap();
        worker.scheduler.commit(&snap, Fence(3)).unwrap();
        worker
            .scheduler
            .complete(Fence(3), &completion(&worker, &snap, 3, None).records, Default::default())
            .unwrap();
        worker.scheduler.finish(h).unwrap().unwrap();
        let demote = worker.scheduler.begin_device_demotion(1).unwrap().unwrap();
        worker.scheduler.commit_device_demotion(demote).unwrap();
        assert_eq!(worker.scheduler.free_device_page_count(), 4);

        let mut exec = RecordingMigrationExecutor {
            manifest: crate::model::testing::manifest(&fixture.config),
            started: Vec::new(),
        };
        let (incoming, _generation) = fixture.incoming(vec![1; 65], 192);
        worker.pending.push_back(incoming);
        worker.admit_waiting(Some(&mut exec)).unwrap();
        let started = exec.started.len();
        if started == 0 {
            // Without promotion the request is admitted against the host-resident prefix.
            assert!(worker.pending.is_empty());
            let request = worker.active.iter().flatten().next().unwrap().request;
            let live = worker.scheduler.request(request).unwrap();
            assert_eq!(live.reused_prompt_tokens(), 64);
            assert!(live.pages().take(1).all(|p| p.0 >= 4));
        } else {
            assert!(exec.started[0].iter().all(|&(src, dst)| src.0 >= 4 && dst.0 < 4));
        }
        started
    };

    // Host pages are writable, so promotion only has to leave the initial reservation free.
    assert_eq!(promotions(false), 1);
    // Writable pages are restricted to device VRAM: promoting the prefix would leave fewer
    // writable pages than the requested generation needs, so the prefix stays in host memory.
    assert_eq!(promotions(true), 0);
}

#[test]
fn worker_poll_kv_migration_transport_err_cleans_up_in_flight_state_and_pins() {
    use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
    use crate::offload::OffloadPriority;
    struct FailingMigrationExecutor {
        manifest: ExecutionManifest,
    }
    impl RuntimeExecutor for FailingMigrationExecutor {
        fn manifest(&self) -> &ExecutionManifest { &self.manifest }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool { true }
        fn next_fence(&self) -> Result<Fence> { Ok(Fence(100)) }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> { Ok(None) }
        fn park(&self) -> bool { false }
        fn outstanding(&self) -> usize { 0 }
        fn has_copy_gate(&self) -> bool { false }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn supports_kv_page_migration(&self) -> bool { true }
        fn start_kv_migration(
            &mut self,
            _: &[(crate::cache::PageId, crate::cache::PageId)],
            _: OffloadPriority,
            _: Fence,
        ) -> Result<KvMigrationStart> {
            Ok(KvMigrationStart::Pending)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
            Err(crate::Error::execution(
                crate::ExecutionError::Worker,
                "injected migration transport deadline error",
            ))
        }
        fn close(&mut self) -> Shutdown { Shutdown { drained: true, error: None } }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 512;
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    worker.scheduler.set_device_pages(4);
    let mut exec = FailingMigrationExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
    };

    // Publish 1 idle checkpoint on device page 0.
    let h = worker
        .scheduler
        .admit(RequestSpec {
            prompt: vec![11; 64],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let init = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&init, Fence(1)).unwrap();
    worker
        .scheduler
        .complete(Fence(1), &completion(&worker, &init, 1, None).records, Default::default())
        .unwrap();
    let pf = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&pf, Fence(2)).unwrap();
    for out in worker
        .scheduler
        .complete(Fence(2), &completion(&worker, &pf, 2, Some(7)).records, Default::default())
        .unwrap()
    {
        worker.scheduler.published_output(out.request, Fence(2)).unwrap();
    }
    let snap = worker.scheduler.plan().unwrap();
    worker.scheduler.commit(&snap, Fence(3)).unwrap();
    worker
        .scheduler
        .complete(Fence(3), &completion(&worker, &snap, 3, None).records, Default::default())
        .unwrap();
    let cp = worker.scheduler.finish(h).unwrap().unwrap();

    // Start an async demotion batch (pinning `cp` and reserving a host destination).
    let batch = worker
        .scheduler
        .begin_device_demotion_batch_excluding(1, None)
        .unwrap()
        .unwrap();
    assert_eq!(worker.scheduler.cache().checkpoint(cp).unwrap().pin_count(), 1);
    worker.kv_migration = Some(InFlightKvMigration::Demotion {
        batch,
        priority: OffloadPriority::Urgent,
    });
    let (mut blocked_inc, _g2) = fixture.incoming(vec![22; 64], 1);
    blocked_inc.blocked = Some(AdmissionBlock::KvMigration);
    worker.pending.push_back(blocked_inc);

    // Transport error during poll_kv_migration must clean up `kv_migration`, clear
    // `AdmissionBlock::KvMigration`, and unpin `cp` (without returning unconfirmed dst).
    assert!(worker.poll_kv_migration(&mut exec).is_err());
    assert!(worker.kv_migration.is_none());
    assert!(worker.pending[0].blocked.is_none());
    assert_eq!(worker.scheduler.cache().checkpoint(cp).unwrap().pin_count(), 0);
}

#[test]
fn concurrent_sibling_prefix_hit_defers_during_shared_ancestor_promotion() {
    use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
    use crate::offload::OffloadPriority;
    struct ManualMigrationExecutor {
        manifest: ExecutionManifest,
        pending: bool,
        ready: bool,
    }
    impl RuntimeExecutor for ManualMigrationExecutor {
        fn manifest(&self) -> &ExecutionManifest { &self.manifest }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool { true }
        fn next_fence(&self) -> Result<Fence> { Ok(Fence(100)) }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> { Ok(None) }
        fn park(&self) -> bool { false }
        fn outstanding(&self) -> usize { 0 }
        fn has_copy_gate(&self) -> bool { false }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn supports_kv_page_migration(&self) -> bool { true }
        fn start_kv_migration(
            &mut self,
            _: &[(crate::cache::PageId, crate::cache::PageId)],
            _: OffloadPriority,
            _: Fence,
        ) -> Result<KvMigrationStart> {
            self.pending = true;
            self.ready = false;
            Ok(KvMigrationStart::Pending)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
            if self.pending && self.ready {
                self.pending = false;
                Ok(Some(KvMigrationOutcome::ok()))
            } else {
                Ok(None)
            }
        }
        fn close(&mut self) -> Shutdown { Shutdown { drained: true, error: None } }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 512;
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    worker.scheduler.set_device_pages(4);
    let mut exec = ManualMigrationExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
        pending: false,
        ready: false,
    };

    // Build shared root prefix checkpoint C_root (64 tokens, 1 page) and two sibling leaves:
    // C_a ([1; 64] + [2; 64]) and C_b ([1; 64] + [3; 64]).
    let mut next_fence = 1u64;
    let mut publish_prompt = |worker: &mut Worker<'_>, tokens: Vec<u32>| -> crate::cache::CheckpointId {
        let total = tokens.len() as u64;
        let h = worker
            .scheduler
            .admit(RequestSpec {
                prompt: tokens,
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 1,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        while let Some(plan) = worker.scheduler.plan() {
            let f = Fence(next_fence);
            next_fence += 1;
            worker.scheduler.commit(&plan, f).unwrap();
            match plan.kind {
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot => {
                    let recs = completion(worker, &plan, f.0, None).records;
                    worker.scheduler.complete(f, &recs, Default::default()).unwrap();
                }
                GraphKind::Prefill => {
                    let lane = &plan.lanes[0];
                    let end = lane.start_position + lane.tokens as u64;
                    let tok = (end == total).then_some(9);
                    let recs = completion(worker, &plan, f.0, tok).records;
                    for out in worker.scheduler.complete(f, &recs, Default::default()).unwrap() {
                        worker.scheduler.published_output(out.request, f).unwrap();
                    }
                }
                other => panic!("unexpected graph kind {other:?}"),
            }
        }
        worker.scheduler.finish(h).unwrap().unwrap()
    };

    let cp_root = publish_prompt(&mut worker, vec![1; 64]);
    let mut p_a = vec![1; 64];
    p_a.extend(vec![2; 64]);
    let cp_a = publish_prompt(&mut worker, p_a.clone());
    let mut p_b = vec![1; 64];
    p_b.extend(vec![3; 64]);
    let cp_b = publish_prompt(&mut worker, p_b.clone());
    assert!(worker.scheduler.checkpoint_has_ancestor(cp_a, cp_root));
    assert!(worker.scheduler.checkpoint_has_ancestor(cp_b, cp_root));

    // Demote all 3 idle checkpoints (leaves first, then shared ancestor C_root) onto host tier
    // so both siblings share a host-resident ancestor C_root.
    let demote_batch = worker
        .scheduler
        .begin_device_demotion_batch_excluding(3, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        worker
            .scheduler
            .commit_device_demotion_batch_lenient(demote_batch)
            .unwrap(),
        3
    );
    assert!(
        worker
            .scheduler
            .cache()
            .checkpoint(cp_root)
            .unwrap()
            .tail_pages()
            .iter()
            .all(|p| p.0 >= 4),
        "C_root must reside on host tier before concurrent sibling promotion"
    );

    // Enqueue request hitting sibling A (starts async promotion of C_root) AND concurrent
    // request hitting sibling B (same ancestor C_root, different leaf cp_b != cp_a).
    let mut turn_a = p_a;
    turn_a.push(99);
    let mut turn_b = p_b;
    turn_b.push(98);
    let (inc_a, _ga) = fixture.incoming(turn_a, 16);
    let (inc_b, _gb) = fixture.incoming(turn_b, 16);
    worker.pending.push_back(inc_a);
    worker.pending.push_back(inc_b);

    // admit_waiting starts one promotion batch covering C_root and C_a for sibling A and MUST
    // ALSO defer sibling B instead of admitting sibling B and pinning C_root (which would make
    // the lenient commit skip C_root).
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert_eq!(worker.scheduler.active_request_count(), 0);
    assert_eq!(worker.pending.len(), 2);
    assert!(matches!(worker.pending[0].blocked, Some(AdmissionBlock::KvMigration)));
    assert!(matches!(worker.pending[1].blocked, Some(AdmissionBlock::KvMigration)));
    let Some(InFlightKvMigration::Promotion { batch, .. }) = &worker.kv_migration else {
        panic!("expected an in-flight promotion batch");
    };
    let promoted: Vec<_> = batch.plans.iter().map(|plan| plan.checkpoint).collect();
    assert_eq!(promoted, vec![cp_root, cp_a]);
    assert!(worker.scheduler.cache().checkpoint(cp_root).unwrap().pin_count() > 0);

    // Completing the batch moves C_root and C_a back onto device VRAM without a skipped plan.
    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert_eq!(worker.scheduler.stats().device_pages_promoted, 2);
    for cp in [cp_root, cp_a] {
        assert!(
            worker
                .scheduler
                .cache()
                .checkpoint(cp)
                .unwrap()
                .tail_pages()
                .iter()
                .all(|p| p.0 < 4),
            "promoted chain must commit to device VRAM without sibling pin abort"
        );
    }
}

#[test]
fn async_kv_migration_budgets_host_store_inbound_pages_before_restore_admission() {
    use crate::execution::kv_migration::{KvMigrationOutcome, KvMigrationStart};
    use crate::offload::OffloadPriority;
    struct ManualMigrationExecutor {
        manifest: ExecutionManifest,
        pending: bool,
        ready: bool,
    }
    impl RuntimeExecutor for ManualMigrationExecutor {
        fn manifest(&self) -> &ExecutionManifest { &self.manifest }
        fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool { true }
        fn next_fence(&self) -> Result<Fence> { Ok(Fence(100)) }
        fn submit_step(
            &mut self,
            _: usize,
            _: &[crate::execution::Upload<'_>],
            _: bool,
            _: bool,
        ) -> Result<Option<Fence>> {
            Ok(None)
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> { Ok(None) }
        fn park(&self) -> bool { false }
        fn outstanding(&self) -> usize { 0 }
        fn has_copy_gate(&self) -> bool { false }
        fn set_offload_background_urgent(&self, _: bool) {}
        fn supports_kv_page_migration(&self) -> bool { true }
        fn start_kv_migration(
            &mut self,
            _: &[(crate::cache::PageId, crate::cache::PageId)],
            priority: OffloadPriority,
            _: Fence,
        ) -> Result<KvMigrationStart> {
            assert!(!self.pending, "overlapping migration submitted");
            assert_eq!(priority, OffloadPriority::Urgent);
            self.pending = true;
            self.ready = false;
            Ok(KvMigrationStart::Pending)
        }
        fn poll_kv_migration(&mut self) -> Result<Option<KvMigrationOutcome>> {
            if self.pending && self.ready {
                self.pending = false;
                Ok(Some(KvMigrationOutcome::ok()))
            } else {
                Ok(None)
            }
        }
        fn close(&mut self) -> Shutdown { Shutdown { drained: true, error: None } }
    }

    let mut fixture = Fixture::new();
    fixture.config.limits.max_sequence_tokens = 256;
    let (_tx, rx) = mpsc::channel();
    let mut worker = fixture.worker(rx);
    set_measured_prefill_ns(&fixture, &mut worker, 30_000_000_000);
    // 16 total pages: [0..4) device VRAM, [4..16) host VMM.
    worker.scheduler.set_device_pages(4);
    let mut exec = ManualMigrationExecutor {
        manifest: crate::model::testing::manifest(&fixture.config),
        pending: false,
        ready: false,
    };

    let mut next_fence = 1u64;
    let mut publish_prompt = |worker: &mut Worker<'_>, tokens: Vec<u32>| -> crate::cache::CheckpointId {
        let total = tokens.len() as u64;
        let h = worker
            .scheduler
            .admit(RequestSpec {
                prompt: tokens,
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 1,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        while let Some(plan) = worker.scheduler.plan() {
            let f = Fence(next_fence);
            next_fence += 1;
            worker.scheduler.commit(&plan, f).unwrap();
            match plan.kind {
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot => {
                    let recs = completion(worker, &plan, f.0, None).records;
                    worker.scheduler.complete(f, &recs, Default::default()).unwrap();
                }
                GraphKind::Prefill => {
                    let lane = &plan.lanes[0];
                    let end = lane.start_position + lane.tokens as u64;
                    let tok = (end == total).then_some(9);
                    let recs = completion(worker, &plan, f.0, tok).records;
                    for out in worker.scheduler.complete(f, &recs, Default::default()).unwrap() {
                        worker.scheduler.published_output(out.request, f).unwrap();
                    }
                }
                other => panic!("unexpected graph kind {other:?}"),
            }
        }
        worker.scheduler.finish(h).unwrap().unwrap()
    };

    // Session A (64 tokens, 1 page) lives in host VMM; unrelated session B (128 tokens,
    // 2 pages) occupies device VRAM, leaving 2 free device pages.
    let cp_a = publish_prompt(&mut worker, vec![1; 64]);
    let demote_a = worker.scheduler.begin_device_demotion(4).unwrap().unwrap();
    assert_eq!(demote_a.checkpoint, cp_a);
    worker.scheduler.commit_device_demotion(demote_a).unwrap();
    let cp_b = publish_prompt(&mut worker, vec![2; 128]);
    assert_eq!(worker.scheduler.free_device_page_count(), 2);

    // The incoming request hits A at 64 tokens in host VMM and the host store at 128 tokens
    // with one KV page, so admission needs 1 inbound + 1 tail + 1 promoted = 3 device pages.
    let tokens = vec![1; 128];
    let mut history = crate::cache::PrefixHistory::new(fixture.config.identity);
    history.append(&tokens, &[]).unwrap();
    let mut hit = host_hit(&history, 128);
    hit.pages = 1;
    worker.attach_store(Some(Box::new(FakeStore::new(Some(hit)))));
    let (incoming, _generation) = fixture.incoming(tokens, 16);
    worker.pending.push_back(incoming);

    // The planner first demotes one of B's device pages, covering the inbound page.
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert!(matches!(worker.pending[0].blocked, Some(AdmissionBlock::KvMigration)));
    let Some(InFlightKvMigration::Demotion { batch, .. }) = &worker.kv_migration else {
        panic!("expected an in-flight demotion");
    };
    assert_eq!(batch.plans.len(), 1);
    assert_eq!(batch.plans[0].checkpoint, cp_b);
    assert_eq!(batch.pairs.len(), 1);
    assert!(batch.pairs.iter().all(|&(src, dst)| src.0 < 4 && dst.0 >= 4));
    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert!(worker.pending[0].blocked.is_none());
    assert_eq!(worker.scheduler.free_device_page_count(), 3);

    // With inbound and tail pages reserved, the remaining device page promotes A.
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert!(matches!(worker.pending[0].blocked, Some(AdmissionBlock::KvMigration)));
    let Some(InFlightKvMigration::Promotion { batch, .. }) = &worker.kv_migration else {
        panic!("expected an in-flight promotion");
    };
    let promoted: Vec<_> = batch.plans.iter().map(|plan| plan.checkpoint).collect();
    assert_eq!(promoted, vec![cp_a]);
    assert!(batch.pairs.iter().all(|&(src, dst)| src.0 >= 4 && dst.0 < 4));
    exec.ready = true;
    assert!(worker.poll_kv_migration(&mut exec).unwrap());
    assert_eq!(worker.scheduler.free_device_page_count(), 2);

    // The request now admits with the host-store restore, and every page it writes
    // (ticket and reservation) lies in device VRAM.
    assert!(worker.admit_waiting(Some(&mut exec)).unwrap());
    assert!(worker.pending.is_empty());
    assert!(worker.kv_migration.is_none());
    assert_eq!(worker.scheduler.stats().device_pages_demoted, 2);
    assert_eq!(worker.scheduler.stats().device_pages_promoted, 1);
    let active = worker.active.iter().flatten().next().expect("request must be admitted");
    assert_eq!(
        active.incoming.host_lookup_outcome,
        Some(crate::offload::LookupOutcome::Admitted)
    );
    // Reuse covers the promoted 64-token checkpoint plus the 64 restored tokens.
    let live = worker.scheduler.request(active.request).unwrap();
    assert_eq!(live.reused_prompt_tokens(), 128);
    assert!(live.pages().all(|p| p.0 < 4));
    let store = fake_store(&mut worker);
    assert_eq!(store.fetched.len(), 1);
    assert!(
        store.fetched[0].1.pages.iter().all(|p| p.0 < 4),
        "host-store inbound pages must land in device VRAM"
    );
}
