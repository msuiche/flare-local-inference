# Prepared model contract

Helios serves captured programs through one `ModelRuntime` and one `Server`.
Ignition recipes declare inputs, storage, frontend syntax, and capacities in a
typed Protobuf `ServingContract` (`DeploymentBody.contract` in payload cores;
`ModelIndex.contract` in legacy cores; see
[core carriers](../docs/runtime-core-design.md#2-the-preparation-boundary)).
`ModelContract` decodes to `model::PreparedContract` with no per-model native
implementation or model-name dispatch. Wire types live in
[proto/runtime_core.proto](proto/runtime_core.proto), physical transport in
[manifest.md](manifest.md), and loading/ownership in
[runtime-core-design.md](../docs/runtime-core-design.md).

## Ownership and bootstrap

Recipes in external packages such as
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
declare semantic metadata alongside captured catalogs;
`ignition/preparation/contract.py` provides reusable declarations for shared
admission, sampling, state transfer, and paged-text components. Recipes may bind
multiple buffer names to one value source but cannot install native scheduling
or state-update code.

Build Helios with `server,runtime-core`. `NativeModel::load` selects graph
capacities, loads rank resources, and backs cache storage (`NativeModel::manifests`
exposes the resulting geometry); `Bootstrap::load` validates the contract and
loads tokenizer, chat template, and frontend settings; `Server::start` starts
workers and listener (`RankPeers::Threads` on one host, `RankPeers::Processes`
across hosts). The native owner retains graphs, CUDA contexts, weights, caches,
mapped allocations, and workspaces through confirmed drain, with no Python
calls, CUDA allocation, compilation, or capture during serving. Missing variants
or inconsistent contracts fail startup; out-of-capacity requests fail admission.

Execution ABI, prepared model contract, and container payload format are
independent version domains. ABI labels do not gate loading; Helios validates
declared layouts and operations so engine upgrades load supported cores without
re-export. Container framing, compression, and signatures are specified in
[the core format design](../docs/core-format-design.md).

## Serving metadata

`ServingContract` declares served names/aliases, cache identity, context and
prefill extents, prepared page/snapshot capacities, selected concurrency,
speculative widths, and serving defaults. Load-time selection may narrow
concurrency and speculative width, ignores any `COPY_DRAFT` graphs, and packs
inactive sentinels into bound `COPY_TOKEN_*` or `COPY_GRAMMAR_*` inputs.
Physical cache capacities replace preparation counts after graph load. Core
defaults fill missing settings while explicit startup options win. Optional
preparation metadata and weight catalogs do not affect serving even when absent
or using unfamiliar versions.

`ModelContract` (`proto/runtime_core.proto`) carries semantic version 1, 2, or 3
(exporters write 3), `vocabulary`, `input_vocabulary`, `vision`, `cache`,
`graphs`, `frontend`, optional `core_parameters`, and optional
`iteration_bounds` (`default_steps`, `min_steps`, `max_steps` satisfying
`1 <= min_steps <= default_steps <= max_steps` for iterative graph families such
as diffusion). Enum zero is unspecified, unknown identifiers/versions/semantic
JSON fields are rejected, enum numbers are stable, and removed wire fields or
values must be reserved. Two fields require strict structural validation:

- `vision` (`VisionCapacity` / `VisionCapabilities`) must decode non-null:
  text-only cores encode explicit zeros (`feature_slots`, `features_per_request`,
  `max_images`, `patches_per_feature`, and `patch_features` equal to `0` and
  empty `patch_capacities`), and absent/null `vision` fails with
  `invalid type: null, expected struct VisionCapabilities`. For `Bracketed`
  vision cores, `patch_features` declares the per-patch float width (`0`
  inherits the legacy width `1176`; nonzero values must be a positive multiple
  of 3 and match the loaded image processor and captured `vision_pixel_values`
  row stride).
- Every graph contract's `embedding_tables` indices are checked against the
  core's embedding-table catalog length; cores without embedding-table resources
  require empty `embedding_tables` on every graph, and out-of-range entries fail
  with `graph requires an absent embedding-table resource`.

## Host values and graph state

Each `GraphContract` names a captured program whose operation agrees with the
execution catalog and binds transport destinations to `ValueSource` entries
(`proto/runtime_core.proto`). `InputIndexing` is explicit (`SCALAR`,
`SUBMISSION_ROW`, `ACTIVE_ROW`, `REQUEST_ROW`, `PACKED_TOKEN`) with explicit
offsets and padding: active rows omit inactive tails, submission rows pad across
request capacity, packed-token indices follow lane token counts, omitted
transfers retain device bytes, and scratch needs no host source. Transport owns
`frame_index` and `submission_sequence`.

`CORE_PARAMETER` (`ValueSource` 43) binds a nonempty `ValueBinding.parameter`
matching a unique `ModelContract.core_parameters` entry (nonempty name, finite
FP32 default, optional inclusive range); other sources leave `parameter` empty.
Destinations must be contiguous width-one FP32 buffers covering request capacity
with `SUBMISSION_ROW`, `ACTIVE_ROW`, or `REQUEST_ROW` indexing, zero offset and
padding, and empty `tensor`. Text forward graphs (`PREFILL`, `TERMINAL_PREFILL`,
`SCORED_PREFILL`, `RESUME`, `DECODE`, `SPECULATIVE`, `MIXED`) and diffusion
graphs (`DIFFUSION_ENCODE`, `DIFFUSION_DENOISE`, `DIFFUSION_DECODE`) may bind
it (never `VISION`, `INIT`, `RESTORE`, `SNAPSHOT`). Every selected text forward
graph binds every declared parameter on text cores, while diffusion cores bind
each declared parameter on the diffusion graph stages that consume it;
declarations require at least one participating graph. Inactive `SUBMISSION_ROW`
lanes get `0.0`.
Admission applies defaults, clamps finite FP32 values to inclusive ranges
(accepting any finite FP32 when `range` is omitted), canonicalizes `-0.0` to
`+0.0`, and rejects unknown names or out-of-range numbers (non-finite, above
`f32::MAX`, or nonzero underflow to FP32 zero). `SAMPLING_PARAMETERS` remains
six columns.

Prefill-capable graphs (`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`,
`MIXED`) may bind paired advisory lookahead inputs (`PROMPT_LOOKAHEAD_TOKEN` 41
on `lookahead_token_ids`, `PACKED_TOKEN`; `PROMPT_LOOKAHEAD_LENGTH` 42 on
`lookahead_query_lengths`, `Int32`, `SUBMISSION_ROW`, zero offset/padding).
Packing supplies prompt tokens following each active prefill lane's chunk up to
buffer capacity (bounded per lane in multi-lane prefill by chunk length and
remaining budget); lanes with no following chunk and non-prefill mixed lanes get
zero.

`GraphContract.tuned_bindings` references startup tuning graphs whose outputs
execute before serving and cannot overlap inputs, writable state, or caches
([startup tuning bindings](manifest.md#startup-tuning-bindings)). Packing
resolves bindings once at startup with bounded staging, builds prompt histograms
once, uploads only fresh page-table entries (invalidated on slot generation
change), and retains buffers through drain. `StateView` declares offset, stride,
and extent in persistent buffers with `READ`/`WRITE`/`READ_WRITE` accesses;
device-owned pending tokens name a readable `StateView` written by producing
graphs, host-owned ones use a `ValueBinding`, and completion dependencies derive
per selected graph from its own inputs.

### Optional terminal prefill

Under contract version 3, `TERMINAL_PREFILL` (`GraphOperation` 14) may pair with
`PREFILL` on a subset of aligned prefill capacities so asymmetric
encoder/decoder models skip trailing continuation layers on intermediate chunks
and rebuild full state at prompt ends, checkpoint boundaries,
conditioned-window boundaries, and penultimate chunks leaving at most the
tail-protection window. Helios derives that tail-protection window as the
largest `PREFILL` capacity absent from `TERMINAL_PREFILL` (those smaller
`PREFILL` graphs compute complete state); absent `TERMINAL_PREFILL` capacities
fall back to `PREFILL`.

### Optional packed multi-request prefill

Under contract version 3, a prepared model may additionally declare multi-request
`PREFILL` and `TERMINAL_PREFILL` graphs (`2 <= B <= request_slots`,
`1 <= W <= P`, 64-aligned `max(64, B) <= P <= B * W`,
`P <= prefill_chunk_size`, `draft_tokens == 0`). Single-request prefill (`B == 1`)
retains `packed_token_capacity == 0`, and `SCORED_PREFILL` stays `B == 1`.
Packed prefill is text-only: shared validation forbids `IMAGE_FEATURE_SLOT`,
`IMAGE_FEATURE_INDEX`, `IMAGE_LEFT_CONTEXT`, and `IMAGE_RIGHT_CONTEXT` when
`B >= 2`. `PACKED_TOKEN` spans `P` rows; shared packing sets per-lane
`QUERY_LENGTH` and `SAMPLE_ENABLED` (enabling sampling independently per
completing lane), packs active tokens contiguously within `P`, and rejects
image-conditioned lanes or sums exceeding `P` ([packed-prefill-design.md](../docs/packed-prefill-design.md)).

### Typed output bindings and capability derivation

Each `GraphContract` may declare typed output ports in `GraphContract.outputs`
(`OutputBinding`: `buffer`, `kind: OutputKind`, `rate_hz`, `default_variant`).
`OutputKind` separates double-buffered per-frame telemetry outputs from
single-buffered bulk readback outputs:

- **Frame-telemetry outputs** (`TEXT_TOKENS = 6` on `completion_records`,
  `LOGPROBS = 7` on `completion_logprobs`, `PROMPT_LOGPROBS = 8` on
  `prompt_logprobs`) ride the executor's two-frame completion telemetry channel,
  never appear in `ExecutionGraph.output_bindings`, and require `rate_hz == 0`
  and `default_variant == false`.
- **Bulk readback outputs** (`IMAGE_RGB_U8 = 1` with `uint8 [B, H, W, 3]`,
  `IMAGE_RGBA_U8 = 2` with `uint8 [B, H, W, 4]`, `IMAGE_PREVIEW_RGB_U8 = 3`
  with `uint8 [B, Hp, Wp, 3]`, `VIDEO_RGB_U8 = 4` with `uint8 [B, T, H, W, 3]`
  and positive `rate_hz`, `AUDIO_PCM_F32 = 5` with `float32 [B, C, S]` and
  positive `rate_hz`, and `VIDEO_NV12_U8 = 9` with `uint8 [B, T, H * 3 / 2, W]`,
  even `W` and `H`, BT.709 limited-range NV12, and positive `rate_hz` FPS)
  require a 1:1 match with `ExecutionGraph.output_bindings` on the same graph,
  match their registered `Execution.buffers` geometry (`shape[0] ==
  batch_capacity`, contiguous `nbytes`), and allow at most one
  `default_variant = true` entry per `OutputKind`.

`CoreCapabilities::from_contract` (`helios/src/model/capabilities.rs`) derives
input modalities (`text` from `PROMPT_TOKEN` / `PROMPT_AND_PENDING_TOKEN`,
`image` from `vision` capacity or `IMAGE_TENSOR`), output modalities (`text`,
`image`, `video`, `audio`), image-editing / image-to-video support
(`vision.enabled()` paired with a `DIFFUSION_ENCODE` graph binding
`IMAGE_FEATURE_SLOT` or `IMAGE_TENSOR`), logprob support, image output variants
(reading `(width, height)` from each output buffer's `[B, H, W, C]` shape and
latent `patch_tokens` from the graph's `token_capacity`), video output variants
(reading `(width, height, frames, fps)` from each `VIDEO_NV12_U8` output and
pairing any co-emitted `AUDIO_PCM_F32` binding on the same `DIFFUSION_DECODE`
graph), and `iteration_bounds` from the validated contract and manifest. Cores
whose graphs all omit `GraphContract.outputs` retain backward compatibility by
deriving `text` from `vocabulary > 0` with text-forward graphs and logprob
support from registered `completion_logprobs` / `prompt_logprobs` buffers;
cores that declare any `GraphContract.outputs` entry derive every output
capability solely from those bindings. Discovery endpoints (`/v1/models`,
`/v1/model/info`, `/api/show`), mDNS `protocols` advertisement, and HTTP route
admission consume `CoreCapabilities` directly. Serving routes for
`IMAGE_PREVIEW_RGB_U8`, `VIDEO_RGB_U8`, and standalone diffusion `AUDIO_PCM_F32`
(without a co-emitted `VIDEO_NV12_U8` track) are designed, not implemented.

### Autoregressive speech and voice cloning

Autoregressive text-to-speech cores declare `AUDIO_PCM_F32` (`float32 [B, C, S]`,
where the leading batch axis `B` is indexed by submission lane row `row` rather
than physical request slot, with positive `rate_hz`) on `DECODE` (or
`TERMINAL_PREFILL`/`MIXED`) graphs and write each lane's emitted sample count
per step (`0..=S`) into `CompletionRecord` word 7 (`reserved`). Helios validates
`0 <= output_samples <= S` on every completed step and streams non-empty chunks
directly to `/v1/audio/speech` (`wav`, `pcm`, and RFC 9639 verbatim `flac` in
one-shot, chunked binary, or SSE mode).
`FrontendContract.speech` (`SpeechFrontend`) declares optional `languages`,
`default_language`, and `supports_instructions`; autoregressive graphs may bind
`LANGUAGE_INDEX` (`49`). Voice conditioning uses reference audio via
`ModelContract.audio_input` (`AudioInputCapacity`) and an exclusive
`AUDIO_ENCODE` (`18`) graph binding `AUDIO_TENSOR` (`50`), `AUDIO_LENGTH`
(`52`), and `AUDIO_FEATURE_SLOT` (`51`), which `PREFILL` reads via
`AUDIO_FEATURE_SLOT` (`51`). Reference voices are passed inline via `ref_audio`
or managed through `/v1/audio/voices` and stored under `--audio-voices-dir`.

### Iterative diffusion and omni graphs

Iterative diffusion cores declare three graph operations—`DIFFUSION_ENCODE`
(`15`), `DIFFUSION_DENOISE` (`16`), and `DIFFUSION_DECODE` (`17`)—with
`IterationBounds` on `ModelContract`. Diffusion-only cores use zero paged KV
storage (`page_tokens == 0`, `pages == 0`, `snapshots == 0`, continuation state
stored exclusively in `STATE_ROWS` starting at 1-based live row `1`; row `0`
remains the immutable null sentinel). Omni cores declare both autoregressive
text-forward graphs (with positive `vocabulary`, paged KV storage,
`sampling_defaults`, and `TEXT_TOKENS` output bindings) and the three diffusion
graph operations in one `PreparedContract` and `ExecutionManifest`. Diffusion
graphs may bind `DIFFUSION_STEP_INDEX` (`44`), `DIFFUSION_STEP_COUNT` (`45`),
`IMAGE_WIDTH` (`46`), `IMAGE_HEIGHT` (`47`), and `VIDEO_FRAMES` (`48`), plus
named FP32 `CORE_PARAMETER` inputs (such as guidance scale). `DIFFUSION_ENCODE`
binds one conditioning sequence (`PROMPT_TOKEN`, `QUERY_LENGTH`, and optional
`PROMPT_POSITION` (`10`), `IMAGE_FEATURE_INDEX` (`11`), and `IMAGE_FEATURE_SLOT`
(`38`) to read encoded image features produced by `GraphOperation::VISION`
graphs into the shared vision feature arena; the scheduler releases each
request's vision arena slot immediately when `DIFFUSION_ENCODE` completes).
The runtime contract intentionally defines no separate negative-prompt or
negative-image `ValueSource` bindings: guidance-distilled diffusion models
require a single conditioning pass, and undistilled classifier-free guidance
(CFG) cores synthesize their unconditional baseline (`""` or `[image, ""]`)
inside the prepared `DIFFUSION_ENCODE` graph rather than extending the runtime
ABI with CFG-only negative inputs. Each `DIFFUSION_DECODE` graph sets
`token_capacity` to its latent `patch_tokens` matching the corresponding
`DIFFUSION_DENOISE` graph and declares either an image output (`IMAGE_RGB_U8`
or `IMAGE_RGBA_U8`) or a video output (`VIDEO_NV12_U8`, optionally paired with
a co-emitted `AUDIO_PCM_F32` buffer on the same decode graph) as
`OutputBinding` entries matched 1:1 by `ExecutionGraph.output_bindings`. All
stochastic noise generation, schedule arithmetic, classifier-free guidance,
sampler updates, and RGB or BT.709 limited-range NV12 uint8 conversion execute
inside captured CUDA graphs. For `VIDEO_NV12_U8` (`rank_zero_only = true`),
the rank-0 executor skips pinned host readback allocation, probes NVENC
H.264/NV12 support at startup, reserves 256 MiB of transient VRAM headroom
during core sizing, and encodes frames directly from GPU memory via a per-clip
NVENC session (`tinymp4`) before releasing the decode graph fence; co-emitted
`AUDIO_PCM_F32` rides the standard pinned host readback path and is muxed into
a fast-start MP4 alongside the encoded H.264 stream. In the execution
transport, `DIFFUSION_DECODE` (and any other graph declaring
`ExecutionGraph.output_bindings`) drains the shared submission queue before
launching and blocks follow-on frames until its readback fence completes, while
`DIFFUSION_DENOISE` graphs without `output_bindings` pipeline and may chain a
trailing barrier behind a non-barrier `DIFFUSION_DENOISE` frame. On omni
cores, `RequestScheduler` schedules both autoregressive text and iterative
diffusion requests in one unified pass (`plan_unified`), sharing one physical
slot pool (`0..max_active`), one monotonic `Fence` timeline, one GPU-time
`ServiceAccounting` currency, and `ValueRate` arbitration across modalities.

### Complete speculative generation

`SPECULATIVE` runs proposal generation, optional GPU confidence/prefix
allocation, verification, and commit in one captured graph (no standalone
proposal or verification operations exist); `DECODE` is single-token generation,
and width-one speculative graphs draw zero proposals (`D = 0`) while keeping
draft context. Physical extents `B`, `D`, `W`, and `P` are declared in
[manifest.md#serving-graph-transport](manifest.md#serving-graph-transport). Lane
limits cannot exceed `min(D + 1, W)` or request output/context limits; the host
selects cohort and program from completed observations before proposal draws.

Each speculative graph binds either `QUERY_LENGTH` (exact host lengths summing
to `<= P`) or `SPECULATIVE_PREFIX_LIMIT` (immutable ceilings for GPU causal
allocation within `P`, with cache reservations covering full ceilings that may
sum above `P`). GPU allocation multiplies fresh causal FP32 confidence in FP64
from one pending position per lane, selecting the highest immediate-frontier
survival probability (ties break by shorter prefix, then original slot; later
confidence cannot admit a predecessor). Rank-zero confidence broadcasts before
allocation, cross-rank validation suppresses commit on any rejection, and
allocation uses no RNG draws. Confidence-producing graphs set
`confidence_width == D` and write contiguous FP32
`proposal_confidence[2, request_capacity, draft_capacity]` (`request_capacity =
Execution.max_active.next_power_of_two()`, `draft_capacity` in
`1..=completion_token_capacity - 1`) by frame and submission row.

The terminal completion reports offers, accepted drafts, and emitted tokens,
validated against lane ceilings and `P` before advancing state. Compatible
decode, speculative, and barrier-free non-terminal prefill graphs may occupy
both frames; synchronous host-uploaded grammar constraints, host-fed pending
tokens, history inputs, unknown/stale costs, checkpoint/logprobs barriers, and
phase transitions require completion feedback. Cores declaring
`Execution.grammar_delivery` evaluate conditional grammar masks asynchronously
mid-graph across draft prefixes, keeping two-frame pipelining and full
speculative widths active on participating graphs without a host feedback
barrier. String and token-sequence host stops do not disable
two-frame pipelining or force width one (a matched stop retires any in-flight
frame without leaking output or publishing a checkpoint). Cancellation keeps
slots, pages, mailboxes, scratch, and owners through the terminal fence. Engram
uses two host staging frames per table, reused only after all participating
ranks retire. Execution and snapshot rows partition by the maximum
`state_rows_per_request` across selected graphs; graphs own all state updates.

## Sampling and RNG

Sampling executes inside captured graphs. With replicated TP sampling state,
rank zero's sample and validity drive every rank via captured broadcasts before
dependent work or state commits: learned draft proposals broadcast chosen token
and exact FP32 proposal distribution (at most 64 token/probability pairs), and
verification broadcasts accepted prefix, output tokens, validity, and RNG
reservation (replicated floating-point math need not be bit-identical).

Temperature, top-k, top-p, min-p, and penalties share one captured FlashInfer
sampling path: temperature must be positive (zero is rejected), ABI 6 accepts
only `sampling_mode="general"`, bounded top-k is unimplemented, and threshold
ties must never truncate to a fixed candidate count. A captured operation builds
each slot's penalty histogram from the full prompt token buffer exactly once at
admission (including on prefix hits); prefill never increments prompt counts
again, each sampled output token increments once after sampling (including
prefill and resume-sampling graphs, not on subsequent decode consumption), and
the histogram stays outside every checkpoint.

Server-owned device state stores per-request seeds and counters passed to
FlashInfer's sampler: each request draws one row with Philox subsequence `0` and
word offset `4 * counter` for batch-invariant RNG streams, advancing counters
once per successful live sample and leaving inactive, invalid, or terminal lanes
unchanged. Never capture PyTorch generator-backed RNG in graphs launched
directly by Rust because raw replay bypasses PyTorch's replay wrapper
bookkeeping. Recipes declare complete model-card defaults in
`DefaultSamplingParameters` (ignoring `generation_config.json` and
`config.json`; unspecified filters disabled, penalties neutral; missing/invalid
defaults reject load). Optional inclusive `ranges` (each containing its default
with valid endpoints) clamp numeric request values; absent ranges fix parameters
at declared defaults (including cores without range metadata), while seed stays
request-controlled.

## Attention histories and cache policy

`CacheContract.page_tokens` sets logical tokens per page ID. History regions
declare paged KV, paged latent, sliding-window, recurrent, or continuation
storage (naming cache planes, tokens per record, or window extent); each
`PageTableView` names its buffer and page offset, supporting shifted draft views
without model-family branching. Shared allocation, prefix reuse, eviction,
preemption, readmission, and offload consume this storage contract.

`HistoryRegion.replicated` (default `false`) declares that a paged KV or paged
latent region holds byte-identical contents on every local tensor-parallel rank
rather than a per-rank shard. Helios then may back the host-VMM tier of the
region's `KV_PAGES` allocation with one shared physical host allocation: local
rank 0 writes the shared host chunks, and peer ranks map them read-only
(`PROT_READ`) and skip their own device-to-host writes. Helios applies sharing
to an allocation only when all of these hold, and otherwise keeps per-rank host
backing without rejecting the core:

- more than one local rank serves the deployment;
- the allocation is device memory sized by `KV_PAGES` with
  `pin_in_device == false` on every rank (pinned planes never reach host);
- every buffer bound to the allocation is the storage of `replicated` paged KV
  or latent regions whose page stride equals the allocation's `unit_bytes`, and
  together those regions cover the whole page with no rank-private bytes;
- every peer declares an allocation of the same name with identical alignment,
  `unit_bytes`, and `maximum`, and identical buffer bindings (name, offset,
  size, dtype, shape, strides) onto it.

Host chunks that alias a prefix snapshot stay per-rank even on a shared plane.
Producers must set `replicated` only when every rank writes the same bytes;
Helios cannot verify the contents, and a wrong declaration serves peer ranks
rank 0's data.

`CompletionCursor` declares committed state and lag behind target consumption:
successful speculative lanes report draft cursor `max(consumed_tokens -
lag_tokens, 0)` (or `-1` without a draft cache), sampled IDs must fit
`vocabulary`, ABI 6 field 12 remains `-1`, and the scheduler independently
validates generations, submission order, accepted counts, and endpoints.
Snapshots preserve committed state at exact consumed endpoints; immutable
checkpoints own complete pages while continuation storage holds partial-page
payloads copied to private writable pages on restore. Cancellation and
preemption hold resources through their final GPU fence; failed execution never
publishes a checkpoint.

Prefix-history roots hash every declared `CoreParameter` in declaration order
(including zeros) as length-prefixed name bytes and canonical FP32 bits (`-0.0`
-> `+0.0`); cores without parameters hash only domain tag and core identity.
Admission retains the resolved parameter map across pool retries, preemption,
and readmission, and packing verifies bit-exact agreement on every upload.

## Frontend implementations

Independent enums in `proto/runtime_core.proto` (lines 515–565) select tool
parsers, reasoning parsers, image preparation, and image layouts as reusable
algorithms. `TAGGED_JSON` and `THINK_TAGS` require nonempty distinct `open` and
`close` delimiters; `DELIMITED_ARGS_JSON` requires nonempty `open` and
`args_marker`, empty `close`, optional `call_id_marker`, pairwise-distinct tool
and reasoning markers, and either `THINK_TAGS` (activated only when both `open`
and `close` resolve as single-token controls) or no reasoning; `DSML` pairs only
with fixed `<think>`/`</think>` or no reasoning; `XTML` and `XTML_THINK` require
each other; and `RECIPIENT_HEADERS` pairs with `ATEM`. Wrapping newlines, tag
separators, assistant boundaries, and reasoning terminal markers (matching the
declared tool opener) are explicit data. Single-token reasoning delimiters act
only when emitted as that token (the first close token ends reasoning, later
close tokens drop as protocol markup, plain-text spellings stay text, and
structured answers stay opaque).

Initial reasoning derives from an open assistant envelope excluding completed
messages (after an embedded tool response, only text past the last message end
marker opens reasoning). Jinja prompts skip spellings inside
`RenderedPrompt::ordinary`; segmented Jinja, DeepSeek native encoders (requiring
a trailing generation header and rejecting continuation), and the TML encoder
(deciding from control token IDs and tokenizing request text as ordinary) record
no ordinary ranges. Image layout data declares feature IDs and atomic spans;
layout code produces positions, mappings, and vision tensors for generic packing.
For `Bracketed` vision cores, server bootstrap and `Server::start` verify
`image_preparation` parity, check `patch_features` and `patches_per_feature`,
require `frontend.image_tokens` (using its pairwise-distinct `feature_token`,
`span.start_token`, and `span.end_token` directly when `span` is declared, and
requiring a processor with envelope token strings only when `span` is absent),
require `image_tokens.span` whenever graphs bind `ImageLeftContext` or
`ImageRightContext`, bound the maximum image envelope (`max_image_tokens + 2`)
against `prefill_chunk_size` and `span.max_tokens`, and verify/cache any
processor-declared envelope token strings against the loaded tokenizer IDs.
For `RowBroken` vision cores, `MAX_SIDE_PATCH_MERGE` preparation resizes images
within `max_image_size` on merge-block boundaries and packs CHW patches in
spatial merge-block order (`patch_features` defaults to `588`), while
`RowBroken` expands each image into `merged_h` rows of `merged_w` feature tokens
terminated by row-break and end tokens; load-time validation requires a
`MAX_SIDE_PATCH_MERGE` processor, checks `patch_features`,
`patches_per_feature`, maximum expanded envelope (`max_feature_tokens +
max_rows`) against `prefill_chunk_size` and declared `span.max_tokens`, and
binds/verifies the feature, row-break, and end token IDs against
`frontend.image_tokens`.

Recipient-header reasoning uses `<|start|>assistant to=RECIPIENT<|message|>`
frames (`self` = reasoning; `commentary`/`user` = visible content; tool
recipients hold one ATEM `<atem:function_calls>` invocation per frame with
parallel calls in consecutive frames; `tool` accepts any registered name, named
tools require exact match; `<|eom|>` closes an internal message while generation
stops only on core EOS IDs). Header controls delimit only as tokenizer tokens;
open `<|start|>assistant` accepts the recipient suffix, continuation begins
inside the prepared body, and structured-output grammars preserve frames while
constraining user answers and allowing registered tool recipients.

`OutputPipeline` drives JSON/SSE emission (preserving streamed tool IDs and
argument fragments) and llguidance constraints with distinct termination
semantics. `PromptEncoder::PROMPT_RAW_TEXT` (`4`) encodes raw prompt strings
with `add_special_tokens = false` and no chat-template asset; encode-only
diffusion cores using `PROMPT_JINJA` may compile chat templates without
assistant boundary markers. Only `tokenizer.json` and the chat template (when
required by the prompt encoder) are frontend payload assets (EOS/template
tokens, image settings, and sampling defaults are typed Protobuf metadata;
explicit request values win). Per
[the core principles](../docs/core-principles.md), frontend identifiers never
select scheduling, cache, text-graph packing, or completion policy. For HTTP
validation, stops, observation, admission, status codes, and `/metrics`, see
[the native inference APIs](../docs/api.md).
