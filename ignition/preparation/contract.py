# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Semantic host uploads and persistent-state dependencies of prepared programs."""

from enum import IntEnum
import math
import numbers
import struct

from . import runtime_core_pb2 as p

_FP32_MAX = 3.4028234663852886e38


class CodecEncoding(IntEnum):
    """Lossless KV-checkpoint field encodings matching Selene's codec table."""

    BYTES = 0
    FLOAT32_MATRIX_128 = 1
    BFLOAT16 = 2
    CONVOLUTION_20 = 20
    CONVOLUTION_32 = 32
    LATENT_528 = 40
    INDEX_132 = 41
    FP8_PAGE_512 = 42
    WINDOW_FP4 = 45
    LATENT_FP4 = 47
    LATENT_576 = 48

    @property
    def block_bytes(self) -> int:
        return _CODEC_BLOCK_BYTES[self]

    @property
    def offset_alignment(self) -> int:
        return 4 if self is CodecEncoding.FLOAT32_MATRIX_128 else 1


_CODEC_BLOCK_BYTES = {
    CodecEncoding.BYTES: 1,
    CodecEncoding.FLOAT32_MATRIX_128: 65_536,
    CodecEncoding.BFLOAT16: 2,
    CodecEncoding.CONVOLUTION_20: 20,
    CodecEncoding.CONVOLUTION_32: 32,
    CodecEncoding.LATENT_528: 135_168,
    CodecEncoding.INDEX_132: 8_448,
    CodecEncoding.FP8_PAGE_512: 32_768,
    CodecEncoding.WINDOW_FP4: 33_792,
    CodecEncoding.LATENT_FP4: 18_432,
    CodecEncoding.LATENT_576: 73_728,
}


def wire_fp32(value, label="value"):
    """Validate and narrow a numeric value to canonical finite FP32."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite FP32 number")
    try:
        wide = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite FP32 number") from error
    if not math.isfinite(wide) or abs(wide) > _FP32_MAX:
        raise ValueError(f"{label} must be a finite FP32 number")
    narrowed = struct.unpack("<f", struct.pack("<f", wide))[0]
    if not math.isfinite(narrowed) or (wide != 0.0 and narrowed == 0.0):
        raise ValueError(f"{label} is outside the finite FP32 range")
    return 0.0 if narrowed == 0.0 else narrowed


def binding(buffer, source, indexing=p.SUBMISSION_ROW, *, offset=0, padding=0, tensor="",
            parameter=""):
    result = dict(buffer=buffer, source=source, indexing=indexing, value_offset=offset,
                  padding=padding, tensor=tensor)
    if parameter:
        result["parameter"] = parameter
    return result


def state_view(buffer, stride, *, offset=0, nbytes=None):
    return dict(buffer=buffer, offset=offset, stride=stride, nbytes=stride if nbytes is None else nbytes)


def text_inputs(kind):
    """Uploads for the shared admission, paged-text, and state-transfer components."""
    b = binding
    values = [b("request_state_rows", p.LIVE_STATE_ROWS, p.REQUEST_ROW)]
    if kind not in ("init", "restore"):
        values += [b("row_slot_ids", p.REQUEST_SLOT, padding=-1),
                   b("row_generations", p.REQUEST_GENERATION), b("live_rows", p.LIVE_ROWS, p.SCALAR)]
    if kind != "resume":
        values += [b("page_tables", p.PAGE_TABLE, p.REQUEST_ROW),
                   b("draft_page_tables", p.PAGE_TABLE, p.REQUEST_ROW)]
    if kind in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed", "resume"):
        values += [b("sampling_grammar_mask", p.GRAMMAR_MASK, p.REQUEST_ROW)]
        if kind != "resume":
            values += [b("sample_enabled", p.SAMPLE_ENABLED)]
            values += [b("query_lengths", p.QUERY_LENGTH)]
    if kind in ("prefill", "terminal_prefill", "scored_prefill", "mixed"):
        values += [b("token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN),
                   b("prefill_positions", p.PROMPT_POSITION, p.PACKED_TOKEN),
                   b("vision_token_indices", p.IMAGE_FEATURE_INDEX, p.PACKED_TOKEN),
                   b("vision_feature_slot", p.IMAGE_FEATURE_SLOT, p.SCALAR, padding=-1),
                   b("vision_left", p.IMAGE_LEFT_CONTEXT, p.PACKED_TOKEN),
                   b("vision_right", p.IMAGE_RIGHT_CONTEXT, p.PACKED_TOKEN),
                   b("lookahead_token_ids", p.PROMPT_LOOKAHEAD_TOKEN, p.PACKED_TOKEN),
                   b("lookahead_query_lengths", p.PROMPT_LOOKAHEAD_LENGTH),
                   b("language_indices", p.LANGUAGE_INDEX, padding=-1),
                   b("audio_feature_slots", p.AUDIO_FEATURE_SLOT, padding=-1)]
    if kind == "scored_prefill":
        values += [b("prompt_target_tokens", p.PROMPT_TARGET_TOKEN, p.PACKED_TOKEN, padding=-1)]
    if kind == "mixed":
        values += [b("prefill_row", p.PREFILL_ROW, p.SCALAR)]
    if kind in ("init", "restore", "snapshot"):
        source = b("state_source_slots", p.CONSTANT, offset=-1, padding=-1) if kind == "init" else b(
            "state_source_slots", p.PREFIX_STATE_ROW if kind == "restore" else p.LIVE_STATE_ROW, padding=-1)
        values += [source, b("state_destination_slots", p.SNAPSHOT_STATE_ROW if kind == "snapshot" else p.LIVE_STATE_ROW, padding=-1),
                   b("state_request_slots", p.REQUEST_SLOT, padding=-1),
                   b("state_operation", p.CONSTANT, offset=int(kind == "init")),
                   b("state_expected_consumed", p.SNAPSHOT_CONSUMED_TOKENS if kind == "snapshot" else p.CONSUMED_TOKENS, padding=-1),
                   b("state_num_ops", p.LIVE_ROWS, p.SCALAR)]
    if kind in ("init", "restore"):
        values += [b("admission_count", p.LIVE_ROWS, p.SCALAR), b("admission_slots", p.REQUEST_SLOT, padding=-1),
                   b("admission_generations", p.REQUEST_GENERATION)]
        for name, source in (("seed_bits", p.SAMPLING_SEED), ("parameters", p.SAMPLING_PARAMETERS),
                             ("top_k", p.SAMPLING_TOP_K), ("max_new_tokens", p.MAX_NEW_TOKENS),
                             ("eos_token_ids", p.EOS_TOKEN_IDS), ("eos_count", p.EOS_COUNT),
                             ("histogram", p.PROMPT_HISTOGRAM), ("grammar_mask", p.GRAMMAR_MASK),
                             ("grammar_enabled", p.GRAMMAR_ENABLED)):
            values.append(b("admission_" + name, source, p.ACTIVE_ROW))
    return {v["buffer"]: v for v in values}


from .execution import _DIFFUSION_KINDS
_TEXT_FORWARD_KINDS = frozenset({
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
})
_FRAME_TELEMETRY_OUTPUT_KINDS = {
    p.TEXT_TOKENS: "completion_records",
    p.LOGPROBS: "completion_logprobs",
    p.PROMPT_LOGPROBS: "prompt_logprobs",
}
_RATED_OUTPUT_KINDS = frozenset({p.VIDEO_RGB_U8, p.VIDEO_NV12_U8, p.AUDIO_PCM_F32})
_VALID_OUTPUT_KINDS = frozenset({
    p.IMAGE_RGB_U8,
    p.IMAGE_RGBA_U8,
    p.IMAGE_PREVIEW_RGB_U8,
    p.VIDEO_RGB_U8,
    p.VIDEO_NV12_U8,
    p.AUDIO_PCM_F32,
    p.TEXT_TOKENS,
    p.LOGPROBS,
    p.PROMPT_LOGPROBS,
})
_DIFFUSION_GRAPH_OPS = frozenset({
    p.DIFFUSION_ENCODE,
    p.DIFFUSION_DENOISE,
    p.DIFFUSION_DECODE,
    "DIFFUSION_ENCODE",
    "DIFFUSION_DENOISE",
    "DIFFUSION_DECODE",
})
_TEXT_FORWARD_GRAPH_OPS = frozenset({
    p.PREFILL,
    p.TERMINAL_PREFILL,
    p.SCORED_PREFILL,
    p.DECODE,
    p.SPECULATIVE,
    p.MIXED,
    p.RESUME,
    "PREFILL",
    "TERMINAL_PREFILL",
    "SCORED_PREFILL",
    "DECODE",
    "SPECULATIVE",
    "MIXED",
    "RESUME",
})


def output_binding(buffer, kind, *, rate_hz=0, default_variant=False):
    """Declare one semantic graph output port matching Helios OutputBinding."""
    if not isinstance(buffer, str) or not buffer.strip():
        raise ValueError("output_binding requires a nonempty buffer name")
    if isinstance(kind, str):
        try:
            kind_value = p.OutputKind.Value(kind)
        except ValueError as error:
            raise ValueError(f"unsupported OutputKind {kind!r}") from error
    elif _is_int(kind):
        kind_value = int(kind)
    else:
        raise ValueError("output_binding kind must be a valid OutputKind")
    if kind_value not in _VALID_OUTPUT_KINDS:
        raise ValueError(f"unsupported OutputKind {kind!r}")
    if not _is_int(rate_hz) or not 0 <= int(rate_hz) < 1 << 32:
        raise ValueError("output_binding rate_hz must be a uint32")
    rate_value = int(rate_hz)
    if type(default_variant) is not bool:
        raise TypeError("output_binding default_variant must be a bool")
    if kind_value in _FRAME_TELEMETRY_OUTPUT_KINDS:
        expected_buffer = _FRAME_TELEMETRY_OUTPUT_KINDS[kind_value]
        if buffer != expected_buffer:
            raise ValueError(
                f"frame-telemetry output {p.OutputKind.Name(kind_value)} requires buffer {expected_buffer!r}"
            )
        if rate_value != 0 or default_variant:
            raise ValueError("frame-telemetry outputs require rate_hz == 0 and default_variant == False")
    else:
        if kind_value in _RATED_OUTPUT_KINDS:
            if rate_value <= 0:
                raise ValueError(f"{p.OutputKind.Name(kind_value)} requires positive rate_hz")
        elif rate_value != 0:
            raise ValueError(f"{p.OutputKind.Name(kind_value)} requires rate_hz == 0")
    return dict(buffer=buffer, kind=kind_value, rate_hz=rate_value, default_variant=default_variant)


def iteration_bounds(*, default_steps, min_steps, max_steps):
    """Declare inclusive step-count bounds for iterative graph families."""
    for label, value in (("min_steps", min_steps), ("default_steps", default_steps), ("max_steps", max_steps)):
        if not _is_int(value) or not 0 < int(value) < 1 << 32:
            raise ValueError(f"{label} must be a positive uint32")
    min_s, def_s, max_s = int(min_steps), int(default_steps), int(max_steps)
    if not min_s <= def_s <= max_s:
        raise ValueError("iteration bounds must satisfy 1 <= min_steps <= default_steps <= max_steps")
    return dict(default_steps=def_s, min_steps=min_s, max_steps=max_s)


def text_outputs(kind, *, logprobs=False, prompt_logprobs=False):
    """Frame-telemetry OutputBindings for a text-forward graph operation."""
    if kind not in _TEXT_FORWARD_KINDS:
        return []
    result = [output_binding("completion_records", p.TEXT_TOKENS)]
    if logprobs:
        result.append(output_binding("completion_logprobs", p.LOGPROBS))
    if prompt_logprobs and kind == "scored_prefill":
        result.append(output_binding("prompt_logprobs", p.PROMPT_LOGPROBS))
    return result


def diffusion_inputs(kind, *, core_parameters=(), core_parameter_indexing=p.SUBMISSION_ROW):
    """Uploads for text-to-image diffusion encode, denoise, and decode graphs."""
    if kind not in _DIFFUSION_KINDS:
        raise ValueError(f"unsupported diffusion graph operation {kind!r}")
    if core_parameter_indexing not in (p.SUBMISSION_ROW, p.REQUEST_ROW, p.ACTIVE_ROW):
        raise ValueError("core_parameter_indexing must be SUBMISSION_ROW, REQUEST_ROW, or ACTIVE_ROW")
    b = binding
    values = [
        b("request_state_rows", p.LIVE_STATE_ROWS, p.REQUEST_ROW),
        b("row_slot_ids", p.REQUEST_SLOT, padding=-1),
        b("row_generations", p.REQUEST_GENERATION),
        b("live_rows", p.LIVE_ROWS, p.SCALAR),
        b("sampling_seed", p.SAMPLING_SEED),
        b("image_width", p.IMAGE_WIDTH),
        b("image_height", p.IMAGE_HEIGHT),
        b("video_frames", p.VIDEO_FRAMES),
        b("diffusion_step_count", p.DIFFUSION_STEP_COUNT),
    ]
    if kind == "diffusion_encode":
        values += [
            b("token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN),
            b("query_lengths", p.QUERY_LENGTH),
            b("prefill_positions", p.PROMPT_POSITION, p.PACKED_TOKEN),
            b("vision_token_indices", p.IMAGE_FEATURE_INDEX, p.PACKED_TOKEN, padding=-1),
            b("vision_feature_slot", p.IMAGE_FEATURE_SLOT, p.SCALAR, padding=-1),
        ]
    elif kind == "diffusion_denoise":
        values += [
            b("diffusion_step_index", p.DIFFUSION_STEP_INDEX),
        ]
    result = {v["buffer"]: v for v in values}
    if isinstance(core_parameters, dict):
        items = list(core_parameters.items())
    else:
        items = []
        for entry in core_parameters:
            if isinstance(entry, dict):
                param_name = entry.get("name")
                if not isinstance(param_name, str) or not param_name:
                    raise ValueError("core parameter entry requires a nonempty string name")
                items.append((param_name, param_name))
            elif isinstance(entry, str) and entry:
                items.append((entry, entry))
            else:
                raise ValueError("core_parameters entries must be nonempty strings or core_parameter dicts")
    for buffer_name, param_name in items:
        if not isinstance(buffer_name, str) or not buffer_name or not isinstance(param_name, str) or not param_name:
            raise ValueError("core parameter buffer and parameter names must be nonempty strings")
        if buffer_name in result:
            raise ValueError(f"core parameter buffer {buffer_name!r} collides with a diffusion input")
        result[buffer_name] = b(buffer_name, p.CORE_PARAMETER, core_parameter_indexing, parameter=param_name)
    return result


def graph_contracts(signatures, inputs, *, continuation, pending=None, cursor=None, rows=1,
                    embedding_tables=(), outputs=None, buffers=None):
    """Bind semantic uploads and outputs to the captured catalog; omitted transfers retain device bytes."""
    result = []
    for name, signature in signatures.items():
        kind = signature.kind
        selected = dict(inputs[kind])
        if kind == "speculative" and "speculative_prefix_limits" in signature.inputs:
            selected["speculative_prefix_limits"] = binding("speculative_prefix_limits", p.SPECULATIVE_PREFIX_LIMIT)
        values = [selected[field] for field in signature.inputs if field in selected]
        states = (
            []
            if kind in ("vision", "audio_encode") or continuation is None
            else [dict(view=continuation, access=p.READ_WRITE)]
        )
        if pending is not None and kind not in ("snapshot", "vision", "audio_encode", *_DIFFUSION_KINDS):
            states.append(dict(view=pending, access=p.WRITE if kind in ("init", "restore") else p.READ_WRITE))
        if outputs is not None and name in outputs:
            graph_outputs = list(outputs[name])
        elif buffers is not None and kind in _TEXT_FORWARD_KINDS:
            graph_outputs = text_outputs(
                kind,
                logprobs="completion_logprobs" in buffers,
                prompt_logprobs="prompt_logprobs" in buffers,
            )
        else:
            graph_outputs = []
        result.append(dict(graph=name, kind=p.GraphOperation.Value(kind.upper()), inputs=values, outputs=graph_outputs,
            state=states, tuned_bindings=[],
            state_rows_per_request=signature.token_capacity if rows is None and kind == "speculative" else (rows or 1),
            draft_cursor=cursor if signature.speculation_enabled and kind in ("speculative", "mixed") else None,
            embedding_tables=list(embedding_tables) if kind in (
                "prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed") else [],
            pending_token=pending if kind not in ("init", "restore", "snapshot", "vision", "audio_encode", *_DIFFUSION_KINDS) else None))
    return result


def _tool_parser_kind(tools):
    if isinstance(tools, str):
        try:
            value = p.ToolParserKind.Value(tools)
        except ValueError as error:
            raise ValueError(f"unsupported ToolParserKind {tools!r}") from error
    elif _is_int(tools):
        value = int(tools)
    else:
        raise ValueError(f"unsupported ToolParserKind {tools!r}")
    if value == 0 or value not in p.ToolParserKind.values():
        raise ValueError(f"unsupported ToolParserKind {tools!r}")
    return value


def frontend(*, tools, assistant_marker, message_end_markers, prefix_boundary, wrapping_newlines=0,
             tag_separator="", tool_open="", tool_close="", args_marker="", call_id_marker="",
             reasoning_open="<think>", reasoning_close="</think>", terminal_markers=(),
             image_preparation=None, image_layout=None, position_dimensions=0, rejected_tokens=(),
             image_tokens=None, speech=None):
    tools_kind = _tool_parser_kind(tools)
    if not reasoning_open or not reasoning_close or reasoning_open == reasoning_close:
        raise ValueError("reasoning_open and reasoning_close must be nonempty and distinct")
    if tools_kind == p.DELIMITED_ARGS_JSON:
        if not tool_open or not args_marker or tool_close:
            raise ValueError("DELIMITED_ARGS_JSON requires nonempty tool_open and args_marker and empty tool_close")
        markers = [tool_open, args_marker] + ([call_id_marker] if call_id_marker else [])
        if len(set(markers)) != len(markers):
            raise ValueError("tool_open, args_marker, and call_id_marker must be distinct")
        if any(marker in (reasoning_open, reasoning_close) for marker in markers):
            raise ValueError("reasoning delimiters must be distinct from delimited-args tool markers")
    elif tools_kind == p.TAGGED_JSON:
        if args_marker or call_id_marker:
            raise ValueError("args_marker and call_id_marker are only valid for DELIMITED_ARGS_JSON")
        if not tool_open or not tool_close or tool_open == tool_close:
            raise ValueError("TAGGED_JSON requires nonempty distinct tool_open and tool_close")
    else:
        if tool_open or tool_close or args_marker or call_id_marker:
            raise ValueError("custom tool delimiters require TAGGED_JSON or DELIMITED_ARGS_JSON")
    tool_spec = dict(kind=tools_kind, wrapping_newlines=wrapping_newlines, tag_separator=tag_separator)
    if tool_open:
        tool_spec["open"] = tool_open
    if tool_close:
        tool_spec["close"] = tool_close
    if args_marker:
        tool_spec["args_marker"] = args_marker
    if call_id_marker:
        tool_spec["call_id_marker"] = call_id_marker
    return dict(tools=tool_spec,
        reasoning=dict(kind=p.THINK_TAGS, open=reasoning_open, close=reasoning_close,
                       wrapping_newlines=wrapping_newlines, terminal_markers=list(terminal_markers)),
        image_preparation=image_preparation, image_layout=image_layout, position_dimensions=position_dimensions,
        rejected_tokens=list(rejected_tokens), assistant_marker=assistant_marker,
        message_end_markers=list(message_end_markers), prefix_boundary=prefix_boundary, image_tokens=image_tokens,
        **({"speech": speech} if speech is not None else {}))


def prefix_boundary(roles, *, append_role=None, minimum_messages=1, required_start="", required_end="", required_marker=""):
    return dict(roles=list(roles), append_role=append_role, continue_final_message=append_role is not None,
        minimum_messages=minimum_messages, required_start=required_start, required_end=required_end,
        required_marker=required_marker)


def core_parameter(name, default, *, minimum=None, maximum=None):
    """Declare one named per-request FP32 core parameter."""
    if not isinstance(name, str) or not name:
        raise ValueError("core parameter name must be a nonempty string")
    default_value = wire_fp32(default, f"core parameter {name!r} default")
    if (minimum is None) != (maximum is None):
        raise ValueError("core parameter range requires both minimum and maximum")
    result = dict(name=name, default_value=default_value)
    if minimum is not None:
        min_value = wire_fp32(minimum, f"core parameter {name!r} minimum")
        max_value = wire_fp32(maximum, f"core parameter {name!r} maximum")
        if min_value > max_value or not min_value <= default_value <= max_value:
            raise ValueError(
                f"core parameter {name!r} range [{min_value}, {max_value}] must contain default {default_value}")
        result["range"] = dict(min=min_value, max=max_value)
    return result


def diffusion_frontend(*, position_dimensions=0, rejected_tokens=()):
    """Minimal FrontendContract for text-to-image diffusion cores."""
    if position_dimensions not in (0, 3):
        raise ValueError("position_dimensions must be 0 or 3")
    return dict(
        tools=None,
        reasoning=None,
        image_preparation=None,
        image_layout=None,
        position_dimensions=position_dimensions,
        rejected_tokens=list(rejected_tokens),
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
        image_tokens=None,
    )


def speech_frontend(*, languages=(), default_language="", supports_instructions=False):
    """Speech frontend metadata declaring languages and style instruction support."""
    return dict(
        languages=list(languages),
        default_language=default_language,
        supports_instructions=bool(supports_instructions),
    )


def audio_input_capacity(*, sample_rate, channels=1, max_samples, feature_slots=0, supports_ref_text=False):
    """Reference audio input capacity for zero-shot voice cloning."""
    return dict(
        feature_slots=int(feature_slots),
        sample_rate=int(sample_rate),
        channels=int(channels),
        max_samples=int(max_samples),
        supports_ref_text=bool(supports_ref_text),
    )


def model_contract(*, vocabulary=0, input_vocabulary=None, vision=None, audio_input=None, page_tokens=0, page_tables=(), graphs,
                   frontend, regions=(), codec_layout=None, core_parameters=(), iteration_bounds=None):
    """Build a version-3 `ModelContract` dict.

    `Bracketed` vision recipes whose per-patch float width differs from the legacy `1176`
    default (for example `768` for Gemma 4) must set `vision["patch_features"]`.
    """
    resolved_input_vocabulary = vocabulary if input_vocabulary is None else input_vocabulary
    has_text = any(graph.get("kind") in _TEXT_FORWARD_GRAPH_OPS for graph in graphs)
    has_diffusion = any(graph.get("kind") in _DIFFUSION_GRAPH_OPS for graph in graphs)
    if (iteration_bounds is not None) != has_diffusion:
        if has_diffusion:
            raise ValueError("diffusion model_contract requires iteration_bounds")
        raise ValueError("iteration_bounds is only valid on a diffusion model_contract")
    if has_text or not has_diffusion:
        if not vocabulary or not page_tokens:
            raise ValueError("text-generation model_contract requires positive vocabulary and page_tokens")
    if has_diffusion:
        if not resolved_input_vocabulary:
            raise ValueError("diffusion model_contract requires positive input_vocabulary")
        if page_tokens == 0 and page_tables:
            raise ValueError("page_tables requires positive page_tokens")
    if resolved_input_vocabulary < vocabulary:
        raise ValueError("input_vocabulary must be at least vocabulary")
    result = dict(version=3, vocabulary=vocabulary, input_vocabulary=resolved_input_vocabulary,
        vision={"feature_slots": 0, "patch_features": 0,
                **(vision or dict(features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[]))},
        cache=dict(page_tokens=page_tokens, page_tables=list(page_tables), regions=list(regions),
                   **({"codec_layout": codec_layout} if codec_layout else {})), graphs=graphs, frontend=frontend)
    if core_parameters:
        result["core_parameters"] = list(core_parameters)
    if iteration_bounds is not None:
        result["iteration_bounds"] = iteration_bounds
    if audio_input is not None:
        result["audio_input"] = audio_input
    return result


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_codec_encoding(value, *, offset, length, label):
    if not _is_int(value):
        raise ValueError(f"codec encoding for {label} must be an integer CodecEncoding")
    raw_encoding = int(value)
    try:
        encoding = CodecEncoding(raw_encoding)
    except ValueError as error:
        raise ValueError(f"unsupported codec encoding {raw_encoding} for {label}") from error
    if not _is_int(offset) or int(offset) < 0:
        raise ValueError(f"codec field offset for {label} must be a nonnegative integer")
    if not _is_int(length) or int(length) <= 0:
        raise ValueError(f"codec field length for {label} must be a positive integer")
    offset_int = int(offset)
    length_int = int(length)
    if length_int % encoding.block_bytes != 0:
        raise ValueError(
            f"codec field {label} length {length_int} is not a multiple of "
            f"{encoding.name} block size {encoding.block_bytes}"
        )
    if offset_int % encoding.offset_alignment != 0:
        raise ValueError(
            f"codec field {label} offset {offset_int} is not aligned to "
            f"{encoding.offset_alignment} bytes for {encoding.name}"
        )
    return int(encoding)


def default_field_encoding(name, dtype, shape):
    """Conservative lossless encoding for standard continuation and BF16 fields.

    Recipes with model-specific FP8, FP4, or packed uint8 KV/latent planes can
    classify those planes first and delegate remaining fields here.
    """
    dtype_name = str(dtype)
    dims = tuple(shape)
    if name.endswith(".recurrent") and dtype_name == "torch.float32" and dims[-2:] == (128, 128):
        return CodecEncoding.FLOAT32_MATRIX_128
    if dtype_name == "torch.bfloat16":
        if (name.endswith(".convolution") or name.endswith("_convolution")) and dims and dims[-1] in (10, 16):
            return CodecEncoding.CONVOLUTION_20 if dims[-1] == 10 else CodecEncoding.CONVOLUTION_32
        return CodecEncoding.BFLOAT16
    return CodecEncoding.BYTES


def codec_layout(pool, regions, buffers, *, field_encoding=None, state_buffer=None):
    """Serialize the recipe's encoding for each contiguous checkpoint field.

    Continuation-state entries in ``regions`` (``kind == CONTINUATION_STATE``)
    are skipped from the paged-plane loop and select the buffer name for
    ``pool.layout.regions`` when ``state_buffer`` is omitted.
    """
    if state_buffer is not None and (not isinstance(state_buffer, str) or not state_buffer):
        raise ValueError("state_buffer must be a nonempty string")
    row_regions = getattr(pool.layout, "regions", ())
    if field_encoding is None or not row_regions:
        return None
    continuation_buffer = None
    page_regions = []
    for region in regions:
        if region.get("kind") == p.CONTINUATION_STATE:
            view = region["storage"]
            if view.get("offset", 0) or view["nbytes"] != view["stride"]:
                return None
            buf = view["buffer"]
            if continuation_buffer is not None and continuation_buffer != buf:
                raise ValueError(
                    f"conflicting CONTINUATION_STATE buffers: {continuation_buffer!r} and {buf!r}"
                )
            continuation_buffer = buf
        else:
            page_regions.append(region)
    if state_buffer is not None and continuation_buffer is not None and state_buffer != continuation_buffer:
        raise ValueError(
            f"state_buffer {state_buffer!r} disagrees with CONTINUATION_STATE buffer {continuation_buffer!r}"
        )
    row_buffer = state_buffer or continuation_buffer or "state_pool"
    row_bytes = getattr(pool.layout, "row_bytes", None)
    fields = []
    previous_end = 0
    for r in sorted(row_regions, key=lambda item: item.offset):
        if not _is_int(r.offset) or not _is_int(r.nbytes):
            raise ValueError(f"continuation state region {r.name!r} requires integer offset and nbytes")
        r_offset = int(r.offset)
        r_nbytes = int(r.nbytes)
        if r_offset < previous_end or r_nbytes <= 0:
            raise ValueError(f"continuation state region {r.name!r} has invalid or overlapping extent")
        if row_bytes is not None and r_offset + r_nbytes > row_bytes:
            raise ValueError(f"continuation state region {r.name!r} exceeds row_bytes {row_bytes}")
        encoding = _validate_codec_encoding(
            field_encoding(r.name, r.dtype, r.shape),
            offset=r_offset,
            length=r_nbytes,
            label=f"{row_buffer}:{r.name}",
        )
        fields.append(dict(buffer=row_buffer, offset=r_offset, length=r_nbytes, encoding=encoding))
        previous_end = r_offset + r_nbytes
    seen_buffers = set()
    for region in page_regions:
        view = region["storage"]
        name = view["buffer"]
        if name == row_buffer:
            raise ValueError(f"paged codec field {name!r} collides with continuation state buffer")
        if name in seen_buffers:
            raise ValueError(f"duplicate codec layout buffer {name!r}")
        seen_buffers.add(name)
        tensor = buffers[name]
        if view["offset"] or not tensor[0].is_contiguous():
            return None
        length = tensor[0].numel() * tensor.element_size()
        if length == 0 or length > view["stride"] or view["nbytes"] != view["stride"]:
            return None
        encoding = _validate_codec_encoding(
            field_encoding(name, tensor.dtype, tensor.shape[1:]),
            offset=0,
            length=length,
            label=name,
        )
        fields.append(dict(buffer=name, offset=0, length=length, encoding=encoding))
    return dict(revision=1, fields=fields)


def vision_inputs(fields):
    return {name: binding(name, p.REQUEST_SLOT if name == "vision_slot" else
                         p.REQUEST_GENERATION if name == "vision_generation" else
                         p.IMAGE_FEATURE_SLOT if name == "vision_feature_slot" else p.IMAGE_TENSOR,
                         p.SCALAR, tensor=name) for name in fields}


def audio_encode_inputs(fields):
    return {name: binding(name, p.REQUEST_SLOT if name == "audio_slot" else
                         p.REQUEST_GENERATION if name == "audio_generation" else
                         p.AUDIO_FEATURE_SLOT if name == "audio_feature_slot" else
                         p.AUDIO_LENGTH if name == "audio_length" else p.AUDIO_TENSOR,
                         p.SCALAR, tensor=name) for name in fields}


def history_region(buffers, name, tensor, kind, *, tokens_per_record=1, window_tokens=0,
                   replicated=False):
    """Register a physical history plane with one leading row per cache unit.

    `replicated=True` declares that the plane holds identical bytes on every local
    tensor-parallel rank, which lets Helios share one host-VMM allocation across ranks.
    """
    if type(replicated) is not bool:
        raise ValueError("history region replicated must be a bool")
    buffers[name] = tensor
    stride = tensor.stride(0) * tensor.element_size()
    return dict(kind=kind, storage=state_view(name, stride),
                tokens_per_record=tokens_per_record, window_tokens=window_tokens,
                replicated=replicated)
