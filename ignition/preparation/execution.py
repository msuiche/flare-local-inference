# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Typed graph I/O metadata for the native two-frame execution ABI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from ignition.components.capacity import MAX_CONCURRENCY, request_capacity
from ignition.components.completion import validate_completion_buffers

from .graphs import PreparedGraphBundle


_DIFFUSION_KINDS = ("diffusion_encode", "diffusion_denoise", "diffusion_decode")
_RESERVED_OUTPUT_BUFFERS = frozenset({
    "frame_index",
    "submission_sequence",
    "completion_records",
    "completion_logprobs",
    "prompt_logprobs",
    "proposal_confidence",
    "completion_speculative_survival",
    "readiness_timestamps",
})


@dataclass(frozen=True)
class OutputReadback:
    """Registered device buffer copied back to the host when a graph completes."""

    buffer_name: str
    rank_zero_only: bool = True

    def __post_init__(self):
        if not isinstance(self.buffer_name, str) or not self.buffer_name.strip():
            raise ValueError("output readback requires a nonempty buffer_name")
        if type(self.rank_zero_only) is not bool:
            raise TypeError("output readback rank_zero_only must be a bool")


@dataclass(frozen=True)
class GrammarDeliverySpec:
    """Asynchronous mid-graph grammar proposal mailbox and compact mask channel."""

    mailbox_buffer: str
    row_mask_index_buffer: str
    masks_buffer: str
    ready_event: str
    max_packed_rows: int
    mask_words: int
    commit_token_capacity: int = 8
    readiness_interval: int | None = None

    def __post_init__(self):
        for name in ("mailbox_buffer", "row_mask_index_buffer", "masks_buffer", "ready_event"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"grammar delivery requires a nonempty {name}")
        if len({self.mailbox_buffer, self.row_mask_index_buffer, self.masks_buffer}) != 3:
            raise ValueError("grammar delivery buffers must be distinct")
        for name in ("max_packed_rows", "mask_words", "commit_token_capacity"):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < (1 << 32):
                raise ValueError(f"grammar delivery {name} must be a positive uint32")
        if self.readiness_interval is not None and (
            type(self.readiness_interval) is not int or not 0 <= self.readiness_interval < 64
        ):
            raise ValueError("grammar delivery readiness_interval must be in [0, 63]")

    def to_manifest_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "mailbox_buffer": self.mailbox_buffer,
            "row_mask_index_buffer": self.row_mask_index_buffer,
            "masks_buffer": self.masks_buffer,
            "ready_event": self.ready_event,
            "max_packed_rows": self.max_packed_rows,
            "mask_words": self.mask_words,
            "commit_token_capacity": self.commit_token_capacity,
        }
        if self.readiness_interval is not None:
            result["readiness_interval"] = self.readiness_interval
        return result


@dataclass(frozen=True)
class GraphSignature:
    kind: str
    batch_capacity: int
    token_capacity: int
    inputs: tuple[str, ...] = ()
    sampling_mode: str = "general"
    speculation_enabled: bool | None = None
    prefill_capacity: int = 0
    packed_token_capacity: int = 0
    draft_tokens: int | None = None
    confidence_width: int = 0
    output_bindings: tuple[OutputReadback, ...] = ()
    grammar_delivery: bool = False

    def __post_init__(self):
        if self.kind not in ("init", "restore", "snapshot", "prefill", "terminal_prefill", "scored_prefill",
                             "decode", "resume", "vision", "audio_encode", "speculative", "mixed", *_DIFFUSION_KINDS):
            raise ValueError("unknown prepared graph operation")
        if self.kind == "scored_prefill" and (self.batch_capacity != 1
                or self.token_capacity < 64 or self.token_capacity % 64
                or "prompt_target_tokens" not in self.inputs):
            raise ValueError("scored prefill requires aligned prompt rows and next-token targets")
        if "prompt_logprobs" in self.inputs:
            raise ValueError("prompt logprob outputs cannot be uploaded")
        if self.sampling_mode != "general":
            raise ValueError("graphs use the general stochastic sampling path")
        if self.speculation_enabled is not None and type(self.speculation_enabled) is not bool:
            raise TypeError("graph speculation mode must be a boolean or None")
        if self.kind == "speculative" and self.speculation_enabled is False:
            raise ValueError("speculative graphs require speculation")
        if self.kind == "decode" and self.speculation_enabled is True:
            raise ValueError("ordinary decode graphs require disabled speculation")
        if self.kind in _DIFFUSION_KINDS and self.speculation_enabled is True:
            raise ValueError("diffusion graphs cannot enable speculation")
        if type(self.grammar_delivery) is not bool:
            raise TypeError("graph grammar_delivery must be a bool")
        if self.grammar_delivery and self.kind not in (
            "prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "mixed"
        ):
            raise ValueError("only text-forward graphs may declare grammar_delivery")
        if any(type(value) is not int or value <= 0 for value in (self.batch_capacity, self.token_capacity)):
            raise ValueError("graph capacities must be positive integers")
        if self.kind in _DIFFUSION_KINDS and not 1 <= self.batch_capacity <= MAX_CONCURRENCY:
            raise ValueError(f"diffusion graphs require batch capacities in [1, {MAX_CONCURRENCY}]")
        if not isinstance(self.output_bindings, tuple) or any(
            not isinstance(binding, OutputReadback) for binding in self.output_bindings
        ):
            raise TypeError("output_bindings must be a tuple of OutputReadback objects")
        output_names = [binding.buffer_name for binding in self.output_bindings]
        if len(set(output_names)) != len(output_names):
            raise ValueError("graph output_bindings buffer names must be unique")
        for output_name in output_names:
            if output_name in _RESERVED_OUTPUT_BUFFERS:
                raise ValueError(f"output_binding cannot alias reserved buffer {output_name!r}")
            if output_name in self.inputs:
                raise ValueError(f"output_binding {output_name!r} cannot be listed in graph inputs")
        if self.kind == "diffusion_decode" and not self.output_bindings:
            raise ValueError("diffusion_decode graphs require at least one output_binding")
        if self.kind == "speculative" and (
                not 1 <= self.batch_capacity <= MAX_CONCURRENCY or not 1 <= self.token_capacity < 1 << 31):
            raise ValueError(f"speculative graphs require batch capacities in [1, {MAX_CONCURRENCY}] and positive Int32 verification widths")
        if type(self.prefill_capacity) is not int or self.prefill_capacity < 0:
            raise ValueError("prefill capacity must be a nonnegative integer")
        if self.kind == "mixed":
            if (not 2 <= self.batch_capacity <= MAX_CONCURRENCY
                    or not 1 <= self.token_capacity < 1 << 31
                    or self.prefill_capacity < 64 or self.prefill_capacity % 64
                    or self.prefill_capacity + (self.batch_capacity - 1) * self.token_capacity >= 1 << 31
                    or self.speculation_enabled is None
                    or (not self.speculation_enabled and self.token_capacity != 1)):
                raise ValueError("mixed graphs require a prompt capacity, at least two rows, and an explicit decode mode")
            if "prefill_row" not in self.inputs:
                raise ValueError("mixed graphs require the prefill_row input")
            if self.speculation_enabled:
                depth = self.token_capacity - 1 if self.draft_tokens is None else self.draft_tokens
                if (type(depth) is not int or not 0 <= depth < (1 << 31) - 1
                        or (self.token_capacity == 1 and depth != 0)):
                    raise ValueError("speculative mixed graphs require nonnegative Int32 draft depth and width-one graphs require zero")
                object.__setattr__(self, "draft_tokens", depth)
            elif self.draft_tokens is not None:
                raise ValueError("draft depth requires a speculation-enabled graph")
        elif self.prefill_capacity:
            raise ValueError("only mixed graphs declare a separate prefill capacity")
        if type(self.packed_token_capacity) is not int or self.packed_token_capacity < 0:
            raise ValueError("packed token capacity must be a nonnegative integer")
        if self.kind in ("prefill", "terminal_prefill") and self.batch_capacity >= 2:
            if (not 2 <= self.batch_capacity <= MAX_CONCURRENCY
                    or self.packed_token_capacity < 64
                    or self.packed_token_capacity % 64
                    or self.packed_token_capacity >= 1 << 31
                    or self.token_capacity > self.packed_token_capacity
                    or not self.batch_capacity <= self.packed_token_capacity <= self.batch_capacity * self.token_capacity):
                raise ValueError(
                    "packed prefill graphs require aligned total token capacity within the batch and per-request bounds"
                )
            if any(name in self.inputs for name in (
                    "vision_token_indices", "vision_feature_slot", "vision_left", "vision_right")):
                raise ValueError("packed prefill graphs do not support vision inputs")
        elif self.packed_token_capacity and (
                self.kind != "speculative"
                or not self.batch_capacity <= self.packed_token_capacity <= self.batch_capacity * self.token_capacity):
            raise ValueError("packed verification capacity must fit the batch and per-request prefix bounds")
        if self.kind == "speculative":
            if "speculative_prefix_limits" in self.inputs and (
                    type(self.draft_tokens) is not int or self.draft_tokens < 0 or not self.packed_token_capacity):
                raise ValueError("device prefix allocation requires explicit nonnegative draft depth and positive target capacity")
            depth = self.token_capacity - 1 if self.draft_tokens is None else self.draft_tokens
            packed = self.batch_capacity * self.token_capacity if not self.packed_token_capacity else self.packed_token_capacity
            if type(depth) is not int or not 0 <= depth < (1 << 31) - 1 or (self.token_capacity == 1 and depth != 0):
                raise ValueError("speculative rounds require nonnegative Int32 draft depth and width-one rounds require zero")
            object.__setattr__(self, "draft_tokens", depth)
            object.__setattr__(self, "packed_token_capacity", packed)
            if "query_lengths" in self.inputs and "speculative_prefix_limits" in self.inputs:
                raise ValueError("speculative rounds cannot bind both query lengths and prefix limits")
        elif self.draft_tokens is not None and not (
                self.kind == "mixed" and self.speculation_enabled is True):
            raise ValueError("draft depth requires a speculative graph")
        if (type(self.confidence_width) is not int or self.confidence_width < 0
                or (self.confidence_width and (self.kind != "speculative"
                    or self.confidence_width != self.draft_tokens))):
            raise ValueError("confidence width must equal the producing round's draft depth")
        if len(set(self.inputs)) != len(self.inputs):
            raise ValueError("graph input names must be unique")
        object.__setattr__(self, "inputs", tuple(field for field in self.inputs
            if not (self.kind in ("decode", "speculative") and field == "token_ids")))
        if any(name in self.inputs for name in ("frame_index", "submission_sequence", "completion_records",
                                               "completion_logprobs", "logprob_requested", "logprob_token_ids",
                                               "logprob_token_id_counts", "readiness_timestamps",
                                               "completion_speculative_survival")):
            raise ValueError("reserved execution buffers are bound automatically")


@dataclass(frozen=True)
class TunedBinding:
    buffer: str
    tuning_graph: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() for value in (self.buffer, self.tuning_graph)):
            raise ValueError("tuned bindings require buffer and tuning graph names")


@dataclass(frozen=True)
class TuningGraph:
    graph: Any
    outputs: tuple[str, ...]
    status_buffer: str

    def __post_init__(self):
        if not self.outputs or len(set(self.outputs)) != len(self.outputs):
            raise ValueError("tuning graphs require distinct persistent outputs")
        if self.status_buffer in self.outputs:
            raise ValueError("tuning status must be separate from selected outputs")


@dataclass(frozen=True)
class PersistentWorker:
    """Dedicated background worker graph launched once on a partitioned CUDA green context."""

    name: str
    graph: Any
    worker_sm_count: int
    stop_flag_buffer: str
    stop_flag_offset: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("persistent worker requires a nonempty graph name")
        if type(self.worker_sm_count) is not int or not 0 < self.worker_sm_count < (1 << 32):
            raise ValueError("persistent worker requires a positive uint32 worker_sm_count")
        if not isinstance(self.stop_flag_buffer, str) or not self.stop_flag_buffer.strip():
            raise ValueError("persistent worker requires a stop_flag_buffer name")
        if type(self.stop_flag_offset) is not int or self.stop_flag_offset < 0 or self.stop_flag_offset % 4:
            raise ValueError("persistent worker stop_flag_offset must be a nonnegative 4-byte-aligned integer")


def set_graph_instantiation_flags(graph, flags: int | None) -> int | None:
    """Attach or clear validated CUDA graph instantiation flags on a recorded retained graph.

    Must be called after ``record_export_graph`` / ``capture_forwards`` (which resets prior
    overrides before recording). When ``flags`` is an integer bitmask, validates that ``graph``
    retains a live CUDA graph template (rejecting ``RecordedExportGraph`` and post-release
    metadata wrappers) and ORs ``flags`` with any permitted flags already on the instantiated
    executable so flags such as ``AUTO_FREE_ON_LAUNCH`` are preserved. Passing ``None`` clears
    any explicit override.
    """
    from .runtime_core import (
        _validated_executable_instantiation_flags,
        validate_instantiation_flags,
        validate_retained_template,
    )

    if flags is None:
        if hasattr(graph, "_flare_instantiation_flags"):
            delattr(graph, "_flare_instantiation_flags")
        return None
    validate_instantiation_flags(flags)
    validate_retained_template(graph)
    prior_flags = 0
    raw_exec = getattr(graph, "raw_cuda_graph_exec", None)
    if callable(raw_exec):
        try:
            has_exec = bool(int(raw_exec()))
        except RuntimeError:
            has_exec = False
        if has_exec:
            prior_flags = _validated_executable_instantiation_flags(graph)
    combined = prior_flags | flags
    graph._flare_instantiation_flags = combined
    return combined


def graph_instantiation_flags(graph) -> int | None:
    """Return the CUDA graph instantiation flags override recorded on ``graph``, or ``None`` when unset."""
    flags = getattr(graph, "_flare_instantiation_flags", None)
    return None if flags is None else int(flags)


def reject_in_process_async_transfers(channels) -> None:
    """Reject in-process execution when async transfer channels require native core serving."""
    if channels:
        raise ValueError(
            "async transfer channels require native core serving (export a core and serve with flare run)"
        )


@dataclass(frozen=True)
class AsyncTransferChannel:
    """Stateless async extent-copy channel driven by a mapped-host command ring."""

    name: str
    device_pool: str
    control_buffer: str
    control_offset: int = 0
    control_bytes: int = 0
    device_completions_buffer: str | None = None
    device_completions_offset: int = 0
    completion_slots: int = 64
    ring_capacity: int = 64
    max_host_pool_bytes: int = 0
    alignment: int = 4096
    extent_directory: str = ""
    extent_segments: tuple[str, ...] = ()
    extent_segment_names: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("async transfer channel requires a nonempty name")
        if not isinstance(self.device_pool, str) or not self.device_pool.strip():
            raise ValueError("async transfer channel requires a nonempty device_pool name")
        if not isinstance(self.control_buffer, str) or not self.control_buffer.strip():
            raise ValueError("async transfer channel requires a nonempty control_buffer name")
        if type(self.control_offset) is not int or self.control_offset < 0 or self.control_offset % 64:
            raise ValueError("async transfer control_offset must be nonnegative and 64-byte aligned")
        if type(self.control_bytes) is not int or self.control_bytes < 0:
            raise ValueError("async transfer control_bytes must be a nonnegative integer")
        if self.device_completions_buffer is not None and (
            not isinstance(self.device_completions_buffer, str) or not self.device_completions_buffer.strip()
        ):
            raise ValueError("async transfer device_completions_buffer must be a nonempty name or None")
        if (
            type(self.device_completions_offset) is not int
            or self.device_completions_offset < 0
            or self.device_completions_offset % 8
        ):
            raise ValueError("async transfer device_completions_offset must be nonnegative and 8-byte aligned")
        if type(self.completion_slots) is not int or not 0 < self.completion_slots < (1 << 32):
            raise ValueError("async transfer completion_slots must be a positive uint32")
        if (
            type(self.ring_capacity) is not int
            or not 16 <= self.ring_capacity <= 4096
            or (self.ring_capacity & (self.ring_capacity - 1)) != 0
        ):
            raise ValueError("async transfer ring_capacity must be a power of two in [16, 4096]")
        if type(self.max_host_pool_bytes) is not int or not 0 <= self.max_host_pool_bytes < (1 << 64):
            raise ValueError("async transfer max_host_pool_bytes must be a uint64")
        if (
            type(self.alignment) is not int
            or self.alignment < 4096
            or self.alignment >= (1 << 32)
            or (self.alignment & (self.alignment - 1)) != 0
        ):
            raise ValueError("async transfer alignment must be a power of two >= 4096")
        if bool(self.extent_directory) != bool(self.extent_segments):
            raise ValueError("async transfer extent_directory and extent_segments must be set together")
        if self.extent_directory and self.alignment > 4096:
            raise ValueError(
                f"async transfer alignment {self.alignment} exceeds core container alignment 4096 "
                "for external extents"
            )
        if self.extent_segment_names and len(self.extent_segment_names) != len(self.extent_segments):
            raise ValueError("async transfer extent_segment_names must match extent_segments length")


@dataclass(frozen=True)
class StridedFieldSpec:
    """One tensor slice scattered from each fixed-stride record of a shared file payload."""

    address: int
    destination_stride: int
    source_offset: int
    nbytes: int
    inner_count: int = 1
    inner_source_stride: int = 0
    inner_destination_stride: int = 0

    def __post_init__(self):
        if type(self.address) is not int or self.address <= 0:
            raise ValueError("strided field address must be a positive integer")
        if type(self.nbytes) is not int or self.nbytes <= 0:
            raise ValueError("strided field nbytes must be a positive integer")
        if type(self.source_offset) is not int or self.source_offset < 0:
            raise ValueError("strided field source_offset must be nonnegative")
        if type(self.inner_count) is not int or self.inner_count < 0:
            raise ValueError("strided field inner_count must be a nonnegative integer")
        if type(self.inner_source_stride) is not int or self.inner_source_stride < 0:
            raise ValueError("strided field inner_source_stride must be nonnegative")
        if type(self.inner_destination_stride) is not int or self.inner_destination_stride < 0:
            raise ValueError("strided field inner_destination_stride must be nonnegative")
        if self.inner_count <= 1:
            if self.inner_source_stride != 0 or self.inner_destination_stride != 0:
                raise ValueError("strided field inner strides must be 0 when inner_count <= 1")
            inner_dst_span = self.nbytes
        else:
            if self.inner_source_stride < self.nbytes:
                raise ValueError("strided field inner_source_stride must be >= nbytes")
            if self.inner_destination_stride < self.nbytes:
                raise ValueError("strided field inner_destination_stride must be >= nbytes")
            inner_dst_span = (self.inner_count - 1) * self.inner_destination_stride + self.nbytes
        if type(self.destination_stride) is not int or self.destination_stride < inner_dst_span:
            raise ValueError("strided field destination_stride must cover its inner span")


@dataclass(frozen=True)
class StridedInitializerSpec:
    """File-backed fixed-stride record table scattered into resident GPU/host allocations at load."""

    source_path: str
    record_stride: int
    record_count: int
    fields: tuple[StridedFieldSpec, ...]
    source_offset: int = 0
    payload_name: str | None = None

    def __post_init__(self):
        if not isinstance(self.source_path, str) or not self.source_path.strip():
            raise ValueError("strided initializer requires a nonempty source_path")
        if type(self.source_offset) is not int or self.source_offset < 0:
            raise ValueError("strided initializer source_offset must be nonnegative")
        if type(self.record_stride) is not int or self.record_stride <= 0:
            raise ValueError("strided initializer record_stride must be positive")
        if type(self.record_count) is not int or self.record_count <= 0:
            raise ValueError("strided initializer record_count must be positive")
        if not self.fields or any(not isinstance(f, StridedFieldSpec) for f in self.fields):
            raise ValueError("strided initializer requires at least one StridedFieldSpec")
        for f in self.fields:
            inner_src_span = (
                f.nbytes
                if f.inner_count <= 1
                else (f.inner_count - 1) * f.inner_source_stride + f.nbytes
            )
            if f.source_offset + inner_src_span > self.record_stride:
                raise ValueError("strided field source range exceeds record_stride")

    def to_native_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_offset": self.source_offset,
            "record_stride": self.record_stride,
            "record_count": self.record_count,
            "fields": [
                {
                    "address": f.address,
                    "destination_stride": f.destination_stride,
                    "source_offset": f.source_offset,
                    "nbytes": f.nbytes,
                    **(
                        {
                            "inner_count": f.inner_count,
                            "inner_source_stride": f.inner_source_stride,
                            "inner_destination_stride": f.inner_destination_stride,
                        }
                        if f.inner_count > 1
                        else {}
                    ),
                }
                for f in self.fields
            ],
            "payload_name": self.payload_name,
        }


class PreparedExecution(PreparedGraphBundle):
    """Retain immutable graph ownership and export the matching native ABI.

    Graph I/O and declared persistent-state views belong in ``buffers``. Their
    storage owners, packed weights, and graph scratch belong in ``resources``. Native
    validation rejects overlapping I/O spans, incompatible graph capacities,
    and malformed reserved buffers before its worker becomes ready.
    """

    def __init__(self, *, signatures: Mapping[str, GraphSignature], max_active: int = 4,
                 estimated_durations_ns=None, export_zero_ranges=(), export_events=None,
                 tuning_graphs=None, tuned_bindings=None, persistent_workers=(),
                 async_transfers=(), grammar_delivery: object | None = None,
                 strided_initializers=(), deployment_id: str | None = None,
                 **kwargs):
        from ignition.components.grammar_delivery import GrammarDeliveryState

        gd_state = None
        if isinstance(grammar_delivery, GrammarDeliveryState):
            gd_state = grammar_delivery
            buffers = dict(kwargs.pop("buffers"))
            for buf_name, buf_tensor in gd_state.buffers().items():
                existing = buffers.get(buf_name)
                if existing is None:
                    buffers[buf_name] = buf_tensor
                elif existing.data_ptr() != buf_tensor.data_ptr() or tuple(existing.shape) != tuple(buf_tensor.shape):
                    raise ValueError(
                        f"grammar delivery buffer {buf_name!r} conflicts with existing execution buffer"
                    )
            kwargs["buffers"] = buffers
            existing_resources = tuple(kwargs.get("resources", ()))
            if all(item is not gd_state for item in existing_resources):
                kwargs["resources"] = (*existing_resources, gd_state)
            merged_events = dict(export_events or {})
            for ev_name, ev_handle in gd_state.events().items():
                existing_ev = merged_events.get(ev_name)
                if existing_ev is None:
                    merged_events[ev_name] = ev_handle
                elif int(existing_ev) != int(ev_handle):
                    raise ValueError(
                        f"grammar delivery event {ev_name!r} conflicts with existing export event"
                    )
            export_events = merged_events
            existing_zero = tuple(export_zero_ranges)
            seen_zero = set(existing_zero)
            extra_zero = tuple(span for span in gd_state.zero_ranges() if span not in seen_zero)
            export_zero_ranges = existing_zero + extra_zero
            grammar_delivery = GrammarDeliverySpec(**gd_state.descriptor())
        self._grammar_delivery_state = gd_state
        serving = dict(kwargs.pop("graphs"))
        tuners = dict(tuning_graphs or {})
        if set(serving).intersection(tuners):
            raise ValueError("serving and tuning graph names must be distinct")
        if any(not isinstance(value, TuningGraph) for value in tuners.values()):
            raise TypeError("startup tuning entries must be TuningGraph objects")
        if persistent_workers is None:
            workers = ()
        elif isinstance(persistent_workers, PersistentWorker):
            raise TypeError("persistent_workers must be a sequence of PersistentWorker objects")
        else:
            workers = tuple(persistent_workers)
        if any(not isinstance(value, PersistentWorker) for value in workers):
            raise TypeError("persistent workers must be PersistentWorker objects")
        if len(workers) > 1:
            raise ValueError("at most one persistent worker is supported per rank")
        worker_graphs = {}
        for worker in workers:
            if worker.name in serving or worker.name in tuners or worker.name in worker_graphs:
                raise ValueError("persistent worker graph name must be distinct from serving and tuning graphs")
            worker_graphs[worker.name] = worker.graph
        super().__init__(
            graphs={**serving, **{name: value.graph for name, value in tuners.items()}, **worker_graphs},
            **kwargs,
        )
        self.serving_graphs = MappingProxyType(serving)
        self.tuning_graphs = MappingProxyType(tuners)
        self.persistent_workers = workers
        if async_transfers is None:
            channels = ()
        elif isinstance(async_transfers, AsyncTransferChannel):
            raise TypeError("async_transfers must be a sequence of AsyncTransferChannel objects")
        else:
            channels = tuple(async_transfers)
        if any(not isinstance(value, AsyncTransferChannel) for value in channels):
            raise TypeError("async transfer channels must be AsyncTransferChannel objects")
        if len({ch.name for ch in channels}) != len(channels):
            raise ValueError("async transfer channel names must be unique")
        self.async_transfers = channels
        if grammar_delivery is not None and not isinstance(grammar_delivery, GrammarDeliverySpec):
            raise TypeError("grammar_delivery must be a GrammarDeliverySpec or None")
        self.grammar_delivery = grammar_delivery
        bindings = {name: tuple(values) for name, values in (tuned_bindings or {}).items()}
        if not bindings.keys() <= serving.keys():
            raise ValueError("tuned bindings must name serving graphs")
        self.tuned_bindings = MappingProxyType(bindings)
        request_capacity(max_active)
        if signatures.keys() != self.serving_graphs.keys():
            raise ValueError("every prepared graph requires exactly one signature")
        if any(not isinstance(value, GraphSignature) for value in signatures.values()):
            raise TypeError("prepared graph signatures must be GraphSignature objects")
        required = {"frame_index", "submission_sequence", "completion_records"}
        if not required <= self.buffers.keys():
            raise ValueError("execution requires frame index, submission sequence, and completion buffers")
        self.completion_token_capacity = validate_completion_buffers(self.buffers, request_capacity(max_active))
        for signature in signatures.values():
            if not set(signature.inputs) <= self.buffers.keys():
                raise ValueError("graph signature references an unregistered input buffer")
        for signature in signatures.values():
            if (signature.kind in ("speculative", "mixed") and signature.token_capacity > self.completion_token_capacity
                    or signature.draft_tokens is not None and signature.draft_tokens >= self.completion_token_capacity
                    or signature.confidence_width >= self.completion_token_capacity):
                raise ValueError("graph width, draft depth, or confidence exceeds completion token capacity")
        uploads = {"frame_index", "submission_sequence", "logprob_requested", "logprob_token_ids", "logprob_token_id_counts"}
        uploads.update(field for signature in signatures.values() for field in signature.inputs)
        all_outputs = set()
        for name, signature in signatures.items():
            for binding in signature.output_bindings:
                if binding.buffer_name not in self.buffers:
                    raise ValueError(
                        f"graph {name!r} output_binding references unregistered buffer {binding.buffer_name!r}"
                    )
                out_tensor = self.buffers[binding.buffer_name]
                if not out_tensor.is_contiguous():
                    raise ValueError(
                        f"output_binding {binding.buffer_name!r} in graph {name!r} must be contiguous"
                    )
                nbytes = out_tensor.numel() * out_tensor.element_size()
                if (
                    out_tensor.ndim < 1
                    or out_tensor.shape[0] != signature.batch_capacity
                    or nbytes <= 0
                    or nbytes % signature.batch_capacity != 0
                ):
                    raise ValueError(
                        f"output_binding {binding.buffer_name!r} in graph {name!r} must have shape[0] == "
                        f"{signature.batch_capacity} with positive byte extent divisible by batch_capacity"
                    )
                all_outputs.add(binding.buffer_name)
        if uploads.intersection(all_outputs):
            raise ValueError("graph output_bindings cannot receive host uploads")
        for name, tuner in tuners.items():
            if not {*tuner.outputs, tuner.status_buffer} <= self.buffers.keys():
                raise ValueError("tuning graphs reference unregistered persistent buffers")
            status = self.buffers[tuner.status_buffer]
            if str(status.dtype) != "torch.int32" or tuple(status.shape) != (1,):
                raise ValueError("tuning graph status must be int32[1]")
            if uploads.intersection((*tuner.outputs, tuner.status_buffer)):
                raise ValueError("tuning outputs and status cannot receive host uploads")
            if all_outputs.intersection((*tuner.outputs, tuner.status_buffer)):
                raise ValueError("tuning storage cannot overlap graph output_bindings")
        for values in bindings.values():
            if any(not isinstance(value, TunedBinding) for value in values):
                raise TypeError("serving tuning dependencies must be TunedBinding objects")
            if len({value.buffer for value in values}) != len(values):
                raise ValueError("serving graph has duplicate tuned buffers")
            for value in values:
                if value.tuning_graph not in tuners or value.buffer not in tuners[value.tuning_graph].outputs:
                    raise ValueError("tuned binding must name an output of its tuning graph")
        for worker in self.persistent_workers:
            if worker.stop_flag_buffer not in self.buffers:
                raise ValueError("persistent worker stop_flag_buffer must be a registered execution buffer")
            if worker.stop_flag_buffer in uploads:
                raise ValueError("persistent worker stop_flag_buffer cannot receive host uploads")
            stop_tensor = self.buffers[worker.stop_flag_buffer]
            stop_nbytes = stop_tensor.numel() * stop_tensor.element_size()
            if worker.stop_flag_offset + 4 > stop_nbytes:
                raise ValueError("persistent worker stop flag exceeds its registered buffer")
        for ch in self.async_transfers:
            if ch.control_buffer not in self.buffers:
                raise ValueError("async transfer control_buffer must be a registered execution buffer")
            if ch.control_buffer in uploads:
                raise ValueError("async transfer control_buffer cannot receive host uploads")
            ctrl_tensor = self.buffers[ch.control_buffer]
            ctrl_buf_bytes = ctrl_tensor.numel() * ctrl_tensor.element_size()
            min_ctrl = 256 + ch.ring_capacity * 64 + ch.completion_slots * 8
            ctrl_len = (ctrl_buf_bytes - ch.control_offset) if ch.control_bytes == 0 else ch.control_bytes
            if ctrl_len < min_ctrl or ch.control_offset + ctrl_len > ctrl_buf_bytes:
                raise ValueError("async transfer control region does not fit its registered buffer")
            if ch.device_completions_buffer is not None:
                if ch.device_completions_buffer not in self.buffers:
                    raise ValueError("async transfer device_completions_buffer must be a registered execution buffer")
                if ch.device_completions_buffer in uploads:
                    raise ValueError("async transfer device_completions_buffer cannot receive host uploads")
                comp_tensor = self.buffers[ch.device_completions_buffer]
                comp_buf_bytes = comp_tensor.numel() * comp_tensor.element_size()
                if ch.device_completions_offset + ch.completion_slots * 8 > comp_buf_bytes:
                    raise ValueError("async transfer device_completions exceeds its registered buffer")
        resolved_signatures = dict(signatures)
        events_map = dict(export_events or {})
        if self.grammar_delivery is not None:
            from ignition.components.grammar_delivery import mailbox_words

            gd = self.grammar_delivery
            for name in (gd.mailbox_buffer, gd.row_mask_index_buffer, gd.masks_buffer):
                if name not in self.buffers:
                    raise ValueError(f"grammar delivery buffer {name!r} is not registered")
                if name in uploads:
                    raise ValueError(f"grammar delivery buffer {name!r} cannot receive host uploads")
            req_slots = request_capacity(max_active)
            expected_mailbox = mailbox_words(req_slots, gd.commit_token_capacity)
            mb = self.buffers[gd.mailbox_buffer]
            if str(mb.dtype) != "torch.int64" or mb.numel() < expected_mailbox:
                raise ValueError("grammar delivery mailbox_buffer must be int64 covering request capacity")
            rmi = self.buffers[gd.row_mask_index_buffer]
            if str(rmi.dtype) != "torch.int32" or tuple(rmi.shape) != (gd.max_packed_rows,):
                raise ValueError("grammar delivery row_mask_index_buffer must be int32[max_packed_rows]")
            masks_t = self.buffers[gd.masks_buffer]
            if str(masks_t.dtype) != "torch.int32" or tuple(masks_t.shape) != (gd.max_packed_rows, gd.mask_words):
                raise ValueError("grammar delivery masks_buffer must be int32[max_packed_rows, mask_words]")
            if gd.commit_token_capacity < self.completion_token_capacity:
                raise ValueError("grammar delivery commit_token_capacity must cover completion_token_capacity")
            mb_ptr = int(mb.data_ptr())
            ev_handle = events_map.get(gd.ready_event)
            for name, sig in list(resolved_signatures.items()):
                trace = getattr(serving[name], "_flare_grammar_trace", None)
                if trace is None:
                    continue
                published = mb_ptr in trace.published_mailboxes
                waited = ev_handle is not None and int(ev_handle) in trace.waited_events
                if waited and not published:
                    raise ValueError(
                        f"graph {name!r} waited on grammar readiness event {gd.ready_event!r} "
                        "without publishing grammar proposals"
                    )
                if published and not waited:
                    raise ValueError(
                        f"graph {name!r} published grammar proposals without waiting on "
                        f"grammar readiness event {gd.ready_event!r}"
                    )
                if waited and (mb_ptr, int(ev_handle)) not in trace.published_before_wait:
                    raise ValueError(
                        f"graph {name!r} waited on grammar readiness event {gd.ready_event!r} "
                        "before publishing grammar proposals"
                    )
                if sig.grammar_delivery and not waited:
                    raise ValueError(
                        f"graph {name!r} declared grammar_delivery=True without waiting on {gd.ready_event!r}"
                    )
                if waited and not sig.grammar_delivery:
                    if sig.kind not in (
                        "prefill",
                        "terminal_prefill",
                        "scored_prefill",
                        "decode",
                        "resume",
                        "speculative",
                        "mixed",
                    ):
                        raise ValueError(
                            f"non-text-forward graph {name!r} ({sig.kind}) cannot wait on "
                            f"grammar readiness event {gd.ready_event!r}"
                        )
                    resolved_signatures[name] = replace(sig, grammar_delivery=True)
        else:
            if any(sig.grammar_delivery for sig in resolved_signatures.values()):
                raise ValueError("graphs declaring grammar_delivery require PreparedExecution.grammar_delivery")
            for name in resolved_signatures:
                trace = getattr(serving[name], "_flare_grammar_trace", None)
                if trace is not None and (trace.published_mailboxes or trace.waited_events):
                    raise ValueError(
                        f"graph {name!r} executed grammar delivery operations without PreparedExecution.grammar_delivery"
                    )
        self.signatures = MappingProxyType(resolved_signatures)
        durations = dict.fromkeys(self.serving_graphs, 0) if estimated_durations_ns is None else dict(estimated_durations_ns)
        if durations.keys() != self.serving_graphs.keys() or any(
                type(value) is not int or not 0 <= value < 1 << 64 for value in durations.values()):
            raise ValueError("graph duration estimates must cover the catalog with unsigned nanoseconds")
        self.estimated_durations_ns = MappingProxyType(durations)
        self.max_active = max_active
        self.export_zero_ranges = tuple(export_zero_ranges)
        self.export_events = events_map
        self.strided_initializers = tuple(strided_initializers or ())
        if any(not isinstance(s, StridedInitializerSpec) for s in self.strided_initializers):
            raise TypeError("strided_initializers entries must be StridedInitializerSpec objects")
        self.deployment_id = deployment_id

    def manifest(self, *, all_variants=False) -> dict[str, Any]:
        return self._manifest(all_variants=all_variants, export_graphs=False)

    def export_manifest(self) -> dict[str, Any]:
        """Validate export metadata and storage without requiring executable handles."""
        return self._manifest(all_variants=True, export_graphs=True)

    def _manifest(self, *, all_variants, export_graphs) -> dict[str, Any]:
        context, handles, spans = (self._validate_resources(export_graphs=True) if export_graphs
                                  else self._validate_resources())
        descriptors = []
        offsets = {}
        cursor = 0
        reserved = ("frame_index", "submission_sequence")
        if "logprob_requested" in self.buffers:
            reserved += tuple(name for name in ("logprob_requested", "logprob_token_ids",
                                                "logprob_token_id_counts") if name in self.buffers)
        input_names = set(reserved)
        for signature in self.signatures.values():
            input_names.update(signature.inputs)
        for (name, tensor), (address, nbytes) in zip(self.buffers.items(), spans, strict=True):
            descriptors.append({"name": name, "address": address, "nbytes": nbytes,
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape), "strides": list(tensor.stride())})
            if name in input_names:
                cursor = (cursor + 7) // 8 * 8
                offsets[name] = (cursor, nbytes)
                cursor += nbytes
        graphs = []
        speculative = any(signature.kind == "speculative"
                          or signature.kind == "mixed" and signature.speculation_enabled is True
                          for signature in self.signatures.values())
        graph_handles = dict(zip(self.graphs, handles, strict=True))
        for name in self.serving_graphs:
            handle = graph_handles[name]
            signature = self.signatures[name]
            if not all_variants and signature.speculation_enabled not in (None, speculative):
                continue
            inputs = (*reserved, *signature.inputs)
            graphs.append({"name": name, "kind": signature.kind,
                **({} if export_graphs else {"handle": handle}),
                "sampling_mode": signature.sampling_mode,
                "batch_capacity": signature.batch_capacity, "token_capacity": signature.token_capacity,
                "prefill_capacity": signature.prefill_capacity,
                "confidence_width": signature.confidence_width,
                "estimated_duration_ns": self.estimated_durations_ns[name],
                "input_bindings": [{"buffer_name": field, "host_offset": offsets[field][0],
                                    "nbytes": offsets[field][1]} for field in inputs]})
            graphs[-1]["tuned_bindings"] = [dict(buffer=value.buffer, tuning_graph=value.tuning_graph)
                for value in self.tuned_bindings.get(name, ())]
            if signature.speculation_enabled is not None:
                graphs[-1]["speculation_enabled"] = signature.speculation_enabled
            if signature.packed_token_capacity:
                graphs[-1]["packed_token_capacity"] = signature.packed_token_capacity
            if signature.draft_tokens is not None:
                graphs[-1].update(draft_tokens=signature.draft_tokens,
                                  verify_tokens=signature.token_capacity, draft_source=1)
            if signature.output_bindings:
                graphs[-1]["output_bindings"] = [
                    {"buffer_name": binding.buffer_name, "rank_zero_only": binding.rank_zero_only}
                    for binding in signature.output_bindings
                ]
            if signature.grammar_delivery:
                graphs[-1]["grammar_delivery"] = True
        abi_version = 6
        return {"abi_version": abi_version, "completion_token_capacity": self.completion_token_capacity,
                "context": context, "device": self.device,
                "max_active": self.max_active, "input_frame_bytes": (cursor + 7) // 8 * 8,
                "buffers": descriptors, "graphs": graphs,
                "tuning_graphs": [dict(name=name, **({} if export_graphs else {"handle": graph_handles[name]}), outputs=list(value.outputs),
                                       status_buffer=value.status_buffer) for name, value in self.tuning_graphs.items()],
                "persistent_workers": [
                    {
                        "worker_sm_count": worker.worker_sm_count,
                        "graph": worker.name,
                        **({} if export_graphs else {"handle": graph_handles[worker.name]}),
                        "stop_flag": {
                            "allocation": worker.stop_flag_buffer,
                            "offset": worker.stop_flag_offset,
                        },
                    }
                    for worker in self.persistent_workers
                ],
                "async_transfers": [
                    {
                        "name": ch.name,
                        "device_pool": ch.device_pool,
                        "control": {
                            "allocation": ch.control_buffer,
                            "offset": ch.control_offset,
                        },
                        "control_bytes": (
                            ch.control_bytes
                            if ch.control_bytes
                            else self.buffers[ch.control_buffer].numel()
                            * self.buffers[ch.control_buffer].element_size()
                            - ch.control_offset
                        ),
                        **(
                            {}
                            if ch.device_completions_buffer is None
                            else {
                                "device_completions": {
                                    "allocation": ch.device_completions_buffer,
                                    "offset": ch.device_completions_offset,
                                }
                            }
                        ),
                        "completion_slots": ch.completion_slots,
                        "ring_capacity": ch.ring_capacity,
                        "max_host_pool_bytes": ch.max_host_pool_bytes,
                        "alignment": ch.alignment,
                    }
                    for ch in self.async_transfers
                ],
                **(
                    {}
                    if self.grammar_delivery is None
                    else {
                        "grammar_delivery": {
                            **self.grammar_delivery.to_manifest_dict(),
                            **(
                                {}
                                if export_graphs
                                or self.grammar_delivery.ready_event not in self.export_events
                                else {
                                    "ready_event_handle": int(
                                        self.export_events[self.grammar_delivery.ready_event]
                                    )
                                }
                            ),
                        }
                    }
                )}

    def start_executor(self, *, peers=None, contract_json=None):
        """Synchronize preparation and consume the bundle into the native executor."""
        if self.persistent_workers:
            raise ValueError(
                "persistent worker requires green-context runtime control (export a core and serve with flare run)"
            )
        reject_in_process_async_transfers(self.async_transfers)
        import flare_heliopause
        import torch

        with self._handoff_lock:
            if self._consumed:
                raise RuntimeError("graph bundle has already been consumed by a native worker")
            manifest = self.manifest()
            torch.cuda.synchronize(self.device)
            arguments = {} if peers is None else {"peer_fds": [peer.fileno() for peer in peers]}
            if contract_json is not None:
                arguments["contract_json"] = contract_json
            executor = flare_heliopause.GraphExecutor(self, manifest, **arguments)
            self._consumed = True
            return executor

    def serve_rank(self, socket, *, rank, world, contract_json=None):
        """Hand a peer to Rust until every rank drains; Python does no step work."""
        if self.persistent_workers:
            raise ValueError(
                "persistent worker requires green-context runtime control (export a core and serve with flare run)"
            )
        reject_in_process_async_transfers(self.async_transfers)
        import flare_heliopause
        import torch

        with self._handoff_lock:
            if self._consumed:
                raise RuntimeError("graph bundle has already been consumed by a native worker")
            manifest = self.manifest()
            torch.cuda.synchronize(self.device)
            self._consumed = True
        arguments = {} if contract_json is None else {"contract_json": contract_json}
        flare_heliopause.serve_tensor_parallel_rank(
            self, manifest, socket.fileno(), rank, world, **arguments
        )
