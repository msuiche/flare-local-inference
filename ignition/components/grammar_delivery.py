# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Asynchronous mid-graph grammar proposal publication and compact mask readiness."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading

import torch
import triton
import triton.language as tl

from ignition.components.capacity import MAX_CONCURRENCY
from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings, wait_for_readiness
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.storage_views import MappedHostAllocation
from ignition.preparation.tensor_metadata import record_numeric_tensor

MAILBOX_HEADER_WORDS = 4
LANE_HEADER_WORDS = 6

_CAPTURE_TRACE = threading.local()


@dataclass(frozen=True)
class CapturedGrammarTrace:
    """Ordered summary of grammar delivery operations observed during CUDA graph capture."""

    published_mailboxes: frozenset[int]
    waited_events: frozenset[int]
    published_before_wait: frozenset[tuple[int, int]]


class _GrammarTraceRecorder:
    def __init__(self) -> None:
        self._published: set[int] = set()
        self._waited: set[int] = set()
        self._published_before_wait: set[tuple[int, int]] = set()

    def record_publish(self, mailbox_ptr: int) -> None:
        self._published.add(int(mailbox_ptr))

    def record_wait(self, event_handle: int) -> None:
        handle = int(event_handle)
        self._waited.add(handle)
        for mailbox_ptr in self._published:
            self._published_before_wait.add((mailbox_ptr, handle))

    def freeze(self) -> CapturedGrammarTrace:
        return CapturedGrammarTrace(
            published_mailboxes=frozenset(self._published),
            waited_events=frozenset(self._waited),
            published_before_wait=frozenset(self._published_before_wait),
        )


def _active_trace() -> _GrammarTraceRecorder | None:
    stack = getattr(_CAPTURE_TRACE, "stack", None)
    return stack[-1] if stack else None


@contextmanager
def track_capture_grammar_delivery():
    """Record grammar mailbox publications and readiness waits during one CUDA graph capture."""
    recorder = _GrammarTraceRecorder()
    stack = getattr(_CAPTURE_TRACE, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_TRACE.stack = stack
    stack.append(recorder)
    try:
        yield recorder
    finally:
        stack.pop()


def lane_stride_words(commit_token_capacity: int) -> int:
    """Return int64 words per lane record in the grammar proposal mailbox."""
    if type(commit_token_capacity) is not int or commit_token_capacity < 1:
        raise ValueError("commit_token_capacity must be a positive integer")
    return LANE_HEADER_WORDS + 2 * commit_token_capacity


def mailbox_words(max_lanes: int, commit_token_capacity: int) -> int:
    """Return total int64 words in the mapped-host grammar proposal mailbox."""
    if type(max_lanes) is not int or not 1 <= max_lanes <= MAX_CONCURRENCY:
        raise ValueError(f"max_lanes must be an integer in [1, {MAX_CONCURRENCY}]")
    return MAILBOX_HEADER_WORDS + max_lanes * lane_stride_words(commit_token_capacity) + 1


@triton.jit
def _copy_grammar_lanes(
    LaneSlots,
    LaneGenerations,
    LaneRowOffsets,
    LaneRowCounts,
    LiveLanes,
    PackedRowCount,
    ProposedTokens,
    StateGeneration,
    StateStatus,
    LastCommitSeq,
    LastEmittedCount,
    LastEmittedTokens,
    Mailbox,
    MAX_LANES: tl.constexpr,
    CAPACITY: tl.constexpr,
    COMMIT_CAP: tl.constexpr,
    PROPOSED_STRIDE: tl.constexpr,
    PROPOSED_COLS: tl.constexpr,
    LANE_STRIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HEADER_WORDS: tl.constexpr = 4,
    LANE_HEADER: tl.constexpr = 6,
):
    lane = tl.program_id(0)
    live = tl.load(LiveLanes).to(tl.int64)
    if lane == 0:
        tl.store(Mailbox + 0, tl.minimum(tl.maximum(live, 0), MAX_LANES))
        tl.store(Mailbox + 1, tl.load(PackedRowCount).to(tl.int64))
        tl.store(Mailbox + 2, 0)
        tl.store(Mailbox + 3, 0)
    if lane < live:
        base = HEADER_WORDS + lane.to(tl.int64) * LANE_STRIDE
        slot = tl.load(LaneSlots + lane).to(tl.int64)
        generation = tl.load(LaneGenerations + lane).to(tl.int64)
        row_offset = tl.load(LaneRowOffsets + lane).to(tl.int64)
        row_count = tl.load(LaneRowCounts + lane).to(tl.int64)
        valid = (slot >= 0) & (slot < CAPACITY)
        valid &= tl.load(StateGeneration + slot, valid, other=-1).to(tl.int64) == generation
        valid &= tl.load(StateStatus + slot, valid, other=0) == 1
        commit_seq = tl.where(valid, tl.load(LastCommitSeq + slot, valid, other=0), 0)
        emitted_count = tl.where(
            valid, tl.load(LastEmittedCount + slot, valid, other=0).to(tl.int64), 0
        )
        emitted_count = tl.minimum(tl.maximum(emitted_count, 0), COMMIT_CAP)
        tl.store(Mailbox + base + 0, slot)
        tl.store(Mailbox + base + 1, generation)
        tl.store(Mailbox + base + 2, row_offset)
        tl.store(Mailbox + base + 3, row_count)
        tl.store(Mailbox + base + 4, commit_seq)
        tl.store(Mailbox + base + 5, emitted_count)
        cols = tl.arange(0, BLOCK_T)
        in_cap = cols < COMMIT_CAP
        emitted = tl.where(
            valid & (cols < emitted_count),
            tl.load(LastEmittedTokens + slot * COMMIT_CAP + cols, valid & in_cap, other=-1),
            -1,
        )
        tl.store(Mailbox + base + LANE_HEADER + cols, emitted, in_cap)
        draft_limit = tl.maximum(row_count - 1, 0)
        in_proposed = (cols < PROPOSED_COLS) & (cols < draft_limit)
        proposed = tl.where(
            valid & in_proposed,
            tl.load(ProposedTokens + lane * PROPOSED_STRIDE + cols, valid & in_proposed, other=-1).to(tl.int64),
            -1,
        )
        tl.store(Mailbox + base + LANE_HEADER + COMMIT_CAP + cols, proposed, in_cap)


@triton.jit
def _release_grammar_mailbox(Mailbox, Sequence, FLAG: tl.constexpr):
    value = tl.load(Sequence).to(tl.int64)
    tl.atomic_xchg(Mailbox + FLAG, value, sem="release", scope="sys")


@triton.jit
def _record_grammar_commit(
    LaneSlots,
    LaneGenerations,
    LiveLanes,
    StateGeneration,
    EmittedCounts,
    EmittedTokens,
    Sequence,
    LastCommitSeq,
    LastEmittedCount,
    LastEmittedTokens,
    CAPACITY: tl.constexpr,
    COMMIT_CAP: tl.constexpr,
    EMITTED_STRIDE: tl.constexpr,
    EMITTED_COLS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    lane = tl.program_id(0)
    live = tl.load(LiveLanes).to(tl.int64)
    if lane < live:
        slot = tl.load(LaneSlots + lane).to(tl.int64)
        generation = tl.load(LaneGenerations + lane).to(tl.int64)
        valid = (slot >= 0) & (slot < CAPACITY)
        valid &= tl.load(StateGeneration + slot, valid, other=-1).to(tl.int64) == generation
        if valid:
            count = tl.load(EmittedCounts + lane).to(tl.int64)
            count = tl.minimum(tl.maximum(count, 0), COMMIT_CAP)
            seq = tl.load(Sequence).to(tl.int64)
            tl.store(LastCommitSeq + slot, seq)
            tl.store(LastEmittedCount + slot, count.to(tl.int32))
            cols = tl.arange(0, BLOCK_T)
            in_cap = cols < COMMIT_CAP
            in_emitted = (cols < EMITTED_COLS) & (cols < count)
            tokens = tl.where(
                in_emitted,
                tl.load(EmittedTokens + lane * EMITTED_STRIDE + cols, in_emitted, other=-1).to(tl.int64),
                -1,
            )
            tl.store(LastEmittedTokens + slot * COMMIT_CAP + cols, tokens, in_cap)


@triton.jit
def _reset_grammar_commit(
    AdmissionCount,
    AdmissionSlots,
    Errors,
    LastCommitSeq,
    LastEmittedCount,
    LastEmittedTokens,
    CAPACITY: tl.constexpr,
    COMMIT_CAP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    if (row < tl.load(AdmissionCount)) & (tl.load(Errors + row) == 0):
        slot = tl.load(AdmissionSlots + row).to(tl.int64)
        if (slot >= 0) & (slot < CAPACITY):
            tl.store(LastCommitSeq + slot, 0)
            tl.store(LastEmittedCount + slot, 0)
            cols = tl.arange(0, BLOCK_T)
            tl.store(LastEmittedTokens + slot * COMMIT_CAP + cols, -1, cols < COMMIT_CAP)


@triton.jit
def _apply_row_grammar_masks(
    Scores,
    RowMaskIndex,
    CompactMasks,
    LiveRows,
    V: tl.constexpr,
    WORDS: tl.constexpr,
    MAX_MASK_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    if row < tl.load(LiveRows):
        mask_idx = tl.load(RowMaskIndex + row)
        if mask_idx >= 0:
            in_bounds = (mask_idx < MAX_MASK_ROWS) & (token < V)
            bits = tl.load(
                CompactMasks + mask_idx.to(tl.int64) * WORDS + (token // 32),
                in_bounds,
                other=0,
            ).to(tl.uint32)
            allowed = ((bits >> (token % 32)) & 1) != 0
            x = tl.load(Scores + row * V + token, token < V, other=-float("inf"))
            tl.store(Scores + row * V + token, tl.where(allowed, x, -float("inf")), token < V)


@torch.library.custom_op("flare::publish_grammar_proposals", mutates_args=("mailbox",))
def publish_grammar_proposals(
    lane_slots: torch.Tensor,
    lane_generations: torch.Tensor,
    lane_row_offsets: torch.Tensor,
    lane_row_counts: torch.Tensor,
    live_lanes: torch.Tensor,
    packed_row_count: torch.Tensor,
    proposed_tokens: torch.Tensor,
    state_generation: torch.Tensor,
    state_status: torch.Tensor,
    last_commit_seq: torch.Tensor,
    last_emitted_count: torch.Tensor,
    last_emitted_tokens: torch.Tensor,
    mailbox: torch.Tensor,
    sequence: torch.Tensor,
) -> None:
    max_lanes = lane_slots.numel()
    capacity = state_generation.numel()
    commit_cap = last_emitted_tokens.shape[1]
    proposed_cols = proposed_tokens.shape[1] if proposed_tokens.ndim == 2 else 0
    proposed_stride = proposed_tokens.stride(0) if proposed_tokens.ndim == 2 else 0
    # Avoid passing a zero-byte / potentially null pointer to Triton during graph capture/export.
    proposed_ptr = last_emitted_tokens if proposed_cols == 0 else proposed_tokens
    stride = lane_stride_words(commit_cap)
    block_t = triton.next_power_of_2(max(commit_cap, 1))
    _copy_grammar_lanes[(max_lanes,)](
        lane_slots,
        lane_generations,
        lane_row_offsets,
        lane_row_counts,
        live_lanes,
        packed_row_count,
        proposed_ptr,
        state_generation,
        state_status,
        last_commit_seq,
        last_emitted_count,
        last_emitted_tokens,
        mailbox,
        MAX_LANES=max_lanes,
        CAPACITY=capacity,
        COMMIT_CAP=commit_cap,
        PROPOSED_STRIDE=proposed_stride,
        PROPOSED_COLS=proposed_cols,
        LANE_STRIDE=stride,
        BLOCK_T=block_t,
        num_warps=1,
    )
    _release_grammar_mailbox[(1,)](mailbox, sequence, FLAG=mailbox.numel() - 1, num_warps=1)
    recorder = _active_trace()
    if recorder is not None:
        recorder.record_publish(int(mailbox.data_ptr()))


def publish_single_token_grammar_proposals(
    requests,
    lane_slots: torch.Tensor,
    lane_generations: torch.Tensor,
    live_lanes: torch.Tensor,
    sequence: torch.Tensor,
    *,
    grammar_delivery: GrammarDeliveryState | None = None,
) -> None:
    """Publish one-row grammar proposals for prefill, decode, or resume graphs."""
    gd = getattr(requests, "grammar_delivery", None) if grammar_delivery is None else grammar_delivery
    if gd is None:
        return
    rows = int(lane_slots.numel())
    publish_grammar_proposals(
        lane_slots,
        lane_generations,
        gd.single_row_offsets[:rows],
        gd.single_row_counts[:rows],
        live_lanes,
        live_lanes,
        gd.last_emitted_tokens[:rows, :0],
        requests.generation,
        requests.status,
        gd.last_commit_seq,
        gd.last_emitted_count,
        gd.last_emitted_tokens,
        gd.mailbox.device_view,
        sequence,
    )


@publish_grammar_proposals.register_fake
def _publish_grammar_proposals_fake(
    lane_slots,
    lane_generations,
    lane_row_offsets,
    lane_row_counts,
    live_lanes,
    packed_row_count,
    proposed_tokens,
    state_generation,
    state_status,
    last_commit_seq,
    last_emitted_count,
    last_emitted_tokens,
    mailbox,
    sequence,
):
    pass


@torch.library.custom_op(
    "flare::record_grammar_commit",
    mutates_args=("last_commit_seq", "last_emitted_count", "last_emitted_tokens"),
)
def record_grammar_commit(
    lane_slots: torch.Tensor,
    lane_generations: torch.Tensor,
    live_lanes: torch.Tensor,
    state_generation: torch.Tensor,
    emitted_counts: torch.Tensor,
    emitted_tokens: torch.Tensor,
    sequence: torch.Tensor,
    last_commit_seq: torch.Tensor,
    last_emitted_count: torch.Tensor,
    last_emitted_tokens: torch.Tensor,
) -> None:
    max_lanes = lane_slots.numel()
    capacity = state_generation.numel()
    commit_cap = last_emitted_tokens.shape[1]
    emitted_cols = emitted_tokens.shape[1] if emitted_tokens.ndim == 2 else 1
    emitted_stride = emitted_tokens.stride(0) if emitted_tokens.ndim == 2 else 1
    block_t = triton.next_power_of_2(max(commit_cap, 1))
    _record_grammar_commit[(max_lanes,)](
        lane_slots,
        lane_generations,
        live_lanes,
        state_generation,
        emitted_counts,
        emitted_tokens,
        sequence,
        last_commit_seq,
        last_emitted_count,
        last_emitted_tokens,
        CAPACITY=capacity,
        COMMIT_CAP=commit_cap,
        EMITTED_STRIDE=emitted_stride,
        EMITTED_COLS=emitted_cols,
        BLOCK_T=block_t,
        num_warps=1,
    )


@record_grammar_commit.register_fake
def _record_grammar_commit_fake(
    lane_slots,
    lane_generations,
    live_lanes,
    state_generation,
    emitted_counts,
    emitted_tokens,
    sequence,
    last_commit_seq,
    last_emitted_count,
    last_emitted_tokens,
):
    pass


@torch.library.custom_op(
    "flare::wait_grammar_masks",
    mutates_args=("row_mask_index", "masks", "timings", "barrier_output"),
)
def _wait_grammar_masks(
    source: torch.Tensor,
    mailbox: torch.Tensor,
    row_mask_index: torch.Tensor,
    masks: torch.Tensor,
    timings: torch.Tensor,
    frame: torch.Tensor,
    barrier_input: torch.Tensor,
    barrier_output: torch.Tensor,
    interval: int,
    barrier: int,
    event: int,
) -> None:
    del mailbox, row_mask_index, masks
    recorder = _active_trace()
    if recorder is not None:
        recorder.record_wait(int(event))
    if interval >= 0:
        wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
        return
    from cuda.bindings import driver

    stream = torch.cuda.current_stream(source.device)
    flags = int(torch.cuda.is_current_stream_capturing())
    status, = driver.cuStreamWaitEvent(driver.CUstream(stream.cuda_stream), driver.CUevent(event), flags)
    if int(status):
        raise RuntimeError(f"grammar readiness wait failed: {status}")


@_wait_grammar_masks.register_fake
def _wait_grammar_masks_fake(
    source, mailbox, row_mask_index, masks, timings, frame, barrier_input, barrier_output, interval, barrier, event
):
    pass


@torch.library.custom_op("flare::apply_row_grammar_masks", mutates_args=("scores",))
def apply_row_grammar_masks(
    scores: torch.Tensor,
    row_mask_index: torch.Tensor,
    compact_masks: torch.Tensor,
    live_rows: torch.Tensor,
) -> None:
    rows, vocab = scores.shape
    max_mask_rows, words = compact_masks.shape
    block = 1024
    _apply_row_grammar_masks[(rows, triton.cdiv(vocab, block), 1)](
        scores,
        row_mask_index,
        compact_masks,
        live_rows,
        V=vocab,
        WORDS=words,
        MAX_MASK_ROWS=max_mask_rows,
        BLOCK=block,
        num_warps=4,
    )


@apply_row_grammar_masks.register_fake
def _apply_row_grammar_masks_fake(scores, row_mask_index, compact_masks, live_rows):
    pass


@dataclass
class GrammarDeliveryState:
    """Device and mapped-host storage for asynchronous in-graph grammar mask delivery."""

    mailbox: MappedHostAllocation
    row_mask_index: torch.Tensor
    masks: torch.Tensor
    last_commit_seq: torch.Tensor
    last_emitted_count: torch.Tensor
    last_emitted_tokens: torch.Tensor
    ready: object
    max_lanes: int
    max_packed_rows: int
    mask_words: int
    commit_token_capacity: int
    single_row_offsets: torch.Tensor
    single_row_counts: torch.Tensor
    timings: ReadinessTimings | None = None
    readiness_interval: int | None = None
    event_name: str = "grammar_ready"

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        capacity: int,
        max_packed_rows: int,
        vocab_size: int,
        commit_token_capacity: int = 8,
        mask_words: int | None = None,
        frame: torch.Tensor | None = None,
        timings: ReadinessTimings | None = None,
        readiness_interval: int | None = None,
        event_name: str = "grammar_ready",
        host_allocator=None,
    ) -> GrammarDeliveryState:
        """Allocate persistent grammar delivery buffers and the external readiness event.

        When ``frame`` is supplied without ``timings``, a dedicated 1-interval
        ``ReadinessTimings`` buffer is allocated automatically at interval 0.
        """
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("grammar delivery requires a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if type(capacity) is not int or not 1 <= capacity <= MAX_CONCURRENCY:
            raise ValueError(f"capacity must be an integer in [1, {MAX_CONCURRENCY}]")
        if type(max_packed_rows) is not int or max_packed_rows < 1:
            raise ValueError("max_packed_rows must be a positive integer")
        if type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        words = triton.cdiv(vocab_size, 32) if mask_words is None else mask_words
        if type(words) is not int or words < 1:
            raise ValueError("mask_words must be a positive integer")
        if timings is None and frame is not None:
            if readiness_interval not in (None, 0):
                raise ValueError("auto-allocated grammar readiness timings use readiness_interval=0")
            timings = ReadinessTimings.allocate(frame, 1)
            readiness_interval = 0
        if (timings is None) != (readiness_interval is None):
            raise ValueError("timings and readiness_interval must be provided together")
        if not isinstance(event_name, str) or not event_name.strip():
            raise ValueError("event_name must be nonempty")

        words_total = mailbox_words(capacity, commit_token_capacity)
        if host_allocator is None:
            from ignition.preparation.persistent import active_core_storage

            storage = active_core_storage()
            if storage is not None and hasattr(storage, "host_allocate"):
                host_allocator = storage.host_allocate
        # Host CPU reads the mailbox, so disable write-combining for cached reads.
        mailbox = (
            MappedHostAllocation(
                (words_total,), torch.int64, device, write_combined=False
            )
            if host_allocator is None
            else host_allocator("grammar_proposal_mailbox", (words_total,), torch.int64)
        )
        mailbox.host_view.zero_()
        ready = torch.cuda.Event(external=True)
        ready.record(torch.cuda.current_stream(device))
        single_row_offsets = persistent_copy(torch.arange(capacity, dtype=torch.int32, device=device))
        single_row_counts = persistent_copy(torch.ones((capacity,), dtype=torch.int32, device=device))
        record_numeric_tensor(single_row_offsets)
        record_numeric_tensor(single_row_counts)
        return cls(
            mailbox=mailbox,
            row_mask_index=torch.full((max_packed_rows,), -1, dtype=torch.int32, device=device),
            masks=torch.full((max_packed_rows, words), -1, dtype=torch.int32, device=device),
            last_commit_seq=torch.zeros((capacity,), dtype=torch.int64, device=device),
            last_emitted_count=torch.zeros((capacity,), dtype=torch.int32, device=device),
            last_emitted_tokens=torch.full(
                (capacity, commit_token_capacity), -1, dtype=torch.int64, device=device
            ),
            ready=ready,
            max_lanes=capacity,
            max_packed_rows=max_packed_rows,
            mask_words=words,
            commit_token_capacity=commit_token_capacity,
            single_row_offsets=single_row_offsets,
            single_row_counts=single_row_counts,
            timings=timings,
            readiness_interval=readiness_interval,
            event_name=event_name,
        )

    @classmethod
    def attach(
        cls,
        requests,
        *,
        max_packed_rows: int,
        commit_token_capacity: int = 8,
        frame: torch.Tensor | None = None,
        timings: ReadinessTimings | None = None,
        readiness_interval: int | None = None,
        event_name: str = "grammar_ready",
        host_allocator=None,
    ) -> GrammarDeliveryState:
        """Allocate and bind asynchronous grammar delivery storage to ``requests``."""
        state = cls.allocate(
            requests.generation.device,
            capacity=requests.capacity,
            max_packed_rows=max(int(max_packed_rows), requests.capacity),
            vocab_size=requests.vocab_size,
            commit_token_capacity=commit_token_capacity,
            frame=frame,
            timings=timings,
            readiness_interval=readiness_interval,
            event_name=event_name,
            host_allocator=host_allocator,
        )
        return requests.attach_grammar_delivery(state)

    def close(self) -> None:
        """Release the mapped-host proposal mailbox."""
        self.mailbox.close()

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return runtime-initialized buffer ranges suitable for zero-initialization on core load."""
        return tuple(
            (tensor.data_ptr(), tensor.nbytes)
            for tensor in (
                self.mailbox.device_view,
                self.row_mask_index,
                self.masks,
                self.last_commit_seq,
                self.last_emitted_count,
                self.last_emitted_tokens,
            )
        )

    def reset_slot(self, slot: int) -> None:
        """Clear commit carryover state for a freshly admitted slot outside capture."""
        self.last_commit_seq[slot] = 0
        self.last_emitted_count[slot] = 0
        self.last_emitted_tokens[slot].fill_(-1)

    def buffers(self) -> dict[str, torch.Tensor]:
        """Return named buffers for execution manifest registration."""
        result = {
            "grammar_proposal_mailbox": self.mailbox.device_view,
            "grammar_row_mask_index": self.row_mask_index,
            "grammar_masks": self.masks,
            "grammar_last_commit_seq": self.last_commit_seq,
            "grammar_last_emitted_count": self.last_emitted_count,
            "grammar_last_emitted_tokens": self.last_emitted_tokens,
        }
        if self.timings is not None:
            result.update(self.timings.buffers())
        return result

    def events(self) -> dict[str, int]:
        """Return named external CUDA event handles for graph capture export."""
        return {self.event_name: self.ready.cuda_event}

    def descriptor(self) -> dict[str, object]:
        """Return the Execution.grammar_delivery export metadata dictionary."""
        result: dict[str, object] = {
            "mailbox_buffer": "grammar_proposal_mailbox",
            "row_mask_index_buffer": "grammar_row_mask_index",
            "masks_buffer": "grammar_masks",
            "ready_event": self.event_name,
            "max_packed_rows": self.max_packed_rows,
            "mask_words": self.mask_words,
            "commit_token_capacity": self.commit_token_capacity,
        }
        if self.readiness_interval is not None:
            result["readiness_interval"] = self.readiness_interval
        return result


class PreparedGrammarWait:
    """Capture-safe external readiness wait for asynchronous grammar masks."""

    def __init__(self, state: GrammarDeliveryState, *, barrier=None) -> None:
        self.state = state
        self.handle = state.ready.cuda_event
        if state.timings is not None and state.readiness_interval is not None:
            self.wait = PreparedReadinessWait(state.timings, state.readiness_interval, barrier=barrier)
            self._dummy_timings = None
            self._dummy_frame = None
            self._dummy_barrier = None
        else:
            self.wait = None
            device = state.row_mask_index.device
            self._dummy_timings = torch.zeros((2, 3), dtype=torch.int64, device=device)
            self._dummy_frame = torch.zeros((1,), dtype=torch.int32, device=device)
            self._dummy_barrier = PreparedReadinessWait.barrier_operands(device)

    def __call__(self, source: torch.Tensor) -> None:
        mailbox = self.state.mailbox.device_view
        if self.wait is not None:
            barrier_input, barrier_output = self.wait.operands(source)
            _wait_grammar_masks(
                source,
                mailbox,
                self.state.row_mask_index,
                self.state.masks,
                self.wait.timings.timestamps,
                self.wait.timings.frame,
                barrier_input,
                barrier_output,
                self.wait.interval,
                self.wait.handle,
                self.handle,
            )
        else:
            barrier_input, barrier_output = self._dummy_barrier
            _wait_grammar_masks(
                source,
                mailbox,
                self.state.row_mask_index,
                self.state.masks,
                self._dummy_timings,
                self._dummy_frame,
                barrier_input,
                barrier_output,
                -1,
                0,
                self.handle,
            )
