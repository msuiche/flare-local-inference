/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic preemptible priority scheduler and lifecycle state machine for `AsyncTransfer`.
//!
//! This module contains no OS or CUDA calls so both unit tests and TLA+ trace conformance
//! exercise the exact production queueing, epoch-cancellation, hardware-depth bounding,
//! bounce-slot ownership, and shutdown-drain state transitions.

use std::collections::VecDeque;

use super::ring::{
    ChannelState, ErrorCode, ExtentEntry, Priority, ValidatedCommand, completion_error_sentinel,
};

/// Unique monotonic operation ID assigned to every accepted transfer.
pub type OpId = u64;

/// A validated operation waiting in the preemptible host priority queues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueuedOp {
    DiskToHost {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    HostToDev {
        op_id: OpId,
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
        /// Internal bounce slot owned by a fused `DiskToDev` op after its IO stage finishes.
        bounce_slot: Option<usize>,
        /// True when this DMA is stage 2 of a fused `DiskToDev` transfer.
        from_disk: bool,
    },
    DiskToDevIo {
        op_id: OpId,
        priority: Priority,
        extent: ExtentEntry,
        host_offset: Option<u64>,
        device_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    DevToHost {
        op_id: OpId,
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
}

impl QueuedOp {
    #[inline]
    pub const fn op_id(&self) -> OpId {
        match *self {
            Self::DiskToHost { op_id, .. }
            | Self::HostToDev { op_id, .. }
            | Self::DiskToDevIo { op_id, .. }
            | Self::DevToHost { op_id, .. } => op_id,
        }
    }

    #[inline]
    pub const fn priority(&self) -> Priority {
        match *self {
            Self::DiskToHost { priority, .. }
            | Self::HostToDev { priority, .. }
            | Self::DiskToDevIo { priority, .. }
            | Self::DevToHost { priority, .. } => priority,
        }
    }

    #[inline]
    pub const fn epoch(&self) -> u64 {
        match *self {
            Self::DiskToHost { epoch, .. }
            | Self::HostToDev { epoch, .. }
            | Self::DiskToDevIo { epoch, .. }
            | Self::DevToHost { epoch, .. } => epoch,
        }
    }

    #[inline]
    pub const fn bounce_slot(&self) -> Option<usize> {
        match *self {
            Self::HostToDev { bounce_slot, .. } => bounce_slot,
            Self::DiskToHost { .. } | Self::DiskToDevIo { .. } | Self::DevToHost { .. } => None,
        }
    }
}

/// An active disk-read operation submitted to the storage backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightIo {
    pub op_id: OpId,
    pub priority: Priority,
    pub extent: ExtentEntry,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: Option<u64>,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    /// True once the backend has flushed this read's submission entry to the kernel.
    pub flushed: bool,
}

/// An active H2D DMA operation submitted to the Copy Engine stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightDma {
    pub op_id: OpId,
    pub priority: Priority,
    pub host_offset: Option<u64>,
    pub bounce_slot: Option<usize>,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub from_disk: bool,
    /// True once a post-enqueue CUDA failure (`cuEventRecord`/`cuEventQuery`) has been recorded
    /// while hardware drain of `copy_stream` has not yet been confirmed.
    pub faulted: bool,
    /// True when `cuStreamWriteValue64_v2` was already enqueued on the copy stream with the
    /// caller's success cookie before the post-enqueue fault occurred, so writing an error
    /// sentinel later could clobber a completed or reused completion slot.
    pub hardware_signaled: bool,
}

/// An active D2H DMA operation submitted to the dedicated full-duplex D2H Copy Engine stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InflightD2h {
    pub op_id: OpId,
    pub priority: Priority,
    pub host_offset: u64,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    /// True once a post-enqueue CUDA failure has been recorded while `d2h_stream` drain is pending.
    pub faulted: bool,
    /// True when `cuStreamWriteValue64_v2` already executed with the success cookie before faulting.
    pub hardware_signaled: bool,
}

/// Completion notification emitted by the scheduler when an operation finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompletionNotice {
    pub op_id: OpId,
    pub completion_slot: Option<u32>,
    pub signal_value: u64,
    pub error: ErrorCode,
    pub bytes_disk_to_host: u64,
    pub bytes_host_to_dev: u64,
    pub bytes_disk_to_dev: u64,
}

/// Deterministic scheduler and lifecycle state machine for one `AsyncTransfer` channel.
#[derive(Clone, Debug)]
pub struct TransferScheduler {
    state: ChannelState,
    active_epoch: u64,
    next_op_id: OpId,
    max_total_io: usize,
    max_bg_io: usize,
    max_total_dma: usize,
    max_bg_dma: usize,
    max_d2h: usize,
    io_non_bounce_queues: [VecDeque<QueuedOp>; 3],
    io_bounce_queues: [VecDeque<QueuedOp>; 3],
    dma_queues: [VecDeque<QueuedOp>; 3],
    d2h_queues: [VecDeque<QueuedOp>; 3],
    inflight_io: Vec<InflightIo>,
    inflight_dma: Vec<InflightDma>,
    inflight_d2h: Vec<InflightD2h>,
    free_bounce_slots: Vec<usize>,
    total_bounce_slots: usize,
    bg_bounce_in_qdma: usize,
    pub submitted_cmds: u64,
    pub completed_cmds: u64,
    pub canceled_cmds: u64,
    pub rejected_cmds: u64,
}

impl TransferScheduler {
    /// Construct a new `Idle` scheduler with explicit total and background concurrency caps.
    pub fn new(
        max_total_io: usize,
        max_bg_io: usize,
        max_total_dma: usize,
        max_bg_dma: usize,
        bounce_slots: usize,
    ) -> Self {
        let max_total_io = max_total_io.max(1);
        let max_total_dma = max_total_dma.max(1);
        Self {
            state: ChannelState::Idle,
            active_epoch: 0,
            next_op_id: 1,
            max_total_io,
            max_bg_io: max_bg_io.min(max_total_io),
            max_total_dma,
            max_bg_dma: max_bg_dma.min(max_total_dma),
            max_d2h: 2,
            io_non_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            io_bounce_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            dma_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            d2h_queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            inflight_io: Vec::new(),
            inflight_dma: Vec::new(),
            inflight_d2h: Vec::new(),
            free_bounce_slots: (0..bounce_slots).rev().collect(),
            total_bounce_slots: bounce_slots,
            bg_bounce_in_qdma: 0,
            submitted_cmds: 0,
            completed_cmds: 0,
            canceled_cmds: 0,
            rejected_cmds: 0,
        }
    }

    /// Override the maximum concurrent D2H transfers allowed on the D2H stream.
    #[inline]
    pub fn with_max_d2h(mut self, max_d2h: usize) -> Self {
        self.max_d2h = max_d2h.max(1);
        self
    }

    #[inline]
    pub const fn state(&self) -> ChannelState {
        self.state
    }

    #[inline]
    pub const fn active_epoch(&self) -> u64 {
        self.active_epoch
    }

    #[inline]
    pub fn inflight_io_count(&self) -> usize {
        self.inflight_io.len()
    }

    #[inline]
    pub fn inflight_dma_count(&self) -> usize {
        self.inflight_dma.len()
    }

    #[inline]
    pub fn inflight_d2h_count(&self) -> usize {
        self.inflight_d2h.len()
    }

    #[inline]
    pub fn faulted_dma_count(&self) -> usize {
        self.inflight_dma.iter().filter(|op| op.faulted).count()
    }

    #[inline]
    pub fn faulted_d2h_count(&self) -> usize {
        self.inflight_d2h.iter().filter(|op| op.faulted).count()
    }

    #[inline]
    pub fn hw_signaled_faulted_dma_count(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.faulted && op.hardware_signaled)
            .count()
    }

    #[inline]
    pub fn hw_signaled_faulted_d2h_count(&self) -> usize {
        self.inflight_d2h
            .iter()
            .filter(|op| op.faulted && op.hardware_signaled)
            .count()
    }

    #[inline]
    pub fn unflushed_io_count(&self) -> usize {
        self.inflight_io.iter().filter(|op| !op.flushed).count()
    }

    /// Mark up to `count` oldest unflushed in-flight IO entries as submitted to the kernel.
    pub fn mark_io_flushed(&mut self, count: usize) -> usize {
        let mut marked = 0;
        for op in &mut self.inflight_io {
            if marked >= count {
                break;
            }
            if !op.flushed {
                op.flushed = true;
                marked += 1;
            }
        }
        marked
    }

    #[inline]
    pub fn is_io_flushed(&self, op_id: OpId) -> bool {
        self.inflight_io
            .iter()
            .any(|op| op.op_id == op_id && op.flushed)
    }

    #[inline]
    pub fn is_dma_faulted(&self, op_id: OpId) -> bool {
        self.inflight_dma
            .iter()
            .any(|op| op.op_id == op_id && op.faulted)
    }

    #[inline]
    pub fn is_d2h_faulted(&self, op_id: OpId) -> bool {
        self.inflight_d2h
            .iter()
            .any(|op| op.op_id == op_id && op.faulted)
    }

    #[inline]
    pub fn bg_io_inflight(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn dem_io_inflight(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| !op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn bg_dma_inflight(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn dem_dma_inflight(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| !op.priority.is_background())
            .count()
    }

    #[inline]
    pub fn queued_io_count(&self) -> usize {
        self.io_non_bounce_queues.iter().map(VecDeque::len).sum::<usize>()
            + self.io_bounce_queues.iter().map(VecDeque::len).sum::<usize>()
    }

    #[inline]
    pub fn queued_dma_count(&self) -> usize {
        self.dma_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn queued_d2h_count(&self) -> usize {
        self.d2h_queues.iter().map(VecDeque::len).sum()
    }

    #[inline]
    pub fn free_bounce_count(&self) -> usize {
        self.free_bounce_slots.len()
    }

    #[inline]
    pub const fn total_bounce_slots(&self) -> usize {
        self.total_bounce_slots
    }

    #[inline]
    pub fn bounce_in_io(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| op.bounce_slot.is_some())
            .count()
    }

    #[inline]
    pub fn bounce_in_qdma(&self) -> usize {
        self.dma_queues
            .iter()
            .flat_map(|q| q.iter())
            .filter(|op| op.bounce_slot().is_some())
            .count()
    }

    #[inline]
    pub fn bounce_in_dma(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.bounce_slot.is_some())
            .count()
    }

    #[inline]
    pub fn bg_bounce_in_io(&self) -> usize {
        self.inflight_io
            .iter()
            .filter(|op| op.priority.is_background() && op.bounce_slot.is_some())
            .count()
    }

    #[inline]
    pub fn bg_bounce_in_qdma(&self) -> usize {
        self.bg_bounce_in_qdma
    }

    #[inline]
    pub fn bg_bounce_in_dma(&self) -> usize {
        self.inflight_dma
            .iter()
            .filter(|op| op.priority.is_background() && op.bounce_slot.is_some())
            .count()
    }

    /// Total internal bounce slots currently held by background (`Prefetch` / `Warm`) transfers
    /// across in-flight storage reads, queued stage-2 DMAs, and in-flight DMAs.
    #[inline]
    pub fn bg_bounce_held(&self) -> usize {
        self.bg_bounce_in_io() + self.bg_bounce_in_qdma() + self.bg_bounce_in_dma()
    }

    /// Maximum internal bounce slots that background (`Prefetch` / `Warm`) transfers may hold
    /// simultaneously across `inflight_io`, `dma_queues`, and `inflight_dma`.
    ///
    /// Reserves at least one bounce slot for `Demand` transfers (and half of the pool once four or
    /// more slots exist) so background operations retained in `dma_queues` while `Demand` DMAs
    /// suppress background H2D cannot starve `Demand` disk reads.
    #[inline]
    pub const fn max_bg_bounce_slots(&self) -> usize {
        let min_demand_bounce = if self.total_bounce_slots >= 4 {
            self.total_bounce_slots / 2
        } else {
            1
        };
        let reserved_cap = self.total_bounce_slots.saturating_sub(min_demand_bounce);
        if reserved_cap < self.max_bg_io {
            reserved_cap
        } else {
            self.max_bg_io
        }
    }

    /// True only when no storage I/O or Copy Engine DMA is in flight and the channel is idle or stopped.
    #[inline]
    pub fn can_release_memory(&self) -> bool {
        matches!(self.state, ChannelState::Idle | ChannelState::Stopped)
            && self.inflight_io.is_empty()
            && self.inflight_dma.is_empty()
            && self.inflight_d2h.is_empty()
    }

    /// Distinguishes queued priority classes and fused bounce ops during bounded model exploration
    /// without widening the TLA+ state projection.
    #[cfg(test)]
    pub(crate) fn queue_shape_key(&self) -> (usize, usize, usize, usize) {
        let q_bg_io = self.io_non_bounce_queues[Priority::Prefetch.index()].len()
            + self.io_non_bounce_queues[Priority::Warm.index()].len()
            + self.io_bounce_queues[Priority::Prefetch.index()].len()
            + self.io_bounce_queues[Priority::Warm.index()].len();
        let q_fused_io = self
            .io_non_bounce_queues
            .iter()
            .flatten()
            .filter(|op| matches!(op, QueuedOp::DiskToDevIo { .. }))
            .count()
            + self.io_bounce_queues.iter().map(VecDeque::len).sum::<usize>();
        let q_bg_dma = self.dma_queues[Priority::Prefetch.index()].len()
            + self.dma_queues[Priority::Warm.index()].len();
        let q_bg_d2h = self.d2h_queues[Priority::Prefetch.index()].len()
            + self.d2h_queues[Priority::Warm.index()].len();
        (q_bg_io, q_fused_io, q_bg_dma, q_bg_d2h)
    }

    /// Transition `Idle -> Running` (idempotent when already `Running`).
    pub fn start(&mut self) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Running;
                Ok(())
            }
            ChannelState::Running => Ok(()),
            ChannelState::Draining => Err("async transfer channel is draining"),
            ChannelState::Stopped => Err("async transfer channel has already been stopped"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Record a rejected malformed command without mutating any hardware queue.
    pub fn record_rejected(&mut self) {
        self.rejected_cmds = self.rejected_cmds.saturating_add(1);
    }

    /// Advance the active epoch monotonically and drop every queued background op with
    /// `op.epoch < active_epoch`. `Demand` operations are never dropped by cancellation.
    pub fn advance_epoch(&mut self, min_epoch: u64) -> u64 {
        if min_epoch <= self.active_epoch {
            return 0;
        }
        self.active_epoch = min_epoch;
        let mut dropped = 0u64;
        for prio in [Priority::Prefetch.index(), Priority::Warm.index()] {
            let before_nb = self.io_non_bounce_queues[prio].len();
            self.io_non_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
            dropped += (before_nb - self.io_non_bounce_queues[prio].len()) as u64;

            let before_b = self.io_bounce_queues[prio].len();
            self.io_bounce_queues[prio].retain(|op| op.epoch() >= min_epoch);
            dropped += (before_b - self.io_bounce_queues[prio].len()) as u64;

            let mut kept = VecDeque::with_capacity(self.dma_queues[prio].len());
            while let Some(op) = self.dma_queues[prio].pop_front() {
                if op.epoch() < min_epoch {
                    if let Some(slot) = op.bounce_slot() {
                        self.free_bounce_slots.push(slot);
                        self.bg_bounce_in_qdma -= 1;
                    }
                    dropped += 1;
                } else {
                    kept.push_back(op);
                }
            }
            self.dma_queues[prio] = kept;

            let before_d2h = self.d2h_queues[prio].len();
            self.d2h_queues[prio].retain(|op| op.epoch() >= min_epoch);
            dropped += (before_d2h - self.d2h_queues[prio].len()) as u64;
        }
        self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
        dropped
    }

    /// Admit one already-validated command into the preemptible host priority queues.
    ///
    /// Returns an immediate [`CompletionNotice`] for `CancelEpoch` or for background commands
    /// whose epoch is already strictly older than `active_epoch`.
    pub fn enqueue(&mut self, cmd: ValidatedCommand) -> Option<CompletionNotice> {
        if self.state != ChannelState::Running {
            self.rejected_cmds = self.rejected_cmds.saturating_add(1);
            return None;
        }
        self.submitted_cmds = self.submitted_cmds.saturating_add(1);
        match cmd {
            ValidatedCommand::CancelEpoch {
                min_epoch,
                completion_slot,
                signal_value,
            } => {
                self.advance_epoch(min_epoch);
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                Some(CompletionNotice {
                    op_id: 0,
                    completion_slot,
                    signal_value,
                    error: ErrorCode::Ok,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                })
            }
            ValidatedCommand::DiskToHost {
                priority,
                extent,
                host_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.io_non_bounce_queues[priority.index()].push_back(QueuedOp::DiskToHost {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
            ValidatedCommand::HostToDev {
                priority,
                host_offset,
                device_offset,
                nbytes,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.dma_queues[priority.index()].push_back(QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot: None,
                    from_disk: false,
                });
                None
            }
            ValidatedCommand::DiskToDev {
                priority,
                extent,
                host_offset,
                device_offset,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                let queue = if host_offset.is_none() {
                    &mut self.io_bounce_queues[priority.index()]
                } else {
                    &mut self.io_non_bounce_queues[priority.index()]
                };
                queue.push_back(QueuedOp::DiskToDevIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
            ValidatedCommand::DevToHost {
                priority,
                host_offset,
                device_offset,
                nbytes,
                epoch,
                completion_slot,
                signal_value,
            } => {
                if priority.is_background() && epoch < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    return None;
                }
                let op_id = self.next_op_id;
                self.next_op_id = self.next_op_id.wrapping_add(1).max(1);
                self.d2h_queues[priority.index()].push_back(QueuedOp::DevToHost {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                });
                None
            }
        }
    }

    /// Pop the highest-priority eligible storage read allowed by total, background IO, and
    /// background bounce-slot residency caps.
    ///
    /// Non-bounce operations (`DiskToHost` and caller-staged `DiskToDev`) bypass bounce-blocked
    /// `DiskToDev` entries in the same priority queue rather than stalling behind them.
    pub fn pop_next_io(&mut self) -> Option<InflightIo> {
        if self.state != ChannelState::Running
            || self.inflight_io.len() >= self.max_total_io
            || self.queued_io_count() == 0
        {
            return None;
        }
        let bg_used = self.bg_io_inflight();
        let dem_active = self.dem_io_inflight() > 0;
        let bg_bounce_used = self.bg_bounce_held();
        let max_bg_bounce = self.max_bg_bounce_slots();
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && (dem_active || bg_used >= self.max_bg_io) {
                continue;
            }
            let bounce_allowed = !self.free_bounce_slots.is_empty()
                && (!prio.is_background() || bg_bounce_used < max_bg_bounce);
            let p = prio.index();
            if prio.is_background() {
                while self.io_non_bounce_queues[p]
                    .front()
                    .is_some_and(|op| op.epoch() < self.active_epoch)
                {
                    self.io_non_bounce_queues[p].pop_front();
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                }
                if bounce_allowed {
                    while self.io_bounce_queues[p]
                        .front()
                        .is_some_and(|op| op.epoch() < self.active_epoch)
                    {
                        self.io_bounce_queues[p].pop_front();
                        self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    }
                }
            }
            let (op, needs_bounce) = if bounce_allowed {
                match (
                    self.io_non_bounce_queues[p].front(),
                    self.io_bounce_queues[p].front(),
                ) {
                    (Some(nb), Some(b)) => {
                        if b.op_id() < nb.op_id() {
                            (self.io_bounce_queues[p].pop_front().unwrap(), true)
                        } else {
                            (self.io_non_bounce_queues[p].pop_front().unwrap(), false)
                        }
                    }
                    (Some(_), None) => (self.io_non_bounce_queues[p].pop_front().unwrap(), false),
                    (None, Some(_)) => (self.io_bounce_queues[p].pop_front().unwrap(), true),
                    (None, None) => continue,
                }
            } else if let Some(op) = self.io_non_bounce_queues[p].pop_front() {
                (op, false)
            } else {
                continue;
            };
            let bounce_slot = if needs_bounce {
                self.free_bounce_slots.pop()
            } else {
                None
            };
            let inflight = match op {
                QueuedOp::DiskToHost {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => InflightIo {
                    op_id,
                    priority,
                    extent,
                    host_offset: Some(host_offset),
                    bounce_slot: None,
                    device_offset: None,
                    epoch,
                    completion_slot,
                    signal_value,
                    flushed: false,
                },
                QueuedOp::DiskToDevIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    device_offset,
                    epoch,
                    completion_slot,
                    signal_value,
                } => InflightIo {
                    op_id,
                    priority,
                    extent,
                    host_offset,
                    bounce_slot,
                    device_offset: Some(device_offset),
                    epoch,
                    completion_slot,
                    signal_value,
                    flushed: false,
                },
                QueuedOp::HostToDev { .. } | QueuedOp::DevToHost { .. } => unreachable!(),
            };
            self.inflight_io.push(inflight);
            return Some(inflight);
        }
        None
    }

    /// Record completion of an in-flight storage read.
    ///
    /// A successful fused `DiskToDev` read transitions into `dma_queues` while still `Running`
    /// (unless canceled by `active_epoch` as a background op); during `Draining`, fused stage 2
    /// is skipped and any bounce slot is returned so drain always terminates.
    pub fn complete_io(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.inflight_io.iter().position(|op| op.op_id == op_id)?;
        if ok && !self.inflight_io[pos].flushed {
            return None;
        }
        // Preserve submission order matching the kernel io_uring SQ FIFO so
        // `mark_io_flushed` always marks the oldest unsubmitted reads.
        let op = self.inflight_io.remove(pos);

        if let Some(device_offset) = op.device_offset {
            let stale_bg = op.priority.is_background() && op.epoch < self.active_epoch;
            if ok && self.state == ChannelState::Running && !stale_bg {
                if op.priority.is_background() && op.bounce_slot.is_some() {
                    self.bg_bounce_in_qdma += 1;
                }
                self.dma_queues[op.priority.index()].push_back(QueuedOp::HostToDev {
                    op_id: op.op_id,
                    priority: op.priority,
                    host_offset: op.host_offset.unwrap_or(0),
                    device_offset,
                    nbytes: op.extent.nbytes,
                    epoch: op.epoch,
                    completion_slot: op.completion_slot,
                    signal_value: op.signal_value,
                    bounce_slot: op.bounce_slot,
                    from_disk: true,
                });
                return None;
            }
            if let Some(slot) = op.bounce_slot {
                self.free_bounce_slots.push(slot);
            }
            if !ok {
                self.completed_cmds = self.completed_cmds.saturating_add(1);
                return Some(CompletionNotice {
                    op_id: op.op_id,
                    completion_slot: op.completion_slot,
                    signal_value: completion_error_sentinel(ErrorCode::IoFailure),
                    error: ErrorCode::IoFailure,
                    bytes_disk_to_host: 0,
                    bytes_host_to_dev: 0,
                    bytes_disk_to_dev: 0,
                });
            }
            self.canceled_cmds = self.canceled_cmds.saturating_add(1);
            return None;
        }

        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::IoFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::IoFailure
            },
            bytes_disk_to_host: if ok { op.extent.nbytes } else { 0 },
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Pop the highest-priority eligible H2D DMA allowed by total and background DMA caps.
    pub fn pop_next_dma(&mut self) -> Option<InflightDma> {
        self.pop_next_dma_if(|_| true)
    }

    /// A batch must stop at the first incompatible DMA, not skip it or take its bounce slot.
    pub(super) fn pop_next_dma_if(
        &mut self,
        accept: impl FnOnce(&InflightDma) -> bool,
    ) -> Option<InflightDma> {
        if self.state != ChannelState::Running || self.inflight_dma.len() >= self.max_total_dma {
            return None;
        }
        let bg_used = self.bg_dma_inflight();
        let dem_active = bg_used < self.inflight_dma.len();
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && (dem_active || bg_used >= self.max_bg_dma) {
                break;
            }
            let queue = &mut self.dma_queues[prio.index()];
            while let Some(&op) = queue.front() {
                if prio.is_background() && op.epoch() < self.active_epoch {
                    queue.pop_front();
                    if let Some(slot) = op.bounce_slot() {
                        self.bg_bounce_in_qdma -= 1;
                        self.free_bounce_slots.push(slot);
                    }
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let QueuedOp::HostToDev {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    bounce_slot,
                    from_disk,
                } = op
                else {
                    unreachable!();
                };
                let inflight = InflightDma {
                    op_id,
                    priority,
                    host_offset: if bounce_slot.is_some() {
                        None
                    } else {
                        Some(host_offset)
                    },
                    bounce_slot,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    from_disk,
                    faulted: false,
                    hardware_signaled: false,
                };
                if !accept(&inflight) {
                    return None;
                }
                queue.pop_front();
                if prio.is_background() && bounce_slot.is_some() {
                    self.bg_bounce_in_qdma -= 1;
                }
                self.inflight_dma.push(inflight);
                return Some(inflight);
            }
        }
        None
    }

    /// Record a post-enqueue CUDA failure on an in-flight Copy Engine DMA while retaining its
    /// in-flight reservation and any owned bounce slot until hardware drain is confirmed.
    ///
    /// When `hardware_signaled` is `true`, `cuStreamWriteValue64_v2` was already enqueued on
    /// `copy_stream` with the caller's success cookie before the fault, so the returned notice
    /// suppresses `completion_slot` (`None`) to prevent overwriting a completed or reused
    /// completion slot with an error sentinel while still reporting `ErrorCode::CudaFailure`.
    /// Returns `None` if `op_id` is unknown or already faulted.
    pub fn mark_dma_faulted(
        &mut self,
        op_id: OpId,
        hardware_signaled: bool,
    ) -> Option<CompletionNotice> {
        if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
            return None;
        }
        let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;
        if op.faulted {
            return None;
        }
        op.faulted = true;
        op.hardware_signaled = hardware_signaled;
        let completion_slot = if hardware_signaled {
            None
        } else {
            op.completion_slot
        };
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id,
            completion_slot,
            signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
            error: ErrorCode::CudaFailure,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Record completion of an in-flight Copy Engine DMA transfer after hardware confirms finish
    /// (or immediately when `cuMemcpyHtoDAsync` itself rejected submission).
    ///
    /// If `op_id` was already recorded via [`Self::mark_dma_faulted`], removes it and returns its
    /// bounce slot without emitting a second completion notice or crediting transferred bytes.
    pub fn complete_dma(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.inflight_dma.iter().position(|op| op.op_id == op_id)?;
        let op = self.inflight_dma.swap_remove(pos);
        if let Some(slot) = op.bounce_slot {
            self.free_bounce_slots.push(slot);
        }
        if op.faulted {
            return None;
        }
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::CudaFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::CudaFailure
            },
            bytes_disk_to_host: 0,
            bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },
            bytes_disk_to_dev: if ok && op.from_disk { op.nbytes } else { 0 },
        })
    }

    /// Pop the highest-priority eligible D2H DMA allowed by the D2H concurrency cap.
    ///
    /// Background D2H transfers yield while any `Demand` H2D DMA is active so eviction copies
    /// never compete with latency-critical H2D demand loads.
    pub fn pop_next_d2h(&mut self) -> Option<InflightD2h> {
        if self.state != ChannelState::Running || self.inflight_d2h.len() >= self.max_d2h {
            return None;
        }
        let dem_dma_active = self.dem_dma_inflight() > 0;
        for prio in [Priority::Demand, Priority::Prefetch, Priority::Warm] {
            if prio.is_background() && dem_dma_active {
                continue;
            }
            let queue = &mut self.d2h_queues[prio.index()];
            while let Some(op) = queue.pop_front() {
                if prio.is_background() && op.epoch() < self.active_epoch {
                    self.canceled_cmds = self.canceled_cmds.saturating_add(1);
                    continue;
                }
                let QueuedOp::DevToHost {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                } = op
                else {
                    unreachable!();
                };
                let inflight = InflightD2h {
                    op_id,
                    priority,
                    host_offset,
                    device_offset,
                    nbytes,
                    epoch,
                    completion_slot,
                    signal_value,
                    faulted: false,
                    hardware_signaled: false,
                };
                self.inflight_d2h.push(inflight);
                return Some(inflight);
            }
        }
        None
    }

    /// Record a post-enqueue CUDA failure on an in-flight D2H DMA while retaining its
    /// in-flight reservation until `d2h_stream` confirms drain.
    pub fn mark_d2h_faulted(
        &mut self,
        op_id: OpId,
        hardware_signaled: bool,
    ) -> Option<CompletionNotice> {
        if !matches!(self.state, ChannelState::Running | ChannelState::Draining) {
            return None;
        }
        let op = self.inflight_d2h.iter_mut().find(|op| op.op_id == op_id)?;
        if op.faulted {
            return None;
        }
        op.faulted = true;
        op.hardware_signaled = hardware_signaled;
        let completion_slot = if hardware_signaled {
            None
        } else {
            op.completion_slot
        };
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id,
            completion_slot,
            signal_value: completion_error_sentinel(ErrorCode::CudaFailure),
            error: ErrorCode::CudaFailure,
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Record completion of an in-flight D2H Copy Engine transfer.
    pub fn complete_d2h(&mut self, op_id: OpId, ok: bool) -> Option<CompletionNotice> {
        let pos = self.inflight_d2h.iter().position(|op| op.op_id == op_id)?;
        let op = self.inflight_d2h.swap_remove(pos);
        if op.faulted {
            return None;
        }
        self.completed_cmds = self.completed_cmds.saturating_add(1);
        Some(CompletionNotice {
            op_id: op.op_id,
            completion_slot: op.completion_slot,
            signal_value: if ok {
                op.signal_value
            } else {
                completion_error_sentinel(ErrorCode::CudaFailure)
            },
            error: if ok {
                ErrorCode::Ok
            } else {
                ErrorCode::CudaFailure
            },
            bytes_disk_to_host: 0,
            bytes_host_to_dev: 0,
            bytes_disk_to_dev: 0,
        })
    }

    /// Begin shutdown drain: transition `Running -> Draining` and drop all unstarted queued ops.
    ///
    /// Transitions `Idle -> Stopped` immediately. Returns `Err` if already `FailedDrain`.
    pub fn begin_drain(&mut self) -> Result<ChannelState, &'static str> {
        match self.state {
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(self.state)
            }
            ChannelState::Running => {
                self.state = ChannelState::Draining;
                let mut dropped = 0u64;
                for q in &mut self.io_non_bounce_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                for q in &mut self.io_bounce_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                for q in &mut self.dma_queues {
                    while let Some(op) = q.pop_front() {
                        if let Some(slot) = op.bounce_slot() {
                            self.free_bounce_slots.push(slot);
                        }
                        dropped += 1;
                    }
                }
                self.bg_bounce_in_qdma = 0;
                for q in &mut self.d2h_queues {
                    dropped += q.len() as u64;
                    q.clear();
                }
                self.canceled_cmds = self.canceled_cmds.saturating_add(dropped);
                Ok(self.state)
            }
            ChannelState::Draining => Ok(self.state),
            ChannelState::Stopped => Ok(self.state),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Finalize drain after storage and CUDA stream drain attempts complete.
    ///
    /// Enters `Stopped` only if every in-flight IO and DMA finished and `stream_drained` is true;
    /// otherwise transitions to `FailedDrain` so callers retain backing memory until process exit.
    pub fn finish_drain(&mut self, stream_drained: bool) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Stopped => Ok(()),
            ChannelState::Draining => {
                if stream_drained
                    && self.inflight_io.is_empty()
                    && self.inflight_dma.is_empty()
                    && self.inflight_d2h.is_empty()
                {
                    self.state = ChannelState::Stopped;
                    Ok(())
                } else {
                    self.state = ChannelState::FailedDrain;
                    Err("async transfer channel failed to confirm hardware drain")
                }
            }
            ChannelState::Idle => {
                self.state = ChannelState::Stopped;
                Ok(())
            }
            ChannelState::Running => Err("cannot finish drain before begin_drain"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }

    /// Finalize a resumable pause after storage and CUDA stream drain attempts complete.
    ///
    /// Returns to `Idle` only if every in-flight IO and DMA finished and `stream_drained` is true;
    /// otherwise transitions to `FailedDrain` so callers retain backing memory until process exit.
    pub fn finish_pause(&mut self, stream_drained: bool) -> Result<(), &'static str> {
        match self.state {
            ChannelState::Idle => Ok(()),
            ChannelState::Draining => {
                if stream_drained
                    && self.inflight_io.is_empty()
                    && self.inflight_dma.is_empty()
                    && self.inflight_d2h.is_empty()
                {
                    self.state = ChannelState::Idle;
                    Ok(())
                } else {
                    self.state = ChannelState::FailedDrain;
                    Err("async transfer channel failed to confirm hardware drain")
                }
            }
            ChannelState::Running => Err("cannot finish pause before begin_drain"),
            ChannelState::Stopped => Err("async transfer channel has already been stopped"),
            ChannelState::FailedDrain => Err("async transfer channel failed to drain"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(nbytes: u64) -> ExtentEntry {
        ExtentEntry {
            file_index: 0,
            offset: 4096,
            nbytes,
        }
    }

    #[test]
    fn demand_preempts_background_and_survives_cancel_epoch() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        // Queue two warm/prefetch DMAs and one demand DMA in epoch 1.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Warm,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Prefetch,
            host_offset: 4096,
            device_offset: 4096,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 8192,
            device_offset: 8192,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 3,
        });
        // Cancel epoch 2 drops Warm and Prefetch, leaving Demand intact.
        let notice = sched
            .enqueue(ValidatedCommand::CancelEpoch {
                min_epoch: 2,
                completion_slot: Some(3),
                signal_value: 99,
            })
            .unwrap();
        assert_eq!(notice.signal_value, 99);
        assert_eq!(sched.canceled_cmds, 2);
        assert_eq!(sched.queued_dma_count(), 1);
        let op = sched.pop_next_dma().unwrap();
        assert_eq!(op.priority, Priority::Demand);
        assert_eq!(op.signal_value, 3);
        assert!(sched.pop_next_dma().is_none());
    }

    #[test]
    fn background_depth_is_capped_while_demand_dispatches_immediately() {
        let mut sched = TransferScheduler::new(4, 1, 4, 1, 2);
        sched.start().unwrap();
        for i in 0..3u64 {
            sched.enqueue(ValidatedCommand::HostToDev {
                priority: Priority::Prefetch,
                host_offset: i * 4096,
                device_offset: i * 4096,
                nbytes: 4096,
                epoch: 5,
                completion_slot: Some(i as u32),
                signal_value: i + 1,
            });
        }
        // Only one background DMA may enter hardware (max_bg_dma = 1).
        let bg = sched.pop_next_dma().unwrap();
        assert_eq!(bg.priority, Priority::Prefetch);
        assert!(sched.pop_next_dma().is_none());
        // A newly arriving Demand op jumps ahead immediately despite bg_used == max_bg_dma.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 5,
            completion_slot: Some(7),
            signal_value: 77,
        });
        let dem = sched.pop_next_dma().unwrap();
        assert_eq!(dem.priority, Priority::Demand);
        assert_eq!(dem.signal_value, 77);
    }

    #[test]
    fn fused_disk_to_dev_preserves_bounce_slot_across_drain_and_completion() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(8192),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 55,
        });
        let io = sched.pop_next_io().unwrap();
        assert_eq!(io.bounce_slot, Some(0));
        assert_eq!(sched.free_bounce_count(), 0);
        assert_eq!(sched.unflushed_io_count(), 1);
        // An unflushed SQE cannot succeed in hardware until flushed.
        assert!(sched.complete_io(io.op_id, true).is_none());
        assert_eq!(sched.inflight_io_count(), 1);
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert_eq!(sched.unflushed_io_count(), 0);
        // Completing IO queues stage-2 DMA keeping bounce_slot=0.
        assert!(sched.complete_io(io.op_id, true).is_none());
        let dma = sched.pop_next_dma().unwrap();
        assert_eq!(dma.bounce_slot, Some(0));
        assert!(dma.from_disk);
        // Cannot release memory while DMA is in flight.
        assert!(!sched.can_release_memory());
        let notice = sched.complete_dma(dma.op_id, true).unwrap();
        assert_eq!(notice.bytes_disk_to_dev, 8192);
        assert_eq!(sched.free_bounce_count(), 1);
        sched.begin_drain().unwrap();
        sched.finish_drain(true).unwrap();
        assert!(sched.can_release_memory());
    }

    #[test]
    fn failed_drain_never_permits_memory_release() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: None,
            signal_value: 0,
        });
        let _io = sched.pop_next_io().unwrap();
        sched.begin_drain().unwrap();
        assert!(sched.finish_drain(true).is_err());
        assert_eq!(sched.state(), ChannelState::FailedDrain);
        assert!(!sched.can_release_memory());
    }

    #[test]
    fn failed_transfers_signal_error_sentinel_instead_of_success_value() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        // DiskToHost failure emits IoFailure sentinel, not requested cookie 101.
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 101,
        });
        let io = sched.pop_next_io().unwrap();
        let notice = sched.complete_io(io.op_id, false).unwrap();
        assert_eq!(notice.error, ErrorCode::IoFailure);
        assert_eq!(
            notice.signal_value,
            completion_error_sentinel(ErrorCode::IoFailure)
        );
        assert_ne!(notice.signal_value, 101);

        // Fused DiskToDev IO failure frees bounce slot and emits IoFailure sentinel.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 202,
        });
        let io2 = sched.pop_next_io().unwrap();
        let notice2 = sched.complete_io(io2.op_id, false).unwrap();
        assert_eq!(notice2.error, ErrorCode::IoFailure);
        assert_eq!(
            notice2.signal_value,
            completion_error_sentinel(ErrorCode::IoFailure)
        );
        assert_eq!(sched.free_bounce_count(), 1);

        // HostToDev failure emits CudaFailure sentinel, not requested cookie 303.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 303,
        });
        let dma = sched.pop_next_dma().unwrap();
        let notice3 = sched.complete_dma(dma.op_id, false).unwrap();
        assert_eq!(notice3.error, ErrorCode::CudaFailure);
        assert_eq!(
            notice3.signal_value,
            completion_error_sentinel(ErrorCode::CudaFailure)
        );
        assert_ne!(notice3.signal_value, 303);
    }

    #[test]
    fn faulted_dma_retains_bounce_slot_and_blocks_drain_until_hardware_finishes() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 404,
        });
        let io = sched.pop_next_io().unwrap();
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(io.op_id, true).is_none());
        let dma = sched.pop_next_dma().unwrap();
        assert_eq!(dma.bounce_slot, Some(0));
        assert_eq!(sched.free_bounce_count(), 0);

        // Partial submission failure retains bounce slot and inflight DMA count.
        let notice = sched.mark_dma_faulted(dma.op_id, false).unwrap();
        assert_eq!(notice.error, ErrorCode::CudaFailure);
        assert_eq!(notice.completion_slot, Some(0));
        assert_eq!(
            notice.signal_value,
            completion_error_sentinel(ErrorCode::CudaFailure)
        );
        assert_eq!(sched.inflight_dma_count(), 1);
        assert_eq!(sched.faulted_dma_count(), 1);
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 0);
        assert_eq!(sched.free_bounce_count(), 0);
        assert_eq!(sched.bounce_in_dma(), 1);
        assert!(!sched.can_release_memory());
        // Marking a second time is a no-op.
        assert!(sched.mark_dma_faulted(dma.op_id, false).is_none());
        assert_eq!(sched.completed_cmds, 1);

        // Drain without completing hardware DMA fails into FailedDrain and retains memory.
        let mut unconfirmed = sched.clone();
        unconfirmed.begin_drain().unwrap();
        assert!(unconfirmed.finish_drain(true).is_err());
        assert_eq!(unconfirmed.state(), ChannelState::FailedDrain);
        assert!(!unconfirmed.can_release_memory());

        // Completing after hardware drain reclaims the bounce slot without emitting a second notice.
        assert!(sched.complete_dma(dma.op_id, true).is_none());
        assert_eq!(sched.inflight_dma_count(), 0);
        assert_eq!(sched.faulted_dma_count(), 0);
        assert_eq!(sched.free_bounce_count(), 1);
        assert_eq!(sched.completed_cmds, 1);
        sched.begin_drain().unwrap();
        sched.finish_drain(true).unwrap();
        assert!(sched.can_release_memory());
    }

    #[test]
    fn hardware_signaled_faulted_dma_suppresses_completion_slot_sentinel() {
        let mut sched = TransferScheduler::new(2, 1, 2, 1, 1);
        sched.start().unwrap();
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(5),
            signal_value: 777,
        });
        let dma = sched.pop_next_dma().unwrap();
        let notice = sched.mark_dma_faulted(dma.op_id, true).unwrap();
        assert_eq!(notice.error, ErrorCode::CudaFailure);
        assert_eq!(
            notice.completion_slot, None,
            "hardware-signaled faulted DMA must not overwrite live/reused completion slot"
        );
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 1);
        assert!(sched.complete_dma(dma.op_id, true).is_none());
        assert_eq!(sched.hw_signaled_faulted_dma_count(), 0);
    }

    #[test]
    fn partial_flush_preserves_sq_fifo_order_across_completions() {
        let mut sched = TransferScheduler::new(4, 2, 2, 1, 1);
        sched.start().unwrap();
        for (slot, sig) in [(0, 101), (1, 202), (2, 303)] {
            sched.enqueue(ValidatedCommand::DiskToHost {
                priority: Priority::Demand,
                extent: ext(4096),
                host_offset: u64::from(slot) * 4096,
                epoch: 1,
                completion_slot: Some(slot),
                signal_value: sig,
            });
        }
        let op_a = sched.pop_next_io().unwrap();
        let op_b = sched.pop_next_io().unwrap();
        let op_c = sched.pop_next_io().unwrap();
        assert_eq!(sched.unflushed_io_count(), 3);

        // Partial flush submits only A.
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.is_io_flushed(op_a.op_id));
        assert!(!sched.is_io_flushed(op_b.op_id));
        assert!(!sched.is_io_flushed(op_c.op_id));

        // Completing A removes index 0 without swapping C ahead of B.
        let notice_a = sched.complete_io(op_a.op_id, true).unwrap();
        assert_eq!(notice_a.error, ErrorCode::Ok);
        assert_eq!(notice_a.signal_value, 101);

        // Next partial flush submits B (oldest remaining SQE), not C.
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.is_io_flushed(op_b.op_id));
        assert!(!sched.is_io_flushed(op_c.op_id));

        // B's real kernel CQE must be accepted and never silently dropped.
        let notice_b = sched.complete_io(op_b.op_id, true).unwrap();
        assert_eq!(notice_b.error, ErrorCode::Ok);
        assert_eq!(notice_b.signal_value, 202);

        // C remains unflushed until the final flush, then completes cleanly.
        assert!(sched.complete_io(op_c.op_id, true).is_none());
        assert_eq!(sched.mark_io_flushed(1), 1);
        let notice_c = sched.complete_io(op_c.op_id, true).unwrap();
        assert_eq!(notice_c.error, ErrorCode::Ok);
        assert_eq!(notice_c.signal_value, 303);
        assert_eq!(sched.inflight_io_count(), 0);
        assert_eq!(sched.unflushed_io_count(), 0);
    }

    #[test]
    fn background_queued_dma_bounce_residency_never_starves_demand_io() {
        // Low-RAM bounce geometry (2 slots, max_bg_io = 4): background ops may hold at most 1
        // bounce slot across inflight_io + dma_queues[bg] + inflight_dma, reserving 1 for Demand.
        let mut sched = TransferScheduler::new(4, 4, 4, 2, 2);
        sched.start().unwrap();
        assert_eq!(sched.max_bg_bounce_slots(), 1);

        // Keep one Demand H2D DMA in flight so background DMAs are suppressed in dma_queues[bg].
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 10,
        });
        let dem_dma = sched.pop_next_dma().unwrap();
        assert_eq!(sched.dem_dma_inflight(), 1);

        // Enqueue two background fused DiskToDev bounce reads.
        for i in 0..2u64 {
            sched.enqueue(ValidatedCommand::DiskToDev {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: None,
                device_offset: (i + 1) * 4096,
                epoch: 1,
                completion_slot: Some((i + 1) as u32),
                signal_value: 20 + i,
            });
        }
        // First background bounce read dispatches, completes IO, and parks in dma_queues[Prefetch]
        // retaining its bounce slot while Demand DMA suppresses background DMA.
        let bg_io1 = sched.pop_next_io().unwrap();
        assert_eq!(bg_io1.priority, Priority::Prefetch);
        assert!(bg_io1.bounce_slot.is_some());
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(bg_io1.op_id, true).is_none());
        assert_eq!(sched.bg_io_inflight(), 0);
        assert_eq!(sched.bg_bounce_in_io(), 0);
        assert_eq!(sched.bg_bounce_in_qdma(), 1);
        assert_eq!(sched.bg_bounce_held(), 1);
        assert_eq!(sched.free_bounce_count(), 1);

        // Second background bounce read must NOT take the reserved Demand bounce slot.
        assert!(sched.pop_next_io().is_none());
        assert_eq!(sched.free_bounce_count(), 1);

        // Arriving Demand fused DiskToDev dispatches immediately using the reserved slot.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 16384,
            epoch: 1,
            completion_slot: Some(3),
            signal_value: 30,
        });
        let dem_io = sched.pop_next_io().unwrap();
        assert_eq!(dem_io.priority, Priority::Demand);
        assert!(dem_io.bounce_slot.is_some());
        assert_eq!(sched.free_bounce_count(), 0);

        // A background transfer cannot join a Demand batch even after Demand retires.
        let _ = sched.complete_dma(dem_dma.op_id, true);
        assert!(sched.pop_next_dma_if(|op| op.priority == Priority::Demand).is_none());
        assert_eq!(sched.bg_bounce_in_qdma(), 1);
        assert_eq!(sched.bg_bounce_in_dma(), 0);
        let bg_dma = sched.pop_next_dma().unwrap();
        assert_eq!(bg_dma.op_id, bg_io1.op_id);
        assert_eq!(bg_dma.bounce_slot, bg_io1.bounce_slot);
        assert_eq!(bg_dma.priority, Priority::Prefetch);
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
        assert_eq!(sched.bg_bounce_in_dma(), 1);
        let _ = sched.complete_dma(bg_dma.op_id, true);
        assert_eq!(sched.bg_bounce_held(), 0);

        // Single-slot bounce pool reserves the sole slot exclusively for Demand.
        let mut single = TransferScheduler::new(4, 2, 4, 1, 1);
        single.start().unwrap();
        assert_eq!(single.max_bg_bounce_slots(), 0);
        single.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Warm,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        assert!(single.pop_next_io().is_none());
        single.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        let dem_single = single.pop_next_io().unwrap();
        assert_eq!(dem_single.priority, Priority::Demand);
        assert_eq!(dem_single.signal_value, 2);
    }

    #[test]
    fn bounce_blocked_io_does_not_head_of_line_stall_non_bounce_ops() {
        let mut sched = TransferScheduler::new(4, 2, 4, 1, 1);
        sched.start().unwrap();

        // Occupy the sole bounce slot with an in-flight Demand fused DiskToDev.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        let first = sched.pop_next_io().unwrap();
        assert_eq!(sched.free_bounce_count(), 0);

        // Queue a bounce-needing Demand DiskToDev ahead of non-bounce Demand reads.
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 1,
            completion_slot: Some(2),
            signal_value: 3,
        });
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: Some(4096),
            device_offset: 8192,
            epoch: 1,
            completion_slot: Some(3),
            signal_value: 4,
        });

        // Both non-bounce Demand reads bypass the bounce-blocked head op immediately.
        let d2h = sched.pop_next_io().unwrap();
        assert_eq!(d2h.signal_value, 3);
        assert!(d2h.bounce_slot.is_none());
        let staged = sched.pop_next_io().unwrap();
        assert_eq!(staged.signal_value, 4);
        assert!(staged.bounce_slot.is_none());
        assert!(sched.pop_next_io().is_none());
        assert_eq!(sched.queued_io_count(), 1);

        // Once the bounce slot is freed, the queued bounce Demand op dispatches.
        assert_eq!(sched.mark_io_flushed(3), 3);
        let _ = sched.complete_io(first.op_id, false);
        let unblocked = sched.pop_next_io().unwrap();
        assert_eq!(unblocked.signal_value, 2);
        assert!(unblocked.bounce_slot.is_some());
    }

    #[test]
    fn max_bg_bounce_slots_covers_small_and_large_bounce_pools() {
        // 0 and 1 slots reserve all bounce capacity for Demand (0 for background).
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 0).max_bg_bounce_slots(), 0);
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 1).max_bg_bounce_slots(), 0);
        // 2 and 3 slots reserve 1 slot for Demand.
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 2).max_bg_bounce_slots(), 1);
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 3).max_bg_bounce_slots(), 2);
        // 4+ slots reserve half the pool for Demand, capped by max_bg_io.
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 4).max_bg_bounce_slots(), 2);
        assert_eq!(TransferScheduler::new(16, 12, 16, 4, 16).max_bg_bounce_slots(), 8);
        assert_eq!(TransferScheduler::new(16, 4, 16, 4, 16).max_bg_bounce_slots(), 4);
    }

    #[test]
    fn split_io_queues_preserve_fifo_and_o1_bypass_under_deep_bounce_backlog() {
        let mut sched = TransferScheduler::new(8, 4, 8, 2, 2);
        sched.start().unwrap();

        // Keep one Demand DMA in flight so background bounce DMAs stay queued in dma_queues.
        sched.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 1,
            completion_slot: Some(0),
            signal_value: 1,
        });
        let dem_dma = sched.pop_next_dma().unwrap();

        // Park one background bounce op in dma_queues[Prefetch], exhausting max_bg_bounce_slots (1).
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Prefetch,
            extent: ext(4096),
            host_offset: None,
            device_offset: 4096,
            epoch: 1,
            completion_slot: Some(1),
            signal_value: 2,
        });
        let bg_first = sched.pop_next_io().unwrap();
        assert_eq!(sched.mark_io_flushed(1), 1);
        assert!(sched.complete_io(bg_first.op_id, true).is_none());
        assert_eq!(sched.bg_bounce_in_qdma(), 1);

        // Enqueue 1,024 bounce-blocked Prefetch DiskToDev ops ahead of 3 non-bounce Prefetch ops.
        for i in 0..1024u64 {
            sched.enqueue(ValidatedCommand::DiskToDev {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: None,
                device_offset: (i + 2) * 4096,
                epoch: 1,
                completion_slot: None,
                signal_value: 100 + i,
            });
        }
        for i in 0..3u64 {
            sched.enqueue(ValidatedCommand::DiskToHost {
                priority: Priority::Prefetch,
                extent: ext(4096),
                host_offset: i * 4096,
                epoch: 1,
                completion_slot: None,
                signal_value: 5000 + i,
            });
        }
        // All 3 non-bounce reads bypass the 1,024 bounce-blocked ops in O(1) FIFO order.
        for i in 0..3u64 {
            let op = sched.pop_next_io().unwrap();
            assert_eq!(op.signal_value, 5000 + i);
            assert!(op.bounce_slot.is_none());
        }
        assert!(sched.pop_next_io().is_none());

        // Advancing epoch drops stale background bounce ops from both io_bounce_queues and dma_queues,
        // resetting bg_bounce_in_qdma to 0 and reclaiming the bounce slot.
        let dropped = sched.advance_epoch(2);
        assert_eq!(dropped, 1025);
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
        assert_eq!(sched.free_bounce_count(), 2);

        // When bounce_allowed is true, bounce and non-bounce ops merge in exact FIFO op_id order.
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 0,
            epoch: 2,
            completion_slot: None,
            signal_value: 9001,
        });
        sched.enqueue(ValidatedCommand::DiskToDev {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: None,
            device_offset: 0,
            epoch: 2,
            completion_slot: None,
            signal_value: 9002,
        });
        sched.enqueue(ValidatedCommand::DiskToHost {
            priority: Priority::Demand,
            extent: ext(4096),
            host_offset: 4096,
            epoch: 2,
            completion_slot: None,
            signal_value: 9003,
        });
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9001);
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9002);
        assert_eq!(sched.pop_next_io().unwrap().signal_value, 9003);

        // Drain clears bg_bounce_in_qdma even when background bounce DMAs are still queued.
        let _ = sched.complete_dma(dem_dma.op_id, true);
        sched.begin_drain().unwrap();
        assert_eq!(sched.bg_bounce_in_qdma(), 0);
    }
}
