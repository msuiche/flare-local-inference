/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::io::{ErrorKind, IoSlice, Read, Write};
use std::time::{Duration, Instant};

use crate::cache::Fence;
use crate::execution::threaded::protocol::{OUTPUT_DIGEST_BYTES, OutputDigest, output_digest};
use crate::execution::{
    BufferReadback, ExecutionManifest, FrameCompletion, OwnedUpload, RankStream, Upload,
};
use crate::{Error, ExecutionError, Failure, Result};

pub(super) const HELLO: u8 = 1;
pub(super) const PREPARE: u8 = 2;
pub(super) const READY: u8 = 3;
pub(super) const COMMIT: u8 = 4;
pub(super) const COMPLETE: u8 = 5;
pub(super) const DRAIN: u8 = 6;
pub(super) const DRAINED: u8 = 7;
pub(super) const RELEASE: u8 = 8;
pub(super) const FAILED: u8 = 9;
pub(super) const PREPARE_MORE: u8 = 10;
pub(super) const TUNE: u8 = 11;
pub(super) const TUNED: u8 = 12;
pub(super) const STARTED: u8 = 13;
pub(super) const SLEEP: u8 = 14;
pub(super) const SLEPT: u8 = 15;
pub(super) const WAKE: u8 = 16;
pub(super) const WOKEN: u8 = 17;
pub(super) const MIGRATE_KV: u8 = 18;
pub(super) const MIGRATED_KV: u8 = 19;
pub(super) const PAUSE_ROCE: u8 = 20;
pub(super) const PAUSED_ROCE: u8 = 21;
pub(super) const RESET_ROCE: u8 = 22;
pub(super) const RESUMED_ROCE: u8 = 23;
/// Sub-operations carried in the first byte of a `SLEEP` frame payload.
pub(super) const SLEEP_OP_EXECUTE: u8 = 0;
pub(super) const SLEEP_OP_VALIDATE: u8 = 1;
/// Status byte carried in `SLEPT` and `WOKEN` replies.
pub(super) const REPLY_OK: u8 = 0;
pub(super) const REPLY_RECOVERABLE_INVALID: u8 = 1;
pub(super) const REPLY_RECOVERABLE_CAPACITY: u8 = 2;
const MAX_PACKET: usize = 64 * 1024 * 1024;
const INITIAL_RX_CAPACITY: usize = 64 * 1024;
const MAX_RETAINED_RX_CAPACITY: usize = 256 * 1024;
const READ_CHUNK_SIZE: usize = 64 * 1024;
pub(super) const TIMEOUT: Duration = Duration::from_secs(120);
pub(super) const SLEEP_TIMEOUT_PAD: Duration = Duration::from_secs(300);
pub(super) const WAKE_TIMEOUT: Duration = Duration::from_secs(600);

pub(super) fn invalid(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

fn io(error: std::io::Error) -> Error {
    ExecutionError::Worker(Failure::caused_by(
        "tensor-parallel control socket failed",
        error,
    ))
    .into()
}

fn remaining(deadline: Instant) -> Result<Duration> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(invalid("tensor-parallel control deadline expired"));
    }
    Ok(left)
}

pub(super) struct Channel {
    pub stream: RankStream,
    rx_buf: Vec<u8>,
    rx_head: usize,
    read_scratch: Vec<u8>,
    nonblocking: bool,
    // Set when `send` fails after writing part of a frame, preventing subsequent
    // error-path `FAILED` writes from corrupting the stream mid-packet.
    write_corrupted: bool,
}

impl Channel {
    pub fn new(stream: impl Into<RankStream>) -> Result<Self> {
        let stream = stream.into();
        // Deadline-bounded receives use nonblocking polling; keep SO_RCVTIMEO unset so
        // idle blocking waits (e.g. Windows) never hit a native timeout and leave the socket
        // in an indeterminate state.
        stream.set_read_timeout(None).map_err(io)?;
        stream.set_write_timeout(Some(TIMEOUT)).map_err(io)?;
        stream.set_nonblocking(false).map_err(io)?;
        Ok(Self {
            stream,
            rx_buf: Vec::with_capacity(INITIAL_RX_CAPACITY),
            rx_head: 0,
            read_scratch: vec![0u8; READ_CHUNK_SIZE],
            nonblocking: false,
            write_corrupted: false,
        })
    }

    #[cfg(test)]
    pub fn rx_capacity(&self) -> usize {
        self.rx_buf.capacity()
    }

    pub fn nonblocking(&mut self, enabled: bool) -> Result<()> {
        if self.nonblocking == enabled {
            return Ok(());
        }
        self.stream.set_nonblocking(enabled).map_err(io)?;
        self.nonblocking = enabled;
        Ok(())
    }

    /// True only when at least one complete framed packet (or an oversized header error)
    /// is already buffered in memory, so callers can process it without touching the socket
    /// and will never hot-spin on an incomplete fragment.
    pub fn has_complete_buffered_packet(&self) -> bool {
        let avail = self.rx_buf.len() - self.rx_head;
        if avail < 5 {
            return false;
        }
        let size =
            u32::from_le_bytes(self.rx_buf[self.rx_head + 1..self.rx_head + 5].try_into().unwrap())
                as usize;
        size > MAX_PACKET || avail >= 5 + size
    }

    /// Wait up to `timeout` for this channel to become readable, returning immediately if a
    /// complete packet is already buffered.
    #[cfg(unix)]
    pub fn poll_readable_once(&self, timeout: Duration) -> Result<bool> {
        if self.has_complete_buffered_packet() {
            return Ok(true);
        }
        self.stream.poll_readable_once(timeout).map_err(io)
    }

    pub fn send(&mut self, tag: u8, data: &[u8]) -> Result<()> {
        if self.write_corrupted {
            return Err(invalid(
                "tensor-parallel control stream is unusable after partial write",
            ));
        }
        if data.len() > MAX_PACKET {
            return Err(invalid(
                "tensor-parallel control packet exceeds its size limit",
            ));
        }
        let mut header = [0u8; 5];
        header[0] = tag;
        header[1..].copy_from_slice(&(data.len() as u32).to_le_bytes());
        let total = 5 + data.len();
        let deadline = Instant::now() + TIMEOUT;
        let mut written = 0usize;
        let mut retrying = false;
        let mut adjusted_write_timeout = false;
        let result = (|| -> Result<()> {
            while written < total {
                if retrying {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(io(std::io::Error::new(
                            ErrorKind::TimedOut,
                            "tensor-parallel control write deadline expired",
                        )));
                    }
                    if !self.nonblocking {
                        self.stream
                            .set_write_timeout(Some(remaining))
                            .map_err(io)?;
                        adjusted_write_timeout = true;
                    }
                }
                let step = if written < 5 {
                    let slices = [IoSlice::new(&header[written..]), IoSlice::new(data)];
                    self.stream.write_vectored(&slices)
                } else {
                    self.stream.write(&data[written - 5..])
                };
                match step {
                    Ok(0) => {
                        return Err(io(std::io::Error::new(
                            ErrorKind::WriteZero,
                            "tensor-parallel control socket closed during write",
                        )));
                    }
                    Ok(n) => {
                        written += n;
                        if written < total {
                            retrying = true;
                        }
                    }
                    Err(error) if error.kind() == ErrorKind::Interrupted => {
                        retrying = true;
                        continue;
                    }
                    Err(error) if error.kind() == ErrorKind::WouldBlock && self.nonblocking => {
                        retrying = true;
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            return Err(io(std::io::Error::new(
                                ErrorKind::TimedOut,
                                "tensor-parallel control write deadline expired",
                            )));
                        }
                        #[cfg(unix)]
                        {
                            // `poll_writable_until` wakes on `POLLOUT`, `POLLHUP`, or `POLLERR`;
                            // any socket error is surfaced by the subsequent write attempt.
                            match self.stream.poll_writable_until(Some(remaining)) {
                                Ok(true) => {}
                                Ok(false) => {
                                    return Err(io(std::io::Error::new(
                                        ErrorKind::TimedOut,
                                        "tensor-parallel control write deadline expired",
                                    )));
                                }
                                Err(poll_err) => {
                                    return Err(io(poll_err));
                                }
                            }
                        }
                        #[cfg(not(unix))]
                        {
                            std::thread::sleep(remaining.min(Duration::from_micros(250)));
                        }
                    }
                    Err(error) => {
                        // A blocking send timeout leaves the TCP stream in an indeterminate
                        // state even when zero bytes are reported; never append another frame.
                        if !self.nonblocking
                            && matches!(
                                error.kind(),
                                ErrorKind::TimedOut | ErrorKind::WouldBlock
                            )
                        {
                            self.write_corrupted = true;
                        }
                        return Err(io(error));
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() && written > 0 && written < total {
            self.write_corrupted = true;
        }
        if adjusted_write_timeout {
            let _ = self.stream.set_write_timeout(Some(TIMEOUT));
        }
        result
    }

    fn try_extract_packet(&mut self) -> Result<Option<(u8, Vec<u8>)>> {
        let avail = self.rx_buf.len() - self.rx_head;
        if avail < 5 {
            return Ok(None);
        }
        let tag = self.rx_buf[self.rx_head];
        let size =
            u32::from_le_bytes(self.rx_buf[self.rx_head + 1..self.rx_head + 5].try_into().unwrap())
                as usize;
        if size > MAX_PACKET {
            return Err(invalid("oversized tensor-parallel control packet"));
        }
        let frame_len = 5 + size;
        if avail < frame_len {
            return Ok(None);
        }
        let payload_start = self.rx_head + 5;
        let payload_end = self.rx_head + frame_len;
        if tag == FAILED {
            let message = String::from_utf8_lossy(&self.rx_buf[payload_start..payload_end])
                .into_owned();
            self.consume_rx(frame_len);
            return Err(invalid(format!("tensor-parallel peer failed: {message}")));
        }
        let payload = self.rx_buf[payload_start..payload_end].to_vec();
        self.consume_rx(frame_len);
        Ok(Some((tag, payload)))
    }

    fn consume_rx(&mut self, count: usize) {
        self.rx_head += count;
        if self.rx_head == self.rx_buf.len() {
            self.rx_buf.clear();
            self.rx_head = 0;
            if self.rx_buf.capacity() > MAX_RETAINED_RX_CAPACITY {
                self.rx_buf = Vec::with_capacity(INITIAL_RX_CAPACITY);
            }
        } else if self.rx_head >= INITIAL_RX_CAPACITY && self.rx_head * 2 >= self.rx_buf.len() {
            let remaining = self.rx_buf.len() - self.rx_head;
            self.rx_buf.copy_within(self.rx_head.., 0);
            self.rx_buf.truncate(remaining);
            self.rx_head = 0;
        }
    }

    pub fn poll(&mut self) -> Result<Option<(u8, Vec<u8>)>> {
        self.poll_until(None)
    }

    fn poll_until(&mut self, deadline: Option<Instant>) -> Result<Option<(u8, Vec<u8>)>> {
        loop {
            if let Some(packet) = self.try_extract_packet()? {
                return Ok(Some(packet));
            }
            if let Some(deadline) = deadline {
                remaining(deadline)?;
            }
            if self.rx_head > 0 && self.rx_buf.capacity() - self.rx_buf.len() < READ_CHUNK_SIZE {
                let remaining = self.rx_buf.len() - self.rx_head;
                self.rx_buf.copy_within(self.rx_head.., 0);
                self.rx_buf.truncate(remaining);
                self.rx_head = 0;
            }
            match self.stream.read(&mut self.read_scratch) {
                Ok(0) => return Err(invalid("tensor-parallel peer disconnected")),
                Ok(count) => self.rx_buf.extend_from_slice(&self.read_scratch[..count]),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Ok(None);
                }
                Err(error) => return Err(io(error)),
            }
        }
    }

    /// Wait for the next message, without a deadline when `idle`.
    pub fn wait(&mut self, idle: bool) -> Result<(u8, Vec<u8>)> {
        self.wait_until((!idle).then(|| Instant::now() + TIMEOUT))
    }

    fn wait_until(&mut self, deadline: Option<Instant>) -> Result<(u8, Vec<u8>)> {
        if self.nonblocking || deadline.is_none() {
            return self.wait_for_packet(deadline);
        }
        // A deadline bounds reads, not delivery of a packet already in memory.
        if let Some(message) = self.try_extract_packet()? {
            return Ok(message);
        }
        self.nonblocking(true)?;
        let result = self.wait_for_packet(deadline);
        self.nonblocking(false)?;
        result
    }

    fn wait_for_packet(&mut self, deadline: Option<Instant>) -> Result<(u8, Vec<u8>)> {
        loop {
            if let Some(message) = self.poll_until(deadline)? {
                return Ok(message);
            }
            if !self.nonblocking {
                // Blocking receives run with SO_RCVTIMEO unset; if a native timeout fires anyway,
                // fail closed rather than retrying on a potentially indeterminate socket.
                return Err(io(std::io::Error::new(
                    ErrorKind::TimedOut,
                    "blocking tensor-parallel read timed out",
                )));
            }
            let timeout = deadline.map(remaining).transpose()?;
            #[cfg(unix)]
            match timeout {
                Some(left) => self.stream.poll_readable_once(left).map_err(io)?,
                None => self.stream.poll_readable_until(None).map_err(io)?,
            };
            #[cfg(not(unix))]
            std::thread::sleep(timeout.unwrap_or(Duration::MAX).min(Duration::from_micros(250)));
        }
    }

    pub fn receive(&mut self, expected: u8) -> Result<Vec<u8>> {
        self.receive_until(expected, Instant::now() + TIMEOUT)
    }

    pub fn receive_until(&mut self, expected: u8, deadline: Instant) -> Result<Vec<u8>> {
        let (tag, data) = self.wait_until(Some(deadline))?;
        if tag != expected {
            return Err(invalid(format!(
                "expected rank message {expected}, received {tag}"
            )));
        }
        Ok(data)
    }
}

pub(super) fn number(bytes: &mut Vec<u8>, value: usize) {
    bytes.extend_from_slice(&(value as u64).to_le_bytes());
}

pub(super) fn encode_page_pairs(
    pairs: &[(crate::cache::PageId, crate::cache::PageId)],
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + pairs.len() * 8);
    number(&mut bytes, pairs.len());
    for &(src, dst) in pairs {
        bytes.extend_from_slice(&src.0.to_le_bytes());
        bytes.extend_from_slice(&dst.0.to_le_bytes());
    }
    bytes
}

pub(super) fn decode_page_pairs(
    bytes: &[u8],
) -> Result<Vec<(crate::cache::PageId, crate::cache::PageId)>> {
    let mut reader = Reader(bytes);
    let count = reader.number()?;
    let payload_len = count
        .checked_mul(8)
        .ok_or_else(|| invalid("KV page migration count overflow"))?;
    let payload = reader.bytes(payload_len)?;
    reader.end()?;
    let mut pairs = Vec::with_capacity(count);
    for chunk in payload.chunks_exact(8) {
        let src = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let dst = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        pairs.push((crate::cache::PageId(src), crate::cache::PageId(dst)));
    }
    Ok(pairs)
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    number(bytes, value.len());
    bytes.extend_from_slice(value.as_bytes());
}

pub(super) struct Reader<'a>(pub &'a [u8]);
impl<'a> Reader<'a> {
    pub fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        if count > self.0.len() {
            return Err(invalid("truncated tensor-parallel control packet"));
        }
        let (value, rest) = self.0.split_at(count);
        self.0 = rest;
        Ok(value)
    }
    pub fn number(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
            .map_err(|_| invalid("unaddressable tensor-parallel control value"))
    }
    pub fn end(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(invalid("trailing tensor-parallel control bytes"))
        }
    }
}

pub(super) fn validate_completion_packet(manifest: &ExecutionManifest) -> Result<()> {
    let readiness = manifest.buffers.iter().find(|buffer| buffer.name == "readiness_timestamps")
        .map_or(0, |buffer| buffer.shape[1] / 3);
    let sidecars = usize::from(manifest.graphs.iter().any(|graph| graph.confidence_width > 0))
        + usize::from(manifest.buffers.iter().any(|buffer| buffer.name == "completion_speculative_survival"));
    let bytes = manifest.request_capacity().checked_mul(manifest.completion_fields())
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| manifest.request_capacity().checked_mul(manifest.completion_token_capacity - 1)
            .and_then(|sidecar| sidecar.checked_mul(4 * sidecars)).and_then(|sidecar| n.checked_add(sidecar)))
        .and_then(|n| n.checked_add((9 + 2 * readiness) * 8));
    let too_large = || invalid("prepared completion frame exceeds the tensor-parallel control packet capacity");
    let room = bytes.and_then(|n| MAX_PACKET.checked_sub(n)).ok_or_else(too_large)?;
    // Only the completing graph contributes a trailer: an 8-byte count word plus 40 bytes
    // (8-byte nbytes + 32-byte Blake2b-256 digest) per all-rank output binding.
    // No all-rank outputs means no trailer bytes.
    for graph in &manifest.graphs {
        let count = graph.all_rank_output_bindings().count();
        if count > 0 {
            let trailer = count
                .checked_mul(OUTPUT_DIGEST_WIRE_BYTES)
                .and_then(|n| n.checked_add(8));
            if trailer.and_then(|n| room.checked_sub(n)).is_none() {
                return Err(too_large());
            }
        }
    }
    Ok(())
}

/// Logical I/O schema only; CUDA addresses and handles never cross processes.
pub(in crate::execution) fn layout(manifest: &ExecutionManifest) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in [
        11,
        manifest.completion_token_capacity,
        manifest.max_active,
        manifest.input_frame_bytes,
        manifest.buffers.len(),
        manifest.graphs.len(),
    ] {
        number(&mut bytes, value);
    }
    for buffer in &manifest.buffers {
        string(&mut bytes, &buffer.name);
        string(&mut bytes, &format!("{:?}", buffer.dtype));
        number(&mut bytes, buffer.nbytes);
        number(&mut bytes, buffer.shape.len());
        for value in buffer.shape.iter().chain(&buffer.strides) {
            number(&mut bytes, *value);
        }
    }
    for graph in &manifest.graphs {
        string(&mut bytes, &graph.name);
        string(
            &mut bytes,
            &format!("{:?}/{:?}", graph.kind, graph.sampling_mode),
        );
        for value in [
            graph.batch_capacity,
            graph.token_capacity,
            graph.confidence_width,
            graph.packed_token_capacity,
            graph.prefill_capacity,
            graph.input_bindings.len(),
        ] {
            number(&mut bytes, value);
        }
        if graph.kind == super::super::GraphKind::Speculative {
            number(&mut bytes, graph.draft_tokens);
        }
        number(&mut bytes, graph.output_bindings.len());
        for binding in &graph.output_bindings {
            string(&mut bytes, &binding.buffer_name);
            number(&mut bytes, usize::from(binding.rank_zero_only));
        }
        number(&mut bytes, graph.tuned_bindings.len());
        for binding in &graph.tuned_bindings {
            string(&mut bytes, &binding.buffer);
            string(&mut bytes, &binding.tuning_graph);
        }
        for binding in &graph.input_bindings {
            string(&mut bytes, &binding.buffer_name);
            number(&mut bytes, binding.host_offset);
            number(&mut bytes, binding.nbytes);
        }
    }
    number(&mut bytes, manifest.tuning_graphs.len());
    for graph in &manifest.tuning_graphs {
        string(&mut bytes, &graph.name);
        string(&mut bytes, &graph.status_buffer);
        number(&mut bytes, graph.outputs.len());
        for output in &graph.outputs { string(&mut bytes, output); }
    }
    number(&mut bytes, manifest.persistent_workers.len());
    for worker in &manifest.persistent_workers {
        number(&mut bytes, worker.worker_sm_count as usize);
        string(&mut bytes, &worker.graph);
        number(&mut bytes, worker.metrics_count);
    }
    number(&mut bytes, usize::from(manifest.cache.is_some()));
    if let Some(cache) = &manifest.cache {
        for value in [cache.page_tokens, cache.page_capacity, cache.row_capacity] {
            number(&mut bytes, value as usize);
        }
        number(&mut bytes, cache.snapshot_pages.len());
        for range in &cache.snapshot_pages {
            number(&mut bytes, range.start as usize);
            number(&mut bytes, range.end as usize);
        }
    }
    bytes
}

/// Split validated uploads into bounded packets while preserving element alignment,
/// reusing `packet` across steps.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_into(
    packet: &mut Vec<u8>,
    manifest: &ExecutionManifest,
    fence: Fence,
    graph: usize,
    requires_empty_queue: bool,
    blocks_following: bool,
    uploads: &[Upload<'_>],
    mut send: impl FnMut(u8, &[u8]) -> Result<()>,
) -> Result<()> {
    let capacity = uploads.iter().fold(32usize, |size, upload| {
        size.saturating_add(24).saturating_add(upload.bytes.len())
    }).min(MAX_PACKET);
    packet.clear();
    packet.reserve(capacity);
    let step_flags = (usize::from(requires_empty_queue) << 1) | usize::from(blocks_following);
    for value in [fence.0 as usize, graph, step_flags, 0] {
        number(packet, value);
    }
    let mut count = 0;
    let mut flush = |packet: &mut Vec<u8>, count: &mut usize, tag| -> Result<()> {
        packet[24..32].copy_from_slice(&(*count as u64).to_le_bytes());
        send(tag, packet)?;
        packet.truncate(32);
        *count = 0;
        Ok(())
    };
    for upload in uploads {
        let index = manifest.buffers.iter()
            .position(|buffer| buffer.name == upload.buffer)
            .ok_or_else(|| invalid("rank upload buffer is absent"))?;
        let alignment = manifest.buffers[index].dtype.size();
        let mut offset = upload.offset;
        let mut bytes = upload.bytes;
        while !bytes.is_empty() {
            let available = MAX_PACKET.saturating_sub(packet.len() + 24);
            let size = (available / alignment * alignment).min(bytes.len());
            if size == 0 {
                flush(packet, &mut count, PREPARE_MORE)?;
                continue;
            }
            for value in [index, offset, size] {
                number(packet, value);
            }
            packet.extend_from_slice(&bytes[..size]);
            count += 1;
            offset += size;
            bytes = &bytes[size..];
        }
    }
    flush(packet, &mut count, PREPARE)?;
    packet.clear();
    if packet.capacity() > MAX_RETAINED_RX_CAPACITY {
        *packet = Vec::with_capacity(INITIAL_RX_CAPACITY);
    }
    Ok(())
}

pub(super) fn receive_prepare(
    channel: &mut Channel,
    manifest: &ExecutionManifest,
    mut tag: u8,
    mut bytes: Vec<u8>,
) -> Result<(Fence, usize, bool, bool, Vec<OwnedUpload>)> {
    let mut identity = None;
    let mut remaining = manifest.input_frame_bytes;
    let mut owned: Vec<OwnedUpload> = Vec::new();
    loop {
        if ![PREPARE, PREPARE_MORE].contains(&tag) {
            return Err(invalid("expected rank prepare packet"));
        }
        let mut reader = Reader(&bytes);
        let fence = Fence(reader.number()? as u64);
        let graph = reader.number()?;
        let (requires_empty_queue, blocks_following) = match reader.number()? {
            0 => (false, false),
            1 => (false, true),
            2 => (true, false),
            3 => (true, true),
            _ => return Err(invalid("invalid step barrier flags")),
        };
        let received = (fence, graph, requires_empty_queue, blocks_following);
        if identity.is_some_and(|expected| expected != received) {
            return Err(invalid("rank prepare packet identity differs"));
        }
        identity = Some(received);
        let part = uploads(manifest, &mut reader, &mut remaining)?;
        reader.end()?;
        if tag == PREPARE_MORE && part.is_empty() {
            return Err(invalid("empty rank prepare continuation"));
        }
        for upload in part {
            if let Some(previous) = owned.last_mut().filter(|previous| {
                previous.buffer == upload.buffer
                    && previous.offset.checked_add(previous.bytes.len()) == Some(upload.offset)
            }) {
                previous.bytes.extend_from_slice(&upload.bytes);
            } else {
                owned.push(upload);
            }
        }
        if tag == PREPARE {
            return Ok((fence, graph, requires_empty_queue, blocks_following, owned));
        }
        (tag, bytes) = channel.wait(false)?;
    }
}

pub(super) fn uploads(
    manifest: &ExecutionManifest,
    data: &mut Reader<'_>,
    remaining: &mut usize,
) -> Result<Vec<OwnedUpload>> {
    let count = data.number()?;
    if count > manifest.input_frame_bytes || count > data.0.len() / 24 {
        return Err(invalid("invalid rank upload count"));
    }
    let mut uploads = Vec::with_capacity(count);
    for _ in 0..count {
        let buffer = manifest
            .buffers
            .get(data.number()?)
            .ok_or_else(|| invalid("rank upload buffer index out of range"))?;
        let offset = data.number()?;
        let count = data.number()?;
        if count == 0 || count > *remaining {
            return Err(invalid("rank uploads exceed the input-frame extent"));
        }
        *remaining -= count;
        uploads.push(OwnedUpload {
            buffer: buffer.name.clone(),
            offset,
            bytes: data.bytes(count)?.to_vec(),
        });
    }
    Ok(uploads)
}

#[cfg(test)]
pub(super) fn completion(value: &FrameCompletion) -> Vec<u8> {
    let mut bytes = Vec::new();
    completion_into(value, &mut bytes);
    bytes
}

pub(super) fn completion_into(value: &FrameCompletion, bytes: &mut Vec<u8>) {
    bytes.clear();
    number(bytes, value.fence.0 as usize);
    number(bytes, value.graph_index);
    number(bytes, usize::from(value.timing.gpu_ns[0].is_some()));
    number(bytes, value.timing.gpu_ns[0].unwrap_or(0) as usize);
    number(bytes, value.timing.wall_ns as usize);
    number(bytes, usize::from(value.timing.queued));
    number(bytes, value.timing.readiness.map_or(0, |samples| samples.len));
    if let Some(samples) = value.timing.readiness {
        for pair in &samples.intervals[..samples.len] {
            number(bytes, pair[0] as usize);
            number(bytes, pair[1] as usize);
        }
    }
    number(bytes, usize::from(value.proposal_confidence.is_some()));
    if let Some(rows) = &value.proposal_confidence {
        for value in rows.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    number(bytes, usize::from(value.speculative_survival.is_some()));
    if let Some(rows) = &value.speculative_survival {
        for value in rows.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    for record in value.records.iter() {
        for field in record.fields() {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
    }
}

pub(super) fn proposal_confidence(reader: &mut Reader<'_>, slots: usize, token_capacity: usize) -> Result<Option<Vec<Vec<f32>>>> {
    match reader.number()? {
        0 => Ok(None),
        1 => {
            let mut rows = vec![vec![0.0; token_capacity - 1]; slots];
            for value in rows.iter_mut().flatten() {
                *value = f32::from_le_bytes(reader.bytes(4)?.try_into().unwrap());
            }
            Ok(Some(rows))
        }
        _ => Err(invalid("invalid proposal confidence presence")),
    }
}

pub(super) fn speculative_survival(reader: &mut Reader<'_>, slots: usize, token_capacity: usize) -> Result<Option<Vec<Vec<f32>>>> {
    match reader.number()? {
        0 => Ok(None),
        1 => {
            let mut rows = vec![vec![-1.0; token_capacity - 1]; slots];
            for value in rows.iter_mut().flatten() {
                *value = f32::from_le_bytes(reader.bytes(4)?.try_into().unwrap());
            }
            Ok(Some(rows))
        }
        _ => Err(invalid("invalid speculative survival presence")),
    }
}

pub(super) fn timing(reader: &mut Reader<'_>) -> Result<super::super::ExecutionTiming> {
    let present = reader.number()?;
    let gpu_ns = reader.number()? as u64;
    let wall_ns = reader.number()? as u64;
    let queued = reader.number()?;
    if present > 1 || queued > 1 || (present == 0 && gpu_ns != 0) {
        return Err(invalid("invalid rank timing interval"));
    }
    let count = reader.number()?;
    if count > super::super::MAX_READINESS_INTERVALS {
        return Err(invalid("rank readiness interval count exceeds capacity"));
    }
    let readiness = if count == 0 { None } else {
        let mut samples = super::super::ReadinessIntervals { len: count, ..Default::default() };
        for pair in &mut samples.intervals[..count] {
            *pair = [reader.number()? as u64, reader.number()? as u64];
            if pair[0] < pair[1] {
                return Err(invalid("rank readiness interval excludes part of its barrier"));
            }
        }
        Some(samples)
    };
    Ok(super::super::ExecutionTiming {
        readiness,
        grammar_wait_ns: None,
        gpu_ns: [
            (present == 1).then_some(gpu_ns),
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
            None,
        ],
        wall_ns,
        queued: queued == 1,
    })
}

/// Per-binding socket trailer width: 8-byte byte length + 32-byte Blake2b-256 digest.
pub(super) const OUTPUT_DIGEST_WIRE_BYTES: usize = 8 + OUTPUT_DIGEST_BYTES;

/// Append compact `(nbytes, blake2b-256)` digests of a rank's all-rank output readbacks
/// to an encoded `COMPLETE` packet: a count word, then one 8-byte byte length and 32-byte
/// Blake2b-256 digest per output in binding declaration order. A frame without all-rank
/// outputs appends nothing, so its packet is unchanged.
pub(super) fn append_output_digests(bytes: &mut Vec<u8>, outputs: &[BufferReadback]) {
    if outputs.is_empty() {
        return;
    }
    bytes.reserve(8 + outputs.len() * OUTPUT_DIGEST_WIRE_BYTES);
    number(bytes, outputs.len());
    for output in outputs {
        number(bytes, output.bytes.len());
        bytes.extend_from_slice(&output_digest(&output.bytes));
    }
}

/// Read a peer's `(nbytes, blake2b-256)` digests for `graph`'s all-rank output readbacks
/// from the rest of an encoded `COMPLETE` packet. Names, dtypes, and shapes come from rank
/// zero's manifest, which the peer's `HELLO` layout matched.
pub(super) fn output_digests(
    reader: &mut Reader<'_>,
    manifest: &ExecutionManifest,
    graph: usize,
) -> Result<Vec<OutputDigest>> {
    let Some(descriptor) = manifest.graphs.get(graph) else {
        return end_without_outputs(reader);
    };
    let expected = descriptor.all_rank_output_bindings().count();
    if expected == 0 {
        return end_without_outputs(reader);
    }
    if reader.number()? != expected {
        return Err(invalid("rank output readback count differs from its ABI"));
    }
    descriptor
        .all_rank_output_bindings()
        .map(|binding| {
            let buffer = manifest.buffer(&binding.buffer_name)?;
            let nbytes = reader.number()?;
            if nbytes != buffer.nbytes {
                return Err(invalid("rank output readback size differs from its ABI"));
            }
            let digest: [u8; OUTPUT_DIGEST_BYTES] = reader
                .bytes(OUTPUT_DIGEST_BYTES)?
                .try_into()
                .expect("exact digest length");
            Ok(OutputDigest {
                buffer_name: binding.buffer_name.clone(),
                nbytes,
                digest,
            })
        })
        .collect()
}

fn end_without_outputs(reader: &mut Reader<'_>) -> Result<Vec<OutputDigest>> {
    if reader.0.is_empty() {
        Ok(Vec::new())
    } else {
        Err(invalid("rank completion size differs from its ABI"))
    }
}
