/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native Rust RoCE RDMA proxy engine supporting both 32-bit sequence cores
//! (proxy ABIs 9, 10, 11, and 14) and 64-bit sequence cores (proxy ABI 15).
//!
//! Drives all ten GPU-doorbell collective modes (one-shot, pipelined two-shot,
//! reduce-scatter, shard-gather, variable-length all-gather, 4-rank two-step
//! ring, and 1-hop bidirectional closed-ring RS/AG/RSAG), experimental CPU ring
//! mailbox relaying, paired-cable all-gather relaying, and per-egress-HCA 128 KiB
//! hardware-hairpin pacing.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::abi::{
    CREDIT_AG, CREDIT_RS, HAIRPIN_MAX_INFLIGHT_SEGS, HAIRPIN_SEG_BYTES, KIND_ONESHOT,
    KIND_RING2_STEP1, KIND_RING2_STEP2, KIND_VARLEN, PIPE_PHASE_AG, PIPE_PHASE_RS,
    RING_CHUNK_BYTES, RING_COMPLETION, RING_WINDOW, RING2_MAX_OUTSTANDING, RING2_SIGNAL_STRIDE,
    ROCE_BLOB_BYTES, ROCE_FLAG_STRIDE, ROCE_IDLE_SPINS, ROCE_MAX_CHUNKS, ROCE_MAX_HCAS,
    ROCE_MAX_LANES, ROCE_MAX_PEERS, ROCE_MAX_RAILS, ROCE_RELAY_OPS, ROCE_RESERVE_OPS,
    ROCE_SEND_DEPTH, ROCE_SLOTS, ROCE_VARLEN_MAX_CHUNKS, ROCE_WFE_IDLE_PARKS, RingDescriptor,
    RingMailbox, RoceBlob, RoceSeqAbi, credit_phases, kind_1hop, kind_phases, rail_stripe_packs,
    ring_ack_offset, ring_bytes, ring_dir_shard_bounds, ring_inbox_offset, ring_outgoing_offset,
    ring_slot, roce_layout_for_abi, shard_start,
};
use super::verbs::{
    IBV_WC_SUCCESS, LiveVerbs, QpConnectParams, RdmaWriteOp, VerbsBackend, WorkCompletion,
};

/// Bounded deadline for draining in-flight RDMA completions and relay mailboxes during rollover pause.
const PAUSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

struct AlignedBuffer {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: Exclusively owned by the proxy and freed only after MRs are deregistered and the thread stops.
unsafe impl Send for AlignedBuffer {}

impl AlignedBuffer {
    fn alloc_zeroed_page_aligned(size: usize) -> Result<Self, String> {
        let layout = Layout::from_size_align(size.max(4096), 4096)
            .map_err(|e| format!("ring mailbox layout: {e}"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("ring mailbox allocation: out of memory".into());
        }
        Ok(Self { ptr, layout })
    }

    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

struct SharedStatus {
    running: AtomicBool,
    failed: AtomicBool,
    error: Mutex<String>,
    ops_posted: AtomicU64,
    writes_completed: AtomicU64,
    last_seq: AtomicU64,
    ring_forwarded: AtomicU64,
    relay_forwarded: AtomicU64,
    relay_enabled: AtomicU64,
    hca_writes_completed: [AtomicU64; ROCE_MAX_HCAS],
    hca_bytes_posted: [AtomicU64; ROCE_MAX_HCAS],
}

impl SharedStatus {
    fn new() -> Self {
        Self {
            running: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            error: Mutex::new(String::new()),
            ops_posted: AtomicU64::new(0),
            writes_completed: AtomicU64::new(0),
            last_seq: AtomicU64::new(0),
            ring_forwarded: AtomicU64::new(0),
            relay_forwarded: AtomicU64::new(0),
            relay_enabled: AtomicU64::new(0),
            hca_writes_completed: std::array::from_fn(|_| AtomicU64::new(0)),
            hca_bytes_posted: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn set_error(&self, msg: String) {
        if let Ok(mut guard) = self.error.lock() {
            *guard = msg;
        }
    }

    fn error_string(&self) -> String {
        self.error
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

struct HcaState<B: VerbsBackend> {
    handle: B::HcaHandle,
    mr: B::MrHandle,
    mr_lkey: u32,
    mr_rkey: u32,
    ring_mr: Option<(B::MrHandle, u32, u32)>,
    cq: B::CqHandle,
    qp: [[Option<(B::QpHandle, u32)>; ROCE_MAX_LANES]; ROCE_MAX_PEERS],
    outstanding: [[u32; ROCE_MAX_LANES]; ROCE_MAX_PEERS],
    ring2_unsignaled: [u8; ROCE_MAX_PEERS],
    ring2_needs_flush: [bool; ROCE_MAX_PEERS],
    lid: u16,
    mtu: u32,
    gid: [u8; 16],
    max_inline: u32,
    gid_index: u8,
}

struct ProxyCore<B: VerbsBackend> {
    backend: B,
    status: Arc<SharedStatus>,
    seq_abi: RoceSeqAbi,
    ctrl_bytes: u64,
    world: usize,
    rank: usize,
    n_hca: usize,
    n_rail: usize,
    n_lane: usize,
    traffic_class: u8,
    hcas: Vec<HcaState<B>>,
    region: *mut u8,
    region_bytes: usize,
    slot_bytes: u64,
    recv_off: u64,
    flag_off: u64,
    send_off: u64,
    ctrl_off: u64,
    pipe_bytes: u64,
    pipe_send_off: u64,
    pipe_recv_off: u64,
    pipe_flag_off: u64,
    shard_cap: u64,
    varlen_bytes: u64,
    varlen_recv_off: u64,
    varlen_flag_off: u64,
    layout_total_bytes: u64,
    started: bool,
    paused_for_reset: bool,
    peer_addr: [u64; ROCE_MAX_PEERS],
    rail_hca: [[usize; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    peer_rkey: [[u32; ROCE_MAX_PEERS]; ROCE_MAX_RAILS],
    last_seq: u64,
    last_kind: u32,
    ring: Option<AlignedBuffer>,
    ring_open: bool,
    ring_addr: [u64; ROCE_MAX_PEERS],
    ring_rkey: [[u32; ROCE_MAX_PEERS]; ROCE_MAX_RAILS],
    ring_serial: [u64; ROCE_MAX_RAILS],
    ring_seen: [[[u64; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    ring_pending: [[[u8; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    ring_target: [[[u8; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    ring_previous: [[[u8; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    ring_inflight: [[[u64; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
    ring_relays_origin: [bool; ROCE_MAX_PEERS],
    relay: bool,
    relay_via: [i8; ROCE_MAX_PEERS],
    relay_to: [i8; ROCE_MAX_PEERS],
    hairpin_pacing: bool,
    hairpin_peer: [bool; ROCE_MAX_PEERS],
    #[cfg(test)]
    idle_probe: Option<Arc<IdleProbe>>,
}

// SAFETY: `ProxyCore` is moved wholesale onto the worker thread when running and moved back on join.
unsafe impl<B: VerbsBackend> Send for ProxyCore<B> {}

impl<B: VerbsBackend> Drop for ProxyCore<B> {
    fn drop(&mut self) {
        for hca in self.hcas.drain(..) {
            for p in 0..ROCE_MAX_PEERS {
                for l in 0..ROCE_MAX_LANES {
                    if let Some((qp, _)) = hca.qp[p][l] {
                        self.backend.destroy_qp(qp);
                    }
                }
            }
            self.backend.destroy_cq(hca.handle, hca.cq);
            if let Some((ring_mr, _, _)) = hca.ring_mr {
                self.backend.dereg_mr(hca.handle, ring_mr);
            }
            self.backend.dereg_mr(hca.handle, hca.mr);
            self.backend.close_hca(hca.handle);
        }
        // `self.ring` drops after every ring MR has been deregistered.
    }
}

impl<B: VerbsBackend> ProxyCore<B> {
    #[inline]
    fn ctrl_u32_at_byte(&self, byte_off: usize) -> &AtomicU32 {
        debug_assert!(byte_off % 4 == 0 && byte_off + 4 <= self.ctrl_bytes as usize);
        // SAFETY: `ctrl_off..ctrl_off+ctrl_bytes` lies within the validated pinned region,
        // and `ctrl_off` is a multiple of 512 bytes.
        unsafe { &*(self.region.add(self.ctrl_off as usize + byte_off) as *const AtomicU32) }
    }

    #[inline]
    fn ctrl_u64_at_byte(&self, byte_off: usize) -> &AtomicU64 {
        debug_assert!(byte_off % 8 == 0 && byte_off + 8 <= self.ctrl_bytes as usize);
        // SAFETY: `ctrl_off..ctrl_off+ctrl_bytes` lies within the validated pinned region,
        // and `ctrl_off` is a multiple of 512 bytes (8-byte aligned).
        unsafe { &*(self.region.add(self.ctrl_off as usize + byte_off) as *const AtomicU64) }
    }

    #[inline]
    fn load_ctrl_word(&self, byte_off: usize) -> u64 {
        match self.seq_abi {
            RoceSeqAbi::V14U32 => self.ctrl_u32_at_byte(byte_off).load(Ordering::Acquire) as u64,
            RoceSeqAbi::V15U64 => self.ctrl_u64_at_byte(byte_off).load(Ordering::Acquire),
        }
    }

    #[inline]
    fn load_ctrl_indexed(&self, base_byte_off: usize, index: usize) -> u64 {
        self.load_ctrl_word(base_byte_off + index * self.seq_abi.flag_bytes() as usize)
    }

    #[inline]
    fn load_ctrl_seq(&self) -> u64 {
        self.load_ctrl_word(self.seq_abi.ctrl_offsets().seq)
    }

    #[inline]
    fn load_ctrl_error(&self) -> u64 {
        self.load_ctrl_word(self.seq_abi.ctrl_offsets().error)
    }

    #[inline]
    fn store_ctrl_pipe_done(&self, seq: u64) {
        let byte_off = self.seq_abi.ctrl_offsets().pipe_done;
        match self.seq_abi {
            RoceSeqAbi::V14U32 => self
                .ctrl_u32_at_byte(byte_off)
                .store(seq as u32, Ordering::Release),
            RoceSeqAbi::V15U64 => self
                .ctrl_u64_at_byte(byte_off)
                .store(seq, Ordering::Release),
        }
    }

    #[inline]
    fn load_ctrl_ready_rs(&self, chunk: usize) -> u64 {
        self.load_ctrl_indexed(self.seq_abi.ctrl_offsets().ready_rs, chunk)
    }

    #[inline]
    fn load_ctrl_ready_ag(&self, chunk: usize) -> u64 {
        self.load_ctrl_indexed(self.seq_abi.ctrl_offsets().ready_ag, chunk)
    }

    #[inline]
    fn load_ctrl_ready_vl(&self, chunk: usize) -> u64 {
        self.load_ctrl_indexed(self.seq_abi.ctrl_offsets().ready_vl, chunk)
    }

    #[inline]
    fn load_ctrl_credit(&self, peer: usize) -> u64 {
        self.load_ctrl_indexed(self.seq_abi.ctrl_offsets().credit, peer)
    }

    #[inline]
    fn credit_byte_offset(&self, rank: usize) -> u64 {
        let base = self.seq_abi.ctrl_offsets().credit as u64;
        self.ctrl_off + base + (rank as u64) * (self.seq_abi.flag_bytes() as u64)
    }

    #[inline]
    fn load_slot_nbytes(&self, slot: usize) -> u32 {
        self.ctrl_u32_at_byte(self.seq_abi.ctrl_offsets().slot_nbytes + slot * 4)
            .load(Ordering::Relaxed)
    }

    #[inline]
    fn load_slot_kind(&self, slot: usize) -> u32 {
        self.ctrl_u32_at_byte(self.seq_abi.ctrl_offsets().slot_kind + slot * 4)
            .load(Ordering::Relaxed)
    }

    #[inline]
    fn load_slot_chunk_packs(&self, slot: usize) -> u32 {
        self.ctrl_u32_at_byte(self.seq_abi.ctrl_offsets().slot_chunk_packs + slot * 4)
            .load(Ordering::Relaxed)
    }

    #[inline]
    fn load_slot_chunks(&self, slot: usize) -> u32 {
        self.ctrl_u32_at_byte(self.seq_abi.ctrl_offsets().slot_chunks + slot * 4)
            .load(Ordering::Relaxed)
    }

    #[inline]
    fn load_region_flag(&self, byte_offset: u64) -> u64 {
        match self.seq_abi {
            RoceSeqAbi::V14U32 => {
                debug_assert!(byte_offset % 4 == 0 && (byte_offset as usize) + 4 <= self.region_bytes);
                unsafe { &*(self.region.add(byte_offset as usize) as *const AtomicU32) }
                    .load(Ordering::Acquire) as u64
            }
            RoceSeqAbi::V15U64 => {
                debug_assert!(byte_offset % 8 == 0 && (byte_offset as usize) + 8 <= self.region_bytes);
                unsafe { &*(self.region.add(byte_offset as usize) as *const AtomicU64) }
                    .load(Ordering::Acquire)
            }
        }
    }

    #[inline]
    fn seq_reached(&self, observed: u64, target: u64) -> bool {
        match self.seq_abi {
            RoceSeqAbi::V14U32 => ((observed as u32).wrapping_sub(target as u32) as i32) >= 0,
            RoceSeqAbi::V15U64 => (observed.wrapping_sub(target) as i64) >= 0,
        }
    }

    #[inline]
    fn ring_ptr(&self) -> *mut u8 {
        self.ring
            .as_ref()
            .expect("ring buffer accessed when ring disabled")
            .as_ptr()
    }

    #[inline]
    fn ring_inbox_ptr(&self, origin: usize, rail: usize, slot: usize) -> *mut RingMailbox {
        let off = ring_inbox_offset(ring_slot(origin, rail, slot));
        unsafe { self.ring_ptr().add(off) as *mut RingMailbox }
    }

    #[inline]
    fn ring_ack_atomic(&self, origin: usize, rail: usize, slot: usize) -> &AtomicU64 {
        let off = ring_ack_offset(self.world, ring_slot(origin, rail, slot));
        unsafe { &*(self.ring_ptr().add(off) as *const AtomicU64) }
    }

    #[inline]
    fn ring_outgoing_ptr(&self, origin: usize, rail: usize, slot: usize) -> *mut RingDescriptor {
        let off = ring_outgoing_offset(self.world, ring_slot(origin, rail, slot));
        unsafe { self.ring_ptr().add(off) as *mut RingDescriptor }
    }

    #[inline]
    fn ring_next_from(&self, from: usize, target: usize) -> usize {
        if self.ring_open {
            return if target > from { from + 1 } else { from - 1 };
        }
        let clockwise = (target + self.world - from) % self.world;
        let counter = (from + self.world - target) % self.world;
        if clockwise <= counter {
            (from + 1) % self.world
        } else {
            (from + self.world - 1) % self.world
        }
    }

    #[inline]
    fn ring_next(&self, target: usize) -> usize {
        self.ring_next_from(self.rank, target)
    }

    #[inline]
    fn ring_relayed(&self, peer: usize) -> bool {
        if self.ring.is_none() || peer == self.rank {
            return false;
        }
        if self.ring_open {
            return peer != self.rank + 1 && peer + 1 != self.rank;
        }
        peer != (self.rank + 1) % self.world && peer != (self.rank + self.world - 1) % self.world
    }

    #[inline]
    fn ring_distance(&self, a: usize, b: usize) -> usize {
        if self.ring_open {
            return a.abs_diff(b);
        }
        let cw = (b + self.world - a) % self.world;
        let ccw = (a + self.world - b) % self.world;
        cw.min(ccw)
    }

    fn set_errno_err(&self, what: &str, code: i32) {
        let msg = if code == 0 {
            format!("{what}: failed")
        } else {
            format!("{what}: {}", std::io::Error::from_raw_os_error(code))
        };
        self.status.set_error(msg);
    }

    fn drain_cq(&mut self, h: usize) -> Result<(), ()> {
        let mut wc = [WorkCompletion::default(); 32];
        let n = match self.backend.poll_cq(self.hcas[h].cq, &mut wc) {
            Ok(n) => n,
            Err(code) => {
                self.set_errno_err("ibv_poll_cq", code);
                return Err(());
            }
        };
        for item in &wc[..n] {
            let relayed = (item.wr_id & RING_COMPLETION) != 0;
            let src = ((item.wr_id >> 16) & 255) as usize;
            let slot = ((item.wr_id >> 8) & 255) as usize;
            let rail = (item.wr_id & 255) as usize;
            let peer = if relayed {
                self.ring_target[src][rail][slot] as usize
            } else {
                (item.wr_id & 255) as usize
            };
            let lane = if relayed {
                0
            } else {
                ((item.wr_id >> 8) & 255) as usize
            };
            if item.status != IBV_WC_SUCCESS {
                let status_str = self.backend.wc_status_str(item.status);
                self.status.set_error(format!(
                    "RDMA write to rank {} failed: {} (vendor_err 0x{:x}, seq {})",
                    peer, status_str, item.vendor_err, self.last_seq
                ));
                return Err(());
            }
            self.hcas[h].outstanding[peer][lane] -= 1;
            self.status.hca_writes_completed[h].fetch_add(1, Ordering::Relaxed);
            self.status.writes_completed.fetch_add(1, Ordering::Relaxed);
            if relayed {
                self.ring_complete(src, rail, slot)?;
            }
        }
        Ok(())
    }

    fn drain_cqs(&mut self) -> Result<(), ()> {
        for h in 0..self.n_hca {
            self.drain_cq(h)?;
        }
        Ok(())
    }

    fn drain_all(&mut self) -> Result<(), ()> {
        self.drain_cqs()?;
        self.ring_service()
    }

    fn any_outstanding(&self) -> bool {
        for h in 0..self.n_hca {
            for p in 0..self.world {
                for l in 0..self.n_lane {
                    if self.hcas[h].outstanding[p][l] != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn any_ring_pending(&self) -> bool {
        if self.ring.is_none() {
            return false;
        }
        for origin in 0..self.world {
            for rail in 0..self.n_rail {
                for slot in 0..RING_WINDOW {
                    if self.ring_pending[origin][rail][slot] != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn reserve_limit(&mut self, h: usize, p: usize, lane: usize, limit: u32) -> Result<(), ()> {
        while self.hcas[h].outstanding[p][lane] >= limit {
            self.drain_all()?;
            if !self.status.running.load(Ordering::Relaxed) {
                self.status.set_error(format!(
                    "RoCE proxy stopped with {} writes outstanding to rank {}",
                    self.hcas[h].outstanding[p][lane], p
                ));
                return Err(());
            }
        }
        Ok(())
    }

    #[inline]
    fn reserve(&mut self, h: usize, p: usize, lane: usize) -> Result<(), ()> {
        self.reserve_limit(h, p, lane, ROCE_RESERVE_OPS)
    }

    fn ring_complete(&mut self, origin: usize, rail: usize, slot: usize) -> Result<(), ()> {
        let previous = self.ring_previous[origin][rail][slot] as usize;
        let h = self.rail_hca[previous][rail];
        let serial = self.ring_inflight[origin][rail][slot];
        let ack_addr = self.ring_addr[previous]
            + ring_ack_offset(self.world, ring_slot(origin, rail, slot)) as u64;
        let op = RdmaWriteOp {
            wr_id: previous as u64,
            local_addr: (&serial as *const u64) as u64,
            length: 8,
            lkey: 0,
            remote_addr: ack_addr,
            rkey: self.ring_rkey[rail][previous],
            inline: true,
            signaled: true,
        };
        let qp = self.hcas[h].qp[previous][0].expect("connected neighbor QP").0;
        if let Err(rc) = self.backend.post_rdma_write_chain(qp, &[op]) {
            self.set_errno_err("ring ack", rc);
            return Err(());
        }
        self.hcas[h].outstanding[previous][0] += 1;
        self.ring_seen[origin][rail][slot] = serial;
        self.ring_pending[origin][rail][slot] = 0;
        self.status.ring_forwarded.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ring_submit(
        &mut self,
        origin: usize,
        rail: usize,
        slot: usize,
        next: usize,
        payload: *const u8,
        lkey: u32,
        descriptor: &RingDescriptor,
    ) -> Result<(), ()> {
        let h = self.rail_hca[next][rail];
        let d_ptr = self.ring_outgoing_ptr(origin, rail, slot);
        let mut out_desc = *descriptor;
        out_desc.previous = self.rank as u64;
        unsafe { *d_ptr = out_desc };
        let serial = out_desc.serial;
        let mailbox = self.ring_addr[next] + ring_inbox_offset(ring_slot(origin, rail, slot)) as u64;
        let ring_lkey = self.hcas[h].ring_mr.expect("ring MR registered").1;
        let rkey = self.ring_rkey[rail][next];
        let max_inline = self.hcas[h].max_inline;

        let header_len = (std::mem::size_of::<RingDescriptor>() - 8) as u32;
        let header_op = RdmaWriteOp {
            wr_id: next as u64,
            local_addr: (d_ptr as u64) + 8,
            length: header_len,
            lkey: ring_lkey,
            remote_addr: mailbox + 8,
            rkey,
            inline: header_len <= max_inline,
            signaled: false,
        };
        let bell_op = RdmaWriteOp {
            wr_id: next as u64,
            local_addr: (&serial as *const u64) as u64,
            length: 8,
            lkey: 0,
            remote_addr: mailbox,
            rkey,
            inline: true,
            signaled: true,
        };

        let qp = self.hcas[h].qp[next][0].expect("connected neighbor QP").0;
        let res = if out_desc.nbytes > 0 {
            let nbytes = out_desc.nbytes as u32;
            let data_op = RdmaWriteOp {
                wr_id: next as u64,
                local_addr: payload as u64,
                length: nbytes,
                lkey,
                remote_addr: mailbox + std::mem::offset_of!(RingMailbox, data) as u64,
                rkey,
                inline: nbytes <= max_inline,
                signaled: false,
            };
            self.backend
                .post_rdma_write_chain(qp, &[data_op, header_op, bell_op])
        } else {
            self.backend
                .post_rdma_write_chain(qp, &[header_op, bell_op])
        };
        if let Err(rc) = res {
            self.set_errno_err("ring submit", rc);
            return Err(());
        }
        self.hcas[h].outstanding[next][0] += 1;
        self.status.hca_bytes_posted[h].fetch_add(out_desc.nbytes, Ordering::Relaxed);
        Ok(())
    }

    /// Returns `Ok(true)` if the slot cannot progress yet (caller stops advancing later serials).
    fn ring_service_slot(&mut self, origin: usize, rail: usize, slot: usize) -> Result<bool, ()> {
        let pending = self.ring_pending[origin][rail][slot];
        if pending == 2 {
            let inflight = self.ring_inflight[origin][rail][slot];
            if self.ring_ack_atomic(origin, rail, slot).load(Ordering::Acquire) == inflight {
                self.ring_complete(origin, rail, slot)?;
            }
            return Ok(false);
        }
        let box_ptr = self.ring_inbox_ptr(origin, rail, slot);
        let serial = unsafe {
            let serial_ptr = std::ptr::addr_of!((*box_ptr).descriptor.serial) as *const AtomicU64;
            (*serial_ptr).load(Ordering::Acquire)
        };
        let seen = self.ring_seen[origin][rail][slot];
        if serial == seen {
            return Ok(true);
        }
        if pending != 0 {
            return Ok(false);
        }
        let d = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*box_ptr).descriptor)) };
        let target = d.target as usize;
        let previous = d.previous as usize;
        let region_bytes = self.region_bytes as u64;
        let flag_bytes = self.seq_abi.flag_bytes() as u64;
        let max_seq = self.seq_abi.max_seq();
        if serial < seen
            || ((serial - 1) % (RING_WINDOW as u64)) != (slot as u64)
            || d.target >= self.world as u64
            || d.previous >= self.world as u64
            || previous == self.rank
            || self.ring_relayed(previous)
            || target == self.rank
            || self.ring_distance(previous, target) != self.ring_distance(self.rank, target) + 1
            || d.nbytes > RING_CHUNK_BYTES as u64
            || d.offset > region_bytes
            || d.nbytes > region_bytes - d.offset
            || (d.flag_offset != u64::MAX
                && (d.flag_offset > region_bytes.saturating_sub(flag_bytes)
                    || d.flag_value > max_seq))
        {
            self.status.set_error(format!(
                "invalid ring mailbox from origin {origin} rail {rail} slot {slot}"
            ));
            return Err(());
        }

        self.ring_target[origin][rail][slot] = target as u8;
        self.ring_previous[origin][rail][slot] = previous as u8;
        self.ring_inflight[origin][rail][slot] = serial;
        let next = self.ring_next(target);
        let h = self.rail_hca[next][rail];
        if self.hcas[h].outstanding[next][0] >= ROCE_RELAY_OPS {
            return Ok(true);
        }
        let data_ptr = unsafe { std::ptr::addr_of!((*box_ptr).data) as *const u8 };
        let ring_lkey = self.hcas[h].ring_mr.expect("ring MR registered").1;
        if next != target {
            self.ring_submit(origin, rail, slot, next, data_ptr, ring_lkey, &d)?;
            self.ring_pending[origin][rail][slot] = 2;
            return Ok(false);
        }

        let id = RING_COMPLETION | ((origin as u64) << 16) | ((slot as u64) << 8) | (rail as u64);
        let rkey = self.peer_rkey[rail][target];
        let qp = self.hcas[h].qp[target][0].expect("connected neighbor QP").0;
        let flag_val_u32 = d.flag_value as u32;
        let flag_val_u64 = d.flag_value;
        let (flag_local_addr, flag_len) = match self.seq_abi {
            RoceSeqAbi::V14U32 => ((&flag_val_u32 as *const u32) as u64, 4u32),
            RoceSeqAbi::V15U64 => ((&flag_val_u64 as *const u64) as u64, 8u32),
        };
        let res = if d.flag_offset != u64::MAX {
            let mark = RdmaWriteOp {
                wr_id: id,
                local_addr: flag_local_addr,
                length: flag_len,
                lkey: 0,
                remote_addr: self.peer_addr[target] + d.flag_offset,
                rkey,
                inline: true,
                signaled: true,
            };
            if d.nbytes != 0 {
                let write = RdmaWriteOp {
                    wr_id: id,
                    local_addr: data_ptr as u64,
                    length: d.nbytes as u32,
                    lkey: ring_lkey,
                    remote_addr: self.peer_addr[target] + d.offset,
                    rkey,
                    inline: false,
                    signaled: false,
                };
                self.backend.post_rdma_write_chain(qp, &[write, mark])
            } else {
                self.backend.post_rdma_write_chain(qp, &[mark])
            }
        } else if d.nbytes != 0 {
            let write = RdmaWriteOp {
                wr_id: id,
                local_addr: data_ptr as u64,
                length: d.nbytes as u32,
                lkey: ring_lkey,
                remote_addr: self.peer_addr[target] + d.offset,
                rkey,
                inline: false,
                signaled: true,
            };
            self.backend.post_rdma_write_chain(qp, &[write])
        } else {
            self.status.set_error("empty ring write without a flag".into());
            return Err(());
        };
        if let Err(rc) = res {
            self.set_errno_err("ring forward", rc);
            return Err(());
        }
        self.ring_pending[origin][rail][slot] = 1;
        self.hcas[h].outstanding[target][0] += 1;
        self.status.hca_bytes_posted[h].fetch_add(d.nbytes, Ordering::Relaxed);
        Ok(false)
    }

    fn ring_service(&mut self) -> Result<(), ()> {
        if self.ring.is_none() {
            return Ok(());
        }
        for origin in 0..self.world {
            if origin == self.rank || !self.ring_relays_origin[origin] {
                continue;
            }
            for rail in 0..self.n_rail {
                let mut ready = [0usize; RING_WINDOW];
                let mut serials = [0u64; RING_WINDOW];
                let mut count = 0usize;
                let mut bound = 0u64;
                for slot in 0..RING_WINDOW {
                    if self.ring_pending[origin][rail][slot] != 0 {
                        self.ring_service_slot(origin, rail, slot)?;
                        continue;
                    }
                    let box_ptr = self.ring_inbox_ptr(origin, rail, slot);
                    let serial = unsafe {
                        let p = std::ptr::addr_of!((*box_ptr).descriptor.serial) as *const AtomicU64;
                        (*p).load(Ordering::Acquire)
                    };
                    if serial != self.ring_seen[origin][rail][slot] && serial > bound {
                        bound = serial;
                    }
                }
                if bound != 0 {
                    for slot in 0..RING_WINDOW {
                        if self.ring_pending[origin][rail][slot] != 0 {
                            continue;
                        }
                        let box_ptr = self.ring_inbox_ptr(origin, rail, slot);
                        let serial = unsafe {
                            let p =
                                std::ptr::addr_of!((*box_ptr).descriptor.serial) as *const AtomicU64;
                            (*p).load(Ordering::Acquire)
                        };
                        if serial == self.ring_seen[origin][rail][slot] || serial > bound {
                            continue;
                        }
                        let mut at = count;
                        count += 1;
                        while at > 0 && serials[at - 1] > serial {
                            serials[at] = serials[at - 1];
                            ready[at] = ready[at - 1];
                            at -= 1;
                        }
                        serials[at] = serial;
                        ready[at] = slot;
                    }
                    for &slot in &ready[..count] {
                        if self.ring_service_slot(origin, rail, slot)? {
                            break;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ring_post_rail(
        &mut self,
        target: usize,
        rail: usize,
        send: *const u8,
        offset: u64,
        stripe_offset: u64,
        bytes: u32,
        flag_offset: u64,
        value: u64,
    ) -> Result<(), ()> {
        let next = self.ring_next(target);
        let mut posted = 0u32;
        loop {
            let length = (bytes - posted).min(RING_CHUNK_BYTES as u32);
            let last = posted + length == bytes;
            let h = self.rail_hca[next][rail];
            self.ring_serial[rail] += 1;
            let serial = self.ring_serial[rail];
            let slot = ((serial - 1) % (RING_WINDOW as u64)) as usize;
            let prior = if serial > RING_WINDOW as u64 {
                serial - RING_WINDOW as u64
            } else {
                0
            };
            while self.ring_ack_atomic(self.rank, rail, slot).load(Ordering::Acquire) != prior {
                self.drain_all()?;
                if !self.status.running.load(Ordering::Relaxed)
                    || self.load_ctrl_error() != 0
                {
                    self.status.set_error(format!(
                        "ring stopped waiting for rank {target} via rank {next}"
                    ));
                    return Err(());
                }
            }
            self.reserve(h, next, 0)?;
            let desc = RingDescriptor {
                serial,
                target: target as u64,
                offset: offset + stripe_offset + posted as u64,
                flag_offset: if last {
                    flag_offset + (rail as u64) * ROCE_FLAG_STRIDE
                } else {
                    u64::MAX
                },
                flag_value: value,
                nbytes: length as u64,
                previous: 0,
                padding: [0; 72],
            };
            let mr_lkey = self.hcas[h].mr_lkey;
            let src_ptr = unsafe { send.add((stripe_offset + posted as u64) as usize) };
            self.ring_submit(self.rank, rail, slot, next, src_ptr, mr_lkey, &desc)?;
            posted += length;
            if posted >= bytes {
                break;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ring_post(
        &mut self,
        target: usize,
        send: *const u8,
        offset: u64,
        packs: u32,
        flag_offset: u64,
        value: u64,
    ) -> Result<(), ()> {
        let mut pack_offset = 0u32;
        for rail in 0..self.n_rail {
            let count = rail_stripe_packs(packs, rail, self.n_rail);
            let bytes = count * 16;
            let stripe_offset = (pack_offset as u64) * 16;
            self.ring_post_rail(
                target,
                rail,
                send,
                offset,
                stripe_offset,
                bytes,
                flag_offset,
                value,
            )?;
            pack_offset += count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn post_rail_wr(
        &mut self,
        h: usize,
        p: usize,
        k: usize,
        lane: usize,
        local_buf: *const u8,
        remote_addr: u64,
        bytes: u32,
        flag_off: u64,
        seq: u64,
        with_flag: bool,
        flag_signaled: bool,
        op_name: &str,
    ) -> Result<(), ()> {
        let wr_id = (p as u64) | ((lane as u64) << 8);
        let rkey = self.peer_rkey[k][p];
        let seq_u32 = seq as u32;
        let seq_u64 = seq;
        let (flag_local_addr, flag_len) = match self.seq_abi {
            RoceSeqAbi::V14U32 => ((&seq_u32 as *const u32) as u64, 4u32),
            RoceSeqAbi::V15U64 => ((&seq_u64 as *const u64) as u64, 8u32),
        };
        let flag_op = RdmaWriteOp {
            wr_id,
            local_addr: flag_local_addr,
            length: flag_len,
            lkey: 0,
            remote_addr: self.peer_addr[p] + flag_off + (k as u64) * ROCE_FLAG_STRIDE,
            rkey,
            inline: true,
            signaled: flag_signaled,
        };
        let hca = &self.hcas[h];
        let qp = hca.qp[p][lane].expect("connected peer QP").0;
        let res = if bytes != 0 {
            let data_op = RdmaWriteOp {
                wr_id,
                local_addr: local_buf as u64,
                length: bytes,
                lkey: hca.mr_lkey,
                remote_addr,
                rkey,
                inline: bytes <= hca.max_inline,
                signaled: !with_flag,
            };
            if with_flag {
                self.backend.post_rdma_write_chain(qp, &[data_op, flag_op])
            } else {
                self.backend.post_rdma_write_chain(qp, &[data_op])
            }
        } else {
            self.backend.post_rdma_write_chain(qp, &[flag_op])
        };
        if let Err(rc) = res {
            self.set_errno_err(op_name, rc);
            return Err(());
        }
        if !with_flag || flag_signaled {
            self.hcas[h].outstanding[p][lane] += 1;
        }
        self.status.hca_bytes_posted[h].fetch_add(bytes as u64, Ordering::Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn post_striped(
        &mut self,
        p: usize,
        send: *const u8,
        remote_off: u64,
        packs: u32,
        flag_off: u64,
        seq: u64,
        lane: usize,
    ) -> Result<(), ()> {
        if self.ring_relayed(p) {
            return self.ring_post(p, send, remote_off, packs, flag_off, seq);
        }
        let mut pack_offset = 0u32;
        let remote = self.peer_addr[p];
        for k in 0..self.n_rail {
            let h = self.rail_hca[p][k];
            self.reserve(h, p, lane)?;
            let stripe_packs = rail_stripe_packs(packs, k, self.n_rail);
            let stripe_bytes = stripe_packs * 16;
            let byte_offset = (pack_offset as u64) * 16;
            let local_buf = unsafe { send.add(byte_offset as usize) };
            self.post_rail_wr(
                h,
                p,
                k,
                lane,
                local_buf,
                remote + remote_off + byte_offset,
                stripe_bytes,
                flag_off,
                seq,
                true,
                true,
                "ibv_post_send",
            )?;
            pack_offset += stripe_packs;
        }
        Ok(())
    }

    fn hairpin_hca_outstanding(&self, h: usize) -> u32 {
        let mut total = 0u32;
        for q in 0..self.world {
            if !self.hairpin_peer[q] {
                continue;
            }
            for l in 0..self.n_lane {
                total += self.hcas[h].outstanding[q][l];
            }
        }
        total
    }

    fn hairpin_oneshot_needs_pacing(&self, nbytes: u32) -> bool {
        if !self.hairpin_pacing || self.n_rail == 0 {
            return false;
        }
        let total_packs = (nbytes / 16) as u64;
        let per_rail_bytes =
            ((total_packs + self.n_rail as u64 - 1) / self.n_rail as u64) * 16;
        let hca_budget = (HAIRPIN_SEG_BYTES as u64) * (HAIRPIN_MAX_INFLIGHT_SEGS as u64);
        let mut hca_bytes = [0u64; ROCE_MAX_HCAS];
        for p in 0..self.world {
            if !self.hairpin_peer[p] {
                continue;
            }
            for k in 0..self.n_rail {
                let h = self.rail_hca[p][k];
                let existing = (self.hairpin_hca_outstanding(h) as u64) * (HAIRPIN_SEG_BYTES as u64);
                hca_bytes[h] += per_rail_bytes;
                if existing + hca_bytes[h] > hca_budget {
                    return true;
                }
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn post_striped_paced(
        &mut self,
        p: usize,
        send: *const u8,
        remote_off: u64,
        packs: u32,
        flag_off: u64,
        seq: u64,
        lane: usize,
    ) -> Result<(), ()> {
        let remote = self.peer_addr[p];
        let mut stripe_bytes = [0u32; ROCE_MAX_RAILS];
        let mut byte_offset = [0u64; ROCE_MAX_RAILS];
        let mut posted = [0u32; ROCE_MAX_RAILS];
        let mut done = [false; ROCE_MAX_RAILS];
        let mut pack_offset = 0u32;
        let mut remaining = self.n_rail;
        for k in 0..self.n_rail {
            let sp = rail_stripe_packs(packs, k, self.n_rail);
            stripe_bytes[k] = sp * 16;
            byte_offset[k] = (pack_offset as u64) * 16;
            pack_offset += sp;
        }
        while remaining > 0 {
            let mut progressed = false;
            for k in 0..self.n_rail {
                if done[k] {
                    continue;
                }
                let h = self.rail_hca[p][k];
                if self.hcas[h].outstanding[p][lane] >= ROCE_RESERVE_OPS
                    || self.hairpin_hca_outstanding(h) >= HAIRPIN_MAX_INFLIGHT_SEGS
                {
                    continue;
                }
                let rem = stripe_bytes[k] - posted[k];
                let seg = rem.min(HAIRPIN_SEG_BYTES);
                let last = posted[k] + seg == stripe_bytes[k];
                let seg_off = byte_offset[k] + posted[k] as u64;
                let local_buf = unsafe { send.add(seg_off as usize) };
                self.post_rail_wr(
                    h,
                    p,
                    k,
                    lane,
                    local_buf,
                    remote + remote_off + seg_off,
                    seg,
                    flag_off,
                    seq,
                    last,
                    true,
                    "ibv_post_send(paced)",
                )?;
                posted[k] += seg;
                if last {
                    done[k] = true;
                    remaining -= 1;
                }
                progressed = true;
            }
            if !progressed {
                self.drain_all()?;
                if self.load_ctrl_error() != 0 {
                    self.status.set_error(format!(
                        "RoCE paced write to rank {p} abandoned: kernel timed out"
                    ));
                    return Err(());
                }
                if !self.status.running.load(Ordering::Relaxed) {
                    self.status.set_error(format!(
                        "RoCE proxy stopped during paced write to rank {p}"
                    ));
                    return Err(());
                }
            }
        }
        Ok(())
    }

    fn post_op(&mut self, seq: u64, nbytes: u32) -> Result<(), ()> {
        if nbytes == 0 || nbytes % 16 != 0 || (nbytes as u64) > self.slot_bytes {
            self.status.set_error(format!(
                "RoCE payload size must be a positive multiple of 16 bytes within the slot, got {nbytes}"
            ));
            return Err(());
        }
        let slot = seq & 1;
        let send = unsafe {
            self.region
                .add((self.send_off + slot * self.slot_bytes) as usize)
        };
        let remote_off = self.recv_off
            + ((self.rank as u64) * (ROCE_SLOTS as u64) + slot) * self.slot_bytes;
        let flag_off = self.flag_off
            + ((self.rank as u64) * (ROCE_SLOTS as u64) + slot)
                * (self.n_rail as u64)
                * ROCE_FLAG_STRIDE;
        let pace_hairpin = self.ring.is_none() && self.hairpin_oneshot_needs_pacing(nbytes);
        let passes = if self.ring.is_some() || pace_hairpin {
            2
        } else {
            1
        };
        for pass in 0..passes {
            let want_relayed = self.ring.is_some() && pass == 0;
            let want_paced = pace_hairpin && pass == 1;
            for step in 1..self.world {
                let p = (self.rank + step) % self.world;
                if self.ring.is_some() && self.ring_relayed(p) != want_relayed {
                    continue;
                }
                if pace_hairpin && self.hairpin_peer[p] != want_paced {
                    continue;
                }
                if want_paced {
                    self.post_striped_paced(p, send, remote_off, nbytes / 16, flag_off, seq, 0)?;
                } else {
                    self.post_striped(p, send, remote_off, nbytes / 16, flag_off, seq, 0)?;
                }
            }
        }
        self.status.ops_posted.fetch_add(1, Ordering::Relaxed);
        self.drain_all()
    }

    #[allow(clippy::too_many_arguments)]
    fn post_direct_striped_batched(
        &mut self,
        p: usize,
        send: *const u8,
        remote_off: u64,
        packs: u32,
        flag_off: u64,
        seq: u64,
    ) -> Result<(), ()> {
        let mut pack_offset = 0u32;
        let remote = self.peer_addr[p];
        for k in 0..self.n_rail {
            let h = self.rail_hca[p][k];
            self.reserve_limit(h, p, 0, RING2_MAX_OUTSTANDING)?;
            let stripe_packs = rail_stripe_packs(packs, k, self.n_rail);
            let stripe_bytes = stripe_packs * 16;
            let byte_offset = (pack_offset as u64) * 16;
            let signaled = self.hcas[h].ring2_unsignaled[p] == 0;
            let local_buf = unsafe { send.add(byte_offset as usize) };
            self.post_rail_wr(
                h,
                p,
                k,
                0,
                local_buf,
                remote + remote_off + byte_offset,
                stripe_bytes,
                flag_off,
                seq,
                true,
                signaled,
                "ibv_post_send(ring2)",
            )?;
            self.hcas[h].ring2_needs_flush[p] = !signaled;
            self.hcas[h].ring2_unsignaled[p] =
                (self.hcas[h].ring2_unsignaled[p] + 1) & (RING2_SIGNAL_STRIDE - 1);
            pack_offset += stripe_packs;
        }
        Ok(())
    }

    fn post_ring2_step(&mut self, seq: u64, nbytes: u32, step: usize) -> Result<(), ()> {
        if self.world != 4 || self.ring.is_none() || self.ring_open {
            self.status.set_error(format!(
                "RoCE two-step ring op requires a 4-rank closed ring (world={}, ring={}, open={})",
                self.world,
                usize::from(self.ring.is_some()),
                usize::from(self.ring_open)
            ));
            return Err(());
        }
        if nbytes == 0 || nbytes % 32 != 0 || (nbytes as u64) > self.slot_bytes {
            self.status.set_error(format!(
                "RoCE two-step ring payload size must be a positive multiple of 32 bytes within the slot, got {nbytes}"
            ));
            return Err(());
        }
        let slot = seq & 1;
        let even = (self.rank & 1) == 0;
        let cw = (self.rank + 1) & 3;
        let ccw = (self.rank + 3) & 3;
        let pick_cw = even ^ (step != 0);
        let (p_lo, p_hi) = if pick_cw { (cw, ccw) } else { (ccw, cw) };
        let half_bytes = nbytes / 2;
        let half_packs = nbytes / 32;
        let send = unsafe {
            self.region
                .add((self.send_off + slot * self.slot_bytes) as usize)
        };
        let remote_off = self.recv_off
            + ((self.rank as u64) * (ROCE_SLOTS as u64) + slot) * self.slot_bytes;
        let flag_off = self.flag_off
            + ((self.rank as u64) * (ROCE_SLOTS as u64) + slot)
                * (self.n_rail as u64)
                * ROCE_FLAG_STRIDE;
        self.post_direct_striped_batched(p_lo, send, remote_off, half_packs, flag_off, seq)?;
        let send_hi = unsafe { send.add(half_bytes as usize) };
        self.post_direct_striped_batched(
            p_hi,
            send_hi,
            remote_off + half_bytes as u64,
            half_packs,
            flag_off,
            seq,
        )?;
        self.status.ops_posted.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn post_pipe_chunk(
        &mut self,
        seq: u64,
        phase: usize,
        chunk: u32,
        total: u32,
        chunk_packs: u32,
    ) -> Result<(), ()> {
        let send = unsafe { self.region.add(self.pipe_send_off as usize) };
        let passes = if self.hairpin_pacing { 2 } else { 1 };
        let lane = (chunk as usize) % self.n_lane;
        for pass in 0..passes {
            let want_paced = self.hairpin_pacing && pass == 1;
            for step in 1..self.world {
                let p = (self.rank + step) % self.world;
                if phase == 1 && self.relay && self.relay_via[p] >= 0 {
                    continue;
                }
                if self.hairpin_pacing && self.hairpin_peer[p] != want_paced {
                    continue;
                }
                let shard = if phase == 0 { p } else { self.rank };
                let first = shard_start(self.world, total, shard) as u64;
                let end = shard_start(self.world, total, shard + 1) as u64;
                let lo = (first + (chunk as u64) * (chunk_packs as u64)).min(end);
                let hi = (lo + chunk_packs as u64).min(end);
                let remote_off = self.pipe_recv_off
                    + ((self.rank as u64) * 2 + phase as u64) * self.shard_cap
                    + (lo - first) * 16;
                let flag_off = self.pipe_flag_off
                    + ((((phase * self.world + self.rank) * ROCE_MAX_CHUNKS + chunk as usize)
                        * self.n_rail) as u64)
                        * ROCE_FLAG_STRIDE;
                let src = unsafe { send.add((lo * 16) as usize) };
                if want_paced {
                    self.post_striped_paced(p, src, remote_off, (hi - lo) as u32, flag_off, seq, lane)?;
                } else {
                    self.post_striped(p, src, remote_off, (hi - lo) as u32, flag_off, seq, lane)?;
                }
            }
        }
        Ok(())
    }

    fn pipe_chunk_arrived(&self, seq: u64, s: usize, chunk: u32) -> bool {
        let base = self.pipe_flag_off
            + ((((self.world + s) * ROCE_MAX_CHUNKS + chunk as usize) * self.n_rail) as u64)
                * ROCE_FLAG_STRIDE;
        for k in 0..self.n_rail {
            if self.load_region_flag(base + (k as u64) * ROCE_FLAG_STRIDE) != seq {
                return false;
            }
        }
        true
    }

    fn forward_pipe_chunk(
        &mut self,
        seq: u64,
        s: usize,
        chunk: u32,
        total: u32,
        chunk_packs: u32,
    ) -> Result<(), ()> {
        let first = shard_start(self.world, total, s) as u64;
        let end = shard_start(self.world, total, s + 1) as u64;
        let lo = (first + (chunk as u64) * (chunk_packs as u64)).min(end);
        let hi = (lo + chunk_packs as u64).min(end);
        let row = self.pipe_recv_off + ((s as u64) * 2 + 1) * self.shard_cap + (lo - first) * 16;
        let flag_off = self.pipe_flag_off
            + ((((self.world + s) * ROCE_MAX_CHUNKS + chunk as usize) * self.n_rail) as u64)
                * ROCE_FLAG_STRIDE;
        let dst = self.relay_to[s] as usize;
        let src = unsafe { self.region.add(row as usize) };
        self.post_striped(
            dst,
            src,
            row,
            (hi - lo) as u32,
            flag_off,
            seq,
            (chunk as usize) % self.n_lane,
        )?;
        self.status.relay_forwarded.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn post_credits(&mut self, seq: u64) -> Result<(), ()> {
        let credit_off = self.credit_byte_offset(self.rank);
        let seq_u32 = seq as u32;
        let seq_u64 = seq;
        let (credit_local_addr, credit_len) = match self.seq_abi {
            RoceSeqAbi::V14U32 => ((&seq_u32 as *const u32) as u64, 4u32),
            RoceSeqAbi::V15U64 => ((&seq_u64 as *const u64) as u64, 8u32),
        };
        for step in 1..self.world {
            let p = (self.rank + step) % self.world;
            if self.ring_relayed(p) {
                self.ring_post_rail(p, 0, self.region, 0, 0, 0, credit_off, seq)?;
                continue;
            }
            let h = self.rail_hca[p][0];
            self.reserve(h, p, 0)?;
            let op = RdmaWriteOp {
                wr_id: p as u64,
                local_addr: credit_local_addr,
                length: credit_len,
                lkey: 0,
                remote_addr: self.peer_addr[p] + credit_off,
                rkey: self.peer_rkey[0][p],
                inline: true,
                signaled: true,
            };
            let qp = self.hcas[h].qp[p][0].expect("connected peer QP").0;
            if let Err(rc) = self.backend.post_rdma_write_chain(qp, &[op]) {
                self.set_errno_err("ibv_post_send(credit)", rc);
                return Err(());
            }
            self.hcas[h].outstanding[p][0] += 1;
        }
        Ok(())
    }

    fn credits_arrived(&self, seq: u64) -> bool {
        for p in 0..self.world {
            if p != self.rank {
                let got = self.load_ctrl_credit(p);
                if !self.seq_reached(got, seq) {
                    return false;
                }
            }
        }
        true
    }

    fn pipe_op_release(&mut self, seq: u64, what: &str) -> Result<(), ()> {
        self.status.ops_posted.fetch_add(1, Ordering::Relaxed);
        loop {
            self.drain_all()?;
            let mut pending = 0u32;
            for h in 0..self.n_hca {
                for p in 0..self.world {
                    for l in 0..self.n_lane {
                        pending += self.hcas[h].outstanding[p][l];
                    }
                }
            }
            if pending == 0 {
                break;
            }
            let err_seq = self.load_ctrl_error();
            if err_seq != 0 {
                self.status.set_error(format!(
                    "{what} op {seq} abandoned: kernel timed out at seq {err_seq}"
                ));
                return Err(());
            }
            if !self.status.running.load(Ordering::Relaxed) {
                self.status
                    .set_error(format!("RoCE proxy stopped releasing {what} op {seq}"));
                return Err(());
            }
        }
        self.store_ctrl_pipe_done(seq);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pipe_op(
        &mut self,
        seq: u64,
        nbytes: u32,
        chunk_packs: u32,
        chunks: u32,
        phases: u32,
        mut credit: u32,
    ) -> Result<(), ()> {
        let total = nbytes / 16;
        let widest = (total + self.world as u32 - 1) / self.world as u32;
        if nbytes == 0
            || nbytes % 16 != 0
            || (nbytes as u64) > self.pipe_bytes
            || chunks == 0
            || chunks > ROCE_MAX_CHUNKS as u32
            || chunk_packs == 0
            || (chunks as u64) * (chunk_packs as u64) < widest as u64
        {
            self.status.set_error(format!(
                "invalid pipelined op {seq}: {nbytes} bytes in {chunks} chunks of {chunk_packs} packs (capacity {})",
                self.pipe_bytes
            ));
            return Err(());
        }
        let mut rs = if (phases & PIPE_PHASE_RS) != 0 { 0 } else { chunks };
        let mut ag = if (phases & PIPE_PHASE_AG) != 0 { 0 } else { chunks };
        let mut forwarded = [chunks; ROCE_MAX_PEERS];
        let mut forwarding = 0usize;
        for s in 0..self.world {
            if self.relay && (phases & PIPE_PHASE_AG) != 0 && self.relay_to[s] >= 0 {
                forwarded[s] = 0;
                forwarding += 1;
            }
        }
        let mut idle = 0u64;
        while rs < chunks || ag < chunks || forwarding > 0 {
            let mut posted = false;
            if credit != 0 && self.credits_arrived(seq) {
                credit = 0;
            }
            if rs < chunks
                && (credit & CREDIT_RS) == 0
                && self.load_ctrl_ready_rs(rs as usize) == seq
            {
                self.post_pipe_chunk(seq, 0, rs, total, chunk_packs)?;
                rs += 1;
                posted = true;
            }
            if ag < chunks
                && (credit & CREDIT_AG) == 0
                && self.load_ctrl_ready_ag(ag as usize) == seq
            {
                self.post_pipe_chunk(seq, 1, ag, total, chunk_packs)?;
                ag += 1;
                posted = true;
            }
            if forwarding > 0 && (credit & CREDIT_AG) == 0 {
                for s in 0..self.world {
                    if forwarded[s] < chunks && self.pipe_chunk_arrived(seq, s, forwarded[s]) {
                        self.forward_pipe_chunk(seq, s, forwarded[s], total, chunk_packs)?;
                        forwarded[s] += 1;
                        if forwarded[s] == chunks {
                            forwarding -= 1;
                        }
                        posted = true;
                    }
                }
            }
            if posted {
                if self.ring.is_some() {
                    self.drain_all()?;
                }
                idle = 0;
                continue;
            }
            idle += 1;
            if idle % 64 == 0 {
                self.drain_all()?;
                let err_seq = self.load_ctrl_error();
                if err_seq != 0 {
                    self.status.set_error(format!(
                        "two-shot op {seq} abandoned: kernel timed out at seq {err_seq}"
                    ));
                    return Err(());
                }
                if !self.status.running.load(Ordering::Relaxed) {
                    self.status
                        .set_error(format!("RoCE proxy stopped inside two-shot op {seq}"));
                    return Err(());
                }
            }
        }
        self.pipe_op_release(seq, "two-shot")
    }

    #[allow(clippy::too_many_arguments)]
    fn post_ring_bidir_chunk(
        &mut self,
        seq: u64,
        dir: usize,
        shard: usize,
        total: u32,
        c_idx: u32,
        chunk_packs: u32,
        src_slot: Option<usize>,
        dst_slot: usize,
        flag_row: usize,
        flag_idx: u32,
    ) -> Result<(), ()> {
        let (first, end) = ring_dir_shard_bounds(self.world, dir, shard, total);
        let first_u = first as u64;
        let end_u = end as u64;
        let lo = (first_u + (c_idx as u64) * (chunk_packs as u64)).min(end_u);
        let hi = (lo + chunk_packs as u64).min(end_u);
        let half_cap = self.shard_cap / 2;
        let off_bytes = (lo - first_u) * 16;
        let src = match src_slot {
            None => unsafe { self.region.add((self.pipe_send_off + lo * 16) as usize) },
            Some(slot) => unsafe {
                self.region
                    .add((self.pipe_recv_off + (slot as u64) * half_cap + off_bytes) as usize)
            },
        };
        let remote_off = self.pipe_recv_off + (dst_slot as u64) * half_cap + off_bytes;
        let flag_off = self.pipe_flag_off
            + (((flag_row * ROCE_MAX_CHUNKS + flag_idx as usize) * self.n_rail) as u64)
                * ROCE_FLAG_STRIDE;
        let peer = if dir == 0 {
            (self.rank + 1) % self.world
        } else {
            (self.rank + self.world - 1) % self.world
        };
        self.post_striped(
            peer,
            src,
            remote_off,
            (hi - lo) as u32,
            flag_off,
            seq,
            (flag_idx as usize) % self.n_lane,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ring_bidir_op(
        &mut self,
        seq: u64,
        nbytes: u32,
        chunk_packs: u32,
        chunks: u32,
        phases: u32,
        mut credit: u32,
    ) -> Result<(), ()> {
        let w = self.world;
        let r = self.rank;
        let do_rs = (phases & PIPE_PHASE_RS) != 0;
        let do_ag = (phases & PIPE_PHASE_AG) != 0;
        if self.ring.is_none()
            || self.ring_open
            || w < 3
            || nbytes == 0
            || nbytes % 16 != 0
            || (nbytes as u64) > self.pipe_bytes
            || ((w - 1) as u64) * (chunks as u64) > ROCE_MAX_CHUNKS as u64
        {
            self.status.set_error(format!(
                "invalid ring_bidir op {seq}: world={w} nbytes={nbytes} chunks={chunks} chunk_packs={chunk_packs} phases={phases}"
            ));
            return Err(());
        }
        let total = nbytes / 16;
        let half_max = (total + 1) / 2;
        let widest = (half_max + w as u32 - 1) / w as u32;
        let half_cap = self.shard_cap / 2;
        if (chunks as u64) * (chunk_packs as u64) < widest as u64 {
            self.status.set_error(format!(
                "ring_bidir op {seq} chunk coverage {chunks}*{chunk_packs} < widest {widest}"
            ));
            return Err(());
        }
        if (widest as u64) * 16 > half_cap {
            self.status.set_error(format!(
                "ring_bidir op {seq} half-shard {} exceeds half_cap {half_cap}",
                (widest as u64) * 16
            ));
            return Err(());
        }

        let mut rs_sent = [chunks; ROCE_MAX_PEERS];
        let mut ag_fwd = [[chunks; ROCE_MAX_PEERS]; 2];
        for s in 0..(w - 1) {
            if do_rs {
                rs_sent[s] = 0;
            }
            if do_ag && s >= 1 {
                ag_fwd[0][s] = 0;
                ag_fwd[1][s] = 0;
            }
        }
        let mut ag0_sent = if do_ag { 0 } else { chunks };
        let mut idle = 0u64;
        let mut post_batch = 0u32;

        loop {
            let mut done = ag0_sent == chunks;
            for s in 0..(w - 1) {
                if rs_sent[s] < chunks {
                    done = false;
                }
                if s >= 1 && (ag_fwd[0][s] < chunks || ag_fwd[1][s] < chunks) {
                    done = false;
                }
            }
            if done {
                break;
            }
            if credit != 0 && self.credits_arrived(seq) {
                credit = 0;
            }
            let mut posted = false;

            if do_ag && (credit & CREDIT_AG) == 0 {
                for s in 1..(w - 1) {
                    for dir in 0..2 {
                        let c_idx = ag_fwd[dir][s];
                        if c_idx < chunks {
                            let prev_flag_idx = (s as u32 - 1) * chunks + c_idx;
                            if self.pipe_chunk_arrived(seq, dir, prev_flag_idx) {
                                let sh = if dir == 0 {
                                    (r + 2 * w - s) % w
                                } else {
                                    (r + s) % w
                                };
                                let src_slot = 2 * (w - 1) + dir * (w - 1) + (s - 1);
                                let dst_flag_idx = (s as u32) * chunks + c_idx;
                                self.post_ring_bidir_chunk(
                                    seq,
                                    dir,
                                    sh,
                                    total,
                                    c_idx,
                                    chunk_packs,
                                    Some(src_slot),
                                    src_slot + 1,
                                    w + dir,
                                    dst_flag_idx,
                                )?;
                                ag_fwd[dir][s] += 1;
                                posted = true;
                            }
                        }
                    }
                }
            }

            if do_rs && (credit & CREDIT_RS) == 0 {
                for s in 0..(w - 1) {
                    let c_idx = rs_sent[s];
                    if c_idx < chunks {
                        let r_word = (s as u32) * chunks + c_idx;
                        if self.load_ctrl_ready_rs(r_word as usize) == seq {
                            let sh_dir = [(r + 2 * w - 1 - s) % w, (r + 1 + s) % w];
                            for (dir, &sh) in sh_dir.iter().enumerate() {
                                self.post_ring_bidir_chunk(
                                    seq,
                                    dir,
                                    sh,
                                    total,
                                    c_idx,
                                    chunk_packs,
                                    None,
                                    dir * (w - 1) + s,
                                    dir,
                                    r_word,
                                )?;
                            }
                            rs_sent[s] += 1;
                            posted = true;
                        }
                    }
                }
            }

            if do_ag
                && (credit & CREDIT_AG) == 0
                && ag0_sent < chunks
                && self.load_ctrl_ready_ag(ag0_sent as usize) == seq
            {
                let c_idx = ag0_sent;
                for dir in 0..2 {
                    self.post_ring_bidir_chunk(
                        seq,
                        dir,
                        r,
                        total,
                        c_idx,
                        chunk_packs,
                        None,
                        2 * (w - 1) + dir * (w - 1),
                        w + dir,
                        c_idx,
                    )?;
                }
                ag0_sent += 1;
                posted = true;
            }

            if posted {
                post_batch = post_batch.wrapping_add(1);
                if (post_batch & 3) == 0 {
                    self.drain_cqs()?;
                }
                idle = 0;
                continue;
            }
            idle += 1;
            if idle % 64 == 0 {
                self.drain_all()?;
                let err_seq = self.load_ctrl_error();
                if err_seq != 0 {
                    self.status.set_error(format!(
                        "ring_bidir op {seq} abandoned: kernel timed out at seq {err_seq}"
                    ));
                    return Err(());
                }
                if !self.status.running.load(Ordering::Relaxed) {
                    self.status
                        .set_error(format!("RoCE proxy stopped inside ring_bidir op {seq}"));
                    return Err(());
                }
            }
        }
        self.pipe_op_release(seq, "ring_bidir")
    }

    fn run_varlen_op(
        &mut self,
        seq: u64,
        nbytes: u32,
        chunk_packs: u32,
        chunks: u32,
    ) -> Result<(), ()> {
        let total = nbytes / 16;
        let mut expected = if chunk_packs == 0 {
            0
        } else {
            total.div_ceil(chunk_packs)
        };
        if expected == 0 {
            expected = 1;
        }
        if self.varlen_bytes == 0
            || nbytes % 16 != 0
            || (nbytes as u64) > self.varlen_bytes
            || chunk_packs == 0
            || chunks != expected
            || chunks > ROCE_VARLEN_MAX_CHUNKS as u32
        {
            self.status.set_error(format!(
                "invalid variable-length op {seq}: {nbytes} bytes in {chunks} chunks of {chunk_packs} packs (capacity {})",
                self.varlen_bytes
            ));
            return Err(());
        }
        let slot = (seq & 1) as usize;
        let row_off = self.varlen_recv_off
            + ((slot * self.world + self.rank) as u64) * self.varlen_bytes;
        let mut posted = 0u32;
        let mut idle = 0u64;
        while posted < chunks {
            let ready = self.load_ctrl_ready_vl(posted as usize);
            if self.seq_reached(ready, seq) {
                let lo = ((posted as u64) * (chunk_packs as u64)).min(total as u64);
                let hi = (lo + chunk_packs as u64).min(total as u64);
                let passes = if self.hairpin_pacing { 2 } else { 1 };
                let lane = (posted as usize) % self.n_lane;
                for pass in 0..passes {
                    let want_paced = self.hairpin_pacing && pass == 1;
                    for step in 1..self.world {
                        let p = (self.rank + step) % self.world;
                        if self.hairpin_pacing && self.hairpin_peer[p] != want_paced {
                            continue;
                        }
                        let flag_off = self.varlen_flag_off
                            + ((((slot * self.world + self.rank) * ROCE_VARLEN_MAX_CHUNKS
                                + posted as usize)
                                * self.n_rail) as u64)
                                * ROCE_FLAG_STRIDE;
                        let off = row_off + lo * 16;
                        let src = unsafe { self.region.add(off as usize) };
                        if want_paced {
                            self.post_striped_paced(
                                p,
                                src,
                                off,
                                (hi - lo) as u32,
                                flag_off,
                                seq,
                                lane,
                            )?;
                        } else {
                            self.post_striped(p, src, off, (hi - lo) as u32, flag_off, seq, lane)?;
                        }
                    }
                }
                posted += 1;
                idle = 0;
                continue;
            }
            idle += 1;
            if idle % 64 == 0 {
                self.drain_all()?;
                let err_seq = self.load_ctrl_error();
                if err_seq != 0 {
                    self.status.set_error(format!(
                        "variable-length op {seq} abandoned: kernel stopped at seq {err_seq}"
                    ));
                    return Err(());
                }
                if !self.status.running.load(Ordering::Relaxed) {
                    self.status
                        .set_error(format!("RoCE proxy stopped inside variable-length op {seq}"));
                    return Err(());
                }
            }
        }
        self.status.ops_posted.fetch_add(1, Ordering::Relaxed);
        self.drain_all()
    }

    fn run_loop(&mut self) {
        #[cfg(target_os = "linux")]
        pin_high_capacity_cpus();

        let max_seq = self.seq_abi.max_seq();
        // Idle doorbell wait. A mesh transport (no CPU ring relay, no hardware-hairpin pacing) on
        // a Linux aarch64 core with FEAT_WFxT and a generic timer of at least 1 kHz parks in WFET
        // with the exclusive monitor armed on the doorbell word, at the doorbell's width, instead
        // of polling it. The proxy parks between doorbell checks with a nominal 1 ms counter
        // deadline. A GPU doorbell store or a Linux event-stream event may end a park early. On
        // GB10 the `host_wait` GPU test observed candidate wakes with matching-width 32- and
        // 64-bit stream writes.
        // Ring transports keep polling because their idle loop forwards neighbors' mailbox
        // traffic, which never touches the doorbell; hairpin-paced transports keep polling because
        // their pacing has not been measured with parking. `ring` and `hairpin_pacing` are fixed
        // before `start`: `enable_ring_mode` and `set_hairpin_peers` reject a started proxy.
        let wfe_slice = idle_park_slice(self.ring.is_none(), self.hairpin_pacing);
        #[cfg(not(test))]
        let park_limit = ROCE_WFE_IDLE_PARKS;
        #[cfg(test)]
        let park_limit = self.idle_probe.as_ref().map_or(ROCE_WFE_IDLE_PARKS, |p| p.park_limit);
        let mut idle = 0u64;
        while self.status.running.load(Ordering::Relaxed) {
            let seq = self.load_ctrl_seq();
            if seq > max_seq {
                self.status.set_error(format!(
                    "RoCE sequence space exhausted at {seq}; recreate the transport"
                ));
                self.status.failed.store(true, Ordering::Release);
                return;
            }
            if seq == self.last_seq {
                idle += 1;
                // Park until the long-idle nap; from then on poll and drain like the polling loop.
                let parking = wfe_slice != 0 && idle <= park_limit;
                if self.ring.is_some() {
                    let ring2_active =
                        self.last_kind == KIND_RING2_STEP1 || self.last_kind == KIND_RING2_STEP2;
                    if !ring2_active || (idle & 15) == 0 {
                        if self.ring_service().is_err() {
                            self.status.failed.store(true, Ordering::Release);
                            return;
                        }
                    }
                    if (idle & 15) == 0 && self.drain_cqs().is_err() {
                        self.status.failed.store(true, Ordering::Release);
                        return;
                    }
                } else {
                    // A park lasts until a store to the doorbell, another wake event, or the 1 ms
                    // deadline, far longer than a poll: drain every 8 parks instead of every 64
                    // polls (CQ bound: the assertion next to ROCE_WFE_IDLE_PARKS).
                    let drain_mask = if parking { 7 } else { 63 };
                    if (idle & drain_mask) == 0 && self.drain_all().is_err() {
                        self.status.failed.store(true, Ordering::Release);
                        return;
                    }
                }
                // A long idle stretch naps: after the parks, or after ROCE_IDLE_SPINS polls.
                let napping = if wfe_slice != 0 {
                    idle > park_limit
                } else {
                    idle >= ROCE_IDLE_SPINS
                };
                #[cfg(test)]
                if let Some(probe) = &self.idle_probe {
                    probe.observe(parking, napping, idle, &self.status.running);
                }
                if parking {
                    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
                    {
                        use crate::execution::host_wait;
                        let offset = self.seq_abi.ctrl_offsets().seq;
                        let deadline = host_wait::ticks() + wfe_slice;
                        // SAFETY: the doorbell word lies in the core's mapped, locked collective
                        // region (ordinary cacheable host memory, which supports exclusive loads),
                        // whose owner outlives the transport and joins this thread in `stop`
                        // before releasing it; the pointer is used only for this call.
                        // `wfe_slice != 0` only with FEAT_WFxT. The wait carries no ordering: the
                        // next iteration reloads the doorbell with Acquire before dispatch.
                        unsafe {
                            match self.seq_abi {
                                RoceSeqAbi::V14U32 => host_wait::wait_change_wfet(
                                    self.ctrl_u32_at_byte(offset).as_ptr(),
                                    seq as u32,
                                    deadline,
                                ),
                                RoceSeqAbi::V15U64 => host_wait::wait_change_wfet_u64(
                                    self.ctrl_u64_at_byte(offset).as_ptr(),
                                    seq,
                                    deadline,
                                ),
                            }
                        };
                    }
                } else if napping {
                    std::thread::sleep(Duration::from_micros(20));
                }
                continue;
            }
            idle = 0;
            let mut pending = seq.wrapping_sub(self.last_seq);
            if pending > ROCE_SLOTS as u64 {
                self.status.set_error(format!(
                    "doorbell skipped {pending} ops (last {}, now {seq})",
                    self.last_seq
                ));
                self.status.failed.store(true, Ordering::Release);
                return;
            }
            let mut s = self.last_seq + 1;
            while pending > 0 {
                let slot = (s & 1) as usize;
                let nbytes = self.load_slot_nbytes(slot);
                let kind = self.load_slot_kind(slot);
                let res = if kind == KIND_ONESHOT {
                    self.post_op(s, nbytes)
                } else if kind == KIND_RING2_STEP1 {
                    self.post_ring2_step(s, nbytes, 0)
                } else if kind == KIND_RING2_STEP2 {
                    self.post_ring2_step(s, nbytes, 1)
                } else if kind == KIND_VARLEN {
                    let chunk_packs = self.load_slot_chunk_packs(slot);
                    let chunks = self.load_slot_chunks(slot);
                    self.run_varlen_op(s, nbytes, chunk_packs, chunks)
                } else if kind_phases(kind) != 0 {
                    let phases = kind_phases(kind);
                    let credit = credit_phases(self.last_kind, kind);
                    let cred_res = if credit != 0 {
                        self.post_credits(s)
                    } else {
                        Ok(())
                    };
                    cred_res.and_then(|()| {
                        let chunk_packs = self.load_slot_chunk_packs(slot);
                        let chunks = self.load_slot_chunks(slot);
                        if kind_1hop(kind) {
                            self.run_ring_bidir_op(s, nbytes, chunk_packs, chunks, phases, credit)
                        } else {
                            self.run_pipe_op(s, nbytes, chunk_packs, chunks, phases, credit)
                        }
                    })
                } else {
                    self.status
                        .set_error(format!("unknown op kind {kind} at seq {s}"));
                    Err(())
                };
                if res.is_err() {
                    self.status.failed.store(true, Ordering::Release);
                    return;
                }
                self.last_seq = s;
                self.last_kind = kind;
                self.status.last_seq.store(s, Ordering::Release);
                s += 1;
                pending -= 1;
            }
        }
    }
}

/// Counter ticks per idle doorbell park, or 0 when the proxy polls instead: parking needs a mesh
/// transport without hairpin pacing, Linux on aarch64, FEAT_WFxT, and a generic timer of at least
/// 1 kHz (a 1 ms deadline of zero ticks would end every park at once).
fn idle_park_slice(mesh: bool, hairpin_pacing: bool) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    let (wfxt, frequency) = (
        crate::execution::host_wait::wfxt_available(),
        crate::execution::host_wait::frequency(),
    );
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    let (wfxt, frequency) = (false, 0);
    park_slice_for(mesh, hairpin_pacing, wfxt, frequency)
}

/// The gating of [`idle_park_slice`] for a given CPU and timer frequency in Hz.
pub(super) fn park_slice_for(mesh: bool, hairpin_pacing: bool, wfxt: bool, frequency: u64) -> u64 {
    if !mesh || hairpin_pacing || !wfxt {
        return 0;
    }
    frequency / 1000
}

/// Test-only view of one proxy's idle loop (see `tests.rs`): records what the proxy thread does next
/// on a chosen idle iteration and holds it there until the test releases it or stops the proxy.
#[cfg(test)]
pub(super) struct IdleProbe {
    /// Idle parks before the nap; tests set a small value so the transition is reached quickly.
    pub park_limit: u64,
    pub hold_at: AtomicU64,
    pub held: AtomicBool,
    pub release: AtomicBool,
    pub held_parking: AtomicBool,
    pub held_napping: AtomicBool,
}

#[cfg(test)]
impl IdleProbe {
    pub fn new(park_limit: u64, hold_at: u64) -> Self {
        Self {
            park_limit,
            hold_at: AtomicU64::new(hold_at),
            held: AtomicBool::new(false),
            release: AtomicBool::new(false),
            held_parking: AtomicBool::new(false),
            held_napping: AtomicBool::new(false),
        }
    }

    fn observe(&self, parking: bool, napping: bool, idle: u64, running: &AtomicBool) {
        if idle != self.hold_at.load(Ordering::Relaxed) {
            return;
        }
        self.held_parking.store(parking, Ordering::Relaxed);
        self.held_napping.store(napping, Ordering::Relaxed);
        self.held.store(true, Ordering::Release);
        while !self.release.load(Ordering::Acquire) && running.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

#[cfg(target_os = "linux")]
fn pin_high_capacity_cpus() {
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) }
        != 0
    {
        return;
    }
    let mut cpus = Vec::new();
    let mut caps = Vec::new();
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    for cpu in 0..(libc::CPU_SETSIZE as usize) {
        if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
            continue;
        }
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return;
        };
        let Ok(val) = raw.trim().parse::<u32>() else {
            return;
        };
        if val == 0 {
            return;
        }
        min_cap = min_cap.min(val);
        max_cap = max_cap.max(val);
        cpus.push(cpu);
        caps.push(val);
    }
    if cpus.len() < 2 || min_cap == max_cap {
        return;
    }
    let mut next: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut selected = 0usize;
    for (&cpu, &cap) in cpus.iter().zip(caps.iter()) {
        if (cap as u64) * 10 >= (max_cap as u64) * 9 {
            unsafe { libc::CPU_SET(cpu, &mut next) };
            selected += 1;
        }
    }
    if selected < 2 {
        next = unsafe { std::mem::zeroed() };
        selected = 0;
        let sum = (min_cap as u64) + (max_cap as u64);
        for (&cpu, &cap) in cpus.iter().zip(caps.iter()) {
            if (cap as u64) * 2 > sum {
                unsafe { libc::CPU_SET(cpu, &mut next) };
                selected += 1;
            }
        }
    }
    if selected >= 2 && selected < cpus.len() {
        unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &next) };
    }
}

enum ProxyRunState<B: VerbsBackend> {
    Idle(Box<ProxyCore<B>>),
    Running(JoinHandle<Box<ProxyCore<B>>>),
    Empty,
}

/// Owned RoCE proxy instance generic over `VerbsBackend` (`LiveVerbs` in production).
pub struct RoceProxy<B: VerbsBackend = LiveVerbs> {
    state: Mutex<ProxyRunState<B>>,
    status: Arc<SharedStatus>,
    world: usize,
    rank: usize,
    n_hca: usize,
    ring_peer_count: AtomicU64,
}

impl RoceProxy<LiveVerbs> {
    /// Create a production RoCE proxy over lazily `dlopen`'d `libibverbs.so.1`
    /// using the default ABI (`RoceSeqAbi::V15U64`).
    ///
    /// # Safety
    /// Same as `create_with_gids_and_abi`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_with_gids(
        world: usize,
        rank: usize,
        hca_names: &[&str],
        gid_indices: &[i32],
        traffic_class: i32,
        n_lane: usize,
        region: *mut u8,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
    ) -> Result<Self, String> {
        unsafe {
            Self::create_with_gids_and_abi(
                RoceSeqAbi::V15U64,
                world,
                rank,
                hca_names,
                gid_indices,
                traffic_class,
                n_lane,
                region,
                region_bytes,
                slot_bytes,
                pipe_bytes,
                varlen_bytes,
            )
        }
    }

    /// Create a production RoCE proxy over lazily `dlopen`'d `libibverbs.so.1`
    /// for an explicit shared-memory sequence ABI (`V14U32` or `V15U64`).
    ///
    /// # Safety
    /// `region..region+region_bytes` must point to live, pinned host memory that outlives the proxy.
    /// Where the idle wait parks (Linux aarch64 with FEAT_WFxT, mesh transports), it must also be
    /// Normal cacheable, shareable memory coherent with the GPU that rings the doorbell, because
    /// the wait arms an exclusive monitor on the doorbell word with `LDXR`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_with_gids_and_abi(
        seq_abi: RoceSeqAbi,
        world: usize,
        rank: usize,
        hca_names: &[&str],
        gid_indices: &[i32],
        traffic_class: i32,
        n_lane: usize,
        region: *mut u8,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
    ) -> Result<Self, String> {
        unsafe {
            Self::create_with_backend_and_abi(
                LiveVerbs,
                seq_abi,
                world,
                rank,
                hca_names,
                gid_indices,
                traffic_class,
                n_lane,
                region,
                region_bytes,
                slot_bytes,
                pipe_bytes,
                varlen_bytes,
            )
        }
    }
}

impl<B: VerbsBackend> RoceProxy<B> {
    /// Create a RoCE proxy using an explicit `VerbsBackend` at the default ABI (`RoceSeqAbi::V15U64`).
    ///
    /// # Safety
    /// Same as `create_with_backend_and_abi`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_with_backend(
        backend: B,
        world: usize,
        rank: usize,
        hca_names: &[&str],
        gid_indices: &[i32],
        traffic_class: i32,
        n_lane: usize,
        region: *mut u8,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
    ) -> Result<Self, String> {
        unsafe {
            Self::create_with_backend_and_abi(
                backend,
                RoceSeqAbi::V15U64,
                world,
                rank,
                hca_names,
                gid_indices,
                traffic_class,
                n_lane,
                region,
                region_bytes,
                slot_bytes,
                pipe_bytes,
                varlen_bytes,
            )
        }
    }

    /// Create a RoCE proxy using an explicit `VerbsBackend` and shared-memory sequence ABI.
    ///
    /// # Safety
    /// `region..region+region_bytes` must point to live host memory that outlives the proxy, with
    /// the same memory-type requirement as `create_with_gids_and_abi` where the idle wait parks.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn create_with_backend_and_abi(
        backend: B,
        seq_abi: RoceSeqAbi,
        world: usize,
        rank: usize,
        hca_names: &[&str],
        gid_indices: &[i32],
        traffic_class: i32,
        n_lane: usize,
        region: *mut u8,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
    ) -> Result<Self, String> {
        let Some(layout) =
            roce_layout_for_abi(seq_abi, world, slot_bytes, pipe_bytes, varlen_bytes)
        else {
            return Err("invalid roce runtime geometry".into());
        };
        if layout.total_bytes > region_bytes
            || rank >= world
            || hca_names.is_empty()
            || hca_names.len() > ROCE_MAX_HCAS
            || gid_indices.len() != hca_names.len()
            || !(0..=255).contains(&traffic_class)
            || !(1..=ROCE_MAX_LANES).contains(&n_lane)
            || region.is_null()
            || (region as usize) % (seq_abi.flag_bytes() as usize) != 0
        {
            return Err("invalid roce runtime geometry".into());
        }
        for (h, &gid) in gid_indices.iter().enumerate() {
            if !(0..=255).contains(&gid) {
                return Err(format!("invalid roce gid index {gid} for HCA {h}"));
            }
        }

        let n_hca = hca_names.len();
        let status = Arc::new(SharedStatus::new());
        let mut core = Box::new(ProxyCore {
            backend,
            status: Arc::clone(&status),
            seq_abi,
            ctrl_bytes: seq_abi.ctrl_bytes(),
            world,
            rank,
            n_hca,
            n_rail: 0,
            n_lane,
            traffic_class: traffic_class as u8,
            hcas: Vec::with_capacity(n_hca),
            region,
            region_bytes: region_bytes as usize,
            slot_bytes,
            recv_off: layout.recv_off,
            flag_off: layout.flag_off,
            send_off: layout.send_off,
            ctrl_off: layout.ctrl_off,
            pipe_bytes: layout.pipe_bytes,
            pipe_send_off: layout.pipe_send_off,
            pipe_recv_off: layout.pipe_recv_off,
            pipe_flag_off: layout.pipe_flag_off,
            shard_cap: layout.shard_cap,
            varlen_bytes: layout.varlen_bytes,
            varlen_recv_off: layout.varlen_recv_off,
            varlen_flag_off: layout.varlen_flag_off,
            layout_total_bytes: layout.total_bytes,
            started: false,
            paused_for_reset: false,
            peer_addr: [0; ROCE_MAX_PEERS],
            rail_hca: [[0; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            peer_rkey: [[0; ROCE_MAX_PEERS]; ROCE_MAX_RAILS],
            last_seq: 0,
            last_kind: KIND_ONESHOT,
            ring: None,
            ring_open: false,
            ring_addr: [0; ROCE_MAX_PEERS],
            ring_rkey: [[0; ROCE_MAX_PEERS]; ROCE_MAX_RAILS],
            ring_serial: [0; ROCE_MAX_RAILS],
            ring_seen: [[[0; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            ring_pending: [[[0; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            ring_target: [[[0; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            ring_previous: [[[0; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            ring_inflight: [[[0; RING_WINDOW]; ROCE_MAX_RAILS]; ROCE_MAX_PEERS],
            ring_relays_origin: [false; ROCE_MAX_PEERS],
            relay: false,
            relay_via: [-1; ROCE_MAX_PEERS],
            relay_to: [-1; ROCE_MAX_PEERS],
            hairpin_pacing: false,
            hairpin_peer: [false; ROCE_MAX_PEERS],
            #[cfg(test)]
            idle_probe: None,
        });

        for h in 0..n_hca {
            let gid_u8 = gid_indices[h] as u8;
            let (handle, port) = core.backend.open_hca(hca_names[h], gid_u8)?;
            let reg = match unsafe { core.backend.reg_mr(handle, region, region_bytes as usize) } {
                Ok(reg) => reg,
                Err(e) => {
                    core.backend.close_hca(handle);
                    return Err(format!("ibv_reg_mr(pinned region): {e}"));
                }
            };
            let cqe = (ROCE_SEND_DEPTH as i32) * (ROCE_MAX_PEERS as i32) * (n_lane as i32);
            let cq = match core.backend.create_cq(handle, cqe) {
                Ok(cq) => cq,
                Err(e) => {
                    core.backend.dereg_mr(handle, reg.handle);
                    core.backend.close_hca(handle);
                    return Err(e);
                }
            };
            let mut hca_state = HcaState {
                handle,
                mr: reg.handle,
                mr_lkey: reg.lkey,
                mr_rkey: reg.rkey,
                ring_mr: None,
                cq,
                qp: [[None; ROCE_MAX_LANES]; ROCE_MAX_PEERS],
                outstanding: [[0; ROCE_MAX_LANES]; ROCE_MAX_PEERS],
                ring2_unsignaled: [0; ROCE_MAX_PEERS],
                ring2_needs_flush: [false; ROCE_MAX_PEERS],
                lid: port.lid,
                mtu: port.mtu,
                gid: port.gid,
                max_inline: u32::MAX,
                gid_index: gid_u8,
            };
            let mut qp_err = None;
            'peers: for p in 0..world {
                if p == rank {
                    continue;
                }
                for l in 0..n_lane {
                    match core
                        .backend
                        .create_rc_qp_init(handle, cq, ROCE_SEND_DEPTH)
                    {
                        Ok(created) => {
                            if created.max_inline < seq_abi.flag_bytes() {
                                core.backend.destroy_qp(created.handle);
                                qp_err = Some(format!(
                                    "HCA {h} granted max_inline_data={}, need at least {} bytes",
                                    created.max_inline,
                                    seq_abi.flag_bytes()
                                ));
                                break 'peers;
                            }
                            hca_state.max_inline = hca_state.max_inline.min(created.max_inline);
                            hca_state.qp[p][l] = Some((created.handle, created.qp_num));
                        }
                        Err(e) => {
                            qp_err = Some(e);
                            break 'peers;
                        }
                    }
                }
            }
            core.hcas.push(hca_state);
            if let Some(err) = qp_err {
                return Err(err);
            }
        }

        let peer_count = (world - 1) as u64;
        Ok(Self {
            state: Mutex::new(ProxyRunState::Idle(core)),
            status,
            world,
            rank,
            n_hca,
            ring_peer_count: AtomicU64::new(peer_count),
        })
    }

    fn with_idle_mut<R>(&self, f: impl FnOnce(&mut ProxyCore<B>) -> Result<R, String>) -> Result<R, String> {
        let mut guard = self.state.lock().map_err(|_| "RoCE proxy mutex poisoned".to_string())?;
        let ProxyRunState::Idle(ref mut core) = *guard else {
            return Err("RoCE proxy is already running".into());
        };
        let res = f(core);
        if let Err(ref msg) = res {
            self.status.set_error(msg.clone());
        }
        res
    }

    fn enable_ring_mode(&self, open: bool) -> Result<(), String> {
        self.with_idle_mut(|c| {
            if !(2..=ROCE_MAX_PEERS).contains(&c.world)
                || c.started
                || c.ring.is_some()
                || c.hairpin_pacing
            {
                return Err(
                    "experimental ring requires 2..16 ranks without hairpin pacing before connect"
                        .into(),
                );
            }
            if c.hcas.iter().any(|h| h.max_inline < 8) {
                return Err(
                    "experimental ring requires HCA max_inline_data of at least 8 bytes".into(),
                );
            }
            let size = ring_bytes(c.world);
            let buf = AlignedBuffer::alloc_zeroed_page_aligned(size)?;
            let ptr = buf.as_ptr();
            for h in 0..c.n_hca {
                let handle = c.hcas[h].handle;
                let reg = match unsafe { c.backend.reg_mr(handle, ptr, size) } {
                    Ok(reg) => reg,
                    Err(e) => {
                        // Deregister already-registered HCAs while `buf` is still live.
                        for prev in 0..h {
                            if let Some((mr, _, _)) = c.hcas[prev].ring_mr.take() {
                                c.backend.dereg_mr(c.hcas[prev].handle, mr);
                            }
                        }
                        drop(buf);
                        return Err(format!("register ring mailboxes: {e}"));
                    }
                };
                c.hcas[h].ring_mr = Some((reg.handle, reg.lkey, reg.rkey));
            }
            c.ring_open = open;
            c.ring = Some(buf);
            let peers = if c.world == 2 || (open && (c.rank == 0 || c.rank == c.world - 1)) {
                1
            } else {
                2
            };
            self.ring_peer_count.store(peers, Ordering::Relaxed);
            Ok(())
        })
    }

    pub fn enable_ring(&self) -> Result<(), String> {
        self.enable_ring_mode(false)
    }

    pub fn enable_ring_open(&self) -> Result<(), String> {
        self.enable_ring_mode(true)
    }

    pub fn local_blob(&self) -> Result<[u8; ROCE_BLOB_BYTES], String> {
        self.with_idle_mut(|c| {
            let mut blob = RoceBlob {
                region_addr: c.region as u64,
                ring_addr: c.ring.as_ref().map_or(0, |b| b.as_ptr() as u64),
                lanes: c.n_lane as u32,
                ring_window: if c.ring.is_some() {
                    RING_WINDOW as u32
                } else {
                    0
                },
                ring_bytes: if c.ring.is_some() {
                    ring_bytes(c.world) as u64
                } else {
                    0
                },
                ..Default::default()
            };
            for h in 0..c.n_hca {
                blob.rkey[h] = c.hcas[h].mr_rkey;
                blob.ring_rkey[h] = c.hcas[h].ring_mr.map_or(0, |m| m.2);
                blob.lid[h] = c.hcas[h].lid;
                blob.mtu[h] = c.hcas[h].mtu;
                blob.gid[h] = c.hcas[h].gid;
                for p in 0..c.world {
                    for l in 0..c.n_lane {
                        blob.qp_num[h][p][l] = if p == c.rank {
                            0
                        } else {
                            c.hcas[h].qp[p][l].map_or(0, |q| q.1)
                        };
                    }
                }
            }
            Ok(blob.to_bytes())
        })
    }

    pub fn connect(&self, blobs: &[u8], routes: &[i32], n_rail: usize) -> Result<(), String> {
        self.with_idle_mut(|c| {
            if blobs.len() < ROCE_BLOB_BYTES * c.world {
                return Err("peer blob buffer too small".into());
            }
            if !(1..=ROCE_MAX_RAILS).contains(&n_rail) {
                return Err(format!("invalid rail count {n_rail}"));
            }
            if routes.len() < c.world * n_rail * 2 {
                return Err("route buffer too small".into());
            }
            let expected_ring_window = if c.ring.is_some() {
                RING_WINDOW as u32
            } else {
                0
            };
            let expected_ring_bytes = if c.ring.is_some() {
                ring_bytes(c.world) as u64
            } else {
                0
            };
            let mut all = Vec::with_capacity(c.world);
            for p in 0..c.world {
                let start = p * ROCE_BLOB_BYTES;
                let blob = RoceBlob::from_bytes(&blobs[start..start + ROCE_BLOB_BYTES])
                    .ok_or_else(|| "peer blob buffer too small".to_string())?;
                if (blob.ring_addr != 0) != c.ring.is_some() {
                    return Err("ranks disagree on experimental ring transport".into());
                }
                if blob.lanes != c.n_lane as u32 {
                    return Err(format!(
                        "rank {p} uses {} queue-pair lanes where this rank uses {}",
                        blob.lanes, c.n_lane
                    ));
                }
                if blob.ring_window != expected_ring_window || blob.ring_bytes != expected_ring_bytes
                {
                    return Err(format!(
                        "rank {p} uses ring window {} ({} bytes) where this rank uses {} ({} bytes)",
                        blob.ring_window, blob.ring_bytes, expected_ring_window, expected_ring_bytes
                    ));
                }
                c.peer_addr[p] = blob.region_addr;
                c.ring_addr[p] = blob.ring_addr;
                all.push(blob);
            }
            for p in 0..c.world {
                if p == c.rank || c.ring_relayed(p) {
                    continue;
                }
                for k in 0..n_rail {
                    let h = routes[(p * n_rail + k) * 2];
                    let r = routes[(p * n_rail + k) * 2 + 1];
                    if h < 0
                        || (h as usize) >= c.n_hca
                        || r < 0
                        || (r as usize) >= ROCE_MAX_HCAS
                        || all[p].mtu[r as usize] == 0
                        || all[p].qp_num[r as usize][c.rank][0] == 0
                    {
                        return Err(format!("invalid route to rank {p} rail {k}: {h} -> {r}"));
                    }
                    for j in 0..k {
                        if c.rail_hca[p][j] == h as usize {
                            return Err(format!("rank {p} rails {j} and {k} share HCA {h}"));
                        }
                    }
                    c.rail_hca[p][k] = h as usize;
                }
            }
            c.n_rail = n_rail;
            c.ring_relays_origin = [false; ROCE_MAX_PEERS];
            if c.ring.is_some() {
                for origin in 0..c.world {
                    if origin == c.rank {
                        continue;
                    }
                    for target in 0..c.world {
                        if target == origin || target == c.rank {
                            continue;
                        }
                        let mut cur = origin;
                        for _ in 0..c.world {
                            if cur == target {
                                break;
                            }
                            cur = c.ring_next_from(cur, target);
                            if cur == c.rank {
                                c.ring_relays_origin[origin] = true;
                                break;
                            }
                        }
                    }
                }
            }
            for p in 0..c.world {
                if p == c.rank || c.ring_relayed(p) {
                    continue;
                }
                c.peer_addr[p] = all[p].region_addr;
                for k in 0..n_rail {
                    let h = c.rail_hca[p][k];
                    let r = routes[(p * n_rail + k) * 2 + 1] as usize;
                    c.peer_rkey[k][p] = all[p].rkey[r];
                    c.ring_rkey[k][p] = all[p].ring_rkey[r];
                    for l in 0..c.n_lane {
                        let qp = c.hcas[h].qp[p][l].expect("initialized peer QP").0;
                        let params = QpConnectParams {
                            path_mtu: all[p].mtu[r].min(c.hcas[h].mtu),
                            dest_qp_num: all[p].qp_num[r][c.rank][l],
                            dlid: all[p].lid[r],
                            dgid: all[p].gid[r],
                            sgid_index: c.hcas[h].gid_index,
                            traffic_class: c.traffic_class,
                        };
                        c.backend.connect_rc_qp(qp, &params)?;
                    }
                }
            }
            Ok(())
        })
    }

    pub fn set_relay(&self, plan: &[i32]) -> Result<(), String> {
        self.with_idle_mut(|c| {
            if c.started || c.n_rail == 0 || c.ring.is_some() || plan.len() != 2 * c.world {
                return Err(format!(
                    "all-gather relay needs a connected mesh transport that has not started and a plan of {} entries, got {}",
                    2 * c.world,
                    plan.len()
                ));
            }
            for p in 0..c.world {
                let via = plan[p];
                let to = plan[c.world + p];
                let bad = (p == c.rank && (via != -1 || to != -1))
                    || (via != -1
                        && (via < 0
                            || via as usize >= c.world
                            || via as usize == c.rank
                            || via as usize == p
                            || plan[via as usize] != -1))
                    || (to != -1
                        && (to < 0
                            || to as usize >= c.world
                            || to as usize == c.rank
                            || to as usize == p));
                if bad {
                    return Err(format!(
                        "invalid all-gather relay plan entry for rank {p}: {via}, {to}"
                    ));
                }
            }
            for p in 0..c.world {
                c.relay_via[p] = plan[p] as i8;
                c.relay_to[p] = plan[c.world + p] as i8;
            }
            c.relay = true;
            self.status.relay_enabled.store(1, Ordering::Relaxed);
            Ok(())
        })
    }

    /// Attach a test probe to the idle loop; the proxy must be stopped.
    #[cfg(test)]
    pub(super) fn set_idle_probe(&self, probe: Arc<IdleProbe>) -> Result<(), String> {
        self.with_idle_mut(|c| {
            c.idle_probe = Some(probe);
            Ok(())
        })
    }

    pub fn set_hairpin_peers(&self, peers: &[u8]) -> Result<(), String> {
        self.with_idle_mut(|c| {
            if c.started || c.ring.is_some() {
                return Err(
                    "hairpin peer mask requires a non-ring transport before start".into(),
                );
            }
            if peers.len() != c.world {
                return Err(format!(
                    "hairpin peer mask requires {} entries, got {}",
                    c.world,
                    peers.len()
                ));
            }
            let mut any = false;
            for p in 0..c.world {
                let marked = p != c.rank && peers[p] != 0;
                c.hairpin_peer[p] = marked;
                any |= marked;
            }
            c.hairpin_pacing = any;
            Ok(())
        })
    }

    pub fn start(&self) -> Result<(), String> {
        let mut guard = self.state.lock().map_err(|_| "RoCE proxy mutex poisoned".to_string())?;
        if matches!(*guard, ProxyRunState::Running(_)) {
            return Ok(());
        }
        let ProxyRunState::Idle(mut core) = std::mem::replace(&mut *guard, ProxyRunState::Empty)
        else {
            return Err("RoCE proxy state unavailable".into());
        };
        if !core.started {
            core.last_seq = core.load_ctrl_seq();
            core.status.last_seq.store(core.last_seq, Ordering::Release);
            core.started = true;
        }
        core.paused_for_reset = false;
        self.status.failed.store(false, Ordering::Release);
        self.status.running.store(true, Ordering::Release);
        // Move `core` through a shared slot so if thread spawn fails we recover it cleanly.
        let slot = Arc::new(Mutex::new(Some(core)));
        let worker_slot = Arc::clone(&slot);
        match std::thread::Builder::new()
            .name("flare-roce".into())
            .spawn(move || {
                let mut core = worker_slot
                    .lock()
                    .unwrap()
                    .take()
                    .expect("worker core slot populated");
                core.run_loop();
                core
            }) {
            Ok(handle) => {
                *guard = ProxyRunState::Running(handle);
                Ok(())
            }
            Err(e) => {
                self.status.running.store(false, Ordering::Release);
                let msg = format!("thread spawn: {e}");
                self.status.set_error(msg.clone());
                if let Some(recovered) = slot.lock().ok().and_then(|mut s| s.take()) {
                    *guard = ProxyRunState::Idle(recovered);
                }
                Err(msg)
            }
        }
    }

    pub fn stop(&self) {
        self.status.running.store(false, Ordering::Release);
        let handle = {
            let Ok(mut guard) = self.state.lock() else {
                return;
            };
            match std::mem::replace(&mut *guard, ProxyRunState::Empty) {
                ProxyRunState::Running(h) => Some(h),
                other => {
                    *guard = other;
                    None
                }
            }
        };
        if let Some(handle) = handle {
            if let Ok(core) = handle.join() {
                if let Ok(mut guard) = self.state.lock() {
                    *guard = ProxyRunState::Idle(core);
                }
            }
        }
    }

    /// Stop the proxy worker thread, flush any unsignaled batched `ring2` work requests, and
    /// drain all in-flight RDMA completions and CPU ring relay mailboxes before sequence reset.
    pub fn pause_and_drain(&self) -> Result<(), String> {
        self.stop();
        if self.failed() {
            return Err(format!("RoCE proxy already failed: {}", self.error()));
        }
        let mut guard = self
            .state
            .lock()
            .map_err(|_| "RoCE proxy mutex poisoned".to_string())?;
        let ProxyRunState::Idle(ref mut core) = *guard else {
            return Err("RoCE proxy state unavailable".into());
        };
        if !core.started {
            return Err("RoCE proxy has not started".into());
        }
        core.paused_for_reset = false;
        if core.drain_all().is_err() {
            self.status.failed.store(true, Ordering::Release);
            return Err(self.error());
        }
        // Batched two-step ring writes only signal every RING2_SIGNAL_STRIDE operations.
        // Post one 0-byte signaled write on lane 0 for every (HCA, peer) that may still have
        // unsignaled ring2 work requests so all prior WQEs retire before rollover reset.
        for p in 0..core.world {
            if p == core.rank || core.ring_relayed(p) {
                continue;
            }
            for k in 0..core.n_rail {
                let h = core.rail_hca[p][k];
                if core.hcas[h].ring2_unsignaled[p] == 0 && !core.hcas[h].ring2_needs_flush[p] {
                    continue;
                }
                let op = RdmaWriteOp {
                    wr_id: p as u64,
                    local_addr: 0,
                    length: 0,
                    lkey: 0,
                    remote_addr: core.peer_addr[p] + core.ctrl_off,
                    rkey: core.peer_rkey[k][p],
                    inline: false,
                    signaled: true,
                };
                let qp = core.hcas[h].qp[p][0].expect("connected peer QP").0;
                if let Err(rc) = core.backend.post_rdma_write_chain(qp, &[op]) {
                    core.set_errno_err("ibv_post_send(ring2 flush)", rc);
                    self.status.failed.store(true, Ordering::Release);
                    return Err(self.error());
                }
                core.hcas[h].outstanding[p][0] += 1;
                core.hcas[h].ring2_unsignaled[p] = 0;
                core.hcas[h].ring2_needs_flush[p] = false;
            }
        }
        let deadline = Instant::now() + PAUSE_DRAIN_TIMEOUT;
        loop {
            if core.drain_all().is_err() {
                self.status.failed.store(true, Ordering::Release);
                return Err(self.error());
            }
            let any_outstanding = core.any_outstanding();
            let any_ring_pending = core.any_ring_pending();
            if !any_outstanding && !any_ring_pending {
                break;
            }
            if Instant::now() >= deadline {
                let msg = format!(
                    "RoCE proxy pause_and_drain timed out (outstanding={any_outstanding}, ring_pending={any_ring_pending})"
                );
                self.status.set_error(msg.clone());
                self.status.failed.store(true, Ordering::Release);
                return Err(msg);
            }
            std::thread::yield_now();
        }
        if self.failed() {
            return Err(format!("RoCE proxy failed during drain: {}", self.error()));
        }
        let err_seq = core.load_ctrl_error();
        if err_seq != 0 {
            let msg = format!("RoCE collective error latched at seq {err_seq} during pause");
            self.status.set_error(msg.clone());
            self.status.failed.store(true, Ordering::Release);
            return Err(msg);
        }
        let observed_seq = core.load_ctrl_seq();
        if observed_seq != core.last_seq {
            let msg = format!(
                "RoCE proxy pause observed unprocessed doorbell seq {observed_seq} (last_seq {})",
                core.last_seq
            );
            self.status.set_error(msg.clone());
            self.status.failed.store(true, Ordering::Release);
            return Err(msg);
        }
        core.paused_for_reset = true;
        Ok(())
    }

    /// Zero host control and flag slices, reset sequence tracking to zero while preserving
    /// connections and CPU ring mailbox state, and restart the proxy worker thread.
    pub fn reset_and_resume(&self) -> Result<(), String> {
        if self.failed() {
            return Err(format!("RoCE proxy already failed: {}", self.error()));
        }
        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| "RoCE proxy mutex poisoned".to_string())?;
            let ProxyRunState::Idle(ref mut core) = *guard else {
                return Err("RoCE proxy must be paused before reset_and_resume".into());
            };
            if !core.started {
                return Err("RoCE proxy has not started".into());
            }
            if !core.paused_for_reset {
                let msg =
                    "RoCE proxy must complete pause_and_drain before reset_and_resume".to_string();
                self.status.set_error(msg.clone());
                self.status.failed.store(true, Ordering::Release);
                return Err(msg);
            }
            if core.any_outstanding() || core.any_ring_pending() {
                let msg = "RoCE proxy reset_and_resume called with undrained RDMA work".to_string();
                self.status.set_error(msg.clone());
                self.status.failed.store(true, Ordering::Release);
                return Err(msg);
            }
            // SAFETY: Every slice lies within the validated live pinned region, the worker
            // thread is stopped, and every rank is globally quiesced before reset.
            unsafe {
                std::ptr::write_bytes(
                    core.region.add(core.ctrl_off as usize),
                    0,
                    core.ctrl_bytes as usize,
                );
                std::ptr::write_bytes(
                    core.region.add(core.flag_off as usize),
                    0,
                    (core.send_off - core.flag_off) as usize,
                );
                if core.pipe_bytes > 0 {
                    std::ptr::write_bytes(
                        core.region.add(core.pipe_flag_off as usize),
                        0,
                        (core.varlen_recv_off - core.pipe_flag_off) as usize,
                    );
                }
                if core.varlen_bytes > 0 {
                    std::ptr::write_bytes(
                        core.region.add(core.varlen_flag_off as usize),
                        0,
                        (core.layout_total_bytes - core.varlen_flag_off) as usize,
                    );
                }
            }
            std::sync::atomic::fence(Ordering::Release);
            core.last_seq = 0;
            core.last_kind = KIND_ONESHOT;
            core.paused_for_reset = false;
            core.status.last_seq.store(0, Ordering::Release);
        }
        self.start().map_err(|err| {
            self.status.failed.store(true, Ordering::Release);
            err
        })
    }

    pub fn failed(&self) -> bool {
        self.status.failed.load(Ordering::Acquire)
    }

    pub fn error(&self) -> String {
        self.status.error_string()
    }

    /// Last collective sequence dispatched by the proxy worker thread (pure CPU atomic; safe to
    /// read concurrently while GPU frames are in flight).
    pub fn last_seq(&self) -> u64 {
        self.status.last_seq.load(Ordering::Acquire)
    }

    pub fn stat(&self, which: i32) -> u64 {
        match which {
            0 => self.status.ops_posted.load(Ordering::Relaxed),
            1 => self.status.writes_completed.load(Ordering::Relaxed),
            2 => self.status.last_seq.load(Ordering::Relaxed),
            3 => self.status.ring_forwarded.load(Ordering::Relaxed),
            4 => self.ring_peer_count.load(Ordering::Relaxed),
            5 => self.status.relay_forwarded.load(Ordering::Relaxed),
            6 => self.status.relay_enabled.load(Ordering::Relaxed),
            _ => 0,
        }
    }

    pub fn hca_stat(&self, hca: usize, which: i32) -> u64 {
        if hca >= self.n_hca {
            return u64::MAX;
        }
        match which {
            0 => self.status.hca_writes_completed[hca].load(Ordering::Relaxed),
            1 => self.status.hca_bytes_posted[hca].load(Ordering::Relaxed),
            _ => 0,
        }
    }

    pub fn world(&self) -> usize {
        self.world
    }

    pub fn rank(&self) -> usize {
        self.rank
    }
}

impl<B: VerbsBackend> Drop for RoceProxy<B> {
    fn drop(&mut self) {
        self.stop();
    }
}
