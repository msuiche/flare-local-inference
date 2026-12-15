/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct-I/O storage backend for `AsyncTransfer`: Linux `io_uring` with registered files,
//! and a cross-platform `pread` fallback for non-Linux hosts and unit tests.

use std::{
    fs::File,
    io,
    time::{Duration, Instant},
};

use super::scheduler::OpId;

/// Result of one completed asynchronous read operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoCompletion {
    pub op_id: OpId,
    pub ok: bool,
}

/// Non-blocking direct-I/O reader driving storage transfers into pinned host memory.
pub trait IoBackend: Send {
    /// Bind the backend to the dedicated worker thread before any reads are submitted.
    ///
    /// On Linux this recreates the `io_uring` instance on the worker thread with single-issuer
    /// deferred task-work flags (`IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN`) so
    /// completions avoid inter-processor interrupts.
    fn bind_worker_thread(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// Optionally register fixed host buffer regions (e.g. pinned bounce and host pools) so
    /// direct-I/O reads avoid per-read kernel page-pinning (`pin_user_pages`).
    ///
    /// Callers must pass regions in descending priority order (highest-priority staging region
    /// first, e.g. the bounce pool before `host_pool`), because capacity-capped registration and
    /// `RLIMIT_MEMLOCK` fallback retain leading regions first and route remaining destinations
    /// through ordinary `Read` SQEs.
    ///
    /// # Safety
    /// Every `(ptr, len)` slice must remain mapped and live until this backend is dropped.
    unsafe fn register_buffers(&mut self, _regions: &[(*mut u8, usize)]) -> io::Result<()> {
        Ok(())
    }

    /// Enqueue one aligned read of `nbytes` bytes from `file_index` at `file_offset` into `dst`.
    ///
    /// # Safety
    /// `dst` must point to at least `nbytes` writable, aligned bytes that remain live and
    /// unaliased until a matching [`IoCompletion`] is harvested or [`Self::cancel_and_drain`]
    /// returns `true`.
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()>;

    /// Flush any locally staged submission entries to the kernel without blocking.
    fn flush(&mut self) -> io::Result<()>;

    /// Number of staged submission entries not yet accepted by the kernel.
    fn pending_submissions(&self) -> usize {
        0
    }

    /// Harvest all currently completed I/O operations without blocking.
    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()>;

    /// Number of submitted reads whose completion has not yet been harvested.
    fn in_flight(&self) -> usize;

    /// Cancel and drain all in-flight reads within `timeout`, appending every harvested
    /// completion to `out`. Returns `true` iff `in_flight() == 0`.
    fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool;

    /// Test-only helper reporting whether `[ptr..ptr + len)` is covered by a registered fixed
    /// buffer on this backend.
    #[cfg(all(test, target_os = "linux"))]
    fn is_buffer_registered(&self, _ptr: *mut u8, _len: usize) -> bool {
        false
    }
}

#[cfg(target_os = "linux")]
pub mod linux_uring {
    use super::*;
    use io_uring::{IoUring, opcode, types};
    use std::{collections::HashMap, os::fd::AsRawFd};

    const RING_ENTRIES: u32 = 128;
    /// Maximum size of a single `IORING_REGISTER_BUFFERS` iovec (`SZ_1G` kernel limit).
    const FIXED_BUF_CHUNK_BYTES: usize = 1 << 30;
    /// Maximum total bytes registered via `IORING_REGISTER_BUFFERS` per worker ring.
    ///
    /// Registering multi-GiB THP-backed (`MADV_HUGEPAGE`) pinned host pools via
    /// `IORING_REGISTER_BUFFERS` triggers quadratic compound-page accounting inside
    /// `io_buffer_account_pin` / `headpage_already_acct` on unprivileged Linux hosts
    /// (for example Ubuntu 24.04 LTS 6.8, observed as a 500+ s/rank startup stall on a
    /// 190 GiB host pool) and adds additional `user->locked_vm` (`RLIMIT_MEMLOCK`)
    /// accounting on pages already pinned in `nvidia.ko` by `cuMemHostRegister_v2`.
    ///
    /// Capping cumulative fixed-buffer registration at 1 GiB unconditionally keeps the
    /// `<= 512 MiB` bounce pool (and any `<= 512 MiB` host pool) on `ReadFixed` while
    /// routing larger `host_pool` mappings through ordinary `io_uring` `opcode::Read`
    /// SQEs, matching `selene/src/disk.rs`'s unregistered `Read` path into `map_host`
    /// slabs without relying on a kernel-version heuristic.
    pub(super) const MAX_FIXED_BUF_TOTAL_BYTES: usize = 1 << 30;
    const IORING_ENTER_GETEVENTS: u32 = 1;

    pub(super) fn select_fixed_buffer_regions(
        regions: &[(*mut u8, usize)],
        max_total_bytes: usize,
    ) -> Vec<(*mut u8, usize)> {
        let mut selected = Vec::with_capacity(regions.len());
        let mut total = 0usize;
        for &(ptr, len) in regions {
            if ptr.is_null() || len == 0 || (ptr as usize).checked_add(len).is_none() {
                continue;
            }
            let Some(next_total) = total.checked_add(len) else {
                continue;
            };
            if next_total > max_total_bytes {
                continue;
            }
            total = next_total;
            selected.push((ptr, len));
            if selected.len() >= (u16::MAX as usize) {
                break;
            }
        }
        selected
    }

    /// Linux `io_uring` direct-I/O reader with registered fixed file descriptors and fixed buffers.
    pub struct IoUringBackend {
        ring: IoUring,
        _files: Vec<File>,
        registered_files: bool,
        raw_fds: Vec<i32>,
        fixed_bufs: Vec<(usize, usize)>,
        fixed_buf_total_cap: Option<usize>,
        expected: HashMap<OpId, u64>,
        queued_sqes: usize,
        empty_polls: u32,
    }

    // SAFETY: One worker thread exclusively owns `IoUringBackend`, its file handles, and its ring.
    unsafe impl Send for IoUringBackend {}

    impl IoUringBackend {
        /// Construct a new `io_uring` backend from direct-I/O opened files with the default
        /// 1 GiB cumulative fixed-buffer registration cap.
        pub fn new(files: Vec<File>) -> io::Result<Self> {
            Self::new_with_fixed_buf_cap(files, Some(MAX_FIXED_BUF_TOTAL_BYTES))
        }

        pub(crate) fn new_with_fixed_buf_cap(
            files: Vec<File>,
            fixed_buf_total_cap: Option<usize>,
        ) -> io::Result<Self> {
            let ring = IoUring::new(RING_ENTRIES)?;
            let raw_fds: Vec<i32> = files.iter().map(AsRawFd::as_raw_fd).collect();
            let registered_files = if raw_fds.is_empty() {
                false
            } else {
                ring.submitter().register_files(&raw_fds).is_ok()
            };
            Ok(Self {
                ring,
                _files: files,
                registered_files,
                raw_fds,
                fixed_bufs: Vec::new(),
                fixed_buf_total_cap,
                expected: HashMap::new(),
                queued_sqes: 0,
                empty_polls: 0,
            })
        }

        fn build_worker_ring() -> Option<IoUring> {
            // Prefer single-issuer deferred taskrun (Linux >= 6.1) to eliminate NVMe completion
            // IPIs on busy worker threads; fall back gracefully on older kernels.
            if let Ok(ring) = IoUring::builder()
                .setup_single_issuer()
                .setup_defer_taskrun()
                .setup_taskrun_flag()
                .setup_no_sqarray()
                .build(RING_ENTRIES)
            {
                return Some(ring);
            }
            if let Ok(ring) = IoUring::builder()
                .setup_single_issuer()
                .setup_defer_taskrun()
                .setup_taskrun_flag()
                .build(RING_ENTRIES)
            {
                return Some(ring);
            }
            if let Ok(ring) = IoUring::builder()
                .setup_single_issuer()
                .setup_coop_taskrun()
                .setup_taskrun_flag()
                .build(RING_ENTRIES)
            {
                return Some(ring);
            }
            None
        }

        #[inline]
        fn find_fixed_buf(&self, dst: *mut u8, nbytes: usize) -> Option<u16> {
            let start = dst as usize;
            let end = start.checked_add(nbytes)?;
            for (idx, &(b_start, b_end)) in self.fixed_bufs.iter().enumerate() {
                if start >= b_start && end <= b_end {
                    return u16::try_from(idx).ok();
                }
            }
            None
        }

        fn push_read_sqe(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u32,
        ) -> io::Result<()> {
            let fixed_buf = self.find_fixed_buf(dst, nbytes as usize);
            let entry = match (self.registered_files, fixed_buf) {
                (true, Some(buf_index)) => {
                    opcode::ReadFixed::new(types::Fixed(file_index), dst, nbytes, buf_index)
                        .offset(file_offset)
                        .build()
                        .user_data(op_id)
                }
                (true, None) => opcode::Read::new(types::Fixed(file_index), dst, nbytes)
                    .offset(file_offset)
                    .build()
                    .user_data(op_id),
                (false, Some(buf_index)) => {
                    let fd = *self
                        .raw_fds
                        .get(file_index as usize)
                        .ok_or(io::ErrorKind::InvalidInput)?;
                    opcode::ReadFixed::new(types::Fd(fd), dst, nbytes, buf_index)
                        .offset(file_offset)
                        .build()
                        .user_data(op_id)
                }
                (false, None) => {
                    let fd = *self
                        .raw_fds
                        .get(file_index as usize)
                        .ok_or(io::ErrorKind::InvalidInput)?;
                    opcode::Read::new(types::Fd(fd), dst, nbytes)
                        .offset(file_offset)
                        .build()
                        .user_data(op_id)
                }
            };
            // Flush once if the submission queue is momentarily full.
            if self.ring.submission().is_full() {
                self.flush()?;
            }
            // SAFETY: Caller guarantees `dst..dst+nbytes` stays live until completion or drain.
            unsafe {
                self.ring
                    .submission()
                    .push(&entry)
                    .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "io_uring SQ full"))?;
            }
            self.queued_sqes += 1;
            Ok(())
        }

        #[cfg(test)]
        pub(super) fn insert_synthetic_inflight_for_test(&mut self, op_id: OpId, nbytes: u64) {
            self.expected.insert(op_id, nbytes);
        }

        #[cfg(test)]
        pub(super) fn has_fixed_buf(&self, dst: *mut u8, nbytes: usize) -> bool {
            self.find_fixed_buf(dst, nbytes).is_some()
        }

        #[cfg(test)]
        pub(super) fn fixed_buf_total_cap(&self) -> Option<usize> {
            self.fixed_buf_total_cap
        }
    }

    const MAX_EINTR_RETRIES: usize = 16;

    pub(super) fn flush_queued_sqes(
        queued_sqes: &mut usize,
        mut submit: impl FnMut() -> io::Result<usize>,
    ) -> io::Result<()> {
        let mut eintr_retries = 0usize;
        while *queued_sqes > 0 {
            match submit() {
                Ok(0) => break,
                Ok(submitted) => {
                    *queued_sqes = queued_sqes.saturating_sub(submitted);
                    eintr_retries = 0;
                }
                Err(err) if err.raw_os_error() == Some(libc::EINTR) => {
                    eintr_retries += 1;
                    if eintr_retries >= MAX_EINTR_RETRIES {
                        return Err(err);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    impl IoBackend for IoUringBackend {
        fn bind_worker_thread(&mut self) -> io::Result<()> {
            if !self.expected.is_empty() {
                return Ok(());
            }
            if let Some(ring) = Self::build_worker_ring() {
                let registered_files = if self.raw_fds.is_empty() {
                    false
                } else {
                    ring.submitter().register_files(&self.raw_fds).is_ok()
                };
                self.ring = ring;
                self.registered_files = registered_files;
                self.fixed_bufs.clear();
            }
            Ok(())
        }

        unsafe fn register_buffers(&mut self, regions: &[(*mut u8, usize)]) -> io::Result<()> {
            let selected: Vec<(*mut u8, usize)> = match self.fixed_buf_total_cap {
                Some(cap) => select_fixed_buffer_regions(regions, cap),
                None => regions
                    .iter()
                    .copied()
                    .filter(|&(ptr, len)| {
                        !ptr.is_null() && len > 0 && (ptr as usize).checked_add(len).is_some()
                    })
                    .collect(),
            };

            let mut iovecs: Vec<libc::iovec> = Vec::new();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            let mut first_region_end = 0usize;

            for (region_idx, &(ptr, len)) in selected.iter().enumerate() {
                let mut offset = 0usize;
                while offset < len && iovecs.len() < (u16::MAX as usize) {
                    let chunk = (len - offset).min(FIXED_BUF_CHUNK_BYTES);
                    let base = (ptr as usize).wrapping_add(offset);
                    iovecs.push(libc::iovec {
                        iov_base: (base as *mut u8).cast(),
                        iov_len: chunk,
                    });
                    spans.push((base, base.saturating_add(chunk)));
                    offset += chunk;
                }
                if region_idx == 0 {
                    first_region_end = iovecs.len();
                }
            }
            if iovecs.is_empty() {
                return Ok(());
            }
            // Best-effort fixed-buffer registration: if RLIMIT_MEMLOCK or a later region fails,
            // retry the highest-priority leading region (bounce pool) alone and fall back cleanly
            // to ordinary `io_uring` `Read` SQEs for any unregistered destination.
            match unsafe { self.ring.submitter().register_buffers(&iovecs) } {
                Ok(()) => {
                    self.fixed_bufs = spans;
                    Ok(())
                }
                Err(_) => {
                    if first_region_end > 0
                        && first_region_end < iovecs.len()
                        && unsafe {
                            self.ring
                                .submitter()
                                .register_buffers(&iovecs[..first_region_end])
                        }
                        .is_ok()
                    {
                        self.fixed_bufs = spans[..first_region_end].to_vec();
                    }
                    Ok(())
                }
            }
        }

        unsafe fn submit_read(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u64,
        ) -> io::Result<()> {
            if (file_index as usize) >= self.raw_fds.len() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            let len_u32 = u32::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
            self.push_read_sqe(op_id, file_index, file_offset, dst, len_u32)?;
            self.expected.insert(op_id, nbytes);
            Ok(())
        }

        fn flush(&mut self) -> io::Result<()> {
            let ring = &mut self.ring;
            flush_queued_sqes(&mut self.queued_sqes, || ring.submit())
        }

        fn pending_submissions(&self) -> usize {
            self.queued_sqes
        }

        fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
            // Under DEFER_TASKRUN / COOP_TASKRUN+TASKRUN_FLAG, checking `taskrun()` is a single
            // userspace load on the shared SQ flags; only enter the kernel when work is pending
            // and no staged SQEs await explicit `flush()` (so `pending_submissions()` stays exact).
            if self.queued_sqes == 0 && !self.expected.is_empty() {
                let needs_enter = {
                    let sq = self.ring.submission();
                    sq.taskrun() || sq.cq_overflow()
                };
                if needs_enter {
                    self.empty_polls = 0;
                    for _ in 0..MAX_EINTR_RETRIES {
                        match self.ring.submit() {
                            Ok(_) => break,
                            Err(err) if err.raw_os_error() == Some(libc::EINTR) => continue,
                            Err(_) => break,
                        }
                    }
                } else {
                    self.empty_polls = self.empty_polls.wrapping_add(1);
                    if (self.empty_polls & 0x3fff) == 0 {
                        // SAFETY: `enter(0, 0, IORING_ENTER_GETEVENTS, None)` passes no pointer
                        // arguments and safely drains any deferred task work without blocking.
                        let _ = unsafe {
                            self.ring.submitter().enter::<libc::sigset_t>(
                                0,
                                0,
                                IORING_ENTER_GETEVENTS,
                                None,
                            )
                        };
                    }
                }
            } else {
                self.empty_polls = 0;
            }
            let mut cq = self.ring.completion();
            for cqe in &mut cq {
                self.empty_polls = 0;
                let op_id = cqe.user_data();
                if op_id == 0 {
                    // Internal cancel SQE completion.
                    continue;
                }
                let expected = self.expected.remove(&op_id);
                let result = cqe.result();
                let ok = expected.is_some_and(|want| result >= 0 && (result as u64) == want);
                out.push(IoCompletion { op_id, ok });
            }
            Ok(())
        }

        fn in_flight(&self) -> usize {
            self.expected.len()
        }

        fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
            let _ = self.flush();
            if !self.expected.is_empty() {
                // Request asynchronous cancellation for every pending op.
                let pending_ids: Vec<OpId> = self.expected.keys().copied().collect();
                for op_id in pending_ids {
                    let cancel = opcode::AsyncCancel::new(op_id).build().user_data(0);
                    if self.ring.submission().is_full() {
                        if let Ok(submitted) = self.ring.submit() {
                            self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                        }
                    }
                    // SAFETY: AsyncCancel references no caller buffer.
                    let _ = unsafe { self.ring.submission().push(&cancel) };
                }
                if let Ok(submitted) = self.ring.submit() {
                    self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                }
            }
            let deadline = Instant::now() + timeout;
            while !self.expected.is_empty() {
                let _ = self.poll_completions(out);
                if self.expected.is_empty() {
                    break;
                }
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                if remaining.is_zero() {
                    return false;
                }
                let ts = types::Timespec::from(remaining);
                let args = types::SubmitArgs::new().timespec(&ts);
                match self.ring.submitter().submit_with_args(1, &args) {
                    Ok(submitted) => {
                        self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                    }
                    Err(err) if err.raw_os_error() == Some(libc::ETIME) => {
                        let _ = self.poll_completions(out);
                        return self.expected.is_empty();
                    }
                    Err(err) if err.raw_os_error() == Some(libc::EINTR) => continue,
                    Err(_) => {
                        if let Ok(submitted) = self.ring.submit() {
                            self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
                        }
                        let _ = self.poll_completions(out);
                        if self.expected.is_empty() {
                            break;
                        }
                        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                            return false;
                        };
                        std::thread::sleep(Duration::from_millis(1).min(left));
                    }
                }
            }
            true
        }

        #[cfg(test)]
        fn is_buffer_registered(&self, ptr: *mut u8, len: usize) -> bool {
            self.has_fixed_buf(ptr, len)
        }
    }
}

/// Synchronous `pread`-backed fallback for non-Linux targets and non-`O_DIRECT` unit tests.
pub struct PreadBackend {
    files: Vec<File>,
    completed: Vec<IoCompletion>,
}

impl PreadBackend {
    pub fn new(files: Vec<File>) -> Self {
        Self {
            files,
            completed: Vec::new(),
        }
    }
}

impl IoBackend for PreadBackend {
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()> {
        let file = self
            .files
            .get(file_index as usize)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let len = usize::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
        let mut done = 0usize;
        let mut ok = true;
        while done < len {
            // SAFETY: Caller guarantees `dst..dst+len` is writable for the read duration.
            match unsafe {
                crate::os::read_at_raw(file, dst.add(done), len - done, file_offset + done as u64)
            } {
                Ok(0) => {
                    ok = false;
                    break;
                }
                Ok(n) => done += n,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        self.completed.push(IoCompletion { op_id, ok });
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
        out.append(&mut self.completed);
        Ok(())
    }

    fn in_flight(&self) -> usize {
        self.completed.len()
    }

    fn cancel_and_drain(&mut self, _timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
        out.append(&mut self.completed);
        true
    }
}

/// Construct the platform [`IoBackend`] from already-opened direct-I/O file handles.
pub fn from_direct_files(files: Vec<File>) -> io::Result<Box<dyn IoBackend>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_uring::IoUringBackend::new(files)?))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(Box::new(PreadBackend::new(files)))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{
        IoBackend, IoCompletion,
        linux_uring::{self, IoUringBackend},
    };
    use std::{
        fs::File,
        os::fd::FromRawFd,
        time::{Duration, Instant},
    };

    #[test]
    fn uring_cancel_and_drain_bounds_wait_with_timespec() {
        let mut pipe_fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(pipe_fds.as_mut_ptr()) }, 0);
        let read_end = unsafe { File::from_raw_fd(pipe_fds[0]) };
        let write_end = unsafe { File::from_raw_fd(pipe_fds[1]) };

        let mut pipe_backend = IoUringBackend::new(vec![read_end]).expect("create pipe io_uring");
        let mut buf = [0u8; 64];
        unsafe {
            pipe_backend
                .submit_read(7, 0, 0, buf.as_mut_ptr(), 64)
                .expect("submit pipe read");
        }
        assert_eq!(pipe_backend.pending_submissions(), 1);
        pipe_backend.flush().expect("flush pipe read");
        assert_eq!(pipe_backend.pending_submissions(), 0);
        let mut out: Vec<IoCompletion> = Vec::new();
        let start = Instant::now();
        // Cancelable pipe read must drain promptly and return true.
        assert!(pipe_backend.cancel_and_drain(Duration::from_secs(1), &mut out));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(pipe_backend.in_flight(), 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].op_id, 7);
        assert!(!out[0].ok);
        drop(write_end);

        // Verify timeout expiry via submit_with_args + Timespec when an expected op never
        // completes (AsyncCancel emits -ENOENT with user_data 0, then wait hits ETIME).
        let mut uncompletable_fds = [0i32; 2];
        assert_eq!(unsafe { libc::pipe(uncompletable_fds.as_mut_ptr()) }, 0);
        let r2 = unsafe { File::from_raw_fd(uncompletable_fds[0]) };
        let w2 = unsafe { File::from_raw_fd(uncompletable_fds[1]) };
        let mut stuck = IoUringBackend::new(vec![r2]).expect("create second io_uring");
        stuck.insert_synthetic_inflight_for_test(99, 64);
        out.clear();
        let timeout = Duration::from_millis(50);
        let t0 = Instant::now();
        let drained = stuck.cancel_and_drain(timeout, &mut out);
        let elapsed = t0.elapsed();
        assert!(
            !drained,
            "uncompleted op must return false on drain timeout"
        );
        assert!(
            elapsed >= Duration::from_millis(35) && elapsed < Duration::from_secs(1),
            "cancel_and_drain elapsed {:?} outside bounded timeout window",
            elapsed
        );
        assert_eq!(stuck.in_flight(), 1);
        drop(w2);
    }

    #[test]
    fn flush_queued_sqes_retries_eintr_handles_partial_submit_and_preserves_unsubmitted_count() {
        use super::linux_uring::flush_queued_sqes;
        use std::collections::VecDeque;

        // EINTR retries and partial submissions drain all queued SQEs cleanly.
        let mut queued = 3usize;
        let mut responses = VecDeque::from([
            Err(std::io::Error::from_raw_os_error(libc::EINTR)),
            Ok(1),
            Err(std::io::Error::from_raw_os_error(libc::EINTR)),
            Ok(2),
        ]);
        flush_queued_sqes(&mut queued, || responses.pop_front().unwrap()).expect("flush succeeds");
        assert_eq!(queued, 0);
        assert!(responses.is_empty());

        // Returning Ok(0) stops the inner loop without spinning while retaining queued > 0
        // so the worker retries flushing on the next iteration.
        let mut queued = 2usize;
        let mut calls = 0usize;
        flush_queued_sqes(&mut queued, || {
            calls += 1;
            Ok(0)
        })
        .expect("Ok(0) returns cleanly");
        assert_eq!(calls, 1);
        assert_eq!(queued, 2);

        // Non-EINTR errors propagate immediately while keeping unsubmitted SQEs accounted for.
        let mut queued = 2usize;
        let mut responses =
            VecDeque::from([Ok(1), Err(std::io::Error::from_raw_os_error(libc::EBUSY))]);
        let err = flush_queued_sqes(&mut queued, || responses.pop_front().unwrap())
            .expect_err("EBUSY propagates");
        assert_eq!(err.raw_os_error(), Some(libc::EBUSY));
        assert_eq!(queued, 1);

        // Consecutive EINTR retries are bounded so the worker loop still polls shutdown state.
        let mut queued = 2usize;
        let mut eintr_calls = 0usize;
        let err = flush_queued_sqes(&mut queued, || {
            eintr_calls += 1;
            Err(std::io::Error::from_raw_os_error(libc::EINTR))
        })
        .expect_err("bounded EINTR retry returns EINTR");
        assert_eq!(err.raw_os_error(), Some(libc::EINTR));
        assert_eq!(eintr_calls, 16);
        assert_eq!(queued, 2);
    }

    #[test]
    fn io_uring_bind_worker_thread_and_register_buffers_read_fixed() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "flare-uring-defer-taskrun-test-{}.bin",
            std::process::id()
        ));
        let payload: Vec<u8> = (0..8192u32)
            .map(|i| (i.wrapping_mul(37).wrapping_add(11) & 0xff) as u8)
            .collect();
        {
            let mut f = File::create(&path).expect("create test file");
            f.write_all(&payload).expect("write test payload");
            f.sync_all().expect("sync test file");
        }
        let f = File::open(&path).expect("open test file");
        let mut backend = IoUringBackend::new(vec![f]).expect("create io_uring backend");
        let handle = std::thread::spawn(move || {
            backend
                .bind_worker_thread()
                .expect("bind worker thread ring");
            let mut buf = vec![0u8; 8192];
            unsafe {
                backend
                    .register_buffers(&[(buf.as_mut_ptr(), buf.len())])
                    .expect("register fixed buffer");
                backend
                    .submit_read(42, 0, 0, buf.as_mut_ptr(), 4096)
                    .expect("submit first read");
                backend
                    .submit_read(43, 0, 4096, buf.as_mut_ptr().add(4096), 4096)
                    .expect("submit second read");
            }
            backend.flush().expect("flush reads");
            let mut done: Vec<IoCompletion> = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(5);
            while done.len() < 2 && Instant::now() < deadline {
                backend
                    .poll_completions(&mut done)
                    .expect("poll completions");
                if done.len() < 2 {
                    std::thread::yield_now();
                }
            }
            (done, buf)
        });
        let (done, buf) = handle.join().expect("worker thread join");
        let _ = std::fs::remove_file(&path);
        assert_eq!(done.len(), 2);
        assert!(done.iter().all(|c| c.ok));
        assert_eq!(buf, payload);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn io_uring_rebind_across_worker_threads_re_registers_buffers_and_reads() {
        use std::io::Write;
        use std::time::{Duration, Instant};

        let path = std::env::temp_dir().join(format!(
            "flare_io_uring_rebind_test_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let payload: Vec<u8> = (0..8192usize)
            .map(|i| (i.wrapping_mul(53).wrapping_add(7) & 0xff) as u8)
            .collect();
        {
            let mut f = File::create(&path).expect("create test file");
            f.write_all(&payload).expect("write test payload");
            f.sync_all().expect("sync test file");
        }
        let f = File::open(&path).expect("open test file");
        let backend = IoUringBackend::new(vec![f]).expect("create io_uring backend");

        let run_on_thread = |mut backend: IoUringBackend, op_base: u64| {
            std::thread::spawn(move || {
                backend
                    .bind_worker_thread()
                    .expect("bind worker thread ring");
                let mut buf = vec![0u8; 8192];
                unsafe {
                    backend
                        .register_buffers(&[(buf.as_mut_ptr(), buf.len())])
                        .expect("register fixed buffer on bound worker thread");
                    backend
                        .submit_read(op_base, 0, 0, buf.as_mut_ptr(), 4096)
                        .expect("submit first read");
                    backend
                        .submit_read(op_base + 1, 0, 4096, buf.as_mut_ptr().add(4096), 4096)
                        .expect("submit second read");
                }
                backend.flush().expect("flush reads");
                let mut done: Vec<IoCompletion> = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(5);
                while done.len() < 2 && Instant::now() < deadline {
                    backend
                        .poll_completions(&mut done)
                        .expect("poll completions");
                    if done.len() < 2 {
                        std::thread::yield_now();
                    }
                }
                (backend, done, buf)
            })
            .join()
            .expect("worker thread join")
        };

        // Thread 1 binds a SINGLE_ISSUER | DEFER_TASKRUN ring, registers fixed buffers, and reads.
        let (backend, done1, buf1) = run_on_thread(backend, 100);
        assert_eq!(done1.len(), 2);
        assert!(done1.iter().all(|c| c.ok));
        assert_eq!(buf1, payload);

        // Thread 2 simulates AsyncTransferRuntime::pause() -> start(): must rebuild the ring and
        // re-register fixed buffers instead of hitting -EEXIST on Thread 1's SINGLE_ISSUER ring.
        let (_backend, done2, buf2) = run_on_thread(backend, 200);
        let _ = std::fs::remove_file(&path);
        assert_eq!(done2.len(), 2);
        assert!(done2.iter().all(|c| c.ok));
        assert_eq!(buf2, payload);
    }

    #[test]
    fn io_uring_select_fixed_buffer_regions_caps_oversized_host_pools() {
        let cap = linux_uring::MAX_FIXED_BUF_TOTAL_BYTES;
        let p_bounce = 0x1000usize as *mut u8;
        let p_host = 0x2000usize as *mut u8;
        let half = cap / 2;

        // Typical RAM-offload setup: 512 MiB bounce pool + 190 GiB host pool -> bounce pool only.
        let got = linux_uring::select_fixed_buffer_regions(
            &[(p_bounce, half), (p_host, 190usize << 30)],
            cap,
        );
        assert_eq!(got, vec![(p_bounce, half)]);

        // Exact cap fits, cap + 1 is skipped.
        assert_eq!(
            linux_uring::select_fixed_buffer_regions(&[(p_bounce, cap)], cap),
            vec![(p_bounce, cap)]
        );
        assert!(linux_uring::select_fixed_buffer_regions(&[(p_host, cap + 1)], cap).is_empty());

        // Cumulative total cap: 512 MiB + 512 MiB fits; 512 MiB + 768 MiB keeps only first.
        assert_eq!(
            linux_uring::select_fixed_buffer_regions(&[(p_bounce, half), (p_host, half)], cap),
            vec![(p_bounce, half), (p_host, half)]
        );
        assert_eq!(
            linux_uring::select_fixed_buffer_regions(
                &[(p_bounce, half), (p_host, half + (256usize << 20))],
                cap,
            ),
            vec![(p_bounce, half)]
        );

        // Null, zero-length, usize::MAX, and pointer-wraparound inputs are ignored safely.
        assert_eq!(
            linux_uring::select_fixed_buffer_regions(
                &[
                    (std::ptr::null_mut(), half),
                    (p_bounce, 0),
                    (p_host, usize::MAX),
                    (usize::MAX as *mut u8, 4096),
                    (p_bounce, 4096),
                ],
                cap,
            ),
            vec![(p_bounce, 4096)]
        );
        // Default backend construction applies the 1 GiB cap unconditionally.
        let default_backend = IoUringBackend::new(Vec::new()).expect("create default io_uring");
        assert_eq!(
            default_backend.fixed_buf_total_cap(),
            Some(linux_uring::MAX_FIXED_BUF_TOTAL_BYTES)
        );
    }

    #[test]
    fn io_uring_register_buffers_enforces_cap_and_reads_via_fallback() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "flare-uring-cap-enforcement-{}.bin",
            std::process::id()
        ));
        let payload: Vec<u8> = (0..8192u32)
            .map(|i| (i.wrapping_mul(41).wrapping_add(17) & 0xff) as u8)
            .collect();
        {
            let mut f = File::create(&path).expect("create test file");
            f.write_all(&payload).expect("write test payload");
            f.sync_all().expect("sync test file");
        }

        // Sub-case 1: capped at 4 KiB with two real mapped 4 KiB buffers.
        // Only the leading buffer registers (ReadFixed); the second exceeds the cap despite being
        // validly mapped, proving cap enforcement (not EFAULT retry) excluded it, and reads via
        // ordinary io_uring opcode::Read fallback.
        {
            let f = File::open(&path).expect("open test file for capped case");
            let mut backend = IoUringBackend::new_with_fixed_buf_cap(vec![f], Some(4096))
                .expect("create capped io_uring backend");
            let handle = std::thread::spawn(move || {
                backend
                    .bind_worker_thread()
                    .expect("bind worker thread ring");
                let mut bounce_buf = vec![0u8; 4096];
                let mut host_buf = vec![0u8; 4096];
                unsafe {
                    backend
                        .register_buffers(&[
                            (bounce_buf.as_mut_ptr(), bounce_buf.len()),
                            (host_buf.as_mut_ptr(), host_buf.len()),
                        ])
                        .expect("register first 4 KiB buffer under 4 KiB cap");
                    assert!(backend.has_fixed_buf(bounce_buf.as_mut_ptr(), 4096));
                    assert!(!backend.has_fixed_buf(host_buf.as_mut_ptr(), 4096));
                    backend
                        .submit_read(71, 0, 0, bounce_buf.as_mut_ptr(), 4096)
                        .expect("submit ReadFixed into registered bounce buffer");
                    backend
                        .submit_read(72, 0, 4096, host_buf.as_mut_ptr(), 4096)
                        .expect("submit fallback Read into unregistered host buffer");
                }
                backend.flush().expect("flush capped reads");
                let mut done: Vec<IoCompletion> = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(5);
                while done.len() < 2 && Instant::now() < deadline {
                    backend
                        .poll_completions(&mut done)
                        .expect("poll capped completions");
                    if done.len() < 2 {
                        std::thread::yield_now();
                    }
                }
                (done, bounce_buf, host_buf)
            });
            let (done, bounce_buf, host_buf) = handle.join().expect("capped worker thread join");
            assert_eq!(done.len(), 2);
            assert!(done.iter().all(|c| c.ok));
            assert_eq!(bounce_buf, &payload[..4096]);
            assert_eq!(host_buf, &payload[4096..]);
        }

        // Sub-case 2: uncapped (`None`) with the exact same two real mapped 4 KiB buffers.
        // Both buffers register for ReadFixed and complete byte-exact reads.
        {
            let f = File::open(&path).expect("open test file for uncapped case");
            let mut backend = IoUringBackend::new_with_fixed_buf_cap(vec![f], None)
                .expect("create uncapped io_uring backend");
            let handle = std::thread::spawn(move || {
                backend
                    .bind_worker_thread()
                    .expect("bind worker thread ring");
                let mut bounce_buf = vec![0u8; 4096];
                let mut host_buf = vec![0u8; 4096];
                unsafe {
                    backend
                        .register_buffers(&[
                            (bounce_buf.as_mut_ptr(), bounce_buf.len()),
                            (host_buf.as_mut_ptr(), host_buf.len()),
                        ])
                        .expect("register both 4 KiB buffers when uncapped");
                    assert!(backend.has_fixed_buf(bounce_buf.as_mut_ptr(), 4096));
                    assert!(backend.has_fixed_buf(host_buf.as_mut_ptr(), 4096));
                    backend
                        .submit_read(81, 0, 0, bounce_buf.as_mut_ptr(), 4096)
                        .expect("submit ReadFixed into first buffer");
                    backend
                        .submit_read(82, 0, 4096, host_buf.as_mut_ptr(), 4096)
                        .expect("submit ReadFixed into second buffer");
                }
                backend.flush().expect("flush uncapped reads");
                let mut done: Vec<IoCompletion> = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(5);
                while done.len() < 2 && Instant::now() < deadline {
                    backend
                        .poll_completions(&mut done)
                        .expect("poll uncapped completions");
                    if done.len() < 2 {
                        std::thread::yield_now();
                    }
                }
                (done, bounce_buf, host_buf)
            });
            let (done, bounce_buf, host_buf) = handle.join().expect("uncapped worker thread join");
            assert_eq!(done.len(), 2);
            assert!(done.iter().all(|c| c.ok));
            assert_eq!(bounce_buf, &payload[..4096]);
            assert_eq!(host_buf, &payload[4096..]);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn io_uring_register_buffers_retries_first_region_on_efault() {
        let mut backend = IoUringBackend::new(Vec::new()).expect("create io_uring backend");
        let handle = std::thread::spawn(move || {
            backend
                .bind_worker_thread()
                .expect("bind worker thread ring");
            let mut bounce_buf = vec![0u8; 4096];
            // Small unmapped second region fits under the 1 GiB cap so the combined registration
            // syscall fails with EFAULT and must retry `&iovecs[..first_region_end]`.
            let bad_second = 0x1000usize as *mut u8;
            unsafe {
                backend
                    .register_buffers(&[
                        (bounce_buf.as_mut_ptr(), bounce_buf.len()),
                        (bad_second, 4096),
                    ])
                    .expect("register_buffers must fall back cleanly to first region");
                assert!(backend.has_fixed_buf(bounce_buf.as_mut_ptr(), 4096));
                assert!(!backend.has_fixed_buf(bad_second, 4096));
            }
        });
        handle.join().expect("worker thread join");
    }
}
