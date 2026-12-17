/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Automatic static ELF64 cubin stack-limit sizing for CUDA contexts.
//!
//! An exported core records the exporting context's driver limits (`cuCtxGetLimit`), and a load
//! replays them with `cuCtxSetLimit`. The recorded `CU_LIMIT_STACK_SIZE` is typically the
//! driver's default of 1,024 bytes per thread. Because the CUDA driver backs the per-thread
//! stack across every thread the GPU can hold resident concurrently, a limit far above what any
//! registered kernel uses reserves hundreds of MiB of device memory that the KV cache could use.
//!
//! Before applying `CU_LIMIT_STACK_SIZE`, this module inspects the ELF64 cubins of every module
//! referenced by the core's registered functions plus any embedded GPU codec cubin (`kv_codec_gpu`)
//! when GPU checkpoint compression is enabled (because CUDA Green Contexts share
//! `CU_LIMIT_STACK_SIZE` with the primary context and sibling Green Contexts). For each cubin it parses:
//! - `.nv.info` per-symbol `EIATTR_FRAME_SIZE` (`0x11`), `EIATTR_MIN_STACK_SIZE` (`0x12`), and
//!   `EIATTR_MAX_STACK_SIZE` (`0x23`) records (verified against CUDA 13.2 `cuobjdump --dump-elf`),
//! - per-function `.nv.info.<fn>` `EIATTR_CRS_STACK_SIZE` (`0x1e`) unbounded sentinels and
//!   `EIATTR_EXTERNS` (`0x0f`) unresolved external calls,
//! - `.nv.local.<sym>` NOBITS section sizes,
//! - `SHT_CUDA_CALLGRAPH` subsections (verifying alignment, tracking direct-call edges,
//!   attributing `CG_ICALL` / `CG_ICALL_EDGE` entries to their specific caller symbols, performing
//!   per-root DFS cycle detection so unreachable cyclic or indirect-calling siblings never poison
//!   bounded registered kernels, and failing closed at module scope on unrecognized non-empty
//!   subsections or `CG_PROTO` entries without a `CG_ICALL` subsection), and
//! - `SHT_CUDA_PROTOTYPE` sections (accepted when `.nv.callgraph` includes a `CG_ICALL` subsection
//!   attributing indirect callers — because `nvlink` emits `.nv.prototype` for ordinary device
//!   functions even with zero indirect calls — and failing closed at module scope otherwise).
//!
//! Undefined CUDA `vprintf` calls are excluded from external-call rejection and call-tree
//! accumulation so diagnostic printf calls do not prevent loading existing cores. Caller
//! metadata still contributes to the bound. Reachable uses of this exception suppress lowering
//! below the recorded limit; they do not establish a portable driver bound or require a trap.
//!
//! Frame-only records (`EIATTR_FRAME_SIZE` without `EIATTR_MIN_STACK_SIZE` or
//! `EIATTR_MAX_STACK_SIZE`) are treated as unbounded because a function's own frame excludes
//! callees. Cores that do not record a `CU_LIMIT_STACK_SIZE` entry skip ELF analysis and leave
//! context limits unchanged. Otherwise, when every registered kernel (and GPU codec kernel, if
//! active) has a statically bounded, non-recursive call-tree stack requirement,
//! `CU_LIMIT_STACK_SIZE` is automatically sized uniformly across the primary context and all
//! Green Contexts to:
//!
//! ```text
//! target = align_up(max(32, max_verified_kernel_stack), 32)
//! ```
//!
//! Lowering below the recorded limit reclaims per-thread local-memory reservation; when verified
//! kernels require more than the recorded limit, `CU_LIMIT_STACK_SIZE` is automatically raised
//! within both the `1 MiB` per-thread ceiling and a device-scaled aggregate resident-thread memory
//! budget (`min(available_vram / 8, 2 GiB)` across `SM_COUNT * MAX_THREADS_PER_MULTIPROCESSOR`).
//! Whenever any registered or codec kernel cannot be statically bounded (missing stack record,
//! frame-only record, `0xffff_ffff` unbounded sentinel, direct or transitive `CG_ICALL` /
//! unresolved external call, or reachable recursion cycle), when a module fails static analysis
//! (malformed ELF, unrecognized callgraph subsection, or prototype metadata without `CG_ICALL`
//! attribution), when a codec Green Context partition is requested without supplying the codec
//! cubin, or when the required stack exceeds the per-thread or aggregate raise budget, loading
//! fails closed with an actionable diagnostic naming the rank and offending kernel or module
//! reason.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

/// `CUlimit` id of `CU_LIMIT_STACK_SIZE`.
pub(super) const STACK_LIMIT_ID: usize = 0;

/// Largest per-thread stack size (1 MiB) accepted by automatic stack sizing; larger requirements
/// fail closed instead of reserving excessive per-thread local memory across all resident threads.
pub(super) const MAX_STACK_LIMIT: usize = 1 << 20;

/// Maximum fraction (`1 / AUTO_RAISE_VRAM_DIVISOR`, i.e., 12.5%) of available device memory that
/// an automatic raise above the recorded stack limit may reserve across all resident threads.
const AUTO_RAISE_VRAM_DIVISOR: u64 = 8;

/// Hard aggregate ceiling (2 GiB) on total resident-thread stack reservation when automatically
/// raising `CU_LIMIT_STACK_SIZE` above the core's recorded limit.
const MAX_AUTO_RAISE_AGGREGATE_BYTES: u64 = 2 << 30;

/// Minimum non-zero per-thread stack size (in bytes) chosen by automatic ELF64 stack sizing.
/// Matches the CUDA hardware local-memory/warp-stack 32-byte alignment floor so 0-byte kernels
/// still receive a valid non-zero driver allocation without falling back to the 1 KiB default.
pub(super) const MIN_AUTO_STACK_LIMIT: u64 = 32;

/// Alignment granularity (in bytes) for automatic per-thread stack sizing (32-byte hardware
/// local-memory stride).
pub(super) const AUTO_STACK_ALIGNMENT: u64 = 32;

/// Static stack requirement across a set of registered kernels (and optional shared GPU codec).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum StackNeed {
    /// No kernels were registered (or no `CU_LIMIT_STACK_SIZE` entry was recorded) and no shared
    /// GPU codec cubin was analyzed.
    Empty,
    /// Peak analyzed requirement, with any reachable CUDA printf compatibility exception.
    Bounded {
        bytes: u64,
        symbol: String,
        uses_vprintf: bool,
    },
    /// At least one kernel's stack requirement cannot be statically bounded.
    Unbounded(String),
}

/// Outcome of automatic ELF64 cubin stack-limit sizing when a core's stack limit changes from
/// the recorded value (lowered to reclaim local-memory reservation or raised to cover kernels
/// whose verified requirement exceeds the recorded limit).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AutoStackLimit {
    /// New `CU_LIMIT_STACK_SIZE` in bytes per thread (`!= recorded`).
    pub(super) target: usize,
    /// Largest statically verified per-thread stack requirement across all verified kernels.
    pub(super) max_verified: u64,
    /// Kernel symbol achieving `max_verified`.
    pub(super) max_symbol: String,
    /// Original `CU_LIMIT_STACK_SIZE` recorded in the core's context limits.
    pub(super) recorded: usize,
}

/// Device capacity snapshot used to bound automatic stack-limit raises above the core's recorded
/// limit against aggregate per-thread local-memory reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StackMemoryBudget {
    /// Maximum concurrent resident threads on the device
    /// (`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT * CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`).
    pub(super) resident_threads: NonZeroU64,
    /// Currently available device memory in bytes prior to applying the stack limit.
    pub(super) available_vram_bytes: u64,
}

impl StackMemoryBudget {
    /// Construct a validated device stack budget from raw CUDA device attributes and free VRAM.
    pub(super) fn from_device_metrics(
        sm_count: i32,
        max_threads_per_sm: i32,
        available_vram_bytes: u64,
    ) -> Result<Self, String> {
        let sms = u64::try_from(sm_count)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                format!("invalid CUDA multiprocessor count for stack budget: {sm_count}")
            })?;
        let threads_per_sm = u64::try_from(max_threads_per_sm)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                format!(
                    "invalid CUDA max threads per multiprocessor for stack budget: \
                     {max_threads_per_sm}"
                )
            })?;
        let resident_threads = sms
            .checked_mul(threads_per_sm)
            .and_then(NonZeroU64::new)
            .ok_or_else(|| {
                format!(
                    "CUDA resident thread count overflows u64 ({sms} SMs x {threads_per_sm} \
                     threads/SM)"
                )
            })?;
        Ok(Self {
            resident_threads,
            available_vram_bytes,
        })
    }

    /// Maximum aggregate resident-thread stack bytes allowed for an automatic raise above the
    /// core's recorded limit.
    pub(super) fn max_auto_raise_bytes(self) -> u64 {
        (self.available_vram_bytes / AUTO_RAISE_VRAM_DIVISOR).min(MAX_AUTO_RAISE_AGGREGATE_BYTES)
    }
}

/// Describe the rank, target stack bytes, and verified peak kernel attribution for a
/// `CU_LIMIT_STACK_SIZE` context-limit application.
pub(super) fn format_stack_limit_attribution(
    rank: usize,
    target_bytes: usize,
    need: &StackNeed,
    auto: Option<&AutoStackLimit>,
) -> String {
    match (auto, need) {
        (Some(auto), _) => format!(
            "CUDA stack limit {target_bytes} B for rank {rank} \
             (kernel {} requires {} B, recorded {} B)",
            auto.max_symbol, auto.max_verified, auto.recorded
        ),
        (None, StackNeed::Bounded { bytes, symbol, .. }) => format!(
            "CUDA stack limit {target_bytes} B for rank {rank} \
             (kernel {symbol} requires {bytes} B)"
        ),
        (None, _) => format!("CUDA stack limit {target_bytes} B for rank {rank}"),
    }
}

/// Attach rank, target stack bytes, and verified peak kernel attribution to a `cuCtxSetLimit`
/// failure for `CU_LIMIT_STACK_SIZE`.
pub(super) fn format_stack_limit_apply_error(
    rank: usize,
    target_bytes: usize,
    need: &StackNeed,
    auto: Option<&AutoStackLimit>,
    cause: &dyn std::fmt::Display,
) -> String {
    let context = format_stack_limit_attribution(rank, target_bytes, need, auto);
    format!("failed to apply {context}: {cause}")
}

/// The context limits with the stack entry replaced (or prepended) by `bytes`.
pub(super) fn with_stack_limit(limits: &[[usize; 2]], bytes: usize) -> Vec<[usize; 2]> {
    let mut limits: Vec<_> = limits
        .iter()
        .copied()
        .filter(|[id, _]| *id != STACK_LIMIT_ID)
        .collect();
    // Place the stack entry first, matching recorded cores, so it applies before other limits.
    limits.insert(0, [STACK_LIMIT_ID, bytes]);
    limits
}

/// The recorded stack limit, if the core records one.
pub(super) fn recorded_stack_limit(limits: &[[usize; 2]]) -> Option<usize> {
    limits
        .iter()
        .find(|[id, _]| *id == STACK_LIMIT_ID)
        .map(|[_, value]| *value)
}

/// Align a verified stack requirement up to the automatic 32-byte floor/stride.
pub(super) fn align_auto_stack_limit(max_verified: u64) -> Option<usize> {
    let needed = max_verified.max(MIN_AUTO_STACK_LIMIT);
    let aligned = needed.checked_add(AUTO_STACK_ALIGNMENT - 1)? & !(AUTO_STACK_ALIGNMENT - 1);
    usize::try_from(aligned).ok()
}

/// Analyzed per-thread stack bytes and reachable driver printf calls for one kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KernelStackNeed {
    bytes: u64,
    uses_vprintf: bool,
}

/// Stack requirements keyed by symbol; `None` marks a call tree rejected by static analysis.
pub(super) type StackNeeds = HashMap<String, Option<KernelStackNeed>>;

const SHT_SYMTAB: u32 = 2;
const SHT_NOBITS: u32 = 8;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const EIFMT_SVAL: u8 = 4;
// CUDA ELF ABI attribute codes verified against CUDA 13.2 `cuobjdump --dump-elf` on sm_120:
// 0x0f = EIATTR_EXTERNS, 0x11 = EIATTR_FRAME_SIZE, 0x12 = EIATTR_MIN_STACK_SIZE,
// 0x1e = EIATTR_CRS_STACK_SIZE, 0x23 = EIATTR_MAX_STACK_SIZE.
const EIATTR_EXTERNS: u8 = 0x0f;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_CRS_STACK_SIZE: u8 = 0x1e;
const EIATTR_MAX_STACK_SIZE: u8 = 0x23;
const CG_DIRECT_SENTINEL: u32 = 0xffff_ffff;
const CG_PROTO_SENTINEL: u32 = 0xffff_fffe;
const CG_ICALL_SENTINEL: u32 = 0xffff_fffd;
const CG_ICALL_EDGE_SENTINEL: u32 = 0xffff_fffc;
const CG_SUBSECTION_MIN: u32 = 0xffff_fff0;
const UNBOUNDED_SENTINEL: u32 = 0xffff_ffff;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_FUNC: u8 = 2;

struct Section<'a> {
    name: &'a [u8],
    kind: u32,
    link: u32,
    data: &'a [u8],
    size: u64,
}

#[derive(Default, Clone, Copy)]
struct SymbolStack {
    frame: Option<u64>,
    min_stack: Option<u64>,
    max_stack: Option<u64>,
    unbounded: bool,
}

impl SymbolStack {
    fn record_frame(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.frame = Some(self.frame.map_or(v, |prev| prev.max(v)));
        }
    }

    fn record_min(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.min_stack = Some(self.min_stack.map_or(v, |prev| prev.max(v)));
        }
    }

    fn record_max(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.max_stack = Some(self.max_stack.map_or(v, |prev| prev.max(v)));
        }
    }

    /// Own frame size for callee DAG path accumulation (prefers `frame`, falling back to
    /// `max_stack`/`min_stack` only when `frame` is absent).
    fn own_frame(&self) -> Option<u64> {
        if self.unbounded {
            return None;
        }
        self.frame.or(self.max_stack).or(self.min_stack)
    }

    /// Static call-tree bound for an entry symbol. Requires `EIATTR_MIN_STACK_SIZE` or
    /// `EIATTR_MAX_STACK_SIZE` (frame-only records exclude callees and return `None`).
    fn entry_bound(&self) -> Option<u64> {
        if self.unbounded {
            return None;
        }
        let call_tree = match (self.min_stack, self.max_stack) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        Some(self.frame.map_or(call_tree, |f| call_tree.max(f)))
    }
}

fn read<const N: usize>(image: &[u8], offset: usize) -> Result<[u8; N], String> {
    offset
        .checked_add(N)
        .and_then(|end| image.get(offset..end))
        .map(|bytes| bytes.try_into().unwrap())
        .ok_or_else(|| "cubin is truncated".to_owned())
}

fn u16_at(image: &[u8], offset: usize) -> Result<u16, String> {
    read::<2>(image, offset).map(u16::from_le_bytes)
}

fn u32_at(image: &[u8], offset: usize) -> Result<u32, String> {
    read::<4>(image, offset).map(u32::from_le_bytes)
}

fn u64_at(image: &[u8], offset: usize) -> Result<u64, String> {
    read::<8>(image, offset).map(u64::from_le_bytes)
}

fn c_string(table: &[u8], offset: usize) -> Result<&[u8], String> {
    let tail = table
        .get(offset..)
        .ok_or("cubin string offset out of range")?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or("cubin string is unterminated")?;
    Ok(&tail[..end])
}

fn sections(image: &[u8]) -> Result<Vec<Section<'_>>, String> {
    if !image.starts_with(b"\x7fELF") || image.get(4) != Some(&2) || image.get(5) != Some(&1) {
        return Err("module image is not a little-endian ELF64 cubin".into());
    }
    let table =
        usize::try_from(u64_at(image, 0x28)?).map_err(|_| "cubin section table overflows")?;
    let entry = u16_at(image, 0x3a)? as usize;
    let count = u16_at(image, 0x3c)? as usize;
    let names = u16_at(image, 0x3e)? as usize;
    if entry < 64 || names >= count {
        return Err("cubin section table is malformed".into());
    }
    let mut raw = Vec::with_capacity(count);
    for index in 0..count {
        let header = table
            .checked_add(
                index
                    .checked_mul(entry)
                    .ok_or("cubin section table overflows")?,
            )
            .ok_or("cubin section table overflows")?;
        let (name, kind) = (u32_at(image, header)?, u32_at(image, header + 4)?);
        let (offset, size) = (u64_at(image, header + 24)?, u64_at(image, header + 32)?);
        let link = u32_at(image, header + 40)?;
        // NOBITS sections occupy no file bytes; only their size matters.
        let data = if kind == SHT_NOBITS {
            &image[0..0]
        } else {
            let start = usize::try_from(offset).map_err(|_| "cubin section offset overflows")?;
            let end = usize::try_from(offset.checked_add(size).ok_or("cubin section overflows")?)
                .map_err(|_| "cubin section overflows")?;
            image
                .get(start..end)
                .ok_or("cubin section lies outside the image")?
        };
        raw.push((name, kind, link, data, size));
    }
    let strings = raw[names].3;
    raw.into_iter()
        .map(|(name, kind, link, data, size)| {
            Ok(Section {
                name: c_string(strings, name as usize)?,
                kind,
                link,
                data,
                size,
            })
        })
        .collect()
}

fn symbol_entry<'a>(
    symtab: &[u8],
    strtab: &'a [u8],
    index: u32,
) -> Result<(&'a [u8], u8, u16), String> {
    let entry = (index as usize)
        .checked_mul(24)
        .ok_or("cubin symbol index overflows")?;
    let name_off = u32_at(symtab, entry)? as usize;
    let info = *symtab
        .get(entry + 4)
        .ok_or("cubin symbol entry is truncated")?;
    let shndx = u16_at(symtab, entry + 6)?;
    Ok((c_string(strtab, name_off)?, info, shndx))
}

fn symbol_name<'a>(symtab: &[u8], strtab: &'a [u8], index: u32) -> Result<&'a [u8], String> {
    symbol_entry(symtab, strtab, index).map(|(name, _, _)| name)
}

fn symbol_count(symtab: &[u8]) -> Result<usize, String> {
    if !symtab.len().is_multiple_of(24) {
        return Err("cubin symbol table has misaligned length".into());
    }
    Ok(symtab.len() / 24)
}

/// Read the per-thread stack requirement of every function symbol in a cubin.
pub(super) fn kernel_stack_needs(image: &[u8]) -> Result<StackNeeds, String> {
    let sections = sections(image)?;
    let symtab = sections
        .iter()
        .find(|s| s.kind == SHT_SYMTAB)
        .ok_or("cubin has no symbol table")?;
    let sym_count = symbol_count(symtab.data)?;
    let strtab = sections
        .get(symtab.link as usize)
        .ok_or("cubin symbol table has no string table")?
        .data;

    let mut stack: HashMap<u32, SymbolStack> = HashMap::new();
    for info in sections
        .iter()
        .filter(|s| s.kind == SHT_CUDA_INFO && s.name == b".nv.info")
    {
        let data = info.data;
        let mut at = 0usize;
        while at < data.len() {
            let format = data[at];
            let attribute = *data.get(at + 1).ok_or("cubin .nv.info is truncated")?;
            let value = u16_at(data, at + 2)? as usize;
            at = at.checked_add(4).ok_or("cubin .nv.info offset overflows")?;
            if format == EIFMT_SVAL {
                let end = at
                    .checked_add(value)
                    .ok_or("cubin .nv.info record overflows")?;
                let payload = data.get(at..end).ok_or("cubin .nv.info is truncated")?;
                if matches!(
                    attribute,
                    EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE
                ) {
                    if payload.len() != 8 {
                        return Err("cubin stack record has an unexpected size".into());
                    }
                    let symbol = u32_at(payload, 0)?;
                    let bytes = u32_at(payload, 4)?;
                    let entry = stack.entry(symbol).or_default();
                    match attribute {
                        EIATTR_FRAME_SIZE => entry.record_frame(bytes),
                        EIATTR_MIN_STACK_SIZE => entry.record_min(bytes),
                        EIATTR_MAX_STACK_SIZE => entry.record_max(bytes),
                        _ => unreachable!(),
                    }
                }
                at = end;
            } else if !(1..=3).contains(&format) {
                return Err(format!("cubin .nv.info record format {format} is unknown"));
            }
        }
    }

    // Per-function .nv.info.<fn>: detect unbounded CRS stack sentinels and unresolved external
    // calls, except CUDA's fatal `__assertfail` and the `vprintf` compatibility exception.
    let mut unbounded_fns: HashSet<&[u8]> = HashSet::new();
    let mut vprintf_fns: HashSet<&[u8]> = HashSet::new();
    for info in sections
        .iter()
        .filter(|s| s.kind == SHT_CUDA_INFO && s.name.starts_with(b".nv.info."))
    {
        let fn_name = &info.name[b".nv.info.".len()..];
        let data = info.data;
        let mut at = 0usize;
        while at < data.len() {
            let format = data[at];
            let attribute = *data.get(at + 1).ok_or("cubin .nv.info.<fn> is truncated")?;
            let value = u16_at(data, at + 2)? as usize;
            at = at
                .checked_add(4)
                .ok_or("cubin .nv.info.<fn> offset overflows")?;
            if format == EIFMT_SVAL {
                let end = at
                    .checked_add(value)
                    .ok_or("cubin .nv.info.<fn> record overflows")?;
                let payload = data
                    .get(at..end)
                    .ok_or("cubin .nv.info.<fn> is truncated")?;
                if attribute == EIATTR_CRS_STACK_SIZE {
                    if payload.len() != 4 {
                        return Err("cubin CRS stack record has an unexpected size".into());
                    }
                    if u32_at(payload, 0)? == UNBOUNDED_SENTINEL {
                        unbounded_fns.insert(fn_name);
                    }
                } else if attribute == EIATTR_EXTERNS {
                    if payload.len() % 4 != 0 {
                        return Err("cubin EIATTR_EXTERNS payload has misaligned length".into());
                    }
                    for chunk in payload.chunks_exact(4) {
                        let ext_idx = u32_at(chunk, 0)?;
                        let (ext_name, _, ext_shndx) = symbol_entry(symtab.data, strtab, ext_idx)?;
                        if ext_shndx == 0 {
                            if ext_name == b"vprintf" {
                                vprintf_fns.insert(fn_name);
                            } else if ext_name != b"__assertfail" {
                                unbounded_fns.insert(fn_name);
                            }
                        }
                    }
                }
                at = end;
            } else if !(1..=3).contains(&format) {
                return Err(format!(
                    "cubin .nv.info.<fn> record format {format} is unknown"
                ));
            }
        }
    }

    // Call-graph subsections:
    // - `CG_DIRECT` (`0xffff_ffff`): `(caller_sym, callee_sym)` direct call edges.
    // - `CG_PROTO` (`0xffff_fffe`): `(callee_sym, proto_strtab_offset)` address-taken candidate
    //   targets (not callers); safe when `CG_ICALL` is present to attribute actual callers.
    // - `CG_ICALL` (`0xffff_fffd`): `(caller_sym, proto_strtab_offset)` indirect call callers.
    // - `CG_ICALL_EDGE` (`0xffff_fffc`): `(caller_sym, target_sym)` resolved indirect call edges.
    // Indirect calls are attributed to their specific caller symbol (propagating transitively via
    // `dag_max_stack`) rather than poisoning unrelated bounded kernels in the same cubin.
    let mut edges: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut unbounded_syms: HashSet<u32> = HashSet::new();
    let mut saw_icall_subsection = false;
    let mut has_proto_entries = false;
    for graph in sections.iter().filter(|s| s.kind == SHT_CUDA_CALLGRAPH) {
        if graph.data.len() % 8 != 0 {
            return Err("cubin .nv.callgraph section has misaligned length".into());
        }
        let mut subsection: Option<u32> = None;
        for pair in graph.data.chunks_exact(8) {
            let (caller, callee) = (u32_at(pair, 0)?, u32_at(pair, 4)?);
            if caller == 0 {
                if callee < CG_SUBSECTION_MIN {
                    return Err("cubin .nv.callgraph has an invalid subsection header".into());
                }
                if callee == CG_ICALL_SENTINEL {
                    saw_icall_subsection = true;
                }
                subsection = Some(callee);
                continue;
            }
            match subsection {
                // Legacy/synthetic graphs without leading headers default to direct edges when
                // `subsection` is None and callee is a valid symbol index.
                None | Some(CG_DIRECT_SENTINEL) => {
                    if callee >= CG_SUBSECTION_MIN {
                        return Err(format!(
                            "cubin .nv.callgraph has an unexpected sentinel 0x{callee:08x} in direct call subsection"
                        ));
                    }
                    if (caller as usize) >= sym_count || (callee as usize) >= sym_count {
                        return Err("cubin .nv.callgraph symbol index is out of range".into());
                    }
                    let (callee_name, _, callee_shndx) = symbol_entry(symtab.data, strtab, callee)?;
                    if callee_name == b"__assertfail" {
                        continue;
                    }
                    if callee_shndx == 0 && callee_name == b"vprintf" {
                        vprintf_fns.insert(symbol_name(symtab.data, strtab, caller)?);
                        continue;
                    }
                    edges.entry(caller).or_default().push(callee);
                }
                Some(CG_ICALL_SENTINEL | CG_ICALL_EDGE_SENTINEL) => {
                    if (caller as usize) >= sym_count {
                        return Err("cubin .nv.callgraph symbol index is out of range".into());
                    }
                    unbounded_syms.insert(caller);
                }
                Some(CG_PROTO_SENTINEL) => {
                    if (caller as usize) >= sym_count {
                        return Err("cubin .nv.callgraph symbol index is out of range".into());
                    }
                    has_proto_entries = true;
                }
                Some(sub) => {
                    return Err(format!(
                        "cubin .nv.callgraph contains entries in unrecognized subsection 0x{sub:08x}"
                    ));
                }
            }
        }
    }
    if has_proto_entries && !saw_icall_subsection {
        return Err(
            "cubin .nv.callgraph contains CG_PROTO entries without a CG_ICALL subsection".into(),
        );
    }
    // `nvlink` emits `SHT_CUDA_PROTOTYPE` (`.nv.prototype`) for ordinary non-static device
    // functions even when zero indirect calls exist. When `.nv.callgraph` includes the `CG_ICALL`
    // subsection, every indirect caller is attributed per-symbol above; only a `SHT_CUDA_PROTOTYPE`
    // section without `CG_ICALL` attribution fails closed at module scope.
    if sections.iter().any(|s| s.kind == SHT_CUDA_PROTOTYPE) && !saw_icall_subsection {
        return Err(
            "cubin contains SHT_CUDA_PROTOTYPE without a .nv.callgraph CG_ICALL subsection".into(),
        );
    }

    let mut local: HashMap<&[u8], u64> = HashMap::new();
    for section in &sections {
        if let Some(name) = section.name.strip_prefix(b".nv.local.") {
            let entry = local.entry(name).or_default();
            *entry = entry
                .checked_add(section.size)
                .ok_or("cubin local memory size overflows")?;
        }
    }

    let mut needs = StackNeeds::new();
    for (&symbol, rec) in &stack {
        let name = symbol_name(symtab.data, strtab, symbol)?;
        let need = if unbounded_syms.contains(&symbol) || unbounded_fns.contains(name) {
            None
        } else if let Some(entry_bound) = rec.entry_bound() {
            let local_bytes = local.get(name).copied().unwrap_or(0);
            let direct_bound = entry_bound
                .checked_add(local_bytes)
                .ok_or("cubin kernel stack requirement overflows")?;
            if edges.get(&symbol).is_none_or(Vec::is_empty) {
                Some(KernelStackNeed {
                    bytes: direct_bound,
                    uses_vprintf: vprintf_fns.contains(name),
                })
            } else {
                // Verify every reachable direct callee has a bounded frame, no cycle, and no
                // unbounded metadata (CRS sentinel, unresolved externs, or CG_ICALL), accumulating
                // the worst-case DAG path sum as a lower floor on the call-tree stack bound.
                dag_max_stack(
                    symbol,
                    &edges,
                    &stack,
                    &local,
                    &unbounded_fns,
                    &unbounded_syms,
                    &vprintf_fns,
                    symtab.data,
                    strtab,
                )?
                .map(|need| KernelStackNeed {
                    bytes: direct_bound.max(need.bytes),
                    ..need
                })
            }
        } else {
            None
        };
        let key = String::from_utf8_lossy(name).into_owned();
        needs
            .entry(key)
            .and_modify(|existing| {
                *existing = match (*existing, need) {
                    (Some(a), Some(b)) => Some(KernelStackNeed {
                        bytes: a.bytes.max(b.bytes),
                        uses_vprintf: a.uses_vprintf || b.uses_vprintf,
                    }),
                    _ => None,
                };
            })
            .or_insert(need);
    }
    Ok(needs)
}

/// Compute the maximum static stack sum along all direct-call paths starting at `root`, returning
/// `Ok(None)` if any reachable node participates in a recursion cycle, makes an indirect call
/// (`unbounded_syms`), lacks a bounded frame size, or carries unbounded per-function metadata
/// (`EIATTR_CRS_STACK_SIZE = 0xffff_ffff` or unresolved `EIATTR_EXTERNS`).
#[allow(clippy::too_many_arguments)]
fn dag_max_stack(
    root: u32,
    edges: &HashMap<u32, Vec<u32>>,
    stack: &HashMap<u32, SymbolStack>,
    local: &HashMap<&[u8], u64>,
    unbounded_fns: &HashSet<&[u8]>,
    unbounded_syms: &HashSet<u32>,
    vprintf_fns: &HashSet<&[u8]>,
    symtab: &[u8],
    strtab: &[u8],
) -> Result<Option<KernelStackNeed>, String> {
    #[allow(clippy::too_many_arguments)]
    fn visit(
        node: u32,
        edges: &HashMap<u32, Vec<u32>>,
        stack: &HashMap<u32, SymbolStack>,
        local: &HashMap<&[u8], u64>,
        unbounded_fns: &HashSet<&[u8]>,
        unbounded_syms: &HashSet<u32>,
        vprintf_fns: &HashSet<&[u8]>,
        symtab: &[u8],
        strtab: &[u8],
        visiting: &mut HashSet<u32>,
        memo: &mut HashMap<u32, Option<KernelStackNeed>>,
    ) -> Result<Option<KernelStackNeed>, String> {
        if visiting.contains(&node) {
            return Ok(None);
        }
        if let Some(&cached) = memo.get(&node) {
            return Ok(cached);
        }
        if unbounded_syms.contains(&node) {
            memo.insert(node, None);
            return Ok(None);
        }
        let Some(own_frame) = stack.get(&node).and_then(SymbolStack::own_frame) else {
            memo.insert(node, None);
            return Ok(None);
        };
        let name = symbol_name(symtab, strtab, node)?;
        if unbounded_fns.contains(name) {
            memo.insert(node, None);
            return Ok(None);
        }
        let own = own_frame
            .checked_add(local.get(name).copied().unwrap_or(0))
            .ok_or("cubin kernel stack requirement overflows")?;
        visiting.insert(node);
        let mut max_child = 0u64;
        let mut uses_vprintf = vprintf_fns.contains(name);
        if let Some(callees) = edges.get(&node) {
            for &callee in callees {
                let Some(child) = visit(
                    callee,
                    edges,
                    stack,
                    local,
                    unbounded_fns,
                    unbounded_syms,
                    vprintf_fns,
                    symtab,
                    strtab,
                    visiting,
                    memo,
                )?
                else {
                    visiting.remove(&node);
                    memo.insert(node, None);
                    return Ok(None);
                };
                max_child = max_child.max(child.bytes);
                uses_vprintf |= child.uses_vprintf;
            }
        }
        visiting.remove(&node);
        let total = own
            .checked_add(max_child)
            .ok_or("cubin call-tree stack requirement overflows")?;
        let need = KernelStackNeed {
            bytes: total,
            uses_vprintf,
        };
        memo.insert(node, Some(need));
        Ok(Some(need))
    }

    let mut visiting = HashSet::new();
    let mut memo = HashMap::new();
    visit(
        root,
        edges,
        stack,
        local,
        unbounded_fns,
        unbounded_syms,
        vprintf_fns,
        symtab,
        strtab,
        &mut visiting,
        &mut memo,
    )
}

/// Return the names of all defined global or weak function symbols
/// (`STB_GLOBAL | STB_WEAK` + `STT_FUNC`, `shndx != 0`) in a cubin, used to verify auxiliary
/// modules (such as `kv_codec_gpu`) whose entry kernels are loaded dynamically rather than
/// listed in `core.functions`.
pub(super) fn global_kernel_symbols(image: &[u8]) -> Result<Vec<String>, String> {
    let sections = sections(image)?;
    let symtab = sections
        .iter()
        .find(|s| s.kind == SHT_SYMTAB)
        .ok_or("cubin has no symbol table")?;
    let count = symbol_count(symtab.data)?;
    let strtab = sections
        .get(symtab.link as usize)
        .ok_or("cubin symbol table has no string table")?
        .data;
    let mut symbols = Vec::new();
    for idx in 1..count {
        let (name, info, shndx) = symbol_entry(symtab.data, strtab, idx as u32)?;
        let bind = info >> 4;
        let kind = info & 0x0f;
        if matches!(bind, STB_GLOBAL | STB_WEAK)
            && kind == STT_FUNC
            && shndx != 0
            && !name.is_empty()
        {
            symbols.push(String::from_utf8_lossy(name).into_owned());
        }
    }
    Ok(symbols)
}

/// The largest stack requirement among `registered` kernels (`(symbol, needs of its module)`),
/// or `StackNeed::Unbounded` naming the offending kernel or module-level analysis failure.
pub(super) fn registered_stack_need<'a>(
    registered: impl IntoIterator<Item = (&'a str, Result<&'a StackNeeds, &'a String>)>,
) -> StackNeed {
    let mut largest: Option<(u64, String)> = None;
    let mut uses_vprintf = false;
    for (symbol, needs) in registered {
        let needs = match needs {
            Ok(needs) => needs,
            Err(error) => {
                return StackNeed::Unbounded(format!("module containing {symbol}: {error}"));
            }
        };
        match needs.get(symbol) {
            Some(Some(need)) => {
                uses_vprintf |= need.uses_vprintf;
                if largest.as_ref().is_none_or(|(prev, _)| need.bytes > *prev) {
                    largest = Some((need.bytes, symbol.to_owned()));
                }
            }
            Some(None) => {
                return StackNeed::Unbounded(format!(
                    "kernel {symbol} has an unbounded stack requirement"
                ));
            }
            None => {
                return StackNeed::Unbounded(format!(
                    "kernel {symbol} has no stack record in its module"
                ));
            }
        }
    }
    match largest {
        Some((bytes, symbol)) => StackNeed::Bounded {
            bytes,
            symbol,
            uses_vprintf,
        },
        None => StackNeed::Empty,
    }
}

/// Automatically compute the safe `CU_LIMIT_STACK_SIZE` for `rank` from statically analyzed
/// kernel stack requirements, failing closed on unbounded kernels, per-thread requirements
/// exceeding [`MAX_STACK_LIMIT`], or automatic raises exceeding `memory_budget`.
///
/// Returns:
/// - `Ok(None)` when `recorded_limits` has no `CU_LIMIT_STACK_SIZE` entry, when `need` is
///   [`StackNeed::Empty`], when the aligned target already equals the recorded limit, or when
///   reachable undefined `vprintf` calls prevent lowering below the recorded limit.
/// - `Ok(Some(AutoStackLimit))` when every kernel is accepted by the analyzer and
///   `target = align_up(max(32, max_verified), 32)` differs from the recorded limit — lowering
///   `CU_LIMIT_STACK_SIZE` when `target < recorded` and no kernel uses the `vprintf` exception
///   to reclaim per-thread local-memory
///   reservation, or raising it when `target > recorded` (within [`MAX_STACK_LIMIT`] and
///   `memory_budget`) so kernels exceeding the recorded limit receive sufficient stack space.
/// - `Err(...)` when any kernel or module is [`StackNeed::Unbounded`], when the aligned stack
///   requirement exceeds [`MAX_STACK_LIMIT`], or when an automatic raise above `recorded` exceeds
///   the device's aggregate resident-thread stack budget.
pub(super) fn automatic_stack_limit(
    recorded_limits: &[[usize; 2]],
    rank: usize,
    need: &StackNeed,
    memory_budget: Option<StackMemoryBudget>,
) -> crate::Result<Option<AutoStackLimit>> {
    let Some(recorded) = recorded_stack_limit(recorded_limits) else {
        return Ok(None);
    };
    let (max_verified, max_symbol, uses_vprintf) = match need {
        StackNeed::Empty => return Ok(None),
        StackNeed::Unbounded(error) => {
            return Err(format!(
                "cannot automatically size CUDA stack limit for rank {rank}: {error}; \
                 automatic stack sizing requires every registered kernel and shared GPU codec \
                 kernel to have a statically bounded, non-recursive ELF64 stack requirement"
            )
            .into());
        }
        StackNeed::Bounded {
            bytes,
            symbol,
            uses_vprintf,
        } => (*bytes, symbol, *uses_vprintf),
    };
    let target = align_auto_stack_limit(max_verified).ok_or_else(|| {
        format!(
            "cannot automatically size CUDA stack limit for rank {rank} \
             (kernel {max_symbol} requires {max_verified} B): computed CUDA stack limit overflows usize"
        )
    })?;
    if target > MAX_STACK_LIMIT {
        return Err(format!(
            "cannot automatically size CUDA stack limit for rank {rank} \
             (kernel {max_symbol} requires {max_verified} B): computed CUDA stack limit {target} B \
             exceeds maximum {MAX_STACK_LIMIT} B per thread"
        )
        .into());
    }
    match target.cmp(&recorded) {
        Ordering::Equal => return Ok(None),
        // The driver-provided printf contribution is not statically bounded. Preserve the
        // core's recorded limit instead of treating the analyzed caller bound as sufficient.
        Ordering::Less if uses_vprintf => return Ok(None),
        Ordering::Less => {}
        Ordering::Greater => {
            if let Some(budget) = memory_budget {
                let resident_threads = budget.resident_threads.get();
                let aggregate_bytes =
                    (target as u64)
                        .checked_mul(resident_threads)
                        .ok_or_else(|| {
                            format!(
                                "cannot automatically raise CUDA stack limit for rank {rank} from \
                             recorded {recorded} B to {target} B (kernel {max_symbol} requires \
                             {max_verified} B): aggregate reservation across {resident_threads} \
                             resident threads overflows u64"
                            )
                        })?;
                let max_aggregate_bytes = budget.max_auto_raise_bytes();
                if aggregate_bytes > max_aggregate_bytes {
                    return Err(format!(
                        "cannot automatically raise CUDA stack limit for rank {rank} from \
                         recorded {recorded} B to {target} B (kernel {max_symbol} requires \
                         {max_verified} B): aggregate reservation {aggregate_bytes} B ({target} B \
                         x {resident_threads} resident threads) exceeds automatic raise budget \
                         {max_aggregate_bytes} B (available VRAM {} B)",
                        budget.available_vram_bytes
                    )
                    .into());
                }
            }
        }
    }
    Ok(Some(AutoStackLimit {
        target,
        max_verified,
        max_symbol: max_symbol.clone(),
        recorded,
    }))
}

/// Analyze already-loaded ELF64 cubin images referenced by `core.functions` (and optionally an
/// extra auxiliary cubin such as `kv_codec_gpu` when it executes on the base CUDA context).
///
/// Cores without a recorded `CU_LIMIT_STACK_SIZE` entry return `StackNeed::Empty` immediately
/// without walking ELF sections. Reserving a GPU codec partition without supplying its cubin
/// fails closed with `StackNeed::Unbounded`.
pub(super) fn analyze_core_stack_need_from_images(
    core: &super::Core,
    module_images: &HashMap<&str, &[u8]>,
    reserve_codec_partition: bool,
    shared_codec_cubin: Option<&[u8]>,
) -> StackNeed {
    if recorded_stack_limit(&core.context.limits).is_none() {
        return StackNeed::Empty;
    }
    if reserve_codec_partition && shared_codec_cubin.is_none() {
        return StackNeed::Unbounded("GPU codec partition reserved without codec cubin".to_owned());
    }
    let used_modules: HashSet<&str> = core
        .functions
        .iter()
        .map(|function| function.module.as_str())
        .collect();
    let mut stack_needs: HashMap<&str, Result<StackNeeds, String>> =
        HashMap::with_capacity(used_modules.len());
    for module_name in used_modules {
        let parsed = match module_images.get(module_name) {
            Some(image) => kernel_stack_needs(image),
            None => Err("module is missing from loaded cubins".to_owned()),
        };
        stack_needs.insert(module_name, parsed);
    }
    let mut uses_vprintf = false;
    let mut peak = match registered_stack_need(core.functions.iter().map(|function| {
        let entry = stack_needs[function.module.as_str()].as_ref();
        (function.symbol.as_str(), entry)
    })) {
        StackNeed::Empty => None,
        StackNeed::Bounded {
            bytes,
            symbol,
            uses_vprintf: core_uses_vprintf,
        } => {
            uses_vprintf |= core_uses_vprintf;
            Some((bytes, symbol))
        }
        unbounded @ StackNeed::Unbounded(_) => return unbounded,
    };

    if let Some(codec_image) = shared_codec_cubin {
        let codec_symbols = match global_kernel_symbols(codec_image) {
            Ok(symbols) => symbols,
            Err(error) => return StackNeed::Unbounded(format!("GPU codec cubin: {error}")),
        };
        let codec_needs = match kernel_stack_needs(codec_image) {
            Ok(needs) => needs,
            Err(error) => return StackNeed::Unbounded(format!("GPU codec cubin: {error}")),
        };
        match registered_stack_need(
            codec_symbols
                .iter()
                .map(|sym| (sym.as_str(), Ok(&codec_needs))),
        ) {
            StackNeed::Empty => {
                return StackNeed::Unbounded(
                    "GPU codec cubin has no global kernel symbols".to_owned(),
                );
            }
            unbounded @ StackNeed::Unbounded(_) => return unbounded,
            StackNeed::Bounded {
                bytes: codec_bytes,
                symbol: codec_symbol,
                uses_vprintf: codec_uses_vprintf,
            } => {
                uses_vprintf |= codec_uses_vprintf;
                if peak.as_ref().is_none_or(|(bytes, _)| codec_bytes > *bytes) {
                    peak = Some((codec_bytes, codec_symbol));
                }
            }
        }
    }

    match peak {
        Some((bytes, symbol)) => StackNeed::Bounded {
            bytes,
            symbol,
            uses_vprintf,
        },
        None => StackNeed::Empty,
    }
}

fn format_max_stack(peak: Option<(u64, &str)>) -> String {
    match peak {
        Some((bytes, symbol)) if bytes > MIN_AUTO_STACK_LIMIT => {
            format!("max {bytes} B in {symbol}")
        }
        Some((bytes, _)) => format!("max {bytes} B"),
        None => "max 0 B".to_owned(),
    }
}

/// Format the kernel-preparation progress summary across ranks from already-validated rank stack
/// analysis results.
pub(super) fn format_kernel_stack_summary<'a>(
    kernels: u64,
    rank_count: usize,
    recorded_stack_limit: Option<usize>,
    ranks: impl IntoIterator<Item = (Option<&'a AutoStackLimit>, &'a StackNeed)>,
) -> String {
    let mut applied_count = 0usize;
    let mut applied_target = 0usize;
    let mut applied_recorded = 0usize;
    let mut applied_max: Option<(u64, &str)> = None;
    let mut verified_max: Option<(u64, &str)> = None;

    for (applied, kernel_stack) in ranks {
        if let Some(auto) = applied {
            applied_count += 1;
            applied_target = applied_target.max(auto.target);
            applied_recorded = applied_recorded.max(auto.recorded);
            if applied_max.is_none_or(|(prev, _)| auto.max_verified > prev) {
                applied_max = Some((auto.max_verified, auto.max_symbol.as_str()));
            }
        }
        if let StackNeed::Bounded { bytes, symbol, .. } = kernel_stack
            && verified_max.is_none_or(|(prev, _)| *bytes > prev)
        {
            verified_max = Some((*bytes, symbol.as_str()));
        }
    }

    if applied_count > 0 {
        let max_desc = format_max_stack(applied_max);
        return if applied_count == rank_count {
            format!(
                "{kernels} kernels · stack {applied_target} B ({max_desc}, recorded {applied_recorded} B)"
            )
        } else {
            format!(
                "{kernels} kernels · stack {applied_target} B ({applied_count}/{rank_count} ranks, {max_desc}, recorded {applied_recorded} B)"
            )
        };
    }

    if let Some(recorded) = recorded_stack_limit
        && let Some(peak) = verified_max
    {
        let max_desc = format_max_stack(Some(peak));
        return format!("{kernels} kernels · stack {recorded} B ({max_desc})");
    }

    format!("{kernels} kernels")
}

#[cfg(test)]
mod tests {
    use super::*;

    type FnInfoAttrs<'a> = (&'a str, &'a [(u8, &'a [u8])]);

    struct TestCubin<'a> {
        symbols: &'a [(&'a str, u8, u16)],
        records: &'a [(u8, u32, u32)],
        calls: &'a [(u32, u32)],
        locals: &'a [(&'a str, u64)],
        fn_infos: &'a [FnInfoAttrs<'a>],
        include_prototype: bool,
        raw_callgraph: Option<&'a [u8]>,
    }

    fn build_cubin(spec: &TestCubin<'_>) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24]; // null symbol 0
        for &(name, info, shndx) in spec.symbols {
            let offset = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let mut entry = [0u8; 24];
            entry[0..4].copy_from_slice(&offset.to_le_bytes());
            entry[4] = info;
            entry[6..8].copy_from_slice(&shndx.to_le_bytes());
            symtab.extend_from_slice(&entry);
        }
        let mut info = Vec::new();
        // Exercise non-SVAL attributes alongside stack records so the walker skips them cleanly.
        info.extend_from_slice(&[1, 0x04, 0, 0]);
        for &(attribute, symbol, bytes) in spec.records {
            info.extend_from_slice(&[EIFMT_SVAL, attribute, 8, 0]);
            info.extend_from_slice(&symbol.to_le_bytes());
            info.extend_from_slice(&bytes.to_le_bytes());
        }
        let callgraph = if let Some(raw) = spec.raw_callgraph {
            raw.to_vec()
        } else {
            let mut buf = Vec::new();
            for &(caller, callee) in spec.calls {
                buf.extend_from_slice(&caller.to_le_bytes());
                buf.extend_from_slice(&callee.to_le_bytes());
            }
            buf
        };
        let mut shstrtab = vec![0u8];
        let mut add_name = |name: &str| -> u32 {
            let offset = shstrtab.len() as u32;
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
            offset
        };
        let mut sections: Vec<(u32, u32, u32, Vec<u8>, u64)> = vec![
            (0, 0, 0, vec![], 0), // null section 0
            (
                add_name(".strtab"),
                3,
                0,
                strtab.clone(),
                strtab.len() as u64,
            ),
            (
                add_name(".symtab"),
                SHT_SYMTAB,
                1,
                symtab.clone(),
                symtab.len() as u64,
            ),
            (
                add_name(".nv.info"),
                SHT_CUDA_INFO,
                0,
                info.clone(),
                info.len() as u64,
            ),
        ];
        if !callgraph.is_empty() {
            sections.push((
                add_name(".nv.callgraph"),
                SHT_CUDA_CALLGRAPH,
                0,
                callgraph.clone(),
                callgraph.len() as u64,
            ));
        }
        if spec.include_prototype {
            let proto = [0u8; 8];
            sections.push((
                add_name(".nv.prototype"),
                SHT_CUDA_PROTOTYPE,
                0,
                proto.to_vec(),
                proto.len() as u64,
            ));
        }
        for &(fn_name, attrs) in spec.fn_infos {
            let mut fn_info = Vec::new();
            for &(attr, payload) in attrs {
                fn_info.extend_from_slice(&[EIFMT_SVAL, attr]);
                fn_info.extend_from_slice(&(payload.len() as u16).to_le_bytes());
                fn_info.extend_from_slice(payload);
            }
            sections.push((
                add_name(&format!(".nv.info.{fn_name}")),
                SHT_CUDA_INFO,
                0,
                fn_info.clone(),
                fn_info.len() as u64,
            ));
        }
        for &(name, size) in spec.locals {
            sections.push((
                add_name(&format!(".nv.local.{name}")),
                SHT_NOBITS,
                0,
                vec![],
                size,
            ));
        }
        let shstr_index = sections.len() as u16;
        let shstr_name = add_name(".shstrtab");
        sections.push((shstr_name, 3, 0, shstrtab.clone(), shstrtab.len() as u64));

        let mut image = vec![0u8; 64];
        image[0..4].copy_from_slice(b"\x7fELF");
        image[4] = 2;
        image[5] = 1;
        let mut offsets = Vec::with_capacity(sections.len());
        for (_, _, _, data, _) in &sections {
            offsets.push(image.len() as u64);
            image.extend_from_slice(data);
        }
        let table = image.len() as u64;
        for ((name, kind, link, _, size), offset) in sections.into_iter().zip(offsets) {
            let mut header = [0u8; 64];
            header[0..4].copy_from_slice(&name.to_le_bytes());
            header[4..8].copy_from_slice(&kind.to_le_bytes());
            header[24..32].copy_from_slice(&offset.to_le_bytes());
            header[32..40].copy_from_slice(&size.to_le_bytes());
            header[40..44].copy_from_slice(&link.to_le_bytes());
            image.extend_from_slice(&header);
        }
        image[0x28..0x30].copy_from_slice(&table.to_le_bytes());
        image[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        image[0x3c..0x3e].copy_from_slice(&(shstr_index + 1).to_le_bytes());
        image[0x3e..0x40].copy_from_slice(&shstr_index.to_le_bytes());
        image
    }

    fn cubin(
        symbols: &[&str],
        records: &[(u8, u32, u32)],
        calls: &[(u32, u32)],
        locals: &[(&str, u64)],
    ) -> Vec<u8> {
        let syms: Vec<(&str, u8, u16)> = symbols
            .iter()
            .map(|&name| (name, (STB_GLOBAL << 4) | STT_FUNC, 1))
            .collect();
        build_cubin(&TestCubin {
            symbols: &syms,
            records,
            calls,
            locals,
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: None,
        })
    }

    #[test]
    fn replaces_only_the_stack_entry() {
        let recorded = [[0, 1024], [1, 9_240_576], [2, 8 << 20], [6, 25_165_824]];
        assert_eq!(recorded_stack_limit(&recorded), Some(1024));
        let limits = with_stack_limit(&recorded, 192);
        assert_eq!(
            limits,
            [[0, 192], [1, 9_240_576], [2, 8 << 20], [6, 25_165_824]]
        );
        assert_eq!(with_stack_limit(&[[1, 7]], 192), [[0, 192], [1, 7]]);
        assert_eq!(recorded_stack_limit(&[[1, 7]]), None);
    }

    #[test]
    fn reads_min_max_frame_local_and_rejects_frame_only_entry() {
        // Symbols 1..=4:
        // 1: layer_kernel (frame 64, min 64) calls helper (frame 128) -> DAG sum 192.
        // 2: small_kernel (frame 40, min 32, max 48) + 16 B local -> 64.
        // 3: helper (frame-only 128) -> unbounded as an entry point, usable as a callee frame.
        let image = cubin(
            &["layer_kernel", "small_kernel", "helper"],
            &[
                (EIATTR_FRAME_SIZE, 1, 64),
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 2, 40),
                (EIATTR_MIN_STACK_SIZE, 2, 32),
                (EIATTR_MAX_STACK_SIZE, 2, 48),
                (EIATTR_FRAME_SIZE, 3, 128),
            ],
            &[
                (0, 0xffff_ffff),
                (1, 3),
                (0, 0xffff_fffe),
                (0, 0xffff_fffd),
                (0, 0xffff_fffc),
            ],
            &[("small_kernel", 16)],
        );
        let needs = kernel_stack_needs(&image).unwrap();
        assert_eq!(needs["layer_kernel"].map(|need| need.bytes), Some(192));
        assert_eq!(needs["small_kernel"].map(|need| need.bytes), Some(64));
        assert_eq!(
            needs["helper"].map(|need| need.bytes),
            None,
            "frame-only record without min/max stack must fail closed"
        );
    }

    #[test]
    fn indirect_calls_prototypes_externs_sentinels_and_duplicates_fail_closed() {
        // Direct CG_ICALL (0xffff_fffd) entry marks ONLY its caller unbounded (siblings stay bounded).
        let icall = cubin(
            &["icall_k", "bounded_sibling"],
            &[
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 48),
                (EIATTR_MIN_STACK_SIZE, 2, 48),
            ],
            &[(0, 0xffff_ffff), (0, 0xffff_fffd), (1, 12)],
            &[],
        );
        let icall_needs = kernel_stack_needs(&icall).unwrap();
        assert_eq!(icall_needs["icall_k"].map(|need| need.bytes), None);
        assert_eq!(
            icall_needs["bounded_sibling"].map(|need| need.bytes),
            Some(48)
        );

        // Direct CG_ICALL_EDGE (0xffff_fffc) entry marks ONLY its caller unbounded.
        let icall_edge = cubin(
            &["edge_k", "bounded_sibling"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_MIN_STACK_SIZE, 2, 64),
            ],
            &[(0, 0xffff_ffff), (0, 0xffff_fffd), (0, 0xffff_fffc), (1, 2)],
            &[],
        );
        let edge_needs = kernel_stack_needs(&icall_edge).unwrap();
        assert_eq!(edge_needs["edge_k"].map(|need| need.bytes), None);
        assert_eq!(
            edge_needs["bounded_sibling"].map(|need| need.bytes),
            Some(64)
        );

        // Transitive CG_ICALL through a directly-called helper marks the reaching kernel unbounded
        // while keeping an unrelated bounded kernel + direct helper in the same cubin (even with
        // SHT_CUDA_PROTOTYPE and CG_PROTO entries present, matching real nvlink RDC cubins) bounded.
        let transitive_icall = build_cubin(&TestCubin {
            symbols: &[
                ("bounded_leaf", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("bounded_caller", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("bounded_helper", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("reaches_icall", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_icall", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("addr_taken_target", (STB_GLOBAL << 4) | STT_FUNC, 1),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 32),
                (EIATTR_MIN_STACK_SIZE, 2, 32),
                (EIATTR_FRAME_SIZE, 3, 64),
                (EIATTR_FRAME_SIZE, 4, 16),
                (EIATTR_MIN_STACK_SIZE, 4, 16),
                (EIATTR_FRAME_SIZE, 5, 24),
                (EIATTR_FRAME_SIZE, 6, 40),
            ],
            calls: &[
                (0, 0xffff_ffff),
                (2, 3),
                (4, 5),
                (0, 0xffff_fffe),
                (6, 1),
                (0, 0xffff_fffd),
                (5, 1),
                (0, 0xffff_fffc),
            ],
            locals: &[],
            fn_infos: &[],
            include_prototype: true,
            raw_callgraph: None,
        });
        let trans_needs = kernel_stack_needs(&transitive_icall).unwrap();
        assert_eq!(trans_needs["bounded_leaf"].map(|need| need.bytes), Some(32));
        assert_eq!(
            trans_needs["bounded_caller"].map(|need| need.bytes),
            Some(96)
        );
        assert_eq!(trans_needs["reaches_icall"].map(|need| need.bytes), None);
        assert_eq!(trans_needs["helper_icall"].map(|need| need.bytes), None);
        // Registering only the bounded siblings succeeds; registering reaches_icall fails closed.
        let ok_need = registered_stack_need([
            ("bounded_leaf", Ok(&trans_needs)),
            ("bounded_caller", Ok(&trans_needs)),
        ]);
        assert_eq!(
            ok_need,
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 96,
                symbol: "bounded_caller".to_owned(),
            }
        );
        let bad_need = registered_stack_need([("reaches_icall", Ok(&trans_needs))]);
        let bad_err = automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &bad_need, None)
            .unwrap_err()
            .to_string();
        assert!(
            bad_err.contains("reaches_icall") && bad_err.contains("unbounded"),
            "{bad_err}"
        );

        // Non-empty CG_PROTO (0xffff_fffe) WITHOUT a CG_ICALL subsection fails closed at module
        // scope with an honest module-level error rather than blaming an innocent kernel.
        let proto_sub = cubin(
            &["innocent_k"],
            &[(EIATTR_FRAME_SIZE, 1, 32), (EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_fffe), (1, 4)],
            &[],
        );
        let proto_sub_res = kernel_stack_needs(&proto_sub);
        let proto_sub_err = proto_sub_res.as_ref().unwrap_err();
        assert!(proto_sub_err.contains("CG_PROTO"), "{proto_sub_err}");
        let proto_sub_need = registered_stack_need([("innocent_k", proto_sub_res.as_ref())]);
        let proto_sub_diag =
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &proto_sub_need, None)
                .unwrap_err()
                .to_string();
        assert!(
            proto_sub_diag.contains("module containing innocent_k")
                && proto_sub_diag.contains("CG_PROTO")
                && !proto_sub_diag.contains("kernel innocent_k has an unbounded stack requirement"),
            "{proto_sub_diag}"
        );

        // SHT_CUDA_PROTOTYPE without a .nv.callgraph CG_ICALL subsection fails closed at module
        // scope with an honest module-level diagnostic.
        let proto_sec = build_cubin(&TestCubin {
            symbols: &[("innocent_k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_FRAME_SIZE, 1, 32), (EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[],
            include_prototype: true,
            raw_callgraph: None,
        });
        let proto_sec_res = kernel_stack_needs(&proto_sec);
        let proto_sec_err = proto_sec_res.as_ref().unwrap_err();
        assert!(
            proto_sec_err.contains("SHT_CUDA_PROTOTYPE"),
            "{proto_sec_err}"
        );

        // Unrecognized non-empty callgraph subsection produces an honest module-level error,
        // while an empty unrecognized subsection header remains forward-compatible.
        let unknown_sub_nonempty = cubin(
            &["innocent_k"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_fff5), (1, 2)],
            &[],
        );
        let unknown_sub_res = kernel_stack_needs(&unknown_sub_nonempty);
        let unknown_sub_err = unknown_sub_res.as_ref().unwrap_err();
        assert!(
            unknown_sub_err.contains("unrecognized subsection 0xfffffff5"),
            "{unknown_sub_err}"
        );
        let unknown_sub_need = registered_stack_need([("innocent_k", unknown_sub_res.as_ref())]);
        let unknown_sub_diag =
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &unknown_sub_need, None)
                .unwrap_err()
                .to_string();
        assert!(
            unknown_sub_diag.contains("module containing innocent_k")
                && unknown_sub_diag.contains("unrecognized subsection 0xfffffff5")
                && !unknown_sub_diag
                    .contains("kernel innocent_k has an unbounded stack requirement"),
            "{unknown_sub_diag}"
        );

        let unknown_sub_empty = cubin(
            &["innocent_k"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, CG_SUBSECTION_MIN), (0, 0xffff_fff5)],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&unknown_sub_empty).unwrap()["innocent_k"].map(|need| need.bytes),
            Some(32)
        );

        // Invalid callgraph subsection header (< CG_SUBSECTION_MIN) fails closed.
        let invalid_sub_header = cubin(&["k"], &[(EIATTR_MIN_STACK_SIZE, 1, 32)], &[(0, 42)], &[]);
        assert!(
            kernel_stack_needs(&invalid_sub_header)
                .unwrap_err()
                .contains("invalid subsection header")
        );

        // Unexpected sentinel in direct-call callee slot and out-of-range direct/icall indices fail.
        let bad_direct_sentinel = cubin(
            &["k"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_ffff), (1, 0xffff_fffe)],
            &[],
        );
        assert!(
            kernel_stack_needs(&bad_direct_sentinel)
                .unwrap_err()
                .contains("unexpected sentinel")
        );
        for pair in [(1, 99), (99, 1)] {
            let direct_oob = cubin(
                &["k"],
                &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
                &[(0, 0xffff_ffff), pair],
                &[],
            );
            assert!(
                kernel_stack_needs(&direct_oob)
                    .unwrap_err()
                    .contains("out of range"),
                "direct call pair {pair:?} must validate both caller and callee bounds"
            );
        }
        for sub in [CG_ICALL_SENTINEL, CG_ICALL_EDGE_SENTINEL, CG_PROTO_SENTINEL] {
            let oob = cubin(
                &["k"],
                &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
                &[(0, sub), (99, 1)],
                &[],
            );
            assert!(
                kernel_stack_needs(&oob)
                    .unwrap_err()
                    .contains("out of range"),
                "subsection 0x{sub:08x} must validate caller bounds"
            );
        }

        // Per-function `.nv.info.<fn>` skips valid non-SVAL formats (1..=3), rejects unknown
        // formats, and is not confused with the global `.nv.info` stack-record section.
        let fn_info_isolation = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_MIN_STACK_SIZE, &999u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&fn_info_isolation).unwrap()["k"].map(|need| need.bytes),
            Some(48)
        );

        // Exercise both valid non-SVAL format (2 = EIFMT_BVAL) and unknown format (9) in .nv.info.<fn>.
        let mut fn_info_valid_non_sval = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_CRS_STACK_SIZE, &0u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        // Rewrite the SVAL record (4 bytes header + 4 bytes payload = 8 bytes) in `.nv.info.k`
        // to two valid non-SVAL (format=2, BVAL) 4-byte records, then to an unknown format (9).
        let marker = [EIFMT_SVAL, EIATTR_CRS_STACK_SIZE, 4, 0, 0, 0, 0, 0];
        let pos = fn_info_valid_non_sval
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("marker in .nv.info.k");
        fn_info_valid_non_sval[pos..pos + 8].copy_from_slice(&[2, 0x04, 0, 0, 3, 0x05, 0, 0]);
        assert_eq!(
            kernel_stack_needs(&fn_info_valid_non_sval).unwrap()["k"].map(|need| need.bytes),
            Some(48)
        );
        fn_info_valid_non_sval[pos] = 9;
        assert!(
            kernel_stack_needs(&fn_info_valid_non_sval)
                .unwrap_err()
                .contains("unknown")
        );

        // Misaligned .nv.callgraph must return Err.
        let misaligned = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: Some(&[0u8; 12]),
        });
        assert!(kernel_stack_needs(&misaligned).is_err());

        // 0xffff_ffff unbounded sentinels on MIN_STACK_SIZE, MAX_STACK_SIZE, and CRS_STACK_SIZE.
        let min_sentinel = cubin(
            &["k"],
            &[(EIATTR_MIN_STACK_SIZE, 1, UNBOUNDED_SENTINEL)],
            &[],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&min_sentinel).unwrap()["k"].map(|need| need.bytes),
            None
        );
        let max_sentinel = cubin(
            &["k"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_MAX_STACK_SIZE, 1, UNBOUNDED_SENTINEL),
            ],
            &[],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&max_sentinel).unwrap()["k"].map(|need| need.bytes),
            None
        );
        let crs_sentinel = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[(
                "k",
                &[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_SENTINEL.to_le_bytes())],
            )],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&crs_sentinel).unwrap()["k"].map(|need| need.bytes),
            None
        );

        // EIATTR_EXTERNS allows `__assertfail` (undef) but fails closed on unknown externs.
        let ext_assert = build_cubin(&TestCubin {
            symbols: &[
                ("k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("__assertfail", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_EXTERNS, &2u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&ext_assert).unwrap()["k"].map(|need| need.bytes),
            Some(48)
        );

        let ext_unknown = build_cubin(&TestCubin {
            symbols: &[
                ("k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("mystery_device_fn", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_EXTERNS, &2u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&ext_unknown).unwrap()["k"].map(|need| need.bytes),
            None
        );

        // Unbounded metadata on a directly-called helper must propagate to the entry kernel.
        let callee_unknown_ext = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("mystery_extern", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 32),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[("helper_h", &[(EIATTR_EXTERNS, &3u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&callee_unknown_ext).unwrap()["entry_k"].map(|need| need.bytes),
            None
        );

        let callee_unbounded_crs = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_GLOBAL << 4) | STT_FUNC, 1),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 32),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[(
                "helper_h",
                &[(EIATTR_CRS_STACK_SIZE, &0xffff_ffffu32.to_le_bytes())],
            )],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&callee_unbounded_crs).unwrap()["entry_k"].map(|need| need.bytes),
            None
        );

        // Control: helper with bounded CRS=0 and only __assertfail remains bounded.
        let callee_bounded_ctrl = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_WEAK << 4) | STT_FUNC, 1),
                ("__assertfail", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 48),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[(
                "helper_h",
                &[
                    (EIATTR_CRS_STACK_SIZE, &0u32.to_le_bytes()),
                    (EIATTR_EXTERNS, &3u32.to_le_bytes()),
                ],
            )],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&callee_bounded_ctrl).unwrap()["entry_k"].map(|need| need.bytes),
            Some(80)
        );
        // Also verify STB_WEAK function symbols are discovered by global_kernel_symbols.
        assert_eq!(
            global_kernel_symbols(&callee_bounded_ctrl).unwrap(),
            vec!["entry_k".to_owned(), "helper_h".to_owned()]
        );

        // Duplicate symbol names merge conservatively: max(Some, Some), and None always wins.
        let dup_max = cubin(
            &["dup", "dup"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_MIN_STACK_SIZE, 2, 192),
            ],
            &[],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&dup_max).unwrap()["dup"].map(|need| need.bytes),
            Some(192)
        );

        let dup_unbounded = cubin(
            &["dup", "dup"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 2, 64), // frame-only -> None must win regardless of hash order
            ],
            &[],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&dup_unbounded).unwrap()["dup"].map(|need| need.bytes),
            None
        );
    }

    #[test]
    fn cuda_vprintf_exclusion_preserves_transitive_caller_stack_and_unknown_extern_rejection() {
        // CUDA emits external references in function info, direct-call edges, or both.
        for (externs, direct) in [(true, false), (false, true), (true, true)] {
            for (external, expected) in [("vprintf", Some(112)), ("unknown_external", None)] {
                let mut calls = vec![(0, CG_DIRECT_SENTINEL), (1, 2)];
                if direct {
                    calls.push((2, 3));
                }
                let external_index = 3u32.to_le_bytes();
                let helper_info = [(EIATTR_EXTERNS, external_index.as_slice())];
                let image = build_cubin(&TestCubin {
                    symbols: &[
                        ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
                        ("helper", (STB_GLOBAL << 4) | STT_FUNC, 1),
                        (external, (STB_GLOBAL << 4) | STT_FUNC, 0),
                    ],
                    records: &[
                        (EIATTR_MIN_STACK_SIZE, 1, 32),
                        (EIATTR_FRAME_SIZE, 1, 32),
                        (EIATTR_MIN_STACK_SIZE, 2, 80),
                        (EIATTR_FRAME_SIZE, 2, 80),
                    ],
                    calls: &calls,
                    locals: &[],
                    fn_infos: &[("helper", if externs { &helper_info } else { &[] })],
                    include_prototype: false,
                    raw_callgraph: None,
                });
                let needs = kernel_stack_needs(&image).unwrap();
                assert_eq!(
                    needs["entry"],
                    expected.map(|bytes| KernelStackNeed {
                        bytes,
                        uses_vprintf: true
                    }),
                    "{external}, externs={externs}, direct={direct}"
                );
                if external == "vprintf" {
                    for symbol in ["entry", "helper"] {
                        let need = registered_stack_need([(symbol, Ok(&needs))]);
                        assert_eq!(
                            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need, None)
                                .unwrap(),
                            None
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn defined_vprintf_is_analyzed_and_recursive_or_unbounded_callers_still_reject() {
        for defined in [false, true] {
            for (minimum, recursive) in [
                (Some(80), false),
                (None, false),
                (Some(u32::MAX), false),
                (Some(80), true),
            ] {
                let mut records = vec![(EIATTR_MIN_STACK_SIZE, 1, 32), (EIATTR_FRAME_SIZE, 1, 32)];
                if let Some(minimum) = minimum {
                    records.push((EIATTR_FRAME_SIZE, 2, 80));
                    records.push((EIATTR_MIN_STACK_SIZE, 2, minimum));
                }
                let mut calls = vec![(0, CG_DIRECT_SENTINEL), (1, 2)];
                if recursive {
                    calls.push((2, 2));
                }
                if !defined {
                    calls.push((2, 3));
                }
                let image = build_cubin(&TestCubin {
                    symbols: &[
                        ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
                        (
                            if defined { "vprintf" } else { "helper" },
                            (STB_GLOBAL << 4) | STT_FUNC,
                            1,
                        ),
                        (
                            if defined { "unused" } else { "vprintf" },
                            (STB_GLOBAL << 4) | STT_FUNC,
                            0,
                        ),
                    ],
                    records: &records,
                    calls: &calls,
                    locals: &[],
                    fn_infos: &[],
                    include_prototype: false,
                    raw_callgraph: None,
                });
                let expected = (minimum == Some(80) && !recursive).then_some(112);
                assert_eq!(
                    kernel_stack_needs(&image).unwrap()["entry"],
                    expected.map(|bytes| KernelStackNeed {
                        bytes,
                        uses_vprintf: !defined
                    }),
                    "defined={defined}, minimum={minimum:?}, recursive={recursive}"
                );
            }
        }
    }

    #[test]
    fn vprintf_reachability_preserves_recorded_stack_only_for_registered_callers() {
        let image = build_cubin(&TestCubin {
            symbols: &[
                ("entry", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("large_clean_helper", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("small_printf_helper", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("vprintf", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_MIN_STACK_SIZE, 2, 256),
                (EIATTR_FRAME_SIZE, 2, 256),
                (EIATTR_MIN_STACK_SIZE, 3, 64),
                (EIATTR_FRAME_SIZE, 3, 64),
            ],
            calls: &[(0, CG_DIRECT_SENTINEL), (1, 2), (1, 3), (3, 4)],
            locals: &[],
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: None,
        });
        let needs = kernel_stack_needs(&image).unwrap();
        // The larger child must not hide printf in the smaller child.
        assert_eq!(
            needs["entry"],
            Some(KernelStackNeed {
                bytes: 288,
                uses_vprintf: true
            })
        );
        let recorded = [[STACK_LIMIT_ID, 1024]];
        let clean = registered_stack_need([("large_clean_helper", Ok(&needs))]);
        assert_eq!(
            automatic_stack_limit(&recorded, 0, &clean, None)
                .unwrap()
                .unwrap()
                .target,
            256
        );
        for symbols in [
            ["large_clean_helper", "small_printf_helper"],
            ["small_printf_helper", "large_clean_helper"],
        ] {
            let mixed = registered_stack_need(symbols.map(|symbol| (symbol, Ok(&needs))));
            assert_eq!(
                mixed,
                StackNeed::Bounded {
                    bytes: 256,
                    symbol: "large_clean_helper".into(),
                    uses_vprintf: true,
                }
            );
            assert_eq!(
                automatic_stack_limit(&recorded, 0, &mixed, None).unwrap(),
                None
            );
        }
    }

    #[test]
    fn vprintf_preserves_recorded_stack_and_retains_raise_limits() {
        let recorded = [[STACK_LIMIT_ID, 1024]];
        let need = |bytes| StackNeed::Bounded {
            bytes,
            symbol: "printf_caller".into(),
            uses_vprintf: true,
        };
        for bytes in [0, 32, 64, 128, 240, 256, 1024] {
            let need = need(bytes);
            assert_eq!(
                automatic_stack_limit(&recorded, 0, &need, None).unwrap(),
                None
            );
            assert_eq!(automatic_stack_limit(&[], 0, &need, None).unwrap(), None);
            let summary = format_kernel_stack_summary(1, 1, Some(1024), [(None, &need)]);
            assert!(summary.contains("stack 1024 B ("), "{summary}");
        }
        let budget = StackMemoryBudget::from_device_metrics(1, 1024, 16 << 30).unwrap();
        assert_eq!(
            automatic_stack_limit(&recorded, 0, &need(1500), Some(budget))
                .unwrap()
                .unwrap()
                .target,
            1504
        );
        let zero_budget = StackMemoryBudget::from_device_metrics(1, 1024, 0).unwrap();
        assert!(automatic_stack_limit(&recorded, 0, &need(1500), Some(zero_budget)).is_err());
        assert!(
            automatic_stack_limit(
                &recorded,
                0,
                &need(MAX_STACK_LIMIT as u64 + 1),
                Some(budget)
            )
            .is_err()
        );
        assert!(automatic_stack_limit(&recorded, 0, &need(u64::MAX), Some(budget)).is_err());
    }

    #[test]
    fn recursion_is_scoped_per_root_and_unused_cyclic_siblings_never_poison_bounded_kernels() {
        // Symbols 1..=7 in one cubin:
        // 1, 2: mutual recursion cycle (rec_a <-> rec_b)
        // 3: direct self-recursion (self_rec -> self_rec)
        // 4: calls into cycle (calls_cycle -> rec_a)
        // 5: bounded leaf sibling (clean_leaf, 40 B)
        // 6: bounded caller sibling (clean_caller, frame 32, min 32 -> clean_helper 80 => 112 B)
        // 7: bounded helper (clean_helper, frame 80)
        let image = cubin(
            &[
                "rec_a",
                "rec_b",
                "self_rec",
                "calls_cycle",
                "clean_leaf",
                "clean_caller",
                "clean_helper",
            ],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 16),
                (EIATTR_MIN_STACK_SIZE, 2, 16),
                (EIATTR_MIN_STACK_SIZE, 3, 16),
                (EIATTR_FRAME_SIZE, 4, 24),
                (EIATTR_MIN_STACK_SIZE, 4, 24),
                (EIATTR_MIN_STACK_SIZE, 5, 40),
                (EIATTR_FRAME_SIZE, 6, 32),
                (EIATTR_MIN_STACK_SIZE, 6, 32),
                (EIATTR_FRAME_SIZE, 7, 80),
            ],
            &[(0, 0xffff_ffff), (1, 2), (2, 1), (3, 3), (4, 1), (6, 7)],
            &[],
        );
        let needs = kernel_stack_needs(&image).unwrap();
        assert_eq!(needs["rec_a"].map(|need| need.bytes), None);
        assert_eq!(needs["rec_b"].map(|need| need.bytes), None);
        assert_eq!(needs["self_rec"].map(|need| need.bytes), None);
        assert_eq!(needs["calls_cycle"].map(|need| need.bytes), None);
        assert_eq!(needs["clean_leaf"].map(|need| need.bytes), Some(40));
        assert_eq!(needs["clean_caller"].map(|need| need.bytes), Some(112));

        // Registering only bounded siblings computes their exact peak and lowers cleanly.
        let bounded_need =
            registered_stack_need([("clean_leaf", Ok(&needs)), ("clean_caller", Ok(&needs))]);
        assert_eq!(
            bounded_need,
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 112,
                symbol: "clean_caller".to_owned(),
            }
        );
        let auto = automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &bounded_need, None)
            .unwrap()
            .expect("unused cyclic sibling must not block bounded stack lowering");
        assert_eq!(auto.target, 128);
        assert_eq!(auto.max_verified, 112);

        // Diamond DAG (a -> b -> d, a -> c -> d) is acyclic and sums the heaviest path cleanly.
        let diamond = cubin(
            &["a", "b", "c", "d"],
            &[
                (EIATTR_FRAME_SIZE, 1, 16),
                (EIATTR_MIN_STACK_SIZE, 1, 16),
                (EIATTR_FRAME_SIZE, 2, 32),
                (EIATTR_FRAME_SIZE, 3, 64),
                (EIATTR_FRAME_SIZE, 4, 48),
            ],
            &[(0, 0xffff_ffff), (1, 2), (1, 3), (2, 4), (3, 4)],
            &[],
        );
        assert_eq!(
            kernel_stack_needs(&diamond).unwrap()["a"].map(|need| need.bytes),
            Some(128)
        );
    }

    #[test]
    fn malformed_images_are_errors() {
        assert!(kernel_stack_needs(b"not an elf").is_err());
        let mut image = cubin(&["a"], &[(EIATTR_MIN_STACK_SIZE, 1, 16)], &[], &[]);
        image.truncate(image.len() - 40);
        assert!(kernel_stack_needs(&image).is_err());
    }

    fn assert_no_flag_hint(error: &str) {
        let lower = error.to_ascii_lowercase();
        assert!(
            !lower.contains("--cuda-stack-limit")
                && !lower.contains("override")
                && !lower.contains("flag"),
            "diagnostic should not reference a CLI flag or override: {error}"
        );
    }

    #[test]
    fn automatic_sizing_bounds_mxfp4_32b_and_trellismx_p8_184b_to_192b() {
        let recorded = [[STACK_LIMIT_ID, 1024], [1, 9_240_576]];

        for raw_need in [0u32, 16, 32] {
            let mxfp4 = kernel_stack_needs(&cubin(
                &["mxfp4_moe", "unused_heavy"],
                &[
                    (EIATTR_MIN_STACK_SIZE, 1, raw_need),
                    (EIATTR_MIN_STACK_SIZE, 2, 832),
                ],
                &[],
                &[],
            ));
            let need = registered_stack_need([("mxfp4_moe", mxfp4.as_ref())]);
            assert_eq!(
                need,
                StackNeed::Bounded {
                    uses_vprintf: false,
                    bytes: u64::from(raw_need),
                    symbol: "mxfp4_moe".to_owned(),
                }
            );
            let auto = automatic_stack_limit(&recorded, 0, &need, None)
                .unwrap()
                .expect("should lower 1024 -> 32");
            assert_eq!(
                auto,
                AutoStackLimit {
                    target: 32,
                    max_verified: u64::from(raw_need),
                    max_symbol: "mxfp4_moe".to_owned(),
                    recorded: 1024,
                }
            );
        }

        let p8 = kernel_stack_needs(&cubin(
            &["trellismx_p8_decode", "unused_832"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 184),
                (EIATTR_MIN_STACK_SIZE, 2, 832),
            ],
            &[],
            &[],
        ));
        let small = kernel_stack_needs(&cubin(
            &["rmsnorm"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[],
            &[],
        ));
        let need = registered_stack_need([
            ("trellismx_p8_decode", p8.as_ref()),
            ("rmsnorm", small.as_ref()),
        ]);
        assert_eq!(
            need,
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 184,
                symbol: "trellismx_p8_decode".to_owned(),
            }
        );
        let auto = automatic_stack_limit(&recorded, 0, &need, None)
            .unwrap()
            .expect("should lower 1024 -> 192");
        assert_eq!(
            auto,
            AutoStackLimit {
                target: 192,
                max_verified: 184,
                max_symbol: "trellismx_p8_decode".to_owned(),
                recorded: 1024,
            }
        );
    }

    #[test]
    fn align_auto_stack_limit_enforces_floor_stride_and_overflow() {
        assert_eq!(align_auto_stack_limit(0), Some(32));
        assert_eq!(align_auto_stack_limit(16), Some(32));
        assert_eq!(align_auto_stack_limit(32), Some(32));
        assert_eq!(align_auto_stack_limit(33), Some(64));
        assert_eq!(align_auto_stack_limit(184), Some(192));
        assert_eq!(align_auto_stack_limit(1500), Some(1504));
        assert_eq!(align_auto_stack_limit(u64::MAX), None);
    }

    #[test]
    fn automatic_sizing_refuses_unbounded_kernels_fail_closed() {
        let recorded = [[STACK_LIMIT_ID, 1024], [1, 9_240_576]];

        let recursive = kernel_stack_needs(&cubin(
            &["recur"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_ffff), (1, 1)],
            &[],
        ));
        let need = registered_stack_need([("recur", recursive.as_ref())]);
        assert!(matches!(need, StackNeed::Unbounded(_)));
        let err = automatic_stack_limit(&recorded, 0, &need, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 0") && err.contains("recur") && err.contains("unbounded"),
            "{err}"
        );
        assert_no_flag_hint(&err);

        let small = kernel_stack_needs(&cubin(
            &["present"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[],
            &[],
        ));
        let missing = registered_stack_need([("absent", small.as_ref())]);
        assert!(matches!(missing, StackNeed::Unbounded(_)));
        let missing_err = automatic_stack_limit(&recorded, 3, &missing, None)
            .unwrap_err()
            .to_string();
        assert!(
            missing_err.contains("rank 3")
                && missing_err.contains("absent")
                && missing_err.contains("no stack record"),
            "{missing_err}"
        );
        assert_no_flag_hint(&missing_err);

        let malformed = kernel_stack_needs(b"not an elf");
        let unreadable = registered_stack_need([("kernel", malformed.as_ref())]);
        assert!(matches!(unreadable, StackNeed::Unbounded(_)));
        let malformed_err = automatic_stack_limit(&recorded, 1, &unreadable, None)
            .unwrap_err()
            .to_string();
        assert!(
            malformed_err.contains("rank 1")
                && malformed_err.contains("module containing kernel")
                && malformed_err.contains("ELF64"),
            "{malformed_err}"
        );
        assert_no_flag_hint(&malformed_err);

        // Ties in registered_stack_need preserve the first registered kernel symbol.
        let tied = kernel_stack_needs(&cubin(
            &["first_k", "second_k"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_MIN_STACK_SIZE, 2, 64),
            ],
            &[],
            &[],
        ));
        assert_eq!(
            registered_stack_need([("first_k", tied.as_ref()), ("second_k", tied.as_ref())]),
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 64,
                symbol: "first_k".to_owned(),
            }
        );

        let empty = registered_stack_need(std::iter::empty());
        assert_eq!(empty, StackNeed::Empty);
        assert_eq!(
            automatic_stack_limit(&recorded, 0, &empty, None).unwrap(),
            None
        );

        let bounded = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 32,
            symbol: "k".to_owned(),
        };
        assert_eq!(
            automatic_stack_limit(&[[1, 9_240_576]], 0, &bounded, None).unwrap(),
            None
        );
    }

    #[test]
    fn automatic_sizing_matches_equal_raises_within_budget_and_caps_vram_and_max() {
        // RTX PRO 6000 Blackwell geometry (188 SMs x 1536 threads = 288,768 resident threads).
        let pro6000_24g_free = StackMemoryBudget::from_device_metrics(188, 1536, 24 << 30).unwrap();
        assert_eq!(pro6000_24g_free.resident_threads.get(), 288_768);
        assert_eq!(
            pro6000_24g_free.max_auto_raise_bytes(),
            MAX_AUTO_RAISE_AGGREGATE_BYTES
        );
        // Tight VRAM (4 GiB free): 1/8 = 512 MiB (< 2 GiB hard cap).
        let tight_4g_free = StackMemoryBudget::from_device_metrics(188, 1536, 4 << 30).unwrap();
        assert_eq!(tight_4g_free.max_auto_raise_bytes(), 512 << 20);
        // Invalid device attributes fail closed with specific parameter diagnostics.
        assert!(
            StackMemoryBudget::from_device_metrics(0, 1536, 8 << 30)
                .unwrap_err()
                .contains("multiprocessor count")
        );
        assert!(
            StackMemoryBudget::from_device_metrics(-1, 1536, 8 << 30)
                .unwrap_err()
                .contains("multiprocessor count")
        );
        assert!(
            StackMemoryBudget::from_device_metrics(188, 0, 8 << 30)
                .unwrap_err()
                .contains("max threads per multiprocessor")
        );
        assert!(
            StackMemoryBudget::from_device_metrics(188, -8, 8 << 30)
                .unwrap_err()
                .contains("max threads per multiprocessor")
        );

        let need_184 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 184,
            symbol: "trellismx_p8_decode".to_owned(),
        };
        // Exact match to recorded limit requires no change.
        assert_eq!(
            automatic_stack_limit(
                &[[STACK_LIMIT_ID, 192]],
                0,
                &need_184,
                Some(pro6000_24g_free)
            )
            .unwrap(),
            None
        );
        // Above recorded limit within aggregate budget: raises automatically.
        assert_eq!(
            automatic_stack_limit(
                &[[STACK_LIMIT_ID, 128]],
                0,
                &need_184,
                Some(pro6000_24g_free)
            )
            .unwrap(),
            Some(AutoStackLimit {
                target: 192,
                max_verified: 184,
                max_symbol: "trellismx_p8_decode".to_owned(),
                recorded: 128,
            })
        );
        // Lowering below recorded limit ALWAYS succeeds even with zero free VRAM.
        let zero_free = StackMemoryBudget::from_device_metrics(188, 1536, 0).unwrap();
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need_184, Some(zero_free))
                .unwrap(),
            Some(AutoStackLimit {
                target: 192,
                max_verified: 184,
                max_symbol: "trellismx_p8_decode".to_owned(),
                recorded: 1024,
            })
        );

        let need_0 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 0,
            symbol: "k".to_owned(),
        };
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 32]], 0, &need_0, None).unwrap(),
            None
        );
        let need_1024 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 1024,
            symbol: "k".to_owned(),
        };
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need_1024, None).unwrap(),
            None
        );
        // Safe auto-raise within aggregate budget (1504 B x 288,768 = 414 MiB <= 512 MiB).
        let need_1500 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 1500,
            symbol: "heavy_kernel".to_owned(),
        };
        assert_eq!(
            automatic_stack_limit(
                &[[STACK_LIMIT_ID, 1024]],
                1,
                &need_1500,
                Some(tight_4g_free)
            )
            .unwrap(),
            Some(AutoStackLimit {
                target: 1504,
                max_verified: 1500,
                max_symbol: "heavy_kernel".to_owned(),
                recorded: 1024,
            })
        );
        // Exact aggregate budget boundary succeeds; one stride above rejects fail-closed.
        let exact_budget = StackMemoryBudget {
            resident_threads: NonZeroU64::new(1024).unwrap(),
            available_vram_bytes: 2048 * 1024 * AUTO_RAISE_VRAM_DIVISOR,
        };
        let need_2048 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 2048,
            symbol: "boundary_kernel".to_owned(),
        };
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need_2048, Some(exact_budget))
                .unwrap()
                .expect("exact aggregate budget match must succeed")
                .target,
            2048
        );
        let need_2049 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 2049,
            symbol: "over_budget_kernel".to_owned(),
        };
        let vram_err =
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 3, &need_2049, Some(exact_budget))
                .unwrap_err()
                .to_string();
        assert!(
            vram_err.contains("rank 3")
                && vram_err.contains("over_budget_kernel")
                && vram_err.contains("2080 B")
                && vram_err.contains("1024 resident threads")
                && vram_err.contains("exceeds automatic raise budget"),
            "{vram_err}"
        );
        assert_no_flag_hint(&vram_err);

        // Outlier 1 MiB/thread kernel on RTX PRO 6000 (282 GiB aggregate > 2 GiB cap) is rejected
        // by aggregate VRAM cap even though 1 MiB <= MAX_STACK_LIMIT.
        let need_max = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: MAX_STACK_LIMIT as u64,
            symbol: "max_kernel".to_owned(),
        };
        let pro6000_err = automatic_stack_limit(
            &[[STACK_LIMIT_ID, 1024]],
            0,
            &need_max,
            Some(pro6000_24g_free),
        )
        .unwrap_err()
        .to_string();
        assert!(
            pro6000_err.contains("rank 0")
                && pro6000_err.contains("max_kernel")
                && pro6000_err.contains("288768 resident threads"),
            "{pro6000_err}"
        );
        assert_no_flag_hint(&pro6000_err);

        // Exact 1 MiB maximum succeeds when aggregate reservation fits within budget (e.g. 1-SM
        // device with 1024 resident threads -> 1 GiB <= 2 GiB).
        let small_gpu_budget = StackMemoryBudget::from_device_metrics(1, 1024, 16 << 30).unwrap();
        assert_eq!(
            automatic_stack_limit(
                &[[STACK_LIMIT_ID, 1024]],
                0,
                &need_max,
                Some(small_gpu_budget)
            )
            .unwrap(),
            Some(AutoStackLimit {
                target: MAX_STACK_LIMIT,
                max_verified: MAX_STACK_LIMIT as u64,
                max_symbol: "max_kernel".to_owned(),
                recorded: 1024,
            })
        );

        // Overflowing aggregate resident-thread multiplication fails closed cleanly.
        let huge_threads = StackMemoryBudget {
            resident_threads: NonZeroU64::new(u64::MAX).unwrap(),
            available_vram_bytes: u64::MAX,
        };
        let mul_overflow_err =
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 1, &need_2048, Some(huge_threads))
                .unwrap_err()
                .to_string();
        assert!(
            mul_overflow_err.contains("rank 1")
                && mul_overflow_err.contains("boundary_kernel")
                && mul_overflow_err.contains("overflows u64"),
            "{mul_overflow_err}"
        );

        // Above 1 MiB fails closed with a clear diagnostic naming the rank and kernel.
        let need_too_large = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: (MAX_STACK_LIMIT + 1) as u64,
            symbol: "huge_kernel".to_owned(),
        };
        let err = automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 2, &need_too_large, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 2")
                && err.contains("huge_kernel")
                && err.contains(&MAX_STACK_LIMIT.to_string()),
            "{err}"
        );
        assert_no_flag_hint(&err);

        // Overflowing alignment fails closed cleanly.
        let need_overflow = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: u64::MAX,
            symbol: "overflow_kernel".to_owned(),
        };
        let overflow_err =
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need_overflow, None)
                .unwrap_err()
                .to_string();
        assert!(
            overflow_err.contains("rank 0")
                && overflow_err.contains("overflow_kernel")
                && overflow_err.contains("overflow"),
            "{overflow_err}"
        );
        assert_no_flag_hint(&overflow_err);
    }

    #[test]
    fn format_stack_limit_apply_error_attributes_rank_kernel_and_target_bytes() {
        let need_1500 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 1500,
            symbol: "heavy_kernel".to_owned(),
        };
        let auto_1504 = AutoStackLimit {
            target: 1504,
            max_verified: 1500,
            max_symbol: "heavy_kernel".to_owned(),
            recorded: 1024,
        };
        let auto_err = format_stack_limit_apply_error(
            2,
            1504,
            &need_1500,
            Some(&auto_1504),
            &"cuCtxSetLimit failed: CUDA_ERROR_OUT_OF_MEMORY",
        );
        assert!(
            auto_err.contains("rank 2")
                && auto_err.contains("1504 B")
                && auto_err.contains("heavy_kernel")
                && auto_err.contains("1500 B")
                && auto_err.contains("recorded 1024 B")
                && auto_err.contains("CUDA_ERROR_OUT_OF_MEMORY"),
            "{auto_err}"
        );

        let matched_err = format_stack_limit_apply_error(
            1,
            1024,
            &need_1500,
            None,
            &"cuCtxSetLimit failed: CUDA_ERROR_INVALID_VALUE",
        );
        assert!(
            matched_err.contains("rank 1")
                && matched_err.contains("1024 B")
                && matched_err.contains("heavy_kernel")
                && matched_err.contains("1500 B")
                && matched_err.contains("CUDA_ERROR_INVALID_VALUE"),
            "{matched_err}"
        );

        let empty_err = format_stack_limit_apply_error(
            0,
            1024,
            &StackNeed::Empty,
            None,
            &"cuCtxSetLimit failed",
        );
        assert!(
            empty_err.contains("rank 0")
                && empty_err.contains("1024 B")
                && empty_err.contains("cuCtxSetLimit failed"),
            "{empty_err}"
        );
    }

    #[test]
    fn analyze_core_includes_shared_codec_cubin_and_fails_closed() {
        use super::super::format::{Context, Core, Function, Module};

        let p8_cubin = cubin(
            &["trellismx_p8_decode", "unused_large"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 184),
                (EIATTR_MIN_STACK_SIZE, 2, 1024),
            ],
            &[],
            &[],
        );
        let codec_bounded = cubin(
            &["kv_encode", "kv_decode"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 256),
                (EIATTR_MIN_STACK_SIZE, 2, 64),
            ],
            &[],
            &[],
        );
        let codec_smaller = cubin(&["kv_encode"], &[(EIATTR_MIN_STACK_SIZE, 1, 64)], &[], &[]);
        let codec_equal = cubin(&["kv_encode"], &[(EIATTR_MIN_STACK_SIZE, 1, 184)], &[], &[]);
        let codec_no_globals = build_cubin(&TestCubin {
            symbols: &[("local_helper", STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 64)],
            calls: &[],
            locals: &[],
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: None,
        });
        let codec_unbounded = cubin(
            &["kv_encode"],
            &[(EIATTR_FRAME_SIZE, 1, 64)], // frame-only -> unbounded
            &[],
            &[],
        );
        let mut core = Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            context: Context {
                flags: 0,
                cache: 0,
                limits: vec![[STACK_LIMIT_ID, 1024], [1, 9_240_576]],
            },
            reservations: vec![],
            allocations: vec![],
            modules: vec![
                Module {
                    name: "main_mod".into(),
                    file: "main.cubin".into(),
                    globals: vec![],
                },
                Module {
                    name: "codec_only".into(),
                    file: "codec.cubin".into(),
                    globals: vec![],
                },
            ],
            functions: vec![Function {
                id: 0,
                module: "main_mod".into(),
                symbol: "trellismx_p8_decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![],
            execution: None,
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };

        let images = HashMap::from([("main_mod", p8_cubin.as_slice())]);
        let need = analyze_core_stack_need_from_images(&core, &images, false, None);
        let auto = automatic_stack_limit(&core.context.limits, 0, &need, None)
            .unwrap()
            .expect("should lower 1024 -> 192");
        assert_eq!(auto.target, 192);
        assert_eq!(auto.max_verified, 184);
        assert_eq!(auto.max_symbol, "trellismx_p8_decode");

        // When codec kernels share the base context, a larger verified stack raises the bound,
        // while smaller or equal codec stacks preserve the serving kernel peak.
        let codec_need =
            analyze_core_stack_need_from_images(&core, &images, true, Some(&codec_bounded));
        let with_codec = automatic_stack_limit(&core.context.limits, 0, &codec_need, None)
            .unwrap()
            .expect("should lower 1024 -> 256");
        assert_eq!(with_codec.target, 256);
        assert_eq!(with_codec.max_verified, 256);
        assert_eq!(with_codec.max_symbol, "kv_encode");

        assert_eq!(
            analyze_core_stack_need_from_images(&core, &images, true, Some(&codec_smaller)),
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 184,
                symbol: "trellismx_p8_decode".to_owned(),
            }
        );
        assert_eq!(
            analyze_core_stack_need_from_images(&core, &images, true, Some(&codec_equal)),
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 184,
                symbol: "trellismx_p8_decode".to_owned(),
            }
        );

        // A smaller printf caller still preserves the recorded limit, regardless of whether
        // it belongs to the core or shared codec.
        let printf_cubin = |symbol, bytes| {
            build_cubin(&TestCubin {
                symbols: &[
                    (symbol, (STB_GLOBAL << 4) | STT_FUNC, 1),
                    ("vprintf", (STB_GLOBAL << 4) | STT_FUNC, 0),
                ],
                records: &[(EIATTR_MIN_STACK_SIZE, 1, bytes)],
                calls: &[(0, CG_DIRECT_SENTINEL), (1, 2)],
                locals: &[],
                fn_infos: &[],
                include_prototype: false,
                raw_callgraph: None,
            })
        };
        let codec_printf = printf_cubin("kv_encode", 64);
        let core_printf = printf_cubin("trellismx_p8_decode", 32);
        let printf_images = HashMap::from([("main_mod", core_printf.as_slice())]);
        for (images, codec, bytes, symbol) in [
            (&images, &codec_printf, 184, "trellismx_p8_decode"),
            (&printf_images, &codec_bounded, 256, "kv_encode"),
        ] {
            let need = analyze_core_stack_need_from_images(&core, images, true, Some(codec));
            assert_eq!(
                need,
                StackNeed::Bounded {
                    bytes,
                    symbol: symbol.into(),
                    uses_vprintf: true
                }
            );
            assert_eq!(
                automatic_stack_limit(&core.context.limits, 0, &need, None).unwrap(),
                None
            );
        }
        // A supplied codec also participates when it shares the base context without a partition.
        let shared =
            analyze_core_stack_need_from_images(&core, &images, false, Some(&codec_printf));
        assert_eq!(
            automatic_stack_limit(&core.context.limits, 0, &shared, None).unwrap(),
            None
        );

        // Reserving a GPU codec partition without supplying its cubin fails closed.
        let missing_codec = analyze_core_stack_need_from_images(&core, &images, true, None);
        assert!(matches!(missing_codec, StackNeed::Unbounded(_)));
        let missing_codec_err =
            automatic_stack_limit(&core.context.limits, 0, &missing_codec, None)
                .unwrap_err()
                .to_string();
        assert!(
            missing_codec_err.contains("codec cubin"),
            "{missing_codec_err}"
        );
        assert_no_flag_hint(&missing_codec_err);

        // A codec cubin with no global symbols or malformed ELF fails closed.
        let no_globals =
            analyze_core_stack_need_from_images(&core, &images, true, Some(&codec_no_globals));
        assert!(matches!(no_globals, StackNeed::Unbounded(_)));
        let no_globals_err = automatic_stack_limit(&core.context.limits, 0, &no_globals, None)
            .unwrap_err()
            .to_string();
        assert!(
            no_globals_err.contains("no global kernel symbols"),
            "{no_globals_err}"
        );
        assert_no_flag_hint(&no_globals_err);

        let malformed_codec =
            analyze_core_stack_need_from_images(&core, &images, true, Some(b"not an elf"));
        assert!(matches!(malformed_codec, StackNeed::Unbounded(_)));
        let malformed_codec_err =
            automatic_stack_limit(&core.context.limits, 0, &malformed_codec, None)
                .unwrap_err()
                .to_string();
        assert!(
            malformed_codec_err.contains("GPU codec cubin"),
            "{malformed_codec_err}"
        );

        // An unbounded shared codec kernel fails closed.
        let unbounded_codec =
            analyze_core_stack_need_from_images(&core, &images, true, Some(&codec_unbounded));
        assert!(matches!(unbounded_codec, StackNeed::Unbounded(_)));
        let unbounded_codec_err =
            automatic_stack_limit(&core.context.limits, 0, &unbounded_codec, None)
                .unwrap_err()
                .to_string();
        assert!(
            unbounded_codec_err.contains("kv_encode"),
            "{unbounded_codec_err}"
        );
        assert_no_flag_hint(&unbounded_codec_err);

        // Missing loaded module image fails closed.
        let missing_module =
            analyze_core_stack_need_from_images(&core, &HashMap::new(), false, None);
        assert!(matches!(missing_module, StackNeed::Unbounded(_)));
        assert!(automatic_stack_limit(&core.context.limits, 0, &missing_module, None).is_err());

        // Cores without a recorded CU_LIMIT_STACK_SIZE short-circuit to StackNeed::Empty without
        // walking ELF images (even when cubins are missing or codec partition is reserved).
        let saved_limits = core.context.limits.clone();
        core.context.limits = vec![[1, 9_240_576]];
        let skipped = analyze_core_stack_need_from_images(
            &core,
            &HashMap::from([("main_mod", b"not an elf".as_slice())]),
            true,
            None,
        );
        assert_eq!(skipped, StackNeed::Empty);
        assert_eq!(
            automatic_stack_limit(&core.context.limits, 0, &skipped, None).unwrap(),
            None
        );
        core.context.limits = saved_limits;

        // A core with no serving functions still validates a supplied shared codec cubin.
        let mut empty_core = core;
        empty_core.functions.clear();
        assert_eq!(
            analyze_core_stack_need_from_images(&empty_core, &HashMap::new(), false, None),
            StackNeed::Empty
        );
        let codec_only = analyze_core_stack_need_from_images(
            &empty_core,
            &HashMap::new(),
            true,
            Some(&codec_bounded),
        );
        assert_eq!(
            codec_only,
            StackNeed::Bounded {
                uses_vprintf: false,
                bytes: 256,
                symbol: "kv_encode".to_owned(),
            }
        );
        assert_eq!(
            automatic_stack_limit(&empty_core.context.limits, 0, &codec_only, None)
                .unwrap()
                .expect("should lower 1024 -> 256")
                .target,
            256
        );
        let empty_unbounded_codec = analyze_core_stack_need_from_images(
            &empty_core,
            &HashMap::new(),
            true,
            Some(&codec_unbounded),
        );
        assert!(matches!(empty_unbounded_codec, StackNeed::Unbounded(_)));
        assert!(
            automatic_stack_limit(&empty_core.context.limits, 0, &empty_unbounded_codec, None)
                .is_err()
        );
    }

    #[test]
    fn format_kernel_stack_summary_covers_lowered_raised_partial_recorded_and_default_cases() {
        let need_184 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 184,
            symbol: "trellismx_p8_decode".to_owned(),
        };
        let need_16 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 16,
            symbol: "rmsnorm".to_owned(),
        };
        let need_32 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 32,
            symbol: "floor_kernel".to_owned(),
        };
        let need_184_alt = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 184,
            symbol: "second_p8_kernel".to_owned(),
        };
        let need_1500 = StackNeed::Bounded {
            uses_vprintf: false,
            bytes: 1500,
            symbol: "heavy_kernel".to_owned(),
        };
        let need_none = StackNeed::Empty;
        let auto_192 = AutoStackLimit {
            target: 192,
            max_verified: 184,
            max_symbol: "trellismx_p8_decode".to_owned(),
            recorded: 1024,
        };
        let auto_192_alt = AutoStackLimit {
            target: 192,
            max_verified: 184,
            max_symbol: "second_p8_kernel".to_owned(),
            recorded: 1024,
        };
        let auto_32 = AutoStackLimit {
            target: 32,
            max_verified: 16,
            max_symbol: "rmsnorm".to_owned(),
            recorded: 1024,
        };
        let auto_32_exact = AutoStackLimit {
            target: 32,
            max_verified: 32,
            max_symbol: "floor_kernel".to_owned(),
            recorded: 1024,
        };
        let auto_1504 = AutoStackLimit {
            target: 1504,
            max_verified: 1500,
            max_symbol: "heavy_kernel".to_owned(),
            recorded: 1024,
        };

        // Exact 32 B floor omits the symbol suffix; ties keep the first rank's symbol.
        assert_eq!(
            format_kernel_stack_summary(10, 1, Some(1024), [(Some(&auto_32_exact), &need_32)]),
            "10 kernels · stack 32 B (max 32 B, recorded 1024 B)"
        );
        assert_eq!(
            format_kernel_stack_summary(
                10,
                2,
                Some(1024),
                [
                    (Some(&auto_192), &need_184),
                    (Some(&auto_192_alt), &need_184_alt)
                ],
            ),
            "10 kernels · stack 192 B (max 184 B in trellismx_p8_decode, recorded 1024 B)"
        );

        // Automatic lowering across all ranks vs partial ranks.
        let auto_all = format_kernel_stack_summary(
            10,
            2,
            Some(1024),
            [(Some(&auto_32), &need_16), (Some(&auto_192), &need_184)],
        );
        assert_eq!(
            auto_all,
            "10 kernels · stack 192 B (max 184 B in trellismx_p8_decode, recorded 1024 B)"
        );
        let auto_raised =
            format_kernel_stack_summary(10, 1, Some(1024), [(Some(&auto_1504), &need_1500)]);
        assert_eq!(
            auto_raised,
            "10 kernels · stack 1504 B (max 1500 B in heavy_kernel, recorded 1024 B)"
        );
        let auto_partial = format_kernel_stack_summary(
            10,
            2,
            Some(1024),
            [(Some(&auto_32), &need_16), (None, &need_184)],
        );
        assert_eq!(
            auto_partial,
            "10 kernels · stack 32 B (1/2 ranks, max 16 B, recorded 1024 B)"
        );

        // Recorded limit already matched across multiple ranks selects peak strictly (first on tie).
        let verified_recorded_asc =
            format_kernel_stack_summary(10, 2, Some(192), [(None, &need_16), (None, &need_184)]);
        assert_eq!(
            verified_recorded_asc,
            "10 kernels · stack 192 B (max 184 B in trellismx_p8_decode)"
        );
        let verified_recorded_desc =
            format_kernel_stack_summary(10, 2, Some(192), [(None, &need_184), (None, &need_16)]);
        assert_eq!(
            verified_recorded_desc,
            "10 kernels · stack 192 B (max 184 B in trellismx_p8_decode)"
        );
        let verified_recorded_tie = format_kernel_stack_summary(
            10,
            2,
            Some(192),
            [(None, &need_184), (None, &need_184_alt)],
        );
        assert_eq!(
            verified_recorded_tie,
            "10 kernels · stack 192 B (max 184 B in trellismx_p8_decode)"
        );
        let plain = format_kernel_stack_summary(10, 1, None, [(None, &need_none)]);
        assert_eq!(plain, "10 kernels");
    }

    #[test]
    #[ignore = "requires nvcc and nvlink on PATH"]
    fn real_nvcc_and_nvlink_cubins_verify_bounded_and_reject_recursive_kernels() {
        use std::process::Command;

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(
            std::env::temp_dir().join(format!("flare-stack-limit-test-{}", std::process::id())),
        );
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();
        let cu = dir.0.join("stack_probe.cu");
        let whole_cubin = dir.0.join("whole.cubin");
        let rdc_obj = dir.0.join("rdc.o");
        let rdc_cubin = dir.0.join("rdc.cubin");
        std::fs::write(
            &cu,
            r#"
#include <stdio.h>
typedef int (*fn_t)(int);
__device__ __noinline__ int helper(int x) {
    volatile int buf[16];
    buf[x & 15] = x;
    return buf[(x + 1) & 15] + 1;
}
__device__ __noinline__ int rec(int n, int *sink) {
    volatile int buf[8];
    buf[n & 7] = n;
    if (n <= 0) return buf[0];
    int a = rec(n - 1, sink);
    int b = rec(n - 2, sink);
    *sink = a + b;
    return a + b + buf[(n + 1) & 7];
}
__device__ __noinline__ int target_a(int x) {
    volatile int buf[4];
    buf[x & 3] = x;
    return buf[0] + 1;
}
__device__ __noinline__ int helper_icall(fn_t fp, int x) {
    return fp(x) + 1;
}
__device__ fn_t global_fp = target_a;
extern "C" __global__ void leaf_zero(int *out) { *out = 1; }
extern "C" __global__ void leaf_local(int *out, int i) {
    volatile int arr[32];
    arr[i & 31] = i;
    *out = arr[(i + 1) & 31];
}
extern "C" __global__ void calls_helper(int *out, int x) {
    volatile int a[4];
    a[x & 3] = x;
    *out = helper(x) + a[(x + 1) & 3];
}
extern "C" __global__ void calls_rec(int *out, int n) { *out = rec(n, out); }
extern "C" __global__ void calls_icall(int *out, fn_t fp, int x) { *out = fp(x); }
extern "C" __global__ void calls_transitive_icall(int *out, fn_t fp, int x) {
    *out = helper_icall(fp, x);
}
__device__ __noinline__ int printf_helper(int x) {
    volatile int buf[16];
    buf[x & 15] = x;
    printf("value %d\n", buf[x & 15]);
    return buf[x & 15];
}
extern "C" __global__ void calls_printf(int *out, int x) {
    printf("value %d\n", x);
    *out = x;
}
extern "C" __global__ void calls_printf_helper(int *out, int x) {
    *out = printf_helper(x);
}
extern "C" __global__ void calls_printf_then_trap(int *out, int x) {
    if (x < 0) {
        printf("invalid value %d\n", x);
        asm volatile("trap;");
    }
    *out = x;
}
"#,
        )
        .unwrap();

        let status = Command::new("nvcc")
            .args([
                "-cubin",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                whole_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc invocation failed");
        assert!(status.success(), "nvcc -cubin failed");

        let whole_needs = kernel_stack_needs(&std::fs::read(&whole_cubin).unwrap()).unwrap();
        assert_eq!(whole_needs["leaf_zero"].map(|need| need.bytes), Some(0));
        assert!(
            whole_needs["leaf_local"].map(|need| need.bytes).unwrap() >= 128,
            "leaf_local stack should cover its 128 B array: {:?}",
            whole_needs["leaf_local"].map(|need| need.bytes)
        );
        assert!(
            whole_needs["calls_helper"].map(|need| need.bytes).unwrap() >= 64,
            "calls_helper stack should cover callee frame: {:?}",
            whole_needs["calls_helper"].map(|need| need.bytes)
        );

        let status = Command::new("nvcc")
            .args([
                "-rdc=true",
                "-dc",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                rdc_obj.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc -rdc failed");
        assert!(status.success(), "nvcc -rdc -dc failed");
        let status = Command::new("nvlink")
            .args([
                "-arch=sm_120",
                rdc_obj.to_str().unwrap(),
                "-o",
                rdc_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvlink failed");
        assert!(status.success(), "nvlink failed");

        // Linked RDC cubin carries SHT_CUDA_PROTOTYPE, CG_PROTO, CG_ICALL, and a recursive cycle:
        // bounded siblings stay bounded while recursive and direct/transitive indirect-call
        // kernels fail closed with accurate per-kernel attribution.
        let rdc_needs = kernel_stack_needs(&std::fs::read(&rdc_cubin).unwrap()).unwrap();
        // Acceptance covers both ordinary printf and diagnostic printf-then-trap. It verifies
        // compiler metadata handling, not the driver implementation's runtime stack use.
        for needs in [&whole_needs, &rdc_needs] {
            for name in [
                "calls_printf",
                "calls_printf_helper",
                "calls_printf_then_trap",
            ] {
                assert!(
                    needs[name].unwrap().uses_vprintf,
                    "{name}: {:?}",
                    needs[name]
                );
                let need = registered_stack_need([(name, Ok(needs))]);
                assert_eq!(
                    automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &need, None).unwrap(),
                    None
                );
            }
            assert!(needs["calls_printf_helper"].map(|need| need.bytes).unwrap() >= 64);
        }
        assert_eq!(rdc_needs["leaf_zero"].map(|need| need.bytes), Some(0));
        assert!(
            rdc_needs["leaf_local"].map(|need| need.bytes).unwrap() >= 128,
            "leaf_local in RDC cubin should remain bounded: {:?}",
            rdc_needs["leaf_local"].map(|need| need.bytes)
        );
        assert!(
            rdc_needs["calls_helper"].map(|need| need.bytes).unwrap() >= 64,
            "calls_helper in RDC cubin should remain bounded: {:?}",
            rdc_needs["calls_helper"].map(|need| need.bytes)
        );
        assert_eq!(rdc_needs["calls_rec"].map(|need| need.bytes), None);
        assert_eq!(rdc_needs["calls_icall"].map(|need| need.bytes), None);
        assert_eq!(
            rdc_needs["calls_transitive_icall"].map(|need| need.bytes),
            None
        );

        let bounded_rdc = registered_stack_need([
            ("leaf_zero", Ok(&rdc_needs)),
            ("calls_helper", Ok(&rdc_needs)),
        ]);
        let lowered = automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &bounded_rdc, None)
            .unwrap()
            .expect("bounded RDC siblings should lower 1024 -> aligned helper bound");
        assert!(lowered.target >= 64 && lowered.target < 1024, "{lowered:?}");

        for bad_sym in ["calls_rec", "calls_icall", "calls_transitive_icall"] {
            let bad_need = registered_stack_need([(bad_sym, Ok(&rdc_needs))]);
            let bad_err = automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], 0, &bad_need, None)
                .unwrap_err()
                .to_string();
            assert!(bad_err.contains(bad_sym), "{bad_err}");
            assert_no_flag_hint(&bad_err);
        }
    }
}
