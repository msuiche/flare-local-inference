/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! ELF transformations that preserve CUDA section and symbol indices.

use super::{ExportResult, invalid};
use std::collections::{BTreeMap, BTreeSet};

const EM_CUDA: u64 = 190;
const PT_LOAD: u32 = 1;
const PT_PHDR: u32 = 6;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const SHT_CUDA_MERC_START: u32 = 0x7000_0080;
const SHT_CUDA_MERC_SYMTAB: u32 = 0x7000_0085;
const SHT_CUDA_MERC_END: u32 = 0x7000_00ff;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_INFO_LINK: u64 = 0x40;
const SHF_CUDA_MERCURY: u64 = 0x1000_0000;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;
const MAX_SECTION_ALIGN: u64 = 65536;

#[derive(Clone, Debug)]
struct Section {
    name: usize,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: u32,
    align: u64,
    stride: usize,
}
struct Elf<'a> {
    image: &'a [u8],
    offset: usize,
    names: usize,
    sections: Vec<Section>,
}
fn number(image: &[u8], offset: usize, size: usize) -> ExportResult<u64> {
    let bytes = image
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
        )
        .ok_or_else(|| invalid("invalid cubin extent"))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}
fn put(image: &mut [u8], offset: usize, value: u64, size: usize) {
    image[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}
fn overlap(a: usize, size: usize, b: usize, length: usize) -> bool {
    size > 0
        && length > 0
        && (a as u128) < b as u128 + length as u128
        && (b as u128) < a as u128 + size as u128
}
impl<'a> Elf<'a> {
    fn parse(image: &'a [u8]) -> ExportResult<Self> {
        if image.len() < 64 || &image[..6] != b"\x7fELF\x02\x01" {
            return Err(invalid("expected an ELF64 little-endian cubin"));
        }
        let offset = number(image, 40, 8)? as usize;
        let count = number(image, 60, 2)? as usize;
        let names = number(image, 62, 2)? as usize;
        if number(image, 58, 2)? != 64
            || names == 0
            || names >= count
            || offset
                .checked_add(count * 64)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid cubin ELF section table"));
        }
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 64;
            sections.push(Section {
                name: number(image, p, 4)? as usize,
                kind: number(image, p + 4, 4)? as u32,
                flags: number(image, p + 8, 8)?,
                addr: number(image, p + 16, 8)?,
                offset: number(image, p + 24, 8)? as usize,
                size: number(image, p + 32, 8)? as usize,
                link: number(image, p + 40, 4)? as usize,
                info: number(image, p + 44, 4)? as u32,
                align: number(image, p + 48, 8)?,
                stride: number(image, p + 56, 8)? as usize,
            });
        }
        Ok(Self {
            image,
            offset,
            names,
            sections,
        })
    }
    fn contents(&self, index: usize) -> ExportResult<&'a [u8]> {
        let s = self
            .sections
            .get(index)
            .ok_or_else(|| invalid("invalid cubin section reference"))?;
        if s.kind == SHT_NOBITS {
            return Err(invalid("invalid cubin section extent"));
        }
        self.image
            .get(
                s.offset
                    ..s.offset
                        .checked_add(s.size)
                        .ok_or_else(|| invalid("invalid cubin section extent"))?,
            )
            .ok_or_else(|| invalid("invalid cubin section extent"))
    }
    fn string(&self, table: usize, index: usize) -> ExportResult<&'a [u8]> {
        if self.sections.get(table).is_none_or(|s| s.kind != SHT_STRTAB) {
            return Err(invalid("invalid cubin string reference"));
        }
        let data = self
            .contents(table)?
            .get(index..)
            .ok_or_else(|| invalid("invalid cubin string reference"))?;
        let end = data
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| invalid("unterminated cubin string"))?;
        Ok(&data[..end])
    }
    fn symbols(
        &self,
        alternate: bool,
    ) -> ExportResult<Vec<(usize, usize, &'a [u8], u8, usize, u64, usize)>> {
        let mut result = Vec::new();
        for (index, s) in self.sections.iter().enumerate() {
            if s.kind != SHT_SYMTAB && !(alternate && s.kind == SHT_CUDA_MERC_SYMTAB) {
                continue;
            }
            if s.link == 0 || s.link >= self.sections.len() || s.stride != 24 || s.size % 24 != 0 {
                return Err(invalid("invalid cubin symbol table"));
            }
            self.contents(index)
                .map_err(|_| invalid("invalid cubin symbol table extent"))?;
            for p in (s.offset..s.offset + s.size).step_by(24) {
                result.push((
                    p,
                    s.link,
                    self.string(s.link, number(self.image, p, 4)? as usize)?,
                    self.image[p + 4] & 15,
                    number(self.image, p + 6, 2)? as usize,
                    number(self.image, p + 8, 8)?,
                    number(self.image, p + 16, 8)? as usize,
                ));
            }
        }
        Ok(result)
    }
}

pub(crate) fn strip_global_source(symbol: &str, data: &[u8]) -> ExportResult<Vec<u8>> {
    if !symbol.starts_with("assertFile_") {
        return Ok(data.to_vec());
    }
    if data.last() != Some(&0) {
        return Err(invalid(
            "CUDA assertion filename must be a terminated string",
        ));
    }
    let mut result = vec![0; data.len()];
    let length = 6.min(data.len() - 1);
    result[..length].copy_from_slice(&b"kernel"[..length]);
    Ok(result)
}

pub(crate) fn strip_debug(image: &[u8]) -> ExportResult<Vec<u8>> {
    let elf = Elf::parse(image)?;
    let mut debug = BTreeSet::new();
    for (i, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if is_debug_section(name) {
            debug.insert(i);
        }
    }
    let mut result = image.to_vec();
    for &i in &debug {
        let s = &elf.sections[i];
        if (s.flags & SHF_ALLOC) != 0
            || s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid or device-allocated cubin debug section"));
        }
        for (j, t) in elf.sections.iter().enumerate() {
            if !debug.contains(&j)
                && t.kind != SHT_NOBITS
                && overlap(s.offset, s.size, t.offset, t.size)
            {
                return Err(invalid("cubin debug section overlaps executable metadata"));
            }
        }
        result[s.offset..s.offset + s.size].fill(0);
        put(&mut result, elf.offset + i * 64 + 32, 0, 8);
    }
    for (_, _, name, kind, index, value, size) in elf.symbols(true)? {
        if kind != 1
            || !name.starts_with(b"assertFile_")
            || index == 0
            || index >= elf.sections.len()
        {
            continue;
        }
        let s = &elf.sections[index];
        if s.kind == SHT_NOBITS
            || value
                .checked_add(size as u64)
                .is_none_or(|end| end > s.size as u64)
        {
            return Err(invalid("invalid CUDA assertion filename symbol"));
        }
        elf.contents(index)?;
        let start = s.offset + value as usize;
        let clean = strip_global_source(std::str::from_utf8(name)?, &image[start..start + size])?;
        result[start..start + size].copy_from_slice(&clean);
    }
    Ok(result)
}

pub(crate) fn global_symbols(image: &[u8]) -> ExportResult<Vec<String>> {
    Elf::parse(image)?.global_symbols_inner()
}

/// Returns true if the cubin carries any module-level state section (`.nv.global*`,
/// `.nv.texref*`, `.nv.surfref*`, `.nv.samplerref*`, non-parameter `.nv.constant*`,
/// `.bss*`, `.data*`, or their SM120+ `.nv.merc*`/`.nv.capmerc*` counterparts) or any
/// `STT_OBJECT` symbol referencing such a section across standard and `SHT_CUDA_MERC_SYMTAB`
/// symbol tables.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_module_state_sections(image: &[u8]) -> ExportResult<bool> {
    Elf::parse(image)?.has_module_state_sections_inner()
}

/// Inspects both `global_symbols` and `has_module_state_sections` from a single `Elf::parse`.
pub(crate) fn inspect_module_state(image: &[u8]) -> ExportResult<(Vec<String>, bool)> {
    let elf = Elf::parse(image)?;
    Ok((
        elf.global_symbols_inner()?,
        elf.has_module_state_sections_inner()?,
    ))
}

/// Returns true if an ELF section name represents module-level state rather than per-kernel
/// parameter space (`.nv.constant0.<func>`), code, debug, info, or relocation metadata.
///
/// Normalizes SM120+ Mercury/capmerc prefixes (`.nv.merc*`, `.nv.capmerc*`) so stateless
/// Mercury cubins remain deduplicatable while Mercury-prefixed state sections (such as
/// `.nv.merc.nv.global*` or `.nv.merc.nv.constant*`) are treated as stateful.
fn is_module_state_section_name(name: &[u8]) -> bool {
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    let stem = base.strip_prefix(b".nv").unwrap_or(base);
    stem.starts_with(b".global")
        || stem.starts_with(b".texref")
        || stem.starts_with(b".surfref")
        || stem.starts_with(b".samplerref")
        || (stem.starts_with(b".constant") && !stem.starts_with(b".constant0."))
        || stem == b".bss"
        || stem.starts_with(b".bss.")
        || stem == b".data"
        || stem.starts_with(b".data.")
}

impl<'a> Elf<'a> {
    fn global_symbols_inner(&self) -> ExportResult<Vec<String>> {
        let mut result = BTreeSet::new();
        for (_, _, name, kind, index, _, size) in self.symbols(false)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if section_name.starts_with(b".nv.global") || section_name.starts_with(b".nv.constant")
            {
                result.insert(std::str::from_utf8(name)?.to_owned());
            }
        }
        Ok(result.into_iter().collect())
    }

    fn has_module_state_sections_inner(&self) -> ExportResult<bool> {
        for s in &self.sections {
            if s.size == 0 {
                continue;
            }
            let name = self.string(self.names, s.name)?;
            if is_module_state_section_name(name) {
                return Ok(true);
            }
        }
        for (_, _, _, kind, index, _, size) in self.symbols(true)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if is_module_state_section_name(section_name) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is_debug_section(name: &[u8]) -> bool {
    // Relocations and Mercury can wrap a section name. After the section kind,
    // a suffix such as `debug_tiles` in `.text.debug_tiles` names the kernel.
    let Some(section) = name.strip_prefix(b".") else {
        return false;
    };
    let kind = section
        .split(|&byte| byte == b'.')
        .find(|part| !matches!(*part, b"rel" | b"rela" | b"nv" | b"merc" | b"capmerc"));
    name == b".comment"
        || kind.is_some_and(|kind| {
            kind.starts_with(b"debug")
                || kind.starts_with(b"zdebug")
                || kind.starts_with(b"nv_debug")
        })
}

fn is_mercury_section(section: &Section, name: &[u8]) -> bool {
    (SHT_CUDA_MERC_START..=SHT_CUDA_MERC_END).contains(&section.kind)
        || (section.flags & SHF_CUDA_MERCURY) != 0
        || name.starts_with(b".nv.merc")
        || name.starts_with(b".nv.capmerc")
}

fn sh_info_is_section(section: &Section, name: &[u8]) -> bool {
    if section.kind == SHT_SYMTAB || name.starts_with(b".text.") {
        return false;
    }
    if section.kind == SHT_REL
        || section.kind == SHT_RELA
        || (section.flags & SHF_INFO_LINK) != 0
        || name.starts_with(b".nv.info.")
        || name.starts_with(b".nv.shared.")
        || name.starts_with(b".nv.local.")
    {
        return true;
    }
    // Per-kernel constant banks (e.g. .nv.constant0.<fn>, .nv.constant2.<fn>) carry
    // the target .text.<fn> section index in sh_info even when SHF_INFO_LINK is omitted.
    if let Some(rest) = name.strip_prefix(b".nv.constant") {
        return rest.contains(&b'.');
    }
    false
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    let target = out.len().next_multiple_of(align.max(1));
    if target > out.len() {
        out.resize(target, 0);
    }
}

struct EiattrRecord<'a> {
    fmt: u8,
    attr: u8,
    raw: &'a [u8],
}

fn parse_eiattr_records(raw: &[u8]) -> Option<Vec<EiattrRecord<'_>>> {
    let mut records = Vec::new();
    let mut o = 0usize;
    while o < raw.len() {
        if o + 4 > raw.len() {
            return None;
        }
        let fmt = raw[o];
        let attr = raw[o + 1];
        let rec_len = match fmt {
            1 | 2 | 3 => 4,
            4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
            _ => return None,
        };
        if o + rec_len > raw.len() {
            return None;
        }
        records.push(EiattrRecord {
            fmt,
            attr,
            raw: &raw[o..o + rec_len],
        });
        o += rec_len;
    }
    Some(records)
}

fn filter_global_nvinfo(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let records = parse_eiattr_records(raw)?;
    let mut out = Vec::with_capacity(raw.len());
    for rec in records {
        // Global .nv.info carries per-symbol EIATTR_FRAME_SIZE (0x11),
        // EIATTR_MIN_STACK_SIZE (0x12), EIATTR_MAX_STACK_SIZE (0x23), and
        // EIATTR_REGCOUNT (0x2f) as (u32 sym_idx, u32 val).
        if rec.fmt == 4
            && rec.raw.len() == 12
            && matches!(rec.attr, 0x11 | 0x12 | 0x23 | 0x2f)
        {
            let sym_idx =
                u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]) as usize;
            if dead_syms.contains(&sym_idx) {
                continue;
            }
        }
        out.extend_from_slice(rec.raw);
    }
    Some(out)
}

fn is_direct_callgraph_sentinel(a: u32, b: u32) -> bool {
    a == 0 && b == 0xffff_ffff
}

fn filter_callgraph(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    if raw.len() % 8 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.chunks_exact(8) {
        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if is_direct_callgraph_sentinel(a, b) {
            out.extend_from_slice(chunk);
            continue;
        }
        // Any other sentinel (including 0xffff_fffe CG_PROTO and 0xffff_fffd CG_ICALL)
        // introduces subsections whose payloads hold .strtab byte offsets rather than
        // symbol indices; fall back to passthrough instead of corrupting offsets.
        if a == 0 || b >= 0xffff_fff0 {
            return None;
        }
        if dead_syms.contains(&(a as usize)) || dead_syms.contains(&(b as usize)) {
            continue;
        }
        out.extend_from_slice(chunk);
    }
    Some(out)
}

struct Sym<'a> {
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
    name: &'a [u8],
}

struct PrunableLayout<'a> {
    sec_names: Vec<&'a [u8]>,
    symtab_idx: usize,
    strtab_idx: usize,
    syms: Vec<Sym<'a>>,
    keep_text: BTreeSet<usize>,
}

fn callee_text_section(syms: &[Sym<'_>], sec_names: &[&[u8]], sym_idx: usize) -> Option<usize> {
    let sym = syms.get(sym_idx)?;
    let shx = sym.shndx as usize;
    (shx > 0 && shx < sec_names.len() && sec_names[shx].starts_with(b".text.")).then_some(shx)
}

fn parse_prunable_layout<'a>(
    elf: &'a Elf<'a>,
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<PrunableLayout<'a>>> {
    let image = elf.image;
    let machine = number(image, 18, 2)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if machine != EM_CUDA
        || phnum == 0
        || phentsize != 56
        || elf.sections.len() >= SHN_LORESERVE as usize
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Ok(None);
    }

    // Verify standard NVIDIA segment invariants (vaddr == paddr == 0, RX/RW PT_LOAD + PT_PHDR).
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_flags = number(image, p + 4, 4)? as u32;
        let p_vaddr = number(image, p + 16, 8)?;
        let p_paddr = number(image, p + 24, 8)?;
        if p_vaddr != 0 || p_paddr != 0 {
            return Ok(None);
        }
        match p_type {
            PT_PHDR => {}
            PT_LOAD if p_flags == 5 || p_flags == 6 => {}
            _ => return Ok(None),
        }
    }

    let mut sec_names: Vec<&[u8]> = Vec::with_capacity(elf.sections.len());
    let mut text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut symtab_idx: Option<usize> = None;
    for (si, s) in elf.sections.iter().enumerate() {
        if s.addr != 0 || (s.align != 0 && (!s.align.is_power_of_two() || s.align > MAX_SECTION_ALIGN)) {
            return Ok(None);
        }
        let name = elf.string(elf.names, s.name)?;
        if si > 0 && name.is_empty() {
            return Ok(None);
        }
        // Mercury sections (including .nv.merc.symtab) and .nv.prototype carry their own
        // section indices or .strtab offsets that pruning does not rewrite.
        if is_mercury_section(s, name) || s.kind == SHT_CUDA_PROTOTYPE || name == b".nv.prototype" {
            return Ok(None);
        }
        sec_names.push(name);
        if let Some(rest) = name.strip_prefix(b".text.") {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            text_by_fn.insert(fn_name, si);
        } else if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Ok(None);
            }
            symtab_idx = Some(si);
        }
    }

    if text_by_fn.len() <= keep_functions.len() {
        return Ok(None);
    }
    let Some(symtab_idx) = symtab_idx else {
        return Ok(None);
    };
    let symtab_sec = &elf.sections[symtab_idx];
    let strtab_idx = symtab_sec.link;
    if strtab_idx == 0
        || strtab_idx >= elf.sections.len()
        || elf.sections[strtab_idx].kind != SHT_STRTAB
        || symtab_sec.stride != 24
        || symtab_sec.size % 24 != 0
    {
        return Ok(None);
    }

    // Compacting .strtab shifts string offsets; bail if any other non-debug section links to it.
    for (si, s) in elf.sections.iter().enumerate() {
        if si != symtab_idx && s.link == strtab_idx && !is_debug_section(sec_names[si]) {
            return Ok(None);
        }
    }

    let mut keep_text: BTreeSet<usize> = BTreeSet::new();
    for &fn_name in keep_functions {
        let Some(&si) = text_by_fn.get(fn_name) else {
            return Ok(None);
        };
        keep_text.insert(si);
    }

    // Parse all .symtab entries while preserving their original indices.
    let sym_bytes = elf.contents(symtab_idx)?;
    let mut syms: Vec<Sym<'_>> = Vec::with_capacity(sym_bytes.len() / 24);
    for chunk in sym_bytes.chunks_exact(24) {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_other = chunk[5];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        if st_shndx == SHN_XINDEX {
            return Ok(None);
        }
        let st_value = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let st_size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let name = elf.string(strtab_idx, st_name)?;
        syms.push(Sym {
            info: st_info,
            other: st_other,
            shndx: st_shndx,
            value: st_value,
            size: st_size,
            name,
        });
    }

    Ok(Some(PrunableLayout {
        sec_names,
        symtab_idx,
        strtab_idx,
        syms,
        keep_text,
    }))
}

fn compute_reachable_text(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
) -> ExportResult<Option<BTreeSet<usize>>> {
    let mut keep_text = layout.keep_text.clone();
    let sec_names = &layout.sec_names;
    let syms = &layout.syms;

    // Retain any .text.* section referenced by non-debug relocation tables (e.g. .rel.nv.constant4).
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind != SHT_REL && s.kind != SHT_RELA {
            continue;
        }
        let target = s.info as usize;
        if target < sec_names.len() && is_debug_section(sec_names[target]) {
            continue;
        }
        if is_debug_section(sec_names[si]) {
            continue;
        }
        let stride = if s.kind == SHT_REL { 16 } else { 24 };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Ok(None);
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if let Some(shx) = callee_text_section(syms, sec_names, r_sym) {
                keep_text.insert(shx);
            }
        }
    }

    // Build direct-call edges from .nv.callgraph; bail if prototype/icall subsections appear.
    let mut cg_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind != SHT_CUDA_CALLGRAPH {
            continue;
        }
        let raw = elf.contents(si)?;
        if raw.len() % 8 != 0 {
            return Ok(None);
        }
        for chunk in raw.chunks_exact(8) {
            let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            if is_direct_callgraph_sentinel(a, b) {
                continue;
            }
            if a == 0 || b >= 0xffff_fff0 {
                return Ok(None);
            }
            let (a, b) = (a as usize, b as usize);
            if a >= syms.len() || b >= syms.len() {
                return Ok(None);
            }
            cg_edges.entry(a).or_default().push(b);
        }
    }

    // Map .text.<fn> section index -> its .nv.info.<fn> section index (for EIATTR_EXTERNS).
    let mut info_for_text: BTreeMap<usize, usize> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind == SHT_CUDA_INFO && sec_names[si].starts_with(b".nv.info.") {
            let target = s.info as usize;
            if target > 0 && target < sec_names.len() {
                info_for_text.insert(target, si);
            }
        }
    }

    // Transitive closure over .nv.callgraph and per-function EIATTR_EXTERNS (0x0f).
    loop {
        let mut added = false;
        let mut new_secs = Vec::new();
        for (sym_idx, sym) in syms.iter().enumerate() {
            if !keep_text.contains(&(sym.shndx as usize)) {
                continue;
            }
            if let Some(callees) = cg_edges.get(&sym_idx) {
                for &callee in callees {
                    if let Some(shx) = callee_text_section(syms, sec_names, callee) {
                        new_secs.push(shx);
                    }
                }
            }
        }
        for &text_si in &keep_text {
            let Some(&info_si) = info_for_text.get(&text_si) else {
                continue;
            };
            let Some(records) = parse_eiattr_records(elf.contents(info_si)?) else {
                return Ok(None);
            };
            for rec in records {
                if rec.fmt == 4 && rec.attr == 0x0f {
                    let payload = &rec.raw[4..];
                    if payload.len() % 4 != 0 {
                        return Ok(None);
                    }
                    for chunk in payload.chunks_exact(4) {
                        let ext_sym =
                            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                        if let Some(shx) = callee_text_section(syms, sec_names, ext_sym) {
                            new_secs.push(shx);
                        }
                    }
                }
            }
        }
        for shx in new_secs {
            if keep_text.insert(shx) {
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    Ok(Some(keep_text))
}

fn emit_pruned_cubin(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
    keep_text: &BTreeSet<usize>,
) -> ExportResult<Option<Vec<u8>>> {
    let sec_names = &layout.sec_names;
    let symtab_idx = layout.symtab_idx;
    let strtab_idx = layout.strtab_idx;
    let syms = &layout.syms;

    // Drop dead .text.* sections, debug sections, and any section whose sh_info targets a dropped section.
    let mut keep_sec = vec![true; elf.sections.len()];
    for (si, name) in sec_names.iter().enumerate().skip(1) {
        if is_debug_section(name) {
            keep_sec[si] = false;
        } else if name.starts_with(b".text.") && !keep_text.contains(&si) {
            keep_sec[si] = false;
        }
    }
    loop {
        let mut changed = false;
        for (si, s) in elf.sections.iter().enumerate().skip(1) {
            if !keep_sec[si] {
                continue;
            }
            if sh_info_is_section(s, sec_names[si]) {
                let target = s.info as usize;
                if target > 0 && target < keep_sec.len() && !keep_sec[target] {
                    keep_sec[si] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if !keep_sec[symtab_idx]
        || !keep_sec[strtab_idx]
        || !keep_sec[elf.names]
        || keep_sec.iter().all(|&k| k)
    {
        return Ok(None);
    }

    let mut old_to_new_sec: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut new_secs_old_idx: Vec<usize> = Vec::new();
    for (si, &keep) in keep_sec.iter().enumerate() {
        if keep {
            old_to_new_sec[si] = Some(new_secs_old_idx.len());
            new_secs_old_idx.push(si);
        }
    }

    // Rebuild .shstrtab with surviving section names.
    let mut shstr_buf = vec![0u8];
    let mut new_sec_name_off = vec![0u32; elf.sections.len()];
    for &old_si in &new_secs_old_idx {
        let name = sec_names[old_si];
        if !name.is_empty() {
            new_sec_name_off[old_si] = shstr_buf.len() as u32;
            shstr_buf.extend_from_slice(name);
            shstr_buf.push(0);
        }
    }

    // Rebuild .symtab (keeping exact symbol indices) and compact .strtab.
    let mut str_buf = vec![0u8];
    let mut str_cache: BTreeMap<&[u8], u32> = BTreeMap::new();
    str_cache.insert(b"", 0);
    fn add_str<'a>(
        str_buf: &mut Vec<u8>,
        str_cache: &mut BTreeMap<&'a [u8], u32>,
        name: &'a [u8],
    ) -> u32 {
        if let Some(&off) = str_cache.get(name) {
            return off;
        }
        let off = str_buf.len() as u32;
        str_buf.extend_from_slice(name);
        str_buf.push(0);
        str_cache.insert(name, off);
        off
    }

    let mut dead_syms: BTreeSet<usize> = BTreeSet::new();
    let mut new_symtab = Vec::with_capacity(syms.len() * 24);
    for (idx, sym) in syms.iter().enumerate() {
        let mut entry = [0u8; 24];
        if idx == 0 {
            new_symtab.extend_from_slice(&entry);
            continue;
        }
        if sym.shndx == 0 || sym.shndx >= SHN_LORESERVE {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, sym.shndx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else if let Some(new_shx) = old_to_new_sec.get(sym.shndx as usize).copied().flatten() {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, new_shx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else {
            // Preserve local/global binding so symtab.sh_info stays valid; clear type, section, and name.
            dead_syms.insert(idx);
            entry[4] = sym.info & 0xf0;
        }
        new_symtab.extend_from_slice(&entry);
    }

    // Prepare payloads for surviving sections.
    let mut payloads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for &old_si in &new_secs_old_idx {
        let s = &elf.sections[old_si];
        if old_si == 0 || s.kind == SHT_NOBITS {
            continue;
        }
        if old_si == elf.names {
            payloads.insert(old_si, std::mem::take(&mut shstr_buf));
        } else if old_si == strtab_idx {
            payloads.insert(old_si, std::mem::take(&mut str_buf));
        } else if old_si == symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_symtab));
        } else if s.kind == SHT_CUDA_INFO && sec_names[old_si] == b".nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        }
    }

    // Partition surviving sections into non-ALLOC, RX PT_LOAD, and RW PT_LOAD.
    let mut non_alloc = Vec::new();
    let mut rx_alloc = Vec::new();
    let mut rw_alloc = Vec::new();
    for &old_si in &new_secs_old_idx {
        if old_si == 0 {
            continue;
        }
        let s = &elf.sections[old_si];
        if (s.flags & SHF_ALLOC) == 0 {
            non_alloc.push(old_si);
        } else if (s.flags & SHF_WRITE) != 0 {
            rw_alloc.push(old_si);
        } else {
            if s.kind == SHT_NOBITS {
                return Ok(None);
            }
            rx_alloc.push(old_si);
        }
    }

    let mut out = vec![0u8; 64];
    let mut new_offsets = vec![0usize; elf.sections.len()];
    let mut new_sizes = vec![0usize; elf.sections.len()];

    let place = |old_si: usize,
                 out: &mut Vec<u8>,
                 new_offsets: &mut [usize],
                 new_sizes: &mut [usize]|
     -> ExportResult<()> {
        let s = &elf.sections[old_si];
        let align = s.align.max(1) as usize;
        if s.kind == SHT_NOBITS {
            new_offsets[old_si] = out.len().next_multiple_of(align);
            new_sizes[old_si] = s.size;
            return Ok(());
        }
        pad_to(out, align);
        new_offsets[old_si] = out.len();
        if let Some(owned) = payloads.get(&old_si) {
            new_sizes[old_si] = owned.len();
            out.extend_from_slice(owned);
        } else {
            let slice = elf.contents(old_si)?;
            new_sizes[old_si] = slice.len();
            out.extend_from_slice(slice);
        }
        Ok(())
    };

    for &old_si in &non_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    let rx_align = rx_alloc
        .iter()
        .map(|&si| elf.sections[si].align.max(1) as usize)
        .max()
        .unwrap_or(8)
        .max(8);
    pad_to(&mut out, rx_align);
    let rx_start = out.len();
    for &old_si in &rx_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }
    let rx_end = out.len();

    let has_rw = !rw_alloc.is_empty();
    let mut rw_start = 0usize;
    let mut rw_filesz = 0usize;
    let mut rw_memsz = 0usize;
    let mut rw_align = 8usize;
    if has_rw {
        rw_align = rw_alloc
            .iter()
            .map(|&si| elf.sections[si].align.max(1) as usize)
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rw_align);
        rw_start = out.len();
        for &old_si in &rw_alloc {
            if elf.sections[old_si].kind != SHT_NOBITS {
                place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
            }
        }
        rw_filesz = out.len() - rw_start;
        let mut mem_cur = out.len();
        for &old_si in &rw_alloc {
            let s = &elf.sections[old_si];
            if s.kind == SHT_NOBITS {
                mem_cur = mem_cur.next_multiple_of(s.align.max(1) as usize);
                new_offsets[old_si] = mem_cur;
                new_sizes[old_si] = s.size;
                mem_cur += s.size;
            }
        }
        rw_memsz = mem_cur - rw_start;
    }

    // Section header table.
    pad_to(&mut out, 8);
    let new_shoff = out.len();
    for &old_si in &new_secs_old_idx {
        let mut sh = [0u8; 64];
        if old_si != 0 {
            let s = &elf.sections[old_si];
            let sh_link = if s.link == 0 {
                0
            } else {
                let Some(mapped) = old_to_new_sec.get(s.link).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            };
            let sh_info = if sh_info_is_section(s, sec_names[old_si]) {
                if s.info == 0 {
                    0
                } else {
                    let Some(mapped) = old_to_new_sec.get(s.info as usize).copied().flatten() else {
                        return Ok(None);
                    };
                    mapped as u32
                }
            } else if s.kind == SHT_SYMTAB || sec_names[old_si].starts_with(b".text.") {
                s.info
            } else if s.info != 0 {
                // Bail on unrecognized non-zero sh_info rather than emitting a stale index.
                return Ok(None);
            } else {
                0
            };
            put(&mut sh, 0, new_sec_name_off[old_si] as u64, 4);
            put(&mut sh, 4, s.kind as u64, 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 16, s.addr, 8);
            put(&mut sh, 24, new_offsets[old_si] as u64, 8);
            put(&mut sh, 32, new_sizes[old_si] as u64, 8);
            put(&mut sh, 40, sh_link as u64, 4);
            put(&mut sh, 44, sh_info as u64, 4);
            put(&mut sh, 48, s.align, 8);
            put(&mut sh, 56, s.stride as u64, 8);
        }
        out.extend_from_slice(&sh);
    }

    // Program header table at the end, matching NVIDIA's layout.
    pad_to(&mut out, 8);
    let new_phoff = out.len();
    let new_phnum: usize = if has_rw { 4 } else { 3 };
    let ph_bytes = new_phnum * 56;
    let push_ph = |out: &mut Vec<u8>,
                   p_type: u32,
                   p_flags: u32,
                   off: usize,
                   filesz: usize,
                   memsz: usize,
                   align: usize| {
        let mut ph = [0u8; 56];
        put(&mut ph, 0, p_type as u64, 4);
        put(&mut ph, 4, p_flags as u64, 4);
        put(&mut ph, 8, off as u64, 8);
        put(&mut ph, 32, filesz as u64, 8);
        put(&mut ph, 40, memsz as u64, 8);
        put(&mut ph, 48, align as u64, 8);
        out.extend_from_slice(&ph);
    };
    push_ph(&mut out, PT_PHDR, 5, new_phoff, ph_bytes, ph_bytes, 8);
    push_ph(
        &mut out,
        PT_LOAD,
        5,
        rx_start,
        rx_end - rx_start,
        rx_end - rx_start,
        rx_align,
    );
    if has_rw {
        push_ph(
            &mut out, PT_LOAD, 6, rw_start, rw_filesz, rw_memsz, rw_align,
        );
    }
    push_ph(&mut out, PT_LOAD, 5, new_phoff, ph_bytes, ph_bytes, 8);

    // Patch ELF64 header.
    out[..64].copy_from_slice(&elf.image[..64]);
    let new_shstrndx = old_to_new_sec[elf.names].unwrap();
    put(&mut out, 32, new_phoff as u64, 8);
    put(&mut out, 40, new_shoff as u64, 8);
    put(&mut out, 54, 56, 2);
    put(&mut out, 56, new_phnum as u64, 2);
    put(&mut out, 58, 64, 2);
    put(&mut out, 60, new_secs_old_idx.len() as u64, 2);
    put(&mut out, 62, new_shstrndx as u64, 2);
    Ok(Some(out))
}

fn validate_pruned_cubin(image: &[u8]) -> ExportResult<()> {
    let elf = Elf::parse(image)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if phentsize != 56
        || phnum == 0
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Err(invalid("pruned cubin has invalid program header table"));
    }
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_offset = number(image, p + 8, 8)? as usize;
        let p_filesz = number(image, p + 32, 8)? as usize;
        let p_memsz = number(image, p + 40, 8)? as usize;
        let p_align = number(image, p + 48, 8)? as usize;
        if p_filesz > p_memsz
            || p_offset
                .checked_add(p_filesz)
                .is_none_or(|end| end > image.len())
            || p_align == 0
            || !p_align.is_power_of_two()
            || p_offset % p_align != 0
        {
            return Err(invalid("pruned cubin has invalid program header extent"));
        }
    }

    let mut symtab_idx = None;
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = elf.string(elf.names, s.name)?;
        if s.kind != SHT_NOBITS {
            elf.contents(si)?;
            let align = s.align.max(1) as usize;
            if s.offset % align != 0 {
                return Err(invalid("pruned cubin section violates alignment"));
            }
        }
        if s.link >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_link out of bounds"));
        }
        if sh_info_is_section(s, name) && s.info != 0 && (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_info out of bounds"));
        }
        if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate symbol tables"));
            }
            symtab_idx = Some(si);
        }
    }

    let symtab_idx =
        symtab_idx.ok_or_else(|| invalid("pruned cubin is missing a symbol table"))?;
    let symtab = &elf.sections[symtab_idx];
    let strtab_idx = symtab.link;
    if symtab.stride != 24 || symtab.size % 24 != 0 {
        return Err(invalid("pruned cubin has invalid symbol table geometry"));
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let sym_count = sym_bytes.len() / 24;
    let mut zeroed_syms = vec![false; sym_count];
    for (idx, chunk) in sym_bytes.chunks_exact(24).enumerate() {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        elf.string(strtab_idx, st_name)?;
        if st_shndx != 0 && st_shndx < SHN_LORESERVE && (st_shndx as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin symbol st_shndx out of bounds"));
        }
        if idx > 0 && st_name == 0 && (st_info & 0x0f) == 0 && st_shndx == 0 {
            zeroed_syms[idx] = true;
        }
    }

    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        if s.kind != SHT_REL && s.kind != SHT_RELA {
            continue;
        }
        if s.link != symtab_idx || (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin relocation header is out of bounds"));
        }
        let stride = if s.kind == SHT_REL { 16 } else { 24 };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Err(invalid("pruned cubin relocation table is misaligned"));
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if r_sym >= sym_count || zeroed_syms[r_sym] {
                return Err(invalid("pruned cubin relocation targets dropped symbol"));
            }
        }
    }

    Ok(())
}

/// Strip debug sections and assertion filenames, then compact out unreferenced
/// kernel sections when the cubin follows standard NVIDIA ELF64 layout.
///
/// Standalone modules (`keep_functions` empty) and cubins with stripped section
/// names, missing program headers, Mercury sections, indirect-call metadata, or
/// non-standard segment layouts are returned debug-stripped without structural
/// pruning.
pub(crate) fn strip_and_prune(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Vec<u8>> {
    let clean = strip_debug(image)?;
    if keep_functions.is_empty() {
        return Ok(clean);
    }
    match try_prune_unused_kernels(&clean, keep_functions)? {
        Some(pruned) => {
            validate_pruned_cubin(&pruned)?;
            Ok(pruned)
        }
        None => Ok(clean),
    }
}

fn try_prune_unused_kernels(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<Vec<u8>>> {
    let elf = Elf::parse(image)?;
    let Some(layout) = parse_prunable_layout(&elf, keep_functions)? else {
        return Ok(None);
    };
    let Some(keep_text) = compute_reachable_text(&elf, &layout)? else {
        return Ok(None);
    };
    emit_pruned_cubin(&elf, &layout, &keep_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubin() -> Vec<u8> {
        let names = b"\0.strtab\0.symtab\0.text.descriptive_kernel\0.shstrtab\0.nv.global\0.debug_info\0.nv.info.descriptive_kernel\0";
        let strings = b"\0/private/source/descriptive_kernel\0weight_layout\0__assertfail\0.nv.reservedSmem.offset0\0";
        let find =
            |data: &[u8], name: &[u8]| data.windows(name.len()).position(|w| w == name).unwrap();
        let mut symbols = vec![0; 24];
        for (name, kind, index, size) in [
            (b"/private/source".as_slice(), 4u8, 0xfff1u64, 0),
            (b"descriptive_kernel", 0x12, 3, 16),
            (b"weight_layout", 0x11, 5, 8),
            (b"__assertfail", 0x12, 0, 0),
            (b".nv.reservedSmem.offset0", 0x11, 5, 8),
        ] {
            let mut symbol = vec![0; 24];
            put(&mut symbol, 0, find(strings, name) as u64, 4);
            symbol[4] = kind;
            put(&mut symbol, 6, index, 2);
            put(&mut symbol, 16, size, 8);
            symbols.extend(symbol);
        }
        let entries = [
            (b"".as_slice(), 0, 0, vec![], 0, 0),
            (b".strtab", 3, 0, strings.to_vec(), 0, 0),
            (b".symtab", 2, 0, symbols, 1, 24),
            (b".text.descriptive_kernel", 1, 6, (0..16).collect(), 0, 0),
            (b".shstrtab", 3, 0, names.to_vec(), 0, 0),
            (b".nv.global", 1, 3, b"constant".to_vec(), 0, 0),
            (b".debug_info", 1, 0, b"/private/kernel.py\0".to_vec(), 0, 0),
            (
                b".nv.info.descriptive_kernel",
                0x70000000,
                0,
                b"cuda metadata".to_vec(),
                2,
                0,
            ),
        ];
        let mut image = vec![0; 64 + entries.len() * 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 40, 64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, entries.len() as u64, 2);
        put(&mut image, 62, 4, 2);
        for (i, (name, kind, flags, data, link, stride)) in entries.iter().enumerate() {
            let p = 64 + i * 64;
            put(
                &mut image,
                p,
                if name.is_empty() {
                    0
                } else {
                    find(names, name) as u64
                },
                4,
            );
            put(&mut image, p + 4, *kind, 4);
            put(&mut image, p + 8, *flags, 8);
            let offset = image.len();
            put(&mut image, p + 24, offset as u64, 8);
            put(&mut image, p + 32, data.len() as u64, 8);
            put(&mut image, p + 40, *link, 4);
            put(&mut image, p + 56, *stride, 8);
            image.extend(data);
        }
        image
    }
    #[test]
    fn debug_stripping_preserves_executable_layout_and_symbol_names() {
        let original = cubin();
        let clean = strip_debug(&original).unwrap();
        for name in [b"descriptive_kernel".as_slice(), b"weight_layout"] {
            assert!(clean.windows(name.len()).any(|bytes| bytes == name));
        }
        assert_eq!(global_symbols(&clean).unwrap(), vec![".nv.reservedSmem.offset0", "weight_layout"]);
        let before = Elf::parse(&original).unwrap();
        let after = Elf::parse(&clean).unwrap();
        for i in [1, 2, 3, 4, 5, 7] {
            assert_eq!(before.contents(i).unwrap(), after.contents(i).unwrap());
            assert_eq!(before.sections[i].offset, after.sections[i].offset);
        }
        assert_eq!(after.sections[6].size, 0);
        assert!(clean[before.sections[6].offset..before.sections[6].offset + before.sections[6].size]
            .iter().all(|byte| *byte == 0));
    }
    #[test]
    fn debug_stripping_redacts_embedded_assertion_filenames() {
        let mut image = cubin();
        let symbol = image
            .windows(13)
            .position(|w| w == b"weight_layout")
            .unwrap();
        image[symbol..symbol + 13].copy_from_slice(b"assertFile_1\0");
        assert!(
            strip_debug(&image)
                .unwrap_err()
                .to_string()
                .contains("terminated string")
        );
        let start = Elf::parse(&image).unwrap().sections[5].offset;
        image[start..start + 8].copy_from_slice(b"/tmp/a\0\0");
        let clean = strip_debug(&image).unwrap();
        assert_eq!(&clean[start..start + 8], b"kernel\0\0");
    }

    #[test]
    fn assertion_source_redaction_preserves_size_and_termination() {
        for size in 1..20 {
            let mut source = vec![b'x'; size];
            source[size - 1] = 0;
            let clean = strip_global_source("assertFile_1", &source).unwrap();
            assert_eq!(clean.len(), size);
            assert_eq!(*clean.last().unwrap(), 0);
            assert!(clean.starts_with(&b"kernel"[..6.min(size - 1)]));
        }
        assert!(strip_global_source("assertFile_1", b"unterminated").is_err());
        assert_eq!(
            strip_global_source("other", b"/private/file").unwrap(),
            b"/private/file"
        );
    }

    #[derive(Default)]
    struct FixtureOptions {
        use_externs_attr: bool,
        extra_section: Option<(Vec<u8>, u32, u64, u32, u32, u64, u64, Vec<u8>)>,
        extra_callgraph_pair: Option<(u32, u32)>,
        corrupt_live_info: bool,
        rw_nobits_align: Option<u64>,
    }

    fn multi_kernel_cubin_with(opts: FixtureOptions) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab
        // 4: .nv.info (global)
        // 5: .nv.callgraph
        // 6: .nv.info.live_kernel (info=10)
        // 7: .nv.info.helper_fn (info=11)
        // 8: .nv.info.dead_kernel (info=12)
        // 9: .nv.constant0.live_kernel (info=10)
        // 10: .text.live_kernel
        // 11: .text.helper_fn
        // 12: .text.dead_kernel
        // 13: .nv.constant0.dead_kernel (info=12)
        // 14: .nv.global (RW)
        // 15: .debug_info
        // 16: optional extra section
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");

        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        for (name_off, info, shndx, sz) in [
            (sym_live, 0x12u8, 10u16, 64u64),   // sym 1
            (sym_helper, 0x12u8, 11u16, 32u64), // sym 2
            (sym_dead, 0x12u8, 12u16, 4096u64), // sym 3
            (sym_glob, 0x11u8, 14u16, 16u64),   // sym 4
        ] {
            let mut e = [0u8; 24];
            put(&mut e, 0, name_off as u64, 4);
            e[4] = info;
            put(&mut e, 6, shndx as u64, 2);
            put(&mut e, 16, sz, 8);
            symtab.extend_from_slice(&e);
        }

        // Global .nv.info with EIATTR_REGCOUNT (0x2f) for sym 1 (live) and sym 3 (dead).
        let mut global_info = Vec::new();
        for (sym_i, regs) in [(1u32, 32u32), (3u32, 64u32)] {
            global_info.extend_from_slice(&[4, 0x2f, 8, 0]);
            global_info.extend_from_slice(&sym_i.to_le_bytes());
            global_info.extend_from_slice(&regs.to_le_bytes());
        }

        // Either wire live_kernel -> helper_fn through .nv.callgraph OR through EIATTR_EXTERNS (0x0f).
        let mut callgraph = Vec::new();
        if !opts.use_externs_attr {
            callgraph.extend_from_slice(&1u32.to_le_bytes());
            callgraph.extend_from_slice(&2u32.to_le_bytes());
        }
        // Dead edge: dead_kernel -> dead_kernel
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        // Direct-call sentinel entry
        callgraph.extend_from_slice(&0u32.to_le_bytes());
        callgraph.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        if let Some((a, b)) = opts.extra_callgraph_pair {
            callgraph.extend_from_slice(&a.to_le_bytes());
            callgraph.extend_from_slice(&b.to_le_bytes());
        }

        let mut live_info = Vec::new();
        if opts.corrupt_live_info {
            // Unrecognized EIFMT byte placed before EIATTR_EXTERNS.
            live_info.extend_from_slice(&[0x99, 0x01, 0x00, 0x00]);
        }
        if opts.use_externs_attr {
            live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            live_info.extend_from_slice(&2u32.to_le_bytes());
        } else {
            live_info.extend_from_slice(&[3, 0x19, 0x10, 0]);
        }

        let mut name_offs = vec![
            0,
            add_sh(b".shstrtab"),
            add_sh(b".strtab"),
            add_sh(b".symtab"),
            add_sh(b".nv.info"),
            add_sh(b".nv.callgraph"),
            add_sh(b".nv.info.live_kernel"),
            add_sh(b".nv.info.helper_fn"),
            add_sh(b".nv.info.dead_kernel"),
            add_sh(b".nv.constant0.live_kernel"),
            add_sh(b".text.live_kernel"),
            add_sh(b".text.helper_fn"),
            add_sh(b".text.dead_kernel"),
            add_sh(b".nv.constant0.dead_kernel"),
            add_sh(b".nv.global"),
            add_sh(b".debug_info"),
        ];

        let (rw_kind, rw_align, rw_payload) = match opts.rw_nobits_align {
            Some(align) => (SHT_NOBITS, align, vec![]),
            None => (1u32, 8u64, vec![0x55; 16]),
        };

        let mut payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            global_info,
            callgraph,
            live_info,
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            vec![0xaa; 64],
            vec![0x11; 64],
            vec![0x22; 32],
            vec![0xdd; 4096],
            vec![0xcc; 256],
            rw_payload,
            b"/tmp/private.cu\0".to_vec(),
        ];

        // (kind, flags, link, info, align, stride, explicit_size)
        let mut meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>)> = vec![
            (0, 0, 0, 0, 0, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 10, 4, 0, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 11, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 12, 4, 0, None),
            (1, SHF_ALLOC, 0, 10, 4, 0, None),
            (1, SHF_ALLOC | 4, 3, (32 << 24) | 1, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (16 << 24) | 2, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (64 << 24) | 3, 128, 0, None),
            (1, SHF_ALLOC, 0, 12, 4, 0, None),
            (
                rw_kind,
                SHF_ALLOC | SHF_WRITE,
                0,
                0,
                rw_align,
                0,
                opts.rw_nobits_align.map(|_| 16),
            ),
            (1, 0, 0, 0, 1, 0, None),
        ];

        if let Some((ename, kind, flags, link, info, align, stride, data)) = opts.extra_section {
            let off = payloads[1].len() as u32;
            payloads[1].extend_from_slice(&ename);
            payloads[1].push(0);
            name_offs.push(off);
            let explicit_size = (kind == SHT_NOBITS).then_some(32);
            payloads.push(if kind == SHT_NOBITS { vec![] } else { data });
            meta.push((kind, flags, link, info, align, stride, explicit_size));
        }

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            let align = meta[i].4.max(1) as usize;
            if meta[i].0 == SHT_NOBITS {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        let rw_filesz = if opts.rw_nobits_align.is_some() { 0 } else { 16 };
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, 5u32, phoff, 4 * 56, 4 * 56),
            (PT_LOAD, 5, offsets[9], offsets[14] - offsets[9], offsets[14] - offsets[9]),
            (PT_LOAD, 6, offsets[14], rw_filesz, 16),
            (PT_LOAD, 5, phoff, 4 * 56, 4 * 56),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 4, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn multi_kernel_cubin(use_externs_attr: bool) -> Vec<u8> {
        multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr,
            ..Default::default()
        })
    }

    #[test]
    fn pruning_removes_dead_kernels_and_keeps_callees_and_globals() {
        for use_externs in [false, true] {
            let original = multi_kernel_cubin(use_externs);
            let keep = BTreeSet::from(["live_kernel"]);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 4000);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(11).any(|w| w == b".debug_info"));

            let elf = Elf::parse(&pruned).unwrap();
            let names: BTreeSet<String> = elf
                .sections
                .iter()
                .map(|s| {
                    std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert!(names.contains(".text.live_kernel"));
            assert!(names.contains(".text.helper_fn"));
            assert!(names.contains(".nv.info.live_kernel"));
            assert!(names.contains(".nv.constant0.live_kernel"));
            assert!(names.contains(".nv.global"));
            assert!(!names.contains(".text.dead_kernel"));
            assert!(!names.contains(".nv.info.dead_kernel"));
            assert!(!names.contains(".nv.constant0.dead_kernel"));

            // Verify live companion sh_info remapped to the new .text.live_kernel section index.
            let live_text_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".text.live_kernel")
                .unwrap();
            let live_c0_si = elf
                .sections
                .iter()
                .position(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.constant0.live_kernel"
                })
                .unwrap();
            assert_eq!(elf.sections[live_c0_si].info as usize, live_text_si);

            // Verify RX PT_LOAD aligns to .text.* alignment so (sh_offset - p_offset) % sh_align == 0.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let rx_off = number(&pruned, phoff + 56 + 8, 8).unwrap() as usize;
            let rx_align = number(&pruned, phoff + 56 + 48, 8).unwrap() as usize;
            assert_eq!(rx_align, 128);
            assert_eq!(rx_off % 128, 0);
            assert_eq!((elf.sections[live_text_si].offset - rx_off) % 128, 0);

            // Global .nv.info keeps sym 1 (live) and drops sym 3 (dead).
            let ginfo_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.info")
                .unwrap();
            assert_eq!(elf.contents(ginfo_si).unwrap().len(), 12);
            // Global symbol remains intact and discoverable.
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
        }
    }

    #[test]
    fn pruning_preserves_debug_prefixed_kernel_sections() {
        let mut image = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            extra_section: Some((
                b".rela.debug_info".to_vec(),
                SHT_RELA,
                0,
                3,
                15,
                8,
                24,
                vec![0; 24],
            )),
            ..Default::default()
        });
        // Rename the live symbol and its sections without shifting string table offsets.
        for entry in image.split_mut(|&byte| byte == 0) {
            if entry.ends_with(b"live_kernel") {
                let start = entry.len() - b"live_kernel".len();
                entry[start..].copy_from_slice(b"debug_tiles");
            }
        }

        let clean = strip_debug(&image).unwrap();
        let stripped = Elf::parse(&clean).unwrap();
        assert_eq!(stripped.sections[15].size, 0);
        assert_eq!(stripped.sections[16].size, 0);

        let pruned = strip_and_prune(&image, &BTreeSet::from(["debug_tiles"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let contents = |name: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == name)
                .map(|i| elf.contents(i).unwrap())
        };
        assert_eq!(contents(b".text.debug_tiles").unwrap(), &[0x11; 64]);
        assert_eq!(contents(b".nv.constant0.debug_tiles").unwrap(), &[0xaa; 64]);
        // Only the kernel's .nv.info entry references this helper.
        assert_eq!(contents(b".text.helper_fn").unwrap(), &[0x22; 32]);
        assert!(contents(b".text.dead_kernel").is_none());
        assert!(contents(b".debug_info").is_none());
    }

    #[test]
    fn pruning_preserves_standalone_and_no_phdr_modules() {
        let original = multi_kernel_cubin(false);
        let standalone = strip_and_prune(&original, &BTreeSet::new()).unwrap();
        assert_eq!(standalone, strip_debug(&original).unwrap());

        let no_phdr = cubin();
        let kept = strip_and_prune(&no_phdr, &BTreeSet::from(["descriptive_kernel"])).unwrap();
        assert_eq!(kept, strip_debug(&no_phdr).unwrap());
    }

    #[test]
    fn pruning_falls_back_on_mercury_sections_and_unrecognized_sh_info() {
        let keep = BTreeSet::from(["live_kernel"]);

        let mercury = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.symtab".to_vec(),
                SHT_CUDA_MERC_SYMTAB,
                SHF_CUDA_MERCURY,
                2,
                1,
                8,
                24,
                vec![0u8; 24],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&mercury, &keep).unwrap(),
            strip_debug(&mercury).unwrap()
        );

        let unrecognized_info = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.custom_meta".to_vec(),
                1,
                0,
                0,
                10,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unrecognized_info, &keep).unwrap(),
            strip_debug(&unrecognized_info).unwrap()
        );
    }

    #[test]
    fn pruning_falls_back_on_callgraph_proto_icall_and_prototype_sections() {
        let keep = BTreeSet::from(["live_kernel"]);

        for sentinel in [0xffff_fffe, 0xffff_fffd] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pair: Some((0, sentinel)),
                ..Default::default()
            });
            assert_eq!(
                strip_and_prune(&image, &keep).unwrap(),
                strip_debug(&image).unwrap()
            );
        }

        let prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.prototype".to_vec(),
                SHT_CUDA_PROTOTYPE,
                0,
                3,
                0,
                4,
                0,
                vec![1, 0, 0, 0, 1, 0, 0, 0],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&prototype, &keep).unwrap(),
            strip_debug(&prototype).unwrap()
        );
    }

    #[test]
    fn pruning_falls_back_on_malformed_nvinfo_and_rx_nobits() {
        let keep = BTreeSet::from(["live_kernel"]);

        let bad_nvinfo = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            corrupt_live_info: true,
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&bad_nvinfo, &keep).unwrap(),
            strip_debug(&bad_nvinfo).unwrap()
        );

        let rx_nobits = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.ro_nobits".to_vec(),
                SHT_NOBITS,
                SHF_ALLOC,
                0,
                0,
                16,
                0,
                vec![],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&rx_nobits, &keep).unwrap(),
            strip_debug(&rx_nobits).unwrap()
        );
    }

    #[test]
    fn pruning_aligns_rw_nobits_segment_without_overlapping_shdr() {
        let original = multi_kernel_cubin_with(FixtureOptions {
            rw_nobits_align: Some(128),
            ..Default::default()
        });
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_off = number(&pruned, phoff + 2 * 56 + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, phoff + 2 * 56 + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, phoff + 2 * 56 + 40, 8).unwrap() as usize;
        let rw_align = number(&pruned, phoff + 2 * 56 + 48, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 0);
        assert_eq!(rw_memsz, 16);
        assert_eq!(rw_align, 128);
        assert_eq!(rw_off % 128, 0);
        let global_si = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.global")
            .unwrap();
        assert_eq!(elf.sections[global_si].offset, rw_off);
        assert!(elf.sections[global_si].offset <= shoff);
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_cross_references() {
        let pruned =
            strip_and_prune(&multi_kernel_cubin(false), &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut bad_link = pruned.clone();
        // Corrupt section 1's sh_link to point past e_shnum.
        put(&mut bad_link, shoff + 64 + 40, 999, 4);
        assert!(validate_pruned_cubin(&bad_link).is_err());

        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let mut bad_ph = pruned.clone();
        let bad_filesz = (bad_ph.len() + 64) as u64;
        // Corrupt RX PT_LOAD p_filesz past image end.
        put(&mut bad_ph, phoff + 56 + 32, bad_filesz, 8);
        assert!(validate_pruned_cubin(&bad_ph).is_err());
    }

    fn state_fixture_cubin(
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        symtab_kind: u32,
        symbols: &[(&[u8], u8, u16, u64)],
    ) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |name: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(name);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |name: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(name);
            strtab.push(0);
            off
        };

        let mut symbytes = vec![0u8; 24];
        for &(name, info, shndx, size) in symbols {
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, add_str(name) as u64, 4);
            sym[4] = info;
            put(&mut sym, 6, shndx as u64, 2);
            put(&mut sym, 16, size, 8);
            symbytes.extend_from_slice(&sym);
        }

        // Section layout:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: symtab (.symtab or .nv.merc.symtab)
        // 4: .text.kern
        // 5..: extra_sections
        let symtab_name: &[u8] = if symtab_kind == SHT_CUDA_MERC_SYMTAB {
            b".nv.merc.symtab"
        } else {
            b".symtab"
        };
        let mut defs: Vec<(u32, u32, u64, usize, u32, u64, Vec<u8>)> = vec![
            (0, 0, 0, 0, 0, 0, vec![]),
            (add_sh(b".shstrtab"), SHT_STRTAB, 0, 0, 0, 0, vec![]),
            (add_sh(b".strtab"), SHT_STRTAB, 0, strtab.len(), 0, 0, strtab),
            (add_sh(symtab_name), symtab_kind, 0, symbytes.len(), 2, 24, symbytes),
            (add_sh(b".text.kern"), 1, SHF_ALLOC | 4, 16, 0, 0, vec![0x11; 16]),
        ];
        for (name, kind, flags, size, data) in extra_sections {
            defs.push((add_sh(name), *kind, *flags, *size, 0, 0, data.clone()));
        }
        defs[1].3 = shstr.len();
        defs[1].6 = shstr;

        let mut image = vec![0u8; 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let mut offsets = Vec::with_capacity(defs.len());
        for (_, kind, _, _, _, _, data) in &defs {
            if *kind == SHT_NOBITS || data.is_empty() {
                offsets.push(image.len());
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                offsets.push(off);
            }
        }
        let shoff = image.len();
        for (i, (name_off, kind, flags, size, link, stride, _)) in defs.iter().enumerate() {
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, *name_off as u64, 4);
            put(&mut sh, 4, *kind as u64, 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, if i == 0 { 0 } else { offsets[i] as u64 }, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, *link as u64, 4);
            put(&mut sh, 56, *stride, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, defs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn stripping_preserves_debug_prefixed_kernel_sections_in_mercury() {
        let image = state_fixture_cubin(
            &[
                (
                    b".nv.capmerc.text.debug_tiles",
                    1,
                    SHF_CUDA_MERCURY,
                    16,
                    vec![1; 16],
                ),
                (b".nv_debug_line_sass", 1, 0, 8, vec![2; 8]),
                (b".zdebug_line", 1, 0, 8, vec![3; 8]),
                (b".nv.merc.debug_info", 1, SHF_CUDA_MERCURY, 8, vec![4; 8]),
            ],
            SHT_CUDA_MERC_SYMTAB,
            &[(b"debug_tiles", 0x12, 5, 16)],
        );
        let clean = strip_debug(&image).unwrap();
        let elf = Elf::parse(&clean).unwrap();
        assert_eq!(elf.contents(5).unwrap(), &[1; 16]);
        for section in &elf.sections[6..] {
            assert_eq!(section.size, 0);
        }
    }

    #[test]
    fn has_module_state_sections_classifies_stateless_and_stateful_elf_fixtures() {
        // Stateless cubin including per-kernel parameter bank and SM120 Mercury metadata.
        let stateless = state_fixture_cubin(
            &[
                (b".nv.constant0.kern", 1, SHF_ALLOC, 64, vec![0; 64]),
                (b".nv.info.kern", SHT_CUDA_INFO, 0, 16, vec![0; 16]),
                (b".nv.shared.kern", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 1024, vec![]),
                (b".nv.capmerc.text.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".nv.merc.nv.info.kern", SHT_CUDA_MERC_START, SHF_CUDA_MERCURY, 16, vec![0; 16]),
                (b".nv.merc.nv.constant0.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".debug_info", 1, 0, 12, vec![0; 12]),
                // Zero-sized state section with no symbols is empty and stateless.
                (b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![]),
            ],
            SHT_SYMTAB,
            &[(b"kern", 0x12, 4, 16)],
        );
        assert!(!has_module_state_sections(&stateless).unwrap());
        let (globals, has_state) = inspect_module_state(&stateless).unwrap();
        assert!(globals.is_empty());
        assert!(!has_state);

        // Every module-level state section family must trigger detection (including SHT_NOBITS and Mercury).
        for &(name, kind) in &[
            (b".nv.global".as_slice(), SHT_NOBITS),
            (b".nv.global.init".as_slice(), 1u32),
            (b".nv.texref".as_slice(), 1u32),
            (b".nv.surfref".as_slice(), 1u32),
            (b".nv.samplerref".as_slice(), 1u32),
            (b".nv.constant0".as_slice(), 1u32),
            (b".nv.constant2.kern".as_slice(), 1u32),
            (b".nv.constant3".as_slice(), 1u32),
            (b".nv.constant4".as_slice(), 1u32),
            (b".bss".as_slice(), SHT_NOBITS),
            (b".bss.state".as_slice(), SHT_NOBITS),
            (b".data".as_slice(), 1u32),
            (b".data.state".as_slice(), 1u32),
            (b".nv.merc.nv.global".as_slice(), SHT_NOBITS),
            (b".nv.merc.global".as_slice(), 1u32),
            (b".nv.merc.nv.constant4".as_slice(), 1u32),
            (b".nv.capmerc.nv.global".as_slice(), 1u32),
        ] {
            let data = if kind == SHT_NOBITS { vec![] } else { vec![1u8; 8] };
            let img = state_fixture_cubin(
                &[(name, kind, SHF_ALLOC | SHF_WRITE, 8, data)],
                SHT_SYMTAB,
                &[(b"kern", 0x12, 4, 16)],
            );
            assert!(
                has_module_state_sections(&img).unwrap(),
                "expected state detection for {}",
                String::from_utf8_lossy(name)
            );
        }

        // Standard and SHT_CUDA_MERC_SYMTAB object symbols referencing a zero-size state section
        // must still be caught via the symbol table pass, while non-object / zero-size / param-bank
        // symbols must not false-positive.
        for symtab_kind in [SHT_SYMTAB, SHT_CUDA_MERC_SYMTAB] {
            let with_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"state_sym", 0x11, 5, 8)],
            );
            assert!(
                has_module_state_sections(&with_obj).unwrap(),
                "expected symbol-pass detection for symtab_kind={symtab_kind:#x}"
            );

            let zero_size_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"empty_sym", 0x11, 5, 0)],
            );
            assert!(!has_module_state_sections(&zero_size_obj).unwrap());

            let func_sym = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"not_object", 0x12, 5, 8)],
            );
            assert!(!has_module_state_sections(&func_sym).unwrap());

            let param_bank_obj = state_fixture_cubin(
                &[(b".nv.constant0.kern", 1, SHF_ALLOC, 32, vec![0; 32])],
                symtab_kind,
                &[(b"param_entry", 0x11, 5, 8)],
            );
            assert!(!has_module_state_sections(&param_bank_obj).unwrap());
        }

        assert!(has_module_state_sections(b"not-an-elf").is_err());
    }
}
