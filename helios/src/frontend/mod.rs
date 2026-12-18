/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native tokenization and rendering over verified Hugging Face assets.

mod deepseek;
mod boundaries;
mod prefix;
pub use prefix::RenderedPrefix;
pub(crate) mod tml;
mod templates;
#[cfg(feature = "images")]
pub mod images;
mod json;
mod jinja;

mod vocabulary;

use std::fs;
use std::path::PathBuf;

use serde_json::{Map, Value as Json};
use sha2::{Digest, Sha256};
use tokenizers::{PostProcessor, Tokenizer};

use crate::{Error, Failure, FrontendError, Result};

pub(crate) fn validate_chat_template(source: &str) -> Result<()> {
    templates::compile(source).map(|_| ()).map_err(|error| {
        Error::frontend(FrontendError::Template(Failure::caused_by(error.to_string(), error)))
    })
}

pub struct Asset {
    pub path: PathBuf,
    pub sha256: String,
    pub range: Option<(u64, usize)>,
}

impl Asset {
    pub(crate) fn read(&self) -> Result<Vec<u8>> {
        if !self.path.is_absolute() {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!(
                    "frontend asset path must be absolute: {}",
                    self.path.display()
                ),
            ))));
        }
        if self.sha256.len() != 64 || !self.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!("invalid expected SHA256 for {}", self.path.display()),
            ))));
        }
        let bytes = (|| -> std::io::Result<Vec<u8>> {
            if let Some((offset, size)) = self.range {
                use crate::os::FileReadAt;
                let file = fs::File::open(&self.path)?;
                if offset
                    .checked_add(size as u64)
                    .is_none_or(|end| end > file.metadata().map_or(0, |m| m.len()))
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "frontend asset exceeds core",
                    ));
                }
                let mut bytes = vec![0; size];
                file.read_exact_at(&mut bytes, offset)?;
                Ok(bytes)
            } else {
                fs::read(&self.path)
            }
        })()
        .map_err(|error| {
            Error::frontend(FrontendError::Asset(Failure::caused_by(
                format!("cannot read {}: {error}", self.path.display()),
                error,
            )))
        })?;
        let actual = format!("{:x}", Sha256::digest(&bytes));
        if !actual.eq_ignore_ascii_case(&self.sha256) {
            return Err(Error::frontend(FrontendError::Asset(Failure::new(
                format!(
                    "frontend asset SHA256 mismatch for {}: expected {}, received {actual}",
                    self.path.display(),
                    self.sha256
                ),
            ))));
        }
        Ok(bytes)
    }
}

pub struct FrontendAssets {
    pub tokenizer: Asset,
    pub tokens: TokenizerSettings,
    pub chat_template: Option<Asset>,
}

#[cfg(any(test, feature = "test-tools"))]
#[path = "../../tests/support/frontend.rs"]
pub mod test_support;

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerSettings {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
    pub cls_token: Option<String>,
    pub mask_token: Option<String>,
    pub additional_special_tokens: Option<TokenList>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenList {
    pub values: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrontendSettings {
    #[serde(default)]
    pub prompt_encoder: PromptEncoder,
    #[serde(default)]
    pub image_placeholder_token_id: Option<u32>,
    pub tokenizer: TokenizerSettings,
    pub eos_token_ids: Vec<u32>,
    #[serde(default)]
    pub template_encoding: TemplateEncoding,
    #[cfg(feature = "images")]
    pub image: Option<images::ImageSettings>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "i32", into = "i32")]
pub enum PromptEncoder {
    #[default]
    Jinja = 0,
    DeepseekV4 = 1,
    DeepseekV41 = 2,
    /// TMLv0 message frames: role and content-kind control tokens around ordinary text.
    TmlV0 = 3,
    /// Raw tokenizer encoding with add_special_tokens=false and no chat template asset.
    RawText = 4,
}

impl PromptEncoder {
    /// Whether the encoder renders `tool_choice` and JSON response formats in its
    /// own syntax. Other encoders receive the shared instruction messages instead.
    pub fn renders_tool_choice(self) -> bool {
        matches!(self, Self::DeepseekV4 | Self::DeepseekV41)
    }

    /// Whether the encoder renders failed tool results in its own syntax. Other
    /// encoders receive them prefixed with a text part saying the tool failed.
    pub fn renders_tool_errors(self) -> bool {
        matches!(self, Self::TmlV0)
    }
}

impl From<PromptEncoder> for i32 {
    fn from(value: PromptEncoder) -> Self {
        value as i32
    }
}
impl TryFrom<i32> for PromptEncoder {
    type Error = &'static str;
    fn try_from(value: i32) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Jinja),
            1 => Ok(Self::DeepseekV4),
            2 => Ok(Self::DeepseekV41),
            3 => Ok(Self::TmlV0),
            4 => Ok(Self::RawText),
            _ => Err("unsupported prompt encoder"),
        }
    }
}

#[derive(Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "i32", into = "i32")]
pub enum TemplateEncoding {
    #[default]
    Text = 0,
    TokenSegments = 1,
}

impl From<TemplateEncoding> for i32 {
    fn from(value: TemplateEncoding) -> Self {
        value as i32
    }
}

impl TryFrom<i32> for TemplateEncoding {
    type Error = &'static str;
    fn try_from(value: i32) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Text),
            1 => Ok(Self::TokenSegments),
            _ => Err("unsupported chat template encoding"),
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenSegment {
    text: String,
    allow_special: bool,
    #[serde(default)]
    image_index: Option<usize>,
}

fn order_segment_images(
    segments: &[TokenSegment],
    sources: &mut Vec<String>,
    hints: &mut [usize],
) -> Result<()> {
    let order: Vec<_> = segments.iter().filter_map(|segment| segment.image_index).collect();
    if order.is_empty() {
        return Ok(());
    }
    if order.len() != sources.len() {
        return Err(deepseek::invalid("image segment indices must include each image source exactly once"));
    }
    let mut positions = vec![None; sources.len()];
    for (position, &index) in order.iter().enumerate() {
        let Some(slot) = positions.get_mut(index) else {
            return Err(deepseek::invalid("image segment index exceeds the image source count"));
        };
        if slot.replace(position).is_some() {
            return Err(deepseek::invalid("image segment indices must not repeat an image source"));
        }
    }
    for hint in hints {
        *hint = positions[*hint].unwrap();
    }
    let mut original: Vec<_> = std::mem::take(sources).into_iter().map(Some).collect();
    *sources = order.into_iter().map(|index| original[index].take().unwrap()).collect();
    Ok(())
}

fn token_segments(text: &str, hints: &mut Vec<usize>) -> serde_json::Result<Vec<TokenSegment>> {
    if hints.is_empty() {
        return serde_json::from_str(text);
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct RawSegment<'a> {
        #[serde(borrow)]
        text: &'a serde_json::value::RawValue,
        allow_special: bool,
        #[serde(default)]
        image_index: Option<usize>,
    }
    let raw_segments: Vec<RawSegment<'_>> = serde_json::from_str(text)?;
    let mut segments = Vec::with_capacity(raw_segments.len());
    let mut positions = Vec::new();
    let mut byte_start = 0;
    for segment in raw_segments {
        let raw = segment.text.get();
        let start = raw.as_ptr() as usize - text.as_ptr() as usize;
        let decoded: String = serde_json::from_str(raw)?;
        for &hint in hints.iter() {
            if hint > start && hint < start + raw.len() {
                // The hint ends inside this JSON string, before its closing quote.
                let mut prefix = raw[..hint - start].to_owned();
                prefix.push('"');
                let prefix: String = serde_json::from_str(&prefix)?;
                positions.push(byte_start + prefix.len());
            }
        }
        byte_start += decoded.len();
        segments.push(TokenSegment {
            text: decoded,
            allow_special: segment.allow_special,
            image_index: segment.image_index,
        });
    }
    *hints = positions;
    Ok(segments)
}

pub struct RenderedPrompt {
    pub image_sources: Vec<String>,
    /// Indices in image_sources whose expanded spans end at requested checkpoints.
    pub image_checkpoint_hints: Vec<usize>,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub message_boundaries: Vec<usize>,
    /// Sorted, disjoint byte ranges of `text` that came from the request. A token whose bytes
    /// overlap one is request text; an output marker is skipped only when one range holds all of
    /// it. Empty for prompts that are not rendered from a Jinja text template.
    pub ordinary: Vec<std::ops::Range<usize>>,
}

/// Whether `ordinary`, sorted and disjoint, overlaps the byte range `start..end`.
pub(crate) fn overlaps_ordinary(ordinary: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    let first = ordinary.partition_point(|range| range.end <= start);
    ordinary.get(first).is_some_and(|range| range.start < end)
}

/// Whether one range of `ordinary` holds all of the byte range `start..end`. Ranges are sorted,
/// disjoint and merged where they touch, so a match that the request spelled completely lies in
/// one range, and a match with any template-written byte does not.
#[cfg(feature = "server")]
pub(crate) fn within_ordinary(ordinary: &[std::ops::Range<usize>], start: usize, end: usize) -> bool {
    let first = ordinary.partition_point(|range| range.end < end);
    ordinary.get(first).is_some_and(|range| range.start <= start)
}

/// Whether `token` occurs in a string of `value`, nested arrays and objects included.
fn json_names(value: &Json, token: &str) -> bool {
    match value {
        Json::String(text) => text.contains(token),
        Json::Array(items) => items.iter().any(|item| json_names(item, token)),
        Json::Object(map) => map.values().any(|item| json_names(item, token)),
        _ => false,
    }
}

const PARALLEL_ENCODE_MIN_BYTES: usize = 32 * 1024;
const PARALLEL_ENCODE_TARGET_CHUNK_BYTES: usize = 16 * 1024;
const PARALLEL_ENCODE_MIN_CHUNK_BYTES: usize = 4 * 1024;
const PARALLEL_ENCODE_SEARCH_WINDOW_BYTES: usize = 8 * 1024;
const PARALLEL_ENCODE_MAX_THREADS: usize = 16;
const PARALLEL_ENCODE_MIN_STRADDLE_BYTES: usize = 256;
const PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES: usize = 4 * 1024;
const DIRTY_WINDOW_MIN_REGION_BYTES: usize = PARALLEL_ENCODE_MIN_CHUNK_BYTES;
const DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES: usize = PARALLEL_ENCODE_MIN_CHUNK_BYTES;
const DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES: usize = PARALLEL_ENCODE_TARGET_CHUNK_BYTES;
const DIRTY_WINDOW_SEARCH_BYTES: usize = PARALLEL_ENCODE_SEARCH_WINDOW_BYTES;
const DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS: usize = 4;

fn default_parallel_encode_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(PARALLEL_ENCODE_MAX_THREADS)
}

/// Shared non-blocking thread budget bounding concurrent parallel tokenization
/// workers across requests sharing a [`Frontend`]. Each active encode call
/// accounts for its own calling thread (1) and may claim helper threads only
/// while total active tokenization threads stay within `max_threads`.
struct EncodeThreadBudget {
    max_threads: usize,
    active_threads: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    active_helpers: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    peak_helpers: std::sync::atomic::AtomicUsize,
}

struct EncodeThreadPermit<'a> {
    budget: &'a EncodeThreadBudget,
    held: usize,
}

impl EncodeThreadPermit<'_> {
    fn threads(&self) -> usize {
        self.held
    }

    fn shrink_to(&mut self, threads: usize) {
        debug_assert!(threads >= 1 && threads <= self.held);
        let release = self.held - threads;
        if release > 0 {
            self.budget
                .active_threads
                .fetch_sub(release, std::sync::atomic::Ordering::AcqRel);
            self.held = threads;
        }
    }
}

impl Drop for EncodeThreadPermit<'_> {
    fn drop(&mut self) {
        if self.held > 0 {
            self.budget
                .active_threads
                .fetch_sub(self.held, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
struct ActiveHelperGuard<'a>(&'a EncodeThreadBudget);

#[cfg(test)]
impl Drop for ActiveHelperGuard<'_> {
    fn drop(&mut self) {
        self.0
            .active_helpers
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl EncodeThreadBudget {
    fn new(max_threads: usize) -> Self {
        Self {
            max_threads: max_threads.clamp(1, PARALLEL_ENCODE_MAX_THREADS),
            active_threads: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            active_helpers: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            peak_helpers: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn max_threads(&self) -> usize {
        self.max_threads
    }

    fn acquire(&self, desired_threads: usize) -> EncodeThreadPermit<'_> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let desired = desired_threads.clamp(1, self.max_threads);
        let mut current = self.active_threads.load(Acquire);
        loop {
            let helpers = self
                .max_threads
                .saturating_sub(current.saturating_add(1))
                .min(desired - 1);
            let claim = 1 + helpers;
            match self.active_threads.compare_exchange_weak(
                current,
                current + claim,
                AcqRel,
                Acquire,
            ) {
                Ok(_) => {
                    return EncodeThreadPermit {
                        budget: self,
                        held: claim,
                    };
                }
                Err(actual) => current = actual,
            }
        }
    }

    #[cfg(test)]
    fn active_threads(&self) -> usize {
        self.active_threads.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    fn peak_helpers(&self) -> usize {
        self.peak_helpers.load(std::sync::atomic::Ordering::Acquire)
    }

    #[cfg(test)]
    fn enter_helper(&self) -> ActiveHelperGuard<'_> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let now = self.active_helpers.fetch_add(1, AcqRel) + 1;
        let mut peak = self.peak_helpers.load(Acquire);
        while now > peak {
            match self
                .peak_helpers
                .compare_exchange_weak(peak, now, AcqRel, Acquire)
            {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
        ActiveHelperGuard(self)
    }
}

use crate::floor_char_boundary;

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn normalizer_is_noop(normalizer: Option<&tokenizers::NormalizerWrapper>) -> bool {
    match normalizer {
        None => true,
        Some(tokenizers::NormalizerWrapper::Sequence(seq)) => seq.as_ref().is_empty(),
        _ => false,
    }
}

fn pre_tokenizer_is_chunk_safe(pre: Option<&tokenizers::PreTokenizerWrapper>) -> bool {
    use tokenizers::PreTokenizerWrapper as P;
    match pre {
        None => false,
        Some(P::ByteLevel(bl)) => !bl.add_prefix_space,
        Some(P::Split(_))
        | Some(P::Whitespace(_))
        | Some(P::WhitespaceSplit(_))
        | Some(P::Delimiter(_))
        | Some(P::Punctuation(_))
        | Some(P::Digits(_))
        | Some(P::UnicodeScripts(_))
        | Some(P::BertPreTokenizer(_)) => true,
        Some(P::Metaspace(m)) => {
            m.prepend_scheme == tokenizers::pre_tokenizers::metaspace::PrependScheme::Never
        }
        Some(P::Sequence(seq)) => {
            !seq.as_ref().is_empty()
                && seq
                    .as_ref()
                    .iter()
                    .all(|child| pre_tokenizer_is_chunk_safe(Some(child)))
        }
        Some(P::FixedLength(_)) => false,
    }
}

fn tokenizer_is_parallel_eligible(tokenizer: &Tokenizer, add_special_tokens: bool) -> bool {
    if !normalizer_is_noop(tokenizer.get_normalizer())
        || !pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer())
    {
        return false;
    }
    if add_special_tokens
        && tokenizer
            .get_post_processor()
            .is_some_and(|p| p.added_tokens(false) > 0)
    {
        return false;
    }
    true
}

/// Verifies that splitting `text` at `cut` produces identical token IDs and byte
/// offsets to sequential encoding over a straddling window.
///
/// The window extends past any contiguous Unicode whitespace run touching `cut`
/// on either side plus `straddle_half` bytes beyond it, and then expands both
/// window edges past any straddled contiguous non-whitespace run (each bounded by
/// `PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES`). This prevents added tokens
/// with `lstrip`/`rstrip`, whitespace-spanning pre-tokenizers, or long (`>256` B)
/// pre-tokens from interacting across `cut` outside the verified slice. Cuts
/// whose whitespace or non-whitespace extension exceeds that bound are rejected.
fn verify_split_boundary(
    tokenizer: &Tokenizer,
    text: &str,
    cut: usize,
    prev_cut: usize,
    straddle_half: usize,
) -> bool {
    verify_split_boundary_detail(tokenizer, text, cut, prev_cut, straddle_half).is_some()
}

fn expand_verify_window_edges(
    text: &str,
    mut win_start: usize,
    mut win_end: usize,
    min_start: usize,
    max_end: usize,
) -> Option<(usize, usize)> {
    if text[win_start..max_end]
        .chars()
        .next()
        .is_some_and(|ch| !ch.is_whitespace())
    {
        let win_start_base = win_start;
        for ch in text[min_start..win_start].chars().rev() {
            if ch.is_whitespace() {
                break;
            }
            win_start -= ch.len_utf8();
            if win_start_base - win_start > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
                return None;
            }
        }
        if min_start > 0
            && win_start == min_start
            && text[..min_start]
                .chars()
                .next_back()
                .is_some_and(|ch| !ch.is_whitespace())
        {
            return None;
        }
        // Include a single preceding non-newline whitespace character (e.g. `' '`) so
        // regexes such as `[^\r\n\p{L}\p{N}]?\p{L}+` see the same leading separator.
        if let Some(ch) = text[min_start..win_start]
            .chars()
            .next_back()
            .filter(|ch| ch.is_whitespace() && *ch != '\n' && *ch != '\r')
        {
            win_start -= ch.len_utf8();
        }
    }
    if text[min_start..win_end]
        .chars()
        .next_back()
        .is_some_and(|ch| !ch.is_whitespace())
    {
        let win_end_base = win_end;
        for ch in text[win_end..max_end].chars() {
            if ch.is_whitespace() {
                break;
            }
            win_end += ch.len_utf8();
            if win_end - win_end_base > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
                return None;
            }
        }
        if max_end < text.len()
            && win_end == max_end
            && text[max_end..]
                .chars()
                .next()
                .is_some_and(|ch| !ch.is_whitespace())
        {
            return None;
        }
        for ch in text[win_end..max_end].chars() {
            if ch != '\r' && ch != '\n' {
                break;
            }
            win_end += ch.len_utf8();
            if win_end - win_end_base > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
                return None;
            }
        }
        if max_end < text.len()
            && win_end == max_end
            && text[max_end..].starts_with(['\r', '\n'])
        {
            return None;
        }
    }
    Some((win_start, win_end))
}

fn verify_split_boundary_detail(
    tokenizer: &Tokenizer,
    text: &str,
    cut: usize,
    prev_cut: usize,
    straddle_half: usize,
) -> Option<(u32, (usize, usize))> {
    if cut <= prev_cut || cut >= text.len() || !text.is_char_boundary(cut) {
        return None;
    }
    let mut left_ws_start = cut;
    for ch in text[prev_cut..cut].chars().rev() {
        if !ch.is_whitespace() {
            break;
        }
        left_ws_start -= ch.len_utf8();
        if cut - left_ws_start > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if prev_cut > 0 && left_ws_start.saturating_sub(straddle_half) < prev_cut {
        return None;
    }
    let mut right_ws_end = cut;
    for ch in text[cut..].chars() {
        if !ch.is_whitespace() {
            break;
        }
        right_ws_end += ch.len_utf8();
        if right_ws_end - cut > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    let raw_start = floor_char_boundary(text, left_ws_start.saturating_sub(straddle_half));
    let raw_end = ceil_char_boundary(
        text,
        right_ws_end.saturating_add(straddle_half).min(text.len()),
    );
    let (win_start, win_end) =
        expand_verify_window_edges(text, raw_start, raw_end, prev_cut, text.len())?;
    if win_start >= cut || win_end <= cut {
        return None;
    }
    let (Ok(full), Ok(left), Ok(right)) = (
        tokenizer.encode(&text[win_start..win_end], false),
        tokenizer.encode(&text[win_start..cut], false),
        tokenizer.encode(&text[cut..win_end], false),
    ) else {
        return None;
    };
    let (l_ids, r_ids, f_ids) = (left.get_ids(), right.get_ids(), full.get_ids());
    if l_ids.len() < 2 || r_ids.len() < 2 || l_ids.len() + r_ids.len() != f_ids.len() {
        return None;
    }
    if !l_ids.iter().chain(r_ids.iter()).eq(f_ids.iter()) {
        return None;
    }
    let rel_cut = cut - win_start;
    let l_off = left.get_offsets();
    if !l_off
        .iter()
        .copied()
        .chain(
            right
                .get_offsets()
                .iter()
                .map(|&(start, end)| (rel_cut + start, rel_cut + end)),
        )
        .eq(full.get_offsets().iter().copied())
    {
        return None;
    }
    let last_id = *l_ids.last()?;
    let last_off = *l_off.last()?;
    Some((last_id, (win_start + last_off.0, win_start + last_off.1)))
}

/// Verifies that `cut` (a byte offset in `text` strictly inside `gap_bytes`) is an exact
/// split point for `ordinary_tokenizer` whose straddling verification window stays within
/// `[min_win_start..gap_bytes.end]`, and that pass 1's tokens in `gap_tokens` agree with
/// `ordinary_tokenizer` immediately flanking `cut`.
///
/// Returns `Some((tok_idx, win_end))` where `tok_idx` splits `gap_tokens` at `cut` and
/// `win_end` is the exclusive byte end of the verified window.
#[allow(clippy::too_many_arguments)]
fn verify_gap_cut(
    ordinary_tokenizer: &Tokenizer,
    text: &str,
    gap_bytes: std::ops::Range<usize>,
    gap_tokens: std::ops::Range<usize>,
    ids: &[u32],
    offsets: &[(usize, usize)],
    cut: usize,
    min_win_start: usize,
    straddle_half: usize,
) -> Option<(usize, usize)> {
    if cut <= min_win_start || cut >= gap_bytes.end || !text.is_char_boundary(cut) {
        return None;
    }
    let mut left_ws_start = cut;
    for ch in text[min_win_start..cut].chars().rev() {
        if !ch.is_whitespace() {
            break;
        }
        left_ws_start -= ch.len_utf8();
        if cut - left_ws_start > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if left_ws_start < min_win_start.saturating_add(straddle_half) {
        return None;
    }
    let mut right_ws_end = cut;
    for ch in text[cut..gap_bytes.end].chars() {
        if !ch.is_whitespace() {
            break;
        }
        right_ws_end += ch.len_utf8();
        if right_ws_end - cut > PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES {
            return None;
        }
    }
    if right_ws_end.saturating_add(straddle_half) > gap_bytes.end {
        return None;
    }
    let raw_start = floor_char_boundary(text, left_ws_start - straddle_half).max(min_win_start);
    let raw_end = ceil_char_boundary(text, right_ws_end + straddle_half).min(gap_bytes.end);
    let (win_start, win_end) =
        expand_verify_window_edges(text, raw_start, raw_end, min_win_start, gap_bytes.end)?;
    if win_start >= cut || win_end <= cut {
        return None;
    }
    let rel = offsets[gap_tokens.clone()].partition_point(|&(_, end)| end <= cut);
    let tok_idx = gap_tokens.start + rel;
    if tok_idx <= gap_tokens.start || tok_idx >= gap_tokens.end {
        return None;
    }
    if offsets[tok_idx - 1].1 > cut || offsets[tok_idx].0 < cut {
        return None;
    }
    let (Ok(full), Ok(left), Ok(right)) = (
        ordinary_tokenizer.encode(&text[win_start..win_end], false),
        ordinary_tokenizer.encode(&text[win_start..cut], false),
        ordinary_tokenizer.encode(&text[cut..win_end], false),
    ) else {
        return None;
    };
    let (l_ids, r_ids, f_ids) = (left.get_ids(), right.get_ids(), full.get_ids());
    if l_ids.len() < 2 || r_ids.len() < 2 || l_ids.len() + r_ids.len() != f_ids.len() {
        return None;
    }
    if !l_ids.iter().chain(r_ids.iter()).eq(f_ids.iter()) {
        return None;
    }
    let rel_cut = cut - win_start;
    let (l_off, r_off) = (left.get_offsets(), right.get_offsets());
    if !l_off
        .iter()
        .copied()
        .chain(r_off.iter().map(|&(s, e)| (rel_cut + s, rel_cut + e)))
        .eq(full.get_offsets().iter().copied())
    {
        return None;
    }
    let last_l_off = *l_off.last()?;
    let first_r_off = *r_off.first()?;
    if ids[tok_idx - 1] != *l_ids.last()?
        || offsets[tok_idx - 1] != (win_start + last_l_off.0, win_start + last_l_off.1)
        || ids[tok_idx] != r_ids[0]
        || offsets[tok_idx] != (cut + first_r_off.0, cut + first_r_off.1)
    {
        return None;
    }
    Some((tok_idx, win_end))
}

/// Searches `search_range` inside a clean gap for a verified split boundary, preferring
/// positions immediately after a newline run and falling back to positions before an ASCII
/// space preceded by non-whitespace. When `reverse` is true, prefers the cut closest to the
/// end of `search_range`; otherwise prefers the cut closest to its start.
#[allow(clippy::too_many_arguments)]
fn find_gap_cut(
    ordinary_tokenizer: &Tokenizer,
    text: &str,
    gap_bytes: std::ops::Range<usize>,
    gap_tokens: std::ops::Range<usize>,
    ids: &[u32],
    offsets: &[(usize, usize)],
    search_range: std::ops::Range<usize>,
    min_win_start: usize,
    straddle_half: usize,
    reverse: bool,
) -> Option<(usize, usize, usize)> {
    if search_range.start >= search_range.end
        || !text.is_char_boundary(gap_bytes.start)
        || !text.is_char_boundary(gap_bytes.end)
    {
        return None;
    }
    let bytes = text.as_bytes();
    let try_predicate = |matches: fn(&str, &[u8], usize) -> bool| -> Option<(usize, usize, usize)> {
        let mut attempts = 0usize;
        if reverse {
            for pos in search_range.clone().rev() {
                if !matches(text, bytes, pos) {
                    continue;
                }
                if let Some((tok_idx, win_end)) = verify_gap_cut(
                    ordinary_tokenizer,
                    text,
                    gap_bytes.clone(),
                    gap_tokens.clone(),
                    ids,
                    offsets,
                    pos,
                    min_win_start,
                    straddle_half,
                ) {
                    return Some((pos, tok_idx, win_end));
                }
                attempts += 1;
                if attempts >= DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS {
                    break;
                }
            }
        } else {
            for pos in search_range.clone() {
                if !matches(text, bytes, pos) {
                    continue;
                }
                if let Some((tok_idx, win_end)) = verify_gap_cut(
                    ordinary_tokenizer,
                    text,
                    gap_bytes.clone(),
                    gap_tokens.clone(),
                    ids,
                    offsets,
                    pos,
                    min_win_start,
                    straddle_half,
                ) {
                    return Some((pos, tok_idx, win_end));
                }
                attempts += 1;
                if attempts >= DIRTY_WINDOW_MAX_VERIFY_ATTEMPTS {
                    break;
                }
            }
        }
        None
    };

    fn is_after_newline(text: &str, bytes: &[u8], pos: usize) -> bool {
        pos > 0
            && bytes[pos - 1] == b'\n'
            && bytes[pos] != b'\n'
            && bytes[pos] != b'\r'
            && text.is_char_boundary(pos)
    }

    fn is_before_space(text: &str, bytes: &[u8], pos: usize) -> bool {
        bytes[pos] == b' '
            && text.is_char_boundary(pos)
            && !text[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace)
    }

    try_predicate(is_after_newline).or_else(|| try_predicate(is_before_space))
}

/// Selects verified UTF-8 split ranges for up to `max_threads` concurrent workers.
///
/// Targets are spaced at least `PARALLEL_ENCODE_TARGET_CHUNK_BYTES` (16 KiB)
/// apart. Each candidate cut is searched within `PARALLEL_ENCODE_SEARCH_WINDOW_BYTES`
/// (8 KiB) after its target and kept at least `PARALLEL_ENCODE_MIN_CHUNK_BYTES`
/// (4 KiB) from the previous cut and from the end of `text`, so interior chunks
/// can be as small as ~8 KiB and every chunk is at least 4 KiB.
fn find_parallel_chunks_with_threads(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
    max_threads: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    if text.len() < PARALLEL_ENCODE_MIN_BYTES
        || !tokenizer_is_parallel_eligible(tokenizer, add_special_tokens)
    {
        return None;
    }
    let threads = max_threads
        .min(PARALLEL_ENCODE_MAX_THREADS)
        .min(text.len() / PARALLEL_ENCODE_TARGET_CHUNK_BYTES);
    if threads < 2 {
        return None;
    }
    let straddle_half = tokenizer_straddle_half(tokenizer);
    let bytes = text.as_bytes();
    let mut cuts = Vec::with_capacity(threads - 1);
    let mut prev_cut = 0usize;
    for i in 1..threads {
        let target = (text.len() * i) / threads;
        let lo = target.max(prev_cut + PARALLEL_ENCODE_MIN_CHUNK_BYTES);
        let hi = (target + PARALLEL_ENCODE_SEARCH_WINDOW_BYTES)
            .min(text.len().saturating_sub(PARALLEL_ENCODE_MIN_CHUNK_BYTES));
        if lo >= hi {
            continue;
        }
        // Prefer splitting right after a newline run; fall back to before an ASCII space
        // preceded by non-whitespace for single-line payloads (e.g. minified JSON).
        let mut candidate = None;
        for pos in lo..hi {
            if bytes[pos - 1] == b'\n'
                && bytes[pos] != b'\n'
                && bytes[pos] != b'\r'
                && text.is_char_boundary(pos)
            {
                candidate = Some(pos);
                break;
            }
        }
        if candidate.is_none() {
            for pos in lo..hi {
                if bytes[pos] == b' '
                    && text.is_char_boundary(pos)
                    && !text[..pos].chars().next_back().is_some_and(char::is_whitespace)
                {
                    candidate = Some(pos);
                    break;
                }
            }
        }
        if let Some(cut) = candidate
            && verify_split_boundary(tokenizer, text, cut, prev_cut, straddle_half)
        {
            cuts.push(cut);
            prev_cut = cut;
        }
    }
    if cuts.is_empty() {
        return None;
    }
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for cut in cuts {
        ranges.push(start..cut);
        start = cut;
    }
    ranges.push(start..text.len());
    Some(ranges)
}

fn tokenizer_straddle_half(tokenizer: &Tokenizer) -> usize {
    // Reserve space beyond the longest added token so single-word boundary checks
    // (one character before/after the match) also fit inside the verified window.
    tokenizer
        .get_added_vocabulary()
        .get_vocab()
        .keys()
        .map(String::len)
        .max()
        .unwrap_or(0)
        .saturating_add(16)
        .max(PARALLEL_ENCODE_MIN_STRADDLE_BYTES)
}

fn map_tokenizer_error(error: tokenizers::Error) -> Error {
    Error::frontend(FrontendError::Tokenizer(Failure::boxed(
        error.to_string(),
        error,
    )))
}

fn encode_with_budget(
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
    budget: &EncodeThreadBudget,
) -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
    let desired = text.len() / PARALLEL_ENCODE_TARGET_CHUNK_BYTES;
    if text.len() < PARALLEL_ENCODE_MIN_BYTES
        || desired < 2
        || budget.max_threads() < 2
        || !tokenizer_is_parallel_eligible(tokenizer, add_special_tokens)
    {
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(map_tokenizer_error)?;
        return Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()));
    }
    let mut permit = budget.acquire(desired);
    let Some(ranges) =
        find_parallel_chunks_with_threads(tokenizer, text, add_special_tokens, permit.threads())
    else {
        permit.shrink_to(1);
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(map_tokenizer_error)?;
        return Ok((encoding.get_ids().to_vec(), encoding.get_offsets().to_vec()));
    };
    permit.shrink_to(ranges.len());
    let encode_chunk = |range: std::ops::Range<usize>| -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
        let start = range.start;
        let encoding = tokenizer
            .encode(&text[range], false)
            .map_err(map_tokenizer_error)?;
        let ids = encoding.get_ids().to_vec();
        let offsets = encoding
            .get_offsets()
            .iter()
            .map(|&(a, b)| (start + a, start + b))
            .collect();
        Ok((ids, offsets))
    };
    let parts = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(ranges.len() - 1);
        for range in ranges[1..].iter().cloned() {
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                let _helper = budget.enter_helper();
                encode_chunk(range)
            }));
        }
        let mut results = Vec::with_capacity(ranges.len());
        results.push(encode_chunk(ranges[0].clone()));
        for handle in handles {
            results.push(handle.join().unwrap());
        }
        results
    });
    let mut total = 0usize;
    let mut decoded = Vec::with_capacity(parts.len());
    for part in parts {
        let (ids, offsets) = part?;
        total += ids.len();
        decoded.push((ids, offsets));
    }
    let mut ids = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(total);
    for (part_ids, part_offsets) in decoded {
        ids.extend_from_slice(&part_ids);
        offsets.extend_from_slice(&part_offsets);
    }
    Ok((ids, offsets))
}

#[derive(Clone, Copy, Debug)]
struct JsonTemplateSupport {
    json_schema: bool,
    json_object: bool,
}

pub struct Frontend {
    prompt_encoder: PromptEncoder,
    image_placeholder_token_id: Option<u32>,
    tokenizer: Tokenizer,
    /// Half-width in bytes of the longest added-vocabulary token, used to size split-boundary
    /// verification windows without rescanning the added vocabulary on each request.
    straddle_half: usize,
    /// The tokenizer without its added vocabulary, for text that must not spell controls.
    ordinary_tokenizer: Tokenizer,
    /// The added tokens that request text may not spell: the special tokens, the ones the chat
    /// template or the image settings name, and the ones the prepared syntax names (see
    /// `with_controls`). Other added tokens, such as `/nothink`, are lexical: request text that
    /// spells one tokenizes to that token.
    controls: std::collections::HashSet<u32>,
    /// The control that request text positions images with, when the image layout allows it.
    spelled_image_placeholder: Option<u32>,
    template_encoding: TemplateEncoding,
    template: Option<jinja::CompiledTemplate>,
    template_source: String,
    bos_token_id: Option<u32>,
    effort_levels: std::sync::OnceLock<Vec<String>>,
    vocabulary_bytes: std::sync::OnceLock<Result<vocabulary::VocabularyBytes>>,
    inline_system_messages: std::sync::OnceLock<bool>,
    json_template_support: std::sync::OnceLock<JsonTemplateSupport>,
    generation_prompt_prefix_invariant: std::sync::OnceLock<bool>,
    generation_prompt_prefix_invariant_overrides:
        std::sync::Mutex<Vec<(Vec<(String, Json)>, bool)>>,
    defaults: Map<String, Json>,
    encode_threads: EncodeThreadBudget,
}

pub(super) struct EncodedSpans {
    unique: Vec<(Vec<u32>, Vec<(usize, usize)>)>,
    index: Vec<usize>,
}

impl EncodedSpans {
    pub(super) fn get(&self, span_idx: usize) -> (&[u32], &[(usize, usize)]) {
        let (ids, offsets) = &self.unique[self.index[span_idx]];
        (ids, offsets)
    }

    pub(super) fn total_tokens(&self) -> usize {
        self.index.iter().map(|&u| self.unique[u].0.len()).sum()
    }
}

const MAX_PREFIX_INVARIANT_OVERRIDE_CACHE: usize = 16;

const NON_FORMATTING_TEMPLATE_KEYS: &[&str] = &[
    "add_generation_prompt",
    "continue_final_message",
    "tools",
    "tool_choice",
    "documents",
    "json_schema",
    "response_format",
];

impl Frontend {
    pub fn prompt_encoder(&self) -> PromptEncoder {
        self.prompt_encoder
    }
    pub fn with_template_encoding(mut self, encoding: TemplateEncoding) -> Self {
        self.template_encoding = encoding;
        self
    }
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn max_encode_threads(&self) -> usize {
        self.encode_threads.max_threads()
    }
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn with_max_encode_threads(mut self, max_threads: usize) -> Self {
        self.encode_threads = EncodeThreadBudget::new(max_threads);
        self
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Resolves advisory effort against the vocabulary accepted by the prepared template.
    pub fn resolve_effort<'a>(&self, candidates: &'a [&str]) -> Result<&'a str> {
        if self.prompt_encoder == PromptEncoder::TmlV0 {
            return candidates
                .iter()
                .copied()
                .find(|level| tml::effort_level(level))
                .ok_or_else(|| deepseek::invalid("unsupported reasoning effort"));
        }
        if self.prompt_encoder != PromptEncoder::Jinja {
            return candidates
                .iter()
                .copied()
                .find(|level| matches!(*level, "low" | "high" | "xhigh" | "max"))
                .ok_or_else(|| deepseek::invalid("unsupported reasoning effort"));
        }
        let accepted = self.effort_levels.get_or_init(|| {
            let mut context = self.defaults.clone();
            context.insert(
                "messages".into(),
                serde_json::json!([{"role":"user","content":"Hello"}]),
            );
            context.insert("enable_thinking".into(), true.into());
            context.insert("thinking_mode".into(), "thinking".into());
            context.insert("add_generation_prompt".into(), true.into());
            context.insert("continue_final_message".into(), false.into());
            let render = |effort: &str| {
                let mut probe = context.clone();
                probe.insert("reasoning_effort".into(), effort.into());
                self.template
                    .as_ref()
                    .unwrap()
                    .render(&probe, &[])
                    .ok()
                    .map(|rendered| rendered.text)
            };
            let fallback = render("__flare_unknown_effort__");
            let rendered: Vec<(&str, String)> = ["low", "medium", "high", "xhigh", "max"]
                .into_iter()
                .filter_map(|effort| render(effort).map(|out| (effort, out)))
                .collect();
            let has_distinct = fallback
                .as_deref()
                .is_some_and(|fb| rendered.iter().any(|(_, out)| out != fb));
            rendered
                .into_iter()
                .filter(|(effort, out)| {
                    !has_distinct
                        || *effort != "medium"
                        || fallback.as_deref() != Some(out.as_str())
                })
                .map(|(effort, _)| effort.to_owned())
                .collect()
        });
        candidates
            .iter()
            .copied()
            .find(|candidate| accepted.iter().any(|level| level == candidate))
            .ok_or_else(|| {
                Error::admission(
                    crate::AdmissionError::Feature,
                    "prepared chat template does not accept the requested reasoning effort",
                )
            })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn template_default(&self, name: &str) -> Option<&Json> {
        self.defaults.get(name)
    }

    fn json_template_support(&self) -> JsonTemplateSupport {
        if self.prompt_encoder != PromptEncoder::Jinja {
            return JsonTemplateSupport {
                json_schema: false,
                json_object: false,
            };
        }
        *self.json_template_support.get_or_init(|| {
            let template = self.template.as_ref().unwrap();
            let mut base_context = self.defaults.clone();
            base_context.insert(
                "messages".into(),
                serde_json::json!([{"role":"user","content":"Hello"}]),
            );
            base_context.insert("add_generation_prompt".into(), false.into());
            base_context.insert("continue_final_message".into(), false.into());

            let marker = "FLARE_JSON_SCHEMA_PROBE";
            let mut schema_context = base_context.clone();
            schema_context.insert(
                "json_schema".into(),
                serde_json::json!({"type":"object","properties":{marker:{"type":"string"}}}),
            );
            let json_schema = template
                .render(&schema_context, &[])
                .is_ok_and(|rendered| rendered.text.contains(marker));

            let mut obj_context = base_context.clone();
            obj_context.insert("response_format".into(), "json_object".into());
            let mut json_object = false;
            // Bracket the probe with baseline renders so a second-boundary tick in templates
            // calling `strftime_now` cannot produce a false positive or false negative.
            for _ in 0..2 {
                let before = template.render(&base_context, &[]).ok().map(|r| r.text);
                let with_obj = template.render(&obj_context, &[]).ok().map(|r| r.text);
                let after = template.render(&base_context, &[]).ok().map(|r| r.text);
                if before.is_some() && before == after {
                    json_object = with_obj.is_some() && with_obj != before;
                    break;
                }
            }

            JsonTemplateSupport {
                json_schema,
                json_object,
            }
        })
    }

    /// Whether a Jinja chat template natively renders a `json_schema` template variable.
    pub fn renders_json_schema(&self) -> bool {
        self.json_template_support().json_schema
    }

    /// Whether a Jinja chat template natively reacts to `response_format = "json_object"`.
    pub fn renders_json_object_format(&self) -> bool {
        self.json_template_support().json_object
    }

    /// Returns whether the prepared chat template's generation prompt remains an exact
    /// token prefix of subsequent turns even when prior assistant reasoning is omitted or
    /// stripped by the template.
    pub(crate) fn generation_prompt_is_prefix_invariant(&self, options: &Map<String, Json>) -> bool {
        if self.prompt_encoder == PromptEncoder::RawText {
            return false;
        }
        let add_gen = options
            .get("add_generation_prompt")
            .or_else(|| self.defaults.get("add_generation_prompt"))
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let cont = options
            .get("continue_final_message")
            .or_else(|| self.defaults.get("continue_final_message"))
            .is_some_and(|v| v == &Json::Bool(true) || v.as_str().is_some_and(|s| !s.is_empty()));
        if !add_gen || cont {
            return false;
        }
        let overrides_defaults = options.iter().any(|(key, value)| {
            !NON_FORMATTING_TEMPLATE_KEYS.contains(&key.as_str())
                && self.defaults.get(key) != Some(value)
        });
        if !overrides_defaults {
            return *self
                .generation_prompt_prefix_invariant
                .get_or_init(|| self.probe_generation_prompt_prefix_invariant(None));
        }
        let mut overrides: Vec<(String, Json)> = options
            .iter()
            .filter(|(key, value)| {
                !NON_FORMATTING_TEMPLATE_KEYS.contains(&key.as_str())
                    && self.defaults.get(*key) != Some(*value)
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        overrides.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if let Ok(mut cache) = self.generation_prompt_prefix_invariant_overrides.lock()
            && let Some(pos) = cache.iter().position(|(cached, _)| cached == &overrides)
        {
            let entry = cache.remove(pos);
            let result = entry.1;
            cache.push(entry);
            return result;
        }
        let result = self.probe_generation_prompt_prefix_invariant(Some(options));
        if let Ok(mut cache) = self.generation_prompt_prefix_invariant_overrides.lock() {
            if let Some(pos) = cache.iter().position(|(cached, _)| cached == &overrides) {
                cache.remove(pos);
            } else if cache.len() >= MAX_PREFIX_INVARIANT_OVERRIDE_CACHE {
                cache.remove(0);
            }
            cache.push((overrides, result));
        }
        result
    }

    fn probe_generation_prompt_prefix_invariant(
        &self,
        override_options: Option<&Map<String, Json>>,
    ) -> bool {
        let mut base_opts = Map::new();
        if let Some(opts) = override_options {
            for (key, value) in opts {
                if !NON_FORMATTING_TEMPLATE_KEYS.contains(&key.as_str()) {
                    base_opts.insert(key.clone(), value.clone());
                }
            }
        }
        let mut no_gen_opts = base_opts.clone();
        no_gen_opts.insert("add_generation_prompt".into(), Json::Bool(false));
        no_gen_opts.insert("continue_final_message".into(), Json::Bool(false));

        let mut with_gen_opts = base_opts;
        with_gen_opts.insert("add_generation_prompt".into(), Json::Bool(true));
        with_gen_opts.insert("continue_final_message".into(), Json::Bool(false));

        let single_user = [serde_json::json!({"role": "user", "content": "Hello"})];
        let Ok(without_gen) = self.render_chat(&single_user, &no_gen_opts) else {
            return false;
        };
        let Ok(with_gen) = self.render_chat(&single_user, &with_gen_opts) else {
            return false;
        };
        if with_gen.token_ids.len() <= without_gen.token_ids.len()
            || !with_gen.token_ids.starts_with(&without_gen.token_ids)
        {
            return false;
        }
        let stripped = [
            serde_json::json!({"role": "user", "content": "Hello"}),
            serde_json::json!({"role": "assistant", "content": "Hi"}),
            serde_json::json!({"role": "user", "content": "Next"}),
        ];
        let with_reasoning_stripped = [
            serde_json::json!({"role": "user", "content": "Hello"}),
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Plan",
                "content": "Hi"
            }),
            serde_json::json!({"role": "user", "content": "Next"}),
        ];
        let kept_reasoning = [
            serde_json::json!({"role": "user", "content": "Hello"}),
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Plan",
                "content": "Hi"
            }),
        ];
        for (messages, opts) in [
            (&stripped[..], &with_gen_opts),
            (&with_reasoning_stripped[..], &with_gen_opts),
            (&kept_reasoning[..], &no_gen_opts),
        ] {
            let Ok(rendered) = self.render_chat(messages, opts) else {
                return false;
            };
            if rendered.token_ids.len() <= with_gen.token_ids.len()
                || !rendered.token_ids.starts_with(&with_gen.token_ids)
            {
                return false;
            }
        }
        true
    }

    pub fn normalize_inline_system_messages(&self, messages: &mut [Json]) -> Result<()> {
        if self.prompt_encoder != PromptEncoder::Jinja {
            return Ok(());
        }
        if !messages.iter().skip(1).any(|m| m["role"] == "system") {
            return Ok(());
        }
        let supported = self.inline_system_messages.get_or_init(|| {
            let marker = "FLARE_INLINE_SYSTEM_PROBE";
            let mut context = self.defaults.clone();
            context.insert(
                "messages".into(),
                serde_json::json!([
                    {"role":"system","content":"Instructions"},
                    {"role":"user","content":"Hello"},
                    {"role":"system","content":marker},
                    {"role":"user","content":"Continue"}
                ]),
            );
            context.insert("add_generation_prompt".into(), false.into());
            context.insert("continue_final_message".into(), false.into());
            self.template
                .as_ref()
                .unwrap()
                .render(&context, &[])
                .is_ok_and(|rendered| rendered.text.contains(marker))
        });
        if *supported {
            return Ok(());
        }
        for message in messages.iter_mut().skip(1) {
            if message["role"] != "system" {
                continue;
            }
            let invalid = || {
                Error::frontend(FrontendError::Input(Failure::new(
                    "inline system messages require text content",
                )))
            };
            let text = match &message["content"] {
                Json::String(text) => text.clone(),
                Json::Array(parts) => parts
                    .iter()
                    .map(|part| {
                        if part["type"] != "text" {
                            return Err(invalid());
                        }
                        part["text"].as_str().ok_or_else(invalid)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .join("\n\n"),
                _ => return Err(invalid()),
            };
            message["role"] = "user".into();
            message["content"] = format!("<system>{text}</system>").into();
        }
        Ok(())
    }

    pub fn load(assets: FrontendAssets, template_defaults: Map<String, Json>) -> Result<Self> {
        Self::load_encoder(assets, template_defaults, PromptEncoder::Jinja, None, true)
    }

    pub fn load_with_settings(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        settings: &FrontendSettings,
    ) -> Result<Self> {
        Self::load_with_settings_and_marks(assets, template_defaults, settings, true)
    }

    /// Loads a frontend whose Jinja template does not require `{%- mark -%}` message boundaries
    /// (used for encode-only diffusion models with no prefix-cache checkpoint boundaries).
    pub fn load_with_settings_unmarked(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        settings: &FrontendSettings,
    ) -> Result<Self> {
        Self::load_with_settings_and_marks(assets, template_defaults, settings, false)
    }

    fn load_with_settings_and_marks(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        settings: &FrontendSettings,
        require_boundary_marks: bool,
    ) -> Result<Self> {
        if settings.prompt_encoder != PromptEncoder::Jinja && assets.chat_template.is_some() {
            return Err(deepseek::invalid(
                "official prompt encoding does not use a chat template asset",
            ));
        }
        if settings.prompt_encoder != PromptEncoder::Jinja
            && matches!(settings.template_encoding, TemplateEncoding::TokenSegments)
        {
            return Err(deepseek::invalid(
                "official prompt encoding requires text template encoding",
            ));
        }
        Self::load_encoder(
            assets,
            template_defaults,
            settings.prompt_encoder,
            settings.image_placeholder_token_id,
            require_boundary_marks,
        )
        .map(|frontend| {
            frontend
                .with_template_encoding(settings.template_encoding)
                .with_image_placeholder_text(settings)
        })
    }

    /// Records the token that request text may spell to position images.
    fn with_image_placeholder_text(mut self, settings: &FrontendSettings) -> Self {
        #[cfg(feature = "images")]
        let text = settings
            .image
            .as_ref()
            .and_then(images::ImageSettings::spelled_placeholder);
        #[cfg(not(feature = "images"))]
        let text = {
            let _ = settings;
            None::<&str>
        };
        self.spelled_image_placeholder = text.and_then(|text| self.tokenizer.token_to_id(text));
        self.controls.extend(self.spelled_image_placeholder);
        self
    }

    /// Adds the tokens that the prepared syntax names as markers (reasoning and tool-call
    /// delimiters, image tokens) to the controls. Such a marker is a control even when the
    /// tokenizer does not mark it special and the chat template does not name it. Tokens outside
    /// the added vocabulary, and whitespace, are ignored.
    pub fn with_controls(mut self, tokens: impl IntoIterator<Item = u32>) -> Self {
        let added = self.tokenizer.get_added_vocabulary().get_added_tokens_decoder();
        self.controls.extend(
            tokens
                .into_iter()
                .filter(|id| added.get(id).is_some_and(|token| !token.content.trim().is_empty())),
        );
        self
    }

    fn load_encoder(
        assets: FrontendAssets,
        template_defaults: Map<String, Json>,
        prompt_encoder: PromptEncoder,
        image_placeholder_token_id: Option<u32>,
        require_boundary_marks: bool,
    ) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(assets.tokenizer.read()?).map_err(|error| {
            Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                format!("invalid tokenizer: {error}"),
                error,
            )))
        })?;
        tokenizer.with_truncation(None).map_err(|error| {
            Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        tokenizer.with_padding(None);
        boundaries::preserve_offsets(&mut tokenizer);
        if prompt_encoder != PromptEncoder::Jinja
            && image_placeholder_token_id.is_some_and(|id| tokenizer.id_to_token(id).is_none())
        {
            return Err(deepseek::invalid(
                "image placeholder token ID is absent from the checkpoint tokenizer",
            ));
        }
        let template_bytes = match assets.chat_template {
            Some(asset) if prompt_encoder == PromptEncoder::Jinja => asset.read()?,
            _ if prompt_encoder != PromptEncoder::Jinja => Vec::new(),
            _ => {
                return Err(deepseek::invalid(
                    "Jinja prompt encoding requires a chat template asset",
                ));
            }
        };
        let template_source = String::from_utf8(template_bytes).map_err(|error| {
            Error::frontend(FrontendError::Template(Failure::caused_by(
                format!("chat template is not UTF-8: {error}"),
                error,
            )))
        })?;
        let template = if prompt_encoder == PromptEncoder::Jinja {
            let compiled = if require_boundary_marks {
                templates::compile(&template_source)
            } else {
                templates::compile_unmarked(&template_source)
            };
            Some(compiled.map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(error.to_string(), error)))
            })?)
        } else { None };
        let bos_token_id = assets
            .tokens
            .bos_token
            .as_deref()
            .and_then(|token| tokenizer.token_to_id(token));
        let mut defaults = Map::new();
        for (name, value) in [
            ("bos_token", assets.tokens.bos_token),
            ("eos_token", assets.tokens.eos_token),
            ("unk_token", assets.tokens.unk_token),
            ("sep_token", assets.tokens.sep_token),
            ("pad_token", assets.tokens.pad_token),
            ("cls_token", assets.tokens.cls_token),
            ("mask_token", assets.tokens.mask_token),
        ] {
            if let Some(value) = value {
                defaults.insert(name.into(), Json::String(value));
            }
        }
        if let Some(tokens) = assets.tokens.additional_special_tokens {
            defaults.insert(
                "additional_special_tokens".into(),
                Json::Array(tokens.values.into_iter().map(Json::String).collect()),
            );
        }
        defaults.insert(
            "add_generation_prompt".into(),
            Json::Bool(prompt_encoder != PromptEncoder::Jinja),
        );
        defaults.insert("tools".into(), Json::Null);
        defaults.insert("documents".into(), Json::Null);
        defaults.extend(template_defaults);
        let mut ordinary_tokenizer = tokenizer.clone();
        ordinary_tokenizer.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        // A token the template names in its text or writes through a default (a special-token
        // string of the tokenizer config, a recipe default, nested ones included) is a control.
        // Whitespace alone is never a marker, however often a template writes it.
        let controls = tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder()
            .iter()
            .filter(|(_, token)| {
                token.special
                    || (!token.content.trim().is_empty()
                        && (template_source.contains(&token.content)
                            || defaults.values().any(|value| json_names(value, &token.content))))
            })
            .map(|(&id, _)| id)
            .chain(image_placeholder_token_id)
            .collect();
        let straddle_half = tokenizer_straddle_half(&tokenizer);
        let frontend = Self {
            prompt_encoder,
            image_placeholder_token_id,
            bos_token_id,
            vocabulary_bytes: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            json_template_support: Default::default(),
            generation_prompt_prefix_invariant: Default::default(),
            generation_prompt_prefix_invariant_overrides: Default::default(),
            tokenizer,
            straddle_half,
            ordinary_tokenizer,
            controls,
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            template,
            template_source,
            defaults,
            encode_threads: EncodeThreadBudget::new(default_parallel_encode_threads()),
        };
        match prompt_encoder {
            PromptEncoder::Jinja | PromptEncoder::RawText => {}
            PromptEncoder::TmlV0 => tml::validate_defaults(&frontend)?,
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => deepseek::validate_defaults(&frontend)?,
        }
        Ok(frontend)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        Ok(encode_with_budget(&self.tokenizer, text, add_special_tokens, &self.encode_threads)?.0)
    }

    /// Encodes `text` without the added vocabulary, so a spelled control stays ordinary text.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        Ok(encode_with_budget(&self.ordinary_tokenizer, text, false, &self.encode_threads)?.0)
    }

    /// Encodes raw prompt text with `add_special_tokens = false` and no chat template rendering.
    pub fn encode_raw(&self, text: &str) -> Result<Vec<u32>> {
        self.encode(text, false)
    }

    /// Encodes a single text prompt for diffusion conditioning.
    ///
    /// Uses raw tokenization (`add_special_tokens = false`) when configured with
    /// [`PromptEncoder::RawText`], and renders a single user message through the configured
    /// prompt template otherwise.
    pub fn render_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        if self.prompt_encoder == PromptEncoder::RawText {
            return self.encode_raw(prompt);
        }
        let messages = [serde_json::json!({ "role": "user", "content": prompt })];
        let mut options = Map::new();
        options.insert("add_generation_prompt".into(), Json::Bool(true));
        Ok(self.render_chat(&messages, &options)?.token_ids)
    }

    pub fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(|error| {
                Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                    error.to_string(),
                    error,
                )))
            })
    }

    pub fn render_chat(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
    ) -> Result<RenderedPrompt> {
        match self.prompt_encoder {
            PromptEncoder::Jinja => {}
            PromptEncoder::TmlV0 => return tml::render(self, messages, options),
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => {
                return deepseek::render(self, messages, options);
            }
            PromptEncoder::RawText => {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "raw text prompt encoder does not support chat templates",
                ))));
            }
        }
        if messages.is_empty() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "Cannot apply chat template to an empty conversation. Provide at least one message.",
            ))));
        }
        Ok(self.render_jinja_inner(messages, options, None, false)?.0)
    }

    /// Renders `messages` while reusing verified tokenized prefixes from `previous` when
    /// available, returning `(rendered_prompt, next_prefix, reused_prefix_tokens)`.
    pub fn render_chat_with_prefix(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
        previous: Option<&RenderedPrefix>,
    ) -> Result<(RenderedPrompt, Option<RenderedPrefix>, usize)> {
        match self.prompt_encoder {
            PromptEncoder::Jinja => {}
            PromptEncoder::TmlV0 => {
                return tml::render_with_prefix(self, messages, options, previous, true);
            }
            PromptEncoder::DeepseekV4 | PromptEncoder::DeepseekV41 => {
                return deepseek::render_with_prefix(self, messages, options, previous, true);
            }
            PromptEncoder::RawText => {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "raw text prompt encoder does not support chat templates",
                ))));
            }
        }
        if messages.is_empty() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "Cannot apply chat template to an empty conversation. Provide at least one message.",
            ))));
        }
        self.render_jinja_inner(messages, options, previous, true)
    }

    fn render_jinja_inner(
        &self,
        messages: &[Json],
        options: &Map<String, Json>,
        previous: Option<&RenderedPrefix>,
        build_prefix: bool,
    ) -> Result<(RenderedPrompt, Option<RenderedPrefix>, usize)> {
        let mut context = self.defaults.clone();
        context.extend(options.clone());
        let continuation = match context.remove("continue_final_message") {
            None | Some(Json::Null | Json::Bool(false)) => None,
            Some(Json::Bool(true)) => Some("content".to_owned()),
            Some(Json::String(field)) if field.is_empty() => None,
            Some(Json::String(field)) => Some(field),
            _ => {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "continue_final_message must be a boolean or field name",
                ))));
            }
        };
        if continuation.is_some() && context.get("add_generation_prompt") == Some(&Json::Bool(true))
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "continue_final_message and add_generation_prompt are not compatible. Use continue_final_message when you want the model to continue the final message, and add_generation_prompt when you want to add a header that will prompt it to start a new assistant message instead.",
            ))));
        }
        if let Some(tools) = context.get("tools").filter(|value| !value.is_null()) {
            if !tools
                .as_array()
                .is_some_and(|values| values.iter().all(Json::is_object))
            {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "Tools should either be a JSON schema, or a callable function with type hints and a docstring suitable for auto-conversion to a schema.",
                ))));
            }
        }
        if let Some(documents) = context.get("documents").filter(|value| !value.is_null()) {
            if !documents
                .as_array()
                .is_some_and(|values| values.iter().all(Json::is_object))
            {
                return Err(Error::frontend(FrontendError::Input(Failure::new(
                    "Documents should be a list of dicts with 'title' and 'text' keys!",
                ))));
            }
        }
        let mut messages = messages.to_vec();
        let mut image_sources = Vec::new();
        let mut image_checkpoint_hints = Vec::new();
        let mut checkpoint_hints = Vec::new();
        for (index, message) in messages.iter_mut().enumerate() {
            if !message.is_object() {
                return Err(deepseek::invalid("messages must contain objects"));
            }
            if let Some(Json::Array(hints)) =
                message.as_object_mut().unwrap().remove("_checkpoint_hints")
            {
                checkpoint_hints.extend(
                    hints
                        .iter()
                        .filter_map(|hint| hint.as_u64().map(|count| (index, count as usize))),
                );
            }
            if let Some(parts) = message.get_mut("content").and_then(Json::as_array_mut) {
                for (part_index, part) in parts.iter_mut().enumerate() {
                    let kind = part
                        .get("type")
                        .and_then(Json::as_str)
                        .ok_or_else(|| deepseek::invalid("message content part requires type"))?;
                    if kind == "text" && !part.get("text").is_some_and(Json::is_string) {
                        return Err(deepseek::invalid("text content must be a string"));
                    }
                    if kind == "image_url" {
                        let url = part["image_url"]["url"]
                            .as_str()
                            .ok_or_else(|| deepseek::invalid("image_url.url must be a string"))?;
                        if checkpoint_hints.contains(&(index, part_index + 1)) {
                            image_checkpoint_hints.push(image_sources.len());
                        }
                        let image_index = image_sources.len();
                        image_sources.push(url.to_owned());
                        *part = serde_json::json!({"type":"image", "image_index":image_index});
                    }
                }
            }
        }
        let final_text = continuation
            .map(|field| self.mark_continuation(&mut messages, &field))
            .transpose()?;
        context.insert("messages".into(), Json::Array(messages));
        let default_names: Vec<_> = self
            .defaults
            .keys()
            .filter(|name| !options.contains_key(*name) && name.as_str() != "messages")
            .map(String::as_str)
            .collect();
        let rendered = self
            .template
            .as_ref()
            .unwrap()
            .render_with_defaults(&context, &checkpoint_hints, &default_names)
            .map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(
                    error.message.clone(),
                    error,
                )))
            })?;
        let ordinary = rendered.ordinary;
        let marks = rendered.marks;
        let rendered = rendered.text;
        let mut hint_bytes = marks
            .iter()
            .filter_map(|mark| match mark {
                jinja::Mark::Hint(byte) => Some(*byte),
                _ => None,
            })
            .collect();
        let segmented = matches!(self.template_encoding, TemplateEncoding::TokenSegments);
        let mut segments: Vec<TokenSegment> = if segmented {
            token_segments(&rendered, &mut hint_bytes).map_err(|error| {
                Error::frontend(FrontendError::Template(Failure::caused_by(
                    "chat template must render an array of text and allow_special segments",
                    error,
                )))
            })?
        } else {
            vec![TokenSegment {
                text: rendered,
                allow_special: true,
                image_index: None,
            }]
        };
        order_segment_images(&segments, &mut image_sources, &mut image_checkpoint_hints)?;
        let mut segment_ends = Vec::with_capacity(segments.len() + 1);
        segment_ends.push(0usize);
        for segment in &segments {
            segment_ends.push(segment_ends.last().unwrap() + segment.text.len());
        }
        let mut byte_boundaries = Vec::new();
        for mark in marks {
            match mark {
                jinja::Mark::Hint(_) => {}
                jinja::Mark::Byte(byte) if !segmented && byte <= *segment_ends.last().unwrap() => {
                    byte_boundaries.push(byte);
                }
                jinja::Mark::Position(count) if segmented => {
                    byte_boundaries.push(*segment_ends.get(count).ok_or_else(|| {
                        deepseek::invalid("mark position exceeds the rendered segment count")
                    })?);
                }
                _ => {
                    return Err(deepseek::invalid(
                        "text templates require byte marks; segmented templates require segment-count marks",
                    ));
                }
            }
        }
        let mut text: String = segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect();
        let continued = final_text.is_some();
        if let Some(final_text) = final_text {
            let marker = "CONTINUE_FINAL_MESSAGE_TAG";
            let index = text.rfind(marker).filter(|_| text.contains(final_text.trim())).ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("continue_final_message is set but the final message does not appear in the chat after applying the chat template!"))))?;
            let preserved_space = text[index + marker.len()..].starts_with(' ');
            text.truncate(index);
            if !preserved_space {
                text.truncate(text.trim_end().len());
            }
        }
        let marks_monotonic = !byte_boundaries.windows(2).any(|w| w[0] > w[1]);
        if !segmented && !continued && hint_bytes.is_empty() && marks_monotonic
            && let Some(RenderedPrefix {
                kind:
                    prefix::PrefixKind::JinjaText {
                        text: prev_text,
                        token_ids: prev_ids,
                        ordinary: prev_ordinary,
                        cuts: prev_cuts,
                        mark_ends: prev_marks,
                        has_images: prev_images,
                    },
            }) = previous
            && (self.spelled_image_placeholder.is_none()
                || (!*prev_images && image_sources.is_empty()))
            && tokenizer_is_parallel_eligible(&self.tokenizer, false)
        {
            if let Some((token_ids, message_boundaries, next_prefix, reused)) =
                self.try_reuse_jinja_text_prefix(
                    &text,
                    &ordinary,
                    &byte_boundaries,
                    image_sources.len(),
                    prev_text,
                    prev_ids,
                    prev_ordinary,
                    prev_cuts,
                    prev_marks,
                    build_prefix,
                )?
            {
                return Ok((
                    RenderedPrompt {
                        message_boundaries,
                        text,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints,
                        ordinary,
                    },
                    next_prefix,
                    reused,
                ));
            }
        }
        if segmented && !continued && hint_bytes.is_empty() && marks_monotonic
            && let Some(RenderedPrefix {
                kind:
                    prefix::PrefixKind::JinjaSegments {
                        text: prev_text,
                        token_ids: prev_ids,
                        segments: prev_segs,
                        mark_ends: prev_marks,
                    },
            }) = previous
        {
            if let Some((token_ids, message_boundaries, next_prefix, reused)) =
                self.try_reuse_jinja_segments_prefix(
                    &text,
                    &segments,
                    &byte_boundaries,
                    prev_text,
                    prev_ids,
                    prev_segs,
                    prev_marks,
                    build_prefix,
                )?
            {
                return Ok((
                    RenderedPrompt {
                        message_boundaries,
                        text,
                        token_ids,
                        image_sources,
                        image_checkpoint_hints,
                        ordinary: Vec::new(),
                    },
                    next_prefix,
                    reused,
                ));
            }
        }
        let mut token_ids = Vec::new();
        let mut offsets = Vec::new();
        let mut text_cuts = Vec::new();
        let mut dirty_tokens = Vec::new();
        let mut seg_meta = Vec::new();
        let mut remaining = text.len();
        let mut byte_start = 0usize;
        let mut active = Vec::with_capacity(segments.len());
        for segment in &mut segments {
            segment.text.truncate(remaining.min(segment.text.len()));
            let len = segment.text.len();
            remaining -= len;
            active.push((byte_start, segment.text.as_str(), segment.allow_special));
            byte_start += len;
            if remaining == 0 {
                break;
            }
        }
        if segmented {
            let inputs: Vec<_> = active.iter().map(|&(_, s, allow)| (s, allow)).collect();
            let encoded = self.encode_spans(&inputs)?;
            let total = encoded.total_tokens();
            token_ids.reserve(total);
            offsets.reserve(total);
            for (span_idx, (start, seg_text, allow_special)) in active.into_iter().enumerate() {
                let (seg_ids, seg_offsets) = encoded.get(span_idx);
                token_ids.extend_from_slice(seg_ids);
                offsets.extend(seg_offsets.iter().map(|&(a, b)| (start + a, start + b)));
                if build_prefix {
                    seg_meta.push((start + seg_text.len(), token_ids.len(), allow_special));
                }
            }
        } else {
            for (start, seg_text, allow_special) in active {
                let tokenizer = if allow_special {
                    &self.tokenizer
                } else {
                    &self.ordinary_tokenizer
                };
                let (seg_ids, seg_offsets) =
                    encode_with_budget(tokenizer, seg_text, false, &self.encode_threads)?;
                let first = token_ids.len();
                token_ids.reserve(seg_ids.len().saturating_add(64));
                offsets.reserve(seg_offsets.len().saturating_add(64));
                self.push_segment(
                    seg_text,
                    &ordinary,
                    &seg_ids,
                    &seg_offsets,
                    image_sources.len(),
                    &mut token_ids,
                    &mut offsets,
                    build_prefix.then_some(&mut text_cuts),
                    build_prefix.then_some(&mut dirty_tokens),
                )?;
                for span in &mut offsets[first..] {
                    *span = (start + span.0, start + span.1);
                }
            }
        }
        let message_boundaries =
            boundaries::token_ends(&byte_boundaries, &hint_bytes, &offsets, text.len())?;
        let next_prefix = build_prefix.then(|| {
            let mark_ends = prefix::record_mark_ends(&byte_boundaries, &offsets, text.len());
            if segmented {
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaSegments {
                        text: text.clone(),
                        token_ids: token_ids.clone(),
                        segments: seg_meta,
                        mark_ends,
                    },
                }
            } else {
                prefix::add_clean_mark_cuts(&mut text_cuts, &mark_ends, &token_ids, &offsets, &dirty_tokens);
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaText {
                        text: text.clone(),
                        token_ids: token_ids.clone(),
                        ordinary: ordinary.clone(),
                        cuts: text_cuts,
                        mark_ends,
                        has_images: !image_sources.is_empty(),
                    },
                }
            }
        });
        Ok((
            RenderedPrompt {
                message_boundaries,
                text,
                token_ids,
                image_sources,
                image_checkpoint_hints,
                // Segmented text is not the template output the ranges index.
                ordinary: if segmented { Vec::new() } else { ordinary },
            },
            next_prefix,
            0,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reuse_jinja_text_prefix(
        &self,
        text: &str,
        ordinary: &[std::ops::Range<usize>],
        byte_boundaries: &[usize],
        images: usize,
        prev_text: &str,
        prev_ids: &[u32],
        prev_ordinary: &[std::ops::Range<usize>],
        prev_cuts: &[prefix::TextCut],
        prev_marks: &[(usize, Option<usize>)],
        build_prefix: bool,
    ) -> Result<Option<(Vec<u32>, Vec<usize>, Option<RenderedPrefix>, usize)>> {
        let lcp = prefix::longest_common_prefix(text.as_bytes(), prev_text.as_bytes());
        for cut in prev_cuts.iter().rev().filter(|c| c.byte_end <= lcp) {
            if cut.byte_end == 0
                || cut.byte_end >= text.len()
                || cut.byte_end > prev_text.len()
                || cut.token_end == 0
                || cut.token_end > prev_ids.len()
            {
                continue;
            }
            if !prefix::ordinary_prefix_matches(ordinary, prev_ordinary, cut.byte_end) {
                continue;
            }
            let Some((last_id, last_span)) = verify_split_boundary_detail(
                &self.tokenizer,
                text,
                cut.byte_end,
                0,
                self.straddle_half,
            ) else {
                continue;
            };
            if last_id != cut.last_token_id || last_span != cut.last_token_span {
                continue;
            }
            // Verify every byte mark strictly inside the prefix is known before encoding suffix.
            if byte_boundaries
                .iter()
                .filter(|&&b| b < cut.byte_end)
                .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err())
            {
                continue;
            }
            let suffix = &text[cut.byte_end..];
            let suffix_ordinary = prefix::shift_ordinary_suffix(ordinary, cut.byte_end);
            let (seg_ids, seg_offsets) =
                encode_with_budget(&self.tokenizer, suffix, false, &self.encode_threads)?;
            let mut suffix_ids = Vec::with_capacity(seg_ids.len().saturating_add(64));
            let mut suffix_offsets = Vec::with_capacity(seg_offsets.len().saturating_add(64));
            let mut suffix_cuts = Vec::new();
            let mut suffix_dirty = Vec::new();
            let first_region_dirty = self.push_segment(
                suffix,
                &suffix_ordinary,
                &seg_ids,
                &seg_offsets,
                images,
                &mut suffix_ids,
                &mut suffix_offsets,
                build_prefix.then_some(&mut suffix_cuts),
                build_prefix.then_some(&mut suffix_dirty),
            )?;
            if !cut.after_closing_token && first_region_dirty {
                continue;
            }
            let total_tokens = cut.token_end + suffix_ids.len();
            let Some((mut message_boundaries, suffix_byte_marks)) = prefix::resolve_prefix_marks(
                byte_boundaries,
                cut.byte_end,
                cut.token_end,
                total_tokens,
                prev_marks,
            ) else {
                continue;
            };
            let suffix_boundary_tokens =
                boundaries::token_ends(&suffix_byte_marks, &[], &suffix_offsets, suffix.len())?;
            for tok in suffix_boundary_tokens {
                let shifted = cut.token_end + tok;
                if shifted < total_tokens && message_boundaries.last() != Some(&shifted) {
                    message_boundaries.push(shifted);
                }
            }
            let mut token_ids = Vec::with_capacity(total_tokens);
            token_ids.extend_from_slice(&prev_ids[..cut.token_end]);
            token_ids.extend_from_slice(&suffix_ids);
            let next_prefix = build_prefix.then(|| {
                let suffix_marks =
                    prefix::record_mark_ends(&suffix_byte_marks, &suffix_offsets, suffix.len());
                prefix::add_clean_mark_cuts(
                    &mut suffix_cuts,
                    &suffix_marks,
                    &suffix_ids,
                    &suffix_offsets,
                    &suffix_dirty,
                );
                let mut cuts: Vec<prefix::TextCut> = prev_cuts
                    .iter()
                    .filter(|c| c.byte_end <= cut.byte_end)
                    .cloned()
                    .collect();
                for mut sc in suffix_cuts {
                    sc.byte_end += cut.byte_end;
                    sc.token_end += cut.token_end;
                    sc.last_token_span = (
                        sc.last_token_span.0 + cut.byte_end,
                        sc.last_token_span.1 + cut.byte_end,
                    );
                    if cuts.last().is_none_or(|c| c.byte_end < sc.byte_end) {
                        cuts.push(sc);
                    }
                }
                let mut mark_ends: Vec<(usize, Option<usize>)> = prev_marks
                    .iter()
                    .copied()
                    .filter(|&(b, _)| b < cut.byte_end)
                    .collect();
                if byte_boundaries.contains(&cut.byte_end) {
                    mark_ends.push((cut.byte_end, Some(cut.token_end)));
                }
                for (b, tok) in suffix_marks {
                    mark_ends.push((b + cut.byte_end, tok.map(|t| t + cut.token_end)));
                }
                RenderedPrefix {
                    kind: prefix::PrefixKind::JinjaText {
                        text: text.to_owned(),
                        token_ids: token_ids.clone(),
                        ordinary: ordinary.to_vec(),
                        cuts,
                        mark_ends,
                        has_images: images > 0,
                    },
                }
            });
            return Ok(Some((token_ids, message_boundaries, next_prefix, cut.token_end)));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_reuse_jinja_segments_prefix(
        &self,
        text: &str,
        segments: &[TokenSegment],
        byte_boundaries: &[usize],
        prev_text: &str,
        prev_ids: &[u32],
        prev_segs: &[(usize, usize, bool)],
        prev_marks: &[(usize, Option<usize>)],
        build_prefix: bool,
    ) -> Result<Option<(Vec<u32>, Vec<usize>, Option<RenderedPrefix>, usize)>> {
        let mut matched = 0usize;
        let mut prev_byte_start = 0usize;
        let mut cut_byte = 0usize;
        let mut cut_tok = 0usize;
        for (segment, &(seg_byte_end, seg_tok_end, seg_special)) in
            segments.iter().zip(prev_segs.iter())
        {
            if segment.allow_special != seg_special
                || seg_byte_end > prev_text.len()
                || seg_tok_end > prev_ids.len()
                || segment.text.as_bytes() != &prev_text.as_bytes()[prev_byte_start..seg_byte_end]
            {
                break;
            }
            matched += 1;
            prev_byte_start = seg_byte_end;
            cut_byte = seg_byte_end;
            cut_tok = seg_tok_end;
        }
        if matched == 0 || cut_tok == 0 {
            return Ok(None);
        }
        if byte_boundaries
            .iter()
            .filter(|&&b| b < cut_byte)
            .any(|&b| prev_marks.binary_search_by_key(&b, |(m, _)| *m).is_err())
        {
            return Ok(None);
        }
        let suffix_inputs: Vec<_> = segments[matched..]
            .iter()
            .map(|segment| (segment.text.as_str(), segment.allow_special))
            .collect();
        let encoded_suffix = self.encode_spans(&suffix_inputs)?;
        let suffix_total = encoded_suffix.total_tokens();
        let mut suffix_ids = Vec::with_capacity(suffix_total);
        let mut suffix_offsets = Vec::with_capacity(suffix_total);
        let mut suffix_byte_start = 0usize;
        let mut seg_meta = if build_prefix {
            prev_segs[..matched].to_vec()
        } else {
            Vec::new()
        };
        for (span_idx, segment) in segments[matched..].iter().enumerate() {
            let (seg_ids, seg_offsets) = encoded_suffix.get(span_idx);
            suffix_ids.extend_from_slice(seg_ids);
            suffix_offsets.extend(
                seg_offsets
                    .iter()
                    .map(|&(a, b)| (suffix_byte_start + a, suffix_byte_start + b)),
            );
            suffix_byte_start += segment.text.len();
            if build_prefix {
                seg_meta.push((
                    cut_byte + suffix_byte_start,
                    cut_tok + suffix_ids.len(),
                    segment.allow_special,
                ));
            }
        }
        let total_tokens = cut_tok + suffix_ids.len();
        let Some((mut message_boundaries, suffix_byte_marks)) = prefix::resolve_prefix_marks(
            byte_boundaries,
            cut_byte,
            cut_tok,
            total_tokens,
            prev_marks,
        ) else {
            return Ok(None);
        };
        let suffix_len = text.len() - cut_byte;
        let suffix_boundary_tokens =
            boundaries::token_ends(&suffix_byte_marks, &[], &suffix_offsets, suffix_len)?;
        for tok in suffix_boundary_tokens {
            let shifted = cut_tok + tok;
            if shifted < total_tokens && message_boundaries.last() != Some(&shifted) {
                message_boundaries.push(shifted);
            }
        }
        let mut token_ids = Vec::with_capacity(total_tokens);
        token_ids.extend_from_slice(&prev_ids[..cut_tok]);
        token_ids.extend_from_slice(&suffix_ids);
        let next_prefix = build_prefix.then(|| {
            let suffix_marks =
                prefix::record_mark_ends(&suffix_byte_marks, &suffix_offsets, suffix_len);
            let mut mark_ends: Vec<(usize, Option<usize>)> = prev_marks
                .iter()
                .copied()
                .filter(|&(b, _)| b < cut_byte)
                .collect();
            if byte_boundaries.contains(&cut_byte) {
                mark_ends.push((cut_byte, Some(cut_tok)));
            }
            for (b, tok) in suffix_marks {
                mark_ends.push((b + cut_byte, tok.map(|t| t + cut_tok)));
            }
            RenderedPrefix {
                kind: prefix::PrefixKind::JinjaSegments {
                    text: text.to_owned(),
                    token_ids: token_ids.clone(),
                    segments: seg_meta,
                    mark_ends,
                },
            }
        });
        Ok(Some((token_ids, message_boundaries, next_prefix, cut_tok)))
    }

    /// Appends the tokens of a prompt segment to `ids_out` and `offsets_out`, with byte spans
    /// relative to `text`, so that request text spelling a control stays ordinary. `ids` and
    /// `offsets` are the segment encoded with the added vocabulary. Added tokens other than
    /// spelled controls (template controls and lexical tokens such as `/nothink`) delimit
    /// regions; only a region that holds a spelled control is encoded again without the added
    /// vocabulary.
    ///
    /// For chunk-safe tokenizers, large clean spans within a dirty region are retained from pass 1
    /// across verified split boundaries so only narrow windows around spelled controls are
    /// re-encoded, falling back to full-region re-encoding whenever verified cuts are unavailable
    /// or spelled controls are dense. Any second encoding allocates host memory after the host
    /// cache is sized, drawing on the headroom `host_pool_budget` (`selene/src/offload.rs`) leaves
    /// unallocated: `host_service_headroom_bytes(total)` plus one twentieth of total memory.
    #[allow(clippy::too_many_arguments)]
    fn push_segment(
        &self,
        text: &str,
        ordinary: &[std::ops::Range<usize>],
        ids: &[u32],
        offsets: &[(usize, usize)],
        images: usize,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
        mut cuts_out: Option<&mut Vec<prefix::TextCut>>,
        mut dirty_ranges_out: Option<&mut Vec<std::ops::Range<usize>>>,
    ) -> Result<bool> {
        let added = self
            .tokenizer
            .get_added_vocabulary()
            .get_added_tokens_decoder();
        // An added token with lstrip or rstrip also covers adjacent whitespace, which may be
        // request text. Only the token's own bytes decide whether the request spelled it.
        let spelled = |at: usize| {
            let (start, end) = offsets[at];
            let own = added.get(&ids[at]).and_then(|token| {
                let found = text.get(start..end)?.find(token.content.as_str())?;
                Some(start + found..start + found + token.content.len())
            });
            let own = own.unwrap_or(start..end);
            overlaps_ordinary(ordinary, own.start, own.end)
        };
        // The request positions images by spelling their placeholder when the spelled and
        // template-written placeholders together account for every attached image.
        let positional = self.spelled_image_placeholder.filter(|id| {
            let requested = (0..ids.len()).filter(|&at| ids[at] == *id && spelled(at)).count();
            let written = ids.iter().filter(|token| *token == id).count() - requested;
            requested > 0 && written + requested == images
        });
        // A token ends a region when it is a template control or a lexical added token, or the
        // image placeholder that positions an attached image.
        let closes = |at: usize| {
            let id = ids[at];
            (added.contains_key(&id) && !(self.controls.contains(&id) && spelled(at)))
                || positional == Some(id)
        };
        let (mut from, mut from_byte, mut dirty) = (0, 0, false);
        let mut first_region = true;
        let mut first_region_dirty = false;
        for at in 0..=ids.len() {
            if at < ids.len() && !closes(at) {
                dirty |= self.controls.contains(&ids[at]) && added.contains_key(&ids[at]);
                continue;
            }
            if first_region {
                first_region_dirty = dirty;
                first_region = false;
            }
            let out_start = ids_out.len();
            if dirty {
                let end = offsets.get(at).map_or(text.len(), |span| span.0);
                self.push_dirty_region(
                    text,
                    ids,
                    offsets,
                    from..at,
                    from_byte..end,
                    |idx| self.controls.contains(&ids[idx]) && added.contains_key(&ids[idx]),
                    ids_out,
                    offsets_out,
                )?;
                if let Some(ranges) = dirty_ranges_out.as_deref_mut()
                    && ids_out.len() > out_start
                {
                    ranges.push(out_start..ids_out.len());
                }
            } else {
                ids_out.extend_from_slice(&ids[from..at]);
                offsets_out.extend_from_slice(&offsets[from..at]);
            }
            if at < ids.len() {
                ids_out.push(ids[at]);
                offsets_out.push(offsets[at]);
                from_byte = offsets[at].1;
                if let Some(cuts) = cuts_out.as_deref_mut()
                    && offsets[at].1 > 0
                {
                    cuts.push(prefix::TextCut {
                        byte_end: offsets[at].1,
                        token_end: ids_out.len(),
                        last_token_id: ids[at],
                        last_token_span: offsets[at],
                        after_closing_token: true,
                    });
                }
            }
            from = at + 1;
            dirty = false;
        }
        Ok(first_region_dirty)
    }

    /// Re-encodes a dirty region (`region_tokens`, covering `region_bytes`) without the added
    /// vocabulary while preserving clean spans from pass 1 across verified split boundaries.
    ///
    /// `is_spelled_control` identifies the spelled controls in `region_tokens` (all other added
    /// tokens close the region in `push_segment`). Clean gaps between those controls were encoded
    /// by pass 1 without added-token matches, so splitting a gap at a verified
    /// `ordinary_tokenizer` boundary whose straddling window stays inside the gap yields exact
    /// token and offset parity with re-encoding the entire region.
    #[allow(clippy::too_many_arguments)]
    fn push_dirty_region(
        &self,
        text: &str,
        ids: &[u32],
        offsets: &[(usize, usize)],
        region_tokens: std::ops::Range<usize>,
        region_bytes: std::ops::Range<usize>,
        is_spelled_control: impl Fn(usize) -> bool,
        ids_out: &mut Vec<u32>,
        offsets_out: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        if region_bytes.end.saturating_sub(region_bytes.start) < DIRTY_WINDOW_MIN_REGION_BYTES
            || !tokenizer_is_parallel_eligible(&self.ordinary_tokenizer, false)
        {
            return self.push_ordinary(text, region_bytes, ids_out, offsets_out);
        }

        let straddle = PARALLEL_ENCODE_MIN_STRADDLE_BYTES;

        let mut dirty_byte_start: Option<usize> = None;
        let mut gap_tok_start = region_tokens.start;
        let mut gap_byte_start = region_bytes.start;

        for idx in region_tokens.clone() {
            if !is_spelled_control(idx) {
                continue;
            }
            let gap_tok_end = idx;
            let gap_byte_end = offsets[idx].0;
            let gap_len = gap_byte_end.saturating_sub(gap_byte_start);

            if let Some(open_dirty) = dirty_byte_start {
                // Interior clean gap between consecutive spelled controls: keep a verified clean
                // middle slice only if it saves at least `DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES`,
                // so dense controls coalesce into one parallelizable `push_ordinary` call.
                if gap_len >= DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES + 2 * straddle {
                    let start_lo = gap_byte_start.saturating_add(straddle);
                    let start_hi = start_lo.saturating_add(DIRTY_WINDOW_SEARCH_BYTES).min(
                        gap_byte_end
                            .saturating_sub(DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES + straddle),
                    );
                    if let Some((cut_r, tok_r, win_r_end)) = find_gap_cut(
                        &self.ordinary_tokenizer,
                        text,
                        gap_byte_start..gap_byte_end,
                        gap_tok_start..gap_tok_end,
                        ids,
                        offsets,
                        start_lo..start_hi,
                        gap_byte_start,
                        straddle,
                        false,
                    ) {
                        let end_hi = gap_byte_end.saturating_sub(straddle);
                        let end_lo = end_hi
                            .saturating_sub(DIRTY_WINDOW_SEARCH_BYTES)
                            .max(cut_r.saturating_add(DIRTY_WINDOW_MIN_INTERIOR_KEEP_BYTES))
                            .max(win_r_end.saturating_add(straddle));
                        if let Some((cut_l, tok_l, _)) = find_gap_cut(
                            &self.ordinary_tokenizer,
                            text,
                            gap_byte_start..gap_byte_end,
                            gap_tok_start..gap_tok_end,
                            ids,
                            offsets,
                            end_lo..end_hi,
                            win_r_end,
                            straddle,
                            true,
                        ) && tok_l > tok_r
                        {
                            self.push_ordinary(text, open_dirty..cut_r, ids_out, offsets_out)?;
                            ids_out.extend_from_slice(&ids[tok_r..tok_l]);
                            offsets_out.extend_from_slice(&offsets[tok_r..tok_l]);
                            dirty_byte_start = Some(cut_l);
                        }
                    }
                }
            } else {
                // Leading clean gap before the first spelled control in the region.
                let mut opened = region_bytes.start;
                if gap_len >= DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES + straddle {
                    let end_hi = gap_byte_end.saturating_sub(straddle);
                    let end_lo = end_hi
                        .saturating_sub(DIRTY_WINDOW_SEARCH_BYTES)
                        .max(gap_byte_start.saturating_add(DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES))
                        .max(gap_byte_start.saturating_add(straddle));
                    if let Some((cut_l, tok_l, _)) = find_gap_cut(
                        &self.ordinary_tokenizer,
                        text,
                        gap_byte_start..gap_byte_end,
                        gap_tok_start..gap_tok_end,
                        ids,
                        offsets,
                        end_lo..end_hi,
                        gap_byte_start,
                        straddle,
                        true,
                    ) {
                        ids_out.extend_from_slice(&ids[region_tokens.start..tok_l]);
                        offsets_out.extend_from_slice(&offsets[region_tokens.start..tok_l]);
                        opened = cut_l;
                    }
                }
                dirty_byte_start = Some(opened);
            }

            gap_tok_start = idx + 1;
            gap_byte_start = offsets[idx].1;
        }

        let Some(open_dirty) = dirty_byte_start else {
            return self.push_ordinary(text, region_bytes, ids_out, offsets_out);
        };

        // Trailing clean gap after the last spelled control in the region.
        let tail_len = region_bytes.end.saturating_sub(gap_byte_start);
        if tail_len >= DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES + straddle {
            let start_lo = gap_byte_start.saturating_add(straddle);
            let start_hi = start_lo
                .saturating_add(DIRTY_WINDOW_SEARCH_BYTES)
                .min(region_bytes.end.saturating_sub(DIRTY_WINDOW_MIN_EDGE_KEEP_BYTES))
                .min(region_bytes.end.saturating_sub(straddle));
            if let Some((cut_r, tok_r, _)) = find_gap_cut(
                &self.ordinary_tokenizer,
                text,
                gap_byte_start..region_bytes.end,
                gap_tok_start..region_tokens.end,
                ids,
                offsets,
                start_lo..start_hi,
                gap_byte_start,
                straddle,
                false,
            ) {
                self.push_ordinary(text, open_dirty..cut_r, ids_out, offsets_out)?;
                ids_out.extend_from_slice(&ids[tok_r..region_tokens.end]);
                offsets_out.extend_from_slice(&offsets[tok_r..region_tokens.end]);
                return Ok(());
            }
        }

        self.push_ordinary(text, open_dirty..region_bytes.end, ids_out, offsets_out)
    }

    /// Statelessly batch-encodes independent prompt spans `(text, allow_special)`,
    /// deduplicating identical spans within the call and partitioning work by byte weight
    /// across `encode_threads` without retaining cross-request cache state.
    pub(super) fn encode_spans(&self, spans: &[(&str, bool)]) -> Result<EncodedSpans> {
        if spans.is_empty() {
            return Ok(EncodedSpans {
                unique: Vec::new(),
                index: Vec::new(),
            });
        }
        let mut unique: Vec<(Vec<u32>, Vec<(usize, usize)>)> = Vec::new();
        let mut index = Vec::with_capacity(spans.len());
        let mut to_encode = Vec::new();
        let mut empty_slot: Option<usize> = None;
        let mut seen: std::collections::HashMap<(&str, bool), usize> = Default::default();
        for (span_idx, &(text, allow_special)) in spans.iter().enumerate() {
            if text.is_empty() {
                let slot = *empty_slot.get_or_insert_with(|| {
                    let s = unique.len();
                    unique.push((Vec::new(), Vec::new()));
                    s
                });
                index.push(slot);
                continue;
            }
            if let Some(&slot) = seen.get(&(text, allow_special)) {
                index.push(slot);
                continue;
            }
            let slot = unique.len();
            unique.push((Vec::new(), Vec::new()));
            seen.insert((text, allow_special), slot);
            index.push(slot);
            to_encode.push((slot, span_idx, text.len()));
        }
        if to_encode.is_empty() {
            return Ok(EncodedSpans { unique, index });
        }
        let encode_one = |span_idx: usize, parallel_single: bool| -> Result<(Vec<u32>, Vec<(usize, usize)>)> {
            let (text, allow_special) = spans[span_idx];
            let tok = if allow_special {
                &self.tokenizer
            } else {
                &self.ordinary_tokenizer
            };
            if parallel_single {
                encode_with_budget(tok, text, false, &self.encode_threads)
            } else {
                let enc = tok.encode(text, false).map_err(map_tokenizer_error)?;
                Ok((enc.get_ids().to_vec(), enc.get_offsets().to_vec()))
            }
        };
        let total_bytes: usize = to_encode.iter().map(|&(_, _, len)| len).sum();
        let max_threads = self.encode_threads.max_threads();
        let large_cut = (total_bytes / max_threads.max(1)).max(PARALLEL_ENCODE_MIN_BYTES);
        let mut small = Vec::new();
        let mut small_bytes = 0usize;
        for (slot, span_idx, len) in to_encode {
            let tok = if spans[span_idx].1 {
                &self.tokenizer
            } else {
                &self.ordinary_tokenizer
            };
            if max_threads >= 2 && len > large_cut && tokenizer_is_parallel_eligible(tok, false) {
                unique[slot] = encode_one(span_idx, true)?;
            } else {
                small_bytes += len;
                small.push((slot, span_idx, len));
            }
        }
        if small.len() >= 2 && small_bytes >= PARALLEL_ENCODE_MIN_BYTES && max_threads >= 2 {
            let desired = (small_bytes / PARALLEL_ENCODE_TARGET_CHUNK_BYTES).clamp(2, small.len());
            let mut permit = self.encode_threads.acquire(desired);
            let threads = permit.threads().min(small.len());
            if threads >= 2 {
                small.sort_unstable_by(|a, b| b.2.cmp(&a.2));
                let mut buckets: Vec<(usize, Vec<(usize, usize)>)> =
                    (0..threads).map(|_| (0, Vec::new())).collect();
                for (slot, span_idx, len) in small {
                    let bucket = buckets.iter_mut().min_by_key(|(w, _)| *w).unwrap();
                    bucket.0 += len;
                    bucket.1.push((slot, span_idx));
                }
                buckets.retain(|(_, items)| !items.is_empty());
                permit.shrink_to(buckets.len());
                let run = |items: &[(usize, usize)]| {
                    items
                        .iter()
                        .map(|&(slot, span_idx)| {
                            encode_one(span_idx, false).map(|(ids, o)| (slot, ids, o))
                        })
                        .collect::<Result<Vec<_>>>()
                };
                let parts = std::thread::scope(|scope| {
                    let handles: Vec<_> = buckets[1..]
                        .iter()
                        .map(|(_, items)| {
                            scope.spawn(move || {
                                #[cfg(test)]
                                let _helper = self.encode_threads.enter_helper();
                                run(items)
                            })
                        })
                        .collect();
                    let mut out = Vec::with_capacity(buckets.len());
                    out.push(run(&buckets[0].1));
                    out.extend(handles.into_iter().map(|h| h.join().unwrap()));
                    out
                });
                for part in parts {
                    for (slot, ids, offs) in part? {
                        unique[slot] = (ids, offs);
                    }
                }
            } else {
                for (slot, span_idx, _) in small {
                    unique[slot] = encode_one(span_idx, false)?;
                }
            }
        } else {
            for (slot, span_idx, _) in small {
                unique[slot] = encode_one(span_idx, true)?;
            }
        }
        Ok(EncodedSpans { unique, index })
    }

    /// Appends the encoding of `text[range]` without the added vocabulary, with byte spans
    /// relative to `text`.
    fn push_ordinary(
        &self,
        text: &str,
        range: std::ops::Range<usize>,
        ids: &mut Vec<u32>,
        offsets: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        let (part_ids, part_offsets) = encode_with_budget(
            &self.ordinary_tokenizer,
            &text[range.clone()],
            false,
            &self.encode_threads,
        )?;
        ids.extend_from_slice(&part_ids);
        offsets.extend(
            part_offsets
                .into_iter()
                .map(|(a, b)| (range.start + a, range.start + b)),
        );
        Ok(())
    }

    fn mark_continuation(&self, messages: &mut [Json], field: &str) -> Result<String> {
        let message = messages.last_mut().ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new(
                "list index out of range",
            )))
        })?;
        let value = message.get_mut(field).filter(|value| !value.is_null()).ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new(format!("continue_final_message is set but the final message has no \"{field}\" to continue!")))))?;
        if !self.template_source.contains(field) {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                format!(
                    "continue_final_message is set to \"{field}\" but this is not an accepted field in the chat_template"
                ),
            ))));
        }
        let text = if let Some(blocks) = value.as_array_mut() {
            blocks
                .iter_mut()
                .rev()
                .find_map(|block| block.get_mut("text"))
                .and_then(|value| value.as_str())
                .map(str::to_owned)
        } else {
            value.as_str().map(str::to_owned)
        };
        let original = text.ok_or_else(|| Error::frontend(FrontendError::Input(Failure::new("continue_final_message is set but we could not find any text to continue in the final message!"))))?;
        let target = if let Some(blocks) = value.as_array_mut() {
            blocks
                .iter_mut()
                .rev()
                .find_map(|block| block.get_mut("text"))
                .unwrap()
        } else {
            value
        };
        *target = Json::String(format!("{original}CONTINUE_FINAL_MESSAGE_TAG "));
        Ok(original)
    }

    #[cfg(feature = "server")]
    pub(crate) fn prepare_token_bytes(&self) -> Result<()> {
        self.vocabulary_bytes.get_or_init(|| vocabulary::VocabularyBytes::new(&self.tokenizer))
            .as_ref().map(|_| ()).map_err(Clone::clone)
    }

    pub fn token_bytes(&self, token: u32) -> Result<&[u8]> {
        self.vocabulary_bytes.get_or_init(|| vocabulary::VocabularyBytes::new(&self.tokenizer))
            .as_ref().map_err(Clone::clone)?.get(token)
    }

    pub fn incremental_decoder(&self, skip_special_tokens: bool) -> IncrementalDecoder<'_> {
        IncrementalDecoder {
            tokenizer: &self.tokenizer,
            skip_special_tokens,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            finished: false,
        }
    }
}

pub struct IncrementalDecoder<'a> {
    tokenizer: &'a Tokenizer,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    finished: bool,
}

impl IncrementalDecoder<'_> {
    pub fn push(&mut self, token_ids: &[u32]) -> Result<Option<String>> {
        if self.finished {
            return Err(Error::frontend(FrontendError::Tokenizer(Failure::new(
                "incremental decoder is finished",
            ))));
        }
        if token_ids.is_empty() {
            return Ok(None);
        }
        tokenizers::tokenizer::step_decode_stream(
            self.tokenizer,
            token_ids.to_vec(),
            self.skip_special_tokens,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|error| {
            Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                error.to_string(),
                error,
            )))
        })
    }

    #[cfg(feature = "server")]
    pub(crate) fn pending_text(&self) -> Result<String> {
        let text = self.tokenizer.decode(&self.ids, self.skip_special_tokens).map_err(|e| e.to_string())?;
        Ok(text.strip_prefix(&self.prefix).ok_or("decoder changed its emitted prefix")?.to_owned())
    }

    pub fn finish(&mut self) -> Result<String> {
        if self.finished {
            return Ok(String::new());
        }
        let remainder = self
            .tokenizer
            .decode(&self.ids, self.skip_special_tokens)
            .map_err(|error| {
                Error::frontend(FrontendError::Tokenizer(Failure::boxed(
                    error.to_string(),
                    error,
                )))
            })?;
        let suffix = remainder
            .strip_prefix(&self.prefix)
            .ok_or_else(|| {
                Error::frontend(FrontendError::Tokenizer(Failure::new(
                    "incremental decoder final text changed its emitted prefix",
                )))
            })?
            .to_owned();
        self.finished = true;
        Ok(suffix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontend_is_shareable_between_native_request_workers() {
        fn require_send_sync<T: Send + Sync>() {}
        require_send_sync::<Frontend>();
    }

    fn role_frontend(guard: &str) -> Frontend {
        let source = format!(
            "{{% for message in messages %}}{guard}{{{{ message.role }}}}:{{{{ message.content }}}}\n{{% endfor %}}"
        );
        let template = Some(jinja::CompiledTemplate::compile(&source).unwrap());
        Frontend {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            controls: Default::default(),
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            straddle_half: 0,
            template,
            template_source: source,
            bos_token_id: None,
            vocabulary_bytes: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            json_template_support: Default::default(),
            generation_prompt_prefix_invariant: Default::default(),
            generation_prompt_prefix_invariant_overrides: Default::default(),
            defaults: Map::new(),
            encode_threads: EncodeThreadBudget::new(1),
        }
    }

    #[test]
    fn inline_system_roles_follow_template_capability() {
        let source = serde_json::json!([
            {"role":"system","content":"Initial instructions"},
            {"role":"user","content":"Hello"},
            {"role":"system","content":[
                {"type":"text","text":"Environment"},
                {"type":"text","text":"Use the repository"}
            ]},
            {"role":"assistant","content":"Ready"},
            {"role":"user","content":"Continue"}
        ]);
        let original = source.as_array().unwrap();
        for (guard, supported) in [
            ("", true),
            (
                "{% if message.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}",
                false,
            ),
            (
                "{% if message.role == 'system' and not loop.first %}{% continue %}{% endif %}",
                false,
            ),
        ] {
            let frontend = role_frontend(guard);
            let mut messages = original.clone();
            frontend
                .normalize_inline_system_messages(&mut messages)
                .unwrap();
            assert_eq!(&messages[..2], &original[..2]);
            assert_eq!(&messages[3..], &original[3..]);
            if supported {
                assert_eq!(messages, *original);
            } else {
                assert_eq!(
                    messages[2],
                    serde_json::json!({
                        "role":"user","content":"<system>Environment\n\nUse the repository</system>"
                    })
                );
                frontend.render_chat(&messages, &Map::new()).unwrap();
            }
            let once = messages.clone();
            frontend
                .normalize_inline_system_messages(&mut messages)
                .unwrap();
            assert_eq!(messages, once);
        }
    }

    #[test]
    fn inline_system_conversion_preserves_text_and_rejects_nontext() {
        let frontend = role_frontend(
            "{% if message.role == 'system' and not loop.first %}{{ raise_exception('system must be first') }}{% endif %}",
        );
        let mut messages = vec![
            serde_json::json!({"role":"user","content":"Hello"}),
            serde_json::json!({"role":"system","content":"\nUse <tag> & café.\n"}),
        ];
        frontend
            .normalize_inline_system_messages(&mut messages)
            .unwrap();
        assert_eq!(
            messages[1]["content"],
            "<system>\nUse <tag> & café.\n</system>"
        );
        messages[1] = serde_json::json!({"role":"system","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]});
        assert!(
            frontend
                .normalize_inline_system_messages(&mut messages)
                .is_err()
        );
    }

    #[test]
    fn generation_prompt_prefix_invariance_and_trailing_mutation_detection() {
        let make_frontend = |source: &str| {
            let mut tok = byte_level_bpe_tokenizer(&[]);
            let _ = tok.add_special_tokens([
                tokenizers::AddedToken::from("<|s|>", true),
                tokenizers::AddedToken::from("<|e|>", true),
                tokenizers::AddedToken::from("<think>", true),
                tokenizers::AddedToken::from("</think>", true),
            ]);
            let ord = byte_level_bpe_tokenizer(&[]);
            let mut defaults = Map::new();
            defaults.insert("add_generation_prompt".into(), Json::Bool(true));
            Frontend {
                prompt_encoder: PromptEncoder::Jinja,
                image_placeholder_token_id: None,
                ordinary_tokenizer: ord,
                controls: Default::default(),
                spelled_image_placeholder: None,
                template_encoding: TemplateEncoding::Text,
                tokenizer: tok,
                straddle_half: 4,
                template: Some(jinja::CompiledTemplate::compile(source).unwrap()),
                template_source: source.to_owned(),
                bos_token_id: None,
                vocabulary_bytes: Default::default(),
                effort_levels: Default::default(),
                inline_system_messages: Default::default(),
                json_template_support: Default::default(),
                generation_prompt_prefix_invariant: Default::default(),
                generation_prompt_prefix_invariant_overrides: Default::default(),
                defaults,
                encode_threads: EncodeThreadBudget::new(1),
            }
        };

        // Prefix-invariant template: always emits <think></think> even when reasoning is stripped.
        let invariant_src = concat!(
            "{%- for m in messages -%}",
            "{{- '<|s|>' + m.role + '\n' -}}",
            "{%- if m.role == 'assistant' -%}",
            "{{- '<think>' + (m.reasoning_content | default('')) + '</think>' + m.content -}}",
            "{%- else -%}{{- m.content -}}{%- endif -%}",
            "{{- '<|e|>\n' -}}{%- mark -%}{%- endfor -%}",
            "{%- if add_generation_prompt -%}{{- '<|s|>assistant\n<think>' -}}{%- endif -%}",
        );
        let fe_inv = make_frontend(invariant_src);
        assert!(fe_inv.generation_prompt_is_prefix_invariant(&Map::new()));

        // Stripping template: omits <think> on historical assistant turns without reasoning.
        let stripping_src = concat!(
            "{%- for m in messages -%}",
            "{{- '<|s|>' + m.role + '\n' -}}",
            "{%- if m.role == 'assistant' and m.reasoning_content is defined and loop.last -%}",
            "{{- '<think>' + m.reasoning_content + '</think>' + m.content -}}",
            "{%- else -%}{{- m.content -}}{%- endif -%}",
            "{{- '<|e|>\n' -}}{%- mark -%}{%- endfor -%}",
            "{%- if add_generation_prompt -%}{{- '<|s|>assistant\n<think>' -}}{%- endif -%}",
        );
        let fe_strip = make_frontend(stripping_src);
        assert!(!fe_strip.generation_prompt_is_prefix_invariant(&Map::new()));

        // Trailing-message mutation detection across RenderedPrefix turns.
        let turn0_msgs = [
            serde_json::json!({"role": "system", "content": "Sys"}),
            serde_json::json!({"role": "user", "content": "User0"}),
            serde_json::json!({"role": "user", "content": "Eph0"}),
        ];
        let turn1_mutated = [
            serde_json::json!({"role": "system", "content": "Sys"}),
            serde_json::json!({"role": "user", "content": "User0"}),
            serde_json::json!({"role": "assistant", "content": "A0"}),
            serde_json::json!({"role": "user", "content": "Tool1"}),
            serde_json::json!({"role": "user", "content": "Eph1"}),
        ];
        let turn1_normal = [
            serde_json::json!({"role": "system", "content": "Sys"}),
            serde_json::json!({"role": "user", "content": "User0"}),
            serde_json::json!({"role": "user", "content": "Eph0"}),
            serde_json::json!({"role": "assistant", "content": "A0"}),
            serde_json::json!({"role": "user", "content": "Tool1"}),
        ];
        let (_, p0, _) = fe_inv.render_chat_with_prefix(&turn0_msgs, &Map::new(), None).unwrap();
        let p0 = p0.unwrap();
        let (_, p1_mut, _) = fe_inv.render_chat_with_prefix(&turn1_mutated, &Map::new(), Some(&p0)).unwrap();
        let (_, p1_norm, _) = fe_inv.render_chat_with_prefix(&turn1_normal, &Map::new(), Some(&p0)).unwrap();
        assert!(p0.trailing_message_mutated(p1_mut.as_ref().unwrap(), 3));
        assert!(!p0.trailing_message_mutated(p1_norm.as_ref().unwrap(), 3));

        // Non-allowlisted thinking/history template kwargs (such as `clear_thinking` and
        // `thinking_mode`) must bypass the cached default OnceLock and affect probing, while
        // non-formatting keys (such as `tools`) reuse the cached default.
        let kwarg_src = concat!(
            "{%- for m in messages -%}",
            "{{- '<|s|>' + m.role + '\n' -}}",
            "{%- if m.role == 'assistant' -%}",
            "{%- if clear_thinking and not loop.last -%}{{- m.content -}}",
            "{%- else -%}{{- '<think>' + (m.reasoning_content | default('')) + '</think>' + m.content -}}{%- endif -%}",
            "{%- else -%}{{- m.content -}}{%- endif -%}",
            "{{- '<|e|>\n' -}}{%- mark -%}{%- endfor -%}",
            "{%- if add_generation_prompt -%}{{- '<|s|>assistant\n<think>' -}}{%- endif -%}",
        );
        let fe_kwarg = make_frontend(kwarg_src);
        assert!(fe_kwarg.generation_prompt_is_prefix_invariant(&Map::new()));
        let mut clear_opts = Map::new();
        clear_opts.insert("clear_thinking".into(), Json::Bool(true));
        assert!(!fe_kwarg.generation_prompt_is_prefix_invariant(&clear_opts));
        let mut tools_opts = Map::new();
        tools_opts.insert("tools".into(), Json::Array(vec![]));
        assert!(fe_kwarg.generation_prompt_is_prefix_invariant(&tools_opts));

        // Non-default overrides are memoized in a bounded cache regardless of key order and
        // without retaining duplicate entries.
        assert_eq!(
            fe_kwarg
                .generation_prompt_prefix_invariant_overrides
                .lock()
                .unwrap()
                .len(),
            1
        );
        let mut clear_opts_with_tools = Map::new();
        clear_opts_with_tools.insert("tools".into(), Json::Array(vec![Json::String("x".into())]));
        clear_opts_with_tools.insert("clear_thinking".into(), Json::Bool(true));
        assert!(!fe_kwarg.generation_prompt_is_prefix_invariant(&clear_opts_with_tools));
        assert_eq!(
            fe_kwarg
                .generation_prompt_prefix_invariant_overrides
                .lock()
                .unwrap()
                .len(),
            1
        );
        let mut reordered_a = Map::new();
        reordered_a.insert("clear_thinking".into(), Json::Bool(false));
        reordered_a.insert("reasoning_effort".into(), Json::String("high".into()));
        assert!(fe_kwarg.generation_prompt_is_prefix_invariant(&reordered_a));
        let mut reordered_b = Map::new();
        reordered_b.insert("reasoning_effort".into(), Json::String("high".into()));
        reordered_b.insert("clear_thinking".into(), Json::Bool(false));
        assert!(fe_kwarg.generation_prompt_is_prefix_invariant(&reordered_b));
        assert_eq!(
            fe_kwarg
                .generation_prompt_prefix_invariant_overrides
                .lock()
                .unwrap()
                .len(),
            2
        );
        for i in 0..(MAX_PREFIX_INVARIANT_OVERRIDE_CACHE + 4) {
            let mut opts = Map::new();
            opts.insert("reasoning_effort".into(), Json::String(format!("lvl-{i}")));
            assert!(fe_kwarg.generation_prompt_is_prefix_invariant(&opts));
        }
        assert_eq!(
            fe_kwarg
                .generation_prompt_prefix_invariant_overrides
                .lock()
                .unwrap()
                .len(),
            MAX_PREFIX_INVARIANT_OVERRIDE_CACHE
        );
    }

    #[test]
    fn advisory_effort_uses_the_prepared_templates_vocabulary() {
        for (levels, expected) in [
            ("['low','medium','xhigh']", ["low", "medium", "xhigh"]),
            ("['low','high','max']", ["low", "high", "max"]),
        ] {
            let source = format!(
                "{{% if reasoning_effort not in {levels} %}}{{{{ raise_exception('unsupported effort') }}}}{{% endif %}}"
            );
            let template = Some(jinja::CompiledTemplate::compile(&source).unwrap());
            let frontend = Frontend {
                prompt_encoder: PromptEncoder::Jinja,
                image_placeholder_token_id: None,
                ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                controls: Default::default(),
                spelled_image_placeholder: None,
                template_encoding: TemplateEncoding::Text,
                tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
                straddle_half: 0,
                template,
                template_source: source,
                bos_token_id: None,
                vocabulary_bytes: Default::default(),
                effort_levels: Default::default(),
                inline_system_messages: Default::default(),
                json_template_support: Default::default(),
                generation_prompt_prefix_invariant: Default::default(),
                generation_prompt_prefix_invariant_overrides: Default::default(),
                defaults: Map::new(),
                encode_threads: EncodeThreadBudget::new(1),
            };
            for (candidates, expected) in [
                (&["low"][..], expected[0]),
                (&["high", "medium"][..], expected[1]),
                (&["max", "xhigh", "high", "medium"][..], expected[2]),
            ] {
                assert_eq!(frontend.resolve_effort(candidates).unwrap(), expected);
            }
            assert!(frontend.resolve_effort(&["unsupported"]).is_err());
        }
    }

    #[test]
    fn missing_asset_retains_io_failure() {
        use std::error::Error as _;

        let asset = Asset {
            range: None,
            path: std::env::temp_dir()
                .join(format!("flare-missing-asset-{}", std::process::id()))
                .join("tokenizer.json"),
            sha256: "0".repeat(64),
        };
        let error = asset.read().unwrap_err();
        assert!(matches!(error, Error::Frontend(FrontendError::Asset(_))));
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(cause.kind(), std::io::ErrorKind::NotFound);
        let cloned = error.clone();
        assert_eq!(cloned.to_string(), error.to_string());
        assert!(std::ptr::eq(
            error.source().unwrap(),
            cloned.source().unwrap()
        ));
    }

    #[test]
    fn render_failure_retains_template_cause_and_detail() {
        use std::error::Error as _;

        let source = "{{ raise_exception('fixture rejection') }}";
        let template = Some(jinja::CompiledTemplate::compile(source).unwrap());
        let frontend = Frontend {
            prompt_encoder: PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            bos_token_id: None,
            vocabulary_bytes: Default::default(),
            effort_levels: Default::default(),
            inline_system_messages: Default::default(),
            json_template_support: Default::default(),
            generation_prompt_prefix_invariant: Default::default(),
            generation_prompt_prefix_invariant_overrides: Default::default(),
            ordinary_tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            controls: Default::default(),
            spelled_image_placeholder: None,
            template_encoding: TemplateEncoding::Text,
            tokenizer: Tokenizer::new(tokenizers::models::bpe::BPE::default()),
            straddle_half: 0,
            template,
            template_source: source.to_owned(),
            defaults: Map::new(),
            encode_threads: EncodeThreadBudget::new(1),
        };
        let error = frontend
            .render_chat(
                &[serde_json::json!({"role":"user","content":"x"})],
                &Map::new(),
            )
            .err()
            .unwrap();
        assert!(matches!(error, Error::Frontend(FrontendError::Template(_))));
        assert_eq!(error.to_string(), "fixture rejection");
        let cause = error
            .source()
            .unwrap()
            .downcast_ref::<jinja::Error>()
            .unwrap();
        assert_eq!(cause.message, "fixture rejection");
        let input = frontend.render_chat(&[], &Map::new()).err().unwrap();
        assert!(matches!(input, Error::Frontend(FrontendError::Input(_))));
        assert!(input.source().is_none());
    }

    #[test]
    fn verified_asset_rejects_content_changed_after_fingerprinting() {
        let directory = std::env::temp_dir().join(format!("flare-asset-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("tokenizer_config.json");
        let original = b"{\"eos_token\":\"<eos>\"}";
        fs::write(&path, original).unwrap();
        let asset = Asset {
            range: None,
            path: path.clone(),
            sha256: format!("{:x}", Sha256::digest(original)),
        };
        assert_eq!(asset.read().unwrap(), original);
        fs::write(&path, b"{\"eos_token\":\"changed\"}").unwrap();
        assert!(matches!(
            asset.read().unwrap_err(),
            Error::Frontend(FrontendError::Asset(_))
        ));
        fs::remove_file(path).unwrap();
        fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn image_segment_indices_reorder_sources_and_hints_and_reject_ambiguity() {
        let mut hints = Vec::new();
        let segments = token_segments(r#"[{"text":"second","allow_special":true,"image_index":1},{"text":"first","allow_special":true,"image_index":0}]"#, &mut hints).unwrap();
        let mut sources = vec!["first".into(), "second".into()];
        let mut checkpoints = vec![0];
        order_segment_images(&segments, &mut sources, &mut checkpoints).unwrap();
        assert_eq!(sources, ["second", "first"]);
        assert_eq!(checkpoints, [1]);
        for indices in [vec![0,0], vec![0,2], vec![1]] {
            let segments = indices.into_iter().map(|index| TokenSegment {
                text: "image".into(), allow_special:true, image_index:Some(index),
            }).collect::<Vec<_>>();
            assert!(order_segment_images(&segments, &mut sources, &mut checkpoints).is_err());
        }
        let segments = token_segments(r#"[{"text":"legacy","allow_special":true}]"#, &mut hints).unwrap();
        order_segment_images(&segments, &mut sources, &mut checkpoints).unwrap();
        assert_eq!(sources, ["second", "first"]);
        assert_eq!(checkpoints, [1]);
    }

    #[test]
    fn segment_hints_survive_json_escapes_key_order_and_nested_serialization() {
        use jinja::{CompiledTemplate, Mark};
        use serde_json::json;
        let context = json!({"messages":[{"content":[{"text":"é\n\"\\😀"}]}]});
        for ascii in ["true", "false"] {
            for sort in ["true", "false"] {
                let source = format!(
                    concat!(
                        "{{% set history = messages[0].content[0].text %}}",
                        "{{% set segments = [{{'text': 'prefix' + history + 'tail', 'allow_special': false}},",
                        "{{'text': history | tojson(ensure_ascii={0}), 'allow_special': true}}] %}}",
                        "{{{{ segments | tojson(ensure_ascii={0}, sort_keys={1}, indent=2) }}}}",
                    ),
                    ascii, sort
                );
                let template = CompiledTemplate::compile(&source).unwrap();
                let plain = template.render(context.as_object().unwrap(), &[]).unwrap();
                let marked = template
                    .render(context.as_object().unwrap(), &[(0, 1)])
                    .unwrap();
                assert_eq!(plain.text, marked.text);
                let mut hints = marked
                    .marks
                    .into_iter()
                    .map(|mark| match mark {
                        Mark::Hint(byte) => byte,
                        _ => panic!("unexpected mark"),
                    })
                    .collect();
                let segments = token_segments(&marked.text, &mut hints).unwrap();
                assert_eq!(segments[0].text, "prefixé\n\"\\😀tail");
                assert!(!segments[0].allow_special);
                assert!(segments[1].allow_special);
                assert_eq!(
                    hints,
                    [
                        "prefixé\n\"\\😀".len(),
                        segments[0].text.len() + segments[1].text.len() - 1
                    ]
                );
            }
        }
        let template = CompiledTemplate::compile(
            "{{ {'text': messages[0].content[0].text, 'text': 'x'} | tojson }}",
        )
        .unwrap();
        let rendered = template
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, "{\"text\": \"x\"}");
        assert!(rendered.marks.is_empty());
    }

    fn byte_level_bpe_tokenizer(extra_merges: &[(&str, &str)]) -> Tokenizer {
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::Split;
        use tokenizers::SplitDelimiterBehavior;

        let mut vocab = Vocab::default();
        let mut next_id = 0u32;
        for ch in ByteLevel::alphabet() {
            let key = ch.to_string();
            if !vocab.contains_key(&key) {
                vocab.insert(key, next_id);
                next_id += 1;
            }
        }
        let mut merges = vec![
            ("Ġ".to_string(), "t".to_string()),
            ("Ġt".to_string(), "h".to_string()),
            ("Ġth".to_string(), "e".to_string()),
            ("Ċ".to_string(), "Ċ".to_string()),
            ("1".to_string(), "2".to_string()),
            ("12".to_string(), "3".to_string()),
        ];
        for &(left, right) in extra_merges {
            merges.push((left.to_string(), right.to_string()));
        }
        for (left, right) in &merges {
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, next_id);
                next_id += 1;
            }
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        let pre = Sequence::new(vec![
            Split::new(
                r"\s*[\r\n]+|\s+(?!\S)|\s+",
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap()
            .into(),
            ByteLevel::new(false, false, false).into(),
        ]);
        tokenizer.with_pre_tokenizer(Some(pre));
        tokenizer
    }

    fn char_bpe_tokenizer() -> Tokenizer {
        use tokenizers::models::bpe::{BPE, Vocab};

        let mut vocab = Vocab::default();
        let mut next_id = 0u32;
        for byte in 0x20u8..=0x7eu8 {
            vocab.insert((byte as char).to_string(), next_id);
            next_id += 1;
        }
        for ch in ['\n', '\r', '\t', '▁', 'é'] {
            vocab.insert(ch.to_string(), next_id);
            next_id += 1;
        }
        let merges = vec![
            ("t".to_string(), "h".to_string()),
            ("th".to_string(), "e".to_string()),
            ("▁".to_string(), "t".to_string()),
            ("▁t".to_string(), "h".to_string()),
            ("1".to_string(), "2".to_string()),
            ("12".to_string(), "3".to_string()),
        ];
        for (left, right) in &merges {
            let merged = format!("{left}{right}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, next_id);
                next_id += 1;
            }
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap();
        Tokenizer::new(bpe)
    }

    fn assert_parallel_matches_sequential(
        tokenizer: &Tokenizer,
        text: &str,
        add_special_tokens: bool,
        budget: &EncodeThreadBudget,
    ) {
        let seq = tokenizer.encode(text, add_special_tokens).unwrap();
        let (par_ids, par_offsets) =
            encode_with_budget(tokenizer, text, add_special_tokens, budget).unwrap();
        assert_eq!(par_ids, seq.get_ids());
        assert_eq!(par_offsets, seq.get_offsets());
    }

    #[test]
    fn parallel_encode_matches_sequential_ids_and_offsets_exactly() {
        use tokenizers::normalizers::NFC;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::processors::template::TemplateProcessing;
        use tokenizers::AddedToken;

        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let budget = EncodeThreadBudget::new(4);

        // 1. Multi-paragraph text exceeding PARALLEL_ENCODE_MIN_BYTES (32 KiB) with Unicode & CRLF.
        let para = "The quick brown fox jumps over 123 lazy dogs! café 😀\n\nSecond line with\r\nCRLF and punctuation...\n";
        let multi_para = para.repeat(900); // ~85 KiB
        assert!(multi_para.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        let chunks = find_parallel_chunks_with_threads(&tokenizer, &multi_para, false, 4).unwrap();
        assert!(chunks.len() >= 2);
        assert!(chunks
            .iter()
            .all(|range| range.len() >= PARALLEL_ENCODE_MIN_CHUNK_BYTES));
        assert!(find_parallel_chunks_with_threads(&tokenizer, &multi_para, false, 1).is_none());
        assert_parallel_matches_sequential(&tokenizer, &multi_para, false, &budget);
        assert_parallel_matches_sequential(
            &tokenizer,
            &multi_para,
            false,
            &EncodeThreadBudget::new(1),
        );

        // 2. Single-line minified text (no newlines — exercises ASCII space fallback).
        let single_line = "the quick brown fox 123 json payload item ".repeat(2200);
        assert!(single_line.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        assert!(find_parallel_chunks_with_threads(&tokenizer, &single_line, false, 4).is_some());
        assert_parallel_matches_sequential(&tokenizer, &single_line, false, &budget);

        // 3. Added vocabulary token near split boundaries must remain bit-identical.
        let mut with_added = tokenizer.clone();
        let _ = with_added.add_special_tokens([AddedToken::from("<|special|>", true)]);
        let with_ctrl = format!("{}\n<|special|>\n{}", para.repeat(450), para.repeat(450));
        assert_parallel_matches_sequential(&with_added, &with_ctrl, false, &budget);

        // 4. add_prefix_space=true must disable chunk splitting and stay exact.
        let mut prefixed = tokenizer.clone();
        prefixed.with_pre_tokenizer(Some(ByteLevel::new(true, false, false)));
        assert!(find_parallel_chunks_with_threads(&prefixed, &multi_para, false, 4).is_none());
        assert_parallel_matches_sequential(&prefixed, &multi_para, false, &budget);

        // 5. Post-processor that adds special tokens disables splitting only when
        //    add_special_tokens is true.
        let mut with_bos = tokenizer.clone();
        let _ = with_bos.add_special_tokens([AddedToken::from("<|bos|>", true)]);
        let bos_id = with_bos.token_to_id("<|bos|>").unwrap();
        let processor = TemplateProcessing::builder()
            .try_single("<|bos|> $A")
            .unwrap()
            .special_tokens(vec![("<|bos|>", bos_id)])
            .build()
            .unwrap();
        with_bos.with_post_processor(Some(processor));
        assert!(find_parallel_chunks_with_threads(&with_bos, &multi_para, true, 4).is_none());
        assert!(find_parallel_chunks_with_threads(&with_bos, &multi_para, false, 4).is_some());
        assert_parallel_matches_sequential(&with_bos, &multi_para, true, &budget);
        assert_parallel_matches_sequential(&with_bos, &multi_para, false, &budget);

        // 6. Non-noop normalizer disables chunk splitting and stays exact.
        let mut normalized = tokenizer.clone();
        normalized.with_normalizer(Some(NFC)).unwrap();
        assert!(find_parallel_chunks_with_threads(&normalized, &multi_para, false, 4).is_none());
        assert_parallel_matches_sequential(&normalized, &multi_para, false, &budget);
    }

    #[test]
    fn parallel_encode_handles_stripping_tokens_across_long_whitespace() {
        use tokenizers::AddedToken;

        let mut tokenizer = byte_level_bpe_tokenizer(&[]);
        let _ = tokenizer.add_special_tokens([
            AddedToken::from("<|rstrip|>", true).rstrip(true),
            AddedToken::from("<|lstrip|>", true).lstrip(true),
        ]);
        let budget = EncodeThreadBudget::new(4);
        let straddle_half = PARALLEL_ENCODE_MIN_STRADDLE_BYTES;
        let filler = "The quick brown fox jumps over 123 lazy dogs!\n".repeat(450); // ~20 KiB

        // 512 spaces (> 256-byte straddle window) between <|rstrip|> and a newline cut
        // followed by trailing spaces: <|rstrip|> absorbs whitespace across the cut.
        let spaces_512 = " ".repeat(512);
        let rstrip_prefix = format!("{filler}<|rstrip|>{spaces_512}\n");
        let rstrip_cut = rstrip_prefix.len();
        let rstrip_text = format!("{rstrip_prefix}{spaces_512}{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &rstrip_text,
            rstrip_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &rstrip_text, false, &budget);

        // 512 spaces (> 256-byte straddle window) between a newline cut and <|lstrip|>:
        // <|lstrip|> absorbs whitespace across the cut.
        let lstrip_prefix = format!("{filler}{spaces_512}\n");
        let lstrip_cut = lstrip_prefix.len();
        let lstrip_text = format!("{lstrip_prefix}{spaces_512}<|lstrip|>{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &lstrip_text,
            lstrip_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &lstrip_text, false, &budget);

        // Both <|rstrip|> and <|lstrip|> flanking a 1024-byte whitespace run around the cut:
        // token IDs match across split vs full, but offsets differ.
        let both_prefix = format!("{filler}<|rstrip|>{spaces_512}\n");
        let both_cut = both_prefix.len();
        let both_text = format!("{both_prefix}{spaces_512}<|lstrip|>{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &both_text,
            both_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &both_text, false, &budget);

        // Whitespace runs longer than PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES (4 KiB)
        // touching the cut are rejected unconditionally without unbounded window growth.
        let spaces_5000 = " ".repeat(PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES + 904);
        let huge_prefix = format!("{filler}<|rstrip|>{spaces_5000}\n");
        let huge_cut = huge_prefix.len();
        let huge_text = format!("{huge_prefix}{spaces_5000}{filler}");
        assert!(!verify_split_boundary(
            &tokenizer,
            &huge_text,
            huge_cut,
            0,
            straddle_half,
        ));
        assert_parallel_matches_sequential(&tokenizer, &huge_text, false, &budget);
    }

    #[test]
    fn parallel_encode_falls_back_when_verify_split_boundary_rejects_cuts() {
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;

        // ByteLevel with use_regex=false does not split on newlines, so merging
        // "Ċ" + "a" spans every "\n" -> "a" candidate boundary and forces
        // verify_split_boundary to reject every cut.
        let mut tokenizer = byte_level_bpe_tokenizer(&[("Ċ", "a")]);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));

        let text = "aaaaaa\n".repeat(6000); // ~42 KiB
        assert!(text.len() > PARALLEL_ENCODE_MIN_BYTES);
        let cut = text[20_000..].find('\n').unwrap() + 20_000 + 1;
        assert!(!verify_split_boundary(
            &tokenizer,
            &text,
            cut,
            0,
            PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
        ));
        assert!(find_parallel_chunks_with_threads(&tokenizer, &text, false, 4).is_none());
        assert_parallel_matches_sequential(&tokenizer, &text, false, &EncodeThreadBudget::new(4));
    }

    #[test]
    fn parallel_encode_supports_whitelisted_pre_tokenizers_and_rejects_disallowed() {
        use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::delimiter::CharDelimiterSplit;
        use tokenizers::pre_tokenizers::digits::Digits;
        use tokenizers::pre_tokenizers::fixed_length::FixedLength;
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
        use tokenizers::pre_tokenizers::punctuation::Punctuation;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::Split;
        use tokenizers::pre_tokenizers::unicode_scripts::UnicodeScripts;
        use tokenizers::pre_tokenizers::whitespace::{Whitespace, WhitespaceSplit};
        use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};

        let budget = EncodeThreadBudget::new(4);
        let ascii_text = "the quick brown fox 123, lazy dogs! cafe\nsecond line 123.\n".repeat(1200);
        assert!(ascii_text.len() > PARALLEL_ENCODE_MIN_BYTES * 2);

        let allowed: Vec<(&str, PreTokenizerWrapper)> = vec![
            ("ByteLevel(use_regex=true)", ByteLevel::new(false, false, true).into()),
            (
                "Split",
                Split::new(r"\s+", SplitDelimiterBehavior::Isolated, false)
                    .unwrap()
                    .into(),
            ),
            ("Whitespace", Whitespace {}.into()),
            ("WhitespaceSplit", WhitespaceSplit {}.into()),
            ("Delimiter", CharDelimiterSplit::new('\n').into()),
            ("Punctuation", Punctuation::new(SplitDelimiterBehavior::Isolated).into()),
            ("Digits", Digits::new(true).into()),
            ("UnicodeScripts", UnicodeScripts {}.into()),
            ("BertPreTokenizer", BertPreTokenizer {}.into()),
            (
                "Metaspace(Never)",
                Metaspace::new('▁', PrependScheme::Never, true).into(),
            ),
            (
                "Sequence([WhitespaceSplit, Digits])",
                Sequence::new(vec![WhitespaceSplit {}.into(), Digits::new(true).into()]).into(),
            ),
        ];

        for (label, pre) in allowed {
            let mut tokenizer = if label.starts_with("ByteLevel") {
                byte_level_bpe_tokenizer(&[])
            } else {
                char_bpe_tokenizer()
            };
            tokenizer.with_pre_tokenizer(Some(pre));
            assert!(
                pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer()),
                "{label} should be chunk-safe"
            );
            let chunks =
                find_parallel_chunks_with_threads(&tokenizer, &ascii_text, false, 4);
            assert!(
                chunks.as_ref().is_some_and(|c| c.len() >= 2),
                "{label} should split into >= 2 verified chunks"
            );
            assert_parallel_matches_sequential(&tokenizer, &ascii_text, false, &budget);
        }

        let disallowed: Vec<(&str, Option<PreTokenizerWrapper>)> = vec![
            ("None", None),
            ("EmptySequence", Some(Sequence::new(vec![]).into())),
            ("FixedLength", Some(FixedLength::new(16).into())),
            (
                "Metaspace(Always)",
                Some(Metaspace::new('▁', PrependScheme::Always, true).into()),
            ),
            (
                "Metaspace(First)",
                Some(Metaspace::new('▁', PrependScheme::First, true).into()),
            ),
            (
                "Sequence([Whitespace, FixedLength])",
                Some(Sequence::new(vec![Whitespace {}.into(), FixedLength::new(16).into()]).into()),
            ),
        ];

        for (label, pre) in disallowed {
            let mut tokenizer = char_bpe_tokenizer();
            tokenizer.with_pre_tokenizer(pre);
            assert!(
                !pre_tokenizer_is_chunk_safe(tokenizer.get_pre_tokenizer()),
                "{label} must not be chunk-safe"
            );
            assert!(
                find_parallel_chunks_with_threads(&tokenizer, &ascii_text, false, 4).is_none(),
                "{label} must fall back to sequential"
            );
            assert_parallel_matches_sequential(&tokenizer, &ascii_text, false, &budget);
        }
    }

    #[test]
    fn parallel_encode_thread_budget_bounds_concurrent_workers() {
        // 1. Deterministic permit accounting.
        let budget = EncodeThreadBudget::new(4);
        assert_eq!(budget.max_threads(), 4);
        assert_eq!(budget.active_threads(), 0);

        let mut p1 = budget.acquire(8);
        assert_eq!(p1.threads(), 4);
        assert_eq!(budget.active_threads(), 4);

        // Budget saturated: concurrent caller gets 1 (its own thread, 0 helpers).
        let p2 = budget.acquire(8);
        assert_eq!(p2.threads(), 1);
        assert_eq!(budget.active_threads(), 5);

        // Shrinking releases unused slots immediately.
        p1.shrink_to(2);
        assert_eq!(p1.threads(), 2);
        assert_eq!(budget.active_threads(), 3);

        // Dropping p1 leaves active_threads = 1, so next caller can claim 3 (1 + 2 helpers).
        drop(p1);
        assert_eq!(budget.active_threads(), 1);
        let p3 = budget.acquire(8);
        assert_eq!(p3.threads(), 3);
        assert_eq!(budget.active_threads(), 4);

        drop(p2);
        drop(p3);
        assert_eq!(budget.active_threads(), 0);

        // 2. Concurrent long-prompt encoding never exceeds max_threads - 1 helper threads.
        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let text = "The quick brown fox jumps over 123 lazy dogs! café 😀\n".repeat(3000); // ~165 KiB
        let expected = tokenizer.encode(text.as_str(), false).unwrap();

        for cap in [1usize, 4usize] {
            let shared_budget = EncodeThreadBudget::new(cap);
            let barrier = std::sync::Barrier::new(8);
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..8 {
                    handles.push(scope.spawn(|| {
                        barrier.wait();
                        for _ in 0..3 {
                            let (ids, offsets) = encode_with_budget(
                                &tokenizer,
                                &text,
                                false,
                                &shared_budget,
                            )
                            .unwrap();
                            assert_eq!(ids, expected.get_ids());
                            assert_eq!(offsets, expected.get_offsets());
                        }
                    }));
                }
                for handle in handles {
                    handle.join().unwrap();
                }
            });
            assert_eq!(shared_budget.active_threads(), 0);
            assert!(
                shared_budget.peak_helpers() <= cap - 1,
                "cap={cap}: observed {} concurrent helpers, expected <= {}",
                shared_budget.peak_helpers(),
                cap - 1
            );
        }

        // 3. Frontend::with_max_encode_threads clamps to 1..=PARALLEL_ENCODE_MAX_THREADS.
        let frontend = role_frontend("").with_max_encode_threads(0);
        assert_eq!(frontend.max_encode_threads(), 1);
        let frontend = frontend.with_max_encode_threads(4);
        assert_eq!(frontend.max_encode_threads(), 4);
        let frontend = frontend.with_max_encode_threads(64);
        assert_eq!(frontend.max_encode_threads(), PARALLEL_ENCODE_MAX_THREADS);
    }

    #[test]
    fn verify_gap_cut_checks_pass1_agreement_and_whitespace_limit() {
        let tokenizer = byte_level_bpe_tokenizer(&[]);
        let line = "the quick brown fox jumps over 123 lazy dogs!\n";
        let gap = line.repeat(200);
        let enc = tokenizer.encode(gap.as_str(), false).unwrap();
        let mut ids = enc.get_ids().to_vec();
        let offsets = enc.get_offsets().to_vec();

        // A newline boundary well inside the gap verifies and maps to an exact token split.
        let cut = gap[4000..].find('\n').unwrap() + 4000 + 1;
        let (tok_idx, win_end) = verify_gap_cut(
            &tokenizer,
            &gap,
            0..gap.len(),
            0..ids.len(),
            &ids,
            &offsets,
            cut,
            0,
            PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
        )
        .expect("clean newline boundary should verify");
        assert_eq!(offsets[tok_idx - 1].1, cut);
        assert_eq!(offsets[tok_idx].0, cut);
        assert!(win_end > cut && win_end <= gap.len());

        // Perturbing a pass-1 token flanking the cut must cause rejection.
        ids[tok_idx] ^= 1;
        assert!(
            verify_gap_cut(
                &tokenizer,
                &gap,
                0..gap.len(),
                0..ids.len(),
                &ids,
                &offsets,
                cut,
                0,
                PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
            )
            .is_none(),
            "mismatched pass-1 token flanking cut must be rejected"
        );

        // A whitespace run exceeding PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES must be rejected.
        let long_ws = format!(
            "{}{}\n{}",
            line.repeat(40),
            " ".repeat(PARALLEL_ENCODE_MAX_VERIFY_WHITESPACE_BYTES + 128),
            line.repeat(40)
        );
        let ws_enc = tokenizer.encode(long_ws.as_str(), false).unwrap();
        let ws_cut = long_ws.find("  \n").unwrap() + 3;
        assert!(
            verify_gap_cut(
                &tokenizer,
                &long_ws,
                0..long_ws.len(),
                0..ws_enc.get_ids().len(),
                ws_enc.get_ids(),
                ws_enc.get_offsets(),
                ws_cut,
                0,
                PARALLEL_ENCODE_MIN_STRADDLE_BYTES,
            )
            .is_none(),
            "whitespace run beyond verification bound must be rejected"
        );
    }

    fn build_prefix_test_frontend(
        encoder: PromptEncoder,
        template: Option<&str>,
        encoding: TemplateEncoding,
        extra_specials: &[&str],
    ) -> Frontend {
        let mut specials = vec![
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜System｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜deepseek_image｜>",
            "<|message_user|>",
            "<|message_model|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|content_xml|>",
            "<|content_image|>",
            "<|content_invoke_tool_json|>",
            "<|content_tool_error|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ];
        specials.extend_from_slice(extra_specials);
        let mut tokenizer = byte_level_bpe_tokenizer(&[]);
        let _ = tokenizer.add_special_tokens(
            specials
                .iter()
                .map(|&s| tokenizers::AddedToken::from(s, true))
                .collect::<Vec<_>>(),
        );
        let _ = tokenizer.add_tokens([tokenizers::AddedToken::from("｜DSML｜", false)]);
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let tok_json = tokenizer.to_string(false).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "flare-prefix-reuse-{}-{:?}-{}",
            std::process::id(),
            std::thread::current().id(),
            encoder as i32
        ));
        let _ = std::fs::create_dir_all(&dir);
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_json).unwrap();
        let chat_template = template.map(|src| {
            let tpl_path = dir.join(format!("template-{}.jinja", encoding as i32));
            std::fs::write(&tpl_path, src).unwrap();
            Asset {
                path: tpl_path,
                range: None,
                sha256: format!("{:x}", Sha256::digest(src.as_bytes())),
            }
        });
        let settings = FrontendSettings {
            prompt_encoder: encoder,
            image_placeholder_token_id: tokenizer.token_to_id("<｜deepseek_image｜>"),
            tokenizer: TokenizerSettings::default(),
            eos_token_ids: vec![eos],
            template_encoding: encoding,
            #[cfg(feature = "images")]
            image: None,
        };
        Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: Asset {
                    path: tok_path,
                    range: None,
                    sha256: format!("{:x}", Sha256::digest(tok_json.as_bytes())),
                },
                tokens: TokenizerSettings::default(),
                chat_template,
            },
            Map::new(),
            &settings,
        )
        .unwrap()
    }

    #[test]
    fn incremental_prefix_reuse_matches_cold_render_across_all_encoders() {
        // 1. JinjaText with special closing tokens and spelled controls in request text.
        let chatml = concat!(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n",
            "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
            "{{ m.content }}<|im_end|>\n{% mark %}{% endfor %}<|im_start|>assistant\n"
        );
        let jinja = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(chatml),
            TemplateEncoding::Text,
            &[],
        );
        let opts = Map::new();
        let turn1 = vec![
            serde_json::json!({"role": "system", "content": "You are a precise coding assistant."}),
            serde_json::json!({"role": "user", "content": format!("Analyze this file: {} literal <|im_end|> marker.", "alpha beta gamma\n".repeat(40))}),
        ];
        let (p1, pref1, reused1) = jinja.render_chat_with_prefix(&turn1, &opts, None).unwrap();
        assert_eq!(reused1, 0);
        let pref1 = pref1.expect("prefix handle should be captured");
        assert!(pref1.estimated_bytes() > p1.token_ids.len() * 4);

        let mut turn2 = turn1.clone();
        turn2.push(serde_json::json!({"role": "assistant", "reasoning_content": "plan", "content": "Checking details."}));
        turn2.push(serde_json::json!({"role": "user", "content": "Now run tests and report literal <think> text."}));
        let cold2 = jinja.render_chat(&turn2, &opts).unwrap();
        let (inc2, pref2, reused2) = jinja
            .render_chat_with_prefix(&turn2, &opts, Some(&pref1))
            .unwrap();
        assert!(reused2 > 100, "expected large prefix reuse, got {reused2}");
        assert_eq!(inc2.token_ids, cold2.token_ids);
        assert_eq!(inc2.message_boundaries, cold2.message_boundaries);
        assert_eq!(inc2.text, cold2.text);
        assert_eq!(inc2.ordinary, cold2.ordinary);

        // Changing system prompt forces divergence cleanly with exact parity.
        let mut diverged = turn2.clone();
        diverged[0] = serde_json::json!({"role": "system", "content": "Different system prompt."});
        let cold_div = jinja.render_chat(&diverged, &opts).unwrap();
        let (inc_div, _, reused_div) = jinja
            .render_chat_with_prefix(&diverged, &opts, pref2.as_ref())
            .unwrap();
        assert_eq!(reused_div, 0);
        assert_eq!(inc_div.token_ids, cold_div.token_ids);
        assert_eq!(inc_div.message_boundaries, cold_div.message_boundaries);

        // 2. JinjaSegments (TokenSegments).
        let segmented_tpl = concat!(
            "[",
            "{% for m in messages %}",
            "{\"text\":\"<|im_start|>\",\"allow_special\":true},",
            "{\"text\":{{ (m.role ~ ':' ~ m.content) | tojson }},\"allow_special\":false},",
            "{\"text\":\"<|im_end|>\",\"allow_special\":true}{% mark loop.index * 3 %},",
            "{% endfor %}",
            "{\"text\":\"<|im_start|>assistant\",\"allow_special\":true}",
            "]"
        );
        let jinja_seg = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(segmented_tpl),
            TemplateEncoding::TokenSegments,
            &[],
        );
        let (_, seg_pref1, _) = jinja_seg.render_chat_with_prefix(&turn1, &opts, None).unwrap();
        let cold_seg2 = jinja_seg.render_chat(&turn2, &opts).unwrap();
        let (inc_seg2, _, reused_seg2) = jinja_seg
            .render_chat_with_prefix(&turn2, &opts, seg_pref1.as_ref())
            .unwrap();
        assert!(reused_seg2 > 100, "expected segmented prefix reuse, got {reused_seg2}");
        assert_eq!(inc_seg2.token_ids, cold_seg2.token_ids);
        assert_eq!(inc_seg2.message_boundaries, cold_seg2.message_boundaries);

        // 3. DeepSeek V4 native encoder.
        let deepseek = build_prefix_test_frontend(
            PromptEncoder::DeepseekV4,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut ds_opts = Map::new();
        ds_opts.insert("add_generation_prompt".into(), serde_json::json!(true));
        let (_, ds_pref1, _) = deepseek
            .render_chat_with_prefix(&turn1, &ds_opts, None)
            .unwrap();
        let cold_ds2 = deepseek.render_chat(&turn2, &ds_opts).unwrap();
        let (inc_ds2, _, reused_ds2) = deepseek
            .render_chat_with_prefix(&turn2, &ds_opts, ds_pref1.as_ref())
            .unwrap();
        assert!(reused_ds2 > 100, "expected DeepSeek prefix reuse, got {reused_ds2}");
        assert_eq!(inc_ds2.token_ids, cold_ds2.token_ids);
        assert_eq!(inc_ds2.message_boundaries, cold_ds2.message_boundaries);

        // 4. TMLv0 native encoder with tool call -> tool result name resolution across turns.
        let tml = build_prefix_test_frontend(
            PromptEncoder::TmlV0,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let tml_turn1 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Check repo status."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "git_status", "arguments": {"short": true}}}]
            }),
        ];
        let (_, tml_pref1, _) = tml.render_chat_with_prefix(&tml_turn1, &opts, None).unwrap();
        let mut tml_turn2 = tml_turn1.clone();
        tml_turn2.push(serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "clean"}));
        let cold_tml2 = tml.render_chat(&tml_turn2, &opts).unwrap();
        let (inc_tml2, _, reused_tml2) = tml
            .render_chat_with_prefix(&tml_turn2, &opts, tml_pref1.as_ref())
            .unwrap();
        assert!(reused_tml2 > 10, "expected TMLv0 prefix reuse, got {reused_tml2}");
        assert_eq!(inc_tml2.token_ids, cold_tml2.token_ids);
        assert_eq!(inc_tml2.message_boundaries, cold_tml2.message_boundaries);
        assert_eq!(inc_tml2.text, cold_tml2.text);
    }

    #[test]
    fn incremental_prefix_reuse_edge_cases_match_cold_render() {
        let opts = Map::new();

        // 1. Non-monotonic TokenSegments marks on Turn 2+ return an error matching cold render.
        let bad_seg_tpl = concat!(
            "[",
            "{% for m in messages %}",
            "{\"text\":\"<|im_start|>\",\"allow_special\":true},",
            "{\"text\":{{ (m.role ~ ':' ~ m.content) | tojson }},\"allow_special\":false},",
            "{\"text\":\"<|im_end|>\",\"allow_special\":true}{% mark loop.index * 3 %},",
            "{% if loop.last and messages|length > 2 %}{% mark 1 %}{% endif %}",
            "{% endfor %}",
            "{\"text\":\"<|im_start|>assistant\",\"allow_special\":true}",
            "]"
        );
        let jinja_seg = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(bad_seg_tpl),
            TemplateEncoding::TokenSegments,
            &[],
        );
        let seg_t1 = vec![
            serde_json::json!({"role": "system", "content": "System."}),
            serde_json::json!({"role": "user", "content": "Hello."}),
        ];
        let (_, seg_pref1, _) = jinja_seg
            .render_chat_with_prefix(&seg_t1, &opts, None)
            .unwrap();
        let mut seg_t2 = seg_t1.clone();
        seg_t2.push(serde_json::json!({"role": "assistant", "content": "Hi."}));
        assert!(jinja_seg.render_chat(&seg_t2, &opts).is_err());
        assert!(
            jinja_seg
                .render_chat_with_prefix(&seg_t2, &opts, seg_pref1.as_ref())
                .is_err(),
            "non-monotonic TokenSegments marks on Turn 2+ must fail identically to cold render"
        );

        // 2. DeepSeek V4 same-length later edit preserves prefix reuse before the edited message.
        let deepseek = build_prefix_test_frontend(
            PromptEncoder::DeepseekV4,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut ds_opts = Map::new();
        ds_opts.insert("add_generation_prompt".into(), serde_json::json!(true));
        let ds_t1 = vec![
            serde_json::json!({"role": "system", "content": "Keep instructions stable across turns."}),
            serde_json::json!({"role": "user", "content": "First user message with enough tokens to reuse."}),
            serde_json::json!({"role": "assistant", "content": "AAAA"}),
            serde_json::json!({"role": "user", "content": "Follow-up."}),
        ];
        let (_, ds_pref1, _) = deepseek
            .render_chat_with_prefix(&ds_t1, &ds_opts, None)
            .unwrap();
        let mut ds_t2 = ds_t1.clone();
        ds_t2[2] = serde_json::json!({"role": "assistant", "content": "BBBB"});
        let cold_ds = deepseek.render_chat(&ds_t2, &ds_opts).unwrap();
        let (inc_ds, _, reused_ds) = deepseek
            .render_chat_with_prefix(&ds_t2, &ds_opts, ds_pref1.as_ref())
            .unwrap();
        assert!(
            reused_ds > 20,
            "same-length edit in message 2 must still reuse prefix from messages 0..2, got {reused_ds}"
        );
        assert_eq!(inc_ds.token_ids, cold_ds.token_ids);
        assert_eq!(inc_ds.message_boundaries, cold_ds.message_boundaries);

        // 3. TMLv0 reordered nested tool-call argument keys invalidate prefix at the changed message.
        let tml = build_prefix_test_frontend(
            PromptEncoder::TmlV0,
            None,
            TemplateEncoding::Text,
            &[],
        );
        let mut nested1 = serde_json::Map::new();
        nested1.insert("alpha".into(), serde_json::json!(1));
        nested1.insert("beta".into(), serde_json::json!(2));
        let mut nested2 = serde_json::Map::new();
        nested2.insert("beta".into(), serde_json::json!(2));
        nested2.insert("alpha".into(), serde_json::json!(1));
        let tml_t1 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Run tool."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "check", "arguments": {"nested": serde_json::Value::Object(nested1)}}}]
            }),
        ];
        let tml_t2 = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Run tool."}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "check", "arguments": {"nested": serde_json::Value::Object(nested2)}}}]
            }),
        ];
        let (cold_tml1, tml_pref1, _) = tml
            .render_chat_with_prefix(&tml_t1, &opts, None)
            .unwrap();
        let cold_tml2 = tml.render_chat(&tml_t2, &opts).unwrap();
        assert_ne!(
            cold_tml1.text, cold_tml2.text,
            "preserve_order must distinguish key ordering in serialized TML tool arguments"
        );
        let (inc_tml2, _, reused_tml2) = tml
            .render_chat_with_prefix(&tml_t2, &opts, tml_pref1.as_ref())
            .unwrap();
        assert!(
            reused_tml2 > 0 && reused_tml2 < cold_tml2.token_ids.len(),
            "TML should reuse messages 0..2 and re-encode message 2, got reused={reused_tml2}"
        );
        assert_eq!(inc_tml2.token_ids, cold_tml2.token_ids);
        assert_eq!(inc_tml2.text, cold_tml2.text);
        assert_eq!(inc_tml2.message_boundaries, cold_tml2.message_boundaries);
    }

    #[test]
    fn raw_text_encoder_and_render_prompt_support_diffusion_frontends() {
        assert_eq!(PromptEncoder::try_from(4).unwrap(), PromptEncoder::RawText);
        assert_eq!(i32::from(PromptEncoder::RawText), 4);

        let raw = build_prefix_test_frontend(
            PromptEncoder::RawText,
            None,
            TemplateEncoding::Text,
            &[],
        );
        assert_eq!(raw.prompt_encoder(), PromptEncoder::RawText);
        let tokens = raw.encode_raw("hello world").unwrap();
        assert_eq!(tokens, raw.encode("hello world", false).unwrap());
        assert_eq!(raw.render_prompt("hello world").unwrap(), tokens);
        assert!(raw.render_prompt("").unwrap().is_empty());
        assert!(
            raw.render_chat(
                &[serde_json::json!({"role": "user", "content": "hello"})],
                &serde_json::Map::new(),
            )
            .is_err()
        );

        // Jinja diffusion frontend renders a single user message through its chat template.
        let jinja = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some("{% mark %}PROMPT:{{ messages[0].content }}|END"),
            TemplateEncoding::Text,
            &[],
        );
        assert_eq!(
            jinja.render_prompt("a red fox").unwrap(),
            jinja.encode("PROMPT:a red fox|END", false).unwrap()
        );
        assert_eq!(
            jinja.render_prompt("").unwrap(),
            jinja.encode("PROMPT:|END", false).unwrap()
        );
    }

    #[test]
    fn verify_split_boundary_expands_past_long_non_whitespace_runs() {
        use tokenizers::SplitDelimiterBehavior;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::Split;

        // 1. GPT-4 / Qwen2.5 regex + ByteLevel with merges `(">", ">")` and `(">", "\n")`:
        //    301 '>' chars followed by '\n' merges the odd trailing '>' with '\n', whereas a
        //    fixed 256-byte window sees 256 (even) '>' chars and would falsely accept the cut.
        let mut qwen_gt_tok = byte_level_bpe_tokenizer(&[(">", ">"), (">", "Ċ")]);
        qwen_gt_tok.with_pre_tokenizer(Some(Sequence::new(vec![
            Split::new(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap()
            .into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        let prefix = "hello world 123\n".repeat(20);
        let gt_text = format!("{prefix}a{}\nbar\n", ">".repeat(301));
        let gt_cut = prefix.len() + 1 + 301;
        let straddle = tokenizer_straddle_half(&qwen_gt_tok);
        assert!(
            !verify_split_boundary(&qwen_gt_tok, &gt_text, gt_cut, 0, straddle),
            "must reject cut after odd >256 B punctuation run that merges with trailing newline"
        );

        // verify_gap_cut must reject the same >256 B straddle inside a clean gap.
        let enc = qwen_gt_tok.encode(gt_text.as_str(), false).unwrap();
        assert!(
            verify_gap_cut(
                &qwen_gt_tok,
                &gt_text,
                0..gt_text.len(),
                0..enc.get_ids().len(),
                enc.get_ids(),
                enc.get_offsets(),
                gt_cut,
                0,
                straddle,
            )
            .is_none(),
            "verify_gap_cut must reject cut after odd >256 B punctuation run"
        );

        // 2. Long >256 B word run `"a" * 301 + "b"` with merges `("a", "a")` and `("a", "b")`.
        let word_tok = byte_level_bpe_tokenizer(&[("a", "a"), ("a", "b")]);
        let word_text = format!("{prefix} {}b hello\n", "a".repeat(301));
        let word_cut = prefix.len() + 1 + 301;
        assert!(
            !verify_split_boundary(
                &word_tok,
                &word_text,
                word_cut,
                0,
                tokenizer_straddle_half(&word_tok),
            ),
            "must reject mid-word cut after odd >256 B alphabetic run"
        );
    }

    #[test]
    fn parallel_span_tokenization_matches_sequential_across_multi_span_encoders() {
        // 1. DeepSeek V4.1: >64 KiB prompt split into dozens of <32 KiB spans (cold + incremental).
        let ds_par = build_prefix_test_frontend(
            PromptEncoder::DeepseekV41,
            None,
            TemplateEncoding::Text,
            &[],
        )
        .with_max_encode_threads(4);
        let mut ds_msgs = vec![serde_json::json!({
            "role": "system",
            "content": format!("Policy café 🚀.\n{}", "rule 123 the fox.\n".repeat(40))
        })];
        for turn in 0..24 {
            ds_msgs.push(serde_json::json!({
                "role": "user",
                "content": format!(
                    "Turn {turn}: literal `<｜User｜>` and 日本語 café 😀\n{}",
                    "The quick brown fox jumps over 123 lazy dogs!\n".repeat(45)
                )
            }));
            ds_msgs.push(serde_json::json!({
                "role": "assistant",
                "reasoning_content": format!("Thinking {turn}: {}", "checking 123.\n".repeat(25)),
                "content": "",
                "tool_calls": [{
                    "id": format!("call_{turn}"),
                    "type": "function",
                    "function": {"name": "read_file", "arguments": format!("{{\"path\":\"src/f{turn}.rs\"}}")}
                }]
            }));
            ds_msgs.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": format!("call_{turn}"),
                "content": format!("fn f{turn}() {{ /* {} */ }}\n", "the 123 code ".repeat(60))
            }));
        }
        ds_msgs.push(serde_json::json!({"role": "user", "content": "Final question."}));
        let mut ds_opts = Map::new();
        ds_opts.insert("add_generation_prompt".into(), serde_json::json!(true));
        let (ds_p1, ds_pref, _) = ds_par
            .render_chat_with_prefix(&ds_msgs, &ds_opts, None)
            .unwrap();
        assert!(ds_p1.text.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        // Append multi-span turn and verify warm prefix reuse parity.
        let mut ds_msgs2 = ds_msgs.clone();
        for extra in 24..36 {
            ds_msgs2.push(serde_json::json!({
                "role": "assistant",
                "reasoning_content": format!("Delta think {extra}: {}", "step 123.\n".repeat(30)),
                "content": format!("Answer {extra}: {}", "the fox 123.\n".repeat(50))
            }));
            ds_msgs2.push(serde_json::json!({
                "role": "user",
                "content": format!("Follow-up {extra}: {}", "check café 😀.\n".repeat(50))
            }));
        }
        let (ds_p2, _, ds_reused) = ds_par
            .render_chat_with_prefix(&ds_msgs2, &ds_opts, ds_pref.as_ref())
            .unwrap();
        assert!(ds_reused > 0);
        assert_eq!(ds_par.encode_threads.active_threads(), 0);
        assert!(ds_par.encode_threads.peak_helpers() <= 3);
        let ds_seq = ds_par.with_max_encode_threads(1);
        let ds_s1 = ds_seq.render_chat(&ds_msgs, &ds_opts).unwrap();
        let ds_s2 = ds_seq.render_chat(&ds_msgs2, &ds_opts).unwrap();
        assert_eq!(ds_p1.text, ds_s1.text);
        assert_eq!(ds_p1.token_ids, ds_s1.token_ids);
        assert_eq!(ds_p1.message_boundaries, ds_s1.message_boundaries);
        assert_eq!(ds_p2.token_ids, ds_s2.token_ids);
        assert_eq!(ds_p2.message_boundaries, ds_s2.message_boundaries);

        // 2. TMLv0: multi-turn tool calls, prefix reuse, and continue_final_message parity.
        let tml_par = build_prefix_test_frontend(
            PromptEncoder::TmlV0,
            None,
            TemplateEncoding::Text,
            &[],
        )
        .with_max_encode_threads(4);
        let (tml_p1, tml_pref, _) = tml_par
            .render_chat_with_prefix(&ds_msgs2[..30], &Map::new(), None)
            .unwrap();
        assert!(tml_p1.text.len() > PARALLEL_ENCODE_MIN_BYTES);
        let (tml_p2, _, tml_reused) = tml_par
            .render_chat_with_prefix(&ds_msgs2[..60], &Map::new(), tml_pref.as_ref())
            .unwrap();
        assert!(tml_reused > 0);
        let mut tml_cont = ds_msgs2[..20].to_vec();
        tml_cont.push(serde_json::json!({
            "role": "assistant",
            "content": "Continuing partial answer café",
            "_checkpoint_hints": [1]
        }));
        let mut cont_opts = Map::new();
        cont_opts.insert("add_generation_prompt".into(), serde_json::json!(false));
        cont_opts.insert("continue_final_message".into(), serde_json::json!(true));
        let tml_cp = tml_par.render_chat(&tml_cont, &cont_opts).unwrap();
        assert_eq!(tml_par.encode_threads.active_threads(), 0);
        assert!(tml_par.encode_threads.peak_helpers() <= 3);
        let tml_seq = tml_par.with_max_encode_threads(1);
        let tml_s1 = tml_seq.render_chat(&ds_msgs2[..30], &Map::new()).unwrap();
        let tml_s2 = tml_seq.render_chat(&ds_msgs2[..60], &Map::new()).unwrap();
        let tml_cs = tml_seq.render_chat(&tml_cont, &cont_opts).unwrap();
        assert_eq!(tml_p1.text, tml_s1.text);
        assert_eq!(tml_p1.token_ids, tml_s1.token_ids);
        assert_eq!(tml_p1.message_boundaries, tml_s1.message_boundaries);
        assert_eq!(tml_p2.token_ids, tml_s2.token_ids);
        assert_eq!(tml_p2.message_boundaries, tml_s2.message_boundaries);
        assert_eq!(tml_cp.text, tml_cs.text);
        assert_eq!(tml_cp.token_ids, tml_cs.token_ids);
        assert_eq!(tml_cp.message_boundaries, tml_cs.message_boundaries);

        // 3. Jinja TokenSegments: cold + warm prefix reuse parity including duplicate spans.
        let seg_template = concat!(
            "{%- set ns = namespace(segments=[]) -%}",
            "{%- for m in messages -%}",
            "{%- set ns.segments = ns.segments + [{'text': '<|im_start|>' ~ m.role ~ '\\n', 'allow_special': true}, {'text': m.content, 'allow_special': false}, {'text': '<|im_end|>\\n', 'allow_special': true}] -%}",
            "{%- mark ns.segments | length -%}",
            "{%- endfor -%}",
            "{{ ns.segments | tojson }}"
        );
        let seg_par = build_prefix_test_frontend(
            PromptEncoder::Jinja,
            Some(seg_template),
            TemplateEncoding::TokenSegments,
            &[],
        )
        .with_max_encode_threads(4);
        let seg_msgs: Vec<Json> = (0..40)
            .map(|i| {
                // Repeat identical content on even turns to exercise in-batch span deduplication
                // while keeping unique span bytes well above PARALLEL_ENCODE_MIN_BYTES.
                let body = if i % 2 == 0 {
                    format!("Repeated segment body café 😀.\n{}", "the 123 fox.\n".repeat(180))
                } else {
                    format!("Unique turn {i} body <|im_end|> literal.\n{}", "the 123 fox.\n".repeat(180))
                };
                serde_json::json!({"role": if i % 2 == 0 { "user" } else { "assistant" }, "content": body})
            })
            .collect();
        let (seg_p1, seg_pref, _) = seg_par
            .render_chat_with_prefix(&seg_msgs, &Map::new(), None)
            .unwrap();
        assert!(seg_p1.text.len() > PARALLEL_ENCODE_MIN_BYTES * 2);
        let mut seg_msgs2 = seg_msgs.clone();
        for extra in 40..56 {
            seg_msgs2.push(serde_json::json!({
                "role": if extra % 2 == 0 { "user" } else { "assistant" },
                "content": format!("Extra turn {extra} payload.\n{}", "the 123 fox.\n".repeat(180))
            }));
        }
        let (seg_p2, _, seg_reused) = seg_par
            .render_chat_with_prefix(&seg_msgs2, &Map::new(), seg_pref.as_ref())
            .unwrap();
        assert!(seg_reused > 0);
        assert_eq!(seg_par.encode_threads.active_threads(), 0);
        assert!(seg_par.encode_threads.peak_helpers() <= 3);
        let seg_seq = seg_par.with_max_encode_threads(1);
        let seg_s1 = seg_seq.render_chat(&seg_msgs, &Map::new()).unwrap();
        let seg_s2 = seg_seq.render_chat(&seg_msgs2, &Map::new()).unwrap();
        assert_eq!(seg_p1.text, seg_s1.text);
        assert_eq!(seg_p1.token_ids, seg_s1.token_ids);
        assert_eq!(seg_p1.message_boundaries, seg_s1.message_boundaries);
        assert_eq!(seg_p2.token_ids, seg_s2.token_ids);
        assert_eq!(seg_p2.message_boundaries, seg_s2.message_boundaries);
    }
}
