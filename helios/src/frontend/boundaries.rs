/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use tokenizers::{Tokenizer, processors::PostProcessorWrapper};

use super::deepseek::invalid;
use crate::Result;

pub(super) fn preserve_offsets(tokenizer: &mut Tokenizer) {
    fn untrim(processor: &mut PostProcessorWrapper) {
        match processor {
            PostProcessorWrapper::ByteLevel(p) => p.trim_offsets = false,
            PostProcessorWrapper::Roberta(p) => p.trim_offsets = false,
            PostProcessorWrapper::Sequence(p) => p.as_mut().iter_mut().for_each(untrim),
            _ => {}
        }
    }
    if let Some(mut processor) = tokenizer.get_post_processor().cloned() {
        untrim(&mut processor);
        tokenizer.with_post_processor(Some(processor));
    }
}

pub(super) fn token_ends(
    bytes: &[usize],
    hints: &[usize],
    offsets: &[(usize, usize)],
    text_len: usize,
) -> Result<Vec<usize>> {
    if bytes.windows(2).any(|w| w[0] > w[1]) {
        return Err(invalid("chat template marks must be in output order"));
    }
    if offsets
        .iter()
        .any(|&(start, end)| start > end || end > text_len)
    {
        return Err(invalid(
            "tokenizer returned offsets outside the rendered prompt",
        ));
    }
    let mut suffix_start = vec![text_len; offsets.len() + 1];
    for i in (0..offsets.len()).rev() {
        suffix_start[i] = suffix_start[i + 1].min(offsets[i].0);
    }
    let mut cuts = Vec::with_capacity(bytes.len() + hints.len());
    for &byte in bytes {
        cuts.push((byte, false));
    }
    for &byte in hints {
        if byte <= text_len {
            cuts.push((byte, true));
        }
    }
    if !hints.is_empty() {
        cuts.sort_unstable();
    }
    let mut result = Vec::with_capacity(cuts.len());
    let mut tokens = 0;
    let mut prefix_end = 0;
    let mut last_safe = 0;
    for (byte, hint) in cuts {
        let byte = byte.min(text_len);
        while tokens < offsets.len() && offsets[tokens].1 <= byte {
            tokens += 1;
            // A crossing token can overlap several tokens that share a Unicode character.
            // Only hints may retreat to the last prefix disjoint from the entire suffix.
            if !hints.is_empty() {
                prefix_end = prefix_end.max(offsets[tokens - 1].1);
                if prefix_end <= suffix_start[tokens] {
                    last_safe = tokens;
                }
            }
        }
        let end = if hint {
            last_safe
        } else if suffix_start[tokens] >= byte {
            tokens
        } else {
            continue;
        };
        if end > 0 && end < offsets.len() && result.last() != Some(&end) {
            result.push(end);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_require_all_tokens_on_their_respective_side() {
        assert_eq!(
            token_ends(
                &[0, 1, 2, 3, 4, 6],
                &[],
                &[(0, 2), (2, 4), (2, 4), (4, 6)],
                6
            )
            .unwrap(),
            vec![1, 3]
        );
        assert_eq!(
            token_ends(&[2, 3, 4, 5], &[], &[(0, 2), (4, 5), (2, 4), (5, 6)], 6).unwrap(),
            vec![1, 3]
        );
        assert_eq!(
            token_ends(&[2, 3, 4, 100], &[], &[(0, 2), (4, 6)], 6).unwrap(),
            vec![1]
        );
        assert!(token_ends(&[4, 2], &[], &[(0, 2), (2, 6)], 6).is_err());
        assert!(token_ends(&[2], &[], &[(0, 7)], 6).is_err());
    }

    #[test]
    fn checkpoint_hint_skips_the_entire_overlapping_token_group() {
        let offsets = [(0, 1), (1, 4), (1, 4), (1, 5), (5, 6)];
        assert_eq!(token_ends(&[4, 5], &[], &offsets, 6).unwrap(), [4]);
        assert_eq!(token_ends(&[4, 5], &[4, 5], &offsets, 6).unwrap(), [1, 4]);
        assert!(token_ends(&[], &[4], &offsets[1..], 6).unwrap().is_empty());
    }

    #[test]
    fn only_hint_cuts_floor_crossing_tokens() {
        assert_eq!(
            token_ends(&[3], &[3], &[(0, 2), (2, 5), (5, 6)], 6).unwrap(),
            [1]
        );
        assert!(
            token_ends(&[3], &[], &[(0, 2), (2, 5), (5, 6)], 6)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            token_ends(&[], &[3, 7], &[(0, 2), (2, 4), (2, 4), (4, 6)], 6).unwrap(),
            [1]
        );
    }
}
