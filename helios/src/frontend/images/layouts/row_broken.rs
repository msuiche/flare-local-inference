/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expand 2D row-broken image placeholders with per-row break and trailing end delimiters.

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{
            ImageDescription, ImageProcessor,
            max_side_patch_merge::{ResolvedEnvelope, merged_grid},
        },
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

fn resolve_layout_envelope(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<Option<(ResolvedEnvelope, bool)>> {
    let Some(processor) = processor else {
        return Ok(None);
    };
    let envelope = processor.resolve_row_broken_envelope(frontend)?;
    let atomic_spans = if let Some(layout) = image_tokens {
        if envelope.image_id != layout.feature_token {
            return Err(
                "row-broken image token differs from declared frontend.image_tokens.feature_token"
                    .into(),
            );
        }
        if let Some(span) = layout.span.as_ref() {
            if span.start_token != envelope.image_id
                || span.end_token != envelope.end_id
                || !span.interior_tokens.contains(&envelope.break_id)
            {
                return Err(
                    "row-broken image delimiters differ from declared frontend.image_tokens.span"
                        .into(),
                );
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    Ok(Some((envelope, atomic_spans)))
}

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<PreparedInput> {
    let resolved = resolve_layout_envelope(frontend, processor, image_tokens)?;
    if images.is_empty() {
        if let Some((envelope, _)) = resolved
            && rendered.token_ids.iter().any(|id| {
                *id == envelope.image_id || *id == envelope.break_id || *id == envelope.end_id
            })
        {
            return Err("image placeholder count does not match input images".into());
        }
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            data: PromptData {
                vision_token_indices: vec![-1; rendered.token_ids.len()],
                ..Default::default()
            },
            conditioning: vec![],
            token_expansions: vec![],
            conditioned_inputs: vec![],
        });
    }
    let processor = processor.ok_or("image processing is unavailable")?;
    let (envelope, atomic_spans) = resolved.expect("some processor yields row-broken envelope");
    let merge = processor
        .row_broken_spatial_merge_size()
        .ok_or("row-broken image layout requires max-side patch-merge image settings")?;
    let processed = processor.describe_inputs(images)?;
    let placeholders = rendered
        .token_ids
        .iter()
        .filter(|id| **id == envelope.image_id)
        .count();
    if placeholders != images.len() {
        return Err("image placeholder count does not match input images".into());
    }
    let mut extra = 0usize;
    let mut grids = Vec::with_capacity(processed.geometry.len());
    for geometry in &processed.geometry {
        let (merged_h, merged_w) = merged_grid(geometry, merge)?;
        let expanded = merged_h
            .checked_mul(merged_w + 1)
            .ok_or("row-broken expanded token count overflow")?;
        extra = extra
            .checked_add(expanded - 1)
            .ok_or("row-broken expanded token count overflow")?;
        grids.push((merged_h, merged_w, expanded));
    }
    let total = rendered.token_ids.len() + extra;
    let mut tokens = Vec::with_capacity(total);
    let mut indices = Vec::with_capacity(total);
    let mut conditioning = Vec::with_capacity(images.len());
    let mut token_expansions = Vec::with_capacity(images.len());
    let mut spans = Vec::with_capacity(if atomic_spans { images.len() } else { 0 });
    let mut image = 0usize;
    let mut feature = 0i32;
    for (source_index, &id) in rendered.token_ids.iter().enumerate() {
        if id != envelope.image_id {
            tokens.push(id);
            indices.push(-1);
            continue;
        }
        let (merged_h, merged_w, expanded) = grids[image];
        let start_pos = tokens.len();
        for row in 0..merged_h {
            tokens.extend(std::iter::repeat_n(envelope.image_id, merged_w));
            indices.extend(feature..feature + merged_w as i32);
            feature += merged_w as i32;
            let delim = if row + 1 < merged_h {
                envelope.break_id
            } else {
                envelope.end_id
            };
            tokens.push(delim);
            indices.push(-1);
        }
        if atomic_spans {
            spans.push(start_pos..start_pos + expanded);
        }
        conditioning.push(ConditioningEvent {
            position: start_pos as u64,
            identity: images[image].identity,
        });
        token_expansions.push((source_index, expanded - 1));
        image += 1;
    }
    Ok(PreparedInput {
        token_expansions,
        tokens,
        data: PromptData {
            vision_token_indices: indices,
            spans,
            ..Default::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        Asset, FrontendAssets,
        images::{ImageLimits, ImageSettings, MaxSidePatchMergeImageSettings, RgbImage},
    };
    use crate::model::contract::ImageSpan;
    use sha2::{Digest, Sha256};

    fn test_frontend() -> Frontend {
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-row-broken-layout-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                ["[IMG]", "[IMG_BREAK]", "[IMG_END]"]
                    .map(|t| tokenizers::AddedToken::from(t, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    #[test]
    fn expands_row_breaks_end_token_and_feature_indices() {
        let frontend = test_frontend();
        let img_id = frontend.encode("[IMG]", false).unwrap()[0];
        let brk_id = frontend.encode("[IMG_BREAK]", false).unwrap()[0];
        let end_id = frontend.encode("[IMG_END]", false).unwrap()[0];
        let proc = ImageProcessor::load(
            ImageSettings::MaxSidePatchMerge(MaxSidePatchMergeImageSettings {
                patch_size: 14,
                spatial_merge_size: 2,
                max_image_size: 1540,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                image_token: "[IMG]".into(),
                image_break_token: "[IMG_BREAK]".into(),
                image_end_token: "[IMG_END]".into(),
            }),
            ImageLimits {
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();

        // 84x56 -> merged_w = 3, merged_h = 2 -> ([IMG]*3 + [IMG_BREAK]) + ([IMG]*3 + [IMG_END]) = 8 tokens.
        let image = RgbImage::new(84, 56, vec![128; 84 * 56 * 3]).unwrap();
        let desc = proc.describe_image(&image).unwrap();
        let token_ids = frontend.encode("a[IMG]b", false).unwrap();
        let a_id = token_ids[0];
        let b_id = token_ids[2];
        let rendered = RenderedPrompt {
            text: "a[IMG]b".into(),
            token_ids,
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let layout = ImageTokenLayout {
            feature_token: img_id,
            span: Some(ImageSpan {
                start_token: img_id,
                end_token: end_id,
                max_tokens: 64,
                interior_tokens: vec![brk_id],
                unscoped_tokens: vec![],
            }),
        };

        let prepared = prepare_input(&frontend, Some(&proc), &rendered, &[desc], Some(&layout)).unwrap();
        assert_eq!(
            prepared.tokens,
            vec![a_id, img_id, img_id, img_id, brk_id, img_id, img_id, img_id, end_id, b_id]
        );
        assert_eq!(
            prepared.data.vision_token_indices,
            vec![-1, 0, 1, 2, -1, 3, 4, 5, -1, -1]
        );
        assert_eq!(prepared.data.spans, vec![1..9]);
        assert_eq!(prepared.token_expansions, vec![(1, 7)]);
        assert_eq!(prepared.conditioning.len(), 1);
        assert_eq!(prepared.conditioning[0].position, 1);
    }
}
