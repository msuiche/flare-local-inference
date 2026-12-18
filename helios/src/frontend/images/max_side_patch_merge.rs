/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Max-side aspect-preserving resize, white-composited RGBA support, and merge-block CHW patch packing.

use super::*;

/// Token IDs resolved once from the loaded tokenizer for row-broken image spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedEnvelope {
    pub(crate) image_id: u32,
    pub(crate) break_id: u32,
    pub(crate) end_id: u32,
}

/// Configured feature, row-break, and end token markers for row-broken image prompts.
#[derive(Clone)]
pub(crate) struct Envelope {
    image_token: String,
    break_token: String,
    end_token: String,
    resolved: Option<ResolvedEnvelope>,
}

impl Envelope {
    pub(super) fn load(
        image_token: String,
        break_token: String,
        end_token: String,
    ) -> Result<Self> {
        if [&image_token, &break_token, &end_token]
            .iter()
            .any(|s| s.is_empty())
            || image_token == break_token
            || image_token == end_token
            || break_token == end_token
        {
            return Err("invalid max-side patch-merge image envelope tokens".into());
        }
        Ok(Self {
            image_token,
            break_token,
            end_token,
            resolved: None,
        })
    }

    pub(super) fn resolve(&self, frontend: &Frontend) -> Result<ResolvedEnvelope> {
        if let Some(resolved) = self.resolved {
            return Ok(resolved);
        }
        let single_token = |marker: &str, label: &str| -> Result<u32> {
            let ids = frontend.encode(marker, false)?;
            match ids.as_slice() {
                [id] => Ok(*id),
                _ => Err(format!("row-broken {label} must encode one token").into()),
            }
        };
        let image_id = single_token(&self.image_token, "image placeholder")?;
        let break_id = single_token(&self.break_token, "image break marker")?;
        let end_id = single_token(&self.end_token, "image end marker")?;
        if image_id == break_id || image_id == end_id || break_id == end_id {
            return Err("row-broken image envelope tokens must encode distinct token IDs".into());
        }
        Ok(ResolvedEnvelope {
            image_id,
            break_id,
            end_id,
        })
    }

    pub(super) fn bind_frontend(&mut self, frontend: &Frontend) -> Result<ResolvedEnvelope> {
        self.resolved = None;
        let resolved = self.resolve(frontend)?;
        self.resolved = Some(resolved);
        Ok(resolved)
    }

    pub(super) fn expand(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
        spatial_merge_size: usize,
    ) -> Result<ImagePrompt> {
        let resolved = self.resolve(frontend)?;
        let placeholder_count = prompt_token_ids
            .iter()
            .filter(|id| **id == resolved.image_id)
            .count();
        if placeholder_count != images.geometry.len() {
            return Err("image placeholder count does not match input images".into());
        }
        let mut extra_tokens = 0usize;
        for geometry in &images.geometry {
            let (merged_h, merged_w) = merged_grid(geometry, spatial_merge_size)?;
            let expanded = merged_h
                .checked_mul(merged_w + 1)
                .ok_or("row-broken expanded token count overflow")?;
            extra_tokens = extra_tokens
                .checked_add(expanded - 1)
                .ok_or("row-broken expanded token count overflow")?;
        }
        let total = prompt_token_ids.len() + extra_tokens;
        let mut token_ids = Vec::with_capacity(total);
        let mut mm_token_type_ids = Vec::with_capacity(total);
        let mut geometry = images.geometry.iter();
        for &id in prompt_token_ids {
            if id == resolved.image_id {
                let geom = geometry.next().expect("placeholder count was checked");
                let (merged_h, merged_w) = merged_grid(geom, spatial_merge_size)?;
                for row in 0..merged_h {
                    token_ids.extend(std::iter::repeat_n(resolved.image_id, merged_w));
                    mm_token_type_ids.extend(std::iter::repeat_n(1, merged_w));
                    let delim = if row + 1 < merged_h {
                        resolved.break_id
                    } else {
                        resolved.end_id
                    };
                    token_ids.push(delim);
                    mm_token_type_ids.push(0);
                }
            } else {
                token_ids.push(id);
                mm_token_type_ids.push(0);
            }
        }
        Ok(ImagePrompt {
            position_ids: std::array::from_fn(|_| (0..token_ids.len() as i64).collect()),
            token_ids,
            mm_token_type_ids,
            rope_delta: 0,
        })
    }
}

/// Validates `geometry.grid_thw` and returns the post-merge `(merged_h, merged_w)` grid.
pub(crate) fn merged_grid(
    geometry: &ImageGeometry,
    spatial_merge_size: usize,
) -> Result<(usize, usize)> {
    let [t, h, w] = geometry.grid_thw;
    if t != 1 || h <= 0 || w <= 0 || spatial_merge_size == 0 {
        return Err("invalid row-broken image geometry".into());
    }
    let grid_h = h as usize;
    let grid_w = w as usize;
    if grid_h % spatial_merge_size != 0 || grid_w % spatial_merge_size != 0 {
        return Err("patch grid is not divisible by spatial_merge_size".into());
    }
    let merged_h = grid_h / spatial_merge_size;
    let merged_w = grid_w / spatial_merge_size;
    if merged_h.checked_mul(merged_w) != Some(geometry.tokens) || geometry.tokens == 0 {
        return Err("merged feature count does not match grid geometry".into());
    }
    Ok((merged_h, merged_w))
}

#[derive(Clone)]
pub(super) struct Processor {
    limits: ImageLimits,
    patch_size: usize,
    spatial_merge_size: usize,
    max_image_size: usize,
    lut: [[f32; 256]; 3],
    pub(super) envelope: Envelope,
}

impl Processor {
    pub(super) fn load(settings: MaxSidePatchMergeImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.patch_size == 0 || settings.patch_size > 64 {
            return Err(format!(
                "max-side patch-merge patch_size ({}) must be in 1..=64",
                settings.patch_size
            )
            .into());
        }
        if settings.spatial_merge_size == 0 || settings.spatial_merge_size > 16 {
            return Err(format!(
                "max-side patch-merge spatial_merge_size ({}) must be in 1..=16",
                settings.spatial_merge_size
            )
            .into());
        }
        let unit = settings
            .patch_size
            .checked_mul(settings.spatial_merge_size)
            .ok_or("max-side patch-merge unit overflow")?;
        if settings.max_image_size < unit || settings.max_image_size > u32::MAX as usize {
            return Err(format!(
                "max-side patch-merge max_image_size ({}) must be at least patch_size * spatial_merge_size ({unit})",
                settings.max_image_size
            )
            .into());
        }
        if settings.image_mean.iter().any(|x| !x.is_finite())
            || settings
                .image_std
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(
                "max-side patch-merge image_mean and image_std must be finite with positive std"
                    .into(),
            );
        }
        let envelope = Envelope::load(
            settings.image_token,
            settings.image_break_token,
            settings.image_end_token,
        )?;
        let mut lut = [[0.0f32; 256]; 3];
        for c in 0..3 {
            let mean = settings.image_mean[c];
            let std = settings.image_std[c];
            for (v, slot) in lut[c].iter_mut().enumerate() {
                *slot = (v as f32 / 255.0 - mean) / std;
            }
        }
        Ok(Self {
            limits,
            patch_size: settings.patch_size,
            spatial_merge_size: settings.spatial_merge_size,
            max_image_size: settings.max_image_size,
            lut,
            envelope,
        })
    }

    pub(super) fn patch_features(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    pub(super) fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }

    pub(super) fn patches_per_feature(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }

    pub(super) fn max_feature_tokens(&self) -> usize {
        let unit = self.patch_size * self.spatial_merge_size;
        let max_side = (self.max_image_size / unit).max(1);
        max_side
            .saturating_mul(max_side)
            .min(self.limits.max_patches_per_image / self.patches_per_feature())
    }

    pub(super) fn max_rows(&self) -> usize {
        let unit = self.patch_size * self.spatial_merge_size;
        let max_side = (self.max_image_size / unit).max(1);
        max_side.min(self.max_feature_tokens())
    }

    pub(super) fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        check_input_extent(self.limits, width, height)?;
        let unit = self.patch_size * self.spatial_merge_size;
        let max_size = self.max_image_size as f64;
        let ratio = (height as f64 / max_size).max(width as f64 / max_size);
        let (scaled_w, scaled_h) = if ratio > 1.0 {
            let w = ((width as f64 / ratio).round_ties_even() as usize).max(1);
            let h = ((height as f64 / ratio).round_ties_even() as usize).max(1);
            (w, h)
        } else {
            (width, height)
        };
        let max_merged = self.max_image_size / unit;
        let merged_w = scaled_w.div_ceil(unit).clamp(1, max_merged);
        let merged_h = scaled_h.div_ceil(unit).clamp(1, max_merged);
        let target_width = merged_w * unit;
        let target_height = merged_h * unit;
        let grid_w = merged_w * self.spatial_merge_size;
        let grid_h = merged_h * self.spatial_merge_size;
        let patches = grid_h.checked_mul(grid_w).ok_or_else(|| {
            Error::frontend(FrontendError::Input(Failure::new("patch count overflow")))
        })?;
        check_image_patches(self.limits, patches)?;
        const MAX_RESIZE_WORKING_BYTES: usize = 64 * 1024 * 1024;
        if super::resize::working_memory_bytes(width, height, target_width, target_height)
            .is_none_or(|bytes| bytes > MAX_RESIZE_WORKING_BYTES)
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "max-side patch-merge image resize exceeds working memory budget",
            ))));
        }
        Ok(ImageGeometry {
            height: target_height,
            width: target_width,
            grid_thw: [1, grid_h as i64, grid_w as i64],
            patches,
            tokens: merged_h * merged_w,
        })
    }

    pub(super) fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        Ok((
            geometry,
            resize::resize_composited(image, geometry.width, geometry.height),
        ))
    }

    pub(super) fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.limits.check_batch(images.len(), 0)?;
        let geometry: Vec<_> = images
            .iter()
            .map(|image| self.geometry(image.width, image.height))
            .collect::<Result<_>>()?;
        let total: usize = geometry
            .iter()
            .try_fold(0usize, |sum, image| sum.checked_add(image.patches))
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new("patch count overflow")))
            })?;
        self.limits.check_batch(images.len(), total)?;
        let patch_features = self.patch_features();
        let mut result = ProcessedImages {
            geometry,
            cu_seqlens: vec![0],
            ..Default::default()
        };
        result.reserve_outputs(total, patch_features, false, images.len(), images.len() + 1)?;
        let merge = self.spatial_merge_size;
        let p = self.patch_size;
        for (image, geometry) in images.iter().zip(&result.geometry) {
            let pixels = resize::resize_composited(image, geometry.width, geometry.height);
            let grid_h = geometry.height / p;
            let grid_w = geometry.width / p;
            let merged_h = grid_h / merge;
            let merged_w = grid_w / merge;
            // Pack patches in spatial merge-block order (bh, bw, dh, dw) so each contiguous
            // group of merge*merge patches feeds one spatial-merger output token. Each patch
            // is flattened in CHW order [channel, ph, pw].
            for bh in 0..merged_h {
                for bw in 0..merged_w {
                    for dh in 0..merge {
                        for dw in 0..merge {
                            let row = bh * merge + dh;
                            let col = bw * merge + dw;
                            result.position_ids.push([row as i64, col as i64]);
                            for c in 0..3 {
                                let channel_lut = &self.lut[c];
                                for ph in 0..p {
                                    let row_base = (row * p + ph) * geometry.width;
                                    for pw in 0..p {
                                        let px = pixels[(row_base + col * p + pw) * 3 + c];
                                        result.pixel_values.push(channel_lut[px as usize]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            result
                .cu_seqlens
                .push(result.cu_seqlens.last().unwrap() + geometry.patches as i32);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ImageSettings {
        ImageSettings::MaxSidePatchMerge(MaxSidePatchMergeImageSettings {
            patch_size: 14,
            spatial_merge_size: 2,
            max_image_size: 1540,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.26130258, 0.27577711],
            image_token: "[IMG]".into(),
            image_break_token: "[IMG_BREAK]".into(),
            image_end_token: "[IMG_END]".into(),
        })
    }

    fn processor() -> ImageProcessor {
        ImageProcessor::load(
            settings(),
            ImageLimits {
                max_patches_per_image: 12100,
                max_total_patches: 24200,
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn geometry_matches_max_side_downscale_and_unit_rounding() {
        let proc = processor();

        // Small image rounds up to one 28x28 merge block (2x2 patches, 1 feature).
        let g = proc.geometry(10, 10).unwrap();
        assert_eq!((g.width, g.height), (28, 28));
        assert_eq!(g.grid_thw, [1, 2, 2]);
        assert_eq!((g.patches, g.tokens), (4, 1));

        // Exact unit multiple stays unchanged.
        let g = proc.geometry(56, 84).unwrap();
        assert_eq!((g.width, g.height), (56, 84));
        assert_eq!(g.grid_thw, [1, 6, 4]);
        assert_eq!((g.patches, g.tokens), (24, 6));

        // Oversized 2:1 image downscales long edge to 1540, rounds short edge up to multiple of 28.
        let g = proc.geometry(3080, 1540).unwrap();
        assert_eq!((g.width, g.height), (1540, 784));
        assert_eq!(g.grid_thw, [1, 56, 110]);
        assert_eq!((g.patches, g.tokens), (6160, 1540));

        // Extreme aspect ratio clamps short side to at least one merge unit (28 px).
        let g = proc.geometry(15400, 1).unwrap();
        assert_eq!((g.width, g.height), (1540, 28));
        assert_eq!(g.grid_thw, [1, 2, 110]);
        assert_eq!((g.patches, g.tokens), (220, 55));

        // Full max_image_size square produces 55x55 merged tokens (12100 patches).
        let g = proc.geometry(1540, 1540).unwrap();
        assert_eq!((g.width, g.height), (1540, 1540));
        assert_eq!(g.grid_thw, [1, 110, 110]);
        assert_eq!((g.patches, g.tokens), (12100, 3025));
    }

    #[test]
    fn process_packs_merge_blocks_and_chw_normalized_pixels() {
        let proc = processor();
        // 56x56 -> 2x2 merged blocks -> 4x4 patches (16 patches, 4 merged tokens).
        let (w, h) = (56usize, 56usize);
        let mut pixels = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let row = y / 14;
                let col = x / 14;
                let base = (y * w + x) * 3;
                pixels[base] = (row * 40 + col * 10) as u8;
                pixels[base + 1] = ((y % 14) * 16) as u8;
                pixels[base + 2] = ((x % 14) * 16) as u8;
            }
        }
        let img = RgbImage::new(w, h, pixels).unwrap();
        let processed = proc.process(&[img]).unwrap();

        assert_eq!(processed.geometry.len(), 1);
        assert_eq!(processed.cu_seqlens, vec![0, 16]);
        assert_eq!(processed.pixel_values.len(), 16 * 588);

        let expected_positions = vec![
            [0, 0], [0, 1], [1, 0], [1, 1],
            [0, 2], [0, 3], [1, 2], [1, 3],
            [2, 0], [2, 1], [3, 0], [3, 1],
            [2, 2], [2, 3], [3, 2], [3, 3],
        ];
        assert_eq!(processed.position_ids, expected_positions);

        let mean = [0.48145466f32, 0.4578275, 0.40821073];
        let std = [0.26862954f32, 0.26130258, 0.27577711];
        let patch = &processed.pixel_values[5 * 588..6 * 588];
        let (row, col) = (0usize, 3usize);
        for ph in 0..14 {
            for pw in 0..14 {
                let r = (row * 40 + col * 10) as f32;
                let g = (ph * 16) as f32;
                let b = (pw * 16) as f32;
                let idx = ph * 14 + pw;
                assert!((patch[idx] - (r / 255.0 - mean[0]) / std[0]).abs() < 1e-6);
                assert!((patch[196 + idx] - (g / 255.0 - mean[1]) / std[1]).abs() < 1e-6);
                assert!((patch[392 + idx] - (b / 255.0 - mean[2]) / std[2]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn alpha_composites_onto_white() {
        let proc = processor();
        let mut img = RgbImage::new(28, 28, vec![0u8; 28 * 28 * 3]).unwrap();
        img.alpha = Some(vec![0u8; 28 * 28]);
        let (_, resized) = proc.resized_rgb(&img).unwrap();
        assert!(resized.iter().all(|&b| b == 255));
    }

    #[test]
    fn load_rejects_invalid_settings() {
        let base = MaxSidePatchMergeImageSettings {
            patch_size: 14,
            spatial_merge_size: 2,
            max_image_size: 1540,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            image_token: "[IMG]".into(),
            image_break_token: "[IMG_BREAK]".into(),
            image_end_token: "[IMG_END]".into(),
        };
        let mut bad_max = base.clone();
        bad_max.max_image_size = 27;
        assert!(ImageProcessor::load(ImageSettings::MaxSidePatchMerge(bad_max), ImageLimits::default()).is_err());

        let mut bad_std = base.clone();
        bad_std.image_std[1] = 0.0;
        assert!(ImageProcessor::load(ImageSettings::MaxSidePatchMerge(bad_std), ImageLimits::default()).is_err());

        let mut dup_tok = base;
        dup_tok.image_end_token = "[IMG]".into();
        assert!(ImageProcessor::load(ImageSettings::MaxSidePatchMerge(dup_tok), ImageLimits::default()).is_err());
    }
}
