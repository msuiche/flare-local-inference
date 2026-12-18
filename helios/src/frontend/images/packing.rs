/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Image-layout tensors consumed through prepared semantic bindings.
use super::ProcessedImages;
use crate::{
    Result,
    execution::Dtype,
    model::{ModelConfig, VisionCapabilities, contract::ImageLayoutKind, inputs::UploadBatch},
    scheduler::RequestHandle,
};

fn square_merge_side(patches_per_feature: usize) -> Result<i64> {
    let side = patches_per_feature.isqrt();
    if side == 0 || side * side != patches_per_feature {
        return Err("bracketed patches_per_feature must be a positive square".into());
    }
    Ok(side as i64)
}

pub(crate) fn pixel_row_width(
    kind: ImageLayoutKind,
    vision: &VisionCapabilities,
) -> Result<usize> {
    use crate::model::contract::ImagePreparationKind;
    if kind == ImageLayoutKind::Bracketed {
        square_merge_side(vision.patches_per_feature)?;
        return Ok(vision.bracketed_patch_features());
    }
    if kind == ImageLayoutKind::RowBroken {
        square_merge_side(vision.patches_per_feature)?;
        return Ok(vision.row_broken_patch_features());
    }
    let prep = match kind {
        ImageLayoutKind::Qwen => ImagePreparationKind::Qwen,
        ImageLayoutKind::Mimo => ImagePreparationKind::Mimo,
        ImageLayoutKind::Deepseek => ImagePreparationKind::Deepseek,
        ImageLayoutKind::DeepseekRowMajor => ImagePreparationKind::DeepseekRowMajor,
        ImageLayoutKind::Moonvit => ImagePreparationKind::Moonvit,
        ImageLayoutKind::Step => ImagePreparationKind::Step,
        ImageLayoutKind::Radio => ImagePreparationKind::Radio,
        ImageLayoutKind::Glm => ImagePreparationKind::Glm,
        ImageLayoutKind::ClassToken => ImagePreparationKind::PaddedGrid,
        ImageLayoutKind::Bracketed | ImageLayoutKind::RowBroken => unreachable!(),
    };
    Ok(super::fixed_patch_features(prep).expect("every non-Bracketed layout has fixed width"))
}

pub(crate) fn tensor_layout(
    kind: ImageLayoutKind,
    vision: &VisionCapabilities,
    name: &str,
    patches: usize,
) -> Result<(Dtype, usize)> {
    use Dtype::{Float32, Int32, Int64};
    let layout = match (kind, name) {
        (kind, "vision_pixel_values") => {
            let width = pixel_row_width(kind, vision)?;
            let elements = patches
                .checked_mul(width)
                .ok_or("vision pixel buffer extent overflows")?;
            (Float32, elements)
        }
        // One class-token row precedes each image's patch positions.
        (ImageLayoutKind::ClassToken, "vision_position_ids") => (Int64, (patches + 1) * 2),
        (_, "vision_position_ids") => (Int64, patches * 2),
        (ImageLayoutKind::Step, "vision_cu_seqlens") => (Int32, super::step::MAX_VIEWS + 1),
        (_, "vision_cu_seqlens") => (Int32, 2),
        (_, "vision_num_patches" | "vision_feature_offset") => (Int32, 1),
        (
            ImageLayoutKind::Bracketed | ImageLayoutKind::Mimo
            | ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken
            | ImageLayoutKind::RowBroken,
            "vision_num_features",
        ) => (Int32, 1),
        (
            ImageLayoutKind::Qwen
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken,
            "vision_interpolation_indices",
        ) => (Int64, patches * 4),
        (
            ImageLayoutKind::Qwen
            | ImageLayoutKind::Moonvit
            | ImageLayoutKind::Step
            | ImageLayoutKind::Radio
            | ImageLayoutKind::ClassToken,
            "vision_interpolation_weights",
        ) => (Float32, patches * 4),
        (ImageLayoutKind::Mimo, "vision_column_indices" | "vision_row_indices") => {
            (Int32, patches / 4)
        }
        (
            ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor | ImageLayoutKind::Moonvit | ImageLayoutKind::Radio,
            "vision_merge_indices",
        ) => (Int32, patches),
        (ImageLayoutKind::Step, "vision_downsample1_indices") => (Int32, patches / 4 * 9),
        (ImageLayoutKind::Step, "vision_downsample2_indices") => (Int32, patches / 16 * 9),
        _ => return Err(format!("image layout has no tensor {name}").into()),
    };
    Ok(layout)
}

pub(crate) fn prepare(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let geometry = images.geometry.get(image).ok_or("missing scheduled image")?;
    if destination_feature_offset.checked_add(geometry.tokens)
        .is_none_or(|end| end > config.contract.vision.features_per_request) {
        return Err("invalid destination vision feature extent".into());
    }
    i32::try_from(destination_feature_offset).map_err(|_| "vision feature offset exceeds int32")?;
    match config.contract.frontend.image_layout
        .ok_or("image layout is not prepared")? {
        ImageLayoutKind::Bracketed => bracketed(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::Qwen | ImageLayoutKind::Glm => qwen(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::Mimo => mimo(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor => deepseek(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::Moonvit | ImageLayoutKind::Radio => spatial_merge(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::Step => step(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::ClassToken => class_token(config, handle, images, image, destination_feature_offset),
        ImageLayoutKind::RowBroken => row_broken(config, handle, images, image, destination_feature_offset),
    }
}

fn qwen(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let pixel_width = if matches!(
        config.contract.frontend.image_layout,
        Some(ImageLayoutKind::Moonvit | ImageLayoutKind::Step)
    ) {
        588
    } else if config.contract.frontend.image_layout == Some(ImageLayoutKind::Radio) {
        768
    } else if config.contract.frontend.image_layout == Some(ImageLayoutKind::Glm) {
        1176
    } else {
        1536
    };
    let mut staging = UploadBatch::default();
    let geometry = images
        .geometry
        .get(image)
        .ok_or("missing scheduled image")?;
    let start: usize = images.geometry[..image]
        .iter()
        .map(|geometry| geometry.patches)
        .sum();
    let end = start + geometry.patches;
    if geometry.patches == 0
        || geometry.patches
            > *config
                .contract
                .vision
                .patch_capacities
                .last()
                .ok_or("missing vision capacities")?
        || end / config.contract.vision.patches_per_feature
            > config.contract.vision.features_per_request
        || handle.slot as usize >= config.limits.max_active
        || handle.generation == 0
        || handle.generation > i64::MAX as u64
    {
        return Err("invalid vision graph input extent".into());
    }
    staging.put(
        "vision_pixel_values",
        0,
        images
            .pixel_values
            .get(start * pixel_width..end * pixel_width)
            .ok_or("truncated vision pixels")?
            .iter()
            .copied()
            .flat_map(f32::to_le_bytes),
    );
    if config.contract.frontend.image_layout != Some(ImageLayoutKind::Glm) {
        staging.i64(
            "vision_interpolation_indices",
            0,
            images
                .interpolation_indices
                .get(start..end)
                .ok_or("truncated vision interpolation indices")?
                .iter()
                .flatten()
                .copied(),
        );
        staging.put(
            "vision_interpolation_weights",
            0,
            images
                .interpolation_weights
                .get(start..end)
                .ok_or("truncated vision interpolation weights")?
                .iter()
                .flatten()
                .copied()
                .flat_map(f32::to_le_bytes),
        );
    }
    staging.i64(
        "vision_position_ids",
        0,
        images
            .position_ids
            .get(start..end)
            .ok_or("truncated vision positions")?
            .iter()
            .flatten()
            .copied(),
    );
    if config.contract.frontend.image_layout != Some(ImageLayoutKind::Step) {
        staging.i32("vision_cu_seqlens", 0, [0, geometry.patches as i32]);
    }
    staging.i32("vision_num_patches", 0, [geometry.patches as i32]);
    staging.i32(
        "vision_feature_offset",
        0,
        [destination_feature_offset as i32],
    );
    Ok(staging)
}

fn mimo(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let mut staging = UploadBatch::default();
    let geometry = images
        .geometry
        .get(image)
        .ok_or("missing scheduled image")?;
    let start: usize = images.geometry[..image].iter().map(|g| g.patches).sum();
    let end = start + geometry.patches;
    let h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
    let w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
    if h == 0
        || w == 0
        || h % 2 != 0
        || w % 2 != 0
        || geometry.grid_thw[0] != 1
        || geometry.patches > 16384
        || h.checked_mul(w) != Some(geometry.patches)
        || geometry.tokens != geometry.patches / 4
        || end / 4 > config.contract.vision.features_per_request
        || handle.slot as usize >= config.limits.max_active
        || handle.generation == 0
        || handle.generation > i64::MAX as u64
    {
        return Err("invalid MiMo vision graph extent".into());
    }
    staging.put(
        "vision_pixel_values",
        0,
        images
            .pixel_values
            .get(start * 1536..end * 1536)
            .ok_or("truncated vision pixels")?
            .iter()
            .copied()
            .flat_map(f32::to_le_bytes),
    );
    staging.i64(
        "vision_position_ids",
        0,
        images
            .position_ids
            .get(start..end)
            .ok_or("truncated vision positions")?
            .iter()
            .flatten()
            .copied(),
    );
    let (columns, rows) = column_permutation(h / 2, w / 2);
    staging.i32("vision_column_indices", 0, columns);
    staging.i32("vision_row_indices", 0, rows);
    staging.i32("vision_cu_seqlens", 0, [0, geometry.patches as i32]);
    staging.i32("vision_num_patches", 0, [geometry.patches as i32]);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    staging.i32("vision_feature_offset", 0, [destination_feature_offset as i32]);
    Ok(staging)
}
fn column_permutation(height: usize, width: usize) -> (Vec<i32>, Vec<i32>) {
    let columns: Vec<_> = (0..width)
        .flat_map(|x| (0..height).map(move |y| (y * width + x) as i32))
        .collect();
    let mut rows = vec![0; columns.len()];
    for (index, column) in columns.iter().enumerate() {
        rows[*column as usize] = index as i32;
    }
    (columns, rows)
}

fn deepseek(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let mut staging = UploadBatch::default();
    let geometry = images
        .geometry
        .get(image)
        .ok_or("missing scheduled image")?;
    let start: usize = images.geometry[..image].iter().map(|g| g.patches).sum();
    let end = start + geometry.patches;
    let h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
    let w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
    let capacity = *config.contract.vision.patch_capacities.last().ok_or("missing vision capacities")?;
    let actual = h
        .checked_mul(w)
        .filter(|n| *n > 0 && *n <= capacity)
        .ok_or("invalid vision grid")?;
    if geometry.patches > capacity
        || geometry.patches != h.div_ceil(3) * w.div_ceil(3) * 9
        || geometry.tokens != geometry.patches / 9
        || end / 9 > config.contract.vision.features_per_request
        || handle.slot as usize >= config.limits.max_active
        || handle.generation == 0
        || handle.generation > i64::MAX as u64
    {
        return Err("invalid DeepSeek vision graph extent".into());
    }
    staging.put(
        "vision_pixel_values",
        0,
        images
            .pixel_values
            .get(start * 588..end * 588)
            .ok_or("truncated vision pixels")?
            .iter()
            .copied()
            .flat_map(f32::to_le_bytes),
    );
    staging.i64(
        "vision_position_ids",
        0,
        images
            .position_ids
            .get(start..end)
            .ok_or("truncated vision positions")?
            .iter()
            .flatten()
            .copied(),
    );
    let mut indices = Vec::with_capacity(geometry.patches);
    for row in 0..h.div_ceil(3) {
        for col in 0..w.div_ceil(3) {
            for dy in 0..3 {
                for dx in 0..3 {
                    let (y, x) = (row * 3 + dy, col * 3 + dx);
                    indices.push(if y < h && x < w {
                        (y * w + x) as i32
                    } else {
                        -1
                    });
                }
            }
        }
    }
    staging.i32("vision_merge_indices", 0, indices);
    staging.i32("vision_cu_seqlens", 0, [0, actual as i32]);
    staging.i32("vision_num_patches", 0, [actual as i32]);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    staging.i32("vision_feature_offset", 0, [destination_feature_offset as i32]);
    Ok(staging)
}

fn spatial_merge(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let geometry = images
        .geometry
        .get(image)
        .ok_or("missing scheduled image")?;
    let h = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid vision height")?;
    let w = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid vision width")?;
    let max_side = if config.contract.frontend.image_layout == Some(ImageLayoutKind::Radio) {
        13312
    } else {
        512
    };
    if h == 0
        || w == 0
        || h > max_side
        || w > max_side
        || h % 2 != 0
        || w % 2 != 0
        || geometry.grid_thw[0] != 1
        || h.checked_mul(w) != Some(geometry.patches)
        || geometry.tokens != geometry.patches / 4
    {
        return Err("invalid spatial merge vision grid".into());
    }
    let mut staging = qwen(config, handle, images, image, destination_feature_offset)?;
    let mut indices = Vec::with_capacity(geometry.patches);
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            for dy in 0..2 {
                for dx in 0..2 {
                    indices.push(((y + dy) * w + x + dx) as i32);
                }
            }
        }
    }
    staging.i32("vision_merge_indices", 0, indices);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    Ok(staging)
}

fn convolution_indices(side: usize, base: usize) -> Vec<i32> {
    let mut indices = Vec::with_capacity(side * side / 4 * 9);
    for y in (0..side).step_by(2) {
        for x in (0..side).step_by(2) {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (y, x) = (y as isize + dy, x as isize + dx);
                    indices.push(
                        if y < 0 || x < 0 || y >= side as isize || x >= side as isize {
                            -1
                        } else {
                            (base + y as usize * side + x as usize) as i32
                        },
                    );
                }
            }
        }
    }
    indices
}

fn step(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let geometry = images
        .geometry
        .get(image)
        .ok_or("missing scheduled image")?;
    let ny = usize::try_from(geometry.grid_thw[1]).map_err(|_| "invalid crop rows")?;
    let nx = usize::try_from(geometry.grid_thw[2]).map_err(|_| "invalid crop columns")?;
    let local = ny
        .checked_mul(nx)
        .filter(|n| *n < super::step::MAX_VIEWS)
        .ok_or("too many image crops")?;
    if geometry.grid_thw[0] != 1
        || (nx == 0) != (ny == 0)
        || geometry.patches != local * 1296 + 2704
        || geometry.tokens != geometry.patches / 16
    {
        return Err("invalid Step image geometry".into());
    }
    let mut staging = qwen(config, handle, images, image, destination_feature_offset)?;
    let mut cu = vec![0];
    let (mut first, mut second) = (vec![], vec![]);
    let mut base = 0;
    for view in 0..=local {
        let side = if view == local { 52 } else { 36 };
        first.extend(convolution_indices(side, base));
        second.extend(convolution_indices(side / 2, base / 4));
        base += side * side;
        cu.push(base as i32);
    }
    cu.resize(super::step::MAX_VIEWS + 1, base as i32);
    staging.i32("vision_cu_seqlens", 0, cu);
    staging.i32("vision_downsample1_indices", 0, first);
    staging.i32("vision_downsample2_indices", 0, second);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    Ok(staging)
}

fn merged_grid_upload(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
    patch_width: usize,
    label: &str,
) -> Result<UploadBatch> {
    let patches_per_feature = config.contract.vision.patches_per_feature;
    let merge_side = square_merge_side(patches_per_feature)?;
    let total_patches: usize = images
        .geometry
        .iter()
        .try_fold(0usize, |sum, item| sum.checked_add(item.patches))
        .ok_or("vision patch count overflows")?;
    let expected_pixels = total_patches
        .checked_mul(patch_width)
        .ok_or("vision pixel extent overflows")?;
    if images.pixel_values.len() != expected_pixels {
        return Err("vision pixel extent differs from declared patch width".into());
    }
    if images.position_ids.len() != total_patches {
        return Err("vision position extent differs from declared patch count".into());
    }
    let geometry = images.geometry.get(image).ok_or("missing scheduled image")?;
    let start: usize = images.geometry[..image].iter().map(|g| g.patches).sum();
    let end = start + geometry.patches;
    let [t, h, w] = geometry.grid_thw;
    if t != 1
        || h <= 0
        || w <= 0
        || h % merge_side != 0
        || w % merge_side != 0
        || (h as usize).checked_mul(w as usize) != Some(geometry.patches)
        || geometry.tokens.checked_mul(patches_per_feature) != Some(geometry.patches)
        || geometry.patches
            > *config
                .contract
                .vision
                .patch_capacities
                .last()
                .ok_or("missing vision capacities")?
        || handle.slot as usize >= config.limits.max_active
        || handle.generation == 0
        || handle.generation > i64::MAX as u64
    {
        return Err(format!("invalid {label} image extent").into());
    }
    let pixel_start = start
        .checked_mul(patch_width)
        .ok_or("vision pixel offset overflows")?;
    let pixel_end = end
        .checked_mul(patch_width)
        .ok_or("vision pixel offset overflows")?;
    let mut staging = UploadBatch::default();
    staging.put(
        "vision_pixel_values",
        0,
        images
            .pixel_values
            .get(pixel_start..pixel_end)
            .ok_or("truncated vision pixels")?
            .iter()
            .copied()
            .flat_map(f32::to_le_bytes),
    );
    staging.i64(
        "vision_position_ids",
        0,
        images
            .position_ids
            .get(start..end)
            .ok_or("truncated vision positions")?
            .iter()
            .flatten()
            .copied(),
    );
    staging.i32("vision_cu_seqlens", 0, [0, geometry.patches as i32]);
    staging.i32("vision_num_patches", 0, [geometry.patches as i32]);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    staging.i32(
        "vision_feature_offset",
        0,
        [destination_feature_offset as i32],
    );
    Ok(staging)
}

fn bracketed(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let patch_width = config.contract.vision.bracketed_patch_features();
    merged_grid_upload(
        config,
        handle,
        images,
        image,
        destination_feature_offset,
        patch_width,
        "bracketed",
    )
}

/// One image's sequence is a class token at rotary position (0, 0) followed by its native
/// patches at one-based (row, column) positions; interpolation covers only the patches.
fn class_token(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let geometry = images.geometry.get(image).ok_or("missing scheduled image")?;
    let start: usize = images.geometry[..image].iter().map(|g| g.patches).sum();
    let end = start + geometry.patches;
    let [t, h, w] = geometry.grid_thw;
    if t != 1 || h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0
        || (h as usize).checked_mul(w as usize) != Some(geometry.patches)
        || geometry.tokens.checked_mul(4) != Some(geometry.patches)
        || config.contract.vision.patches_per_feature != 4
        || geometry.patches
            > *config.contract.vision.patch_capacities.last().ok_or("missing vision capacities")?
        || geometry.patches >= i32::MAX as usize
        || handle.slot as usize >= config.limits.max_active
        || handle.generation == 0
        || handle.generation > i64::MAX as u64
    {
        return Err("invalid class-token image extent".into());
    }
    let width = super::padded_grid::FEATURES;
    let mut staging = UploadBatch::default();
    staging.put(
        "vision_pixel_values",
        0,
        images.pixel_values.get(start * width..end * width).ok_or("truncated vision pixels")?
            .iter().copied().flat_map(f32::to_le_bytes),
    );
    let positions = images.position_ids.get(start..end).ok_or("truncated vision positions")?;
    staging.i64(
        "vision_position_ids",
        0,
        [0, 0].into_iter().chain(positions.iter().flat_map(|[row, col]| [row + 1, col + 1])),
    );
    staging.i64(
        "vision_interpolation_indices",
        0,
        images.interpolation_indices.get(start..end).ok_or("truncated vision interpolation indices")?
            .iter().flatten().copied(),
    );
    staging.put(
        "vision_interpolation_weights",
        0,
        images.interpolation_weights.get(start..end).ok_or("truncated vision interpolation weights")?
            .iter().flatten().copied().flat_map(f32::to_le_bytes),
    );
    staging.i32("vision_cu_seqlens", 0, [0, geometry.patches as i32 + 1]);
    staging.i32("vision_num_patches", 0, [geometry.patches as i32]);
    staging.i32("vision_num_features", 0, [geometry.tokens as i32]);
    staging.i32("vision_feature_offset", 0, [destination_feature_offset as i32]);
    Ok(staging)
}

fn row_broken(
    config: &ModelConfig,
    handle: RequestHandle,
    images: &ProcessedImages,
    image: usize,
    destination_feature_offset: usize,
) -> Result<UploadBatch> {
    let patch_width = config.contract.vision.row_broken_patch_features();
    merged_grid_upload(
        config,
        handle,
        images,
        image,
        destination_feature_offset,
        patch_width,
        "row-broken",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::{
        AreaBudgetImageSettings, DeepseekRowMajorImageSettings, ImageGeometry, ImageLimits,
        ImageProcessor, ImageSettings, MaxSidePatchMergeImageSettings, MimoImageSettings,
        PatchMergeImageSettings, QwenImageSettings,
    };

    fn bracketed_config(patches_per_feature: usize, patch_features: usize) -> ModelConfig {
        let mut config = crate::frontend::test_support::model_config(
            crate::model::testing::metadata(),
        );
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Bracketed);
        config.contract.vision = VisionCapabilities {
            feature_slots: 1,
            features_per_request: 1024,
            max_images: 4,
            patches_per_feature,
            patch_capacities: vec![9 * 1024],
            patch_features,
        };
        config
    }

    #[test]
    fn bracketed_packs_3x3_metadata_widths_and_rejects_invalid_extents() {
        let handle = RequestHandle {
            slot: 0,
            generation: 1,
        };
        for width in [768usize, 588] {
            let config = bracketed_config(9, width);
            assert_eq!(
                tensor_layout(
                    ImageLayoutKind::Bracketed,
                    &config.contract.vision,
                    "vision_pixel_values",
                    18,
                )
                .unwrap(),
                (Dtype::Float32, 18 * width),
            );
            let images = ProcessedImages {
                pixel_values: (0..18 * width).map(|i| i as f32).collect(),
                geometry: vec![ImageGeometry {
                    height: 48,
                    width: 96,
                    grid_thw: [1, 3, 6],
                    patches: 18,
                    tokens: 2,
                }],
                position_ids: (0..18).map(|i| [i as i64 % 6, i as i64 / 6]).collect(),
                interpolation_indices: vec![],
                interpolation_weights: vec![],
                cu_seqlens: vec![0, 18],
            };
            let batch = bracketed(&config, handle, &images, 0, 5).unwrap();
            let uploads = batch.uploads();
            let pixels = uploads
                .iter()
                .find(|entry| entry.buffer == "vision_pixel_values")
                .unwrap();
            assert_eq!(pixels.bytes.len(), 18 * width * 4);
            let truncated = ProcessedImages {
                pixel_values: vec![0.0; 18 * width - 1],
                ..images.clone()
            };
            assert!(bracketed(&config, handle, &truncated, 0, 0).is_err());
            let oversized = ProcessedImages {
                pixel_values: vec![0.0; 18 * width + 1],
                ..images.clone()
            };
            assert!(bracketed(&config, handle, &oversized, 0, 0).is_err());
            let mismatched_producer = ProcessedImages {
                pixel_values: vec![0.0; 18 * 3072],
                ..images.clone()
            };
            assert!(bracketed(&config, handle, &mismatched_producer, 0, 0).is_err());
            let odd_grid = ProcessedImages {
                geometry: vec![ImageGeometry {
                    height: 64,
                    width: 64,
                    grid_thw: [1, 4, 4],
                    patches: 16,
                    tokens: 2,
                }],
                ..images
            };
            assert!(bracketed(&config, handle, &odd_grid, 0, 0).is_err());
        }
        let legacy = bracketed_config(4, 0);
        assert_eq!(
            tensor_layout(
                ImageLayoutKind::Bracketed,
                &legacy.contract.vision,
                "vision_pixel_values",
                16,
            )
            .unwrap(),
            (Dtype::Float32, 16 * 1176),
        );
        let non_square = bracketed_config(3, 768);
        assert!(
            tensor_layout(
                ImageLayoutKind::Bracketed,
                &non_square.contract.vision,
                "vision_pixel_values",
                9,
            )
            .is_err()
        );
        // Non-Bracketed layouts with non-square patches_per_feature remain unaffected.
        assert_eq!(
            tensor_layout(
                ImageLayoutKind::Deepseek,
                &non_square.contract.vision,
                "vision_pixel_values",
                9,
            )
            .unwrap(),
            (Dtype::Float32, 9 * 588),
        );
    }

    #[test]
    fn processor_patch_features_match_tensor_layout_for_every_profile() {
        let cases: Vec<(ImageSettings, ImageLimits, ImageLayoutKind, usize, usize)> = vec![
            (
                ImageSettings::Qwen(QwenImageSettings {
                    min_pixels: 3136,
                    max_pixels: 1_000_000,
                    position_side: 48,
                    image_token_id: 1,
                    video_token_id: 2,
                }),
                ImageLimits::default(),
                ImageLayoutKind::Qwen,
                4,
                0,
            ),
            (
                ImageSettings::Mimo(MimoImageSettings {
                    min_pixels: 3136,
                    max_pixels: 1_000_000,
                    image_mean: [0.5; 3],
                    image_std: [0.5; 3],
                }),
                ImageLimits::default(),
                ImageLayoutKind::Mimo,
                4,
                0,
            ),
            (
                ImageSettings::Deepseek4 {},
                ImageLimits::default(),
                ImageLayoutKind::Deepseek,
                9,
                0,
            ),
            (
                ImageSettings::DeepseekRowMajor(DeepseekRowMajorImageSettings {
                    min_pixels: 3136,
                    max_tokens: 1024,
                    max_width_height_ratio: None,
                }),
                ImageLimits::default(),
                ImageLayoutKind::DeepseekRowMajor,
                9,
                0,
            ),
            (
                ImageSettings::Moonvit {},
                ImageLimits::default(),
                ImageLayoutKind::Moonvit,
                4,
                0,
            ),
            (
                ImageSettings::Step {},
                ImageLimits::default(),
                ImageLayoutKind::Step,
                4,
                0,
            ),
            (
                ImageSettings::Radio {},
                ImageLimits::default(),
                ImageLayoutKind::Radio,
                4,
                0,
            ),
            (
                ImageSettings::Glm {},
                ImageLimits::default(),
                ImageLayoutKind::Glm,
                4,
                0,
            ),
            (
                ImageSettings::PatchMerge(PatchMergeImageSettings {
                    patch_size: 14,
                    min_pixels: 3136,
                    max_pixels: 451_584,
                    image_mean: [0.5; 3],
                    image_std: [0.5; 3],
                    image_token: "image".into(),
                    start_token: "start".into(),
                    end_token: "end".into(),
                }),
                ImageLimits::default(),
                ImageLayoutKind::Bracketed,
                4,
                0,
            ),
            (
                ImageSettings::PaddedGrid {},
                ImageLimits::default(),
                ImageLayoutKind::ClassToken,
                4,
                0,
            ),
            (
                ImageSettings::AreaBudget(AreaBudgetImageSettings {
                    patch_size: 16,
                    pooling_kernel_size: 3,
                    max_soft_tokens: 280,
                }),
                ImageLimits {
                    patches_per_feature: 9,
                    ..ImageLimits::default()
                },
                ImageLayoutKind::Bracketed,
                9,
                768,
            ),
            (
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
                    ..ImageLimits::default()
                },
                ImageLayoutKind::RowBroken,
                4,
                588,
            ),
        ];
        for (settings, limits, layout, patches_per_feature, patch_features) in cases {
            let processor = ImageProcessor::load(settings, limits).unwrap();
            let vision = VisionCapabilities {
                feature_slots: 1,
                features_per_request: 1024,
                max_images: 4,
                patches_per_feature,
                patch_capacities: vec![patches_per_feature * 16],
                patch_features,
            };
            let (dtype, width) =
                tensor_layout(layout, &vision, "vision_pixel_values", 1).unwrap();
            assert_eq!(dtype, Dtype::Float32);
            assert_eq!(processor.patch_features(), width, "{layout:?}");
        }
    }

    #[test]
    fn row_broken_upload_emits_locked_tensor_abi() {
        let settings = ImageSettings::MaxSidePatchMerge(MaxSidePatchMergeImageSettings {
            patch_size: 14,
            spatial_merge_size: 2,
            max_image_size: 1540,
            image_mean: [0.48145466, 0.4578275, 0.40821073],
            image_std: [0.26862954, 0.26130258, 0.27577711],
            image_token: "[IMG]".into(),
            image_break_token: "[IMG_BREAK]".into(),
            image_end_token: "[IMG_END]".into(),
        });
        let processor = ImageProcessor::load(
            settings,
            ImageLimits {
                patches_per_feature: 4,
                ..Default::default()
            },
        )
        .unwrap();
        // 56x28 -> 2x1 merged blocks -> 4x2 = 8 patches, 2 features.
        let img = crate::frontend::images::RgbImage::new(56, 28, vec![64; 56 * 28 * 3]).unwrap();
        let processed = processor.process(&[img]).unwrap();

        let mut config =
            crate::frontend::test_support::model_config(crate::model::testing::metadata());
        config.contract.frontend.image_layout = Some(ImageLayoutKind::RowBroken);
        config.contract.vision = VisionCapabilities {
            feature_slots: 1,
            features_per_request: 3025,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![12100],
            patch_features: 588,
        };
        let handle = RequestHandle {
            slot: 0,
            generation: 1,
        };
        let batch = prepare(&config, handle, &processed, 0, 7).unwrap();

        assert_eq!(
            tensor_layout(ImageLayoutKind::RowBroken, &config.contract.vision, "vision_pixel_values", 8).unwrap(),
            (Dtype::Float32, 8 * 588)
        );
        assert_eq!(
            tensor_layout(ImageLayoutKind::RowBroken, &config.contract.vision, "vision_position_ids", 8).unwrap(),
            (Dtype::Int64, 16)
        );
        assert_eq!(
            tensor_layout(ImageLayoutKind::RowBroken, &config.contract.vision, "vision_cu_seqlens", 8).unwrap(),
            (Dtype::Int32, 2)
        );

        let uploads = batch.uploads();
        let bytes = |name: &str| -> &[u8] {
            &uploads
                .iter()
                .find(|entry| entry.buffer == name)
                .unwrap_or_else(|| panic!("missing upload {name}"))
                .bytes
        };

        assert_eq!(bytes("vision_pixel_values").len(), 8 * 588 * 4);

        let positions: Vec<i64> = bytes("vision_position_ids")
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // 2x1 blocks: block(0,0) -> (0,0),(0,1),(1,0),(1,1); block(0,1) -> (0,2),(0,3),(1,2),(1,3).
        assert_eq!(
            positions,
            vec![0, 0, 0, 1, 1, 0, 1, 1, 0, 2, 0, 3, 1, 2, 1, 3]
        );

        let cu: Vec<i32> = bytes("vision_cu_seqlens")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(cu, vec![0, 8]);

        let num_patches = i32::from_le_bytes(bytes("vision_num_patches")[..4].try_into().unwrap());
        let num_features = i32::from_le_bytes(bytes("vision_num_features")[..4].try_into().unwrap());
        let offset = i32::from_le_bytes(bytes("vision_feature_offset")[..4].try_into().unwrap());
        assert_eq!((num_patches, num_features, offset), (8, 2, 7));

        let mut extra_positions = processed.clone();
        extra_positions.position_ids.push([9, 9]);
        let pos_err = match prepare(&config, handle, &extra_positions, 0, 0) {
            Ok(_) => panic!("expected mismatched position_ids length to fail"),
            Err(err) => err.to_string(),
        };
        assert!(pos_err.contains("vision position extent"), "{pos_err}");
    }
}
