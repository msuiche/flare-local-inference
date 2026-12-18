/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{ImageLimits, RgbImage, orientation, tests::processor};
use crate::{Error, FrontendError};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

fn fixtures() -> (PathBuf, Value) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/frontend");
    let manifest =
        serde_json::from_slice(&fs::read(root.join("qwen38_jpeg_exif.json")).unwrap()).unwrap();
    (root, manifest)
}

#[test]
fn jpeg_rgb_and_all_exif_orientations_match_pillow_within_two() {
    let (root, manifest) = fixtures();
    let processor = processor(ImageLimits::default());
    for case in manifest["cases"].as_array().unwrap() {
        let encoded = fs::read(root.join(case["encoded"].as_str().unwrap())).unwrap();
        let expected = fs::read(root.join(case["rgb"].as_str().unwrap())).unwrap();
        let image = if case["format"] == "JPEG" {
            processor.decode_jpeg(&encoded)
        } else {
            processor.decode_png(&encoded)
        }
        .unwrap();
        assert_eq!(
            [image.width(), image.height()],
            [
                case["width"].as_u64().unwrap() as usize,
                case["height"].as_u64().unwrap() as usize
            ],
            "{}",
            case["name"]
        );
        assert_eq!(image.pixels().len(), expected.len());
        let max = image
            .pixels()
            .iter()
            .zip(&expected)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(
            u64::from(max) <= case["max_channel_error"].as_u64().unwrap(),
            "{}: maximum channel error {max}",
            case["name"]
        );
        println!("{}: maximum channel error {max}", case["name"]);
    }
}

#[test]
fn identical_decoded_pixels_preserve_exact_checkpoint_preprocessing() {
    let (root, manifest) = fixtures();
    let processor = processor(ImageLimits::default());
    let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    for case in manifest["cases"].as_array().unwrap() {
        let pixels = fs::read(root.join(case["rgb"].as_str().unwrap())).unwrap();
        let image = RgbImage::new(
            case["width"].as_u64().unwrap() as usize,
            case["height"].as_u64().unwrap() as usize,
            pixels,
        )
        .unwrap();
        let (geometry, resized) = processor.resized_rgb(&image).unwrap();
        assert_eq!(serde_json::json!(geometry.grid_thw), case["grid_thw"]);
        assert_eq!(
            hash(&resized),
            case["resized_rgb_sha256"],
            "{} resize",
            case["name"]
        );
        let processed = processor.process(&[image]).unwrap();
        let bytes: Vec<_> = processed
            .pixel_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            hash(&bytes),
            case["pixel_values_sha256"],
            "{} normalization/patches",
            case["name"]
        );
    }
}

#[test]
fn sixteen_bit_png_modes_match_pillow() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/frontend");
    let manifest: Value =
        serde_json::from_slice(&fs::read(root.join("png_16bit.json")).unwrap()).unwrap();
    for settings in [
        super::ImageSettings::Moonvit {},
        super::ImageSettings::PaddedGrid {},
    ] {
        let processor =
            super::ImageProcessor::load(settings, ImageLimits::default()).unwrap();
        for case in manifest["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let encoded = fs::read(root.join(case["encoded"].as_str().unwrap())).unwrap();
            let image = processor.decode_png(&encoded).unwrap();
            assert_eq!(
                [image.width(), image.height()],
                [
                    case["width"].as_u64().unwrap() as usize,
                    case["height"].as_u64().unwrap() as usize
                ],
                "{name}"
            );
            let expected = fs::read(root.join(case["rgb"].as_str().unwrap())).unwrap();
            assert_eq!(image.pixels(), expected.as_slice(), "{name} rgb");
            let expected_rgba = fs::read(root.join(case["rgba"].as_str().unwrap())).unwrap();
            let mut rgba = Vec::with_capacity(expected_rgba.len());
            for (index, pixel) in image.pixels().chunks_exact(3).enumerate() {
                rgba.extend_from_slice(pixel);
                rgba.push(image.alpha.as_ref().map_or(255, |alpha| alpha[index]));
            }
            assert_eq!(rgba, expected_rgba, "{name} rgba");
        }
    }
}

fn exif(value: u16, little: bool) -> Vec<u8> {
    exif_typed(3, u32::from(value), little)
}

fn exif_typed(kind: u16, value: u32, little: bool) -> Vec<u8> {
    let u16_bytes = |n: u16| {
        if little {
            n.to_le_bytes()
        } else {
            n.to_be_bytes()
        }
    };
    let u32_bytes = |n: u32| {
        if little {
            n.to_le_bytes()
        } else {
            n.to_be_bytes()
        }
    };
    let mut data = if little {
        b"II".to_vec()
    } else {
        b"MM".to_vec()
    };
    data.extend(u16_bytes(42));
    data.extend(u32_bytes(8));
    data.extend(u16_bytes(1));
    data.extend(u16_bytes(0x112));
    data.extend(u16_bytes(kind));
    data.extend(u32_bytes(1));
    // A count-one value field holds a SHORT in its first two bytes and a LONG in
    // all four.
    if kind == 3 {
        data.extend(u16_bytes(value as u16));
        data.extend([0; 2]);
    } else {
        data.extend(u32_bytes(value));
    }
    data.extend([0; 4]);
    data
}

#[test]
fn webp_preserves_rgb_alpha_and_profile_orientation() {
    use super::{AreaBudgetImageSettings, ImageProcessor, ImageSettings};
    let pixels = [10, 20, 30, 127, 90, 80, 70, 255];
    let area_budget = ImageProcessor::load(
        ImageSettings::AreaBudget(AreaBudgetImageSettings {
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens: 280,
        }),
        ImageLimits {
            patches_per_feature: 9,
            max_patches_per_image: 2520,
            max_total_patches: 2520,
            ..ImageLimits::default()
        },
    )
    .unwrap();
    for value in 1..=8 {
        for prefix in [false, true] {
            let mut metadata = if prefix { b"Exif\0\0".to_vec() } else { vec![] };
            metadata.extend(exif(value, true));
            let mut bytes = vec![];
            let mut encoder = image_webp::WebPEncoder::new(&mut bytes);
            encoder.set_exif_metadata(metadata);
            encoder.encode(&pixels, 2, 1, image_webp::ColorType::Rgba8).unwrap();
            let decoded = processor(ImageLimits::default()).decode_webp(&bytes).unwrap();
            let expected = orientation::orient(RgbImage::new(2, 1, vec![10, 20, 30, 90, 80, 70]).unwrap(), value);
            assert_eq!((decoded.width(), decoded.height()), (expected.width(), expected.height()));
            assert_eq!(decoded.pixels(), expected.pixels());
            let decoded_area_budget = area_budget.decode_webp(&bytes).unwrap();
            assert_eq!((decoded_area_budget.width(), decoded_area_budget.height()), (expected.width(), expected.height()));
            assert_eq!(decoded_area_budget.pixels(), expected.pixels());
            assert!(decoded_area_budget.alpha.is_some());
            let moonvit = ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap();
            let decoded = moonvit.decode_webp(&bytes).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (2, 1));
            assert_eq!(decoded.pixels(), &[10, 20, 30, 90, 80, 70]);
            assert_eq!(decoded.alpha.as_deref(), Some([127, 255].as_slice()));
        }
    }
}

#[test]
fn webp_limits_and_malformed_or_animated_inputs_are_rejected() {
    let mut bytes = vec![];
    image_webp::WebPEncoder::new(&mut bytes)
        .encode(&[10, 20, 30, 90, 80, 70], 2, 1, image_webp::ColorType::Rgb8).unwrap();
    assert!(processor(ImageLimits { max_encoded_bytes: bytes.len() - 1, ..ImageLimits::default() })
        .decode_webp(&bytes).is_err());
    assert!(processor(ImageLimits { max_input_pixels: 1, ..ImageLimits::default() })
        .decode_webp(&bytes).is_err());
    let normal = processor(ImageLimits::default());
    for end in [0, 1, 12, bytes.len() / 2, bytes.len() - 2] {
        assert!(normal.decode_webp(&bytes[..end]).is_err(), "truncated length {end}");
    }
    assert!(normal.decode_webp(include_bytes!("../../../../tests/frontend/webp-inputs/animated.webp"))
        .err().unwrap().to_string().contains("animated WebP"));
}

#[test]
fn lossy_webp_rgb_matches_pillow() {
    let decoded = processor(ImageLimits::default())
        .decode_webp(include_bytes!("../../../../tests/frontend/webp-inputs/lossy.webp")).unwrap();
    let expected = include_bytes!("../../../../tests/frontend/webp-inputs/lossy.rgb");
    assert_eq!((decoded.width(), decoded.height()), (37, 29));
    assert_eq!(decoded.pixels().len(), expected.len());
    let maximum = decoded.pixels().iter().zip(expected).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(maximum <= 2, "maximum channel error {maximum}");
}

fn gif_fixtures() -> (PathBuf, Value) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/frontend");
    let manifest = serde_json::from_slice(&fs::read(root.join("gif.json")).unwrap()).unwrap();
    (root, manifest)
}

#[test]
fn gif_first_frame_matches_pillow_rgb_and_rgba() {
    use super::{AreaBudgetImageSettings, ImageProcessor, ImageSettings};
    let (root, manifest) = gif_fixtures();
    // Moonvit, padded-grid, and area-budget keep alpha; the Qwen profile does not.
    let profiles = [
        (ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(), true),
        (ImageProcessor::load(ImageSettings::PaddedGrid {}, ImageLimits::default()).unwrap(), true),
        (
            ImageProcessor::load(
                ImageSettings::AreaBudget(AreaBudgetImageSettings {
                    patch_size: 16,
                    pooling_kernel_size: 3,
                    max_soft_tokens: 280,
                }),
                ImageLimits {
                    patches_per_feature: 9,
                    max_patches_per_image: 2520,
                    max_total_patches: 2520,
                    ..ImageLimits::default()
                },
            )
            .unwrap(),
            true,
        ),
        (processor(ImageLimits::default()), false),
    ];
    for case in manifest["cases"].as_array().unwrap().iter().filter(|case| case["animated"] == false) {
        let name = case["name"].as_str().unwrap();
        let encoded = fs::read(root.join(case["encoded"].as_str().unwrap())).unwrap();
        let expected = fs::read(root.join(case["rgb"].as_str().unwrap())).unwrap();
        let expected_rgba = fs::read(root.join(case["rgba"].as_str().unwrap())).unwrap();
        for (index, (processor, keeps_alpha)) in profiles.iter().enumerate() {
            let image = processor.decode_encoded(super::ImageEncoding::Gif, &encoded).unwrap();
            assert_eq!(
                [image.width(), image.height()],
                [case["width"].as_u64().unwrap() as usize, case["height"].as_u64().unwrap() as usize],
                "{name} profile {index}"
            );
            assert_eq!(image.pixels(), expected.as_slice(), "{name} profile {index} rgb");
            // Pillow samples only mode P images with nearest neighbors; MoonViT is profile 0.
            assert_eq!(image.nearest_resize, index == 0 && case["mode"] == "P", "{name} profile {index} resize");
            if !keeps_alpha {
                assert!(image.alpha.is_none(), "{name} profile {index} alpha");
                continue;
            }
            let mut rgba = Vec::with_capacity(expected_rgba.len());
            for (pixel, rgb) in image.pixels().chunks_exact(3).enumerate() {
                rgba.extend_from_slice(rgb);
                rgba.push(image.alpha.as_ref().map_or(255, |alpha| alpha[pixel]));
            }
            assert_eq!(rgba, expected_rgba, "{name} profile {index} rgba");
        }
    }
}

#[test]
fn gif_limits_and_malformed_or_animated_inputs_are_rejected() {
    let (root, manifest) = gif_fixtures();
    let read = |name: &str| {
        let case = manifest["cases"].as_array().unwrap().iter().find(|case| case["name"] == name).unwrap();
        fs::read(root.join(case["encoded"].as_str().unwrap())).unwrap()
    };
    let normal = processor(ImageLimits::default());
    assert!(normal.decode_gif(&read("two-frames")).err().unwrap().to_string().contains("animated GIF"));
    let still = read("global-palette");
    assert!(processor(ImageLimits { max_encoded_bytes: still.len() - 1, ..ImageLimits::default() })
        .decode_gif(&still).is_err());
    // The logical screen is 11x7 pixels.
    assert!(processor(ImageLimits { max_input_pixels: 76, ..ImageLimits::default() })
        .decode_gif(&still).is_err());
    assert!(processor(ImageLimits { max_input_pixels: 77, ..ImageLimits::default() })
        .decode_gif(&still).is_ok());
    // The logical screen is 8x6 pixels; the frame extends the image to 12x8.
    let past = read("frame-past-screen");
    let limited = |pixels| processor(ImageLimits { max_input_pixels: pixels, ..ImageLimits::default() });
    assert!(limited(95).decode_gif(&past).err().unwrap().to_string().contains("12x8"));
    assert!(limited(96).decode_gif(&past).is_ok());
    for end in [0, 3, 6, 13, still.len() / 2] {
        assert!(normal.decode_gif(&still[..end]).is_err(), "truncated length {end}");
    }
    // A 4x3 screen with a 0x0 frame; Pillow 12.3.0 fails to load it.
    let empty_frame =
        [b"GIF89a".as_slice(), &[4, 0, 3, 0, 0x80, 0, 0, 255, 0, 0, 0, 0, 255, b','], &[0; 9], &[2, 1, 0x2c, 0, b';']]
            .concat();
    assert!(normal.decode_gif(&empty_frame).err().unwrap().to_string().contains("0x0"));
}

#[test]
fn exif_reads_both_endian_orders_and_rejects_ambiguous_or_truncated_orientation() {
    for little in [false, true] {
        for kind in [3, 4] {
            for value in 1..=8 {
                let data = exif_typed(kind, u32::from(value), little);
                assert_eq!(orientation::exif_orientation(&data).unwrap(), value);
                for end in 0..data.len() {
                    assert!(orientation::exif_orientation(&data[..end]).is_err());
                }
            }
            // Pillow's exif_transpose ignores orientation values outside 1..=8,
            // such as the 0 that Samsung screenshots write as LONG.
            for value in [0, 9, u32::from(u16::MAX), u32::MAX] {
                assert_eq!(
                    orientation::exif_orientation(&exif_typed(kind, value, little)).unwrap(),
                    1
                );
            }
        }
    }
    for (offset, values) in [
        (0, vec![0, 0]),
        (2, vec![0, 0]),
        (4, vec![255; 4]),
        (8, vec![255; 2]),
        (12, vec![5, 0]),
        (14, vec![2, 0, 0, 0]),
    ] {
        let mut data = exif(1, true);
        data[offset..offset + values.len()].copy_from_slice(&values);
        assert!(orientation::exif_orientation(&data).is_err());
    }
    // Duplicate orientation entries reject regardless of either value; an
    // out-of-range first entry must not disable the duplicate guard.
    let duplicates: [(u16, u16, u16); 5] = [(3, 1, 1), (3, 0, 0), (3, 0, 6), (3, 6, 0), (4, 0, 6)];
    for (kind, first, second) in duplicates {
        let mut duplicate = exif_typed(kind, u32::from(first), true);
        duplicate[8] = 2;
        let entry = duplicate[10..22].to_vec();
        duplicate.splice(22..22, entry);
        let bytes = if kind == 3 {
            u16::from(second).to_le_bytes().to_vec()
        } else {
            u32::from(second).to_le_bytes().to_vec()
        };
        duplicate[30..30 + bytes.len()].copy_from_slice(&bytes);
        assert!(orientation::exif_orientation(&duplicate).is_err());
    }
}

#[test]
fn samsung_style_long_orientation_decodes_instead_of_rejecting() {
    // Samsung One UI screenshots write IFD0 with ImageWidth, ImageLength,
    // Software, the Exif sub-IFD pointer, and finally the orientation as a
    // count-one LONG, in that entry order, with value 0.
    let samsung_tiff = |value: u32| -> Vec<u8> {
        // A count-one SHORT value occupies the first two bytes of the value
        // field; a LONG occupies all four.
        let entry = |tag: u16, kind: u16, count: u32, value: u32| -> [u8; 12] {
            let mut bytes = [0; 12];
            bytes[..2].copy_from_slice(&tag.to_be_bytes());
            bytes[2..4].copy_from_slice(&kind.to_be_bytes());
            bytes[4..8].copy_from_slice(&count.to_be_bytes());
            if kind == 3 {
                bytes[8..10].copy_from_slice(&(value as u16).to_be_bytes());
            } else {
                bytes[8..12].copy_from_slice(&value.to_be_bytes());
            }
            bytes
        };
        let ifd0_entries = [
            entry(0x0100, 3, 1, 1080),
            entry(0x0101, 3, 1, 577),
            entry(0x0131, 2, 39, 92),
            entry(0x8769, 4, 1, 74),
            entry(0x0112, 4, 1, value),
        ];
        let exif_ifd = [entry(0x9003, 2, 20, 131)];
        let mut data = b"MM".to_vec();
        data.extend(42u16.to_be_bytes());
        data.extend(8u32.to_be_bytes());
        data.extend(u16::try_from(ifd0_entries.len()).unwrap().to_be_bytes());
        data.extend(ifd0_entries.concat());
        data.extend(0u32.to_be_bytes());
        data.extend(u16::try_from(exif_ifd.len()).unwrap().to_be_bytes());
        data.extend(exif_ifd.concat());
        data.extend(0u32.to_be_bytes());
        data.extend([b'2'; 38]);
        data.push(0);
        data.extend([b'2'; 19]);
        data.push(0);
        data
    };
    let jpeg_with_exif = |tiff: &[u8]| -> Vec<u8> {
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
        jpeg.extend(u16::try_from(tiff.len() + 8).unwrap().to_be_bytes());
        jpeg.extend(b"Exif\0\0");
        jpeg.extend(tiff);
        jpeg.extend([0xff, 0xd9]);
        jpeg
    };
    assert_eq!(orientation::exif_orientation(&samsung_tiff(0)).unwrap(), 1);
    assert_eq!(
        orientation::jpeg_orientation(&jpeg_with_exif(&samsung_tiff(0))).unwrap(),
        1
    );
    assert_eq!(orientation::exif_orientation(&samsung_tiff(6)).unwrap(), 6);
    assert_eq!(
        orientation::jpeg_orientation(&jpeg_with_exif(&samsung_tiff(6))).unwrap(),
        6
    );
    // The production decode path: splice the APP1 onto a fixture without its
    // own EXIF segment and decode it.
    let (root, _) = fixtures();
    let bytes = fs::read(root.join("jpeg-exif-inputs/RGB-0-2.jpg")).unwrap();
    let processor = processor(ImageLimits::default());
    let spliced = |tiff: &[u8]| -> Vec<u8> {
        let mut jpeg = vec![0xff, 0xd8, 0xff, 0xe1];
        jpeg.extend(u16::try_from(tiff.len() + 8).unwrap().to_be_bytes());
        jpeg.extend(b"Exif\0\0");
        jpeg.extend(tiff);
        jpeg.extend(&bytes[2..]);
        jpeg
    };
    let plain = processor.decode_jpeg(&bytes).unwrap();
    let decoded = processor.decode_jpeg(&spliced(&samsung_tiff(0))).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (plain.width(), plain.height()));
    assert_eq!(decoded.pixels(), plain.pixels());
    let rotated = processor.decode_jpeg(&spliced(&samsung_tiff(6))).unwrap();
    let expected = orientation::orient(
        RgbImage::new(plain.width(), plain.height(), plain.pixels().to_vec()).unwrap(),
        6,
    );
    assert_eq!((rotated.width(), rotated.height()), (expected.width(), expected.height()));
    assert_eq!(rotated.pixels(), expected.pixels());
}

#[test]
fn jpeg_limits_and_malformed_data_fail_before_pixel_decompression() {
    let (root, _) = fixtures();
    let bytes = fs::read(root.join("jpeg-exif-inputs/RGB-0-2.jpg")).unwrap();
    let small = processor(ImageLimits {
        max_encoded_bytes: bytes.len() - 1,
        ..ImageLimits::default()
    });
    assert!(matches!(
        small.decode_jpeg(&bytes).err().unwrap(),
        Error::Frontend(FrontendError::Input(_))
    ));
    let small = processor(ImageLimits {
        max_input_pixels: 37 * 29 - 1,
        ..ImageLimits::default()
    });
    assert!(matches!(
        small.decode_jpeg(&bytes).err().unwrap(),
        Error::Frontend(FrontendError::Input(_))
    ));
    let normal = processor(ImageLimits::default());
    for end in [0, 1, 2, 30, bytes.len() / 2, bytes.len() - 2] {
        assert!(
            normal.decode_jpeg(&bytes[..end]).is_err(),
            "truncated length {end}"
        );
    }
    let mut huge = bytes.clone();
    let sof = huge.windows(2).position(|v| v == [255, 192]).unwrap();
    huge[sof + 5..sof + 9].copy_from_slice(&[128, 0, 128, 0]);
    assert!(matches!(
        normal.decode_jpeg(&huge).err().unwrap(),
        Error::Frontend(FrontendError::Input(_))
    ));
    let mut bad = vec![255, 216, 255, 225, 0, 10];
    bad.extend(b"Exif\0\0xx");
    bad.extend(&bytes[2..]);
    assert!(matches!(
        normal.decode_jpeg(&bad).err().unwrap(),
        Error::Frontend(FrontendError::ImageDecode(_))
    ));
    let mut duplicate = vec![255, 216];
    for _ in 0..2 {
        let payload = exif(1, true);
        duplicate.extend([255, 225, 0, (payload.len() + 8) as u8]);
        duplicate.extend(b"Exif\0\0");
        duplicate.extend(payload);
    }
    duplicate.extend(&bytes[2..]);
    assert!(matches!(
        normal.decode_jpeg(&duplicate).err().unwrap(),
        Error::Frontend(FrontendError::ImageDecode(_))
    ));
}

#[test]
fn malformed_png_exif_is_rejected() {
    let mut info = png::Info::with_size(1, 1);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Eight;
    info.exif_metadata = Some(std::borrow::Cow::Owned(exif_typed(5, 1, true)));
    let mut bytes = vec![];
    {
        let encoder = png::Encoder::with_info(&mut bytes, info).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[1, 2, 3]).unwrap();
    }
    assert!(matches!(
        processor(ImageLimits::default())
            .decode_png(&bytes)
            .err()
            .unwrap(),
        Error::Frontend(FrontendError::ImageDecode(_))
    ));
}
