// SPDX-License-Identifier: Apache-2.0

use super::{Core, cache_geometry, codec_fields};
use crate::model::contract::CacheContract;
use crate::runtime_core::protobuf::{self, wire};
use flare_selene::codec_copy::checked_profile;
use prost::Message;
use std::path::Path;

fn load(name: &str) -> (Core, CacheContract) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/codec_geometry");
    let read = |part| std::fs::read(dir.join(format!("{name}.{part}.pb"))).unwrap();
    let rank = wire::BundleIndex::decode(read("rank").as_slice()).unwrap();
    let serving = wire::ServingContract::decode(read("contract").as_slice()).unwrap();
    let contract = protobuf::serving_contract(serving, 1).unwrap();
    let cache = serde_json::from_value(contract["model_contract"]["cache"].clone()).unwrap();
    (protobuf::decode(rank).unwrap(), cache)
}

fn qualifies(name: &str, pages: usize, fields: usize) -> flare_selene::CacheGeometry {
    let (core, cache) = load(name);
    let geometry = cache_geometry(
        &core,
        cache.page_tokens as u64,
        2,
        2,
        cache.codec_layout.as_ref(),
    )
    .unwrap();
    let ranks = std::slice::from_ref(&geometry);
    checked_profile(ranks).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(geometry.planes.len(), pages);
    assert_eq!(geometry.codec_fields.len(), fields);
    geometry
}

#[test]
fn exported_glm53_tp4_mtp5_qualifies() {
    let (_, cache) = load("glm53-tp4-mtp5");
    // Older cores exported before embedded GPU codec cubins decode with gpu_module absent.
    assert!(cache.codec_layout.as_ref().unwrap().gpu_module.is_none());
    qualifies("glm53-tp4-mtp5", 24, 130);
}

#[test]
fn codec_layout_gpu_module_round_trips_through_protobuf() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/codec_geometry");
    let raw = std::fs::read(dir.join("glm53-tp4-mtp5.contract.pb")).unwrap();
    let mut serving = wire::ServingContract::decode(raw.as_slice()).unwrap();
    serving
        .model_contract
        .as_mut()
        .unwrap()
        .cache
        .as_mut()
        .unwrap()
        .codec_layout
        .as_mut()
        .unwrap()
        .gpu_module = Some("kv_codec_gpu".into());
    let encoded = serving.encode_to_vec();
    let decoded = wire::ServingContract::decode(encoded.as_slice()).unwrap();
    let contract = protobuf::serving_contract(decoded, 1).unwrap();
    let cache: CacheContract =
        serde_json::from_value(contract["model_contract"]["cache"].clone()).unwrap();
    assert_eq!(
        cache.codec_layout.as_ref().unwrap().gpu_module.as_deref(),
        Some("kv_codec_gpu")
    );
}

#[test]
fn exported_deepseek41_qualifies() {
    let geometry = qualifies("deepseek41", 8, 71);
    for plane in &geometry.planes {
        let field = geometry
            .codec_fields
            .iter()
            .find(|f| f.buffer == plane.name)
            .unwrap();
        assert_eq!(
            field.encoding,
            if plane.name.ends_with(".latent_page") {
                47
            } else {
                0
            }
        );
    }
    let windows = geometry
        .codec_fields
        .iter()
        .filter(|f| f.buffer == geometry.row.name && f.encoding == 45);
    assert_eq!(windows.count(), 43);

    // Only the continuation row's BF16 field needs a contiguous inverse shuffle.
    let plans = flare_selene::shared::codec_layout::plans(&geometry).unwrap();
    let scratch = plans.map(|plan| {
        let gpu = flare_selene::shared::gpu_codec::GpuPlan::from_plan(&plan).unwrap();
        (gpu.original_bytes(), gpu.cpu_transform_scratch_bytes())
    });
    assert_eq!(scratch, [(135_168, 0), (3_047_424, 10_240)]);
}

#[test]
fn exported_qwen38_tp1_qualifies() {
    qualifies("qwen38-tp1", 39, 212);
}

#[test]
fn exported_qwen38_tp2_qualifies() {
    qualifies("qwen38-tp2", 39, 212);
}

#[test]
fn fields_are_relative_to_the_view_and_must_fit_one_unit() {
    let (mut core, cache) = load("glm53-tp4-mtp5");
    let mut layout = cache.codec_layout.unwrap();
    layout
        .fields
        .retain(|field| field.buffer == "cache.11.index");
    let buffer = core
        .execution
        .as_mut()
        .unwrap()
        .buffers
        .iter_mut()
        .find(|b| b.name == "cache.11.index")
        .unwrap();
    buffer.reference.as_mut().unwrap().offset = 16;
    buffer.nbytes = 32;
    layout.fields[0].offset = 8;
    layout.fields[0].length = 24;
    let fields = codec_fields(&core, &layout).unwrap();
    assert_eq!(
        (fields[0].buffer.as_str(), fields[0].offset),
        ("kv-11-index", 24)
    );
    layout.fields[0].length = 25;
    assert!(codec_fields(&core, &layout).is_none());
    let buffer = core
        .execution
        .as_mut()
        .unwrap()
        .buffers
        .iter_mut()
        .find(|b| b.name == "cache.11.index")
        .unwrap();
    buffer.nbytes = 8448;
    buffer.reference.as_mut().unwrap().offset = 8440;
    assert!(codec_fields(&core, &layout).is_none());
    layout.fields[0].offset = u64::MAX;
    assert!(codec_fields(&core, &layout).is_none());
}

fn union_excluded_pages(aliases: &[std::ops::Range<u32>]) -> u64 {
    let mut ranges: Vec<_> = aliases
        .iter()
        .filter(|r| !r.is_empty())
        .map(|r| (r.start, r.end))
        .collect();
    if ranges.is_empty() {
        return 0;
    }
    ranges.sort_unstable();
    let mut total = 0u64;
    let (mut start, mut end) = ranges[0];
    for (a, b) in ranges.into_iter().skip(1) {
        if a <= end {
            end = end.max(b);
        } else {
            total += u64::from(end - start);
            start = a;
            end = b;
        }
    }
    total + u64::from(end - start)
}

#[test]
fn exported_fixture_geometries_preserve_bounds_and_recover_vram_without_widening_spans() {
    use super::super::cache_memory::{
        Layout, RM_HANDLE_RANGE, eligible_planes, plan_mapping_handles, union_aliases,
    };
    use super::{PageLimit, capacities};

    let sorted_spans = |aliases: &[std::ops::Range<u32>]| {
        let mut spans: Vec<u32> = aliases
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| r.end - r.start)
            .collect();
        spans.sort_unstable();
        spans
    };

    // (fixture, ranks, pages, active, alignment, eligible_planes, cached_slots,
    //  max_span, median_span, post_plan_max_span)
    let cases = [
        ("deepseek41", 4, 156_956, 64, 2 << 20, 4, 4_753, 172, 115, 172),
        ("deepseek41", 4, 156_956, 64, 64 << 10, 8, 5_874, 46, 34, 129),
        ("glm53-tp4-mtp5", 4, 24_746, 64, 2 << 20, 12, 960, 48, 47, 48),
        ("glm53-tp4-mtp5", 4, 24_746, 64, 64 << 10, 24, 1_020, 33, 28, 180),
        ("qwen38-tp1", 1, 9_056, 8, 2 << 20, 26, 63, 256, 192, 256),
        ("qwen38-tp1", 1, 9_056, 8, 64 << 10, 39, 67, 160, 144, 160),
        ("qwen38-tp2", 2, 18_112, 8, 2 << 20, 26, 126, 384, 256, 384),
        ("qwen38-tp2", 2, 18_112, 8, 64 << 10, 39, 141, 152, 144, 152),
    ];

    for (
        name,
        ranks,
        pages_limit,
        active,
        alignment,
        expected_eligible,
        expected_slots,
        max_allowed_span,
        max_allowed_median,
        max_allowed_post_span,
    ) in cases
    {
        let load_configured = || {
            let (mut core, cache) = load(name);
            for alloc in &mut core.allocations {
                if let Some(sizing) = alloc.sizing.as_mut() {
                    alloc.alignment = alignment as usize;
                    sizing.maximum = if sizing.capacity == 0 {
                        1_000_000
                    } else {
                        pages_limit
                    };
                }
            }
            (core, cache)
        };
        let (core, cache) = load_configured();
        let cores: Vec<_> = (0..ranks).map(|_| load_configured().0).collect();
        let available = vec![1u64 << 50; ranks];
        let (rows, pages, cached) = capacities(
            &cores,
            &available,
            active,
            1,
            cache.page_tokens as u64,
            Some(PageLimit {
                minimum: 1,
                maximum: pages_limit,
            }),
            |_, _| Some(0),
        )
        .unwrap();
        let execution = active + 1;
        assert_eq!(pages, pages_limit, "{name} @ {alignment}");
        assert_eq!(rows, execution + cached);
        assert_eq!(cached, expected_slots, "{name} @ {alignment} slots");

        let geometry = cache_geometry(
            &core,
            cache.page_tokens as u64,
            rows,
            pages,
            cache.codec_layout.as_ref(),
        )
        .unwrap();
        let eligible_count = eligible_planes(&geometry, alignment)
            .into_iter()
            .filter(|&e| e)
            .count();
        assert_eq!(
            eligible_count, expected_eligible,
            "{name} @ {alignment} eligible planes"
        );

        let alignments = vec![alignment; geometry.planes.len()];
        let layout = Layout::new(&geometry, execution, &alignments, alignment).unwrap();
        layout.verify_physical_invariants(&geometry, execution);
        assert_eq!(layout.aliases.len() as u64, cached);

        let spans = sorted_spans(&layout.aliases);
        let max_span = *spans.last().unwrap();
        let median_span = spans[spans.len() / 2];
        assert!(
            max_span <= max_allowed_span,
            "{name} @ {alignment}: max_span {max_span} > {max_allowed_span}"
        );
        assert!(
            median_span <= max_allowed_median,
            "{name} @ {alignment}: median_span {median_span} > {max_allowed_median}"
        );

        // Verify post-handle-planning TP rank-union conflict bounds under the Linux RM limit.
        let plane_readers = vec![ranks as u64; geometry.planes.len()];
        let per_rank = layout.handle_charge(1, &plane_readers).unwrap();
        let total_before = ranks as u64 * per_rank;
        let geos = vec![geometry.clone(); ranks];
        let mut rank_layouts = vec![layout.clone(); ranks];
        let counts = vec![(1u64, plane_readers, per_rank); ranks];
        let total_after = plan_mapping_handles(
            &geos,
            &mut rank_layouts,
            execution,
            total_before,
            counts,
            RM_HANDLE_RANGE,
        )
        .unwrap();
        assert!(
            total_after < RM_HANDLE_RANGE,
            "{name} @ {alignment} post-plan handles {total_after} >= {RM_HANDLE_RANGE}"
        );
        for (geo, rank_layout) in geos.iter().zip(&rank_layouts) {
            rank_layout.verify_physical_invariants(geo, execution);
        }
        let union = union_aliases(&rank_layouts, cached as usize);
        let post_spans = sorted_spans(&union);
        let post_max_span = *post_spans.last().unwrap();
        assert!(
            post_max_span <= max_allowed_post_span,
            "{name} @ {alignment}: post-plan rank-union max_span {post_max_span} > {max_allowed_post_span}"
        );

        if name == "deepseek41" && alignment == (2 << 20) {
            // At 1,592 occupied snapshot rows, midpoint-aligned 4-plane aliasing keeps
            // total excluded KV pages at or below 53,000.
            let excluded_1592 = union_excluded_pages(&union[..1_592]);
            assert!(
                excluded_1592 <= 53_000,
                "deepseek41 1,592-row exclusion {excluded_1592} exceeded 53,000 pages"
            );
            let max_adj_pair = union
                .windows(2)
                .map(union_excluded_pages)
                .max()
                .unwrap();
            assert!(
                max_adj_pair <= 229,
                "deepseek41 max adjacent pair union {max_adj_pair} exceeded 229"
            );
            assert!(
                total_before < RM_HANDLE_RANGE,
                "deepseek41 TP4 2 MiB handles {total_before} >= {RM_HANDLE_RANGE}"
            );
        }
        if name == "deepseek41" && alignment == (64 << 10) {
            let max_adj_pair = union
                .windows(2)
                .map(union_excluded_pages)
                .max()
                .unwrap();
            assert!(
                max_adj_pair <= 129,
                "deepseek41 64 KiB post-plan max adjacent pair union {max_adj_pair} > 129"
            );
            let worst_two = u64::from(post_spans[post_spans.len() - 1])
                + u64::from(post_spans[post_spans.len() - 2]);
            assert!(
                worst_two <= 258,
                "deepseek41 64 KiB post-plan worst two-row union {worst_two} > 258"
            );
        }
    }
}
