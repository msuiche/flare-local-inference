/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn history(blocks: u32, offset: u32) -> PrefixHistory {
    let mut history = PrefixHistory::new([7; 32]);
    history
        .append(
            &(0..blocks * 64)
                .map(|token| token + offset)
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
    history
}

fn cache() -> PrefixCheckpointCache {
    PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap()
}

fn proposal(
    parent: Option<CheckpointId>,
    consumed_tokens: u64,
    pages: &[u32],
    snapshot: u32,
    fence: u64,
) -> Publication {
    Publication {
        parent,
        consumed_tokens,
        tail_pages: pages.iter().copied().map(PageId).collect(),
        snapshot: StateSnapshot {
            id: SnapshotId(snapshot),
            consumed_tokens,
        },
        ready_after: Fence(fence),
    }
}

fn created(
    cache: &mut PrefixCheckpointCache,
    history: &PrefixHistory,
    proposal: &Publication,
) -> CheckpointId {
    match cache.publish(history, proposal).unwrap() {
        PublishResult::Created { id, .. } => id,
        result => panic!("expected a created checkpoint, received {result:?}"),
    }
}

fn hexadecimal(digest: [u8; 16]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn physical_page_ownership_is_independent_of_prefix_hash_blocks() {
    let history = history(9, 0);
    let mut cache = PrefixCheckpointCache::new([7; 32], 8, 8, 256).unwrap();
    assert!(PrefixCheckpointCache::new([7; 32], 8, 8, 0).is_err());
    assert!(
        cache
            .publish(&history, &proposal(None, 65, &[0], 0, 0))
            .is_err()
    );
    let system = created(&mut cache, &history, &proposal(None, 65, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(system), 256, &[0], 1, 0),
    );
    let prompt = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 300, &[], 2, 0),
    );
    let end = created(
        &mut cache,
        &history,
        &proposal(Some(prompt), 513, &[1], 3, 0),
    );
    assert_eq!(cache.page_chain(system).unwrap(), vec![]);
    assert_eq!(cache.page_chain(prompt).unwrap(), vec![PageId(0)]);
    assert_eq!(cache.page_chain(end).unwrap(), vec![PageId(0), PageId(1)]);
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.consumed_tokens, 513);
    assert_eq!(hit.pages, vec![PageId(0), PageId(1)]);
    assert_eq!(history.aligned_boundaries().len(), 9);
}

#[test]
fn hash_matches_independent_blake2b128_vectors() {
    let mut history = PrefixHistory::new([7; 32]);
    assert_eq!(
        hexadecimal(history.key_at(0).unwrap().digest),
        "6f0178338c96c0355272862173689b48"
    );
    history
        .append(
            &(0..128).collect::<Vec<_>>(),
            &[
                ConditioningEvent {
                    position: 3,
                    identity: [1; 32],
                },
                ConditioningEvent {
                    position: 64,
                    identity: [2; 32],
                },
            ],
        )
        .unwrap();
    assert_eq!(
        hexadecimal(history.key_at(64).unwrap().digest),
        "2b20a8f1daa365699d9a90bb10600d30"
    );
    assert_eq!(
        hexadecimal(history.key_at(128).unwrap().digest),
        "df75df435a8efc99d5e398479fdf2519"
    );
}

#[test]
fn core_parameter_names_fp32_bits_and_declaration_order_isolate_prefixes() {
    let tokens = (0..130).collect::<Vec<_>>();
    let build = |parameters: &[(&str, f32)]| {
        let mut history =
            PrefixHistory::with_core_parameters([7; 32], parameters.iter().copied());
        history.append(&tokens, &[]).unwrap();
        history
    };
    let baseline = build(&[]);
    let zero = build(&[("alpha", 0.), ("beta", -0.)]);
    let zero_pos = build(&[("alpha", 0.), ("beta", 0.)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_ne!(baseline.key_at(endpoint), zero.key_at(endpoint));
        assert_eq!(zero.key_at(endpoint), zero_pos.key_at(endpoint));
    }
    let first = build(&[("alpha", 0.5), ("beta", 1.)]);
    let same = build(&[("alpha", 0.5), ("beta", 1.)]);
    let other_value = build(&[("alpha", 0.25), ("beta", 1.)]);
    let other_name = build(&[("gamma", 0.5), ("beta", 1.)]);
    let other_order = build(&[("beta", 1.), ("alpha", 0.5)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_eq!(first.key_at(endpoint), same.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), baseline.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_value.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_name.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_order.key_at(endpoint));
    }
}

#[test]
fn chunking_retains_partial_tokens_and_conditioning_until_complete() {
    let mut whole = PrefixHistory::new([7; 32]);
    let events = [
        ConditioningEvent {
            position: 3,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [2; 32],
        },
    ];
    whole
        .append(&(0..128).collect::<Vec<_>>(), &events)
        .unwrap();
    let mut chunks = PrefixHistory::new([7; 32]);
    chunks
        .append(&(0..13).collect::<Vec<_>>(), &events[..1])
        .unwrap();
    assert_eq!(chunks.token_count(), 13);
    assert!(chunks.aligned_boundaries().is_empty());
    chunks
        .append(&(13..83).collect::<Vec<_>>(), &events[1..])
        .unwrap();
    assert_eq!(chunks.aligned_boundaries().len(), 1);
    assert_eq!(chunks.key_at(64), whole.key_at(64));
    assert_eq!(chunks.key_at(83), whole.key_at(83));
    chunks.append(&(83..128).collect::<Vec<_>>(), &[]).unwrap();
    assert_eq!(chunks.aligned_boundaries(), whole.aligned_boundaries());
}

#[test]
fn conditioning_and_model_identity_separate_keys_without_changing_earlier_prefixes() {
    let original = history(1, 0);
    let mut left = original.clone();
    let mut right = original.clone();
    left.append(
        &[11; 64],
        &[ConditioningEvent {
            position: 64,
            identity: [1; 32],
        }],
    )
    .unwrap();
    right
        .append(
            &[11; 64],
            &[ConditioningEvent {
                position: 64,
                identity: [2; 32],
            }],
        )
        .unwrap();
    assert_eq!(left.key_at(64), original.key_at(64));
    assert_eq!(right.key_at(64), original.key_at(64));
    assert_ne!(left.key_at(128), right.key_at(128));
    let mut cache = cache();
    let parent = created(&mut cache, &original, &proposal(None, 64, &[0], 0, 0));
    let image_checkpoint = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    assert_eq!(
        cache.lookup(&left).unwrap().checkpoint,
        Some(image_checkpoint)
    );
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(parent));
    let mut other_model = PrefixHistory::new([8; 32]);
    other_model
        .append(&(0..64).collect::<Vec<_>>(), &[])
        .unwrap();
    assert_ne!(other_model.key_at(64), original.key_at(64));
    assert!(cache.lookup(&other_model).is_err());
}

#[test]
fn conditioning_order_is_significant_and_invalid_append_is_atomic() {
    let events = [
        ConditioningEvent {
            position: 5,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 5,
            identity: [2; 32],
        },
    ];
    let mut first = PrefixHistory::new([7; 32]);
    let mut second = first.clone();
    first.append(&[1; 64], &events).unwrap();
    second.append(&[1; 64], &[events[1], events[0]]).unwrap();
    assert_ne!(first.key_at(64), second.key_at(64));
    let before = first.aligned_boundaries().to_vec();
    assert!(first.append(&[2; 64], &events).is_err());
    assert_eq!(first.token_count(), 64);
    assert_eq!(first.aligned_boundaries(), before);
    assert!(
        first
            .append(
                &[],
                &[ConditioningEvent {
                    position: 64,
                    identity: [0; 32]
                }]
            )
            .is_err()
    );
}

#[test]
fn lookup_probes_absent_boundaries_and_returns_full_prompt_hit() {
    let mut cache = cache();
    let history = history(3, 0);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    let id = created(&mut cache, &history, &proposal(None, 192, &[0, 1, 2], 0, 0));
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.checkpoint, Some(id));
    assert_eq!(hit.consumed_tokens, history.token_count());
    assert_eq!(hit.pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(hit.snapshot, Some(SnapshotId(0)));
}

#[test]
fn unaligned_suffix_is_not_part_of_checkpoint() {
    let mut cache = cache();
    let mut history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    history.append(&[100; 17], &[]).unwrap();
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 64);
    let mut invalid = proposal(None, 64, &[1], 1, 0);
    invalid.snapshot.consumed_tokens = 81;
    let error = cache.publish(&history, &invalid).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Execution(crate::ExecutionError::State(_))
    ));
    assert_eq!(
        error.to_string(),
        "snapshot consumed-token length must exactly equal the checkpoint endpoint"
    );
}

#[test]
fn snapshots_stay_invisible_until_their_completion_fence() {
    let mut cache = cache();
    let history = history(2, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 5));
    assert_eq!(cache.stats().pending_checkpoints, 1);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(cache.pin(id).is_err());
    assert!(cache.mark_used(id, Fence(6)).is_err());
    assert!(
        cache
            .publish(&history, &proposal(Some(id), 128, &[1], 1, 6))
            .is_err()
    );
    assert!(
        cache
            .advance_completed(Fence(4))
            .unwrap()
            .published
            .is_empty()
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.advance_completed(Fence(5)).unwrap().published, [id]);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    let before = cache.stats();
    assert!(cache.advance_completed(Fence(4)).is_err());
    assert_eq!(cache.completed(), Fence(5));
    assert_eq!(cache.stats(), before);
}

#[test]
fn duplicate_publication_retains_unused_resources_with_caller() {
    let mut cache = cache();
    let history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 4));
    let duplicate = proposal(None, 64, &[1], 1, 8);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: false }
    );
    assert_eq!(cache.stats().owned_pages, 1);
    assert_eq!(cache.stats().owned_snapshots, 1);
    cache.advance_completed(Fence(4)).unwrap();
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: true }
    );
    let alternate = super::tests::history(1, 900);
    created(&mut cache, &alternate, &duplicate);
    assert_eq!(cache.stats().owned_pages, 2);
}

#[test]
fn branching_pins_ancestors_and_prevents_direct_ancestor_unpin() {
    let mut cache = cache();
    let left = history(2, 0);
    let mut right = history(1, 0);
    right.append(&[999; 64], &[]).unwrap();
    let parent = created(&mut cache, &left, &proposal(None, 64, &[0], 0, 0));
    let left_id = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    let right_id = created(&mut cache, &right, &proposal(Some(parent), 128, &[2], 2, 0));
    assert_eq!(cache.page_chain(left_id).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    cache.pin(left_id).unwrap();
    cache.pin(right_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    assert!(cache.unpin(parent).is_err());
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    cache.unpin(left_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 1);
    let evicted = cache.evict(EvictionTarget {
        pages: 99,
        snapshots: 99,
    });
    assert_eq!(evicted.retired.len(), 2);
    assert_eq!(evicted.retired[0].checkpoint, left_id);
    assert_eq!(evicted.retired[1].checkpoint, parent);
    assert!(evicted.retired[1].pages.is_empty());
    assert_eq!(cache.checkpoint(right_id).unwrap().parent(), None);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(right_id));
    cache.unpin(right_id).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 2,
        snapshots: 2,
    });
    assert_eq!(
        evicted
            .retired
            .iter()
            .map(|record| record.checkpoint)
            .collect::<Vec<_>>(),
        [right_id]
    );
}

#[test]
fn ancestor_compaction_preserves_pins_page_order_and_pending_gpu_reads() {
    let mut cache = cache();
    let history = history(3, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let middle = created(&mut cache, &history, &proposal(Some(root), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history,
        &proposal(Some(middle), 192, &[2], 2, 0),
    );
    cache.pin(root).unwrap();
    cache.pin(middle).unwrap();
    cache.pin(leaf).unwrap();
    cache.mark_used(middle, Fence(20)).unwrap();
    assert!(
        cache
            .evict(EvictionTarget {
                pages: 0,
                snapshots: 1
            })
            .retired
            .is_empty()
    );
    cache.unpin(middle).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(retired.retired[0].checkpoint, middle);
    assert_eq!(retired.pages_scheduled, 0);
    assert_eq!(retired.snapshots_scheduled, 1);
    assert_eq!(cache.checkpoint(root).unwrap().child_count(), 1);
    assert_eq!(cache.checkpoint(root).unwrap().pin_count(), 2);
    assert_eq!(cache.checkpoint(leaf).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(leaf).unwrap().pin_count(), 1);
    assert_eq!(
        cache.page_chain(leaf).unwrap(),
        [PageId(0), PageId(1), PageId(2)]
    );
    assert_eq!(
        cache.lookup(&history).unwrap().snapshot,
        Some(SnapshotId(2))
    );
    assert!(
        cache
            .lookup(&super::tests::history(2, 0))
            .unwrap()
            .consumed_tokens
            == 64
    );
    assert_eq!(cache.stats().owned_pages, 3);
    let duplicate = proposal(Some(root), 192, &[3, 4], 3, 0);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing {
            id: leaf,
            ready: true
        }
    );
    assert_eq!(cache.stats().owned_pages, 3);
    assert_eq!(cache.stats().owned_snapshots, 3);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    cache.unpin(leaf).unwrap();
    cache.unpin(root).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 3,
        snapshots: 2,
    });
    assert!(
        retired
            .retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    let reclaimed = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(1), PageId(2), PageId(0)]);
    assert_eq!(
        reclaimed.snapshots,
        [SnapshotId(1), SnapshotId(2), SnapshotId(0)]
    );
    assert_eq!(cache.stats().owned_pages, 0);
    assert_eq!(cache.stats().owned_snapshots, 0);
}

#[test]
fn compacted_pending_child_retains_parent_pages_until_cancellation_completes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].checkpoint, parent);
    assert!(retired.retired[0].pages.is_empty());
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(
        cache.cancel_publication(child).unwrap().pages,
        [PageId(0), PageId(1)]
    );
    assert_eq!(
        cache.advance_completed(Fence(8)).unwrap().reusable,
        ReclaimedResources::default()
    );
    let reclaimed = cache.advance_completed(Fence(9)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(0), PageId(1)]);
    assert_eq!(reclaimed.snapshots, [SnapshotId(0), SnapshotId(1)]);
}

#[test]
fn snapshot_pressure_compacts_equal_rank_ancestors_in_endpoint_order() {
    let mut cache = cache();
    let history = history(8, 0);
    let mut parent = None;
    let mut checkpoints = Vec::new();
    for index in 0..8 {
        let id = created(
            &mut cache,
            &history,
            &proposal(parent, u64::from(index + 1) * 64, &[index], index, 0),
        );
        checkpoints.push(id);
        parent = Some(id);
    }
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 4 });
    assert_eq!(report.pages_scheduled, 0);
    assert_eq!(report.snapshots_scheduled, 4);
    assert_eq!(
        report.retired.iter().map(|r| r.checkpoint).collect::<Vec<_>>(),
        [checkpoints[0], checkpoints[1], checkpoints[2], checkpoints[3]]
    );
    for index in [4, 5, 6, 7] {
        assert!(cache.checkpoint(checkpoints[index]).is_ok());
    }
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 512);
    assert_eq!(cache.page_chain(checkpoints[7]).unwrap(), (0..8).map(PageId).collect::<Vec<_>>());
    let reclaimed = cache.advance_completed(Fence(0)).unwrap().reusable;
    assert!(reclaimed.pages.is_empty());
    assert_eq!(reclaimed.snapshots.len(), 4);
}

#[test]
fn snapshot_pressure_prefers_demand_recency_over_checkpoint_spacing() {
    let mut cache = cache();
    let history = history(5, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let sparse = created(&mut cache, &history, &proposal(Some(root), 256, &[1, 2, 3], 1, 0));
    let dense = cache.publish_with_retention(&history, &proposal(Some(sparse), 272, &[], 2, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let end = created(&mut cache, &history, &proposal(Some(dense), 288, &[], 3, 0));
    cache.promote(root, RetentionRole::Anchor, 1).unwrap();
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(report.retired[0].checkpoint, sparse);
    assert_eq!(cache.checkpoint(dense).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(end).unwrap().parent(), Some(dense));
}

#[test]
fn eviction_uses_admission_recency_and_honors_separate_snapshot_pressure() {
    let mut cache = cache();
    let first_history = history(1, 0);
    let first = created(&mut cache, &first_history, &proposal(None, 64, &[0], 0, 0));
    let second = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[1], 1, 0),
    );
    let third = created(
        &mut cache,
        &history(1, 2000),
        &proposal(None, 64, &[2], 2, 0),
    );
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(first, epoch).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, second);
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, third);
    assert_eq!(
        cache.lookup(&first_history).unwrap().checkpoint,
        Some(first)
    );
    assert_eq!(cache.stats().retired_pages, 2);
    assert_eq!(cache.stats().owned_pages, 3);
}

#[test]
fn both_eviction_targets_must_be_met() {
    let mut cache = cache();
    created(
        &mut cache,
        &history(3, 0),
        &proposal(None, 192, &[0, 1, 2], 0, 0),
    );
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 1, 0),
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 2,
    });
    assert_eq!(report.pages_scheduled, 4);
    assert_eq!(report.snapshots_scheduled, 2);
    assert_eq!(cache.stats().cached_pages, 0);
}

#[test]
fn cancelled_request_unpins_but_shared_pages_wait_for_gpu_retirement() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 0),
    );
    cache.pin(child).unwrap();
    cache.mark_used(child, Fence(20)).unwrap();
    cache.unpin(child).unwrap();
    let retired = cache
        .evict(EvictionTarget {
            pages: 2,
            snapshots: 2,
        })
        .retired;
    assert!(
        retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[0], 0, 0))
            .is_err()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[2], 0, 0))
            .is_err()
    );
    assert_eq!(cache.stats().owned_snapshots, 2);
    let reusable = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reusable.pages, [PageId(1), PageId(0)]);
    assert_eq!(reusable.snapshots, [SnapshotId(1), SnapshotId(0)]);
    assert_eq!(cache.stats().owned_pages, 0);
    assert!(
        cache
            .advance_completed(Fence(20))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
}

#[test]
fn cancelling_pending_child_protects_parent_until_snapshot_work_finishes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    assert_eq!(cache.checkpoint(parent).unwrap().child_count(), 1);
    assert_eq!(
        cache.cancel_publication(child).unwrap().retire_after,
        Fence(9)
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .pages
            .len(),
        2
    );
    assert!(cache.checkpoint(parent).is_err());
    assert!(cache.checkpoint(child).is_err());
}

#[test]
fn stale_ids_cannot_alias_reused_pages_or_snapshot_slots() {
    let mut cache = cache();
    let history = history(1, 0);
    let pending = proposal(None, 64, &[0], 0, 5);
    let stale = created(&mut cache, &history, &pending);
    cache.cancel_publication(stale).unwrap();
    assert!(cache.publish(&history, &pending).is_err());
    cache.advance_completed(Fence(5)).unwrap();
    let replacement = created(&mut cache, &history, &pending);
    assert!(replacement.value() > stale.value());
    assert!(cache.pin(stale).is_err());
    assert!(cache.unpin(stale).is_err());
    assert!(cache.mark_used(stale, Fence(10)).is_err());
    assert_eq!(
        cache.lookup(&history).unwrap().checkpoint,
        Some(replacement)
    );
}

#[test]
fn invalid_publications_leave_resources_and_ids_unchanged() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let baseline = cache.stats();
    let mut candidates = vec![
        proposal(None, 65, &[], 1, 0),
        proposal(None, 128, &[1], 1, 0),
        proposal(None, 128, &[1, 1], 1, 0),
        proposal(None, 64, &[0], 1, 0),
        proposal(None, 64, &[1], 0, 0),
        proposal(None, 64, &[32], 1, 0),
        proposal(None, 64, &[1], 32, 0),
        proposal(Some(parent), 64, &[], 1, 0),
    ];
    let mut wrong_snapshot = proposal(None, 128, &[1, 2], 1, 0);
    wrong_snapshot.snapshot.consumed_tokens = 129;
    candidates.push(wrong_snapshot);
    for invalid in candidates {
        assert!(cache.publish(&history, &invalid).is_err(), "{invalid:?}");
        assert_eq!(cache.stats(), baseline);
    }
    let valid_child = proposal(Some(parent), 128, &[1], 1, 0);
    let other_history = super::tests::history(2, 3000);
    assert!(cache.publish(&other_history, &valid_child).is_err());
    assert_eq!(cache.stats(), baseline);
    let child = created(&mut cache, &history, &valid_child);
    assert_eq!(child.value(), parent.value() + 1);
}

#[test]
fn exact_tail_keys_preserve_conditioning_order_and_append_boundaries() {
    let tokens: Vec<_> = (0..130).collect();
    let events = [
        ConditioningEvent {
            position: 2,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 63,
            identity: [2; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [3; 32],
        },
    ];
    let mut whole = PrefixHistory::new([7; 32]);
    whole.append(&tokens, &events).unwrap();
    for end in [1, 2, 3, 10, 15, 63, 64, 65, 66, 67, 127, 128, 129, 130] {
        let mut chunks = PrefixHistory::new([7; 32]);
        for start in 0..end {
            let local: Vec<_> = events
                .iter()
                .filter(|e| e.position == start as u64)
                .copied()
                .collect();
            chunks.append(&tokens[start..start + 1], &local).unwrap();
        }
        let key = chunks.key_at(end as u64).unwrap();
        assert_eq!(Some(key), whole.key_at(end as u64));
        chunks
            .append(
                &[999],
                &[ConditioningEvent {
                    position: end as u64,
                    identity: [9; 32],
                }],
            )
            .unwrap();
        assert_eq!(chunks.key_at(end as u64), Some(key));
    }
    let mut changed = events;
    changed[0].identity = [5; 32];
    let mut other = PrefixHistory::new([7; 32]);
    other.append(&tokens, &changed).unwrap();
    assert_eq!(whole.key_at(2), other.key_at(2));
    assert_ne!(whole.key_at(3), other.key_at(3));
    assert_ne!(whole.key_at(65), other.key_at(65));
}

#[test]
fn exact_zero_page_children_compact_without_losing_pages_or_read_fences() {
    let history = history(3, 0);
    let mut cache = cache();
    let first = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let second = created(&mut cache, &history, &proposal(Some(first), 63, &[], 1, 0));
    let third = created(
        &mut cache,
        &history,
        &proposal(Some(second), 65, &[4], 2, 0),
    );
    cache.pin(third).unwrap();
    cache.mark_used(third, Fence(7)).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 2,
    });
    assert_eq!(evicted.snapshots_scheduled, 2);
    assert_eq!(evicted.pages_scheduled, 0);
    assert_eq!(cache.page_chain(third).unwrap(), vec![PageId(4)]);
    assert!(cache.checkpoint(first).is_err());
    assert!(cache.checkpoint(second).is_err());
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    let retired = cache.advance_completed(Fence(7)).unwrap().reusable;
    assert_eq!(retired.snapshots.len(), 2);
    assert!(retired.pages.is_empty());
    cache.unpin(third).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(evicted.pages_scheduled, 1);
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
}

#[test]
fn exact_pending_and_duplicate_checkpoints_keep_external_tail_ownership() {
    let history = history(2, 0);
    let mut cache = cache();
    let parent = created(&mut cache, &history, &proposal(None, 63, &[], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 65, &[4], 1, 7),
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(parent));
    let duplicate = cache
        .publish(&history, &proposal(Some(parent), 65, &[5], 2, 9))
        .unwrap();
    assert_eq!(
        duplicate,
        PublishResult::Existing {
            id: child,
            ready: false
        }
    );
    assert!(!cache.owned_pages.contains(&PageId(5)));
    assert!(!cache.owned_snapshots.contains(&SnapshotId(2)));
    cache.cancel_publication(child).unwrap();
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .snapshots,
        vec![SnapshotId(0)]
    );
}

#[test]
fn bucket_digest_names_the_aligned_boundary_at_or_below_the_endpoint() {
    let mut cache = cache();
    let history = history(3, 0);
    let short = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(short), 128, &[0, 1], 1, 0),
    );
    let unaligned = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 150, &[], 2, 0),
    );
    let root = history.key_at(0).unwrap().digest;
    let block = history.key_at(128).unwrap().digest;
    assert_eq!(cache.checkpoint(short).unwrap().bucket(), root);
    assert_eq!(cache.checkpoint(aligned).unwrap().bucket(), block);
    assert_eq!(cache.checkpoint(unaligned).unwrap().bucket(), block);
    assert_eq!(history.bucket_at(150), Some(block));
    assert_ne!(root, block);
    assert_ne!(cache.checkpoint(unaligned).unwrap().prefix().digest, block);
}

#[test]
fn oldest_ancestor_compacts_under_snapshot_pressure_and_leaf_evicts_under_page_pressure() {
    let full = history(4, 0);
    let other = history(4, 9);
    // Snapshot-only pressure compacts `root` without losing `leaf` or `child`'s pages.
    let mut cache_snap = cache();
    let root = created(&mut cache_snap, &full, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache_snap, &full, &proposal(Some(root), 128, &[1], 1, 0));
    let leaf = created(&mut cache_snap, &other, &proposal(None, 64, &[2], 2, 0));
    let report = cache_snap.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, root);
    assert!(cache_snap.checkpoint(leaf).is_ok());
    assert_eq!(cache_snap.page_chain(child).unwrap(), [PageId(0), PageId(1)]);

    // Page pressure on a non-aliased cache evicts `leaf` (frees 1 page) instead of
    // compacting `root` (frees 0 pages).
    let mut cache_page = cache();
    let root = created(&mut cache_page, &full, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache_page, &full, &proposal(Some(root), 128, &[1], 1, 0));
    let leaf = created(&mut cache_page, &other, &proposal(None, 64, &[2], 2, 0));
    let report = cache_page.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, leaf);
    assert!(cache_page.checkpoint(root).is_ok());
    assert!(cache_page.checkpoint(child).is_ok());
}

#[test]
fn retirement_names_the_key_and_the_compaction_heir() {
    let full = history(3, 0);
    let mut cache = cache();
    let root = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &full, &proposal(Some(root), 128, &[1], 1, 0));
    let root_key = cache.checkpoint(root).unwrap().prefix();
    let child_key = cache.checkpoint(child).unwrap().prefix();
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, root);
    assert_eq!(report.retired[0].key, root_key);
    assert_eq!(report.retired[0].heir, Some(child));
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].key, child_key);
    assert_eq!(report.retired[0].heir, None);
    assert_eq!(cache.ready_by_prefix(&child_key), None);
}

#[test]
fn ready_by_prefix_skips_unready_checkpoints() {
    let full = history(2, 0);
    let mut cache = cache();
    let pending = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 5));
    let key = cache.checkpoint(pending).unwrap().prefix();
    assert_eq!(cache.ready_by_prefix(&key), None);
    cache.advance_completed(Fence(5)).unwrap();
    assert_eq!(cache.ready_by_prefix(&key), Some(pending));
}

fn sorted<T: Ord>(mut values: Vec<T>) -> Vec<T> {
    values.sort();
    values
}

/// Pins `id`, evicts everything, and returns what retired: the oracle for the projection.
fn evicted_after_pin(cache: &mut PrefixCheckpointCache, id: CheckpointId) -> Reclaimable {
    cache.pin(id).unwrap();
    let mut out = Reclaimable::default();
    let report = cache.evict(EvictionTarget {
        pages: usize::MAX,
        snapshots: usize::MAX,
    });
    for retired in report.retired {
        out.snapshots.push(retired.snapshot);
        out.pages.extend(retired.pages);
    }
    out
}

#[test]
fn projection_matches_eviction_for_chains_branches_and_compaction() {
    // A chain of four with a branch off the second, a second tree, and an unready leaf.
    let build = || {
        let full = history(5, 0);
        let mut branch = PrefixHistory::new([7; 32]);
        let tokens: Vec<u32> = (0..64).chain(1000..1000 + 256).collect();
        branch.append(&tokens, &[]).unwrap();
        let other = history(3, 100);
        let mut cache = cache();
        let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
        let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
        let c = created(&mut cache, &full, &proposal(Some(b), 192, &[3], 2, 0));
        let d = created(&mut cache, &full, &proposal(Some(c), 256, &[4], 3, 0));
        // Diverges after the first block, so it branches off `a`.
        let e = created(&mut cache, &branch, &proposal(Some(a), 128, &[5], 4, 0));
        let f = created(&mut cache, &other, &proposal(None, 64, &[7], 5, 0));
        let g = created(&mut cache, &other, &proposal(Some(f), 128, &[8], 6, 9));
        (cache, [a, b, c, d, e, f, g])
    };
    let (probe, ids) = build();
    for (n, id) in ids.into_iter().enumerate() {
        if !probe.checkpoint(id).unwrap().ready() {
            assert!(probe.reclaimable_if_pinned(id).is_ok());
            continue;
        }
        let (mut cache, ids) = build();
        let projected = cache.reclaimable_if_pinned(ids[n]).unwrap();
        let actual = evicted_after_pin(&mut cache, ids[n]);
        assert_eq!(
            sorted(projected.pages),
            sorted(actual.pages),
            "pages, pin {n}"
        );
        assert_eq!(
            sorted(projected.snapshots),
            sorted(actual.snapshots),
            "snapshots, pin {n}"
        );
    }
}

#[test]
fn projection_counts_running_pins_and_leaves_the_cache_untouched() {
    let full = history(3, 0);
    let mut cache = cache();
    let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
    let c = created(&mut cache, &full, &proposal(Some(b), 192, &[2], 2, 0));
    cache.pin(b).unwrap();
    // Pinning the endpoint protects its whole chain; `b` is already protected.
    let projected = cache.reclaimable_if_pinned(c).unwrap();
    assert!(projected.pages.is_empty());
    // Nothing branches and only `b` is directly pinned, so the root compacts.
    assert_eq!(sorted(projected.snapshots), [SnapshotId(0)]);
    assert_eq!(cache.checkpoint(c).unwrap().pin_count(), 0);
    assert_eq!(cache.stats().owned_pages, 3);
    assert!(cache.reclaimable_if_pinned(CheckpointId::new(99)).is_err());
}

#[test]
fn eviction_preserves_direct_pins_and_compaction_rules() {
    let mut cache = cache();
    let h = history(3, 0);
    let parent = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &h, &proposal(Some(parent), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[2], 2, 0),
    );
    cache.pin(child).unwrap();
    let target = EvictionTarget {
        pages: 0,
        snapshots: 1,
    };
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(parent, epoch).unwrap();
    assert_eq!(
        cache
            .evict(EvictionTarget {
                pages: 1,
                snapshots: 0
            })
            .retired[0]
            .checkpoint,
        leaf
    );
    cache.pin(parent).unwrap();
    assert!(cache.evict(target).retired.is_empty());
    cache.unpin(parent).unwrap();
    let compacted = cache.evict(target).retired;
    assert_eq!(compacted[0].checkpoint, parent);
    assert_eq!(compacted[0].heir, Some(child));
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    cache.unpin(child).unwrap();
    assert_eq!(cache.reclaimable(&[]).pages, [PageId(0), PageId(1)]);
}

#[test]
fn reclamation_excludes_pins_branches_and_unready_checkpoints() {
    let mut cache = cache();
    let h = history(3, 0);
    let a = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &h, &proposal(Some(a), 128, &[1], 1, 0));
    let mut fork = history(1, 0);
    fork.append(&[99; 64], &[]).unwrap();
    created(&mut cache, &fork, &proposal(Some(a), 128, &[2], 2, 0));
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 3, 1),
    );
    cache.pin(b).unwrap();
    let reclaimed = cache.reclaimable(&[]);
    assert_eq!(reclaimed.pages, [PageId(2)]);
    assert!(reclaimed.snapshots.contains(&SnapshotId(0))); // Compacting a retains its pages in b.
    cache.unpin(b).unwrap();
    let mut reclaimed = cache.reclaimable(&[]).pages;
    reclaimed.sort();
    assert_eq!(reclaimed, [PageId(0), PageId(1), PageId(2)]);
}

#[test]
fn retention_prioritizes_demand_epoch_before_role_and_promotes_duplicates() {
    let mut cache = cache();
    let a_history = history(1, 0);
    let b_history = history(1, 1000);
    let a = cache.publish_with_retention(&a_history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 1).unwrap().id();
    let b = cache.publish_with_retention(&b_history, &proposal(None, 64, &[1], 1, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let result = cache.publish_with_retention(&b_history, &proposal(None, 64, &[2], 2, 0), RetentionRole::Message, 1).unwrap();
    assert_eq!(result.id(), b);
    assert_eq!(cache.checkpoint(b).unwrap().retention_rank(), RetentionRank { use_epoch: 2, role: RetentionRole::Message, consumed_tokens: 64 });
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, a);
}

#[test]
fn lookup_is_read_only_and_touch_refreshes_only_the_selected_snapshot() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = cache
        .publish_with_retention(
            &history,
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    let child = cache
        .publish_with_retention(
            &history,
            &proposal(Some(parent), 128, &[1], 1, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.lookup(&history).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        1
    );
    cache.new_use_epoch().unwrap();
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(child, epoch).unwrap();
    assert_eq!(
        cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
        1
    );
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    cache.touch(child, 1).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    assert!(cache.touch(CheckpointId::new(999), epoch).is_err());
}

#[test]
fn duplicate_publication_and_promotion_do_not_refresh_ancestor_snapshots() {
    for page_tokens in [64, 128, 256, 2048] {
        let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, page_tokens).unwrap();
        let history = history((2 * page_tokens / 64) as u32, 0);
        let endpoint = page_tokens as u64;
        let parent = cache
            .publish_with_retention(
                &history,
                &proposal(None, endpoint, &[0], 0, 0),
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        let child = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[1], 1, 0),
                RetentionRole::Endpoint,
                2,
            )
            .unwrap()
            .id();
        let duplicate = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[2], 2, 5),
                RetentionRole::Message,
                3,
            )
            .unwrap();
        assert_eq!(duplicate.id(), child);
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        cache.promote(child, RetentionRole::Anchor, 4).unwrap();
        cache.promote(child, RetentionRole::Endpoint, 2).unwrap();
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        assert_eq!(
            cache.checkpoint(child).unwrap().retention_rank(),
            RetentionRank {
                use_epoch: 4,
                role: RetentionRole::Anchor,
                consumed_tokens: 2 * endpoint,
            }
        );
        // Recency is local to the snapshot; outstanding GPU reads still protect shared pages.
        let retired = cache.evict(EvictionTarget {
            pages: 0,
            snapshots: 1,
        });
        assert_eq!(retired.retired[0].checkpoint, parent);
        assert_eq!(retired.retired[0].retire_after, Fence(5));
        assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
        assert!(
            cache
                .advance_completed(Fence(4))
                .unwrap()
                .reusable
                .snapshots
                .is_empty()
        );
        assert_eq!(
            cache
                .advance_completed(Fence(5))
                .unwrap()
                .reusable
                .snapshots,
            [SnapshotId(0)]
        );
    }
}

#[test]
fn equal_epoch_victims_use_role_and_preserve_direct_pins() {
    let mut cache = cache();
    let history = history(3, 0);
    let anchor = cache.publish_with_retention(&history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 7).unwrap().id();
    let message = cache.publish_with_retention(&history, &proposal(Some(anchor), 128, &[1], 1, 0), RetentionRole::Message, 7).unwrap().id();
    let endpoint = cache.publish_with_retention(&history, &proposal(Some(message), 192, &[2], 2, 0), RetentionRole::Endpoint, 7).unwrap().id();
    cache.pin(endpoint).unwrap();
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, message);
    assert_eq!(cache.page_chain(endpoint).unwrap(), [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, anchor);
    assert!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired.is_empty());
}

#[test]
fn scan_resistant_eviction_prefers_unreused_scan_over_older_reused_checkpoint() {
    let mut cache = cache();
    let hot = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(hot, 2).unwrap();
    let scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[1, 2, 3, 4], 1, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    // Creator completion recency refresh must not mark an un-reused scan as protected.
    cache.touch(scan, 6).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(hot).is_ok());
}

#[test]
fn continuation_inherits_protection_while_low_reuse_boilerplate_scan_stays_probationary() {
    let mut cache = cache();
    let agent_hist = history(4, 0);
    let mut scan_hist = history(2, 0);
    scan_hist.append(&[999; 512], &[]).unwrap();

    let shared = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(shared, 2).unwrap();

    // Agent turn reuses 128 tokens and appends 128 tokens (128 * 2 >= 128) -> protected.
    let agent = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(Some(shared), 256, &[2, 3], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    // Boilerplate scan reuses 128 tokens and appends 512 tokens (128 * 2 < 512) -> probationary.
    let scan = cache
        .publish_with_retention(
            &scan_hist,
            &proposal(Some(shared), 640, &[4, 5, 6, 7, 8, 9, 10, 11], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    cache.touch(scan, 5).unwrap();

    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(agent).is_ok());
    assert!(cache.checkpoint(shared).is_ok());
}

#[test]
fn dual_turnover_aging_demotes_stale_reused_entry_after_page_and_node_turnover() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // One large scan eviction turns over pages (4 >= 3) but only 1 node (< 3 ready_checkpoints).
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();

    // Still protected against newer probationary scans until node turnover reaches ready_checkpoints.
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }

    // After 3 leaf evictions (6 pages >= 3 cached pages, and 3 nodes >= 3 cached nodes),
    // `stale` demotes to probationary and yields to newer demand while refreshed `kept` survives.
    let fresh = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 11).unwrap();
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn sticky_demotion_does_not_reprotect_after_fresh_publications() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // Three leaf evictions advance `inflation_l` to 3x single-page density so a
    // fourth fresh publication (at 3x + 1x = 4x, newer epoch) ties `stale` (0 + 4x,
    // older epoch) and causes `stale` to evict first without sticky demotion.
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }

    // Fresh checkpoints inherit the elevated `inflation_l`, so `stale` evicts first.
    let fresh1 = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    let fresh2 = cache
        .publish_with_retention(
            &history(1, 3500),
            &proposal(None, 64, &[3], 3, 0),
            RetentionRole::Endpoint,
            11,
        )
        .unwrap()
        .id();
    let fresh3 = cache
        .publish_with_retention(
            &history(1, 4000),
            &proposal(None, 64, &[4], 4, 0),
            RetentionRole::Endpoint,
            12,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 13).unwrap();

    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh1).is_ok());
    assert!(cache.checkpoint(fresh2).is_ok());
    assert!(cache.checkpoint(fresh3).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn cost_zero_compactions_do_not_advance_inflation_clock_or_demote_reused_entry() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();

    let mut chain_hist = history(1, 1000);
    let mut chain_head = cache
        .publish_with_retention(
            &chain_hist,
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();

    // Repeated snapshot-only ancestor compactions free 0 pages while turning over 2x the
    // 3-checkpoint cache (6 compactions), aging out `stale` without any page evictions.
    for step in 1..=6u32 {
        chain_hist.append(&[2000 + step; 64], &[]).unwrap();
        let next = cache
            .publish_with_retention(
                &chain_hist,
                &proposal(Some(chain_head), (step as u64 + 1) * 64, &[1 + step], 1 + step, 0),
                RetentionRole::Endpoint,
                3 + step as u64,
            )
            .unwrap()
            .id();
        let retired = cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired;
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].checkpoint, chain_head);
        assert_eq!(retired[0].heir, Some(next));
        assert!(retired[0].pages.is_empty());
        cache.advance_completed(Fence(0)).unwrap();
        chain_head = next;
    }

    assert_eq!(cache.inflation_l, 0);
    assert!(cache.is_protected(cache.checkpoint(stale).unwrap()));
    let fresh = cache
        .publish_with_retention(
            &history(1, 9000),
            &proposal(None, 64, &[20], 20, 0),
            RetentionRole::Endpoint,
            50,
        )
        .unwrap()
        .id();
    // Cost-zero interior compactions do not advance `inflation_l` or demote `stale`,
    // so the un-reused `chain_head` (older epoch than `fresh`) evicts before `stale`.
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, chain_head);
    assert!(cache.checkpoint(stale).is_ok());
    assert!(cache.checkpoint(fresh).is_ok());
}

#[test]
fn evict_all_unpinned_clears_idle_entries_and_preserves_pinned_branches() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 16, 16, 64).unwrap();
    let pinned = cache
        .publish_with_retention(
            &history(2, 100),
            &proposal(None, 128, &[1, 2], 1, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    let unpinned_parent = cache
        .publish_with_retention(
            &history(1, 200),
            &proposal(None, 64, &[3], 2, 0),
            RetentionRole::Endpoint,
            2,
        )
        .unwrap()
        .id();
    let mut child_hist = history(1, 200);
    child_hist.append(&[300; 64], &[]).unwrap();
    let unpinned_child = cache
        .publish_with_retention(
            &child_hist,
            &proposal(Some(unpinned_parent), 128, &[4], 3, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.pin(pinned).unwrap();

    let report = cache.evict_all_unpinned();
    assert_eq!(report.retired.len(), 2);
    assert_eq!(report.pages_scheduled, 2);
    assert!(cache.checkpoint(pinned).is_ok());
    assert!(cache.checkpoint(unpinned_parent).is_err());
    assert!(cache.checkpoint(unpinned_child).is_err());
    assert_eq!(cache.stats().published_checkpoints, 1);
    assert_eq!(cache.stats().cached_pages, 2);

    cache.unpin(pinned).unwrap();
    let second = cache.evict_all_unpinned();
    assert_eq!(second.retired.len(), 1);
    assert_eq!(second.pages_scheduled, 2);
    assert_eq!(cache.stats().published_checkpoints, 0);
    assert_eq!(cache.stats().cached_pages, 0);
}

#[test]
fn demotion_priority_ranks_recency_before_retention_role() {
    let mut cache = cache();
    let old_anchor = cache
        .publish_with_retention(
            &history(1, 100),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    let mid_message = cache
        .publish_with_retention(
            &history(1, 200),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Message,
            2,
        )
        .unwrap()
        .id();
    let fresh_endpoint = cache
        .publish_with_retention(
            &history(1, 300),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();

    let ranked = cache.demotable_device_checkpoints_excluding(8, None);
    assert_eq!(ranked, vec![old_anchor, mid_message, fresh_endpoint]);
    assert_eq!(
        cache.demotable_device_checkpoint_excluding(8, None),
        Some(old_anchor)
    );
}

#[test]
fn demotion_priority_keeps_hot_leaf_ahead_of_cold_session_ancestor() {
    let mut cache = cache();
    let cold_hist = history(2, 100);
    let cold_root = cache
        .publish_with_retention(
            &cold_hist,
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            10,
        )
        .unwrap()
        .id();
    let cold_leaf = cache
        .publish_with_retention(
            &cold_hist,
            &proposal(Some(cold_root), 128, &[1], 1, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    let hot_leaf = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10_000,
        )
        .unwrap()
        .id();

    // Cold leaf demotes before its own ancestor (equal subtree_accessed=10), and both demote
    // before the much hotter just-finished session leaf (accessed=10_000).
    let ranked = cache.demotable_device_checkpoints_excluding(8, None);
    assert_eq!(ranked, vec![cold_leaf, cold_root, hot_leaf]);
    assert_eq!(
        cache.demotable_device_checkpoint_excluding(8, None),
        Some(cold_leaf)
    );
}

#[test]
fn gdsf_eviction_protects_high_prefill_cost_session_until_host_offload_completes() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 16, 64).unwrap();
    // Long coding session: 4 pages, quadratic prefill cost (400 ms -> 100 ms/page).
    let long_session = cache
        .publish_with_retention_and_cost(
            &history(4, 100),
            &proposal(None, 256, &[0, 1, 2, 3], 0, 0),
            RetentionRole::Anchor,
            1,
            true,
            CheckpointCost {
                prefill_ns: 400_000_000,
                snapshot_backing_pages: 0,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    cache.touch_hit(long_session, 2).unwrap();

    // Short multi-turn subagent: 1 page, much lower prefill cost (20 ms -> 20 ms/page), newer epoch.
    let short_subagent = cache
        .publish_with_retention_and_cost(
            &history(1, 200),
            &proposal(None, 64, &[4], 1, 0),
            RetentionRole::Anchor,
            50,
            true,
            CheckpointCost {
                prefill_ns: 20_000_000,
                snapshot_backing_pages: 0,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    cache.touch_hit(short_subagent, 51).unwrap();

    // While un-offloaded, mandatory eviction must evict the cheaper short subagent first
    // despite its newer demand epoch.
    assert_eq!(cache.eviction_candidate(None, false), Some(short_subagent));

    // Once the long session is confirmed resident in host RAM (10 ms restore -> 2.5 ms/page),
    // mandatory eviction must prefer evicting the offloaded long session to free VRAM.
    cache.set_host_restore_ns(long_session, Some(10_000_000));
    assert_eq!(cache.eviction_candidate(None, false), Some(long_session));

    // Clearing host-restore hints (e.g., after host eviction/expiry) restores full prefill pricing.
    cache.clear_host_restore_hints();
    assert_eq!(cache.eviction_candidate(None, false), Some(short_subagent));
}

#[test]
fn page_only_eviction_on_non_aliased_cache_evicts_cold_leaf_before_hot_interior_boundary() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 16, 64).unwrap();
    let active_hist = history(3, 100);
    let interior_anchor = cache
        .publish_with_retention_and_cost(
            &active_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            50,
            true,
            CheckpointCost {
                prefill_ns: 200_000_000,
                snapshot_backing_pages: 0,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    let active_child = cache
        .publish_with_retention_and_cost(
            &active_hist,
            &proposal(Some(interior_anchor), 192, &[2], 1, 0),
            RetentionRole::Anchor,
            51,
            true,
            CheckpointCost {
                prefill_ns: 50_000_000,
                snapshot_backing_pages: 0,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    cache.pin(active_child).unwrap();

    let cold_leaf = cache
        .publish_with_retention_and_cost(
            &history(1, 900),
            &proposal(None, 64, &[3], 2, 0),
            RetentionRole::Endpoint,
            1,
            true,
            CheckpointCost {
                prefill_ns: 20_000_000,
                snapshot_backing_pages: 0,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();

    // Requesting pages on a non-aliased cache must evict `cold_leaf` (releases 1 KV page)
    // instead of stripping `interior_anchor` (releases 0 KV pages).
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired.len(), 1);
    assert_eq!(report.retired[0].checkpoint, cold_leaf);
    assert_eq!(report.pages_scheduled, 1);
    assert!(cache.checkpoint(interior_anchor).is_ok());
    assert!(cache.checkpoint(active_child).is_ok());
}

#[test]
fn gdsf_eviction_accounts_for_aliased_snapshot_backing_and_compaction_prefill_transfer() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 16, 64).unwrap();
    // Recurrent/hybrid geometry: each snapshot row aliases 8 KV pages.
    // Short 1-page session (linear 10 ms prefill / (1 + 8) = 1.11 ms/page).
    let short_recurrent = cache
        .publish_with_retention_and_cost(
            &history(1, 100),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            10,
            true,
            CheckpointCost {
                prefill_ns: 10_000_000,
                snapshot_backing_pages: 8,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    // Longer 8-page session with identical linear per-token prefill (80 ms / (8 + 8) = 5 ms/page).
    let long_recurrent = cache
        .publish_with_retention_and_cost(
            &history(8, 200),
            &proposal(None, 512, &[1, 2, 3, 4, 5, 6, 7, 8], 1, 0),
            RetentionRole::Anchor,
            1,
            true,
            CheckpointCost {
                prefill_ns: 80_000_000,
                snapshot_backing_pages: 8,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();

    // Even with linear prefill cost and an older epoch, amortizing the fixed snapshot row
    // over 8 pages gives `long_recurrent` higher density than `short_recurrent`.
    assert_eq!(cache.eviction_candidate(None, false), Some(short_recurrent));

    // Compacting a single-child ancestor transfers its `prefill_ns` into its sole child.
    let chain_hist = history(3, 300);
    let ancestor = cache
        .publish_with_retention_and_cost(
            &chain_hist,
            &proposal(None, 128, &[9, 10], 2, 0),
            RetentionRole::Endpoint,
            2,
            true,
            CheckpointCost {
                prefill_ns: 30_000_000,
                snapshot_backing_pages: 8,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    let child = cache
        .publish_with_retention_and_cost(
            &chain_hist,
            &proposal(Some(ancestor), 192, &[11], 3, 0),
            RetentionRole::Anchor,
            3,
            true,
            CheckpointCost {
                prefill_ns: 15_000_000,
                snapshot_backing_pages: 8,
                host_restore_ns: None,
            },
        )
        .unwrap()
        .id();
    // Cost-zero role-preserving compaction of `ancestor` runs first without advancing `inflation_l`.
    let retired = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(retired.retired[0].checkpoint, ancestor);
    assert_eq!(retired.retired[0].heir, Some(child));
    assert_eq!(cache.inflation_l, 0);
    assert_eq!(cache.checkpoint(child).unwrap().prefill_ns(), 45_000_000);
    assert!(cache.checkpoint(long_recurrent).is_ok());
}

#[test]
fn preserved_boundary_anchor_blocks_cost_zero_compaction_while_normal_anchor_compacts() {
    let rank = RetentionRank {
        use_epoch: 3,
        role: RetentionRole::Endpoint,
        consumed_tokens: 704,
    };

    let anchor_chain = |seed: u32, preserve: bool| {
        let mut c = cache();
        let hist = history(10, seed);
        let root = c
            .publish_with_retention(
                &hist,
                &proposal(None, 512, &[0, 1, 2, 3, 4, 5, 6, 7], 0, 0),
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        if preserve {
            c.preserve_boundary(root).unwrap();
        }
        let child = c
            .publish_with_retention(
                &hist,
                &proposal(Some(root), 640, &[8, 9], 1, 0),
                RetentionRole::Anchor,
                2,
            )
            .unwrap()
            .id();
        c.pin(child).unwrap();
        (c, root, child)
    };

    // Normal non-reasoning Anchor -> Anchor chain still qualifies for cost-0 compaction.
    let (mut normal, normal_root, _normal_child) = anchor_chain(0, false);
    assert!(!normal.checkpoint(normal_root).unwrap().preserves_boundary());
    assert_eq!(
        normal.eviction_candidate_within_budget(Some(rank), true, Some(64)),
        Some((normal_root, 0)),
        "normal non-reasoning Anchor -> Anchor must remain cost-0 role-preserving"
    );

    // Preserved open-reasoning boundary Anchor -> Anchor must charge age-discounted cost
    // instead of cost 0, remain evictable when aged or under mandatory pressure, and
    // receive non-zero GDSF priority rather than cost-0 compaction priority.
    let (mut preserved, pres_root, _pres_child) = anchor_chain(100, true);
    assert!(preserved.checkpoint(pres_root).unwrap().preserves_boundary());

    // Default fallback prefill cost is 512 * FALLBACK_NS_PER_TOKEN = 64_000_000 ns.
    // At epoch 3 (age = 2), age-discounted cost is 64_000_000 / (1 + 2) = 21_333_333 ns.
    let tight_budget = 64 * FALLBACK_NS_PER_TOKEN;
    let epoch3_cost = (512 * FALLBACK_NS_PER_TOKEN) / 3;
    let epoch10_cost = (512 * FALLBACK_NS_PER_TOKEN) / 10;
    assert_eq!(
        preserved.eviction_candidate_within_budget(Some(rank), true, Some(tight_budget)),
        None,
        "preserved boundary Anchor -> Anchor must not compact at cost 0 under tight budget"
    );
    assert_eq!(
        preserved.eviction_candidate_within_budget(Some(rank), true, Some(epoch3_cost)),
        Some((pres_root, epoch3_cost)),
        "preserved boundary Anchor must compact once budget covers its age-discounted cost"
    );
    // Aging to epoch 10 lowers cost to 64_000_000 / (1 + 9) = 6_400_000 <= 8_000_000 -> compacts.
    let aged_rank = RetentionRank {
        use_epoch: 10,
        ..rank
    };
    assert_eq!(
        preserved.eviction_candidate_within_budget(Some(aged_rank), true, Some(tight_budget)),
        Some((pres_root, epoch10_cost))
    );
    // Mandatory eviction (unbudgeted) still compacts cleanly.
    assert_eq!(preserved.eviction_candidate(None, false), Some(pres_root));

    // Under GDSF, a preserved boundary Anchor (non-zero GDSF priority 512) outranks a cheaper
    // same-epoch Endpoint leaf (GDSF priority 64), whereas a normal non-reasoning Anchor -> Anchor
    // has priority 0 and compacts ahead of the leaf.
    let pres_leaf = preserved
        .publish_with_retention(
            &history(1, 5000),
            &proposal(None, 64, &[10], 2, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    assert_eq!(
        preserved.eviction_candidate(None, false),
        Some(pres_leaf),
        "preserved boundary Anchor must not compact at priority 0 ahead of a cheaper Endpoint leaf"
    );
    let _normal_leaf = normal
        .publish_with_retention(
            &history(1, 5000),
            &proposal(None, 64, &[10], 2, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    assert_eq!(
        normal.eviction_candidate(None, false),
        Some(normal_root),
        "normal non-reasoning Anchor -> Anchor must still compact at priority 0 ahead of a leaf"
    );

    // Compacting a preserved boundary Anchor is non-zero-cost and advances inflation_l.
    preserved.evict_checkpoint(pres_leaf).unwrap();
    let retired = preserved.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].checkpoint, pres_root);
    assert!(
        preserved.inflation_l > 0,
        "compacting a preserved boundary Anchor must advance inflation_l"
    );
}

#[test]
fn pinned_and_idle_cached_pages_track_pins_compaction_and_eviction() {
    let mut cache = cache();
    assert_eq!(cache.stats().cached_pages, 0);
    assert_eq!(cache.stats().pinned_cached_pages, 0);
    assert_eq!(cache.stats().idle_cached_pages, 0);

    // Publish root (2 pages) -> child (3 pages) -> grandchild (1 page).
    let root = cache
        .publish(&history(2, 1), &proposal(None, 128, &[0, 1], 0, 0))
        .unwrap()
        .id();
    let child = cache
        .publish(
            &history(5, 1),
            &proposal(Some(root), 320, &[2, 3, 4], 1, 0),
        )
        .unwrap()
        .id();
    let leaf = cache
        .publish(
            &history(6, 1),
            &proposal(Some(child), 384, &[5], 2, 0),
        )
        .unwrap()
        .id();

    let st = cache.stats();
    assert_eq!(st.cached_pages, 6);
    assert_eq!(st.pinned_cached_pages, 0);
    assert_eq!(st.idle_cached_pages, 6);

    // Pinning leaf pins its entire ancestor chain (root + child + leaf = 6 pages).
    cache.pin(leaf).unwrap();
    let st = cache.stats();
    assert_eq!(st.pinned_cached_pages, 6);
    assert_eq!(st.idle_cached_pages, 0);

    // Second pin on child must not double-count root or child pages.
    cache.pin(child).unwrap();
    let st = cache.stats();
    assert_eq!(st.pinned_cached_pages, 6);
    assert_eq!(st.idle_cached_pages, 0);

    // Compacting un-directly-pinned root into child while pinned preserves pinned_cached_pages.
    let compacted = cache.evict_checkpoint(root).unwrap();
    assert!(compacted.heir == Some(child));
    assert!(compacted.pages.is_empty());
    let st = cache.stats();
    assert_eq!(st.cached_pages, 6);
    assert_eq!(st.pinned_cached_pages, 6);
    assert_eq!(st.idle_cached_pages, 0);

    // Unpinning leaf leaves child (with absorbed root = 5 pages) pinned and leaf (1 page) idle.
    cache.unpin(leaf).unwrap();
    let st = cache.stats();
    assert_eq!(st.pinned_cached_pages, 5);
    assert_eq!(st.idle_cached_pages, 1);

    // Evicting idle leaf drops idle_cached_pages back to 0 without disturbing pinned child.
    let evicted = cache.evict(EvictionTarget { pages: 1, snapshots: 0 });
    assert_eq!(evicted.pages_scheduled, 1);
    let st = cache.stats();
    assert_eq!(st.cached_pages, 5);
    assert_eq!(st.pinned_cached_pages, 5);
    assert_eq!(st.idle_cached_pages, 0);

    // Unpinning child makes all 5 remaining pages idle.
    cache.unpin(child).unwrap();
    let st = cache.stats();
    assert_eq!(st.cached_pages, 5);
    assert_eq!(st.pinned_cached_pages, 0);
    assert_eq!(st.idle_cached_pages, 5);

    // Compacting an unpinned single-child ancestor preserves pinned=0 and idle count.
    let u_root = cache
        .publish(&history(2, 500), &proposal(None, 128, &[20, 21], 4, 0))
        .unwrap()
        .id();
    let u_child = cache
        .publish(&history(3, 500), &proposal(Some(u_root), 192, &[22], 5, 0))
        .unwrap()
        .id();
    assert_eq!(cache.stats().cached_pages, 8);
    assert_eq!(cache.stats().pinned_cached_pages, 0);
    assert_eq!(cache.stats().idle_cached_pages, 8);
    let u_compacted = cache.evict_checkpoint(u_root).unwrap();
    assert_eq!(u_compacted.heir, Some(u_child));
    assert_eq!(cache.stats().cached_pages, 8);
    assert_eq!(cache.stats().pinned_cached_pages, 0);
    assert_eq!(cache.stats().idle_cached_pages, 8);
    cache.evict_checkpoint(u_child).unwrap();
    assert_eq!(cache.stats().cached_pages, 5);
    assert_eq!(cache.stats().pinned_cached_pages, 0);
    assert_eq!(cache.stats().idle_cached_pages, 5);

    // Unready unpinned checkpoint counts as idle and reverses cleanly on cancel_publication.
    let pending = cache
        .publish(&history(2, 999), &proposal(None, 128, &[10, 11], 3, 5))
        .unwrap()
        .id();
    let st = cache.stats();
    assert_eq!(st.cached_pages, 7);
    assert_eq!(st.pinned_cached_pages, 0);
    assert_eq!(st.idle_cached_pages, 7);
    cache.cancel_publication(pending).unwrap();
    let st = cache.stats();
    assert_eq!(st.cached_pages, 5);
    assert_eq!(st.pinned_cached_pages, 0);
    assert_eq!(st.idle_cached_pages, 5);
}

#[test]
fn dcp3_superpage_384_mid_superpage_resume_and_checkpoint_alignment() {
    // 384 = 6 * 64 hash blocks; mid-superpage positions pos % 384 in {128, 256} must preserve
    // exact superpage ownership without premature page publication or misaligned resume.
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, 384).unwrap();
    // 14 blocks * 64 tokens = 896 tokens (> 2 full 384-token superpages).
    let full = history(14, 0);

    // Mid-superpage positions before the first full 384-token superpage cannot own PageId(0).
    for mid_pos in [128u64, 256u64] {
        assert!(
            cache
                .publish(&full, &proposal(None, mid_pos, &[0], 0, 0))
                .is_err(),
            "position {mid_pos} (< 384) must not claim ownership of a full 384-token superpage"
        );
    }

    // Publishing mid-superpage checkpoints at 128 and 256 without full pages succeeds cleanly.
    let cp_128 = created(&mut cache, &full, &proposal(None, 128, &[], 0, 0));
    let cp_256 = created(&mut cache, &full, &proposal(Some(cp_128), 256, &[], 1, 0));
    assert_eq!(cache.page_chain(cp_128).unwrap(), vec![]);
    assert_eq!(cache.page_chain(cp_256).unwrap(), vec![]);

    // Completing the first 384-token superpage attaches PageId(0).
    let cp_384 = created(&mut cache, &full, &proposal(Some(cp_256), 384, &[0], 2, 0));
    assert_eq!(cache.page_chain(cp_384).unwrap(), vec![PageId(0)]);

    // Mid-superpage checkpoints inside superpage 1 (pos = 512 -> mod 384 = 128; pos = 640 -> mod 384 = 256)
    // must inherit [PageId(0)] without claiming PageId(1) prematurely.
    assert!(
        cache
            .publish(&full, &proposal(Some(cp_384), 512, &[1], 3, 0))
            .is_err()
    );
    assert!(
        cache
            .publish(&full, &proposal(Some(cp_384), 640, &[1], 3, 0))
            .is_err()
    );
    let cp_512 = created(&mut cache, &full, &proposal(Some(cp_384), 512, &[], 3, 0));
    let cp_640 = created(&mut cache, &full, &proposal(Some(cp_512), 640, &[], 4, 0));
    let cp_768 = created(&mut cache, &full, &proposal(Some(cp_640), 768, &[1], 5, 0));

    assert_eq!(cache.page_chain(cp_512).unwrap(), vec![PageId(0)]);
    assert_eq!(cache.page_chain(cp_640).unwrap(), vec![PageId(0)]);
    assert_eq!(cache.page_chain(cp_768).unwrap(), vec![PageId(0), PageId(1)]);

    // Verify mid-superpage prefix lookup/resume at both pos % 384 == 128 (512) and == 256 (640).
    let prefix_512 = history(8, 0); // 8 * 64 = 512 tokens
    let hit_512 = cache.lookup(&prefix_512).unwrap();
    assert_eq!(hit_512.consumed_tokens, 512);
    assert_eq!(hit_512.pages, vec![PageId(0)]);

    let prefix_640 = history(10, 0); // 10 * 64 = 640 tokens
    let hit_640 = cache.lookup(&prefix_640).unwrap();
    assert_eq!(hit_640.consumed_tokens, 640);
    assert_eq!(hit_640.pages, vec![PageId(0)]);

    let hit_full = cache.lookup(&full).unwrap();
    assert_eq!(hit_full.consumed_tokens, 768);
    assert_eq!(hit_full.pages, vec![PageId(0), PageId(1)]);
}
