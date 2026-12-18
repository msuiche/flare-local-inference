/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable terminal prefix metadata with explicit GPU readiness and retirement.

mod hash;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::ControlFlow;

use crate::Result;
pub use flare_selene::{CheckpointId, PageId};
pub use hash::{ConditioningEvent, PrefixHistory, PrefixKey, HASH_BLOCK_TOKENS};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Completion on one ordered timeline covering every relevant GPU stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Fence(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionRole {
    #[default]
    Endpoint,
    Message,
    Anchor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RetentionRank {
    pub use_epoch: u64,
    pub role: RetentionRole,
    pub consumed_tokens: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateSnapshot {
    pub id: SnapshotId,
    pub consumed_tokens: u64,
}

#[derive(Clone, Debug)]
pub struct Publication {
    pub parent: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub tail_pages: Vec<PageId>,
    pub snapshot: StateSnapshot,
    pub ready_after: Fence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishResult {
    Created { id: CheckpointId, ready: bool },
    Existing { id: CheckpointId, ready: bool },
}

impl PublishResult {
    pub fn id(self) -> CheckpointId {
        match self {
            Self::Created { id, .. } | Self::Existing { id, .. } => id,
        }
    }
}

/// Reuse priority multiplier for cross-request reused checkpoints in GDSF
/// eviction ordering (`f = 4` for reused entries, `1` for un-reused entries).
const REUSE_PRIORITY_MULTIPLIER: u128 = 4;

/// Cold-start prefill cost fallback (8,000 tokens/s = 125,000 ns/token) used
/// when a checkpoint is published before prefill graphs have been measured.
pub(crate) const FALLBACK_NS_PER_TOKEN: u64 = 125_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointCost {
    pub prefill_ns: u64,
    pub snapshot_backing_pages: usize,
    pub host_restore_ns: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    id: CheckpointId,
    parent: Option<CheckpointId>,
    prefix: PrefixKey,
    bucket: [u8; 16],
    tail_pages: Vec<PageId>,
    snapshot: SnapshotId,
    ready_after: Fence,
    ready: bool,
    last_use: Fence,
    child_count: usize,
    only_child: Option<CheckpointId>,
    direct_pins: u64,
    pins: u64,
    accessed: u64,
    role: RetentionRole,
    preserve_boundary: bool,
    reused: bool,
    prefill_ns: u64,
    snapshot_backing_pages: usize,
    host_restore_ns: Option<u64>,
    clock_base_l: u128,
}

impl Checkpoint {
    pub fn retention_rank(&self) -> RetentionRank {
        RetentionRank {
            use_epoch: self.accessed,
            role: self.role,
            consumed_tokens: self.prefix.consumed_tokens,
        }
    }

    pub fn id(&self) -> CheckpointId {
        self.id
    }
    pub fn parent(&self) -> Option<CheckpointId> {
        self.parent
    }
    pub fn prefix(&self) -> PrefixKey {
        self.prefix
    }
    /// Digest of the aligned hash-block boundary at or below the endpoint, which
    /// keys host-store buckets.
    pub fn bucket(&self) -> [u8; 16] {
        self.bucket
    }
    pub fn tail_pages(&self) -> &[PageId] {
        &self.tail_pages
    }
    pub fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }
    pub fn ready(&self) -> bool {
        self.ready
    }

    pub fn pin_count(&self) -> u64 {
        self.pins
    }
    pub fn child_count(&self) -> usize {
        self.child_count
    }
    pub(crate) fn only_child(&self) -> Option<CheckpointId> {
        self.only_child
    }
    pub fn prefill_ns(&self) -> u64 {
        self.prefill_ns
    }
    pub fn host_restore_ns(&self) -> Option<u64> {
        self.host_restore_ns
    }
    #[cfg(test)]
    pub(crate) fn preserves_boundary(&self) -> bool {
        self.preserve_boundary
    }
    pub(crate) fn last_use_fence(&self) -> Fence {
        self.last_use
    }
    /// Highest GPU fence that wrote or read this checkpoint's pages.
    pub(crate) fn last_write_fence(&self) -> Fence {
        self.last_use.max(self.ready_after)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lookup {
    pub checkpoint: Option<CheckpointId>,
    pub consumed_tokens: u64,
    pub pages: Vec<PageId>,
    pub snapshot: Option<SnapshotId>,
}

/// Logically evicted resources, which are not yet permission to reuse storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetiredResources {
    pub checkpoint: CheckpointId,
    pub key: PrefixKey,
    /// The single child that took this checkpoint's pages when it was compacted.
    pub heir: Option<CheckpointId>,
    pub pages: Vec<PageId>,
    pub snapshot: SnapshotId,
    pub retire_after: Fence,
}

/// Storage that eviction could retire, as projected by `reclaimable_if_pinned`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reclaimable {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

/// One release reported by `PrefixCheckpointCache::walk_reclaimable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReclaimStep<'a> {
    /// A snapshot id that eviction could release.
    Snapshot(SnapshotId),
    /// KV pages that eviction could release.
    Pages(&'a [PageId]),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReclaimedResources {
    pub pages: Vec<PageId>,
    pub snapshots: Vec<SnapshotId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionUpdate {
    pub published: Vec<CheckpointId>,
    pub reusable: ReclaimedResources,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictionTarget {
    pub pages: usize,
    pub snapshots: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionReport {
    pub retired: Vec<RetiredResources>,
    pub pages_scheduled: usize,
    pub snapshots_scheduled: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheStats {
    pub published_checkpoints: usize,
    pub pending_checkpoints: usize,
    pub cached_pages: usize,
    pub pinned_cached_pages: usize,
    pub idle_cached_pages: usize,
    pub retired_pages: usize,
    pub retired_snapshots: usize,
    pub owned_pages: usize,
    pub owned_snapshots: usize,
}

/// CPU cache policy over externally allocated GPU storage.
///
/// A Created result transfers logical ownership of the proposal's private pages
/// and snapshot to this cache. Existing or error retains them with the caller;
/// pending writes to unused duplicate resources still require caller retirement.
/// Snapshot IDs cover the recipe's complete continuation state and saved hidden
/// vector. Page IDs cover every layer's corresponding immutable cache storage.
#[derive(Clone)]
pub struct PrefixCheckpointCache {
    identity: [u8; 32],
    page_tokens: usize,
    page_capacity: u32,
    snapshot_capacity: u32,
    nodes: BTreeMap<CheckpointId, Checkpoint>,
    prefixes: HashMap<PrefixKey, CheckpointId>,
    owned_pages: HashSet<PageId>,
    owned_snapshots: HashSet<SnapshotId>,
    retirement: Vec<RetiredResources>,
    completed: Fence,
    next_id: u64,
    clock: u64,
    /// Ready and unready checkpoints and their tail pages, kept as `nodes` changes so
    /// `stats` does not scan it. The runtime loop reads stats on every pass.
    ready_checkpoints: usize,
    unready_checkpoints: usize,
    tail_pages: usize,
    ready_tail_pages: usize,
    pinned_tail_pages: usize,
    direct_pinned_checkpoints: usize,
    /// Monotonic GDSF inflation clock (ns per freed VRAM page) advanced on leaf
    /// evictions so recomputation value and recency unify without turnover cliffs.
    inflation_l: u128,
}

impl PrefixCheckpointCache {
    pub fn new(
        identity: [u8; 32],
        page_capacity: u32,
        snapshot_capacity: u32,
        page_tokens: usize,
    ) -> Result<Self> {
        if page_tokens == 0 {
            return Err("physical cache pages require a positive token capacity".into());
        }
        Ok(Self {
            identity,
            page_tokens,
            page_capacity,
            snapshot_capacity,
            nodes: BTreeMap::new(),
            prefixes: HashMap::new(),
            owned_pages: HashSet::new(),
            owned_snapshots: HashSet::new(),
            retirement: Vec::new(),
            completed: Fence(0),
            next_id: 1,
            clock: 0,
            ready_checkpoints: 0,
            unready_checkpoints: 0,
            tail_pages: 0,
            ready_tail_pages: 0,
            pinned_tail_pages: 0,
            direct_pinned_checkpoints: 0,
            inflation_l: 0,
        })
    }

    /// Add a checkpoint entering `nodes` to the counts `stats` reports.
    fn count(&mut self, node: &Checkpoint) {
        debug_assert_eq!(node.pins, 0);
        if node.ready {
            self.ready_checkpoints += 1;
            self.ready_tail_pages += node.tail_pages.len();
        } else {
            self.unready_checkpoints += 1;
        }
        self.tail_pages += node.tail_pages.len();
    }

    /// Remove a checkpoint leaving `nodes` from the counts `stats` reports.
    fn uncount(&mut self, node: &Checkpoint) {
        debug_assert_eq!(node.direct_pins, 0);
        if node.ready {
            self.ready_checkpoints -= 1;
            self.ready_tail_pages -= node.tail_pages.len();
        } else {
            self.unready_checkpoints -= 1;
        }
        self.tail_pages -= node.tail_pages.len();
    }

    pub fn completed(&self) -> Fence {
        self.completed
    }

    pub fn checkpoint(&self, id: CheckpointId) -> Result<&Checkpoint> {
        self.nodes.get(&id).ok_or_else(|| {
            crate::Error::execution(
                crate::ExecutionError::State,
                format!("unknown or retired checkpoint {}", id.value()),
            )
        })
    }

    pub(crate) fn has_pins(&self) -> bool {
        self.direct_pinned_checkpoints != 0
    }

    pub(crate) fn single_child(&self, id: CheckpointId) -> Option<CheckpointId> {
        let node = self.nodes.get(&id)?;
        debug_assert_eq!(
            node.only_child,
            (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(id))
                    .map(|child| child.id)
                    .unwrap()
            })
        );
        node.only_child
    }

    /// The GPU-ready checkpoint published under `prefix`, if any.
    pub fn ready_by_prefix(&self, prefix: &PrefixKey) -> Option<CheckpointId> {
        let id = *self.prefixes.get(prefix)?;
        self.nodes[&id].ready.then_some(id)
    }

    /// Checkpoints from `id` up to the root, each followed by its parent.
    pub(crate) fn chain(&self, id: CheckpointId) -> Result<Vec<CheckpointId>> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next {
            let checkpoint = self.checkpoint(id)?;
            chain.push(id);
            next = checkpoint.parent;
        }
        Ok(chain)
    }

    fn history_matches(&self, history: &PrefixHistory) -> Result<()> {
        if history.identity() != self.identity {
            return Err("prefix history belongs to a different model/recipe identity".into());
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn publish(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
    ) -> Result<PublishResult> {
        self.publish_with_retention(history, proposal, RetentionRole::Endpoint, 0)
    }

    pub fn new_use_epoch(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or("cache demand epoch exhausted")?;
        Ok(self.clock)
    }

    /// Whether a checkpoint carries cross-request reuse protection weight.
    fn is_protected(&self, node: &Checkpoint) -> bool {
        node.reused
    }

    fn node_span_tokens(&self, node: &Checkpoint) -> u64 {
        let parent_tokens = node
            .parent
            .and_then(|parent| self.nodes.get(&parent))
            .map_or(0, |parent| parent.prefix.consumed_tokens);
        node.prefix.consumed_tokens.saturating_sub(parent_tokens)
    }

    fn effective_prefill_ns(&self, node: &Checkpoint) -> u64 {
        if node.prefill_ns > 0 {
            node.prefill_ns
        } else {
            self.node_span_tokens(node)
                .saturating_mul(FALLBACK_NS_PER_TOKEN)
        }
    }

    fn miss_cost_ns(&self, node: &Checkpoint, role_preserving: bool) -> u64 {
        if role_preserving {
            return 0;
        }
        let prefill = self.effective_prefill_ns(node);
        match node.host_restore_ns {
            Some(restore_ns) => prefill.min(restore_ns),
            None => prefill,
        }
    }

    fn freed_pages(node: &Checkpoint, freeable_snapshot_pages: Option<usize>) -> u64 {
        let snap = freeable_snapshot_pages.unwrap_or(node.snapshot_backing_pages);
        if node.child_count == 0 {
            node.tail_pages.len().saturating_add(snap).max(1) as u64
        } else {
            snap.max(1) as u64
        }
    }

    /// GDSF eviction priority (ns per freed VRAM page, smallest evicted first).
    pub(crate) fn gdsf_priority(
        &self,
        node: &Checkpoint,
        role_preserving: bool,
        freeable_snapshot_pages: Option<usize>,
    ) -> u128 {
        let miss = self.miss_cost_ns(node, role_preserving);
        if miss == 0 {
            return 0;
        }
        let mult = if node.reused {
            REUSE_PRIORITY_MULTIPLIER
        } else {
            1
        };
        let freed = u128::from(Self::freed_pages(node, freeable_snapshot_pages));
        let density = u128::from(miss).saturating_mul(mult) / freed;
        node.clock_base_l.saturating_add(density)
    }

    #[cfg(test)]
    pub(crate) fn eviction_key(&self, node: &Checkpoint) -> (u128, RetentionRank, CheckpointId) {
        let role_preserving = self.is_role_preserving(node);
        (
            self.gdsf_priority(node, role_preserving, None),
            node.retention_rank(),
            node.id,
        )
    }

    /// Record or clear the host-RAM restore latency for a checkpoint without
    /// advancing its recency clock.
    pub fn set_host_restore_ns(&mut self, id: CheckpointId, restore_ns: Option<u64>) {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.host_restore_ns = restore_ns;
        }
    }

    /// Clear all host-resident restore latency hints (for example, after the host
    /// store evicts or expires records so VRAM eviction never relies on stale hints).
    pub fn clear_host_restore_hints(&mut self) {
        for node in self.nodes.values_mut() {
            node.host_restore_ns = None;
        }
    }

    fn mark_reused(&mut self, id: CheckpointId) {
        let node = self.nodes.get_mut(&id).unwrap();
        node.reused = true;
    }

    /// Refresh this snapshot's demand; sharing ancestor pages does not reuse their snapshots.
    pub fn touch(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.checkpoint(id)?;
        let base_l = self.inflation_l;
        let node = self.nodes.get_mut(&id).unwrap();
        node.accessed = node.accessed.max(use_epoch);
        node.clock_base_l = node.clock_base_l.max(base_l);
        Ok(())
    }

    /// Refresh demand recency and record a cross-request prefix reuse hit.
    pub fn touch_hit(&mut self, id: CheckpointId, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        self.mark_reused(id);
        Ok(())
    }

    pub fn promote(&mut self, id: CheckpointId, role: RetentionRole, use_epoch: u64) -> Result<()> {
        self.touch(id, use_epoch)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.role = node.role.max(role);
        Ok(())
    }

    /// Marks an interior boundary checkpoint (such as a message anchor preceding
    /// an open reasoning block) so single-child compaction into a descendant is
    /// not treated as role-preserving cost-zero compaction.
    pub(crate) fn preserve_boundary(&mut self, id: CheckpointId) -> Result<()> {
        self.checkpoint(id)?;
        self.nodes.get_mut(&id).unwrap().preserve_boundary = true;
        Ok(())
    }

    pub fn publish_with_retention(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
    ) -> Result<PublishResult> {
        self.publish_with_retention_and_cost(
            history,
            proposal,
            role,
            use_epoch,
            true,
            CheckpointCost::default(),
        )
    }

    pub(crate) fn publish_with_retention_and_cost(
        &mut self,
        history: &PrefixHistory,
        proposal: &Publication,
        role: RetentionRole,
        use_epoch: u64,
        record_existing_hit: bool,
        cost: CheckpointCost,
    ) -> Result<PublishResult> {
        self.history_matches(history)?;
        let prefix = history.key_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint must be an existing nonempty prefix in the supplied history",
        )?;
        let bucket = history.bucket_at(proposal.consumed_tokens).ok_or(
            "checkpoint endpoint has no aligned hash-block boundary in the supplied history",
        )?;
        if proposal.consumed_tokens == 0
            || proposal.snapshot.consumed_tokens != proposal.consumed_tokens
        {
            return Err(
                "snapshot consumed-token length must exactly equal the checkpoint endpoint".into(),
            );
        }
        let parent_chain = match proposal.parent {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        let parent_len = if let Some(id) = proposal.parent {
            let parent = self.checkpoint(id)?;
            if !parent.ready {
                return Err("checkpoint parent is not GPU-ready".into());
            }
            if history.key_at(parent.prefix.consumed_tokens) != Some(parent.prefix) {
                return Err("checkpoint parent does not match the supplied prefix history".into());
            }
            parent.prefix.consumed_tokens
        } else {
            0
        };
        let tail_tokens = proposal
            .consumed_tokens
            .checked_sub(parent_len)
            .ok_or("checkpoint endpoint precedes its parent")?;
        if tail_tokens == 0
            || proposal.consumed_tokens / self.page_tokens as u64
                - parent_len / self.page_tokens as u64
                != proposal.tail_pages.len() as u64
        {
            return Err(
                "checkpoint must extend its parent and transfer exactly the additional complete pages"
                    .into(),
            );
        }
        let mut candidate_pages = HashSet::new();
        for page in &proposal.tail_pages {
            if page.0 >= self.page_capacity
                || self.owned_pages.contains(page)
                || !candidate_pages.insert(*page)
            {
                return Err(
                    "checkpoint tail pages are out of capacity, duplicated, or already owned"
                        .into(),
                );
            }
        }
        if proposal.snapshot.id.0 >= self.snapshot_capacity
            || self.owned_snapshots.contains(&proposal.snapshot.id)
        {
            return Err("checkpoint snapshot is out of capacity or already owned".into());
        }
        if let Some(id) = self.prefixes.get(&prefix).copied() {
            let existing = self.nodes.get_mut(&id).unwrap();
            existing.role = existing.role.max(role);
            existing.prefill_ns = existing.prefill_ns.max(cost.prefill_ns);
            if let Some(restore_ns) = cost.host_restore_ns {
                existing.host_restore_ns = Some(
                    existing
                        .host_restore_ns
                        .map_or(restore_ns, |prev| prev.min(restore_ns)),
                );
            }
            let ready = existing.ready;
            if record_existing_hit {
                self.touch_hit(id, use_epoch)?;
            } else {
                self.touch(id, use_epoch)?;
            }
            for ancestor in parent_chain {
                let node = self.nodes.get_mut(&ancestor).unwrap();
                node.last_use = node.last_use.max(proposal.ready_after);
            }
            return Ok(PublishResult::Existing { id, ready });
        }
        let inherited_reuse = proposal.parent.is_some_and(|parent_id| {
            let parent = &self.nodes[&parent_id];
            self.is_protected(parent) && parent_len.saturating_mul(2) >= tail_tokens
        });
        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or("checkpoint ID counter exhausted")?;
        let id = CheckpointId::new(self.next_id);
        let ready = proposal.ready_after <= self.completed;
        let node = Checkpoint {
            id,
            parent: proposal.parent,
            prefix,
            bucket,
            tail_pages: proposal.tail_pages.clone(),
            snapshot: proposal.snapshot.id,
            ready_after: proposal.ready_after,
            ready,
            last_use: proposal.ready_after,
            child_count: 0,
            only_child: None,
            direct_pins: 0,
            pins: 0,
            accessed: use_epoch,
            role,
            preserve_boundary: false,
            reused: inherited_reuse,
            prefill_ns: cost.prefill_ns,
            snapshot_backing_pages: cost.snapshot_backing_pages,
            host_restore_ns: cost.host_restore_ns,
            clock_base_l: self.inflation_l,
        };
        self.next_id = next_id;
        self.owned_pages.extend(candidate_pages);
        self.owned_snapshots.insert(proposal.snapshot.id);
        if let Some(parent) = proposal.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            parent_node.child_count += 1;
            parent_node.only_child = if parent_node.child_count == 1 {
                Some(id)
            } else {
                None
            };
        }
        for ancestor in parent_chain {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(proposal.ready_after);
        }
        self.prefixes.insert(prefix, id);
        self.count(&node);
        self.nodes.insert(id, node);
        Ok(PublishResult::Created { id, ready })
    }

    pub fn lookup(&self, history: &PrefixHistory) -> Result<Lookup> {
        self.history_matches(history)?;
        let selected = self
            .nodes
            .values()
            .filter(|node| {
                node.ready && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
            })
            .max_by_key(|node| node.prefix.consumed_tokens)
            .map(|node| node.id);
        match selected {
            None => Ok(Lookup::default()),
            Some(id) => {
                let node = &self.nodes[&id];
                Ok(Lookup {
                    checkpoint: Some(id),
                    consumed_tokens: node.prefix.consumed_tokens,
                    pages: self.page_chain(id)?,
                    snapshot: Some(node.snapshot),
                })
            }
        }
    }

    pub fn page_chain(&self, id: CheckpointId) -> Result<Vec<PageId>> {
        let mut pages = Vec::new();
        for ancestor in self.chain(id)?.into_iter().rev() {
            pages.extend_from_slice(&self.nodes[&ancestor].tail_pages);
        }
        Ok(pages)
    }

    pub fn pin(&mut self, id: CheckpointId) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot pin a checkpoint before GPU readiness".into());
        }
        let chain = self.chain(id)?;
        if self.nodes[&id].direct_pins == u64::MAX
            || chain.iter().any(|id| self.nodes[id].pins == u64::MAX)
        {
            return Err("checkpoint reference count exhausted".into());
        }
        let node = self.nodes.get_mut(&id).unwrap();
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints += 1;
        }
        node.direct_pins += 1;
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages += ancestor_node.tail_pages.len();
            }
            ancestor_node.pins += 1;
        }
        Ok(())
    }

    pub fn unpin(&mut self, id: CheckpointId) -> Result<()> {
        if self.checkpoint(id)?.direct_pins == 0 {
            return Err("checkpoint has no direct pin to release".into());
        }
        let chain = self.chain(id)?;
        let node = self.nodes.get_mut(&id).unwrap();
        node.direct_pins -= 1;
        if node.direct_pins == 0 {
            self.direct_pinned_checkpoints -= 1;
        }
        for ancestor in chain {
            let ancestor_node = self.nodes.get_mut(&ancestor).unwrap();
            ancestor_node.pins -= 1;
            if ancestor_node.pins == 0 {
                self.pinned_tail_pages -= ancestor_node.tail_pages.len();
            }
        }
        Ok(())
    }

    /// Record GPU reads before submission; pinning alone does not track GPU use.
    pub fn mark_used(&mut self, id: CheckpointId, through: Fence) -> Result<()> {
        if !self.checkpoint(id)?.ready {
            return Err("cannot use a checkpoint before GPU readiness".into());
        }
        for ancestor in self.chain(id)? {
            let node = self.nodes.get_mut(&ancestor).unwrap();
            node.last_use = node.last_use.max(through);
        }
        Ok(())
    }

    /// Checkpoints that demotion must skip: `exclude_leaf` and its ancestor chain, or an empty
    /// set (which does not allocate) when `exclude_leaf` is `None`.
    fn demotion_excluded(&self, exclude_leaf: Option<CheckpointId>) -> HashSet<CheckpointId> {
        exclude_leaf
            .and_then(|leaf| self.chain(leaf).ok())
            .map(|chain| chain.into_iter().collect())
            .unwrap_or_default()
    }

    /// Whether `node` is idle, unpinned, GPU-quiescent, outside `excluded`, and still holds a
    /// device-VRAM page (`page_id < device_pages`) that demotion could move to host VMM.
    fn demotion_eligible(
        &self,
        node: &Checkpoint,
        device_pages: u32,
        excluded: &HashSet<CheckpointId>,
    ) -> bool {
        node.ready
            && node.pins == 0
            && node.last_use <= self.completed
            && !excluded.contains(&node.id)
            && node.tail_pages.iter().any(|p| p.0 < device_pages)
    }

    fn demotion_subtree_state(&self) -> (HashMap<CheckpointId, u64>, HashMap<CheckpointId, bool>) {
        let mut subtree_accessed: HashMap<CheckpointId, u64> =
            HashMap::with_capacity(self.nodes.len());
        let mut subtree_protected: HashMap<CheckpointId, bool> =
            HashMap::with_capacity(self.nodes.len());
        for node in self.nodes.values().rev() {
            let acc = subtree_accessed
                .get(&node.id)
                .copied()
                .unwrap_or(0)
                .max(node.accessed);
            subtree_accessed.insert(node.id, acc);
            let prot = subtree_protected
                .get(&node.id)
                .copied()
                .unwrap_or(false)
                || self.is_protected(node);
            subtree_protected.insert(node.id, prot);
            if let Some(parent) = node.parent {
                debug_assert!(parent < node.id);
                let p_acc = subtree_accessed.entry(parent).or_insert(0);
                *p_acc = (*p_acc).max(acc);
                let p_prot = subtree_protected.entry(parent).or_insert(false);
                *p_prot |= prot;
            }
        }
        (subtree_accessed, subtree_protected)
    }

    fn demotion_key(
        node: &Checkpoint,
        subtree_accessed: &HashMap<CheckpointId, u64>,
        subtree_protected: &HashMap<CheckpointId, bool>,
    ) -> (bool, u64, bool, RetentionRole, CheckpointId) {
        (
            subtree_protected.get(&node.id).copied().unwrap_or(false),
            subtree_accessed.get(&node.id).copied().unwrap_or(node.accessed),
            node.child_count > 0,
            node.role,
            node.id,
        )
    }

    /// Returns all idle, unpinned, GPU-quiescent checkpoints that still hold at least one
    /// device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its ancestor
    /// chain when specified, ordered from lowest to highest demotion priority.
    ///
    /// Descendant reuse protection and access recency propagate upward in one pass so shared
    /// system-prompt roots reflect active child sessions and every descendant demotes before its
    /// own ancestor (tie-breaking equal `subtree_accessed` via `child_count > 0`). Within each
    /// protection tier, access recency precedes `child_count > 0` and `RetentionRole`, so hot
    /// session leaves are not demoted ahead of cold sessions' interior checkpoints.
    ///
    /// Without an eligible checkpoint it returns before building the subtree state, so a
    /// caller polling under device pressure with every device checkpoint pinned or in use
    /// allocates nothing.
    pub fn demotable_device_checkpoints_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Vec<CheckpointId> {
        let excluded = self.demotion_excluded(exclude_leaf);
        let eligible: Vec<&Checkpoint> = self
            .nodes
            .values()
            .filter(|node| self.demotion_eligible(node, device_pages, &excluded))
            .collect();
        if eligible.is_empty() {
            return Vec::new();
        }
        let (subtree_accessed, subtree_protected) = self.demotion_subtree_state();
        let mut candidates: Vec<_> = eligible
            .into_iter()
            .map(|node| {
                (
                    Self::demotion_key(node, &subtree_accessed, &subtree_protected),
                    node.id,
                )
            })
            .collect();
        candidates.sort_unstable_by_key(|&(key, _)| key);
        candidates.into_iter().map(|(_, id)| id).collect()
    }

    /// Selects the lowest-priority idle, unpinned, GPU-quiescent checkpoint that still holds at
    /// least one device-VRAM page (`page_id < device_pages`), excluding `exclude_leaf` and its
    /// ancestor chain when specified.
    pub fn demotable_device_checkpoint_excluding(
        &self,
        device_pages: u32,
        exclude_leaf: Option<CheckpointId>,
    ) -> Option<CheckpointId> {
        let excluded = self.demotion_excluded(exclude_leaf);
        let eligible = |node: &&Checkpoint| self.demotion_eligible(node, device_pages, &excluded);
        if !self.nodes.values().any(|node| eligible(&node)) {
            return None;
        }
        let (subtree_accessed, subtree_protected) = self.demotion_subtree_state();
        self.nodes
            .values()
            .filter(eligible)
            .min_by_key(|node| Self::demotion_key(node, &subtree_accessed, &subtree_protected))
            .map(|node| node.id)
    }

    /// Returns every idle, unpinned, GPU-quiescent checkpoint in `leaf`'s chain (including
    /// `leaf`) that still holds at least one host VMM page (`page_id >= device_pages`), ordered
    /// from the root toward `leaf`.
    ///
    /// Shallowest shared ancestors come first so that, under a limited promotion budget,
    /// concurrent turns sharing a system prompt converge onto device-resident roots.
    pub fn promotable_host_checkpoints(
        &self,
        leaf: CheckpointId,
        device_pages: u32,
    ) -> Vec<CheckpointId> {
        let Ok(mut chain) = self.chain(leaf) else {
            return Vec::new();
        };
        chain.retain(|id| {
            let node = &self.nodes[id];
            node.ready
                && node.pins == 0
                && node.last_use <= self.completed
                && node.tail_pages.iter().any(|p| p.0 >= device_pages)
        });
        chain.reverse();
        chain
    }

    /// Counts host VMM pages (`page_id >= device_pages`) held by idle, unpinned, GPU-quiescent
    /// checkpoints along `leaf`'s ancestor chain.
    pub fn promotable_host_page_count(&self, leaf: CheckpointId, device_pages: u32) -> usize {
        let Ok(chain) = self.chain(leaf) else {
            return 0;
        };
        chain
            .into_iter()
            .filter_map(|id| {
                let node = &self.nodes[&id];
                (node.ready && node.pins == 0 && node.last_use <= self.completed)
                    .then(|| node.tail_pages.iter().filter(|p| p.0 >= device_pages).count())
            })
            .sum()
    }

    /// Atomically replaces physical page IDs owned by an idle, unpinned, GPU-quiescent
    /// checkpoint after its KV planes have been copied to the destination page slots.
    pub fn remap_tail_pages(
        &mut self,
        id: CheckpointId,
        swaps: &[(PageId, PageId)],
    ) -> Result<()> {
        if swaps.is_empty() {
            return Ok(());
        }
        let node = self.checkpoint(id)?;
        if !node.ready || node.pins != 0 || node.last_use > self.completed {
            return Err("cannot remap pages of an active, pinned, or unreadied checkpoint".into());
        }
        let mut mapping = HashMap::with_capacity(swaps.len());
        let mut destinations = HashSet::with_capacity(swaps.len());
        for &(old, new) in swaps {
            if old == new || new.0 >= self.page_capacity {
                return Err("invalid page migration destination".into());
            }
            if mapping.insert(old, new).is_some() || !destinations.insert(new) {
                return Err("duplicate source or destination page in migration".into());
            }
            if !self.owned_pages.contains(&old) || self.owned_pages.contains(&new) {
                return Err("page migration violates cache ownership".into());
            }
        }
        let node = self.nodes.get_mut(&id).unwrap();
        let mut matched = 0usize;
        for page in &node.tail_pages {
            if mapping.contains_key(page) {
                matched += 1;
            }
        }
        if matched != swaps.len() {
            return Err("page migration source does not belong to target checkpoint".into());
        }
        for page in &mut node.tail_pages {
            if let Some(&new) = mapping.get(page) {
                self.owned_pages.remove(page);
                self.owned_pages.insert(new);
                *page = new;
            }
        }
        Ok(())
    }

    fn retire_leaf(&mut self, id: CheckpointId) -> RetiredResources {
        self.retire_leaf_with_only_child(id, None, None)
    }

    fn retire_leaf_with_only_child(
        &mut self,
        id: CheckpointId,
        known_only_child: Option<Option<CheckpointId>>,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        let leaf_priority = self
            .nodes
            .get(&id)
            .filter(|node| node.ready)
            .map(|node| self.gdsf_priority(node, false, freeable_snapshot_pages))
            .unwrap_or(0);
        let node = self.nodes.remove(&id).unwrap();
        self.uncount(&node);
        if node.ready && leaf_priority > 0 {
            self.inflation_l = self.inflation_l.max(leaf_priority);
        }
        self.prefixes.remove(&node.prefix);
        if let Some(parent) = node.parent {
            let new_count = {
                let parent_node = self.nodes.get_mut(&parent).unwrap();
                parent_node.child_count -= 1;
                parent_node.child_count
            };
            let only_child = if let Some(known) = known_only_child {
                known
            } else if new_count == 1 {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(parent))
                    .map(|child| child.id)
            } else {
                None
            };
            self.nodes.get_mut(&parent).unwrap().only_child = only_child;
        }
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: None,
            pages: node.tail_pages,
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    fn compact_ancestor(&mut self, id: CheckpointId) -> RetiredResources {
        self.compact_ancestor_with_freeable_snapshot_pages(id, None)
    }

    fn compact_ancestor_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> RetiredResources {
        let (compaction_priority, node_eff_prefill_ns, child_eff_prefill_ns) = {
            let node = &self.nodes[&id];
            let role_preserving = self.is_role_preserving(node);
            let prio = if node.ready {
                self.gdsf_priority(node, role_preserving, freeable_snapshot_pages)
            } else {
                0
            };
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            (
                prio,
                self.effective_prefill_ns(node),
                self.effective_prefill_ns(&self.nodes[&heir]),
            )
        };
        let node = self.nodes.remove(&id).unwrap();
        let moved_pages = node.tail_pages.len();
        let moved_prefill_ns = node.prefill_ns;
        let moved_unoffloaded_pages = moved_pages > 0 && node.host_restore_ns.is_none();
        // The ancestor leaves the counts, while its pages stay cached in its heir.
        // `uncount` intentionally leaves `pinned_tail_pages` unchanged because
        // `node.pins == child.pins`, so pinned pages transfer 1:1 into `child`.
        self.uncount(&node);
        self.tail_pages += moved_pages;
        let (heir, child_ready) = {
            let heir = node
                .only_child
                .expect("single-child ancestor must track its heir");
            let child = self.nodes.get_mut(&heir).unwrap();
            debug_assert_eq!(child.parent, Some(id));
            debug_assert_eq!(node.direct_pins, 0);
            debug_assert_eq!(node.child_count, 1);
            debug_assert_eq!(node.pins, child.pins);
            let mut pages = node.tail_pages;
            pages.append(&mut child.tail_pages);
            child.tail_pages = pages;
            child.parent = node.parent;
            if child.prefill_ns > 0 || moved_prefill_ns > 0 {
                child.prefill_ns = child_eff_prefill_ns.saturating_add(node_eff_prefill_ns);
            }
            if moved_unoffloaded_pages {
                child.host_restore_ns = None;
            }
            // Transferred pages retain outstanding reads from the removed ancestor.
            child.last_use = child.last_use.max(node.last_use).max(node.ready_after);
            (heir, child.ready)
        };
        if let Some(parent) = node.parent {
            let parent_node = self.nodes.get_mut(&parent).unwrap();
            if parent_node.only_child == Some(id) {
                parent_node.only_child = Some(heir);
            }
        }
        if child_ready {
            self.ready_tail_pages += moved_pages;
        }
        if node.ready && compaction_priority > 0 {
            self.inflation_l = self.inflation_l.max(compaction_priority);
        }
        self.prefixes.remove(&node.prefix);
        let retired = RetiredResources {
            checkpoint: id,
            key: node.prefix,
            heir: Some(heir),
            pages: Vec::new(),
            snapshot: node.snapshot,
            retire_after: node.last_use.max(node.ready_after),
        };
        self.retirement.push(retired.clone());
        retired
    }

    pub fn cancel_publication(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        let node = self.checkpoint(id)?;
        if node.ready || node.pins != 0 || node.child_count != 0 {
            return Err(
                "only an unpublished, unreferenced leaf publication can be cancelled".into(),
            );
        }
        Ok(self.retire_leaf(id))
    }

    fn eviction_candidates(&self) -> impl Iterator<Item = &Checkpoint> {
        self.nodes.values().filter(|node| {
            node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
        })
    }

    fn age_discounted_protected_cost_ns(&self, node: &Checkpoint, rank: RetentionRank) -> u64 {
        let miss = self.miss_cost_ns(node, false);
        if miss == 0 {
            return 0;
        }
        let age = rank.use_epoch.saturating_sub(node.accessed);
        miss / age.saturating_add(1)
    }

    fn is_role_preserving(&self, node: &Checkpoint) -> bool {
        !node.preserve_boundary
            && node.child_count != 0
            && (node.role == RetentionRole::Endpoint
                || node
                    .only_child
                    .and_then(|child_id| self.nodes.get(&child_id))
                    .is_some_and(|child| child.role >= node.role))
    }

    fn eligible_eviction_candidates(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_cost_budget_ns: Option<u64>,
        track_role_preserving: bool,
    ) -> impl Iterator<Item = (&Checkpoint, u64, bool)> {
        self.eviction_candidates()
            .filter(move |node| {
                below.is_none_or(|rank| {
                    (node.retention_rank(), node.id.value()) < (rank, self.next_id)
                })
            })
            .filter(move |node| !immediate || node.last_use.max(node.ready_after) <= self.completed)
            .filter_map(move |node| {
                let role_preserving = track_role_preserving && self.is_role_preserving(node);
                let cost = match (below, protected_cost_budget_ns) {
                    (Some(rank), Some(budget_ns)) => {
                        let cost_ns = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_cost_ns(node, rank)
                        };
                        if cost_ns > budget_ns {
                            return None;
                        }
                        cost_ns
                    }
                    _ => 0,
                };
                Some((node, cost, role_preserving))
            })
    }

    pub(crate) fn evictable_snapshots(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> impl Iterator<Item = SnapshotId> {
        let track_role_preserving = below.is_some() && protected_token_budget.is_some();
        self.eligible_eviction_candidates(
            below,
            immediate,
            protected_token_budget,
            track_role_preserving,
        )
        .map(|(node, _, _)| node.snapshot)
    }

    fn select_eviction_candidate<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        mut priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.eligible_eviction_candidates(below, immediate, protected_token_budget, true)
            .min_by_key(|(node, cost, role_preserving)| {
                let spends_protected_budget = protected_token_budget.is_some() && *cost > 0;
                (
                    priority(node, *role_preserving, spends_protected_budget),
                    node.retention_rank(),
                    node.id,
                )
            })
            .map(|(node, cost, _)| (node.id, cost))
    }

    pub(crate) fn eviction_candidate_with_priority<K: Ord>(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
        priority: impl FnMut(&Checkpoint, bool, bool) -> K,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(below, immediate, protected_token_budget, priority)
    }

    pub(crate) fn eviction_candidate_within_budget(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
        protected_token_budget: Option<u64>,
    ) -> Option<(CheckpointId, u64)> {
        self.select_eviction_candidate(
            below,
            immediate,
            protected_token_budget,
            |node, role_preserving, spends_protected_budget| {
                (
                    spends_protected_budget,
                    self.gdsf_priority(node, role_preserving, None),
                )
            },
        )
    }

    pub(crate) fn eviction_candidate(
        &self,
        below: Option<RetentionRank>,
        immediate: bool,
    ) -> Option<CheckpointId> {
        self.eviction_candidate_within_budget(below, immediate, None)
            .map(|(id, _)| id)
    }

    pub(crate) fn evict_checkpoint(&mut self, id: CheckpointId) -> Result<RetiredResources> {
        self.evict_checkpoint_with_freeable_snapshot_pages(id, None)
    }

    pub(crate) fn evict_checkpoint_with_freeable_snapshot_pages(
        &mut self,
        id: CheckpointId,
        freeable_snapshot_pages: Option<usize>,
    ) -> Result<RetiredResources> {
        if !self.eviction_candidates().any(|node| node.id == id) {
            return Err("checkpoint is pinned or required by cache branches".into());
        }
        Ok(if self.nodes[&id].child_count == 0 {
            self.retire_leaf_with_only_child(id, None, freeable_snapshot_pages)
        } else {
            self.compact_ancestor_with_freeable_snapshot_pages(id, freeable_snapshot_pages)
        })
    }

    /// Retire removable checkpoints ordered by GDSF priority (cost-zero
    /// role-preserving compactions first when only snapshots are needed, and
    /// page-releasing victims first when KV pages are required). Only
    /// advance_completed permits reuse of the returned storage.
    pub fn evict(&mut self, target: EvictionTarget) -> EvictionReport {
        let mut report = EvictionReport::default();
        while report.pages_scheduled < target.pages || report.snapshots_scheduled < target.snapshots
        {
            let need_pages = report.pages_scheduled < target.pages;
            let id = if need_pages {
                self.eviction_candidate_with_priority(
                    None,
                    false,
                    None,
                    |node, role_preserving, spends_protected_budget| {
                        let can_free_page = (node.child_count == 0 && !node.tail_pages.is_empty())
                            || node.snapshot_backing_pages > 0;
                        (
                            !can_free_page,
                            spends_protected_budget,
                            self.gdsf_priority(node, role_preserving, None),
                        )
                    },
                )
                .map(|(id, _)| id)
            } else {
                self.eviction_candidate(None, false)
            };
            let Some(id) = id else {
                break;
            };
            let retired = self.evict_checkpoint(id).unwrap();
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
            if target.pages != 0 && report.snapshots_scheduled >= target.snapshots {
                break;
            }
        }
        report
    }

    /// Retire every removable ready checkpoint (unpinned leaves and compactable ancestors)
    /// in O(N) bottom-up worklist order without disturbing pinned entries or bypassing GPU
    /// read retirement fences.
    pub fn evict_all_unpinned(&mut self) -> EvictionReport {
        let mut report = EvictionReport::default();
        if self.nodes.is_empty() {
            return report;
        }
        let mut children: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
        let mut worklist: Vec<CheckpointId> = Vec::new();
        for node in self.nodes.values() {
            if let Some(parent) = node.parent {
                children.entry(parent).or_default().push(node.id);
            }
            if node.ready
                && ((node.pins == 0 && node.child_count == 0)
                    || (node.direct_pins == 0 && node.child_count == 1))
            {
                worklist.push(node.id);
            }
        }
        while let Some(id) = worklist.pop() {
            let Some((ready, pins, direct_pins, child_count, parent)) = self.nodes.get(&id).map(
                |node| {
                    (
                        node.ready,
                        node.pins,
                        node.direct_pins,
                        node.child_count,
                        node.parent,
                    )
                },
            ) else {
                continue;
            };
            if !ready {
                continue;
            }
            let retired = if pins == 0 && child_count == 0 {
                let only_child = if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(pos) = list.iter().position(|&c| c == id) {
                        list.swap_remove(pos);
                    }
                    Some(if list.len() == 1 { Some(list[0]) } else { None })
                } else {
                    None
                };
                children.remove(&id);
                let retired = self.retire_leaf_with_only_child(id, only_child, None);
                if let Some(parent_id) = parent {
                    worklist.push(parent_id);
                }
                retired
            } else if direct_pins == 0 && child_count == 1 {
                let retired = self.compact_ancestor(id);
                let heir = retired.heir.expect("compact_ancestor must report heir");
                children.remove(&id);
                if let Some(parent_id) = parent {
                    let list = children.entry(parent_id).or_default();
                    if let Some(slot) = list.iter_mut().find(|c| **c == id) {
                        *slot = heir;
                    }
                    worklist.push(parent_id);
                }
                worklist.push(heir);
                retired
            } else {
                continue;
            };
            report.pages_scheduled += retired.pages.len();
            report.snapshots_scheduled += 1;
            report.retired.push(retired);
        }
        report
    }

    /// What `evict` could retire if `pin(id)` had happened: both of its rules
    /// run to a fixpoint on the pin-adjusted counts, read-only. A node's
    /// unready children count as live; compaction reclaims a node's snapshot and
    /// moves its pages to the surviving child, which keeps them.
    pub fn reclaimable_if_pinned(&self, id: CheckpointId) -> Result<Reclaimable> {
        Ok(self.reclaimable(&self.chain(id)?))
    }

    /// What `evict` could retire with every checkpoint in `chain` additionally pinned.
    pub(crate) fn reclaimable(&self, chain: &[CheckpointId]) -> Reclaimable {
        let mut out = Reclaimable::default();
        let _ = self.walk_chain_reclaimable(chain, |step| {
            match step {
                ReclaimStep::Snapshot(id) => out.snapshots.push(id),
                ReclaimStep::Pages(pages) => out.pages.extend_from_slice(pages),
            }
            ControlFlow::Continue(())
        });
        out
    }

    /// Reports to `visit` each snapshot id and page run that `evict` could retire, with
    /// `pinned`'s chain additionally pinned when given, until `visit` breaks. Fails only for
    /// an unknown `pinned` checkpoint.
    pub(crate) fn walk_reclaimable<'a>(
        &'a self,
        pinned: Option<CheckpointId>,
        visit: impl FnMut(ReclaimStep<'a>) -> ControlFlow<()>,
    ) -> Result<ControlFlow<()>> {
        let chain = match pinned {
            Some(id) => self.chain(id)?,
            None => Vec::new(),
        };
        Ok(self.walk_chain_reclaimable(&chain, visit))
    }

    /// Runs both eviction rules to a fixpoint on the counts adjusted for `chain` being pinned,
    /// read-only, so a walk that `visit` stops early costs only the checkpoints it visited.
    ///
    /// Every parent has a smaller id than its children, so visiting checkpoints in descending
    /// id order decides each one after its whole subtree, on final live child counts, and
    /// decides it once. A checkpoint the walk compacts therefore keeps a surviving child: its
    /// pages move into a subtree the fixpoint retains, and only its snapshot is reclaimed.
    /// The only overlay is the live child count of parents that lost a child.
    fn walk_chain_reclaimable<'a>(
        &'a self,
        chain: &[CheckpointId],
        mut visit: impl FnMut(ReclaimStep<'a>) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        // `chain` runs leaf to root, so its ids descend like the walk and a cursor finds each
        // chain member without searching the whole chain per checkpoint.
        debug_assert!(chain.windows(2).all(|pair| pair[0] > pair[1]));
        let mut chain_cursor = chain.iter().peekable();
        let direct =
            |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
        let mut live: HashMap<CheckpointId, usize> = HashMap::new();
        for node in self.nodes.values().rev() {
            if !node.ready {
                continue;
            }
            while chain_cursor.next_if(|&&id| id > node.id).is_some() {}
            let in_chain = chain_cursor.next_if(|&&id| id == node.id).is_some();
            let pinned = node.pins + u64::from(in_chain);
            let children = live.get(&node.id).copied().unwrap_or(node.child_count);
            if pinned == 0 && children == 0 {
                visit(ReclaimStep::Snapshot(node.snapshot))?;
                visit(ReclaimStep::Pages(&node.tail_pages))?;
                if let Some(up) = node.parent {
                    debug_assert!(up < node.id);
                    *live.entry(up).or_insert(self.nodes[&up].child_count) -= 1;
                }
            } else if direct(node) == 0 && children == 1 {
                visit(ReclaimStep::Snapshot(node.snapshot))?;
            }
        }
        ControlFlow::Continue(())
    }

    pub(crate) fn pending_retirement(&self) -> &[RetiredResources] {
        &self.retirement
    }

    /// Publish completed snapshots and release retired IDs on an ordered fence.
    /// The caller must cover model work and asynchronous copies with this fence.
    pub fn advance_completed(&mut self, completed: Fence) -> Result<CompletionUpdate> {
        if completed < self.completed {
            return Err("completed GPU fence must not move backwards".into());
        }
        self.completed = completed;
        let mut update = CompletionUpdate::default();
        for node in self.nodes.values_mut() {
            if !node.ready && node.ready_after <= completed {
                node.ready = true;
                self.ready_tail_pages += node.tail_pages.len();
                update.published.push(node.id);
            }
        }
        self.unready_checkpoints -= update.published.len();
        self.ready_checkpoints += update.published.len();
        self.retirement.retain(|record| {
            if record.retire_after > completed {
                return true;
            }
            for page in &record.pages {
                self.owned_pages.remove(page);
            }
            self.owned_snapshots.remove(&record.snapshot);
            update.reusable.pages.extend_from_slice(&record.pages);
            update.reusable.snapshots.push(record.snapshot);
            false
        });
        Ok(update)
    }

    /// True when the cache holds zero published, pending, owned, or retiring resources.
    pub fn is_empty(&self) -> bool {
        self.ready_checkpoints == 0
            && self.unready_checkpoints == 0
            && self.owned_pages.is_empty()
            && self.owned_snapshots.is_empty()
            && self.retirement.is_empty()
    }

    pub fn stats(&self) -> CacheStats {
        // Tests check the kept counts against a full scan on every read.
        #[cfg(test)]
        assert_eq!(
            (
                self.ready_checkpoints,
                self.unready_checkpoints,
                self.tail_pages,
                self.ready_tail_pages,
                self.pinned_tail_pages,
                self.direct_pinned_checkpoints,
            ),
            (
                self.nodes.values().filter(|node| node.ready).count(),
                self.nodes.values().filter(|node| !node.ready).count(),
                self.nodes.values().map(|node| node.tail_pages.len()).sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.ready)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
                self.nodes
                    .values()
                    .filter(|node| node.pins != 0)
                    .map(|node| node.tail_pages.len())
                    .sum::<usize>(),
                self.nodes.values().filter(|node| node.direct_pins != 0).count(),
            ),
            "cache counts drifted from the checkpoints they count"
        );
        #[cfg(test)]
        for node in self.nodes.values() {
            let expected = (node.child_count == 1).then(|| {
                self.nodes
                    .values()
                    .find(|child| child.parent == Some(node.id))
                    .map(|child| child.id)
                    .expect("single-child checkpoint missing its child")
            });
            assert_eq!(
                node.only_child, expected,
                "only_child drifted for checkpoint {:?}",
                node.id
            );
        }
        debug_assert!(self.pinned_tail_pages <= self.tail_pages);
        CacheStats {
            published_checkpoints: self.ready_checkpoints,
            pending_checkpoints: self.unready_checkpoints,
            cached_pages: self.tail_pages,
            pinned_cached_pages: self.pinned_tail_pages,
            idle_cached_pages: self.tail_pages.saturating_sub(self.pinned_tail_pages),
            retired_pages: self
                .retirement
                .iter()
                .map(|record| record.pages.len())
                .sum(),
            retired_snapshots: self.retirement.len(),
            owned_pages: self.owned_pages.len(),
            owned_snapshots: self.owned_snapshots.len(),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lifecycle_tests;
