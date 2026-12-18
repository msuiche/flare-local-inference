# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for tight-VRAM preparation hooks and Recipe.host_offload_bytes."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.parameters import RecipeParameters
from ignition.preparation import capture, compile_pool, core_storage, examples, execution, host_memory, runtime_core
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS,
    RecordedExportGraph,
)
from ignition.preparation.tuning import RecordedPreparationSession


def test_recipe_host_offload_bytes_subtracts_per_rank_and_validates():
    ckpt = Checkpoint(
        alias="test-model",
        repository="org/test-model",
        revision="a" * 40,
        architecture="TestForCausalLM",
        stored_bytes=300 << 30,
        device_bytes=240 << 30,
        draft_bytes=0,
    )
    ranks = {3: RankCosts(1024, 1024, 1 << 30), 4: RankCosts(1024, 1024, 1 << 30)}
    recipe = Recipe(
        name="test_offload",
        served_model_name="Test-Model",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(ckpt,),
        context=4096,
        page_tokens=128,
        parameters=RecipeParameters(),
        ranks=ranks,
        host_offload_bytes=lambda world: (4 << 30) if world == 3 else 0,
    )
    assert recipe.base_weights_bytes(ckpt, 3, None) == (80 << 30) - (4 << 30)
    assert recipe.base_weights_bytes(ckpt, 4, None) == (60 << 30)

    # Clamps at 0 when host_offload_bytes exceeds per-rank device bytes.
    clamped = Recipe(
        name="clamped",
        served_model_name="Test-Model",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(ckpt,),
        context=4096,
        page_tokens=128,
        parameters=RecipeParameters(),
        ranks=ranks,
        host_offload_bytes=lambda world: 100 << 30,
    )
    assert clamped.base_weights_bytes(ckpt, 3, None) == 0

    with pytest.raises(TypeError, match="callable"):
        Recipe(
            name="bad_cb",
            served_model_name="Test-Model",
            prepare=lambda *a, **kw: None,
            usage=lambda *a, **kw: (),
            checkpoints=(ckpt,),
            context=4096,
            page_tokens=128,
            parameters=RecipeParameters(),
            ranks=ranks,
            host_offload_bytes=123,  # type: ignore[arg-type]
        )

    for bad_value in (-1, True):
        bad_return = Recipe(
            name="bad_ret",
            served_model_name="Test-Model",
            prepare=lambda *a, **kw: None,
            usage=lambda *a, **kw: (),
            checkpoints=(ckpt,),
            context=4096,
            page_tokens=128,
            parameters=RecipeParameters(),
            ranks=ranks,
            host_offload_bytes=lambda world, v=bad_value: v,
        )
        with pytest.raises(ValueError, match="nonnegative int"):
            bad_return.base_weights_bytes(ckpt, 3, None)


def test_scratch_pool_retire_discard_unbacked_inactive_live_and_stale_va(monkeypatch):
    synced: list[object] = []
    emptied: list[bool] = []
    materialized: list[bool] = []

    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    def _make_pool(block_state: str, *, unbacked=None, storage_error=None):
        pool = object.__new__(core_storage.ScratchPool)
        pool.storage = SimpleNamespace(
            device=torch.device("cpu"),
            gpudirect=False,
            cuda=None,
            mappings={},
            error=storage_error,
        )
        pool.pool = object()
        pool.pool_id = (1, 1)
        pool.unbacked = list([(0x1000, 4096)] if unbacked is None else unbacked)
        pool.materialize = lambda: (materialized.append(True), pool.unbacked.clear())
        monkeypatch.setattr(
            core_storage,
            "_pool_memory_snapshot",
            lambda device, pool_id: [{"address": 0x1000, "blocks": [{"state": block_state, "size": 4096}]}],
        )
        return pool

    # Retiring a backed pool works cleanly without touching unbacked paths.
    p_backed = _make_pool("inactive", unbacked=[])
    p_backed.retire()
    assert p_backed.pool is None

    # Default discard_unbacked=False refuses to retire unbacked pool.
    p_refuse = _make_pool("inactive")
    with pytest.raises(RuntimeError, match="materialize"):
        p_refuse.retire()

    # discard_unbacked=True with all blocks inactive skips materialize() and synchronizes.
    p_inactive = _make_pool("inactive")
    p_inactive.retire(discard_unbacked=True)
    assert p_inactive.unbacked == []
    assert p_inactive.pool is None
    assert materialized == []
    assert len(synced) == 1

    # discard_unbacked=True flushes inactive segments via empty_cache() BEFORE checking live_bytes / materialize().
    order: list[str] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: order.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
    p_mixed = object.__new__(core_storage.ScratchPool)
    p_mixed.storage = SimpleNamespace(
        device=torch.device("cpu"),
        gpudirect=False,
        cuda=None,
        mappings={},
        error=None,
    )
    p_mixed.pool = object()
    p_mixed.pool_id = (1, 3)
    p_mixed.unbacked = [(0x1000, 4096), (0x2000, 8192)]
    p_mixed.materialize = lambda: (order.append("materialize"), p_mixed.unbacked.clear())
    monkeypatch.setattr(
        core_storage,
        "_pool_memory_snapshot",
        lambda device, pool_id: (
            order.append("snapshot"),
            [{"address": 0x2000, "blocks": [{"state": "active_allocated", "size": 8192}]}],
        )[1],
    )
    p_mixed.retire(discard_unbacked=True)
    assert order == ["sync", "empty_cache", "snapshot", "materialize", "empty_cache"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: synced.append(dev))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))

    # discard_unbacked=True propagates sticky CoreStorage error after empty_cache().
    p_err = _make_pool("inactive", storage_error=RuntimeError("sticky unmap error"))
    with pytest.raises(RuntimeError, match="sticky unmap error"):
        p_err.retire(discard_unbacked=True)

    # discard_unbacked=True with any live block falls back to materialize().
    p_live = _make_pool("active_allocated")
    p_live.retire(discard_unbacked=True)
    assert p_live.unbacked == []
    assert p_live.pool is None
    assert materialized == [True]

    # materialize() reconciles against owned pool segments and storage.mappings so stale VAs are skipped.
    remapped_addrs: list[tuple[int, int, bool]] = []
    monkeypatch.setattr(
        core_storage,
        "DeviceRegion",
        lambda cuda, addr, size, dev, *, gpudirect=False: remapped_addrs.append((addr, size, gpudirect)),
    )
    p_reconcile = object.__new__(core_storage.ScratchPool)
    p_reconcile.storage = SimpleNamespace(
        device=torch.device("cpu"),
        gpudirect=True,
        cuda=object(),
        mappings={0x2000: SimpleNamespace(nbytes=8192)},
        error=None,
    )
    p_reconcile.pool = object()
    p_reconcile.pool_id = (1, 2)
    p_reconcile.unbacked = [(0x1000, 4096), (0x2000, 8192)]
    monkeypatch.setattr(
        core_storage,
        "_pool_memory_snapshot",
        lambda device, pool_id: [{"address": 0x2000, "blocks": [{"state": "active_allocated", "size": 8192}]}],
    )
    p_reconcile.materialize()
    assert remapped_addrs == [(0x2000, 8192, True)]
    assert p_reconcile.unbacked == []


def test_declaration_pool_explicit_flush_and_retire():
    events: list[str] = []

    class _FakePool:
        def __init__(self, idx: int):
            self.idx = idx
            self.unbacked: list[tuple[int, int]] = []

        def __enter__(self):
            events.append(f"enter:{self.idx}")
            return self

        def __exit__(self, *exc):
            events.append(f"exit:{self.idx}")

        def release_backing(self):
            events.append(f"release:{self.idx}")
            self.unbacked.append((self.idx, 128))

        def retire(self, *, discard_unbacked=False):
            events.append(f"retire:{self.idx}:{discard_unbacked}")
            self.unbacked.clear()

    ex: dict = {}
    with pytest.raises(TypeError, match="strings"):
        examples.set_declaration_pool(ex, _FakePool(0), exclude_prefixes=(123,))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bare string"):
        examples.set_declaration_pool(ex, _FakePool(0), exclude_prefixes="keep.")

    p0 = _FakePool(0)
    p1 = _FakePool(1)
    examples.set_declaration_pool(ex, p0, exclude_prefixes=("keep.",))
    t1 = examples.declaration_tensor(ex, "a.buf", (25,), torch.float32, "cpu")
    t_keep = examples.declaration_tensor(ex, "keep.buf", (10,), torch.float32, "cpu")
    assert t1.shape == (25,)
    assert "enter:0" in events

    # Explicit phase-boundary flush releases p0 and installs p1 while keeping excluded tensors intact.
    flushed = examples.flush_declaration_pool(ex, next_pool=p1)
    assert flushed is p0
    assert "release:0" in events
    t2 = examples.declaration_tensor(ex, "b.buf", (25,), torch.float32, "cpu")
    assert t2.shape == (25,)
    assert "enter:1" in events

    # Excluded key returns the exact same storage; evicted key allocates fresh in p1.
    t_keep_again = examples.declaration_tensor(ex, "keep.buf", (10,), torch.float32, "cpu")
    assert t_keep_again.data_ptr() == t_keep.data_ptr()
    t1_again = examples.declaration_tensor(ex, "a.buf", (25,), torch.float32, "cpu")
    assert t1_again.data_ptr() != t1.data_ptr()

    # retire_declaration_pools retires both p0 (previously flushed) and active p1 cleanly.
    examples.retire_declaration_pools(ex)
    assert "retire:0:True" in events
    assert "retire:1:True" in events


def test_declaration_pool_rebind_clear_unpooled_realloc_and_error_recovery():
    events: list[str] = []

    class _FakePool:
        def __init__(self, idx: int, *, fail_once: bool = False):
            self.idx = idx
            self.unbacked: list[tuple[int, int]] = []
            self.fail_once = fail_once

        def __enter__(self):
            events.append(f"enter:{self.idx}")
            return self

        def __exit__(self, *exc):
            events.append(f"exit:{self.idx}")

        def release_backing(self):
            events.append(f"release:{self.idx}")
            self.unbacked.append((self.idx, 64))

        def retire(self, *, discard_unbacked=False):
            events.append(f"retire:{self.idx}:{discard_unbacked}")
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError(f"retire failed on pool {self.idx}")
            self.unbacked.clear()

    # 1. Rebinding the same pool preserves prior pool_keys so flush still evicts earlier tensors.
    ex: dict = {}
    p0 = _FakePool(0)
    examples.set_declaration_pool(ex, p0, exclude_prefixes=("keep.",))
    t0 = examples.declaration_tensor(ex, "a.buf", (8,), torch.float32, "cpu")
    examples.set_declaration_pool(ex, p0, exclude_prefixes=("keep.", "other."))
    examples.flush_declaration_pool(ex)
    t0_after = examples.declaration_tensor(ex, "a.buf", (8,), torch.float32, "cpu")
    assert t0_after.data_ptr() != t0.data_ptr()

    # 2. Switching to a different pool or clearing with pool=None retains prior pools for retirement,
    #    and an unpooled reallocation clears the pooled storage_key tracking.
    p1 = _FakePool(1)
    examples.set_declaration_pool(ex, p1)
    t1 = examples.declaration_tensor(ex, "grow.buf", (8,), torch.float32, "cpu")
    examples.set_declaration_pool(ex, None)
    # Reallocating grow.buf larger while unpooled replaces storage_key outside any pool.
    t_unpooled = examples.declaration_tensor(ex, "grow.buf", (16,), torch.float32, "cpu")
    assert t_unpooled.data_ptr() != t1.data_ptr()
    examples.retire_declaration_pools(ex)
    assert "retire:0:True" in events
    assert "retire:1:True" in events
    # Unpooled growth tensor must survive pool retirement; older smaller pooled view is evicted.
    assert examples.declaration_tensor(ex, "grow.buf", (16,), torch.float32, "cpu").data_ptr() == t_unpooled.data_ptr()

    # 3. retire_declaration_pools attempts all pools even when an earlier pool fails, preserves
    #    only failed pools for retry, and attaches secondary errors via add_note.
    ex2: dict = {}
    pf0 = _FakePool(10, fail_once=True)
    pok = _FakePool(11, fail_once=False)
    pf2 = _FakePool(12, fail_once=True)
    examples.set_declaration_pool(ex2, pf0)
    examples.flush_declaration_pool(ex2, next_pool=pok)
    examples.flush_declaration_pool(ex2, next_pool=pf2)
    with pytest.raises(RuntimeError, match="retire failed on pool 10") as exc_info:
        examples.retire_declaration_pools(ex2)
    assert any("pool 12" in note for note in getattr(exc_info.value, "__notes__", ()))
    assert "retire:11:True" in events
    assert examples._POOL_STATE in ex2
    assert ex2[examples._POOL_STATE].retired_pools == [pf0, pf2]

    # Retrying succeeds and clears _POOL_STATE without re-retiring pool 11.
    count_11_before = events.count("retire:11:True")
    examples.retire_declaration_pools(ex2)
    assert events.count("retire:11:True") == count_11_before
    assert examples._POOL_STATE not in ex2


def test_scratch_pool_reentrant_with_declaration_tensor(monkeypatch):
    entries = 0
    exits = 0

    @contextmanager
    def _tracking_use_mem_pool(pool, *, device=None):
        nonlocal entries, exits
        entries += 1
        try:
            yield
        finally:
            exits += 1

    monkeypatch.setattr(torch.cuda, "use_mem_pool", _tracking_use_mem_pool)
    pool = object.__new__(core_storage.ScratchPool)
    pool.storage = SimpleNamespace(device=torch.device("cpu"))
    pool.pool = object()
    pool.pool_id = (1, 9)
    pool.unbacked = []
    pool.scope = None
    pool._depth = 0

    ex: dict = {}
    examples.set_declaration_pool(ex, pool)
    with pool:
        assert entries == 1 and exits == 0
        t = examples.declaration_tensor(ex, "nested.buf", (8,), torch.float32, "cpu")
        assert t.shape == (8,)
        assert entries == 1 and exits == 0
    assert entries == 1 and exits == 1
    assert pool.scope is None and pool._depth == 0


def test_worker_device_bytes_override_and_tuning_growth_bytes_override(monkeypatch):
    with pytest.raises(ValueError):
        with compile_pool.worker_device_bytes_override(0):
            pass
    with pytest.raises(ValueError):
        with host_memory.tuning_growth_bytes_override(-1):
            pass
    with pytest.raises(ValueError):
        host_memory.candidate_scratch_limit("cuda:0", tuning_growth_bytes=-1)
    with pytest.raises(ValueError):
        host_memory.tuning_limits("cuda:0", 4, tuning_growth_bytes=True)  # type: ignore[arg-type]

    # None overrides are no-ops.
    with compile_pool.worker_device_bytes_override(None):
        assert compile_pool._default_discrete_worker_device_bytes() == compile_pool._DISCRETE_WORKER_DEVICE_BYTES

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (1200 << 20, 96 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda dev: (1200 << 20, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 128 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    with host_memory.tuning_growth_bytes_override(None):
        _, noop_race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
        assert noop_race == 1

    # Default _TUNING_GROWTH_BYTES (1 GiB) with 512 MiB headroom exceeds 1200 MiB free -> race floor 1.
    _, default_race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
    assert default_race == 1

    # Override growth to 128 MiB -> leaves 560 MiB usable (140 MiB race budget) and restores on exit.
    with host_memory.tuning_growth_bytes_override(128 << 20):
        workers, race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
        assert workers >= 1 and race == (560 << 20) // 4
        assert host_memory.candidate_scratch_limit("cuda:0", headroom_bytes=512 << 20) == (560 << 20)
    _, restored_race = host_memory.tuning_limits("cuda:0", 4, headroom_bytes=512 << 20)
    assert restored_race == 1

    # Small-SoC integrated GPU preserves explicit override > 128 MiB without silently clamping.
    _, growth_small_default, _ = host_memory._integrated_tuning_budget(8 << 30)
    assert growth_small_default == host_memory._SMALL_INTEGRATED_TUNING_GROWTH_BYTES
    _, growth_small_explicit, _ = host_memory._integrated_tuning_budget(8 << 30, tuning_growth_bytes=256 << 20)
    assert growth_small_explicit == 256 << 20

    # worker_device_bytes_override lowers discrete per-worker estimate while honoring explicit headroom_bytes.
    with compile_pool.worker_device_bytes_override(320 << 20):
        res = compile_pool.compiler_resources("cuda:0", headroom_bytes=512 << 20, compile_workers=4)
        assert res.capacity == (1200 - 512) // 320
    assert compile_pool._default_discrete_worker_device_bytes() == compile_pool._DISCRETE_WORKER_DEVICE_BYTES

    # worker_device_bytes_override also applies to >16 GiB unified-memory GPUs while keeping defaults intact.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda dev: (11 << 30, 121 << 30))
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda dev: (11 << 30, 121 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 11 << 30)
    default_shared = compile_pool.compiler_resources("cuda:0", headroom_bytes=1 << 30, compile_workers=4)
    assert default_shared.min_worker_bytes == (4 << 30)
    with pytest.raises(MemoryError, match="no capacity"):
        compile_pool.allocate_workers([default_shared], [10], ["spark"])
    with compile_pool.worker_device_bytes_override(256 << 20):
        tight_shared = compile_pool.compiler_resources("cuda:0", headroom_bytes=1 << 30, compile_workers=4)
        assert tight_shared.min_worker_bytes == (2 << 30) + (256 << 20)
        assert compile_pool.allocate_workers([tight_shared], [10], ["spark"]) == [1]
    assert compile_pool._default_worker_device_bytes(shared=True) == compile_pool._WORKER_DEVICE_BYTES


def test_graph_instantiation_flags_validation_merge_and_roundtrip(monkeypatch):
    class _FakeGraph:
        def __init__(self, template=1234, executable=5678):
            self._template = template
            self._executable = executable

        def raw_cuda_graph(self):
            return self._template

        def raw_cuda_graph_exec(self):
            return self._executable

    monkeypatch.setattr(
        runtime_core,
        "_executable_instantiation_flags",
        lambda graph: CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    )

    graph = _FakeGraph()
    assert execution.graph_instantiation_flags(graph) is None

    # Setting USE_NODE_PRIORITY preserves AUTO_FREE_ON_LAUNCH already on the live executable.
    combined = execution.set_graph_instantiation_flags(graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
    assert combined == (CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
    assert execution.graph_instantiation_flags(graph) == combined

    # Explicit 0 stays distinct from None; passing None clears the override.
    execution.set_graph_instantiation_flags(graph, 0)
    assert execution.graph_instantiation_flags(graph) == CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    execution.set_graph_instantiation_flags(graph, None)
    assert execution.graph_instantiation_flags(graph) is None

    # Rejects invalid flag bitmasks, bool, RecordedExportGraph, metadata-wrapped, and non-retained templates.
    for bad in (-1, ~PERMITTED_CUDA_GRAPH_INSTANTIATE_FLAGS & 0xFF, True):
        with pytest.raises(ValueError):
            execution.set_graph_instantiation_flags(graph, bad)  # type: ignore[arg-type]

    recorded = object.__new__(RecordedExportGraph)
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(recorded, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)

    meta_graph = _FakeGraph()
    meta_graph._flare_graph_metadata = object()
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(meta_graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)

    released_graph = _FakeGraph(template=0)
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        execution.set_graph_instantiation_flags(released_graph, CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)


def test_session_auxiliary_streams_and_multi_stream_seeding(monkeypatch):
    session = object.__new__(RecordedPreparationSession)
    synced: list[int] = []

    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

        def synchronize(self):
            synced.append(self.cuda_stream)

    s0 = _FakeStream(101)
    s1 = _FakeStream(202)
    s2 = _FakeStream(303)
    session._scratch_arena = SimpleNamespace(_auxiliary_stream=s0)
    session._extra_auxiliary_streams = []

    with pytest.raises(TypeError, match="CUDA stream"):
        session.add_auxiliary_streams("not-a-stream")

    class _SyncOnlyEvent:
        def synchronize(self):
            pass

    class _BoolStreamHandle:
        cuda_stream = True

        def synchronize(self):
            pass

    with pytest.raises(TypeError, match="CUDA stream"):
        session.add_auxiliary_streams(_SyncOnlyEvent())
    with pytest.raises(TypeError, match="CUDA stream"):
        session.add_auxiliary_streams(_BoolStreamHandle())
    with pytest.raises(ValueError, match="positive CUDA stream handle"):
        session.add_auxiliary_streams(_FakeStream(0))
    with pytest.raises(ValueError, match="positive CUDA stream handle"):
        session.add_auxiliary_streams(_FakeStream(-7))

    session.add_auxiliary_streams((s1, s2, s1, None))
    assert capture._explicit_side_stream_handles(session) == (101, 202, 303)
    assert capture._explicit_side_stream_handles(session, exclude_streams=(s1,)) == (101, 303)

    # Single-use @contextmanager pool stub proves _seed_auxiliary_workspaces creates a fresh
    # torch.cuda.use_mem_pool context per stream (never re-entering a spent generator).
    pool_entries = 0
    stream_entries: list[int] = []

    @contextmanager
    def _single_use_pool(pool):
        nonlocal pool_entries
        pool_entries += 1
        yield

    @contextmanager
    def _fake_device(dev):
        yield

    @contextmanager
    def _fake_stream_ctx(s):
        stream_entries.append(s.cuda_stream)
        yield

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", _single_use_pool)
    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None: torch.zeros((4, 4) if len(shape) == 2 else (4,), dtype=torch.float32))
    monkeypatch.setattr(torch, "empty_like", lambda t: torch.zeros_like(t))
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch, "addmm", lambda bias, a, b, out=None: out)
    monkeypatch.setattr(torch, "bmm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch.Tensor, "view", lambda self, *s: self)

    capture._seed_auxiliary_workspaces(session, "cpu", warmup_storage=SimpleNamespace(graph_pool=object()))
    assert pool_entries == 3
    assert stream_entries == [101, 202, 303]
    assert synced == [101, 202, 303]


def test_set_skip_arena_aux_cublas_seed_skips_arena_aux_only(monkeypatch):
    session = object.__new__(RecordedPreparationSession)
    synced: list[int] = []

    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

        def synchronize(self):
            synced.append(self.cuda_stream)

    s_arena = _FakeStream(101)
    s_extra = _FakeStream(202)
    session._scratch_arena = SimpleNamespace(_auxiliary_stream=s_arena)
    session._extra_auxiliary_streams = []
    session._skip_arena_aux_cublas_seed = False
    session.add_auxiliary_streams((s_extra,))

    for bad in (1, 0, "true", None):
        with pytest.raises(TypeError, match="bool"):
            session.set_skip_arena_aux_cublas_seed(bad)  # type: ignore[arg-type]

    assert capture._explicit_side_stream_handles(session) == (101, 202)
    session.set_skip_arena_aux_cublas_seed(True)
    assert session._skip_arena_aux_cublas_seed is True
    assert capture._explicit_side_stream_handles(session) == (202,)

    stream_entries: list[int] = []

    @contextmanager
    def _noop_ctx(*args, **kwargs):
        yield

    @contextmanager
    def _fake_stream_ctx(s):
        stream_entries.append(s.cuda_stream)
        yield

    monkeypatch.setattr(torch.cuda, "device", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", _noop_ctx)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=None, device=None: torch.zeros((4, 4) if len(shape) == 2 else (4,), dtype=torch.float32),
    )
    monkeypatch.setattr(torch, "empty_like", lambda t: torch.zeros_like(t))
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch, "addmm", lambda bias, a, b, out=None: out)
    monkeypatch.setattr(torch, "bmm", lambda a, b, out=None: out)
    monkeypatch.setattr(torch.Tensor, "view", lambda self, *s: self)

    capture._seed_auxiliary_workspaces(session, "cpu", warmup_storage=SimpleNamespace(graph_pool=object()))
    assert stream_entries == [202]
    assert synced == [202]

    session.set_skip_arena_aux_cublas_seed(False)
    assert capture._explicit_side_stream_handles(session) == (101, 202)


def test_trial_graph_pool_registers_and_blocks_premature_workspace_clear(monkeypatch):
    monkeypatch.setattr(capture, "_captured_cublas_pools", {})

    class _FakeMemPool:
        def __init__(self, allocator):
            self.allocator = allocator
            self.id = (0, 99)

    allocator_token = object()
    monkeypatch.setattr(torch.cuda, "MemPool", _FakeMemPool)

    storage = object.__new__(core_storage.CoreStorage)
    storage._allocator = SimpleNamespace(allocator=lambda: allocator_token)
    storage._preparation_pools = set()
    storage._trial_graph_pools = set()
    storage.graph_pool = SimpleNamespace(id=(0, 10))
    storage._cublas_workspace_pool = None

    trial_pool = storage.trial_graph_pool()
    assert trial_pool.allocator is allocator_token
    assert trial_pool.id in storage._preparation_pools
    assert tuple(trial_pool.id) in storage._trial_graph_pools

    live_snapshot = [{"device": 0, "segment_pool_id": trial_pool.id, "address": 0x1000, "total_size": 0x2000}]
    capture._captured_cublas_pools[0] = {(0, 888)}
    assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage, snapshot=live_snapshot) is True
    assert capture._captured_cublas_pools[0] == set()

    empty_snapshot = [{"device": 0, "segment_pool_id": (0, 777), "address": 0x3000, "total_size": 0x2000}]
    assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage, snapshot=empty_snapshot) is False

    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda dev: live_snapshot)
    assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage, snapshot=None) is True
    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda dev: empty_snapshot)
    assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage, snapshot=None) is False


def test_export_model_marks_warmup_pool_zero_and_reuses_memory_snapshot(monkeypatch, tmp_path):
    from ignition.preparation import memory_inventory, provenance, tensor_metadata

    graph_pool = SimpleNamespace(id=(0, 1))
    ws_pool = SimpleNamespace(id=(0, 2))
    warmup_pool = SimpleNamespace(id=(0, 3))
    prep_pool = SimpleNamespace(id=(0, 4))

    snapshot_data = [
        {"device": 0, "segment_pool_id": graph_pool.id, "address": 0x100000, "total_size": 0x20000, "blocks": []},
        {"device": 0, "segment_pool_id": ws_pool.id, "address": 0x200000, "total_size": 0x30000, "blocks": []},
        {"device": 0, "segment_pool_id": warmup_pool.id, "address": 0x300000, "total_size": 0x40000, "blocks": []},
        {
            "device": 0,
            "segment_pool_id": prep_pool.id,
            "address": 0x400000,
            "total_size": 0x20000,
            "blocks": [
                {"state": "active_allocated", "address": 0x400000, "size": 0x10000, "requested_size": 0x8000},
                {"state": "inactive", "address": 0x410000, "size": 0x10000, "requested_size": 0},
            ],
        },
        {"device": 1, "segment_pool_id": warmup_pool.id, "address": 0x500000, "total_size": 0x40000, "blocks": []},
    ]
    snapshot_calls: list[dict[str, object]] = []

    def _fake_snapshot(**kwargs):
        snapshot_calls.append(kwargs)
        return snapshot_data

    captured_requests: list[dict] = []
    monkeypatch.setattr(torch.cuda, "memory_snapshot", _fake_snapshot)
    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(
            current_context=lambda: (123, 0),
            export_synchronize=lambda ctx, owners: None,
        ),
    )
    monkeypatch.setattr(provenance, "flush_finalizers", lambda: None)
    monkeypatch.setattr(tensor_metadata, "live_metadata", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(
        runtime_core.RuntimeCore,
        "_capture",
        lambda self, request, owners, native: (
            captured_requests.append(request),
            setattr(self, "external", ()),
        ),
    )

    storage = object.__new__(core_storage.CoreStorage)
    storage.library = SimpleNamespace(flare_core_error=lambda: None)
    storage.device = 0
    storage.rank = 0
    storage.world = 1
    storage.local_ranks = [0]
    storage.granularity = 2 << 20
    storage.integrated = False
    storage.EXTERNAL_FLOOR = 0
    storage.graph_pool = graph_pool
    storage._cublas_workspace_pool = ws_pool
    storage._warmup_pool = warmup_pool
    storage._preparation_pools = {prep_pool.id}
    storage._weight_arenas = []
    storage._persistent_arenas = []
    storage._persistent_arena = None
    storage.dynamic_regions = ()
    storage.transports = ()
    storage._snapshot = lambda: {"mappings": {}}
    storage.persistent_regions = ()
    storage.peer_storage = None
    storage.host_regions = ()
    storage.numeric_storage = {}

    prepared = SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(),
        buffers={},
        server_config={},
        graphs={},
        export_events={},
        export_manifest=lambda: {},
        core_data=None,
        async_transfers=(),
        strided_initializers=(),
    )
    images = SimpleNamespace(allocations={}, native=None)

    runtime_core.export_model(prepared, images, storage, str(tmp_path / "unused"), options={}, bundle_only=True)
    assert snapshot_calls == [{"include_traces": False}]
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["inactive"] == [(0x408000, 0x410000), (0x410000, 0x420000)]
    assert (0x100000, 0x20000) in req["zero_ranges"]
    assert (0x200000, 0x30000) in req["zero_ranges"]
    assert (0x300000, 0x40000) in req["zero_ranges"]
    assert (0x408000, 0x8000) in req["zero_ranges"]
    assert (0x410000, 0x10000) in req["zero_ranges"]
    assert (0x500000, 0x40000) not in req["zero_ranges"]

    # Standalone CoreStorage.unused_ranges() without snapshot falls back to querying memory_snapshot.
    assert storage.unused_ranges() == [(0x408000, 0x410000), (0x410000, 0x420000)]
    assert len(snapshot_calls) == 2


def _run_isolated_cuda_helper(helper_name: str, *args: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; "
            f"from tests.preparation.test_tight_vram_preparation_hooks import {helper_name}; "
            f"{helper_name}(*sys.argv[1:])",
            *args,
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


def _check_trial_graph_pool_cuda() -> None:
    torch.cuda.set_device(0)
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        storage = core_storage.CoreStorage()
        with storage:
            warm = capture._warmup_stream(0)
            trial_pool = storage.trial_graph_pool()
            trial_pool_id = tuple(trial_pool.id)
            assert trial_pool.id in storage._preparation_pools
            assert trial_pool_id in storage._trial_graph_pools
            assert not capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage)

            source = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            output = torch.empty_like(source)
            expected = torch.mm(source, weight)

            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream), torch.cuda.use_mem_pool(storage.warmup_pool()):
                torch.mm(source, weight, out=output)
            stream.synchronize()

            trial_graph = torch.cuda.CUDAGraph()
            scratch = None
            try:
                with torch.cuda.graph(trial_graph, pool=trial_pool.id, stream=stream):
                    scratch = torch.empty_like(source)
                    scratch.copy_(source)
                    torch.mm(scratch, weight, out=output)
                stream.synchronize()

                live_trial_segs = [
                    seg
                    for seg in torch.cuda.memory_snapshot(include_traces=False)
                    if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == trial_pool_id
                ]
                assert live_trial_segs, "trial_graph_pool() must own live segments while trial graph is alive"

                # Stale tracked pool IDs are pruned even while the trial pool keeps clearing blocked.
                capture._captured_cublas_pools.setdefault(0, set()).add((0, 999999))
                assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage) is True
                assert (0, 999999) not in capture._captured_cublas_pools.get(0, set())
                assert (
                    capture._clear_warmup_cublas_workspaces(
                        warm,
                        "cuda:0",
                        storage.graph_pool,
                        storage.warmup_pool(),
                        warmup_storage=storage,
                    )
                    is False
                )

                output.zero_()
                trial_graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-2)
            finally:
                trial_graph.reset()
                del trial_graph, scratch, trial_pool
                gc.collect()
                torch.cuda.empty_cache()

            post_reset_segs = [
                seg
                for seg in torch.cuda.memory_snapshot(include_traces=False)
                if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == trial_pool_id
            ]
            assert not post_reset_segs, f"trial_graph_pool() segments remained after reset: {post_reset_segs}"
            assert capture._has_live_captured_workspaces("cuda:0", storage.graph_pool, storage) is False
            assert (
                capture._clear_warmup_cublas_workspaces(
                    warm,
                    "cuda:0",
                    storage.graph_pool,
                    storage.warmup_pool(),
                    warmup_storage=storage,
                )
                is True
            )
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)


def _check_export_model_warmup_pool_cuda(output_dir: str) -> None:
    from ignition.preparation.module_images import ModuleImages

    out_path = Path(output_dir) / "rank.json"
    with ModuleImages() as images:
        torch.cuda.set_device(0)
        previous_blas = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("cublaslt")
        try:
            storage = core_storage.CoreStorage()
            with storage:
                source = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                output = torch.empty_like(source)
                frame = torch.zeros(1, device="cuda", dtype=torch.int32)
                sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
                records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

                stream = torch.cuda.Stream()
                graphs, _ = capture.capture_forwards(
                    {"decode": lambda: torch.mm(source, weight, out=output)},
                    {"decode": execution.GraphSignature("decode", 1, 1)},
                    session=SimpleNamespace(capture=nullcontext),
                    device=0,
                    stream=stream,
                    pool=storage.graph_pool.id,
                    warmup_storage=storage,
                    retain_graphs=True,
                    compile_decoder=False,
                )
                try:
                    warmup_pool = storage.warmup_pool()
                    with torch.cuda.use_mem_pool(warmup_pool):
                        warmup_sentinel = torch.full((4096,), 0x5A, dtype=torch.uint8, device="cuda")
                    torch.cuda.synchronize()
                    assert torch.all(warmup_sentinel.cpu() == 0x5A)

                    warmup_pool_id = tuple(warmup_pool.id)
                    warmup_segments = [
                        (seg["address"], seg["total_size"])
                        for seg in torch.cuda.memory_snapshot(include_traces=False)
                        if seg.get("device") == 0 and tuple(seg.get("segment_pool_id", ())) == warmup_pool_id
                    ]
                    assert warmup_segments, "expected live warmup_pool() segments before export_model()"
                    sentinel_ptr = warmup_sentinel.data_ptr()
                    assert any(
                        addr <= sentinel_ptr < addr + size for addr, size in warmup_segments
                    ), "warmup_sentinel did not land inside warmup_pool() segments"

                    buffers = dict(
                        source=source,
                        weight=weight,
                        output=output,
                        frame_index=frame,
                        submission_sequence=sequence,
                        completion_records=records,
                    )
                    prepared = execution.PreparedExecution(
                        device=0,
                        graphs=graphs,
                        buffers=buffers,
                        max_active=1,
                        signatures={"decode": execution.GraphSignature("decode", 1, 1, ("source",))},
                        resources=(storage,),
                    )
                    prepared.server_config = {}
                    prepared.core_data = None

                    runtime_core.export_model(
                        prepared,
                        images,
                        storage,
                        out_path,
                        options={},
                        bundle_only=True,
                        sources=True,
                    )

                    # Export disposable clearing must zero active warmup_pool() bytes on-device.
                    assert torch.all(warmup_sentinel.cpu() == 0), (
                        "warmup_pool() active bytes were not zeroed by export_model()"
                    )

                    # Exported snapshot data_spans must never archive any warmup_pool() segment.
                    manifest = json.loads(out_path.read_text())
                    rank_allocs = manifest["index"]["ranks"][0]["allocations"]
                    for alloc in rank_allocs:
                        base = alloc.get("address")
                        if base is None:
                            continue
                        for span in alloc.get("data_spans", ()):
                            span_start = base + span["offset"]
                            span_end = span_start + span["nbytes"]
                            for seg_addr, seg_size in warmup_segments:
                                seg_end = seg_addr + seg_size
                                assert max(seg_addr, span_start) >= min(seg_end, span_end), (
                                    f"warmup_pool segment [{seg_addr:#x}, {seg_end:#x}) leaked into "
                                    f"snapshot data_span [{span_start:#x}, {span_end:#x}) of {alloc['name']}"
                                )
                finally:
                    for graph in graphs.values():
                        graph.reset()
        finally:
            torch.backends.cuda.preferred_blas_library(previous_blas)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_trial_graph_pool_cuda_blocks_and_resumes_cublas_workspace_clear():
    _run_isolated_cuda_helper("_check_trial_graph_pool_cuda")


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and a CUDA device",
)
def test_export_model_cuda_marks_warmup_pool_zero_ranges(tmp_path):
    _run_isolated_cuda_helper("_check_export_model_warmup_pool_cuda", str(tmp_path))
