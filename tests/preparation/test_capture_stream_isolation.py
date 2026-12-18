# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Warmup execution must run on the dedicated warmup stream, never on the
capture stream.

cuBLAS workspaces are cached per (handle, stream); a workspace-allocating
call on the capture stream before capture can seed that stream's cache
with transient-backed memory the first graph then records. These tests
distinguish the two streams and assert every stream context that wraps
warmup work — compiled preparation, serving warmups, and before_run —
enters the warmup stream, while graph capture keeps the capture stream.
"""

from contextlib import contextmanager, nullcontext
import sys
import types
from types import SimpleNamespace

import pytest

from ignition.preparation import capture


@pytest.fixture(autouse=True)
def _isolate_captured_cublas_pools(monkeypatch):
    # Earlier CUDA tests in the same process record real MemPool IDs in
    # capture._captured_cublas_pools, which can collide with the synthetic
    # pool IDs (e.g. (0, 9)) used by these mocked tests.
    monkeypatch.setattr(capture, "_captured_cublas_pools", {})
    monkeypatch.setattr(capture, "_live_capture_stream_graphs", {})
    monkeypatch.setattr(capture, "_orphaned_capture_graphs", {})
    monkeypatch.setattr(capture, "_pending_orphan_destruction", {})
    monkeypatch.setattr(capture, "_invalidated_capture_streams", set())
    monkeypatch.setattr(capture, "_resetting_streams", set())
    monkeypatch.setattr(capture, "_replaying_streams", {})


def _capture_streams(monkeypatch):
    """Install stream mocks that record which stream each context used.

    Returns (capture_stream, warm_stream, entered, captured_on):
    entered lists the stream passed to each torch.cuda.stream() context,
    captured_on the stream= argument of each torch.cuda.graph() call.
    """
    stream = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    warm = SimpleNamespace(wait_stream=lambda value: None, synchronize=lambda: None)
    entered, captured_on = [], []

    @contextmanager
    def record_stream(value):
        entered.append(value)
        yield

    @contextmanager
    def record_graph(graph, *, stream, **kwargs):
        captured_on.append(stream)
        yield

    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(capture.torch.cuda, "stream", record_stream)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", lambda: "graph")
    monkeypatch.setattr(capture.torch.cuda, "graph", record_graph)
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    return stream, warm, entered, captured_on


class _Forward:
    cache_hit = False
    capture_allocation_sizes = ()

    def prepare_capture(self):
        return 0

    def retire_after_capture(self):
        pass

    def __call__(self):
        pass


def _session():
    return SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}), capture=nullcontext)


def test_compiled_preparation_and_before_run_enter_the_warmup_stream(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)

    class Cache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, functions, signatures, **kwargs):
            # The caller wraps this in a stream context; the assertion
            # below checks which one it was.
            return {name: _Forward() for name in functions}

    monkeypatch.setattr(capture, "ForwardCache", Cache)
    forward = _Forward()
    graphs, compiled = capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        before_run=lambda name: None)

    assert entered and all(value is warm for value in entered), (
        "warmup work entered the capture stream's context")
    assert captured_on and all(value is stream for value in captured_on), (
        "graph capture did not use the capture stream")


def test_serving_warmup_enters_the_warmup_stream_without_compilation(monkeypatch):
    stream, warm, entered, captured_on = _capture_streams(monkeypatch)
    forward = _Forward()
    capture.capture_forwards(
        {"decode": forward}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=None,
        compile_decoder=False)

    assert entered and all(value is warm for value in entered), (
        "the serving warmup did not run entirely on the warmup stream")
    assert captured_on and all(value is stream for value in captured_on)


def test_seed_auxiliary_workspaces_uses_graph_pool_and_aux_stream(monkeypatch):
    events = []
    aux = SimpleNamespace(synchronize=lambda: events.append("sync"))
    graph_pool = object()

    @contextmanager
    def fake_device(dev):
        events.append(("device", dev))
        yield

    @contextmanager
    def fake_stream(stream):
        events.append(("stream", stream))
        yield

    @contextmanager
    def fake_pool(pool):
        events.append(("pool", pool))
        yield

    class FakeTensor:
        def view(self, *shape):
            return self

    monkeypatch.setattr(capture.torch.cuda, "device", fake_device)
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(capture.torch.cuda, "stream", fake_stream)
    monkeypatch.setattr(capture.torch.cuda, "use_mem_pool", fake_pool)
    monkeypatch.setattr(capture.torch, "empty", lambda *a, **k: FakeTensor())
    monkeypatch.setattr(capture.torch, "empty_like", lambda t: FakeTensor())
    monkeypatch.setattr(capture.torch, "mm", lambda *a, **k: events.append("mm"))
    monkeypatch.setattr(capture.torch, "addmm", lambda *a, **k: events.append("addmm"))
    monkeypatch.setattr(capture.torch, "bmm", lambda *a, **k: events.append("bmm"))

    capture._seed_auxiliary_workspaces(SimpleNamespace(), "cuda:0", warmup_storage=None)
    assert events == []

    session = SimpleNamespace(_scratch_arena=SimpleNamespace(_auxiliary_stream=aux))
    storage = SimpleNamespace(graph_pool=graph_pool)
    capture._seed_auxiliary_workspaces(session, "cuda:0", warmup_storage=storage)
    assert ("stream", aux) in events
    assert ("pool", graph_pool) in events
    assert ["mm", "addmm", "bmm", "sync"] == [e for e in events if isinstance(e, str)]


def test_clear_warmup_cublas_workspaces_skips_populated_graph_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    graph_pool = SimpleNamespace(id=(0, 7))
    cleared = []
    emptied = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "must call unfiltered memory_snapshot() without mempool_id"
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": (0, 7),
                "blocks": [{"state": "active_allocated"}],
            }
        ]

    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: emptied.append(True))

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        compile_decoder=False)

    assert not cleared
    assert not emptied, "empty_cache() must not run when workspaces were not cleared"


def test_trim_cublas_workspaces_seeds_capture_and_detected_side_streams_in_core_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    side_handle = 303
    unrelated_handle = 606
    ws_size = 8 << 20
    graph_pool = SimpleNamespace(id=(0, 7))
    warmup_pool = SimpleNamespace(id=(0, 9))
    ws_pool = SimpleNamespace(id=(0, 11))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id, ws_pool.id},
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: ws_pool,
    )
    seeded = []
    events = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "must call unfiltered memory_snapshot() without mempool_id"
        assert kwargs == {"include_traces": False}
        return [
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": warm.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": side_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            # Unrelated non-preparation pool holding a same-sized tensor must be ignored.
            {
                "device": 0,
                "segment_pool_id": (0, 999),
                "stream": unrelated_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
            {
                "device": 0,
                "segment_pool_id": warmup_pool.id,
                "stream": 404,
                "blocks": [{"state": "inactive", "requested_size": ws_size}],
            },
            {
                "device": 1,
                "segment_pool_id": warmup_pool.id,
                "stream": 505,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
        ]

    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: events.append(("clear",)))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda s, device, pool=None: events.append(("seed_warm", s is warm)))
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, **kw: (
            events.append(("seed_capture", cap_stream is stream, side_handles, target_pool is ws_pool)),
            seeded.append((cap_stream, side_handles, device, target_pool)),
        ),
    )

    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=_session(), device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)

    assert seeded == [(stream, (side_handle,), "cuda:0", ws_pool)]
    assert events.index(("clear",)) < events.index(("seed_capture", True, (side_handle,), True))
    assert events.index(("empty_cache",)) < events.index(("seed_capture", True, (side_handle,), True))


def test_trim_cublas_workspaces_explicit_aux_stream_and_populated_pool_new_stream_seeding(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    aux = SimpleNamespace(cuda_stream=303, synchronize=lambda: None)
    graph_pool = SimpleNamespace(id=(0, 7))
    warmup_pool = SimpleNamespace(id=(0, 9))
    ws_pool = SimpleNamespace(id=(0, 11))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id, ws_pool.id},
        _cublas_workspace_pool=None,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: (
            setattr(storage, "_cublas_workspace_pool", ws_pool) or ws_pool
        ),
    )
    aux_pools = []
    seeded = []
    cleared = []
    monkeypatch.setattr(
        capture,
        "_seed_auxiliary_workspaces",
        lambda session, device, *, warmup_storage, pool=None: aux_pools.append(pool),
    )
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda *a, **kw: seeded.append((a, kw)),
    )
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    # Even when _cublas_workspace_sizes() returns empty, explicit _auxiliary_stream is seeded.
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: set())
    # Call 1 into empty storage (no segments in graph_pool or ws_pool yet).
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [],
    )

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}),
        capture=nullcontext,
        _scratch_arena=SimpleNamespace(_auxiliary_stream=aux),
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert cleared == [True]
    assert aux_pools == [warmup_pool]
    assert len(seeded) == 1
    assert seeded[0][0] == (stream, (aux.cuda_stream,), "cuda:0", ws_pool)
    assert seeded[0][1] == {"scratch_pool": warmup_pool}

    # Call 2 into the same storage where graph_pool holds ONLY "inactive" graph-live temporaries
    # (no active_allocated blocks in graph_pool!) while ws_pool holds Call 1's live workspaces:
    # must NOT clear/unmap Call 1's workspaces, must seed aux into ws_pool, and must seed only
    # the new capture stream.
    aux_pools.clear()
    seeded.clear()
    cleared.clear()
    new_stream = SimpleNamespace(cuda_stream=707, wait_stream=lambda v: None, synchronize=lambda: None)
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": graph_pool.id,
                "stream": 101,
                "blocks": [{"state": "inactive", "requested_size": 4 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": 101,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": aux.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
        ],
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=new_stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not cleared, "inactive graph_pool / populated ws_pool must never clear cached workspaces"
    assert aux_pools == [ws_pool], "populated storage must not strand aux stream in warmup_pool"
    assert len(seeded) == 1
    assert seeded[0][0] == (new_stream, (), "cuda:0", ws_pool)
    assert seeded[0][1] == {"scratch_pool": warmup_pool}

    # Call 3: pure-cuBLAS forward left ZERO segments in graph_pool, with live workspace only in
    # ws_pool -> STILL must not clear cached workspaces.
    aux_pools.clear()
    seeded.clear()
    cleared.clear()
    monkeypatch.setattr(
        capture.torch.cuda,
        "memory_snapshot",
        lambda include_traces=False: [
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": 101,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
            {
                "device": 0,
                "segment_pool_id": ws_pool.id,
                "stream": aux.cuda_stream,
                "blocks": [{"state": "active_allocated", "requested_size": 32 << 20}],
            },
        ],
    )
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=stream, pool=graph_pool,
        warmup_storage=storage, compile_decoder=False)
    assert not cleared, "live ws_pool alone (0 segments in graph_pool) must forbid global clear"
    assert not seeded, "already-bound streams must not be re-seeded"

    # Non-trim caller capturing into a separate empty pool must NEVER run global workspace clear.
    cleared.clear()
    other_pool = SimpleNamespace(id=(0, 77))
    capture.capture_forwards(
        {"decode": _Forward()}, {"decode": SimpleNamespace(kind="decode")},
        session=session, device="cuda:0", stream=new_stream, pool=other_pool,
        warmup_storage=None, compile_decoder=False)
    assert not cleared, "non-trim callers must never invoke process-global cuBLAS clear"


def test_record_export_graph_and_export_zero_ranges_include_cublas_workspace_pool(monkeypatch):
    from ignition.preparation import runtime_core

    pool = SimpleNamespace(id=(0, 1))
    graph_pool = SimpleNamespace(id=(0, 2))
    ws_pool = SimpleNamespace(id=(0, 3))
    storage = SimpleNamespace(pool=pool, graph_pool=graph_pool, _cublas_workspace_pool=ws_pool)

    retained = []
    instantiated = []

    class _FakeGraph:
        def pools(self):
            return [ws_pool.id, graph_pool.id]

        def retain_object(self, obj, *, synchronize_before_release=False):
            retained.append((obj, synchronize_before_release))

        def instantiate(self):
            instantiated.append(True)

    graph = _FakeGraph()
    runtime_core.record_export_graph(graph, storage, owners=("owner-a",), instantiation_flags=None)
    assert instantiated == [True]
    assert retained == [(((pool, graph_pool, ws_pool), ("owner-a",)), True)]

    # Verify export_model marks live _cublas_workspace_pool segments in zero_ranges via unfiltered
    # torch.cuda.memory_snapshot(include_traces=False) (never passing mempool_id).
    captured_requests = []
    snapshot_calls = []

    def fake_snapshot(*args, **kwargs):
        assert args == (), "export_model must call unfiltered memory_snapshot() without mempool_id"
        snapshot_calls.append(kwargs)
        return [
            {"device": 0, "segment_pool_id": graph_pool.id, "address": 0x100000, "total_size": 0x20000},
            {"device": 0, "segment_pool_id": ws_pool.id, "address": 0x200000, "total_size": 0x30000},
            {"device": 0, "segment_pool_id": pool.id, "address": 0x300000, "total_size": 0x40000},
            {"device": 1, "segment_pool_id": ws_pool.id, "address": 0x400000, "total_size": 0x50000},
        ]

    import sys
    import torch
    from ignition.preparation import provenance, tensor_metadata, memory_inventory

    monkeypatch.setattr(torch.cuda, "memory_snapshot", fake_snapshot)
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

    export_storage = SimpleNamespace(
        error=None,
        device=0,
        rank=0,
        world=1,
        local_ranks=[0],
        granularity=2 << 20,
        integrated=False,
        EXTERNAL_FLOOR=0,
        graph_pool=graph_pool,
        _cublas_workspace_pool=ws_pool,
        dynamic_regions=(),
        unused_ranges=lambda *, snapshot=None: [(0x208000, 0x230000)],
        transports=(),
        mappings={},
        peer_storage=None,
        host_regions=(),
        numeric_storage={},
    )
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

    runtime_core.export_model(prepared, images, export_storage, "/tmp/unused", options={}, bundle_only=True)
    assert snapshot_calls == [{"include_traces": False}]
    assert len(captured_requests) == 1
    zero_ranges = captured_requests[0]["zero_ranges"]
    assert (0x100000, 0x20000) in zero_ranges
    assert (0x200000, 0x30000) in zero_ranges
    assert (0x208000, 0x28000) in zero_ranges
    assert (0x300000, 0x40000) not in zero_ranges
    assert (0x400000, 0x50000) not in zero_ranges


def test_compiled_capture_clears_once_and_discovers_lazy_retention_pool(monkeypatch):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    stream.cuda_stream = 101
    warm.cuda_stream = 202
    lazy_side_handle = 808
    ws_size = 32 << 20
    graph_pool = SimpleNamespace(id=(0, 21))
    warmup_pool = SimpleNamespace(id=(0, 22))
    ws_pool = SimpleNamespace(id=(0, 23))
    retention_pool = SimpleNamespace(id=(0, 24))
    storage = SimpleNamespace(
        graph_pool=graph_pool,
        warmup_pool=lambda: warmup_pool,
        _preparation_pools={warmup_pool.id},
        _retention_pool=None,
        _cublas_workspace_pool=None,
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: (
            setattr(storage, "_cublas_workspace_pool", ws_pool) or ws_pool
        ),
    )

    class _CompiledForward:
        capture_allocation_sizes = ()
        carry_allocation_bytes = 0
        cache_hit = False

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            pass

    class _FakeForwardCache:
        def __init__(self, *a, **kw):
            pass

        def prepare_many(self, forwards, signatures, **kw):
            # Simulate CoreStorage lazily allocating _retention_pool during prepare_many.
            storage._retention_pool = retention_pool
            return {name: _CompiledForward() for name in forwards}

    snapshot_calls = 0
    cleared = []
    seeded = []

    def fake_snapshot(*args, **kwargs):
        nonlocal snapshot_calls
        snapshot_calls += 1
        assert args == () and kwargs == {"include_traces": False}
        if storage._retention_pool is None:
            return []
        return [
            {
                "device": 0,
                "segment_pool_id": retention_pool.id,
                "stream": lazy_side_handle,
                "blocks": [{"state": "active_allocated", "requested_size": ws_size}],
            },
        ]

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
    monkeypatch.setattr(capture, "release_unused", lambda: None)
    monkeypatch.setattr(capture, "_cublas_workspace_sizes", lambda: {ws_size})
    monkeypatch.setattr(capture.torch.cuda, "memory_snapshot", fake_snapshot)
    monkeypatch.setattr(capture.torch._C, "_cuda_clearCublasWorkspaces", lambda: cleared.append(True))
    monkeypatch.setattr(capture.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(capture, "_seed_auxiliary_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(
        capture,
        "_seed_capture_cublas_workspaces",
        lambda cap_stream, side_handles, device, target_pool, **kw: seeded.append(
            (cap_stream, side_handles, target_pool)
        ),
    )

    session = SimpleNamespace(
        namespace=SimpleNamespace(to_dict=lambda: {}),
        capture=nullcontext,
        autotune=False,
    )
    capture.capture_forwards(
        {"decode": _Forward()},
        {"decode": SimpleNamespace(kind="decode")},
        session=session,
        device="cuda:0",
        stream=stream,
        pool=graph_pool,
        warmup_storage=storage,
        compile_decoder=True,
    )
    assert len(cleared) == 1, f"expected single workspace clear, got {len(cleared)}"
    assert seeded == [(stream, (lazy_side_handle,), ws_pool)]
    assert snapshot_calls == 2, f"expected 1 entry + 1 post-compile snapshot, got {snapshot_calls}"


def test_has_live_captured_workspaces_checks_inactive_graph_ws_and_tracked_pools():
    graph_pool = SimpleNamespace(id=(0, 51))
    ws_pool = SimpleNamespace(id=(0, 52))
    other_pool = SimpleNamespace(id=(0, 53))
    storage = SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=ws_pool)

    # Empty snapshot -> safe to clear.
    assert not capture._has_live_captured_workspaces("cuda:0", graph_pool, storage, snapshot=[])
    # Inactive segment in graph_pool alone -> must forbid clear.
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[{"device": 0, "segment_pool_id": graph_pool.id, "blocks": [{"state": "inactive"}]}],
    )
    # Segment in ws_pool alone (0 segments in graph_pool, untracked) -> must forbid clear.
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, storage,
        snapshot=[{"device": 0, "segment_pool_id": ws_pool.id, "blocks": [{"state": "active_allocated"}]}],
    )
    # Another process-tracked capture pool still live -> must forbid clear on fresh pool.
    capture._record_captured_pool("cuda:0", other_pool)
    assert capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[{"device": 0, "segment_pool_id": other_pool.id, "blocks": [{"state": "inactive"}]}],
    )
    # Once the tracked pool has no live segments left, it is pruned and clearing is allowed again.
    assert not capture._has_live_captured_workspaces(
        "cuda:0", graph_pool, SimpleNamespace(graph_pool=graph_pool, _cublas_workspace_pool=None),
        snapshot=[],
    )


def _fake_cuda_driver(monkeypatch, *, create_status=0, destroy_status=0, handle_start=0x1000):
    events = []
    next_handle = [handle_start]

    class FakeStream:
        def __init__(self, handle, *, device):
            self.cuda_stream = handle
            self.device = device
            events.append(("external_stream", handle, device))

        def wait_stream(self, other):
            events.append(("wait_stream", self.cuda_stream, other.cuda_stream))

    def cu_stream_create(flags):
        handle = next_handle[0]
        next_handle[0] += 0x10
        events.append(("create", flags, handle))
        return (create_status, handle)

    def cu_stream_destroy(handle):
        events.append(("destroy", handle))
        return (destroy_status,)

    @contextmanager
    def fake_device(device):
        events.append(("device_enter", device))
        try:
            yield
        finally:
            events.append(("device_exit", device))

    driver = types.ModuleType("cuda.bindings.driver")
    driver.CUstream_flags = SimpleNamespace(CU_STREAM_NON_BLOCKING=1)
    driver.CUresult = SimpleNamespace(CUDA_SUCCESS=0)
    driver.cuStreamCreate = cu_stream_create
    driver.cuStreamDestroy = cu_stream_destroy
    bindings = types.ModuleType("cuda.bindings")
    bindings.driver = driver
    cuda_pkg = types.ModuleType("cuda")
    cuda_pkg.bindings = bindings
    monkeypatch.setitem(sys.modules, "cuda", cuda_pkg)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", driver)
    monkeypatch.setattr(capture.torch.cuda, "device", fake_device)
    monkeypatch.setattr(capture.torch.cuda, "ExternalStream", FakeStream)
    return events


def test_isolated_capture_stream_noop_when_caller_stream_is_none():
    with capture.isolated_capture_stream("cuda:0", None) as (stream, release):
        assert stream is None
        assert release is None


def test_isolated_capture_stream_uses_non_pooled_stream_and_destroys_under_device(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    caller.wait_stream = lambda other: events.append(("wait_stream", caller.cuda_stream, other.cuda_stream))

    with capture.isolated_capture_stream("cuda:1", caller) as (isolated, release):
        assert isolated is not caller
        assert isolated.cuda_stream == 0x1000
        assert isolated.device == capture.torch.device("cuda:1")
        events.append(("capture_body", isolated.cuda_stream))

    expected_dev = capture.torch.device("cuda:1")
    assert events == [
        ("device_enter", expected_dev),
        ("create", 1, 0x1000),
        ("external_stream", 0x1000, expected_dev),
        ("device_exit", expected_dev),
        ("wait_stream", 0x1000, 0x9000),
        ("capture_body", 0x1000),
        ("wait_stream", 0x9000, 0x1000),
    ]
    # Explicit release destroys under the owning device context once and is idempotent.
    release()
    release()
    assert events[-3:] == [
        ("device_enter", expected_dev),
        ("destroy", 0x1000),
        ("device_exit", expected_dev),
    ]
    assert events.count(("destroy", 0x1000)) == 1


def test_isolated_capture_stream_destroys_unused_handle_if_entry_wait_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    monkeypatch.setattr(
        capture.torch.cuda.ExternalStream,
        "wait_stream",
        lambda self, other: (_ for _ in ()).throw(RuntimeError("entry wait failed")),
    )
    with pytest.raises(RuntimeError, match="entry wait failed"):
        with capture.isolated_capture_stream("cuda:0", caller):
            pass
    assert ("destroy", 0x1000) in events


def test_isolated_capture_stream_retains_handle_on_capture_or_exit_wait_error(monkeypatch):
    events = _fake_cuda_driver(monkeypatch)
    caller = SimpleNamespace(cuda_stream=0x9000)
    caller.wait_stream = lambda other: events.append(("wait_stream", caller.cuda_stream, other.cuda_stream))

    # Capture body failure can leave partial CUDAGraph objects pinned in the traceback;
    # the stream handle must not be destroyed and recycled underneath them.
    with pytest.raises(RuntimeError, match="capture failed"):
        with capture.isolated_capture_stream("cuda:0", caller) as (isolated, _release):
            events.append(("capture_body", isolated.cuda_stream))
            raise RuntimeError("capture failed")
    assert ("wait_stream", 0x9000, 0x1000) in events
    assert ("destroy", 0x1000) not in events

    # If the unwind exit wait also fails, preserve the original capture exception and keep the handle.
    caller.wait_stream = lambda other: (_ for _ in ()).throw(RuntimeError("unwind wait failed"))
    with pytest.raises(RuntimeError, match="capture failed") as exc_info:
        with capture.isolated_capture_stream("cuda:0", caller):
            raise RuntimeError("capture failed")
    assert any("unwind wait failed" in note for note in exc_info.value.__notes__)
    assert ("destroy", 0x1010) not in events

    # Exit wait failure after capture returns must also retain the handle.
    caller.wait_stream = lambda other: (_ for _ in ()).throw(RuntimeError("exit wait failed"))
    with pytest.raises(RuntimeError, match="exit wait failed"):
        with capture.isolated_capture_stream("cuda:0", caller):
            pass
    assert ("destroy", 0x1020) not in events


def test_dedicated_capture_stream_checks_driver_status_on_create_wrap_and_destroy(monkeypatch):
    _fake_cuda_driver(monkeypatch, create_status=2)
    with pytest.raises(RuntimeError, match="cannot create capture stream"):
        capture._dedicated_capture_stream("cuda:0")

    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x2000)
    monkeypatch.setattr(
        capture.torch.cuda,
        "ExternalStream",
        lambda handle, *, device: (_ for _ in ()).throw(RuntimeError("wrap failed")),
    )
    with pytest.raises(RuntimeError, match="wrap failed"):
        capture._dedicated_capture_stream("cuda:0")
    assert ("destroy", 0x2000) in events

    events = _fake_cuda_driver(monkeypatch, destroy_status=4, handle_start=0x3000)
    _, release = capture._dedicated_capture_stream("cuda:2")
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    # Handle stays retained when cuStreamDestroy fails so retry attempts destruction again.
    assert events.count(("destroy", 0x3000)) == 1
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    assert events.count(("destroy", 0x3000)) == 2


def test_warmup_stream_destroys_raw_handle_if_external_stream_wrap_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x4000)
    monkeypatch.setattr(capture, "_warmup_streams", {})
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        capture.torch.cuda,
        "ExternalStream",
        lambda handle, *, device: (_ for _ in ()).throw(RuntimeError("warmup wrap failed")),
    )
    with pytest.raises(RuntimeError, match="warmup wrap failed"):
        capture._warmup_stream("cuda:0")
    assert ("destroy", 0x4000) in events
    assert capture._warmup_streams == {}


def test_dedicated_capture_stream_pins_unindexed_cuda_device_across_current_device_switch(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, create_status=0, handle_start=0x5000)
    current = [0]
    monkeypatch.setattr(capture.torch.cuda, "current_device", lambda: current[0])

    stream, release = capture._dedicated_capture_stream("cuda")
    assert stream.device == capture.torch.device("cuda:0")

    current[0] = 1
    release()
    assert events[-3:] == [
        ("device_enter", capture.torch.device("cuda:0")),
        ("destroy", 0x5000),
        ("device_exit", capture.torch.device("cuda:0")),
    ]

    int_stream, int_release = capture._dedicated_capture_stream(0)
    assert int_stream.device == capture.torch.device("cuda:0")
    int_release()
    assert ("destroy", 0x5010) in events


def test_dedicated_capture_stream_does_not_double_destroy_if_device_exit_fails(monkeypatch):
    events = _fake_cuda_driver(monkeypatch, destroy_status=0, handle_start=0x6000)
    _, release = capture._dedicated_capture_stream("cuda:0")

    @contextmanager
    def flaky_exit_device(device):
        events.append(("device_enter", device))
        yield
        events.append(("device_exit_fail", device))
        raise RuntimeError("device restore failed")

    monkeypatch.setattr(capture.torch.cuda, "device", flaky_exit_device)
    with pytest.raises(RuntimeError, match="device restore failed"):
        release()
    assert events.count(("destroy", 0x6000)) == 1
    # Handle was consumed once cuStreamDestroy succeeded; retry must not destroy again.
    release()
    assert events.count(("destroy", 0x6000)) == 1


class _TrackedFakeGraph:
    """Weakrefable CPU test double matching CUDAGraph's reset/replay interface."""

    def __init__(self, events, *, fail_reset_once=False, on_reset=None):
        self._events = events
        self._fail_reset_once = fail_reset_once
        self._on_reset = on_reset
        self.reset_calls = 0
        self.replay_calls = 0

    def reset(self):
        self.reset_calls += 1
        self._events.append(("reset", id(self), self.reset_calls))
        if self._on_reset is not None:
            self._on_reset()
        if self._fail_reset_once and self.reset_calls == 1:
            raise RuntimeError("injected reset failure")

    def replay(self):
        self.replay_calls += 1
        self._events.append(("replay", id(self), self.replay_calls))
        return self.replay_calls


def _install_tracked_capture_env(monkeypatch, graph_factory):
    warm = SimpleNamespace(
        cuda_stream=0xCAFE,
        wait_stream=lambda value: None,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: warm)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda stream, device, pool=None: None)
    monkeypatch.setattr(capture.torch.cuda, "current_stream", lambda device: warm)
    monkeypatch.setattr(capture.torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(capture.torch.cuda, "CUDAGraph", graph_factory)
    monkeypatch.setattr(capture.torch.cuda, "graph", lambda graph, **kwargs: nullcontext())
    monkeypatch.setattr(capture.torch.distributed, "is_initialized", lambda: False)
    return warm


def test_single_captured_graph_allows_direct_idempotent_reset(monkeypatch):
    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0x1001, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"decode": _Forward()},
        {"decode": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    graph = graphs["decode"]
    assert graph.replay() == 1
    graph.reset()
    assert graph.reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams
    # Second reset is idempotent and invokes original reset directly.
    graph.reset()
    assert graph.reset_calls == 2


def test_sibling_graphs_reject_single_reset_and_allow_group_reset(monkeypatch):
    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0x2001, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"prefill": _Forward(), "decode": _Forward()},
        {"prefill": SimpleNamespace(kind="prefill"), "decode": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    prefill = graphs["prefill"]
    decode = graphs["decode"]

    # Direct reset of one sibling must fail closed without invoking CUDAGraph.reset().
    with pytest.raises(RuntimeError, match="prefill.*decode|live sibling"):
        prefill.reset()
    assert prefill.reset_calls == 0
    assert decode.reset_calls == 0
    assert prefill.replay() == 1
    assert decode.replay() == 1

    # Partial close_captured_graphs must fail closed before sync, reset, clear_owners, or stream release.
    side_effects = []
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: side_effects.append("sync"))
    partial = {"prefill": prefill}
    with pytest.raises(RuntimeError, match="decode"):
        capture.close_captured_graphs(
            "cuda:0",
            partial,
            clear_owners=lambda: side_effects.append("clear_owners"),
            release_stream=lambda: side_effects.append("release_stream"),
            on_reset_error=lambda: side_effects.append("on_reset_error"),
        )
    assert side_effects == []
    assert partial == {"prefill": prefill}
    assert prefill.reset_calls == 0
    assert decode.replay() == 2

    # Closing the complete stream group succeeds in clean order once external refs drop.
    prefill_id, decode_id = id(prefill), id(decode)
    del prefill, decode, partial
    capture.close_captured_graphs(
        "cuda:0",
        graphs,
        clear_owners=lambda: side_effects.append("clear_owners"),
        release_stream=lambda: side_effects.append("release_stream"),
        on_reset_error=lambda: side_effects.append("on_reset_error"),
    )
    assert graphs == {}
    assert ("reset", prefill_id, 1) in events
    assert ("reset", decode_id, 1) in events
    assert side_effects == ["sync", "clear_owners", "release_stream"]
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams


def test_aliased_cuda_stream_handles_and_device_forms_share_lifetime_guard(monkeypatch):
    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    # Two distinct wrapper objects aliasing the same raw CUDA stream handle (round-robin pool).
    stream_a = SimpleNamespace(cuda_stream=0x3001, wait_stream=lambda v: None, synchronize=lambda: None)
    stream_b = SimpleNamespace(cuda_stream=0x3001, wait_stream=lambda v: None, synchronize=lambda: None)
    other_device_stream = SimpleNamespace(cuda_stream=0x3001, wait_stream=lambda v: None, synchronize=lambda: None)

    serving, _ = capture.capture_forwards(
        {"serving": _Forward()},
        {"serving": SimpleNamespace(kind="decode")},
        session=_session(),
        device=0,
        stream=stream_a,
        pool=None,
        compile_decoder=False,
    )
    trial, _ = capture.capture_forwards(
        {"trial": _Forward()},
        {"trial": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream_b,
        pool=None,
        compile_decoder=False,
    )
    # Same raw handle on a different device is independent.
    other_dev, _ = capture.capture_forwards(
        {"other_dev": _Forward()},
        {"other_dev": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:1",
        stream=other_device_stream,
        pool=None,
        compile_decoder=False,
    )

    with pytest.raises(RuntimeError, match="serving"):
        trial["trial"].reset()
    with pytest.raises(RuntimeError, match="serving"):
        capture.reset_captured_graphs(trial)
    assert trial["trial"].reset_calls == 0

    # Different device resets cleanly without disturbing cuda:0 siblings.
    other_dev["other_dev"].reset()
    assert other_dev["other_dev"].reset_calls == 1
    assert serving["serving"].replay() == 1
    assert trial["trial"].replay() == 1

    # Resetting both aliased groups together succeeds.
    capture.reset_captured_graphs([*serving.values(), *trial.values()])
    assert serving["serving"].reset_calls == 1
    assert trial["trial"].reset_calls == 1
    assert not capture._live_capture_stream_graphs


def test_isolated_capture_stream_close_has_no_reference_cycle_and_preserves_serving(monkeypatch):
    import weakref

    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0x4100)
    graph_events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(graph_events))
    serving_stream = SimpleNamespace(cuda_stream=0x4000, wait_stream=lambda v: None, synchronize=lambda: None)

    serving, _ = capture.capture_forwards(
        {"serving": _Forward()},
        {"serving": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=serving_stream,
        pool=None,
        compile_decoder=False,
    )
    with capture.isolated_capture_stream("cuda:0", serving_stream) as (iso_stream, release_iso):
        isolated, _ = capture.capture_forwards(
            {"iso_a": _Forward(), "iso_b": _Forward()},
            {"iso_a": SimpleNamespace(kind="decode"), "iso_b": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=iso_stream,
            pool=None,
            compile_decoder=False,
        )

    iso_refs = [weakref.ref(g) for g in isolated.values()]
    # Single-graph reset inside the isolated group is still rejected while its isolated sibling lives.
    with pytest.raises(RuntimeError, match="iso_b"):
        isolated["iso_a"].reset()

    # Closing the isolated group drops all weakrefs immediately (no cycle) and destroys the stream.
    capture.close_captured_graphs(
        "cuda:0",
        isolated,
        clear_owners=lambda: None,
        release_stream=release_iso,
    )
    assert all(ref() is None for ref in iso_refs), "tracking guard introduced a reference cycle"
    assert ("destroy", 0x4100) in driver_events
    assert serving["serving"].replay() == 1

    capture.reset_captured_graphs(serving)
    assert not capture._live_capture_stream_graphs


def test_multistream_reset_is_atomic_when_one_stream_misses_sibling(monkeypatch):
    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    s1 = SimpleNamespace(cuda_stream=0x5001, wait_stream=lambda v: None, synchronize=lambda: None)
    s2 = SimpleNamespace(cuda_stream=0x5002, wait_stream=lambda v: None, synchronize=lambda: None)

    g1, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward()},
        {"a": SimpleNamespace(kind="decode"), "b": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=s1,
        pool=None,
        compile_decoder=False,
    )
    g2, _ = capture.capture_forwards(
        {"c": _Forward(), "d": _Forward()},
        {"c": SimpleNamespace(kind="decode"), "d": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=s2,
        pool=None,
        compile_decoder=False,
    )

    # Complete on s1, missing "d" on s2 -> must reject before resetting any graph on s1 or s2.
    with pytest.raises(RuntimeError, match="'d'"):
        capture.reset_captured_graphs([g1["a"], g1["b"], g2["c"]])
    assert events == []
    assert g1["a"].replay() == 1 and g2["d"].replay() == 1

    # Complete across both streams succeeds cleanly.
    capture.reset_captured_graphs([g1["a"], g1["b"], g2["c"], g2["d"]])
    assert all(g.reset_calls == 1 for g in (*g1.values(), *g2.values()))
    assert not capture._live_capture_stream_graphs


def test_first_reset_failure_invalidates_sibling_before_native_callback_returns(monkeypatch):
    events = []
    stream = SimpleNamespace(cuda_stream=0, wait_stream=lambda v: None, synchronize=lambda: None)
    created = []

    def during_reset():
        with pytest.raises(RuntimeError, match="shared cuBLAS"):
            created[1].replay()

    def factory():
        graph = _TrackedFakeGraph(events, fail_reset_once=not created, on_reset=during_reset if not created else None)
        created.append(graph)
        return graph

    _install_tracked_capture_env(monkeypatch, factory)
    graphs, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward()},
        {name: SimpleNamespace(kind="decode") for name in ("a", "b")},
        session=_session(), device="cuda:0", stream=stream, pool=None, compile_decoder=False,
    )
    with pytest.raises(RuntimeError, match="injected reset failure"):
        capture.reset_captured_graphs(graphs)
    with pytest.raises(RuntimeError, match="shared cuBLAS"):
        graphs["b"].replay()
    assert graphs["b"].replay_calls == 0
    capture.reset_captured_graphs(graphs)


def test_partial_reset_failure_blocks_sibling_replay_and_allows_clean_retry(monkeypatch):
    events = []
    created = []

    def factory():
        idx = len(created)
        g = _TrackedFakeGraph(events, fail_reset_once=(idx == 1))
        created.append(g)
        return g

    _install_tracked_capture_env(monkeypatch, factory)
    stream = SimpleNamespace(cuda_stream=0x6001, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward(), "c": _Forward()},
        {
            "a": SimpleNamespace(kind="decode"),
            "b": SimpleNamespace(kind="decode"),
            "c": SimpleNamespace(kind="decode"),
        },
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    ga, gb, gc_graph = graphs["a"], graphs["b"], graphs["c"]
    retired = []
    released = []

    with pytest.raises(RuntimeError, match="injected reset failure") as exc_info:
        capture.close_captured_graphs(
            "cuda:0",
            graphs,
            clear_owners=lambda: None,
            release_stream=lambda: released.append(True),
            on_reset_error=lambda: retired.append(True),
        )
    assert retired == [True]
    assert released == []
    assert any("capture stream handle retained" in n for n in exc_info.value.__notes__)
    assert ga.reset_calls == 1 and gb.reset_calls == 1 and gc_graph.reset_calls == 0

    # Graph A's reset already freed the shared stream workspace: C must fail closed on replay.
    with pytest.raises(RuntimeError, match="shared cuBLAS/cuBLASLt workspace"):
        gc_graph.replay()
    assert gc_graph.replay_calls == 0

    # Retrying close_captured_graphs on the same group completes B and C cleanly.
    capture.close_captured_graphs(
        "cuda:0",
        graphs,
        clear_owners=lambda: None,
        release_stream=None,
    )
    assert gb.reset_calls == 2 and gc_graph.reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams

    # A fresh capture on the same stream starts clean with replay allowed.
    fresh, _ = capture.capture_forwards(
        {"fresh": _Forward()},
        {"fresh": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    assert fresh["fresh"].replay() == 1
    fresh["fresh"].reset()


def test_unreset_sibling_gc_invalidates_surviving_sibling_replay(monkeypatch):
    import gc

    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0x7001, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward()},
        {"a": SimpleNamespace(kind="decode"), "b": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    gb = graphs.pop("b")
    graphs.clear()
    gc.collect()

    # Collecting un-reset graph "a" implies ~CUDAGraph() freed stream 0x7001's workspace.
    with pytest.raises(RuntimeError, match="shared cuBLAS/cuBLASLt workspace"):
        gb.replay()
    # Now gb is the sole live graph on stream 0x7001 and resets cleanly.
    gb.reset()
    assert gb.reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams


def test_reset_authorization_is_entry_scoped_and_thread_local(monkeypatch):
    import threading

    events = []
    s1 = SimpleNamespace(cuda_stream=0x8001, wait_stream=lambda v: None, synchronize=lambda: None)
    s2 = SimpleNamespace(cuda_stream=0x8002, wait_stream=lambda v: None, synchronize=lambda: None)
    cross_thread_error = []
    same_thread_error = []
    entered_s1_reset = threading.Event()
    resume_s1_reset = threading.Event()
    g2_holder = {}

    def on_s1_a_reset():
        entered_s1_reset.set()
        try:
            g2_holder["c"].reset()
        except RuntimeError as exc:
            same_thread_error.append(str(exc))
        assert resume_s1_reset.wait(timeout=5)

    idx = [0]

    def factory():
        current = idx[0]
        idx[0] += 1
        return _TrackedFakeGraph(events, on_reset=on_s1_a_reset if current == 0 else None)

    _install_tracked_capture_env(monkeypatch, factory)
    g1, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward()},
        {"a": SimpleNamespace(kind="decode"), "b": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=s1,
        pool=None,
        compile_decoder=False,
    )
    g2, _ = capture.capture_forwards(
        {"c": _Forward(), "d": _Forward()},
        {"c": SimpleNamespace(kind="decode"), "d": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=s2,
        pool=None,
        compile_decoder=False,
    )
    g2_holder.update(g2)

    worker = threading.Thread(target=capture.reset_captured_graphs, args=(g1,))
    worker.start()
    try:
        assert entered_s1_reset.wait(timeout=5)
        try:
            g2["c"].reset()
        except RuntimeError as exc:
            cross_thread_error.append(str(exc))
    finally:
        resume_s1_reset.set()
        worker.join(timeout=5)

    assert len(same_thread_error) == 1 and "'d'" in same_thread_error[0]
    assert len(cross_thread_error) == 1 and "'d'" in cross_thread_error[0]
    assert g2["c"].reset_calls == 0 and g2["d"].reset_calls == 0
    capture.reset_captured_graphs(g2)
    assert g2["c"].reset_calls == 1 and g2["d"].reset_calls == 1


def test_non_weakrefable_graphs_and_prepared_model_close_group_reset(monkeypatch):
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.model import PreparedModel

    resets = []

    def make_ns_graph():
        state = {"count": 0}
        return SimpleNamespace(
            reset=lambda: (state.__setitem__("count", state["count"] + 1), resets.append(state["count"])),
            replay=lambda: "ok",
        )

    _install_tracked_capture_env(monkeypatch, make_ns_graph)
    stream = SimpleNamespace(cuda_stream=0x9001, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"prefill": _Forward(), "decode": _Forward()},
        {"prefill": SimpleNamespace(kind="prefill"), "decode": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    with pytest.raises(RuntimeError, match="decode"):
        graphs["prefill"].reset()
    assert resets == []

    # PreparedModel.close() must reset all sibling graphs together via reset_captured_graphs.
    session_closed = []
    model = PreparedModel(
        device=0,
        graphs=graphs,
        buffers={
            "frame_index": capture.torch.zeros(1, dtype=capture.torch.int32),
            "submission_sequence": capture.torch.zeros(1, dtype=capture.torch.int64),
            "completion_records": capture.torch.zeros((2, 1, 24), dtype=capture.torch.int64),
        },
        signatures={
            "prefill": GraphSignature("prefill", 1, 1),
            "decode": GraphSignature("decode", 1, 1),
        },
        max_active=1,
        server_config={"prefill_chunk_size": 1},
        memory_report={},
        session=SimpleNamespace(close=lambda: session_closed.append(True)),
    )
    model.close()
    assert len(resets) == 2
    assert session_closed == [True]
    assert not capture._live_capture_stream_graphs


def test_step_runner_eager_resets_shared_stream_sibling_graphs_together(monkeypatch):
    from ignition.direct import executor
    from ignition.preparation.execution import GraphSignature

    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0x9002, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"prefill": _Forward(), "decode": _Forward()},
        {"prefill": SimpleNamespace(kind="prefill"), "decode": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    emptied = []
    monkeypatch.setattr(executor.torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(executor.torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(executor.torch.cuda, "Stream", lambda dev: SimpleNamespace())
    monkeypatch.setattr(executor.torch.cuda, "Event", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(executor.torch.cuda, "empty_cache", lambda: emptied.append(True))
    monkeypatch.setattr(executor, "replay_startup_tuning", lambda model, s: None)

    model = SimpleNamespace(
        device=0,
        forwards={"prefill": _Forward(), "decode": _Forward()},
        signatures={
            "prefill": GraphSignature("prefill", 1, 1),
            "decode": GraphSignature("decode", 1, 1),
        },
        resources=(),
        graphs=graphs,
    )
    executor.StepRunner(model, eager=True)
    assert all(g.reset_calls == 1 for g in graphs.values())
    assert emptied == [True]
    assert not capture._live_capture_stream_graphs
def test_non_weakrefable_bound_methods_fallback_without_type_error():
    import weakref

    class NonWeakrefableBoundGraph:
        __slots__ = ("__dict__",)

        def __init__(self, label):
            self.label = label
            self.resets = 0
            self.replays = 0

        def reset(self):
            self.resets += 1

        def replay(self):
            self.replays += 1

    a = NonWeakrefableBoundGraph("a")
    b = NonWeakrefableBoundGraph("b")
    with pytest.raises(TypeError):
        weakref.ref(a)

    stream = SimpleNamespace(cuda_stream=0xFACE02)
    dev = capture.torch.device("cuda", 0)
    capture._register_captured_graph(a, name="a", device=dev, stream=stream)
    capture._register_captured_graph(b, name="b", device=dev, stream=stream)

    a.replay()
    b.replay()
    assert (a.replays, b.replays) == (1, 1)

    with pytest.raises(capture._SiblingResetRejected):
        a.reset()
    assert (a.resets, b.resets) == (0, 0)

    capture.reset_captured_graphs([a, b])
    assert (a.resets, b.resets) == (1, 1)
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams


def test_failed_capture_on_shared_stream_does_not_register_phantom_sibling(monkeypatch):
    import gc

    events = []
    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0xB101, wait_stream=lambda v: None, synchronize=lambda: None)

    existing, _ = capture.capture_forwards(
        {"a": _Forward()},
        {"a": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    class _FailingForward:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("capture failure on b")

    captured_exc = None
    try:
        capture.capture_forwards(
            {"b": _FailingForward()},
            {"b": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )
    except RuntimeError as exc:
        captured_exc = exc

    assert captured_exc is not None and "capture failure on b" in str(captured_exc)
    # Even while the exception traceback frame is alive, existing graph "a" has no phantom sibling.
    assert existing["a"].replay() == 1
    assert not capture._invalidated_capture_streams

    # Dropping and collecting the failed capture exception frame must not invalidate stream 0xB101.
    del captured_exc
    gc.collect()
    assert existing["a"].replay() == 2

    # Caller teardown and a fresh capture on the same stream succeed cleanly.
    capture.reset_captured_graphs(existing)
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams
    fresh, _ = capture.capture_forwards(
        {"fresh": _Forward()},
        {"fresh": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    assert fresh["fresh"].replay() == 1
    fresh["fresh"].reset()


def test_failed_multi_graph_capture_on_fresh_stream_cleans_partial_graphs(monkeypatch):
    import gc

    events = []
    created = []

    def factory():
        graph = _TrackedFakeGraph(events)
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)
    stream = SimpleNamespace(cuda_stream=0xB102, wait_stream=lambda v: None, synchronize=lambda: None)

    class _FailOnCapture:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("second graph capture boom")

    captured_exc = None
    try:
        capture.capture_forwards(
            {"first": _Forward(), "second": _FailOnCapture()},
            {
                "first": SimpleNamespace(kind="prefill"),
                "second": SimpleNamespace(kind="decode"),
            },
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )
    except RuntimeError as exc:
        captured_exc = exc

    assert captured_exc is not None and "second graph capture boom" in str(captured_exc)
    # The first partially captured graph was reset and cleared cleanly.
    assert created[0].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._invalidated_capture_streams

    # Retrying while captured_exc is still in scope, then GC-ing captured_exc, keeps retry valid.
    retried, _ = capture.capture_forwards(
        {"first": _Forward(), "second": _Forward()},
        {
            "first": SimpleNamespace(kind="prefill"),
            "second": SimpleNamespace(kind="decode"),
        },
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    del captured_exc
    gc.collect()
    assert retried["first"].replay() == 1
    assert retried["second"].replay() == 1
    capture.reset_captured_graphs(retried)
    assert not capture._live_capture_stream_graphs


def test_dedicated_capture_stream_release_fails_closed_while_tracked(monkeypatch):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB200)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))

    graphs, _ = capture.capture_forwards(
        {"g": _Forward()},
        {"g": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    assert ("destroy", 0xB200) not in driver_events

    capture.reset_captured_graphs(graphs)
    release()
    assert ("destroy", 0xB200) in driver_events


def test_weak_method_dead_ref_descriptor_and_non_weakrefable_cycle_break():
    import gc
    import weakref

    # 1. Dead WeakMethod raises descriptive RuntimeError instead of TypeError.
    class WeakGraph:
        def reset(self):
            return "reset"

        def replay(self):
            return "replay"

    wg = WeakGraph()
    stream = SimpleNamespace(cuda_stream=0xB301)
    dev = capture.torch.device("cuda", 0)
    capture._register_captured_graph(wg, name="wg", device=dev, stream=stream)
    saved_reset = wg.reset
    saved_replay = wg.replay
    del wg
    gc.collect()
    with pytest.raises(RuntimeError, match=r"cannot invoke reset\(\) after captured graph has been collected"):
        saved_reset()
    with pytest.raises(RuntimeError, match=r"cannot invoke replay\(\) after captured graph has been collected"):
        saved_replay()

    # 2. Weakrefable graph with a non-WeakMethod class descriptor uses weakref.ref(graph) + descriptor (no cycle).
    calls = []

    class BuiltinLikeBound:
        def __init__(self, target, label):
            self.__self__ = target
            self._label = label

        def __call__(self):
            calls.append((self._label, self.__self__))

    class BuiltinLikeDescriptor:
        def __init__(self, label):
            self._label = label

        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            return BuiltinLikeBound(instance, self._label)

        def __call__(self, instance):
            calls.append((self._label, instance))

    class DescriptorGraph:
        reset = BuiltinLikeDescriptor("reset")
        replay = BuiltinLikeDescriptor("replay")

    dg = DescriptorGraph()
    dg_ref = weakref.ref(dg)
    capture._register_captured_graph(dg, name="dg", device=dev, stream=SimpleNamespace(cuda_stream=0xB302))
    dg.replay()
    dg.reset()
    assert [c[0] for c in calls] == ["replay", "reset"]
    assert all(c[1] is dg for c in calls)
    calls.clear()
    del dg
    # No cyclic GC needed: dg refcount dropped straight to zero!
    assert dg_ref() is None

    # 3. Non-weakrefable graph breaks its strong cycle immediately on clean reset without GC.
    destroyed = []

    class NonWeakrefableWithFinalizer:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

        def replay(self):
            return "ok"

        def __del__(self):
            destroyed.append(True)

    nw = NonWeakrefableWithFinalizer()
    capture._register_captured_graph(nw, name="nw", device=dev, stream=SimpleNamespace(cuda_stream=0xB303))
    nw.reset()
    assert nw.resets == 1
    # Native reset restored cleanly for idempotent second call.
    nw.reset()
    assert nw.resets == 2
    del nw
    assert destroyed == [True]


def test_reset_captured_graphs_resets_registered_before_unregistered():
    events = []
    stream = SimpleNamespace(cuda_stream=0xB401)
    dev = capture.torch.device("cuda", 0)
    reg = _TrackedFakeGraph(events)
    capture._register_captured_graph(reg, name="reg", device=dev, stream=stream)

    class FailingUnregistered:
        def reset(self):
            events.append(("unregistered", "reset"))
            raise RuntimeError("unregistered boom")

    with pytest.raises(RuntimeError, match="unregistered boom"):
        capture.reset_captured_graphs([FailingUnregistered(), reg])
    assert events == [("reset", id(reg), 1), ("unregistered", "reset")]
    assert not capture._live_capture_stream_graphs


def test_prepared_model_close_skips_sync_when_sibling_reset_rejected(monkeypatch):
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.model import PreparedModel

    events = []
    _install_tracked_capture_env(monkeypatch, lambda: _TrackedFakeGraph(events))
    stream = SimpleNamespace(cuda_stream=0xB501, wait_stream=lambda v: None, synchronize=lambda: None)
    graphs, _ = capture.capture_forwards(
        {"a": _Forward(), "b": _Forward()},
        {"a": GraphSignature("prefill", 1, 1), "b": GraphSignature("decode", 1, 1)},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )
    syncs = []
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda dev: syncs.append(dev))
    model = PreparedModel(
        device=0,
        graphs={"a": graphs["a"]},
        buffers={
            "frame_index": capture.torch.zeros(1, dtype=capture.torch.int32),
            "submission_sequence": capture.torch.zeros(1, dtype=capture.torch.int64),
            "completion_records": capture.torch.zeros((2, 1, 24), dtype=capture.torch.int64),
        },
        signatures={"a": GraphSignature("prefill", 1, 1)},
        max_active=1,
        server_config={"prefill_chunk_size": 1},
        memory_report={},
        session=SimpleNamespace(close=lambda: None),
    )
    with pytest.raises(capture._SiblingResetRejected, match="b"):
        model.close()
    assert syncs == []
    capture.reset_captured_graphs(graphs)


@pytest.mark.parametrize("weakrefable", [True, False])
def test_failed_multi_graph_capture_on_shared_stream_orphans_partial_graphs_cleanly(monkeypatch, weakrefable):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB300)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0
            self.replay_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            self.replay_calls += 1
            return self.replay_calls

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    existing, _ = capture.capture_forwards(
        {"a": _Forward()},
        {"a": SimpleNamespace(kind="prefill")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    class _FailOnCapture:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("second shared-stream graph boom")

    captured_exc = None
    try:
        capture.capture_forwards(
            {"b1": _Forward(), "b2": _FailOnCapture()},
            {
                "b1": SimpleNamespace(kind="prefill"),
                "b2": SimpleNamespace(kind="decode"),
            },
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )
    except RuntimeError as exc:
        captured_exc = exc

    assert captured_exc is not None and "second shared-stream graph boom" in str(captured_exc)
    # Existing sibling remains intact and replayable; orphaned partial graph is held alive (not reset yet).
    assert existing["a"].replay() == 1
    assert created[1].reset_calls == 0
    assert not capture._invalidated_capture_streams
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()

    # Caller finally: teardown succeeds immediately while captured_exc is still live (no gc.collect()),
    # resetting both existing["a"] and the orphaned partial graph b1 and allowing stream release.
    capture.reset_captured_graphs(existing, drain_device="cuda:0")
    assert created[0].reset_calls == 1
    assert created[1].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._invalidated_capture_streams
    release()
    assert ("destroy", 0xB300) in driver_events


def test_failed_shared_stream_orphan_detached_when_existing_sibling_is_collected(monkeypatch):
    import gc

    events = []
    created = []

    def factory():
        graph = _TrackedFakeGraph(events)
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)
    stream = SimpleNamespace(cuda_stream=0xB305, wait_stream=lambda v: None, synchronize=lambda: None)

    existing, _ = capture.capture_forwards(
        {"a": _Forward()},
        {"a": SimpleNamespace(kind="prefill")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    class _FailSecond:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        capture.capture_forwards(
            {"b1": _Forward(), "b2": _FailSecond()},
            {"b1": SimpleNamespace(kind="prefill"), "b2": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )
    assert capture._orphaned_capture_graphs
    created.clear()
    existing.clear()
    gc.collect()
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._invalidated_capture_streams


@pytest.mark.parametrize("failure_mode", ["retire", "synchronize", "keyboard_interrupt"])
def test_post_registration_and_base_exception_unwind_cleans_fresh_stream(monkeypatch, failure_mode):
    events = []
    created = []

    def factory():
        graph = _TrackedFakeGraph(events)
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)
    stream = SimpleNamespace(cuda_stream=0xB310, wait_stream=lambda v: None, synchronize=lambda: None)

    if failure_mode == "retire":
        class _RetireFailingCompiled:
            cache_hit = False
            capture_allocation_sizes = ()

            def __call__(self):
                return None

            def prepare_capture(self):
                return 0

            def retire_after_capture(self):
                raise RuntimeError("retire boom")

        class _FakeForwardCache:
            def __init__(self, **kwargs):
                pass

            def prepare_many(self, forwards, signatures, **kwargs):
                return {name: _RetireFailingCompiled() for name in forwards}

        monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
        with pytest.raises(RuntimeError, match="retire boom"):
            capture.capture_forwards(
                {"d": _Forward()},
                {"d": SimpleNamespace(kind="decode")},
                session=_session(),
                device="cuda:0",
                stream=stream,
                pool=None,
                compile_decoder=True,
                compile_kinds=("decode",),
            )
    elif failure_mode == "synchronize":
        sync_calls = [0]

        def fail_first_sync(device=None):
            sync_calls[0] += 1
            if sync_calls[0] == 1:
                raise RuntimeError("post-loop sync boom")

        monkeypatch.setattr(capture.torch.cuda, "synchronize", fail_first_sync)
        with pytest.raises(RuntimeError, match="post-loop sync boom"):
            capture.capture_forwards(
                {"d": _Forward()},
                {"d": SimpleNamespace(kind="decode")},
                session=_session(),
                device="cuda:0",
                stream=stream,
                pool=None,
                compile_decoder=False,
            )
    else:
        class _InterruptOnCapture:
            def __init__(self):
                self.calls = 0

            def __call__(self):
                self.calls += 1
                if self.calls >= 2:
                    raise KeyboardInterrupt("user interrupt")

        with pytest.raises(KeyboardInterrupt, match="user interrupt"):
            capture.capture_forwards(
                {"first": _Forward(), "second": _InterruptOnCapture()},
                {
                    "first": SimpleNamespace(kind="prefill"),
                    "second": SimpleNamespace(kind="decode"),
                },
                session=_session(),
                device="cuda:0",
                stream=stream,
                pool=None,
                compile_decoder=False,
            )

    assert created[0].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._invalidated_capture_streams


def test_capture_forwards_fails_fast_on_invalidated_stream_before_warmup(monkeypatch):
    stream = SimpleNamespace(cuda_stream=0xB320, wait_stream=lambda v: None, synchronize=lambda: None)
    key = capture._capture_stream_key("cuda:0", stream)
    capture._invalidated_capture_streams.add(key)
    monkeypatch.setattr(
        capture,
        "_seed_warmup_workspaces",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must fail before warmup")),
    )
    with pytest.raises(RuntimeError, match="awaiting complete teardown"):
        capture.capture_forwards(
            {"d": _Forward()},
            {"d": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )


def test_weak_method_non_callable_property_descriptor_falls_back_cleanly():
    class _PropertyResetGraph:
        def __init__(self):
            self.calls = 0

        def _do_reset(self):
            self.calls += 1

        @property
        def reset(self):
            return self._do_reset

    graph = _PropertyResetGraph()
    wrapped = capture._weak_method(graph, "reset", graph.reset)
    wrapped()
    assert graph.calls == 1


@pytest.mark.parametrize("weakrefable", [True, False])
def test_sibling_gc_with_pinned_orphan_blocks_stream_release_and_recapture(monkeypatch, weakrefable):
    import gc

    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB400)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    existing, _ = capture.capture_forwards(
        {"a": _Forward()},
        {"a": SimpleNamespace(kind="prefill")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    # Trigger post-registration failure in retire_after_capture on the shared stream while holding
    # an external reference (created[1] / captured_exc) to the orphaned graph b1.
    class _RetireFailingCompiled:
        cache_hit = False
        capture_allocation_sizes = ()

        def __call__(self):
            return None

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            raise RuntimeError("shared retire boom")

    class _FakeForwardCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: _RetireFailingCompiled() for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)
    captured_exc = None
    try:
        capture.capture_forwards(
            {"b1": _Forward()},
            {"b1": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=True,
            compile_kinds=("decode",),
        )
    except RuntimeError as exc:
        captured_exc = exc

    assert captured_exc is not None and "shared retire boom" in str(captured_exc)
    pinned_orphan = created[1]
    # Drop surviving sibling "a" un-reset so _forget_graph runs while b1 is still pinned.
    created.clear()
    existing.clear()
    gc.collect()

    # While b1 is still alive, both release() and new capture_forwards() MUST stay rejected.
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()
    assert ("destroy", 0xB400) not in driver_events
    with pytest.raises(RuntimeError, match="awaiting complete teardown"):
        capture.capture_forwards(
            {"fresh": _Forward()},
            {"fresh": SimpleNamespace(kind="prefill")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )

    del pinned_orphan
    del captured_exc
    gc.collect()
    if weakrefable:
        # Weakrefable orphan destruction clears all stream tracking so release() and recapture succeed.
        assert not capture._pending_orphan_destruction
        assert not capture._invalidated_capture_streams
        release()
        assert ("destroy", 0xB400) in driver_events
    else:
        # Non-weakrefable orphan destruction is unobservable once detached: stream stays fail-closed.
        with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
            release()
        assert ("destroy", 0xB400) not in driver_events


@pytest.mark.parametrize("weakrefable", [True, False])
def test_failing_orphan_reset_keeps_stream_invalidated_and_allows_retry_teardown(monkeypatch, weakrefable):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB450)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []
    fail_orphan_once = [True]

    class _FlakyWeakGraph(_TrackedFakeGraph):
        def __init__(self, log, flaky=False):
            super().__init__(log)
            self._flaky = flaky

        def reset(self):
            if self._flaky and fail_orphan_once[0]:
                fail_orphan_once[0] = False
                raise RuntimeError("transient orphan reset failure")
            super().reset()

    class _FlakyNonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self, flaky=False):
            self._flaky = flaky
            self.reset_calls = 0

        def reset(self):
            if self._flaky and fail_orphan_once[0]:
                fail_orphan_once[0] = False
                raise RuntimeError("transient orphan reset failure")
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        flaky = len(created) == 1
        graph = _FlakyWeakGraph(events, flaky=flaky) if weakrefable else _FlakyNonWeakGraph(flaky=flaky)
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    existing, _ = capture.capture_forwards(
        {"a": _Forward()},
        {"a": SimpleNamespace(kind="prefill")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    class _FailSecond:
        def __init__(self):
            self.calls = 0

        def __call__(self):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("second boom")

    with pytest.raises(RuntimeError, match="second boom"):
        capture.capture_forwards(
            {"b1": _Forward(), "b2": _FailSecond()},
            {"b1": SimpleNamespace(kind="prefill"), "b2": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )

    # First reset_captured_graphs resets "a" then fails on orphaned "b1".
    with pytest.raises(RuntimeError, match="transient orphan reset failure"):
        capture.reset_captured_graphs(existing, drain_device="cuda:0")

    # Stream MUST remain invalidated (blocking new captures and release()) until retry succeeds.
    assert capture._orphaned_capture_graphs
    assert capture._invalidated_capture_streams
    with pytest.raises(RuntimeError, match="awaiting complete teardown"):
        capture.capture_forwards(
            {"fresh": _Forward()},
            {"fresh": SimpleNamespace(kind="prefill")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
        )
    with pytest.raises(RuntimeError, match="cannot destroy capture stream"):
        release()

    # Retrying reset_captured_graphs(existing) drains the remaining orphan under _resetting_streams
    # and clears all tracking for both weakrefable and non-weakrefable graphs!
    capture.reset_captured_graphs(existing, drain_device="cuda:0")
    assert created[0].reset_calls == 1
    assert created[1].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._pending_orphan_destruction
    assert not capture._invalidated_capture_streams
    release()
    assert ("destroy", 0xB450) in driver_events



@pytest.mark.parametrize("weakrefable", [True, False])
def test_publication_lock_exit_failure_cleans_up_fresh_stream_captures(monkeypatch, weakrefable):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB460)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    class _CompiledForward:
        capture_allocation_bytes = 0
        capture_allocation_sizes = ()
        carry_allocation_bytes = 0
        cache_hit = False

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            pass

    class _FailingExitLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            assert exc_type is None, f"unexpected inner exception: {exc!r}"
            raise RuntimeError("peer rank failed at publication barrier")

    class _FakeForwardCache:
        def __init__(self, *args, **kwargs):
            pass

        def _publication_lock(self, coordinator, **kwargs):
            return _FailingExitLock()

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: _CompiledForward() for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)

    with pytest.raises(RuntimeError, match="peer rank failed at publication barrier"):
        capture.capture_forwards(
            {"decode": _Forward()},
            {"decode": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=True,
            retain_forwards=False,
        )

    # Fresh-stream captures must be reset and unregistered so stream release and retry stay clean.
    assert len(created) == 1
    assert created[0].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._pending_orphan_destruction
    assert not capture._invalidated_capture_streams
    release()
    assert ("destroy", 0xB460) in driver_events


@pytest.mark.parametrize("weakrefable", [True, False])
def test_publication_lock_exit_failure_orphans_shared_stream_captures(monkeypatch, weakrefable):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB470)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    existing, _ = capture.capture_forwards(
        {"existing": _Forward()},
        {"existing": SimpleNamespace(kind="prefill")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=None,
        compile_decoder=False,
    )

    class _CompiledForward:
        capture_allocation_bytes = 0
        capture_allocation_sizes = ()
        carry_allocation_bytes = 0
        cache_hit = False

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            pass

    class _FailingExitLock:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            assert exc_type is None, f"unexpected inner exception: {exc!r}"
            raise RuntimeError("peer rank failed at shared publication barrier")

    class _FakeForwardCache:
        def __init__(self, *args, **kwargs):
            pass

        def _publication_lock(self, coordinator, **kwargs):
            return _FailingExitLock()

        def prepare_many(self, forwards, signatures, **kwargs):
            return {name: _CompiledForward() for name in forwards}

    monkeypatch.setattr(capture, "ForwardCache", _FakeForwardCache)

    with pytest.raises(RuntimeError, match="peer rank failed at shared publication barrier"):
        capture.capture_forwards(
            {"decode": _Forward()},
            {"decode": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=True,
            retain_forwards=False,
        )

    # Pre-existing sibling stays intact while newly captured graph is orphaned out of live registry.
    assert len(created) == 2
    assert created[0].reset_calls == 0
    assert created[1].reset_calls == 0
    assert capture._orphaned_capture_graphs

    # Caller finally: reset_captured_graphs(existing) succeeds without _SiblingResetRejected
    # and drains both the pre-existing sibling and the orphaned capture cleanly.
    capture.reset_captured_graphs(existing, drain_device="cuda:0")
    assert created[0].reset_calls == 1
    assert created[1].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._pending_orphan_destruction
    assert not capture._invalidated_capture_streams
    release()
    assert ("destroy", 0xB470) in driver_events



@pytest.mark.parametrize("weakrefable", [True, False])
def test_cleanup_partial_capture_persistent_sync_failure_orphans_and_invalidates(
    monkeypatch, weakrefable
):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB480)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    def sticky_sync(device):
        raise RuntimeError("sticky CUDA synchronize error")

    monkeypatch.setattr(capture.torch.cuda, "synchronize", sticky_sync)

    with pytest.raises(RuntimeError, match="sticky CUDA synchronize error") as exc_info:
        capture.capture_forwards(
            {"decode": _Forward()},
            {"decode": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
            retain_forwards=False,
        )

    assert any("partial capture cleanup failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    key = capture._capture_stream_key("cuda:0", stream)
    assert len(created) == 1
    assert created[0].reset_calls == 0
    assert key not in capture._live_capture_stream_graphs
    assert key in capture._orphaned_capture_graphs
    assert len(capture._orphaned_capture_graphs[key]) == 1
    assert key in capture._invalidated_capture_streams
    assert capture._stream_has_pending_teardown(key)

    with pytest.raises(capture._SiblingResetRejected):
        capture._check_capture_stream_available(device="cuda:0", stream=stream)
    with pytest.raises(RuntimeError, match="tracked graphs or teardown state remain active"):
        release()
    assert ("destroy", 0xB480) not in driver_events


@pytest.mark.parametrize("weakrefable", [True, False])
def test_cleanup_partial_capture_keyboard_interrupt_orphans_and_invalidates(
    monkeypatch, weakrefable
):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB490)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []

    class _NonWeakGraph:
        __slots__ = ("__dict__",)

        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            events.append("reset")

        def replay(self):
            return 1

    def factory():
        graph = _TrackedFakeGraph(events) if weakrefable else _NonWeakGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    sync_calls = 0

    def fail_then_interrupt(device):
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise RuntimeError("initial post-capture sync failure")
        raise KeyboardInterrupt("interrupted during partial cleanup")

    monkeypatch.setattr(capture.torch.cuda, "synchronize", fail_then_interrupt)

    with pytest.raises(KeyboardInterrupt, match="interrupted during partial cleanup"):
        capture.capture_forwards(
            {"decode": _Forward()},
            {"decode": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
            retain_forwards=False,
        )

    key = capture._capture_stream_key("cuda:0", stream)
    assert len(created) == 1
    assert created[0].reset_calls == 0
    assert key not in capture._live_capture_stream_graphs
    assert key in capture._orphaned_capture_graphs
    assert len(capture._orphaned_capture_graphs[key]) == 1
    assert key in capture._invalidated_capture_streams
    assert capture._stream_has_pending_teardown(key)

    with pytest.raises(capture._SiblingResetRejected):
        capture._check_capture_stream_available(device="cuda:0", stream=stream)
    with pytest.raises(RuntimeError, match="tracked graphs or teardown state remain active"):
        release()
    assert ("destroy", 0xB490) not in driver_events


def test_cleanup_partial_capture_toctou_sibling_arrival_orphans_without_invalidating(monkeypatch):
    driver_events = _fake_cuda_driver(monkeypatch, handle_start=0xB4A0)
    stream, release = capture._dedicated_capture_stream("cuda:0")
    events = []
    created = []
    external_graphs = []

    def factory():
        graph = _TrackedFakeGraph(events)
        created.append(graph)
        return graph

    monkeypatch.setattr(capture.torch.cuda, "mem_get_info", lambda dev: (1 << 30, 2 << 30))
    monkeypatch.setattr(capture.torch.cuda, "memory_allocated", lambda dev: 0)
    monkeypatch.setattr(capture.torch.cuda, "memory_reserved", lambda dev: 0)
    _install_tracked_capture_env(monkeypatch, factory)

    real_reset = capture.reset_captured_graphs

    def inject_sibling_then_reset(graphs, **kwargs):
        ext = _TrackedFakeGraph(events)
        capture._register_captured_graph(ext, name="external", device="cuda:0", stream=stream)
        external_graphs.append(ext)
        return real_reset(graphs, **kwargs)

    monkeypatch.setattr(capture, "reset_captured_graphs", inject_sibling_then_reset)

    sync_calls = 0

    def fail_first_sync(device):
        nonlocal sync_calls
        sync_calls += 1
        if sync_calls == 1:
            raise RuntimeError("trigger partial cleanup")

    monkeypatch.setattr(capture.torch.cuda, "synchronize", fail_first_sync)

    with pytest.raises(RuntimeError, match="trigger partial cleanup") as exc_info:
        capture.capture_forwards(
            {"decode": _Forward()},
            {"decode": SimpleNamespace(kind="decode")},
            session=_session(),
            device="cuda:0",
            stream=stream,
            pool=None,
            compile_decoder=False,
            retain_forwards=False,
        )

    assert any("partial capture cleanup failed" in note for note in getattr(exc_info.value, "__notes__", ()))
    key = capture._capture_stream_key("cuda:0", stream)
    assert len(created) == 1
    assert len(external_graphs) == 1
    assert created[0].reset_calls == 0
    assert key in capture._live_capture_stream_graphs
    assert list(capture._live_capture_stream_graphs[key].values()) == ["external"]
    assert key in capture._orphaned_capture_graphs
    assert len(capture._orphaned_capture_graphs[key]) == 1
    assert key not in capture._invalidated_capture_streams

    # External sibling stays replayable and later group teardown drains both cleanly.
    external_graphs[0].replay()
    real_reset(external_graphs, drain_device="cuda:0")
    assert external_graphs[0].reset_calls == 1
    assert created[0].reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._pending_orphan_destruction
    assert not capture._invalidated_capture_streams
    release()
    assert ("destroy", 0xB4A0) in driver_events


def test_unreserved_already_reset_owner_cannot_race_active_orphan_drain(monkeypatch):
    import threading

    stream = SimpleNamespace(cuda_stream=0xB4B0)
    events = []
    old_graph = _TrackedFakeGraph(events)
    capture._register_captured_graph(old_graph, name="old", device="cuda:0", stream=stream)
    monkeypatch.setattr(capture.torch.cuda, "synchronize", lambda device: None)
    capture.reset_captured_graphs([old_graph], drain_device="cuda:0")
    assert old_graph.reset_calls == 1
    assert not old_graph._flare_capture_entry.release.alive

    # Reuse the same (device, stream) key while Thread B calls reset_captured_graphs([old_graph])
    # when no orphans exist at reservation time, then pauses in synchronize while Thread A starts
    # actively draining an orphan on that same stream key.
    orphan_entered = threading.Event()
    release_orphan = threading.Event()
    thread_b_done = threading.Event()
    errors = []

    class _BlockingOrphanGraph(_TrackedFakeGraph):
        def reset(self):
            self.reset_calls += 1
            events.append("orphan_reset")
            orphan_entered.set()
            assert release_orphan.wait(timeout=5.0), "timed out waiting to release orphan drain"

    live_graph = _TrackedFakeGraph(events)
    orphan_graph = _BlockingOrphanGraph(events)
    thread_a_holder = []

    def thread_a_drain():
        try:
            capture.reset_captured_graphs([live_graph])
        except BaseException as exc:  # pragma: no cover - surfaced via errors
            errors.append(("thread_a", exc))

    def sync_hook(device):
        # Thread B has finished _reserve_reset([old_owner]) with reserved_keys=().
        # Now populate the reused stream with live_graph + orphan_graph and start Thread A.
        capture._register_captured_graph(live_graph, name="live", device="cuda:0", stream=stream)
        capture._register_captured_graph(orphan_graph, name="orphan", device="cuda:0", stream=stream)
        key = capture._capture_stream_key("cuda:0", stream)
        with capture._capture_stream_lock:
            orphan_owner = orphan_graph._flare_capture_entry
            orphan_owner.release.detach()
            capture._live_capture_stream_graphs[key].pop(orphan_owner.token, None)
            capture._orphaned_capture_graphs.setdefault(key, []).append((orphan_graph, orphan_owner))
        t_a = threading.Thread(target=thread_a_drain)
        thread_a_holder.append(t_a)
        t_a.start()
        assert orphan_entered.wait(timeout=5.0), "Thread A did not enter orphan reset"

    monkeypatch.setattr(capture.torch.cuda, "synchronize", sync_hook)

    def thread_b_idempotent_reset():
        try:
            capture.reset_captured_graphs([old_graph], drain_device="cuda:0")
        except BaseException as exc:  # pragma: no cover - surfaced via errors
            errors.append(("thread_b", exc))
        finally:
            thread_b_done.set()

    t_b = threading.Thread(target=thread_b_idempotent_reset)
    t_b.start()
    assert thread_b_done.wait(timeout=5.0), "Thread B blocked unexpectedly during unreserved pass"
    t_b.join(timeout=5.0)
    # Thread B must NOT have touched orphan_graph while Thread A held _resetting_streams.
    assert orphan_graph.reset_calls == 1

    release_orphan.set()
    thread_a_holder[0].join(timeout=5.0)
    assert not errors, f"unexpected concurrent errors: {errors!r}"
    assert live_graph.reset_calls == 1
    assert orphan_graph.reset_calls == 1
    assert events.count("orphan_reset") == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._pending_orphan_destruction
    assert not capture._invalidated_capture_streams
    assert not capture._resetting_streams



def test_unreserved_single_graph_reset_skips_orphan_drain_when_reservation_empty(monkeypatch):
    stream = SimpleNamespace(cuda_stream=0xB4C0)
    events = []
    old_graph = _TrackedFakeGraph(events)
    capture._register_captured_graph(old_graph, name="old", device="cuda:0", stream=stream)
    old_graph.reset()
    assert old_graph.reset_calls == 1
    assert not old_graph._flare_capture_entry.release.alive

    # Simulate has_orphans == True at _CapturedGraph.reset() fast-path check,
    # then flipping empty before _reserve_reset acquires the lock, then an orphan
    # appearing on the reused key before _reset_stream_orphans is invoked.
    key = capture._capture_stream_key("cuda:0", stream)
    reused_orphan = _TrackedFakeGraph(events)
    capture._register_captured_graph(reused_orphan, name="reused", device="cuda:0", stream=stream)
    reused_owner = reused_orphan._flare_capture_entry
    reused_owner.release.detach()
    capture._live_capture_stream_graphs.pop(key, None)
    capture._orphaned_capture_graphs[key] = [(reused_orphan, reused_owner)]

    real_reserve = capture._reserve_reset

    @contextmanager
    def flip_orphans_during_reserve(owners):
        saved = capture._orphaned_capture_graphs.pop(key, None)
        with real_reserve(owners) as reserved_keys:
            assert reserved_keys == ()
            if saved is not None:
                capture._orphaned_capture_graphs[key] = saved
            yield reserved_keys

    monkeypatch.setattr(capture, "_reserve_reset", flip_orphans_during_reserve)
    old_graph.reset()
    # Unreserved caller must NOT touch the orphan added after empty reservation.
    assert reused_orphan.reset_calls == 0
    assert key in capture._orphaned_capture_graphs

    # A reserved reset on a live sibling still drains the orphan cleanly.
    live_sibling = _TrackedFakeGraph(events)
    capture._register_captured_graph(live_sibling, name="sibling", device="cuda:0", stream=stream)
    monkeypatch.setattr(capture, "_reserve_reset", real_reserve)
    live_sibling.reset()
    assert live_sibling.reset_calls == 1
    assert reused_orphan.reset_calls == 1
    assert not capture._live_capture_stream_graphs
    assert not capture._orphaned_capture_graphs
    assert not capture._invalidated_capture_streams


def test_staged_pool_prime_sizes_avoids_dead_aux_large_buffer_cliff_and_redundant_carry():
    mib = 1 << 20
    kib = 1 << 10

    def fwd(allocs, carry=0, single_segment=None, large_carry=None):
        return SimpleNamespace(
            capture_allocation_sizes=allocs,
            carry_allocation_bytes=carry,
            large_carry_allocation_bytes=large_carry,
            single_segment_allocation_bytes=single_segment,
        )

    # Non-staged catalog or small work (< 32 MiB) skips priming.
    assert capture._staged_pool_prime_sizes({"a": fwd((256 * mib,), carry=0)}, trim_cublas=True) == ()
    assert capture._staged_pool_prime_sizes({"a": fwd((16 * mib,), carry=4 * mib)}, trim_cublas=True) == ()

    # trim_cublas=True omits the 32 MiB stream-workspace prime; trim_cublas=False keeps it.
    same_fwd = {"prefill": fwd((250 * mib, 472 * mib), carry=52 * mib, single_segment=774 * mib)}
    assert capture._staged_pool_prime_sizes(same_fwd, trim_cublas=True) == (472 * mib, 52 * mib)
    assert capture._staged_pool_prime_sizes(same_fwd, trim_cublas=False) == (472 * mib, 52 * mib, 32 * mib)

    # Small-pool carry (<= 1 MiB) omits _carry while still priming _work for ascending stages.
    small_carry = {"prefill": fwd((128 * mib, 400 * mib), carry=mib, single_segment=528 * mib)}
    assert capture._staged_pool_prime_sizes(small_carry, trim_cublas=True) == (400 * mib,)
    assert capture._staged_pool_prime_sizes(small_carry, trim_cublas=False) == (400 * mib, 32 * mib)

    # Multi-small-carry forward (e.g. 2x 768 KiB = 1.5 MiB aggregate, 0 B large-pool carry)
    # reserves no 10 MiB large carry segment when large_carry_allocation_bytes is populated.
    multi_small_carry = {
        "prefill": fwd(
            (300 * mib, 768 * kib, 768 * kib, 100 * mib),
            carry=1536 * kib,
            large_carry=0,
            single_segment=400 * mib,
        )
    }
    assert capture._staged_pool_prime_sizes(multi_small_carry, trim_cublas=True) == (300 * mib,)
    assert capture._staged_pool_prime_sizes(multi_small_carry, trim_cublas=False) == (300 * mib, 32 * mib)

    # Carry in (1 MiB, 10 MiB) clamps up to 10 MiB (kMinLargeAlloc) to avoid the 20 MiB kLargeBuffer cliff.
    mid_carry = {"prefill": fwd((128 * mib, 400 * mib), carry=8 * mib, single_segment=536 * mib)}
    assert capture._staged_pool_prime_sizes(mid_carry, trim_cublas=True) == (400 * mib, 10 * mib)
    assert capture._staged_pool_prime_sizes(mid_carry, trim_cublas=False) == (400 * mib, 10 * mib, 32 * mib)

    # Cross-forward catalog: monolithic 794 MiB + staged forward whose single_segment <= 794 MiB
    # drops the 52 MiB carry prime when trim_cublas=True, but retains it when trim_cublas=False
    # so live carries cannot occupy the 32 MiB cuBLAS aux segment and split prime_work.
    mono_plus_staged = {
        "mono": fwd((794 * mib,), carry=0),
        "staged": fwd((280 * mib, 320 * mib), carry=52 * mib, single_segment=694 * mib),
    }
    assert capture._staged_pool_prime_sizes(mono_plus_staged, trim_cublas=True) == (794 * mib,)
    assert capture._staged_pool_prime_sizes(mono_plus_staged, trim_cublas=False) == (794 * mib, 52 * mib, 32 * mib)

    # Regression for trim_cublas=False aux displacement: mono=256 MiB + staged with 16 MiB carry
    # (18 MiB with slack) and single_segment=216 <= 256 must keep the 18 MiB carry segment under
    # trim_cublas=False so carry does not split the 32 MiB aux segment before body's first torch.mm.
    aux_displacement = {
        "mono": fwd((256 * mib,), carry=0),
        "staged": fwd((40 * mib, 16 * mib, 80 * mib, 160 * mib), carry=18 * mib, large_carry=18 * mib, single_segment=216 * mib),
    }
    assert capture._staged_pool_prime_sizes(aux_displacement, trim_cublas=True) == (256 * mib,)
    assert capture._staged_pool_prime_sizes(aux_displacement, trim_cublas=False) == (256 * mib, 18 * mib, 32 * mib)

    # Cross-forward catalog: mono_stage (794 MiB + 4 MiB suffix carry, single_segment=838 > 794)
    # + smaller staged prefill (52 MiB carry, single_segment=694 <= 794) primes only (794, 10).
    mono_suffix_plus_staged = {
        "mono_suf": fwd((794 * mib, 2 * mib, 2 * mib, 30 * mib), carry=4 * mib, single_segment=838 * mib),
        "staged": fwd((280 * mib, 320 * mib), carry=52 * mib, single_segment=694 * mib),
    }
    assert capture._staged_pool_prime_sizes(mono_suffix_plus_staged, trim_cublas=True) == (794 * mib, 10 * mib)

    # Missing single_segment_allocation_bytes (None) conservatively retains the carry prime.
    unknown_single = {
        "mono": fwd((794 * mib,), carry=0),
        "staged": SimpleNamespace(capture_allocation_sizes=(280 * mib,), carry_allocation_bytes=52 * mib),
    }
    assert capture._staged_pool_prime_sizes(unknown_single, trim_cublas=True) == (794 * mib, 52 * mib)


@pytest.mark.parametrize("trim_cublas", [True, False])
def test_capture_forwards_primes_disjoint_segments_once_respecting_trim_cublas(monkeypatch, trim_cublas):
    stream, warm, _, _ = _capture_streams(monkeypatch)
    mib = 1 << 20
    priming_events = []
    in_capture = {"active": False}

    class _FakeGraph:
        def __init__(self, *args, **kwargs):
            pass

        def reset(self):
            pass

        def replay(self):
            pass

    @contextmanager
    def fake_graph_ctx(graph, *, pool=None, stream=None):
        in_capture["active"] = True
        try:
            yield
        finally:
            in_capture["active"] = False

    class _TrackedTensor:
        def __init__(self, size):
            self.size = size
            priming_events.append(("alloc", size))

        def __del__(self):
            priming_events.append(("free", self.size))

    real_empty = capture.torch.empty

    def fake_empty(shape, *args, **kwargs):
        if in_capture["active"] and kwargs.get("dtype") == capture.torch.uint8 and len(shape) == 1:
            return _TrackedTensor(int(shape[0]))
        return real_empty(shape, *args, **kwargs)

    class _CompiledStub:
        def __init__(self, sizes, carry, single_segment):
            self.capture_allocation_sizes = sizes
            self.carry_allocation_bytes = carry
            self.single_segment_allocation_bytes = single_segment
            self.cache_hit = True

        def prepare_capture(self):
            return 0

        def retire_after_capture(self):
            pass

        def __call__(self):
            priming_events.append(("forward", max(self.capture_allocation_sizes)))

    class _FakeCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, forwards, signatures, **kwargs):
            return {
                "big": _CompiledStub((128 * mib,), 0, None),
                "staged": _CompiledStub((40 * mib, 48 * mib), 8 * mib, 140 * mib),
            }

    monkeypatch.setattr(capture, "ForwardCache", _FakeCache)
    monkeypatch.setattr(capture, "capture_graph", lambda *, retain_graphs=False: _FakeGraph())
    monkeypatch.setattr(capture.torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(capture.torch, "empty", fake_empty)
    monkeypatch.setattr(capture, "_should_trim_cublas_workspaces", lambda storage, pool: trim_cublas)
    monkeypatch.setattr(capture, "_cuda_memory_snapshot", lambda device: [])
    monkeypatch.setattr(capture, "_has_live_captured_workspaces", lambda *a, **kw: False)
    monkeypatch.setattr(capture, "_clear_warmup_cublas_workspaces", lambda *a, **kw: True)
    monkeypatch.setattr(capture, "_seed_capture_cublas_workspaces", lambda *a, **kw: None)
    monkeypatch.setattr(capture, "_record_captured_pool", lambda *a, **kw: None)

    storage = SimpleNamespace(
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        cublas_workspace_pool=lambda: SimpleNamespace(id=(0, 99)),
        graph_pool=SimpleNamespace(id=(0, 7)),
    )
    graphs, _ = capture.capture_forwards(
        {"big": _Forward(), "staged": _Forward()},
        {"big": SimpleNamespace(kind="prefill"), "staged": SimpleNamespace(kind="decode")},
        session=_session(),
        device="cuda:0",
        stream=stream,
        pool=(0, 7),
        warmup_storage=storage,
        compile_decoder=True,
    )
    try:
        expected_primes = [128 * mib, 10 * mib] if trim_cublas else [128 * mib, 10 * mib, 32 * mib]
        first_fwd_idx = priming_events.index(("forward", 128 * mib))
        # All priming tensors are allocated live together and freed before the first forward runs.
        allocs_before = [ev[1] for ev in priming_events[:first_fwd_idx] if ev[0] == "alloc"]
        frees_before = [ev[1] for ev in priming_events[:first_fwd_idx] if ev[0] == "free"]
        assert allocs_before == expected_primes
        assert sorted(frees_before) == sorted(expected_primes)
        assert [ev for ev in priming_events[:len(expected_primes)]] == [("alloc", sz) for sz in expected_primes]
        # Priming happens only once, never on subsequent captured graphs.
        assert not [ev for ev in priming_events[first_fwd_idx:] if ev[0] == "alloc"]
    finally:
        capture.reset_captured_graphs(graphs)
