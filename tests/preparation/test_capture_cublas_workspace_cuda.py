# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured graphs bind their cuBLASLt workspace from recorded storage.

Warmups and pre-capture callbacks run on a dedicated stream because
PyTorch caches one cuBLASLt workspace per (handle, stream). Keeping
their workspaces off the capture stream leaves the capture stream's
cache empty, so the first capture allocates its workspace inside the
recording pool and the cache retains it for every later call into the
pool. The test uses plain MemPools for transient storage and the
shared graph pool handle so it needs no package-export resources.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")


def _pool_segments(pool):
    target = tuple(pool)
    return [
        segment
        for segment in torch.cuda.memory_snapshot(include_traces=False)
        if tuple(segment.get("segment_pool_id", ())) == target
    ]


def _active_pool_blocks(pool):
    return {block["address"]: block
            for segment in _pool_segments(pool)
            for block in segment["blocks"]
            if block["state"] == "active_allocated"}


def test_first_capture_binds_workspace_from_the_recording_pool():
    from ignition.preparation import capture as _capture
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.execution import GraphSignature

    torch.cuda.set_device(0)
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        source = torch.randn((512, 512), device="cuda").bfloat16()
        weight = torch.randn((512, 512), device="cuda").bfloat16()
        expected = torch.mm(source, weight)
        output = torch.empty_like(source)

        def forward():
            torch.mm(source, weight, out=output)

        pool = torch.cuda.graph_pool_handle()
        session = SimpleNamespace(capture=nullcontext)

        transients = []

        def capture(stream, before_run=None):
            # Each call owns a separate transient pool, matching the
            # per-preparation lifetime of production transient storage.
            transient = torch.cuda.MemPool()
            transients.append(transient)
            storage = SimpleNamespace(
                transient=lambda: torch.cuda.use_mem_pool(transient))
            return capture_forwards(
                {"decode": forward}, {"decode": GraphSignature("decode", 1, 1)},
                session=session, device=0, stream=stream, pool=pool,
                warmup_storage=storage, compile_decoder=False, before_run=before_run)

        graphs = []
        stream = torch.cuda.Stream()
        first_call, _ = capture(stream)
        graphs.append(first_call)
        try:
            # The forward allocates nothing itself, so an active block in the
            # shared graph pool can only be the captured cuBLASLt workspace.
            # If warmups ran on the capture stream, the graph would keep the
            # transient warmup workspace's address and the pool would stay
            # empty.
            first = _active_pool_blocks(pool)
            assert first, ("no cuBLASLt workspace was recorded in "
                           "the captured graph pool")

            # Later calls into the same pool must not free the workspace
            # earlier graphs still reference, whether they capture on the
            # same or a different stream, and a before_run callback that
            # invokes BLAS must not contaminate the capture stream.
            same_stream, _ = capture(stream)
            graphs.append(same_stream)
            other_stream, _ = capture(torch.cuda.Stream(),
                                      before_run=lambda _: torch.mm(source, weight, out=output))
            graphs.append(other_stream)
            # Warmup workspaces are seeded in a dedicated pool owned by
            # the capture module, so no transient pool may hold a live
            # workspace allocation, and the seed must be verifiably
            # resident there rather than in any caller's storage.
            for transient in transients:
                assert not _active_pool_blocks(transient.id), (
                    "a warmup workspace remained in transient storage")
            seeded = _active_pool_blocks(_capture._warmup_pools[0].id)
            assert seeded, "no seeded workspace was recorded in the dedicated warmup pool"
            # The warmup stream must be outside torch.cuda.Stream's
            # round-robin pool: a later pool stream can alias an earlier
            # one, and a capture stream aliasing the warmup stream would
            # reintroduce the defect.
            warm = _capture._warmup_stream(0)
            pool_streams = [torch.cuda.Stream() for _ in range(40)]
            assert warm.cuda_stream not in {
                stream.cuda_stream for stream in pool_streams}, (
                "the warmup stream aliases a torch.cuda.Stream pool entry")
            remaining = _active_pool_blocks(pool)
            assert set(first) <= set(remaining), (
                "a later capture freed the workspace of an earlier graph")
            output.zero_()
            first_call["decode"].replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected)
        finally:
            _capture.reset_captured_graphs(
                [graph for call in graphs for graph in call.values()]
            )
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)


def test_export_warmup_pool_seeds_workspace_inside_core_storage(tmp_path):
    """Run export warmup seeding in an isolated subprocess against real CoreStorage.

    Subprocess isolation avoids both process-singleton CoreStorage arena reuse
    and cross-test sharing of capture._warmup_streams[0] / cuBLASLt cache state.
    """
    from pathlib import Path
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.preparation.test_capture_cublas_workspace_cuda import check_export_warmup_pool; "
            "check_export_warmup_pool(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_export_warmup_pool(tmp_path):
    from ignition.preparation import capture as _capture
    from ignition.preparation.capture import capture_forwards
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import Allocation, RuntimeCore

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        previous_blas = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library("cublaslt")
        try:
            storage = CoreStorage()
            with storage:
                source = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                weight = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
                output = torch.empty_like(source)
                frame = torch.zeros(1, device="cuda", dtype=torch.int32)
                sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
                records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

                def forward():
                    torch.mm(source, weight, out=output)

                stream = torch.cuda.Stream()
                graphs, _ = capture_forwards(
                    {"decode": forward},
                    {"decode": GraphSignature("decode", 1, 1)},
                    session=SimpleNamespace(capture=nullcontext),
                    device=0,
                    stream=stream,
                    pool=storage.graph_pool.id,
                    warmup_storage=storage,
                    retain_graphs=True,
                    compile_decoder=False,
                )
                try:
                    # Export seeding must use CoreStorage.warmup_pool(), not the unmanaged module pool.
                    assert not _capture._warmup_pools
                    warmup_pool = storage.warmup_pool()
                    assert warmup_pool.id in storage._preparation_pools
                    assert _active_pool_blocks(warmup_pool.id), (
                        "seeded cuBLASLt workspace did not land inside CoreStorage.warmup_pool()"
                    )
                    warmup_segments = _pool_segments(warmup_pool.id)
                    assert warmup_segments
                    mappings = list(storage.mappings.values())
                    for segment in warmup_segments:
                        addr = segment["address"]
                        size = segment["total_size"]
                        assert any(
                            m.address <= addr and addr + size <= m.address + m.nbytes
                            for m in mappings
                        ), f"warmup segment {addr:#x}+{size} fell outside CoreStorage.mappings"
                    ws_pool = storage.cublas_workspace_pool()
                    assert ws_pool.id in storage._preparation_pools
                    ws_blocks = _active_pool_blocks(ws_pool.id)
                    assert ws_blocks, (
                        "captured graph did not bind cuBLASLt workspace in storage.cublas_workspace_pool()"
                    )
                    # Multi-call capture_forwards regression (Blocker 2): Call 1 left 0 B in
                    # graph_pool and live workspace only in cublas_workspace_pool(). A second
                    # capture_forwards into the same storage.graph_pool on a new stream must NOT
                    # clear/unmap Call 1's workspace, and Call 1's captured graph must replay
                    # cleanly afterward with exact numerical output.
                    ws_addrs_before = set(ws_blocks)
                    output2 = torch.empty_like(source)
                    stream2 = torch.cuda.Stream()
                    graphs2, _ = capture_forwards(
                        {"decode2": lambda: torch.mm(source, weight, out=output2)},
                        {"decode2": GraphSignature("decode", 1, 1)},
                        session=SimpleNamespace(capture=nullcontext),
                        device=0,
                        stream=stream2,
                        pool=storage.graph_pool.id,
                        warmup_storage=storage,
                        retain_graphs=True,
                        compile_decoder=False,
                    )
                    try:
                        ws_blocks_after = _active_pool_blocks(ws_pool.id)
                        assert ws_addrs_before <= set(ws_blocks_after), (
                            f"second capture_forwards freed/unmapped Call 1 workspaces: "
                            f"{ws_addrs_before} vs {set(ws_blocks_after)}"
                        )
                        source.fill_(0.25)
                        weight.fill_(0.5)
                        output.zero_()
                        output2.zero_()
                        torch.cuda.synchronize()
                        graphs["decode"].replay()
                        graphs2["decode2"].replay()
                        torch.cuda.synchronize()
                        expected = torch.mm(source, weight)
                        assert torch.allclose(output, expected, atol=1e-2, rtol=1e-2)
                        assert torch.allclose(output2, expected, atol=1e-2, rtol=1e-2)
                    finally:
                        for graph in graphs2.values():
                            graph.reset()
                    ws_segments = _pool_segments(ws_pool.id)
                    assert ws_segments
                    # Exercise real _cublas_workspace_sizes() on live CUDA without monkeypatching.
                    ws_sizes = _capture._cublas_workspace_sizes()
                    if ws_sizes:
                        assert any(b["requested_size"] in ws_sizes for b in ws_blocks.values()), (
                            f"live cublas_workspace_pool blocks {[b['requested_size'] for b in ws_blocks.values()]} "
                            f"did not match _cublas_workspace_sizes()={ws_sizes}"
                        )
                    buffers = dict(
                        source=source,
                        weight=weight,
                        output=output,
                        frame_index=frame,
                        submission_sequence=sequence,
                        completion_records=records,
                    )
                    bundle = PreparedExecution(
                        device=0,
                        graphs=graphs,
                        buffers=buffers,
                        max_active=1,
                        signatures={"decode": GraphSignature("decode", 1, 1, ("source",))},
                    )
                    allocations = [
                        Allocation(name, tensor.data_ptr(), tensor.nbytes)
                        for name, tensor in buffers.items()
                    ]
                    allocations.extend(
                        Allocation(
                            f"graph-pool-{index}",
                            segment["address"],
                            segment["total_size"],
                        )
                        for index, segment in enumerate(_pool_segments(storage.graph_pool.id))
                    )
                    allocations.extend(
                        Allocation(
                            f"cublas-ws-pool-{index}",
                            segment["address"],
                            segment["total_size"],
                        )
                        for index, segment in enumerate(ws_segments)
                    )
                    # Verify cublas_workspace_pool() segments are exported as initialize="zero"
                    # (not archived as "snapshot" scratch bytes) when passed in zero_ranges.
                    zero_ranges = [
                        (segment["address"], segment["total_size"])
                        for segment in ws_segments
                    ]
                    package = RuntimeCore(
                        allocations=allocations,
                        modules={},
                        kernels=(),
                        recorder=images.native,
                        owners=(bundle, storage),
                    )
                    package.write(
                        tmp_path / "rank.json",
                        bundle.graphs,
                        execution=bundle.export_manifest(),
                        sources=True,
                        zero_ranges=zero_ranges,
                    )
                    import json

                    manifest = json.loads((tmp_path / "rank.json").read_text())
                    rank_allocs = manifest["index"]["ranks"][0]["allocations"]
                    ws_allocs = [
                        a for a in rank_allocs if a["name"].startswith("cublas-ws-pool-")
                    ]
                    assert ws_allocs and all(
                        a["file"] is None and not a["data_spans"] for a in ws_allocs
                    ), (
                        f"cublas_workspace_pool allocations must export as zero (no snapshot file/spans), got {ws_allocs}"
                    )
                finally:
                    for graph in graphs.values():
                        graph.reset()
        finally:
            torch.backends.cuda.preferred_blas_library(previous_blas)


def test_isolated_capture_stream_preserves_sibling_workspace_across_reset():
    from ignition.preparation.capture import (
        _dedicated_capture_stream,
        capture_forwards,
        close_captured_graphs,
        isolated_capture_stream,
    )
    from ignition.preparation.execution import GraphSignature

    previous_device = torch.cuda.current_device()
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.cuda.set_device(0)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        source = torch.randn((512, 512), device="cuda").bfloat16()
        weight = torch.randn((512, 512), device="cuda").bfloat16()
        expected = torch.mm(source, weight)
        serving_output = torch.empty_like(source)
        isolated_output = torch.empty_like(source)

        graph_pool = torch.cuda.MemPool()
        pool = graph_pool.id
        session = SimpleNamespace(capture=nullcontext)
        transients = []

        def capture_group(name, forward, stream):
            transient = torch.cuda.MemPool()
            transients.append(transient)
            storage = SimpleNamespace(transient=lambda: torch.cuda.use_mem_pool(transient))
            return capture_forwards(
                {name: forward},
                {name: GraphSignature("decode", 1, 1)},
                session=session,
                device=0,
                stream=stream,
                pool=pool,
                warmup_storage=storage,
                compile_decoder=False,
            )

        # Use a dedicated raw serving stream so earlier tests in the process cannot
        # have left a cached cuBLASLt workspace on a round-robin pool slot.
        serving_stream, release_serving = _dedicated_capture_stream(0)
        serving_graphs = None
        isolated_graphs = None
        release_isolated = None
        isolated_exited = False
        try:
            serving_graphs, _ = capture_group(
                "serving", lambda: torch.mm(source, weight, out=serving_output), serving_stream
            )
            serving_blocks = _active_pool_blocks(pool)
            assert serving_blocks, "no cuBLASLt workspace was recorded for the serving stream"

            serving_output.zero_()
            serving_graphs["serving"].replay()
            torch.cuda.synchronize(0)
            pre_reset_output = serving_output.clone()
            torch.testing.assert_close(pre_reset_output, expected)

            with isolated_capture_stream(0, serving_stream) as (isolated_stream, release_isolated):
                assert isolated_stream.cuda_stream != serving_stream.cuda_stream
                isolated_graphs, _ = capture_group(
                    "isolated",
                    lambda: torch.mm(source, weight, out=isolated_output),
                    isolated_stream,
                )
            isolated_exited = True

            both_blocks = _active_pool_blocks(pool)
            assert set(serving_blocks) < set(both_blocks), (
                "isolated capture did not bind its own cuBLASLt workspace in the shared pool"
            )

            def retire_isolated():
                nonlocal release_isolated
                release_isolated = None

            isolated_released = []

            def counted_release_isolated():
                release_isolated()
                isolated_released.append(True)

            close_captured_graphs(
                0,
                isolated_graphs,
                clear_owners=lambda: None,
                release_stream=counted_release_isolated,
                on_reset_error=retire_isolated,
            )
            release_isolated = None
            assert isolated_released == [True], "isolated capture stream handle was not destroyed"

            remaining = _active_pool_blocks(pool)
            assert set(remaining) == set(serving_blocks), (
                "resetting an isolated capture group must free only the isolated workspace "
                "and preserve the serving stream's cuBLASLt workspace"
            )

            # Apply 32 MiB allocation pressure on serving_stream inside graph_pool so
            # any erroneously freed serving workspace block is eligible for reuse and overwrite.
            with torch.cuda.stream(serving_stream), torch.cuda.use_mem_pool(graph_pool):
                scratch = torch.full((8 * 1024 * 1024,), 0x7F, dtype=torch.int32, device="cuda")
                serving_stream.synchronize()
                del scratch

            serving_output.zero_()
            serving_graphs["serving"].replay()
            torch.cuda.synchronize(0)
            assert torch.equal(serving_output, pre_reset_output)

            # Verify eager BLAS remains healthy after explicit cuStreamDestroy.
            eager_after_destroy = torch.mm(source, weight)
            torch.cuda.synchronize(0)
            torch.testing.assert_close(eager_after_destroy, expected)
        finally:
            if isolated_graphs:
                def _retire_isolated():
                    nonlocal release_isolated
                    release_isolated = None

                close_captured_graphs(
                    0,
                    isolated_graphs,
                    clear_owners=lambda: None,
                    release_stream=release_isolated if isolated_exited else None,
                    on_reset_error=_retire_isolated,
                )
                release_isolated = None
            if serving_graphs:
                def _retire_serving():
                    nonlocal release_serving
                    release_serving = None

                close_captured_graphs(
                    0,
                    serving_graphs,
                    clear_owners=lambda: None,
                    release_stream=release_serving,
                    on_reset_error=_retire_serving,
                )
                release_serving = None
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)
        torch.cuda.set_device(previous_device)


def test_core_storage_transient_clears_cublas_pre_capture_and_preserves_captured_replay():
    """Verify real GPU cuBLAS transient exit before capture and replay safety after capture."""
    import subprocess
    import sys

    script = """
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from ignition.preparation.capture import capture_forwards
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.execution import GraphSignature

torch.cuda.set_device(0)
previous_blas = torch.backends.cuda.preferred_blas_library()
torch.backends.cuda.preferred_blas_library("cublaslt")
storage = CoreStorage(device=0)
try:
    a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
    expected = torch.mm(a, b)
    torch.cuda.synchronize(0)

    # 1) Pre-capture: cuBLAS matmul on a fresh stream inside CoreStorage.transient()
    # lazily caches a 32 MiB cuBLASLt workspace in the transient pool; exit clears it cleanly.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    pre_stream = torch.cuda.Stream(device=0)
    with storage.transient(), torch.cuda.stream(pre_stream):
        out = torch.mm(a, b)
        pre_stream.synchronize()
        torch.testing.assert_close(out, expected)
        del out
    del pre_stream

    # 2) Pre-capture retain_transient_backing() teardown also clears ephemeral cuBLAS workspaces.
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    retain_stream = torch.cuda.Stream(device=0)
    with storage.retain_transient_backing():
        with storage.transient(), torch.cuda.stream(retain_stream):
            out = torch.mm(a, b)
            retain_stream.synchronize()
            torch.testing.assert_close(out, expected)
            del out
    del retain_stream

    # 3) Post-capture replay safety: capture a cuBLAS graph with warmup_storage=None into a
    # separate graph pool (leaving storage._cublas_workspace_pool is None). A later transient()
    # exit with a pinned cuBLAS workspace on another stream must NOT call global clear and must
    # preserve the captured graph's replay accuracy even under subsequent allocation pressure.
    cap_out = torch.empty_like(expected)
    cap_pool = torch.cuda.graph_pool_handle()
    cap_stream = torch.cuda.Stream(device=0)
    session = SimpleNamespace(capture=nullcontext)
    graphs, _ = capture_forwards(
        {"decode": lambda: torch.mm(a, b, out=cap_out)},
        {"decode": GraphSignature("decode", 1, 1)},
        session=session,
        device=0,
        stream=cap_stream,
        pool=cap_pool,
        warmup_storage=None,
        compile_decoder=False,
    )
    assert storage._cublas_workspace_pool is None
    cap_out.zero_()
    graphs["decode"].replay()
    torch.cuda.synchronize(0)
    torch.testing.assert_close(cap_out, expected)

    post_stream = torch.cuda.Stream(device=0)
    err = None
    try:
        with storage.transient(), torch.cuda.stream(post_stream):
            tmp = torch.mm(a, b)
            post_stream.synchronize()
            del tmp
    except RuntimeError as exc:
        err = str(exc)
    assert err is not None and "live captured workspaces" in err, err
    del post_stream

    # Apply allocation pressure and verify captured graph replay remains exact.
    pressure = torch.full((8 * 1024 * 1024,), 0x5A, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize(0)
    del pressure
    cap_out.zero_()
    graphs["decode"].replay()
    torch.cuda.synchronize(0)
    torch.testing.assert_close(cap_out, expected)
    del graphs
finally:
    storage.close()
    torch.backends.cuda.preferred_blas_library(previous_blas)
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)


def test_sibling_graph_reset_guard_preserves_live_sibling_workspace_on_shared_stream():
    from ignition.preparation.capture import (
        _dedicated_capture_stream,
        capture_forwards,
        close_captured_graphs,
        reset_captured_graphs,
    )
    from ignition.preparation.execution import GraphSignature

    previous_device = torch.cuda.current_device()
    previous_blas = torch.backends.cuda.preferred_blas_library()
    torch.cuda.set_device(0)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    try:
        source = torch.randn((512, 512), device="cuda").bfloat16()
        weight = torch.randn((512, 512), device="cuda").bfloat16()
        expected = torch.mm(source, weight)
        out_a = torch.empty_like(source)
        out_b = torch.empty_like(source)
        graph_pool = torch.cuda.MemPool()
        transient = torch.cuda.MemPool()
        storage = SimpleNamespace(transient=lambda: torch.cuda.use_mem_pool(transient))
        session = SimpleNamespace(capture=nullcontext)

        shared_stream, release_shared = _dedicated_capture_stream(0)
        graphs = None
        capture_failed = False
        try:
            try:
                graphs, _ = capture_forwards(
                    {
                        "first": lambda: torch.mm(source, weight, out=out_a),
                        "second": lambda: torch.mm(source, weight, out=out_b),
                    },
                    {
                        "first": GraphSignature("decode", 1, 1),
                        "second": GraphSignature("decode", 1, 1),
                    },
                    session=session,
                    device=0,
                    stream=shared_stream,
                    pool=graph_pool.id,
                    warmup_storage=storage,
                    compile_decoder=False,
                )
            except BaseException:
                capture_failed = True
                raise
            blocks_before = _active_pool_blocks(graph_pool.id)
            assert blocks_before, "shared stream capture must allocate cuBLASLt workspace in graph pool"

            # Direct reset of one sibling while the other is live must fail closed.
            with pytest.raises(RuntimeError, match="second"):
                graphs["first"].reset()
            # Partial close must also fail closed without disturbing the workspace.
            with pytest.raises(RuntimeError, match="second"):
                close_captured_graphs(0, {"first": graphs["first"]}, clear_owners=lambda: None)

            assert set(blocks_before) <= set(_active_pool_blocks(graph_pool.id))
            with torch.cuda.stream(shared_stream), torch.cuda.use_mem_pool(graph_pool):
                scratch = torch.full((8 * 1024 * 1024,), 0x7F, dtype=torch.int32, device="cuda")
                shared_stream.synchronize()
                del scratch

            out_b.zero_()
            graphs["second"].replay()
            torch.cuda.synchronize(0)
            torch.testing.assert_close(out_b, expected)

            # Resetting both siblings together succeeds and clears the stream group cleanly.
            reset_captured_graphs(graphs)
            graphs = None
            release_shared()
            release_shared = None
        finally:
            if graphs:
                close_captured_graphs(
                    0,
                    graphs,
                    clear_owners=lambda: None,
                    release_stream=release_shared,
                )
            elif release_shared is not None and not capture_failed:
                release_shared()
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)
        torch.cuda.set_device(previous_device)
