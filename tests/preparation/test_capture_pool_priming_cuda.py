# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Staged capture pool priming avoids dead cuBLAS aux, 20 MiB large-buffer rounding, and redundant carry."""

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)

MIB = 1 << 20


def _pool_segment_sizes_mib(pool_id):
    target = tuple(pool_id)
    segs = [
        seg
        for seg in torch.cuda.memory_snapshot(include_traces=False)
        if tuple(seg.get("segment_pool_id", ())) == target
    ]
    return sorted((seg["total_size"] // MIB for seg in segs), reverse=True)


class _StageBound:
    """Minimal compiled stage template stub executing real GPU allocations and arithmetic."""

    def __init__(self, fn, allocs):
        self._fn = fn
        self.capture_allocation_sizes = tuple(allocs)
        self.cache_hit = True

    def run_for(self, owner, args=None):
        return self._fn() if args is None else self._fn(args)

    def prepare_capture(self):
        return 0

    def retire_after_capture(self):
        pass


class _MonoBound:
    """Minimal monolithic compiled forward stub executing real GPU allocations and arithmetic."""

    def __init__(self, fn, allocs):
        self._fn = fn
        self.capture_allocation_sizes = tuple(allocs)
        self.carry_allocation_bytes = 0
        self.cache_hit = True

    def __call__(self):
        return self._fn()

    def prepare_capture(self):
        return 0

    def retire_after_capture(self):
        pass


def _make_composite(stages, templates):
    from ignition.preparation.aot import (
        CompiledCompositeForward,
        _composite_carry_bytes,
        _composite_single_segment_bytes,
    )

    allocs = tuple(size for bound in templates.values() for size in bound.capture_allocation_sizes)
    return CompiledCompositeForward(
        owner=object(),
        stages=tuple(stages),
        templates=templates,
        cache_hit=True,
        capture_allocation_sizes=allocs,
        carry_allocation_bytes=_composite_carry_bytes(stages, templates),
        large_carry_allocation_bytes=_composite_carry_bytes(stages, templates, large_only=True),
        single_segment_allocation_bytes=_composite_single_segment_bytes(stages, templates),
    )


def _run_capture_with_compiled(compiled_map, *, storage, pool, stream):
    from ignition.preparation import capture as _capture
    from ignition.preparation.execution import GraphSignature

    class _StubCache:
        def __init__(self, **kwargs):
            pass

        def prepare_many(self, forwards, signatures, **kwargs):
            return compiled_map

    prev_cache = _capture.ForwardCache
    _capture.ForwardCache = _StubCache
    try:
        functions = {name: (lambda: None) for name in compiled_map}
        signatures = {name: GraphSignature("prefill", 1, 1) for name in compiled_map}
        return _capture.capture_forwards(
            functions,
            signatures,
            session=SimpleNamespace(capture=nullcontext, namespace=SimpleNamespace(to_dict=lambda: {})),
            device=0,
            stream=stream,
            pool=pool,
            warmup_storage=storage,
            compile_decoder=True,
            retain_graphs=storage is not None and hasattr(storage, "mappings"),
        )
    finally:
        _capture.ForwardCache = prev_cache


def _build_staged_pipeline(device, *, work_sizes_mib, carry_sizes_mib, a, b, out_mm, out_val,
                           small_begin=True):
    """Build a real staged CompiledCompositeForward with ascending work pools, carry, and cuBLAS mm."""
    from ignition.preparation.aot import CompiledStage

    w_stem, w_body, w_tail = work_sizes_mib
    stages = []
    templates = {}

    if small_begin:
        s_begin = CompiledStage("begin", object(), None, writes=(("meta", 1),))

        def run_begin():
            meta = torch.empty((64 * 1024,), dtype=torch.uint8, device=device)
            meta.fill_(3)
            return (meta,)

        stages.append(s_begin)
        templates[s_begin.template_key] = _StageBound(run_begin, (64 * 1024,))

    s_stem = CompiledStage(
        "stem",
        object(),
        example_args=() if small_begin else None,
        reads=("meta",) if small_begin else None,
        writes=(("carry", len(carry_sizes_mib)),),
    )

    def run_stem(args=None):
        work = torch.empty((w_stem * MIB,), dtype=torch.uint8, device=device)
        work[:16].fill_(1)
        torch.mm(a, b, out=out_mm)
        carries = []
        for idx, c_mib in enumerate(carry_sizes_mib):
            t = torch.empty((c_mib * MIB,), dtype=torch.uint8, device=device)
            t[:16].fill_(idx + 5)
            carries.append(t)
        del work
        return tuple(carries)

    stages.append(s_stem)
    templates[s_stem.template_key] = _StageBound(
        run_stem, (w_stem * MIB, *(c * MIB for c in carry_sizes_mib))
    )

    s_body = CompiledStage("body", object(), example_args=(), reads=("carry",), writes=())

    def run_body(args):
        work = torch.empty((w_body * MIB,), dtype=torch.uint8, device=device)
        work[:16].copy_(args[0][:16])
        args[0][:16].add_(1)
        del work

    stages.append(s_body)
    templates[s_body.template_key] = _StageBound(run_body, (w_body * MIB,))

    s_tail = CompiledStage(
        "tail",
        object(),
        example_args=(),
        reads=("meta", "carry") if small_begin else ("carry",),
        writes=None,
    )

    def run_tail(args):
        work = torch.empty((w_tail * MIB,), dtype=torch.uint8, device=device)
        total = torch.zeros((16,), dtype=torch.uint8, device=device)
        for t in args:
            total.add_(t[:16])
        work[:16].copy_(total)
        out_val.copy_(work[:16])
        del work

    stages.append(s_tail)
    templates[s_tail.template_key] = _StageBound(run_tail, (w_tail * MIB,))
    return _make_composite(stages, templates)


def _run_subprocess(case_name):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "from tests.preparation.test_capture_pool_priming_cuda import run_case; "
            "run_case(sys.argv[1])",
            case_name,
        ],
        check=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )


@pytest.mark.parametrize(
    "case_name",
    [
        "trim_cublas_omits_aux",
        "carry_clamps_to_10mib_avoiding_20mib_cliff",
        "multi_small_carries_skip_large_carry_segment",
        "mono_absorbs_fitting_staged_carry",
        "mono_suffix_primes_10mib_while_absorbing_larger_staged_carry",
        "adversarial_multi_producer_keeps_separate_carry",
        "non_export_keeps_cublas_aux_segment",
        "non_export_single_segment_fit_keeps_carry_to_protect_cublas_aux",
    ],
)
def test_staged_capture_pool_priming_cuda(case_name):
    _run_subprocess(case_name)


def run_case(case_name):
    from ignition.preparation.aot import CompiledStage
    from ignition.preparation.capture import reset_captured_graphs
    from ignition.preparation.core_storage import CoreStorage

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    if case_name == "non_export_keeps_cublas_aux_segment":
        a = torch.full((512, 512), 0.25, device=device, dtype=torch.bfloat16)
        b = torch.full((512, 512), 0.5, device=device, dtype=torch.bfloat16)
        out_mm = torch.empty_like(a)
        out_val = torch.empty((16,), dtype=torch.uint8, device=device)
        expected_mm = torch.mm(a, b)
        staged = _build_staged_pipeline(
            device, work_sizes_mib=(64, 96, 128), carry_sizes_mib=(12, 12), a=a, b=b, out_mm=out_mm, out_val=out_val
        )
        pool = torch.cuda.graph_pool_handle()
        transient = torch.cuda.MemPool()
        storage = SimpleNamespace(
            transient=lambda: torch.cuda.use_mem_pool(transient),
            retain_transient_backing=nullcontext,
        )
        graphs, _ = _run_capture_with_compiled(
            {"staged": staged}, storage=storage, pool=pool, stream=torch.cuda.Stream(device=device)
        )
        try:
            segs = _pool_segment_sizes_mib(pool)
            # Without trim_cublas, graph_pool holds work (128), large carry (24 + 2 = 26, excluding
            # the 64 KiB small-pool begin carry), cuBLAS aux (32), and small (2). Crucially, cuBLAS
            # workspace does not split the 128 MiB work segment.
            assert segs == [128, 32, 26, 2], f"unexpected non-export segments: {segs}"
            out_mm.zero_()
            out_val.zero_()
            torch.cuda.synchronize(device)
            graphs["staged"].replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_mm, expected_mm)
            assert torch.equal(out_val, torch.full((16,), 3 + (5 + 1) + 6, dtype=torch.uint8, device=device))
        finally:
            reset_captured_graphs(graphs)
        return

    if case_name == "non_export_single_segment_fit_keeps_carry_to_protect_cublas_aux":
        # Regression for trim_cublas=False aux displacement: mono=256 MiB (no cuBLAS) + staged
        # pipeline with single_segment=216 MiB <= 256 MiB whose stem holds a 16 MiB carry across
        # body's first torch.mm. Keeping the 18 MiB carry segment under trim_cublas=False prevents
        # the 16 MiB carry from occupying the 32 MiB aux segment and displacing the permanently
        # pinned 32 MiB cuBLAS workspace into the 256 MiB work segment (which would fracture 256
        # into [80, 144] and force tail's 160 MiB to allocate an extra 160 MiB segment).
        a = torch.full((512, 512), 0.25, device=device, dtype=torch.bfloat16)
        b = torch.full((512, 512), 0.5, device=device, dtype=torch.bfloat16)
        out_mm = torch.empty_like(a)
        out_val = torch.empty((16,), dtype=torch.uint8, device=device)
        expected_mm = torch.mm(a, b)

        s_stem = CompiledStage("stem", object(), None, writes=(("carry", 1),))
        s_body = CompiledStage("body", object(), example_args=(), reads=("carry",), writes=())
        s_tail = CompiledStage("tail", object(), example_args=(), reads=("carry",), writes=None)

        def run_stem():
            w = torch.empty((40 * MIB,), dtype=torch.uint8, device=device)
            c = torch.empty((16 * MIB,), dtype=torch.uint8, device=device)
            c[:16].fill_(7)
            del w
            return (c,)

        def run_body(args):
            w = torch.empty((80 * MIB,), dtype=torch.uint8, device=device)
            torch.mm(a, b, out=out_mm)
            args[0][:16].add_(2)
            del w

        def run_tail(args):
            w = torch.empty((160 * MIB,), dtype=torch.uint8, device=device)
            w[:16].copy_(args[0][:16])
            out_val.copy_(w[:16])
            del w

        staged = _make_composite(
            (s_stem, s_body, s_tail),
            {
                s_stem.template_key: _StageBound(run_stem, (40 * MIB, 16 * MIB)),
                s_body.template_key: _StageBound(run_body, (80 * MIB,)),
                s_tail.template_key: _StageBound(run_tail, (160 * MIB,)),
            },
        )
        assert staged.carry_allocation_bytes == 18 * MIB
        assert staged.large_carry_allocation_bytes == 18 * MIB
        assert staged.single_segment_allocation_bytes == 216 * MIB

        mono = _MonoBound(lambda: torch.empty((256 * MIB,), dtype=torch.uint8, device=device).zero_(), (256 * MIB,))
        pool = torch.cuda.graph_pool_handle()
        transient = torch.cuda.MemPool()
        storage = SimpleNamespace(
            transient=lambda: torch.cuda.use_mem_pool(transient),
            retain_transient_backing=nullcontext,
        )
        graphs, _ = _run_capture_with_compiled(
            {"mono": mono, "staged": staged}, storage=storage, pool=pool, stream=torch.cuda.Stream(device=device)
        )
        try:
            segs = _pool_segment_sizes_mib(pool)
            assert segs == [256, 32, 18], f"unexpected non-export segments (aux displaced?): {segs}"
            out_mm.zero_()
            out_val.zero_()
            torch.cuda.synchronize(device)
            graphs["staged"].replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(out_mm, expected_mm)
            assert torch.equal(out_val, torch.full((16,), 9, dtype=torch.uint8, device=device))
        finally:
            reset_captured_graphs(graphs)
        return

    with CoreStorage(device=0) as storage:
        a = torch.full((512, 512), 0.25, device=device, dtype=torch.bfloat16)
        b = torch.full((512, 512), 0.5, device=device, dtype=torch.bfloat16)
        out_mm = torch.empty_like(a)
        out_val = torch.empty((16,), dtype=torch.uint8, device=device)
        expected_mm = torch.mm(a, b)
        stream = torch.cuda.Stream(device=device)

        if case_name == "trim_cublas_omits_aux":
            staged = _build_staged_pipeline(
                device, work_sizes_mib=(64, 96, 128), carry_sizes_mib=(12, 12), a=a, b=b, out_mm=out_mm, out_val=out_val
            )
            decode_out = torch.empty((16,), dtype=torch.uint8, device=device)

            def run_decode():
                tmp = torch.empty((16 * MIB,), dtype=torch.uint8, device=device)
                tmp[:16].fill_(9)
                decode_out.copy_(tmp[:16])
                del tmp

            compiled = {"staged": staged, "decode": _MonoBound(run_decode, (16 * MIB,))}
            graphs, _ = _run_capture_with_compiled(compiled, storage=storage, pool=storage.graph_pool.id, stream=stream)
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                ws_segs = _pool_segment_sizes_mib(storage.cublas_workspace_pool().id)
                # No 32 MiB aux segment in graph_pool and 64 KiB small-pool begin carry does not bump
                # 26 MiB large carry to 28 MiB (saves 34 MiB vs [128, 32, 28, 2]); decode reuses carry.
                assert segs == [128, 26, 2], f"unexpected segments: {segs}"
                assert ws_segs == [32], f"expected cuBLAS workspace in cublas_workspace_pool: {ws_segs}"
                out_mm.zero_()
                out_val.zero_()
                decode_out.zero_()
                torch.cuda.synchronize(device)
                graphs["staged"].replay()
                graphs["decode"].replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_mm, expected_mm)
                assert torch.equal(out_val, torch.full((16,), 15, dtype=torch.uint8, device=device))
                assert torch.equal(decode_out, torch.full((16,), 9, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        elif case_name == "carry_clamps_to_10mib_avoiding_20mib_cliff":
            staged = _build_staged_pipeline(
                device, work_sizes_mib=(64, 96, 128), carry_sizes_mib=(4, 4), a=a, b=b, out_mm=out_mm, out_val=out_val
            )
            graphs, _ = _run_capture_with_compiled(
                {"staged": staged}, storage=storage, pool=storage.graph_pool.id, stream=stream
            )
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                # Clamping 8.06 MiB carry to 10 MiB allocates [128, 10, 2] = 140 MiB instead of [128, 32, 20, 2] = 182 MiB.
                assert segs == [128, 10, 2], f"unexpected segments: {segs}"
                out_mm.zero_()
                out_val.zero_()
                torch.cuda.synchronize(device)
                graphs["staged"].replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_mm, expected_mm)
                assert torch.equal(out_val, torch.full((16,), 15, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        elif case_name == "multi_small_carries_skip_large_carry_segment":
            kib = 1 << 10
            s_stem = CompiledStage("stem", object(), None, writes=(("carry", 2),))
            s_tail = CompiledStage("tail", object(), example_args=(), reads=("carry",), writes=None)

            def run_stem():
                w = torch.empty((128 * MIB,), dtype=torch.uint8, device=device)
                torch.mm(a, b, out=out_mm)
                c1 = torch.empty((768 * kib,), dtype=torch.uint8, device=device)
                c2 = torch.empty((768 * kib,), dtype=torch.uint8, device=device)
                c1[:16].fill_(5)
                c2[:16].fill_(6)
                del w
                return (c1, c2)

            def run_tail(args):
                w = torch.empty((100 * MIB,), dtype=torch.uint8, device=device)
                w[:16].copy_(args[0][:16] + args[1][:16])
                out_val.copy_(w[:16])
                del w

            staged = _make_composite(
                (s_stem, s_tail),
                {
                    s_stem.template_key: _StageBound(run_stem, (128 * MIB, 768 * kib, 768 * kib)),
                    s_tail.template_key: _StageBound(run_tail, (100 * MIB,)),
                },
            )
            assert staged.carry_allocation_bytes == 1536 * kib
            assert staged.large_carry_allocation_bytes == 0
            assert staged.single_segment_allocation_bytes == 228 * MIB

            graphs, _ = _run_capture_with_compiled(
                {"staged": staged}, storage=storage, pool=storage.graph_pool.id, stream=stream
            )
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                # Two 768 KiB carries sum to 1.5 MiB aggregate but both route to small_blocks (2 MiB);
                # no dead 10 MiB large carry segment is allocated (saves 52 MiB vs [128, 32, 20, 2]).
                assert segs == [128, 2], f"unexpected segments: {segs}"
                out_mm.zero_()
                out_val.zero_()
                torch.cuda.synchronize(device)
                graphs["staged"].replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_mm, expected_mm)
                assert torch.equal(out_val, torch.full((16,), 11, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        elif case_name == "mono_absorbs_fitting_staged_carry":
            mono_out = torch.empty((16,), dtype=torch.uint8, device=device)

            def run_mono():
                work = torch.empty((256 * MIB,), dtype=torch.uint8, device=device)
                work[:16].fill_(42)
                torch.mm(a, b, out=out_mm)
                mono_out.copy_(work[:16])
                del work

            # single_segment = (80 + 16 + 16) + 100 = 212 MiB <= 256 MiB -> staged fits inside 256 MiB!
            staged = _build_staged_pipeline(
                device, work_sizes_mib=(80, 96, 100), carry_sizes_mib=(16, 16), a=a, b=b, out_mm=out_mm, out_val=out_val
            )
            assert staged.single_segment_allocation_bytes == 212 * MIB
            compiled = {"mono": _MonoBound(run_mono, (256 * MIB,)), "staged": staged}
            graphs, _ = _run_capture_with_compiled(compiled, storage=storage, pool=storage.graph_pool.id, stream=stream)
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                # Saves 68 MiB vs [256, 36, 32, 2] = 326 MiB on main (34 MiB + 64 KiB rounds to 36 MiB).
                assert segs == [256, 2], f"unexpected segments: {segs}"
                out_mm.zero_()
                mono_out.zero_()
                out_val.zero_()
                torch.cuda.synchronize(device)
                graphs["mono"].replay()
                graphs["staged"].replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(out_mm, expected_mm)
                assert torch.equal(mono_out, torch.full((16,), 42, dtype=torch.uint8, device=device))
                assert torch.equal(out_val, torch.full((16,), 15, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        elif case_name == "mono_suffix_primes_10mib_while_absorbing_larger_staged_carry":
            mono_val = torch.empty((16,), dtype=torch.uint8, device=device)
            s_mono = CompiledStage("mono_enc", object(), None, writes=(("suf", 2),))
            s_suf = CompiledStage("suf_tail", object(), example_args=(), reads=("suf",), writes=None)

            def run_mono_enc():
                work = torch.empty((256 * MIB,), dtype=torch.uint8, device=device)
                work[:16].fill_(7)
                c1 = torch.empty((2 * MIB,), dtype=torch.uint8, device=device)
                c2 = torch.empty((2 * MIB,), dtype=torch.uint8, device=device)
                c1[:16].fill_(11)
                c2[:16].fill_(13)
                del work
                return (c1, c2)

            def run_suf_tail(args):
                work = torch.empty((32 * MIB,), dtype=torch.uint8, device=device)
                work[:16].copy_(args[0][:16] + args[1][:16])
                mono_val.copy_(work[:16])
                del work

            mono_suf = _make_composite(
                (s_mono, s_suf),
                {
                    s_mono.template_key: _StageBound(run_mono_enc, (256 * MIB, 2 * MIB, 2 * MIB)),
                    s_suf.template_key: _StageBound(run_suf_tail, (32 * MIB,)),
                },
            )
            assert mono_suf.carry_allocation_bytes == 4 * MIB
            assert mono_suf.single_segment_allocation_bytes == 292 * MIB

            staged = _build_staged_pipeline(
                device, work_sizes_mib=(80, 96, 100), carry_sizes_mib=(16, 16), a=a, b=b, out_mm=out_mm, out_val=out_val
            )
            assert staged.carry_allocation_bytes == 34 * MIB + 64 * 1024
            assert staged.single_segment_allocation_bytes == 212 * MIB

            graphs, _ = _run_capture_with_compiled(
                {"mono_suf": mono_suf, "staged": staged},
                storage=storage,
                pool=storage.graph_pool.id,
                stream=stream,
            )
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                # Primes [256, 10] instead of [256, 36, 32] (and beats unprimed [256, 20] by 10 MiB!).
                assert segs == [256, 10, 2], f"unexpected segments: {segs}"
                mono_val.zero_()
                out_val.zero_()
                torch.cuda.synchronize(device)
                graphs["mono_suf"].replay()
                graphs["staged"].replay()
                torch.cuda.synchronize(device)
                assert torch.equal(mono_val, torch.full((16,), 24, dtype=torch.uint8, device=device))
                assert torch.equal(out_val, torch.full((16,), 15, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        elif case_name == "adversarial_multi_producer_keeps_separate_carry":
            # Stage 0 (80 + 2 MiB) + Stage 1 (110 + 20 MiB) + Stage 2 (120 MiB) = 332 MiB > 256 MiB.
            # Without a separate carry segment, best-fit would split 256 MiB into [80 | 2 | 110 | 20 | 44],
            # causing Stage 2 (120 MiB) to overflow into a new 120 MiB segment (376 MiB total).
            adv_out = torch.empty((16,), dtype=torch.uint8, device=device)
            s0 = CompiledStage("p0", object(), None, writes="c0")
            s1 = CompiledStage("p1", object(), example_args=(), reads=("c0",), writes="c1")
            s2 = CompiledStage("p2", object(), example_args=(), reads=("c0", "c1"), writes=None)

            def run_p0():
                w = torch.empty((80 * MIB,), dtype=torch.uint8, device=device)
                c = torch.empty((2 * MIB,), dtype=torch.uint8, device=device)
                c[:16].fill_(4)
                del w
                return (c,)

            def run_p1(args):
                w = torch.empty((110 * MIB,), dtype=torch.uint8, device=device)
                c = torch.empty((20 * MIB,), dtype=torch.uint8, device=device)
                c[:16].fill_(8)
                del w
                return (c,)

            def run_p2(args):
                w = torch.empty((120 * MIB,), dtype=torch.uint8, device=device)
                w[:16].copy_(args[0][:16] + args[1][:16])
                adv_out.copy_(w[:16])
                del w

            adv = _make_composite(
                (s0, s1, s2),
                {
                    s0.template_key: _StageBound(run_p0, (80 * MIB, 2 * MIB)),
                    s1.template_key: _StageBound(run_p1, (110 * MIB, 20 * MIB)),
                    s2.template_key: _StageBound(run_p2, (120 * MIB,)),
                },
            )
            assert adv.carry_allocation_bytes == 24 * MIB
            assert adv.single_segment_allocation_bytes == 332 * MIB

            mono = _MonoBound(lambda: torch.empty((256 * MIB,), dtype=torch.uint8, device=device).zero_(), (256 * MIB,))
            graphs, _ = _run_capture_with_compiled(
                {"mono": mono, "adv": adv}, storage=storage, pool=storage.graph_pool.id, stream=stream
            )
            try:
                segs = _pool_segment_sizes_mib(storage.graph_pool.id)
                assert segs == [256, 24, 2], f"unexpected adversarial segments: {segs}"
                adv_out.zero_()
                torch.cuda.synchronize(device)
                graphs["adv"].replay()
                torch.cuda.synchronize(device)
                assert torch.equal(adv_out, torch.full((16,), 12, dtype=torch.uint8, device=device))
            finally:
                reset_captured_graphs(graphs)

        else:
            raise ValueError(f"unknown case: {case_name}")
