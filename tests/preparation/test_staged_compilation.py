# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for reusable staged forward compilation, rebasing, and namespace exclusions."""

import gc
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses import FakeTensor, FakeTensorMode

from ignition.preparation import aot, capture
from ignition.preparation.aot import (
    BindingMismatch,
    CompiledCompositeForward,
    CompiledStage,
    DeferredCompositeForward,
    ForwardCache,
    StageTensorSpec,
    _rebase_carry,
    rebase_view,
)
from ignition.preparation.source_identity import source_roots

_LAYER_TABLE = {}


@torch.library.custom_op("flare_test_staged::scale_add_inplace", mutates_args=("state_slice", "out"))
def _scale_add_inplace(x: torch.Tensor, w: torch.Tensor, state_slice: torch.Tensor,
                       out: torch.Tensor, layer_handle: int) -> None:
    scale = _LAYER_TABLE[int(layer_handle)]
    state_slice.add_(x, alpha=scale)
    out.copy_(x + w + state_slice)


@_scale_add_inplace.register_fake
def _scale_add_inplace_fake(x: torch.Tensor, w: torch.Tensor, state_slice: torch.Tensor,
                            out: torch.Tensor, layer_handle: int) -> None:
    return None


class _StemStage:
    def __init__(self, inp, bias):
        self.inp = inp
        self.bias = bias

    def __call__(self):
        h = self.inp + self.bias
        return h, h * 0.5


class _LayerStage:
    def __init__(self, w, state_slice, scratch_out, layer_handle):
        self.w = w
        self.state_slice = state_slice
        self.scratch_out = scratch_out
        self._layer_handle = layer_handle

    def __call__(self, x, aux):
        torch.ops.flare_test_staged.scale_add_inplace(
            x, self.w, self.state_slice, self.scratch_out, self._layer_handle
        )
        return self.scratch_out + aux, aux + 0.25


class _TailStage:
    def __init__(self, out, scale):
        self.out = out
        self.scale = scale

    def __call__(self, x, aux):
        self.out.copy_((x + aux) * self.scale)


class _BadAttrLayerStage(_LayerStage):
    def __init__(self, w, state_slice, scratch_out, layer_handle, extra_flag):
        super().__init__(w, state_slice, scratch_out, layer_handle)
        self.extra_flag = extra_flag

    def __call__(self, x, aux):
        if self.extra_flag:
            return super().__call__(x, aux)
        return x, aux


class _StagedModelForward:
    def __init__(self, inp, bias, weights, state_pool, scratch_out, out, layer_handles, *,
                 tail_key, tail_scale=1.0, tail_variant="shared", stem_exclude=(),
                 use_specs=True, bad_layer_index=None):
        self.inp = inp
        self.bias = bias
        self.weights = weights
        self.state_pool = state_pool
        self.scratch_out = scratch_out
        self.out = out
        self.layer_handles = layer_handles
        self.tail_key = tail_key
        self.tail_scale = tail_scale
        self.tail_variant = tail_variant
        self.stem_exclude = tuple(stem_exclude)
        self.use_specs = use_specs
        self.bad_layer_index = bad_layer_index

    def _carry_args(self):
        if self.use_specs:
            spec = StageTensorSpec(self.inp.shape, self.inp.dtype, self.inp.device)
            return (spec, spec)
        return (torch.empty_like(self.inp), torch.empty_like(self.inp))

    def compiled_stages(self):
        carry = self._carry_args()
        stages = [
            CompiledStage(
                key="stem_4x8",
                forward=_StemStage(self.inp, self.bias),
                example_args=None,
                variant="shared",
                namespace_exclude=self.stem_exclude,
            )
        ]
        for idx, (w, handle) in enumerate(zip(self.weights, self.layer_handles, strict=True)):
            state_slice = rebase_view(self.state_pool[idx])
            if self.bad_layer_index is not None:
                fwd = _BadAttrLayerStage(w, state_slice, self.scratch_out, handle,
                                         extra_flag=(idx != self.bad_layer_index))
            else:
                fwd = _LayerStage(w, state_slice, self.scratch_out, handle)
            stages.append(
                CompiledStage(
                    key="layer_4x8",
                    forward=fwd,
                    example_args=carry,
                    variant="shared",
                )
            )
        stages.append(
            CompiledStage(
                key=self.tail_key,
                forward=_TailStage(self.out, self.tail_scale),
                example_args=carry,
                variant=self.tail_variant,
            )
        )
        return tuple(stages)

    def run_eager(self):
        h = self.inp + self.bias
        aux = h * 0.5
        for idx, (w, handle) in enumerate(zip(self.weights, self.layer_handles, strict=True)):
            torch.ops.flare_test_staged.scale_add_inplace(
                h, w, self.state_pool[idx], self.scratch_out, handle
            )
            h = self.scratch_out + aux
            aux = aux + 0.25
        self.out.copy_((h + aux) * self.tail_scale)


class _PlainForward:
    compilation_namespace_exclude = ("tiered_moe_offload",)

    def __init__(self, inp, out):
        self.inp = inp
        self.out = out

    def __call__(self):
        self.out.copy_(self.inp * 2.0 + 1.0)


def test_rebase_view_and_carry_cpu_and_fake():
    big = torch.arange(32, dtype=torch.float32).view(4, 8)
    s0 = big[0]
    s2 = big[2]
    p0, p2 = s0.data_ptr(), s2.data_ptr()
    r0, r2 = rebase_view(s0), rebase_view(s2)
    assert r0.data_ptr() == p0 and r0.storage_offset() == 0 and r0.untyped_storage().nbytes() == 8 * 4
    assert r2.data_ptr() == p2 and r2.storage_offset() == 0 and r2.untyped_storage().nbytes() == 8 * 4
    assert r0.untyped_storage()._cdata != r2.untyped_storage()._cdata
    # Identical slices inside one carry tuple preserve their alias; disjoint slices do not.
    c0, c1, c2 = _rebase_carry((big[2], big[2], big[3]))
    assert c0.untyped_storage()._cdata == c1.untyped_storage()._cdata
    assert c0.untyped_storage()._cdata != c2.untyped_storage()._cdata
    del big, s0, s2
    gc.collect()
    assert r0[0].item() == 0.0 and r2[0].item() == 16.0

    # FakeTensor rebase works without touching real storage.
    with FakeTensorMode():
        fbig = torch.empty((4, 8), dtype=torch.bfloat16, device="cuda:0")
        fr = rebase_view(fbig[3])
        assert isinstance(fr, FakeTensor)
        assert fr.storage_offset() == 0
        assert fr.untyped_storage().nbytes() == 8 * 2
        assert fr.device == fbig.device


def test_namespace_exclude_shares_cache_root(tmp_path):
    cache_a = ForwardCache.__new__(ForwardCache)
    cache_a._namespace = {"model": "qwen38", "tiered_moe_offload": "off", "tp": 1}
    cache_a._key_tail = ("tail",)
    cache_a._sources_digest = "00" * 32
    cache_a._forwards_root = tmp_path / "forwards"
    cache_a._excluded_roots = {}
    cache_a.root = cache_a._forwards_root / "root_a"

    cache_b = ForwardCache.__new__(ForwardCache)
    cache_b._namespace = {"model": "qwen38", "tiered_moe_offload": "learned", "tp": 1}
    cache_b._key_tail = ("tail",)
    cache_b._sources_digest = "00" * 32
    cache_b._forwards_root = tmp_path / "forwards"
    cache_b._excluded_roots = {}
    cache_b.root = cache_b._forwards_root / "root_b"

    cache_c = ForwardCache.__new__(ForwardCache)
    cache_c._namespace = {"model": "qwen38", "tiered_moe_offload": "learned", "tp": 2}
    cache_c._key_tail = ("tail",)
    cache_c._sources_digest = "00" * 32
    cache_c._forwards_root = tmp_path / "forwards"
    cache_c._excluded_roots = {}
    cache_c.root = cache_c._forwards_root / "root_c"

    assert cache_a._root_for(()) == cache_a.root
    assert cache_a._root_for(("tiered_moe_offload",)) == cache_b._root_for(("tiered_moe_offload",))
    assert cache_a._root_for(("tiered_moe_offload",)) != cache_c._root_for(("tiered_moe_offload",))
    plain = _PlainForward(None, None)
    assert cache_a._path(plain, name="vision", signature="s") == cache_b._path(plain, name="vision", signature="s")


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)
def test_staged_compilation_cuda_end_to_end_and_namespace_sharing(tmp_path):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _LAYER_TABLE.clear()
    for idx in range(6):
        _LAYER_TABLE[100 + idx] = 0.1 * (idx + 1)
    handles = tuple(100 + idx for idx in range(6))

    inp = torch.randn((4, 8), dtype=torch.float32, device=device)
    bias = torch.randn((4, 8), dtype=torch.float32, device=device)
    weights = tuple(torch.randn((4, 8), dtype=torch.float32, device=device) for _ in range(6))
    state_pool = torch.zeros((6, 4, 8), dtype=torch.float32, device=device)
    scratch_out = torch.empty((4, 8), dtype=torch.float32, device=device)
    out_a = torch.empty((4, 8), dtype=torch.float32, device=device)
    out_b = torch.empty((4, 8), dtype=torch.float32, device=device)
    plain_out = torch.empty((4, 8), dtype=torch.float32, device=device)

    fwd_a = _StagedModelForward(
        inp, bias, weights, state_pool, scratch_out, out_a, handles,
        tail_key="tail_a_4x8", tail_scale=1.0, stem_exclude=("tiered_moe_offload",),
    )
    fwd_b = _StagedModelForward(
        inp, bias, weights, state_pool, scratch_out, out_b, handles,
        tail_key="tail_b_4x8", tail_scale=2.0, stem_exclude=("tiered_moe_offload",),
    )
    plain_fwd = _PlainForward(inp, plain_out)

    # Eager reference for both sibling forwards.
    state_pool.zero_()
    fwd_a.run_eager()
    ref_a = out_a.clone()
    ref_state_a = state_pool.clone()
    state_pool.zero_()
    fwd_b.run_eager()
    ref_b = out_b.clone()

    def reset_state(_name=None):
        state_pool.zero_()

    functions = {"fwd_a": fwd_a, "fwd_b": fwd_b, "plain": plain_fwd}
    signatures = {
        "fwd_a": SimpleNamespace(kind="prefill", batch_capacity=1, token_capacity=4),
        "fwd_b": SimpleNamespace(kind="terminal_prefill", batch_capacity=1, token_capacity=4),
        "plain": SimpleNamespace(kind="vision", batch_capacity=1, token_capacity=4),
    }

    with source_roots((("tests", str(os.path.dirname(__file__))),)):
        # 1. Cold run (resident namespace): compiles stem, layer once across all 6 layers, tail_a, tail_b, plain.
        cache_res = ForwardCache(
            namespace={"test": "staged", "tiered_moe_offload": "off"},
            device=device,
            root=tmp_path,
            compile_workers=2,
        )
        deferred = cache_res.prepare_many(
            functions, signatures, before_run=reset_state, stream=True,
        )
        assert isinstance(deferred["fwd_a"], DeferredCompositeForward)
        assert isinstance(deferred["fwd_b"], DeferredCompositeForward)
        assert deferred["fwd_a"].cache_hit is False
        assert deferred["fwd_b"].cache_hit is False
        assert deferred["plain"].cache_hit is False
        # Expect 5 unique .bin files across two 8-stage forwards and one plain forward.
        bins_after_cold = sorted(tmp_path.rglob("*.bin"))
        # Exclude guard cache files under guards/.
        forward_bins = [p for p in bins_after_cold if "guards" not in p.parts]
        assert len(forward_bins) == 5, f"expected 5 unique compiled artifacts, got {len(forward_bins)}"

        # 2. Capture both staged forwards and plain forward into real CUDA graphs via capture_forwards.
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=device)
        session = SimpleNamespace(
            namespace=SimpleNamespace(to_dict=lambda: {"test": "staged", "tiered_moe_offload": "off"}),
            capture=nullcontext,
            autotune=False,
            requested_compile_workers=2,
        )
        graphs, compiled = capture.capture_forwards(
            functions, signatures, session=session, device=device, stream=stream, pool=pool,
            cache_root=tmp_path, before_run=reset_state,
        )
        try:
            # Second run hits the cache for every stage and plain forward.
            assert compiled["fwd_a"].cache_hit is True
            assert compiled["fwd_b"].cache_hit is True
            assert compiled["plain"].cache_hit is True

            state_pool.zero_()
            out_a.zero_()
            with torch.cuda.stream(stream):
                graphs["fwd_a"].replay()
            stream.synchronize()
            assert torch.allclose(out_a, ref_a, atol=1e-4, rtol=1e-4)
            assert torch.allclose(state_pool, ref_state_a, atol=1e-4, rtol=1e-4)

            state_pool.zero_()
            out_b.zero_()
            with torch.cuda.stream(stream):
                graphs["fwd_b"].replay()
            stream.synchronize()
            assert torch.allclose(out_b, ref_b, atol=1e-4, rtol=1e-4)

            plain_out.zero_()
            with torch.cuda.stream(stream):
                graphs["plain"].replay()
            stream.synchronize()
            assert torch.allclose(plain_out, inp * 2.0 + 1.0, atol=1e-5)
        finally:
            capture.reset_captured_graphs(graphs, drain_device=device)

        # 3. Different offload namespace shares excluded stem and plain forward cache hits.
        cache_off = ForwardCache(
            namespace={"test": "staged", "tiered_moe_offload": "learned"},
            device=device,
            root=tmp_path,
            compile_workers=2,
        )
        deferred_off = cache_off.prepare_many(
            functions, signatures, before_run=reset_state, stream=True,
        )
        assert deferred_off["plain"].cache_hit is True
        # Stem is shared across namespaces; only layer, tail_a, and tail_b compile under the alternate namespace (+3 bins = 8).
        forward_bins_off = [p for p in tmp_path.rglob("*.bin") if "guards" not in p.parts]
        assert len(forward_bins_off) == 8, f"expected 8 total artifacts (stem+plain shared), got {len(forward_bins_off)}"

        # 4. Incompatible layer attribute raises BindingMismatch cleanly.
        bad_fwd = _StagedModelForward(
            inp, bias, weights, state_pool, scratch_out, out_a, handles,
            tail_key="tail_bad_4x8", bad_layer_index=3,
        )
        with pytest.raises((BindingMismatch, RuntimeError)):
            cache_res.prepare_many(
                {"bad": bad_fwd},
                {"bad": signatures["fwd_a"]},
                before_run=reset_state,
                stream=False,
            )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1"
    or not torch.distributed.is_available()
    or "RANK" not in os.environ,
    reason="requires torchrun TP2 with FLARE_RUN_CUDA_TESTS=1 FLARE_RUN_TP_CUDA_TESTS=1",
)
def test_staged_compilation_tp2_distributed(tmp_path):
    import torch.distributed as dist

    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 2
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    shared_root_box = [str(tmp_path) if rank == 0 else None]
    dist.broadcast_object_list(shared_root_box, src=0)
    shared_root = shared_root_box[0]

    _LAYER_TABLE.clear()
    for idx in range(4):
        _LAYER_TABLE[200 + idx] = 0.05 * (idx + 1)
    handles = tuple(200 + idx for idx in range(4))

    torch.manual_seed(42 + rank)
    inp = torch.randn((4, 8), dtype=torch.float32, device=device)
    bias = torch.randn((4, 8), dtype=torch.float32, device=device)
    weights = tuple(torch.randn((4, 8), dtype=torch.float32, device=device) for _ in range(4))
    state_pool = torch.zeros((4, 4, 8), dtype=torch.float32, device=device)
    scratch_out = torch.empty((4, 8), dtype=torch.float32, device=device)
    out = torch.empty((4, 8), dtype=torch.float32, device=device)
    plain_out = torch.empty((4, 8), dtype=torch.float32, device=device)

    tail_variant = "sample" if rank == 0 else "consume"
    tail_scale = 1.5 if rank == 0 else 0.5
    fwd = _StagedModelForward(
        inp, bias, weights, state_pool, scratch_out, out, handles,
        tail_key="tp_tail_4x8", tail_scale=tail_scale, tail_variant=tail_variant,
        stem_exclude=("tiered_moe_offload",),
    )
    plain_fwd = _PlainForward(inp, plain_out)

    state_pool.zero_()
    fwd.run_eager()
    ref_out = out.clone()

    def reset_state(_name=None):
        state_pool.zero_()

    coordinator = SimpleNamespace(
        group=dist.group.WORLD,
        ranks=(0, 1),
        hosts=("local", "local"),
        spans_hosts=False,
        local_ranks=2,
        barrier=lambda key, ranks: dist.barrier(group=dist.group.WORLD),
    )
    functions = {"staged": fwd, "plain": plain_fwd}
    signatures = {
        "staged": SimpleNamespace(kind="decode", batch_capacity=1, token_capacity=4),
        "plain": SimpleNamespace(kind="vision", batch_capacity=1, token_capacity=4),
    }

    with source_roots((("tests", str(os.path.dirname(__file__))),)):
        cache = ForwardCache(
            namespace={"test": "tp2_staged", "tiered_moe_offload": "off"},
            device=device,
            root=shared_root,
            compile_workers=1,
        )
        deferred = cache.prepare_many(
            functions, signatures, coordinator=coordinator, before_run=reset_state, stream=True,
        )
        assert isinstance(deferred["staged"], DeferredCompositeForward)
        assert deferred["staged"].cache_hit is False

        # Second pass hits cache on both ranks.
        deferred2 = cache.prepare_many(
            functions, signatures, coordinator=coordinator, before_run=reset_state, stream=True,
        )
        assert deferred2["staged"].cache_hit is True
        assert deferred2["plain"].cache_hit is True

        mat = deferred2["staged"].materialize_for_capture()
        assert isinstance(mat, CompiledCompositeForward)
        state_pool.zero_()
        out.zero_()
        mat()
        torch.cuda.synchronize(device)
        assert torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4)
        mat.retire_after_capture()
    dist.barrier()


def test_zero_element_signature_aliases_are_none():
    from ignition.preparation.aot import _signature

    shared_empty = torch.empty((4, 0), dtype=torch.int64)
    alias_view = torch.empty((4, 0), dtype=torch.bool).set_(shared_empty.untyped_storage(), 0, (4, 0), (1, 1))
    distinct_empty = torch.empty((4, 0), dtype=torch.bool)
    live_a = torch.ones((4,), dtype=torch.float32)
    live_b = torch.ones((4,), dtype=torch.float32)

    sig_pooled = _signature((shared_empty, alias_view, live_a, live_b))
    sig_distinct = _signature((shared_empty, distinct_empty, live_a, live_b))
    assert sig_pooled == sig_distinct
    assert sig_pooled[0][-1] is None
    assert sig_pooled[1][-1] is None
    assert sig_pooled[2][-1] == 0
    assert sig_pooled[3][-1] == 1


def test_composite_in_place_writes_and_carry_bytes():
    from ignition.preparation.aot import _composite_carry_bytes

    buf = torch.zeros((4,), dtype=torch.float32)

    class _MockBound:
        def __init__(self, fn, allocs):
            self._fn = fn
            self.capture_allocation_sizes = allocs

        def run_for(self, owner, args=None):
            return self._fn() if args is None else self._fn(args)

    s_begin = CompiledStage("begin", object(), None, writes=(("carry", 1),))
    s_inplace = CompiledStage("mid", object(), (StageTensorSpec((4,), torch.float32, "cpu"),), reads=("carry",), writes=())
    s_tail = CompiledStage("tail", object(), (StageTensorSpec((4,), torch.float32, "cpu"),), reads=("carry",), writes=None)

    captured = []
    templates = {
        s_begin.template_key: _MockBound(lambda: (buf.clone(),), (1 << 20,)),
        s_inplace.template_key: _MockBound(lambda args: (args[0].add_(2.5), None)[1], (250 << 20,)),
        s_tail.template_key: _MockBound(lambda args: captured.append(args[0].clone()), (400 << 20,)),
    }
    comp = CompiledCompositeForward(
        owner=object(),
        stages=(s_begin, s_inplace, s_inplace, s_tail),
        templates=templates,
        cache_hit=True,
        capture_allocation_sizes=(1 << 20, 250 << 20, 400 << 20),
    )
    comp()
    assert len(captured) == 1
    assert torch.allclose(captured[0], torch.full((4,), 5.0))

    # Verify carry-byte estimation separates output pools from expandable intermediate pool.
    s_stem = CompiledStage("stem", object(), (StageTensorSpec((4,), torch.float32, "cpu"),), writes=(("carry", 2),))
    templates_big = {
        s_begin.template_key: _MockBound(lambda: None, (1 << 20,)),
        s_stem.template_key: _MockBound(lambda a: None, (80 << 20, 80 << 20, 250 << 20)),
        s_inplace.template_key: _MockBound(lambda a: None, (337 << 20,)),
        s_tail.template_key: _MockBound(lambda a: None, (472 << 20,)),
    }
    carry_bytes = _composite_carry_bytes((s_begin, s_stem, s_inplace, s_tail), templates_big)
    assert carry_bytes == (1 << 20) + (160 << 20) + (2 << 20)


def test_storage_backend_zero_element_view_does_not_claim_non_empty_storage():
    from ignition.preparation.aot import StorageBackend

    base = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    other = torch.tensor([99.0, 98.0, 97.0, 96.0], dtype=torch.float32)

    class _Module(torch.nn.Module):
        def forward(self, empty_view, live, empty_offset):
            return live + 1.0, empty_view.sum() + empty_offset.sum()

    # Empty view `base[:0]` precedes its non-empty base `base`, and `base[2:2]` is an offset zero view.
    backend = StorageBackend(_Module(), (base[:0], base, base[2:2]))
    out_live, out_zero = backend(torch.empty((0,), dtype=torch.float32), base, other[2:2])
    assert torch.equal(out_live, base + 1.0)
    assert out_zero.item() == 0.0

    # Passing a zero-element view of a different live tensor must not alias `live` to `other`.
    out_live2, out_zero2 = backend(other[:0], base, other[2:2])
    assert torch.equal(out_live2, base + 1.0)
    assert out_zero2.item() == 0.0


def test_composite_drop_slots_multi_slot_writes_and_indexed_reads():
    class _MockBound:
        def __init__(self, fn):
            self._fn = fn
            self.capture_allocation_sizes = (1024,)

        def run_for(self, owner, args=None):
            return self._fn() if args is None else self._fn(args)

    s_prod = CompiledStage(
        "prod", object(), None, writes=(("pair", 2), ("stack", -1)),
    )
    assert s_prod.isolate_outputs is True
    assert CompiledStage("default", object(), None, writes=None).isolate_outputs is False
    assert CompiledStage("inplace", object(), None, writes=()).isolate_outputs is False

    s_mid = CompiledStage(
        "mid",
        object(),
        (StageTensorSpec((2,), torch.float32, "cpu"),) * 3,
        reads=("pair", ("stack", 1)),
        writes="merged",
        drop_slots=("pair",),
    )
    s_tail = CompiledStage(
        "tail",
        object(),
        (StageTensorSpec((2,), torch.float32, "cpu"),),
        reads=("merged", ("stack", 0)),
        writes=None,
    )

    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0, 4.0])
    stacked = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    templates = {
        s_prod.template_key: _MockBound(lambda: (a, b, stacked)),
        s_mid.template_key: _MockBound(lambda args: (args[0] + args[1] + args[2],)),
        s_tail.template_key: _MockBound(lambda args: args[0] + args[1]),
    }
    comp = CompiledCompositeForward(
        owner=object(),
        stages=(s_prod, s_mid, s_tail),
        templates=templates,
        cache_hit=True,
        capture_allocation_sizes=(1024,),
    )
    result = comp()
    assert torch.equal(result, torch.tensor([44.0, 66.0]))

    # Reading a dropped slot fails with KeyError, and wrong tuple arity fails with ValueError.
    s_bad_read = CompiledStage("bad_read", object(), (StageTensorSpec((2,), torch.float32, "cpu"),), reads=("pair",))
    comp_dropped = CompiledCompositeForward(
        owner=object(),
        stages=(s_prod, s_mid, s_bad_read),
        templates={**templates, s_bad_read.template_key: _MockBound(lambda args: args[0])},
        cache_hit=True,
        capture_allocation_sizes=(1024,),
    )
    with pytest.raises(KeyError, match="pair"):
        comp_dropped()

    s_bad_arity = CompiledStage("bad_arity", object(), None, writes=(("only_one", 1),))
    comp_arity = CompiledCompositeForward(
        owner=object(),
        stages=(s_bad_arity, s_tail),
        templates={
            s_bad_arity.template_key: _MockBound(lambda: (a, b)),
            s_tail.template_key: _MockBound(lambda args: args[0]),
        },
        cache_hit=True,
        capture_allocation_sizes=(1024,),
    )
    with pytest.raises(ValueError, match="returned 2 tensors for slot layout"):
        comp_arity()


def test_warm_staged_single_recompiles_spec_stage_after_materialize_mismatch(tmp_path, monkeypatch):
    from types import MappingProxyType

    recompiled = []
    released = []

    spec = StageTensorSpec((4,), torch.float32, "cpu")
    s0 = CompiledStage("s0", SimpleNamespace(name="s0"), None)
    s1 = CompiledStage("s1", SimpleNamespace(name="s1"), (spec,))
    stages = (s0, s1)
    stage_paths = {s0.template_key: tmp_path / "s0.bin", s1.template_key: tmp_path / "s1.bin"}
    stage_cached_hits = {s0.template_key, s1.template_key}
    stage_saved = set()
    mismatched_once = {"s1": True}

    class FakeBound:
        def __init__(self, key):
            self.key = key
            self.cache_hit = False
            self.execution_identity = f"id-{key}"
            self.capture_allocation_sizes = (1024,)
            self.backend = SimpleNamespace(_tuning_frozen=True)
            self.artifact = SimpleNamespace(key=key)

        def run_for(self, owner, args=None):
            if self.key == "s1" and mismatched_once["s1"]:
                raise BindingMismatch("post-materialize guard mismatch on s1")
            return torch.ones((4,)) if args is None else args[0] + 1.0

        def prepare_capture(self):
            return 0

    class FakeSelections:
        def __init__(self):
            self.registered = set()

        def register(self, bound):
            self.registered.add(id(bound))

        def warm_composite(self, bounds, composite, warmup, *, before_run=None):
            composite()
            return frozenset()

        def freeze(self, bound, *, update_serialized=True):
            pass

        def release(self, bound):
            released.append(bound.key)
            self.registered.discard(id(bound))

    cache = ForwardCache.__new__(ForwardCache)
    cache.root = tmp_path
    cache.device = "cpu"
    cache.options = MappingProxyType({"memory_pool": "combined"})

    def fake_load_stage(self, group_stages, path, *, required=False, before_run=None, deferred_specs=False):
        return FakeBound(group_stages[0].key)

    def fake_aot_forward(forward, *, options=None, example_args=None):
        recompiled.append(forward.name)
        mismatched_once[forward.name] = False
        return SimpleNamespace(name=forward.name)

    monkeypatch.setattr(ForwardCache, "_load_stage", fake_load_stage)
    monkeypatch.setattr(aot, "aot_forward", fake_aot_forward)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda artifact, path: path.write_bytes(b"ok"))
    monkeypatch.setattr(aot, "release_unused", lambda **kw: None)

    selections = FakeSelections()
    result = cache._warm_staged_single(
        "fwd", object(), stages,
        stage_paths=stage_paths,
        stage_cached_hits=stage_cached_hits,
        stage_saved=stage_saved,
        composite_sizes=(1024, 1024),
        selections=selections,
        warmup=nullcontext,
        before_run=None,
        materialize=lambda: None,
        stream=False,
    )
    assert isinstance(result, CompiledCompositeForward)
    assert recompiled == ["s1"]
    assert s1.template_key not in stage_cached_hits
    assert s1.template_key in stage_saved
    assert result.cache_hit is False
    assert released.count("s0") == 2 and released.count("s1") == 2


class _PicklableConfig:
    def __init__(self, block):
        self.block = block


class _PicklableKernel:
    def __init__(self, raw, path):
        self.cubin_raw = raw
        self.cubin_path = str(path)


class _PicklableResult:
    def __init__(self, block, raw, path):
        self.config = _PicklableConfig(block)
        self._flare_config_state = {"block": block}
        self.compile_meta = {"device": 0}
        self.kernel = _PicklableKernel(raw, path)

    def reload_cubin_path(self):
        pass


def test_tuner_matches_winner_and_installed_updates_cleared_after_warm(tmp_path, monkeypatch):
    import pickle
    from ignition.preparation import inductor_tuning

    cubin_path = tmp_path / "k.cubin"
    cubin_bytes = b"ELF-cubin-v1"
    cubin_path.write_bytes(cubin_bytes)

    class FakeTuner:
        def __init__(self, result):
            self.triton_meta = {"device": 0}
            self.inductor_meta = {}
            self.compile_results = [result]
            self.launchers = [object()]
            self._cached_launcher = None

        def _make_launchers(self):
            self.launchers = [object()]

    tuner = FakeTuner(_PicklableResult(64, b"old-cubin", cubin_path))
    winner = _PicklableResult(128, cubin_bytes, cubin_path)
    winner_key = ({"block": 128}, cubin_bytes)
    assert inductor_tuning._tuner_matches_winner(tuner, winner_key) is False

    inductor_tuning._install(tuner, pickle.dumps(winner))
    assert inductor_tuning._tuner_matches_winner(tuner, winner_key) is True
    assert inductor_tuning._tuner_matches_winner(tuner, ({"block": 64}, cubin_bytes)) is False

    # Warming an unreleased bound clears `_installed_updates` so a second warm skips replay.
    calls = []
    sel = inductor_tuning.InductorSelections("cpu")
    bound_obj = SimpleNamespace(owner=SimpleNamespace(compilation_variant="shared"))
    sel.forwards[id(bound_obj)] = (
        SimpleNamespace(_tuning_frozen=True),
        SimpleNamespace(),
        {"k0": ("id0", None, tuner)},
    )
    sel._installed_updates.add(id(bound_obj))
    monkeypatch.setattr(sel, "_tuning", lambda bindings, *, frozen: nullcontext())
    monkeypatch.setattr(sel, "_reconcile_identities", lambda bindings: set())
    monkeypatch.setattr(inductor_tuning, "_selected", lambda t: t.compile_results[0])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))

    modified1 = sel._warm_bounds((bound_obj,), lambda: calls.append("run"), nullcontext, variant_tag="shared")
    assert id(bound_obj) in modified1
    assert id(bound_obj) not in sel._installed_updates
    assert len(calls) == 2

    modified2 = sel._warm_bounds((bound_obj,), lambda: calls.append("run"), nullcontext, variant_tag="shared")
    assert modified2 == frozenset()
    assert len(calls) == 3


def test_composite_single_segment_bytes_and_deferred_propagation(tmp_path, monkeypatch):
    from types import MappingProxyType
    from ignition.preparation.aot import _composite_carry_bytes, _composite_single_segment_bytes

    mib = 1 << 20
    kib = 1 << 10

    class _MockBound:
        def __init__(self, allocs):
            self.capture_allocation_sizes = allocs

    # Stage 0 (`begin`): <= 1 MiB small-pool outputs only -> 0 large-pool prefix.
    # Stage 1 (`stem`): 280 MiB work + 2x 25 MiB carry -> advances prefix by 330 MiB.
    # Stage 2..N (`body`, writes=()): 300 MiB work -> needs 330 + 300 = 630 MiB, leaves prefix at 330 MiB.
    # Stage `boundary` (writes suffix): 320 MiB work + 2x 2 MiB carry -> advances prefix to 654 MiB.
    # Stage `suffix` (writes=()): 30 MiB work -> needs 654 + 30 = 684 MiB.
    # Stage `tail` (last): 40 MiB work -> needs 654 + 40 = 694 MiB.
    s_begin = CompiledStage("begin", object(), None, writes=(("meta", 2),))
    s_stem = CompiledStage("stem", object(), None, writes=(("carry", 2),))
    s_body = CompiledStage("body", object(), None, writes=())
    s_bndry = CompiledStage("bndry", object(), None, writes=(("suffix", 2),), drop_slots=("carry",))
    s_suf = CompiledStage("suf", object(), None, writes=())
    s_tail = CompiledStage("tail", object(), None, writes=None)
    templates = {
        s_begin.template_key: _MockBound((mib, 64 * 1024)),
        s_stem.template_key: _MockBound((280 * mib, 25 * mib, 25 * mib)),
        s_body.template_key: _MockBound((300 * mib,)),
        s_bndry.template_key: _MockBound((320 * mib, 2 * mib, 2 * mib)),
        s_suf.template_key: _MockBound((30 * mib,)),
        s_tail.template_key: _MockBound((40 * mib,)),
    }
    stages = (s_begin, s_stem, s_body, s_body, s_bndry, s_suf, s_suf, s_tail)
    assert _composite_single_segment_bytes(stages, templates) == 694 * mib
    # large_only=True excludes small-pool begin outputs (<= 1 MiB) from large carry total.
    assert _composite_carry_bytes(stages, templates, large_only=True) == (50 + 4 + 2) * mib

    # Multi-small-carry stage: two 768 KiB carries sum to 1.5 MiB aggregate, 0 B large-pool carry.
    s_multi_small = CompiledStage("multi_small", object(), None, writes=(("carry", 2),))
    multi_small_templates = {
        s_multi_small.template_key: _MockBound((300 * mib, 768 * kib, 768 * kib)),
        s_tail.template_key: _MockBound((100 * mib,)),
    }
    assert _composite_carry_bytes((s_multi_small, s_tail), multi_small_templates) == 1536 * kib
    assert _composite_carry_bytes((s_multi_small, s_tail), multi_small_templates, large_only=True) == 0

    # large_only drops one max(allocs) before filtering > 1 MiB:
    # - (20 MiB, 640 KiB) -> 0 (not 20 MiB)
    # - (400 MiB, 400 MiB) tie -> 400 MiB (+ 2 MiB slack)
    # - len == 1: (768 KiB,) -> 0, (4 MiB,) -> 4 MiB
    assert _composite_carry_bytes(
        (s_multi_small, s_tail),
        {s_multi_small.template_key: _MockBound((20 * mib, 640 * kib)), s_tail.template_key: _MockBound((40 * mib,))},
        large_only=True,
    ) == 0
    assert _composite_carry_bytes(
        (s_multi_small, s_tail),
        {s_multi_small.template_key: _MockBound((400 * mib, 400 * mib)), s_tail.template_key: _MockBound((40 * mib,))},
        large_only=True,
    ) == 402 * mib
    assert _composite_carry_bytes(
        (s_multi_small, s_tail),
        {s_multi_small.template_key: _MockBound((768 * kib,)), s_tail.template_key: _MockBound((40 * mib,))},
        large_only=True,
    ) == 0
    assert _composite_carry_bytes(
        (s_multi_small, s_tail),
        {s_multi_small.template_key: _MockBound((4 * mib,)), s_tail.template_key: _MockBound((40 * mib,))},
        large_only=True,
    ) == 4 * mib

    # Monolithic encoder + small suffix carry exceeds its own 794 MiB work segment.
    s_mono = CompiledStage("mono", object(), None, writes=(("suffix", 2),))
    mono_templates = {
        s_mono.template_key: _MockBound((794 * mib, 2 * mib, 2 * mib)),
        s_suf.template_key: _MockBound((30 * mib,)),
        s_tail.template_key: _MockBound((40 * mib,)),
    }
    assert _composite_single_segment_bytes((s_mono, s_suf, s_tail), mono_templates) == 838 * mib

    # Multi-producer adversarial case: Stage 0 (250 + 2) + Stage 1 (350 + 50) + Stage 2 (360) = 1012 MiB > 794 MiB.
    s_p0 = CompiledStage("p0", object(), None, writes="c0")
    s_p1 = CompiledStage("p1", object(), None, writes="c1")
    s_p2 = CompiledStage("p2", object(), None, writes=None)
    adv_templates = {
        s_p0.template_key: _MockBound((250 * mib, 2 * mib)),
        s_p1.template_key: _MockBound((350 * mib, 50 * mib)),
        s_p2.template_key: _MockBound((360 * mib,)),
    }
    assert _composite_single_segment_bytes((s_p0, s_p1, s_p2), adv_templates) == 1012 * mib

    # Repeated non-in-place carry body accumulates every stage's prefix conservatively.
    s_loop = CompiledStage("loop", object(), None, writes="carry")
    loop_templates = {
        s_loop.template_key: _MockBound((100 * mib, 20 * mib)),
        s_tail.template_key: _MockBound((100 * mib,)),
    }
    assert _composite_single_segment_bytes((s_loop, s_loop, s_loop, s_tail), loop_templates) == 460 * mib

    # Exact 1 MiB boundary goes to small pool (0 bytes), while 1 MiB + 1 rounds up to 512 B alignment.
    s_small = CompiledStage("small", object(), None, writes="c")
    s_edge = CompiledStage("edge", object(), None, writes=None)
    assert _composite_single_segment_bytes(
        (s_small, s_edge),
        {s_small.template_key: _MockBound((mib,)), s_edge.template_key: _MockBound((mib,))},
    ) == 0
    assert _composite_single_segment_bytes(
        (s_small, s_edge),
        {s_small.template_key: _MockBound((mib + 1,)), s_edge.template_key: _MockBound((2 * mib + 1,))},
    ) == (mib + 512) + (2 * mib + 512)

    # DeferredCompositeForward preserves large_carry_allocation_bytes and single_segment_allocation_bytes.
    cache = ForwardCache.__new__(ForwardCache)
    cache.root = tmp_path
    cache.device = "cpu"
    cache.options = MappingProxyType({"memory_pool": "combined"})
    owner = SimpleNamespace(compiled_stages=lambda: (s_begin, s_tail))

    class _FakeLoadedBound:
        def __init__(self, key):
            self.key = key
            self.capture_allocation_sizes = (mib,)

        def prepare_capture(self):
            return 0

    monkeypatch.setattr(
        ForwardCache,
        "_load_stage",
        lambda self, group_stages, path, **kw: _FakeLoadedBound(group_stages[0].key),
    )
    deferred = DeferredCompositeForward(
        cache=cache,
        owner=owner,
        template_paths=((s_begin.template_key, tmp_path / "b.bin"), (s_tail.template_key, tmp_path / "t.bin")),
        cache_hit=True,
        capture_allocation_sizes=(mib, 40 * mib),
        carry_allocation_bytes=mib,
        large_carry_allocation_bytes=0,
        single_segment_allocation_bytes=40 * mib,
    )
    materialized = deferred.materialize_for_capture()
    assert materialized.large_carry_allocation_bytes == 0
    assert materialized.single_segment_allocation_bytes == 40 * mib



