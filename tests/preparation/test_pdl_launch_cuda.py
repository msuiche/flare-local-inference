# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Programmatic dependent launch reaches captured CUDA graphs.

CUDA expresses PDL in a graph as an edge annotation (`CUgraphEdgeData` with the
programmatic source port and dependency type), not as a kernel node attribute,
so an attribute that is dropped on the way through the static launcher leaves no
failing call behind. This test compiles an Inductor forward that emits
`griddepcontrol` waits under the strict static launcher Ignition installs,
captures it, and requires the captured dependency to carry the annotation.

The launch attribute itself is covered without a GPU by
`test_runtime_static_triton.py`, and the allowed annotation byte patterns by
Heliopause's `malformed_edge_annotations_are_rejected_at_capture`.
"""

import ctypes
import os

import pytest
import torch

from ignition import runtime_patches


pytestmark = pytest.mark.skipif(
    os.environ.get('FLARE_RUN_CUDA_TESTS') != '1'
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 9,
    reason='requires explicitly assigned CC >= 9.0 CUDA device',
)

# `CU_KERNEL_NODE_ATTRIBUTE_*` has no PDL entry: a launch with
# `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` records these eight
# bytes on its dependency instead.
PROGRAMMATIC = bytes((1, 0, 1, 0, 0, 0, 0, 0))


def _cuda():
    return ctypes.CDLL('libcuda.so.1')


def _check(cuda, name, status):
    assert status == 0, f'{name}: CUDA status {status}'


def _edges(cuda, graph):
    count = ctypes.c_size_t()
    _check(cuda, 'cuGraphGetEdges_v2(count)',
           cuda.cuGraphGetEdges_v2(ctypes.c_void_p(graph), None, None, None, ctypes.byref(count)))
    sources = (ctypes.c_void_p * count.value)()
    destinations = (ctypes.c_void_p * count.value)()
    data = (ctypes.c_ubyte * 8 * count.value)()
    if count.value:
        _check(cuda, 'cuGraphGetEdges_v2(fill)',
               cuda.cuGraphGetEdges_v2(ctypes.c_void_p(graph), sources, destinations, data,
                                       ctypes.byref(count)))
    return [(sources[i], destinations[i], bytes(data[i])) for i in range(count.value)]


def _cuda_config(**values):
    """Set Inductor options globally; compile workers do not inherit thread-local patches."""

    from torch._inductor import config

    class _Scope:
        def __enter__(self):
            self.prior = {}
            for name, value in values.items():
                owner, _, field = name.rpartition('.')
                target = config
                for part in filter(None, owner.split('.')):
                    target = getattr(target, part)
                self.prior[name] = (target, field, getattr(target, field))
                setattr(target, field, value)

        def __exit__(self, *_):
            for target, field, value in self.prior.values():
                setattr(target, field, value)

    return _Scope()


@pytest.fixture(scope='module', autouse=True)
def patched():
    runtime_patches.apply()
    return True


def test_inductor_pdl_kernels_are_statically_launched_and_captured(tmp_path, monkeypatch):
    from torch._inductor import config

    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path / 'inductor'))
    prior_enable_pdl = config.triton.enable_pdl

    def reduce_rows(value):
        return torch.sum(value, dim=-1, keepdim=True)

    def scale_rows(value):
        return torch.nn.functional.silu(value * 3.0)

    # Strict static launch turns a silently dropped launch attribute into an
    # error at compile time, so a captured annotation comes from the patched
    # static launcher rather than from Triton's own launcher.
    with _cuda_config(**{'triton.enable_pdl': True, 'triton.cudagraphs': False,
                         'use_static_triton_launcher': True,
                         'strict_static_triton_launcher': True}):
        token = torch.randn(32, 256, device='cuda')
        first = torch.compile(reduce_rows, dynamic=False)
        second = torch.compile(scale_rows, dynamic=False)
        from torch._inductor.utils import run_and_get_code
        _, codes = run_and_get_code(lambda value: second(first(value)), token)
        generated = '\n'.join(codes)
        assert 'gdc_wait' in generated and 'gdc_launch_dependents' in generated
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            second(first(token))
        torch.cuda.synchronize()
    assert config.triton.enable_pdl == prior_enable_pdl

    edges = _edges(_cuda(), graph.raw_cuda_graph())
    graph.reset()
    assert [edge for edge in edges if edge[2] == PROGRAMMATIC], edges
