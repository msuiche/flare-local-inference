# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static launch metadata survives cache loading and process boundaries."""

import __future__
import ast
import inspect
import linecache
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path
from types import CodeType, FunctionType, SimpleNamespace

import pytest
import torch
from torch._inductor.runtime import static_triton_launcher as launcher
from torch._inductor.runtime import triton_heuristics as heuristics

from ignition import runtime_patches
from ignition.runtime_patches import static_triton


def _install(monkeypatch, replacements):
    for owner, name, replacement in replacements:
        if hasattr(replacement, '__set_name__'):
            replacement.__set_name__(owner, name)
        monkeypatch.setattr(owner, name, replacement, raising=False)


def _clean_source(monkeypatch):
    replace = static_triton._replace

    def original_source(function, edits, **kwargs):
        source = textwrap.dedent(inspect.getsource(function))
        for before, after in edits:
            if after and source.count(after) == 1:
                source = source.replace(after, before)
        tree = ast.parse(source)
        tree.body[0].decorator_list = []
        filename = f'<clean-static-triton:{function.__qualname__}>'
        flags = __future__.annotations.compiler_flag & function.__code__.co_flags
        module = compile(tree, filename, 'exec', flags=flags, dont_inherit=True)
        code, = (value for value in module.co_consts if isinstance(value, CodeType))
        code = code.replace(co_firstlineno=1)
        result = FunctionType(code, function.__globals__, function.__name__, function.__defaults__)
        result.__kwdefaults__ = function.__kwdefaults__
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        return result

    monkeypatch.setattr(static_triton, '_replace', original_source)
    originals = static_triton.replacements()
    monkeypatch.setattr(static_triton, '_replace', replace)
    additions = {'_attributes_launcher', '_run_launch_attributes', '__getstate__'}
    _install(monkeypatch, [(owner, name, replacement) for owner, name, replacement in originals
                           if not (owner is launcher.StaticallyLaunchedCudaKernel and name in additions)])
    for name in additions:
        if name in launcher.StaticallyLaunchedCudaKernel.__dict__:
            monkeypatch.delattr(launcher.StaticallyLaunchedCudaKernel, name)


@pytest.fixture(params=['clean', 'source-patched'])
def patched(monkeypatch, request):
    if request.param == 'clean':
        _clean_source(monkeypatch)
    _install(monkeypatch, static_triton.replacements())
    return request.param


def _kernel(*, name='kernel', cooperative=True, pdl=False, signature=None, constants=None):
    signature = signature or {0: '*fp32', 1: 'i32', 2: 'constexpr', 3: 'fp32'}
    fn = SimpleNamespace(__name__=name, arg_names=['pointer', 'count', 'width', 'scale'],
                         params=[SimpleNamespace(num=2, is_constexpr=True)])
    metadata = SimpleNamespace(num_warps=4, shared=256, num_ctas=1, global_scratch_size=0,
                               profile_scratch_size=0, launch_cooperative_grid=cooperative,
                               launch_pdl=pdl, tensordesc_meta=None)
    src = SimpleNamespace(fn=fn, signature=signature, constants=constants or {})
    return SimpleNamespace(src=src, metadata=metadata, hash='kernel-hash',
                           _cubin_path='/tmp/kernel.cubin', asm={'cubin': b'cubin'})


@pytest.mark.parametrize('signature,constants', [
    ({0: '*fp32', 1: 'i32', 2: 'constexpr', 3: 'fp32'}, {2: 16, 3: 1.0}),
    ({'pointer': '*fp32', 'count': 'i32', 'width': 'constexpr', 'scale': 'fp32'}, {'width': 16, 'scale': 1.0}),
    ({(0,): '*fp32', (1,): 'i32', (2,): 'constexpr', (3,): 'fp32'}, {(2,): 16, (3,): 1.0}),
])
def test_constructor_preserves_abi_and_filters_all_constant_key_forms(patched, signature, constants):
    kernel = _kernel(signature=signature, constants=constants)
    result = launcher.StaticallyLaunchedCudaKernel(kernel)
    parameters = inspect.signature(launcher.StaticallyLaunchedCudaKernel).parameters
    assert tuple(parameters) == ('kernel',)
    assert parameters['kernel'].annotation is launcher.CompiledKernel
    assert parameters['kernel'].default is inspect.Parameter.empty
    assert result.launch_cooperative_grid
    assert result.runtime_signature == ('*fp32', 'i32')
    assert result.arg_tys == 'Oi'
    assert result.full_constexprs == [2, 3]
    assert result.has_global_scratch and result.has_profile_scratch
    base = launcher.StaticallyLaunchedTritonKernel(kernel)
    assert base.launch_cooperative_grid
    assert base.runtime_signature == ('*fp32', 'i32')


def test_constructor_retains_the_programmatic_serialization_request(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(cooperative=False, pdl=True))
    assert result.launch_pdl and not result.launch_cooperative_grid
    base = launcher.StaticallyLaunchedTritonKernel(_kernel(cooperative=False, pdl=True))
    assert base.launch_pdl and not base.launch_cooperative_grid


def test_pdl_run_requests_programmatic_stream_serialization(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(cooperative=False, pdl=True, constants={2: 16, 3: 1.0}))
    calls = []
    annotations, signature = object(), object()
    result.__dict__['_attributes_launcher'] = (lambda *args: calls.append(args), annotations, signature)
    result.function = 333
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: pytest.fail('PDL launch used static ABI'))
    pointer = object()
    result.run(2, 3, 5, 777, pointer, 19)
    # Positions six and seven are the cooperative and PDL launch attributes.
    assert calls == [(2, 3, 5, 777, 333, False, True, (4, 1, 256),
                      None, None, None, None, None, annotations, signature, (pointer, 19))]


def test_cooperative_and_pdl_requests_share_one_launch(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(cooperative=True, pdl=True, constants={2: 16, 3: 1.0}))
    calls = []
    result.__dict__['_attributes_launcher'] = (lambda *args: calls.append(args), None, None)
    result.function = 333
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: pytest.fail('attributes launch used static ABI'))
    result.run(1, 1, 1, 777, object(), 19)
    assert calls[0][5:7] == (True, True)


def test_cooperative_run_packs_exact_triton_abi_without_duplicate_scratch(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    calls = []
    annotations, signature = object(), object()
    result.__dict__['_attributes_launcher'] = (lambda *args: calls.append(args), annotations, signature)
    result.function = 333
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: pytest.fail('cooperative launch used static ABI'))
    pointer = object()
    result.run(2, 3, 5, 777, pointer, 19)
    assert calls == [(2, 3, 5, 777, 333, True, False, (4, 1, 256),
                      None, None, None, None, None, annotations, signature, (pointer, 19))]
    with pytest.raises(AssertionError, match='Expected 2 args, got 1'):
        result.run(2, 3, 5, 777, pointer)
    assert len(calls) == 1


def test_device_agnostic_cooperative_run_uses_current_device_function(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    result.device_agnostic = True
    result._current_device = lambda: 7
    result.functions = {7: 555}
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: pytest.fail('cooperative launch used static ABI'))
    calls = []
    result.__dict__['_attributes_launcher'] = (lambda *args: calls.append(args), None, None)
    result.run(2, 1, 1, 777, object(), 19)
    assert calls[0][4] == 555


def test_regular_launch_keeps_static_abi_and_null_scratch(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(cooperative=False, constants={2: 16, 3: 1.0}))
    calls = []
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: calls.append(args))
    result.function = 333
    pointer = object()
    result.run(2, 3, 5, 777, pointer, 19)
    assert calls == [(333, 2, 3, 5, 4, 256, 'OiOO', (pointer, 19, None, None), 777)]


def test_pickle_drops_process_launcher_and_recreates_cached_property(patched, monkeypatch):
    from triton.backends.nvidia import driver as cuda_driver
    from triton.runtime import driver

    monkeypatch.setattr(cuda_driver, 'PyKernelArg', SimpleNamespace)
    monkeypatch.setattr(cuda_driver, 'ARG_KERNEL', 1)
    monkeypatch.setattr(cuda_driver, 'ARG_CONSTEXPR', 2)
    monkeypatch.setattr(cuda_driver, 'ARG_TUPLE', 3)
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    metadata_calls, launches = [], []
    utils = SimpleNamespace(launch=lambda *args: launches.append(args),
        build_signature_metadata=lambda signature: metadata_calls.append(signature) or tuple(signature))
    monkeypatch.setattr(driver, '_active', SimpleNamespace(utils=utils))
    first = result._attributes_launcher
    assert result._attributes_launcher is first
    assert metadata_calls == [['*fp32', 'i32']]
    try:
        result.function, result.module = 333, 444
        result.functions, result.modules = {0: 333}, {0: 444}
        restored = pickle.loads(pickle.dumps(result))
    finally:
        result.module = None
        result.modules = {}
    assert '_attributes_launcher' not in restored.__dict__
    assert restored.function is None and restored.module is None
    assert restored.functions == {} and restored.modules == {}
    assert restored.cubin_path is None
    assert restored.cubin_raw == b'cubin'
    second = restored._attributes_launcher
    assert second is restored._attributes_launcher
    assert second is not first
    assert metadata_calls == [['*fp32', 'i32'], ['*fp32', 'i32']]
    restored.function = 888
    restored.run(1, 1, 1, 777, object(), 19)
    assert len(launches) == 1 and launches[0][4] == 888


def test_cooperative_fast_launcher_is_rejected_before_function_binding(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel())
    scope = {'runner': result.run}
    exec('def run(*args):\n    runner(*args)\n', scope)
    run = scope['run']
    run._is_static = True
    tuner = SimpleNamespace(inductor_meta={'use_fast_triton_launcher': True},
                            device_props=SimpleNamespace(type='cuda'))
    assert heuristics.CachingAutotuner._build_fast_launcher(tuner, run) is None


def test_cache_filename_truncation_survives_static_selection_and_raw_reload(patched, tmp_path, monkeypatch):
    monkeypatch.setattr(heuristics, 'triton_cache_dir', lambda device: str(tmp_path))
    monkeypatch.setattr(heuristics, 'triton_hash_to_path_key', lambda value: 'hash-key')
    kernel = _kernel(name='generated_' + 'x' * 300)
    target = tmp_path / 'hash-key' / (kernel.src.fn.__name__[:150] + '.cubin')
    target.parent.mkdir()
    target.write_bytes(b'compiled')
    with torch._inductor.config.patch(use_static_triton_launcher=True, strict_static_triton_launcher=True):
        result = heuristics.StaticTritonCompileResult.can_statically_launch(
            kernel, {}, {'device_type': 'cuda', 'device': 0}, heuristics.HeuristicType.POINTWISE)
    assert isinstance(result, launcher.StaticallyLaunchedCudaKernel)
    assert result.cubin_path == str(target)
    target.unlink()
    result.cubin_path = None
    wrapper = SimpleNamespace(kernel=result, compile_meta={'device_type': 'cuda', 'device': 0})
    heuristics.StaticTritonCompileResult.reload_cubin_path(wrapper)
    assert result.cubin_path == str(target)
    assert target.read_bytes() == b'cubin'
    assert len(target.name) == 156


@pytest.mark.parametrize('device_type,hip,cooperative,pdl,error', [
    ('hip', None, True, False, 'static launch attributes require CUDA'),
    ('hip', None, False, True, 'static launch attributes require CUDA'),
    ('xpu', None, True, False, 'static launch attributes require CUDA'),
    ('xpu', None, False, True, 'static launch attributes require CUDA'),
    ('cuda', '7.0', True, False, 'static launch attributes require CUDA'),
    ('cuda', '7.0', False, True, 'static launch attributes require CUDA'),
])
def test_unsupported_launch_attributes_are_rejected(
    patched, monkeypatch, device_type, hip, cooperative, pdl, error,
):
    kernel = _kernel(cooperative=cooperative, pdl=pdl)
    monkeypatch.setattr(torch.version, 'hip', hip)
    monkeypatch.setattr(heuristics, 'XPU_KERNEL_FORMAT', 'zebin')
    with torch._inductor.config.patch(use_static_triton_launcher=True, strict_static_triton_launcher=True):
        with pytest.raises(heuristics.CannotStaticallyLaunchKernel, match=error):
            heuristics.StaticTritonCompileResult.can_statically_launch(
                kernel, {}, {'device_type': device_type, 'device': 0}, heuristics.HeuristicType.POINTWISE)
    assert kernel._cubin_path == '/tmp/kernel.cubin'


def test_pdl_kernel_selects_the_static_launcher(patched, tmp_path, monkeypatch):
    monkeypatch.setattr(heuristics, 'triton_cache_dir', lambda device: str(tmp_path))
    monkeypatch.setattr(heuristics, 'triton_hash_to_path_key', lambda value: 'hash-key')
    kernel = _kernel(cooperative=False, pdl=True)
    target = tmp_path / 'hash-key' / 'kernel.cubin'
    target.parent.mkdir()
    target.write_bytes(b'compiled')
    with torch._inductor.config.patch(use_static_triton_launcher=True, strict_static_triton_launcher=True):
        result = heuristics.StaticTritonCompileResult.can_statically_launch(
            kernel, {}, {'device_type': 'cuda', 'device': 0}, heuristics.HeuristicType.POINTWISE)
    assert isinstance(result, launcher.StaticallyLaunchedCudaKernel)
    assert result.launch_pdl and not result.launch_cooperative_grid


def test_pdl_fast_launcher_is_rejected_before_function_binding(patched):
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(cooperative=False, pdl=True))
    scope = {'runner': result.run}
    exec('def run(*args):\n    runner(*args)\n', scope)
    run = scope['run']
    run._is_static = True
    tuner = SimpleNamespace(inductor_meta={'use_fast_triton_launcher': True},
                            device_props=SimpleNamespace(type='cuda'))
    assert heuristics.CachingAutotuner._build_fast_launcher(tuner, run) is None


def test_installation_does_not_write_dependency_sources():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.preparation.test_runtime_static_triton import "
            "check_installation_does_not_write_dependency_sources; "
            "check_installation_does_not_write_dependency_sources()",
        ],
        check=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_installation_does_not_write_dependency_sources():
    import builtins
    import io

    dependency = Path(torch.__file__).resolve().parent.parent
    original_open, original_io_open = builtins.open, io.open

    def checked_open(opener):
        def open_file(file, mode='r', *args, **kwargs):
            if isinstance(file, (str, bytes, Path)) and any(flag in mode for flag in 'wax+'):
                path = Path(file).resolve()
                assert not path.is_relative_to(dependency), f'dependency write: {path}'
            return opener(file, mode, *args, **kwargs)
        return open_file

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(builtins, 'open', checked_open(original_open))
        monkeypatch.setattr(io, 'open', checked_open(original_io_open))
        _install(monkeypatch, static_triton.replacements())
    assert not torch.cuda.is_initialized()


def test_clean_source_loses_cooperative_attributes_and_cannot_find_truncated_filename(monkeypatch, tmp_path):
    _clean_source(monkeypatch)
    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    assert not hasattr(result, 'runtime_signature')
    calls = []
    result.C_impl = SimpleNamespace(_launch_kernel=lambda *args: calls.append(args))
    result.function = 333
    result.run(1, 1, 1, 777, object(), 19)
    assert len(calls) == 1
    assert not hasattr(result, '_attributes_launcher')
    monkeypatch.setattr(heuristics, 'triton_cache_dir', lambda device: str(tmp_path))
    monkeypatch.setattr(heuristics, 'triton_hash_to_path_key', lambda value: 'hash-key')
    kernel = _kernel(name='generated_' + 'x' * 300, cooperative=False)
    target = tmp_path / 'hash-key' / (kernel.src.fn.__name__[:150] + '.cubin')
    target.parent.mkdir()
    target.write_bytes(b'compiled')
    with torch._inductor.config.patch(use_static_triton_launcher=True, strict_static_triton_launcher=True):
        with pytest.raises(heuristics.CannotStaticallyLaunchKernel, match='Cubin path not found'):
            heuristics.StaticTritonCompileResult.can_statically_launch(
                kernel, {}, {'device_type': 'cuda', 'device': 0}, heuristics.HeuristicType.POINTWISE)


def test_cooperative_run_records_occupancy_min_compute_sms_and_fixed_policy(patched, monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms

    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    result.__dict__['_attributes_launcher'] = (lambda *args: None, None, None)
    result.function = 444
    queries = []

    def fake_occupancy(function, block_threads, shared_bytes):
        queries.append((function, block_threads, shared_bytes))
        return 2

    monkeypatch.setattr(static_triton, '_query_cooperative_blocks_per_sm', fake_occupancy)
    with track_capture_min_compute_sms() as sm_tracker, static_triton.track_capture_cooperative_policies() as policies:
        # 64 * 3 * 1 = 192 CTAs / 2 blocks per SM = 96 SMs.
        result.run(64, 3, 1, 777, object(), 19)
        # 35 * 1 * 1 = 35 CTAs / 2 blocks per SM = ceil(17.5) = 18 SMs (does not lower max 96).
        result.run(35, 1, 1, 777, object(), 19)
    assert queries == [(444, 128, 256), (444, 128, 256)]
    assert sm_tracker['min_compute_sms'] == 96
    assert policies == {444: 'fixed'}

    # Non-multiple CTA count rounds up with ceiling division.
    with track_capture_min_compute_sms() as sm_tracker:
        result.run(35, 1, 1, 777, object(), 19)
    assert sm_tracker['min_compute_sms'] == 18


def test_cooperative_run_fails_closed_on_occupancy_query_failure_during_capture(patched, monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms

    result = launcher.StaticallyLaunchedCudaKernel(_kernel(constants={2: 16, 3: 1.0}))
    result.__dict__['_attributes_launcher'] = (lambda *args: None, None, None)
    result.function = 555

    def failing_occupancy(function, block_threads, shared_bytes):
        raise RuntimeError('cuOccupancyMaxActiveBlocksPerMultiprocessor failed')

    monkeypatch.setattr(static_triton, '_query_cooperative_blocks_per_sm', failing_occupancy)
    with (
        track_capture_min_compute_sms() as sm_tracker,
        static_triton.track_capture_cooperative_policies() as policies,
    ):
        with pytest.raises(RuntimeError, match='cuOccupancyMaxActiveBlocksPerMultiprocessor failed'):
            result.run(64, 2, 1, 777, object(), 19)
        assert policies == {}
        assert sm_tracker['min_compute_sms'] == 0

    # Conflicting policy declarations fail closed without mutating trackers.
    with static_triton.track_capture_cooperative_policies() as policies:
        static_triton.record_cooperative_grid_policy(555, 'fixed')
        with pytest.raises(ValueError, match='conflicting cooperative_grid_policy'):
            static_triton.record_cooperative_grid_policy(555, 'clamp_largest_axis')
        assert policies == {555: 'fixed'}

    # Failed nested capture does not merge into parent or mask the original exception.
    with static_triton.track_capture_cooperative_policies() as outer:
        static_triton.record_cooperative_grid_policy(555, 'fixed')
        with pytest.raises(RuntimeError, match='inner failure'):
            with static_triton.track_capture_cooperative_policies():
                static_triton.record_cooperative_grid_policy(555, 'clamp_largest_axis')
                static_triton.record_cooperative_grid_policy(666, 'fixed')
                raise RuntimeError('inner failure')
        assert outer == {555: 'fixed'}

    # Normal exit with a conflict on a later key does not partially mutate the outer tracker.
    with static_triton.track_capture_cooperative_policies() as outer:
        static_triton.record_cooperative_grid_policy(555, 'fixed')
        with pytest.raises(ValueError, match='conflicting cooperative_grid_policy'):
            with static_triton.track_capture_cooperative_policies():
                static_triton.record_cooperative_grid_policy(666, 'fixed')
                static_triton.record_cooperative_grid_policy(555, 'clamp_largest_axis')
        assert outer == {555: 'fixed'}


def test_raw_cubin_reloads_use_atomic_writes_instead_of_in_place_open(patched, tmp_path, monkeypatch):
    import builtins

    target = tmp_path / "hash-key" / "kernel.cubin"
    direct_writes = []
    atomic_calls = []
    original_open = builtins.open
    original_write_atomic = static_triton.write_cubin_atomic

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) == target and any(ch in mode for ch in "wax+"):
            direct_writes.append((str(file), mode))
        return original_open(file, mode, *args, **kwargs)

    def tracked_write_atomic(path, data):
        atomic_calls.append((str(path), data))
        return original_write_atomic(path, data)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(static_triton, "write_cubin_atomic", tracked_write_atomic)

    kernel = launcher.StaticallyLaunchedCudaKernel(_kernel())
    kernel.cubin_path = None
    reloaded = kernel.reload_cubin_from_raw(str(target))
    assert reloaded == str(target)
    assert kernel.cubin_path == str(target)
    assert target.read_bytes() == b"cubin"
    assert direct_writes == []
    assert atomic_calls == [(str(target), b"cubin")]
    assert list(target.parent.glob("*.tmp")) == []

    target.unlink()
    agnostic = kernel._agnostic_cubin_path()
    assert agnostic == str(target)
    assert target.read_bytes() == b"cubin"
    assert direct_writes == []
    assert atomic_calls == [(str(target), b"cubin"), (str(target), b"cubin")]
    assert list(target.parent.glob("*.tmp")) == []
