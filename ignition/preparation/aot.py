# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Serializable compiled forwards with caller-owned storage and runtime handles."""

import hashlib
import importlib
import inspect
import operator
import os
import pickle
import struct
import sys
import tempfile
import time
import warnings
import zipfile
import zlib
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from threading import Event, RLock, Thread
from types import MappingProxyType

import torch
from filelock import FileLock
from torch._dynamo.aot_compile_types import SerializableCallable
from torch._dynamo.guards import GuardsStatePickler, _Missing
from torch.fx.experimental.proxy_tensor import make_fx
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table
from torch.utils._pytree import tree_flatten, tree_unflatten, treespec_dumps, treespec_loads

from ignition import runtime_patches

from .compilation import (DEFAULT_CACHE_ROOT, _INVOCATIONS, _OPTIONS, _Invocation, _artifact_kernel_table,
                          _byte_storage, _compile_options, _storage_region, _lower_storage, _compiler_recursion)
from .device_binding import (_filter_static_autotuners, _needs_relocate_or_freeze,
                             bind_device, relocate_inductor, restore_device, restore_prepared_device)
from .host_memory import release_unused

_GUARD_LOCK = RLock()
_GUARD_TENSOR_MODE = ContextVar("flare_guard_tensor_mode", default=None)
_DEFERRED_BINDINGS = ContextVar("flare_deferred_bindings", default=False)
_CHECK_BINDINGS = ContextVar("flare_check_bindings", default=False)
_CHECK_ONLY = ContextVar("flare_check_only_load", default=False)
_RETAIN_SERIALIZED = ContextVar("flare_retain_serialized_inductor", default=True)

_NON_EXECUTION_B12X_ENV = frozenset({
    "B12X_COLLECTIVE_BARRIER_TIMEOUT",
    "B12X_COMPILE_CACHE_DIR",
    "B12X_COMPILE_DISK_CACHE",
    "B12X_COMPILE_MEMORY_CACHE",
    "B12X_COMPILE_MEMORY_CACHE_SIZE",
    "B12X_COMPILE_SPEC_MEMO",
    "B12X_COMPILE_WORKERS",
    "B12X_PREPARATION_TRACE_DIR",
    "B12X_PRINT_COMPILE_PROGRESS",
    "B12X_ROCE_CACHE_DIR",
    "B12X_ROCE_GID_INDEX",
    "B12X_ROCE_HCA",
    "B12X_ROCE_TRAFFIC_CLASS",
    "B12X_TIMING",
    "B12X_TIMING_THRESHOLD_MS",
})

_CORRUPT_ARTIFACT_ERRORS = (
    EOFError,
    pickle.UnpicklingError,
    struct.error,
    zlib.error,
    zipfile.BadZipFile,
)


def _b12x_forward_env():
    """Return sorted execution-relevant B12X_* environment bindings for forward cache identity."""
    return tuple(sorted(
        (name, value)
        for name, value in os.environ.items()
        if name.startswith("B12X_")
        and name not in _NON_EXECUTION_B12X_ENV
        and not name.startswith("B12X_LOG_")
    ))


def _atomic_write_file(path, writer):
    """Write a binary file via a sibling temporary file, closing it before rename or cleanup."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(file.name)
    try:
        with file:
            writer(file)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_compiled_function(artifact, path):
    """Write a compiled forward archive via a sibling temporary file and atomic rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        artifact.save_compiled_function(str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _materialize_frozen_bundle(bundle, materialize_cubin):
    """Atomically recover missing bundled companion files and publish selected cubins."""
    from torch._inductor.triton_bundler import TritonBundler, TritonKernelArtifacts

    real_artifacts = [
        artifact for artifact in bundle.kernel_artifacts
        if isinstance(artifact, TritonKernelArtifacts)
    ]
    if real_artifacts:
        from torch._inductor.runtime.triton_heuristics import triton_cache_dir

        from ignition.runtime_patches.static_triton import write_cubin_atomic
        from .inductor_tuning import _cubin_location

        selected_paths = {
            Path(_cubin_location(result))
            for tuner in bundle.static_autotuners
            for result in tuner.kernel.compile_results
        }
        for artifacts in real_artifacts:
            directory = Path(triton_cache_dir(artifacts.device)) / artifacts.kernel_hash
            for artifact in artifacts.artifacts:
                target = directory / artifact.filename
                if target in selected_paths:
                    continue
                payload = artifact.payload
                if artifact.filename.endswith(".json"):
                    payload = payload.replace(
                        TritonBundler._REPLACE_BYTES, str(directory).encode()
                    )
                write_cubin_atomic(target, payload)
    for tuner in bundle.static_autotuners:
        for result in tuner.kernel.compile_results:
            materialize_cubin(result)


def _load_inductor(data, original, *, frozen=False):
    runtime_patches.apply()
    from torch._functorch._aot_autograd.aot_autograd_result import deserialize_bundled_cache_entry
    from torch._functorch._aot_autograd.runtime_wrappers import SerializableCompiledFunction
    from torch._inductor.standalone_compile import AOTCompiledArtifact

    entry, kernels, constants = pickle.loads(data)
    if kernels or constants:
        raise ValueError("compiled native launches must use runtime kernel bindings")
    # Torch copies graph attributes into runtime wrappers during deserialization.
    entry.compiled_fw.result.inductor_post_grad_graph_str = None
    entry.compiled_fw.result.cache_linemap = None
    relocate_inductor(entry, original, freeze_tuning=frozen)
    graph = entry.compiled_fw.result
    bundle = graph._triton_bundle
    if not _needs_relocate_or_freeze(original, frozen):
        retained = _filter_static_autotuners(bundle, graph.source_code)
        if bundle is not None and (
            len(retained) != len(bundle.static_autotuners)
            or any(left is not right for left, right in zip(retained, bundle.static_autotuners))
        ):
            bundle = replace(bundle, static_autotuners=retained)
            graph._triton_bundle = bundle
    if bundle is not None:
        from .inductor_tuning import _materialize_selected_cubin, _sanitize_static_bundle

        _sanitize_static_bundle(bundle, frozen=frozen)
        if frozen:
            _materialize_frozen_bundle(bundle, _materialize_selected_cubin)
    serialized = (
        zlib.compress(pickle.dumps((entry, kernels, constants)), level=1)
        if _RETAIN_SERIALIZED.get()
        else None
    )
    compiled = deserialize_bundled_cache_entry(entry)
    serializer = getattr(compiled.serialize, "__self__", None)
    if (not isinstance(serializer, SerializableCompiledFunction)
            or getattr(compiled, "__wrapped__", None) is not serializer
            or getattr(compiled, "serialize_fn", None) is not serializer.serialize_fn):
        raise RuntimeError("unsupported bundled Inductor serialization wrappers")
    if frozen and entry.compiled_fw.result._triton_bundle is not None:
        from .device_binding import _freeze_tuning_winners

        # Torch adds config defaults while rebuilding launchers from a static bundle.
        _freeze_tuning_winners(entry.compiled_fw.result._triton_bundle)
    # Loading materializes bundled files in Triton's cache. Keep the portable copy compressed;
    # live kernel owners retain their binaries, launchers, and argument metadata independently.
    for result in (entry, compiled.serialize()):
        graph = result.compiled_fw.result
        if graph._triton_bundle is not None:
            graph._triton_bundle.kernel_artifacts.clear()
    artifact = AOTCompiledArtifact(compiled)
    artifact._flare_graph = entry.compiled_fw.result
    # simple_wraps copies the serializer callback into the execution wrapper's dictionary.
    artifact._flare_serialization_owners = (compiled, serializer)
    return artifact, serialized


class _BindingsChecked(Exception):
    pass


class BindingMismatch(ValueError):
    """Prepared tensor storage differs from the compiled input contract."""


def _guard_object(cls):
    return object.__new__(cls)


class _GuardPickler(GuardsStatePickler):
    """Exclude unguarded kernel resources from prepared Python objects."""

    @classmethod
    def _unpickle_tensor(cls, meta_tensor, device, pytype, dispatch_keys_raw, grad, deferred=False):
        if deferred and _DEFERRED_BINDINGS.get():
            pytype = torch._subclasses.FakeTensor
        mode = _GUARD_TENSOR_MODE.get()
        if mode is None:
            return super()._unpickle_tensor(meta_tensor, device, pytype, dispatch_keys_raw, grad)
        value = mode.fake_tensor_converter.from_meta_and_device(
            mode, meta_tensor, device, pytype,
            torch._C.DispatchKeySet.from_raw_repr(dispatch_keys_raw))
        value.grad = grad
        return value

    def reducer_override(self, obj):
        from triton.runtime import JITFunction
        from torch._dynamo.aot_compile_types import _deserialize_triton_kernel, _serialize_triton_kernel

        if id(obj) in self.empty_values or id(obj) in self.missing_values:
            return super().reducer_override(obj)
        if isinstance(obj, torch.device):
            return restore_device, (obj.type, obj.index)
        if isinstance(obj, torch.Tensor) and obj.device.type != "meta":
            if id(obj) not in self.guard_tree_values:
                return _Missing, ('tensor guard tree',)
            if (type(obj) not in (torch.Tensor, torch.nn.Parameter, torch._subclasses.FakeTensor)
                    or obj.layout != torch.strided or obj.is_nested or obj.is_quantized):
                return super().reducer_override(obj)
            with torch._C._DisableTorchDispatch():
                meta = torch.empty_strided(obj.shape, obj.stride(), dtype=obj.dtype,
                                          device="meta", requires_grad=obj.requires_grad)
            from .forward_metadata import _TENSOR_KINDS, _set_state, _tensor_user_attributes
            if isinstance(obj, torch._subclasses.FakeTensor):
                kinds = _TENSOR_KINDS.get()
                kind = torch._subclasses.FakeTensor if kinds is None else kinds.get(obj, torch._subclasses.FakeTensor)
                deferred = kind is torch._subclasses.FakeTensor
                pytype = torch.Tensor if deferred else kind
            else:
                deferred = False
                pytype = type(obj)
            args = (meta, obj.device, pytype,
                    torch._C._dispatch_keys(obj).raw_repr(), obj.grad, deferred)
            user_attrs = _tensor_user_attributes(obj)
            if user_attrs:
                state = {key: value if id(value) in self.guard_tree_values
                         else _Missing('unguarded attribute')
                         for key, value in user_attrs.items()}
                return type(self)._unpickle_tensor, args, state, None, None, _set_state
            return type(self)._unpickle_tensor, args
        if isinstance(obj, JITFunction):
            return _deserialize_triton_kernel, (_serialize_triton_kernel(obj),)
        from triton.compiler import CompiledKernel

        if isinstance(obj, CompiledKernel):
            raise TypeError(
                "AOT forward guard cannot serialize a compiled Triton kernel; "
                "guard on a pickleable flag instead of a CompiledKernel attribute"
            )
        from .forward_metadata import _uses_custom_object_state

        if _uses_custom_object_state(obj):
            state = {key: value if id(value) in self.guard_tree_values
                     else _Missing('unguarded attribute')
                     for key, value in vars(obj).items()}
            from b12x.preparation.device import DetectedDevice

            if isinstance(obj, DetectedDevice):
                return restore_prepared_device, (type(obj), state)
            return _guard_object, (type(obj),), state
        return super().reducer_override(obj)


@contextmanager
def _guard_serialization():
    from torch._dynamo import guards

    with _GUARD_LOCK:
        original = guards.GuardsStatePickler
        guards.GuardsStatePickler = _GuardPickler
        try:
            yield
        finally:
            guards.GuardsStatePickler = original


@contextmanager
def _guard_code_cache(root):
    """Reuse guard code without retaining construction stacks in executable guards."""
    from torch._dynamo import guards, package

    with _GUARD_LOCK:
        original = guards.build_guard_function
        original_manager = package.load_guard_manager

        def load_manager(state, *args, **kwargs):
            for guard in state.output_graph._guards:
                guard.stack = None
                guard.user_stack = None
            original_parts = guards.get_verbose_code_parts

            def shared_parts(*args, **kwargs):
                return [sys.intern(part) for part in original_parts(*args, **kwargs)]

            guards.get_verbose_code_parts = shared_parts
            try:
                return original_manager(state, *args, **kwargs)
            finally:
                guards.get_verbose_code_parts = original_parts

        def build(code_parts, closure_args):
            key = hashlib.sha256(pickle.dumps((tuple(code_parts), closure_args))).hexdigest()
            path = root / (key + '.bin')
            if path.is_file():
                return pickle.loads(path.read_bytes())
            result = original(code_parts, closure_args)
            _atomic_write_file(path, lambda file: pickle.dump(result, file))
            return result

        token = _GUARD_TENSOR_MODE.set(torch._subclasses.FakeTensorMode())
        guards.build_guard_function = build
        package.load_guard_manager = load_manager
        try:
            yield
        finally:
            package.load_guard_manager = original_manager
            guards.build_guard_function = original
            _GUARD_TENSOR_MODE.reset(token)


def _signature(inputs):
    aliases, result = {}, []
    for value in inputs:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                alias = None
            else:
                storage = value.untyped_storage()
                alias = aliases.setdefault(storage._cdata, len(aliases))
            result.append((tuple(map(int, value.shape)), tuple(map(int, value.stride())),
                           int(value.storage_offset()), value.dtype, value.device, alias))
        elif isinstance(value, (int, torch.SymInt)):
            result.append(int)
        else:
            raise TypeError(f'unsupported compiled input: {type(value)}')
    return tuple(result)


@dataclass
class _Input:
    index: int
    view: tuple | None = None
    region: tuple[int, int] | None = None

    def bind(self, args):
        value = args[self.index]
        if self.view is not None:
            dtype, shape, stride, offset = self.view
            storage = _byte_storage(value) if self.region is None else _storage_region(value, *self.region)
            value = storage.view(dtype).as_strided(shape, stride, offset)
        return value


def _share_storage_descriptors(inputs, signature, calls):
    """Share immutable storage descriptors within one deserialized forward."""
    integers, tuples = {}, {}

    def share(value):
        kind = type(value)
        if kind is int:
            return int, integers.setdefault(value, value)
        if kind in (bool, type(None), torch.dtype, torch.device):
            return kind, value
        if kind is not tuple:
            return None, value
        parts = [share(part) for part in value]
        if any(kind is None for kind, _ in parts):
            return None, value
        kinds = tuple(kind for kind, _ in parts)
        result = tuple(part for _, part in parts)
        pool = tuples.setdefault(kinds, {})
        return (tuple, kinds), pool.setdefault(result, result)

    for item in inputs:
        item.index = share(item.index)[1]
        item.view = share(item.view)[1]
        item.region = share(item.region)[1]
    signature = tuple(share(item)[1] for item in signature)
    for _, _, _, operands, positions in calls:
        for index, operand in enumerate(operands):
            operands[index] = share(operand)[1]
        for index, position in enumerate(positions):
            positions[index] = share(position)[1]
    return signature


def _serialized_triton_launch(kernel, constants, arguments):
    """Preserve one traced launch config without serializing an autotuner."""
    from triton.runtime import JITFunction
    from triton.runtime.autotuner import Autotuner, Config

    if isinstance(kernel, JITFunction):
        return kernel, dict(constants)
    if type(kernel) is not Autotuner or len(kernel.configs) != 1 or not isinstance(kernel.fn, JITFunction):
        raise ValueError("opaque Triton serialization requires a JIT function or one fixed launch config")
    config = kernel.configs[0]
    if (type(config) is not Config or config.pre_hook is not None
            or kernel.user_defined_pre_hook or kernel.user_defined_post_hook
            or kernel.reset_to_zero or kernel.restore_value
            or kernel.early_config_prune is not None or kernel.perf_model is not None
            or kernel._do_bench is not None or kernel.num_warmups is not None
            or kernel.num_reps is not None or kernel.use_cuda_graph):
        raise ValueError("opaque Triton serialization cannot discard autotuner hooks or tuning behavior")
    options = config.all_kwargs()
    conflicts = options.keys() & (constants.keys() | arguments.keys())
    if conflicts:
        raise ValueError("opaque Triton launch config conflicts with arguments: " + ", ".join(sorted(conflicts)))
    return kernel.fn, {**constants, **options}


def _deserialized_triton_launch(kernel_info):
    """Resolve the raw JIT whose fixed options were serialized separately."""
    from torch._dynamo.aot_compile_types import _deserialize_triton_kernel, _serialize_triton_kernel
    from triton.runtime import JITFunction
    from triton.runtime.autotuner import Autotuner, Heuristics

    kernel = _deserialize_triton_kernel(kernel_info)
    # Import restores the module global, including decorators removed from the
    # traced launch. Reapplying them can tune again or duplicate fixed options.
    seen = set()
    while type(kernel) in (Autotuner, Heuristics):
        if id(kernel) in seen:
            raise ValueError("serialized fixed Triton launch has cyclic decorators")
        seen.add(id(kernel))
        kernel = kernel.fn
    if not isinstance(kernel, JITFunction):
        raise ValueError("serialized fixed Triton launch does not resolve to a JIT function")
    if _serialize_triton_kernel(kernel) != kernel_info:
        raise ValueError("serialized fixed Triton launch resolves to a different function")
    return kernel


def _serialized_invocations(invocations):
    """Record opaque launches without their process-local Triton table indices."""
    from torch._library.custom_ops import _maybe_get_opdef
    from torch._dynamo.aot_compile_types import _serialize_triton_kernel

    calls = []
    for call in invocations:
        target = call.target
        leaves = call.leaves
        if target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
            args, kwargs = tree_unflatten(leaves, call.tree)
            kwargs = dict(kwargs)
            kernel = kernel_side_table.get_kernel(kwargs['kernel_idx'])
            constants = kernel_side_table.get_constant_args(kwargs['constant_args_idx'])
            kernel, constants = _serialized_triton_launch(kernel, constants, kwargs['kwargs'])
            name = ('triton', _serialize_triton_kernel(kernel), constants)
            kwargs['kernel_idx'] = kwargs['constant_args_idx'] = None
            leaves, _ = tree_flatten((args, kwargs))
        elif isinstance(target, torch._ops.OpOverload):
            definition = _maybe_get_opdef(target)
            registration = None if definition is None else definition._init_fn.__module__
            name = ('op', target.namespace, target._opname, target._overloadname, registration)
        else:
            raise TypeError(f'cannot serialize native operator: {target}')
        calls.append((name, leaves, treespec_dumps(call.tree), call.operands, call.integers))
    return calls


class StorageBackend(SerializableCallable):
    def __init__(self, module, examples, *, options=None):
        runtime_patches.apply()
        from torch._guards import detect_fake_mode
        from torch._inductor import standalone_compile

        module = make_fx(module, tracing_mode='fake', _allow_non_fake_inputs=True,
                         _disable_torch_fn_metadata_mode=True)(*examples)
        graph = module.graph
        arguments = [node for node in graph.nodes if node.op == 'placeholder']
        examples = [node.meta['val'] for node in arguments]
        self.signature = _signature(examples)
        storages, scalar_inputs, direct_zero_inputs = {}, {}, {}
        for index, node in enumerate(arguments):
            value = node.meta['val']
            if isinstance(value, torch.Tensor) and value.numel() > 0:
                storages.setdefault(value.untyped_storage()._cdata, index)
        for index, node in enumerate(arguments):
            value = node.meta['val']
            if not isinstance(value, torch.Tensor):
                scalar_inputs[node] = _Input(index)
                continue
            storages.setdefault(value.untyped_storage()._cdata, index)
            name = f'_input_{index}'
            if value.numel() == 0:
                direct_zero_inputs[name] = index
            module.register_buffer(name, value)
            with graph.inserting_before(node):
                replacement = graph.get_attr(name)
            replacement.meta = node.meta.copy()
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)

        self.invocations = _lower_storage(module)
        bindings = dict(scalar_inputs)
        for node in list(graph.nodes):
            if node.op != 'get_attr':
                continue
            value = operator.attrgetter(node.target)(module)
            if not isinstance(value, torch.Tensor):
                raise TypeError(f'compiled constant must be a tensor: {node.target}')
            origin = node.meta.get('storage_origin')
            if origin is None and value.numel() == 0 and node.target in direct_zero_inputs:
                index = direct_zero_inputs[node.target]
            else:
                index = storages[value.untyped_storage()._cdata if origin is None else origin[0]]
            with graph.inserting_before(next(iter(graph.nodes))):
                argument = graph.placeholder(f'buffer_{len(bindings)}')
            argument.meta['val'] = value
            bindings[argument] = _Input(index, (value.dtype, tuple(map(int, value.shape)),
                                              tuple(map(int, value.stride())), int(value.storage_offset())),
                                        None if origin is None else origin[1:])
            node.replace_all_uses_with(argument)
            graph.erase_node(node)
        graph.eliminate_dead_code()
        graph.lint()
        arguments = [node for node in graph.nodes if node.op == 'placeholder']
        self.inputs = [bindings[node] for node in arguments]
        examples = [node.meta['val'] for node in arguments]
        module = torch.fx.GraphModule({}, graph)
        with _compiler_recursion(module):
            self.artifact = standalone_compile(module, examples, dynamic_shapes='from_example_inputs',
                fake_mode=detect_fake_mode(examples), options={'config_patches': _compile_options(options)},
                aot=True, donate_graph_module=True)
        self._serialized_artifact = None
        self._cuda_allocation_sizes = None
        self._tuning_frozen = False
        self._bound = None

    def __call__(self, *args):
        identity = tuple((id(value), value.untyped_storage()._cdata, value.storage_offset())
                         if isinstance(value, torch.Tensor) else value for value in args)
        if self._bound is None or identity != self._bound[0]:
            signature = _signature(args)
            if signature != self.signature:
                differences = [(index, expected, actual) for index, (expected, actual)
                               in enumerate(zip(self.signature, signature)) if expected != actual]
                raise BindingMismatch('compiled forward input shapes, layouts, or storage aliases changed: '
                    f'{len(self.signature)} expected inputs, {len(signature)} supplied; '
                    f'first differences (index, expected, actual): {differences[:4]}')
            if _CHECK_BINDINGS.get():
                raise _BindingsChecked
            self._bound = identity, [item.bind(args) for item in self.inputs]
        if _CHECK_BINDINGS.get():
            raise _BindingsChecked
        token = _INVOCATIONS.set(self.invocations)
        try:
            return self.artifact(*self._bound[1])
        finally:
            _INVOCATIONS.reset(token)

    def retire_after_capture(self):
        """Release graph-binding metadata after capture while keeping loaded CUDA kernel owners alive."""
        if getattr(self, "_retired_after_capture", False):
            return
        artifact = getattr(self, "artifact", None)
        graph = getattr(artifact, "_flare_graph", None)
        if getattr(self, "_cuda_allocation_sizes", None) is None and graph is not None:
            self._cuda_allocation_sizes = tuple(
                int(size) for device, size in getattr(graph, "_flare_pool_sizes", ()) if device == "cuda"
            )
        self._bound = None
        self.inputs = ()
        self.signature = ()
        self.invocations = ()
        self._serialized_artifact = None
        if graph is not None:
            import ctypes
            from torch._inductor.runtime.triton_heuristics import CachingAutotuner, StaticTritonCompileResult
            from .inductor_tuning import _kernel_globals

            try:
                module_globals = _kernel_globals(graph)
            except RuntimeError:
                module_globals = None
            if module_globals is not None:
                retained = []
                for value in module_globals.values():
                    if isinstance(value, CachingAutotuner):
                        for result in getattr(value, "compile_results", ()):
                            if isinstance(result, StaticTritonCompileResult):
                                kernel = result.kernel
                                if getattr(kernel, "cubin_raw", None) is not None:
                                    kernel.cubin_raw = None
                                retained.append(kernel)
                            else:
                                retained.append(result)
                    elif isinstance(value, ctypes.CDLL) or (
                        not isinstance(value, type)
                        and type(value).__module__.startswith("torch._inductor.codecache")
                    ):
                        retained.append(value)
                self._retained_kernels = tuple(retained)
                graph.current_callable = None
                self.artifact = None
        self._retired_after_capture = True

    @classmethod
    def serialize_compile_artifacts(cls, fn):
        with _artifact_kernel_table():
            artifact = (fn.artifact.serialize() if fn._serialized_artifact is None
                        else zlib.decompress(fn._serialized_artifact))
        calls = _serialized_invocations(fn.invocations)
        sizes = getattr(fn, "_cuda_allocation_sizes", None)
        if sizes is None:
            graph = getattr(fn.artifact, "_flare_graph", None)
            if graph is None:
                entry, _, _ = pickle.loads(artifact)
                graph = entry.compiled_fw.result
            sizes = tuple(int(size) for device, size in getattr(graph, "_flare_pool_sizes", ())
                          if device == "cuda")
            fn._cuda_allocation_sizes = sizes
        return pickle.dumps((artifact, fn.inputs, calls, fn.signature, fn._tuning_frozen, sizes))

    @classmethod
    def deserialize_compile_artifacts(cls, data):
        fn = cls.__new__(cls)
        artifact, fn.inputs, calls, fn.signature, fn._tuning_frozen, fn._cuda_allocation_sizes = pickle.loads(data)
        devices = {item[4] for item in fn.signature if isinstance(item, tuple) and item[4].type == "cuda"}
        if len(devices) != 1:
            raise ValueError("compiled forwards require exactly one CUDA device")
        original_device = devices.pop()
        fn.signature = tuple((*item[:4], restore_device(item[4].type, item[4].index), item[5])
                             if isinstance(item, tuple) else item for item in fn.signature)
        fn.signature = _share_storage_descriptors(fn.inputs, fn.signature, calls)
        if _CHECK_ONLY.get() and fn._cuda_allocation_sizes is not None:
            fn.invocations = []
            fn.artifact = None
            fn._serialized_artifact = None
            fn._bound = None
            return fn
        fn.invocations = []
        for name, leaves, tree, operands, integers in calls:
            tree = treespec_loads(tree)
            if name[0] == 'triton':
                _, kernel, constants = name
                target = torch.ops.higher_order.triton_kernel_wrapper_mutation
                args, kwargs = tree_unflatten(leaves, tree)
                kwargs = dict(kwargs)
                kwargs['kernel_idx'] = kernel_side_table.add_kernel(_deserialized_triton_launch(kernel))
                kwargs['constant_args_idx'] = kernel_side_table.add_constant_args(constants)
                leaves, _ = tree_flatten((args, kwargs))
            else:
                _, namespace, opname, overload, registration = name
                if registration is not None:
                    importlib.import_module(registration)
                target = getattr(getattr(getattr(torch.ops, namespace), opname), overload)
            fn.invocations.append(_Invocation(target, leaves, tree, operands, integers))
        with _artifact_kernel_table():
            fn.artifact, fn._serialized_artifact = _load_inductor(artifact, original_device,
                                                               frozen=fn._tuning_frozen)
        fn._bound = None
        return fn


def _tensor_storage_span(tensor):
    element_size = tensor.element_size()
    offset_bytes = int(tensor.storage_offset()) * element_size
    if tensor.numel() == 0:
        return offset_bytes, 0
    max_index = sum((int(dim) - 1) * int(step) for dim, step in zip(tensor.shape, tensor.stride()) if dim > 1)
    return offset_bytes, (max_index + 1) * element_size


def rebase_view(tensor):
    """Return a zero-offset view over ``tensor``'s exact storage span without copying data."""
    if not isinstance(tensor, torch.Tensor):
        return tensor
    offset_bytes, span_bytes = _tensor_storage_span(tensor)
    storage = tensor.untyped_storage()
    if offset_bytes == 0 and int(storage.nbytes()) == span_bytes:
        return tensor
    if isinstance(tensor, torch._subclasses.FakeTensor):
        with torch._C._DisableTorchDispatch():
            sub = torch.UntypedStorage(span_bytes, device="meta")
            meta = torch.empty(0, dtype=tensor.dtype, device="meta").set_(sub, 0, tensor.shape, tensor.stride())
            meta.requires_grad_(tensor.requires_grad)
        out = torch._subclasses.FakeTensor(tensor.fake_mode, meta, tensor.device)
        if getattr(tensor, "_is_param", False):
            out._is_param = True
        return out
    sub = storage[offset_bytes : offset_bytes + span_bytes]
    return tensor.new_empty(0, dtype=tensor.dtype).set_(sub, 0, tensor.shape, tensor.stride())


def _rebase_carry(value, _memo=None):
    """Rebase inter-stage carry tensors to storage_offset=0 while preserving exact aliases."""
    if isinstance(value, torch.Tensor):
        offset_bytes, span_bytes = _tensor_storage_span(value)
        storage = value.untyped_storage()
        if offset_bytes == 0 and int(storage.nbytes()) == span_bytes:
            return value
        if _memo is not None and not isinstance(value, torch._subclasses.FakeTensor):
            key = (storage._cdata, offset_bytes, span_bytes)
            sub = _memo.get(key)
            if sub is None:
                sub = _memo[key] = storage[offset_bytes : offset_bytes + span_bytes]
            return value.new_empty(0, dtype=value.dtype).set_(sub, 0, value.shape, value.stride())
        return rebase_view(value)
    if isinstance(value, tuple):
        memo = {} if _memo is None else _memo
        return tuple(_rebase_carry(item, memo) for item in value)
    return value


@dataclass(frozen=True)
class StageTensorSpec:
    """Zero-VRAM tensor contract describing a compiled stage's runtime carry argument."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    stride: tuple[int, ...] | None = None
    requires_grad: bool = False

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        object.__setattr__(self, "device", torch.device(self.device))
        if self.stride is not None:
            object.__setattr__(self, "stride", tuple(int(step) for step in self.stride))

    def to_fake(self, mode):
        with torch._C._DisableTorchDispatch():
            if self.stride is None:
                meta = torch.empty(self.shape, dtype=self.dtype, device="meta")
            else:
                meta = torch.empty_strided(self.shape, self.stride, dtype=self.dtype, device="meta")
            meta.requires_grad_(self.requires_grad)
        return torch._subclasses.FakeTensor(mode, meta, self.device)


@dataclass(frozen=True)
class CompiledStage:
    """One execution stage inside a composite compiled forward."""

    key: str
    forward: object
    example_args: tuple | None = None
    variant: str = "shared"
    namespace_exclude: tuple[str, ...] = ()
    signature: object = None
    reads: tuple | None = None
    writes: str | tuple | None = None
    drop_slots: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "namespace_exclude", tuple(sorted(set(self.namespace_exclude))))
        if self.example_args is not None:
            object.__setattr__(self, "example_args", tuple(self.example_args))
        if self.reads is not None:
            object.__setattr__(self, "reads", tuple(self.reads))
        if isinstance(self.writes, (list, tuple)):
            object.__setattr__(self, "writes", tuple(self.writes))
        if self.drop_slots:
            object.__setattr__(self, "drop_slots", tuple(self.drop_slots))

    @property
    def item_key(self):
        return ("stage", self.key, self.namespace_exclude, self.signature)

    @property
    def template_key(self):
        return (self.key, self.variant, self.namespace_exclude, self.signature)

    @property
    def isolate_outputs(self) -> bool:
        """Whether this stage allocates named carry slots that must stay out of combined intermediate pools."""
        return self.writes not in (None, ())


@dataclass(frozen=True)
class _CompileUnit:
    """One forward or deduplicated stage template scheduled for cache restore or compilation."""

    kind: str
    item_key: object
    target_key: object
    variant: str
    payload: object
    path: Path | None = None
    priority: tuple = ()


@dataclass(frozen=True)
class _StageCompilePayload:
    """Worker serialization wrapper pairing a stage callable with its carry example arguments."""

    forward: object
    example_args: tuple | None
    isolate_outputs: bool = False


def _forward_stages(forward):
    stages_fn = getattr(forward, "compiled_stages", None)
    if not callable(stages_fn):
        return None
    stages = stages_fn()
    if not stages:
        return None
    return tuple(stages)


def _composite_execution_identity(stages, templates):
    parts = tuple((stage.key, templates[stage.template_key].execution_identity) for stage in stages)
    return hashlib.sha256(pickle.dumps(("prepared-composite-v1", parts), protocol=5)).hexdigest()


def _execute(forward):
    return forward()


def _execute_stage(forward, args):
    return forward(*args)


def aot_forward(forward, *, options=None, example_args=None):
    runtime_patches.apply()
    options = _compile_options(options)
    sources = r'.*\.(?:[A-Za-z0-9_]*handle|launch_order|(?:plans|quantizers)\[\d+\])$'
    with _guard_serialization(), torch.compiler.config.patch(unbacked_sources=sources):
        if example_args is None:
            return torch.compile(_execute, backend=partial(StorageBackend, options=options), fullgraph=True,
                                 dynamic=False).aot_compile(((forward,), {}))
        args = tuple(example_args)
        if any(isinstance(item, StageTensorSpec) for item in args):
            from .forward_metadata import dumps, loads

            spec_device = next(item.device for item in args if isinstance(item, StageTensorSpec))
            with bind_device(spec_device):
                loaded = loads(dumps(_StageCompilePayload(forward, args)))
            forward, args = loaded.forward, loaded.example_args
        else:
            args = _rebase_carry(args)
        return torch.compile(_execute_stage, backend=partial(StorageBackend, options=options), fullgraph=True,
                             dynamic=False).aot_compile(((forward, args), {}))


@dataclass
class _GuardedForwardCall:
    function: object
    guards: object
    backend: StorageBackend

    def __call__(self, owner):
        arguments = {"forward": owner}
        if not self.guards.check(arguments):
            raise BindingMismatch(f"prepared forward no longer matches compiled guards: "
                                  f"{self.guards.check_verbose(arguments)}")
        return self.function(owner)


@dataclass
class _GuardedStageCall:
    function: object
    guards: object
    backend: StorageBackend

    def __call__(self, owner, args):
        arguments = {"forward": owner, "args": args}
        if not self.guards.check(arguments):
            raise BindingMismatch(f"prepared stage no longer matches compiled guards: "
                                  f"{self.guards.check_verbose(arguments)}")
        return self.function(owner, args)


@dataclass
class _CapturedForwardResources:
    backend: StorageBackend

    def __call__(self, *args):
        raise RuntimeError("captured forward no longer supports Python execution")


@dataclass
class BoundForward:
    artifact: object
    owner: object
    cache_hit: bool
    pending: object = None
    execution_identity: str | None = None
    takes_args: bool = False
    variant: str | None = None

    def __call__(self):
        if self.takes_args:
            raise TypeError("stage template requires run_for(owner, args)")
        return self.artifact(self.owner)

    def run_for(self, owner, args=None):
        backend = self.backend
        try:
            if self.takes_args:
                return self.artifact(owner, args)
            return self.artifact(owner)
        finally:
            if self.takes_args and backend is not None:
                backend._bound = None

    @property
    def backend(self):
        return (self.artifact.backend
                if isinstance(self.artifact, (_GuardedForwardCall, _GuardedStageCall, _CapturedForwardResources))
                else self.artifact._artifacts.compiled_fn)

    @property
    def capture_allocation_sizes(self):
        """CUDA allocation requests from the compiled forward's memory plan."""
        sizes = getattr(self.backend, "_cuda_allocation_sizes", None)
        if sizes is not None:
            return sizes
        return tuple(int(size) for device, size in self.backend.artifact._flare_graph._flare_pool_sizes
                     if device == "cuda")

    def prepare_capture(self):
        """Retain execution guards and kernel owners after portable cache writes finish."""
        if isinstance(self.artifact, _CapturedForwardResources):
            raise RuntimeError("captured forward no longer supports Python execution")
        if isinstance(self.artifact, (_GuardedForwardCall, _GuardedStageCall)):
            return 0
        state = self.artifact._artifacts
        params = tuple(state.signature.parameters)
        if (params not in (("forward",), ("forward", "args")) or state.runtime_env.closure
                or state.guard_manager is None or not isinstance(state.compiled_fn, StorageBackend)):
            raise RuntimeError("capture requires a storage-bound, closed compiled forward")
        guards = state.guard_manager
        if guards.cache_entry is not None or guards.extra_state is not None:
            raise RuntimeError("capture requires standalone compiled guards")
        backend = state.compiled_fn
        serialization_owners = getattr(backend.artifact, "_flare_serialization_owners", ())
        if serialization_owners and any(owner.serialize_fn is not serialization_owners[0].serialize_fn
                                        for owner in serialization_owners):
            raise RuntimeError("bundled Inductor serializer changed before capture")
        released = len(state.guards_state) + len(backend._serialized_artifact or b"")
        backend._serialized_artifact = None
        for owner in serialization_owners:
            owner.serialize_fn = None
        if serialization_owners:
            backend.artifact._flare_serialization_owners = ()
        # Torch copies loading and serialization metadata into execution wrappers.
        pending = [backend.artifact.inner_fn.compiled_fn, getattr(backend.artifact, "_flare_graph", None)]
        visited = set()
        while pending:
            owner = pending.pop()
            if owner is None or id(owner) in visited:
                continue
            visited.add(id(owner))
            for field, value in (("source_code", ""), ("_triton_bundle", None), ("runnable_graph_str", ""),
                                 ("inductor_provenance_mapping_str", None),
                                 ("inductor_provenance_stack_traces_str", None)):
                if hasattr(owner, field):
                    setattr(owner, field, value)
            pending.append(getattr(owner, "__wrapped__", None))
        # Standalone execution checks the full root, without Dynamo's diff tree or debug lists.
        guards.diff_guard_root = None
        guards.diff_guard_sources.clear()
        guards.code_parts.clear()
        guards.verbose_code_parts = None
        wrapper = _GuardedStageCall if params == ("forward", "args") else _GuardedForwardCall
        self.artifact = wrapper(self.artifact.fn, guards, backend)
        return released

    def retire_after_capture(self):
        """Release Python guards and backend compilation metadata while retaining CUDA kernel owners."""
        if isinstance(self.artifact, (_GuardedForwardCall, _GuardedStageCall)):
            backend = self.artifact.backend
            retire = getattr(backend, "retire_after_capture", None)
            if retire is not None:
                retire()
            self.artifact = _CapturedForwardResources(backend)
            # Guard retirement runs per captured or trial forward while the full model
            # catalog stays live. Collect young temporaries here (escalating to
            # generation 2 only under low host RAM) and scan the full heap once at the
            # phase boundary.
            release_unused(generation=0)


_CACHING_ALLOCATOR_SMALL_SIZE = 1 << 20
_CACHING_ALLOCATOR_BLOCK_ALIGN = 512


def _composite_carry_bytes(stages, templates, *, large_only: bool = False) -> int:
    """Estimate peak persistent carry bytes live across stage boundaries.

    When ``large_only`` is True, exclude allocations ``<= 1 MiB`` (routed to PyTorch's
    disjoint small-block pool) after dropping one largest allocation per multi-pool stage
    so small-pool carries neither trigger nor inflate large-pool carry priming.
    """
    begin_out = 0
    stem_out = 0
    max_body_out = 0
    seen_body = set()
    for index, stage in enumerate(stages[:-1]):
        if stage.writes == ():
            continue
        tkey = stage.template_key
        allocs = templates[tkey].capture_allocation_sizes
        if not allocs:
            continue
        if len(allocs) > 1:
            max_alloc = max(allocs)
            if large_only:
                out_bytes = (
                    sum(size for size in allocs if size > _CACHING_ALLOCATOR_SMALL_SIZE)
                    - (max_alloc if max_alloc > _CACHING_ALLOCATOR_SMALL_SIZE else 0)
                )
            else:
                out_bytes = sum(allocs) - max_alloc
        else:
            low = _CACHING_ALLOCATOR_SMALL_SIZE if large_only else 0
            out_bytes = allocs[0] if low < allocs[0] <= (32 << 20) else 0
        if index == 0:
            begin_out = out_bytes
        elif index == 1:
            stem_out = out_bytes
        elif tkey not in seen_body:
            seen_body.add(tkey)
            max_body_out = max(max_body_out, out_bytes)
    total = begin_out + stem_out + max_body_out
    if total < (16 << 20):
        return total
    # Add 2 MiB alignment slack; capture.py handles cuBLAS workspace isolation separately.
    return total + (2 << 20)


def _composite_single_segment_bytes(stages, templates) -> int:
    """Upper bound on one large-pool segment fitting a staged forward without a separate carry segment.

    PyTorch's CUDACachingAllocator routes requests ``<= 1 MiB`` to a disjoint small-block pool
    and splits large blocks from the front with 512-byte alignment. Even if every large-pool
    allocation of every carry-producing stage remains pinned without coalescing, the suffix
    ``[prefix, W)`` stays contiguously free for every subsequent stage whenever ``W`` is at
    least the returned byte count. Covers Inductor-planned ``AllocationPool``s recorded in
    ``_flare_pool_sizes`` under default single-stream ``CUDACachingAllocator`` settings
    (``roundup_power2_divisions`` and ``max_split_size_mb`` unset), excluding unplanned
    custom-op or side-stream allocations.
    """
    prefix = 0
    peak = 0
    last = len(stages) - 1
    for index, stage in enumerate(stages):
        allocs = templates[stage.template_key].capture_allocation_sizes
        large_bytes = sum(
            ((size + _CACHING_ALLOCATOR_BLOCK_ALIGN - 1) // _CACHING_ALLOCATOR_BLOCK_ALIGN)
            * _CACHING_ALLOCATOR_BLOCK_ALIGN
            for size in allocs
            if size > _CACHING_ALLOCATOR_SMALL_SIZE
        )
        if not large_bytes:
            continue
        peak = max(peak, prefix + large_bytes)
        if index < last and stage.writes != ():
            prefix += large_bytes
    return peak


@dataclass
class CompiledCompositeForward:
    """Ordered pipeline of reusable compiled stage templates captured as one CUDA graph."""

    owner: object
    stages: tuple
    templates: dict
    cache_hit: bool
    capture_allocation_sizes: tuple[int, ...]
    execution_identity: str | None = None
    carry_allocation_bytes: int = 0
    large_carry_allocation_bytes: int | None = None
    single_segment_allocation_bytes: int | None = None

    def __call__(self):
        slots = {}
        last = len(self.stages) - 1
        try:
            for index, stage in enumerate(self.stages):
                bound = self.templates[stage.template_key]
                try:
                    if stage.example_args is None:
                        output = bound.run_for(stage.forward)
                    else:
                        if stage.reads is None:
                            args = slots["carry"]
                        else:
                            assembled = []
                            for ref in stage.reads:
                                if isinstance(ref, tuple):
                                    slot_name, slice_index = ref
                                    assembled.extend(_rebase_carry(tuple(item[slice_index] for item in slots[slot_name])))
                                else:
                                    assembled.extend(slots[ref])
                            args = tuple(assembled)
                        output = bound.run_for(stage.forward, args)
                        args = None
                except BindingMismatch as error:
                    error.template_key = stage.template_key
                    raise
                for drop_name in stage.drop_slots:
                    slots.pop(drop_name, None)
                if index < last:
                    target = "carry" if stage.writes is None else stage.writes
                    rebased = () if output is None else _rebase_carry(output if isinstance(output, tuple) else (output,))
                    output = None
                    if isinstance(target, str):
                        slots.pop(target, None)
                        slots[target] = rebased
                    else:
                        for slot_name, _ in target:
                            slots.pop(slot_name, None)
                        pos = 0
                        for slot_name, count in target:
                            if count < 0:
                                slots[slot_name] = rebased[pos:]
                                pos = len(rebased)
                            else:
                                slots[slot_name] = rebased[pos : pos + count]
                                pos += count
                        if pos != len(rebased):
                            raise ValueError(
                                f"stage {stage.key!r} returned {len(rebased)} tensors for slot layout {target}"
                            )
                    rebased = None
                else:
                    slots.clear()
                    return output
        finally:
            slots.clear()

    def prepare_capture(self):
        released = 0
        for bound in self.templates.values():
            released += bound.prepare_capture()
        return released

    def retire_after_capture(self):
        for bound in self.templates.values():
            bound.retire_after_capture()
        self.stages = ()


@dataclass
class DeferredCompiledForward:
    """Disk-backed handle for a frozen compiled forward materialized on demand for capture."""

    cache: "ForwardCache"
    owner: object
    path: Path
    cache_hit: bool
    capture_allocation_sizes: tuple[int, ...]
    before_run: object = None
    execution_identity: str | None = None

    def prepare_capture(self):
        return 0

    def materialize_for_capture(self):
        token = _RETAIN_SERIALIZED.set(False)
        try:
            with _guard_code_cache(self.cache.root / 'guards'), torch._inductor.config.patch(compile_threads=1):
                bound = self.cache._load(self.owner, self.path, required=True, before_run=self.before_run)
        finally:
            _RETAIN_SERIALIZED.reset(token)
        bound.cache_hit = self.cache_hit
        bound.execution_identity = self.execution_identity
        bound.prepare_capture()
        return bound


@dataclass
class DeferredCompositeForward:
    """Disk-backed handle for a staged composite forward materialized on demand for capture."""

    cache: "ForwardCache"
    owner: object
    template_paths: tuple
    cache_hit: bool
    capture_allocation_sizes: tuple[int, ...]
    before_run: object = None
    execution_identity: str | None = None
    carry_allocation_bytes: int = 0
    large_carry_allocation_bytes: int | None = None
    single_segment_allocation_bytes: int | None = None

    def prepare_capture(self):
        return 0

    def materialize_for_capture(self):
        stages = _forward_stages(self.owner)
        if not stages:
            raise RuntimeError("staged forward returned no stages during capture materialization")
        grouped = {}
        for stage in stages:
            grouped.setdefault(stage.template_key, []).append(stage)
        path_map = dict(self.template_paths)
        templates = {}
        token = _RETAIN_SERIALIZED.set(False)
        try:
            with _guard_code_cache(self.cache.root / 'guards'), torch._inductor.config.patch(compile_threads=1):
                for tkey, group_stages in grouped.items():
                    path = path_map.get(tkey)
                    if path is None:
                        raise RuntimeError(
                            f"staged forward {self.owner!r} requested stage template {tkey!r} "
                            "absent from deferred cache paths"
                        )
                    bound = self.cache._load_stage(group_stages, path, required=True,
                                                   before_run=self.before_run)
                    bound.prepare_capture()
                    templates[tkey] = bound
        finally:
            _RETAIN_SERIALIZED.reset(token)
        return CompiledCompositeForward(
            owner=self.owner,
            stages=stages,
            templates=templates,
            cache_hit=self.cache_hit,
            capture_allocation_sizes=self.capture_allocation_sizes,
            execution_identity=self.execution_identity,
            carry_allocation_bytes=self.carry_allocation_bytes,
            large_carry_allocation_bytes=self.large_carry_allocation_bytes,
            single_segment_allocation_bytes=self.single_segment_allocation_bytes,
        )


_COMPILE_KIND_WEIGHT = {
    "mixed": 5,
    "scored_prefill": 4,
    "prefill": 4,
    "terminal_prefill": 4,
    "speculative": 3,
    "decode": 2,
    "resume": 2,
    "vision": 1,
}


def _compile_priority_key(name, signature):
    """Order longer full-model compilations ahead of smaller forwards to prevent worker tail stalls."""
    kind = getattr(signature, "kind", "")
    batch = getattr(signature, "batch_capacity", 1) or 1
    tokens = max(
        getattr(signature, "token_capacity", 0) or 0,
        getattr(signature, "packed_token_capacity", 0) or 0,
        getattr(signature, "prefill_capacity", 0) or 0,
    )
    return (-_COMPILE_KIND_WEIGHT.get(kind, 0), -(batch * tokens), -tokens, -batch, name)


_COMPILATION_HEARTBEAT_SECONDS = 30.0
_COMPILE_STATUS_RUNNING = "compiling"
_COMPILE_STATUS_FAILING = "failing"
_COMPILE_STATUS_DONE = "done"
_COMPILE_STATUS_FAILED = "failed"
_COMPILE_FAILURE_STATUSES = frozenset({_COMPILE_STATUS_FAILING, _COMPILE_STATUS_FAILED})
_COMPILE_TERMINAL_STATUSES = frozenset({_COMPILE_STATUS_DONE, _COMPILE_STATUS_FAILED})


class _CompilationCollectiveError(Exception):
    """Signals a process-group collective failure during forward compilation."""


class _PeerCompilationFailed(Exception):
    """Signals that a peer rank reported compilation failure during a heartbeat."""


def _group_timeout_seconds(group):
    """Return a Gloo process group timeout in seconds when inspectable."""
    if group is None:
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                # Checked against PyTorch 2.x ProcessGroupGloo default-group lookup.
                group = dist.distributed_c10d._get_default_group()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            group = None
    candidates = [] if group is None else [group]
    get_backend = getattr(group, "_get_backend", None)
    if callable(get_backend):
        try:
            candidates.insert(0, get_backend(torch.device("cpu")))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    for candidate in candidates:
        # Checked against PyTorch 2.x ProcessGroupGloo: configured timedelta lives on options._timeout.
        options = getattr(candidate, "options", None)
        for attr in ("_timeout", "timeout"):
            timeout = getattr(options, attr, None)
            if isinstance(timeout, timedelta):
                seconds = timeout.total_seconds()
                if seconds > 0:
                    return seconds
    return None


def _compilation_timeouts(group):
    """Return (heartbeat_interval, stall_timeout) in seconds derived from the Gloo group timeout."""
    timeout = _group_timeout_seconds(group)
    if timeout is None:
        from .rank_group import _PREPARATION_TIMEOUT

        # Safe for the two-hour preparation group timeout when backend metadata is unavailable.
        return _COMPILATION_HEARTBEAT_SECONDS, _PREPARATION_TIMEOUT.total_seconds()
    return min(_COMPILATION_HEARTBEAT_SECONDS, timeout / 4.0), timeout


class _CompilationHeartbeat:
    """Coordinate main-thread Gloo status heartbeats across compilation and bounded pool close."""

    def __init__(self, group, rank_count):
        self.group = group
        self.rank_count = rank_count
        self.heartbeat_interval, self.stall_timeout = _compilation_timeouts(group)
        now = time.monotonic()
        self.last_progress = now
        self.next_heartbeat = now + self.heartbeat_interval
        self.collective_error = None

    def exchange_status(self, status):
        import torch.distributed as dist

        statuses = [None] * self.rank_count
        dist.all_gather_object(statuses, status, group=self.group)
        return statuses

    def _send_heartbeat(self, status):
        statuses = self.exchange_status(status)
        self.next_heartbeat = time.monotonic() + self.heartbeat_interval
        return statuses

    def poll(self):
        """Send a running heartbeat when due; raise on peer failure or collective fault."""
        if time.monotonic() < self.next_heartbeat:
            return
        try:
            statuses = self._send_heartbeat(_COMPILE_STATUS_RUNNING)
        except Exception as failure:
            raise _CompilationCollectiveError from failure
        if any(state in _COMPILE_FAILURE_STATUSES for state in statuses):
            raise _PeerCompilationFailed

    def next_completed(self, pending):
        """Wait for one pending item while honoring heartbeat and per-completion stall bounds."""
        while True:
            item = _pop_completed(pending)
            if item is not None:
                self.last_progress = time.monotonic()
                return item
            now = time.monotonic()
            if now - self.last_progress >= self.stall_timeout:
                raise TimeoutError(
                    f"forward compilation made no progress for {self.stall_timeout:.1f}s"
                )
            self.poll()
            now = time.monotonic()
            remaining = min(self.next_heartbeat - now, self.last_progress + self.stall_timeout - now)
            item = _completed(pending, timeout=max(0.0, remaining))
            if item is not None:
                self.last_progress = time.monotonic()
                return item

    def close_compiler(self, compiler_scope, compiler, *, closing_status):
        """Close compiler_scope on a daemon thread with bounded heartbeating up to stall_timeout."""
        if compiler is None:
            compiler_scope.close()
            return
        # compiler_scope holds only CompilePool; transfer its exit callbacks on the main thread so
        # enclosing ExitStack unwind never races a still-running closer after timeout or fault.
        closing_scope = compiler_scope.pop_all()
        close_done = Event()
        close_error = None
        close_timed_out = False

        def run_close():
            nonlocal close_error
            try:
                closing_scope.close()
            except BaseException as failure:  # noqa: BLE001 - Re-raise on main thread after join.
                close_error = failure
            finally:
                close_done.set()

        closer = Thread(target=run_close, name="forward-compiler-close", daemon=True)
        closer.start()
        try:
            if self.collective_error is None:
                close_deadline = time.monotonic() + self.stall_timeout
                while not close_done.is_set():
                    now = time.monotonic()
                    if now >= close_deadline:
                        close_timed_out = True
                        break
                    if now >= self.next_heartbeat:
                        try:
                            self._send_heartbeat(closing_status)
                        except Exception as failure:
                            self.collective_error = failure
                            break
                        if close_done.is_set():
                            break
                        now = time.monotonic()
                        if now >= close_deadline:
                            close_timed_out = True
                            break
                    remaining = max(0.0, min(self.next_heartbeat, close_deadline) - now)
                    close_done.wait(timeout=remaining)
        finally:
            if self.collective_error is not None:
                closer.join(timeout=self.heartbeat_interval)
                if closer.is_alive():
                    self.collective_error.add_note(
                        f"compiler shutdown still running after {self.heartbeat_interval:.1f}s "
                        "following collective error"
                    )
            elif close_done.is_set():
                closer.join()
        if close_timed_out and not close_done.is_set() and self.collective_error is None:
            raise TimeoutError(f"compiler shutdown timed out after {self.stall_timeout:.1f}s")
        if close_error is not None:
            raise close_error

    def wait_for_peers(self, status):
        """Hold finished ranks in lockstep status exchanges until every rank is terminal."""
        # Each iteration blocks in Gloo until active peers reach their next heartbeat or finish.
        while True:
            statuses = self.exchange_status(status)
            if all(state in _COMPILE_TERMINAL_STATUSES for state in statuses):
                return


def _pop_completed(pending):
    for index, item in enumerate(pending):
        future = item[-2].pending
        if future is None or future.done():
            return pending.pop(index)
    return None


def _completed(pending, *, timeout=None):
    item = _pop_completed(pending)
    if item is not None:
        return item
    if timeout is not None:
        wait([item[-2].pending for item in pending], timeout=max(0.0, timeout),
             return_when=FIRST_COMPLETED)
        return _pop_completed(pending)
    while True:
        wait([item[-2].pending for item in pending], return_when=FIRST_COMPLETED)
        item = _pop_completed(pending)
        if item is not None:
            return item


def allocation_order(names, sizes, coordinator=None):
    """Order compiled forwards by largest allocation request, agreed across ranks."""
    names = tuple(names)
    ranks = [(names, sizes)]
    if coordinator is not None:
        import torch.distributed as dist

        ranks = [None] * len(coordinator.ranks)
        dist.all_gather_object(ranks, (names, sizes), group=coordinator.group)
        if any(selected != names or requests.keys() != sizes.keys() for selected, requests in ranks):
            raise ValueError("tensor-parallel capture requires matching forward catalogs")

    def priority(name):
        requests = [rank_sizes[name] for _, rank_sizes in ranks if name in rank_sizes]
        return (bool(requests), max((max(allocations, default=0) for allocations in requests), default=0),
                max((sum(allocations) for allocations in requests), default=0))

    return tuple(sorted(names, key=priority, reverse=True))


# Command-line, planning, display, and diagnostic direct-execution sources do not change compiled forwards.
_COMMAND_SOURCES = ('cli', 'direct', 'errors.py', 'planning.py', 'progress.py')
# Nor does writing and signing the core file after preparation.
_PUBLICATION_SOURCES = ('preparation/model_core.py', 'preparation/core_file.py', 'preparation/protection.py')


def _variant_compilers(selections):
    """Assign each selected forward variant to the least loaded rank that selects it.

    `selections[i]` maps each forward name to the variant the group's rank `i` binds. Returns
    {(name, variant): i}; ties go to the lowest rank, so every rank derives the same assignment.
    """
    assigned, compilers = [0] * len(selections), {}
    for name in selections[0]:
        for variant in dict.fromkeys(chosen[name] for chosen in selections):
            compiler = min((index for index, chosen in enumerate(selections) if chosen[name] == variant),
                           key=assigned.__getitem__)
            assigned[compiler] += 1
            compilers[name, variant] = compiler
    return compilers


def _balance_compilations(counts, workers):
    """Spread forwards missing from one host's cache over its ranks' compilers.

    Rank `i` must compile `counts[i]` forwards with `workers[i]` workers; a rank without admitted
    workers lends all of them. Returns, per rank, the (owner, index)
    forwards it compiles: each rank keeps its own until lending one finishes sooner elsewhere.
    Every rank derives the same assignment.
    """
    if not any(workers):
        raise MemoryError("no rank on this host has room for a forward compiler")
    assigned = [[(owner, index) for index in range(count)] for owner, count in enumerate(counts)]
    able = [rank for rank, count in enumerate(workers) if count]

    def finish(rank, extra=0):
        held = len(assigned[rank]) + extra
        return -(-held // workers[rank]) if workers[rank] else float("inf") if held else 0

    while True:
        busiest = max(range(len(counts)), key=lambda rank: (finish(rank), -rank))
        idlest = min(able, key=lambda rank: (finish(rank, 1), rank))
        if finish(idlest, 1) >= finish(busiest):
            return assigned
        assigned[idlest].append(assigned[busiest].pop())


def _resolve_shared_path(root, name):
    candidate = Path(name)
    if root is None:
        return candidate
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"shared forward artifact path must stay relative to cache root: {name!r}")
    return Path(root) / candidate


def _share_artifacts(owned, group, ranks, root=None):
    """Copy every rank's compiled forwards to ranks on other hosts, resolved under each host's `root`.

    `owned[i]` lists the artifacts rank `ranks[i]` compiled. When `root` is provided,
    entries are cache-root-relative POSIX paths so hosts with different cache directories
    exchange artifacts without assuming identical absolute paths.
    """
    import torch.distributed as dist

    me = ranks.index(dist.get_rank())
    digests = [None] * len(ranks)
    dist.all_gather_object(digests, {path: hashlib.sha256(_resolve_shared_path(root, path).read_bytes()).hexdigest()
                                     for path in owned[me]}, group=group)

    def current(path, digest):
        try:
            return hashlib.sha256(_resolve_shared_path(root, path).read_bytes()).hexdigest() == digest
        except OSError:
            return False

    missing = {path for index, compiled in enumerate(digests) if index != me
               for path, digest in compiled.items() if not current(path, digest)}
    wanted = [None] * len(ranks)
    dist.all_gather_object(wanted, sorted(missing), group=group)
    wanted = set().union(*wanted)
    for index, compiled in enumerate(digests):
        for path in sorted(wanted.intersection(compiled)):
            payload = [_resolve_shared_path(root, path).read_bytes() if index == me else None]
            dist.broadcast_object_list(payload, src=ranks[index], group=group)
            if path in missing:
                target = _resolve_shared_path(root, path)
                _atomic_write_file(target, lambda file: file.write(payload[0]))
                missing.discard(path)


class ForwardCache:
    """Load complete compiled forwards before tracing the serving catalog."""

    def __init__(self, *, namespace, device, root=None, headroom_bytes=0, options=None, compile_workers=None,
                 lock_gpu_clocks=False):
        runtime_patches.apply()
        import flashinfer
        from torch._inductor.codecache import torch_key

        self.device = torch.device(device)
        self.headroom_bytes = headroom_bytes
        self.compile_workers = compile_workers
        self.lock_gpu_clocks = lock_gpu_clocks
        self.options = MappingProxyType(_compile_options(options))
        properties = torch.cuda.get_device_properties(device)
        options = {name: value for name, value in self.options.items() if name != 'compile_threads'}
        key_tail = (options, _b12x_forward_env(), torch_key(), runtime_patches.identity(),
                    properties.name, properties.major, properties.minor, properties.multi_processor_count)
        key = hashlib.sha256(pickle.dumps((namespace, *key_tail)))
        from .source_identity import current_source_roots, forward_source_identity

        ignition_root = Path(__file__).resolve().parents[1]
        excluded_dirs = [ignition_root / entry for entry in _COMMAND_SOURCES if not entry.endswith('.py')]
        excluded_files = [
            ignition_root / '__main__.py',
            *(ignition_root / entry for entry in _COMMAND_SOURCES if entry.endswith('.py')),
            *(ignition_root / entry for entry in _PUBLICATION_SOURCES),
        ]
        sources_digest = forward_source_identity(
            ignition_root,
            Path(flashinfer.__file__).resolve().parent,
            excluded_directories=excluded_dirs,
            excluded_files=excluded_files,
            extra_roots=current_source_roots(),
        )
        key.update(b'\0sources\0' + bytes.fromhex(sources_digest))
        root = DEFAULT_CACHE_ROOT if root is None else Path(root)
        self._namespace = dict(namespace) if isinstance(namespace, dict) else namespace
        self._key_tail = key_tail
        self._sources_digest = sources_digest
        self._forwards_root = root / 'forwards'
        self._excluded_roots = {}
        self.root = self._forwards_root / key.hexdigest()

    @property
    def _share_root(self):
        return getattr(self, '_forwards_root', self.root)

    def _root_for(self, exclude_keys=()):
        """Return the cache root for a forward or stage excluding optional namespace keys."""
        if not exclude_keys:
            return self.root
        forwards_root = getattr(self, '_forwards_root', None)
        namespace = getattr(self, '_namespace', None)
        if forwards_root is None or not isinstance(namespace, dict):
            return self.root
        exclude = tuple(sorted(set(exclude_keys)))
        cached = self._excluded_roots.get(exclude)
        if cached is not None:
            return cached
        filtered = {name: value for name, value in namespace.items() if name not in exclude}
        if len(filtered) == len(namespace):
            self._excluded_roots[exclude] = self.root
            return self.root
        key = hashlib.sha256(pickle.dumps((filtered, *self._key_tail)))
        key.update(b'\0sources\0' + bytes.fromhex(self._sources_digest))
        path = forwards_root / key.hexdigest()
        self._excluded_roots[exclude] = path
        return path

    def _catalog_roots(self, functions):
        """Return every distinct cache root touched by ``functions`` in deterministic sorted order."""
        roots = {self.root}
        for forward in functions.values():
            stages = _forward_stages(forward)
            if stages is not None:
                for stage in stages:
                    roots.add(self._root_for(stage.namespace_exclude))
            else:
                roots.add(self._root_for(getattr(forward, "compilation_namespace_exclude", ())))
        return tuple(sorted(roots))

    def prepare(self, forward, *, name, signature, progress=None):
        """Bind and warm one callable on the caller's preparation stream."""
        if _forward_stages(forward) is not None:
            return self.prepare_many({name: forward}, {name: signature}, progress=progress, stream=False)[name]
        with self._publication_lock(roots=self._catalog_roots({name: forward})), _guard_code_cache(self.root / 'guards'):
            bound, path = self._prepare(forward, name=name, signature=signature, progress=progress)
            result = self._warm(bound, path, name=name, progress=progress)
            release_unused()
            return result

    @contextmanager
    def _publication_lock(self, coordinator=None, *, roots=None):
        """Hold this host's cache roots against other launches from compilation through binding.

        Cached variants share filenames, so another launch must not replace a catalog still in
        use. When forwards or stages exclude namespace keys, all distinct touched cache roots are
        locked in sorted path order to prevent concurrent writes and deadlocks across sibling
        namespaces. Ranks on one host share its cache directory: the host's first rank holds the
        locks for all of them. No rank compiles before every host's locks are held, and no host
        releases them before every rank has bound its forwards.
        """
        host, hosts, holder = None, [None], True
        if coordinator is not None:
            import torch.distributed as dist

            index = coordinator.ranks.index(dist.get_rank())
            host = coordinator.hosts[index]
            holder = coordinator.hosts.index(host) == index
            hosts = sorted(set(coordinator.hosts))
        lock_roots = (self.root,) if not roots else tuple(sorted({Path(root) for root in roots}))
        locks = []
        try:
            # Hosts lock in one order, and roots lock in sorted path order, preventing circular waits.
            for turn in hosts:
                if holder and turn == host:
                    for lock_root in lock_roots:
                        lock_root.mkdir(parents=True, exist_ok=True)
                        lock = FileLock(lock_root / 'publication.lock')
                        lock.acquire()
                        locks.append(lock)
                if coordinator is not None:
                    dist.barrier(group=coordinator.group)
            yield
            # A failure skips this barrier: the failing rank's peers learn of it collectively.
            if coordinator is not None:
                dist.barrier(group=coordinator.group)
        finally:
            for lock in reversed(locks):
                lock.release()

    def prepare_many(self, functions, signatures, *, progress=None, coordinator=None, materialize=None,
                     warmup=nullcontext, before_run=None, stream=False, _locked=False):
        """Trace and compile in workers, then bind and warm on the owning rank.

        ``before_run`` restores mutable input state before every parent-rank
        binding check and warmup; worker compilation uses tensor metadata.
        When ``stream`` is true, each warmed forward is saved to the cache and
        returned as a ``DeferredCompiledForward`` instead of retaining every
        compiled graph, guard tree, and CUDA module in host memory at once.
        """
        # Compiler workers own parallel compilation; artifact binding needs no second worker pool.
        lock = nullcontext() if _locked else self._publication_lock(
            coordinator, roots=self._catalog_roots(functions),
        )
        with lock, torch._inductor.config.patch(compile_threads=1):
            return self._prepare_many(functions, signatures, progress=progress,
                                      coordinator=coordinator, materialize=materialize, warmup=warmup,
                                      before_run=before_run, stream=stream)

    def _composite_sizes(self, stages, sizes_cache, path_for):
        """Collect concatenated allocation sizes across unique stage templates in ``stages``."""
        composite_sizes = []
        seen = set()
        for stage_item in stages:
            tkey = stage_item.template_key
            if tkey in seen:
                continue
            seen.add(tkey)
            allocs = sizes_cache.get(tkey)
            if allocs is None:
                allocs = sizes_cache[tkey] = self._allocation_sizes(path_for(stage_item))
            composite_sizes.extend(allocs)
        return tuple(composite_sizes)

    def _collect_stage_templates(self, functions, signatures):
        """Partition ``functions`` into plain forwards and deduplicated stage templates."""
        stages_map = {}
        stage_groups = {}
        stage_priorities = {}
        for name, forward in functions.items():
            stages = _forward_stages(forward)
            if stages is None:
                continue
            stages_map[name] = stages
            priority = _compile_priority_key(name, signatures[name])
            for stage in stages:
                tkey = stage.template_key
                stage_groups.setdefault(tkey, []).append((name, stage))
                previous = stage_priorities.get(tkey)
                if previous is None or priority < previous:
                    stage_priorities[tkey] = priority
        return stages_map, stage_groups, stage_priorities

    def _prepare_many(self, functions, signatures, *, progress, coordinator, materialize, warmup,
                      before_run, stream=False):
        from ignition.progress import phase
        from .compile_pool import CompilePool
        from .inductor_tuning import InductorSelections

        if coordinator is not None:
            return self._prepare_ranks(functions, signatures, coordinator, progress=progress,
                                       materialize=materialize, warmup=warmup, before_run=before_run,
                                       stream=stream)
        selections = InductorSelections(self.device, lock_gpu_clocks=self.lock_gpu_clocks,
                                        source_identity=self.root.name)
        stages_map, stage_groups, stage_priorities = self._collect_stage_templates(functions, signatures)
        plain_names = [name for name in functions if name not in stages_map]
        compiled, loaded, cached_hits, sizes_cache, paths, pending = {}, {}, set(), {}, {}, []
        stage_paths, stage_cached_hits, stage_sizes_cache, stage_saved = {}, set(), {}, set()
        missing_items = []
        total_compile_units = len(plain_names) + len(stage_groups)
        with phase(progress, "Compile model forwards", total=total_compile_units) as stage:
            check_token = _CHECK_ONLY.set(stream)
            try:
                for name in plain_names:
                    forward = functions[name]
                    with _guard_code_cache(self.root / 'guards'):
                        bound, path = self._restore(
                            forward, name=name, signature=signatures[name],
                            deferred=materialize is not None,
                            before_run=None if before_run is None else lambda name=name: before_run(name),
                        )
                    if bound is not None:
                        if materialize is None and bound.cache_hit:
                            if stream:
                                cached_hits.add(name)
                                sizes_cache[name] = bound.capture_allocation_sizes
                                bound = None
                                release_unused(generation=0)
                            else:
                                loaded[name] = bound
                        paths[name] = path
                        stage.update(advance=1)
                    else:
                        missing_items.append(_CompileUnit(
                            kind="forward",
                            item_key=name,
                            target_key=name,
                            variant="shared",
                            payload=forward,
                            path=path,
                            priority=_compile_priority_key(name, signatures[name]),
                        ))
            finally:
                _CHECK_ONLY.reset(check_token)
            # Validate stage templates with _CHECK_ONLY=True so cache lookup holds no live Inductor
            # graphs and accepts zero-VRAM StageTensorSpec placeholders.
            stage_check_token = _CHECK_ONLY.set(True)
            try:
                for tkey, entries in stage_groups.items():
                    rep_stage = entries[0][1]
                    path = self._stage_path(rep_stage)
                    with _guard_code_cache(self.root / 'guards'):
                        bound, path = self._restore_stage(
                            entries, path, deferred=materialize is not None, before_run=before_run,
                        )
                    if bound is not None:
                        stage_cached_hits.add(tkey)
                        stage_sizes_cache[tkey] = bound.capture_allocation_sizes
                        stage_paths[tkey] = path
                        bound = None
                        release_unused(generation=0)
                        stage.update(advance=1)
                    else:
                        missing_items.append(_CompileUnit(
                            kind="stage",
                            item_key=rep_stage.item_key,
                            target_key=tkey,
                            variant=rep_stage.variant,
                            payload=rep_stage,
                            path=path,
                            priority=stage_priorities[tkey],
                        ))
            finally:
                _CHECK_ONLY.reset(stage_check_token)
            if missing_items:
                missing_items.sort(key=lambda unit: unit.priority)
                with CompilePool(self.device, headroom_bytes=self.headroom_bytes, options=self.options,
                                 compile_workers=self.compile_workers) as compiler:
                    def finish():
                        unit, bound, path = _completed(pending)
                        try:
                            with _guard_code_cache(self.root / 'guards'):
                                if bound.pending is not None:
                                    bound.pending.result()
                                if unit.kind == "stage":
                                    stage_paths[unit.target_key] = path
                                else:
                                    paths[unit.target_key] = path
                        except Exception as error:
                            raise RuntimeError(f"failed to prepare compiled {unit.kind} {unit.target_key}") from error
                        stage.update(advance=1)

                    for unit in missing_items:
                        if unit.kind == "stage":
                            rep_stage = unit.payload
                            if rep_stage.example_args is not None or rep_stage.isolate_outputs:
                                future = compiler.submit(
                                    rep_stage.forward, unit.path,
                                    example_args=rep_stage.example_args,
                                    isolate_outputs=rep_stage.isolate_outputs,
                                )
                            else:
                                future = compiler.submit(rep_stage.forward, unit.path)
                            bound = BoundForward(
                                None, rep_stage.forward, False, future,
                                takes_args=rep_stage.example_args is not None,
                            )
                        else:
                            future = compiler.submit(unit.payload, unit.path)
                            bound = BoundForward(None, unit.payload, False, future)
                        pending.append((unit, bound, unit.path))
                        if len(pending) >= compiler.workers:
                            finish()
                    while pending:
                        finish()
        release_unused()
        if materialize is not None:
            materialize()
            for name in tuple(stages_map):
                stages_map[name] = _forward_stages(functions[name])
        sizes = {
            name: self._composite_sizes(
                stages_map[name], stage_sizes_cache, lambda s: stage_paths[s.template_key],
            )
            for name in stages_map
        }
        if len(functions) > 1:
            for name in functions:
                if name not in sizes:
                    sizes[name] = (loaded[name].capture_allocation_sizes if name in loaded
                                   else sizes_cache[name] if name in sizes_cache
                                   else self._allocation_sizes(paths[name]))
            ordered_names = allocation_order(functions, sizes)
        else:
            ordered_names = tuple(functions)
        with phase(progress, "Warm compiled forwards", total=len(functions)) as stage:
            for name in ordered_names:
                forward = functions[name]
                call_before_run = None if before_run is None else (lambda name=name: before_run(name))
                try:
                    with _guard_code_cache(self.root / 'guards'):
                        if name in stages_map:
                            compiled[name] = self._warm_staged_single(
                                name, forward, stages_map[name], stage_paths=stage_paths,
                                stage_cached_hits=stage_cached_hits, stage_saved=stage_saved,
                                composite_sizes=sizes[name], selections=selections, warmup=warmup,
                                before_run=call_before_run, materialize=materialize, stream=stream,
                            )
                        else:
                            if name in loaded:
                                bound = loaded.pop(name)
                            else:
                                try:
                                    bound = self._load(forward, paths[name], required=True,
                                                       before_run=call_before_run)
                                except BindingMismatch:
                                    if materialize is None:
                                        raise
                                    bound = BoundForward(aot_forward(forward, options=self.options), forward, False)
                                else:
                                    if materialize is None and name not in cached_hits:
                                        bound.cache_hit = False
                            warmed = self._warm(bound, paths[name], name=name, progress=None,
                                                selections=selections, warmup=warmup,
                                                before_run=call_before_run)
                            if stream:
                                compiled[name] = DeferredCompiledForward(
                                    cache=self,
                                    owner=forward,
                                    path=paths[name],
                                    cache_hit=warmed.cache_hit,
                                    capture_allocation_sizes=warmed.capture_allocation_sizes,
                                    before_run=call_before_run,
                                    execution_identity=warmed.execution_identity,
                                )
                                selections.release(warmed)
                                del bound, warmed
                                release_unused(generation=0)
                            else:
                                warmed.prepare_capture()
                                selections.release(warmed)
                                compiled[name] = warmed
                                del bound, warmed
                                release_unused(generation=0)
                except Exception as error:
                    if materialize is None:
                        raise RuntimeError(f"failed to prepare compiled forward {name}") from error
                    raise
                stage.update(advance=1)
        release_unused()
        return compiled

    def _warm_staged_single(self, name, forward, stages, *, stage_paths, stage_cached_hits, stage_saved,
                            composite_sizes, selections, warmup, before_run, materialize, stream):
        grouped = {}
        for stage_item in stages:
            grouped.setdefault(stage_item.template_key, []).append(stage_item)
        template_paths = [(tkey, stage_paths[tkey]) for tkey in grouped]
        recompiled = set()

        def _recompile_stage(tkey):
            rep = grouped[tkey][0]
            path = stage_paths[tkey]
            path.parent.mkdir(parents=True, exist_ok=True)
            stage_options = dict(self.options)
            if rep.isolate_outputs and stage_options.get("memory_pool") == "combined":
                stage_options["memory_pool"] = "intermediates"
            artifact = aot_forward(rep.forward, options=stage_options, example_args=rep.example_args)
            _save_compiled_function(artifact, path)
            stage_cached_hits.discard(tkey)
            stage_saved.discard(tkey)
            recompiled.add(tkey)

        while True:
            templates = {}
            all_cached = True
            for tkey, group_stages in grouped.items():
                path = stage_paths[tkey]
                cached = tkey in stage_cached_hits
                all_cached = all_cached and cached
                try:
                    bound = self._load_stage(group_stages, path, required=True, before_run=before_run)
                except BindingMismatch:
                    if materialize is None or tkey in recompiled:
                        raise
                    _recompile_stage(tkey)
                    bound = self._load_stage(group_stages, path, required=True, before_run=before_run)
                    cached = False
                    all_cached = False
                bound.cache_hit = cached
                selections.register(bound)
                templates[tkey] = bound
            if recompiled:
                composite_sizes = tuple(
                    size for tkey in grouped for size in templates[tkey].capture_allocation_sizes
                )
            carry_bytes = _composite_carry_bytes(stages, templates)
            large_carry_bytes = _composite_carry_bytes(stages, templates, large_only=True)
            single_segment_bytes = _composite_single_segment_bytes(stages, templates)
            composite = CompiledCompositeForward(
                owner=forward,
                stages=stages,
                templates=templates,
                cache_hit=all_cached,
                capture_allocation_sizes=composite_sizes,
                carry_allocation_bytes=carry_bytes,
                large_carry_allocation_bytes=large_carry_bytes,
                single_segment_allocation_bytes=single_segment_bytes,
            )
            unique_bounds = tuple(templates.values())
            try:
                modified_ids = selections.warm_composite(unique_bounds, composite, warmup, before_run=before_run)
                break
            except BindingMismatch as error:
                for bound in unique_bounds:
                    selections.release(bound)
                bad_tkey = getattr(error, "template_key", None)
                if materialize is None or bad_tkey not in grouped or bad_tkey in recompiled:
                    raise
                _recompile_stage(bad_tkey)
        for tkey, bound in templates.items():
            path = stage_paths[tkey]
            unchanged_frozen = (
                (tkey in stage_cached_hits or tkey in stage_saved)
                and id(bound) not in modified_ids
                and getattr(bound.backend, "_tuning_frozen", False)
            )
            if unchanged_frozen:
                selections.freeze(bound, update_serialized=False)
            else:
                selections.freeze(bound)
                if tkey not in stage_saved:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _save_compiled_function(bound.artifact, path)
                    stage_saved.add(tkey)
        composite.execution_identity = _composite_execution_identity(stages, templates)
        if stream:
            result = DeferredCompositeForward(
                cache=self,
                owner=forward,
                template_paths=tuple(template_paths),
                cache_hit=all_cached,
                capture_allocation_sizes=composite_sizes,
                before_run=before_run,
                execution_identity=composite.execution_identity,
                carry_allocation_bytes=carry_bytes,
                large_carry_allocation_bytes=large_carry_bytes,
                single_segment_allocation_bytes=single_segment_bytes,
            )
            for bound in unique_bounds:
                selections.release(bound)
            templates.clear()
            release_unused(generation=0)
            return result
        composite.prepare_capture()
        for bound in unique_bounds:
            selections.release(bound)
        release_unused(generation=0)
        return composite

    def _prepare_ranks(self, functions, signatures, coordinator, *, progress, materialize, warmup,
                       before_run, stream=False):
        """Compile the catalog for a rank group, then bind and warm it on every rank.

        Compiled forwards serve every rank, so the catalog compiles once: each forward variant a
        rank selects through `compilation_variant` compiles on a rank that selects it, from that
        rank's own forward, unless an idle rank on the same host borrows it and compiles it from
        the owner's traced forward metadata. Compiler pools are budgeted for the host's ranks.
        Ranks on one host share its cache directory; a rank on another host receives the
        artifacts it lacks from the ranks that compiled them. While any rank compiles or closes
        its compiler pool, all ranks periodically exchange compact status on the process group so
        healthy compilations do not exhaust the Gloo timeout while preserving failure propagation
        and dead-peer detection. Every rank then binds the same artifacts.
        """
        import torch.distributed as dist
        from ignition.progress import phase
        from .compile_pool import CompilePool, allocate_workers, compiler_resources
        from .inductor_tuning import InductorSelections

        group, ranks = coordinator.group, coordinator.ranks
        share = ranks.index(dist.get_rank())
        share_root = self._share_root
        stages_map, stage_groups, stage_priorities = self._collect_stage_templates(functions, signatures)
        local_catalog = {}
        local_items = {}
        for name, forward in functions.items():
            if name in stages_map:
                continue
            variant = getattr(forward, "compilation_variant", "shared")
            local_catalog[name] = variant
            local_items[name] = _CompileUnit(
                kind="forward", item_key=name, target_key=name, variant=variant, payload=forward,
            )
        for tkey, entries in stage_groups.items():
            rep_stage = entries[0][1]
            item_key = rep_stage.item_key
            if item_key in local_catalog and local_catalog[item_key] != rep_stage.variant:
                raise ValueError(
                    f"stage {rep_stage.key!r} collides on item key {item_key!r} with conflicting "
                    f"variants {local_catalog[item_key]!r} and {rep_stage.variant!r}"
                )
            local_catalog[item_key] = rep_stage.variant
            local_items[item_key] = _CompileUnit(
                kind="stage", item_key=item_key, target_key=tkey, variant=rep_stage.variant, payload=entries,
            )
        selections = [None] * len(ranks)
        dist.all_gather_object(selections, local_catalog, group=group)
        if any(chosen.keys() != selections[0].keys() for chosen in selections):
            raise RuntimeError("ranks prepared different forward catalogs")
        compilers = _variant_compilers(selections)
        work = [
            local_items[item_key]
            for (item_key, _variant), compiler_rank in compilers.items()
            if compiler_rank == share
        ]
        selected, outcome, error, compiler, paths, lent, sent = {}, (None, None), None, None, {}, set(), []
        loans = []
        with ExitStack() as scope:
            stage = scope.enter_context(phase(progress, "Compile model forwards", total=len(work)))
            compiler_scope = scope.enter_context(ExitStack())
            # Variants that only one rank selects, such as rank zero's sampling, can leave that rank most of
            # the catalog. Ranks on one host share its cache, so a rank lends forwards it cannot restore, whether
            # missing or bound differently by another launch, to ranks whose compilers would otherwise finish
            # first; the borrower compiles the owner's metadata.
            restored, sizes_cache, missing = {}, {}, []
            check_token = _CHECK_ONLY.set(stream)
            try:
                for index, unit in enumerate(work):
                    if unit.kind == "forward":
                        name, forward = unit.target_key, unit.payload
                        with _guard_code_cache(self.root / 'guards'):
                            bound, path = self._restore(
                                forward, name=f"{name}.{unit.variant}", signature=signatures[name],
                                deferred=materialize is not None,
                                before_run=None if before_run is None else lambda name=name: before_run(name),
                            )
                        if bound is None:
                            missing.append(index)
                        elif stream:
                            sizes_cache[unit.item_key] = bound.capture_allocation_sizes
                            restored[index] = None, path
                            bound = None
                            release_unused(generation=0)
                        else:
                            restored[index] = bound, path
                    else:
                        entries = unit.payload
                        rep_stage = entries[0][1]
                        path = self._stage_path(rep_stage)
                        stage_token = _CHECK_ONLY.set(True)
                        try:
                            with _guard_code_cache(self.root / 'guards'):
                                bound, path = self._restore_stage(
                                    entries, path, deferred=materialize is not None, before_run=before_run,
                                )
                        finally:
                            _CHECK_ONLY.reset(stage_token)
                        if bound is None:
                            missing.append(index)
                        else:
                            sizes_cache[unit.target_key] = bound.capture_allocation_sizes
                            restored[index] = None, path
                            bound = None
                            release_unused(generation=0)
            except Exception as failure:
                error = error or f"{type(failure).__name__}: {failure}"
            finally:
                _CHECK_ONLY.reset(check_token)

            def _work_priority(index):
                unit = work[index]
                if unit.kind == "stage":
                    return stage_priorities[unit.target_key]
                return _compile_priority_key(unit.target_key, signatures[unit.target_key])

            missing.sort(key=_work_priority)
            resources = None
            try:
                release_unused()
                torch.cuda.empty_cache()
            except Exception as failure:
                error = error or f"{type(failure).__name__}: {failure}"
            # Include every rank's retained cache-restoration owners and flushed CUDA caches in host memory admission.
            dist.barrier(group=group)
            try:
                resources = compiler_resources(self.device, headroom_bytes=self.headroom_bytes,
                    options=self.options, compile_workers=self.compile_workers)
            except Exception as failure:
                error = error or f"{type(failure).__name__}: {failure}"
            demand = [None] * len(ranks)
            dist.all_gather_object(demand, (len(missing), resources, error), group=group)
            try:
                failures = [(rank, failure) for rank, (_, _, failure) in zip(ranks, demand) if failure is not None]
                if failures:
                    raise RuntimeError(f"forward compiler resource collection failed: {failures}")
                counts = [count for count, _, _ in demand]
                workers = allocate_workers([resources for _, resources, _ in demand], counts, coordinator.hosts)
                stage.update(f"{sum(workers)} compiler workers; per rank {workers}")
                assigned = [[] for _ in ranks]
                for host in dict.fromkeys(coordinator.hosts):
                    members = [index for index, name in enumerate(coordinator.hosts) if name == host]
                    if not any(counts[index] for index in members):
                        continue
                    local = _balance_compilations([counts[index] for index in members],
                                                  [workers[index] for index in members])
                    for borrower, forwards in zip(members, local):
                        assigned[borrower] = [(members[owner], index) for owner, index in forwards]
                if workers[share]:
                    compiler = compiler_scope.enter_context(CompilePool(
                        self.device, options=self.options, workers=workers[share]))
                loans = [(borrower, missing[index]) for borrower, forwards in enumerate(assigned)
                         for owner, index in forwards if owner == share and borrower != share]
                lent = {(work[index].item_key, work[index].variant) for _, index in loans}
                from .forward_metadata import dumps

                if loans:
                    jobs = self.root / 'lent'
                    jobs.mkdir(parents=True, exist_ok=True)
                    for borrower, index in loans:
                        unit = work[index]
                        if unit.kind == "stage":
                            rep_stage = unit.payload[0][1]
                            path = self._stage_path(rep_stage)
                            target = CompilePool.compile_payload(
                                rep_stage.forward,
                                example_args=rep_stage.example_args,
                                isolate_outputs=rep_stage.isolate_outputs,
                            )
                        else:
                            name, forward = unit.target_key, unit.payload
                            path = self._path(forward, name=f"{name}.{unit.variant}", signature=signatures[name])
                            target = forward
                        job = jobs / f"{path.stem}.forward"
                        _atomic_write_file(job, lambda file, target=target, path=path: pickle.dump((dumps(target), str(path)), file))
                        sent.append((borrower, str(job)))
                        # The borrower compiles it before every rank gathers the outcome below.
                        paths[unit.item_key, unit.variant] = path.relative_to(share_root).as_posix(), True
            except Exception as failure:
                error = error or f"{type(failure).__name__}: {failure}"
            mailed = [None] * len(ranks)
            dist.all_gather_object(mailed, sent, group=group)
            borrowed = [job for jobs in mailed for borrower, job in jobs if borrower == share]
            heartbeat = _CompilationHeartbeat(group, len(ranks))
            try:
                try:
                    if error is not None:
                        raise RuntimeError(error)
                    pending = []

                    def finish():
                        unit, bound, path = heartbeat.next_completed(pending)
                        if bound.pending is not None:
                            bound.pending.result()
                        elif unit is not None and unit.kind == "forward" and materialize is None and not stream:
                            # Restored and bound to this rank's own forward already.
                            selected[unit.item_key] = bound
                        if unit is not None:
                            # Each forward's cache-relative path, and whether this launch compiled it rather than restoring it.
                            paths[unit.item_key, unit.variant] = Path(path).relative_to(share_root).as_posix(), bound.pending is not None
                            stage.update(advance=1)

                    for index in missing:
                        heartbeat.poll()
                        unit = work[index]
                        if (unit.item_key, unit.variant) in lent:
                            continue
                        if unit.kind == "stage":
                            rep_stage = unit.payload[0][1]
                            path = self._stage_path(rep_stage)
                            future = compiler.submit(
                                rep_stage.forward,
                                path,
                                example_args=rep_stage.example_args,
                                isolate_outputs=rep_stage.isolate_outputs,
                            )
                            bound = BoundForward(None, rep_stage.forward, False, future,
                                                 takes_args=rep_stage.example_args is not None)
                        else:
                            name, forward = unit.target_key, unit.payload
                            path = self._path(forward, name=f"{name}.{unit.variant}", signature=signatures[name])
                            bound = BoundForward(None, forward, False, compiler.submit(forward, path))
                        pending.append((unit, bound, path))
                        if compiler is not None and len(pending) >= compiler.workers:
                            finish()
                    for index, unit in enumerate(work):
                        heartbeat.poll()
                        if index not in restored or (unit.item_key, unit.variant) in lent:
                            continue
                        bound, path = restored[index]
                        if bound is None:
                            paths[unit.item_key, unit.variant] = Path(path).relative_to(share_root).as_posix(), False
                            stage.update(advance=1)
                            continue
                        pending.append((unit, bound, path))
                        if compiler is not None and len(pending) >= compiler.workers:
                            finish()
                    for job in borrowed:
                        heartbeat.poll()
                        with open(job, 'rb') as file:
                            payload, path = pickle.load(file)
                        os.unlink(job)
                        future = compiler.submit_payload(payload, Path(path))
                        pending.append((None, BoundForward(None, None, False, future), path))
                        if len(pending) >= compiler.workers:
                            finish()
                    while pending:
                        finish()
                    outcome = paths, None
                except _PeerCompilationFailed:
                    outcome = None, None
                except _CompilationCollectiveError as failure:
                    heartbeat.collective_error = failure.__cause__
                except Exception as failure:
                    outcome = None, f"{type(failure).__name__}: {failure}"
                try:
                    closing_status = (None if heartbeat.collective_error is not None
                                      else _COMPILE_STATUS_FAILING if outcome[1] is not None
                                      else _COMPILE_STATUS_RUNNING)
                    heartbeat.close_compiler(compiler_scope, compiler, closing_status=closing_status)
                except Exception as failure:
                    if heartbeat.collective_error is not None:
                        heartbeat.collective_error.add_note(
                            f"compiler shutdown failed: {type(failure).__name__}: {failure}"
                        )
                    else:
                        outcome = None, outcome[1] or f"{type(failure).__name__}: {failure}"
                if heartbeat.collective_error is not None:
                    raise heartbeat.collective_error
                status = _COMPILE_STATUS_FAILED if outcome[1] is not None else _COMPILE_STATUS_DONE
                heartbeat.wait_for_peers(status)
                outcomes = [None] * len(ranks)
                dist.all_gather_object(outcomes, outcome, group=group)
            finally:
                for _, job in sent:
                    Path(job).unlink(missing_ok=True)
            # Raise inside the phase so it ends as failed rather than complete. Every rank holds the same
            # outcomes, so every rank raises here and none skips a collective.
            failures = [(index, failure) for index, (_, failure) in zip(ranks, outcomes) if failure is not None]
            if failures:
                raise RuntimeError(f"forward compilation failed: {failures}")
            # Forwards lent to other ranks are complete once every rank reports.
            stage.update(advance=len(lent))
        restored.clear()
        bound = None
        paths = {key: value for compiled, _ in outcomes for key, value in compiled.items()}
        # Ranks on one host compiled into its cache directory; only other hosts lack their shares.
        if coordinator.spans_hosts:
            _share_artifacts([sorted({path for path, _ in compiled.values()}) for compiled, _ in outcomes],
                             group, ranks, root=share_root)
        error, sizes = None, None
        try:
            release_unused()
            if materialize is not None:
                materialize()
                for name in tuple(stages_map):
                    stages_map[name] = _forward_stages(functions[name])
            sizes = {}
            for name, forward in functions.items():
                if name in stages_map:
                    sizes[name] = self._composite_sizes(
                        stages_map[name],
                        sizes_cache,
                        lambda s: _resolve_shared_path(share_root, paths[s.item_key, s.variant][0]),
                    )
                else:
                    sizes[name] = (selected[name].capture_allocation_sizes if name in selected
                                   else sizes_cache[name] if name in sizes_cache
                                   else self._allocation_sizes(
                                       _resolve_shared_path(share_root, paths[name, getattr(forward, "compilation_variant", "shared")][0])))
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        errors = [None] * len(ranks)
        dist.all_gather_object(errors, error, group=group)
        if any(errors):
            raise RuntimeError(f"compiled forward materialization failed: {errors}")
        ordered_names = allocation_order(functions, sizes, coordinator)
        selections = InductorSelections(self.device, coordinator=coordinator,
                                        lock_gpu_clocks=self.lock_gpu_clocks, source_identity=self.root.name)
        published, released, stage_saved = [], 0, set()
        with phase(progress, "Load and warm compiled forwards", total=len(functions)) as stage:
            for name in ordered_names:
                forward = functions[name]
                call_before_run = None if before_run is None else (lambda name=name: before_run(name))
                if name in stages_map:
                    stages = stages_map[name]
                    grouped = {}
                    for stage_item in stages:
                        grouped.setdefault(stage_item.template_key, []).append(stage_item)
                    templates, template_meta, failure = {}, [], None
                    all_cached = True
                    try:
                        with _guard_code_cache(self.root / 'guards'):
                            for tkey, group_stages in grouped.items():
                                rep = group_stages[0]
                                rel_path, compiled_flag = paths[rep.item_key, rep.variant]
                                local_path = _resolve_shared_path(share_root, rel_path)
                                bound = self._load_stage(group_stages, local_path, required=True,
                                                         before_run=call_before_run)
                                bound.cache_hit = not compiled_flag
                                all_cached = all_cached and bound.cache_hit
                                selections.register(bound)
                                templates[tkey] = bound
                                template_meta.append((tkey, rep.item_key, rep.variant, rel_path, local_path))
                    except Exception as error:
                        import traceback

                        traceback.print_exc(limit=-40)
                        failure = f"{name}: {type(error).__name__}: {error}"
                    selections._check(failure)
                    coordinator.barrier(f"compiled warmup {name}", ranks)
                    carry_bytes = _composite_carry_bytes(stages, templates)
                    large_carry_bytes = _composite_carry_bytes(stages, templates, large_only=True)
                    single_segment_bytes = _composite_single_segment_bytes(stages, templates)
                    composite = CompiledCompositeForward(
                        owner=forward,
                        stages=stages,
                        templates=templates,
                        cache_hit=all_cached,
                        capture_allocation_sizes=sizes[name],
                        carry_allocation_bytes=carry_bytes,
                        large_carry_allocation_bytes=large_carry_bytes,
                        single_segment_allocation_bytes=single_segment_bytes,
                    )
                    unique_bounds = tuple(templates.values())
                    try:
                        modified_ids = selections.warm_composite(unique_bounds, composite, warmup,
                                                                 before_run=call_before_run)
                    except Exception as error:
                        error.add_note(f"Warming compiled forward {name!r}")
                        raise
                    failure = None
                    try:
                        for tkey, item_key, variant, rel_path, local_path in template_meta:
                            bound = templates[tkey]
                            unchanged_frozen = (
                                (bound.cache_hit or tkey in stage_saved)
                                and id(bound) not in modified_ids
                                and getattr(bound.backend, "_tuning_frozen", False)
                            )
                            if unchanged_frozen:
                                selections.freeze(bound, update_serialized=False)
                            else:
                                selections.freeze(bound)
                                if compilers[item_key, variant] == share and tkey not in stage_saved:
                                    local_path.parent.mkdir(parents=True, exist_ok=True)
                                    _save_compiled_function(bound.artifact, local_path)
                                    stage_saved.add(tkey)
                                    published.append(rel_path)
                        composite.execution_identity = _composite_execution_identity(stages, templates)
                        if stream:
                            selected[name] = DeferredCompositeForward(
                                cache=self,
                                owner=forward,
                                template_paths=tuple((tkey, local_path) for tkey, _, _, _, local_path in template_meta),
                                cache_hit=all_cached,
                                capture_allocation_sizes=sizes[name],
                                before_run=call_before_run,
                                execution_identity=composite.execution_identity,
                                carry_allocation_bytes=carry_bytes,
                                large_carry_allocation_bytes=large_carry_bytes,
                                single_segment_allocation_bytes=single_segment_bytes,
                            )
                            for bound in unique_bounds:
                                selections.release(bound)
                            templates.clear()
                            composite = None
                            release_unused(generation=0)
                        else:
                            released += composite.prepare_capture()
                            for bound in unique_bounds:
                                selections.release(bound)
                            selected[name] = composite
                            composite = None
                            release_unused(generation=0)
                    except Exception as error:
                        failure = f"{name}: {type(error).__name__}: {error}"
                    selections._check(failure)
                    stage.update(advance=1)
                    continue
                variant = getattr(forward, "compilation_variant", "shared")
                failure = None
                bound = None
                try:
                    if name in selected:
                        bound = selected.pop(name)
                    else:
                        rel_path, compiled = paths[name, variant]
                        local_path = _resolve_shared_path(share_root, rel_path)
                        with _guard_code_cache(self.root / 'guards'):
                            bound = self._load(forward, local_path, required=True,
                                               before_run=call_before_run)
                        bound.cache_hit = not compiled
                    selections.register(bound)
                except Exception as error:
                    import traceback

                    traceback.print_exc(limit=-40)
                    failure = f"{name}: {type(error).__name__}: {error}"
                selections._check(failure)
                coordinator.barrier(f"compiled warmup {name}", ranks)
                try:
                    modified = selections.warm(bound, warmup, before_run=call_before_run)
                except Exception as error:
                    error.add_note(f"Warming compiled forward {name!r}")
                    raise
                failure = None
                try:
                    unchanged_frozen = (
                        bound.cache_hit
                        and modified is False
                        and getattr(bound.backend, "_tuning_frozen", False)
                    )
                    if unchanged_frozen:
                        selections.freeze(bound, update_serialized=False)
                    else:
                        selections.freeze(bound)
                    rel_path, _ = paths[name, variant]
                    local_path = _resolve_shared_path(share_root, rel_path)
                    if compilers[name, variant] == share and not unchanged_frozen:
                        _save_compiled_function(bound.artifact, local_path)
                        published.append(rel_path)
                    if stream:
                        selected[name] = DeferredCompiledForward(
                            cache=self,
                            owner=forward,
                            path=local_path,
                            cache_hit=bound.cache_hit,
                            capture_allocation_sizes=bound.capture_allocation_sizes,
                            before_run=call_before_run,
                            execution_identity=bound.execution_identity,
                        )
                        selections.release(bound)
                        bound = None
                        release_unused(generation=0)
                    else:
                        released += bound.prepare_capture()
                        selections.release(bound)
                        selected[name] = bound
                        bound = None
                        release_unused(generation=0)
                except Exception as error:
                    failure = f"{name}: {type(error).__name__}: {error}"
                selections._check(failure)
                stage.update(advance=1)
            if stream:
                stage.update("streamed frozen artifacts to cache; loaded one forward at a time")
            else:
                stage.update(f"{released >> 20} MiB portable state released; guards and kernel owners retained")
        release_unused()
        if coordinator.spans_hosts:
            _share_artifacts(selections._gather(published), group, ranks, root=share_root)
        return selected

    def _allocation_sizes(self, path):
        from torch._dynamo.aot_compile import AOTCompileUnpickler

        with Path(path).open('rb') as file:
            compiled = AOTCompileUnpickler({}, file).load()
        deserializer, payload = compiled['compiled_fn']
        if deserializer != StorageBackend.deserialize_compile_artifacts:
            raise TypeError(f"{path} does not contain a Flare storage backend")
        _, _, _, _, _, sizes = pickle.loads(payload)
        return sizes

    def _load(self, forward, path, *, required=False, before_run=None):
        path = Path(path)
        try:
            file = path.open('rb')
        except FileNotFoundError:
            if required:
                raise
            return None
        try:
            with file, bind_device(self.device, freeze_tuning=self.options.get(
                    'triton.autotune_at_compile_time', False)):
                artifact = torch.compiler.load_compiled_function(file)
        except _CORRUPT_ARTIFACT_ERRORS as error:
            if required:
                raise
            warnings.warn(
                f"discarding corrupt compiled forward cache entry {path}: {type(error).__name__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        # Bound forwards remain live for the complete catalog. Collect young
        # deserialization temporaries here; scan the retained heap once at each
        # preparation phase boundary instead of once per restored forward.
        release_unused(generation=0)
        if not artifact.guard_check(forward):
            if required:
                reason = artifact._artifacts.guard_manager.check_verbose(artifact.prepare_f_locals(forward))
                raise BindingMismatch(f"rank-local forward does not match compiled guards: {reason}")
            return None
        # Dynamo guards omit some offsets and aliases checked by the storage backend.
        token = _CHECK_BINDINGS.set(True)
        try:
            if before_run is not None:
                before_run()
            artifact(forward)
        except _BindingsChecked:
            return BoundForward(artifact, forward, True)
        except BindingMismatch:
            if required:
                raise
            return None
        finally:
            _CHECK_BINDINGS.reset(token)
        raise RuntimeError("compiled forward did not validate its storage bindings")

    def _load_stage(self, stages, path, *, required=False, before_run=None, deferred_specs=False):
        path = Path(path)
        try:
            file = path.open('rb')
        except FileNotFoundError:
            if required:
                raise
            return None
        try:
            with file, bind_device(self.device, freeze_tuning=self.options.get(
                    'triton.autotune_at_compile_time', False)):
                artifact = torch.compiler.load_compiled_function(file)
        except _CORRUPT_ARTIFACT_ERRORS as error:
            if required:
                raise
            warnings.warn(
                f"discarding corrupt compiled stage cache entry {path}: {type(error).__name__}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        release_unused(generation=0)
        entries = [(None, item) if isinstance(item, CompiledStage) else item for item in stages]
        takes_args = entries[0][1].example_args is not None
        any_spec = any(
            isinstance(arg, StageTensorSpec)
            for _, stage_item in entries
            if stage_item.example_args is not None
            for arg in stage_item.example_args
        )
        # Strict loads with StageTensorSpec skip synthetic FakeTensor checks here; real execution
        # in warm_composite and graph capture validates every stage instance against real carry tensors.
        if not (any_spec and not deferred_specs):
            fake_mode = torch._subclasses.FakeTensorMode() if any_spec else None
            seen_before_run = set()
            for fwd_name, stage_item in entries:
                if before_run is not None:
                    if fwd_name is None:
                        if None not in seen_before_run:
                            before_run()
                            seen_before_run.add(None)
                    elif fwd_name not in seen_before_run:
                        before_run(fwd_name)
                        seen_before_run.add(fwd_name)
                if stage_item.example_args is None:
                    if not artifact.guard_check(stage_item.forward):
                        if required:
                            reason = artifact._artifacts.guard_manager.check_verbose(
                                artifact.prepare_f_locals(stage_item.forward))
                            raise BindingMismatch(
                                f"stage {stage_item.key!r} does not match compiled guards: {reason}")
                        return None
                    token = _CHECK_BINDINGS.set(True)
                    try:
                        artifact(stage_item.forward)
                    except _BindingsChecked:
                        pass
                    except BindingMismatch:
                        if required:
                            raise
                        return None
                    finally:
                        _CHECK_BINDINGS.reset(token)
                else:
                    args = tuple(
                        arg.to_fake(fake_mode) if isinstance(arg, StageTensorSpec) else arg
                        for arg in stage_item.example_args
                    )
                    if not any_spec:
                        args = _rebase_carry(args)
                    if not artifact.guard_check(stage_item.forward, args):
                        if required:
                            reason = artifact._artifacts.guard_manager.check_verbose(
                                artifact.prepare_f_locals(stage_item.forward, args))
                            raise BindingMismatch(
                                f"stage {stage_item.key!r} does not match compiled guards: {reason}")
                        return None
                    token = _CHECK_BINDINGS.set(True)
                    try:
                        artifact(stage_item.forward, args)
                    except _BindingsChecked:
                        pass
                    except BindingMismatch:
                        if required:
                            raise
                        return None
                    finally:
                        _CHECK_BINDINGS.reset(token)
        return BoundForward(artifact, entries[0][1].forward, True, takes_args=takes_args,
                            variant=entries[0][1].variant)

    def _path(self, forward, *, name, signature):
        root = self._root_for(getattr(forward, "compilation_namespace_exclude", ()))
        identity = (type(forward).__module__, type(forward).__qualname__, name, signature)
        return root / (hashlib.sha256(pickle.dumps(identity)).hexdigest() + '.bin')

    def _stage_path(self, stage):
        root = self._root_for(stage.namespace_exclude)
        identity = ("stage-v1", type(stage.forward).__module__, type(stage.forward).__qualname__,
                    stage.key, stage.variant, stage.signature)
        return root / (hashlib.sha256(pickle.dumps(identity)).hexdigest() + '.bin')

    def _restore(self, forward, *, name, signature, deferred=False, report=None,
                 before_run=None):
        """The cached forward bound to `forward`, or None when it is missing or its guards reject it, and its path."""
        path = self._path(forward, name=name, signature=signature)
        if not path.is_file():
            return None, path
        if report is not None:
            report("restoring compiled forward")
        token = _DEFERRED_BINDINGS.set(deferred)
        try:
            bound = self._load(forward, path, before_run=before_run)
        finally:
            _DEFERRED_BINDINGS.reset(token)
        if report is not None:
            report("checking compiled bindings")
        return bound, path

    def _restore_stage(self, entries, path, *, deferred=False, before_run=None):
        """Restore a cached stage template and validate every stage instance referencing it."""
        if not path.is_file():
            return None, path
        any_spec = any(
            isinstance(arg, StageTensorSpec)
            for _, stage_item in entries
            if stage_item.example_args is not None
            for arg in stage_item.example_args
        )
        token = _DEFERRED_BINDINGS.set(deferred or any_spec)
        try:
            bound = self._load_stage(entries, path, required=False, before_run=before_run,
                                     deferred_specs=any_spec)
        finally:
            _DEFERRED_BINDINGS.reset(token)
        return bound, path

    def _prepare(self, forward, *, name, signature, compiler=None, progress=None, deferred=False,
                 before_run=None):
        def report(operation):
            if progress is not None:
                progress.update(f"{name} · {operation}")
        bound, path = self._restore(forward, name=name, signature=signature, deferred=deferred,
                                    report=report, before_run=before_run)
        if bound is not None:
            return bound, path
        report("tracing and compiling forward")
        if compiler is not None:
            return BoundForward(None, forward, False, compiler.submit(forward, path)), path
        return BoundForward(aot_forward(forward, options=self.options), forward, False), path

    def _warm(self, bound, path, *, name, progress=None, selections=None, warmup=nullcontext,
              before_run=None):
        def report(operation):
            if progress is not None:
                progress.update(f"{name} · {operation}")

        from .inductor_tuning import InductorSelections

        if selections is None:
            selections = InductorSelections(self.device, lock_gpu_clocks=self.lock_gpu_clocks,
                                        source_identity=self.root.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not hasattr(bound.artifact._artifacts.compiled_fn.artifact, '_flare_graph'):
            _save_compiled_function(bound.artifact, path)
            cached = bound.cache_hit
            bound = self._load(bound.owner, path, required=True, before_run=before_run)
            bound.cache_hit = cached
        report("warming restored forward" if bound.cache_hit else "warming compiled forward")
        selections.register(bound)
        modified = selections.warm(bound, warmup, before_run=before_run)
        unchanged_frozen = (
            bound.cache_hit
            and modified is False
            and getattr(bound.backend, "_tuning_frozen", False)
        )
        if unchanged_frozen:
            selections.freeze(bound, update_serialized=False)
            return bound
        selections.freeze(bound)
        report("saving compiled forward")
        _save_compiled_function(bound.artifact, path)
        return bound
