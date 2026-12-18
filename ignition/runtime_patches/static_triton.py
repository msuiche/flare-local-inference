# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preserve Triton's launch-attribute ABI and atomic cubin reloads in static Inductor launchers."""

from contextlib import contextmanager
from functools import cached_property
import os
from pathlib import Path
import sys
import tempfile
import threading

from . import _replace


def write_cubin_atomic(path, data: bytes) -> None:
    """Publish cubin bytes via a unique sibling temp file and os.replace."""
    if not isinstance(data, bytes):
        raise TypeError(f"expected bytes for cubin payload, got {type(data).__name__}")
    target = Path(path)
    try:
        if target.read_bytes() == data:
            return
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(data)
        try:
            os.replace(tmp_path, target)
        except PermissionError:
            if sys.platform == "win32":
                try:
                    if target.read_bytes() == data:
                        tmp_path.unlink(missing_ok=True)
                        return
                except OSError:
                    pass
            raise
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

COOPERATIVE_GRID_POLICIES = ("clamp_largest_axis", "fixed")
_CAPTURE_COOPERATIVE_POLICIES_LOCAL = threading.local()


@contextmanager
def track_capture_cooperative_policies():
    """Track per-function cooperative grid policies launched during graph capture."""
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack = stack
    entry: dict[int, str] = {}
    stack.append(entry)
    succeeded = False
    try:
        yield entry
        succeeded = True
    finally:
        stack.pop()
    if succeeded and stack:
        parent = stack[-1]
        for function, policy in entry.items():
            previous = parent.get(function)
            if previous is not None and previous != policy:
                raise ValueError(
                    f"conflicting cooperative_grid_policy for function {function:#x}: "
                    f"{previous!r} vs {policy!r}"
                )
        parent.update(entry)


def record_cooperative_grid_policy(function: int, policy: str) -> None:
    """Record a cooperative grid-scaling policy on any active capture tracker."""
    if policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    if type(function) is not int or function <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if not stack:
        return
    entry = stack[-1]
    previous = entry.get(function)
    if previous is not None and previous != policy:
        raise ValueError(
            f"conflicting cooperative_grid_policy for function {function:#x}: "
            f"{previous!r} vs {policy!r}"
        )
    entry[function] = policy


def _has_active_cooperative_policy_tracker() -> bool:
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    return bool(stack)


def _has_active_min_compute_sms_tracker() -> bool:
    device_mod = sys.modules.get("b12x._lib.utils.device")
    if device_mod is None:
        return False
    local = getattr(device_mod, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    return bool(getattr(local, "stack", None))


def _query_cooperative_blocks_per_sm(function: int, block_threads: int, shared_bytes: int) -> int:
    from cuda.bindings import driver as cuda

    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(int(function)),
        int(block_threads),
        int(shared_bytes),
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        raise RuntimeError(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor failed for cooperative Triton kernel "
            f"(status={err}, blocks_per_sm={blocks_per_sm}, threads={block_threads}, shared={shared_bytes})"
        )
    return int(blocks_per_sm)


def _record_cooperative_capture(self, function, grid_x, grid_y, grid_z) -> None:
    policy_active = _has_active_cooperative_policy_tracker()
    min_sms_active = _has_active_min_compute_sms_tracker()
    if not policy_active and not min_sms_active:
        return
    total_ctas = int(grid_x) * int(grid_y) * int(grid_z)
    if total_ctas <= 0:
        return
    function_handle = int(function)
    if function_handle <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    if policy_active:
        entry = _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack[-1]
        previous = entry.get(function_handle)
        if previous is not None and previous != "fixed":
            raise ValueError(
                f"conflicting cooperative_grid_policy for function {function_handle:#x}: "
                f"{previous!r} vs 'fixed'"
            )
    required_sms = None
    if min_sms_active:
        blocks_per_sm = _query_cooperative_blocks_per_sm(
            function_handle,
            int(self.num_warps) * 32,
            int(self.shared),
        )
        required_sms = (total_ctas + blocks_per_sm - 1) // blocks_per_sm
    if policy_active:
        record_cooperative_grid_policy(function_handle, "fixed")
    if required_sms is not None:
        from b12x._lib.utils.device import record_min_compute_sms

        record_min_compute_sms(required_sms)


def _attributes_launcher(self):
    from triton.backends.driver import expand_signature
    from triton.backends.nvidia.driver import (
        annotate_arguments,
        make_kernel_signature,
        wrap_handle_tensordesc,
    )
    from triton.runtime import driver

    launch = driver.active.utils.launch
    signature = dict(enumerate(self.runtime_signature))
    expanded = expand_signature(signature.values(), self.tensordesc_meta, "nvTmaDesc")
    return (
        wrap_handle_tensordesc(launch, signature, self.tensordesc_meta),
        annotate_arguments(expanded),
        make_kernel_signature(expanded),
    )


def _run_launch_attributes(self, function, grid_x, grid_y, grid_z, stream, args, cooperative, pdl):
    if len(args) != len(self.runtime_signature):
        raise AssertionError(f"Expected {len(self.runtime_signature)} args, got {len(args)}")
    launch, annotations, signature = self._attributes_launcher
    # Triton's launcher appends both null scratch arguments. Positions six and
    # seven of its ABI carry the cooperative and programmatic-stream-serialization
    # launch attributes that the static C launcher cannot express.
    launch(
        grid_x, grid_y, grid_z, stream, function, cooperative, pdl,
        (self.num_warps, 1, self.shared), None, None, None, None, None,
        annotations, signature, args,
    )
    if cooperative:
        _record_cooperative_capture(self, function, grid_x, grid_y, grid_z)


def _cuda_getstate(self):
    from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedTritonKernel

    state = StaticallyLaunchedTritonKernel.__getstate__(self)
    state.pop("_attributes_launcher", None)
    return state


def replacements():
    from torch._inductor.runtime.static_triton_launcher import (
        StaticallyLaunchedCudaKernel,
        StaticallyLaunchedTritonKernel,
    )
    from torch._inductor.runtime.triton_heuristics import (
        CachingAutotuner,
        StaticTritonCompileResult,
    )

    initialize = _replace(StaticallyLaunchedTritonKernel.__init__, (
        (
            '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
            '    self._has_tensordesc = False\n',
            '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
            '    self.launch_cooperative_grid = getattr(kernel.metadata, "launch_cooperative_grid", False)\n'
            '    self.launch_pdl = getattr(kernel.metadata, "launch_pdl", False)\n'
            '    self._has_tensordesc = False\n',
        ),
    ), allow_applied=True)
    argument_types = _replace(StaticallyLaunchedTritonKernel.arg_ty_from_signature, (
        (
            '    self.full_constexprs = constants\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
            '    self.full_constexprs = constants\n'
            '    self.runtime_signature = tuple(\n'
            '        signature[i] for i in sorted(signature)\n'
            '        if signature[i] != "constexpr" and i not in constants\n'
            '    )\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
        ),
    ), allow_applied=True)
    run = _replace(StaticallyLaunchedTritonKernel.run, (
        (
            '    # Get rid of constants before passing to cubin launcher\n'
            '\n'
            '    if self._has_tensordesc:\n',
            '    # Get rid of constants before passing to cubin launcher\n'
            '\n'
            '    cooperative = getattr(self, "launch_cooperative_grid", False)\n'
            '    pdl = getattr(self, "launch_pdl", False)\n'
            '    if cooperative or pdl:\n'
            '        self._run_launch_attributes(function, grid_x, grid_y, grid_z, stream, args,\n'
            '                                    cooperative, pdl)\n'
            '        return\n'
            '\n'
            '    if self._has_tensordesc:\n',
        ),
    ), allow_applied=True)
    fast_launcher = _replace(CachingAutotuner._build_fast_launcher, (
        (
            '        kernel = runner.__self__\n'
            '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
            '        kernel = runner.__self__\n'
            '        # The fast launch ABI cannot retain cooperative or PDL launch attributes.\n'
            '        if getattr(kernel, "launch_cooperative_grid", False) or getattr(\n'
            '            kernel, "launch_pdl", False\n'
            '        ):\n'
            '            return None\n'
            '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
        ),
    ), allow_applied=True)
    can_launch = _replace(StaticTritonCompileResult.can_statically_launch, (
        ('@staticmethod\n', ''),
        (
            '        if getattr(kernel.metadata, "launch_pdl", False) or getattr(\n'
            '            kernel.metadata, "launch_cooperative_grid", False\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch does not support launch attributes"\n'
            '            )\n',
            '        if (getattr(kernel.metadata, "launch_cooperative_grid", False) or getattr(kernel.metadata, "launch_pdl", False)) and (\n'
            '            triton_meta.get("device_type") != "cuda" or torch.version.hip\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch attributes require CUDA"\n'
            '            )\n',
        ),
        (
            'f"{kernel.src.fn.__name__}{binary_ext}"',
            'f"{kernel.src.fn.__name__[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_path = _replace(StaticTritonCompileResult.reload_cubin_path, (
        (
            'f"{self.kernel.name}{binary_ext}"',
            'f"{self.kernel.name[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_from_raw = _replace(StaticallyLaunchedTritonKernel.reload_cubin_from_raw, (
        (
            '        os.makedirs(os.path.dirname(filepath), exist_ok=True)\n'
            '        with open(filepath, "wb") as f:\n'
            '            f.write(self.cubin_raw)\n'
            '            self.cubin_path = filepath  # pyre-ignore\n',
            '        from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
            '\n'
            '        write_cubin_atomic(filepath, self.cubin_raw)\n'
            '        self.cubin_path = filepath  # pyre-ignore\n',
        ),
    ), allow_applied=True)
    agnostic_cubin_path = _replace(StaticallyLaunchedTritonKernel._agnostic_cubin_path, (
        (
            '    os.makedirs(os.path.dirname(self.cubin_path), exist_ok=True)\n'
            '    with open(self.cubin_path, "wb") as f:\n'
            '        f.write(self.cubin_raw)\n',
            '    from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
            '\n'
            '    write_cubin_atomic(self.cubin_path, self.cubin_raw)\n',
        ),
    ), allow_applied=True)
    return [
        (StaticallyLaunchedTritonKernel, '__init__', initialize),
        (StaticallyLaunchedTritonKernel, 'arg_ty_from_signature', argument_types),
        (StaticallyLaunchedTritonKernel, 'run', run),
        (StaticallyLaunchedTritonKernel, 'reload_cubin_from_raw', reload_from_raw),
        (StaticallyLaunchedTritonKernel, '_agnostic_cubin_path', agnostic_cubin_path),
        (StaticallyLaunchedCudaKernel, '_attributes_launcher', cached_property(_attributes_launcher)),
        (StaticallyLaunchedCudaKernel, '_run_launch_attributes', _run_launch_attributes),
        (StaticallyLaunchedCudaKernel, '__getstate__', _cuda_getstate),
        (CachingAutotuner, '_build_fast_launcher', fast_launcher),
        (StaticTritonCompileResult, 'can_statically_launch', staticmethod(can_launch)),
        (StaticTritonCompileResult, 'reload_cubin_path', reload_path),
    ]
