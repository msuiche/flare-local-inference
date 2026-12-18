# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compile prepared model forwards and capture CUDA graphs for their shapes."""

import itertools
import os
import threading
import weakref
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from time import monotonic

import torch

from ignition.progress import graph_catalog, phase

from .aot import _CACHING_ALLOCATOR_SMALL_SIZE, ForwardCache, allocation_order
from .collectives import warmup_wait
from .compilation import _defer_full_collection
from .host_memory import release_unused
from .runtime_core import capture_graph, instantiate_graph, record_export_graph

_warmup_streams = {}
_warmup_pools = {}
_captured_cublas_pools = {}

_capture_stream_lock = threading.RLock()
_capture_entry_ids = itertools.count(1)
_live_capture_stream_graphs = {}
_orphaned_capture_graphs = {}
_pending_orphan_destruction = {}
_invalidated_capture_streams = set()
_resetting_streams = set()
_replaying_streams = {}


class _SiblingResetRejected(RuntimeError):
    """A shared workspace still has consumers outside this reset group."""


def _stream_has_pending_teardown(key):
    return (
        key in _resetting_streams
        or key in _invalidated_capture_streams
        or key in _pending_orphan_destruction
    )


def _require_capture_stream_available(key):
    if _stream_has_pending_teardown(key):
        raise _SiblingResetRejected(f"capture stream {key} is awaiting complete teardown")


def _discard_invalidation_if_quiescent(key):
    if (
        key not in _live_capture_stream_graphs
        and key not in _orphaned_capture_graphs
        and key not in _pending_orphan_destruction
    ):
        _invalidated_capture_streams.discard(key)


def _clear_orphan_destruction(key, token):
    with _capture_stream_lock:
        pending = _pending_orphan_destruction.get(key)
        if pending is None:
            return
        pending.discard(token)
        if not pending:
            del _pending_orphan_destruction[key]
            _discard_invalidation_if_quiescent(key)


def _forget_graph(key, token):
    detached_orphans = ()
    with _capture_stream_lock:
        group = _live_capture_stream_graphs.get(key)
        if not group or token not in group:
            return
        del group[token]
        if group:
            _invalidated_capture_streams.add(key)
        else:
            del _live_capture_stream_graphs[key]
            if key in _resetting_streams:
                _discard_invalidation_if_quiescent(key)
            else:
                orphans = _orphaned_capture_graphs.pop(key, ())
                if orphans:
                    _invalidated_capture_streams.add(key)
                    pending = _pending_orphan_destruction.setdefault(key, set())
                    for orphan_graph, orphan_owner in orphans:
                        try:
                            weakref.finalize(
                                orphan_graph,
                                _clear_orphan_destruction,
                                key,
                                orphan_owner.token,
                            )
                        except TypeError:
                            # Non-weakrefable orphans cannot signal destruction once detached;
                            # keep the stream invalidated (fail-closed) to prevent cuStreamDestroy
                            # or fresh captures from racing an un-reset ~CUDAGraph().
                            pending.add(None)
                        else:
                            pending.add(orphan_owner.token)
                    detached_orphans = tuple(orphans)
                else:
                    _discard_invalidation_if_quiescent(key)
    for orphan_graph, orphan_owner in detached_orphans:
        orphan_owner._detach_graph(orphan_graph)


def _capture_stream_key(device, stream):
    handle = getattr(stream, "cuda_stream", stream)
    identity = ("cuda_stream", handle) if isinstance(handle, int) else ("object", id(stream))
    return (_canonical_device(device), *identity)


def _check_capture_stream_available(*, device, stream):
    if stream is None:
        return
    key = _capture_stream_key(device, stream)
    with _capture_stream_lock:
        _require_capture_stream_available(key)


def _weak_method(graph, attr_name, method):
    # Never retain a bound graph method through its own instance dictionary when weakrefs work.
    if method is None or getattr(method, "__self__", None) is not graph:
        return method
    try:
        ref = weakref.WeakMethod(method)
    except TypeError:
        instance_dict = getattr(graph, "__dict__", None)
        shadowed = isinstance(instance_dict, dict) and attr_name in instance_dict
        descriptor = None if shadowed else getattr(type(graph), attr_name, None)
        if callable(descriptor):
            try:
                graph_ref = weakref.ref(graph)
            except TypeError:
                pass
            else:
                def invoke_descriptor(*args, **kwargs):
                    target = graph_ref()
                    if target is None:
                        raise RuntimeError(
                            f"cannot invoke {attr_name}() after captured graph has been collected"
                        )
                    return descriptor(target, *args, **kwargs)

                return invoke_descriptor
        return method

    def invoke_weak_method(*args, **kwargs):
        target = ref()
        if target is None:
            raise RuntimeError(
                f"cannot invoke {attr_name}() after captured graph has been collected"
            )
        return target(*args, **kwargs)

    return invoke_weak_method


class _CapturedGraph:
    def __init__(self, graph, key, name):
        self.key = key
        self.token = next(_capture_entry_ids)
        self.name = name
        instance_dict = getattr(graph, "__dict__", None)
        self._had_instance_reset = isinstance(instance_dict, dict) and "reset" in instance_dict
        self._had_instance_replay = isinstance(instance_dict, dict) and "replay" in instance_dict
        self.reset_native = _weak_method(graph, "reset", graph.reset)
        self.replay_native = _weak_method(graph, "replay", getattr(graph, "replay", None))
        try:
            self.release = weakref.finalize(graph, _forget_graph, key, self.token)
        except TypeError:
            self.release = weakref.finalize(self, _forget_graph, key, self.token)

    def _detach_graph(self, target):
        instance_dict = getattr(target, "__dict__", None)
        if isinstance(instance_dict, dict):
            if instance_dict.get("_flare_capture_entry") is self:
                instance_dict.pop("_flare_capture_entry", None)
            if instance_dict.get("reset") == self.reset:
                if self._had_instance_reset:
                    instance_dict["reset"] = self.reset_native
                else:
                    instance_dict.pop("reset", None)
            if self.replay_native is not None and instance_dict.get("replay") == self.replay:
                if self._had_instance_replay:
                    instance_dict["replay"] = self.replay_native
                else:
                    instance_dict.pop("replay", None)
        self.reset_native = None
        self.replay_native = None

    def _detach_strong_cycle(self):
        # For non-weakrefable graphs (including torch.cuda.CUDAGraph), break the
        # graph <-> owner cycle immediately on clean reset so ~CUDAGraph() runs
        # without waiting for cyclic GC.
        target = getattr(self.reset_native, "__self__", None)
        if target is None:
            return
        self._detach_graph(target)

    def reset(self):
        with _capture_stream_lock:
            has_orphans = self.key in _orphaned_capture_graphs
            alive = self.release.alive
        if not alive and not has_orphans:
            return None if self.reset_native is None else self.reset_native()
        with _reserve_reset((self,)) as reserved_keys:
            if self.release.alive:
                self.reset_and_release(detach=False)
            _reset_stream_orphans(reserved_keys)
            self._detach_strong_cycle()

    def reset_and_release(self, *, detach=True):
        # Even a failing reset can already have released a stream workspace.
        with _capture_stream_lock:
            _invalidated_capture_streams.add(self.key)
        self.reset_native()
        self.release()
        if detach:
            self._detach_strong_cycle()

    def replay(self, *args, **kwargs):
        with _capture_stream_lock:
            if _stream_has_pending_teardown(self.key):
                raise RuntimeError(
                    f"cannot replay {self.name!r}: shared cuBLAS/cuBLASLt workspace "
                    "is being reset or has been released"
                )
            _replaying_streams[self.key] = _replaying_streams.get(self.key, 0) + 1
        try:
            if self.replay_native is None:
                raise RuntimeError(f"cannot replay {self.name!r}: captured graph has already been reset")
            return self.replay_native(*args, **kwargs)
        finally:
            with _capture_stream_lock:
                _replaying_streams[self.key] -= 1
                if not _replaying_streams[self.key]:
                    del _replaying_streams[self.key]


def _register_captured_graph(graph, *, name, device, stream):
    if stream is None or not callable(getattr(graph, "reset", None)):
        return
    key = _capture_stream_key(device, stream)
    with _capture_stream_lock:
        _require_capture_stream_available(key)
        owner = _CapturedGraph(graph, key, name)
        graph._flare_capture_entry = owner
        graph.reset = owner.reset
        if owner.replay_native is not None:
            graph.replay = owner.replay
        _live_capture_stream_graphs.setdefault(key, {})[owner.token] = str(name)


def _reset_stream_orphans(keys):
    """Reset and detach partial-capture graphs orphaned on each now-empty stream."""
    for key in dict.fromkeys(keys):
        while True:
            with _capture_stream_lock:
                if key in _live_capture_stream_graphs:
                    break
                orphans = _orphaned_capture_graphs.get(key)
                if not orphans:
                    _orphaned_capture_graphs.pop(key, None)
                    _discard_invalidation_if_quiescent(key)
                    break
                _invalidated_capture_streams.add(key)
                orphan_graph, orphan_owner = orphans[0]
                reset_native = orphan_owner.reset_native
            if reset_native is not None:
                reset_native()
            orphan_owner._detach_graph(orphan_graph)
            with _capture_stream_lock:
                orphans = _orphaned_capture_graphs.get(key)
                if orphans and orphans[0][1] is orphan_owner:
                    orphans.pop(0)
                    if not orphans:
                        _orphaned_capture_graphs.pop(key, None)
                        _discard_invalidation_if_quiescent(key)


def _orphan_live_entries(key, pairs):
    """Move still-alive (graph, owner) entries out of live tracking into orphans."""
    group = _live_capture_stream_graphs.get(key)
    orphans = None
    for captured, owner in pairs:
        if not owner.release.alive:
            continue
        owner.release.detach()
        if group is not None:
            group.pop(owner.token, None)
        if orphans is None:
            orphans = _orphaned_capture_graphs.setdefault(key, [])
        orphans.append((captured, owner))
    if group is not None and not group:
        del _live_capture_stream_graphs[key]


def _cleanup_partial_capture(graphs, *, device, stream, error):
    """Clean up or orphan partially captured local graphs on any capture unwind."""
    if not graphs or stream is None:
        graphs.clear()
        return
    key = _capture_stream_key(device, stream)
    with _capture_stream_lock:
        local_pairs = []
        for captured in graphs.values():
            owner = getattr(captured, "_flare_capture_entry", None)
            if owner is not None and owner.release.alive and owner.key == key:
                local_pairs.append((captured, owner))
        local_tokens = {owner.token for _, owner in local_pairs}
        live_tokens = set(_live_capture_stream_graphs.get(key, ()))
        no_external_siblings = bool(local_tokens) and live_tokens <= local_tokens
        if not no_external_siblings and local_pairs:
            _orphan_live_entries(key, local_pairs)
    if no_external_siblings:
        try:
            reset_captured_graphs(graphs, drain_device=device)
        except BaseException as cleanup_error:
            with _capture_stream_lock:
                _orphan_live_entries(key, local_pairs)
                if key not in _live_capture_stream_graphs and key in _orphaned_capture_graphs:
                    _invalidated_capture_streams.add(key)
            if isinstance(cleanup_error, Exception):
                error.add_note(f"partial capture cleanup failed: {cleanup_error!r}")
            else:
                raise
        finally:
            graphs.clear()
    else:
        graphs.clear()


@contextmanager
def _reserve_reset(owners):
    """Reserve complete stream groups without holding the lock across user callbacks."""
    requested = {}
    with _capture_stream_lock:
        orphan_keys = set()
        for owner in owners:
            if owner is None:
                continue
            if owner.release.alive:
                requested.setdefault(owner.key, set()).add(owner.token)
            else:
                orphan_keys.add(owner.key)
        for key in orphan_keys:
            if key in _orphaned_capture_graphs:
                requested.setdefault(key, set())
        for key, tokens in requested.items():
            if key in _resetting_streams or key in _replaying_streams:
                raise _SiblingResetRejected(f"capture stream {key} is busy with reset or replay")
            siblings = _live_capture_stream_graphs.get(key, {})
            missing = sorted(name for token, name in siblings.items() if token not in tokens)
            if missing:
                raise _SiblingResetRejected(
                    f"cannot reset while live sibling graphs {missing!r} share capture stream {key}; "
                    "reset all graphs together with reset_captured_graphs() or isolate their streams"
                )
        _resetting_streams.update(requested)
    reserved_keys = tuple(requested)
    try:
        yield reserved_keys
    finally:
        with _capture_stream_lock:
            _resetting_streams.difference_update(requested)


def reset_captured_graphs(graphs, *, drain_device=None, on_reset_error=None):
    """Reset whole capture-stream groups after callers have stopped submitting work."""
    items = tuple(graphs.values() if isinstance(graphs, Mapping) else graphs)
    pairs = tuple((graph, getattr(graph, "_flare_capture_entry", None)) for graph in items)
    owners = [owner for _, owner in pairs]
    registered = [owner for _, owner in pairs if owner is not None]
    unregistered = [graph for graph, owner in pairs if owner is None]
    with _reserve_reset(owners) as reserved_keys:
        if drain_device is not None:
            torch.cuda.synchronize(drain_device)
        try:
            for owner in registered:
                if owner.release.alive:
                    owner.reset_and_release(detach=False)
            _reset_stream_orphans(reserved_keys)
            for owner in registered:
                owner._detach_strong_cycle()
            for graph in unregistered:
                graph.reset()
        except BaseException as error:
            if on_reset_error is not None:
                on_reset_error(error)
            raise


def _canonical_device(device):
    """Resolve an integer or unindexed CUDA device to a concrete torch.device."""
    if type(device) is int:
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _create_raw_stream(device, *, label):
    """Create a non-blocking CUDA driver stream wrapped in ``ExternalStream``.

    Must run inside ``torch.cuda.device(device)``. Destroys the raw handle if
    wrapping fails so driver resources are not leaked on error.
    """
    from cuda.bindings import driver as cuda

    status, handle = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot create {label} stream: {status}")
    try:
        stream = torch.cuda.ExternalStream(int(handle), device=device)
    except BaseException as error:
        destroy_status, = cuda.cuStreamDestroy(handle)
        if destroy_status != cuda.CUresult.CUDA_SUCCESS:
            error.add_note(f"cannot destroy {label} stream: {destroy_status}")
        raise
    return stream, handle


def _warmup_stream(device):
    """Return the per-device stream that eager warmups run on.

    PyTorch caches one cuBLAS/cuBLASLt workspace per (handle, stream).
    Warmups allocate inside transient storage, so their workspaces must
    stay off the capture stream: the first capture then allocates the
    stream's workspace inside the recording pool, and the cache retains
    it for every graph the stream captures afterward.
    """
    # The stream must be created outside PyTorch's round-robin pool: a
    # caller's later torch.cuda.Stream can alias a pool stream, and
    # workspaces are cached per CUDA stream, so an aliased capture stream
    # would reuse a warmup workspace's transient address. The stream and
    # its CUDA handle live for the life of the process.
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        stream = _warmup_streams.get(index)
        if stream is None:
            stream, _ = _create_raw_stream(device, label="warmup")
            _warmup_streams[index] = stream
    return stream


def _dedicated_capture_stream(device):
    """Create a non-pooled CUDA stream and return ``(stream, release)``.

    PyTorch's ``CUDAGraph.reset()`` frees cached cuBLAS/cuBLASLt workspaces for
    the entire capture stream, and ``torch.cuda.Stream`` draws from a fixed-size
    round-robin pool whose handles can alias. Creating a raw non-blocking stream
    keeps an independently reset capture group isolated from sibling graphs.
    ``release()`` destroys the handle explicitly under ``device`` only after
    every graph captured on ``stream`` has been drained and reset; there is no
    stream-destruction GC finalizer, so an abandoned owner or traceback-pinned
    graph cannot race stream destruction against ``~CUDAGraph()``, and
    ``release()`` fails closed while tracked graphs or teardown state remain
    active.
    """
    owner_device = _canonical_device(device)
    with torch.cuda.device(owner_device):
        from cuda.bindings import driver as cuda

        stream, handle = _create_raw_stream(owner_device, label="capture")

    def release():
        nonlocal handle
        with _capture_stream_lock:
            if handle is None:
                return
            key = (owner_device, "cuda_stream", int(handle))
            if (
                key in _live_capture_stream_graphs
                or key in _orphaned_capture_graphs
                or key in _pending_orphan_destruction
                or key in _invalidated_capture_streams
                or key in _resetting_streams
                or key in _replaying_streams
            ):
                raise RuntimeError(
                    f"cannot destroy capture stream {key}: tracked graphs or teardown state remain active"
                )
            with torch.cuda.device(owner_device):
                destroy_status, = cuda.cuStreamDestroy(handle)
                if destroy_status != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot destroy capture stream: {destroy_status}")
                handle = None

    return stream, release


@contextmanager
def isolated_capture_stream(device, caller_stream=None):
    """Run an independently reset capture group on its own non-pooled CUDA stream.

    Yields ``(stream, release)`` where ``stream`` replaces ``caller_stream`` for
    ``capture_forwards`` and the caller invokes ``release()`` only after every
    graph captured on ``stream`` has been drained and reset. When
    ``caller_stream`` is ``None``, yields ``(None, None)``.

    If ``stream.wait_stream(caller_stream)`` fails before capture starts, the
    unused handle is destroyed immediately. If capture raises (or the exit wait
    fails after capture), the handle is intentionally leaked for the process
    lifetime rather than destroyed so a traceback-pinned partial ``CUDAGraph``
    cannot later clear a recycled handle's cuBLAS workspace.
    """
    if caller_stream is None:
        yield None, None
        return
    stream, release = _dedicated_capture_stream(device)
    try:
        stream.wait_stream(caller_stream)
    except BaseException as error:
        try:
            release()
        except Exception as cleanup_error:
            error.add_note(f"isolated capture stream cleanup failed: {cleanup_error!r}")
        raise
    try:
        yield stream, release
    except BaseException as error:
        try:
            caller_stream.wait_stream(stream)
        except Exception as wait_error:
            error.add_note(f"caller stream wait failed during capture unwind: {wait_error!r}")
        raise
    caller_stream.wait_stream(stream)


def close_captured_graphs(device, graphs, *, clear_owners, release_stream=None, on_reset_error=None):
    """Drain ``device``, reset ``graphs``, clear owners, and release an isolated stream.

    Fails closed before draining or resetting if any live sibling graph shares a
    capture stream with ``graphs`` outside this close set. Drops local and
    container references to ``graphs`` and calls ``clear_owners()`` before
    invoking ``release_stream()`` so ``~CUDAGraph()`` finishes before the
    capture stream handle is destroyed. If any weakrefable graph still has an
    external reference after owner cleanup, retires the stream without calling
    ``release_stream()``. If ``graph.reset()`` raises and ``on_reset_error`` is
    supplied, retires the destroy callback without destroying the handle and
    attaches a diagnostic note when a stream handle was held.
    """
    def retire(error):
        if on_reset_error is not None:
            on_reset_error()
            if release_stream is not None:
                error.add_note("capture stream handle retained after graph reset failure")

    reset_captured_graphs(graphs, drain_device=device, on_reset_error=retire)
    graph_refs = []
    for graph in graphs.values():
        try:
            graph_refs.append(weakref.ref(graph))
        except TypeError:
            pass
    graph = None
    graphs.clear()
    try:
        clear_owners()
        survived = any(ref() is not None for ref in graph_refs)
    except BaseException:
        if on_reset_error is not None:
            on_reset_error()
        raise
    if release_stream is not None and not survived:
        release_stream()


def _seed_warmup_workspaces(stream, device, pool=None):
    """Seed the calling thread's warmup-stream workspace in a dedicated pool.

    Workspaces are cached per thread's cuBLAS handle, so seeding runs on
    each capture call under the ambient BLAS backend, the backend the
    warmups use. A workspace created inside transient storage keeps its
    address in the cache after the transient backing is released, and a
    later call could reuse it. When ``pool`` is omitted, seeding uses a
    module-level pool outside transient storage, caller-owned pools, and
    the exported graph pool. When an export storage supplies
    ``warmup_pool()``, seeding uses that persistent pool instead so the
    backing stays mapped outside transient storage, ``storage.pool``, and
    ``storage.graph_pool`` while remaining inside declared core mappings.
    """
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        if pool is None:
            pool = _warmup_pools.get(index)
            if pool is None:
                pool = _warmup_pools[index] = torch.cuda.MemPool()
    with torch.cuda.device(index), torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
        operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
        bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(operand)
        torch.mm(operand, operand, out=out)
        torch.addmm(bias, operand, operand, out=out)
    stream.synchronize()


def _seed_auxiliary_workspaces(session, device, *, warmup_storage, pool=None):
    """Seed an overlap stream's cuBLAS workspace outside transient warmup storage.

    An auxiliary stream that runs cuBLAS ops during both eager warmups and
    graph capture cannot allocate its cached workspace from transient warmup
    storage, which is unmapped after warmup, nor from an unexported warmup pool
    during core export. Seeding inside the exported graph pool (or ``pool`` when
    explicitly provided, e.g. ``warmup_pool`` prior to cuBLAS workspace trimming)
    keeps the cached workspace mapped across warmups without prematurely
    populating ``graph_pool`` before ``_clear_warmup_cublas_workspaces``.
    """
    arena = getattr(session, "_scratch_arena", None)
    skip_arena_aux = bool(getattr(session, "_skip_arena_aux_cublas_seed", False))
    aux = None if skip_arena_aux else getattr(arena, "_auxiliary_stream", None)
    extra = getattr(session, "_extra_auxiliary_streams", ()) or ()
    streams = []
    seen = set()
    for candidate in (aux, *extra):
        if candidate is None:
            continue
        handle = _stream_handle(candidate)
        key = handle if handle else id(candidate)
        if key not in seen:
            seen.add(key)
            streams.append(candidate)
    if not streams:
        return
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
    target_pool = getattr(warmup_storage, "graph_pool", None) if pool is None else pool
    for target_stream in streams:
        pool_ctx = nullcontext() if target_pool is None else torch.cuda.use_mem_pool(target_pool)
        with torch.cuda.device(index), torch.cuda.stream(target_stream), pool_ctx:
            operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
            bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(operand)
            torch.mm(operand, operand, out=out)
            torch.addmm(bias, operand, operand, out=out)
            batched = operand.view(1, 512, 512)
            torch.bmm(batched, batched, out=out.view(1, 512, 512))
        target_stream.synchronize()


def _cublas_workspace_sizes():
    """Return active PyTorch cuBLAS / cuBLASLt workspace sizes in bytes."""
    if not torch.cuda.is_initialized():
        return set()
    sizes = set()
    for name in ("cublas_workspace_size", "cublaslt_workspace_size"):
        getter = getattr(torch.backends.cuda, name, None)
        if callable(getter):
            try:
                size = int(getter())
            except Exception:
                continue
            if size > 0:
                sizes.add(size)
    return sizes


def _pool_id(pool):
    if pool is None:
        return None
    if isinstance(pool, tuple) and len(pool) == 2 and all(type(v) is int for v in pool):
        return pool
    pool_id = getattr(pool, "id", None)
    if isinstance(pool_id, tuple) and len(pool_id) == 2 and all(type(v) is int for v in pool_id):
        return pool_id
    return None


def _stream_handle(stream):
    if isinstance(stream, int):
        return stream
    handle = getattr(stream, "cuda_stream", None)
    return int(handle) if isinstance(handle, int) else 0


def _should_trim_cublas_workspaces(warmup_storage, pool):
    if warmup_storage is None:
        return False
    if not callable(getattr(warmup_storage, "cublas_workspace_pool", None)):
        return False
    pool_id = _pool_id(pool)
    graph_pool_id = _pool_id(getattr(warmup_storage, "graph_pool", None))
    return pool_id is not None and pool_id == graph_pool_id


def _cuda_memory_snapshot(device):
    if torch.device(device).type != "cuda":
        return []
    return torch.cuda.memory_snapshot(include_traces=False)


def _record_captured_pool(device, pool):
    if torch.device(device).type != "cuda":
        return
    pool_id = _pool_id(pool)
    if pool_id is None:
        return
    target = torch.device(device)
    device_index = target.index if target.index is not None else torch.cuda.current_device()
    _captured_cublas_pools.setdefault(device_index, set()).add(pool_id)


def _pool_segments(pool, device=None, *, snapshot=None):
    """Return allocator segments belonging to ``pool`` via unfiltered memory_snapshot.

    PyTorch 2.14.1's ``torch.cuda.memory_snapshot(mempool_id)`` refcount-underflows tuple
    elements when ``pool_id[1] > 256``. Filtering the unfiltered snapshot in Python avoids the
    underflow while returning the exact same segments.
    """
    pool_id = _pool_id(pool)
    if pool_id is None:
        return None
    device_index = None
    if device is not None:
        target = torch.device(device)
        if target.type != "cuda":
            return []
        device_index = target.index if target.index is not None else torch.cuda.current_device()
    if snapshot is None:
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
    return [
        segment
        for segment in snapshot
        if tuple(segment.get("segment_pool_id", ())) == pool_id
        and (device_index is None or segment.get("device") == device_index)
    ]


def _allowed_cublas_scan_pools(warmup_storage, pool):
    allowed = set()
    for pid in getattr(warmup_storage, "_preparation_pools", ()) or ():
        normalized = _pool_id(pid)
        if normalized is not None:
            allowed.add(normalized)
    for attr in ("graph_pool", "_warmup_pool", "_cublas_workspace_pool", "_retention_pool"):
        normalized = _pool_id(getattr(warmup_storage, attr, None))
        if normalized is not None:
            allowed.add(normalized)
    normalized = _pool_id(pool)
    if normalized is not None:
        allowed.add(normalized)
    return allowed or None


def _explicit_side_stream_handles(session, exclude_streams=()):
    excluded = {0}
    for item in exclude_streams:
        handle = _stream_handle(item)
        if handle:
            excluded.add(handle)
    arena = getattr(session, "_scratch_arena", None)
    skip_arena_aux = bool(getattr(session, "_skip_arena_aux_cublas_seed", False))
    aux = None if skip_arena_aux else getattr(arena, "_auxiliary_stream", None)
    extra = getattr(session, "_extra_auxiliary_streams", ()) or ()
    handles = []
    seen = set()
    for candidate in (aux, *extra):
        handle = _stream_handle(candidate)
        if handle and handle not in excluded and handle not in seen:
            seen.add(handle)
            handles.append(handle)
    return tuple(handles)


def _active_cublas_workspace_streams(
    device,
    exclude_streams=(),
    *,
    allowed_pool_ids=None,
    snapshot=None,
):
    """Return raw CUDA stream handles holding active cuBLAS workspace blocks on ``device``.

    When ``allowed_pool_ids`` is provided, only segments belonging to those preparation/graph
    pools are inspected so ordinary tensors on unrelated pools or destroyed streams cannot
    trigger false-positive side-stream seeding.
    """
    target = torch.device(device)
    if target.type != "cuda":
        return ()
    sizes = _cublas_workspace_sizes()
    if not sizes:
        return ()
    device_index = target.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    excluded = {0}
    for item in exclude_streams:
        handle = _stream_handle(item)
        if handle:
            excluded.add(handle)
    if snapshot is None:
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
    found = []
    seen = set()
    for segment in snapshot:
        if segment.get("device") != device_index:
            continue
        if allowed_pool_ids is not None:
            seg_pool = tuple(segment.get("segment_pool_id", ()))
            if seg_pool not in allowed_pool_ids:
                continue
        handle = int(segment.get("stream", 0) or 0)
        if handle in excluded or handle in seen:
            continue
        if any(
            block.get("state") == "active_allocated"
            and block.get("requested_size") in sizes
            for block in segment.get("blocks", ())
        ):
            seen.add(handle)
            found.append(handle)
    return tuple(found)


def _seed_capture_cublas_workspaces(capture_stream, side_stream_handles, device, target_pool, *, scratch_pool):
    """Pre-allocate capture-stream and persistent side-stream cuBLAS workspaces in ``target_pool``.

    PyTorch's CUDACachingAllocator rounds each 8–32 MiB cuBLAS workspace up to a larger
    segment. Segments inside ``graph_pool`` cannot have their inactive tails trimmed because
    captured graphs leave graph-live temporaries marked inactive. Seeding into a
    CoreStorage-backed preparation pool outside ``graph_pool`` lets ``unused_ranges()`` and
    export trimming reclaim inactive tails (or prune the segment completely when no graph uses
    cuBLAS), while ``export_model`` marks the active workspace scratch in ``zero_ranges``.
    """
    with torch.cuda.device(device):
        alloc_stream = torch.cuda.current_stream(device)
        with torch.cuda.use_mem_pool(scratch_pool):
            operand = torch.empty((512, 512), dtype=torch.bfloat16, device=device)
            bias = torch.empty((512,), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(operand)
        streams = []
        seen_handles = set()
        if capture_stream is not None:
            streams.append(capture_stream)
            h = _stream_handle(capture_stream)
            if h:
                seen_handles.add(h)
        for handle in side_stream_handles:
            if handle and handle not in seen_handles:
                seen_handles.add(handle)
                streams.append(torch.cuda.ExternalStream(handle, device=device))
        for target_stream in streams:
            target_stream.wait_stream(alloc_stream)
            with torch.cuda.stream(target_stream), torch.cuda.use_mem_pool(target_pool):
                torch.mm(operand, operand, out=out)
                torch.addmm(bias, operand, operand, out=out)
                batched = operand.view(1, 512, 512)
                torch.bmm(batched, batched, out=out.view(1, 512, 512))
            target_stream.synchronize()


def _has_live_captured_workspaces(device, pool, warmup_storage=None, *, snapshot=None):
    """Return True when ``pool``, ``warmup_storage._cublas_workspace_pool``, or any previously
    recorded capture pool on ``device`` still holds allocator segments (active or inactive).

    Captured graphs leave graph-live temporaries marked ``"inactive"`` inside ``pool`` and place
    live cuBLAS workspaces inside ``warmup_storage._cublas_workspace_pool``. Treating any segment
    in either pool (or any other still-live capture pool in the process) as populated prevents
    process-global ``_cuda_clearCublasWorkspaces()`` + ``empty_cache()`` from freeing or
    VMM-unmapping workspaces referenced by previously captured graphs.
    """
    target = torch.device(device)
    if target.type != "cuda":
        return False
    if snapshot is None:
        snapshot = _cuda_memory_snapshot(device)
    pool_segs = _pool_segments(pool, device=device, snapshot=snapshot)
    if pool_segs is None or bool(pool_segs):
        return True
    ws_pool = getattr(warmup_storage, "_cublas_workspace_pool", None)
    if ws_pool is not None:
        ws_segs = _pool_segments(ws_pool, device=device, snapshot=snapshot)
        if ws_segs is None or bool(ws_segs):
            return True
    device_index = target.index if target.index is not None else torch.cuda.current_device()
    trial_pools = getattr(warmup_storage, "_trial_graph_pools", None)
    tracked = _captured_cublas_pools.get(device_index)
    if trial_pools or tracked:
        live_pools = {
            tuple(seg.get("segment_pool_id", ()))
            for seg in snapshot
            if seg.get("device") == device_index
        }
        if tracked:
            tracked.intersection_update(live_pools)
        if trial_pools:
            # Keep instance-local trial pool IDs registered (matching _preparation_pools)
            # because a trial pool is created empty before capture and may be reused after reset.
            for pid in trial_pools:
                normalized = _pool_id(pid)
                if normalized is None or normalized in live_pools:
                    return True
        if tracked:
            return True
    return False


def _clear_warmup_cublas_workspaces(
    warm,
    device,
    pool,
    warmup_pool=None,
    *,
    warmup_storage=None,
    snapshot=None,
):
    """Clear per-(handle, stream) cuBLAS workspaces warmed on side streams before the
    first export capture into empty storage, then re-seed the dedicated warmup stream.

    ``_warmup_stream`` isolates main-stream warmups, but forwards that fork onto a persistent
    side stream allocate that side stream's PyTorch cuBLAS workspace inside transient/preparation
    storage during warmup. Clearing cached workspaces before the first capture frees those leaked
    warmup blocks so capture binds main and side-stream cuBLAS workspaces cleanly inside
    ``cublas_workspace_pool()``. Whenever ``pool``, ``cublas_workspace_pool()``, or any other
    recorded capture pool on ``device`` already holds live segments, clearing is skipped so
    earlier captured graphs never lose their bound workspace addresses.
    """
    if torch.device(device).type != "cuda":
        return False
    if _has_live_captured_workspaces(device, pool, warmup_storage, snapshot=snapshot):
        return False
    torch.cuda.synchronize(device)
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    if warmup_pool is not None:
        _seed_warmup_workspaces(warm, device, warmup_pool)
    else:
        _seed_warmup_workspaces(warm, device)
    return True


def _track_capture_min_compute_sms():
    from b12x._lib.utils.device import track_capture_min_compute_sms

    return track_capture_min_compute_sms()


def _track_capture_cooperative_policies():
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies

    return track_capture_cooperative_policies()


def _track_capture_grammar_delivery():
    from ignition.components.grammar_delivery import track_capture_grammar_delivery

    return track_capture_grammar_delivery()


_CACHING_ALLOCATOR_MIN_LARGE_ALLOC = 10 << 20
_PRIMING_MIN_WORK_BYTES = 32 << 20
_CUBLAS_WORKSPACE_PRIME_BYTES = 32 << 20


def _capture_order(names, compiled, coordinator):
    sizes = {name: forward.capture_allocation_sizes for name, forward in compiled.items()}
    return allocation_order(names, sizes, coordinator)


def _staged_pool_prime_sizes(compiled, *, trim_cublas):
    """Return disjoint segment sizes to prime in ``graph_pool`` before the first staged capture.

    Ascending stage pools reuse one ``prime_work`` segment. A separate carry segment is primed
    only when at least one staged forward has large-pool carry (``large_carry_allocation_bytes``
    excluding ``<= 1 MiB`` small-pool allocations, falling back to ``carry_allocation_bytes``
    when unset) exceeding ``1 MiB``; when ``trim_cublas`` is True, forwards proven to fit inside
    ``prime_work`` via ``single_segment_allocation_bytes`` elide the carry prime as well. When
    ``trim_cublas`` is False, single-segment carry elision is disabled so live carries in
    ``(1 MiB, 32 MiB]`` cannot occupy the 32 MiB stream-workspace segment and displace a lazily
    allocated cuBLAS workspace into ``prime_work``. Carry requests in ``(1 MiB, 10 MiB)`` are
    raised to ``10 MiB`` (``kMinLargeAlloc``) so PyTorch's ``CUDACachingAllocator`` allocates a
    10 MiB segment instead of rounding up to the 20 MiB ``kLargeBuffer`` bucket. The 32 MiB
    stream-workspace segment is primed only when ``trim_cublas`` is False because export trimming
    already binds capture and side-stream cuBLAS workspaces in
    ``CoreStorage.cublas_workspace_pool()`` outside ``graph_pool``.
    """
    has_staged = any(getattr(fwd, "carry_allocation_bytes", 0) > 0 for fwd in compiled.values())
    if not has_staged:
        return ()
    prime_work = max(
        (max(getattr(fwd, "capture_allocation_sizes", ()), default=0) for fwd in compiled.values()),
        default=0,
    )
    if prime_work < _PRIMING_MIN_WORK_BYTES:
        return ()
    prime_carry = 0
    for fwd in compiled.values():
        carry = getattr(fwd, "large_carry_allocation_bytes", None)
        if carry is None:
            carry = getattr(fwd, "carry_allocation_bytes", 0)
        if carry <= _CACHING_ALLOCATOR_SMALL_SIZE:
            continue
        single_segment = getattr(fwd, "single_segment_allocation_bytes", None)
        if trim_cublas and single_segment is not None and single_segment <= prime_work:
            continue
        prime_carry = max(prime_carry, carry)
    if 0 < prime_carry < _CACHING_ALLOCATOR_MIN_LARGE_ALLOC:
        prime_carry = _CACHING_ALLOCATOR_MIN_LARGE_ALLOC
    sizes = [prime_work]
    if prime_carry > 0:
        sizes.append(prime_carry)
    if not trim_cublas:
        sizes.append(_CUBLAS_WORKSPACE_PRIME_BYTES)
    return tuple(sizes)


@_defer_full_collection()
def capture_forwards(functions, signatures, *, session, device, stream, pool,
                     collective=None, coordinator=None, compile_decoder=True, materialize=None,
                     progress=None, label="Prepare serving graphs", cache_root=None, retain_graphs=False,
                     warmup_storage=None, capture_names=None, before_run=None,
                     report_catalog=True, retain_forwards=False, compile_options=None,
                     compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "mixed", "vision")):
    """Retain compiled resources and capture with an optional b12x IPC runtime.

    Persistent state and graph outputs must live in caller-owned storage.
    Only graph-local intermediates may use the shared graph memory pool;
    serving replays variants serially and may choose them in any order.
    All eager warmups precede capture so their transient workspaces do not
    coexist with retained graph intermediates.
    Graphs captured on one stream share that stream's cached workspace;
    resetting any of them frees the workspace the others still reference.
    Callers must reset all of a capture stream's graphs together or keep
    separately reset groups on separate streams (see ``isolated_capture_stream``).
    ``retain_graphs`` keeps templates and executables for export when
    ``warmup_storage`` supplies external CUDA pool owners.
    ``before_run`` restores caller-owned trial inputs outside compiled warmup
    and graph capture; it is unused for the ordinary serving catalog.
    ``retain_forwards`` preserves guarded Python execution for eager diagnostics.
    ``compile_options`` overrides Inductor configuration passed to ``ForwardCache``
    without mutating the module defaults.
    """
    if (report_catalog and progress is not None and not getattr(session, "_graph_catalog_reported", False)
            and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)):
        graph_catalog(progress, (signatures[name] for name in functions))
        session._graph_catalog_reported = True
    names = tuple(functions) if capture_names is None else tuple(capture_names)
    if len(set(names)) != len(names) or not set(names) <= functions.keys():
        raise ValueError("capture selection must name distinct prepared forwards")
    _check_capture_stream_available(device=device, stream=stream)
    graphs, compiled = {}, {}
    warmup = nullcontext if warmup_storage is None else warmup_storage.transient
    warm = _warmup_stream(device)
    warmup_pool = warmup_storage.warmup_pool() if hasattr(warmup_storage, "warmup_pool") else None
    if warmup_pool is not None:
        _seed_warmup_workspaces(warm, device, warmup_pool)
    else:
        # Keep the 2-argument call for non-export callers and existing test stubs.
        _seed_warmup_workspaces(warm, device)
    trim_cublas = _should_trim_cublas_workspaces(warmup_storage, pool)
    entry_snapshot = _cuda_memory_snapshot(device) if trim_cublas else None
    pool_populated = (
        _has_live_captured_workspaces(device, pool, warmup_storage, snapshot=entry_snapshot)
        if trim_cublas
        else False
    )
    if trim_cublas and warmup_pool is not None and not pool_populated:
        _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage, pool=warmup_pool)
    elif trim_cublas and pool_populated:
        _seed_auxiliary_workspaces(
            session, device, warmup_storage=warmup_storage, pool=warmup_storage.cublas_workspace_pool(),
        )
    else:
        _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage)
    side_streams = set(_explicit_side_stream_handles(session, (warm, stream))) if trim_cublas else set()
    cleared_after_compile = False
    retired = False
    try:
        with ExitStack() as capture_scope:
            if compile_decoder:
                forward_ns = getattr(session, "forward_namespace", None)
                if forward_ns is None:
                    forward_ns = session.namespace
                cache = ForwardCache(namespace=forward_ns.to_dict(), device=device, root=cache_root,
                                     headroom_bytes=getattr(session, "headroom_bytes", 0),
                                     options=compile_options,
                                     compile_workers=getattr(session, "requested_compile_workers", None),
                                     lock_gpu_clocks=getattr(session, "lock_gpu_clocks", False) and session.autotune)
                forwards = {name: function for name, function in functions.items()
                            if name in names and signatures[name].kind in compile_kinds}
                stream_compiled = not retain_forwards
                hold_lock = stream_compiled and bool(forwards) and hasattr(cache, "_publication_lock")
                if hold_lock:
                    if hasattr(cache, "_catalog_roots"):
                        capture_scope.enter_context(
                            cache._publication_lock(coordinator, roots=cache._catalog_roots(forwards))
                        )
                    else:
                        capture_scope.enter_context(cache._publication_lock(coordinator))
                warm.wait_stream(torch.cuda.current_stream(device))
                warm.wait_stream(stream)
                retention = nullcontext() if warmup_storage is None else warmup_storage.retain_transient_backing()
                with retention, warmup_wait(collective, coordinator):
                    with torch.cuda.stream(warm):
                        prepare_kwargs = dict(progress=progress, coordinator=coordinator,
                                              materialize=materialize, warmup=warmup, before_run=before_run)
                        if stream_compiled:
                            prepare_kwargs["stream"] = True
                        if hold_lock:
                            prepare_kwargs["_locked"] = True
                        compiled = cache.prepare_many(forwards, signatures, **prepare_kwargs)
                    warm.synchronize()
                    if trim_cublas:
                        compile_snapshot = _cuda_memory_snapshot(device)
                        side_streams.update(_explicit_side_stream_handles(session, (warm, stream)))
                        side_streams.update(
                            _active_cublas_workspace_streams(
                                device,
                                (warm, stream),
                                allowed_pool_ids=_allowed_cublas_scan_pools(warmup_storage, pool),
                                snapshot=compile_snapshot,
                            )
                        )
                        cleared_after_compile = _clear_warmup_cublas_workspaces(
                            warm,
                            device,
                            pool,
                            warmup_pool,
                            warmup_storage=warmup_storage,
                            snapshot=compile_snapshot,
                        )
                        if cleared_after_compile and any(name not in compiled for name in names):
                            if warmup_pool is not None:
                                _seed_auxiliary_workspaces(
                                    session, device, warmup_storage=warmup_storage, pool=warmup_pool,
                                )
                            else:
                                _seed_auxiliary_workspaces(session, device, warmup_storage=warmup_storage)
                with phase(progress, "Release serialized compiler state", total=len(compiled)) as stage:
                    released, counted = 0, set()
                    for forward in compiled.values():
                        artifact = id(getattr(forward, "artifact", forward))
                        size = forward.prepare_capture()
                        if artifact not in counted:
                            released += size
                            counted.add(artifact)
                        stage.update(advance=1)
                    stage.update(f"{released >> 20} MiB; guards and kernel owners retained")
                release_unused()
            elif materialize is not None:
                materialize()
            retain = getattr(warmup_storage, "retain_transient_backing", None)
            warm_retention = (
                nullcontext()
                if retain is None or getattr(warmup_storage, "_retention_scope", False)
                else retain()
            )
            ran_uncompiled_warmup = False
            with warm_retention, phase(progress, "Warm serving graphs", total=len(names)) as stage:
                for name in names:
                    function = functions[name]
                    if coordinator is not None:
                        coordinator.barrier(f"capture warmup {name}", coordinator.ranks)
                    warm.wait_stream(torch.cuda.current_stream(device))
                    warm.wait_stream(stream)
                    with warmup(), torch.cuda.stream(warm):
                        if before_run is not None:
                            before_run(name)
                        if name not in compiled:
                            function()
                            ran_uncompiled_warmup = True
                    warm.synchronize()
                    stage.update(advance=1)
            stream.wait_stream(warm)
            seal_low = os.name != "nt" and getattr(warmup_storage, "integrated", False)
            if seal_low:
                # On Linux unified-memory GPUs (e.g., Jetson SM87), the first CUDA graph capture trims
                # CUDA's pre-init low allocation slab, reopening free spans below EXTERNAL_FLOOR.
                # Trigger one minimal probe capture inside transient storage so exiting warmup()
                # synchronizes, releases the transient pool, and reseals the low window before
                # capturing any serving graph.
                with warmup():
                    probe_buf = torch.empty((1,), dtype=torch.int8, device=device)
                    probe_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(probe_graph, stream=stream):
                        probe_buf.zero_()
                    del probe_graph, probe_buf
            if trim_cublas:
                target_ws_pool = warmup_storage.cublas_workspace_pool()
                scratch_pool = warmup_pool if warmup_pool is not None else target_ws_pool
                if cleared_after_compile and not ran_uncompiled_warmup and not seal_low:
                    cleared = True
                    capture_snapshot = None
                else:
                    capture_snapshot = _cuda_memory_snapshot(device)
                    side_streams.update(_explicit_side_stream_handles(session, (warm, stream)))
                    side_streams.update(
                        _active_cublas_workspace_streams(
                            device,
                            (warm, stream),
                            allowed_pool_ids=_allowed_cublas_scan_pools(warmup_storage, pool),
                            snapshot=capture_snapshot,
                        )
                    )
                    cleared = _clear_warmup_cublas_workspaces(
                        warm,
                        device,
                        pool,
                        warmup_pool,
                        warmup_storage=warmup_storage,
                        snapshot=capture_snapshot,
                    )
                if cleared:
                    seed_streams = tuple(sorted(side_streams))
                    _seed_capture_cublas_workspaces(
                        stream, seed_streams, device, target_ws_pool, scratch_pool=scratch_pool,
                    )
                else:
                    # Storage already holds captured workspaces from an earlier capture_forwards call:
                    # do not clear existing workspaces, but still seed this capture stream and any new
                    # side streams into cublas_workspace_pool() so they do not fall back into graph_pool.
                    if capture_snapshot is None:
                        capture_snapshot = _cuda_memory_snapshot(device)
                    already_bound = set()
                    for bound_pool in (pool, target_ws_pool):
                        for seg in _pool_segments(bound_pool, device=device, snapshot=capture_snapshot) or ():
                            h = int(seg.get("stream", 0) or 0)
                            if h and any(b.get("state") == "active_allocated" for b in seg.get("blocks", ())):
                                already_bound.add(h)
                    cap_stream_to_seed = None if _stream_handle(stream) in already_bound else stream
                    new_sides = tuple(sorted(h for h in side_streams if h not in already_bound))
                    if cap_stream_to_seed is not None or new_sides:
                        _seed_capture_cublas_workspaces(
                            cap_stream_to_seed, new_sides, device, target_ws_pool,
                            scratch_pool=scratch_pool,
                        )
            ordered_names = _capture_order(names, compiled, coordinator)
            prime_sizes = _staged_pool_prime_sizes(compiled, trim_cublas=trim_cublas)
            pool_primed = not prime_sizes
            with phase(progress, label, total=len(names)) as stage:
                for name in ordered_names:
                    function = compiled.get(name, functions[name])
                    if hasattr(function, "materialize_for_capture"):
                        if before_run is not None:
                            warm.wait_stream(stream)
                            with torch.cuda.stream(warm):
                                function = function.materialize_for_capture()
                            stream.wait_stream(warm)
                        else:
                            function = function.materialize_for_capture()
                    if coordinator is not None:
                        coordinator.barrier(f"capture {name}", coordinator.ranks)
                    started = monotonic()
                    stream.wait_stream(torch.cuda.current_stream(device))
                    exporting = retain_graphs and warmup_storage is not None
                    graph = torch.cuda.CUDAGraph(keep_graph=True) if exporting else capture_graph(retain_graphs=retain_graphs)
                    communication = nullcontext() if collective is None else collective.capture(stream=stream)
                    def memory_detail():
                        free, total = torch.cuda.mem_get_info(device)
                        allocated = torch.cuda.memory_allocated(device)
                        reserved = torch.cuda.memory_reserved(device)
                        return (f"{free / (1 << 20):.0f} MiB free, "
                                f"{allocated / (1 << 20):.0f} MiB allocated, "
                                f"{reserved / (1 << 20):.0f} MiB reserved, "
                                f"{(total - free - reserved) / (1 << 20):.0f} MiB outside PyTorch")

                    try:
                        if progress is not None:
                            progress(f"capturing {name}: {memory_detail()}")
                        if before_run is not None:
                            warm.wait_stream(stream)
                            with torch.cuda.stream(warm):
                                before_run(name)
                            stream.wait_stream(warm)
                        _check_capture_stream_available(device=device, stream=stream)
                        with (
                            _track_capture_min_compute_sms() as sm_tracker,
                            _track_capture_cooperative_policies() as coop_policies,
                            _track_capture_grammar_delivery() as grammar_trace,
                        ):
                            with communication, session.capture(), torch.cuda.graph(graph, pool=pool, stream=stream):
                                if not pool_primed:
                                    # Hold all priming allocations live together so each reserves its
                                    # own segment before returning to the shared graph pool.
                                    _primed = tuple(
                                        torch.empty((size,), dtype=torch.uint8, device=device)
                                        for size in prime_sizes
                                    )
                                    del _primed
                                    pool_primed = True
                                function()
                        min_compute_sms = int(sm_tracker.get("min_compute_sms", 0))
                        if exporting:
                            graph = record_export_graph(graph, warmup_storage, owners=(function,))
                            if seal_low:
                                warmup_storage.seal_low_window()
                        elif retain_graphs:
                            if progress is not None:
                                progress(f"instantiating {name}: {memory_detail()}")
                            instantiate_graph(graph)
                        if min_compute_sms > 0:
                            graph._flare_min_compute_sms = min_compute_sms
                        if coop_policies:
                            graph._flare_cooperative_grid_policies = dict(coop_policies)
                        frozen_trace = grammar_trace.freeze()
                        if (
                            frozen_trace.published_mailboxes
                            or frozen_trace.waited_events
                            or hasattr(graph, "__dict__")
                        ):
                            graph._flare_grammar_trace = frozen_trace
                        _register_captured_graph(graph, name=name, device=device, stream=stream)
                        graphs[name] = graph
                        graph = None
                    except Exception as error:
                        error.add_note(f"Graph {name!r} on {device}: {memory_detail()}")
                        raise
                    if name in compiled and not retain_forwards:
                        function.retire_after_capture()
                        compiled[name] = function
                        retired = True
                    stage.update(advance=1)
                    if progress is not None:
                        cached = " (compiled cache hit)" if name in compiled and compiled[name].cache_hit else ""
                        progress(f"captured {name} in {monotonic() - started:.2f}s{cached}")
                    del function
        if graphs:
            _record_captured_pool(device, pool)
            if trim_cublas:
                ws_pool = getattr(warmup_storage, "_cublas_workspace_pool", None)
                if ws_pool is not None:
                    _record_captured_pool(device, ws_pool)
        if retired:
            release_unused()
        torch.cuda.synchronize(device)
    except BaseException as error:
        _cleanup_partial_capture(graphs, device=device, stream=stream, error=error)
        raise
    return graphs, compiled
