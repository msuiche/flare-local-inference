# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation storage whose virtual addresses can be reserved by native restore."""

import ctypes as C
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
import json
import mmap
import os

from .runtime_core import _Cuda


def _pool_memory_snapshot(device, pool_id, *, snapshot=None):
    """Return allocator segments for one CUDA MemPool without passing mempool_id to PyTorch.

    PyTorch's THCPModule_memorySnapshot wraps borrowed PyTuple_GetItem pointers in
    THPObjectPtr, decrementing the refcount of each tuple element on exit. Passing a
    mempool_id whose integer exceeds CPython's immortal small-int range (>256) causes
    a refcount underflow and pymalloc freelist corruption. Querying with mempool_id=None
    passes immortal zeros and avoids the underflow while filtering yields the same segments.
    """
    import torch

    target = tuple(pool_id)
    if snapshot is None:
        snapshot = torch.cuda.memory_snapshot(include_traces=False)
    return [
        segment
        for segment in snapshot
        if segment["device"] == device and tuple(segment["segment_pool_id"]) == target
    ]


@dataclass
class Mapping:
    address: int
    nbytes: int
    kind: str


class CoreStorage:
    """Back a PyTorch caching pool with CUDA VMM and own mapped host regions.

    The pool preserves PyTorch's capture and allocation-lifetime machinery.
    Only backing segments are allocated here. Callbacks and reservations remain
    alive until all tensors and graphs using the pool have been released.
    """

    # Above 2-6 TiB on Linux, where PyTorch's mimalloc CPU allocator places its 1 GiB arenas;
    # a peer rank allocates CPU tensors before it reserves these ranges.
    DEVICE_BASE = 0x40000000000 if os.name == "nt" else 0x80000000000
    # The native allocator selects a higher base when the device ranks need this range.
    HOST_BASE = 0xc0000000000
    RESERVATION_BYTES = 1 << 40
    # Each rank's host range; independent of an explicit device window.
    HOST_RESERVATION_BYTES = 1 << 40
    # Keep library-owned device storage above the ranges occupied by Linux and WDDM contexts.
    EXTERNAL_FLOOR = 0x4000000000
    # Where sealing below the floor starts; a context's own storage lies above it.
    LOW_SCAN_START = 1 << 32

    def __init__(self, *, rank=0, world=1, device=0, local_ranks=None, device_window=None):
        """``device_window=(base, extent)`` places rank ``r``'s fixed device window at
        ``base + r * extent`` instead of the platform default ``(DEVICE_BASE, RESERVATION_BYTES)``.
        A GPU whose virtual address space ends below the default window needs one.
        ``base`` must lie at or above ``EXTERNAL_FLOOR``; the native allocator validates
        alignment, the host ranges, and the GPU's address width."""
        import torch

        self.rank, self.world, self.device = rank, world, device
        self.local_ranks = world if local_ranks is None else local_ranks
        if type(self.local_ranks) is not int or not 1 <= self.local_ranks <= world:
            raise ValueError("local preparation ranks must be positive and fit the rank group")
        if device_window is not None:
            base, extent = (int(value) for value in device_window)
            if base < self.EXTERNAL_FLOOR or extent <= 0:
                raise ValueError(f"device window {base:#x}+{extent:#x} must start at or above "
                                 f"{self.EXTERNAL_FLOOR:#x} and be nonempty")
            self.DEVICE_BASE, self.RESERVATION_BYTES = base, extent
        previous_device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        properties = torch.cuda.get_device_properties(device)
        self.integrated = properties.is_integrated
        if device_window is None and self.integrated and (properties.major, properties.minor) == (8, 7):
            # Jetson Orin (GA10B) exposes ~96.5 GiB VMM on 8 GiB Nano and 128 GiB on 64 GiB AGX.
            # Place EXTERNAL_FLOOR at 0x9_0000_0000 (36 GiB, above cuRAND offset-matrix words in
            # [0x3_0000_0000, 0x3_0300_0000]) and DEVICE_BASE at 0x0c_0000_0000 (48 GiB) so
            # [48 GiB, 96 GiB) fits both boards while leaving [36 GiB, 40 GiB) for external
            # allocations and [40 GiB, 48 GiB) for host VMM reservations.
            self.EXTERNAL_FLOOR = 0x900000000
            self.DEVICE_BASE = 0x0c00000000
            self.RESERVATION_BYTES = 48 << 30
        self._persistent_total_bytes = min(properties.total_memory, self.RESERVATION_BYTES // 4)
        self._retention_scope = False
        self._retention_pool = None
        self._warmup_pool = None
        self._cublas_workspace_pool = None
        self._retained_pool = None
        self._retained_storage_depth = 0
        self._trial_graph_pools = set()
        window = (self.DEVICE_BASE, self.RESERVATION_BYTES)
        self.DEVICE_BASE += rank * self.RESERVATION_BYTES
        self.cuda = _Cuda()
        from flare_heliopause import flare_heliopause as native

        self.host_regions = []
        self.dynamic_regions = []
        self.persistent_regions = []
        self._persistent_arenas = []
        self._persistent_arena = None
        self._persistent_closed = False
        self._persistent_model_owned = False
        self._enter_stacks = []
        self._device_constant_scope = None
        from .tensor_metadata import NumericStorage

        self.numeric_storage = NumericStorage()
        self._device_cursor = self.DEVICE_BASE + self.RESERVATION_BYTES // 2
        self.library = C.CDLL(native.__file__)
        self.library.flare_core_error.restype = C.c_char_p
        self.library.flare_core_snapshot.restype = C.c_void_p
        self.library.flare_core_initialize_window.argtypes = [
            C.c_uint32, C.c_uint32, C.c_int32, C.c_uint64, C.c_uint64, C.c_uint64]
        if self.library.flare_core_initialize_window(rank, world, device, *window, self.EXTERNAL_FLOOR):
            raise self.error or RuntimeError("cannot initialize native core allocator")
        layout = self._snapshot()
        self.granularity = layout["granularity"]
        gpudirect = C.c_int()
        self.cuda.call("cuDeviceGetAttribute", C.byref(gpudirect), C.c_int(116), C.c_int(device))
        # Windows (WDDM) reports GPU_DIRECT_RDMA_SUPPORTED on discrete GPUs, but cannot map
        # virtual-memory allocations created with the RDMA-capable flag.
        self.gpudirect = bool(gpudirect.value) and not self.integrated and os.name != "nt"
        self._host_vmm = bool(layout["host_vmm"])
        self._host_reserved = bool(layout["host_reserved"])
        self._host_error = layout["host_error"]
        self.HOST_BASE = layout["host_base"]
        self.HOST_RESERVATION_BYTES = layout["host_extent"]
        self._host_cursor = self.HOST_BASE
        self.low_reservations = []
        # Bind self.device so driver calls in _reserve_low_window and MemPool creation
        # run against self.device's CUDA context on both integrated and discrete GPUs.
        torch.cuda.set_device(self.device)
        try:
            # WDDM retains its low allocation pool; export rejects retained storage below the floor.
            if self.integrated and os.name != "nt":
                self._reserve_low_window()
            allocator = torch.cuda.memory.CUDAPluggableAllocator(
                native.__file__, "flare_core_allocate", "flare_core_free")
            self._allocator = allocator
            self._transient_allocator = torch.cuda.memory.CUDAPluggableAllocator(
                native.__file__, "flare_core_transient_allocate", "flare_core_transient_free")
            self.pool = torch.cuda.MemPool(allocator.allocator())
            self.graph_pool = torch.cuda.MemPool(allocator.allocator())
        finally:
            if previous_device is not None and previous_device != self.device:
                torch.cuda.set_device(previous_device)
        self._preparation_pools = {self.pool.id}
        self._weight_arenas = []
        self._scope = torch.cuda.use_mem_pool(self.pool, device=device)
        self.peer_storage = None
        # RoCEnante runtimes whose regions this storage holds; export records them for native ranks.
        self.transports = []
        if world > 1:
            from .peer_storage import PeerStorage

            self.peer_storage = PeerStorage(self)

    def _reserve_low_window(self):
        """Keep library allocations outside the core above the addresses a serving context occupies.

        A unified-memory GPU such as GB10 places a context's own storage at low device addresses,
        and ordinary allocations such as cuBLAS's directly after it. That storage's extent differs
        between processes, so a serving process could not reserve the addresses those allocations
        had here. Reserving every free span below EXTERNAL_FLOOR moves them above it.
        """
        self.seal_low_window()
        probe = C.c_uint64()
        self.cuda.call("cuMemAlloc_v2", C.byref(probe), C.c_size_t(self.granularity))
        above = probe.value
        self.cuda.call("cuMemFree_v2", probe)
        if above < self.EXTERNAL_FLOOR:
            raise RuntimeError(f"device allocations still start at {above:#x} below {self.EXTERNAL_FLOOR:#x}")

    def _reserve_at(self, address, size):
        """Reserve exactly [address, address + size), or nothing when any of it is taken."""
        window = C.c_uint64()
        try:
            self.cuda.call("cuMemAddressReserve", C.byref(window), C.c_size_t(size), C.c_size_t(self.granularity),
                           C.c_uint64(address), C.c_uint64(0))
        except RuntimeError:
            return False
        if window.value != address:
            self.cuda.call("cuMemAddressFree", C.c_uint64(window.value), C.c_size_t(size))
            return False
        self.low_reservations.append((address, size))
        return True

    def _release_last(self):
        address, size = self.low_reservations.pop()
        self.cuda.call("cuMemAddressFree", C.c_uint64(address), C.c_size_t(size))

    def seal_low_window(self):
        """Reserve every span below EXTERNAL_FLOOR that is free now, including spans frees reopened.

        Storage occupied when the window was first reserved and freed later would otherwise let
        an external allocation land below the floor, where a serving context's own storage lies.
        """
        if not self.integrated or os.name == "nt":
            return
        granule = self.granularity
        address = -(-self.LOW_SCAN_START // granule) * granule
        while address < self.EXTERNAL_FLOOR:
            held = next((start + length for start, length in self.low_reservations
                         if start <= address < start + length), None)
            if held is not None:
                address = held
                continue
            # A taken granule costs one probe; a free one starts the longest free run found by halving.
            if not self._reserve_at(address, granule):
                address += granule
                continue
            self._release_last()
            end = min((start for start, _ in self.low_reservations if start > address),
                      default=self.EXTERNAL_FLOOR)
            size = end - address
            while not self._reserve_at(address, size) and size > granule:
                size = max(granule, size // 2 // granule * granule)
            # A granule taken since the probe is skipped.
            address += size

    def _snapshot(self):
        pointer = self.library.flare_core_snapshot()
        if not pointer:
            raise RuntimeError("native core allocator is not initialized")
        try:
            return json.loads(C.string_at(pointer))
        finally:
            self.library.flare_core_string_free(C.c_void_p(pointer))

    @property
    def mappings(self):
        result = {int(address): Mapping(int(address), size, "device")
                  for address, size in self._snapshot()["mappings"].items()}
        result.update((region.address, Mapping(region.address, region.nbytes, "device"))
                      for region in self.persistent_regions if region.nbytes)
        return result

    @property
    def error(self):
        message = self.library.flare_core_error()
        return None if message is None else RuntimeError(message.decode())

    @contextmanager
    def retain_transient_backing(self):
        """Keep transient physical allocations alive across compiled-forward warming."""
        if self._retention_scope:
            raise RuntimeError("nested transient physical retention scope")
        self._retention_scope = True
        retired_pool = False
        try:
            if self.library.flare_core_retention_begin():
                raise self.error or RuntimeError("cannot begin transient physical retention")
            try:
                yield
                if self._retention_pool is not None:
                    import torch

                    torch.cuda.synchronize(self.device)
                    self._assert_no_pinned_transient_allocations(self._retention_pool)
                    retired_pool = True
                self._retire_retention_pool()
                if self.error is not None:
                    raise self.error
                if self.library.flare_core_retention_finish():
                    raise self.error or RuntimeError("cannot release transient physical backing")
            except BaseException as error:
                try:
                    if self._retention_pool is not None:
                        import torch

                        torch.cuda.synchronize(self.device)
                except BaseException as cleanup_error:
                    error.add_note(f"transient pool synchronization failed: {cleanup_error!r}")
                else:
                    try:
                        self._retire_retention_pool()
                    except BaseException as cleanup_error:
                        error.add_note(f"transient pool cleanup failed: {cleanup_error!r}")
                self.library.flare_core_retention_abort()
                raise
            else:
                if retired_pool:
                    self.seal_low_window()
        finally:
            self._retention_scope = False

    def _retire_retention_pool(self):
        pool, self._retention_pool = self._retention_pool, None
        if pool is None:
            return
        import torch

        del pool
        torch.cuda.empty_cache()

    def _release_ephemeral_cublas_workspaces(self, pinned, snapshot):
        """Clear ephemeral pre-capture cuBLAS workspaces when no live captured workspaces exist.

        Returns ``(cleared, skipped_for_live_capture)``. Never clears inside
        ``capture_forwards`` warmup retention (where ``capture.py`` scans active
        side-stream workspaces itself), when any pinned block does not match a
        PyTorch cuBLAS/cuBLASLt workspace size, or when live captured workspaces
        exist in ``graph_pool``, ``_cublas_workspace_pool``, or any tracked
        capture pool.
        """
        import torch
        from . import capture

        ws_sizes = capture._cublas_workspace_sizes()
        if not ws_sizes or not all(size in ws_sizes for _, size, _ in pinned):
            return False, False
        warmup_pool = getattr(self, "_warmup_pool", None)
        if getattr(self, "_retention_scope", False) and warmup_pool is not None:
            return False, False
        cuda_device = (
            torch.device("cuda", self.device)
            if isinstance(self.device, int)
            else torch.device(self.device)
        )
        if capture._has_live_captured_workspaces(
            cuda_device, getattr(self, "graph_pool", None), self, snapshot=snapshot
        ):
            return False, True
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.synchronize(self.device)
        if warmup_pool is not None:
            capture._seed_warmup_workspaces(
                capture._warmup_stream(cuda_device), cuda_device, warmup_pool
            )
        return True, False

    def _assert_no_pinned_transient_allocations(self, pool):
        import gc
        import torch

        pool_id = getattr(pool, "id", None)
        if pool_id is None:
            return

        def active_blocks(snapshot):
            return [
                (block["address"], block["requested_size"], block["state"])
                for segment in _pool_memory_snapshot(self.device, pool_id, snapshot=snapshot)
                for block in segment["blocks"]
                if block["state"] != "inactive"
            ]

        snapshot = torch.cuda.memory_snapshot(include_traces=False)
        pinned = active_blocks(snapshot)
        skipped_for_live_capture = False
        if pinned:
            gc.collect()
            torch.cuda.synchronize(self.device)
            snapshot = torch.cuda.memory_snapshot(include_traces=False)
            pinned = active_blocks(snapshot)
        if pinned:
            cleared, skipped_for_live_capture = self._release_ephemeral_cublas_workspaces(
                pinned, snapshot
            )
            if cleared:
                snapshot = torch.cuda.memory_snapshot(include_traces=False)
                pinned = active_blocks(snapshot)
        if pinned:
            total = sum(size for _, size, _ in pinned)
            sample = ", ".join(
                f"{addr:#x} ({size} B, {state})" for addr, size, state in pinned[:4]
            )
            detail = (
                "cuBLAS workspace clearing was skipped because live captured workspaces exist; "
                if skipped_for_live_capture
                else ""
            )
            raise RuntimeError(
                f"CoreStorage.transient() exited with {len(pinned)} pinned allocation(s) "
                f"totalling {total} bytes ({sample}); {detail}"
                "persistent device constants must allocate through CoreStorage persistent storage "
                "and retained mutable buffers through CoreStorage.retained_storage()"
            )

    @contextmanager
    def transient(self, *, allow_pinned: bool = False):
        """Route allocations through a core-backed transient pool.

        Outside physical retention, the pool is destroyed on exit so its cached
        segments return to the device. Inside physical retention, contexts share
        one pool that is retired before retained backing is released.

        Normal exit asserts that no allocation remains pinned in the transient
        pool unless ``allow_pinned=True`` is requested outside physical retention
        (for retired-pool tuning fixtures whose owners release them explicitly).
        """
        import torch

        shared = self._retention_scope
        if shared and allow_pinned:
            raise ValueError("pinned transient allocations are forbidden inside retain_transient_backing()")
        if shared:
            pool = self._retention_pool
            if pool is None:
                pool = torch.cuda.MemPool(self._transient_allocator.allocator())
                self._retention_pool = pool
                self._preparation_pools.add(pool.id)
        else:
            pool = torch.cuda.MemPool(self._allocator.allocator())
            self._preparation_pools.add(pool.id)
        failed = False
        try:
            with torch.cuda.use_mem_pool(pool, device=self.device):
                yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                torch.cuda.synchronize(self.device)
                if not failed and not allow_pinned:
                    self._assert_no_pinned_transient_allocations(pool)
            finally:
                if not shared:
                    del pool
                    torch.cuda.empty_cache()
                    # Returned segments may reopen low addresses that later library allocations would take.
                    self.seal_low_window()

    def scratch_pool(self):
        """Own zero-initialized scratch whose physical backing can be released during compilation."""
        pool = ScratchPool(self)
        self._preparation_pools.add(pool.pool.id)
        return pool

    def trial_graph_pool(self):
        """Own a core-backed graph pool for trial captures that are never exported.

        The caller keeps the only reference; once its graphs are reset and the reference is dropped,
        ``torch.cuda.empty_cache`` returns its segments. It is registered as a preparation pool and
        tracked in ``_trial_graph_pools`` so live trial captures block premature cuBLAS workspace clears.
        """
        import torch

        pool = torch.cuda.MemPool(self._allocator.allocator())
        self._preparation_pools.add(pool.id)
        self._trial_graph_pools.add(tuple(pool.id))
        return pool

    def warmup_pool(self):
        """Own a persistent pool for cuBLAS warmup workspaces inside core mappings."""
        import torch

        pool = getattr(self, "_warmup_pool", None)
        if pool is None:
            pool = torch.cuda.MemPool(self._allocator.allocator())
            self._warmup_pool = pool
            self._preparation_pools.add(pool.id)
        return pool

    def cublas_workspace_pool(self):
        """Dedicated core-backed preparation pool for per-stream cuBLAS workspaces.

        Placing capture-stream and persistent side-stream cuBLAS workspaces in a preparation pool
        outside ``graph_pool`` lets ``unused_ranges()`` and export trimming exclude inactive
        ``CUDACachingAllocator`` tail slack beyond each live workspace (e.g., ``1 MiB`` cuBLASLt
        or ``8 MiB`` SM80/SM89 workspaces inside larger allocator segments) and lets export prune
        entire ``32 MiB`` SM90+/SM120 workspace segments for streams whose captured graphs never
        invoke cuBLAS, while keeping a pool ID distinct from ``self.pool`` so
        ``torch.cuda.use_mem_pool`` never nests on the same pool ID.
        """
        pool = getattr(self, "_cublas_workspace_pool", None)
        if pool is None:
            import torch

            pool = torch.cuda.MemPool(self._allocator.allocator())
            self._preparation_pools.add(pool.id)
            self._cublas_workspace_pool = pool
        return pool

    @contextmanager
    def retained_storage(self):
        """Route retained mutable allocations into a core-backed pool outside ``transient()``.

        Intended to escape an enclosing ``transient()`` scope on the preparation thread. Re-entering
        ``retained_storage()`` while already active is a no-op, so do not nest ``transient()``
        inside ``retained_storage()`` and expect an inner ``retained_storage()`` to re-enter the
        retained pool.
        """
        import torch

        depth = getattr(self, "_retained_storage_depth", 0)
        if depth > 0:
            yield
            return
        pool = getattr(self, "_retained_pool", None)
        if pool is None:
            pool = torch.cuda.MemPool(self._allocator.allocator())
            self._retained_pool = pool
            self._preparation_pools.add(pool.id)
        self._retained_storage_depth = depth + 1
        try:
            with torch.cuda.use_mem_pool(pool, device=self.device):
                yield
        finally:
            self._retained_storage_depth -= 1

    def packed_weights(self):
        """Own aligned immutable weight storage until graph users have drained."""
        from .packed_weights import PackedWeights

        arena = PackedWeights(self)
        self._weight_arenas.append(arena)
        return arena

    def unused_ranges(self, *, snapshot=None):
        """Exclude free blocks and allocator padding from retained preparation pools."""
        import torch

        ranges = [span for arena in self._weight_arenas for span in arena.inactive_ranges()]
        segments = torch.cuda.memory_snapshot(include_traces=False) if snapshot is None else snapshot
        for segment in segments:
            if (segment.get("device") != self.device
                    or tuple(segment.get("segment_pool_id", ())) not in self._preparation_pools):
                continue
            for block in segment.get("blocks", ()):
                live = 0 if block["state"] == "inactive" else block["requested_size"]
                if live < block["size"]:
                    ranges.append((block["address"] + live, block["address"] + block["size"]))
        arenas = getattr(self, "_persistent_arenas", None)
        if arenas:
            for arena in arenas:
                ranges.extend(arena.unused_ranges())
        elif getattr(self, "_persistent_arena", None) is not None:
            ranges.extend(self._persistent_arena.unused_ranges())
        return ranges

    # Keep each persistent slab below Heliopause's single-blob publish limit
    # (MAX_PUBLISHED_BLOB_BYTES = 64_000_000_000 bytes, ~59.6 GiB).
    MAX_PERSISTENT_ARENA_BYTES = 32 << 30

    def _persistent_empty(self, shape, stride, dtype, nbytes, alignment):
        from .persistent import PersistentTensorArena

        if self._persistent_closed:
            raise RuntimeError("persistent tensor storage is closed")
        arenas = getattr(self, "_persistent_arenas", None)
        if arenas is None:
            arenas = [] if self._persistent_arena is None else [self._persistent_arena]
            self._persistent_arenas = arenas
        arena = self._persistent_arena
        if arena is None or not arena.can_fit(dtype, nbytes, alignment):
            used_total = sum(item.region.nbytes for item in arenas)
            remaining = self._persistent_total_bytes - used_total
            if nbytes > remaining:
                raise MemoryError("persistent tensor storage exceeds its reserved device capacity")
            slab_limit = min(remaining, self.MAX_PERSISTENT_ARENA_BYTES)
            if nbytes > slab_limit:
                raise MemoryError("persistent tensor storage exceeds its reserved device capacity")
            reserved = -(-slab_limit // self.granularity) * self.granularity
            address = self._device_cursor
            if address + reserved > self.DEVICE_BASE + self.RESERVATION_BYTES:
                raise MemoryError("persistent storage address range exhausted")
            region = DeviceRegion(self.cuda, address, 0, self.device, gpudirect=self.gpudirect)
            arena = PersistentTensorArena(region, slab_limit, self.granularity)
            arenas.append(arena)
            self._persistent_arena = arena
            self.persistent_regions.append(region)
            self._device_cursor += reserved
        return arena.empty(shape, stride, dtype, nbytes, alignment)

    def _device_constant_allocator_cm(self):
        try:
            from b12x._lib.device_constants import (
                DeviceConstantScope,
                persistent_constant_allocator,
            )
        except ImportError:
            return None
        from .persistent import persistent_empty

        scope = getattr(self, "_device_constant_scope", None)
        if scope is None:
            scope = DeviceConstantScope(persistent_empty)
            self._device_constant_scope = scope
        return persistent_constant_allocator(None, scope=scope)

    def close(self):
        """Release persistent mappings after every referencing graph and tensor has drained."""
        if not self._persistent_closed:
            self.cuda.call("cuCtxSynchronize")
            scope = getattr(self, "_device_constant_scope", None)
            if scope is not None:
                scope.clear()
            arenas = getattr(self, "_persistent_arenas", None)
            if arenas:
                for arena in arenas:
                    arena.close()
            elif self._persistent_arena is not None:
                self._persistent_arena.close()
            self._persistent_closed = True

    def host_allocate(self, name, shape, dtype):
        if self._host_error:
            raise RuntimeError(self._host_error)
        size = math.prod(shape) * dtype.itemsize
        # Host mappings are whole host pages; Grace kernels may use 64 KiB pages.
        extent = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
        if self._host_cursor + extent > self.HOST_BASE + self.HOST_RESERVATION_BYTES:
            raise MemoryError("native core host-address range exhausted")
        if self._host_vmm:
            region = HostVmmRegion(self.cuda, self._host_cursor, extent, shape, dtype, self.device,
                                   reserved=self._host_reserved)
        else:
            region = HostRegion(self.cuda, self._host_cursor, extent, shape, dtype, self.device,
                                lock=self.integrated)
        if self._host_cursor + region.extent > self.HOST_BASE + self.HOST_RESERVATION_BYTES:
            region.close()
            raise MemoryError("native core host-address range exhausted")
        if self._host_vmm:
            self._host_cursor += region.extent
        else:
            # Separate distinct host registrations with one unmapped virtual guard page so
            # export zero-range coalescing (storage_ranges/merge_ranges) cannot issue a
            # single cuMemsetD8_v2 across two cuMemHostRegister_v2 allocations.
            self._host_cursor += region.extent + mmap.PAGESIZE
        self.host_regions.append(region)
        return region

    def device_allocate(self, name, shape, dtype, *, group, maximum, units=None, minimum=0, pin_in_device=False):
        """Map a prefix of a stable virtual range for runtime-sized storage."""
        import torch
        from .persistent import tensor_from_pointer

        units = shape[0] if units is None else units
        unit_bytes = math.prod(shape[1:]) * dtype.itemsize
        if not 0 < units <= maximum or shape[0] > maximum:
            raise ValueError("dynamic storage exceeds its virtual extent")
        if type(minimum) is not int or not 0 <= minimum <= maximum:
            raise ValueError("dynamic storage minimum must be an integer in [0, maximum]")
        if type(pin_in_device) is not bool:
            raise ValueError("dynamic storage pin_in_device must be a bool")
        if pin_in_device and group != "KV_PAGES":
            raise ValueError("dynamic storage pin_in_device is valid only for KV_PAGES")
        extent = (maximum * unit_bytes + self.granularity - 1) // self.granularity * self.granularity
        nbytes = (units * unit_bytes + self.granularity - 1) // self.granularity * self.granularity
        address = self._device_cursor
        if address + extent > self.DEVICE_BASE + self.RESERVATION_BYTES:
            raise MemoryError("dynamic storage address range exhausted")
        region = DeviceRegion(self.cuda, address, nbytes, self.device)
        region.name, region.group = name, group
        region.unit_bytes, region.maximum, region.minimum, region.extent = unit_bytes, maximum, minimum, extent
        region.pin_in_device = pin_in_device
        self.dynamic_regions.append(region)
        self._device_cursor += extent
        return tensor_from_pointer(address, shape=shape, dtype=dtype,
                                   device=torch.device("cuda", self.device), nbytes=math.prod(shape) * dtype.itemsize)

    def grow(self, group, units):
        """Back additional units after compiler contexts have exited."""
        for region in self.dynamic_regions:
            if region.group == group:
                if not 0 < units <= region.maximum:
                    raise ValueError("dynamic storage exceeds its virtual extent")
                size = (units * region.unit_bytes + self.granularity - 1) // self.granularity * self.granularity
                region.grow(size)

    def __enter__(self):
        from .persistent import _ACTIVE_STORAGE

        stack = ExitStack()
        try:
            stack.enter_context(self._scope)
            stack.enter_context(self.numeric_storage)
            token = _ACTIVE_STORAGE.set(self)
            stack.callback(_ACTIVE_STORAGE.reset, token)
            constant_cm = self._device_constant_allocator_cm()
            if constant_cm is not None:
                stack.enter_context(constant_cm)
        except BaseException:
            stack.close()
            raise
        stacks = getattr(self, "_enter_stacks", None)
        if stacks is None:
            stacks = []
            self._enter_stacks = stacks
        stacks.append(stack)
        return self

    def __exit__(self, kind, value, traceback):
        stacks = getattr(self, "_enter_stacks", None)
        stack = stacks.pop() if stacks else None
        if stack is not None:
            stack.__exit__(kind, value, traceback)
        native_error = self.error if kind is None else None
        if (self._persistent_arena is not None and not self._persistent_model_owned
                and (kind is not None or native_error is not None)):
            try:
                self.close()
            except BaseException as cleanup:
                if kind is not None:
                    value.add_note(f"Persistent storage cleanup failed; mappings retained: {cleanup}")
                else:
                    failure = RuntimeError("native core allocator failed")
                    failure.add_note(f"Persistent storage cleanup failed; mappings retained: {cleanup}")
                    raise failure from native_error
        if native_error is not None:
            raise RuntimeError("native core allocator failed") from native_error

class HostRegion:
    """Registered storage with identical CPU and device addresses."""

    def __init__(self, cuda, address, extent, shape, dtype, device, *, lock=False):
        """`lock`, for a unified-memory GPU, keeps the region resident: registering host memory there
        does not pin it, and a swapped-out page turns each GPU access into a fault."""
        import torch
        from .persistent import tensor_from_pointer

        self.cuda, self.address, self.extent = cuda, address, extent
        self.nbytes = math.prod(shape) * dtype.itemsize
        self.closed = True
        self.libc = C.CDLL(None, use_errno=True)
        self.libc.mmap.restype = C.c_void_p
        pointer = self.libc.mmap(C.c_void_p(address), C.c_size_t(extent), C.c_int(3),
                                 C.c_int(0x100022), C.c_int(-1), C.c_long(0))
        if pointer != address:
            raise OSError(C.get_errno(), f"cannot reserve native core host address {address:#x}")
        try:
            if lock and self.libc.mlock(C.c_void_p(address), C.c_size_t(extent)):
                raise OSError(C.get_errno(), f"cannot lock {extent} bytes of mapped host storage; raise RLIMIT_MEMLOCK")
            cuda.call("cuMemHostRegister_v2", C.c_void_p(address), C.c_size_t(extent), C.c_uint(2))
        except BaseException:
            self.libc.munmap(C.c_void_p(address), C.c_size_t(extent))
            raise
        self.closed = False
        try:
            gpu = C.c_uint64()
            cuda.call("cuMemHostGetDevicePointer_v2", C.byref(gpu), C.c_void_p(address), C.c_uint(0))
            if gpu.value != address:
                raise RuntimeError("mapped host storage requires identical CPU and CUDA addresses")
            views = [tensor_from_pointer(address, shape=shape, dtype=dtype, device=device, nbytes=self.nbytes)
                     for device in (torch.device("cpu"), torch.device("cuda", device))]
            self.host_view, self.device_view = views
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.closed:
            self.cuda.call("cuCtxSynchronize")
            self.cuda.call("cuMemHostUnregister", C.c_void_p(self.address))
            if self.libc.munmap(C.c_void_p(self.address), C.c_size_t(self.extent)):
                raise OSError(C.get_errno(), "cannot unmap native core host storage")
            self.closed = True


class _Location(C.Structure):
    _fields_ = [("kind", C.c_int), ("device", C.c_int)]


class _Properties(C.Structure):
    _fields_ = [("kind", C.c_int), ("handles", C.c_int), ("location", _Location),
                ("windows", C.c_void_p), ("flags", C.c_ubyte * 8)]


class _Access(C.Structure):
    _fields_ = [("location", _Location), ("flags", C.c_int)]


class HostVmmRegion:
    """Host-backed CUDA VMM storage at one recorded CPU/GPU virtual address."""

    def __init__(self, cuda, address, extent, shape, dtype, device, *, reserved=False):
        self.cuda, self.address, self.reserved = cuda, address, bool(reserved)
        self.nbytes = math.prod(shape) * dtype.itemsize
        self.closed = True
        supported = C.c_int()
        cuda.call("cuDeviceGetAttribute", C.byref(supported), C.c_int(141), C.c_int(device))
        if not supported.value:
            raise RuntimeError("mapped core storage requires host-backed CUDA VMM")
        import torch
        from .persistent import tensor_from_pointer

        numa = C.c_int()
        cuda.call("cuDeviceGetAttribute", C.byref(numa), C.c_int(134), C.c_int(device))
        properties = _Properties(1, 0, _Location(3, max(0, numa.value)), None, (C.c_ubyte * 8)())
        granularity = C.c_size_t()
        cuda.call("cuMemGetAllocationGranularity", C.byref(granularity), C.byref(properties), C.c_int(0))
        self.extent = -(-extent // granularity.value) * granularity.value
        pointer = C.c_uint64(address)
        if not self.reserved:
            cuda.call("cuMemAddressReserve", C.byref(pointer), C.c_size_t(self.extent),
                      C.c_size_t(granularity.value), C.c_uint64(address), C.c_uint64(0))
        mapped = False
        try:
            if pointer.value != address:
                raise RuntimeError(f"cannot reserve mapped host CUDA address {address:#x}")
            physical = C.c_uint64()
            cuda.call("cuMemCreate", C.byref(physical), C.c_size_t(self.extent), C.byref(properties), C.c_uint64(0))
            try:
                cuda.call("cuMemMap", pointer, C.c_size_t(self.extent), C.c_size_t(0), physical, C.c_uint64(0))
                mapped = True
            finally:
                cuda.call("cuMemRelease", physical)
            access = (_Access * 2)(_Access(properties.location, 3), _Access(_Location(1, device), 3))
            cuda.call("cuMemSetAccess", pointer, C.c_size_t(self.extent), access, C.c_size_t(2))
            C.memset(address, 0, self.extent)
            self.host_view, self.device_view = [
                tensor_from_pointer(address, shape=shape, dtype=dtype, device=location, nbytes=self.nbytes)
                for location in (torch.device("cpu"), torch.device("cuda", device))]
        except BaseException:
            if mapped:
                cuda.call("cuMemUnmap", pointer, C.c_size_t(self.extent))
            if not self.reserved:
                cuda.call("cuMemAddressFree", pointer, C.c_size_t(self.extent))
            raise
        self.closed = False

    def close(self):
        if not self.closed:
            self.cuda.call("cuCtxSynchronize")
            self.cuda.call("cuMemUnmap", C.c_uint64(self.address), C.c_size_t(self.extent))
            if not self.reserved:
                self.cuda.call("cuMemAddressFree", C.c_uint64(self.address), C.c_size_t(self.extent))
            self.closed = True


class ScratchPool:
    """Keep scratch addresses and tensor aliases while compiler workers use only their metadata.

    All tensors allocated in this pool must be disposable scratch. No GPU work
    may access them between release_backing and materialize. Materialization
    restores zeroed storage before warmup, capture, or export.
    """

    def __init__(self, storage):
        import torch

        self.storage = storage
        self.pool = torch.cuda.MemPool(storage._allocator.allocator())
        self.pool_id = self.pool.id
        self.unbacked = []
        self.scope = None
        self._depth = 0

    def __enter__(self):
        import torch

        if self.pool is None:
            raise RuntimeError("scratch allocations are closed")
        depth = getattr(self, "_depth", 0)
        if depth > 0:
            self._depth = depth + 1
            return self
        scope = torch.cuda.use_mem_pool(self.pool, device=self.storage.device)
        scope.__enter__()
        self.scope = scope
        self._depth = 1
        return self

    def __exit__(self, *exc):
        depth = getattr(self, "_depth", 0)
        if depth > 1:
            self._depth = depth - 1
            return False
        self._depth = 0
        scope = self.scope
        self.scope = None
        if scope is not None:
            return scope.__exit__(*exc)
        return False

    def retire(self, *, discard_unbacked=False):
        """Close allocations and return cached segments after all allocation contexts have exited.

        When ``discard_unbacked=True`` and every block in the pool is already inactive (all
        referencing tensors have been released), unbacked segments can be retired directly
        without re-allocating physical VRAM via ``materialize()``: CUDA VMM ``cuMemUnmap``
        on an already-unmapped range is a documented no-op, so ``flare_core_free`` reclaims
        the virtual address range at zero peak physical memory cost.
        """
        import gc
        import torch

        if self.unbacked:
            if not discard_unbacked:
                raise RuntimeError("cannot retire unbacked ScratchPool; call materialize() first")
            gc.collect()
            torch.cuda.synchronize(self.storage.device)
            torch.cuda.empty_cache()
            if getattr(self.storage, "error", None) is not None:
                raise self.storage.error
            live_bytes = sum(
                block["size"]
                for segment in _pool_memory_snapshot(self.storage.device, self.pool_id)
                for block in segment["blocks"]
                if block["state"] != "inactive"
            )
            if live_bytes:
                self.materialize()
            else:
                self.unbacked.clear()
        self.pool = None
        torch.cuda.empty_cache()
        if getattr(self.storage, "error", None) is not None:
            raise self.storage.error

    def release_backing(self):
        """Discard scratch contents after all GPU users have completed."""
        import torch

        if self.unbacked:
            raise RuntimeError("scratch backing is already released")
        torch.cuda.synchronize(self.storage.device)
        mappings = self.storage.mappings
        try:
            for segment in _pool_memory_snapshot(self.storage.device, self.pool_id):
                address = segment["address"]
                size = mappings[address].nbytes
                self.storage.cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
                self.unbacked.append((address, size))
        except BaseException:
            self.materialize()
            raise

    def materialize(self):
        """Restore the scratch pool's physical storage at its original addresses."""
        if not self.unbacked:
            return
        import torch

        # Reconcile against segments still owned by this pool so ranges already reclaimed by
        # torch.cuda.empty_cache() (and returned to CoreStorage's free list) are never remapped.
        owned_segments = {
            segment["address"]
            for segment in _pool_memory_snapshot(self.storage.device, self.pool_id)
        }
        mappings = self.storage.mappings
        remapped = False
        try:
            while self.unbacked:
                address, size = self.unbacked[-1]
                mapping = mappings.get(address)
                if address not in owned_segments or mapping is None or mapping.nbytes != size:
                    self.unbacked.pop()
                    continue
                DeviceRegion(
                    self.storage.cuda,
                    address,
                    size,
                    self.storage.device,
                    gpudirect=self.storage.gpudirect,
                )
                self.unbacked.pop()
                remapped = True
        finally:
            if remapped:
                # DeviceRegion.grow zeroes via cuMemsetD8Async (async w.r.t. host on device
                # memory); drain before any non-blocking stream access or retire() cuMemUnmap.
                torch.cuda.synchronize(self.storage.device)


class DeviceRegion:
    def __init__(self, cuda, address, nbytes, device, *, gpudirect=False):
        self.cuda, self.device, self.address, self.nbytes = cuda, device, address, 0
        self.gpudirect = gpudirect
        self.closed = False
        self.mappings = []
        self.grow(nbytes)

    def grow(self, nbytes):
        if self.closed:
            raise RuntimeError("device mapping is closed")
        if nbytes < self.nbytes:
            raise ValueError("preparation storage cannot shrink")
        if nbytes == self.nbytes:
            return
        cuda, device = self.cuda, self.device
        address, size = self.address + self.nbytes, nbytes - self.nbytes
        import torch

        stream = torch.cuda.current_stream(device).cuda_stream
        handle = C.c_uint64()
        properties = _Properties(1, 0 if os.name == "nt" else 1, _Location(1, device), None,
                                 (C.c_ubyte * 8)(0, int(self.gpudirect), 0, 0, 0, 0, 0, 0))
        cuda.call("cuMemCreate", C.byref(handle), C.c_size_t(size), C.byref(properties), C.c_uint64(0))
        mapped = False
        try:
            try:
                cuda.call("cuMemMap", C.c_uint64(address), C.c_size_t(size), C.c_size_t(0), handle, C.c_uint64(0))
                mapped = True
            finally:
                cuda.call("cuMemRelease", handle)
            access = _Access(_Location(1, device), 3)
            cuda.call("cuMemSetAccess", C.c_uint64(address), C.c_size_t(size), C.byref(access), C.c_size_t(1))
            cuda.call("cuMemsetD8Async", C.c_uint64(address), C.c_ubyte(0), C.c_size_t(size), C.c_void_p(stream))
        except BaseException:
            if mapped:
                cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
            raise
        self.nbytes = nbytes
        self.mappings.append((address, size))

    def close(self):
        while self.mappings:
            address, size = self.mappings[-1]
            self.cuda.call("cuMemUnmap", C.c_uint64(address), C.c_size_t(size))
            self.mappings.pop()
            self.nbytes -= size
        self.closed = True
