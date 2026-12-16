# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from local-inference-lab/flashinfer commit 52fc207a4342840f2422349f9f7cbba14054195e
# with local ABI 15 64-bit sequence extensions (paired with local-inference-lab/flashinfer#349;
# flashinfer/experimental/b12x/comm/roce; see NOTICE and helios/licenses/FlashInfer.txt).

"""CuTe DSL kernel for the RoCE one-shot all-reduce.

One launch performs a complete all-reduce for one message:

1. stage: copy the device input into ``send[seq & 1]`` in pinned host memory;
2. doorbell: the last block to finish staging publishes ``nbytes`` (in the
   per-slot word ``nbytes[seq & 1]``) and then ``seq`` in the control record
   that the RDMA proxy thread polls.  The doorbell is a level, not a queue:
   a proxy that was descheduled across two doorbells finds ``seq`` two ahead
   and posts both slots, which is why the byte count lives per slot;
3. wait: block 0 spins on ``flag[peer][seq & 1][rail] == seq`` for every peer
   and rail with zero-sleep polling (the peer's proxy writes each flag after
   that rail's payload stripe on the same reliable QP); a wait that exceeds
   ``spin_limit`` polls records ``seq`` in the control record's error word and
   GPU-local ``poison_ptr`` so the host raises instead of hanging.  For
   multi-block launches (``grid_x > 1``), block 0 publishes ``ready_ptr = seq``
   in GPU L2 after the wait (including on timeout, after publishing
   ``poison_ptr``) so peer blocks spin in GPU L2 rather than polling host
   memory and exit cleanly without hanging;
4. reduce: sum the local ``input`` (plus optional fused ``addend``) from GPU
   L2 and every peer receive slot in fixed rank order, so all ranks produce
   bit-identical output without reading back flushed pinned host memory while
   remaining safe under in-place input/output aliasing (each thread owns
   disjoint packs and reads before storing);
5. epoch: the last block to finish reduction checks GPU-local ``poison_ptr``
   and advances the device-resident epoch, which makes the sequence number a
   runtime value rather than a launch argument and keeps CUDA-graph replay
   correct.  Single-block launches skip cross-block arrival counters and GPU
   fences.

Staging arrivals and tail arrivals use two separate counters.  A block that
stages nothing can pass the peer wait (peers do not depend on our doorbell)
and reach the tail before a slower block has staged, so one shared counter
would ring the doorbell early and publish stale bytes.

Each power-of-two grid size has separate staging and tail counters, so message
size and launch grid remain runtime scalars and may vary across graph launches.

Multi-block launches (``grid_x > 1``) assume block 0 and blocks ``1..grid_x-1``
co-reside on the GPU (enforced against compute SMs by ``require_min_compute_sms``;
persistent workers run in disjoint Green Contexts) so block 0 can publish
``ready_ptr``.  On timeout, block 0 records the error and sets ``poison_ptr``
before still publishing ``ready_ptr`` so waiting blocks exit cleanly without
hanging.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64
import torch

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compile_plan import attach_programs, planning
from b12x._lib.program_cache import program_cache, register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    atomic_add_relaxed_gpu_u32,
    f32_as_u32,
    fence_sc_gpu,
    fence_sc_sys,
    ld_global_v4_u32,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_v4_u32,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
    st_global_v4_u32,
    st_release_gpu_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
    u32_as_f32,
    unpack_bf16x2,
    unpack_f16x2,
)

PACK_BYTES = 16
# Recommended PTX nanosleep backoff constants for fused collectives that overlap
# RDMA wait with concurrent GPU work (via spin_until_eq_acquire_*_u64).  Plain
# one-shot all-reduce polls with sleep_ns=0 so unoverlapped collectives on
# unified-memory hosts avoid nanosleep wakeup jitter.
HOST_POLL_SLEEP_NS = 128
GPU_WAKE_SLEEP_NS = 64
_DTYPE_PACK_ELEMS = {"float32": 4, "float16": 8, "bfloat16": 8}
_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_PREPARED_LAUNCHERS: dict[tuple[object, ...], object] = {}
register_program_cache(_PREPARED_LAUNCHERS)


class _RoceOneshotLaunch:
    def __init__(
        self,
        dtype_name: str,
        world_size: int,
        rank: int,
        threads: int,
        slots: int,
        flag_stride: int,
        hca_count: int,
    ) -> None:
        """Bind one kernel specialization: dtype, world size, rank, and layout constants."""
        if dtype_name not in _DTYPE_PACK_ELEMS:
            raise ValueError(f"unsupported RoCE one-shot dtype {dtype_name!r}")
        if int(threads) < int(world_size) * int(hca_count):
            raise ValueError(
                "RoCE kernels need threads >= world_size * hca_count "
                f"(one thread per stripe flag), got threads={threads} "
                f"world_size={world_size} hca_count={hca_count}"
            )
        self._dtype_name = dtype_name
        self._pack_elems = _DTYPE_PACK_ELEMS[dtype_name]
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._threads = int(threads)
        self._slots = int(slots)
        self._flag_stride = int(flag_stride)
        self._hca_count = int(hca_count)

    @cute.jit
    def _add_packed_words(
        self,
        a_words,
        b_words,
        out_words: cute.Tensor,
    ) -> None:
        """Add two 16-byte packs in FP32 and round back to ``dtype``."""
        for word in cutlass.range_constexpr(4):
            if cutlass.const_expr(self._dtype_name == "float32"):
                out_words[word] = f32_as_u32(
                    u32_as_f32(a_words[word]) + u32_as_f32(b_words[word])
                )
            elif cutlass.const_expr(self._dtype_name == "float16"):
                a_lo, a_hi = unpack_f16x2(a_words[word])
                b_lo, b_hi = unpack_f16x2(b_words[word])
                out_words[word] = pack_f32x2_to_f16x2(a_lo + b_lo, a_hi + b_hi)
            else:
                a_lo, a_hi = unpack_bf16x2(a_words[word])
                b_lo, b_hi = unpack_bf16x2(b_words[word])
                out_words[word] = pack_f32x2_to_bf16x2(a_lo + b_lo, a_hi + b_hi)

    @cute.jit
    def _load_effective_words(
        self,
        input_base: Int64,
        addend_base: Int64,
        offset: Int64,
        out_words: cute.Tensor,
    ) -> None:
        """Load one 16-byte pack of ``input``, adding ``addend`` in FP32 when present."""
        words = ld_global_v4_u32(input_base + offset)
        if addend_base != Int64(0):
            add_words = ld_global_v4_u32(addend_base + offset)
            self._add_packed_words(words, add_words, out_words)
        else:
            for word in cutlass.range_constexpr(4):
                out_words[word] = words[word]

    @cute.jit
    def _accumulate_words(
        self,
        accumulator: cute.Tensor,
        words,
        initialize: cutlass.Constexpr[bool],
    ) -> None:
        """Add one 16-byte pack of ``dtype`` values to the float32 accumulator."""
        if cutlass.const_expr(self._dtype_name == "float32"):
            for word in cutlass.range_constexpr(4):
                value = u32_as_f32(words[word])
                if cutlass.const_expr(initialize):
                    accumulator[word] = value
                else:
                    accumulator[word] = accumulator[word] + value
        else:
            for word in cutlass.range_constexpr(4):
                if cutlass.const_expr(self._dtype_name == "float16"):
                    lo, hi = unpack_f16x2(words[word])
                else:
                    lo, hi = unpack_bf16x2(words[word])
                lane = word * 2
                if cutlass.const_expr(initialize):
                    accumulator[lane] = lo
                    accumulator[lane + 1] = hi
                else:
                    accumulator[lane] = accumulator[lane] + lo
                    accumulator[lane + 1] = accumulator[lane + 1] + hi

    @cute.jit
    def _store_accumulator(self, address: Int64, accumulator: cute.Tensor) -> None:
        """Convert the accumulator back to ``dtype`` and store one 16-byte pack."""
        packed = cute.make_rmem_tensor((4,), cutlass.Uint32)
        if cutlass.const_expr(self._dtype_name == "float32"):
            for word in cutlass.range_constexpr(4):
                packed[word] = f32_as_u32(accumulator[word])
        else:
            for word in cutlass.range_constexpr(4):
                lane = word * 2
                if cutlass.const_expr(self._dtype_name == "float16"):
                    packed[word] = pack_f32x2_to_f16x2(
                        accumulator[lane], accumulator[lane + 1]
                    )
                else:
                    packed[word] = pack_f32x2_to_bf16x2(
                        accumulator[lane], accumulator[lane + 1]
                    )
        st_global_v4_u32(address, packed[0], packed[1], packed[2], packed[3])

    @cute.jit
    def __call__(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        addend_base: Int64,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        ready_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        """Host entry: launch the all-reduce kernel with runtime scalars."""
        self.kernel(
            input_ptr,
            output_ptr,
            addend_base,
            size_packs,
            nbytes,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_ptr,
            stage_counter_ptr,
            tail_counter_ptr,
            ready_ptr,
            poison_ptr,
            spin_limit,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self._threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        addend_base: Int64,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        ready_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Device kernel: stage, doorbell, wait for peer flags, reduce, advance the epoch."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        input_base = Int64(input_ptr.toint())
        output_base = Int64(output_ptr.toint())
        # Every block reads the epoch before any block can advance it: the
        # advance happens only after all blocks arrived at the tail counter.
        epoch = ld_relaxed_gpu_u64(epoch_ptr)
        seq = epoch + Uint64(1)
        slot = Int64(seq & Uint64(1))
        send_slot = send_base + slot * slot_bytes

        index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
        stride = Int32(gdim) * Int32(self._threads)

        # A recorded timeout poisons the runtime: later launches do nothing so
        # the host sees the failure without waiting another spin limit per op.
        # The device poison word at byte 8 is written by the same waiting
        # threads that write the host error word and only ever goes from 0 to
        # the failed sequence, so a cheap GPU-scope load is enough here.
        poisoned = ld_relaxed_gpu_u64(poison_ptr)
        if poisoned == Uint64(0):
            # 1. stage the input (plus optional fused addend) into the pinned send slot
            stage_index = index
            if addend_base != Int64(0):
                eff_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
                while stage_index < size_packs:
                    offset = Int64(stage_index) * Int64(PACK_BYTES)
                    in_words = ld_global_v4_u32(input_base + offset)
                    add_words = ld_global_v4_u32(addend_base + offset)
                    self._add_packed_words(in_words, add_words, eff_words)
                    st_global_v4_u32(
                        send_slot + offset,
                        eff_words[0],
                        eff_words[1],
                        eff_words[2],
                        eff_words[3],
                    )
                    stage_index += stride
            else:
                while stage_index < size_packs:
                    offset = Int64(stage_index) * Int64(PACK_BYTES)
                    words = ld_global_v4_u32(input_base + offset)
                    st_global_v4_u32(
                        send_slot + offset,
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                    stage_index += stride
            cute.arch.sync_threads()

            # 2. the last block to finish staging rings the proxy doorbell
            if Int32(tidx) == Int32(0):
                last_stager = Int32(gdim) == Int32(1)
                if Int32(gdim) != Int32(1):
                    fence_sc_sys()
                    prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                    last_stager = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                if last_stager:
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(0x0010) + slot * Int64(4), Uint32(nbytes)
                    )
                    # kind[slot] = 0: a one-shot payload (a two-shot op may have used the slot).
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(0x0018) + slot * Int64(4), Uint32(0)
                    )
                    # A single block publishes its staged payload and metadata
                    # together; multiple blocks already fenced before arrival.
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base, seq)

            # 3. block 0 waits for every peer's payload-stripe flags in host memory,
            #    then wakes peer blocks through GPU-resident ready_ptr.
            if Int32(bidx) == Int32(0):
                if Int32(tidx) < Int32(self._world_size * self._hca_count):
                    peer = Int32(tidx) // Int32(self._hca_count)
                    hca = Int32(tidx) - peer * Int32(self._hca_count)
                    if peer != Int32(self._rank):
                        flag_addr = flag_base + (
                            (Int64(peer) * Int64(self._slots) + slot)
                            * Int64(self._hca_count)
                            + Int64(hca)
                        ) * Int64(self._flag_stride)
                        timed_out = spin_until_eq_acquire_sys_u64(
                            flag_addr, seq, spin_limit
                        )
                        if timed_out != Uint32(0):
                            st_relaxed_sys_u32(ctrl_base + Int64(0x0030), Uint32(peer))
                            st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(hca))
                            st_relaxed_sys_u32(ctrl_base + Int64(0x0038), Uint32(0))
                            fence_sc_sys()
                            st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                            st_release_gpu_u64(poison_ptr, seq)
                cute.arch.sync_threads()
                if Int32(gdim) != Int32(1):
                    if Int32(tidx) == Int32(0):
                        # Unconditionally wake waiting blocks; they check poison_ptr
                        # immediately after observing ready_ptr == seq.
                        st_release_gpu_u64(ready_ptr, seq)
            else:
                if Int32(tidx) == Int32(0):
                    spin_until_eq_acquire_gpu_u64(ready_ptr, seq)
                cute.arch.sync_threads()

            # A wait that timed out in block 0 leaves peer slots unreliable:
            # skip the data phase so nothing derived from them is stored.
            failed = ld_relaxed_gpu_u64(poison_ptr)
            if failed == Uint64(0):
                # 4. reduce in fixed rank order so every rank stores identical bits;
                #    keep local reads on GPU-cached input (+ addend) rather than
                #    flushed pinned host send_slot. Each thread owns disjoint packs
                #    and reads before writing output, preserving aliasing safety.
                reduce_index = index
                local_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
                while reduce_index < size_packs:
                    accumulator = cute.make_rmem_tensor(
                        (self._pack_elems,), cutlass.Float32
                    )
                    offset = Int64(reduce_index) * Int64(PACK_BYTES)
                    for source in cutlass.range_constexpr(self._world_size):
                        if cutlass.const_expr(source == self._rank):
                            self._load_effective_words(
                                input_base, addend_base, offset, local_words
                            )
                            self._accumulate_words(
                                accumulator, local_words, source == 0
                            )
                        else:
                            peer_slot = (
                                recv_base
                                + (Int64(source) * Int64(self._slots) + slot)
                                * slot_bytes
                            )
                            words = ld_relaxed_sys_v4_u32(peer_slot + offset)
                            self._accumulate_words(accumulator, words, source == 0)
                    self._store_accumulator(output_base + offset, accumulator)
                    reduce_index += stride

            # 5. the last block to finish reduction publishes the next epoch
            if Int32(gdim) != Int32(1):
                fence_sc_gpu()
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                last_finisher = Int32(gdim) == Int32(1)
                if Int32(gdim) != Int32(1):
                    prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                    last_finisher = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                    if last_finisher:
                        fence_sc_gpu()
                if last_finisher:
                    # Block 0's timeout poison store precedes both ready_ptr release
                    # and its tail arrival (and precedes sync_threads when gdim == 1),
                    # so GPU-local poison_ptr is final here. A failed sequence keeps
                    # the epoch, making every later launch a no-op until the host raises.
                    if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                        st_release_gpu_u64(epoch_ptr, seq)


def _dummy(dtype, alignment: int):
    """A CUDA tensor of ``dtype`` used to trace launcher argument types."""
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)


def _process_key(
    dtype_name: str | torch.dtype,
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
) -> tuple[object, ...]:
    """Cache key of one compiled launcher specialization."""
    if isinstance(dtype_name, torch.dtype):
        try:
            dtype_name = _DTYPE_NAMES[dtype_name]
        except KeyError:
            raise ValueError(
                f"unsupported RoCE one-shot dtype {dtype_name!r}"
            ) from None
    return (
        str(dtype_name),
        int(world_size),
        int(rank),
        int(threads),
        int(slots),
        int(flag_stride),
        int(hca_count),
        int(device_index),
    )


def is_launcher_prepared(*key) -> bool:
    """Return whether this exact process-local launcher is already loaded."""

    return _process_key(*key) in _PREPARED_LAUNCHERS


@program_cache
def get_launcher(
    dtype_name: str | torch.dtype,
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
    device_index: int,
) -> Callable[..., None]:
    """Compile the launcher for ``key`` once and return it."""
    process_key = _process_key(
        dtype_name,
        world_size,
        rank,
        threads,
        slots,
        flag_stride,
        hca_count,
        device_index,
    )
    dtype_str = str(process_key[0])
    del device_index  # retained in the functools and preparation keys only
    launch = _RoceOneshotLaunch(
        dtype_str, world_size, rank, threads, slots, flag_stride, hca_count
    )
    cache_key = process_key[:-1]
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        0,
        1,
        16,
        16,
        16,
        16,
        16,
        4096,
        16,
        16,
        16,
        16,
        16,
        1,
        1,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("comm.roce.oneshot", 10, cache_key),
    )

    def run(
        input_address: int,
        output_address: int,
        size_packs: int,
        nbytes: int,
        recv_base: int,
        flag_base: int,
        send_base: int,
        ctrl_base: int,
        slot_bytes: int,
        epoch_address: int,
        stage_counter_address: int,
        tail_counter_address: int,
        ready_address: int,
        poison_address: int,
        spin_limit: int,
        grid_x: int,
        addend_address: int = 0,
    ) -> None:
        """Launch the compiled kernel with runtime scalar arguments."""
        if int(grid_x) > 1 and int(ready_address) == 0:
            raise ValueError(
                "RoCE oneshot multi-block launch requires a non-zero ready_address"
            )
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(grid_x),
            stream=launch_stream,
            owner="RoCE oneshot",
        )
        raw(
            make_ptr(
                cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            int(addend_address),
            int(size_packs),
            int(nbytes),
            int(recv_base),
            int(flag_base),
            int(send_base),
            int(ctrl_base),
            int(slot_bytes),
            int(epoch_address),
            int(stage_counter_address),
            int(tail_counter_address),
            int(ready_address),
            int(poison_address),
            int(spin_limit),
            int(grid_x),
            launch_stream,
        )

    if not planning():
        _PREPARED_LAUNCHERS[process_key] = raw
    return attach_programs(run, raw)


__all__ = [
    "GPU_WAKE_SLEEP_NS",
    "HOST_POLL_SLEEP_NS",
    "PACK_BYTES",
    "get_launcher",
    "is_launcher_prepared",
]
