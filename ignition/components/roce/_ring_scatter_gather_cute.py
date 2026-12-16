# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from local-inference-lab/flashinfer commit 52fc207a4342840f2422349f9f7cbba14054195e
# with local ABI 15 64-bit sequence and closed-ring addend/2D-gather extensions
# (paired with local-inference-lab/flashinfer#349 and #354;
# flashinfer/experimental/b12x/comm/roce; see NOTICE and helios/licenses/FlashInfer.txt).

"""CuTe DSL kernels for 1-hop dual-direction RoCE closed-ring collectives.

Implements ABI-15 ``run_ring_bidir_op`` GPU kernels for closed rings
(``ring=True, ring_open=False, world_size >= 3``):

* ``ring_rs`` (ctrl kind 7): 1-hop bidirectional reduce-scatter;
* ``ring_ag`` (ctrl kind 8): 1-hop bidirectional shard gather;
* ``ring_rsag`` (ctrl kind 9): 1-hop bidirectional reduce-scatter + all-gather.

Control-record op kinds 5 and 6 are used by the 4-rank 2-step direct-neighbor
ring all-reduce.  Every RDMA write crosses strictly 1 hop to CW and CCW direct
neighbors across all ``n_rail`` HCAs, eliminating 2-hop CPU mailbox relays on
closed rings.  For any message with ``size_packs % (2 * world_size) == 0``,
each rank ``j``'s contiguous shard of ``shard_packs = size_packs // world_size``
packs is split into two equal halves of ``half_shard = shard_packs // 2`` packs:
``dir=0`` (CW) carries the lower half ``[0, half_shard)`` and ``dir=1`` (CCW)
carries the upper half ``[half_shard, shard_packs)``.  The proxy operates on
``pipe_send`` and ``pipe_recv`` using ``ring_dir_shard_bounds`` over the
existing ABI-15 layout while the GPU maps caller shards directly into
contiguous output shards.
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
from b12x._lib.compile_plan import attach_programs
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._cute_intrinsics import (
    atomic_add_relaxed_gpu_u32,
    fence_sc_gpu,
    fence_sc_sys,
    ld_global_v4_u32,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_u64,
    ld_relaxed_sys_v4_u32,
    spin_until_eq_acquire_sys_u64,
    st_global_v4_u32,
    st_release_gpu_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
)
from ._oneshot_cute import _DTYPE_NAMES, PACK_BYTES
from ._twoshot_cute import (
    _CTRL_PIPE_DONE,
    _CTRL_READY_AG,
    _CTRL_READY_RS,
    _CTRL_SLOT_CHUNK_PACKS,
    _CTRL_SLOT_CHUNKS,
    _CTRL_SLOT_KIND,
    _RoceTwoshotLaunch,
)

# Control-record op kinds (see helios/src/execution/roce_proxy/abi.rs ABI 15; 5..6 are KIND_RING2_STEP1/2).
KIND_RING_RS = 7
KIND_RING_AG = 8
KIND_RING_RSAG = 9
OPERATIONS = ("ring_rs", "ring_ag", "ring_rsag")
_PREPARED_LAUNCHERS: set[tuple[object, ...]] = set()


class _RoceRingScatterGatherLaunch(_RoceTwoshotLaunch):
    def __init__(
        self,
        operation: str,
        dtype_name: str,
        world_size: int,
        rank: int,
        threads: int,
        flag_stride: int,
        hca_count: int,
        max_chunks: int,
    ) -> None:
        """Bind one 1-hop closed-ring specialization."""
        if operation not in OPERATIONS:
            raise ValueError(f"unsupported RoCE ring collective {operation!r}")
        if int(world_size) < 3:
            raise ValueError(
                f"RoCE ring collective {operation!r} requires world_size >= 3, got {world_size}"
            )
        super().__init__(
            dtype_name, world_size, rank, threads, flag_stride, hca_count, max_chunks
        )
        self._operation = operation

    @cute.jit
    def _wait_ring_flags(
        self,
        flag_base: Int64,
        row_base: cutlass.Constexpr[int],
        slot_idx: Int32,
        seq: Uint64,
        ctrl_base: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Wait for both CW (dir=0) and CCW (dir=1) stripe flags across all rails."""
        tidx, _, _ = cute.arch.thread_idx()
        if Int32(tidx) < Int32(2 * self._hca_count):
            direction = Int32(tidx) // Int32(self._hca_count)
            hca = Int32(tidx) - direction * Int32(self._hca_count)
            flag_addr = flag_base + (
                (
                    (Int64(row_base) + Int64(direction)) * Int64(self._max_chunks)
                    + Int64(slot_idx)
                )
                * Int64(self._hca_count)
                + Int64(hca)
            ) * Int64(self._flag_stride)
            timed_out = spin_until_eq_acquire_sys_u64(flag_addr, seq, spin_limit)
            if timed_out != Uint32(0):
                ccw_peer = (self._rank + self._world_size - 1) % self._world_size
                cw_peer = (self._rank + 1) % self._world_size
                peer = Int32(ccw_peer) if direction == Int32(0) else Int32(cw_peer)
                st_relaxed_sys_u32(ctrl_base + Int64(0x0030), Uint32(peer))
                st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(hca))
                st_relaxed_sys_u32(ctrl_base + Int64(0x0038), Uint32(0))
                fence_sc_sys()
                st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                st_release_gpu_u64(poison_ptr, seq)

    @cute.jit
    def _gather_dst_offset(
        self,
        flat_index: Int32,
        local_index: Int32,
        shard: Int32,
        col_row_packs: Int32,
    ) -> Int64:
        dst_pack = flat_index
        if col_row_packs > Int32(0):
            row = local_index // col_row_packs
            col = local_index - row * col_row_packs
            dst_pack = (row * Int32(self._world_size) + shard) * col_row_packs + col
        return Int64(dst_pack) * Int64(PACK_BYTES)

    @cute.jit
    def _reduce_two_packs(
        self,
        input_base: Int64,
        addend_base: Int64,
        in_offset: Int64,
        remote_addr: Int64,
        dst_addr: Int64,
    ) -> None:
        """Accumulate local (+ optional fused addend) + remote 16-byte packs in FP32 and store."""
        w_loc = cute.make_rmem_tensor((4,), cutlass.Uint32)
        self._load_effective_words(input_base, addend_base, in_offset, w_loc)
        w_rem = ld_relaxed_sys_v4_u32(remote_addr)
        acc = cute.make_rmem_tensor((self._pack_elems,), cutlass.Float32)
        self._accumulate_words(acc, w_loc, True)
        self._accumulate_words(acc, w_rem, False)
        self._store_accumulator(dst_addr, acc)

    @cute.jit
    def _reduce_two_packs_dual_dst(
        self,
        input_base: Int64,
        addend_base: Int64,
        in_offset: Int64,
        remote_addr: Int64,
        dst_addr_a: Int64,
        dst_addr_b: Int64,
    ) -> None:
        """Accumulate local (+ optional fused addend) + remote 16-byte packs in FP32 and store to both."""
        w_loc = cute.make_rmem_tensor((4,), cutlass.Uint32)
        self._load_effective_words(input_base, addend_base, in_offset, w_loc)
        w_rem = ld_relaxed_sys_v4_u32(remote_addr)
        acc = cute.make_rmem_tensor((self._pack_elems,), cutlass.Float32)
        self._accumulate_words(acc, w_loc, True)
        self._accumulate_words(acc, w_rem, False)
        self._store_accumulator(dst_addr_a, acc)
        self._store_accumulator(dst_addr_b, acc)

    @cute.jit
    def __call__(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        size_packs: Int32,
        nbytes: Int32,
        chunk_packs: Int32,
        chunks: Int32,
        send_base: Int64,
        recv_base: Int64,
        flag_base: Int64,
        shard_cap: Int64,
        ctrl_base: Int64,
        epoch_ptr: Int64,
        counter_base: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
        col_row_packs: Int32,
        addend_base: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        """Host entry: launch the 1-hop closed-ring collective kernel."""
        self.kernel(
            input_ptr,
            output_ptr,
            size_packs,
            nbytes,
            chunk_packs,
            chunks,
            send_base,
            recv_base,
            flag_base,
            shard_cap,
            ctrl_base,
            epoch_ptr,
            counter_base,
            poison_ptr,
            spin_limit,
            col_row_packs,
            addend_base,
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
        size_packs: Int32,
        nbytes: Int32,
        chunk_packs: Int32,
        chunks: Int32,
        send_base: Int64,
        recv_base: Int64,
        flag_base: Int64,
        shard_cap: Int64,
        ctrl_base: Int64,
        epoch_ptr: Int64,
        counter_base: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
        col_row_packs: Int32,
        addend_base: Int64,
    ) -> None:
        """Device kernel for 1-hop dual-direction closed-ring RS, AG, or RS+AG."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        input_base = Int64(input_ptr.toint())
        output_base = Int64(output_ptr.toint())
        epoch = ld_relaxed_gpu_u64(epoch_ptr)
        seq = epoch + Uint64(1)
        slot = Int64(seq & Uint64(1))
        index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
        stride = Int32(gdim) * Int32(self._threads)
        stage_counters = counter_base
        reduce_counters = counter_base + Int64(4 * self._max_chunks)
        tail_counter = counter_base + Int64(8 * self._max_chunks)

        half_p = size_packs // Int32(2)
        half_shard = half_p // Int32(self._world_size)
        shard_packs = half_shard * Int32(2)
        half_cap = shard_cap // Int64(2)
        half_p_bytes = Int64(half_p) * Int64(PACK_BYTES)
        half_shard_bytes = Int64(half_shard) * Int64(PACK_BYTES)
        shard_bytes = Int64(shard_packs) * Int64(PACK_BYTES)
        own_full_packs = Int32(self._rank) * shard_packs
        own_full_off = Int64(self._rank) * shard_bytes
        own_send_0 = send_base + Int64(self._rank) * half_shard_bytes
        own_send_1 = send_base + half_p_bytes + Int64(self._rank) * half_shard_bytes

        poisoned = ld_relaxed_gpu_u64(poison_ptr)
        if poisoned == Uint64(0):
            # 1. Doorbell: record op kind, byte count, and ring chunk geometry.
            if Int32(bidx) == Int32(0):
                if Int32(tidx) == Int32(0):
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(0x0010) + slot * Int64(4), Uint32(nbytes)
                    )
                    if cutlass.const_expr(self._operation == "ring_rs"):
                        kind_val = KIND_RING_RS
                    elif cutlass.const_expr(self._operation == "ring_ag"):
                        kind_val = KIND_RING_AG
                    else:
                        kind_val = KIND_RING_RSAG
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(_CTRL_SLOT_KIND) + slot * Int64(4),
                        Uint32(kind_val),
                    )
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(_CTRL_SLOT_CHUNK_PACKS) + slot * Int64(4),
                        Uint32(chunk_packs),
                    )
                    st_relaxed_sys_u32(
                        ctrl_base + Int64(_CTRL_SLOT_CHUNKS) + slot * Int64(4),
                        Uint32(chunks),
                    )
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base, seq)

            # 2. Reduce-scatter phase (ring_rs and ring_rsag).
            if cutlass.const_expr(
                self._operation == "ring_rs" or self._operation == "ring_rsag"
            ):
                # Step 0: stage initial CW and CCW shards (+ optional fused addend) into pipe_send.
                cw_sh0 = (self._rank - 1 + 2 * self._world_size) % self._world_size
                ccw_sh0 = (self._rank + 1) % self._world_size
                in0_off_base = Int64(cw_sh0) * shard_bytes
                in1_off_base = Int64(ccw_sh0) * shard_bytes + half_shard_bytes
                send0_base = send_base + Int64(cw_sh0) * half_shard_bytes
                send1_base = (
                    send_base + half_p_bytes + Int64(ccw_sh0) * half_shard_bytes
                )
                eff_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
                for chunk in cutlass.range(chunks, unroll=1):
                    lo = chunk * chunk_packs
                    hi = cutlass.min(half_shard, lo + chunk_packs)
                    p = lo + index
                    while p < hi:
                        off = Int64(p) * Int64(PACK_BYTES)
                        self._load_effective_words(
                            input_base, addend_base, in0_off_base + off, eff_words
                        )
                        st_global_v4_u32(
                            send0_base + off,
                            eff_words[0],
                            eff_words[1],
                            eff_words[2],
                            eff_words[3],
                        )
                        self._load_effective_words(
                            input_base, addend_base, in1_off_base + off, eff_words
                        )
                        st_global_v4_u32(
                            send1_base + off,
                            eff_words[0],
                            eff_words[1],
                            eff_words[2],
                            eff_words[3],
                        )
                        p += stride
                    cute.arch.sync_threads()
                    self._arrive(
                        stage_counters + Int64(4) * Int64(chunk),
                        ctrl_base + Int64(_CTRL_READY_RS) + Int64(8) * Int64(chunk),
                        seq,
                        Int32(gdim),
                        ctrl_base,
                    )

                # Intermediate RS steps s = 1 .. W - 2: wait previous hop, accumulate, forward.
                for step in cutlass.range_constexpr(1, self._world_size - 1):
                    cw_sh = (
                        self._rank - 1 - step + 2 * self._world_size
                    ) % self._world_size
                    ccw_sh = (self._rank + 1 + step) % self._world_size
                    in0_off_s = Int64(cw_sh) * shard_bytes
                    in1_off_s = Int64(ccw_sh) * shard_bytes + half_shard_bytes
                    send0_s = send_base + Int64(cw_sh) * half_shard_bytes
                    send1_s = (
                        send_base + half_p_bytes + Int64(ccw_sh) * half_shard_bytes
                    )
                    recv0_s = recv_base + Int64(step - 1) * half_cap
                    recv1_s = (
                        recv_base
                        + Int64((self._world_size - 1) + (step - 1)) * half_cap
                    )
                    for chunk in cutlass.range(chunks, unroll=1):
                        prev_word = Int32(step - 1) * chunks + chunk
                        if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                            self._wait_ring_flags(
                                flag_base,
                                0,
                                prev_word,
                                seq,
                                ctrl_base,
                                poison_ptr,
                                spin_limit,
                            )
                        cute.arch.sync_threads()
                        if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                            lo = chunk * chunk_packs
                            hi = cutlass.min(half_shard, lo + chunk_packs)
                            p = lo + index
                            while p < hi:
                                off = Int64(p) * Int64(PACK_BYTES)
                                self._reduce_two_packs(
                                    input_base,
                                    addend_base,
                                    in0_off_s + off,
                                    recv0_s + off,
                                    send0_s + off,
                                )
                                self._reduce_two_packs(
                                    input_base,
                                    addend_base,
                                    in1_off_s + off,
                                    recv1_s + off,
                                    send1_s + off,
                                )
                                p += stride
                        cute.arch.sync_threads()
                        cur_word = Int32(step) * chunks + chunk
                        self._arrive(
                            stage_counters + Int64(4) * Int64(cur_word),
                            ctrl_base
                            + Int64(_CTRL_READY_RS)
                            + Int64(8) * Int64(cur_word),
                            seq,
                            Int32(gdim),
                            ctrl_base,
                        )

                # Final RS step (own shard R): wait step W - 2 and store final sum.
                final_recv0 = recv_base + Int64(self._world_size - 2) * half_cap
                final_recv1 = recv_base + Int64(2 * self._world_size - 3) * half_cap
                own_in0_off = own_full_off
                own_in1_off = own_full_off + half_shard_bytes
                for chunk in cutlass.range(chunks, unroll=1):
                    last_word = Int32(self._world_size - 2) * chunks + chunk
                    if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                        self._wait_ring_flags(
                            flag_base,
                            0,
                            last_word,
                            seq,
                            ctrl_base,
                            poison_ptr,
                            spin_limit,
                        )
                    cute.arch.sync_threads()
                    if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                        lo = chunk * chunk_packs
                        hi = cutlass.min(half_shard, lo + chunk_packs)
                        p = lo + index
                        while p < hi:
                            off = Int64(p) * Int64(PACK_BYTES)
                            if cutlass.const_expr(self._operation == "ring_rs"):
                                self._reduce_two_packs(
                                    input_base,
                                    addend_base,
                                    own_in0_off + off,
                                    final_recv0 + off,
                                    output_base + off,
                                )
                                self._reduce_two_packs(
                                    input_base,
                                    addend_base,
                                    own_in1_off + off,
                                    final_recv1 + off,
                                    output_base + half_shard_bytes + off,
                                )
                            else:
                                # ring_rsag serves flat all-reduce only (host callers reject
                                # col_row_packs > 0 outside gather_shards).
                                self._reduce_two_packs_dual_dst(
                                    input_base,
                                    addend_base,
                                    own_in0_off + off,
                                    final_recv0 + off,
                                    output_base + own_full_off + off,
                                    own_send_0 + off,
                                )
                                self._reduce_two_packs_dual_dst(
                                    input_base,
                                    addend_base,
                                    own_in1_off + off,
                                    final_recv1 + off,
                                    output_base + own_full_off + half_shard_bytes + off,
                                    own_send_1 + off,
                                )
                            p += stride
                    cute.arch.sync_threads()
                    if cutlass.const_expr(self._operation == "ring_rsag"):
                        self._arrive(
                            reduce_counters + Int64(4) * Int64(chunk),
                            ctrl_base + Int64(_CTRL_READY_AG) + Int64(8) * Int64(chunk),
                            seq,
                            Int32(gdim),
                            ctrl_base,
                        )

            # 3. Standalone AG staging (ring_ag only).
            if cutlass.const_expr(self._operation == "ring_ag"):
                for chunk in cutlass.range(chunks, unroll=1):
                    lo = chunk * chunk_packs
                    hi = cutlass.min(half_shard, lo + chunk_packs)
                    p = lo + index
                    while p < hi:
                        off = Int64(p) * Int64(PACK_BYTES)
                        w0 = ld_global_v4_u32(input_base + off)
                        st_global_v4_u32(own_send_0 + off, w0[0], w0[1], w0[2], w0[3])
                        dst0 = self._gather_dst_offset(
                            own_full_packs + p, p, Int32(self._rank), col_row_packs
                        )
                        st_global_v4_u32(
                            output_base + dst0,
                            w0[0],
                            w0[1],
                            w0[2],
                            w0[3],
                        )
                        w1 = ld_global_v4_u32(input_base + half_shard_bytes + off)
                        st_global_v4_u32(own_send_1 + off, w1[0], w1[1], w1[2], w1[3])
                        dst1 = self._gather_dst_offset(
                            own_full_packs + half_shard + p,
                            half_shard + p,
                            Int32(self._rank),
                            col_row_packs,
                        )
                        st_global_v4_u32(
                            output_base + dst1,
                            w1[0],
                            w1[1],
                            w1[2],
                            w1[3],
                        )
                        p += stride
                    cute.arch.sync_threads()
                    self._arrive(
                        reduce_counters + Int64(4) * Int64(chunk),
                        ctrl_base + Int64(_CTRL_READY_AG) + Int64(8) * Int64(chunk),
                        seq,
                        Int32(gdim),
                        ctrl_base,
                    )

            # 4. All-gather receive phase (ring_ag and ring_rsag).
            if cutlass.const_expr(
                self._operation == "ring_ag" or self._operation == "ring_rsag"
            ):
                for step in cutlass.range_constexpr(self._world_size - 1):
                    sh0 = (
                        self._rank - 1 - step + 2 * self._world_size
                    ) % self._world_size
                    sh1 = (self._rank + 1 + step) % self._world_size
                    ag_recv0 = (
                        recv_base + Int64(2 * (self._world_size - 1) + step) * half_cap
                    )
                    ag_recv1 = (
                        recv_base + Int64(3 * (self._world_size - 1) + step) * half_cap
                    )
                    sh0_base_packs = Int32(sh0) * shard_packs
                    sh1_base_packs = Int32(sh1) * shard_packs
                    for chunk in cutlass.range(chunks, unroll=1):
                        slot_idx = Int32(step) * chunks + chunk
                        if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                            self._wait_ring_flags(
                                flag_base,
                                self._world_size,
                                slot_idx,
                                seq,
                                ctrl_base,
                                poison_ptr,
                                spin_limit,
                            )
                        cute.arch.sync_threads()
                        if ld_relaxed_gpu_u64(poison_ptr) == Uint64(0):
                            lo = chunk * chunk_packs
                            hi = cutlass.min(half_shard, lo + chunk_packs)
                            p = lo + index
                            while p < hi:
                                off = Int64(p) * Int64(PACK_BYTES)
                                w0 = ld_relaxed_sys_v4_u32(ag_recv0 + off)
                                dst0 = self._gather_dst_offset(
                                    sh0_base_packs + p, p, Int32(sh0), col_row_packs
                                )
                                st_global_v4_u32(
                                    output_base + dst0, w0[0], w0[1], w0[2], w0[3]
                                )
                                w1 = ld_relaxed_sys_v4_u32(ag_recv1 + off)
                                dst1 = self._gather_dst_offset(
                                    sh1_base_packs + half_shard + p,
                                    half_shard + p,
                                    Int32(sh1),
                                    col_row_packs,
                                )
                                st_global_v4_u32(
                                    output_base + dst1, w1[0], w1[1], w1[2], w1[3]
                                )
                                p += stride
                        cute.arch.sync_threads()

        # 5. Tail: last block waits for proxy pipe release, then advances epoch.
        fence_sc_gpu()
        cute.arch.sync_threads()
        if Int32(tidx) == Int32(0):
            prior = atomic_add_relaxed_gpu_u32(tail_counter, Uint32(1))
            if (prior + Uint32(1)) % Uint32(gdim) == Uint32(0):
                fence_sc_gpu()
                if ld_relaxed_sys_u64(ctrl_base + Int64(0x0008)) == Uint64(0):
                    released = spin_until_eq_acquire_sys_u64(
                        ctrl_base + Int64(_CTRL_PIPE_DONE), seq, spin_limit
                    )
                    if released != Uint32(0):
                        st_relaxed_sys_u32(
                            ctrl_base + Int64(0x0030), Uint32(self._rank)
                        )
                        st_relaxed_sys_u32(ctrl_base + Int64(0x0034), Uint32(0))
                        st_relaxed_sys_u32(ctrl_base + Int64(0x0038), Uint32(0))
                        fence_sc_sys()
                        st_relaxed_sys_u64(ctrl_base + Int64(0x0008), seq)
                        st_release_gpu_u64(poison_ptr, seq)
                    else:
                        st_release_gpu_u64(epoch_ptr, seq)


def _dummy(dtype, alignment: int):
    """A CUDA pointer of ``dtype`` used to trace launcher argument types."""
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)


def _process_key(*key) -> tuple[object, ...]:
    return tuple(key)


def is_launcher_prepared(*key) -> bool:
    """Return whether this exact process-local launcher is already loaded."""
    return _process_key(*key) in _PREPARED_LAUNCHERS


@program_cache
def get_launcher(
    operation: str,
    dtype_name: str | torch.dtype,
    world_size: int,
    rank: int,
    threads: int,
    flag_stride: int,
    hca_count: int,
    max_chunks: int,
    device_index: int,
) -> Callable[..., None]:
    """Compile the 1-hop closed-ring collective launcher once and return it."""
    if isinstance(dtype_name, torch.dtype):
        try:
            dtype_name = _DTYPE_NAMES[dtype_name]
        except KeyError:
            raise ValueError(
                f"unsupported RoCE ring collective dtype {dtype_name!r}"
            ) from None
    process_key = _process_key(
        str(operation),
        str(dtype_name),
        int(world_size),
        int(rank),
        int(threads),
        int(flag_stride),
        int(hca_count),
        int(max_chunks),
        int(device_index),
    )
    launch = _RoceRingScatterGatherLaunch(
        operation,
        dtype_name,
        world_size,
        rank,
        threads,
        flag_stride,
        hca_count,
        max_chunks,
    )
    cache_key = process_key[:-1]
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint32, 16),
        _dummy(cutlass.Uint32, 16),
        8,
        128,
        1,
        1,
        16,
        16,
        16,
        4096,
        16,
        16,
        16,
        16,
        1,
        0,
        0,
        4,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.roce.ring_scatter_gather", 4, cache_key
        ),
    )

    def run(
        input_address: int,
        output_address: int,
        size_packs: int,
        nbytes: int,
        chunk_packs: int,
        chunks: int,
        send_base: int,
        recv_base: int,
        flag_base: int,
        shard_cap: int,
        ctrl_base: int,
        epoch_address: int,
        counter_base: int,
        poison_address: int,
        spin_limit: int,
        grid_x: int,
        col_row_packs: int = 0,
        addend_address: int = 0,
    ) -> None:
        """Launch the compiled 1-hop ring kernel with runtime scalar arguments."""
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(grid_x),
            stream=launch_stream,
            owner="RoCE ring_scatter_gather",
        )
        raw(
            make_ptr(
                cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16
            ),
            int(size_packs),
            int(nbytes),
            int(chunk_packs),
            int(chunks),
            int(send_base),
            int(recv_base),
            int(flag_base),
            int(shard_cap),
            int(ctrl_base),
            int(epoch_address),
            int(counter_base),
            int(poison_address),
            int(spin_limit),
            int(col_row_packs),
            int(addend_address),
            int(grid_x),
            launch_stream,
        )

    _PREPARED_LAUNCHERS.add(process_key)
    return attach_programs(run, raw)


__all__ = [
    "KIND_RING_AG",
    "KIND_RING_RS",
    "KIND_RING_RSAG",
    "OPERATIONS",
    "get_launcher",
    "is_launcher_prepared",
]
