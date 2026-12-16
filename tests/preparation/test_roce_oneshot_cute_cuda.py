# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA correctness, poison, aliasing, and codegen tests for RoCE one-shot CuTe kernels."""

from __future__ import annotations

import os
import threading
import time

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64
import pytest
import torch

from ignition.components.roce._cute_intrinsics import (
    spin_until_eq_acquire_gpu_u64,
    spin_until_eq_acquire_sys_u64,
    st_release_gpu_u64,
)
from ignition.components.roce._oneshot_cute import (
    GPU_WAKE_SLEEP_NS,
    HOST_POLL_SLEEP_NS,
    PACK_BYTES,
    get_launcher,
)
from ignition.components.roce._proxy import Layout
from ignition.components.roce.roce_oneshot import DEFAULT_BLOCKS, DEFAULT_THREADS, _grid_blocks


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)


def _host_to_device_ptr(host_ptr: int) -> int:
    from cuda.bindings import runtime as cudart

    err, dev_ptr = cudart.cudaHostGetDevicePointer(host_ptr, 0)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaHostGetDevicePointer failed: {err}")
    return int(dev_ptr)


class _SimulatedRoceRegion:
    """Pinned host ABI-15 RoCE region + device counters for single-GPU kernel tests."""

    def __init__(
        self,
        *,
        world_size: int = 4,
        hca_count: int = 2,
        slot_bytes: int = 256 * 1024,
        max_blocks: int = DEFAULT_BLOCKS,
        device: torch.device | str = "cuda:0",
    ) -> None:
        self.world_size = int(world_size)
        self.hca_count = int(hca_count)
        self.slot_bytes = int(slot_bytes)
        self.max_blocks = int(max_blocks)
        self.device = torch.device(device)
        self.layout = Layout(self.world_size, self.slot_bytes, 0, 0)
        self.region = torch.zeros(
            self.layout.total_bytes, dtype=torch.uint8, pin_memory=True
        )
        host_ptr = self.region.data_ptr()
        dev_ptr = _host_to_device_ptr(host_ptr)
        self.recv_base = dev_ptr + self.layout.recv_off
        self.flag_base = dev_ptr + self.layout.flag_off
        self.send_base = dev_ptr + self.layout.send_off
        self.ctrl_base = dev_ptr + self.layout.ctrl_off

        self.counter_classes = self.max_blocks.bit_length()
        self.counters = torch.zeros(
            32 + 4 * 3 * self.counter_classes,
            dtype=torch.uint8,
            device=self.device,
        )
        self.counters_u64 = self.counters[:32].view(torch.uint64)
        self.epoch_address = self.counters.data_ptr()
        self.poison_address = self.epoch_address + 8
        self.ready_address = self.epoch_address + 16

        ctrl_off = self.layout.ctrl_off
        self.ctrl_u64 = self.region[ctrl_off : ctrl_off + 16].view(torch.uint64).numpy()
        self.ctrl_u32 = self.region[ctrl_off : ctrl_off + 64].view(torch.uint32).numpy()

    def counter_addresses(self, grid_blocks: int) -> tuple[int, int]:
        cls = int(grid_blocks).bit_length() - 1
        stage = self.epoch_address + 32 + 4 * cls
        tail = self.epoch_address + 32 + 4 * (self.counter_classes + cls)
        return stage, tail

    def send_slice(self, slot: int, nbytes: int) -> torch.Tensor:
        start = self.layout.send_off + slot * self.slot_bytes
        return self.region[start : start + nbytes]

    def write_peer_payload(self, peer: int, slot: int, payload_cpu: torch.Tensor) -> None:
        raw = payload_cpu.contiguous().view(torch.uint8).reshape(-1)
        start = (
            self.layout.recv_off
            + (peer * self.layout.slots + slot) * self.slot_bytes
        )
        self.region[start : start + raw.numel()].copy_(raw)

    def write_peer_flag(self, peer: int, slot: int, hca: int, seq: int) -> None:
        off = (
            self.layout.flag_off
            + ((peer * self.layout.slots + slot) * self.hca_count + hca)
            * self.layout.flag_stride
        )
        self.region[off : off + 8].view(torch.uint64).numpy()[0] = seq


def _reference_reduce(
    rank_payloads: list[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    acc = rank_payloads[0].to(torch.float32)
    for tensor in rank_payloads[1:]:
        acc = acc + tensor.to(torch.float32)
    return acc.to(dtype)


def _reference_effective(
    inp: torch.Tensor, addend: torch.Tensor | None
) -> torch.Tensor:
    if addend is None:
        return inp
    return (inp.to(torch.float32) + addend.to(torch.float32)).to(inp.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_addend", [False, True])
def test_oneshot_grid1_and_multiblock_bit_exact_with_live_host_responder(
    dtype: torch.dtype,
    with_addend: bool,
):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 1
    hca_count = 2
    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=256 * 1024,
        max_blocks=DEFAULT_BLOCKS,
        device=device,
    )
    launcher = get_launcher(
        dtype,
        world_size,
        rank,
        DEFAULT_THREADS,
        region.layout.slots,
        region.layout.flag_stride,
        hca_count,
        0,
    )

    # Sequence mixes grid=1 (16 B, 10 KiB, 16 KiB) and grid>1 (40 KiB, 80 KiB, 200 KiB),
    # alternating ABI-15 double-buffer slots across consecutive epochs.
    cases = [
        (16, 1),
        (10 * 1024, 1),
        (16 * 1024, 1),
        (40 * 1024, 4),
        (80 * 1024, 8),
        (200 * 1024, 8),
        (10 * 1024, 1),
    ]
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    gen = torch.Generator(device="cpu").manual_seed(12345)

    for seq, (nbytes, expected_grid) in enumerate(cases, start=1):
        slot = seq & 1
        numel = nbytes // elem_bytes
        grid_blocks = _grid_blocks(nbytes // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS)
        assert grid_blocks == expected_grid

        raw_inputs = [
            torch.randn(numel, generator=gen, dtype=torch.float32).to(dtype)
            for _ in range(world_size)
        ]
        addend_cpu = (
            torch.randn(numel, generator=gen, dtype=torch.float32).to(dtype)
            if with_addend
            else None
        )
        effective = [
            _reference_effective(raw_inputs[r], addend_cpu if r == rank else None)
            for r in range(world_size)
        ]
        expected_out = _reference_reduce(effective, dtype)

        inp_gpu = raw_inputs[rank].to(device)
        addend_gpu = addend_cpu.to(device) if addend_cpu is not None else None
        out_gpu = torch.empty_like(inp_gpu)
        stage_counter, tail_counter = region.counter_addresses(grid_blocks)

        responder_errors: list[Exception] = []

        def _host_proxy(
            expected_seq=seq,
            expected_slot=slot,
            expected_nbytes=nbytes,
            expected_staged=effective[rank].view(torch.uint8).reshape(-1),
            peers=effective,
        ) -> None:
            try:
                deadline = time.monotonic() + 10.0
                while int(region.ctrl_u64[0]) != expected_seq:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"doorbell ctrl[0] did not reach {expected_seq}"
                        )
                    time.sleep(0.0001)
                got_nbytes = int(region.ctrl_u32[4 + expected_slot])
                got_kind = int(region.ctrl_u32[6 + expected_slot])
                assert got_nbytes == expected_nbytes
                assert got_kind == 0
                staged = region.send_slice(expected_slot, expected_nbytes).clone()
                assert torch.equal(staged, expected_staged)
                for peer in range(world_size):
                    if peer == rank:
                        continue
                    region.write_peer_payload(peer, expected_slot, peers[peer])
                # Slight delay ensures GPU wait threads exercise multi-poll flag waiting.
                time.sleep(0.0002)
                for peer in range(world_size):
                    if peer == rank:
                        continue
                    for hca in range(hca_count):
                        region.write_peer_flag(peer, expected_slot, hca, expected_seq)
            except Exception as exc:  # noqa: BLE001
                responder_errors.append(exc)

        thread = threading.Thread(target=_host_proxy, daemon=True)
        thread.start()
        launcher(
            inp_gpu.data_ptr(),
            out_gpu.data_ptr(),
            nbytes // PACK_BYTES,
            nbytes,
            region.recv_base,
            region.flag_base,
            region.send_base,
            region.ctrl_base,
            region.slot_bytes,
            region.epoch_address,
            stage_counter,
            tail_counter,
            region.ready_address,
            region.poison_address,
            20_000_000,
            grid_blocks,
            addend_address=0 if addend_gpu is None else addend_gpu.data_ptr(),
        )
        torch.cuda.synchronize(device)
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert not responder_errors, f"host responder failed: {responder_errors!r}"
        assert int(region.counters_u64[0].item()) == seq
        assert int(region.counters_u64[1].item()) == 0
        if grid_blocks > 1:
            assert int(region.counters_u64[2].item()) == seq
        assert torch.equal(
            out_gpu.cpu().view(torch.uint8),
            expected_out.view(torch.uint8),
        )


@pytest.mark.parametrize("nbytes,expected_grid", [(10 * 1024, 1), (40 * 1024, 4), (200 * 1024, 8)])
@pytest.mark.parametrize("with_addend", [False, True])
def test_oneshot_cross_rank_bit_identical_and_aliasing_safety(
    nbytes: int,
    expected_grid: int,
    with_addend: bool,
):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    hca_count = 2
    dtype = torch.bfloat16
    numel = nbytes // 2
    grid_blocks = _grid_blocks(nbytes // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS)
    assert grid_blocks == expected_grid

    gen = torch.Generator(device="cpu").manual_seed(777)
    inputs = [
        torch.randn(numel, generator=gen, dtype=torch.float32).to(dtype)
        for _ in range(world_size)
    ]
    addends = [
        torch.randn(numel, generator=gen, dtype=torch.float32).to(dtype)
        if with_addend
        else None
        for _ in range(world_size)
    ]
    effective = [_reference_effective(inputs[r], addends[r]) for r in range(world_size)]
    expected_bytes = _reference_reduce(effective, dtype).view(torch.uint8)

    rank_outputs = []
    for rank in range(world_size):
        region = _SimulatedRoceRegion(
            world_size=world_size, hca_count=hca_count, device=device
        )
        launcher = get_launcher(
            dtype,
            world_size,
            rank,
            DEFAULT_THREADS,
            region.layout.slots,
            region.layout.flag_stride,
            hca_count,
            0,
        )
        stage_counter, tail_counter = region.counter_addresses(grid_blocks)
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, 1, effective[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, 1, hca, 1)

        # In-place aliasing: output aliases input (and separately output aliases addend).
        inp_gpu = inputs[rank].to(device)
        addend_gpu = addends[rank].to(device) if addends[rank] is not None else None
        out_gpu = inp_gpu  # alias input
        launcher(
            inp_gpu.data_ptr(),
            out_gpu.data_ptr(),
            nbytes // PACK_BYTES,
            nbytes,
            region.recv_base,
            region.flag_base,
            region.send_base,
            region.ctrl_base,
            region.slot_bytes,
            region.epoch_address,
            stage_counter,
            tail_counter,
            region.ready_address,
            region.poison_address,
            100_000,
            grid_blocks,
            addend_address=0 if addend_gpu is None else addend_gpu.data_ptr(),
        )
        torch.cuda.synchronize(device)
        got = out_gpu.cpu().view(torch.uint8)
        assert torch.equal(got, expected_bytes)
        rank_outputs.append(got)

        if with_addend:
            # Also verify output aliasing addend on slot 0 (seq=2).
            for peer in range(world_size):
                if peer == rank:
                    continue
                region.write_peer_payload(peer, 0, effective[peer])
                for hca in range(hca_count):
                    region.write_peer_flag(peer, 0, hca, 2)
            inp2_gpu = inputs[rank].to(device)
            addend2_gpu = addends[rank].to(device)
            launcher(
                inp2_gpu.data_ptr(),
                addend2_gpu.data_ptr(),
                nbytes // PACK_BYTES,
                nbytes,
                region.recv_base,
                region.flag_base,
                region.send_base,
                region.ctrl_base,
                region.slot_bytes,
                region.epoch_address,
                stage_counter,
                tail_counter,
                region.ready_address,
                region.poison_address,
                100_000,
                grid_blocks,
                addend_address=addend2_gpu.data_ptr(),
            )
            torch.cuda.synchronize(device)
            assert torch.equal(addend2_gpu.cpu().view(torch.uint8), expected_bytes)

    for other in rank_outputs[1:]:
        assert torch.equal(rank_outputs[0], other)


@pytest.mark.parametrize("nbytes,expected_grid", [(10 * 1024, 1), (40 * 1024, 4), (200 * 1024, 8)])
def test_oneshot_timeout_and_poison_propagation(nbytes: int, expected_grid: int):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 0
    hca_count = 2
    missing_peer = 2
    missing_hca = 1
    dtype = torch.bfloat16
    grid_blocks = _grid_blocks(nbytes // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS)
    assert grid_blocks == expected_grid

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, device=device
    )
    launcher = get_launcher(
        dtype,
        world_size,
        rank,
        DEFAULT_THREADS,
        region.layout.slots,
        region.layout.flag_stride,
        hca_count,
        0,
    )
    stage_counter, tail_counter = region.counter_addresses(grid_blocks)

    # Populate all peer flags except (missing_peer, missing_hca).
    for peer in range(world_size):
        if peer == rank:
            continue
        for hca in range(hca_count):
            if peer == missing_peer and hca == missing_hca:
                continue
            region.write_peer_flag(peer, 1, hca, 1)

    inp_gpu = torch.ones((nbytes // 2,), dtype=dtype, device=device)
    out_gpu = torch.full((nbytes // 2,), 7.0, dtype=dtype, device=device)
    sentinel = out_gpu.clone()

    launcher(
        inp_gpu.data_ptr(),
        out_gpu.data_ptr(),
        nbytes // PACK_BYTES,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        64,  # tiny spin_limit triggers deterministic timeout
        grid_blocks,
    )
    torch.cuda.synchronize(device)

    assert int(region.ctrl_u64[1]) == 1
    assert int(region.ctrl_u32[12]) == missing_peer
    assert int(region.ctrl_u32[13]) == missing_hca
    assert int(region.ctrl_u32[14]) == 0
    assert int(region.counters_u64[0].item()) == 0  # epoch must not advance
    assert int(region.counters_u64[1].item()) == 1  # GPU-local poison set
    if grid_blocks > 1:
        assert int(region.counters_u64[2].item()) == 1  # peer blocks were woken
    assert torch.equal(out_gpu, sentinel)

    # Subsequent launch on a poisoned runtime must exit immediately as a no-op.
    region.ctrl_u64[0] = 0
    t0 = time.monotonic()
    launcher(
        inp_gpu.data_ptr(),
        out_gpu.data_ptr(),
        nbytes // PACK_BYTES,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        20_000_000,
        grid_blocks,
    )
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert int(region.ctrl_u64[0]) == 0  # did not ring doorbell again
    assert int(region.counters_u64[0].item()) == 0
    assert torch.equal(out_gpu, sentinel)


def test_oneshot_multiblock_rejects_zero_ready_address():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    launcher = get_launcher(torch.bfloat16, 4, 0, DEFAULT_THREADS, 2, 128, 2, 0)
    with pytest.raises(ValueError, match="ready_address"):
        launcher(
            16,
            16,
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
            0,
            16,
            16,
            4,
        )


def test_oneshot_compile_planning_and_worker_preparation_roundtrip():
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        evict_planning_artifacts,
        load_programs,
        plan_compilations,
        program_keys,
    )
    from b12x._lib.compile_pool import CompileJob, describe_compilation
    from b12x._lib.program_cache import evict_unretained
    from ignition.components.roce._oneshot_cute import is_launcher_prepared

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Use a distinct specialization (world_size=2, rank=1) to isolate planning state.
    key = (torch.bfloat16, 2, 1, DEFAULT_THREADS, 2, 128, 1, 0)
    evict_unretained(frozenset())
    assert not is_launcher_prepared(*key)

    job = CompileJob.create(
        "ignition.components.roce._oneshot_cute:get_launcher",
        "bfloat16",
        2,
        1,
        DEFAULT_THREADS,
        2,
        128,
        1,
        CompileJob.DEVICE_ORDINAL,
    )
    plan = describe_compilation(job)
    assert len(plan.programs) == 1
    assert plan.programs[0].dialect == "cute"
    assert plan.programs[0].name == "comm.roce.oneshot"
    # Compile planning must return a deferred carrier without marking the launcher prepared.
    assert not is_launcher_prepared(*key)

    with plan_compilations():
        planned_runner = get_launcher(*key)
    assert isinstance(planned_runner.__b12x_dependencies__[0], DeferredCuTeKernel)
    assert program_keys(planned_runner) == plan.programs
    assert not is_launcher_prepared(*key)

    evict_planning_artifacts(plan.programs)
    # Real compilation (as in a compile worker or main process) materializes the executable.
    compiled_runner = get_launcher(*key)
    assert is_launcher_prepared(*key)
    load_programs(compiled_runner)
    load_programs(planned_runner)
    assert planned_runner.__b12x_dependencies__[0]._resolved is not None

    # Evicting unretained programs also clears _PREPARED_LAUNCHERS so capture guards stay accurate.
    evict_unretained(frozenset())
    assert not is_launcher_prepared(*key)


class _PoliteSpinProbe:
    """Two-block probe kernel exercising nanosleep-backed host and GPU spin intrinsics."""

    @cute.jit
    def __call__(
        self,
        flag_ptr: Int64,
        ready_ptr: Int64,
        status_ptr: Int64,
        expected: Uint64,
        spin_limit: Uint32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(flag_ptr, ready_ptr, status_ptr, expected, spin_limit).launch(
            grid=(2, 1, 1),
            block=[32, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        flag_ptr: Int64,
        ready_ptr: Int64,
        status_ptr: Int64,
        expected: Uint64,
        spin_limit: Uint32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if Int32(bidx) == Int32(0):
            if Int32(tidx) == Int32(0):
                timed_out = spin_until_eq_acquire_sys_u64(
                    flag_ptr, expected, spin_limit, sleep_ns=HOST_POLL_SLEEP_NS
                )
                st_release_gpu_u64(status_ptr, Uint64(timed_out) + Uint64(1))
                st_release_gpu_u64(ready_ptr, expected)
        else:
            if Int32(tidx) == Int32(0):
                spin_until_eq_acquire_gpu_u64(
                    ready_ptr, expected, sleep_ns=GPU_WAKE_SLEEP_NS
                )
                st_release_gpu_u64(status_ptr + Int64(8), expected)


def test_polite_spin_intrinsics_host_wait_and_gpu_wake():
    from b12x._lib.utils.device import current_cuda_stream

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    stream = current_cuda_stream()
    compiled = cute.compile(
        _PoliteSpinProbe(),
        Int64(16),
        Int64(16),
        Int64(16),
        Uint64(1),
        Uint32(1),
        stream,
    )

    host_flag = torch.zeros(1, dtype=torch.uint64, pin_memory=True)
    host_flag_np = host_flag.numpy()
    flag_dev_ptr = _host_to_device_ptr(host_flag.data_ptr())
    ready_gpu = torch.zeros(1, dtype=torch.uint64, device=device)
    status_gpu = torch.zeros(2, dtype=torch.uint64, device=device)

    # Case 1: delayed host flag arrival exercises nanosleep backoff on both polls.
    def _delayed_writer() -> None:
        time.sleep(0.0005)
        host_flag_np[0] = 1

    thread = threading.Thread(target=_delayed_writer, daemon=True)
    thread.start()
    compiled(
        Int64(flag_dev_ptr),
        Int64(ready_gpu.data_ptr()),
        Int64(status_gpu.data_ptr()),
        Uint64(1),
        Uint32(20_000_000),
        stream,
    )
    torch.cuda.synchronize(device)
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert int(status_gpu[0].item()) == 1  # timed_out == 0
    assert int(status_gpu[1].item()) == 1
    assert int(ready_gpu[0].item()) == 1

    # Case 2: missing host flag hits spin_limit and still wakes block 1 cleanly.
    status_gpu.zero_()
    compiled(
        Int64(flag_dev_ptr),
        Int64(ready_gpu.data_ptr()),
        Int64(status_gpu.data_ptr()),
        Uint64(2),
        Uint32(32),
        stream,
    )
    torch.cuda.synchronize(device)
    assert int(status_gpu[0].item()) == 2  # timed_out == 1
    assert int(status_gpu[1].item()) == 2
    assert int(ready_gpu[0].item()) == 2
