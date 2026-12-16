# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify native Rust RoCE proxy ABI-15 contract and Ignition RoCE runtime wiring."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_vendored_c_roce_proxy_is_removed_in_favor_of_native_rust():
    assert not (ROOT / "helios" / "native" / "roce_proxy.c").exists()
    assert not (ROOT / "helios" / "native" / "roce_proxy_dlopen.c").exists()
    assert (ROOT / "helios" / "src" / "execution" / "roce_proxy" / "engine.rs").is_file()


def test_native_rust_roce_proxy_abi_and_layout_match_ignition_roce():
    import flare_heliopause
    from ignition.components.roce._proxy import ABI_VERSION, Layout, load

    assert int(flare_heliopause.roce_abi_version()) == ABI_VERSION == 15
    assert int(flare_heliopause.roce_blob_bytes()) == 1176
    assert load().roce_abi_version() == 15
    assert load().roce_blob_bytes() == 1176

    for world, slot_bytes, pipe_bytes, varlen_bytes in (
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 2 << 20, 16 << 20, 0),
    ):
        raw = flare_heliopause.roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        layout = Layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        assert len(raw) == 17
        assert layout.recv_off == raw[0] == 0
        assert layout.flag_off == raw[1]
        assert layout.send_off == raw[2]
        assert layout.ctrl_off == raw[3]
        assert layout.total_bytes == raw[4]
        assert layout.flag_stride == raw[5] == 128
        assert layout.slots == raw[6] == 2
        assert layout.pipe_send_off == raw[7] == layout.ctrl_off + 8192
        assert layout.pipe_recv_off == raw[8]
        assert layout.pipe_flag_off == raw[9]
        assert layout.shard_cap == raw[10]
        assert layout.max_chunks == raw[11] == 64
        assert layout.pipe_bytes == raw[12] == pipe_bytes
        assert layout.varlen_recv_off == raw[13]
        assert layout.varlen_flag_off == raw[14]
        assert layout.varlen_bytes == raw[15] == varlen_bytes
        assert layout.varlen_max_chunks == raw[16] == 512

    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(1, 4096)
    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(4, 4097)


def test_create_roce_runtime_forwards_per_hca_gids_and_rejects_silent_mixed_fallback(
    monkeypatch,
):
    from ignition.preparation import collectives

    recorded = {}

    class _AllReduceWithGids:
        def __init__(self, *, hca_names=None, gid_indices=None, gid_index=None, **kwargs):
            recorded["hca_names"] = hca_names
            recorded["gid_indices"] = gid_indices
            recorded["gid_index"] = gid_index

    class _AllReduceLegacy:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded["legacy_gid_index"] = gid_index

    from ignition.components import roce as roce_pkg

    fake_heliopause = SimpleNamespace(
        roce_devices=lambda: [("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        roce_gid_index=lambda: 3,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceWithGids)

    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["hca_names"] == ["roceP2p1s0f0", "rocep1s0f0"]
    assert recorded["gid_indices"] == [3, 5]
    assert recorded["gid_index"] is None

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceLegacy)
    with pytest.raises(RuntimeError, match="distinct GID indices"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
        )

    fake_heliopause.roce_devices = lambda: [("roce0", 3), ("roce1", 3)]
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 3

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 5))
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 5


def test_create_roce_runtime_opens_the_devices_the_host_configuration_selects(monkeypatch):
    from ignition.cli import environment
    from ignition.components import roce as roce_pkg
    from ignition.preparation import collectives

    recorded = {}
    requests = []

    class _AllReduce:
        def __init__(self, *, hca_names=None, gid_indices=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_indices=gid_indices, traffic_class=traffic_class)

    def roce_devices(devices=None):
        requests.append(devices)
        every = [("roceP2p1s0f0", 3), ("roceP2p1s0f1", 3), ("rocep1s0f1", 3)]
        return [device for device in every if devices is None or device[0] in devices]

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_devices=roce_devices))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)
    capacities = dict(group=None, device="cpu", max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128)

    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    collectives.create_roce_runtime(**capacities)
    assert requests == [None]
    assert recorded == {
        "hca_names": ["roceP2p1s0f0", "roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3, 3],
        "traffic_class": 0,
    }

    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(environment, "_roce_traffic_class", 106)
    collectives.create_roce_runtime(**capacities)
    assert requests[-1] == ["rocep1s0f1", "roceP2p1s0f1"]
    assert recorded == {
        "hca_names": ["roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3],
        "traffic_class": 106,
    }

    # An AllReduce without per-HCA GIDs still opens only the selected devices...
    class _AllReduceSingleGid:
        def __init__(self, *, hca_names=None, gid_index=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_index=gid_index, traffic_class=traffic_class)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceSingleGid)
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"hca_names": ["roceP2p1s0f1", "rocep1s0f1"], "gid_index": 3, "traffic_class": 106}

    # ...and one that cannot name devices refuses a selection rather than open every device.
    class _AllReduceAnyDevice:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded.clear()
            recorded.update(gid_index=gid_index)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceAnyDevice)
    with pytest.raises(RuntimeError, match=r"\[roce\] devices requires a RoCE AllReduce"):
        collectives.create_roce_runtime(**capacities)
    monkeypatch.setattr(environment, "_roce_devices", ())
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"gid_index": 3}
    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)

    # A Heliopause build that cannot select devices must not open every device instead.
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 3))
    with pytest.raises(RuntimeError, match=r"\[roce\] devices"):
        collectives.create_roce_runtime(**capacities)


def test_roce_components_do_not_read_ambient_env_switches(monkeypatch):
    from ignition.components.roce import _proxy, roce_oneshot

    for var in (
        "B12X_ROCE_TRAFFIC_CLASS",
        "NCCL_IB_TC",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.setenv(var, "not-valid-999")

    assert _proxy._validate_traffic_class(0) == 0
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(256)
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(True)
    # _resolve_hcas_and_gids must use explicit arguments only and ignore ambient env vars.
    hcas, gids = roce_oneshot._resolve_hcas_and_gids(
        hca_names=("mlx5_0", "mlx5_1"),
        gid_indices=(3, 5),
    )
    assert hcas == ("mlx5_0", "mlx5_1")
    assert gids == (3, 5)


def test_proxy_reports_runtime_error_when_heliopause_lacks_roce_proxy(monkeypatch):
    from ignition.components.roce import _proxy

    fake_heliopause = SimpleNamespace(
        roce_abi_version=lambda: _proxy.ABI_VERSION,
        roce_blob_bytes=lambda: 1176,
    )
    monkeypatch.setattr(_proxy, "flare_heliopause", fake_heliopause)
    with pytest.raises(RuntimeError, match="RoceProxy"):
        _proxy.Proxy(
            world_size=2,
            rank=0,
            hca_names=("mlx5_0",),
            gid_index=3,
            region_ptr=0x1000,
            region_bytes=4096,
            slot_bytes=4096,
        )


def test_closed_ring_roce_thresholds_and_fused_addend_2d_gather_dispatch(monkeypatch):
    import contextlib
    import inspect
    import threading
    import torch
    from ignition.components.roce import _preparation as roce_prep
    from ignition.components.roce import _ring_scatter_gather_cute as rsg
    from ignition.components.roce.roce_oneshot import (
        DEFAULT_RING_AG_MIN_BYTES,
        DEFAULT_RING_CHUNK_BYTES,
        DEFAULT_RING_RS_MIN_BYTES,
        PACK_BYTES,
        RoceOneshotAllReduce,
        _diff_setup_configs,
        default_pipe_threshold,
    )

    assert DEFAULT_RING_CHUNK_BYTES == 128 << 10
    assert default_pipe_threshold(2) == 2 << 20
    assert default_pipe_threshold(3) == 1 << 20
    assert default_pipe_threshold(4) == 256 << 10
    assert default_pipe_threshold(4, ring=True) == 768 << 10
    assert default_pipe_threshold(4, ring_open=True) == 256 << 10
    assert default_pipe_threshold(8) == 1 << 20

    assert _diff_setup_configs({"ring_chunk_packs": 8192}, {"ring_chunk_packs": 16384}) == {
        "ring_chunk_packs": (8192, 16384)
    }
    assert _diff_setup_configs({"pipe_threshold_non_ring2": 256 << 10}, {}) == {
        "pipe_threshold_non_ring2": (256 << 10, None)
    }
    assert _diff_setup_configs({}, {"ring_chunk_packs": 8192}) == {
        "ring_chunk_packs": (None, 8192)
    }

    sig = inspect.signature(rsg._RoceRingScatterGatherLaunch.__call__)
    assert "col_row_packs" in sig.parameters
    assert "addend_base" in sig.parameters

    # Verify closed-ring _run_prepared_sharded and _launch_twoshot forward col_row_packs
    # and addend directly into ring_ag / ring_rs / ring_rsag without eager inp + addend.
    rt = object.__new__(RoceOneshotAllReduce)
    rt.world_size = 4
    rt.rank = 0
    rt.device = torch.device("cpu")
    rt._lock = threading.Lock()
    rt.ring = True
    rt.ring_open = False
    rt.ring_rs_ag = False
    rt.ring_rsag_allreduce = True
    rt.pipe_bytes = 64 << 20
    rt.max_size = 2 << 20
    rt._slot_bytes = 2 << 20
    rt.pipe_threshold = default_pipe_threshold(4, ring=True, ring_open=False)
    rt._pipe_threshold_explicit = False
    rt._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
    rt._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
    rt._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
    rt.check_health = lambda: None
    rt._mark_stream = lambda capturing: None

    # supports_ring_rs_addend property reflects ring_rs_ag on both runtime and _PreparedRoce.
    prep_view = roce_prep._PreparedRoce(
        runtime=rt, reduce_launchers={}, gather_launcher=None, twoshot_launchers={},
    )
    assert rt.supports_ring_rs_addend is False
    assert prep_view.supports_ring_rs_addend is False
    rt.ring_rs_ag = True
    assert rt.supports_ring_rs_addend is True
    assert prep_view.supports_ring_rs_addend is True

    # 4-rank closed ring keeps 768 KiB threshold for ring2-eligible BF16 (covering
    # 256..640 KiB, switching at 768 KiB) while non-ring2 dtypes/shapes still switch
    # to two-shot at 256 KiB unless pipe_threshold is explicit.
    assert rt._pipe_threshold_for(ring2_eligible=True) == 768 << 10
    assert rt._pipe_threshold_for(ring2_eligible=False) == 256 << 10
    assert rt._can_use_ring2(torch.bfloat16, 640 << 10) is True
    assert rt._uses_ring2(torch.bfloat16, 512 << 10) is True
    assert rt._uses_ring2(torch.bfloat16, 640 << 10) is True
    assert rt._uses_ring2(torch.bfloat16, 768 << 10) is False
    assert rt._can_use_ring2(torch.float16, 512 << 10) is False
    assert rt._can_use_ring2(torch.float32, 512 << 10) is False
    assert rt._can_use_ring2(torch.bfloat16, (256 << 10) + 16) is False
    assert rt._uses_pipe(512 << 10, ring2_eligible=True) is False
    assert rt._uses_pipe(640 << 10, ring2_eligible=True) is False
    assert rt._uses_pipe(512 << 10, ring2_eligible=False) is True
    assert rt._uses_pipe(768 << 10, ring2_eligible=True) is True

    rt._pipe_threshold_explicit = True
    assert rt._pipe_threshold_for(ring2_eligible=False) == 768 << 10
    assert rt._uses_pipe(512 << 10, ring2_eligible=False) is False
    rt._pipe_threshold_explicit = False

    ring_rs_sentinel = object()
    ring_ag_sentinel = object()
    ring_rsag_sentinel = object()
    sg_ag_sentinel = object()
    sg_rs_sentinel = object()
    twoshot_sentinel = object()
    twoshot_fp16_sentinel = object()
    oneshot_fp16_sentinel = object()
    ring2_bf16_sentinel = object()
    prepared = SimpleNamespace(
        ring_sg_launchers={
            ("ring_rs", torch.bfloat16): ring_rs_sentinel,
            ("ring_ag", torch.bfloat16): ring_ag_sentinel,
            ("ring_rsag", torch.bfloat16): ring_rsag_sentinel,
        },
        scatter_gather_launchers={
            ("gather_shards", torch.bfloat16): sg_ag_sentinel,
            ("reduce_scatter", torch.bfloat16): sg_rs_sentinel,
        },
        twoshot_launchers={
            torch.bfloat16: twoshot_sentinel,
            torch.float16: twoshot_fp16_sentinel,
        },
        reduce_launchers={
            torch.bfloat16: oneshot_fp16_sentinel,
            torch.float16: oneshot_fp16_sentinel,
        },
        ring2_launchers={torch.bfloat16: ring2_bf16_sentinel},
    )

    calls = []
    real_launch_pipelined = RoceOneshotAllReduce._launch_pipelined

    def record_launch(launcher, inp, out, nbytes, capturing, **kwargs):
        calls.append((launcher, inp, out, nbytes, kwargs))

    rt._launch_pipelined = record_launch
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 0. _run_prepared_all_reduce routes 512 KiB FP16 to two-shot (256 KiB threshold)
    # while 512 KiB & 640 KiB BF16 stay on ring2 (768 KiB threshold), and 768 KiB BF16 takes two-shot.
    rt.should_allreduce = lambda x: True
    rt._order_stream = lambda capturing: None
    rt._layout = SimpleNamespace(slots=2, flag_stride=128)
    rt.rail_count = 2
    rt._blocks = 4
    rt._threads = 512
    rt._recv_base = rt._flag_base = rt._send_base = rt._ctrl_base = 0
    rt._epoch_address = rt._ring2_step1_ready_address = rt._ring2_step2_ready_address = 0
    rt._poison_address = 0
    rt.spin_limit = 1
    rt._counter_addresses = lambda gb: (0, 0)
    rt._ring2_stage2_counter_address = lambda gb: 0
    ring2_calls = []
    prepared.ring2_launchers[torch.bfloat16] = lambda *args: ring2_calls.append(args)

    bf16_512k = torch.empty((64, 4096), dtype=torch.bfloat16)  # 512 KiB
    rt._run_prepared_all_reduce(bf16_512k, prepared=prepared, out=torch.empty_like(bf16_512k), stream=None)
    assert len(ring2_calls) == 1 and len(calls) == 0

    bf16_640k = torch.empty((64, 5120), dtype=torch.bfloat16)  # 640 KiB -> ring2
    rt._run_prepared_all_reduce(bf16_640k, prepared=prepared, out=torch.empty_like(bf16_640k), stream=None)
    assert len(ring2_calls) == 2 and len(calls) == 0

    fp16_512k = torch.empty((64, 4096), dtype=torch.float16)  # 512 KiB (non-ring2 -> 256 KiB two-shot)
    rt._run_prepared_all_reduce(fp16_512k, prepared=prepared, out=torch.empty_like(fp16_512k), stream=None)
    assert calls[-1][0] is twoshot_fp16_sentinel

    bf16_odd_pack = torch.empty((256 * 1024 + 16) // 2, dtype=torch.bfloat16)  # odd pack count -> two-shot
    rt._run_prepared_all_reduce(bf16_odd_pack, prepared=prepared, out=torch.empty_like(bf16_odd_pack), stream=None)
    assert calls[-1][0] is twoshot_sentinel

    bf16_768k = torch.empty((96, 4096), dtype=torch.bfloat16)  # 768 KiB -> two-shot
    rt._run_prepared_all_reduce(bf16_768k, prepared=prepared, out=torch.empty_like(bf16_768k), stream=None)
    assert calls[-1][0] is twoshot_sentinel

    # 1. 2D column-sharded gather_shards dispatches to ring_ag with col_row_packs > 0.
    shard_2d = torch.empty((64, 512), dtype=torch.bfloat16)  # 64 KiB shard -> 256 KiB gathered
    out_2d = torch.empty((64, 2048), dtype=torch.bfloat16)
    rt._run_prepared_sharded(
        "gather_shards",
        shard_2d,
        (256, 512),
        256 << 10,
        prepared=prepared,
        out=out_2d,
        stream=None,
        col_row_bytes=1024,
    )
    assert calls[-1] == (
        ring_ag_sentinel,
        shard_2d,
        out_2d,
        256 << 10,
        {"col_row_packs": 64, "ring_bidir": True},
    )

    # 2. Closed-ring reduce_scatter >= 4 MiB forwards addend in-kernel (inp stays untouched),
    # while below threshold falls back to scatter_gather with addend forwarded.
    rs_in = torch.ones((512, 4096), dtype=torch.bfloat16)  # 4 MiB
    rs_add = torch.ones_like(rs_in)
    rs_out = torch.empty((128, 4096), dtype=torch.bfloat16)
    rt._run_prepared_sharded(
        "reduce_scatter",
        rs_in,
        (128, 4096),
        4 << 20,
        prepared=prepared,
        out=rs_out,
        addend=rs_add,
        stream=None,
    )
    assert calls[-1][0] is ring_rs_sentinel
    assert calls[-1][1] is rs_in
    assert calls[-1][4] == {"col_row_packs": 0, "addend": rs_add, "ring_bidir": True}

    rt._run_prepared_sharded(
        "reduce_scatter",
        rs_in,
        (128, 4096),
        2 << 20,
        prepared=prepared,
        out=rs_out,
        addend=rs_add,
        stream=None,
    )
    assert calls[-1][0] is sg_rs_sentinel
    assert calls[-1][1] is rs_in
    assert calls[-1][4] == {"col_row_packs": 0, "addend": rs_add}

    # 3. Closed-ring ring_rsag all-reduce forwards addend in-kernel (inp stays untouched),
    # while below threshold falls back to twoshot.
    ar_in = torch.ones((1024, 4096), dtype=torch.bfloat16)  # 8 MiB
    ar_add = torch.ones_like(ar_in)
    ar_out = torch.empty_like(ar_in)
    rt._launch_twoshot(ar_in, ar_out, 8 << 20, prepared, False, addend=ar_add)
    assert calls[-1][0] is ring_rsag_sentinel
    assert calls[-1][1] is ar_in
    assert calls[-1][4] == {"addend": ar_add, "ring_bidir": True}

    rt._launch_twoshot(ar_in, ar_out, 2 << 20, prepared, False, addend=ar_add)
    assert calls[-1][0] is twoshot_sentinel
    assert calls[-1][1] is ar_in
    assert calls[-1][4] == {"addend": ar_add}

    # 4. Contiguous-but-misaligned addend or input (data_ptr() % 16 == 2) fails fast under
    # _launch_pipelined's 16-byte alignment contract (parity with twoshot / scatter_gather).
    rt._launch_pipelined = lambda *a, **kw: real_launch_pipelined(rt, *a, **kw)
    misaligned_add = torch.empty(rs_in.numel() + 1, dtype=torch.bfloat16)[1:].view_as(rs_in)
    assert misaligned_add.is_contiguous() and misaligned_add.data_ptr() % PACK_BYTES == 2
    with pytest.raises(ValueError, match="16-byte aligned"):
        rt._run_prepared_sharded(
            "reduce_scatter",
            rs_in,
            (128, 4096),
            4 << 20,
            prepared=prepared,
            out=rs_out,
            addend=misaligned_add,
            stream=None,
        )
    misaligned_ar_add = torch.empty(ar_in.numel() + 1, dtype=torch.bfloat16)[1:].view_as(ar_in)
    assert misaligned_ar_add.is_contiguous() and misaligned_ar_add.data_ptr() % PACK_BYTES == 2
    with pytest.raises(ValueError, match="16-byte aligned"):
        rt._launch_twoshot(ar_in, ar_out, 8 << 20, prepared, False, addend=misaligned_ar_add)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in",
)
@pytest.mark.parametrize("rank", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16", "float32"])
def test_closed_ring_kernels_2d_gather_and_fused_addend_cuda(dtype_name, rank):
    import torch
    from ignition.components.roce import _ring_scatter_gather_cute as rsg
    from ignition.components.roce._proxy import Layout

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    gpu = torch.device("cuda:0")
    dtype = getattr(torch, dtype_name)
    world = 4

    def run_case(mode, nbytes, *, col_row_bytes=0, use_addend=False, epoch=0xFFFF_FFFF):
        layout = Layout(world, 4096, max(nbytes, 65536), 0)
        max_chunks = layout.max_chunks
        region = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=gpu)
        counters = torch.zeros(32 + 4 * (2 * max_chunks + 4), dtype=torch.uint8, device=gpu)
        counters[:8].view(torch.uint64)[0] = epoch
        ctrl = region[layout.ctrl_off : layout.ctrl_off + 8192]
        seq = epoch + 1
        ctrl[128:136].view(torch.uint64)[0] = seq

        elem_bytes = torch.empty((), dtype=dtype).element_size()
        elems = nbytes // elem_bytes
        shard = elems // world
        half = shard // 2
        half_cap = layout.shard_cap // 2
        size_packs = nbytes // 16
        half_shard_packs = size_packs // (2 * world)
        chunk_packs = max(1, half_shard_packs // 4)
        chunks = (half_shard_packs + chunk_packs - 1) // chunk_packs

        sources = [
            ((torch.arange(elems, device=gpu, dtype=torch.int64) % 13) + r * 3 + 1).to(dtype)
            for r in range(world)
        ]
        addend = (
            ((torch.arange(elems, device=gpu, dtype=torch.int64) % 7) + 2).to(dtype)
            if use_addend
            else None
        )
        eff_sources = list(sources)
        if use_addend:
            eff_sources[rank] = (sources[rank].float() + addend.float()).to(dtype)
        summed = torch.stack(eff_sources).float().sum(0).to(dtype)

        def put(offset, tensor):
            raw = tensor.contiguous().view(torch.uint8)
            region[offset : offset + raw.numel()].copy_(raw)

        for direction in range(2):
            for step in range(world - 1):
                shard_rank = (
                    (rank - 2 - step + 2 * world) % world
                    if direction == 0
                    else (rank + 2 + step) % world
                )
                start = shard_rank * shard + direction * half
                ranks = [
                    ((rank - j + world) % world if direction == 0 else (rank + j) % world)
                    for j in range(1, step + 2)
                ]
                partial = (
                    torch.stack([eff_sources[r][start : start + half] for r in ranks])
                    .float()
                    .sum(0)
                    .to(dtype)
                )
                put(layout.pipe_recv_off + (direction * (world - 1) + step) * half_cap, partial)

                gather_rank = (
                    (rank - 1 - step + 2 * world) % world
                    if direction == 0
                    else (rank + 1 + step) % world
                )
                start = gather_rank * shard + direction * half
                gathered = sources[gather_rank] if mode == "ring_ag" else summed
                put(
                    layout.pipe_recv_off + ((2 + direction) * (world - 1) + step) * half_cap,
                    gathered[start : start + half],
                )

        for row in range(2 * world):
            for ch in range(chunks * (world - 1)):
                for rail in range(2):
                    off = layout.pipe_flag_off + ((row * max_chunks + ch) * 2 + rail) * 128
                    region[off : off + 8].view(torch.uint64)[0] = seq

        if mode == "ring_ag":
            inp = sources[rank][rank * shard : (rank + 1) * shard].contiguous()
            flat_ref = torch.cat([sources[r][r * shard : (r + 1) * shard] for r in range(world)])
            if col_row_bytes > 0:
                col_elems = col_row_bytes // elem_bytes
                rows = shard // col_elems
                ref = flat_ref.view(world, rows, col_elems).transpose(0, 1).contiguous().view(-1)
            else:
                ref = flat_ref
        elif mode == "ring_rs":
            inp = sources[rank].contiguous()
            ref = summed[rank * shard : (rank + 1) * shard]
        else:
            inp = sources[rank].contiguous()
            ref = summed

        out = torch.full_like(ref, -99)
        fn = rsg.get_launcher(mode, dtype, world, rank, 128, 128, 2, max_chunks, 0)
        base = region.data_ptr()
        cbase = counters.data_ptr()
        fn(
            inp.data_ptr(),
            out.data_ptr(),
            size_packs,
            nbytes,
            chunk_packs,
            chunks,
            base + layout.pipe_send_off,
            base + layout.pipe_recv_off,
            base + layout.pipe_flag_off,
            layout.shard_cap,
            base + layout.ctrl_off,
            cbase,
            cbase + 32,
            cbase + 8,
            1_000_000,
            4,
            col_row_bytes // 16,
            addend.data_ptr() if use_addend else 0,
        )
        torch.cuda.synchronize(gpu)
        assert counters[:16].view(torch.uint64).cpu().tolist() == [seq, 0]
        assert torch.equal(out, ref)

        if use_addend and mode in ("ring_rs", "ring_rsag"):
            half_p_bytes = (size_packs // 2) * 16
            half_shard_bytes = half * elem_bytes
            cw_sh0 = (rank - 1 + 2 * world) % world
            ccw_sh0 = (rank + 1) % world
            sent_cw0 = region[
                layout.pipe_send_off + cw_sh0 * half_shard_bytes : layout.pipe_send_off
                + (cw_sh0 + 1) * half_shard_bytes
            ].view(dtype)
            sent_ccw0 = region[
                layout.pipe_send_off
                + half_p_bytes
                + ccw_sh0 * half_shard_bytes : layout.pipe_send_off
                + half_p_bytes
                + (ccw_sh0 + 1) * half_shard_bytes
            ].view(dtype)
            assert torch.equal(sent_cw0, eff_sources[rank][cw_sh0 * shard : cw_sh0 * shard + half])
            assert torch.equal(
                sent_ccw0, eff_sources[rank][ccw_sh0 * shard + half : (ccw_sh0 + 1) * shard]
            )

            cw_sh1 = (rank - 2 + 2 * world) % world
            ccw_sh1 = (rank + 2) % world
            prev_cw = (rank - 1 + world) % world
            prev_ccw = (rank + 1) % world
            sent_cw1 = region[
                layout.pipe_send_off + cw_sh1 * half_shard_bytes : layout.pipe_send_off
                + (cw_sh1 + 1) * half_shard_bytes
            ].view(dtype)
            sent_ccw1 = region[
                layout.pipe_send_off
                + half_p_bytes
                + ccw_sh1 * half_shard_bytes : layout.pipe_send_off
                + half_p_bytes
                + (ccw_sh1 + 1) * half_shard_bytes
            ].view(dtype)
            exp_cw1 = (
                eff_sources[rank][cw_sh1 * shard : cw_sh1 * shard + half].float()
                + eff_sources[prev_cw][cw_sh1 * shard : cw_sh1 * shard + half].float()
            ).to(dtype)
            exp_ccw1 = (
                eff_sources[rank][ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
                + eff_sources[prev_ccw][ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
            ).to(dtype)
            assert torch.equal(sent_cw1, exp_cw1)
            assert torch.equal(sent_ccw1, exp_ccw1)

    run_case("ring_ag", 65536, col_row_bytes=0)
    run_case("ring_ag", 65536, col_row_bytes=128)
    # Odd row count (3 rows of 16 KiB across a 48 KiB shard -> row 1 straddles the 24 KiB half_shard boundary).
    run_case("ring_ag", 196608, col_row_bytes=16384)
    run_case("ring_ag", 262144, col_row_bytes=512)
    run_case("ring_rs", 65536, use_addend=False)
    run_case("ring_rs", 65536, use_addend=True)
    run_case("ring_rs", 262144, use_addend=True)
    run_case("ring_rsag", 65536, use_addend=False)
    run_case("ring_rsag", 65536, use_addend=True)
    run_case("ring_rsag", 262144, use_addend=True)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in",
)
@pytest.mark.parametrize(
    ("rows", "hidden"),
    [(32, 4096), (64, 4096), (64, 5120)],
    ids=["8x4-256KiB", "16x4-512KiB", "64x5120-640KiB"],
)
def test_closed_ring_ring2_bf16_tolerance_256k_to_640k_cuda(rows, hidden):
    import torch
    from ignition.components.roce import _ring2_cute as ring2
    from ignition.components.roce._proxy import Layout

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    gpu = torch.device("cuda:0")
    world = 4
    nbytes = rows * hidden * 2  # BF16
    half_elems = (rows * hidden) // 2
    gen = torch.Generator(device=gpu).manual_seed(1000 + rows + hidden)
    inputs = [torch.randn((rows, hidden), dtype=torch.bfloat16, device=gpu, generator=gen) for _ in range(world)]
    # Step-1 canonical pairwise BF16 sums produced by each rank:
    # lo: (0+1) on {0,1}, (2+3) on {2,3}; hi: (0+3) on {0,3}, (1+2) on {1,2}.
    p01_lo = (inputs[0].view(-1)[:half_elems].float() + inputs[1].view(-1)[:half_elems].float()).to(torch.bfloat16)
    p23_lo = (inputs[2].view(-1)[:half_elems].float() + inputs[3].view(-1)[:half_elems].float()).to(torch.bfloat16)
    p03_hi = (inputs[0].view(-1)[half_elems:].float() + inputs[3].view(-1)[half_elems:].float()).to(torch.bfloat16)
    p12_hi = (inputs[1].view(-1)[half_elems:].float() + inputs[2].view(-1)[half_elems:].float()).to(torch.bfloat16)
    step1_out = [
        torch.cat((p01_lo, p03_hi)),
        torch.cat((p01_lo, p12_hi)),
        torch.cat((p23_lo, p12_hi)),
        torch.cat((p23_lo, p03_hi)),
    ]

    outputs = []
    for rank in range(world):
        layout = Layout(world, nbytes, 0, 0)
        region = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=gpu)
        # Layout for counters/epochs: [0:8]=epoch, [8:16]=poison, [16:24]=step1_ready, [24:32]=step2_ready,
        # [32:36]=stage1_cnt, [36:40]=stage2_cnt, [40:44]=tail_cnt.
        counters = torch.zeros(64, dtype=torch.uint8, device=gpu)
        epoch = 0xFFFF_FFFE
        seq1, seq2 = epoch + 1, epoch + 2
        slot1, slot2 = seq1 & 1, seq2 & 1
        counters[:8].view(torch.uint64)[0] = epoch

        def put(offset, tensor):
            raw = tensor.contiguous().view(-1).view(torch.uint8)
            region[offset : offset + raw.numel()].copy_(raw)

        for peer in ((rank + 1) & 3, (rank + 3) & 3):
            put(layout.recv_off + (peer * 2 + slot1) * nbytes, inputs[peer])
            put(layout.recv_off + (peer * 2 + slot2) * nbytes, step1_out[peer])
            for hca in range(2):
                f1 = layout.flag_off + ((peer * 2 + slot1) * 2 + hca) * layout.flag_stride
                f2 = layout.flag_off + ((peer * 2 + slot2) * 2 + hca) * layout.flag_stride
                region[f1 : f1 + 8].view(torch.uint64)[0] = seq1
                region[f2 : f2 + 8].view(torch.uint64)[0] = seq2

        out = torch.empty_like(inputs[rank])
        fn = ring2.get_launcher(torch.bfloat16, world, rank, 512, 2, layout.flag_stride, 2, 0)
        base = region.data_ptr()
        cbase = counters.data_ptr()
        fn(
            inputs[rank].data_ptr(),
            inputs[rank].data_ptr(),
            out.data_ptr(),
            0,
            nbytes // 16,
            nbytes,
            base + layout.recv_off,
            base + layout.flag_off,
            base + layout.send_off,
            base + layout.ctrl_off,
            nbytes,
            cbase,
            cbase + 32,
            cbase + 36,
            cbase + 40,
            cbase + 16,
            cbase + 24,
            cbase + 8,
            1_000_000,
            4,
        )
        torch.cuda.synchronize(gpu)
        assert counters[:16].view(torch.uint64).cpu().tolist() == [seq2, 0]
        outputs.append(out)

    # All 4 ranks produce bit-identical BF16 output.
    for r in range(1, world):
        assert torch.equal(outputs[0], outputs[r])

    # Compare ring2 BF16 two-step rounding against FP32 rank-order two-shot reference.
    twoshot_ref = sum(x.float() for x in inputs).to(torch.bfloat16)
    diff = (outputs[0].float() - twoshot_ref.float()).abs()
    cos = torch.nn.functional.cosine_similarity(
        outputs[0].float().flatten(), twoshot_ref.float().flatten(), dim=0
    ).item()
    rel_l2 = diff.norm().item() / twoshot_ref.float().norm().item()
    assert cos > 0.99999, f"ring2 cos={cos}"
    assert rel_l2 < 0.003, f"ring2 rel_l2={rel_l2}"
    assert diff.max().item() <= 0.0625, f"ring2 max_abs={diff.max().item()}"


def test_roce_oneshot_grid_blocks_threshold():
    from ignition.components.roce._oneshot_cute import PACK_BYTES
    from ignition.components.roce.roce_oneshot import DEFAULT_BLOCKS, DEFAULT_THREADS, _grid_blocks

    # Payloads up to 16 KiB (1024 packs = 2 packs/thread at 512 threads) stay on one block.
    for nbytes in (16, 10 * 1024, 16 * 1024):
        assert _grid_blocks(nbytes // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 1

    # Payloads above 16 KiB scale in powers of two up to max_blocks.
    assert _grid_blocks((16 * 1024 + 16) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 2
    assert _grid_blocks((32 * 1024) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 2
    assert _grid_blocks((40 * 1024) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 4
    assert _grid_blocks((64 * 1024) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 4
    assert _grid_blocks((80 * 1024) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 8
    assert _grid_blocks((200 * 1024) // PACK_BYTES, DEFAULT_THREADS, DEFAULT_BLOCKS) == 8


def test_roce_spin_sleep_ns_validation():
    from ignition.components.roce._cute_intrinsics import (
        spin_until_eq_acquire_gpu_u64,
        spin_until_eq_acquire_sys_u64,
    )

    for bad_type in (True, False, 1.5, "128"):
        with pytest.raises(TypeError):
            spin_until_eq_acquire_sys_u64(0, 0, 1, sleep_ns=bad_type)
        with pytest.raises(TypeError):
            spin_until_eq_acquire_gpu_u64(0, 0, sleep_ns=bad_type)

    for bad_range in (-1, 1 << 32):
        with pytest.raises(ValueError, match="sleep_ns"):
            spin_until_eq_acquire_sys_u64(0, 0, 1, sleep_ns=bad_range)
        with pytest.raises(ValueError, match="sleep_ns"):
            spin_until_eq_acquire_gpu_u64(0, 0, sleep_ns=bad_range)
