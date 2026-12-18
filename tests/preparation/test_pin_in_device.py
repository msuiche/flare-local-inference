# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from ignition.preparation import runtime_core_pb2
from ignition.preparation.core_storage import CoreStorage
from ignition.preparation.virtual_storage import VirtualStorage


@pytest.mark.parametrize("cls", [CoreStorage, VirtualStorage])
@pytest.mark.parametrize("bad_pin", [1, 0, "true", None])
def test_device_allocate_rejects_non_bool_pin_in_device(cls, bad_pin):
    storage = cls.__new__(cls)
    with pytest.raises(ValueError, match="pin_in_device must be a bool"):
        storage.device_allocate(
            "kv_index",
            (4, 16),
            torch.uint8,
            group="KV_PAGES",
            maximum=8,
            pin_in_device=bad_pin,
        )


@pytest.mark.parametrize("cls", [CoreStorage, VirtualStorage])
@pytest.mark.parametrize("group", ["STATE_ROWS", "DEVICE_POOL"])
def test_device_allocate_rejects_pin_in_device_outside_kv_pages(cls, group):
    storage = cls.__new__(cls)
    with pytest.raises(ValueError, match="pin_in_device is valid only for KV_PAGES"):
        storage.device_allocate(
            "non_kv",
            (4, 16),
            torch.uint8,
            group=group,
            maximum=8,
            pin_in_device=True,
        )


def test_runtime_core_sizing_pin_in_device_protobuf_default_and_roundtrip():
    default_sizing = runtime_core_pb2.Sizing(
        capacity=runtime_core_pb2.KV_PAGES,
        unit_bytes=4096,
        minimum=0,
        maximum=64,
    )
    assert default_sizing.pin_in_device is False
    decoded_default = runtime_core_pb2.Sizing()
    decoded_default.ParseFromString(default_sizing.SerializeToString())
    assert decoded_default.pin_in_device is False

    pinned_sizing = runtime_core_pb2.Sizing(
        capacity=runtime_core_pb2.KV_PAGES,
        unit_bytes=4096,
        minimum=0,
        maximum=64,
        pin_in_device=True,
    )
    raw = pinned_sizing.SerializeToString()
    decoded_pinned = runtime_core_pb2.Sizing()
    decoded_pinned.ParseFromString(raw)
    assert decoded_pinned.pin_in_device is True


def test_device_allocate_sets_pin_in_device_and_runtime_core_serializes_sizing(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    import ignition.preparation.core_storage as cs_mod
    import ignition.preparation.memory_inventory as mi_mod
    import ignition.preparation.persistent as persistent_mod
    import ignition.preparation.provenance as prov_mod
    import ignition.preparation.runtime_core as rc_mod
    import ignition.preparation.tensor_metadata as tm_mod
    import ignition.preparation.virtual_storage as vs_mod

    class FakeDeviceRegion:
        def __init__(self, cuda, address, nbytes, device):
            self.cuda = cuda
            self.address = address
            self.nbytes = nbytes
            self.device = device

    class FakeCuda:
        def __init__(self):
            self.next_addr = 0x2000_0000

        def call(self, name, *args):
            if name == "cuMemAddressReserve":
                args[0]._obj.value = self.next_addr
                self.next_addr += 0x1000_0000

    monkeypatch.setattr(cs_mod, "DeviceRegion", FakeDeviceRegion)
    monkeypatch.setattr(vs_mod, "DeviceRegion", FakeDeviceRegion)
    monkeypatch.setattr(
        persistent_mod,
        "tensor_from_pointer",
        lambda address, shape, dtype, device, nbytes: SimpleNamespace(
            address=address, shape=shape, dtype=dtype, device=device, nbytes=nbytes
        ),
    )

    core_storage = CoreStorage.__new__(CoreStorage)
    core_storage.cuda = FakeCuda()
    core_storage.device = 0
    core_storage.granularity = 2 << 20
    core_storage._device_cursor = core_storage.DEVICE_BASE
    core_storage.dynamic_regions = []

    core_storage.device_allocate(
        "kv_index", (4, 16), torch.uint8, group="KV_PAGES", maximum=8, pin_in_device=True
    )
    core_storage.device_allocate(
        "kv_latent", (4, 16), torch.uint8, group="KV_PAGES", maximum=8
    )
    assert [r.pin_in_device for r in core_storage.dynamic_regions] == [True, False]

    virt_storage = VirtualStorage.__new__(VirtualStorage)
    virt_storage.cuda = FakeCuda()
    virt_storage.device = 0
    virt_storage.granularity = 2 << 20
    virt_storage.dynamic_regions = []
    virt_storage._round = (
        lambda n: ((n + virt_storage.granularity - 1) // virt_storage.granularity)
        * virt_storage.granularity
    )

    virt_storage.device_allocate(
        "kv_index_v", (4, 16), torch.uint8, group="KV_PAGES", maximum=8, pin_in_device=True
    )
    virt_storage.device_allocate(
        "kv_latent_v", (4, 16), torch.uint8, group="KV_PAGES", maximum=8
    )
    assert [r.pin_in_device for r in virt_storage.dynamic_regions] == [True, False]

    # Exercise ignition/preparation/runtime_core.py dynamic-region Sizing serialization path.
    captured = {}

    class FakeHeliopause:
        @staticmethod
        def current_context():
            return (0, 0)

        @staticmethod
        def export_synchronize(context, owners):
            pass

    monkeypatch.setitem(sys.modules, "flare_heliopause", FakeHeliopause)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=False: [])
    monkeypatch.setattr(tm_mod, "live_metadata", lambda *args, **kwargs: ({}, []))
    monkeypatch.setattr(prov_mod, "flush_finalizers", lambda: None)
    monkeypatch.setattr(mi_mod, "collect_inventory", lambda *args, **kwargs: None)

    def fake_capture(self, request, owners, native):
        captured["payload"] = json.loads(json.dumps(request))
        self.external = []

    monkeypatch.setattr(rc_mod.RuntimeCore, "_capture", fake_capture)

    export_storage = SimpleNamespace(
        error=None,
        device=0,
        rank=0,
        world=1,
        local_ranks=1,
        integrated=False,
        granularity=core_storage.granularity,
        EXTERNAL_FLOOR=core_storage.EXTERNAL_FLOOR,
        dynamic_regions=core_storage.dynamic_regions,
        graph_pool=SimpleNamespace(id=(0, 0)),
        unused_ranges=lambda *, snapshot=None: [],
        transports=[],
        mappings={},
        peer_storage=None,
        host_regions=[],
        numeric_storage=SimpleNamespace(),
    )

    prepared = SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(),
        export_events=[],
        buffers=(),
        async_transfers=(),
        strided_initializers=(),
        server_config={},
        export_manifest=lambda: None,
        graphs={},
        core_data=None,
        rebuild_weights=None,
    )
    images = SimpleNamespace(allocations={}, native=None)

    core = rc_mod.export_model(
        prepared,
        images,
        export_storage,
        tmp_path / "rank0.safetensors",
        options={},
        bundle_only=True,
    )
    by_name = {a["name"]: a for a in captured["payload"]["allocations"]}
    assert by_name["kv_index"]["sizing"]["pin_in_device"] is True
    assert by_name["kv_latent"]["sizing"]["pin_in_device"] is False
    alloc_by_name = {a.name: a for a in core.allocations}
    assert alloc_by_name["kv_index"].sizing["pin_in_device"] is True
    assert alloc_by_name["kv_latent"].sizing["pin_in_device"] is False


def test_history_region_replicated_reaches_runtime_core_protobuf():
    from google.protobuf import json_format
    from ignition.preparation.contract import history_region

    buffers = {}
    plane = torch.empty(8, 64, dtype=torch.uint8)
    default = history_region(buffers, "kv", plane, runtime_core_pb2.PAGED_KEY_VALUE)
    replicated = history_region(buffers, "latent", plane, runtime_core_pb2.PAGED_LATENT, replicated=True)
    assert default["replicated"] is False
    assert replicated["replicated"] is True

    for region, expected in ((default, False), (replicated, True)):
        message = json_format.ParseDict(region, runtime_core_pb2.HistoryRegion())
        decoded = runtime_core_pb2.HistoryRegion()
        decoded.ParseFromString(message.SerializeToString())
        assert decoded.replicated is expected
        assert decoded.storage.stride == 64


@pytest.mark.parametrize("bad", [1, 0, "true", None])
def test_history_region_rejects_non_bool_replicated(bad):
    from ignition.preparation.contract import history_region

    with pytest.raises(ValueError, match="replicated must be a bool"):
        history_region({}, "kv", torch.empty(4, 16), runtime_core_pb2.PAGED_KEY_VALUE, replicated=bad)
