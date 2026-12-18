# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Non-VMM CoreStorage host regions stay separated by an unmapped guard page during export."""

import json
import mmap
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)
def test_non_vmm_host_regions_leave_guard_page_and_export_zero_ranges(tmp_path):
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; "
            "from tests.preparation.test_core_storage_host_guard_cuda import check_host_guard_export; "
            "check_host_guard_export(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        check=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
    )


def check_host_guard_export(out_dir: Path):
    import flare_heliopause
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.execution import GraphSignature, PreparedExecution
    from ignition.preparation.module_images import ModuleImages
    from ignition.preparation.runtime_core import Allocation, RuntimeCore

    with ModuleImages() as images:
        torch.cuda.set_device(0)
        storage = CoreStorage(device=0)
        graph = None
        try:
            with storage:
                # First region fills an exact host page (nbytes == extent), matching layouts such as
                # DeviceRequestState.histogram followed by GrammarDeliveryState.mailbox.
                r1 = storage.host_allocate("first_host", (mmap.PAGESIZE // 4,), torch.int32)
                r2 = storage.host_allocate("second_host", (64,), torch.int64)
                assert r1.device_view.data_ptr() == r1.address
                assert r2.device_view.data_ptr() == r2.address
                if storage._host_vmm:
                    assert r2.address == r1.address + r1.extent
                else:
                    assert r1.address + r1.extent < r2.address
                    assert r2.address - (r1.address + r1.extent) >= mmap.PAGESIZE
                    assert r2.address % mmap.PAGESIZE == 0

                # Heliopause's range-coalescing cuMemsetD8_v2 helper must clear both regions without
                # spanning distinct cuMemHostRegister_v2 allocations.
                r1.host_view.fill_(0x11111111)
                r2.host_view.fill_(0x22222222)
                ctx, _ = flare_heliopause.current_context()
                flare_heliopause.export_reset_peer_storage(
                    ctx,
                    [(r1.address, r1.nbytes), (r2.address, r2.nbytes)],
                    (storage,),
                )
                assert int(r1.host_view.count_nonzero().item()) == 0
                assert int(r2.host_view.count_nonzero().item()) == 0

                # Exercise the full export_capture zero-range clear path with a minimal CUDA graph
                # touching both mapped-host regions.
                frame = torch.zeros(1, device="cuda", dtype=torch.int32)
                sequence = torch.zeros(1, device="cuda", dtype=torch.int64)
                records = torch.zeros((2, 1, 24), device="cuda", dtype=torch.int64)

                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    r1.device_view.add_(1)
                    r2.device_view.add_(1)
                stream.synchronize()

                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, pool=storage.graph_pool.id, stream=stream):
                    r1.device_view.add_(1)
                    r2.device_view.add_(1)
                graph.instantiate()
                torch.cuda.synchronize()
                r1.host_view.fill_(0x55555555)
                r2.host_view.fill_(0x66666666)

                buffers = dict(
                    first_host=r1.device_view,
                    second_host=r2.device_view,
                    frame_index=frame,
                    submission_sequence=sequence,
                    completion_records=records,
                )
                bundle = PreparedExecution(
                    device=0,
                    graphs={"decode": graph},
                    buffers=buffers,
                    max_active=1,
                    signatures={"decode": GraphSignature("decode", 1, 1, ("first_host",))},
                )
                allocations = [
                    Allocation(
                        f"device-{index}",
                        mapping.address,
                        mapping.nbytes,
                        alignment=storage.granularity,
                        preserve_address=True,
                    )
                    for index, mapping in enumerate(
                        sorted(storage.mappings.values(), key=lambda m: m.address)
                    )
                ]
                allocations.extend(
                    Allocation(
                        f"host-{index}",
                        region.address,
                        region.extent,
                        alignment=4096,
                        preserve_address=True,
                        memory="mapped_host",
                    )
                    for index, region in enumerate(storage.host_regions)
                    if not region.closed
                )
                zero_ranges = [
                    (r1.address, r1.nbytes),
                    (r2.address, r2.nbytes),
                ]
                core = RuntimeCore(
                    allocations=allocations,
                    modules={},
                    kernels=(),
                    recorder=images.native,
                    owners=(bundle, storage),
                )
                manifest_path = out_dir / "rank.json"
                core.write(
                    manifest_path,
                    bundle.graphs,
                    execution=bundle.export_manifest(),
                    sources=True,
                    zero_ranges=zero_ranges,
                )
                assert int(r1.host_view.count_nonzero().item()) == 0
                assert int(r2.host_view.count_nonzero().item()) == 0

                manifest = json.loads(manifest_path.read_text())
                rank_allocs = manifest["index"]["ranks"][0]["allocations"]
                host_allocs = [a for a in rank_allocs if a["name"].startswith("host-")]
                assert len(host_allocs) == 2, host_allocs
                assert all(a["file"] is None and not a["data_spans"] for a in host_allocs), host_allocs
        finally:
            if graph is not None:
                graph.reset()
            for region in reversed(storage.host_regions):
                region.close()
            storage.close()
