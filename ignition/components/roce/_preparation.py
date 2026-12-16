# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from local-inference-lab/flashinfer commit 52fc207a4342840f2422349f9f7cbba14054195e
# (flashinfer/experimental/b12x/comm/roce; see NOTICE and helios/licenses/FlashInfer.txt).

"""Prepared launch ownership for a caller-created RoCE runtime."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field

import torch

from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan, PreparedCall

from ._tuning import RoceQuery, TUNING


def _scatter_gather_operations() -> tuple[str, ...]:
    from ._scatter_gather_cute import OPERATIONS

    return OPERATIONS


def _ring_scatter_gather_operations(*, include_rsag: bool = False) -> tuple[str, ...]:
    from ._ring_scatter_gather_cute import OPERATIONS

    if include_rsag:
        return OPERATIONS
    return tuple(op for op in OPERATIONS if op != "ring_rsag")


def _dtypes(query: RoceQuery) -> tuple[torch.dtype, ...]:
    values = tuple(query.call.get("dtypes", ()))
    if not values:
        raise ValueError("RoCE declaration requires call.dtypes")
    return tuple(
        getattr(torch, value) if isinstance(value, str) else value for value in values
    )


@program_cache(scope="preparation")
def compile_roce(payload, ordinal: int):
    """Resolve exactly the all-reduce/all-gather launchers in a declaration."""
    from . import (
        _allgather_cute,
        _ring2_cute,
        _ring_scatter_gather_cute,
        _scatter_gather_cute,
        _twoshot_cute,
        _varlen_cute,
    )
    from ._oneshot_cute import get_launcher
    from .roce_oneshot import _DTYPE_NAMES

    query = RoceQuery(**dict(payload))
    setup = query.setup
    common = (
        query.world_size,
        query.rank,
        int(setup["threads"]),
        int(setup["slots"]),
        int(setup["flag_stride"]),
        int(setup["hca_count"]),
        ordinal,
    )
    with torch.cuda.device(ordinal):
        programs = {
            dtype: get_launcher(_DTYPE_NAMES[dtype], *common)
            for dtype in _dtypes(query)
        }
        if bool(setup.get("ring2", False)) and query.world_size == 4:
            for dtype in _dtypes(query):
                if dtype == torch.bfloat16:
                    programs[("ring2", dtype)] = _ring2_cute.get_launcher(
                        _DTYPE_NAMES[dtype], *common
                    )
        programs["gather"] = _allgather_cute.get_launcher(*common)
        max_chunks = int(setup.get("pipe_chunks", 0))
        if max_chunks:
            for dtype in _dtypes(query):
                programs[("twoshot", dtype)] = _twoshot_cute.get_launcher(
                    _DTYPE_NAMES[dtype],
                    query.world_size,
                    query.rank,
                    int(setup["threads"]),
                    int(setup["flag_stride"]),
                    int(setup["hca_count"]),
                    max_chunks,
                    ordinal,
                )
                for operation in _scatter_gather_cute.OPERATIONS:
                    programs[(operation, dtype)] = _scatter_gather_cute.get_launcher(
                        operation,
                        _DTYPE_NAMES[dtype],
                        query.world_size,
                        query.rank,
                        int(setup["threads"]),
                        int(setup["flag_stride"]),
                        int(setup["hca_count"]),
                        max_chunks,
                        ordinal,
                    )
                if bool(setup.get("ring_rs_ag", False)) and query.world_size >= 3:
                    for operation in _ring_scatter_gather_operations(
                        include_rsag=bool(setup.get("ring_rsag_allreduce", False))
                    ):
                        programs[(operation, dtype)] = (
                            _ring_scatter_gather_cute.get_launcher(
                                operation,
                                _DTYPE_NAMES[dtype],
                                query.world_size,
                                query.rank,
                                int(setup["threads"]),
                                int(setup["flag_stride"]),
                                int(setup["hca_count"]),
                                max_chunks,
                                ordinal,
                            )
                        )
        varlen_chunks = int(setup.get("varlen_chunks", 0))
        if varlen_chunks:
            programs["varlen"] = _varlen_cute.get_launcher(
                query.world_size,
                query.rank,
                int(setup["threads"]),
                int(setup["flag_stride"]),
                int(setup["hca_count"]),
                varlen_chunks,
                ordinal,
            )
        return programs


@dataclass(frozen=True)
class _PreparedRoce:
    runtime: object
    reduce_launchers: dict[torch.dtype, object]
    gather_launcher: object
    twoshot_launchers: dict[torch.dtype, object]
    varlen_launcher: object = None
    # (operation, dtype) -> launcher of the pipelined reduce-scatter and shard gather.
    scatter_gather_launchers: dict[tuple[str, torch.dtype], object] = field(
        default_factory=dict
    )
    # dtype -> launcher of the 4-rank closed-ring two-step split-buffer all-reduce.
    ring2_launchers: dict[torch.dtype, object] = field(default_factory=dict)
    ring_sg_launchers: dict[tuple[str, torch.dtype], object] = field(
        default_factory=dict
    )

    @property
    def supports_gated_all_gather(self) -> bool:
        """True: direct all-gather supports device-side barrier-free gating."""
        return True

    @property
    def supports_ring_rs_addend(self) -> bool:
        """True when closed-ring 1-hop reduce-scatter fuses ``addend`` in-kernel."""
        return bool(getattr(self.runtime, "supports_ring_rs_addend", False))

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        addend: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_reduce(
            inp, prepared=self, out=out, addend=addend
        )

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        addend: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_reduce_scatter(
            inp, prepared=self, out=out, addend=addend
        )

    def gather_shards(self, inp: torch.Tensor, *, out: torch.Tensor | None = None):
        return self.runtime._run_prepared_gather_shards(inp, prepared=self, out=out)

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_gather(
            inp, prepared=self, dim=0, out=out, gate=gate
        )

    def all_gather_varlen(
        self,
        source: torch.Tensor,
        counts: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ):
        return self.runtime._run_prepared_all_gather_varlen(
            source, counts, prepared=self, out=out
        )


def prepared_call(
    state: object, *, inp: torch.Tensor, out: torch.Tensor | None = None
) -> PreparedCall:
    """Prime an actual caller-owned collective before publication.

    This deliberately uses the materialized state directly instead of
    resolving it through the plan early.  The session installs the plan's
    prepared state only after this invocation has successfully loaded and
    launched the native program.
    """
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    if out is None:
        out = torch.empty_like(inp)
    return PreparedCall(run=lambda: state.all_reduce(inp, out=out), output=out)


def prepared_gather_call(state: object, *, inp: torch.Tensor) -> PreparedCall:
    """Prime the actual RDMA all-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.all_gather(inp))


def prepared_reduce_scatter_call(
    state: object,
    *,
    inp: torch.Tensor,
    out: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
) -> PreparedCall:
    """Prime the actual pipelined reduce-scatter launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(
        run=lambda: state.reduce_scatter(inp, out=out, addend=addend), output=out
    )


def prepared_gather_shards_call(
    state: object, *, inp: torch.Tensor, out: torch.Tensor | None = None
) -> PreparedCall:
    """Prime the actual pipelined shard-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.gather_shards(inp, out=out), output=out)


def prepared_varlen_call(
    state: object,
    *,
    source: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor | None = None,
) -> PreparedCall:
    """Prime the actual variable-length all-gather launcher before publication."""
    if not isinstance(state, _PreparedRoce):
        raise TypeError("RoCE preparation callback requires materialized runtime state")
    return PreparedCall(run=lambda: state.all_gather_varlen(source, counts, out=out))


def plan(
    query: RoceQuery,
    *,
    runtime,
    invocation: FrozenMapping = FrozenMapping(),
    override=None,
) -> Plan:
    from .roce_oneshot import RoceOneshotAllReduce

    if not isinstance(query, RoceQuery) or not isinstance(
        runtime, RoceOneshotAllReduce
    ):
        raise TypeError("RoCE plan requires query and caller runtime")
    if (
        query.world_size != runtime.world_size
        or query.rank != runtime.rank
        or tuple(query.hca_names) != tuple(runtime.hca_names)
    ):
        raise ValueError("RoCE query differs from established runtime")
    if invocation:
        raise ValueError("RoCE invocation belongs in query")
    payload = TUNING.encode_query(query)

    def jobs(config, device):
        return (
            CompileJob.create(
                "ignition.components.roce._preparation:compile_roce",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, device):
        from ignition.preparation.persistent import active_core_storage

        programs = compile_roce(payload, device.ordinal)
        gather = programs["gather"]
        storage = active_core_storage()
        # _prepare_resources allocates persistent RoCE alignment and padded-gather
        # scratch; keep those mutable buffers out of any active transient pool.
        with nullcontext() if storage is None else storage.retained_storage():
            runtime._prepare_resources(_dtypes(query), padded_gather=True)
        return _PreparedRoce(
            runtime,
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, torch.dtype)
            },
            gather,
            {
                key[1]: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] == "twoshot"
            },
            programs.get("varlen"),
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] in _scatter_gather_operations()
            },
            {
                key[1]: value
                for key, value in programs.items()
                if isinstance(key, tuple) and key[0] == "ring2"
            },
            {
                key: value
                for key, value in programs.items()
                if isinstance(key, tuple)
                and key[0] in _ring_scatter_gather_operations(include_rsag=True)
            },
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _device=runtime.device,
    )


def query_from_runtime(
    runtime,
    *,
    surface,
    call,
    topology,
    peer_hosts,
    hca_names=None,
):
    """Build the RoCE query for an established runtime; ``hca_count`` is the runtime's rail count."""
    setup = {
        "threads": runtime._threads,
        "slots": runtime._layout.slots,
        "flag_stride": runtime._layout.flag_stride,
        "hca_count": runtime.rail_count,
        # Chunk-flag capacity of the two-shot path; 0 when the runtime has none.
        "pipe_chunks": runtime._layout.max_chunks if runtime.pipe_bytes else 0,
        # Chunk-flag capacity of the variable-length all-gather; 0 without one.
        "varlen_chunks": runtime._layout.varlen_max_chunks
        if runtime.max_varlen_bytes
        else 0,
        # 4-rank closed-ring two-step split-buffer all-reduce support.
        "ring2": bool(
            runtime.world_size == 4 and runtime.ring and not runtime.ring_open
        ),
    }
    if getattr(runtime, "ring_rs_ag", False):
        setup["ring_rs_ag"] = True
        if getattr(runtime, "ring_rsag_allreduce", False):
            setup["ring_rsag_allreduce"] = True
    return RoceQuery(
        surface=surface,
        world_size=runtime.world_size,
        rank=runtime.rank,
        topology=topology,
        peer_hosts=tuple(peer_hosts),
        hca_names=tuple(runtime.hca_names if hca_names is None else hca_names),
        call=FrozenMapping(call),
        setup=FrozenMapping(setup),
    )


__all__ = [
    "plan",
    "prepared_call",
    "prepared_gather_call",
    "prepared_gather_shards_call",
    "prepared_reduce_scatter_call",
    "prepared_varlen_call",
    "query_from_runtime",
]
