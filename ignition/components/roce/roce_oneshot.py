# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted from local-inference-lab/flashinfer commit 52fc207a4342840f2422349f9f7cbba14054195e
# with local ABI 15 64-bit sequence and closed-ring addend/2D-gather extensions
# (paired with local-inference-lab/flashinfer#349 and #354;
# flashinfer/experimental/b12x/comm/roce; see NOTICE and helios/licenses/FlashInfer.txt).

"""RoCEnante: RoCE all-reduce and all-gather runtime for multi-node tensor parallelism.

Designed for DGX Spark clusters, whose integrated GPU can read pinned host
memory in place and whose ConnectX-7 can RDMA-write into the same memory.
Each rank owns one pinned region (see ``helios/src/execution/roce_proxy/``); every all-reduce is
one kernel launch.  Messages below ``pipe_threshold`` take the one-shot path:
stage the input, ring the proxy thread, wait for every peer's RDMA-written
payload, and reduce in fixed rank order.  Larger messages (with ``pipe_bytes``
set) take the pipelined two-shot path (``_twoshot_cute.py``): a reduce-scatter
and an all-gather in chunks, so each rank sends ``2 (world - 1) / world`` of the
message instead of ``world - 1`` copies, and staging, the wire and the
reduction overlap.  Both paths produce the same bits.  With ``max_varlen_bytes``
set, ``all_gather_varlen`` streams contributions whose byte counts the device
supplies at run time (``_varlen_cute.py``), so a captured graph can gather
data of a length it learns only when it replays.

Runtime constraints:

* one all-reduce in flight per runtime (single channel, one stream);
* one-shot all-reduce messages up to ``max_size`` bytes, two-shot ones up to
  ``pipe_bytes`` (16-byte aligned tensors), all-gather shards up to
  ``max_gather_bytes``, and variable-length contributions up to
  ``max_varlen_bytes``, all multiples of 16 bytes;
* every rank of the exchange group must construct the runtime collectively;
* every peer payload is striped across all configured HCAs, with a completion
  flag per stripe so the GPU consumes the slot only after every HCA delivered.
"""

from __future__ import annotations

import contextlib
import ipaddress
import logging
import operator
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from . import (
    _allgather_cute,
    _ring2_cute,
    _ring_scatter_gather_cute,
    _scatter_gather_cute,
    _twoshot_cute,
    _varlen_cute,
)
from ._oneshot_cute import PACK_BYTES, get_launcher
from ._proxy import MAX_LANES, Layout, Proxy, load as _load_proxy_library
from ._routes import MAX_RAILS, local_endpoints, plan_routes, relay_plan

logger = logging.getLogger(__name__)

# Bumped when the adapter-visible surface (constructor keywords, methods, their
# semantics) changes incompatibly; integrations pin the value they were built for.
API_VERSION = 1
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SUPPORTED_WORLD_SIZES = tuple(range(2, 17))
DEFAULT_MAX_SIZE = 2 * 1024 * 1024
DEFAULT_MAX_GATHER_BYTES = 16 * 1024 * 1024
DEFAULT_THREADS = 512
DEFAULT_BLOCKS = 8
# Closed-ring 1-hop dual-direction reduce-scatter / shard-gather (KIND_RING_RS / KIND_RING_AG).
# Measured on 4x DGX Spark GB10 2x200GbE closed ring:
# - KIND_RING_AG (zero-copy proxy forwarding) beats 2-hop gather_shards from 256 KiB up (+12%..+33%);
# - KIND_RING_RS (3 GPU reduction hops) crosses over between 2 MiB and 4 MiB (+16%..+32% at >= 4 MiB).
DEFAULT_RING_RS_MIN_BYTES = 4 * 1024 * 1024
DEFAULT_RING_AG_MIN_BYTES = 256 * 1024
DEFAULT_RING_CHUNK_BYTES = 128 * 1024
# Two-shot (pipelined reduce-scatter + all-gather) defaults, measured on DGX
# Sparks behind one 200 GbE switch: 4 blocks and 128 KiB shard chunks reach
# about 96% of the wire from 16 MiB up at 2, 3 and 4 ranks (more blocks or
# larger chunks lose up to 10%).  Two-shot overtakes one-shot at about 2 MiB
# on two ranks and 1 MiB on more, where one-shot's extra copies dominate.
DEFAULT_PIPE_BLOCKS = 4
DEFAULT_PIPE_CHUNK_BYTES = 128 * 1024
# Variable-length all-gather defaults (see benchmarks/experimental/b12x/benchmark_roce_varlen.py).
DEFAULT_VARLEN_BLOCKS = 4
DEFAULT_VARLEN_CHUNK_BYTES = 256 * 1024


def default_pipe_threshold(
    world_size: int, *, ring: bool = False, ring_open: bool = False
) -> int:
    """Smallest all-reduce that takes the two-shot path by default.

    Returns ``2 MiB`` for 2 ranks, ``256 KiB`` for non-ring or open-chain 4-rank
    topologies, ``768 KiB`` for 4-rank closed rings, and ``1 MiB`` otherwise.
    On a 4-rank closed ring (``ring=True, ring_open=False``), 1-hop ``ring2``
    beats two-shot through ``640 KiB`` and crosses over near ``~700 KiB``, so
    this returns ``768 KiB`` for ``ring2``-eligible ``bfloat16`` all-reduces;
    non-``ring2`` all-reduces (``float16``, ``float32``, odd-pack ``bfloat16``,
    or plans without a ``ring2`` launcher) still switch to two-shot at
    ``256 KiB`` unless ``pipe_threshold`` was passed explicitly.
    """
    if world_size == 2:
        return 2 << 20
    if world_size == 4:
        if ring and not ring_open:
            return 768 << 10
        return 256 << 10
    return 1 << 20


DEFAULT_GID_INDEX = 3
_MAX_GID_INDEX = 255
_INFINIBAND_ROOT = Path("/sys/class/infiniband")
# Devices one rank may open (a switchless DGX Spark ring uses all four functions of
# its two cabled ports); each peer is reached over at most MAX_RAILS of them.
MAX_HCAS = 4
# Reliable queue pairs per rail. Two-shot and variable-length chunks rotate over them, so one peer
# and rail keeps several QPs' writes in flight; one-shot uses the first.
DEFAULT_LANES = 4
# Polls of a peer flag before the kernel gives up (each poll is a system-scope
# load of host memory, roughly a microsecond): about 20 s.
DEFAULT_SPIN_LIMIT = 20_000_000
_SLOT_ALIGNMENT = 4096
_DTYPE_NAMES = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def _validate_gid_index(gid_index: int, *, source: str = "gid_index") -> int:
    """Validate an integer GID index in ``0.._MAX_GID_INDEX`` (rejecting bool/float/str)."""
    if isinstance(gid_index, bool):
        raise TypeError(f"{source} must be an int, not bool")
    try:
        idx = operator.index(gid_index)
    except TypeError as exc:
        raise TypeError(
            f"{source} must be an int, got {type(gid_index).__name__}"
        ) from exc
    if not 0 <= idx <= _MAX_GID_INDEX:
        raise ValueError(f"{source} must be in 0..{_MAX_GID_INDEX}, got {idx}")
    return idx


def _validate_hca_name(name: str) -> str:
    """Validate that ``name`` is a single RDMA device basename, not a path."""
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise ValueError(f"invalid RDMA device name {name!r}")
    return name


def _port1_active(dev: Path) -> bool:
    """True when ``dev`` reports port 1 in the exact ACTIVE state in sysfs."""
    try:
        state = (dev / "ports" / "1" / "state").read_text().strip()
    except OSError:
        return False
    _, _, label = state.partition(":")
    return (label or state).strip() == "ACTIVE"


def _is_ipv4_mapped_gid(text: str) -> bool:
    """True when ``text`` is a non-zero IPv4-mapped IPv6 GID (``::ffff:a.b.c.d``)."""
    try:
        mapped = ipaddress.IPv6Address(text.strip()).ipv4_mapped
    except ValueError:
        return False
    return mapped is not None and not mapped.is_unspecified


def _has_populated_gid(dev: Path, index: int) -> bool:
    """True when port 1 has a valid non-zero GID address at ``index``."""
    if not 0 <= index <= _MAX_GID_INDEX:
        return False
    try:
        text = (dev / "ports" / "1" / "gids" / str(index)).read_text().strip()
        addr = ipaddress.IPv6Address(text)
    except (OSError, ValueError):
        return False
    if addr.is_unspecified:
        return False
    return addr.ipv4_mapped is None or not addr.ipv4_mapped.is_unspecified


def _has_rocev2_ipv4_gid(dev: Path, index: int) -> bool:
    """True when port 1 advertises an IPv4-mapped RoCE v2 GID at ``index``."""
    if not 0 <= index <= _MAX_GID_INDEX:
        return False
    port = dev / "ports" / "1"
    try:
        gid_type = (port / "gid_attrs" / "types" / str(index)).read_text().strip()
        if gid_type.casefold() != "roce v2":
            return False
        gid_text = (port / "gids" / str(index)).read_text()
    except OSError:
        return False
    return _is_ipv4_mapped_gid(gid_text)


def _select_rocev2_ipv4_gid_index(
    dev: Path,
    *,
    preferred: int = DEFAULT_GID_INDEX,
) -> Optional[int]:
    """Return ``preferred`` if it holds a RoCE v2 IPv4 GID, else the lowest index that does."""
    if _has_rocev2_ipv4_gid(dev, preferred):
        return preferred
    gids_dir = dev / "ports" / "1" / "gids"
    try:
        entries = list(gids_dir.iterdir())
    except OSError:
        return None
    indices: list[int] = []
    for entry in entries:
        name = entry.name
        if not (name.isascii() and name.isdigit()):
            continue
        idx = int(name)
        if name != str(idx) or idx == preferred or idx > _MAX_GID_INDEX:
            continue
        indices.append(idx)
    for idx in sorted(indices):
        if _has_rocev2_ipv4_gid(dev, idx):
            return idx
    return None


def _discover_hcas_with_gids(
    gid_index: Optional[int] = None,
    *,
    root: Optional[Path] = None,
) -> tuple[tuple[str, int], ...]:
    """Discover active port-1 RDMA devices and their GID indices, at most ``MAX_HCAS``.

    When ``gid_index`` is given, every active device with a populated GID at that
    index is selected. Otherwise each active device prefers ``DEFAULT_GID_INDEX``
    when it holds a RoCE v2 IPv4-mapped GID, else its lowest RoCE v2 IPv4-mapped
    GID index; if no active device advertises a RoCE v2 IPv4-mapped GID, falls back
    to active devices with a populated GID at ``DEFAULT_GID_INDEX``.
    """
    sysfs_root = _INFINIBAND_ROOT if root is None else root
    target = (
        None
        if gid_index is None
        else _validate_gid_index(gid_index, source="gid_index")
    )
    try:
        devices = sorted(sysfs_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()
    active = [dev for dev in devices if _port1_active(dev)]
    if target is not None:
        found = [
            (dev.name, target) for dev in active if _has_populated_gid(dev, target)
        ]
        return tuple(found[:MAX_HCAS])
    rocev2_ipv4: list[tuple[str, int]] = []
    for dev in active:
        selected = _select_rocev2_ipv4_gid_index(dev)
        if selected is not None:
            rocev2_ipv4.append((dev.name, selected))
            if len(rocev2_ipv4) == MAX_HCAS:
                break
    if rocev2_ipv4:
        return tuple(rocev2_ipv4)
    fallback = [
        (dev.name, DEFAULT_GID_INDEX)
        for dev in active
        if _has_populated_gid(dev, DEFAULT_GID_INDEX)
    ]
    return tuple(fallback[:MAX_HCAS])


def _discover_hcas_for_gid_indices(
    gid_indices: tuple[int, ...],
    *,
    root: Path,
) -> tuple[str, ...]:
    """Discover active port-1 HCAs matching an explicit positional ``gid_indices`` override."""
    if not gid_indices:
        return tuple(
            name for name, _ in _discover_hcas_with_gids(gid_index=None, root=root)
        )
    unique_gids = set(gid_indices)
    if len(unique_gids) == 1:
        only_gid = gid_indices[0]
        return tuple(
            name for name, _ in _discover_hcas_with_gids(gid_index=only_gid, root=root)
        )
    auto_names = tuple(
        name for name, _ in _discover_hcas_with_gids(gid_index=None, root=root)
    )
    if len(auto_names) == len(gid_indices) and all(
        _has_populated_gid(root / name, gid)
        for name, gid in zip(auto_names, gid_indices)
    ):
        return auto_names
    try:
        devices = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()
    candidates = [
        dev
        for dev in devices
        if _port1_active(dev) and any(_has_populated_gid(dev, g) for g in unique_gids)
    ][:MAX_HCAS]
    names = tuple(dev.name for dev in candidates)
    if len(names) == len(gid_indices) and not all(
        _has_populated_gid(dev, gid) for dev, gid in zip(candidates, gid_indices)
    ):
        raise ValueError(
            f"active RDMA devices {names} do not have populated GIDs at "
            f"gid_indices {gid_indices}; pass hca_names explicitly"
        )
    return names


def _resolve_hcas_and_gids(
    hca_names: Optional[Sequence[str]] = None,
    gid_index: Optional[int] = None,
    gid_indices: Optional[Sequence[int]] = None,
    *,
    root: Optional[Path] = None,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Resolve HCA names and aligned per-HCA GID indices for a RoCE runtime.

    Precedence for GID selection: explicit ``gid_indices`` > explicit ``gid_index``
    > per-HCA RoCE v2 IPv4 scan.
    """
    sysfs_root = _INFINIBAND_ROOT if root is None else root
    if hca_names is not None and isinstance(hca_names, (str, bytes)):
        raise TypeError("hca_names must be a sequence of device names, not str/bytes")

    if gid_indices is not None:
        if isinstance(gid_indices, (str, bytes)):
            raise TypeError("gid_indices must be a sequence of ints")
        per_hca_override: Optional[tuple[int, ...]] = tuple(
            _validate_gid_index(g, source="gid_indices") for g in gid_indices
        )
        explicit_gid: Optional[int] = None
    else:
        per_hca_override = None
        explicit_gid = (
            _validate_gid_index(gid_index, source="gid_index")
            if gid_index is not None
            else None
        )

    if hca_names:
        resolved_names = tuple(_validate_hca_name(n) for n in hca_names)[:MAX_HCAS]
        discovered_gids: Optional[tuple[int, ...]] = None
    elif per_hca_override is not None:
        resolved_names = _discover_hcas_for_gid_indices(
            per_hca_override, root=sysfs_root
        )
        discovered_gids = None
    else:
        pairs = _discover_hcas_with_gids(
            gid_index=explicit_gid,
            root=sysfs_root,
        )
        resolved_names = tuple(name for name, _ in pairs)
        discovered_gids = tuple(gid for _, gid in pairs)

    if not resolved_names:
        raise RuntimeError("no active RDMA device found for the RoCE all-reduce")

    if per_hca_override is not None:
        if len(per_hca_override) != len(resolved_names):
            raise ValueError(
                f"gid_indices has {len(per_hca_override)} entries for {len(resolved_names)} HCAs"
            )
        return resolved_names, per_hca_override

    if explicit_gid is not None:
        return resolved_names, (explicit_gid,) * len(resolved_names)

    if discovered_gids is not None:
        return resolved_names, discovered_gids

    per_hca_gids = tuple(
        gid
        if (gid := _select_rocev2_ipv4_gid_index(sysfs_root / name)) is not None
        else DEFAULT_GID_INDEX
        for name in resolved_names
    )
    return resolved_names, per_hca_gids


def default_gid_index() -> int:
    """Return the first active HCA's RoCE v2 IPv4 GID index (falling back to 3).

    When multiple HCAs hold RoCE v2 IPv4 GIDs at different indices, this returns
    the first HCA's index; ``RoceOneshotAllReduce`` resolves a per-HCA tuple.
    """

    discovered = _discover_hcas_with_gids()
    return discovered[0][1] if discovered else DEFAULT_GID_INDEX


def discover_hcas(gid_index: Optional[int] = None) -> tuple[str, ...]:
    """Return the RDMA devices to open, at most four.

    When ``gid_index`` is specified, every active device with a populated GID at
    that index is used; otherwise each active device selects its RoCE v2
    IPv4-mapped GID (preferring ``DEFAULT_GID_INDEX``, else its lowest matching
    index), falling back to a populated ``DEFAULT_GID_INDEX`` when no RoCE v2
    IPv4 GID exists. Each peer is then reached over at most two of them (rails);
    see ``_routes``.
    """

    explicit_gid = (
        None
        if gid_index is None
        else _validate_gid_index(gid_index, source="gid_index")
    )
    return tuple(name for name, _ in _discover_hcas_with_gids(gid_index=explicit_gid))


def is_supported(device: torch.device | int | str | None = None) -> bool:
    """True on an integrated GPU with at least one active RDMA device.

    The kernel reads pinned host memory in place, which needs an integrated
    (unified-memory) GPU such as the DGX Spark GB10.
    """

    if not torch.cuda.is_available():
        return False
    index = (
        torch.cuda.current_device() if device is None else torch.device(device).index
    )
    props = torch.cuda.get_device_properties(index if index is not None else 0)
    if not getattr(props, "is_integrated", False):
        return False
    try:
        return len(discover_hcas()) > 0
    except ValueError:
        return False


def _normalize_device(device: torch.device | int | str) -> torch.device:
    """Coerce an int, string, or device into a CUDA ``torch.device`` with an index."""
    if isinstance(device, int):
        device = torch.device("cuda", device)
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("RoCE all-reduce requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _capture_id(stream: torch.cuda.Stream) -> int:
    """CUDA's id of the capture ``stream`` is in, 0 when it is not capturing.

    Two captures are distinct even on the same stream, and one capture can be
    joined by several streams; the id identifies the capture itself.
    """

    from cuda.bindings import runtime as cudart

    info = cudart.cudaStreamGetCaptureInfo(stream.cuda_stream)
    if info[0] != cudart.cudaError_t.cudaSuccess:
        return 0
    if info[1] != cudart.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive:
        return 0
    return int(info[2])


def _align_up(value: int, alignment: int) -> int:
    """Round ``value`` up to a multiple of ``alignment``."""
    return (int(value) + alignment - 1) // alignment * alignment


def _grid_blocks(size_packs: int, threads: int, max_blocks: int) -> int:
    """Choose a power-of-two grid with about two 16-byte packs per thread."""
    packs_per_block = 2 * int(threads)
    required = max(1, (int(size_packs) + packs_per_block - 1) // packs_per_block)
    return min(1 << (required - 1).bit_length(), int(max_blocks))


def _exchange(local: object, group: ProcessGroup) -> list[object]:
    """All-gather one picklable object from every rank of ``group``."""
    gathered: list[object] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, local, group=group)
    return gathered


def _diff_setup_configs(
    reference: dict[str, Any], peer: dict[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """Return protocol-config keys that differ or are missing on either side."""
    return {
        k: (reference.get(k), peer.get(k))
        for k in sorted(set(reference) | set(peer))
        if k not in reference or k not in peer or peer[k] != reference[k]
    }


class RoceOneshotAllReduce:
    """One-shot RDMA all-reduce over the DGX Spark 200 GbE fabric."""

    algorithm = "rocenante"

    def __init__(
        self,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_size: int = DEFAULT_MAX_SIZE,
        max_gather_bytes: int = DEFAULT_MAX_GATHER_BYTES,
        hca_names: Optional[Sequence[str]] = None,
        gid_index: Optional[int] = None,
        gid_indices: Optional[Sequence[int]] = None,
        threads: int = DEFAULT_THREADS,
        blocks: int = DEFAULT_BLOCKS,
        pipe_bytes: int = 0,
        pipe_threshold: Optional[int] = None,
        pipe_blocks: int = DEFAULT_PIPE_BLOCKS,
        pipe_chunk_bytes: int = DEFAULT_PIPE_CHUNK_BYTES,
        region_allocator: Optional[Callable[[int], torch.Tensor]] = None,
        max_varlen_bytes: int = 0,
        varlen_blocks: int = DEFAULT_VARLEN_BLOCKS,
        varlen_chunk_bytes: int = DEFAULT_VARLEN_CHUNK_BYTES,
        ring: bool = False,
        ring_open: bool = False,
        ring_rsag_allreduce: bool = False,
        lanes: Optional[int] = None,
        relay: Optional[bool] = None,
        spin_limit: int = DEFAULT_SPIN_LIMIT,
        traffic_class: int = 0,
    ) -> None:
        """Allocate the pinned region, build and connect the proxy, and start it.

        ``lanes`` (default ``DEFAULT_LANES``) is the number of reliable queue
        pairs per rail, 1 through ``MAX_LANES``; every rank must select the same
        count.

        ``relay`` (default on) relays two-shot all-gather chunks through
        cable partners when the ranks form pairs joined by direct cables (``_routes.relay_plan``);
        on any other fabric it has no effect. Results are the same bit for bit either way. Every
        rank must select the same value.

        ``spin_limit`` (default ``DEFAULT_SPIN_LIMIT``) bounds peer-flag polls
        before a kernel faults. ``traffic_class`` (default ``0``) sets the IP
        DSCP/ECN byte on every queue pair.

        ``ring=True`` connects only neighbors in rank order (2..16 ranks),
        forwarding other writes through bounded native RDMA mailboxes along
        the shorter path. ``ring_open=True`` is the same transport over a line in
        rank order: rank 0 and the last rank have one neighbor each and share
        no link, and every write to a non-neighbor is forwarded toward it along
        the line. Every rank must select the same mode. The proxy owns
        about 2 MiB of additional registered host memory per rank in the world
        (16.1 MiB at eight ranks), allocated at setup.
        This is a software relay, not ConnectX hardware hairpin forwarding.

        ``pipe_bytes`` (default 0: none) sizes the pipelined two-shot path, which
        serves all-reduces of at least ``pipe_threshold`` bytes (default
        ``default_pipe_threshold(world, ring=ring, ring_open=ring_open)``, with
        non-``ring2`` dtypes/shapes on 4-rank closed rings switching at
        ``256 KiB`` unless ``pipe_threshold`` is passed explicitly) up to
        ``pipe_bytes``, and any message above ``max_size``; smaller messages
        keep the one-shot (or ``ring2``) path, whose latency is lower.

        ``max_varlen_bytes`` (default 0: none) is the largest contribution of one
        rank to ``all_gather_varlen``; the region then holds two receive rows of
        that size per rank (the operation alternates them).  Contributions
        stream in chunks of at least ``varlen_chunk_bytes`` through a grid of
        ``varlen_blocks``.

        ``region_allocator(nbytes)``, when given, supplies the pinned region: a
        CPU ``uint8`` tensor of at least ``nbytes`` registered with CUDA at the
        same device address (for example a runtime package's mapped host
        storage, which a native runtime restores at that address and drives
        from ``native_description``).  The runtime zeroes it.
        """
        if type(ring) is not bool or type(ring_open) is not bool:
            raise TypeError("ring and ring_open must be booleans")
        if type(ring_rsag_allreduce) is not bool:
            raise TypeError("ring_rsag_allreduce must be a boolean")
        if ring and ring_open:
            raise ValueError("ring and ring_open exclude each other")
        self.ring = ring
        self.ring_open = ring_open
        self.device = _normalize_device(device)
        self.rank = dist.get_rank(group=exchange_group)
        self.world_size = dist.get_world_size(group=exchange_group)
        self._group = exchange_group
        if (ring or ring_open) and not 2 <= self.world_size <= 16:
            raise ValueError("experimental ring requires 2..16 ranks")
        self._closed = False
        self._lock = threading.Lock()
        self._proxy: Optional[Proxy] = None
        self._gather_buffers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._align_buffers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._stream_event = torch.cuda.Event()
        self._capture_event = torch.cuda.Event()
        self._last_stream: Optional[torch.cuda.Stream] = None
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._capture_id = 0
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"unsupported RoCE all-reduce world size {self.world_size}; "
                f"supported sizes are {SUPPORTED_WORLD_SIZES}"
            )
        if int(max_size) < PACK_BYTES:
            raise ValueError("max_size must hold at least one 16-byte pack")
        if int(threads) % 32 != 0 or int(threads) < 32 or int(threads) > 1024:
            raise ValueError("threads must be a multiple of 32 between 32 and 1024")
        if int(blocks) < 1 or int(blocks) & (int(blocks) - 1) != 0:
            # The kernels find the last arriving block with a modulo of a
            # free-running 32-bit counter, which survives the counter wrap only
            # for a power-of-two block count.
            raise ValueError("blocks must be a positive power of two")
        if int(pipe_blocks) < 1 or int(pipe_blocks) & (int(pipe_blocks) - 1) != 0:
            raise ValueError("pipe_blocks must be a positive power of two")
        if int(pipe_bytes) < 0 or int(pipe_bytes) % PACK_BYTES != 0:
            raise ValueError("pipe_bytes must be a non-negative multiple of 16")
        if int(pipe_chunk_bytes) < PACK_BYTES:
            raise ValueError("pipe_chunk_bytes must hold at least one pack")
        if int(max_varlen_bytes) < 0 or int(max_varlen_bytes) % PACK_BYTES != 0:
            raise ValueError("max_varlen_bytes must be a non-negative multiple of 16")
        if int(varlen_blocks) < 1 or int(varlen_blocks) & (int(varlen_blocks) - 1) != 0:
            raise ValueError("varlen_blocks must be a positive power of two")
        if int(varlen_chunk_bytes) < PACK_BYTES:
            raise ValueError("varlen_chunk_bytes must hold at least one pack")
        self.max_size = int(max_size)
        self.max_gather_bytes = int(max_gather_bytes)
        self.pipe_bytes = int(pipe_bytes)
        self._pipe_threshold_explicit = pipe_threshold is not None
        self.pipe_threshold = (
            default_pipe_threshold(
                self.world_size, ring=self.ring, ring_open=self.ring_open
            )
            if pipe_threshold is None
            else int(pipe_threshold)
        )
        self._pipe_blocks = int(pipe_blocks)
        self._pipe_chunk_packs = int(pipe_chunk_bytes) // PACK_BYTES
        self._threads = int(threads)
        self._blocks = int(blocks)
        self._counter_classes = self._blocks.bit_length()
        self.ring_rs_ag = bool(
            self.ring
            and not self.ring_open
            and self.world_size >= 3
            and self.pipe_bytes > 0
        )
        self._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
        self._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
        self._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
        self.ring_rsag_allreduce = bool(ring_rsag_allreduce and self.ring_rs_ag)
        self.spin_limit = int(spin_limit)
        self.traffic_class = int(traffic_class)
        self.lanes = DEFAULT_LANES if lanes is None else int(lanes)
        if not 1 <= self.lanes <= MAX_LANES:
            raise ValueError(f"lanes must be 1..{MAX_LANES}, got {self.lanes}")
        self.relay = True if relay is None else bool(relay)
        # The relay plan in effect (``Proxy.set_relay``), or None.
        self.relay_plan: Optional[list[int]] = None
        self.hca_names: tuple[str, ...] = ()
        self.gid_indices: tuple[int, ...] = ()
        self.gid_index: int = DEFAULT_GID_INDEX
        # Stripes per peer; set from every rank's devices once they are exchanged.
        self.rail_count = 0
        self.routes: list[list[tuple[int, int]]] = []

        slot_bytes = _align_up(
            max(self.max_size, self.max_gather_bytes), _SLOT_ALIGNMENT
        )
        self._layout = Layout(
            self.world_size,
            slot_bytes,
            _align_up(self.pipe_bytes, _SLOT_ALIGNMENT),
            _align_up(int(max_varlen_bytes), _SLOT_ALIGNMENT),
        )
        self._slot_bytes = slot_bytes
        self.max_varlen_bytes = int(max_varlen_bytes)
        self._varlen_blocks = int(varlen_blocks)
        # Chunks large enough that a full contribution fits the proxy's chunk flags.
        self._varlen_chunk_packs = max(
            int(varlen_chunk_bytes) // PACK_BYTES,
            -(
                -self._layout.varlen_bytes
                // PACK_BYTES
                // self._layout.varlen_max_chunks
            ),
        )

        with torch.cuda.device(self.device):
            # Pinned, zero-initialised: flags and the control record start at 0
            # and the first sequence number is 1.
            if region_allocator is None:
                self._region = torch.zeros(
                    self._layout.total_bytes, dtype=torch.uint8, pin_memory=True
                )
            else:
                region = region_allocator(self._layout.total_bytes)
                if (
                    region.device.type != "cpu"
                    or region.dtype != torch.uint8
                    or region.numel() < self._layout.total_bytes
                    or not region.is_contiguous()
                    or region.data_ptr() % _SLOT_ALIGNMENT
                ):
                    raise ValueError(
                        "region_allocator must return a contiguous, page-aligned CPU "
                        f"uint8 tensor of at least {self._layout.total_bytes} bytes"
                    )
                self._region = region[: self._layout.total_bytes]
                self._region.zero_()
            # Four u64 sequence words precede u32 arrival counters. Stage and
            # tail arrivals have one counter per power-of-two launch grid;
            # pipelined and variable-length paths have per-chunk counters.
            self._counters = torch.zeros(
                32
                + 4
                * (
                    3 * self._counter_classes
                    + 2 * self._layout.max_chunks
                    + 1
                    + self._layout.varlen_max_chunks
                    + 1
                ),
                dtype=torch.uint8,
                device=self.device,
            )
            self._counters_u64 = self._counters[:32].view(torch.uint64)
        host_ptr = self._region.data_ptr()
        if host_ptr % 8 != 0 or self._region.storage_offset() % 8 != 0:
            raise ValueError("RoCE region must be 8-byte aligned for ABI 15 64-bit control words")
        device_ptr = self._device_pointer(host_ptr)
        if device_ptr != host_ptr:
            raise RuntimeError(
                "RoCE all-reduce needs host pointers that are directly device "
                "accessible (integrated GPU with unified addressing)"
            )
        self._recv_base = host_ptr + self._layout.recv_off
        self._flag_base = host_ptr + self._layout.flag_off
        self._send_base = host_ptr + self._layout.send_off
        self._ctrl_base = host_ptr + self._layout.ctrl_off
        # ABI 15 stores seq/error as u64 and diagnostics at bytes 0x30..0x3b.
        ctrl_offset = self._layout.ctrl_off
        self._ctrl_u64 = self._region[ctrl_offset : ctrl_offset + 16].view(torch.uint64)
        self._ctrl_u32 = self._region[ctrl_offset : ctrl_offset + 64].view(torch.uint32)
        self._error_word = self._ctrl_u64[1:2]
        # NumPy views keep per-launch health checks on host memory.
        self._ctrl_u64_np = self._ctrl_u64.numpy()
        self._ctrl_u32_np = self._ctrl_u32.numpy()
        self._epoch_address = self._counters.data_ptr()
        self._poison_address = self._epoch_address + 8
        # Collectives execute one at a time in strict sequence order on this
        # runtime, so oneshot and ring2 step-1 safely share the monotonic u64
        # block-wake word at byte 16.
        self._oneshot_ready_address = self._epoch_address + 16
        self._ring2_step1_ready_address = self._epoch_address + 16
        self._ring2_step2_ready_address = self._epoch_address + 24
        self._pipe_counter_address = (
            self._epoch_address + 32 + 8 * self._counter_classes
        )
        self._varlen_counter_address = self._pipe_counter_address + 4 * (
            2 * self._layout.max_chunks + 1
        )
        self._ring2_stage2_counter_base = self._varlen_counter_address + 4 * (
            self._layout.varlen_max_chunks + 1
        )

        error: Optional[str] = None
        try:
            self.hca_names, self.gid_indices = _resolve_hcas_and_gids(
                hca_names=hca_names,
                gid_index=gid_index,
                gid_indices=gid_indices,
            )
            self.gid_index = self.gid_indices[0]
            self._proxy = Proxy(
                world_size=self.world_size,
                rank=self.rank,
                hca_names=self.hca_names,
                gid_index=self.gid_indices,
                region_ptr=host_ptr,
                region_bytes=self._layout.total_bytes,
                slot_bytes=slot_bytes,
                pipe_bytes=self._layout.pipe_bytes,
                varlen_bytes=self._layout.varlen_bytes,
                ring=ring,
                ring_open=self.ring_open,
                lanes=self.lanes,
                traffic_class=self.traffic_class,
            )
            blob = self._proxy.local_blob()
            endpoints = local_endpoints(
                self.hca_names, self.gid_indices, root=_INFINIBAND_ROOT
            )
        except Exception as exc:  # noqa: BLE001 - reported collectively below
            error = str(exc)
            blob = b""
            endpoints = ()
        # Every rank publishes the configuration the protocol depends on; the
        # ranks must agree exactly, and all of them see the same verdict.
        config = {
            "api_version": API_VERSION,
            "proxy_abi": _load_proxy_library().roce_abi_version()
            if error is None
            else None,
            "world_size": self.world_size,
            "ring": self.ring,
            "ring_open": self.ring_open,
            "max_rails": MAX_RAILS,
            "lanes": self.lanes,
            "relay": self.relay,
            "traffic_class": self._proxy.traffic_class if error is None else None,
            "slot_bytes": slot_bytes,
            "slots": self._layout.slots,
            "flag_stride": self._layout.flag_stride,
            "max_size": self.max_size,
            "max_gather_bytes": self.max_gather_bytes,
            "spin_limit": self.spin_limit,
            "threads": self._threads,
            "blocks": self._blocks,
            "pipe_bytes": self.pipe_bytes,
            "pipe_threshold": self.pipe_threshold,
            "pipe_threshold_non_ring2": self._pipe_threshold_for(ring2_eligible=False),
            "pipe_blocks": self._pipe_blocks,
            "pipe_chunk_packs": self._pipe_chunk_packs,
            "ring_chunk_packs": self._ring_chunk_packs,
            "max_chunks": self._layout.max_chunks,
            "varlen_bytes": self._layout.varlen_bytes,
            "varlen_blocks": self._varlen_blocks,
            "varlen_chunk_packs": self._varlen_chunk_packs,
        }
        statuses = _exchange((error, blob, config, endpoints), exchange_group)
        failures = [
            f"rank {i}: {s[0]}" for i, s in enumerate(statuses) if s[0] is not None
        ]
        if not failures:
            reference = statuses[0][2]
            for i, s in enumerate(statuses):
                differing = _diff_setup_configs(reference, s[2])
                if differing:
                    failures.append(
                        f"rank {i} configuration differs from rank 0: {differing}"
                    )
        if failures:
            self.close()
            raise RuntimeError("RoCE all-reduce setup failed: " + "; ".join(failures))
        try:
            all_endpoints = [s[3] for s in statuses]
            self.rail_count = min(MAX_RAILS, *(len(e) for e in all_endpoints))
            self.routes = plan_routes(
                all_endpoints,
                self.rank,
                self.rail_count,
                ring=self.ring,
                ring_open=self.ring_open,
            )
            self._proxy.connect([s[1] for s in statuses], self.routes)
            if self.relay and not (self.ring or self.ring_open):
                self.relay_plan = relay_plan(all_endpoints, self.rank, self.rail_count)
            if self.relay_plan is not None:
                self._proxy.set_relay(self.relay_plan)
            self._proxy.start()
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        verdicts = _exchange(error, exchange_group)
        failures = [f"rank {i}: {v}" for i, v in enumerate(verdicts) if v is not None]
        if failures:
            self.close()
            raise RuntimeError("RoCE all-reduce connect failed: " + "; ".join(failures))
        if self.rank == 0:
            gid_label = (
                str(self.gid_index)
                if len(set(self.gid_indices)) == 1
                else ",".join(str(g) for g in self.gid_indices)
            )
            logger.info(
                "RoCEnante ready: world=%d hcas=%s rails=%d lanes=%d relay=%s gid_index=%s max_size=%d traffic_class=%d",
                self.world_size,
                ",".join(self.hca_names),
                self.rail_count,
                self.lanes,
                "on" if self.relay_plan is not None else "off",
                gid_label,
                self.max_size,
                self._proxy.traffic_class,
            )
        logger.debug(
            "RoCEnante rank %d routes (peer: [(local, remote) HCA per rail]): %s",
            self.rank,
            {
                p: [(self.hca_names[l], r) for l, r in links]
                for p, links in enumerate(self.routes)
                if links
            },
        )

    @staticmethod
    def _device_pointer(host_ptr: int) -> int:
        """Device address of pinned host memory (``cudaHostGetDevicePointer``)."""
        from cuda.bindings import runtime as cudart

        err, ptr = cudart.cudaHostGetDevicePointer(host_ptr, 0)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaHostGetDevicePointer failed: {err}")
        return int(ptr)

    @classmethod
    def from_exchange_group(
        cls,
        *,
        exchange_group: ProcessGroup,
        device: torch.device | int | str,
        max_size: int = DEFAULT_MAX_SIZE,
        eager_buffer_bytes: Optional[int] = None,
        max_gather_bytes: int = DEFAULT_MAX_GATHER_BYTES,
        ring: bool = False,
        ring_open: bool = False,
        **_ignored: Any,
    ) -> "RoceOneshotAllReduce":
        """Mirror ``comm.pcie.AllReduce.from_exchange_group``; PCIe-only knobs are ignored."""

        capacity = max(int(max_size), int(eager_buffer_bytes or 0))
        return cls(
            exchange_group=exchange_group,
            device=device,
            max_size=capacity,
            max_gather_bytes=max_gather_bytes,
            ring=ring,
            ring_open=ring_open,
        )

    @classmethod
    def from_process_group(
        cls,
        *,
        process_group: ProcessGroup,
        device: torch.device | int | str,
        max_size: int = DEFAULT_MAX_SIZE,
        max_input_bytes: Optional[int] = None,
        ring: bool = False,
        ring_open: bool = False,
        **_ignored: Any,
    ) -> "RoceOneshotAllReduce":
        """Build a runtime from a process group used for both rank identity and the setup exchange."""
        capacity = max(int(max_size), int(max_input_bytes or 0))
        return cls(
            exchange_group=process_group,
            device=device,
            max_size=capacity,
            ring=ring,
            ring_open=ring_open,
        )

    # -- policy -----------------------------------------------------------------

    @property
    def supports_all_peer_auxiliary(self) -> bool:
        """True: one-shot and two-shot all-reduce support fused addends."""
        return True

    @property
    def supports_gated_all_gather(self) -> bool:
        """True: direct all-gather supports device-side barrier-free gating."""
        return True

    @property
    def supports_ring_rs_addend(self) -> bool:
        """True when closed-ring 1-hop reduce-scatter fuses ``addend`` in-kernel.

        Probed by downstream Hyperflare/Flare MoE reduce-scatter callers to
        enable fused ``routed + shared`` closed-ring reduce-scatter instead of
        materializing an unfused ``inp + addend`` temporary.
        """
        return bool(getattr(self, "ring_rs_ag", False))

    def should_allreduce(self, inp: torch.Tensor) -> bool:
        """Eligible: contiguous CUDA tensor of a supported dtype, 16-byte total size within ``max_size``.

        The decision depends only on dtype, shape, contiguity and size, which
        tensor-parallel ranks share, never on the pointer value; a closed runtime
        raises rather than declining, so no rank can silently fall back alone.
        """

        if self._closed or self._proxy is None:
            raise RuntimeError("RoCE runtime is closed")
        if inp.dtype not in SUPPORTED_DTYPES or not inp.is_cuda:
            return False
        if inp.device != self.device or not inp.is_contiguous():
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            0 < nbytes <= max(self.max_size, self.pipe_bytes)
            and nbytes % PACK_BYTES == 0
        )

    def _pipe_threshold_for(self, *, ring2_eligible: bool = True) -> int:
        """Effective two-shot byte threshold for an all-reduce call."""
        threshold = self.pipe_threshold
        if (
            not ring2_eligible
            and self._supports_ring2()
            and not getattr(self, "_pipe_threshold_explicit", False)
            and threshold
            == default_pipe_threshold(
                self.world_size, ring=self.ring, ring_open=self.ring_open
            )
        ):
            return default_pipe_threshold(self.world_size)
        return threshold

    def _uses_pipe(self, nbytes: int, *, ring2_eligible: bool = True) -> bool:
        """True when an all-reduce of ``nbytes`` takes the two-shot path (rank-uniform)."""
        threshold = self._pipe_threshold_for(ring2_eligible=ring2_eligible)
        return (
            0 < self.pipe_bytes
            and (nbytes > self.max_size or nbytes >= threshold)
            and nbytes <= self.pipe_bytes
        )

    def _supports_ring2(self) -> bool:
        """True when this runtime is a 4-rank closed ring supporting 2-step all-reduce."""
        return self.world_size == 4 and self.ring and not self.ring_open

    def _can_use_ring2(self, dtype: torch.dtype, nbytes: int) -> bool:
        """True when ``(dtype, nbytes)`` satisfies 2-step ring2 kernel preconditions."""
        return (
            self._supports_ring2()
            and dtype == torch.bfloat16
            and 0 < nbytes <= self._slot_bytes
            and nbytes % (2 * PACK_BYTES) == 0
        )

    def _uses_ring2(self, dtype: torch.dtype, nbytes: int) -> bool:
        """True when an all-reduce of ``dtype`` and ``nbytes`` takes the 2-step ring path."""
        return self._can_use_ring2(dtype, nbytes) and not self._uses_pipe(
            nbytes, ring2_eligible=True
        )

    def _pipe_geometry(self, nbytes: int) -> tuple[int, int]:
        """(chunk_packs, chunks) splitting each shard of an ``nbytes`` message."""
        shard = -(-(nbytes // PACK_BYTES) // self.world_size)
        chunk_packs = max(self._pipe_chunk_packs, -(-shard // self._layout.max_chunks))
        return chunk_packs, -(-shard // chunk_packs)

    def _uses_ring_rs_ag(self, nbytes: int, operation: str = "ring_rs") -> bool:
        """True when a closed ring can dispatch 1-hop KIND_RING_RS / KIND_RING_AG / KIND_RING_RSAG."""
        if not getattr(self, "ring_rs_ag", False):
            return False
        min_bytes = (
            self._ring_ag_min_bytes
            if operation in ("ring_ag", "gather_shards")
            else self._ring_rs_min_bytes
        )
        return nbytes >= min_bytes and nbytes % (2 * self.world_size * PACK_BYTES) == 0

    def _ring_pipe_geometry(self, nbytes: int) -> tuple[int, int]:
        """(chunk_packs, chunks) for 1-hop dual-direction ring ops with ``(W-1)*chunks <= max_chunks``."""
        half_shard = (nbytes // PACK_BYTES) // (2 * self.world_size)
        raw_max = self._layout.max_chunks // (self.world_size - 1)
        # Prefer a multiple of self.lanes (e.g., 20 instead of 21 for W=4, lanes=4) so chunks
        # balance evenly across QPs and stay aligned to power-of-two transfer boundaries.
        lanes = max(1, int(self.lanes))
        max_ring_chunks = (raw_max // lanes) * lanes if raw_max >= lanes else raw_max
        min_packs = -(-half_shard // max_ring_chunks)
        # Round up to 64 KiB (4096 packs) when above 64 KiB so stripes align with NIC/page boundaries.
        if min_packs > 4096:
            min_packs = ((min_packs + 4095) // 4096) * 4096
        chunk_packs = max(
            1,
            min(
                half_shard,
                max(self._ring_chunk_packs, min_packs),
            ),
        )
        chunks = -(-half_shard // chunk_packs)
        return chunk_packs, chunks

    # -- channels / streams (single channel runtime) ---------------------------

    def prepare_channels(self, channel_ids: Sequence[str]) -> None:
        """No-op: the runtime has a single channel."""
        return None

    def for_stream(self, stream: object = None, *, channel_id: Optional[str] = None):
        """Return this runtime; the collectives take ``stream`` per call."""
        return self

    # -- compilation ------------------------------------------------------------

    def _launcher_key(self, dtype: torch.dtype) -> tuple[object, ...]:
        """Cache key of the all-reduce launcher for ``dtype``."""
        return (
            _DTYPE_NAMES[dtype],
            self.world_size,
            self.rank,
            self._threads,
            self._layout.slots,
            self._layout.flag_stride,
            self.rail_count,
            self.device.index,
        )

    def _twoshot_launcher_key(self, dtype: torch.dtype) -> tuple[object, ...]:
        """Cache key of the two-shot all-reduce launcher for ``dtype``."""
        return (
            _DTYPE_NAMES[dtype],
            self.world_size,
            self.rank,
            self._threads,
            self._layout.flag_stride,
            self.rail_count,
            self._layout.max_chunks,
            self.device.index,
        )

    def _varlen_launcher_key(self) -> tuple[object, ...]:
        """Cache key of the variable-length all-gather launcher."""
        return (
            self.world_size,
            self.rank,
            self._threads,
            self._layout.flag_stride,
            self.rail_count,
            self._layout.varlen_max_chunks,
            self.device.index,
        )

    def _gather_launcher_key(self) -> tuple[object, ...]:
        """Cache key of the all-gather launcher."""
        return (
            self.world_size,
            self.rank,
            self._threads,
            self._layout.slots,
            self._layout.flag_stride,
            self.rail_count,
            self.device.index,
        )

    def _counter_addresses(self, blocks: int) -> tuple[int, int]:
        """Stage and tail counter addresses for one power-of-two grid size."""
        counter_class = int(blocks).bit_length() - 1
        stage = self._epoch_address + 32 + 4 * counter_class
        tail = self._epoch_address + 32 + 4 * (self._counter_classes + counter_class)
        return stage, tail

    def _ring2_stage2_counter_address(self, blocks: int) -> int:
        """Step-2 staging counter address for one power-of-two grid size."""
        counter_class = int(blocks).bit_length() - 1
        return self._ring2_stage2_counter_base + 4 * counter_class

    def _prepare_resources(
        self,
        dtypes: Sequence[torch.dtype] = (torch.bfloat16,),
        *,
        padded_gather: bool = False,
    ) -> None:
        """Compile the launchers for ``dtypes`` and allocate scratch ahead of capture.

        Always allocates the two ``max_size`` alignment buffers.  The padded
        all-gather scratch (``max_gather_bytes`` plus ``world_size`` times that)
        is allocated only with ``padded_gather=True`` or on first eager use, so
        a workload whose shards have 16-byte rows never pays for it.
        Compilation and allocation are refused inside a capture.
        """

        with torch.cuda.device(self.device):
            for dtype in dtypes:
                get_launcher(*self._launcher_key(dtype))
                if self._supports_ring2() and dtype == torch.bfloat16:
                    _ring2_cute.get_launcher(*self._launcher_key(dtype))
                if self.pipe_bytes:
                    _twoshot_cute.get_launcher(*self._twoshot_launcher_key(dtype))
                    for operation in _scatter_gather_cute.OPERATIONS:
                        _scatter_gather_cute.get_launcher(
                            operation, *self._twoshot_launcher_key(dtype)
                        )
                    if self.ring_rs_ag:
                        ring_ops = (
                            _ring_scatter_gather_cute.OPERATIONS
                            if self.ring_rsag_allreduce
                            else tuple(
                                op
                                for op in _ring_scatter_gather_cute.OPERATIONS
                                if op != "ring_rsag"
                            )
                        )
                        for operation in ring_ops:
                            _ring_scatter_gather_cute.get_launcher(
                                operation, *self._twoshot_launcher_key(dtype)
                            )
            _allgather_cute.get_launcher(*self._gather_launcher_key())
            if self.max_varlen_bytes:
                _varlen_cute.get_launcher(*self._varlen_launcher_key())
            self._aligned_scratch(0, self._region[:PACK_BYTES])
            if padded_gather:
                self._gather_scratch(PACK_BYTES)

    # -- execution ----------------------------------------------------------------

    def all_reduce(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        stream: object = None,
        channel_id: Optional[str] = None,
        peer_input_ptrs: Optional[Sequence[int]] = None,
        plan,
    ) -> torch.Tensor:
        """Run a published prepared RoCE all-reduce."""
        del channel_id, peer_input_ptrs
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(plan, "comm.roce", self.device)
        if prepared.runtime is not self:
            raise ValueError("RoCE plan belongs to another runtime")
        return self._run_prepared_all_reduce(
            inp, prepared=prepared, out=out, addend=addend, stream=stream
        )

    def _run_prepared_all_reduce(
        self,
        inp: torch.Tensor,
        *,
        prepared: object,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Run a materialized launcher during priming or once the plan is published."""
        with self._lock:
            self.check_health()
            if not self.should_allreduce(inp):
                raise ValueError(
                    "input is not eligible for the RoCE one-shot all-reduce"
                )
            if out is not None and (
                out.shape != inp.shape
                or out.dtype != inp.dtype
                or out.device != inp.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    "out must be a contiguous tensor on the input's device matching the input"
                )
            if addend is not None and (
                addend.shape != inp.shape
                or addend.dtype != inp.dtype
                or addend.device != inp.device
                or not addend.is_contiguous()
            ):
                raise ValueError(
                    "addend must be a contiguous tensor on the input's device matching the input"
                )
            self._launcher_key(inp.dtype)
            nbytes = inp.numel() * inp.element_size()
            context = (
                torch.cuda.stream(stream) if stream is not None else _nullcontext()
            )
            with torch.cuda.device(self.device), context:
                # Capture state belongs to the target stream, so query it here.
                capturing = torch.cuda.is_current_stream_capturing()
                if capturing and inp.dtype not in prepared.reduce_launchers:
                    raise RuntimeError(
                        "RoCE all-reduce dtype was not prepared for CUDA graph capture"
                    )
                try:
                    launcher = prepared.reduce_launchers[inp.dtype]
                except KeyError as exc:
                    raise ValueError(
                        "RoCE all-reduce dtype differs from preparation"
                    ) from exc
                if out is None:
                    out = torch.empty_like(inp)
                ring2_launcher = getattr(prepared, "ring2_launchers", {}).get(inp.dtype)
                ring2_eligible = ring2_launcher is not None and self._can_use_ring2(
                    inp.dtype, nbytes
                )
                if self._uses_pipe(nbytes, ring2_eligible=ring2_eligible):
                    self._launch_twoshot(
                        inp, out, nbytes, prepared, capturing, addend=addend
                    )
                elif ring2_eligible:
                    self._order_stream(capturing)
                    src = inp
                    if inp.data_ptr() % PACK_BYTES != 0:
                        src = self._aligned_scratch(0, inp)
                        src.copy_(inp)
                    dst = (
                        out
                        if out.data_ptr() % PACK_BYTES == 0
                        else self._aligned_scratch(1, out)
                    )
                    if addend is None:
                        addend_ptr = src.data_ptr()
                        has_addend = 0
                    elif addend.data_ptr() % PACK_BYTES == 0:
                        addend_ptr = addend.data_ptr()
                        has_addend = 1
                    else:
                        src = inp + addend
                        addend_ptr = src.data_ptr()
                        has_addend = 0
                    grid_blocks = 1 if nbytes <= 16384 else min(4, self._blocks)
                    stage1_counter, tail_counter = self._counter_addresses(grid_blocks)
                    stage2_counter = self._ring2_stage2_counter_address(grid_blocks)
                    ring2_launcher(
                        src.data_ptr(),
                        addend_ptr,
                        dst.data_ptr(),
                        has_addend,
                        nbytes // PACK_BYTES,
                        nbytes,
                        self._recv_base,
                        self._flag_base,
                        self._send_base,
                        self._ctrl_base,
                        self._slot_bytes,
                        self._epoch_address,
                        stage1_counter,
                        stage2_counter,
                        tail_counter,
                        self._ring2_step1_ready_address,
                        self._ring2_step2_ready_address,
                        self._poison_address,
                        self.spin_limit,
                        grid_blocks,
                    )
                    if dst is not out:
                        out.copy_(dst)
                else:
                    self._order_stream(capturing)
                    src = inp
                    addend_address = 0
                    if addend is not None:
                        if (
                            inp.data_ptr() % PACK_BYTES == 0
                            and addend.data_ptr() % PACK_BYTES == 0
                        ):
                            addend_address = addend.data_ptr()
                        else:
                            src = self._aligned_scratch(0, inp)
                            torch.add(inp, addend, out=src)
                    elif inp.data_ptr() % PACK_BYTES != 0:
                        src = self._aligned_scratch(0, inp)
                        src.copy_(inp)
                    dst = (
                        out
                        if out.data_ptr() % PACK_BYTES == 0
                        else self._aligned_scratch(1, out)
                    )
                    grid_blocks = _grid_blocks(
                        nbytes // PACK_BYTES, self._threads, self._blocks
                    )
                    stage_counter, tail_counter = self._counter_addresses(grid_blocks)
                    launcher(
                        src.data_ptr(),
                        dst.data_ptr(),
                        nbytes // PACK_BYTES,
                        nbytes,
                        self._recv_base,
                        self._flag_base,
                        self._send_base,
                        self._ctrl_base,
                        self._slot_bytes,
                        self._epoch_address,
                        stage_counter,
                        tail_counter,
                        self._oneshot_ready_address,
                        self._poison_address,
                        self.spin_limit,
                        grid_blocks,
                        addend_address=addend_address,
                    )
                    if dst is not out:
                        out.copy_(dst)
                self._mark_stream(capturing)
        if not capturing:
            self.check_health()
        return out

    def _launch_twoshot(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
        nbytes: int,
        prepared: object,
        capturing: bool,
        *,
        addend: Optional[torch.Tensor] = None,
    ) -> None:
        """Launch the pipelined two-shot (or 1-hop closed-ring RS+AG) all-reduce."""
        if (
            getattr(self, "ring_rsag_allreduce", False)
            and self._uses_ring_rs_ag(nbytes)
            and ("ring_rsag", inp.dtype) in getattr(prepared, "ring_sg_launchers", {})
        ):
            launcher = prepared.ring_sg_launchers[("ring_rsag", inp.dtype)]
            self._launch_pipelined(
                launcher,
                inp,
                out,
                nbytes,
                capturing,
                addend=addend,
                ring_bidir=True,
            )
            return
        try:
            launcher = prepared.twoshot_launchers[inp.dtype]
        except KeyError as exc:
            raise ValueError("RoCE two-shot dtype differs from preparation") from exc
        self._launch_pipelined(launcher, inp, out, nbytes, capturing, addend=addend)

    def _launch_pipelined(
        self,
        launcher,
        inp: torch.Tensor,
        out: torch.Tensor,
        nbytes: int,
        capturing: bool,
        *,
        col_row_packs: Optional[int] = None,
        addend: Optional[torch.Tensor] = None,
        ring_bidir: bool = False,
    ) -> None:
        """Launch one pipelined kernel (two-shot, reduce-scatter, shard gather, or ring bidir)."""
        if (
            inp.data_ptr() % PACK_BYTES
            or out.data_ptr() % PACK_BYTES
            or (addend is not None and addend.data_ptr() % PACK_BYTES)
        ):
            # The alignment scratch is sized for one-shot messages only.
            raise ValueError("RoCE pipelined collectives need 16-byte aligned tensors")
        chunk_packs, chunks = (
            self._ring_pipe_geometry(nbytes)
            if ring_bidir
            else self._pipe_geometry(nbytes)
        )
        base = self._region.data_ptr()
        self._order_stream(capturing)
        args = (
            inp.data_ptr(),
            out.data_ptr(),
            nbytes // PACK_BYTES,
            nbytes,
            chunk_packs,
            chunks,
            base + self._layout.pipe_send_off,
            base + self._layout.pipe_recv_off,
            base + self._layout.pipe_flag_off,
            self._layout.shard_cap,
            self._ctrl_base,
            self._epoch_address,
            self._pipe_counter_address,
            self._poison_address,
            self.spin_limit,
            self._pipe_blocks,
        )
        if col_row_packs is not None:
            if addend is not None:
                launcher(*args, col_row_packs, addend_address=addend.data_ptr())
            else:
                launcher(*args, col_row_packs)
        elif addend is not None:
            launcher(*args, addend_address=addend.data_ptr())
        else:
            launcher(*args)

    # -- reduce-scatter and shard gather ------------------------------------------

    def _shards_rows(self, inp: torch.Tensor, nbytes: int) -> bool:
        """Rank-uniform eligibility of a row-sharded pipelined operation over an ``nbytes`` message.

        The operand's rows (its first dimension) are split into ``world_size`` equal
        contiguous shards; every row must hold whole 16-byte packs so each shard
        starts on a pack.  Like ``should_allreduce``, this depends on dtype, shape,
        contiguity and size only, never on the pointer value.
        """
        if self._closed or self._proxy is None:
            raise RuntimeError("RoCE runtime is closed")
        if not self.pipe_bytes or inp.dtype not in SUPPORTED_DTYPES or not inp.is_cuda:
            return False
        if inp.device != self.device or not inp.is_contiguous() or inp.dim() == 0:
            return False
        row_bytes = inp[0].numel() * inp.element_size() if inp.shape[0] else 0
        return (
            0 < nbytes <= self.pipe_bytes
            and row_bytes > 0
            and row_bytes % PACK_BYTES == 0
        )

    def should_reduce_scatter(self, inp: torch.Tensor) -> bool:
        """Eligible: a whole message whose rows divide into ``world_size`` shards within ``pipe_bytes``."""
        nbytes = inp.numel() * inp.element_size()
        return self._shards_rows(inp, nbytes) and inp.shape[0] % self.world_size == 0

    def should_gather_shards(self, inp: torch.Tensor) -> bool:
        """Eligible: one rank's shard whose ``world_size``-fold gathered message fits ``pipe_bytes``."""
        nbytes = inp.numel() * inp.element_size() * self.world_size
        return self._shards_rows(inp, nbytes)

    def reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        stream: object = None,
        plan,
    ) -> torch.Tensor:
        """Run a published prepared RoCE reduce-scatter: ``out`` is this rank's shard of the sum.

        The sum of every rank's ``inp`` is split along dimension 0 into
        ``world_size`` equal shards, rank ``r`` keeping shard ``r``.  When the
        pipelined two-shot reduce-scatter path runs, it uses single-rounding
        FP32 accumulation in rank order, so a following ``gather_shards``
        reproduces ``all_reduce``'s bits.  On closed rings
        (``ring=True, ring_open=False, world_size >= 3``) for eligible messages
        at or above ``DEFAULT_RING_RS_MIN_BYTES`` (4 MiB), the 1-hop
        bidirectional ring kernel (``KIND_RING_RS``, op kind 7) runs instead:
        it executes hop-by-hop ``dtype``-rounded ring reduction, which is
        cross-rank bit-exact and matches ``KIND_RING_RSAG`` (op kind 9)
        bit-for-bit after ``gather_shards``, and matches single-rounding
        rank-order FP32 ``KIND_TWOSHOT`` within standard floating-point
        tolerance.  ``inp`` must satisfy ``should_reduce_scatter``.
        """
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(plan, "comm.roce", self.device)
        if prepared.runtime is not self:
            raise ValueError("RoCE plan belongs to another runtime")
        return self._run_prepared_reduce_scatter(
            inp, prepared=prepared, out=out, addend=addend, stream=stream
        )

    def gather_shards(
        self,
        inp: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        plan,
        col_row_bytes: int = 0,
    ) -> torch.Tensor:
        """Run a published prepared RoCE shard gather: ``out`` is every rank's ``inp`` along dimension 0.

        When ``col_row_bytes`` is positive, each rank's shard is viewed as rows of
        ``col_row_bytes`` bytes (16-byte aligned) and concatenated along the row width
        directly into ``out`` (equivalent to ``view(W, rows, row_bytes).transpose(0, 1).contiguous()``)
        with zero intermediate copy.
        """
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(plan, "comm.roce", self.device)
        if prepared.runtime is not self:
            raise ValueError("RoCE plan belongs to another runtime")
        return self._run_prepared_gather_shards(
            inp, prepared=prepared, out=out, stream=stream, col_row_bytes=col_row_bytes
        )

    def _run_prepared_sharded(
        self,
        operation: str,
        inp: torch.Tensor,
        shape: tuple[int, ...],
        nbytes: int,
        *,
        prepared: object,
        out: Optional[torch.Tensor],
        addend: Optional[torch.Tensor] = None,
        stream: object,
        col_row_bytes: int = 0,
    ) -> torch.Tensor:
        """Run a materialized reduce-scatter or shard-gather launcher over an ``nbytes`` message."""
        if addend is not None:
            if operation != "reduce_scatter":
                raise ValueError("addend is supported only for reduce_scatter")
            if (
                addend.shape != inp.shape
                or addend.dtype != inp.dtype
                or addend.device != inp.device
                or not addend.is_contiguous()
            ):
                raise ValueError(
                    "addend must be a contiguous tensor on the input's device matching the input"
                )
        col_row_packs = 0
        if col_row_bytes:
            if operation != "gather_shards":
                raise ValueError("col_row_bytes is supported only for gather_shards")
            shard_bytes = inp.numel() * inp.element_size()
            if (
                col_row_bytes < 0
                or col_row_bytes % PACK_BYTES != 0
                or shard_bytes % col_row_bytes != 0
            ):
                raise ValueError(
                    f"col_row_bytes ({col_row_bytes}) must be a positive 16-byte-aligned divisor of shard size ({shard_bytes})"
                )
            col_row_packs = col_row_bytes // PACK_BYTES
        with self._lock:
            self.check_health()
            if out is None:
                out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
            elif col_row_bytes:
                expected_elems = inp.numel() * self.world_size
                if (
                    out.numel() != expected_elems
                    or out.dtype != inp.dtype
                    or out.device != inp.device
                    or not out.is_contiguous()
                ):
                    raise ValueError(
                        f"out must be a contiguous tensor on the input's device with {expected_elems} elements"
                    )
            elif (
                tuple(out.shape) != shape
                or out.dtype != inp.dtype
                or out.device != inp.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be a contiguous tensor on the input's device of shape {shape}"
                )
            context = (
                torch.cuda.stream(stream) if stream is not None else _nullcontext()
            )
            with torch.cuda.device(self.device), context:
                capturing = torch.cuda.is_current_stream_capturing()
                ring_op = "ring_rs" if operation == "reduce_scatter" else "ring_ag"
                ring_launcher = (
                    getattr(prepared, "ring_sg_launchers", {}).get((ring_op, inp.dtype))
                    if self._uses_ring_rs_ag(nbytes, ring_op)
                    else None
                )
                launch_kwargs = {"col_row_packs": col_row_packs}
                if addend is not None:
                    launch_kwargs["addend"] = addend
                if ring_launcher is not None:
                    self._launch_pipelined(
                        ring_launcher,
                        inp,
                        out,
                        nbytes,
                        capturing,
                        ring_bidir=True,
                        **launch_kwargs,
                    )
                else:
                    launcher = getattr(prepared, "scatter_gather_launchers", {}).get(
                        (operation, inp.dtype)
                    )
                    if launcher is None:
                        raise ValueError(
                            f"RoCE {operation} of {inp.dtype} was not prepared"
                        )
                    self._launch_pipelined(
                        launcher,
                        inp,
                        out,
                        nbytes,
                        capturing,
                        **launch_kwargs,
                    )
                self._mark_stream(capturing)
        if not capturing:
            self.check_health()
        return out

    def _run_prepared_reduce_scatter(
        self,
        inp: torch.Tensor,
        *,
        prepared: object,
        out: Optional[torch.Tensor] = None,
        addend: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        if not self.should_reduce_scatter(inp):
            raise ValueError("input is not eligible for the RoCE reduce-scatter")
        shape = (inp.shape[0] // self.world_size, *inp.shape[1:])
        return self._run_prepared_sharded(
            "reduce_scatter",
            inp,
            shape,
            inp.numel() * inp.element_size(),
            prepared=prepared,
            out=out,
            addend=addend,
            stream=stream,
        )

    def _run_prepared_gather_shards(
        self,
        inp: torch.Tensor,
        *,
        prepared: object,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        col_row_bytes: int = 0,
    ) -> torch.Tensor:
        if not self.should_gather_shards(inp):
            raise ValueError("input is not eligible for the RoCE shard gather")
        shape = (inp.shape[0] * self.world_size, *inp.shape[1:])
        return self._run_prepared_sharded(
            "gather_shards",
            inp,
            shape,
            inp.numel() * inp.element_size() * self.world_size,
            prepared=prepared,
            out=out,
            stream=stream,
            col_row_bytes=col_row_bytes,
        )

    def _aligned_scratch(self, which: int, like: torch.Tensor) -> torch.Tensor:
        """16-byte-aligned device scratch shaped like ``like`` (input 0, output 1).

        Allocated by ``prepare`` (two ``max_size`` buffers); a first use under
        CUDA graph capture is refused.
        """

        if self._align_buffers is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "RoCE all-reduce alignment scratch must be allocated before CUDA graph "
                    "capture; call prepare() first"
                )
            self._align_buffers = (
                torch.empty(self.max_size, dtype=torch.uint8, device=self.device),
                torch.empty(self.max_size, dtype=torch.uint8, device=self.device),
            )
        nbytes = like.numel() * like.element_size()
        return self._align_buffers[which][:nbytes].view(like.dtype).view(like.shape)

    def _order_stream(self, capturing: bool) -> None:
        """Make the current stream wait for the previous collective's stream.

        The runtime has one epoch, one doorbell and two transport slots, so
        collectives must execute in launch order even across streams.  Under
        capture, cross-stream switches wait on ``_capture_event`` (never on the
        eager ``_stream_event``), and distinct captures are told apart by CUDA's
        capture id so consecutive captures may use different streams.
        """

        current = torch.cuda.current_stream(self.device)
        if capturing:
            capture_id = _capture_id(current)
            if capture_id == 0:
                raise RuntimeError("active CUDA graph capture returned capture id 0")
            if self._capture_stream is None or capture_id != self._capture_id:
                self._capture_id = capture_id
                self._capture_stream = current
                self._last_stream = None
            elif current != self._capture_stream:
                current.wait_event(self._capture_event)
                self._capture_stream = current
            return
        if self._last_stream is not None and current != self._last_stream:
            current.wait_event(self._stream_event)

    def _mark_stream(self, capturing: bool) -> None:
        """Record the ordering event on the current stream after a launch."""

        current = torch.cuda.current_stream(self.device)
        if capturing:
            self._capture_event.record(current)
        else:
            self._stream_event.record(current)
            self._last_stream = current

    def check_health(self) -> None:
        """Raise if the proxy thread died or a kernel wait timed out.

        Cheap (two host memory reads); call it after graph replays, which
        cannot check inline.
        """

        if self._proxy is not None and self._proxy.failed():
            raise RuntimeError(f"RoCE proxy failed: {self._proxy.error()}")
        failed_seq = int(self._ctrl_u64_np[1])
        if failed_seq != 0:
            peer = int(self._ctrl_u32_np[12])
            hca = int(self._ctrl_u32_np[13])
            if int(self._ctrl_u32_np[14]) == _varlen_cute.ERROR_KIND_INVALID_COUNT:
                raise RuntimeError(
                    f"RoCE variable-length all-gather at sequence {failed_seq} received "
                    f"an unusable byte count for rank {peer} (not a multiple of 16, or "
                    "above the call's limit); every rank stopped before sending, and "
                    "the runtime is poisoned"
                )
            raise RuntimeError(
                f"RoCE collective on rank {self.rank} timed out waiting for rank "
                f"{peer}, HCA {hca}, at sequence {failed_seq}; the runtime is "
                f"poisoned (its epoch stopped at {failed_seq - 1}, later launches "
                "do nothing) and rank data is no longer trustworthy"
            )

    def native_description(self) -> dict[str, Any]:
        """What a native runtime needs to rebuild this rank's transport over the same memory.

        The region and the device counters must be restored at their recorded
        addresses and zeroed, so every rank starts again at sequence 1 with
        empty flags.  ``hca_names``, ``gid_index`` and the per-peer ``routes``
        (local HCA index, peer HCA index per rail) are the ones this setup
        verified; a restoring host must expose the same devices.  The proxy
        ABI pins the region layout and the doorbell protocol.  The kernel's
        64-bit error word is ``ctrl_offset + 8`` in the 8192-byte control page.
        Device counters begin with four u64 words (epoch, poison, block-wake /
        ring step-1 ready, ring step-2 ready), followed by u32 arrival counters
        at byte 32.

        ``ring`` and ``ring_open`` record the neighbor transport mode. A
        restoring runtime must call ``roce_enable_ring`` (ring) or
        ``roce_enable_ring_open`` (line) before exchanging connection blobs when
        the matching value is set; its private relay buffers are newly
        allocated, not restored graph data.

        ``lanes`` is the number of queue pairs per rail the restoring runtime must
        create (the ``roce_create`` lane count); every rank uses the same value.

        ``relay_plan``, when not ``None``, is the all-gather relay plan the restoring runtime must
        pass to ``roce_set_relay`` after ``roce_connect`` and before ``roce_start``.
        """
        if self._proxy is None:
            raise RuntimeError("RoCE runtime is closed")
        layout = self._layout
        return {
            "proxy_abi": _load_proxy_library().roce_abi_version(),
            "world_size": self.world_size,
            "rank": self.rank,
            "ring": self.ring,
            "ring_open": self.ring_open,
            "region": {
                "address": self._region.data_ptr(),
                "nbytes": layout.total_bytes,
            },
            "counters": {
                "address": self._counters.data_ptr(),
                "nbytes": self._counters.numel() * self._counters.element_size(),
            },
            "slot_bytes": self._slot_bytes,
            "pipe_bytes": layout.pipe_bytes,
            "varlen_bytes": layout.varlen_bytes,
            "ctrl_offset": layout.ctrl_off,
            "hca_names": list(self.hca_names),
            "gid_index": self.gid_index,
            "gid_indices": list(self.gid_indices),
            "traffic_class": self._proxy.traffic_class,
            "rails": self.rail_count,
            "lanes": self.lanes,
            "relay_plan": None if self.relay_plan is None else list(self.relay_plan),
            "routes": [[list(link) for link in links] for links in self.routes],
        }

    @property
    def poisoned(self) -> bool:
        """True once a wait timed out or the proxy failed; the runtime cannot be reused."""

        return (self._proxy is not None and self._proxy.failed()) or int(
            self._ctrl_u64_np[1]
        ) != 0

    # -- all-gather ---------------------------------------------------------------

    @staticmethod
    def _normalize_dim(inp: torch.Tensor, dim: int) -> int:
        """Map a negative ``dim`` to its positive index."""
        if dim < 0:
            dim += inp.dim()
        return dim

    def should_all_gather(self, inp: torch.Tensor, dim: int = -1) -> bool:
        """Eligible: contiguous CUDA tensor of any dtype, concat along dim 0 or the last dim.

        16-byte-aligned rows take the direct-layout kernel; anything else goes
        through a padded contiguous gather plus a torch reshape, so shape never
        forces a fallback to another backend.
        """

        if self._closed or self._proxy is None:
            raise RuntimeError("RoCE runtime is closed")
        if not inp.is_cuda or inp.dim() == 0:
            return False
        if inp.device != self.device or not inp.is_contiguous():
            return False
        if inp.is_complex() or inp.is_sparse or inp.dtype == torch.bool:
            return False
        dim = self._normalize_dim(inp, dim)
        if dim not in (0, inp.dim() - 1):
            return False
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.max_gather_bytes

    def _direct_gather_layout(self, inp: torch.Tensor, dim: int) -> bool:
        """True when ``inp`` can be gathered straight into the concatenated layout (16-byte rows and pointer)."""
        nbytes = inp.numel() * inp.element_size()
        if nbytes % PACK_BYTES != 0 or inp.data_ptr() % PACK_BYTES != 0:
            return False
        return dim == 0 or (inp.shape[-1] * inp.element_size()) % PACK_BYTES == 0

    def all_gather(
        self,
        inp: torch.Tensor,
        *,
        dim: int = -1,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        stream: object = None,
        plan,
    ) -> torch.Tensor:
        """Run a published prepared RoCE all-gather."""
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(plan, "comm.roce", self.device)
        if prepared.runtime is not self:
            raise ValueError("RoCE plan belongs to another runtime")
        return self._run_prepared_all_gather(
            inp, prepared=prepared, dim=dim, out=out, gate=gate, stream=stream
        )

    @property
    def group(self):
        """Process group used for RoCE collective coordination."""
        return self._group

    @property
    def region(self):
        """RDMA-registered shared host/device staging region."""
        return self._region

    @property
    def region_numel(self) -> int:
        """Byte size of the RDMA-registered staging region."""
        return int(self._region.numel()) if self._region is not None else 0

    def run_prepared_all_gather(
        self,
        inp: torch.Tensor,
        *,
        prepared: object,
        dim: int = -1,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Public priming entry point for a materialized RoCE all-gather state."""
        return self._run_prepared_all_gather(
            inp, prepared=prepared, dim=dim, out=out, gate=gate, stream=stream
        )

    def run_prepared_all_gather_varlen(
        self,
        source: torch.Tensor,
        counts: torch.Tensor,
        *,
        prepared: object,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Public priming entry point for a materialized RoCE varlen all-gather state."""
        return self._run_prepared_all_gather_varlen(
            source, counts, prepared=prepared, out=out, stream=stream
        )

    def _run_prepared_all_gather(
        self,
        inp: torch.Tensor,
        *,
        prepared: object,
        dim: int = -1,
        out: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Run a materialized gather launcher during priming or once the plan is published."""
        with self._lock:
            self.check_health()
            if not self.should_all_gather(inp, dim):
                raise ValueError("input is not eligible for the RoCE all-gather")
            dim = self._normalize_dim(inp, dim)
            shape = list(inp.shape)
            shape[dim] *= self.world_size
            if out is not None and (
                list(out.shape) != shape
                or out.dtype != inp.dtype
                or out.device != inp.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    "out must be a contiguous tensor on the input's device of the gathered shape"
                )
            if gate is not None and (
                not gate.is_cuda
                or gate.device != self.device
                or gate.dtype != torch.int32
                or gate.numel() != 1
                or not gate.is_contiguous()
                or gate.data_ptr() % 4 != 0
            ):
                raise ValueError(
                    "gated RoCE all-gather requires a contiguous 4-byte aligned 1-element int32 CUDA gate"
                )
            gate_address = 0 if gate is None else gate.data_ptr()
            context = (
                torch.cuda.stream(stream) if stream is not None else _nullcontext()
            )
            with torch.cuda.device(self.device), context:
                capturing = torch.cuda.is_current_stream_capturing()
                # Both paths stage the shard contiguously and only the reader is
                # strided, so ranks may take different paths for one collective.
                direct = self._direct_gather_layout(inp, dim) and (
                    out is None or out.data_ptr() % PACK_BYTES == 0
                )
                if gate is not None and not direct:
                    raise ValueError(
                        "gated RoCE all-gather requires a 16-byte aligned direct layout"
                    )
                if direct:
                    if out is None:
                        out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
                    nbytes = inp.numel() * inp.element_size()
                    row_packs = (
                        nbytes // PACK_BYTES
                        if dim == 0
                        else (inp.shape[-1] * inp.element_size()) // PACK_BYTES
                    )
                    self._order_stream(capturing)
                    self._launch_gather(
                        prepared.gather_launcher,
                        inp.data_ptr(),
                        out.data_ptr(),
                        nbytes,
                        row_packs,
                        gate_address=gate_address,
                    )
                    self._mark_stream(capturing)
                    return out
                # Padded path: pad each shard to a whole number of packs, gather
                # contiguously into fixed scratch, then let torch produce the
                # requested layout.
                nbytes = inp.numel() * inp.element_size()
                padded = _align_up(nbytes, PACK_BYTES)
                self._order_stream(capturing)
                staged, gathered = self._gather_scratch(padded)
                staged[:nbytes].copy_(inp.reshape(-1).view(torch.uint8))
                self._launch_gather(
                    prepared.gather_launcher,
                    staged.data_ptr(),
                    gathered.data_ptr(),
                    padded,
                    padded // PACK_BYTES,
                    gate_address=gate_address,
                )
                stacked = (
                    gathered.view(self.world_size, padded)[:, :nbytes]
                    .reshape(-1)
                    .view(inp.dtype)
                    .reshape(self.world_size, *inp.shape)
                )
                result = stacked.movedim(0, dim).reshape(shape)
                if out is None:
                    out = result.contiguous()
                else:
                    out.copy_(result)
                self._mark_stream(capturing)
                return out

    def _gather_scratch(self, padded: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fixed device scratch for the padded all-gather path, allocated once.

        ``prepare(padded_gather=True)`` or the first eager padded gather
        allocates it; a first use under CUDA graph capture is refused so a
        captured graph never owns the scratch.
        """

        if self._gather_buffers is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "RoCE all-gather scratch must be allocated before CUDA graph capture; "
                    "call prepare(padded_gather=True) first"
                )
            capacity = _align_up(self.max_gather_bytes, PACK_BYTES)
            self._gather_buffers = (
                torch.empty(capacity, dtype=torch.uint8, device=self.device),
                torch.empty(
                    self.world_size * capacity, dtype=torch.uint8, device=self.device
                ),
            )
        staged, gathered = self._gather_buffers
        return staged[:padded], gathered[: self.world_size * padded]

    def _launch_gather(
        self,
        launcher,
        input_address: int,
        output_address: int,
        nbytes: int,
        row_packs: int,
        *,
        gate_address: int = 0,
    ) -> None:
        """Launch an already prepared all-gather kernel."""
        # Same size-aware geometry as the all-reduce: a small shard (top-k
        # values and ids, MTP logits) launches a few blocks instead of the
        # full grid, and each power-of-two grid has its own arrival counters
        # so gathers and reductions of any size may interleave in one graph.
        grid_blocks = _grid_blocks(nbytes // PACK_BYTES, self._threads, self._blocks)
        stage_counter, tail_counter = self._counter_addresses(grid_blocks)
        launcher(
            input_address,
            output_address,
            nbytes // PACK_BYTES,
            nbytes,
            row_packs,
            self._recv_base,
            self._flag_base,
            self._send_base,
            self._ctrl_base,
            self._slot_bytes,
            self._epoch_address,
            stage_counter,
            tail_counter,
            self._poison_address,
            self.spin_limit,
            grid_blocks,
            gate_address,
        )
        if not torch.cuda.is_current_stream_capturing():
            self.check_health()

    # -- variable-length all-gather ---------------------------------------------

    def all_gather_varlen(
        self,
        source: torch.Tensor,
        counts: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
        plan,
    ) -> torch.Tensor:
        """Run a published prepared variable-length all-gather; see ``_run_prepared_all_gather_varlen``."""
        from b12x.preparation.types import require_prepared

        prepared = require_prepared(plan, "comm.roce", self.device)
        if prepared.runtime is not self:
            raise ValueError("RoCE plan belongs to another runtime")
        return self._run_prepared_all_gather_varlen(
            source, counts, prepared=prepared, out=out, stream=stream
        )

    def _run_prepared_all_gather_varlen(
        self,
        source: torch.Tensor,
        counts: torch.Tensor,
        *,
        prepared: object,
        out: Optional[torch.Tensor] = None,
        stream: object = None,
    ) -> torch.Tensor:
        """Gather the first ``counts[r]`` bytes of rank ``r``'s ``source`` into row ``r`` of ``out``.

        ``source`` is this rank's contiguous, 16-byte-aligned contribution of any
        dtype.  ``counts`` is a CUDA int64 ``[world_size]`` tensor of byte counts,
        each a multiple of 16; every rank must pass the same values, which the
        device reads when the kernel runs, so a captured graph gathers whatever
        counts hold at replay.  ``out`` (default: ``[world_size,
        max_varlen_bytes]`` uint8) is a contiguous CUDA tensor whose first
        dimension is ``world_size``, viewed as one 16-byte-aligned row of bytes
        per rank; bytes past a row's count are left as they were.  ``source``
        may be this rank's row of ``out`` itself, which saves the local copy.

        A count above the call's limit (``max_varlen_bytes``, ``source``'s and an
        ``out`` row's bytes) or not a multiple of 16 stops every rank before any
        data moves and poisons the runtime, which ``check_health`` reports.
        Ranks must pass equally sized buffers so they share one limit.
        """
        if not self.max_varlen_bytes:
            raise ValueError("this RoCE runtime has no variable-length all-gather area")
        if (
            not source.is_cuda
            or source.device != self.device
            or not source.is_contiguous()
            or source.data_ptr() % PACK_BYTES
        ):
            raise ValueError(
                "source must be a contiguous, 16-byte-aligned tensor on the runtime's device"
            )
        if (
            counts.device != self.device
            or counts.dtype != torch.int64
            or counts.shape != (self.world_size,)
            or not counts.is_contiguous()
        ):
            raise ValueError(
                "counts must be a contiguous int64 [world_size] tensor on the runtime's device"
            )
        with self._lock:
            self.check_health()
            if out is None:
                out = torch.empty(
                    (self.world_size, self.max_varlen_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
            row_bytes = (
                out.numel() * out.element_size() // self.world_size if out.dim() else 0
            )
            if (
                out.device != self.device
                or not out.is_contiguous()
                or out.dim() == 0
                or out.shape[0] != self.world_size
                or out.data_ptr() % PACK_BYTES
                or row_bytes % PACK_BYTES
            ):
                raise ValueError(
                    "out must be a contiguous tensor on the runtime's device with one "
                    "16-byte-aligned row per rank"
                )
            limit = min(
                self.max_varlen_bytes, source.numel() * source.element_size(), row_bytes
            )
            context = (
                torch.cuda.stream(stream) if stream is not None else _nullcontext()
            )
            with torch.cuda.device(self.device), context:
                capturing = torch.cuda.is_current_stream_capturing()
                launcher = getattr(prepared, "varlen_launcher", None)
                if launcher is None:
                    raise ValueError(
                        "the RoCE plan was prepared without the variable-length all-gather"
                    )
                base = self._region.data_ptr()
                self._order_stream(capturing)
                launcher(
                    source.data_ptr(),
                    out.data_ptr(),
                    counts.data_ptr(),
                    limit // PACK_BYTES,
                    row_bytes,
                    int(source.data_ptr() != out.data_ptr() + self.rank * row_bytes),
                    self._varlen_chunk_packs,
                    base + self._layout.varlen_recv_off,
                    base + self._layout.varlen_flag_off,
                    self._layout.varlen_bytes,
                    self._ctrl_base,
                    self._epoch_address,
                    self._varlen_counter_address,
                    self._poison_address,
                    self.spin_limit,
                    self._varlen_blocks,
                )
                self._mark_stream(capturing)
        if not capturing:
            self.check_health()
        return out

    @contextmanager
    def capture(self, stream: object = None, *, channel_id: Optional[str] = None):
        """Context manager for CUDA graph capture; the launchers must already be prepared.

        The cross-stream ordering event is dropped for the capture: an event
        recorded outside a capture must not be waited on inside one, and
        ``torch.cuda.graph`` has already synchronized the device before the
        capture began.  Inside, every collective must use one stream.
        """

        self._last_stream = None
        self._capture_stream = None
        self._capture_id = 0
        try:
            yield self
        finally:
            self._capture_stream = None
            self._capture_id = 0
            self._last_stream = None

    # -- diagnostics / lifecycle --------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Runtime, control-record, and proxy counters for diagnostics."""
        info: dict[str, Any] = {
            "world_size": self.world_size,
            "rank": self.rank,
            "ring": self.ring,
            "hcas": list(self.hca_names),
            "max_size": self.max_size,
            "max_gather_bytes": self.max_gather_bytes,
            "slot_bytes": self._slot_bytes,
            "pipe_bytes": self.pipe_bytes,
            "pipe_threshold": self.pipe_threshold,
            "pipe_blocks": self._pipe_blocks,
            "pipe_chunk_bytes": self._pipe_chunk_packs * PACK_BYTES,
            "max_varlen_bytes": self.max_varlen_bytes,
            "varlen_blocks": self._varlen_blocks,
            "varlen_chunk_bytes": self._varlen_chunk_packs * PACK_BYTES,
            "epoch": int(self._counters_u64[0].item()),
            "error_seq": int(self._error_word.item()),
            "error_peer": int(self._ctrl_u32[12].item()),
            "error_hca": int(self._ctrl_u32[13].item()),
            "error_kind": int(self._ctrl_u32[14].item()),
            "ctrl_seq": int(self._ctrl_u64[0].item()),
            "spin_limit": self.spin_limit,
            "rails": self.rail_count,
            "lanes": self.lanes,
            "relay_plan": self.relay_plan,
            "routes": [list(links) for links in self.routes],
        }
        if self._proxy is not None:
            info.update(self._proxy.stats())
        return info

    def close(self) -> None:
        """Stop the proxy and release the transport.

        Waits for the device first so no in-flight kernel still reads the
        pinned region or rings the doorbell after the proxy is gone.  Peers
        that write to this rank afterwards see a remote-access completion
        error and raise on their side, which is the intended shutdown signal.
        """

        with self._lock:
            if self._closed:
                return
            self._closed = True
            with contextlib.suppress(Exception):
                torch.cuda.synchronize(self.device)
            if self._proxy is not None:
                self._proxy.close()
                self._proxy = None

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        """Release the transport if ``close`` was never called."""
        with contextlib.suppress(Exception):
            self.close()


class _nullcontext:
    def __enter__(self):
        """No-op context entry."""
        return None

    def __exit__(self, *exc):
        """No-op context exit."""
        return False


__all__ = [
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "RoceOneshotAllReduce",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]
