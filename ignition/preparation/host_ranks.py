# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Join tensor-parallel ranks on separate hosts through rank zero's rendezvous.

Each host starts its own rank process. Rank zero listens on an address every
peer can reach, such as a DGX Spark's RoCE fabric address. A peer knocks on
that rendezvous with its rank, the world size, its source identity, and its
host topology. Rank zero admits every rank once and serves authenticated
checkpoint metadata and exact routed byte ranges while each peer prepares its
own shard. Ranks form a Gloo group through a TCP store on rank zero, which
collectives use to exchange their RDMA endpoints.

Every peer holds two TCP connections to rank zero. The control connection
carries the handshake, the preparation assignment, memory reports and the serve
command, and stays open for the group's lifetime: losing it ends the process on
the other side, because a rank cannot complete collectives without its peers.
The executor connection carries Helios's per-step coordination, or rank zero's
steps under Ignition's diagnostic direct execution (`ignition debug-serve --direct`).
"""

import contextlib
import fcntl
import json
import os
import pickle
import secrets
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, is_dataclass, replace
from datetime import timedelta
from pathlib import Path

from .source_identity import source_identity

PROTOCOL = 6
MAX_WORLD = 16
# Peers wait here while rank zero compiles the complete serving catalog.
_PREPARATION_TIMEOUT = timedelta(hours=2)
_HANDSHAKE_SECONDS = 30
_MAX_MESSAGE = 1 << 30
_SHUTDOWN_SECONDS = 120
_JSON, _PICKLE = b"J", b"P"


def _send(sock, kind, payload):
    sock.sendall(kind + struct.pack("<Q", len(payload)) + payload)


def _receive_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(min(count - len(data), 1 << 20))
        if not chunk:
            raise ConnectionError("rank rendezvous connection closed")
        data += chunk
    return bytes(data)


def _receive(sock, kind):
    header = _receive_exact(sock, 9)
    size = struct.unpack("<Q", header[1:])[0]
    if header[:1] != kind or size > _MAX_MESSAGE:
        raise ConnectionError("unexpected rank rendezvous message")
    return _receive_exact(sock, size)


def send_json(sock, value):
    _send(sock, _JSON, json.dumps(value, sort_keys=True).encode())


def receive_json(sock):
    return json.loads(_receive(sock, _JSON))


def send_object(sock, value):
    _send(sock, _PICKLE, pickle.dumps(value))


def receive_object(sock):
    """Unpickle a message from rank zero, which every peer was told to trust."""
    return pickle.loads(_receive(sock, _PICKLE))


def _export_channels(channels):
    if not channels:
        raise RuntimeError("rank export requires established fabric channels")
    return [dict(fd=channel.connection.fileno(), key=list(channel.key),
                 send_role=channel.send_role.decode("ascii"),
                 receive_role=channel.receive_role.decode("ascii"),
                 sent=channel.sent, received=channel.received) for channel in channels]


def _restore_export_channels(channels, states):
    if len(channels) != len(states):
        raise RuntimeError("native export channel count differs")
    for channel, state in zip(channels, states, strict=True):
        channel.sent, channel.received = state["sent"], state["received"]


def _release_exported_rank_resources(model, storage, core) -> None:
    """Release captured GPU weights, graphs, and host regions once a rank's export is staged on disk."""
    from .host_memory import release_unused

    if core is not None and hasattr(core, "owners"):
        core.owners = ()
    close_model = getattr(model, "close", None)
    if callable(close_model):
        close_model()
    if storage is not None:
        for region in getattr(storage, "host_regions", ()):
            region.close()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    release_unused()


def send_export_sources(control, core, inventory, *, channels):
    """Lend sockets exclusively to native export until every I/O worker returns."""
    import flare_heliopause

    states = flare_heliopause.export_send_rank(
        core.native_output, json.dumps(inventory), control.fileno(),
        json.dumps(_export_channels(channels)), (control, channels, core))
    _restore_export_channels(channels, json.loads(states))


def _rdma_devices():
    devices = []
    for device in sorted(Path("/sys/class/infiniband").glob("*")):
        try:
            if "ACTIVE" in (device / "ports" / "1" / "state").read_text():
                devices.append(device.name)
        except OSError:
            continue
    return devices


def local_topology(gpu):
    """What a rank reports about its host: identity, its GPU, and its active RDMA devices."""
    return {"host": socket.gethostname(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "gpu": {"name": gpu.name, "uuid": gpu.uuid, "total_bytes": gpu.total_bytes,
                    "free_bytes": gpu.free_bytes, "capability": list(gpu.capability),
                    "integrated": gpu.integrated},
            "rdma": _rdma_devices()}


def topology_gpu(topology, index):
    from ignition.planning import Gpu

    gpu = topology["gpu"]
    return Gpu(index, gpu["name"], gpu["uuid"], gpu["total_bytes"], gpu["free_bytes"],
               tuple(gpu["capability"]), integrated=bool(gpu["integrated"]))


def interface_of(address):
    """Name of the local interface that holds an IPv4 address, for Gloo's device selection."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _, name in socket.if_nameindex():
            try:
                packed = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))  # SIOCGIFADDR
            except OSError:
                continue
            if socket.inet_ntoa(packed[20:24]) == address:
                return name
    finally:
        probe.close()
    raise RuntimeError(f"no local interface holds {address}")


def _use_interface(address):
    # Gloo binds its sockets to the interface that reaches rank zero.
    os.environ["GLOO_SOCKET_IFNAME"] = interface_of(address)


def parse_address(text):
    host, colon, port = text.rpartition(":")
    if not colon or not port.isdecimal():
        raise ValueError(f"rank rendezvous address must be IPv4:PORT; got {text!r}")
    socket.inet_aton(host)
    return host, int(port)


def _watch_until_closed(sockets, finished, reason, *, cleanup=None):
    """Exit this process when another rank's connection closes before coordinated shutdown."""
    def watch():
        poller = select.poll()
        for sock in sockets:
            poller.register(sock.fileno(), select.POLLRDHUP | select.POLLHUP | select.POLLERR)
        while True:
            events = poller.poll(200)
            if finished.is_set():
                return
            if events:
                print(f"flare: {reason}", flush=True)
                if cleanup is not None:
                    cleanup()
                os._exit(1)

    thread = threading.Thread(target=watch, name="flare-rank-lifetime", daemon=True)
    thread.start()
    return thread


@dataclass
class _Peer:
    rank: int
    topology: dict
    control: socket.socket
    executor: socket.socket | None = None


def _validate_b12x_environment(environment):
    if not environment:
        return {}
    resolved = dict(environment)
    if any(not isinstance(name, str) or not name.startswith("B12X_")
           or name == "B12X_COMPILE_CACHE_DIR" or not isinstance(value, str)
           for name, value in resolved.items()):
        raise ValueError("b12x environment settings must map non-cache B12X_ names to string values")
    return resolved


def _remap_peer_config(config, *, kernel_cache):
    if config is None or kernel_cache is None or not hasattr(config, "kernel_cache"):
        return config
    local_cache = Path(kernel_cache)
    if is_dataclass(config) and not isinstance(config, type):
        return replace(config, kernel_cache=local_cache)
    setattr(config, "kernel_cache", local_cache)
    return config


def ignition_child_command(child_argv):
    """Build an executable argv prefix invoking the current Ignition entrypoint."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and Path(argv0).is_file() and os.access(argv0, os.X_OK):
        return [argv0, *child_argv]
    main_mod = sys.modules.get("__main__")
    spec = getattr(main_mod, "__spec__", None)
    if spec is not None and getattr(spec, "name", None):
        return [sys.executable, "-m", spec.name, *child_argv]
    return [sys.executable, "-m", "ignition.cli", *child_argv]


def bind_rendezvous_socket(host: str):
    """Bind an inheritable TCP listening socket on an ephemeral port of `host`."""
    sock = socket.create_server((host, 0), reuse_port=False)
    try:
        os.set_inheritable(sock.fileno(), True)
        port = int(sock.getsockname()[1])
        return sock, f"{host}:{port}"
    except BaseException:
        sock.close()
        raise


def bind_parent_death_signal(expected_ppid: int) -> bool:
    """Ask the Linux kernel to send SIGTERM if the supervising parent process dies.

    Returns False if the parent has already exited before `prctl` took effect.
    """
    if sys.platform != "linux":
        return True
    import ctypes
    import signal

    pr_set_pdeathsig = 1
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        prctl.restype = ctypes.c_int
        prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    except (OSError, AttributeError):
        return os.getppid() == expected_ppid
    return os.getppid() == expected_ppid


def _terminate_process_group(proc, *, grace_seconds: float = 5.0):
    import signal

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                return
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


class _RendezvousBase:
    """Shared listener, handshake validation, and peer-topology checks for rank zero."""

    def __init__(self, address, world, *, identity, topology, listener_fd=None):
        if type(world) is not int or not 2 <= world <= MAX_WORLD:
            raise ValueError(f"multi-host tensor parallelism requires between 2 and {MAX_WORLD} ranks")
        self.address, self.world = parse_address(address), world
        self.identity, self.topology = identity, topology
        if listener_fd is not None:
            self.listener = socket.socket(fileno=listener_fd)
            bound = self.listener.getsockname()
            if isinstance(bound, tuple) and len(bound) >= 2:
                self.address = (str(bound[0]), int(bound[1]))
        else:
            self.listener = socket.create_server(self.address, reuse_port=False)
        self.peers = {}
        self.stopping = threading.Event()

    @property
    def hosts(self):
        """Boot identity of every rank's host, in rank order."""
        return tuple(topology["boot_id"] for topology in self.topologies)

    @property
    def topologies(self):
        return (self.topology, *(self.peers[rank].topology for rank in range(1, self.world)))

    def _accept_loop(self, is_ready, missing_ranks, *, timeout=None, report=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while not is_ready():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise TimeoutError(
                    f"tensor-parallel ranks {missing_ranks()} did not join {self.address[0]}:{self.address[1]}"
                )
            self.listener.settimeout(remaining)
            try:
                sock, origin = self.listener.accept()
            except TimeoutError:
                continue
            try:
                self._admit(sock, origin, report)
            except (OSError, ValueError, ConnectionError) as error:
                if report is not None:
                    report(f"rejected rank connection from {origin[0]}: {error}")
                sock.close()
        self.listener.close()
        boots = self.hosts
        if len(set(boots)) != len(boots):
            raise ValueError("every multi-host tensor-parallel rank must run on a different host")
        return self.topologies

    def _receive_hello(self, sock):
        sock.settimeout(_HANDSHAKE_SECONDS)
        hello = receive_json(sock)
        rank = hello.get("rank")

        def reject(reason):
            send_json(sock, {"accepted": False, "reason": reason})
            raise ValueError(reason)

        if hello.get("protocol") != PROTOCOL:
            reject(f"rank protocol {hello.get('protocol')} differs from {PROTOCOL}")
        if type(rank) is not int or not 1 <= rank < self.world:
            reject(f"rank {rank!r} is outside 1..{self.world - 1}")
        if hello.get("world") != self.world:
            reject(f"world size {hello.get('world')} differs from rank zero's {self.world}")
        return hello, rank, reject

    def _admit_control(self, sock, origin, hello, rank, reject, reply, report):
        if hello.get("identity") != self.identity:
            reject("source identity differs from rank zero's; every host must run the same checkout")
        if rank in self.peers:
            reject(f"rank {rank} has already joined")
        self.peers[rank] = _Peer(rank, hello["topology"], sock)
        send_json(sock, reply)
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if report is not None:
            report(f"rank {rank} joined from {hello['topology']['host']} ({origin[0]})")


class HostSessionRendezvous(_RendezvousBase):
    """Rank zero's multi-deployment coordinator: admits peers once and runs sequential child exports.

    Each child deployment runs in fresh child processes on rank zero and participating peers
    (`1..child_world-1`) over a fresh per-child rendezvous port, releasing GPU memory and
    collectives cleanly between deployments while idle ranks wait without touching CUDA.
    """

    def __init__(self, address, world, *, identity, topology):
        super().__init__(address, world, identity=identity, topology=topology)
        self._closed = False

    def accept(self, *, timeout=None, report=None):
        """Wait until every peer rank has knocked for this multi-deployment session."""
        return self._accept_loop(
            lambda: len(self.peers) >= self.world - 1,
            lambda: [rank for rank in range(1, self.world) if rank not in self.peers],
            timeout=timeout,
            report=report,
        )

    def _admit(self, sock, origin, report):
        hello, rank, reject = self._receive_hello(sock)
        if hello.get("channel") != "control":
            reject(f"unexpected rank channel {hello.get('channel')!r} for multi-deployment session")
        self._admit_control(sock, origin, hello, rank, reject, {"accepted": True, "mode": "session"}, report)

    def run_child(self, child_world, child_rendezvous, *, label, root_runner, cancel_root=None):
        """Dispatch one `child_world`-rank child export across peers `1..child_world-1` and run `root_runner`."""
        if not 2 <= child_world <= self.world:
            raise ValueError(f"child world size {child_world} must be in 2..{self.world}")
        active_ranks = list(range(1, child_world))
        try:
            for rank in active_ranks:
                send_json(self.peers[rank].control, {
                    "cmd": "run_child",
                    "rendezvous": child_rendezvous,
                    "world": child_world,
                    "label": label,
                })
        except BaseException:
            self.abort()
            raise

        peer_results = {}
        peer_lock = threading.Lock()
        peer_failed = threading.Event()

        def wait_peer(rank):
            try:
                reply = receive_json(self.peers[rank].control)
                rc = reply.get("exit_code")
                outcome = (0, None) if rc == 0 else (rc if isinstance(rc, int) else 1, reply.get("error"))
            except (OSError, ConnectionError, ValueError) as error:
                outcome = (1, str(error))
            with peer_lock:
                peer_results[rank] = outcome
            if outcome[0] != 0 and not self.stopping.is_set():
                peer_failed.set()
                self.abort()
                if cancel_root is not None:
                    cancel_root()

        waiters = [
            threading.Thread(target=wait_peer, args=(rank,), name=f"flare-session-peer-{rank}", daemon=True)
            for rank in active_ranks
        ]
        for waiter in waiters:
            waiter.start()

        root_error = None
        try:
            root_runner()
        except BaseException as error:
            root_error = error
            self.abort()
            if not peer_failed.is_set():
                raise
        finally:
            deadline = time.monotonic() + (_SHUTDOWN_SECONDS if (root_error is None and not peer_failed.is_set()) else 10.0)
            for waiter in waiters:
                waiter.join(timeout=max(0.1, deadline - time.monotonic()))

        failures = []
        for rank in active_ranks:
            if rank not in peer_results:
                failures.append(f"rank {rank}: timed out waiting for peer exit")
            else:
                rc, detail = peer_results[rank]
                if rc != 0:
                    suffix = f" ({detail})" if detail else ""
                    failures.append(f"rank {rank}: exited with code {rc}{suffix}")
        if failures:
            self.abort()
            raise RuntimeError(f"{label} peer export failed: {'; '.join(failures)}")
        if root_error is not None:
            raise root_error

    def finish(self):
        """Notify every peer that all child deployments succeeded and close the session."""
        if self._closed:
            return
        self.stopping.set()
        self._closed = True
        try:
            self.listener.close()
        except OSError:
            pass
        for rank in range(1, self.world):
            peer = self.peers.get(rank)
            if peer is None:
                continue
            try:
                send_json(peer.control, {"cmd": "finish"})
            except OSError:
                pass
            try:
                peer.control.close()
            except OSError:
                pass

    def abort(self):
        """Close the session immediately so every peer terminates any active child export."""
        if self._closed:
            return
        self.stopping.set()
        self._closed = True
        try:
            self.listener.close()
        except OSError:
            pass
        for peer in self.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass


class HostRendezvous(_RendezvousBase):
    """Rank zero's listener: admits one process per peer rank, each on its own host."""

    def __init__(self, address, world, *, identity, topology, checkpoint_token_file="~/.config/flare/agent.token",
                 checkpoint_fabric=None, b12x_environment=(), listener_fd=None):
        super().__init__(address, world, identity=identity, topology=topology, listener_fd=listener_fd)
        self.checkpoint_token_file = checkpoint_token_file
        self.checkpoint_fabric = checkpoint_fabric
        self.b12x_environment = _validate_b12x_environment(b12x_environment)
        self.session = secrets.token_hex(16)
        self.store = None

    def accept(self, *, timeout=None, report=None):
        """Wait until every peer rank has knocked and opened its executor connection."""
        return self._accept_loop(
            lambda: len(self.peers) >= self.world - 1 and all(peer.executor is not None for peer in self.peers.values()),
            lambda: [
                rank for rank in range(1, self.world)
                if rank not in self.peers or self.peers[rank].executor is None
            ],
            timeout=timeout,
            report=report,
        )

    def _admit(self, sock, origin, report):
        hello, rank, reject = self._receive_hello(sock)
        if hello.get("channel") == "control":
            self._admit_control(
                sock, origin, hello, rank, reject,
                {"accepted": True, "session": self.session, "b12x_environment": self.b12x_environment},
                report,
            )
        elif hello.get("channel") == "executor":
            peer = self.peers.get(rank)
            if hello.get("session") != self.session or peer is None or peer.executor is not None:
                reject(f"rank {rank} executor connection does not match an admitted control connection")
            peer.executor = sock
            send_json(sock, {"accepted": True})
            sock.settimeout(None)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        else:
            reject(f"unknown rank channel {hello.get('channel')!r}")

    def prepare(self, snapshot, config, prepare, *, checkpoint, progress=None, core_storage=None):
        """Prepare every rank before returning the root-owned group; any failure ends every rank.

        With `core_storage`, every rank prepares into its own core storage for export.
        """
        import torch.distributed as dist

        from ignition.progress import phase

        if dist.is_initialized():
            raise RuntimeError("rank preparation requires exclusive ownership of the control group")
        snapshot = Path(snapshot)
        local = Path(checkpoint.repository)
        if local.is_absolute():
            if snapshot.resolve() != local.resolve():
                raise ValueError(f"local checkpoint directory differs from its declared source: {snapshot}")
        elif snapshot.parent.name != "snapshots" or snapshot.name != checkpoint.revision:
            raise ValueError("multi-host preparation sends peers a Hugging Face checkpoint from the hub cache, "
                             f"not the directory {snapshot}")
        controls = [self.peers[rank].control for rank in range(1, self.world)]
        _watch_until_closed(controls, self.stopping, "a tensor-parallel peer disconnected before shutdown")
        from .checkpoint_source import RootSource, SourceServer, token

        source = RootSource(snapshot, checkpoint)
        readers = []
        fabric = None
        try:
            key = token(self.checkpoint_token_file)
            with phase(progress, "Admit checkpoint range readers"):
                if self.checkpoint_fabric is not None:
                    from .checkpoint_fabric import FabricSource

                    fabric = FabricSource(source, key, self.identity, self.world, **self.checkpoint_fabric)
                    for control in controls:
                        send_object(control, ("checkpoint-fabric", self.checkpoint_fabric))
                    endpoints = [fabric.transport.endpoint, *(receive_object(control) for control in controls)]
                    for control in controls:
                        send_object(control, endpoints)
                    fabric.transport.configure(endpoints)
                    for control in controls:
                        if receive_object(control) != {"fabric_ready": True}:
                            raise RuntimeError("peer did not confirm its checkpoint fabric endpoints")
                    if progress is not None:
                        progress(f"checkpoint ranges: fabric TCP, {fabric.streams} streams per peer")
                for rank, control in enumerate(controls, 1):
                    send_object(control, ("checkpoint-source", checkpoint))
                    reader = SourceServer(source, control, key, rank, self.identity,
                                          transport=None if fabric is None else {"streams": fabric.streams})
                    readers.append(reader)
                    reader.thread.start()
                for reader in readers:
                    reader.wait_ready()
            with phase(progress, "Connect tensor-parallel ranks"):
                _use_interface(self.address[0])
                # Peers connect only after receiving the store's port, so rank zero does not wait for them here.
                self.store = dist.TCPStore(self.address[0], 0, self.world, True, timeout=_PREPARATION_TIMEOUT,
                                           wait_for_workers=False)
                from .core_snapshot import _OPTIONS

                active_options = _OPTIONS.get()
                assignment = {"store": (self.address[0], self.store.port), "config": config, "prepare": prepare,
                              "exporting": core_storage is not None, "export_options": active_options}
                for control in controls:
                    send_object(control, assignment)
                dist.init_process_group("gloo", store=self.store, rank=0, world_size=self.world,
                                        timeout=_PREPARATION_TIMEOUT)
            model = prepare(snapshot, config, rank=0, group=dist.group.WORLD, progress=progress,
                            **({} if core_storage is None else {"core_storage": core_storage}))
            if getattr(config, "retain_graphs", False):
                model.export_manifest()
            else:
                model.manifest()
            # Loading owns each socket's reader until its authenticated end marker is acknowledged.
            for reader in readers:
                reader.join()
            if fabric is not None:
                fabric.join()
            with phase(progress, "Wait for tensor-parallel ranks", total=len(controls)) as stage:
                reports = []
                for control in controls:
                    message = receive_object(control)
                    if "report" not in message:
                        raise RuntimeError(f"peer preparation failed: {message}")
                    reports.append(message["report"])
                    stage.update(advance=1)
            group = HostRankGroup(self, model, reports,
                                  checkpoint_fabric=fabric if core_storage is not None else None)
            if core_storage is not None:
                fabric = None  # The group owns the authenticated channels through export.
            return group
        except BaseException:  # noqa: BLE001 - Preparation interruption must end every rank.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: preparation failed", flush=True)
            os._exit(1)
        finally:
            if fabric is not None:
                fabric.close()
            source.close()

    def finish(self):
        """Wait for every peer to report its exit, then release the rendezvous."""
        import torch.distributed as dist

        self.stopping.set()
        deadline = time.monotonic() + _SHUTDOWN_SECONDS
        failures = []
        for rank in range(1, self.world):
            peer = self.peers[rank]
            peer.control.settimeout(max(1.0, deadline - time.monotonic()))
            try:
                message = receive_object(peer.control)
                if message.get("exit") != 0:
                    failures.append(f"rank {rank}: {message}")
            except (OSError, ConnectionError, EOFError) as error:
                failures.append(f"rank {rank}: {error}")
        for peer in self.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    sock.close()
        if dist.is_initialized():
            dist.destroy_process_group()
        self.store = None
        if failures:
            raise RuntimeError(f"tensor-parallel peers did not exit cleanly: {failures}")


class HostRankGroup:
    """Root model and its remote peers through native coordinated shutdown."""

    def __init__(self, rendezvous, model, reports, *, checkpoint_fabric=None):
        self.rendezvous, self.model = rendezvous, model
        self.memory_report = {"world_size": rendezvous.world, "ranks": [model.memory_report, *reports]}
        self._started = self._closed = False
        self.checkpoint_fabric = checkpoint_fabric

    def _close_checkpoint_fabric(self):
        if self.checkpoint_fabric is not None:
            self.checkpoint_fabric.close()
            self.checkpoint_fabric = None

    @property
    def controls(self):
        return [self.rendezvous.peers[rank].control for rank in range(1, self.rendezvous.world)]

    @property
    def connections(self):
        return [self.rendezvous.peers[rank].executor for rank in range(1, self.rendezvous.world)]

    def manifest(self):
        return self.model.manifest()

    def export(self, path, *, options, export_id, images, storage, publisher, progress=None,
               form='directory', staging=None):
        """Combine rank manifests, receiving only content absent from the coordinator cache."""
        import flare_heliopause
        from ignition.progress import phase
        from .core_snapshot import _OPTIONS, bind_export_options
        from .core_file import combine
        from .runtime_core import export_model
        from .memory_inventory import print_inventory

        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        if publisher is None:
            raise ValueError("final model publication requires a signing publisher")
        if self.checkpoint_fabric is None:
            raise RuntimeError("multi-host export requires established checkpoint fabric channels")
        # Cache-only exports require the configured core cache; throwaway child exports
        # written directly to `path` may omit the cache unless `--no-weights` or
        # `--reuse-weights` needs it.
        settings = _OPTIONS.get()
        cache_only = path is None
        if settings is None or (settings.cache is None and (cache_only or settings.no_weights or settings.reuse_weights is not None)):
            raise RuntimeError("export requires the configured core cache")
        native_stage = flare_heliopause.NativeExportStage(
            None if cache_only else Path(path), staging, settings.cache)
        try:
            roots = [Path(native_stage.rank_path(rank))
                     for rank in range(self.rendezvous.world)]
            for control in self.controls:
                send_object(control, ("export", options, settings))
            with bind_export_options(settings):
                core = export_model(self.model, images, storage, roots[0], options=options,
                                       progress=progress, sources=True)
                root_inventory = core.memory_inventory
                # Rank zero's cache objects must outlive the prepared model: retain
                # them before releasing local GPU/host preparation storage so peer
                # reception does not compete with resident weights on unified memory.
                with phase(progress, "Release local preparation resources"):
                    if settings.cache is not None:
                        native_stage.retain_sources([roots[0]])
                    _release_exported_rank_resources(self.model, storage, core)
                    core = None
                channels = [[self.checkpoint_fabric.readers[rank, stream].channel
                             for stream in range(self.checkpoint_fabric.streams)]
                            for rank in range(1, self.rendezvous.world)]
                requests = [dict(control_fd=control.fileno(), channels=_export_channels(rank_channels),
                                 destination=str(roots[rank]))
                            for rank, (control, rank_channels) in enumerate(zip(self.controls, channels, strict=True), 1)]
                receive_cache = settings.cache
                if receive_cache is None:
                    receive_cache = Path(native_stage.path) / "receive-cache"
                    receive_cache.mkdir(parents=True, exist_ok=True)
                try:
                    receive_args = (
                        json.dumps(requests), receive_cache, settings.no_weights,
                        (self.controls, channels, self.checkpoint_fabric), native_stage,
                    )
                    if settings.lcm_atom_dir is not None:
                        received = json.loads(flare_heliopause.export_receive_ranks(
                            *receive_args, settings.lcm_atom_dir))
                    else:
                        received = json.loads(flare_heliopause.export_receive_ranks(*receive_args))
                    for rank_channels, result in zip(channels, received, strict=True):
                        _restore_export_channels(rank_channels, result["channels"])
                finally:
                    self._close_checkpoint_fabric()
                inventories = [root_inventory, *(result["inventory"] for result in received)]
                for rank, result in enumerate(received, 1):
                    report = result["stats"]
                    if progress is not None:
                        progress(f"received rank {rank} export: {report['payload_bytes'] / (1 << 30):.2f} GiB "
                                 f"via {report['transport']} ({report['streams']} streams, "
                                 f"{report['payload_seconds']:.2f}s, {report['payload_gbps']:.2f} Gbit/s)")
                with phase(progress, "Release preparation resources"):
                    self.close()
                # The stage retains the received and local cache-object leases, so
                # `combine` still sees them after peer processes exit.
                result = combine(None if cache_only else path, roots, [], publisher=publisher,
                                 cluster=(self.rendezvous.world, export_id), form=form,
                                 cache_only=cache_only)
            print_inventory(inventories, console=getattr(progress, "console", None))
        finally:
            with phase(progress, "Clear export staging"):
                native_stage.close()
        return result

    def start_server(self, *, bind="127.0.0.1:8000", template_defaults=None, options=None):
        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        try:
            self._close_checkpoint_fabric()
            for control in self.controls:
                send_object(control, "serve")
            self._started = True
            return self.model.start_server(bind=bind, template_defaults=template_defaults,
                                           peers=self.connections, options=options)
        except BaseException:  # noqa: BLE001 - Startup failure can strand peer collectives.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: native startup failed", flush=True)
            os._exit(1)

    def start_direct(self, *, eager):
        """Hand every peer to Ignition's diagnostic step loop; returns the executor connections that carry its steps.

        Rank zero then sends each step it decides over these connections, and
        every rank executes the same steps in order. Rank zero sends the loop's
        stop message before closing the group.
        """
        if self._started or self._closed:
            raise RuntimeError("prepared rank group has already been consumed or closed")
        self._close_checkpoint_fabric()
        for control in self.controls:
            send_object(control, ("direct", {"eager": eager}))
        self._started = True
        return self.connections

    def close(self):
        if self._closed:
            return
        self.rendezvous.stopping.set()
        try:
            self._close_checkpoint_fabric()
            if not self._started:
                for control in self.controls:
                    send_object(control, "close")
            self.model.close()
            self.rendezvous.finish()
            self._closed = True
        except BaseException:  # noqa: BLE001 - Failed drain requires process-level reclamation.
            traceback.print_exc()
            print("flare: terminating tensor-parallel rank group: cleanup could not confirm drain", flush=True)
            os._exit(1)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()


def knock(address, rank, world, *, identity, topology, timeout=600.0, report=None):
    """Join rank zero's rendezvous, retrying until it listens.

    Returns the control socket, executor socket, and validated recipe
    `b12x_environment` mapping sent during admission.
    """
    host, port = parse_address(address)
    deadline = time.monotonic() + timeout

    def connect(hello):
        while True:
            try:
                sock = socket.create_connection((host, port), timeout=_HANDSHAKE_SECONDS)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(1.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        send_json(sock, hello)
        reply = receive_json(sock)
        if not reply.get("accepted"):
            sock.close()
            raise RuntimeError(f"rank zero rejected rank {rank}: {reply.get('reason')}")
        sock.settimeout(None)
        return sock, reply

    control, reply = connect({"protocol": PROTOCOL, "channel": "control", "rank": rank, "world": world,
                              "identity": identity, "topology": topology})
    if reply.get("mode") == "session":
        if report is not None:
            report(f"joined rank zero multi-deployment session at {host}:{port} as rank {rank} of {world}")
        return control, None, None
    try:
        b12x_environment = _validate_b12x_environment(reply.get("b12x_environment"))
        executor, _ = connect({"protocol": PROTOCOL, "channel": "executor", "rank": rank, "world": world,
                               "session": reply["session"]})
    except BaseException:
        control.close()
        raise
    if report is not None:
        report(f"joined rank zero at {host}:{port} as rank {rank} of {world}")
    return control, executor, b12x_environment


def serve_peer_session(control, *, rank, gpu, config=None, checkpoint_token_file=None,
                       progress=None, runner=None):
    """Supervise fresh child `ignition join` processes for a multi-deployment export session."""
    import signal

    finished = threading.Event()
    child_active = threading.Event()
    proc_lock = threading.Lock()
    active_proc = [None]
    disconnected = threading.Event()
    terminated_signal = [None]

    def _stop_active_child(*, grace_seconds: float):
        with proc_lock:
            proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc, grace_seconds=grace_seconds)

    def watch_disconnect():
        poller = select.poll()
        poller.register(control.fileno(), select.POLLRDHUP | select.POLLHUP | select.POLLERR)
        while not finished.is_set():
            events = poller.poll(200)
            if finished.is_set():
                return
            if events and child_active.is_set():
                disconnected.set()
                _stop_active_child(grace_seconds=5.0)
                return

    previous_sigterm = None
    install_sigterm = threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _handle_sigterm(signum, _frame):
            # Avoid acquiring proc_lock or Event locks inside a signal handler;
            # unwinding via SystemExit runs the finally blocks below once.
            terminated_signal[0] = signum
            raise SystemExit(128 + signum)

        previous_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    watcher = threading.Thread(target=watch_disconnect, name="flare-peer-session-watch", daemon=True)
    watcher.start()
    try:
        while True:
            try:
                command = receive_json(control)
            except (OSError, ConnectionError):
                return 1
            cmd = command.get("cmd")
            if cmd == "finish":
                if progress is not None:
                    progress("multi-deployment session complete")
                return 0
            if cmd != "run_child":
                raise RuntimeError(f"unexpected peer session command {cmd!r}")
            child_rv = command["rendezvous"]
            child_world = int(command["world"])
            label = command.get("label", f"tp{child_world}")
            if progress is not None:
                progress(f"starting {label} child join (ranks={child_world}, rendezvous={child_rv})")
            child_argv = [
                "join", child_rv,
                "--rank", str(rank),
                "--ranks", str(child_world),
                "--gpu", str(gpu),
            ]
            if config is not None:
                child_argv.extend(["--config", str(config)])
            if checkpoint_token_file is not None:
                child_argv.extend(["--checkpoint-token-file", str(checkpoint_token_file)])
            if runner is None and sys.platform == "linux":
                child_argv.extend(["--_session-parent-pid", str(os.getpid())])
            full_cmd = ignition_child_command(child_argv)
            if runner is not None:
                rc = int(runner(full_cmd, label=label))
            else:
                proc = None
                try:
                    proc = subprocess.Popen(full_cmd, start_new_session=True)
                    with proc_lock:
                        active_proc[0] = proc
                    child_active.set()
                    rc = proc.wait()
                finally:
                    child_active.clear()
                    with proc_lock:
                        active_proc[0] = None
                    if proc is not None and proc.poll() is None:
                        _terminate_process_group(
                            proc,
                            grace_seconds=0.15 if terminated_signal[0] else 5.0,
                        )
            if disconnected.is_set():
                return 1
            try:
                send_json(control, {"exit_code": rc})
            except OSError:
                return 1
            if rc != 0:
                return rc
    finally:
        finished.set()
        _stop_active_child(grace_seconds=0.15 if terminated_signal[0] else 5.0)
        if install_sigterm and previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        try:
            control.close()
        except OSError:
            pass


def serve_peer(control, executor, rank, world, *, hub_cache, progress=None, export_staging=None,
               core_cache=None, kernel_cache=None,
               checkpoint_token_file="~/.config/flare/agent.token", identity=None):
    """Prepare one peer from owned checkpoint metadata and requested source ranges, report
    memory, and serve until coordinated drain.

    Any failure exits the process; rank zero then ends the group.
    """
    import signal

    finished = threading.Event()
    owned_sources = []
    peer_lcm_atom_dir = [None]

    def _cleanup_peer_atom_dir():
        atom_path = peer_lcm_atom_dir[0]
        if atom_path is not None:
            peer_lcm_atom_dir[0] = None
            shutil.rmtree(atom_path, ignore_errors=True)

    def _ensure_peer_atom_dir():
        if peer_lcm_atom_dir[0] is None:
            staging_parent = export_staging if export_staging is not None else core_cache
            if staging_parent is not None:
                Path(staging_parent).mkdir(parents=True, exist_ok=True)
            peer_lcm_atom_dir[0] = Path(
                tempfile.mkdtemp(prefix=f".flare-peer-atoms-r{rank}-", dir=staging_parent)
            )
        return peer_lcm_atom_dir[0]

    _watch_until_closed([control], finished, "rank zero disconnected before shutdown",
                        cleanup=lambda: ([source.close() for source in owned_sources], _cleanup_peer_atom_dir()))
    # Rank zero coordinates shutdown; a terminal interrupt must not end a peer mid-drain.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    source = source_scope = fabric = None
    try:
        from .checkpoint_source import RemoteSource, token

        command = receive_object(control)
        if isinstance(command, tuple) and command[0] == "checkpoint-fabric":
            from .checkpoint_fabric import FabricTransport

            fabric = FabricTransport(rank, world, **command[1])
            send_object(control, fabric.endpoint)
            fabric.configure(receive_object(control))
            send_object(control, {"fabric_ready": True})
            command = receive_object(control)
        if not (isinstance(command, tuple) and command[0] == "checkpoint-source"):
            raise RuntimeError(f"rank zero sent {command!r} before its checkpoint")
        _, checkpoint = command
        source = RemoteSource(control, token(checkpoint_token_file), rank,
                              source_identity() if identity is None else identity, checkpoint,
                              directory=export_staging, on_created=owned_sources.append, fabric=fabric)
        source_scope = source.activate()
        snapshot = source_scope.__enter__()
        assignment = receive_object(control)
        config = _remap_peer_config(assignment["config"], kernel_cache=kernel_cache)
        prepare = assignment["prepare"]
        store_host, store_port = assignment["store"]
        _use_interface(control.getsockname()[0])
        import torch.distributed as dist

        store = dist.TCPStore(store_host, store_port, world, False, timeout=_PREPARATION_TIMEOUT)
        dist.init_process_group("gloo", store=store, rank=rank, world_size=world, timeout=_PREPARATION_TIMEOUT)
        from .core_snapshot import export_options as bind_peer_export_options

        recorder = storage = None
        prep_options = assignment.get("export_options")
        prep_lcm_shards = assignment.get("lcm_shards") if prep_options is None else prep_options.lcm_shards
        prep_atom_dir = (
            _ensure_peer_atom_dir()
            if prep_options is not None and prep_options.lcm_atom_dir is not None
            else None
        )
        prep_cache = None if (prep_options is not None and prep_options.cache is None) else core_cache
        prep_context = (
            bind_peer_export_options(
                prep_cache,
                no_weights=False if prep_options is None else prep_options.no_weights,
                reuse_weights=None if prep_options is None else prep_options.reuse_weights,
                kernel_cache=kernel_cache,
                remote_cache=True if prep_options is None else prep_options.remote_cache,
                lcm_atom_dir=prep_atom_dir,
                lcm_shards=prep_lcm_shards,
            )
            if (prep_options is not None or prep_lcm_shards is not None)
            else contextlib.nullcontext()
        )
        with prep_context:
            if assignment.get("exporting"):
                import torch

                from .module_images import ModuleImages
                from .core_storage import CoreStorage

                recorder = ModuleImages()
                with recorder:
                    torch.cuda.set_device(0)
                    storage = CoreStorage(rank=rank, world=world, device=0, local_ranks=1)
                    with storage:
                        model = prepare(snapshot, config, rank=rank, group=dist.group.WORLD, progress=progress,
                                        core_storage=storage)
            else:
                model = prepare(snapshot, config, rank=rank, group=dist.group.WORLD, progress=progress)
        source.finish(keep_transport=bool(assignment.get("exporting")))
        model.memory_report["checkpoint_source"] = source.report()
        if progress is not None:
            report = source.report()
            progress(f"received {source.stats['payload_bytes'] / (1 << 30):.2f} GiB of checkpoint ranges "
                     f"via {report['transport']} ({source.streams} streams, "
                     f"{report['payload_seconds']:.2f}s, {report['payload_gbps']:.2f} Gbit/s)")
        if getattr(config, "retain_graphs", False):
            model.export_manifest()
        else:
            model.manifest()
        send_object(control, {"report": model.memory_report})
        command = receive_object(control)
        if isinstance(command, tuple) and command[0] == "export":
            import flare_heliopause
            from .runtime_core import export_model
            from .core_snapshot import export_options

            _, options, settings = command
            native_stage = flare_heliopause.NativeExportStage(
                None, export_staging, core_cache)
            core = None
            try:
                path = Path(native_stage.rank_path(rank))
                # Peer hosts never commit a local model entry; capture transient blobs inside the
                # export stage when rank zero uses the core cache, or stage raw files directly on
                # cacheless throwaway child exports so `combine` does not require a cache root.
                peer_cache = None if settings.cache is None else Path(native_stage.path) / "peer-cache"
                if progress is not None:
                    progress(f"exporting rank {rank}")
                export_atom_dir = _ensure_peer_atom_dir() if settings.lcm_atom_dir is not None else None
                context = export_options(
                    peer_cache,
                    no_weights=settings.no_weights,
                    reuse_weights=settings.reuse_weights,
                    remote_cache=peer_cache is not None,
                    kernel_cache=kernel_cache,
                    lcm_atom_dir=export_atom_dir,
                    lcm_shards=settings.lcm_shards,
                )
                with context:
                    core = export_model(model, recorder, storage, path, options=options,
                                           bundle_only=True, sources=True)
                inventory = core.memory_inventory
                # Release GPU weights, graphs, and host regions before hashing and
                # streaming staged export artifacts so unified-memory peers do not
                # hold resident model storage during transfer.
                recorder = None
                _release_exported_rank_resources(model, storage, core)
                send_export_sources(control, core, inventory,
                                    channels=[channel for channel, _ in source.channel_stats])
                source.close_transport()
            finally:
                core = None
                native_stage.close()
                _cleanup_peer_atom_dir()
            command = receive_object(control)
            if command != "close":
                raise RuntimeError("exported peer rank only accepts close handoff")
        source.close_transport()
        if fabric is not None:
            fabric.close()
            fabric = None
        if command == "serve":
            if progress is not None:
                progress("serving")
            model.serve_rank(executor, rank=rank, world=world)
            if progress is not None:
                progress("drained")
        elif isinstance(command, tuple) and command[0] == "direct":
            from ignition.direct.executor import serve_peer as serve_direct

            if progress is not None:
                progress("executing rank zero's direct diagnostic steps")
            serve_direct(model, executor, **command[1])
            if progress is not None:
                progress("drained")
        elif command != "close":
            raise RuntimeError("invalid prepared rank handoff")
        executor.close()
        model.close()
        if storage is not None:
            for region in storage.host_regions:
                region.close()
        dist.destroy_process_group()
        source_scope.__exit__(None, None, None)
        source_scope = None
        source.close()
        _cleanup_peer_atom_dir()
        finished.set()
        send_object(control, {"exit": 0})
        control.close()
    except BaseException:  # noqa: BLE001 - Never unwind CUDA resources around a stranded collective.
        traceback.print_exc()
        if source_scope is not None:
            source_scope.__exit__(None, None, None)
        if source is not None:
            source.close()
        if fabric is not None:
            fabric.close(check=False)
        _cleanup_peer_atom_dir()
        try:
            send_object(control, {"exit": 1, "error": traceback.format_exc(limit=3)})
        except OSError:
            pass
        os._exit(1)
