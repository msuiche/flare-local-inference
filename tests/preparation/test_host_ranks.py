# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank zero admits each peer rank once, from its own host, running rank zero's sources."""

import threading

import pytest

from ignition.preparation import host_ranks
from ignition.preparation.host_ranks import HostRendezvous, knock


def topology(boot):
    return {"host": boot, "boot_id": boot, "rdma": [],
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{boot}", "total_bytes": 1 << 37,
                    "free_bytes": 1 << 36, "capability": [12, 1]}}


def rendezvous(world=2):
    owner = HostRendezvous("127.0.0.1:0", world, identity="same", topology=topology("zero"))
    return owner, f"127.0.0.1:{owner.listener.getsockname()[1]}"


def join(address, rank, world=2, *, identity="same", boot=None, results=None):
    try:
        sockets = knock(address, rank, world, identity=identity, topology=topology(boot or f"peer{rank}"),
                        timeout=10)
        if results is not None:
            results.append(sockets)
    except RuntimeError as error:
        if results is not None:
            results.append(error)


@pytest.mark.parametrize("world", [2, 3, 4, 6, 8, 16])
def test_admits_every_peer_rank_with_its_executor_connection(world):
    owner, address = rendezvous(world)
    results = []
    peers = [threading.Thread(target=join, args=(address, rank, world), kwargs={"results": results})
             for rank in reversed(range(1, world))]
    try:
        for peer in peers:
            peer.start()
        topologies = owner.accept(timeout=10)
        for peer in peers:
            peer.join()
        expected = ("zero", *(f"peer{rank}" for rank in range(1, world)))
        assert tuple(item["boot_id"] for item in topologies) == expected
        assert owner.hosts == expected
        assert len(results) == world - 1
        assert all(isinstance(result, tuple) for result in results)
        group = host_ranks.HostRankGroup.__new__(host_ranks.HostRankGroup)
        group.rendezvous = owner
        assert len(group.connections) == len(group.controls) == world - 1
    finally:
        owner.listener.close()
        for peer in owner.peers.values():
            for sock in (peer.control, peer.executor):
                if sock is not None:
                    sock.close()
        for result in results:
            if isinstance(result, tuple):
                result[0].close()
                result[1].close()


@pytest.mark.parametrize("world", [0, 1, -2, 17, True, False, 8.0, "8", None])
def test_rejects_invalid_world_sizes(world):
    with pytest.raises(ValueError, match="between 2 and 16 ranks"):
        HostRendezvous("127.0.0.1:0", world, identity="same", topology=topology("zero"))


@pytest.mark.parametrize("arguments, reason", [
    ({"identity": "other"}, "source identity"),
    ({"world": 4}, "world size"),
])
def test_rejects_peers_that_differ_from_rank_zero(arguments, reason):
    owner, address = rendezvous()
    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={**arguments, "results": results})
    peer.start()
    with pytest.raises(TimeoutError):
        owner.accept(timeout=2)
    peer.join()
    assert isinstance(results[0], RuntimeError) and reason in str(results[0])


def test_rejects_a_second_process_for_an_admitted_rank():
    owner, address = rendezvous(4)
    failures = []

    def admit():
        try:
            owner.accept(timeout=3)
        except TimeoutError as error:
            failures.append(error)

    accepting = threading.Thread(target=admit)
    accepting.start()
    results = []
    join(address, 1, 4, results=results)
    join(address, 1, 4, results=results)
    accepting.join()
    assert isinstance(results[0], tuple) and failures
    assert isinstance(results[1], RuntimeError) and "already joined" in str(results[1])


def test_requires_one_rank_per_host():
    owner, address = rendezvous()
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"boot": "zero"})
    peer.start()
    with pytest.raises(ValueError, match="different host"):
        owner.accept(timeout=10)
    peer.join()


def test_finds_the_interface_holding_an_address():
    assert host_ranks.interface_of("127.0.0.1") == "lo"
    with pytest.raises(RuntimeError):
        host_ranks.interface_of("203.0.113.7")


def test_multi_host_preparation_requires_a_hub_checkpoint(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="hub cache"):
        owner.prepare(tmp_path / "local-model", None, None,
                      checkpoint=SimpleNamespace(repository="org/model", revision="rev"))


def test_local_checkpoint_source_must_match_its_declared_directory(tmp_path):
    from types import SimpleNamespace

    owner, _ = rendezvous()
    owner.listener.close()
    with pytest.raises(ValueError, match="declared source"):
        owner.prepare(tmp_path / "source", None, None,
                      checkpoint=SimpleNamespace(repository=str(tmp_path / "other"), revision="path-id"))



def test_export_manifest_transfers_only_absent_files(tmp_path):
    from ignition.preparation.core_file import container_header, read_sources, write_sources
    from ignition.preparation.runtime_core_pb2 import ModelIndex, BundleIndex, Span
    from tests.preparation.test_export_transfer import transfer
    import hashlib

    data = container_header(8) + b'weights!'
    weights = tmp_path / (hashlib.sha256(data).hexdigest() + '.safetensors')
    weights.write_bytes(data)
    code = tmp_path / 'code.bin'
    code.write_bytes(b'kernel')
    bundle = BundleIndex(resources={'weights': Span(nbytes=8), 'kernel': Span(offset=4096, nbytes=6)})
    bundle.allocations.add(name='weights', file='weights')
    bundle.modules.add(name='kernel', file='kernel')
    manifest = tmp_path / 'rank.json'
    write_sources(manifest, ModelIndex(version=4, ranks=[bundle]),
                  [(0, weights, 4096, 8), (4096, code, 0, 6)])
    for iteration in range(2):
        destination = tmp_path / f'received-{iteration}' / 'rank.json'
        report = transfer(manifest, destination, tmp_path / 'cache', streams=2, no_weights=iteration == 1)
        assert report['files'] == (2 if iteration == 0 else 1)
        assert report['payload_bytes'] == (len(data) + 6 if iteration == 0 else 6)
        index, locate = read_sources(destination)
        for name, expected in [('weights', b'weights!'), ('kernel', b'kernel')]:
            path, offset, count = locate(index.ranks[0].resources[name])[0]
            assert path.read_bytes()[offset:offset + count] == expected


def test_export_subprocess_reopens_more_sources_than_descriptor_limit(tmp_path):
    import subprocess
    import sys
    from contextlib import ExitStack
    from tests.preparation.test_export_transfer import channels, manifest, receive, sockets, assert_contents

    path, contents = manifest(tmp_path / 'peer', 256, blob=False)
    code = """
import resource, socket, sys
from ignition.preparation.host_ranks import send_export_sources
from ignition.preparation.checkpoint_source import Channel
from tests.preparation.test_export_transfer import core
resource.setrlimit(resource.RLIMIT_NOFILE, (64, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
with socket.socket(fileno=int(sys.argv[1])) as control:
    control.settimeout(10)
    connections = [socket.socket(fileno=int(fd)) for fd in sys.argv[3:]]
    channels = [Channel(connection, b'k' * 32, server=False) for connection in connections]
    send_export_sources(control, core(sys.argv[2]), {}, channels=channels)
"""
    with ExitStack() as stack:
        control, peer = sockets(stack)
        roots, peers = channels(stack, 2)
        inherited = (peer.fileno(), *(channel.connection.fileno() for channel in peers))
        child = subprocess.Popen([sys.executable, '-c', code, str(peer.fileno()), str(path),
                                  *(str(channel.connection.fileno()) for channel in peers)],
                                 pass_fds=inherited, stderr=subprocess.PIPE)
        peer.close()
        for channel in peers:
            channel.connection.close()
        try:
            report = receive(control, roots, tmp_path / 'received.json', tmp_path / 'cache')
            _, errors = child.communicate(timeout=10)
            assert child.returncode == 0, errors.decode()
            assert report['files'] == 256
            assert_contents(tmp_path / 'received.json', contents)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)


def test_cluster_export_combines_received_sources_into_payload_core(tmp_path):
    from helios.tests.signing import publisher
    from ignition.preparation.core_file import combine
    from ignition.preparation.core_snapshot import export_options
    from tests.preparation.test_export_transfer import transfer
    from tests.preparation.payload_fixture import rank_source, manifest, schema
    from safetensors import safe_open

    local = rank_source(tmp_path / 'local', data=b'weights-0')
    remote = rank_source(tmp_path / 'remote', data=b'weights-1')
    received = tmp_path / 'received' / 'rank-1.json'
    report = transfer(remote, received, tmp_path / 'cache', streams=2)
    assert report['files'] == 3
    output = tmp_path / 'core'
    with export_options(tmp_path / 'cache'):
        combine(output, [local, received], [], publisher=publisher(), cluster=(2, 'fixture-cluster'))
    envelope = manifest(output)
    deployment = schema()('DeploymentBody').FromString(envelope.deployments[0].body)
    assert deployment.deployment_id == 'gb202-tp2-cluster'
    assert deployment.cluster.world == 2 and deployment.cluster.export_id == 'fixture-cluster'
    assert len(envelope.ranks) == 2
    contents = set()
    for path in output.rglob('*.safetensors'):
        with safe_open(path, framework='numpy') as file:
            for key in file.keys():
                contents.add(file.get_tensor(key).tobytes())
    assert {b'weights-0', b'weights-1'} <= contents


def test_host_export_cache_only_uses_native_workspace_and_staging(tmp_path, monkeypatch):
    """Cache-only host export passes no destination, propagates staging, and sets cache_only."""
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks, core_file, runtime_core

    calls = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            calls['stage'] = (destination, staging, cache)
            self.path = str(tmp_path / 'workspace')
            (tmp_path / 'workspace').mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / 'workspace' / f'rank-{rank}.json')

        def retain_sources(self, paths):
            calls.setdefault('retained', []).append(list(paths))

        def close(self):
            calls['closed'] = True

    def fake_export_model(model, images, storage, path, **kwargs):
        Path(path).write_text('{}')
        return SimpleNamespace(memory_inventory={})

    def fake_combine(destination, roots, peers, **kwargs):
        calls['combine'] = (destination, list(roots), kwargs)
        return SimpleNamespace(model='m', entry='e')

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(runtime_core, 'export_model', fake_export_model)
    monkeypatch.setattr(core_file, 'combine', fake_combine)
    monkeypatch.setattr(host_ranks, 'send_object', lambda control, value: None)
    from ignition.preparation import memory_inventory
    monkeypatch.setattr(memory_inventory, 'print_inventory', lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, '_export_channels', lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, 'export_receive_ranks',
        lambda requests, cache, no_weights, owners, stage: __import__('json').dumps(
            [{'inventory': {}, 'channels': [{'sent': 0, 'received': 0}], 'stats': {
                'payload_bytes': 0, 'payload_seconds': 0.0, 'payload_gbps': 0.0,
                'streams': 1, 'transport': 'fabric-tcp'}}]))

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    channel = SimpleNamespace(sent=0, received=0)
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=channel)}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])
    staging = tmp_path / 'staging'

    options = {}

    from ignition.preparation.core_snapshot import export_options
    with export_options(tmp_path / 'cache'):
        result = host_ranks.HostRankGroup.export(
            group, None, options=options, export_id='export', images=None,
            storage=storage, publisher=object(), staging=staging, form='directory')
    assert calls['stage'] == (None, staging, tmp_path / 'cache')
    assert calls['closed'] is True
    destination, _roots, kwargs = calls['combine']
    assert destination is None
    assert kwargs['cache_only'] is True
    assert result.model == 'm'


def test_host_export_without_configured_cache_fails_before_peer_commands(tmp_path, monkeypatch):
    """Missing core-cache configuration fails before any workspace or peer side effect."""
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import host_ranks

    side_effects = []

    class Stage:
        def __init__(self, *args):
            side_effects.append(('stage', args))

    monkeypatch.setattr(flare_heliopause, 'NativeExportStage', Stage)
    monkeypatch.setattr(host_ranks, 'send_object',
                        lambda control, value: side_effects.append(('send', value)))

    control = SimpleNamespace(fileno=lambda: 7)
    group = object.__new__(host_ranks.HostRankGroup)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(readers={}, streams=1, close=lambda: None)
    group._started = False
    group._closed = False

    # No export_options context: settings are absent.
    with pytest.raises(RuntimeError, match='configured core cache'):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id='export', images=None,
            storage=SimpleNamespace(host_regions=[]), publisher=object())
    assert side_effects == [], f"peer or workspace side effects: {side_effects}"


def test_host_rendezvous_validates_and_transmits_b12x_environment():
    import socket

    expected = {"B12X_W4A16_A4_PREFILL": "1"}
    owner = HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           b12x_environment=expected)
    address = f"127.0.0.1:{owner.listener.getsockname()[1]}"
    assert owner.b12x_environment == expected

    results = []
    peer = threading.Thread(target=join, args=(address, 1), kwargs={"results": results})
    peer.start()
    try:
        owner.accept(timeout=10)
        peer.join(timeout=10)
        assert len(results) == 1 and isinstance(results[0], tuple)
        control, executor, received = results[0]
        try:
            assert received == expected
        finally:
            control.close()
            executor.close()
    finally:
        for admitted in owner.peers.values():
            for sock in (admitted.control, admitted.executor):
                if sock is not None:
                    sock.close()
        owner.listener.close()

    for bad in ({"OTHER_VAR": "1"}, {"B12X_COMPILE_CACHE_DIR": "/tmp/x"}, {"B12X_FLAG": 1}):
        with pytest.raises(ValueError, match="b12x environment"):
            HostRendezvous("127.0.0.1:0", 2, identity="same", topology=topology("zero"),
                           b12x_environment=bad)

    # knock rejects malformed b12x_environment from rank zero and closes its control socket.
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def bad_server():
        conn, _ = listener.accept()
        with conn:
            host_ranks.receive_json(conn)
            host_ranks.send_json(conn, {
                "accepted": True,
                "session": "s",
                "b12x_environment": {"B12X_COMPILE_CACHE_DIR": "/bad"},
            })

    server = threading.Thread(target=bad_server)
    server.start()
    try:
        with pytest.raises(ValueError, match="b12x environment"):
            knock(f"127.0.0.1:{port}", 1, 2, identity="same", topology=topology("peer1"), timeout=5)
    finally:
        server.join(timeout=5)
        listener.close()


def test_join_applies_b12x_environment_after_knock_before_importing_b12x(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from ignition.cli import serve
    from ignition.cli.config import Configuration

    peer_cache = tmp_path / "peer-kernels"
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[paths]\nkernel_cache = "{peer_cache.as_posix()}"\n')
    config = Configuration.load(cfg_path)
    gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                          free_bytes=1 << 36, capability=(12, 1))
    events = []

    class FakeSocket:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    control, executor = FakeSocket(), FakeSocket()
    monkeypatch.setattr(serve.Configuration, "load", lambda path: config)
    monkeypatch.setattr(serve.Host, "discover", lambda: SimpleNamespace(gpus=(gpu,)))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: (events.append("source_identity") or "id"))
    monkeypatch.setattr(host_ranks, "local_topology", lambda g: {"host": "peer"})

    def fake_knock(*args, **kwargs):
        events.append("knock")
        return control, executor, {"B12X_W4A16_A4_PREFILL": "1"}

    def fake_apply(cfg, gpus, b12x=()):
        events.append(("environment.apply", tuple(gpus), dict(b12x)))

    def fake_serve_peer(ctrl, exec_, rank, world, **kwargs):
        events.append(("serve_peer", Path(kwargs["kernel_cache"])))

    monkeypatch.setattr(host_ranks, "knock", fake_knock)
    monkeypatch.setattr(serve.environment, "apply", fake_apply)
    monkeypatch.setattr(host_ranks, "serve_peer", fake_serve_peer)

    args = SimpleNamespace(config=cfg_path, gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
    assert serve.join(args) == 0
    assert events == [
        "source_identity",
        "knock",
        ("environment.apply", (gpu,), {"B12X_W4A16_A4_PREFILL": "1"}),
        ("serve_peer", peer_cache),
    ]

    # If environment.apply fails after knock, join closes both rendezvous sockets.
    control2, executor2 = FakeSocket(), FakeSocket()
    monkeypatch.setattr(host_ranks, "knock", lambda *a, **kw: (control2, executor2, {"B12X_W4A16_A4_PREFILL": "1"}))
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("apply boom")))
    with pytest.raises(RuntimeError, match="apply boom"):
        serve.join(args)
    assert control2.closed and executor2.closed


def test_join_does_not_import_b12x_or_torch_before_environment_apply(tmp_path):
    import subprocess
    import sys

    code = r'''
import sys
from pathlib import Path
from types import SimpleNamespace
from ignition.cli import serve
from ignition.cli.config import Configuration
from ignition.preparation import host_ranks

tmp = Path(sys.argv[1])
cfg = Configuration.load(tmp / "config.toml")
gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-peer", total_bytes=1 << 37,
                      free_bytes=1 << 36, capability=(12, 1))
serve.Configuration.load = lambda path: cfg
serve.Host.discover = lambda: SimpleNamespace(gpus=(gpu,))
host_ranks.source_identity = lambda: "id"
host_ranks.local_topology = lambda g: {"host": "peer"}
host_ranks.knock = lambda *a, **kw: (SimpleNamespace(close=lambda: None), SimpleNamespace(close=lambda: None),
                                     {"B12X_W4A16_A4_PREFILL": "1"})

def check_apply(configuration, gpus, b12x=()):
    assert "torch" not in sys.modules, "torch imported before environment.apply"
    assert "b12x" not in sys.modules, "b12x imported before environment.apply"
    assert "flashinfer" not in sys.modules, "flashinfer imported before environment.apply"
    assert dict(b12x) == {"B12X_W4A16_A4_PREFILL": "1"}

serve.environment.apply = check_apply
host_ranks.serve_peer = lambda *a, **kw: None
args = SimpleNamespace(config=tmp / "config.toml", gpu=0, rendezvous="127.0.0.1:29630", rank=1, ranks=2)
assert serve.join(args) == 0
'''
    (tmp_path / "config.toml").write_text("")
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_serve_peer_remaps_kernel_cache_and_forwards_export_options(tmp_path, monkeypatch):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    observed = {}

    def prepare(snapshot, config, *, rank, group, progress=None):
        observed["rank"] = rank
        observed["kernel_cache"] = config.kernel_cache
        return SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: None)

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_kernel_cache"] = active.kernel_cache
        observed["export_remote_cache"] = active.remote_cache
        observed["export_no_weights"] = active.no_weights
        return SimpleNamespace(memory_inventory={}, native_output=None)

    config = BasePreparationConfig(kernel_cache=rank0_cache)
    assignment = {
        "config": config,
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
    }
    commands = iter((
        ("checkpoint-source", None),
        assignment,
        ("export", {}, core_snapshot.ExportOptions(tmp_path / "rank0-core", no_weights=True, kernel_cache=rank0_cache)),
        "close",
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_object", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "send_object", lambda *args: None)
    monkeypatch.setattr(host_ranks, "send_export_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=tmp_path, core_cache=tmp_path / "peer-core",
            kernel_cache=peer_cache, identity="test",
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert observed == {
        "rank": 1,
        "kernel_cache": Path(peer_cache),
        "export_kernel_cache": peer_cache,
        "export_remote_cache": True,
        "export_no_weights": True,
    }


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_serve_peer_binds_lcm_export_options_before_prepare_and_during_export(tmp_path, monkeypatch, cache_enabled):
    import contextlib
    import signal
    from pathlib import Path
    from types import SimpleNamespace
    import flare_heliopause
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source as transport, core_snapshot, runtime_core
    from ignition.preparation.bootstrap import BasePreparationConfig

    rank0_cache = tmp_path / "rank0-host" / "kernels"
    peer_cache = tmp_path / "peer-host" / "kernels"
    atom_dir = tmp_path / "atoms"
    observed = {"events": []}

    def prepare(snapshot, config, *, rank, group, progress=None):
        active = core_snapshot._OPTIONS.get()
        observed["prep_cache"] = None if active is None else active.cache
        observed["prep_lcm_shards"] = core_snapshot.current_lcm_shards()
        observed["prep_atom_dir"] = None if active is None else active.lcm_atom_dir
        observed["prep_kernel_cache"] = None if active is None else active.kernel_cache
        return SimpleNamespace(
            memory_report={},
            manifest=lambda: None,
            close=lambda: observed["events"].append("model_close"),
        )

    class FakeSource:
        def __init__(self, *args, **kwargs):
            self.stats = {"payload_bytes": 0}
            self.streams = 1
            self.channel_stats = []

        def activate(self):
            return contextlib.nullcontext(tmp_path)

        def finish(self, *, keep_transport=False):
            pass

        def report(self):
            return {"transport": "test", "payload_seconds": 0.0, "payload_gbps": 0.0}

        def close_transport(self):
            pass

        def close(self):
            pass

    class FakeStage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "stage" / f"rank-{rank}.json")

        def close(self):
            pass

    class Control:
        def getsockname(self):
            return "127.0.0.1", 0

        def close(self):
            pass

    def fake_export_model(*args, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["export_cache"] = active.cache
        observed["export_lcm_shards"] = active.lcm_shards
        observed["export_atom_dir"] = active.lcm_atom_dir
        observed["export_remote_cache"] = active.remote_cache
        observed["export_kernel_cache"] = active.kernel_cache
        return SimpleNamespace(memory_inventory={}, native_output=None, owners=("model",))

    opts = core_snapshot.ExportOptions(
        tmp_path / "rank0-core" if cache_enabled else None,
        no_weights=False,
        kernel_cache=rank0_cache,
        remote_cache=cache_enabled,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
    )
    assignment = {
        "config": BasePreparationConfig(kernel_cache=rank0_cache),
        "prepare": prepare,
        "store": ("127.0.0.1", 1234),
        "exporting": False,
        "export_options": opts,
    }
    commands = iter((
        ("checkpoint-source", None),
        assignment,
        ("export", {}, opts),
        "close",
    ))

    monkeypatch.setattr(transport, "RemoteSource", FakeSource)
    monkeypatch.setattr(transport, "token", lambda path: b"test" * 8)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *args, **kwargs: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *args: None)
    monkeypatch.setattr(host_ranks, "receive_object", lambda *args: next(commands))
    monkeypatch.setattr(host_ranks, "send_object", lambda *args: None)
    monkeypatch.setattr(
        host_ranks,
        "send_export_sources",
        lambda _control, core, _inv, **_kw: observed["events"].append(("send_sources", core.owners)),
    )
    monkeypatch.setattr(flare_heliopause, "NativeExportStage", FakeStage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *args, **kwargs: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    peer_core_cache = tmp_path / "peer-core"
    staging_arg = tmp_path if cache_enabled else None
    expected_atom_parent = tmp_path if cache_enabled else peer_core_cache
    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            Control(), SimpleNamespace(close=lambda: None), 1, 2,
            hub_cache=tmp_path, export_staging=staging_arg, core_cache=peer_core_cache,
            kernel_cache=peer_cache, identity="test",
        )
    finally:
        signal.signal(signal.SIGINT, previous)

    assert (observed["prep_cache"] is not None) is cache_enabled
    assert observed["prep_lcm_shards"] == 4
    assert observed["prep_kernel_cache"] == Path(peer_cache)
    assert observed["export_lcm_shards"] == 4
    assert (observed["export_cache"] is not None) is cache_enabled
    assert observed["export_remote_cache"] is cache_enabled
    assert observed["export_kernel_cache"] == Path(peer_cache)
    assert observed["events"].index("model_close") < observed["events"].index(("send_sources", ()))
    # Peer hosts must remap rank zero's lcm_atom_dir to a shared peer-local transient directory
    # under export_staging (falling back to core_cache when export_staging is unset) and reclaim it.
    assert observed["prep_atom_dir"] is not None
    assert observed["prep_atom_dir"] == observed["export_atom_dir"]
    assert observed["prep_atom_dir"] != atom_dir
    assert observed["prep_atom_dir"].parent == expected_atom_parent
    assert not observed["prep_atom_dir"].exists()


def test_host_export_preserves_lcm_and_remote_cache_options_on_rank_zero(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import core_file, core_snapshot, host_ranks, memory_inventory, runtime_core

    observed = {}

    class Stage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "workspace")
            (tmp_path / "workspace").mkdir(exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / "workspace" / f"rank-{rank}.json")

        def retain_sources(self, paths):
            pass

        def close(self):
            pass

    def fake_export_model(model, images, storage, path, **kwargs):
        active = core_snapshot._OPTIONS.get()
        observed["active"] = active
        Path(path).write_text("{}")
        return SimpleNamespace(memory_inventory={})

    monkeypatch.setattr(flare_heliopause, "NativeExportStage", Stage)
    monkeypatch.setattr(runtime_core, "export_model", fake_export_model)
    monkeypatch.setattr(core_file, "combine", lambda *a, **kw: SimpleNamespace(model="m", entry="e"))
    monkeypatch.setattr(host_ranks, "send_object", lambda control, value: None)
    monkeypatch.setattr(memory_inventory, "print_inventory", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_export_channels", lambda channels: [])
    monkeypatch.setattr(
        flare_heliopause, "export_receive_ranks",
        lambda requests, cache, no_weights, owners, stage, lcm_atom_dir=None: (
            observed.update({"receive_lcm_atom_dir": lcm_atom_dir})
            or __import__("json").dumps(
                [{"inventory": {}, "channels": [{"sent": 0, "received": 0}], "stats": {
                    "payload_bytes": 0, "payload_seconds": 0.0, "payload_gbps": 0.0,
                    "streams": 1, "transport": "fabric-tcp"}}])
        ),
    )

    group = object.__new__(host_ranks.HostRankGroup)
    control = SimpleNamespace(fileno=lambda: 7)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=control)})
    group.model = object()
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=SimpleNamespace(
            connection=SimpleNamespace(fileno=lambda: 8),
            key=b"\x00" * 32,
            send_role=b"send",
            receive_role=b"recv",
            sent=0,
            received=0,
        ))},
        streams=1,
        close=lambda: None,
    )
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: None
    storage = SimpleNamespace(host_regions=[])

    atom_dir = tmp_path / "atoms"
    kernel_cache = tmp_path / "kernels"
    with core_snapshot.export_options(
        tmp_path / "cache",
        kernel_cache=kernel_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=4,
    ):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )

    assert observed["active"].lcm_shards == 4
    assert observed["active"].lcm_atom_dir == atom_dir
    assert observed["active"].remote_cache is True
    assert observed["active"].kernel_cache == kernel_cache
    assert observed["receive_lcm_atom_dir"] == atom_dir

    # Throwaway child directory export (`path != None`) may omit core_cache while preserving lcm_atom_dir.
    observed.clear()
    child_dest = tmp_path / "child-core"
    with core_snapshot.export_options(
        None,
        kernel_cache=kernel_cache,
        remote_cache=True,
        lcm_atom_dir=atom_dir,
        lcm_shards=12,
    ):
        host_ranks.HostRankGroup.export(
            group, child_dest, options={}, export_id="export-child", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )
    assert observed["active"].cache is None
    assert observed["active"].lcm_shards == 12
    assert observed["receive_lcm_atom_dir"] == atom_dir

    with core_snapshot.export_options(None), pytest.raises(RuntimeError, match="configured core cache"):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="export", images=None,
            storage=storage, publisher=object(),
        )


def test_host_session_rendezvous_dispatches_subset_and_full_tp_children():
    import threading
    from ignition.preparation.host_ranks import HostSessionRendezvous, knock, serve_peer_session

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous("127.0.0.1:0", 4, identity="same-src", topology=topo("zero"))
    port = session.listener.getsockname()[1]
    address = f"127.0.0.1:{port}"

    peer_invocations = {1: [], 2: [], 3: []}
    peer_codes = {}

    def peer_main(rank):
        control, executor, b12x_env = knock(
            address, rank, 4, identity="same-src", topology=topo(f"peer-{rank}")
        )
        assert executor is None
        assert b12x_env is None

        def fake_runner(cmd, *, label):
            peer_invocations[rank].append((label, list(cmd)))
            return 0

        peer_codes[rank] = serve_peer_session(
            control, rank=rank, gpu=0, config="/tmp/cfg.toml",
            checkpoint_token_file="/tmp/tok", runner=fake_runner,
        )

    threads = [threading.Thread(target=peer_main, args=(r,)) for r in (1, 2, 3)]
    for t in threads:
        t.start()

    try:
        topologies = session.accept(timeout=10.0)
        assert [t["host"] for t in topologies] == ["zero", "peer-1", "peer-2", "peer-3"]

        root_runs = []
        # Child 1: TP3 uses ranks 1 and 2 only; rank 3 stays idle.
        session.run_child(
            3, "127.0.0.1:39003", label="tp3",
            root_runner=lambda: root_runs.append(("tp3", 3)),
        )
        # Child 2: TP4 uses ranks 1, 2, and 3.
        session.run_child(
            4, "127.0.0.1:39004", label="tp4",
            root_runner=lambda: root_runs.append(("tp4", 4)),
        )
        session.finish()
    finally:
        session.abort()
        for t in threads:
            t.join(timeout=10.0)

    assert root_runs == [("tp3", 3), ("tp4", 4)]
    assert peer_codes == {1: 0, 2: 0, 3: 0}
    assert [lbl for lbl, _ in peer_invocations[1]] == ["tp3", "tp4"]
    assert [lbl for lbl, _ in peer_invocations[2]] == ["tp3", "tp4"]
    assert [lbl for lbl, _ in peer_invocations[3]] == ["tp4"]
    # Verify child join CLI args carry the exact per-child rendezvous and world size.
    tp3_cmd = peer_invocations[1][0][1]
    assert "127.0.0.1:39003" in tp3_cmd and "--ranks" in tp3_cmd
    assert tp3_cmd[tp3_cmd.index("--ranks") + 1] == "3"
    tp4_cmd = peer_invocations[3][0][1]
    assert "127.0.0.1:39004" in tp4_cmd and tp4_cmd[tp4_cmd.index("--ranks") + 1] == "4"
    assert "--config" in tp4_cmd and "--checkpoint-token-file" in tp4_cmd


def test_host_export_releases_local_model_before_receiving_peers(tmp_path, monkeypatch):
    """Rank zero retains local leases and closes its prepared model/host regions before receiving peers."""
    import json
    from types import SimpleNamespace

    import flare_heliopause
    from ignition.preparation import core_file, core_snapshot, host_ranks, runtime_core

    events = []

    class Stage:
        def __init__(self, destination, staging, cache):
            self.path = str(tmp_path / "stage")
            (tmp_path / "stage").mkdir(parents=True, exist_ok=True)

        def rank_path(self, rank):
            return str(tmp_path / f"rank-{rank}.json")

        def retain_sources(self, roots):
            events.append(("retain", [str(r) for r in roots]))

        def close(self):
            events.append(("stage_close",))

    class FakeModel:
        def close(self):
            events.append(("model_close",))

    class FakeRegion:
        def close(self):
            events.append(("region_close",))

    fake_core = SimpleNamespace(memory_inventory={"rank": 0}, owners=("model", "storage"))

    monkeypatch.setattr(flare_heliopause, "NativeExportStage", Stage)
    monkeypatch.setattr(host_ranks, "send_object", lambda _control, value: events.append(("send", value[0])))
    monkeypatch.setattr(runtime_core, "export_model", lambda *_a, **_kw: fake_core)
    monkeypatch.setattr(
        flare_heliopause,
        "export_receive_ranks",
        lambda *_a, **_kw: (
            events.append(("receive_ranks", fake_core.owners))
            or json.dumps(
                [{"inventory": {"rank": 1}, "channels": [{"sent": 0, "received": 0}], "stats": {
                    "payload_bytes": 0, "payload_seconds": 0.0, "payload_gbps": 0.0,
                    "streams": 1, "transport": "fabric-tcp"}}]
            )
        ),
    )
    monkeypatch.setattr(core_file, "combine", lambda *_a, **_kw: SimpleNamespace(entry_path=tmp_path / "out"))
    monkeypatch.setattr("ignition.preparation.memory_inventory.print_inventory", lambda *_a, **_kw: None)

    group = object.__new__(host_ranks.HostRankGroup)
    group.rendezvous = SimpleNamespace(world=2, peers={1: SimpleNamespace(control=SimpleNamespace(fileno=lambda: 7))})
    group.model = FakeModel()
    group.checkpoint_fabric = SimpleNamespace(
        readers={(1, 0): SimpleNamespace(channel=SimpleNamespace(
            connection=SimpleNamespace(fileno=lambda: 8),
            key=b"\x00" * 32,
            send_role=b"send",
            receive_role=b"recv",
            sent=0,
            received=0,
        ))},
        streams=1,
        close=lambda: None,
    )
    group._started = False
    group._closed = False
    group._close_checkpoint_fabric = lambda: None
    group.close = lambda: events.append(("group_close",))
    storage = SimpleNamespace(host_regions=[FakeRegion()])

    with core_snapshot.export_options(tmp_path / "cache"):
        host_ranks.HostRankGroup.export(
            group, None, options={}, export_id="exp", images=None,
            storage=storage, publisher=object(), staging=tmp_path / "staging", form="directory",
        )

    assert events.index(("retain", [str(tmp_path / "rank-0.json")])) < events.index(("model_close",))
    assert events.index(("model_close",)) < events.index(("receive_ranks", ()))
    assert events.index(("region_close",)) < events.index(("receive_ranks", ()))
    assert events.index(("receive_ranks", ())) < events.index(("group_close",))


def test_host_session_run_child_cancels_root_and_aborts_immediately_on_early_peer_failure():
    import threading
    import time
    from ignition.preparation.host_ranks import HostSessionRendezvous, knock, serve_peer_session

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous("127.0.0.1:0", 3, identity="same-src", topology=topo("zero"))
    address = f"127.0.0.1:{session.listener.getsockname()[1]}"
    peer2_stopped = threading.Event()
    peer_codes = {}

    def peer_main(rank):
        control, executor, _ = knock(address, rank, 3, identity="same-src", topology=topo(f"peer-{rank}"))
        assert executor is None

        def fake_runner(cmd, *, label):
            if rank == 1:
                return 7
            # Peer 2 blocks until the session aborts and disconnects it.
            peer2_stopped.wait(timeout=5.0)
            return 0

        peer_codes[rank] = serve_peer_session(control, rank=rank, gpu=0, runner=fake_runner)
        if rank == 2:
            peer2_stopped.set()

    threads = [threading.Thread(target=peer_main, args=(r,)) for r in (1, 2)]
    for t in threads:
        t.start()

    root_cancelled = threading.Event()
    t0 = time.monotonic()
    try:
        session.accept(timeout=10.0)

        def blocking_root():
            if not root_cancelled.wait(timeout=5.0):
                raise AssertionError("root_runner was never cancelled on peer failure")
            raise RuntimeError("root terminated after cancel")

        with pytest.raises(RuntimeError, match="rank 1: exited with code 7"):
            session.run_child(
                3, "127.0.0.1:39099", label="tp3",
                root_runner=blocking_root,
                cancel_root=root_cancelled.set,
            )
    finally:
        peer2_stopped.set()
        session.abort()
        for t in threads:
            t.join(timeout=5.0)

    elapsed = time.monotonic() - t0
    assert root_cancelled.is_set()
    assert elapsed < 3.0, f"run_child should abort immediately on peer failure, took {elapsed:.2f}s"
    assert peer_codes[1] == 7


def test_serve_peer_session_terminates_child_process_group_on_sigterm_and_checks_parent_pid(tmp_path):
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time

    from ignition.preparation import host_ranks

    # Dead parent PID fails closed immediately.
    assert host_ranks.bind_parent_death_signal(os.getppid()) is True
    assert host_ranks.bind_parent_death_signal(os.getpid() + 999999) is False

    # Spawn a real outer subprocess running serve_peer_session that spawns a sleeping child process,
    # send SIGTERM to the outer process (mirroring Orbit agent teardown), and confirm the detached
    # child process is terminated promptly without surviving as an orphan.
    pid_file = tmp_path / "child.pid"
    sock_a, sock_b = socket.socketpair()
    try:
        child_script = (
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
        )
        outer_script = f"""
import socket, sys
from ignition.preparation import host_ranks
host_ranks.ignition_child_command = lambda _argv: [sys.executable, '-c', {child_script!r}]
sock = socket.socket(fileno={sock_b.fileno()})
raise SystemExit(host_ranks.serve_peer_session(sock, rank=1, gpu=0))
"""
        os.set_inheritable(sock_b.fileno(), True)
        outer = subprocess.Popen(
            [sys.executable, "-c", outer_script],
            pass_fds=(sock_b.fileno(),),
        )
        sock_b.close()
        host_ranks.send_json(sock_a, {"cmd": "run_child", "rendezvous": "127.0.0.1:39999", "world": 2, "label": "tp2"})
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "child subprocess did not start"
            time.sleep(0.02)
        child_pid = int(pid_file.read_text().strip())

        outer.send_signal(signal.SIGTERM)
        outer.wait(timeout=3.0)
        # Child process must exit promptly (no orphan surviving SIGTERM).
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"detached child {child_pid} survived SIGTERM of serve_peer_session"
    finally:
        sock_a.close()
        try:
            sock_b.close()
        except OSError:
            pass


def test_bind_rendezvous_socket_hands_off_bound_listener_fd_to_host_rendezvous():
    import os
    import threading
    from ignition.preparation.host_ranks import HostRendezvous, bind_rendezvous_socket, knock

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    sock, address = bind_rendezvous_socket("127.0.0.1")
    dup_fd = os.dup(sock.fileno())
    sock.close()
    rendezvous = HostRendezvous(address, 2, identity="same-src", topology=topo("zero"), listener_fd=dup_fd)
    assert f"{rendezvous.address[0]}:{rendezvous.address[1]}" == address

    peer_sockets = []

    def peer_connect():
        control, executor, _ = knock(address, 1, 2, identity="same-src", topology=topo("peer-1"))
        peer_sockets.extend([control, executor])

    thread = threading.Thread(target=peer_connect)
    thread.start()
    try:
        topologies = rendezvous.accept(timeout=5.0)
        assert [t["host"] for t in topologies] == ["zero", "peer-1"]
    finally:
        thread.join(timeout=5.0)
        for peer in rendezvous.peers.values():
            for s in (peer.control, peer.executor):
                if s is not None:
                    s.close()
        for s in peer_sockets:
            s.close()


def test_serve_peer_session_sigterm_terminates_child_once_even_when_sigterm_ignored(tmp_path):
    import os
    import signal
    import socket
    import subprocess
    import sys
    import time

    from ignition.preparation import host_ranks

    pid_file = tmp_path / "child.pid"
    calls_file = tmp_path / "terminate_calls.txt"
    sock_a, sock_b = socket.socketpair()
    try:
        # Child ignores SIGTERM so _terminate_process_group must escalate to SIGKILL and reap it.
        child_script = (
            "import os, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "time.sleep(60)"
        )
        outer_script = f"""
import socket, sys
from pathlib import Path
from ignition.preparation import host_ranks

orig_term = host_ranks._terminate_process_group
calls = []
def counting_term(proc, *, grace_seconds=5.0):
    calls.append(grace_seconds)
    Path({str(calls_file)!r}).write_text(str(len(calls)))
    return orig_term(proc, grace_seconds=grace_seconds)

host_ranks._terminate_process_group = counting_term
host_ranks.ignition_child_command = lambda _argv: [sys.executable, '-c', {child_script!r}]
sock = socket.socket(fileno={sock_b.fileno()})
raise SystemExit(host_ranks.serve_peer_session(sock, rank=1, gpu=0))
"""
        os.set_inheritable(sock_b.fileno(), True)
        outer = subprocess.Popen(
            [sys.executable, "-c", outer_script],
            pass_fds=(sock_b.fileno(),),
        )
        sock_b.close()
        host_ranks.send_json(sock_a, {"cmd": "run_child", "rendezvous": "127.0.0.1:39998", "world": 2, "label": "tp2"})
        deadline = time.monotonic() + 5.0
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "child subprocess did not start"
            time.sleep(0.02)
        child_pid = int(pid_file.read_text().strip())

        t0 = time.monotonic()
        outer.send_signal(signal.SIGTERM)
        rc = outer.wait(timeout=3.0)
        elapsed = time.monotonic() - t0
        assert rc == 128 + signal.SIGTERM
        assert calls_file.read_text().strip() == "1", "SIGTERM unwind must terminate the child process group exactly once"
        assert elapsed < 1.5, f"SIGTERM teardown should complete promptly, took {elapsed:.2f}s"

        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"SIGKILL escalation failed to terminate child {child_pid}"
    finally:
        sock_a.close()
        try:
            sock_b.close()
        except OSError:
            pass


def test_host_session_run_child_aborts_dispatched_peers_if_dispatch_fails():
    import socket
    from ignition.preparation.host_ranks import HostSessionRendezvous, _Peer

    def topo(name):
        return {
            "host": name,
            "boot_id": f"boot-{name}",
            "gpu": {"name": "NVIDIA GB10", "uuid": f"GPU-{name}", "total_bytes": 128 << 30,
                    "free_bytes": 120 << 30, "capability": [12, 1], "integrated": True},
            "rdma": [],
        }

    session = HostSessionRendezvous("127.0.0.1:0", 3, identity="same-src", topology=topo("zero"))
    s1_a, s1_b = socket.socketpair()
    s2_a, s2_b = socket.socketpair()
    try:
        # Close peer 2's socket before dispatch so sending to rank 2 fails after rank 1 was sent.
        s2_a.close()
        s2_b.close()
        session.peers[1] = _Peer(1, topo("peer-1"), s1_a)
        session.peers[2] = _Peer(2, topo("peer-2"), s2_a)
        with pytest.raises(OSError):
            session.run_child(3, "127.0.0.1:39099", label="tp3", root_runner=lambda: None)
        assert session._closed is True
        # Rank 1's peer socket sees EOF once dispatch failed and aborted the session.
        s1_b.settimeout(2.0)
        # Drain the dispatched run_child frame, then expect EOF.
        data = b""
        while True:
            chunk = s1_b.recv(4096)
            if not chunk:
                break
            data += chunk
        assert b"run_child" in data
    finally:
        session.abort()
        for s in (s1_a, s1_b):
            try:
                s.close()
            except OSError:
                pass


