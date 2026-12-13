# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run one rank's share of rank zero's direct steps: copy inputs, then replay a graph or call its forward.

A step is a plain message: the graph's name, the input byte ranges to write
(the same partial uploads Helios writes, leaving every other byte of the
resident input buffers unchanged), and the frame index and submission sequence
the graph's completion record carries. Rank zero decides every step and sends
it to each peer over the rank's executor connection before running it itself,
so every rank executes the same graphs in the same order; the collectives
inside each graph join the ranks' GPU work. A rank finishes each step before
taking the next, which keeps its pinned staging and the next step's uploads
ordered without events, then reports the step's graph time to rank zero.
Graph time spans the graph alone, from after its uploads until it completes,
as Helios's frame events do, and a step's time is its slowest rank's.

With `eager`, a rank calls the forward each graph captured, compiled where
preparation compiled it, on the same buffers instead of replaying the graph.
Eager execution releases the captured graphs first so their memory pool can
hold the forwards' temporaries.
"""

import math
import os
import struct
import time

import torch

from ignition.preparation.host_ranks import receive_json, receive_object, send_json, send_object

_RESERVED = ("frame_index", "submission_sequence")


def replay_startup_tuning(model, stream):
    """Initialize diagnostic graph bindings before requests on every rank."""
    manifest = model.manifest()
    referenced = {binding["tuning_graph"] for graph in manifest["graphs"]
                  for binding in graph.get("tuned_bindings", ())}
    names = tuple(graph["name"] for graph in manifest.get("tuning_graphs", ())
                  if graph["name"] in referenced)
    buffers = {buffer["name"]: buffer for buffer in manifest["buffers"]}
    storage = {field for graph in manifest.get("tuning_graphs", ()) if graph["name"] in referenced
               for field in (*graph["outputs"], graph["status_buffer"])}
    signature = (
        tuple((graph["name"], tuple(graph["outputs"]), graph["status_buffer"])
              for graph in manifest.get("tuning_graphs", ()) if graph["name"] in referenced),
        tuple((graph["name"], tuple((binding["buffer"], binding["tuning_graph"])
                                   for binding in graph.get("tuned_bindings", ())))
              for graph in manifest["graphs"]),
        tuple((name, buffers[name]["dtype"], buffers[name]["nbytes"],
               tuple(buffers[name]["shape"]), tuple(buffers[name]["strides"])) for name in sorted(storage)),
    )
    coordinator = getattr(model.session, "_coordinator", None)
    if coordinator is not None and not coordinator.same_on_every_rank(signature):
        raise RuntimeError("diagnostic startup tuning graph order or binding schema differs across ranks")
    for name in names:
        tuner = model.tuning_graphs[name]
        status = model.buffers[tuner.status_buffer]
        error = None
        try:
            with torch.cuda.stream(stream):
                status.fill_(-1)
                tuner.graph.replay()
        except BaseException as failure:
            error = failure
        deadline = time.monotonic() + 120
        try:
            while not stream.query():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"diagnostic startup tuning graph {name!r} did not drain")
                time.sleep(.001)
        except BaseException:
            # A rank may still access its peers' storage; process teardown must reclaim it.
            os.abort()
        if error is not None:
            # A partial launch can leave a peer waiting inside its graph.
            os.abort()
        value = int(status.item())
        agreed = coordinator is None or coordinator.same_on_every_rank(value)
        if value != 0 or not agreed:
            raise RuntimeError(f"diagnostic startup tuning graph {name!r} failed: local status {value}")


class StepRunner:
    """Execute steps on one rank's prepared model."""

    def __init__(self, model, *, eager):
        if eager and model.forwards is None:
            raise RuntimeError("this recipe retains no prepared forwards; --eager requires them")
        self.model, self.eager = model, eager
        self.device = torch.device("cuda", model.device)
        self.inputs = {name: frozenset((*signature.inputs, *_RESERVED))
                       for name, signature in model.signatures.items()}
        self.confidence_graphs = frozenset(name for name, signature in model.signatures.items()
                                           if signature.confidence_width)
        self.staging = {}
        # Collective runtimes that report transport failures only when asked, after each step.
        health, seen = [], set()
        for resource in model.resources:
            if callable(getattr(resource, "check_health", None)) and id(resource) not in seen:
                seen.add(id(resource))
                health.append(resource)
        self.health = tuple(health)
        torch.cuda.set_device(self.device)
        torch.cuda.synchronize(self.device)
        self.stream = torch.cuda.Stream(self.device)
        replay_startup_tuning(model, self.stream)
        if eager:
            from ignition.preparation.capture import reset_captured_graphs

            reset_captured_graphs(model.graphs)
            torch.cuda.empty_cache()
        self.started = torch.cuda.Event(enable_timing=True)
        self.finished = torch.cuda.Event(enable_timing=True)

    def _upload(self, name, offset, data, *, staging_key=None):
        target = self.model.buffers[name].view(-1)
        size = target.element_size()
        if offset % size or len(data) % size or offset + len(data) > target.numel() * size or not data:
            raise ValueError(f"misaligned or out-of-range upload to {name}")
        key = name if staging_key is None else staging_key
        staging = self.staging.get(key)
        if staging is None:
            staging = self.staging[key] = torch.empty(target.numel(), dtype=target.dtype, pin_memory=True)
        start, count = offset // size, len(data) // size
        staging[start:start + count].copy_(torch.frombuffer(bytearray(data), dtype=target.dtype))
        target[start:start + count].copy_(staging[start:start + count], non_blocking=True)

    def run(self, step):
        """Execute one step and return its graph nanoseconds, from after its uploads through the graph.

        The interval starts where Helios's frame `started` event does, so input
        staging is not graph time. An eager step's interval is its forward's,
        Python launches included.
        """
        name = step["graph"]
        allowed = self.inputs.get(name)
        if allowed is None:
            raise ValueError(f"step names unknown graph {name!r}")
        with torch.cuda.stream(self.stream), torch.no_grad():
            for buffer, offset, data in step["uploads"]:
                if buffer not in allowed or buffer in _RESERVED:
                    raise ValueError(f"graph {name} does not bind input {buffer}")
                self._upload(buffer, offset, data)
            self._upload("frame_index", 0, struct.pack("<i", step["frame"]))
            self._upload("submission_sequence", 0, struct.pack("<q", step["sequence"]))
            self.started.record(self.stream)
            if self.eager:
                self.model.forwards[name]()
            else:
                self.model.graphs[name].replay()
            self.finished.record(self.stream)
        self.finished.synchronize()
        for runtime in self.health:
            runtime.check_health()
        # Helios rounds the event interval to nanoseconds half away from zero.
        return int(math.floor(self.started.elapsed_time(self.finished) * 1e6 + .5))

    def records(self, frame):
        """The completion records the last step wrote to `frame`, one row per request slot."""
        return self.model.buffers["completion_records"][frame].cpu().numpy()

    def close(self):
        torch.cuda.synchronize(self.device)


class RankSteps:
    """Rank zero's side: send every step to each peer, then run it here."""

    def __init__(self, model, peers, *, eager):
        self.runner = StepRunner(model, eager=eager)
        self.peers = tuple(peers)
        self.stopped = False

    def run(self, step):
        """Execute a step on every rank; returns its graph nanoseconds on the slowest rank, as Helios takes them."""
        for peer in self.peers:
            send_object(peer, step)
        nanos = self.runner.run(step)
        for rank, peer in enumerate(self.peers, 1):
            try:
                reply = receive_json(peer)
            except ConnectionError as error:
                raise RuntimeError(f"rank {rank} stopped during direct step {step['sequence']}") from error
            nanos = max(nanos, int(reply["graph_ns"]))
        return nanos

    def records(self, frame):
        return self.runner.records(frame)

    def confidence(self, graph, frame):
        if graph not in self.runner.confidence_graphs:
            return None
        return self.runner.model.buffers["proposal_confidence"][frame].cpu().tolist()

    def stop(self):
        """End every peer's step loop; peers then close their models with this rank."""
        if self.stopped:
            return
        self.stopped = True
        for peer in self.peers:
            send_object(peer, None)
        self.runner.close()


def serve_peer(model, connection, *, eager):
    """Execute rank zero's steps, in order, reporting each one's graph time, until it sends the stop message."""
    runner = StepRunner(model, eager=eager)
    while (step := receive_object(connection)) is not None:
        send_json(connection, {"graph_ns": runner.run(step)})
    runner.close()
