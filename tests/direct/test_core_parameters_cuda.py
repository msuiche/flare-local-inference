# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Live GPU direct-execution qualification for core-declared FP32 core_parameters.

Captures real CUDA graphs for maintenance, prefill, resume, and speculative rounds
with a declared CORE_PARAMETER input (`gain`), serves them through `DirectServer`
in both graph-replay and `--eager` modes, and verifies `/v1/models` advertisement,
mixed-parameter concurrent batches, speculative verification rounds, prefix-cache
checkpoint isolation, `-0.0` canonicalization, clamping, and HTTP 400 validation.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import signal
import socket
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest
import torch

from ignition.direct.server import DirectServer
from ignition.preparation import contract as c, runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not os.environ.get("CUDA_VISIBLE_DEVICES"),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA_VISIBLE_DEVICES",
)

CAPACITY = 4
PAGE_TOKENS = 16
PAGES = 64
SNAPSHOTS = 4
PREFILL_CHUNK = 32
VOCABULARY = 32
EOS_ID = 1
BASE_TOKEN = 12  # gain in [-2, 2] maps deterministically to token IDs 10..14 ("A".."E")
GAIN_RANGE = (-2.0, 2.0)


def _write_tokenizer(directory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    vocab = {
        "<unk>": 0,
        "</s>": EOS_ID,
        "hello": 2,
        "world": 3,
        "alpha": 4,
        "beta": 5,
        "gamma": 6,
        "delta": 7,
        "A": 10,
        "B": 11,
        "C": 12,
        "D": 13,
        "E": 14,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.decoder = decoders.Fuse()
    path = directory / "tokenizer.json"
    tokenizer.save(str(path))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "</s>",
        "unk_token": "<unk>",
    }))
    (directory / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
    return path


def _build_gpu_model(tmp_path):
    """Build a tiny GPU PreparedModel with CUDA-graph-captured core_parameter kernels."""
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    tokenizer_path = _write_tokenizer(tmp_path)

    param = c.core_parameter("gain", 0.0, minimum=GAIN_RANGE[0], maximum=GAIN_RANGE[1])
    gain_binding = c.binding("request_gain", p.CORE_PARAMETER, p.SUBMISSION_ROW, parameter="gain")

    graph_specs = [
        ("init", 1, 1, "init1"),
        ("init", 2, 1, "init2"),
        ("init", 4, 1, "init4"),
        ("snapshot", 1, 1, "snapshot1"),
        ("snapshot", 2, 1, "snapshot2"),
        ("snapshot", 4, 1, "snapshot4"),
        ("restore", 1, 1, "restore1"),
        ("restore", 2, 1, "restore2"),
        ("restore", 4, 1, "restore4"),
        ("prefill", 1, PREFILL_CHUNK, "prefill32"),
        ("resume", 1, 1, "resume1"),
        ("resume", 2, 1, "resume2"),
        ("resume", 4, 1, "resume4"),
        ("speculative", 1, 1, "speculative1x1"),
        ("speculative", 2, 1, "speculative2x1"),
        ("speculative", 4, 1, "speculative4x1"),
        ("speculative", 1, 2, "speculative1x2"),
        ("speculative", 2, 2, "speculative2x2"),
        ("speculative", 4, 2, "speculative4x2"),
    ]

    # Resident input/state/output GPU buffers matching every `c.text_inputs(kind)` binding.
    buffers = {
        "frame_index": torch.zeros(1, dtype=torch.int32, device=device),
        "submission_sequence": torch.zeros(1, dtype=torch.int64, device=device),
        "completion_records": torch.zeros((2, CAPACITY, 32), dtype=torch.int64, device=device),
        "request_gain": torch.zeros(CAPACITY, dtype=torch.float32, device=device),
        "live_rows": torch.zeros(1, dtype=torch.int32, device=device),
        "row_slot_ids": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "row_generations": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "query_lengths": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "sample_enabled": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "token_ids": torch.zeros(PREFILL_CHUNK, dtype=torch.int64, device=device),
        "prefill_positions": torch.zeros((PREFILL_CHUNK, 3), dtype=torch.int64, device=device),
        "lookahead_token_ids": torch.zeros(PREFILL_CHUNK, dtype=torch.int64, device=device),
        "lookahead_query_lengths": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "vision_feature_slot": torch.zeros(PREFILL_CHUNK, dtype=torch.int32, device=device),
        "vision_left": torch.zeros(PREFILL_CHUNK, dtype=torch.int32, device=device),
        "vision_right": torch.zeros(PREFILL_CHUNK, dtype=torch.int32, device=device),
        "vision_token_indices": torch.zeros(PREFILL_CHUNK, dtype=torch.int32, device=device),
        "language_indices": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "audio_feature_slots": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "page_tables": torch.zeros((CAPACITY, 16), dtype=torch.int32, device=device),
        "draft_page_tables": torch.zeros((CAPACITY, 16), dtype=torch.int32, device=device),
        "request_state_rows": torch.zeros((CAPACITY, 8), dtype=torch.int64, device=device),
        "state_operation": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "state_num_ops": torch.zeros(1, dtype=torch.int32, device=device),
        "state_request_slots": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "state_source_slots": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "state_destination_slots": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "state_expected_consumed": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "admission_count": torch.zeros(1, dtype=torch.int32, device=device),
        "admission_slots": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "admission_generations": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "admission_seed_bits": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "admission_parameters": torch.zeros((CAPACITY, 6), dtype=torch.float32, device=device),
        "admission_top_k": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "admission_max_new_tokens": torch.zeros(CAPACITY, dtype=torch.int64, device=device),
        "admission_eos_token_ids": torch.zeros((CAPACITY, 8), dtype=torch.int64, device=device),
        "admission_eos_count": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "admission_histogram": torch.zeros((CAPACITY, VOCABULARY), dtype=torch.int32, device=device),
        "admission_grammar_enabled": torch.zeros(CAPACITY, dtype=torch.int32, device=device),
        "admission_grammar_mask": torch.zeros((CAPACITY, 1), dtype=torch.int32, device=device),
        "sampling_grammar_mask": torch.zeros((CAPACITY, 1), dtype=torch.int32, device=device),
    }

    # Internal device-resident slot & snapshot state updated inside captured CUDA graphs.
    slot_consumed = torch.zeros(CAPACITY, dtype=torch.int64, device=device)
    slot_generated = torch.zeros(CAPACITY, dtype=torch.int64, device=device)
    slot_generation = torch.zeros(CAPACITY, dtype=torch.int64, device=device)
    slot_max_new = torch.zeros(CAPACITY, dtype=torch.int64, device=device)
    snap_consumed = torch.zeros(SNAPSHOTS, dtype=torch.int64, device=device)
    row_indices = torch.arange(CAPACITY, dtype=torch.int64, device=device)
    frame_indices = torch.arange(2, dtype=torch.int64, device=device)
    frame_rec = torch.zeros((CAPACITY, 32), dtype=torch.int64, device=device)
    mixed_batch_steps = torch.zeros(1, dtype=torch.int64, device=device)

    def gather1(vec, idx):
        return vec.index_select(0, idx.view(1))[0]

    def clear_frame():
        frame_rec.zero_()
        frame_rec[:, 4] = -1
        frame_rec[:, 12] = -1
        frame_rec[:, 16:] = -1
        return frame_rec

    def commit_frame(rec):
        frame = buffers["frame_index"][0].to(torch.int64)
        mask = (frame_indices == frame).view(2, 1, 1)
        buffers["completion_records"].copy_(torch.where(mask, rec.unsqueeze(0), buffers["completion_records"]))

    def make_init(batch):
        def fn():
            rec = clear_frame()
            live = buffers["state_num_ops"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            for r in range(batch):
                active = r < live
                slot = buffers["state_request_slots"][r].clamp(0, CAPACITY - 1)
                gen = buffers["admission_generations"][r]
                max_new = buffers["admission_max_new_tokens"][r]
                slot_mask = (row_indices == slot) & active
                slot_consumed.copy_(torch.where(slot_mask, torch.zeros_like(slot_consumed), slot_consumed))
                slot_generated.copy_(torch.where(slot_mask, torch.zeros_like(slot_generated), slot_generated))
                slot_generation.copy_(torch.where(slot_mask, gen.expand_as(slot_generation), slot_generation))
                slot_max_new.copy_(torch.where(slot_mask, max_new.expand_as(slot_max_new), slot_max_new))
                rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
                rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
                rec[:, 2] = torch.where(slot_mask, torch.zeros(CAPACITY, dtype=torch.int64, device=device), rec[:, 2])
                rec[:, 3] = torch.where(slot_mask, torch.zeros(CAPACITY, dtype=torch.int64, device=device), rec[:, 3])
                rec[:, 5] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 5])
            commit_frame(rec)
        return fn

    def make_snapshot(batch):
        def fn():
            rec = clear_frame()
            live = buffers["state_num_ops"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            snap_idx = torch.arange(SNAPSHOTS, dtype=torch.int64, device=device)
            for r in range(batch):
                active = r < live
                slot = buffers["state_request_slots"][r].clamp(0, CAPACITY - 1)
                dst = (buffers["state_destination_slots"][r] - CAPACITY).clamp(0, SNAPSHOTS - 1)
                consumed = gather1(slot_consumed, slot)
                generated = gather1(slot_generated, slot)
                gen = gather1(slot_generation, slot)
                snap_mask = (snap_idx == dst) & active
                snap_consumed.copy_(torch.where(snap_mask, consumed.expand_as(snap_consumed), snap_consumed))
                slot_mask = (row_indices == slot) & active
                rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
                rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
                rec[:, 2] = torch.where(slot_mask, consumed.expand(CAPACITY), rec[:, 2])
                rec[:, 3] = torch.where(slot_mask, generated.expand(CAPACITY), rec[:, 3])
                rec[:, 5] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 5])
            commit_frame(rec)
        return fn

    def make_restore(batch):
        def fn():
            rec = clear_frame()
            live = buffers["state_num_ops"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            for r in range(batch):
                active = r < live
                slot = buffers["state_request_slots"][r].clamp(0, CAPACITY - 1)
                src = (buffers["state_source_slots"][r] - CAPACITY).clamp(0, SNAPSHOTS - 1)
                restored = gather1(snap_consumed, src)
                gen = buffers["admission_generations"][r]
                max_new = buffers["admission_max_new_tokens"][r]
                slot_mask = (row_indices == slot) & active
                slot_consumed.copy_(torch.where(slot_mask, restored.expand_as(slot_consumed), slot_consumed))
                slot_generated.copy_(torch.where(slot_mask, torch.zeros_like(slot_generated), slot_generated))
                slot_generation.copy_(torch.where(slot_mask, gen.expand_as(slot_generation), slot_generation))
                slot_max_new.copy_(torch.where(slot_mask, max_new.expand_as(slot_max_new), slot_max_new))
                rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
                rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
                rec[:, 2] = torch.where(slot_mask, restored.expand(CAPACITY), rec[:, 2])
                rec[:, 3] = torch.where(slot_mask, torch.zeros(CAPACITY, dtype=torch.int64, device=device), rec[:, 3])
                rec[:, 5] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 5])
            commit_frame(rec)
        return fn

    def make_prefill():
        def fn():
            rec = clear_frame()
            live = buffers["live_rows"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            active = live > 0
            slot = buffers["row_slot_ids"][0].to(torch.int64).clamp(0, CAPACITY - 1)
            qlen = buffers["query_lengths"][0].to(torch.int64)
            sample = (buffers["sample_enabled"][0] != 0) & active
            gain = buffers["request_gain"][0]
            tok = torch.round(gain).to(torch.int64) + BASE_TOKEN
            new_consumed = gather1(slot_consumed, slot) + qlen
            emitted = torch.where(sample, torch.ones_like(qlen), torch.zeros_like(qlen))
            new_generated = gather1(slot_generated, slot) + emitted
            done = new_generated >= gather1(slot_max_new, slot)
            status = torch.where(done, torch.full_like(qlen, 2), torch.ones_like(qlen))
            gen = gather1(slot_generation, slot)
            slot_mask = (row_indices == slot) & active
            slot_consumed.copy_(torch.where(slot_mask, new_consumed.expand_as(slot_consumed), slot_consumed))
            slot_generated.copy_(torch.where(slot_mask, new_generated.expand_as(slot_generated), slot_generated))
            rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
            rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
            rec[:, 2] = torch.where(slot_mask, new_consumed.expand(CAPACITY), rec[:, 2])
            rec[:, 3] = torch.where(slot_mask, new_generated.expand(CAPACITY), rec[:, 3])
            rec[:, 4] = torch.where(slot_mask & sample, tok.expand(CAPACITY), rec[:, 4])
            rec[:, 5] = torch.where(slot_mask, status.expand(CAPACITY), rec[:, 5])
            rec[:, 8] = torch.where(slot_mask, emitted.expand(CAPACITY), rec[:, 8])
            rec[:, 15] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 15])
            rec[:, 16] = torch.where(slot_mask & sample, tok.expand(CAPACITY), rec[:, 16])
            commit_frame(rec)
        return fn

    def make_resume(batch):
        def fn():
            rec = clear_frame()
            live = buffers["live_rows"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            for r in range(batch):
                active = r < live
                slot = buffers["row_slot_ids"][r].to(torch.int64).clamp(0, CAPACITY - 1)
                gain = buffers["request_gain"][r]
                tok = torch.round(gain).to(torch.int64) + BASE_TOKEN
                consumed = gather1(slot_consumed, slot)
                new_generated = gather1(slot_generated, slot) + 1
                done = new_generated >= gather1(slot_max_new, slot)
                status = torch.where(done, torch.full_like(consumed, 2), torch.ones_like(consumed))
                gen = gather1(slot_generation, slot)
                slot_mask = (row_indices == slot) & active
                slot_generated.copy_(torch.where(slot_mask, new_generated.expand_as(slot_generated), slot_generated))
                rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
                rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
                rec[:, 2] = torch.where(slot_mask, consumed.expand(CAPACITY), rec[:, 2])
                rec[:, 3] = torch.where(slot_mask, new_generated.expand(CAPACITY), rec[:, 3])
                rec[:, 4] = torch.where(slot_mask, tok.expand(CAPACITY), rec[:, 4])
                rec[:, 5] = torch.where(slot_mask, status.expand(CAPACITY), rec[:, 5])
                rec[:, 8] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 8])
                rec[:, 15] = torch.where(slot_mask, torch.ones(CAPACITY, dtype=torch.int64, device=device), rec[:, 15])
                rec[:, 16] = torch.where(slot_mask, tok.expand(CAPACITY), rec[:, 16])
            commit_frame(rec)
        return fn

    def make_speculative(batch, width):
        def fn():
            rec = clear_frame()
            live = buffers["live_rows"][0].to(torch.int64)
            seq = buffers["submission_sequence"][0]
            if batch >= 2:
                rows_mask = torch.arange(batch, dtype=torch.int64, device=device) < live
                active_gains = buffers["request_gain"][:batch]
                max_g = torch.where(rows_mask, active_gains, torch.full_like(active_gains, -1e9)).max()
                min_g = torch.where(rows_mask, active_gains, torch.full_like(active_gains, 1e9)).min()
                is_mixed = ((live >= 2) & (max_g > min_g)).to(torch.int64)
                mixed_batch_steps.add_(is_mixed)
            for r in range(batch):
                active = r < live
                slot = buffers["row_slot_ids"][r].to(torch.int64).clamp(0, CAPACITY - 1)
                gain = buffers["request_gain"][r]
                tok = torch.round(gain).to(torch.int64) + BASE_TOKEN
                remaining = (gather1(slot_max_new, slot) - gather1(slot_generated, slot)).clamp(min=0)
                emitted = remaining.clamp(max=width)
                new_consumed = gather1(slot_consumed, slot) + emitted
                new_generated = gather1(slot_generated, slot) + emitted
                done = new_generated >= gather1(slot_max_new, slot)
                status = torch.where(done, torch.full_like(emitted, 2), torch.ones_like(emitted))
                offered = torch.full_like(emitted, width - 1)
                accepted = (emitted - 1).clamp(min=0)
                gen = gather1(slot_generation, slot)
                slot_mask = (row_indices == slot) & active
                slot_consumed.copy_(torch.where(slot_mask, new_consumed.expand_as(slot_consumed), slot_consumed))
                slot_generated.copy_(torch.where(slot_mask, new_generated.expand_as(slot_generated), slot_generated))
                rec[:, 0] = torch.where(slot_mask, gen.expand(CAPACITY), rec[:, 0])
                rec[:, 1] = torch.where(slot_mask, seq.expand(CAPACITY), rec[:, 1])
                rec[:, 2] = torch.where(slot_mask, new_consumed.expand(CAPACITY), rec[:, 2])
                rec[:, 3] = torch.where(slot_mask, new_generated.expand(CAPACITY), rec[:, 3])
                rec[:, 4] = torch.where(slot_mask, tok.expand(CAPACITY), rec[:, 4])
                rec[:, 5] = torch.where(slot_mask, status.expand(CAPACITY), rec[:, 5])
                rec[:, 8] = torch.where(slot_mask, emitted.expand(CAPACITY), rec[:, 8])
                rec[:, 9] = torch.where(slot_mask, offered.expand(CAPACITY), rec[:, 9])
                rec[:, 10] = torch.where(slot_mask, accepted.expand(CAPACITY), rec[:, 10])
                rec[:, 15] = torch.where(slot_mask, torch.full((CAPACITY,), width, dtype=torch.int64, device=device), rec[:, 15])
                for pos in range(width):
                    emit_pos = slot_mask & (emitted > pos)
                    rec[:, 16 + pos] = torch.where(emit_pos, tok.expand(CAPACITY), rec[:, 16 + pos])
            commit_frame(rec)
        return fn

    forwards = {}
    signatures = {}
    contract_graphs = []
    for kind, batch, width, name in graph_specs:
        inputs = dict(c.text_inputs(kind))
        if kind in ("prefill", "resume", "speculative"):
            inputs["request_gain"] = gain_binding
        signatures[name] = GraphSignature(
            kind, batch, width, tuple(inputs.keys()),
            speculation_enabled=(True if kind == "speculative" else None),
        )
        contract_graphs.append({
            "graph": name,
            "kind": p.GraphOperation.Value(kind.upper()),
            "inputs": list(inputs.values()),
            "state": [],
            "state_rows_per_request": 1,
        })
        if kind == "init":
            forwards[name] = make_init(batch)
        elif kind == "snapshot":
            forwards[name] = make_snapshot(batch)
        elif kind == "restore":
            forwards[name] = make_restore(batch)
        elif kind == "prefill":
            forwards[name] = make_prefill()
        elif kind == "resume":
            forwards[name] = make_resume(batch)
        else:
            forwards[name] = make_speculative(batch, width)

    # Capture every graph into a real torch.cuda.CUDAGraph on a dedicated stream.
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    captured = {}
    for name, fn in forwards.items():
        with torch.cuda.stream(stream), torch.no_grad():
            fn()
            torch.cuda.synchronize(device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn()
            captured[name] = graph
    torch.cuda.synchronize(device)

    # Reset state tensors cleanly after capture warmup.
    for t in (slot_consumed, slot_generated, slot_generation, slot_max_new, snap_consumed):
        t.zero_()
    buffers["completion_records"].zero_()

    server_config = {
        "max_sequence_tokens": 256,
        "pages": PAGES,
        "snapshots": SNAPSHOTS,
        "prefill_chunk_size": PREFILL_CHUNK,
        "speculative_widths": [1, 2],
        "assets": {"tokenizer": {"path": str(tokenizer_path)}},
        "frontend": {"eos_token_ids": [EOS_ID]},
        "sampling_defaults": {},
        "model_contract": {
            "vocabulary": VOCABULARY,
            "cache": {
                "page_tokens": PAGE_TOKENS,
                "page_tables": [
                    {"buffer": "page_tables", "page_offset": 0},
                    {"buffer": "draft_page_tables", "page_offset": 1},
                ],
            },
            "graphs": contract_graphs,
            "core_parameters": [param],
        },
    }
    manifest = {
        "buffers": [
            dict(
                name=name,
                address=value.data_ptr(),
                nbytes=value.nbytes,
                dtype=str(value.dtype).removeprefix("torch."),
                shape=list(value.shape),
                strides=list(value.stride()),
            )
            for name, value in buffers.items()
        ],
        "graphs": [{"name": name, "tuned_bindings": []} for name in captured],
        "tuning_graphs": [],
    }
    return SimpleNamespace(
        device=0,
        resources=(),
        session=SimpleNamespace(_coordinator=None),
        manifest=lambda: manifest,
        buffers=buffers,
        signatures=signatures,
        tuning_graphs={},
        graphs=captured,
        forwards=forwards,
        server_config=server_config,
        max_active=CAPACITY,
        mixed_batch_steps=mixed_batch_steps,
    )


def _http_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode())


_DIRECT_SPEC_RE = re.compile(
    r'^flare_speculative_rounds_total\{batch="(\d+)",width="(\d+)"\}\s+([0-9eE.+-]+)$',
    re.MULTILINE,
)


@pytest.mark.parametrize("eager", [False, True], ids=["graph-replay", "eager"])
def test_direct_core_parameters_gpu_mixed_batch_speculation_and_cache_isolation(tmp_path, eager):
    model = _build_gpu_model(tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    server = DirectServer(
        model,
        peers=(),
        bind=f"127.0.0.1:{port}",
        eager=eager,
        served_names=("synthetic-core-params",),
        verbose=False,
    )
    errors = []
    serve_done = threading.Event()

    def client():
        try:
            # Wait until DirectServer.serve() has bound HTTP and installed its SIGTERM handler.
            deadline = time.monotonic() + 15.0
            models_body = None
            while time.monotonic() < deadline:
                if serve_done.is_set():
                    raise RuntimeError("DirectServer exited before becoming ready")
                try:
                    status, models_body = _http_json(f"{server.address}/v1/models")
                    if status == 200:
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError("DirectServer did not answer /v1/models within 15s")

            # 1. Verify /v1/models advertises flare.core_parameters.
            assert models_body["data"][0]["flare"]["core_parameters"] == [
                {"name": "gain", "default": 0.0, "range": {"min": -2.0, "max": 2.0}}
            ]

            # 2. Verify invalid core_parameters fail closed with HTTP 400.
            for bad in (
                {"unknown": 1.0},
                {"gain": True},
                {"gain": "1.0"},
                {"gain": 2**-150},
                [1.0],
            ):
                code, _ = _http_json(
                    f"{server.address}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "hello world"}], "max_tokens": 2, "core_parameters": bad},
                )
                assert code == 400, f"expected 400 for {bad!r}, got {code}"

            # 3. Concurrent mixed-parameter batch with distinct prompts + speculative rounds.
            batch_cases = [
                ("alpha beta", {"gain": -2.0}, "AAAA"),
                ("alpha gamma", None, "CCCC"),
                ("alpha delta", {"gain": 1.0}, "DDDD"),
                ("beta gamma", {"gain": 5.0}, "EEEE"),  # clamped to max=2.0
            ]
            with ThreadPoolExecutor(max_workers=len(batch_cases)) as pool:
                futs = [
                    pool.submit(
                        _http_json,
                        f"{server.address}/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 4,
                            **({} if params is None else {"core_parameters": params}),
                        },
                    )
                    for prompt, params, _ in batch_cases
                ]
                responses = [f.result() for f in futs]

            for (prompt, params, expected), (code, body) in zip(batch_cases, responses):
                assert code == 200, (prompt, params, body)
                assert body["choices"][0]["message"]["content"] == expected, (prompt, params, body)
                assert body["flare_direct"]["execution"] == ("eager" if eager else "graph replay")
                assert body["flare_direct"]["speculative_rounds"] >= 1, body

            # 4. Prefix-cache checkpoint isolation on an identical 18-token prompt (> 1 page).
            shared_prompt = " ".join(["hello", "world", "alpha", "beta", "gamma", "delta"] * 3)
            c1, b1 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": 0.0}},
            )
            assert c1 == 200 and b1["choices"][0]["message"]["content"] == "CCCC"
            assert b1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

            # Different gain on the identical prompt must NOT reuse the gain=0.0 checkpoint.
            c2, b2 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": 1.0}},
            )
            assert c2 == 200 and b2["choices"][0]["message"]["content"] == "DDDD"
            assert b2["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

            # Repeating gain=1.0 MUST hit the gain=1.0 checkpoint via restore + resume CUDA graphs.
            c3, b3 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": 1.0}},
            )
            assert c3 == 200 and b3["choices"][0]["message"]["content"] == "DDDD"
            assert b3["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            # -0.0 canonicalizes to +0.0 and reuses the gain=0.0 checkpoint.
            c4, b4 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": -0.0}},
            )
            assert c4 == 200 and b4["choices"][0]["message"]["content"] == "CCCC"
            assert b4["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            # Clamped value (gain=10.0 -> max=2.0) shares the gain=2.0 checkpoint.
            c5, b5 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": 2.0}},
            )
            assert c5 == 200 and b5["choices"][0]["message"]["content"] == "EEEE"
            assert b5["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

            c6, b6 = _http_json(
                f"{server.address}/v1/chat/completions",
                {"messages": [{"role": "user", "content": shared_prompt}], "max_tokens": 4, "core_parameters": {"gain": 10.0}},
            )
            assert c6 == 200 and b6["choices"][0]["message"]["content"] == "EEEE"
            assert b6["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            # 5. Verify speculative rounds and multi-row batching numerically in /metrics.
            with urllib.request.urlopen(f"{server.address}/metrics", timeout=10) as resp:
                metrics_text = resp.read().decode()
            parsed_rounds = [
                (int(m.group(1)), int(m.group(2)), float(m.group(3)))
                for m in _DIRECT_SPEC_RE.finditer(metrics_text)
            ]
            assert sum(count for _, _, count in parsed_rounds) > 0, metrics_text
            assert sum(count for batch, _, count in parsed_rounds if batch >= 2) > 0, (
                f"expected batch>=2 speculative rounds in /metrics, got {parsed_rounds}"
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            if not serve_done.is_set():
                os.kill(os.getpid(), signal.SIGTERM)

    # Outer no-op SIGTERM handler guarantees a race with DirectServer.serve() teardown can never kill pytest.
    prev_sigterm = signal.signal(signal.SIGTERM, lambda *_: None)
    worker = threading.Thread(target=client, name="direct-core-params-client", daemon=True)
    worker.start()
    try:
        rc = server.serve()
    finally:
        serve_done.set()
        worker.join(timeout=30)
        signal.signal(signal.SIGTERM, prev_sigterm)

    assert not worker.is_alive(), "client thread did not finish within 30s"
    assert not errors, f"client assertions failed: {errors!r}"
    assert rc == 0
    assert int(model.mixed_batch_steps.item()) >= 1, (
        "expected at least one GPU speculative step with >= 2 live rows carrying distinct core_parameters"
    )
