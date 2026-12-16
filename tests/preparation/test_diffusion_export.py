# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for unified typed output ports, diffusion contracts, execution metadata, frontends, and protobuf round-trips."""

from __future__ import annotations

import copy
import json

from google.protobuf import json_format
import pytest
import torch

from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.parameters import RecipeParameters
from ignition.planning import Gpu, fit, plan
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.diffusion import diffusion_server_config
from ignition.preparation.execution import GraphSignature, OutputReadback, PreparedExecution
from ignition.preparation.frontend import (
    PromptEncoder,
    frontend_assets,
    prepare_frontend,
    tokenizer_settings,
)
from ignition.preparation.runtime_core import _populate_default_text_outputs


class _FakeGraph:
    def __init__(self, handle: int):
        self._handle = handle

    def raw_cuda_graph_exec(self) -> int:
        return self._handle

    def raw_cuda_graph(self) -> int:
        return self._handle


class _CpuPreparedExecution(PreparedExecution):
    """Test double that exercises PreparedExecution._manifest() without requiring a CUDA device."""

    def _validate_resources(self, *, export_graphs=False):
        handles = [g.raw_cuda_graph_exec() for g in self.graphs.values()]
        spans = []
        addr = 0x10_0000
        for tensor in self.buffers.values():
            nbytes = tensor.numel() * tensor.element_size()
            addr = (addr + 255) // 256 * 256
            spans.append((addr, nbytes))
            addr += nbytes
        return (1, handles, spans)


def _base_diffusion_buffers(*, max_active: int = 1, width: int = 1024, height: int = 512):
    slots = 1 << (max_active - 1).bit_length()
    return {
        "frame_index": torch.zeros(1, dtype=torch.int32),
        "submission_sequence": torch.zeros(1, dtype=torch.int64),
        "completion_records": torch.zeros((2, slots, 24), dtype=torch.int64),
        "request_state_rows": torch.zeros((slots, 1), dtype=torch.int32),
        "row_slot_ids": torch.zeros(slots, dtype=torch.int32),
        "row_generations": torch.zeros(slots, dtype=torch.int64),
        "live_rows": torch.zeros(1, dtype=torch.int32),
        "token_ids": torch.zeros(128, dtype=torch.int32),
        "query_lengths": torch.zeros(slots, dtype=torch.int32),
        "diffusion_step_index": torch.zeros(slots, dtype=torch.int32),
        "diffusion_step_count": torch.zeros(slots, dtype=torch.int32),
        "image_width": torch.zeros(slots, dtype=torch.int32),
        "image_height": torch.zeros(slots, dtype=torch.int32),
        "sampling_seed": torch.zeros(slots, dtype=torch.int64),
        "guidance_scale": torch.zeros(slots, dtype=torch.float32),
        "state_pool": torch.zeros((2, 64), dtype=torch.float32),
        "rgb_landscape": torch.zeros((max_active, height, width, 3), dtype=torch.uint8),
        "audio_pcm": torch.zeros((max_active, 2, 1024), dtype=torch.float32),
    }


def test_graph_signature_generic_output_bindings_and_validation():
    encode = GraphSignature(
        kind="diffusion_encode",
        batch_capacity=1,
        token_capacity=128,
        inputs=("token_ids", "query_lengths"),
    )
    denoise = GraphSignature(
        kind="diffusion_denoise",
        batch_capacity=1,
        token_capacity=2048,
        inputs=("diffusion_step_index", "diffusion_step_count", "image_width", "image_height", "guidance_scale"),
        output_bindings=(OutputReadback("preview_rgb", rank_zero_only=True),),
    )
    decode = GraphSignature(
        kind="diffusion_decode",
        batch_capacity=1,
        token_capacity=2048,
        inputs=("image_width", "image_height"),
        output_bindings=(OutputReadback("rgb_landscape", rank_zero_only=True),),
    )
    text_with_audio = GraphSignature(
        kind="decode",
        batch_capacity=1,
        token_capacity=1,
        output_bindings=(OutputReadback("audio_pcm", rank_zero_only=False),),
    )
    assert encode.output_bindings == ()
    assert denoise.output_bindings == (OutputReadback("preview_rgb", rank_zero_only=True),)
    assert decode.output_bindings == (OutputReadback("rgb_landscape", rank_zero_only=True),)
    assert text_with_audio.output_bindings == (OutputReadback("audio_pcm", rank_zero_only=False),)

    with pytest.raises(ValueError, match="nonempty buffer_name"):
        OutputReadback("")
    with pytest.raises(TypeError, match="rank_zero_only"):
        OutputReadback("rgb_landscape", rank_zero_only=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="diffusion_decode"):
        GraphSignature(kind="diffusion_decode", batch_capacity=1, token_capacity=2048)
    with pytest.raises(ValueError, match="unique"):
        GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=2048,
            output_bindings=(
                OutputReadback("rgb_landscape"),
                OutputReadback("rgb_landscape", rank_zero_only=False),
            ),
        )
    with pytest.raises(ValueError, match="reserved buffer"):
        GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=2048,
            output_bindings=(OutputReadback("completion_records"),),
        )
    with pytest.raises(ValueError, match="graph inputs"):
        GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=2048,
            inputs=("rgb_landscape",),
            output_bindings=(OutputReadback("rgb_landscape"),),
        )
    with pytest.raises(ValueError, match="cannot enable speculation"):
        GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=128,
            speculation_enabled=True,
        )


def test_prepared_execution_manifest_serializes_output_bindings_and_excludes_from_host_inputs():
    buffers = _base_diffusion_buffers(max_active=1, width=64, height=64)
    buffers["rgb_landscape"] = torch.zeros((1, 64, 64, 3), dtype=torch.uint8)
    signatures = {
        "encode_b1": GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=128,
            inputs=("token_ids", "query_lengths"),
        ),
        "denoise_b1": GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=16,
            inputs=("diffusion_step_index", "diffusion_step_count", "image_width", "image_height", "guidance_scale"),
        ),
        "decode_b1_64x64": GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=16,
            inputs=("image_width", "image_height"),
            output_bindings=(OutputReadback("rgb_landscape", rank_zero_only=True),),
        ),
        "decode_audio": GraphSignature(
            kind="decode",
            batch_capacity=1,
            token_capacity=1,
            output_bindings=(OutputReadback("audio_pcm", rank_zero_only=False),),
        ),
    }
    graphs = {name: _FakeGraph(idx + 1) for idx, name in enumerate(signatures)}
    execution = _CpuPreparedExecution(
        graphs=graphs,
        signatures=signatures,
        buffers=buffers,
        resources=(),
        device=0,
        max_active=1,
    )
    manifest = execution.export_manifest()
    by_name = {graph["name"]: graph for graph in manifest["graphs"]}
    assert "output_bindings" not in by_name["encode_b1"]
    assert "output_bindings" not in by_name["denoise_b1"]
    assert by_name["decode_b1_64x64"]["output_bindings"] == [
        {"buffer_name": "rgb_landscape", "rank_zero_only": True}
    ]
    assert by_name["decode_audio"]["output_bindings"] == [
        {"buffer_name": "audio_pcm", "rank_zero_only": False}
    ]
    bound_names = {
        binding["buffer_name"]
        for graph in manifest["graphs"]
        for binding in graph["input_bindings"]
    }
    assert "rgb_landscape" not in bound_names
    assert "audio_pcm" not in bound_names

    # Protobuf round-trip of ExecutionGraph.output_bindings.
    wire_exec = pb.Execution()
    for graph in manifest["graphs"]:
        wire_exec.graphs.append(
            pb.ExecutionGraph(
                name=graph["name"],
                kind=graph["kind"],
                sampling_mode=graph["sampling_mode"],
                batch_capacity=graph["batch_capacity"],
                token_capacity=graph["token_capacity"],
                output_bindings=[
                    pb.OutputReadback(
                        buffer_name=item["buffer_name"],
                        rank_zero_only=item["rank_zero_only"],
                    )
                    for item in graph.get("output_bindings", ())
                ],
            )
        )
    decoded = pb.Execution()
    decoded.ParseFromString(wire_exec.SerializeToString())
    assert len(decoded.graphs[0].output_bindings) == 0
    assert decoded.graphs[2].output_bindings[0].buffer_name == "rgb_landscape"
    assert decoded.graphs[2].output_bindings[0].rank_zero_only is True
    assert decoded.graphs[3].output_bindings[0].buffer_name == "audio_pcm"
    assert decoded.graphs[3].output_bindings[0].rank_zero_only is False

    # Reject wrong leading batch dimension, non-contiguous output buffer, and input/output collision.
    wrong_batch = dict(buffers, rgb_landscape=torch.zeros((2, 64, 64, 3), dtype=torch.uint8))
    with pytest.raises(ValueError, match="shape\\[0\\]"):
        _CpuPreparedExecution(graphs=graphs, signatures=signatures, buffers=wrong_batch, resources=(), device=0, max_active=1)

    non_contig = dict(buffers, rgb_landscape=torch.zeros((1, 64, 64, 3), dtype=torch.uint8).transpose(1, 2))
    with pytest.raises(ValueError, match="contiguous"):
        _CpuPreparedExecution(graphs=graphs, signatures=signatures, buffers=non_contig, resources=(), device=0, max_active=1)

    aliased_sigs = dict(
        signatures,
        denoise_b1=GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=16,
            inputs=("rgb_landscape",),
        ),
    )
    with pytest.raises(ValueError, match="cannot receive host uploads"):
        _CpuPreparedExecution(graphs=graphs, signatures=aliased_sigs, buffers=buffers, resources=(), device=0, max_active=1)


def test_typed_output_ports_iteration_bounds_and_protobuf_round_trip():
    cfg_param = c.core_parameter("guidance_scale", 4.0, minimum=1.0, maximum=20.0)
    encode_inputs = c.diffusion_inputs("diffusion_encode")
    denoise_inputs = c.diffusion_inputs("diffusion_denoise", core_parameters=[cfg_param])
    decode_inputs = c.diffusion_inputs("diffusion_decode")

    assert encode_inputs["token_ids"]["source"] == pb.PROMPT_TOKEN
    assert encode_inputs["query_lengths"]["source"] == pb.QUERY_LENGTH
    assert encode_inputs["prefill_positions"]["source"] == pb.PROMPT_POSITION
    assert encode_inputs["vision_token_indices"]["source"] == pb.IMAGE_FEATURE_INDEX
    assert encode_inputs["vision_feature_slot"]["source"] == pb.IMAGE_FEATURE_SLOT
    assert not any(key.startswith("negative_") for key in encode_inputs)
    assert denoise_inputs["diffusion_step_index"]["source"] == pb.DIFFUSION_STEP_INDEX
    assert denoise_inputs["diffusion_step_count"]["source"] == pb.DIFFUSION_STEP_COUNT
    assert denoise_inputs["image_width"]["source"] == pb.IMAGE_WIDTH
    assert denoise_inputs["image_height"]["source"] == pb.IMAGE_HEIGHT
    assert denoise_inputs["guidance_scale"]["source"] == pb.CORE_PARAMETER
    assert denoise_inputs["guidance_scale"]["parameter"] == "guidance_scale"
    assert decode_inputs["image_width"]["source"] == pb.IMAGE_WIDTH

    # Validate OutputBinding helper across bulk and frame-telemetry OutputKind variants.
    img_out = c.output_binding("rgb_landscape", pb.IMAGE_RGB_U8, default_variant=True)
    assert img_out == dict(buffer="rgb_landscape", kind=pb.IMAGE_RGB_U8, rate_hz=0, default_variant=True)
    audio_out = c.output_binding("audio_pcm", pb.AUDIO_PCM_F32, rate_hz=24000)
    assert audio_out == dict(buffer="audio_pcm", kind=pb.AUDIO_PCM_F32, rate_hz=24000, default_variant=False)
    video_out = c.output_binding("video_rgb", pb.VIDEO_RGB_U8, rate_hz=24)
    assert video_out == dict(buffer="video_rgb", kind=pb.VIDEO_RGB_U8, rate_hz=24, default_variant=False)

    assert c.text_outputs("decode") == [
        dict(buffer="completion_records", kind=pb.TEXT_TOKENS, rate_hz=0, default_variant=False)
    ]
    assert c.text_outputs("scored_prefill", logprobs=True, prompt_logprobs=True) == [
        dict(buffer="completion_records", kind=pb.TEXT_TOKENS, rate_hz=0, default_variant=False),
        dict(buffer="completion_logprobs", kind=pb.LOGPROBS, rate_hz=0, default_variant=False),
        dict(buffer="prompt_logprobs", kind=pb.PROMPT_LOGPROBS, rate_hz=0, default_variant=False),
    ]
    assert c.text_outputs("init", logprobs=True, prompt_logprobs=True) == []

    # Reject invalid output_binding declarations.
    with pytest.raises(ValueError, match="AUDIO_PCM_F32"):
        c.output_binding("audio_pcm", pb.AUDIO_PCM_F32, rate_hz=0)
    with pytest.raises(ValueError, match="VIDEO_RGB_U8"):
        c.output_binding("video_rgb", pb.VIDEO_RGB_U8, rate_hz=0)
    with pytest.raises(ValueError, match="IMAGE_RGB_U8"):
        c.output_binding("rgb_landscape", pb.IMAGE_RGB_U8, rate_hz=24)
    with pytest.raises(ValueError, match="frame-telemetry"):
        c.output_binding("completion_records", pb.TEXT_TOKENS, default_variant=True)
    with pytest.raises(ValueError, match="frame-telemetry"):
        c.output_binding("completion_logprobs", pb.LOGPROBS, rate_hz=1)
    with pytest.raises(ValueError, match="requires buffer"):
        c.output_binding("other", pb.PROMPT_LOGPROBS)

    signatures = {
        "encode_b1": GraphSignature(
            kind="diffusion_encode",
            batch_capacity=1,
            token_capacity=128,
            inputs=("token_ids", "query_lengths"),
        ),
        "denoise_b1_2048": GraphSignature(
            kind="diffusion_denoise",
            batch_capacity=1,
            token_capacity=2048,
            inputs=("diffusion_step_index", "diffusion_step_count", "image_width", "image_height", "guidance_scale"),
        ),
        "decode_b1_1024x512": GraphSignature(
            kind="diffusion_decode",
            batch_capacity=1,
            token_capacity=2048,
            inputs=("image_width", "image_height"),
            output_bindings=(OutputReadback("rgb_landscape", rank_zero_only=True),),
        ),
    }
    continuation = c.state_view("state_pool", 256)
    dummy_pending = c.state_view("state_pool", 256, nbytes=4)
    graphs = c.graph_contracts(
        signatures,
        {
            "diffusion_encode": encode_inputs,
            "diffusion_denoise": denoise_inputs,
            "diffusion_decode": decode_inputs,
        },
        continuation=continuation,
        pending=dummy_pending,
        outputs={"decode_b1_1024x512": [img_out]},
    )
    assert [g["kind"] for g in graphs] == [
        pb.DIFFUSION_ENCODE,
        pb.DIFFUSION_DENOISE,
        pb.DIFFUSION_DECODE,
    ]
    for graph in graphs:
        assert graph["pending_token"] is None
        assert len(graph["state"]) == 1
        assert graph["state"][0]["view"] == continuation
    assert graphs[0]["outputs"] == []
    assert graphs[2]["outputs"] == [img_out]

    bounds = c.iteration_bounds(default_steps=28, min_steps=4, max_steps=50)
    contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=151936,
        page_tokens=0,
        page_tables=[],
        regions=[],
        graphs=graphs,
        frontend=c.diffusion_frontend(),
        core_parameters=[cfg_param],
        iteration_bounds=bounds,
    )
    assert contract["vocabulary"] == 0
    assert contract["input_vocabulary"] == 151936
    assert contract["cache"]["page_tokens"] == 0
    assert contract["cache"]["page_tables"] == []

    # Round-trip ModelContract through runtime_core_pb2 JSON/binary wire format.
    wire_contract = json_format.ParseDict(contract, pb.ModelContract())
    encoded = wire_contract.SerializeToString()
    decoded = pb.ModelContract()
    decoded.ParseFromString(encoded)
    assert decoded.vocabulary == 0
    assert decoded.input_vocabulary == 151936
    assert decoded.cache.page_tokens == 0
    assert decoded.HasField("iteration_bounds")
    assert (
        decoded.iteration_bounds.default_steps,
        decoded.iteration_bounds.min_steps,
        decoded.iteration_bounds.max_steps,
    ) == (28, 4, 50)
    assert decoded.graphs[0].kind == pb.DIFFUSION_ENCODE
    assert decoded.graphs[1].kind == pb.DIFFUSION_DENOISE
    assert decoded.graphs[2].kind == pb.DIFFUSION_DECODE
    assert len(decoded.graphs[2].outputs) == 1
    assert decoded.graphs[2].outputs[0].buffer == "rgb_landscape"
    assert decoded.graphs[2].outputs[0].kind == pb.IMAGE_RGB_U8
    assert decoded.graphs[2].outputs[0].default_variant is True
    assert decoded.graphs[0].inputs[0].source == pb.PROMPT_TOKEN
    assert decoded.graphs[0].inputs[1].source == pb.QUERY_LENGTH
    assert decoded.graphs[1].inputs[0].source == pb.DIFFUSION_STEP_INDEX
    assert decoded.graphs[1].inputs[4].source == pb.CORE_PARAMETER
    assert decoded.graphs[1].inputs[4].parameter == "guidance_scale"

    # Reject invalid iteration_bounds and mismatched page_tables.
    with pytest.raises(ValueError, match="iteration bounds"):
        c.iteration_bounds(default_steps=12, min_steps=1, max_steps=8)
    with pytest.raises(ValueError, match="min_steps"):
        c.iteration_bounds(default_steps=4, min_steps=0, max_steps=8)
    with pytest.raises(ValueError, match="page_tables requires positive page_tokens"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=100,
            page_tokens=0,
            page_tables=[dict(buffer="page_tables", page_offset=0)],
            graphs=graphs,
            frontend=c.diffusion_frontend(),
            iteration_bounds=bounds,
        )
    with pytest.raises(ValueError, match="positive vocabulary and page_tokens"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=100,
            page_tokens=0,
            page_tables=[],
            graphs=[],
            frontend=c.diffusion_frontend(),
        )


def test_graph_contracts_auto_text_outputs_and_runtime_core_backfill():
    text_sigs = {
        "init": GraphSignature(kind="init", batch_capacity=1, token_capacity=1, inputs=()),
        "decode": GraphSignature(kind="decode", batch_capacity=1, token_capacity=1, inputs=()),
        "scored": GraphSignature(
            kind="scored_prefill",
            batch_capacity=1,
            token_capacity=64,
            inputs=("prompt_target_tokens",),
        ),
    }
    text_inputs = {kind: c.text_inputs(kind) for kind in ("init", "decode", "scored_prefill")}
    continuation = c.state_view("state_pool", 64)
    graphs = c.graph_contracts(
        text_sigs,
        text_inputs,
        continuation=continuation,
        buffers={"completion_records": None, "completion_logprobs": None, "prompt_logprobs": None},
    )
    by_name = {g["graph"]: g for g in graphs}
    assert by_name["init"]["outputs"] == []
    assert [o["kind"] for o in by_name["decode"]["outputs"]] == [pb.TEXT_TOKENS, pb.LOGPROBS]
    assert [o["kind"] for o in by_name["scored"]["outputs"]] == [
        pb.TEXT_TOKENS,
        pb.LOGPROBS,
        pb.PROMPT_LOGPROBS,
    ]

    # _populate_default_text_outputs backfills legacy text server dicts without mutating the caller.
    legacy_server = {
        "model_id": "test/text",
        "model_contract": {
            "version": 3,
            "vocabulary": 32000,
            "input_vocabulary": 32000,
            "graphs": [
                {"graph": "init", "kind": pb.INIT, "inputs": []},
                {"graph": "decode", "kind": pb.DECODE, "inputs": []},
                {"graph": "scored", "kind": pb.SCORED_PREFILL, "inputs": []},
            ],
        },
    }
    snapshot = copy.deepcopy(legacy_server)
    execution = {
        "buffers": [
            {"name": "completion_records"},
            {"name": "completion_logprobs"},
            {"name": "prompt_logprobs"},
        ]
    }
    populated = _populate_default_text_outputs(legacy_server, execution)
    assert legacy_server == snapshot
    pop_by_name = {g["graph"]: g for g in populated["model_contract"]["graphs"]}
    assert "outputs" not in pop_by_name["init"]
    assert [o["kind"] for o in pop_by_name["decode"]["outputs"]] == [pb.TEXT_TOKENS, pb.LOGPROBS]
    assert [o["kind"] for o in pop_by_name["scored"]["outputs"]] == [
        pb.TEXT_TOKENS,
        pb.LOGPROBS,
        pb.PROMPT_LOGPROBS,
    ]

    # Does not overwrite when any graph already declares outputs, nor on vocabulary == 0 diffusion cores.
    already_typed = copy.deepcopy(populated)
    assert _populate_default_text_outputs(already_typed, execution) is already_typed
    diffusion_server = {
        "model_contract": {
            "version": 3,
            "vocabulary": 0,
            "input_vocabulary": 32000,
            "graphs": [{"graph": "encode", "kind": pb.DIFFUSION_ENCODE, "inputs": []}],
        }
    }
    assert _populate_default_text_outputs(diffusion_server, execution) is diffusion_server


def test_prepare_frontend_and_assets_for_raw_text_and_jinja_diffusion(tmp_path):
    raw_dir = tmp_path / "raw_tok"
    raw_dir.mkdir()
    (raw_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (raw_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "</s>", "clean_up_tokenization_spaces": True}),
        encoding="utf-8",
    )

    # PROMPT_RAW_TEXT accepts empty eos_token_ids, clean_up_tokenization_spaces=True, and skips chat_template.jinja.
    raw_frontend = prepare_frontend(raw_dir, eos_token_ids=(), prompt_encoder="PROMPT_RAW_TEXT")
    assert raw_frontend["prompt_encoder"] == int(PromptEncoder.PROMPT_RAW_TEXT)
    assert raw_frontend["eos_token_ids"] == []
    assert raw_frontend["tokenizer"] == {"eos_token": "</s>"}

    raw_assets = frontend_assets(raw_dir, prompt_encoder="PROMPT_RAW_TEXT")
    assert set(raw_assets) == {"tokenizer"}
    with pytest.raises(ValueError, match="does not accept a chat_template"):
        frontend_assets(raw_dir, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT, chat_template=raw_dir / "tokenizer.json")

    # Protobuf round-trip of FrontendSettings with PROMPT_RAW_TEXT and empty eos_token_ids.
    wire_frontend = json_format.ParseDict(raw_frontend, pb.FrontendSettings())
    decoded_frontend = pb.FrontendSettings()
    decoded_frontend.ParseFromString(wire_frontend.SerializeToString())
    assert decoded_frontend.prompt_encoder == pb.PROMPT_RAW_TEXT
    assert list(decoded_frontend.eos_token_ids) == []

    # Minimal raw tokenizer directory with only tokenizer.json (no tokenizer_config.json).
    minimal_raw = tmp_path / "minimal_raw"
    minimal_raw.mkdir()
    (minimal_raw / "tokenizer.json").write_text("{}", encoding="utf-8")
    minimal_frontend = prepare_frontend(minimal_raw, prompt_encoder=PromptEncoder.PROMPT_RAW_TEXT)
    assert minimal_frontend == {"tokenizer": {}, "eos_token_ids": [], "prompt_encoder": 4}

    # PROMPT_JINJA with encode_only=True allows eos_token_ids=() and clean_up_tokenization_spaces=True
    # while still requiring chat_template.jinja in frontend_assets().
    jinja_dir = tmp_path / "jinja_tok"
    jinja_dir.mkdir()
    (jinja_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (jinja_dir / "chat_template.jinja").write_text("{{ messages[0].content }}", encoding="utf-8")
    (jinja_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "clean_up_tokenization_spaces": True}),
        encoding="utf-8",
    )
    jinja_diffusion = prepare_frontend(
        jinja_dir,
        eos_token_ids=(),
        prompt_encoder="PROMPT_JINJA",
        encode_only=True,
    )
    assert "prompt_encoder" not in jinja_diffusion
    assert jinja_diffusion["eos_token_ids"] == []
    jinja_assets = frontend_assets(jinja_dir, prompt_encoder="PROMPT_JINJA")
    assert set(jinja_assets) == {"tokenizer", "chat_template"}

    # Ordinary text-generation PROMPT_JINJA still rejects empty eos_token_ids and clean_up_tokenization_spaces=True.
    with pytest.raises(ValueError, match="clean_up_tokenization_spaces=false"):
        prepare_frontend(jinja_dir, eos_token_ids=[1], prompt_encoder="PROMPT_JINJA")
    with pytest.raises(ValueError, match="clean_up_tokenization_spaces=false"):
        tokenizer_settings({"clean_up_tokenization_spaces": True})
    assert tokenizer_settings({"clean_up_tokenization_spaces": True}, encode_only=True) == {}
    with pytest.raises(ValueError, match="one through eight"):
        prepare_frontend(jinja_dir, eos_token_ids=(), prompt_encoder="PROMPT_JINJA")


def test_diffusion_recipe_declaration_planning_and_server_config(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    checkpoint = Checkpoint(
        alias="toy-diffusion",
        repository="example/toy-diffusion",
        revision="a" * 40,
        architecture="ToyDiffusion",
        stored_bytes=4 << 30,
        device_bytes=4 << 30,
    )
    recipe = Recipe(
        name="toy_diffusion",
        served_model_name="toy-diffusion",
        checkpoints=(checkpoint,),
        context=512,
        page_tokens=0,
        ranks={1: RankCosts(state_row_bytes=64 << 20, page_bytes=0, graph_bytes=2 << 30)},
        prepare=lambda *args, **kwargs: None,
        usage=lambda *args, **kwargs: (),
        sampling_defaults=None,
        parameters=RecipeParameters(max_concurrency=1),
    )
    assert recipe.sampling_defaults is None
    assert recipe.page_tokens == 0

    gpu = Gpu(index=0, name="RTX PRO 6000", uuid="GPU-0", total_bytes=32 << 30, free_bytes=24 << 30, capability=(12, 0))
    fitted = fit(recipe, checkpoint, (gpu,))
    assert fitted.fits
    assert fitted.pages == 0
    assert fitted.snapshots == 0
    assert fitted.demand_pages == 0
    assert fitted.minimum_pages == 0
    assert fitted.context == 512
    assert fitted.guaranteed_tokens == 512

    planned = plan(recipe, checkpoint, (gpu,), selected=(0,))
    assert planned.pages == 0
    assert planned.snapshots == 0
    assert planned.context == 512

    bounds = c.iteration_bounds(default_steps=20, min_steps=1, max_steps=50)
    decode_graph = {
        "graph": "decode_b1_1024x1024",
        "kind": pb.DIFFUSION_DECODE,
        "inputs": [],
        "outputs": [c.output_binding("rgb_square", pb.IMAGE_RGB_U8, default_variant=True)],
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
        "draft_cursor": None,
        "embedding_tables": [],
        "pending_token": None,
    }
    contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=32000,
        page_tokens=0,
        graphs=[decode_graph],
        frontend=c.diffusion_frontend(),
        iteration_bounds=bounds,
    )
    server = diffusion_server_config(
        model_id="example/toy-diffusion",
        identity="0" * 64,
        model_contract=contract,
        max_sequence_tokens=512,
        state_rows=2,
        frontend=prepare_frontend(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
        assets=frontend_assets(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
        max_active=1,
        served_names=("toy-diffusion",),
    )
    assert "sampling_defaults" not in server
    assert "speculative_proposal_source" not in server
    assert (server["pages"], server["page_tokens"], server["snapshots"], server["prefill_chunk_size"]) == (0, 0, 0, 0)
    assert server["state_rows"] == 2

    # Reject diffusion_server_config without iteration_bounds or without an image output binding.
    no_bounds = {k: v for k, v in contract.items() if k != "iteration_bounds"}
    with pytest.raises(ValueError, match="iteration_bounds"):
        diffusion_server_config(
            model_id="example/toy-diffusion",
            identity="0" * 64,
            model_contract=no_bounds,
            max_sequence_tokens=512,
            state_rows=2,
            frontend=prepare_frontend(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
            assets=frontend_assets(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
        )
    no_image_out = {**contract, "graphs": [{**decode_graph, "outputs": []}]}
    with pytest.raises(ValueError, match="IMAGE_RGB_U8 or IMAGE_RGBA_U8"):
        diffusion_server_config(
            model_id="example/toy-diffusion",
            identity="0" * 64,
            model_contract=no_image_out,
            max_sequence_tokens=512,
            state_rows=2,
            frontend=prepare_frontend(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
            assets=frontend_assets(tmp_path, prompt_encoder="PROMPT_RAW_TEXT"),
        )


def test_omni_model_contract_requires_text_and_diffusion_invariants():
    bounds = c.iteration_bounds(default_steps=4, min_steps=1, max_steps=16)
    text_decode = {
        "graph": "decode_b1",
        "kind": pb.DECODE,
        "inputs": [],
        "outputs": c.text_outputs("decode"),
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
        "draft_cursor": None,
        "embedding_tables": [],
        "pending_token": None,
    }
    diff_decode = {
        "graph": "diffusion_decode_b1_512x512",
        "kind": pb.DIFFUSION_DECODE,
        "inputs": [],
        "outputs": [c.output_binding("rgb_square", pb.IMAGE_RGB_U8, default_variant=True)],
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
        "draft_cursor": None,
        "embedding_tables": [],
        "pending_token": None,
    }
    fe = c.frontend(
        tools=None,
        assistant_marker="<|assistant|>",
        message_end_markers=[],
        prefix_boundary=None,
    )
    omni = c.model_contract(
        vocabulary=32000,
        input_vocabulary=32000,
        page_tokens=64,
        graphs=[text_decode, diff_decode],
        frontend=fe,
        iteration_bounds=bounds,
    )
    assert omni["vocabulary"] == 32000
    assert omni["input_vocabulary"] == 32000
    assert omni["cache"]["page_tokens"] == 64
    assert omni["iteration_bounds"] == bounds

    with pytest.raises(ValueError, match="positive vocabulary and page_tokens"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=32000,
            page_tokens=64,
            graphs=[text_decode, diff_decode],
            frontend=fe,
            iteration_bounds=bounds,
        )
    with pytest.raises(ValueError, match="positive vocabulary and page_tokens"):
        c.model_contract(
            vocabulary=32000,
            input_vocabulary=32000,
            page_tokens=0,
            graphs=[text_decode, diff_decode],
            frontend=fe,
            iteration_bounds=bounds,
        )


def test_diffusion_encode_vision_bindings_protobuf_round_trip():
    assert pb.DIFFUSION_STEP_INDEX == 44
    assert pb.DIFFUSION_STEP_COUNT == 45
    assert pb.IMAGE_WIDTH == 46
    assert pb.IMAGE_HEIGHT == 47

    by_buffer = c.diffusion_inputs("diffusion_encode")
    bindings = list(by_buffer.values())
    assert by_buffer["token_ids"]["source"] == pb.PROMPT_TOKEN
    assert by_buffer["query_lengths"]["source"] == pb.QUERY_LENGTH
    assert by_buffer["prefill_positions"]["source"] == pb.PROMPT_POSITION
    assert by_buffer["prefill_positions"]["indexing"] == pb.PACKED_TOKEN
    assert by_buffer["vision_token_indices"]["source"] == pb.IMAGE_FEATURE_INDEX
    assert by_buffer["vision_token_indices"]["indexing"] == pb.PACKED_TOKEN
    assert by_buffer["vision_token_indices"]["padding"] == -1
    assert by_buffer["vision_feature_slot"]["source"] == pb.IMAGE_FEATURE_SLOT
    assert by_buffer["vision_feature_slot"]["indexing"] == pb.SCALAR
    assert by_buffer["vision_feature_slot"]["padding"] == -1

    graph_dict = {
        "graph": "diffusion_encode_b1",
        "kind": pb.DIFFUSION_ENCODE,
        "inputs": bindings,
        "outputs": [],
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
    }
    msg = json_format.ParseDict(graph_dict, pb.GraphContract())
    restored = pb.GraphContract()
    restored.ParseFromString(msg.SerializeToString())
    restored_sources = {inp.buffer: inp.source for inp in restored.inputs}
    assert restored_sources["token_ids"] == pb.PROMPT_TOKEN
    assert restored_sources["query_lengths"] == pb.QUERY_LENGTH
    assert restored_sources["prefill_positions"] == pb.PROMPT_POSITION
    assert restored_sources["vision_token_indices"] == pb.IMAGE_FEATURE_INDEX
    assert restored_sources["vision_feature_slot"] == pb.IMAGE_FEATURE_SLOT


def test_populate_default_text_outputs_backfills_omni_text_graphs():
    from ignition.preparation.runtime_core import _populate_default_text_outputs

    img_out = c.output_binding("rgb_landscape", pb.IMAGE_RGB_U8, default_variant=True)
    server = {
        "model_contract": {
            "vocabulary": 32000,
            "graphs": [
                {"graph": "decode_b1", "kind": pb.DECODE, "inputs": [], "outputs": []},
                {"graph": "diffusion_decode_b1", "kind": pb.DIFFUSION_DECODE, "inputs": [], "outputs": [img_out]},
            ],
        },
    }
    execution = {
        "buffers": [
            {"name": "completion_records"},
            {"name": "completion_logprobs"},
            {"name": "rgb_landscape"},
        ],
    }
    result = _populate_default_text_outputs(server, execution)
    by_name = {g["graph"]: g for g in result["model_contract"]["graphs"]}
    assert [o["kind"] for o in by_name["decode_b1"]["outputs"]] == [pb.TEXT_TOKENS, pb.LOGPROBS]
    assert by_name["diffusion_decode_b1"]["outputs"] == [img_out]


def test_model_contract_iteration_bounds_requires_diffusion_graphs():
    fe = c.frontend(
        tools=None,
        assistant_marker="<|assistant|>",
        message_end_markers=[],
        prefix_boundary=None,
    )
    bounds = c.iteration_bounds(min_steps=1, max_steps=16, default_steps=4)
    text_decode = {
        "graph": "decode_b1",
        "kind": pb.DECODE,
        "inputs": [],
        "outputs": [],
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
    }
    diff_decode = {
        "graph": "diffusion_decode_b1",
        "kind": pb.DIFFUSION_DECODE,
        "inputs": [],
        "outputs": [c.output_binding("rgb", pb.IMAGE_RGB_U8, default_variant=True)],
        "state": [],
        "tuned_bindings": [],
        "state_rows_per_request": 1,
    }
    with pytest.raises(ValueError, match="iteration_bounds is only valid on a diffusion"):
        c.model_contract(
            vocabulary=32000,
            page_tokens=64,
            graphs=[text_decode],
            frontend=fe,
            iteration_bounds=bounds,
        )
    with pytest.raises(ValueError, match="diffusion model_contract requires iteration_bounds"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=32000,
            page_tokens=0,
            graphs=[diff_decode],
            frontend=fe,
            iteration_bounds=None,
        )


def test_zero_kv_reproduction_args_omit_prefill_chunk_and_round_trip():
    from ignition.cli import parse_args
    from ignition.declaration import Checkpoint, RankCosts, Recipe
    from ignition.parameters import ParameterContext, RecipeParameters

    checkpoint = Checkpoint(
        alias="test-diff",
        repository="org/test-diff",
        revision="a" * 40,
        architecture="TestDiffusion",
        stored_bytes=1024,
        device_bytes=1024,
    )
    params = RecipeParameters(tensor_parallel=1, max_concurrency=1, prefill_chunk=4096)
    recipe = Recipe(
        name="test_diffusion",
        served_model_name="test-diff",
        checkpoints=(checkpoint,),
        context=128,
        page_tokens=0,
        ranks={1: RankCosts(state_row_bytes=64 << 20, page_bytes=0, graph_bytes=1 << 30)},
        prepare=lambda *args, **kwargs: None,
        usage=lambda *args, **kwargs: (),
        sampling_defaults=None,
        parameters=params,
    )
    ctx = ParameterContext(recipe=recipe, defaults=params)
    repro = params.reproduction_args(ctx)
    assert "--prefill-chunk-size" not in repro

    parsed = parse_args(["export", "test-diff", *repro], recipes=(recipe,))
    assert parsed.command == "export"
    assert parsed.model == "test-diff"


def test_video_nv12_and_video_frames_contract_round_trip():
    fe = c.frontend(
        tools=None,
        assistant_marker="",
        message_end_markers=[],
        prefix_boundary=None,
    )
    denoise_map = c.diffusion_inputs("diffusion_denoise")
    assert denoise_map["video_frames"]["source"] == pb.VIDEO_FRAMES
    denoise_inputs = [
        denoise_map[name]
        for name in (
            "request_state_rows",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "diffusion_step_index",
            "diffusion_step_count",
            "image_width",
            "image_height",
            "video_frames",
        )
    ]

    video_out = c.output_binding("video_nv12", pb.VIDEO_NV12_U8, rate_hz=24, default_variant=True)
    audio_out = c.output_binding("audio_pcm", pb.AUDIO_PCM_F32, rate_hz=24000, default_variant=False)
    with pytest.raises(ValueError, match="positive rate_hz"):
        c.output_binding("video_nv12", pb.VIDEO_NV12_U8, rate_hz=0)

    contract = c.model_contract(
        vocabulary=0,
        input_vocabulary=32000,
        page_tokens=0,
        graphs=[
            {
                "graph": "denoise_b1",
                "kind": pb.DIFFUSION_DENOISE,
                "inputs": denoise_inputs,
                "outputs": [],
                "state": [],
                "tuned_bindings": [],
                "state_rows_per_request": 1,
            },
            {
                "graph": "decode_720p",
                "kind": pb.DIFFUSION_DECODE,
                "inputs": [],
                "outputs": [video_out, audio_out],
                "state": [],
                "tuned_bindings": [],
                "state_rows_per_request": 1,
            },
        ],
        frontend=fe,
        iteration_bounds=c.iteration_bounds(min_steps=4, max_steps=50, default_steps=20),
    )
    msg = json_format.ParseDict(contract, pb.ModelContract())
    assert msg.graphs[0].inputs[-1].source == pb.VIDEO_FRAMES
    assert msg.graphs[1].outputs[0].kind == pb.VIDEO_NV12_U8
    assert msg.graphs[1].outputs[0].rate_hz == 24
    assert msg.graphs[1].outputs[1].kind == pb.AUDIO_PCM_F32
    assert msg.graphs[1].outputs[1].rate_hz == 24000
