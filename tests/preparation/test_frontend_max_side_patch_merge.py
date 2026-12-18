# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate max-side patch-merge image settings, row-broken layout, and delimited-args tool parser wire contracts."""

import json

from google.protobuf import json_format
import pytest

from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    frontend_assets,
    image_settings,
    prepare_frontend,
)

_BASE_PAYLOAD = {
    "patch_size": 14,
    "spatial_merge_size": 2,
    "max_image_size": 1540,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "image_token": "[IMG]",
    "image_break_token": "[IMG_BREAK]",
    "image_end_token": "[IMG_END]",
}


def test_max_side_patch_merge_profile_validates_wire_payload():
    assert "max_side_patch_merge" in IMAGE_PROFILES
    spec = ImageProcessorSpec(
        profile="max_side_patch_merge",
        extract=lambda image, model: dict(_BASE_PAYLOAD),
    )
    assert image_settings({}, {}, spec) == {"max_side_patch_merge": _BASE_PAYLOAD}

    for bad in (
        {k: v for k, v in _BASE_PAYLOAD.items() if k != "image_end_token"},
        {**_BASE_PAYLOAD, "extra": 1},
    ):
        with pytest.raises(ValueError, match="unsupported max_side_patch_merge image payload fields"):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="max_side_patch_merge",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    for key, bad_value in (
        ("patch_size", 0),
        ("patch_size", 65),
        ("patch_size", True),
        ("spatial_merge_size", 0),
        ("spatial_merge_size", 17),
        ("spatial_merge_size", False),
        ("max_image_size", 27),
        ("max_image_size", 2**32),
        ("max_image_size", True),
        ("image_mean", [0.5, 0.5]),
        ("image_mean", [float("nan"), 0.5, 0.5]),
        ("image_std", [0.0, 0.5, 0.5]),
        ("image_std", [-0.1, 0.5, 0.5]),
        ("image_token", ""),
        ("image_break_token", ""),
        ("image_end_token", ""),
    ):
        bad = {**_BASE_PAYLOAD, key: bad_value}
        with pytest.raises(ValueError, match=key):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="max_side_patch_merge",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    duplicate = {**_BASE_PAYLOAD, "image_end_token": "[IMG]"}
    with pytest.raises(ValueError, match="distinct"):
        image_settings(
            {},
            {},
            ImageProcessorSpec(
                profile="max_side_patch_merge",
                extract=lambda i, m, payload=duplicate: payload,
            ),
        )


def test_generic_image_and_delimited_args_protobuf_roundtrip(tmp_path):
    assert p.DELIMITED_ARGS_JSON == 10
    assert p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION == 12
    assert p.ROW_BROKEN_IMAGE_LAYOUT == 11

    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "</s>"}))
    (tmp_path / "chat_template.jinja").write_text("{%- mark 0 -%}[{\"text\":\"\",\"allow_special\":false}]")
    (tmp_path / "params.json").write_text(
        json.dumps(
            {
                "vision_encoder": {
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "max_image_size": 1540,
                }
            }
        )
    )
    (tmp_path / "custom_tokenizer.json").write_text(
        json.dumps({"image": {"image_patch_size": 14, "spatial_merge_size": 2, "max_image_size": 1540}})
    )
    spec = ImageProcessorSpec(
        profile="max_side_patch_merge",
        label="max-side patch merge",
        default_preprocessor="custom_tokenizer.json",
        extract=lambda image, model: {
            "patch_size": image["image"]["image_patch_size"],
            "spatial_merge_size": image["image"]["spatial_merge_size"],
            "max_image_size": image["image"]["max_image_size"],
            "image_mean": _BASE_PAYLOAD["image_mean"],
            "image_std": _BASE_PAYLOAD["image_std"],
            "image_token": "[IMG]",
            "image_break_token": "[IMG_BREAK]",
            "image_end_token": "[IMG_END]",
        },
    )

    prepared = prepare_frontend(
        tmp_path,
        eos_token_ids=[2],
        image_spec=spec,
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    prepared["template_encoding"] = int(p.TEMPLATE_TOKEN_SEGMENTS)
    assert prepared["image"] == {"max_side_patch_merge": _BASE_PAYLOAD}

    assets = frontend_assets(tmp_path, prompt_encoder=PromptEncoder.PROMPT_JINJA)
    assert set(assets) == {"tokenizer", "chat_template"}

    proto = json_format.ParseDict(prepared, p.FrontendSettings())
    decoded = p.FrontendSettings()
    decoded.ParseFromString(proto.SerializeToString())
    assert decoded.prompt_encoder == p.PROMPT_JINJA
    assert decoded.template_encoding == p.TEMPLATE_TOKEN_SEGMENTS
    assert decoded.image.WhichOneof("profile") == "max_side_patch_merge"
    cfg = decoded.image.max_side_patch_merge
    assert cfg.patch_size == 14
    assert cfg.spatial_merge_size == 2
    assert cfg.max_image_size == 1540
    assert list(cfg.image_mean) == pytest.approx(_BASE_PAYLOAD["image_mean"])
    assert list(cfg.image_std) == pytest.approx(_BASE_PAYLOAD["image_std"])
    assert cfg.image_token == "[IMG]"
    assert cfg.image_break_token == "[IMG_BREAK]"
    assert cfg.image_end_token == "[IMG_END]"

    fc_dict = contract.frontend(
        tools=p.DELIMITED_ARGS_JSON,
        tool_open="[TOOL_CALLS]",
        args_marker="[ARGS]",
        call_id_marker="[CALL_ID]",
        reasoning_open="[THINK]",
        reasoning_close="[/THINK]",
        terminal_markers=("[TOOL_CALLS]",),
        assistant_marker="[/INST]",
        message_end_markers=("</s>", "[/TOOL_RESULTS]"),
        prefix_boundary=None,
        image_preparation=p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION,
        image_layout=p.ROW_BROKEN_IMAGE_LAYOUT,
    )
    fc_proto = json_format.ParseDict(fc_dict, p.FrontendContract())
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc_proto.SerializeToString())
    assert fc_decoded.tools.kind == p.DELIMITED_ARGS_JSON
    assert fc_decoded.tools.open == "[TOOL_CALLS]"
    assert fc_decoded.tools.close == ""
    assert fc_decoded.tools.args_marker == "[ARGS]"
    assert fc_decoded.tools.call_id_marker == "[CALL_ID]"
    assert fc_decoded.image_preparation == p.MAX_SIDE_PATCH_MERGE_IMAGE_PREPARATION
    assert fc_decoded.image_layout == p.ROW_BROKEN_IMAGE_LAYOUT


def test_frontend_contract_delimited_args_validation_matches_helios():
    base = dict(
        assistant_marker="[/INST]",
        message_end_markers=("</s>",),
        prefix_boundary=None,
    )
    # Valid DELIMITED_ARGS_JSON without call_id_marker.
    minimal = contract.frontend(
        tools=p.DELIMITED_ARGS_JSON,
        tool_open="[TOOL_CALLS]",
        args_marker="[ARGS]",
        reasoning_open="[THINK]",
        reasoning_close="[/THINK]",
        **base,
    )
    assert minimal["tools"]["open"] == "[TOOL_CALLS]"
    assert minimal["tools"]["args_marker"] == "[ARGS]"
    assert "call_id_marker" not in minimal["tools"]

    invalid_cases = [
        # DELIMITED_ARGS_JSON missing required markers or supplying tool_close.
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]"),
        dict(tools=p.DELIMITED_ARGS_JSON, args_marker="[ARGS]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", tool_close="[/TOOL_CALLS]"),
        # Colliding tool markers.
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[X]", args_marker="[X]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", call_id_marker="[TOOL_CALLS]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", call_id_marker="[ARGS]"),
        # Reasoning delimiters colliding with delimited-args tool markers.
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[THINK]", args_marker="[ARGS]", reasoning_open="[THINK]", reasoning_close="[/THINK]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[/THINK]", reasoning_open="[THINK]", reasoning_close="[/THINK]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", call_id_marker="[THINK]", reasoning_open="[THINK]", reasoning_close="[/THINK]"),
        # Empty or equal reasoning delimiters.
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", reasoning_open="", reasoning_close="[/THINK]"),
        dict(tools=p.DELIMITED_ARGS_JSON, tool_open="[TOOL_CALLS]", args_marker="[ARGS]", reasoning_open="[T]", reasoning_close="[T]"),
        # Non-DELIMITED_ARGS_JSON tool kinds passing args_marker/call_id_marker or custom delimiters.
        dict(tools=p.TAGGED_JSON, tool_open="<t>", tool_close="</t>", args_marker="<a>"),
        dict(tools=p.TAGGED_JSON, tool_open="", tool_close=""),
        dict(tools=p.QWEN_CODER, tool_open="[TOOL_CALLS]", args_marker="[ARGS]"),
        dict(tools=p.QWEN_CODER, tool_open="<t>", tool_close="</t>"),
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            contract.frontend(**base, **kwargs)
