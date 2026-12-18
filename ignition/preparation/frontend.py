# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Extract and validate the structural frontend fields consumed by Helios."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from enum import IntEnum
from pathlib import Path
from typing import Any


class PromptEncoder(IntEnum):
    PROMPT_JINJA = 0
    DEEPSEEK_V4 = 1
    DEEPSEEK_V41 = 2
    TML_V0 = 3
    PROMPT_RAW_TEXT = 4


def _resolve_prompt_encoder(prompt_encoder: PromptEncoder | str) -> PromptEncoder:
    if isinstance(prompt_encoder, PromptEncoder):
        return prompt_encoder
    if isinstance(prompt_encoder, str):
        member = PromptEncoder.__members__.get(prompt_encoder)
        if member is not None:
            return member
    raise ValueError("prompt_encoder must be a PromptEncoder")


TOKEN_FIELDS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")

IMAGE_PROFILES = frozenset({
    "padded_grid",
    "glm",
    "radio",
    "moonvit",
    "deepseek_row_major",
    "deepseek4",
    "qwen",
    "mimo",
    "area_budget",
    "max_side_patch_merge",
})

_EMPTY_IMAGE_PROFILES = frozenset({"padded_grid", "glm", "radio", "moonvit", "deepseek4"})


@dataclass(frozen=True)
class ImageProcessorSpec:
    """Recipe-owned checkpoint validation contract for a native Helios image profile."""

    profile: str
    label: str = ""
    processor_fields: Mapping[str, Any] = field(default_factory=dict)
    image_processor_key: str | None = None
    image_processor_fields: Mapping[str, Any] = field(default_factory=dict)
    image_processor_exact_keys: bool = False
    image_processor_optional_fields: Mapping[str, Any] = field(default_factory=dict)
    size_fields: Mapping[str, Any] = field(default_factory=dict)
    model_fields: Mapping[str, Any] = field(default_factory=dict)
    model_types: tuple[str, ...] = ()
    vision_fields: Mapping[str, Any] = field(default_factory=dict)
    requires_preprocessor: bool = True
    default_preprocessor: str = "preprocessor_config.json"
    extract: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]] | None = None

    def __post_init__(self):
        if self.profile not in IMAGE_PROFILES:
            raise ValueError(f"unsupported image preprocessing profile {self.profile!r}")
        if not isinstance(self.label, str):
            raise TypeError("image processor spec label must be a string")
        if self.image_processor_key is not None and not isinstance(self.image_processor_key, str):
            raise TypeError("image_processor_key must be a string or None")
        if any(not isinstance(item, str) or not item for item in self.model_types):
            raise ValueError("model_types must contain nonempty strings")


def verified_file_asset(path: str | Path) -> dict[str, str]:
    """Describe a frontend asset file with its absolute path and SHA-256."""
    if isinstance(path, str) and not path:
        raise ValueError("frontend asset path must be nonempty")
    candidate = Path(path)
    absolute = candidate if candidate.is_absolute() else candidate.absolute()
    with absolute.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"path": str(absolute), "sha256": digest}


def verified_text_asset(text: str) -> dict[str, str]:
    """Describe an inline UTF-8 frontend asset with its SHA-256."""
    if not isinstance(text, str):
        raise TypeError("frontend asset text must be a string")
    return {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def annotated_template_asset(source: bytes, patch_path: Path):
    """Insert message marks into exact checkpoint bytes, without bundling that source."""
    patch = json.loads(patch_path.read_text())
    digest = hashlib.sha256(source).hexdigest()
    if digest != patch["source_sha256"]:
        raise ValueError(f"checkpoint chat template does not match {patch_path}: its SHA-256 is {digest},"
                         f" and the patch applies to {patch['source_sha256']}")
    parts, previous = [], 0
    for offset in patch["insertions"]:
        if type(offset) is not int or not previous <= offset <= len(source):
            raise ValueError(f"invalid template insertion offset in {patch_path}")
        parts.extend((source[previous:offset], b"{%- mark -%}"))
        previous = offset
    contents = b"".join((*parts, source[previous:]))
    if hashlib.sha256(contents).hexdigest() != patch["result_sha256"]:
        raise ValueError(f"patched chat template digest does not match {patch_path}")
    return {"text": contents.decode("utf-8"), "sha256": patch["result_sha256"]}


def downloaded_template_asset(patch_path: Path, *, cache_dir=None):
    """Fetch a canonical template at its pinned HF revision, then annotate it."""
    from huggingface_hub import hf_hub_download

    from ignition.errors import FetchError

    source = json.loads(patch_path.read_text())["source"]
    try:
        path = hf_hub_download(source["repository"], source["filename"],
                               revision=source["revision"], cache_dir=cache_dir)
    except Exception as error:  # noqa: BLE001 - Network, authorization, and disk failures share one exit code.
        raise FetchError(
            f"cannot read {source['filename']} of {source['repository']} at revision {source['revision']}: {error}."
            f" This chat template is not part of the checkpoint snapshot, so preparation needs it in the hub cache."
            f" On a host without network access, run `hf download {source['repository']} {source['filename']}"
            f" --revision {source['revision']} --cache-dir <hub cache>` on a connected host and copy the"
            f" downloaded cache entries to the hub cache of this host.") from error
    return annotated_template_asset(Path(path).read_bytes(), patch_path)


def _token(value):
    if isinstance(value, dict):
        value = value.get("content")
    if not isinstance(value, str):
        raise ValueError("special token must be a string or an object with string content")
    return value


def tokenizer_settings(config, *, encode_only: bool = False):
    if not isinstance(config, dict):
        raise ValueError("tokenizer configuration must be an object")
    if not encode_only and config.get("clean_up_tokenization_spaces") is True:
        raise ValueError("frontend requires tokenizer clean_up_tokenization_spaces=false")
    result = {name: _token(config[name]) for name in TOKEN_FIELDS if config.get(name) is not None}
    additional = config.get("additional_special_tokens")
    if additional is not None:
        if not isinstance(additional, list):
            raise ValueError("additional_special_tokens must be a list")
        result["additional_special_tokens"] = {"values": [_token(value) for value in additional]}
    return result


def _expected(config, values, label):
    for key, expected in values.items():
        value = config.get(key)
        if value != expected or (type(expected) in (bool, int) and type(value) is not type(expected)):
            raise ValueError(f"unsupported {label} {key}")


def _qualified(label: str, noun: str) -> str:
    return f"{label} {noun}" if label else noun


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"unsupported image processor {name}")
    return value


def _validate_uint32(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"invalid model {name}")
    return value


def _validate_image_payload(profile: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("image settings payload must be a mapping")
    if profile in _EMPTY_IMAGE_PROFILES:
        if payload:
            raise ValueError(f"image profile {profile!r} takes no payload fields")
        return {}
    if profile == "deepseek_row_major":
        expected_keys = {"min_pixels", "max_tokens"}
        if set(payload) != expected_keys:
            raise ValueError("unsupported deepseek_row_major image payload fields")
        return {
            "min_pixels": _validate_positive_int(payload["min_pixels"], "min_pixels"),
            "max_tokens": _validate_positive_int(payload["max_tokens"], "max_tokens"),
        }
    if profile == "qwen":
        expected_keys = {"min_pixels", "max_pixels", "position_side", "image_token_id", "video_token_id"}
        if set(payload) != expected_keys:
            raise ValueError("unsupported qwen image payload fields")
        min_pixels = _validate_positive_int(payload["min_pixels"], "resize area")
        max_pixels = _validate_positive_int(payload["max_pixels"], "resize area")
        if min_pixels > max_pixels:
            raise ValueError("unsupported image processor resize area")
        return {
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "position_side": _validate_positive_int(payload["position_side"], "position_side"),
            "image_token_id": _validate_uint32(payload["image_token_id"], "image_token_id"),
            "video_token_id": _validate_uint32(payload["video_token_id"], "video_token_id"),
        }
    if profile == "mimo":
        expected_keys = {"min_pixels", "max_pixels", "image_mean", "image_std"}
        if set(payload) != expected_keys:
            raise ValueError("unsupported mimo image payload fields")
        min_pixels = payload["min_pixels"]
        max_pixels = payload["max_pixels"]
        if (type(min_pixels) is not int or type(max_pixels) is not int
                or not 0 < min_pixels <= max_pixels):
            raise ValueError("unsupported image processor resize area")
        result: dict[str, Any] = {"min_pixels": min_pixels, "max_pixels": max_pixels}
        for key in ("image_mean", "image_std"):
            values = payload[key]
            if (not isinstance(values, (list, tuple)) or len(values) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                    or (key == "image_std" and any(v <= 0 for v in values))):
                raise ValueError(f"unsupported image processor {key}")
            result[key] = [float(v) for v in values]
        return result
    if profile == "area_budget":
        expected_keys = {"patch_size", "pooling_kernel_size", "max_soft_tokens"}
        if set(payload) != expected_keys:
            raise ValueError("unsupported area_budget image payload fields")
        patch_size = payload["patch_size"]
        if type(patch_size) is not int or not 1 <= patch_size <= 64:
            raise ValueError("unsupported image processor patch_size")
        pooling_kernel_size = payload["pooling_kernel_size"]
        if type(pooling_kernel_size) is not int or not 1 <= pooling_kernel_size <= 16:
            raise ValueError("unsupported image processor pooling_kernel_size")
        max_soft_tokens = payload["max_soft_tokens"]
        if type(max_soft_tokens) is not int or not 1 <= max_soft_tokens < 2**32:
            raise ValueError("unsupported image processor max_soft_tokens")
        return {
            "patch_size": patch_size,
            "pooling_kernel_size": pooling_kernel_size,
            "max_soft_tokens": max_soft_tokens,
        }
    if profile == "max_side_patch_merge":
        expected_keys = {
            "patch_size",
            "spatial_merge_size",
            "max_image_size",
            "image_mean",
            "image_std",
            "image_token",
            "image_break_token",
            "image_end_token",
        }
        if set(payload) != expected_keys:
            raise ValueError("unsupported max_side_patch_merge image payload fields")
        patch_size = payload["patch_size"]
        if type(patch_size) is not int or not 1 <= patch_size <= 64:
            raise ValueError("unsupported image processor patch_size")
        spatial_merge_size = payload["spatial_merge_size"]
        if type(spatial_merge_size) is not int or not 1 <= spatial_merge_size <= 16:
            raise ValueError("unsupported image processor spatial_merge_size")
        max_image_size = payload["max_image_size"]
        if (type(max_image_size) is not int
                or not patch_size * spatial_merge_size <= max_image_size < 2**32):
            raise ValueError("unsupported image processor max_image_size")
        result = {
            "patch_size": patch_size,
            "spatial_merge_size": spatial_merge_size,
            "max_image_size": max_image_size,
        }
        for key in ("image_mean", "image_std"):
            values = payload[key]
            if (not isinstance(values, (list, tuple)) or len(values) != 3
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                    or (key == "image_std" and any(v <= 0 for v in values))):
                raise ValueError(f"unsupported image processor {key}")
            result[key] = [float(v) for v in values]
        tokens: dict[str, str] = {}
        for key in ("image_token", "image_break_token", "image_end_token"):
            value = payload[key]
            if not isinstance(value, str) or not value:
                raise ValueError(f"unsupported image processor {key}")
            tokens[key] = value
        if len(set(tokens.values())) != 3:
            raise ValueError("max_side_patch_merge image tokens must be distinct")
        result.update(tokens)
        return result
    raise ValueError("unsupported image preprocessing profile")


def image_settings(config, model, spec: ImageProcessorSpec):
    """Validate checkpoint image metadata against a recipe-owned ``ImageProcessorSpec``."""
    if not isinstance(spec, ImageProcessorSpec):
        raise TypeError("image_settings requires an ImageProcessorSpec")
    if spec.processor_fields:
        _expected(config, spec.processor_fields, _qualified(spec.label, "processor"))
    image = config if spec.image_processor_key is None else config.get(spec.image_processor_key)
    needs_image = bool(
        spec.image_processor_fields
        or spec.image_processor_exact_keys
        or spec.image_processor_optional_fields
        or spec.size_fields
    )
    if needs_image:
        if not isinstance(image, dict):
            raise ValueError(f"unsupported {_qualified(spec.label, 'image processor')} fields")
        if spec.image_processor_exact_keys and set(image) != set(spec.image_processor_fields):
            raise ValueError(f"unsupported {_qualified(spec.label, 'image processor')} fields")
        if spec.image_processor_fields:
            _expected(image, spec.image_processor_fields, _qualified(spec.label, "image processor"))
        if spec.image_processor_optional_fields:
            present = {key: value for key, value in spec.image_processor_optional_fields.items() if key in image}
            _expected(image, present, _qualified(spec.label, "image processor"))
        if spec.size_fields:
            size = image.get("size")
            if not isinstance(size, dict):
                raise ValueError("unsupported resize area")
            _expected(size, spec.size_fields, "resize area")
    if spec.model_types and model.get("model_type") not in spec.model_types:
        raise ValueError(f"unsupported {_qualified(spec.label, 'model configuration')} model_type")
    if spec.model_fields:
        _expected(model, spec.model_fields, _qualified(spec.label, "model configuration"))
    if spec.vision_fields:
        vision = model.get("vision_config")
        if not isinstance(vision, dict):
            raise ValueError(f"unsupported {_qualified(spec.label, 'vision configuration')}")
        _expected(vision, spec.vision_fields, _qualified(spec.label, "vision configuration"))
    raw_payload = {} if spec.extract is None else spec.extract(image, model)
    return {spec.profile: _validate_image_payload(spec.profile, raw_payload)}


def _native_image_placeholder(snapshot, model, encoder):
    from tokenizers import Tokenizer

    token = "<｜deepseek_image｜>"
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    token_id = tokenizer.token_to_id(token)
    if (token_id != 129264 or token_id >= tokenizer.get_vocab_size()
            or tokenizer.encode(token, add_special_tokens=False).ids != [token_id]):
        raise ValueError("DeepSeek image placeholder must be atomic vocabulary token 129264")
    vocabulary_size = model.get("vocab_size")
    if vocabulary_size is not None and (type(vocabulary_size) is not int or token_id >= vocabulary_size):
        raise ValueError("DeepSeek image placeholder is outside the model vocabulary")
    if encoder == PromptEncoder.DEEPSEEK_V41:
        _expected(model, {"image_token_id": token_id}, "DeepSeek image configuration")
    return token_id


def frontend_assets(snapshot, *, prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
                    chat_template=None, overlay=None) -> dict[str, dict[str, str]]:
    """Collect verified frontend assets matching the prompt encoder.

    ``PROMPT_JINJA`` requires both ``tokenizer.json`` and a chat template (from
    ``chat_template`` or ``chat_template.jinja``). ``PROMPT_RAW_TEXT`` and native
    encoders require only ``tokenizer.json`` and reject chat template assets.
    """
    encoder = _resolve_prompt_encoder(prompt_encoder)
    if overlay is not None:
        from ignition.declaration import CheckpointOverlay
        from .checkpoint import checkpoint_assets_root

        if not isinstance(overlay, CheckpointOverlay):
            raise TypeError("overlay must be a CheckpointOverlay")
        snapshot = checkpoint_assets_root(snapshot, overlay)
    snapshot = Path(snapshot)
    assets = {"tokenizer": verified_file_asset(snapshot / "tokenizer.json")}
    if encoder == PromptEncoder.PROMPT_JINJA:
        if chat_template is None:
            assets["chat_template"] = verified_file_asset(snapshot / "chat_template.jinja")
        elif isinstance(chat_template, (str, Path)):
            assets["chat_template"] = verified_file_asset(chat_template)
        elif isinstance(chat_template, Mapping):
            assets["chat_template"] = dict(chat_template)
        else:
            raise TypeError("chat_template must be a path, asset mapping, or None")
    elif chat_template is not None:
        raise ValueError(f"prompt_encoder {encoder.name} does not accept a chat_template asset")
    return assets


def prepare_frontend(snapshot, *, eos_token_ids=(), image_spec: ImageProcessorSpec | None = None,
                     preprocessor=None, prompt_encoder: PromptEncoder | str = PromptEncoder.PROMPT_JINJA,
                     overlay=None, encode_only: bool | None = None):
    """Resolve checkpoint structure during preparation; sampling and image specs are recipe-owned."""
    prompt_encoder = _resolve_prompt_encoder(prompt_encoder)
    if encode_only is not None and type(encode_only) is not bool:
        raise TypeError("encode_only must be a bool or None")
    raw_text = prompt_encoder == PromptEncoder.PROMPT_RAW_TEXT
    effective_encode_only = raw_text if encode_only is None else encode_only
    if image_spec is not None and not isinstance(image_spec, ImageProcessorSpec):
        raise TypeError("image_spec must be an ImageProcessorSpec")
    if overlay is not None:
        from ignition.declaration import CheckpointOverlay
        from .checkpoint import checkpoint_assets_root

        if not isinstance(overlay, CheckpointOverlay):
            raise TypeError("overlay must be a CheckpointOverlay")
        snapshot = checkpoint_assets_root(snapshot, overlay)
    snapshot = Path(snapshot)
    if type(eos_token_ids) is int:
        eos_token_ids = [eos_token_ids]
    eos_token_ids = list(eos_token_ids)
    allow_empty_eos = raw_text or effective_encode_only
    if (not allow_empty_eos and not eos_token_ids) or len(eos_token_ids) > 8 or (
            len(set(eos_token_ids)) != len(eos_token_ids)
            or any(type(value) is not int or not 0 <= value < 2**32 for value in eos_token_ids)):
        raise ValueError(
            "EOS token IDs must be at most eight distinct uint32 values"
            if allow_empty_eos
            else "EOS token IDs must be one through eight distinct uint32 values"
        )
    tokenizer_config_path = snapshot / "tokenizer_config.json"
    if tokenizer_config_path.is_file():
        tokenizer_config = json.loads(tokenizer_config_path.read_text())
    elif raw_text and (snapshot / "tokenizer.json").is_file():
        tokenizer_config = {}
    else:
        tokenizer_config = json.loads(tokenizer_config_path.read_text())
    result = {"tokenizer": tokenizer_settings(tokenizer_config, encode_only=effective_encode_only),
              "eos_token_ids": eos_token_ids}
    if prompt_encoder != PromptEncoder.PROMPT_JINJA:
        result["prompt_encoder"] = int(prompt_encoder)
    if image_spec is not None:
        config_path = snapshot / "config.json"
        if config_path.is_file():
            model = json.loads(config_path.read_text())
        elif (snapshot / "params.json").is_file():
            model = json.loads((snapshot / "params.json").read_text())
        else:
            model = json.loads(config_path.read_text())
        expected_profile = {PromptEncoder.DEEPSEEK_V4: "deepseek4",
                            PromptEncoder.DEEPSEEK_V41: "deepseek_row_major"}.get(prompt_encoder)
        if expected_profile is not None:
            if image_spec.profile != expected_profile:
                raise ValueError("image profile differs from the prompt encoder")
            result["image_placeholder_token_id"] = _native_image_placeholder(
                snapshot, model, prompt_encoder)
        if not image_spec.requires_preprocessor and preprocessor is None:
            processor_config = {}
        else:
            path = snapshot / image_spec.default_preprocessor if preprocessor is None else Path(preprocessor)
            processor_config = json.loads(path.read_text())
        result["image"] = image_settings(processor_config, model, image_spec)
    return result
