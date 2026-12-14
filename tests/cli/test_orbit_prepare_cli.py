# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Orbit Phase 2 Ignition configuration and --checkpoint-token-file overrides."""

from pathlib import Path

from ignition.cli import _parser, parse_args
from ignition.cli.config import Configuration


def test_preparation_checkout_setting_accepted_in_config(tmp_path: Path):
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[preparation]\ncheckout = "~/hyperflare-recipes"\ncheckpoint_token_file = "/tmp/default.token"\n',
        encoding="utf-8",
    )
    cfg = Configuration.load(cfg_path)
    assert cfg.get("preparation.checkout").value == "~/hyperflare-recipes"
    assert cfg.get("preparation.checkpoint_token_file").value == "/tmp/default.token"


def test_checkpoint_token_file_flag_parsed_for_export_debug_serve_and_join(tmp_path: Path):
    token_path = tmp_path / "ephemeral.token"
    parser = _parser()

    export_args = parser.parse_args([
        "export",
        "dummy-model",
        "--ranks",
        "4",
        "--rendezvous",
        "10.0.0.1:29600",
        "--checkpoint-token-file",
        str(token_path),
    ])
    assert export_args.checkpoint_token_file == token_path

    debug_args = parser.parse_args([
        "debug-serve",
        "dummy-model",
        "--ranks",
        "2",
        "--rendezvous",
        "10.0.0.1:29600",
        "--checkpoint-token-file",
        str(token_path),
    ])
    assert debug_args.checkpoint_token_file == token_path

    join_args = parse_args([
        "join",
        "10.0.0.1:29600",
        "--rank",
        "2",
        "--ranks",
        "4",
        "--gpu",
        "0",
        "--checkpoint-token-file",
        str(token_path),
    ])
    assert join_args.checkpoint_token_file == token_path
