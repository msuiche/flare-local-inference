# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for verified frontend asset helpers and PreparedModel.start_server asset staging."""

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ignition.preparation.frontend import verified_file_asset, verified_text_asset
from ignition.preparation.model import PreparedModel, _materialize_server_assets


def _stub_model(monkeypatch, server_config):
    """Build a minimal PreparedModel exercising start_server handoff without CUDA hardware."""
    import torch

    from ignition.preparation.execution import GraphSignature

    class _FakeGraph:
        def __init__(self, handle=1):
            self._handle = handle
            self.reset_called = False

        def raw_cuda_graph_exec(self):
            return self._handle

        def reset(self):
            self.reset_called = True

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    model = PreparedModel(
        device=0,
        graphs={"decode": _FakeGraph()},
        signatures={"decode": GraphSignature(kind="decode", batch_capacity=1, token_capacity=1)},
        buffers={
            "frame_index": torch.zeros((1,), dtype=torch.int32),
            "submission_sequence": torch.zeros((1,), dtype=torch.int64),
            "completion_records": torch.zeros((2, 1, 24), dtype=torch.int64),
        },
        max_active=1,
        server_config=server_config,
        memory_report={},
        session=SimpleNamespace(close=lambda: None),
    )
    model.manifest = lambda *, all_variants=False: {"buffers": [], "graphs": []}
    return model


def test_verified_file_and_text_asset_helpers(tmp_path):
    raw = b'{"model": {"type": "BPE"}}\n'
    file_path = tmp_path / "tokenizer.json"
    file_path.write_bytes(raw)

    file_desc = verified_file_asset(file_path)
    assert file_desc == {
        "path": str(file_path.absolute()),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert Path(file_desc["path"]).is_absolute()

    if os.name == "posix":
        # HF hub snapshots symlink tokenizer.json into ../../blobs/<sha256>;
        # preserve the symlink path so --direct still finds sibling config files.
        blob_dir = tmp_path / "blobs"
        snap_dir = tmp_path / "snapshots" / "rev1"
        blob_dir.mkdir(parents=True)
        snap_dir.mkdir(parents=True)
        blob = blob_dir / "deadbeef"
        blob.write_bytes(raw)
        link = snap_dir / "tokenizer.json"
        link.symlink_to(Path("..") / ".." / "blobs" / "deadbeef")

        link_desc = verified_file_asset(link)
        assert link_desc == {
            "path": str(link),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    text = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
    text_desc = verified_text_asset(text)
    assert text_desc == {
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }

    with pytest.raises(ValueError, match="nonempty"):
        verified_file_asset("")
    with pytest.raises(FileNotFoundError):
        verified_file_asset(tmp_path / "missing.json")
    with pytest.raises(TypeError, match="string"):
        verified_text_asset(b"bytes")


def test_start_server_materializes_inline_text_assets_and_cleans_up(monkeypatch, tmp_path):
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text('{"version": "1.0"}', encoding="utf-8")
    template_text = "{% for m in messages %}{{ m.content }}{% mark %}{% endfor %}"
    template_desc = verified_text_asset(template_text)

    # Pass a relative path for tokenizer to verify resolution to an absolute path.
    monkeypatch.chdir(tmp_path)
    orig_assets = {
        "tokenizer": {
            "path": "tokenizer.json",
            "sha256": hashlib.sha256(tok_file.read_bytes()).hexdigest(),
        },
        "chat_template": dict(template_desc),
    }
    model = _stub_model(monkeypatch, {"assets": orig_assets})

    seen = {}

    class FakeServer:
        def __init__(self, owner, manifest, config_json, **kwargs):
            parsed = json.loads(config_json)
            seen["assets"] = parsed["assets"]
            staged = Path(parsed["assets"]["chat_template"]["path"])
            seen["staged_path"] = staged
            seen["staged_bytes"] = staged.read_bytes()

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=FakeServer))

    server = model.start_server(bind="127.0.0.1:0")
    assert isinstance(server, FakeServer)

    # Tokenizer path made absolute and sha256 preserved.
    assert seen["assets"]["tokenizer"] == {
        "path": str(tok_file.absolute()),
        "sha256": orig_assets["tokenizer"]["sha256"],
    }
    # Inline chat_template materialized to an absolute file with exact UTF-8 bytes and sha256.
    assert "text" not in seen["assets"]["chat_template"]
    assert seen["staged_path"].is_absolute()
    assert seen["staged_bytes"] == template_text.encode("utf-8")
    assert seen["assets"]["chat_template"]["sha256"] == template_desc["sha256"]

    # Temporary staging directory is removed once Server(...) returns, and server_config is unmutated.
    assert not seen["staged_path"].exists()
    assert not seen["staged_path"].parent.exists()
    assert model.server_config["assets"]["chat_template"] == template_desc
    assert model.server_config["assets"]["tokenizer"]["path"] == "tokenizer.json"


def test_start_server_preserves_missing_sha256_and_cleans_up_on_error(monkeypatch, tmp_path):
    template_text = "{% mark %}{{ messages[0].content }}"
    model = _stub_model(
        monkeypatch,
        {
            "assets": {
                "tokenizer": {"path": str(tmp_path / "tokenizer.json")},
                "chat_template": {"text": template_text},
            }
        },
    )

    captured = {}

    class FailingServer:
        def __init__(self, owner, manifest, config_json, **kwargs):
            parsed = json.loads(config_json)
            captured["assets"] = parsed["assets"]
            captured["staged_path"] = Path(parsed["assets"]["chat_template"]["path"])
            assert captured["staged_path"].is_file()
            raise ValueError("asset sha256 must be a string")

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=FailingServer))

    with pytest.raises(ValueError, match="asset sha256 must be a string"):
        model.start_server()

    # Missing sha256 is never invented; native validation must still reject unverified assets.
    assert "sha256" not in captured["assets"]["tokenizer"]
    assert "sha256" not in captured["assets"]["chat_template"]
    assert not captured["staged_path"].exists()
    assert not captured["staged_path"].parent.exists()


def test_materialize_server_assets_rejects_ambiguous_or_ranged_inline_descriptors(tmp_path):
    with pytest.raises(ValueError, match="exactly one of 'path' or 'text'"):
        _materialize_server_assets(
            {"chat_template": {"path": "/tmp/a", "text": "x", "sha256": "0" * 64}},
            tmp_path,
        )
    with pytest.raises(ValueError, match="text must be a string"):
        _materialize_server_assets({"chat_template": {"text": 123}}, tmp_path)
    with pytest.raises(ValueError, match="cannot declare offset or nbytes"):
        _materialize_server_assets(
            {"chat_template": {"text": "x", "offset": 0, "nbytes": 1}},
            tmp_path,
        )


def test_materialize_server_assets_preserves_empty_and_absolute_paths_without_resolving(tmp_path):
    # Empty path must stay empty so Bootstrap::load rejects it rather than resolving to CWD.
    empty = _materialize_server_assets(
        {"tokenizer": {"path": "", "sha256": "0" * 64}},
        tmp_path,
    )
    assert empty["tokenizer"]["path"] == ""

    if os.name == "posix":
        # Already-absolute paths (including symlinks and /proc/self/fd/<fd> memfd paths) must be
        # preserved verbatim without dereferencing symlinks.
        target = tmp_path / "real_tokenizer.json"
        target.write_text("{}", encoding="utf-8")
        link = tmp_path / "link_tokenizer.json"
        link.symlink_to(target)
        proc_fd = "/proc/self/fd/99"
        resolved = _materialize_server_assets(
            {
                "tokenizer": {"path": str(link), "sha256": "1" * 64},
                "chat_template": {"path": proc_fd, "sha256": "2" * 64},
            },
            tmp_path,
        )
        assert resolved["tokenizer"]["path"] == str(link)
        assert resolved["chat_template"]["path"] == proc_fd


def test_start_server_records_live_ownership_before_tempdir_cleanup_error(monkeypatch, tmp_path):
    from ignition.preparation import model as model_module

    template_desc = verified_text_asset("{% mark %}{{ messages[0].content }}")
    model = _stub_model(
        monkeypatch,
        {
            "assets": {
                "tokenizer": {"path": str(tmp_path / "tokenizer.json"), "sha256": "0" * 64},
                "chat_template": template_desc,
            }
        },
    )

    created = []

    class FakeServer:
        def __init__(self, owner, manifest, config_json, **kwargs):
            self.closed = False
            self.drained = False
            created.append(self)

        def close(self):
            self.closed = True
            self.drained = True

    class FailingCleanupTempDir:
        def __init__(self, *args, **kwargs):
            self._dir = tmp_path / "staging"
            self._dir.mkdir(exist_ok=True)

        def __enter__(self):
            return str(self._dir)

        def __exit__(self, exc_type, exc, tb):
            raise OSError("cleanup failed")

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=FakeServer))
    monkeypatch.setattr(model_module, "TemporaryDirectory", FailingCleanupTempDir)

    with pytest.raises(OSError, match="cleanup failed"):
        model.start_server()

    assert len(created) == 1
    assert model.runtime is created[0]
    assert model._consumed is True

    model.close()
    assert created[0].closed is True
    assert model.closed is True


def test_prepared_model_serve_rank_and_start_executor_forward_contract_json(monkeypatch):
    contract = {"graphs": [{"graph": "decode", "outputs": [{"buffer": "audio_pcm"}]}]}
    seen = {}

    def fake_serve_rank(owner, manifest, socket_fd, rank, world, **kwargs):
        seen["serve_rank"] = (owner, manifest, socket_fd, rank, world, kwargs)

    class FakeExecutor:
        def __init__(self, owner, manifest, **kwargs):
            seen["executor"] = (owner, manifest, kwargs)

    monkeypatch.setitem(
        sys.modules,
        "flare_heliopause",
        SimpleNamespace(
            serve_tensor_parallel_rank=fake_serve_rank,
            GraphExecutor=FakeExecutor,
        ),
    )

    peer_model = _stub_model(monkeypatch, {"model_contract": contract})
    peer_model.serve_rank(SimpleNamespace(fileno=lambda: 7), rank=1, world=2)
    assert seen["serve_rank"][2:5] == (7, 1, 2)
    assert json.loads(seen["serve_rank"][5]["contract_json"]) == contract
    peer_model.close()

    exec_model = _stub_model(monkeypatch, {"model_contract": contract})
    exec_model.start_executor()
    assert json.loads(seen["executor"][2]["contract_json"]) == contract

    no_contract_model = _stub_model(monkeypatch, {})
    no_contract_model.serve_rank(SimpleNamespace(fileno=lambda: 9), rank=1, world=2)
    assert seen["serve_rank"][5] == {}
    no_contract_model.close()
