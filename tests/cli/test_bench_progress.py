# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-case progress lines that `ignition bench` prints while seeds complete."""

from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from ignition.bench import runner
from ignition.cli import bench
from ignition.preparation import core_storage, tuning_replicas
from ignition.preparation.selection import BenchmarkSelection


class _Prepared:
    def __init__(self):
        tokenizer = Tokenizer(WordLevel({"a": 0}, unk_token="a")).to_str()
        self.memory_report = {"rank": 0, "tuning": {"selections": {}}}
        self.server_config = {"assets": {"tokenizer": {"text": tokenizer}}}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _HostOnlyStorage:
    host_regions = ()

    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _replay_every_seed(prepared, tokenizer, *, scenarios, warmup, repetitions, seeds, progress):
    """Report results after each seed as `run_benchmark` does, without replaying graphs."""
    cases = tuple(scenarios)
    measurements = [[] for _ in cases]
    for index in range(len(cases)):
        for seed in seeds:
            measurements[index].append({"seed": seed, "times_ms": [1.0 + index] * repetitions})
            progress(runner.measurement_result(cases, measurements, warmup=warmup, repetitions=repetitions,
                                               seeds=seeds, status="running"))
    return runner.measurement_result(cases, measurements, warmup=warmup, repetitions=repetitions,
                                     seeds=seeds, status="complete")


@pytest.mark.parametrize(("batches", "prefixes"), [((1, 2, 4), ()), ((1,), (1, 4, 6, 8))])
def test_progress_names_every_measured_round_shape(monkeypatch, tmp_path, capsys, batches, prefixes):
    import torch

    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(core_storage, "CoreStorage", _HostOnlyStorage)
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *_args, **_kwargs: _Prepared())
    monkeypatch.setattr(runner, "run_benchmark", _replay_every_seed)

    contexts = (512, 2048)
    seeds = (0, 1)
    settings = bench.Settings(batches=batches, contexts=contexts, width=8, warmup=1, repetitions=2,
                              seeds=seeds, verification_prefixes=prefixes)
    selection = BenchmarkSelection(batches=batches, contexts=contexts, width=8, verification_prefixes=prefixes)
    plan = SimpleNamespace(
        gpus=(SimpleNamespace(name="GPU", uuid="GPU-0", capability=(12, 0), total_bytes=1),),
        world_size=1, concurrency=max(batches), prefill_chunk=4096, parameter_context=None,
        parameters=SimpleNamespace(to_dict=lambda _context: {}), benchmark_selection=selection)
    model = SimpleNamespace(
        model_id="fixture", snapshot=lambda _hub: tmp_path,
        checkpoint=SimpleNamespace(repository="example/fixture", revision="main"),
        recipe=SimpleNamespace(prepare=None))
    configuration = SimpleNamespace(directory=lambda _name: tmp_path)

    result = bench._measure(model, plan, configuration, settings, progress=None, compile_forwards=False)

    measured = [line for line in capsys.readouterr().err.splitlines() if line.startswith("Measured ")]
    final = measured[-1].removeprefix("Measured ").split(", ")
    labels = [entry.rpartition(": ")[0] for entry in final]
    assert len(result["cases"]) == len(selection.speculative_round_shapes) * len(contexts)
    assert len(labels) == len(result["cases"])
    assert len(set(labels)) == len(labels), labels
    assert all(entry.endswith(f": {len(seeds)}/{len(seeds)} seeds") for entry in final)
