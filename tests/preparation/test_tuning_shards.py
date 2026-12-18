# SPDX-License-Identifier: Apache-2.0
"""Partial tensor-parallel tuning compares complete local components before distributing a race."""

from types import SimpleNamespace

import pytest
import torch
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import DetectedDevice, DeviceIdentity, Knob, MemoryRequirements, Plan, TuningContract

from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.tuning_shards import component_key, local_components, materialization_key


DEVICE = DetectedDevice(0, DeviceIdentity('nvidia', (12, 0), 188, 'RTX PRO 6000 Blackwell'))


def request(name, size, *, dependencies=(), memory=0, factory_value=0, shared=False, override=None,
            component_id='test.projection'):
    contract = TuningContract(component_id=component_id, query_schema_version=1, config_schema_version=1,
        query_fields=frozenset({'size'}), config_fields=frozenset({'width'}),
        encode_query=lambda q: {'size': q}, encode_config=lambda c: {'width': c}, decode_config=lambda d: d['width'],
        validate_query=lambda q, d: None, validate_config=lambda q, c, d: None, default_config=lambda q, d: 1,
        knobs=(Knob(name='width', values=(1, 2)),))
    plan = Plan(contract=contract, query=size, shared=shared, override=override,
        _compile_jobs=lambda c, d: (CompileJob.create('example:compile', size, c, factory_value if c == 2 else 0),),
        _memory_requirements=lambda c, d: MemoryRequirements(scratch=(
            ScratchBufferSpec(name='tiles', shape=(size + (memory if c == 2 else 0),), dtype=torch.uint8, device=torch.device('cuda', d.ordinal)),)),
        _materialize=lambda s, d: s.config)
    return plan.request(name=name, dependencies=dependencies, prepare_call=lambda s: None,
        benchmark_call=lambda s: None)


def test_local_components_keep_aliases_dependencies_and_collective_neighbors():
    from dataclasses import replace
    a, b, alias = request('input', 32), request('consume', 64, dependencies=('input',)), request('input-alias', 32)
    collective = replace(request('exchange', 128), collective=SimpleNamespace(ranks=(0,1)))
    downstream = request('after-exchange', 256, dependencies=('exchange',))
    groups = local_components((b, downstream, collective, alias, a))
    assert [[r.name for r in group] for group in groups] == [['consume', 'input', 'input-alias']]
    assert component_key(groups[0]) == component_key(local_components((a, alias, b))[0])
    unequal_input = request('input', 48)
    assert component_key(groups[0]) != component_key(local_components((unequal_input, b))[0])
    with pytest.raises(ValueError, match='missing'):
        local_components((request('broken', 32, dependencies=('missing',)),))


def test_component_keys_include_pins_and_every_candidate_binding():
    def key(**kwargs):
        return component_key([request('projection', 32, **kwargs)])
    assert key(override=2) != key()
    assert key(shared=True) != key()
    session=SimpleNamespace(device=DEVICE)
    fingerprint=lambda **kwargs: materialization_key(session, [request('projection',32,**kwargs)])
    assert fingerprint(memory=4) != fingerprint()
    assert fingerprint(factory_value=8) != fingerprint()
    shared=''.join(['repeated', ' factory argument'])
    assert fingerprint(factory_value=(shared,shared)) == fingerprint(factory_value=(shared,(' '+shared)[1:]))


def test_metadata_failure_is_reported_from_the_failing_rank(monkeypatch):
    coordinator=object.__new__(CollectivePreparation)
    coordinator.group,coordinator.ranks=object(),(2,5)
    def gather(output,local,*,group):
        assert group is coordinator.group
        output[:] = [('ok',None),local]
    monkeypatch.setattr(torch.distributed,'all_gather_object',gather)
    def fail():
        raise ValueError('invalid dependency')
    with pytest.raises(RuntimeError,match='5.*ValueError: invalid dependency') as error:
        coordinator.gather_tuning_metadata(fail)
    assert isinstance(error.value.__cause__,ValueError)


def _gloo_mixed_batch_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        shard_history = []
        prepared_calls = []

        class _FakeSession:
            _coordinator = coordinator
            device = DEVICE
            autotune = True

            def configure_tuning_shard(self, shard_rank, shard_ranks):
                shard_history.append((shard_rank, tuple(shard_ranks)))

            def _prepare_job(self, reqs, *, progress, autotune):
                names = tuple(r.name for r in reqs)
                prepared_calls.append(("local", names))
                closed = []
                return SimpleNamespace(names=names, closed=closed, close=lambda: closed.append(True))

        session = _FakeSession()
        orig_prepare = coordinator.prepare

        def fake_prepare(sess, reqs, *, progress, autotune):
            names = tuple(r.name for r in reqs)
            prepared_calls.append(("sharded", names))
            return SimpleNamespace(names=names, close=lambda: None)

        coordinator.prepare = fake_prepare
        try:
            common = request("shared_proj", 32)
            reqs = (common, request("rank0_only", 64)) if rank == 0 else (common,)
            batches = RecordedPreparationSession._mixed_tuning_batches(session, reqs)
            assert [(tuple(r.name for r in b), mode) for b, mode in batches] == [
                (("shared_proj",), "sharded"),
                ((("rank0_only",) if rank == 0 else ()), "independent"),
            ]
            results = [RecordedPreparationSession._prepare_mixed_batch(session, b, mode, None)
                       for b, mode in batches]
            assert shard_history == [(rank, (0, 1)), (0, (0,))]
            assert results[0].names == ("shared_proj",)
            assert (results[1].names == ("rank0_only",)) if rank == 0 else (results[1] is None)

            # Failure on rank 0 during an independent remainder propagates to rank 1 and closes peer result.
            def fail_on_rank1(reqs_inner, *, progress, autotune):
                if rank == 1:
                    raise ValueError("remainder boom")
                closed = []
                res = SimpleNamespace(names=tuple(r.name for r in reqs_inner), closed=closed,
                                      close=lambda: closed.append(True))
                prepared_calls.append(("cleanup_target", res))
                return res

            session._prepare_job = fail_on_rank1
            with pytest.raises(RuntimeError, match="1.*ValueError: remainder boom"):
                RecordedPreparationSession._prepare_mixed_batch(
                    session, (request("fail_rem", 16),), "independent", None)
            if rank == 0:
                target = next(v for tag, v in prepared_calls if tag == "cleanup_target")
                assert target.closed == [True]
        finally:
            coordinator.prepare = orig_prepare
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_mixed_tuning_batches_shard_common_components_and_run_remainders_over_gloo(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "gloo_store"
    procs = [ctx.Process(target=_gloo_mixed_batch_worker, args=(rank, str(store), queue)) for rank in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    assert results == {0: "ok", 1: "ok"}


def test_sharded_multihost_tune_shares_cache_and_reconciles_divergent_selections(monkeypatch):
    from contextlib import nullcontext
    import torch.distributed as dist
    from ignition.preparation.tuning import RecordedPreparationSession

    req = request("decode1.layer0.moe.experts", 32)
    object.__setattr__(
        req.plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1)),
    )
    events = []
    shard_calls = []

    class _FakeCoordinator:
        ranks = (0, 1)
        local_ranks = 1
        spans_hosts = True
        group = object()

        def same_on_every_rank(self, value):
            return True

        def share_selections(self, cache):
            events.append(("share_selections", cache))

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("prepare", bool(selected_configs), shard_calls[-1] if shard_calls else None))
            if selected_configs:
                for plan, config in selected_configs.items():
                    object.__setattr__(
                        plan,
                        "_prepared",
                        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=config)),
                    )
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def reconcile_selections(self, requests):
            events.append(("reconcile_selections", len(requests)))
            return {req.plan: 2}, True

        def agree_selections(self, selections):
            events.append(("agree_selections", [item["config"] for item in selections]))

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="GB10", is_integrated=False, major=12, minor=1),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {req.name: req}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = _FakeCoordinator()
    session.device = DEVICE
    session.selection_cache = lambda: "rank-cache"
    session.configure_tuning_shard = lambda rank, ranks: shard_calls.append((rank, tuple(ranks)))
    session._reserve_scratch = lambda reqs: {}
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()

    assert ("share_selections", "rank-cache") in events
    assert ("reconcile_selections", 1) in events
    assert ("prepare", True, (0, (0,))) in events
    assert ("agree_selections", [{"width": 2}]) in events
    assert shard_calls == [(1, (0, 1)), (0, (0,)), (1, (0, 1))]


def _gloo_reconcile_divergent_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Same request name, divergent portable declaration across ranks (size=32 vs size=48)
        # and different selected configs (1 on rank 0, 2 on rank 1).
        divergent = request("decode1.layer10.moe.experts", 32 if rank == 0 else 48)
        object.__setattr__(
            divergent.plan,
            "_prepared",
            SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1 if rank == 0 else 2)),
        )
        # Different request name across ranks, matching portable declaration (size=64).
        aliased = request(f"rank{rank}.shared_decl", 64)
        object.__setattr__(
            aliased.plan,
            "_prepared",
            SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1 if rank == 0 else 2)),
        )
        configs, changed = coordinator.reconcile_selections((divergent, aliased))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            assert configs == {divergent.plan: 1, aliased.plan: 1}
            for plan, cfg in configs.items():
                object.__setattr__(
                    plan,
                    "_prepared",
                    SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=cfg)),
                )
        # Once ranks agree on configs (even with divergent declarations), reconcile_selections is a no-op.
        configs_after, changed_after = coordinator.reconcile_selections((divergent, aliased))
        assert changed_after is False
        assert configs_after == {}
        # After adopting rank zero's config, agree_selections passes for the divergent request name.
        coordinator.agree_selections([
            {"name": divergent.name, "component": divergent.plan.component_id,
             "config": divergent.plan.contract.config_payload(divergent.plan.selection.config).to_dict()}
        ])
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_matches_divergent_declarations_by_request_name(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "gloo_reconcile_store"
    procs = [ctx.Process(target=_gloo_reconcile_divergent_worker, args=(rank, str(store), queue))
             for rank in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    assert results == {0: "ok", 1: "ok"}


def _set_plan_config(plan, config):
    object.__setattr__(
        plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=config)),
    )


def _selection_entries(requests):
    return [
        {
            "name": req.name,
            "component": req.plan.component_id,
            "config": req.plan.contract.config_payload(req.plan.selection.config).to_dict(),
        }
        for req in requests
    ]


def _run_gloo_workers(worker, world_size, tmp_path, store_name):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / store_name
    procs = [ctx.Process(target=worker, args=(rank, str(store), queue)) for rank in range(world_size)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
    assert [proc.exitcode for proc in procs] == [0] * world_size
    results = dict(queue.get(timeout=5) for _ in range(world_size))
    assert results == dict.fromkeys(range(world_size), "ok")


def _gloo_reconcile_rotated_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Rotated per-rank declarations: the same request name maps to different portable
        # declarations across ranks, while both declarations are shared across the world.
        req_a = request("prefill.stage_a", 32 if rank == 0 else 64)
        req_b = request("prefill.stage_b", 64 if rank == 0 else 32)
        _set_plan_config(req_a.plan, 1 if rank == 0 else 9)
        _set_plan_config(req_b.plan, 2 if rank == 0 else 8)
        configs, changed = coordinator.reconcile_selections((req_a, req_b))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            # Rank 1's req_a (decl=64) adopts rank 0's decl=64 config (2),
            # and rank 1's req_b (decl=32) adopts rank 0's decl=32 config (1).
            assert configs == {req_a.plan: 2, req_b.plan: 1}
        # Before adopting the reconciled configs, agree_selections rejects intra-cohort
        # disagreement (rank 0 decl=64 has config 2 while rank 1 decl=64 has config 9).
        try:
            coordinator.agree_selections(_selection_entries((req_a, req_b)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreement within a rotated decl_key cohort")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        configs_after, changed_after = coordinator.reconcile_selections((req_a, req_b))
        assert changed_after is False
        assert configs_after == {}
        # Once each decl_key cohort matches, agree_selections passes.
        coordinator.agree_selections(_selection_entries((req_a, req_b)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_reconciles_rotated_declarations_by_decl_key(tmp_path):
    _run_gloo_workers(_gloo_reconcile_rotated_worker, 2, tmp_path, "gloo_reconcile_rotated_store")


def _gloo_reconcile_partially_shared_divergent_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: layer0.proj places decl size=32 into global common_decl, while layer10.proj
        # carries divergent declarations (32 vs rank-unique 48). layer10.proj must still
        # reconcile by request name to rank 0's config without raising ValueError.
        layer0 = request("layer0.proj", 32)
        layer10 = request("layer10.proj", 32 if rank == 0 else 48)
        _set_plan_config(layer0.plan, 1)
        _set_plan_config(layer10.plan, 1 if rank == 0 else 2)
        configs, changed = coordinator.reconcile_selections((layer0, layer10))
        assert changed is True
        assert configs == ({} if rank == 0 else {layer10.plan: 1})
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((layer0, layer10)) == ({}, False)
        coordinator.agree_selections(_selection_entries((layer0, layer10)))

        # Case 2: stage_a has (32 vs rank-unique 48) while rank 1 also carries stage_b(32).
        # stage_a reconciles by request name to rank 0's config; stage_b reconciles by decl=32.
        stage_a = request("stage_a", 32 if rank == 0 else 48)
        _set_plan_config(stage_a.plan, 1 if rank == 0 else 2)
        reqs = (stage_a,)
        if rank == 1:
            stage_b = request("stage_b", 32)
            _set_plan_config(stage_b.plan, 2)
            reqs = (stage_a, stage_b)
        configs2, changed2 = coordinator.reconcile_selections(reqs)
        assert changed2 is True
        if rank == 0:
            assert configs2 == {}
        else:
            assert configs2 == {stage_a.plan: 1, stage_b.plan: 1}
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_preserves_name_key_reconciliation_for_partially_shared_decls(tmp_path):
    _run_gloo_workers(
        _gloo_reconcile_partially_shared_divergent_worker,
        2,
        tmp_path,
        "gloo_reconcile_partially_shared_store",
    )


def _gloo_reconcile_three_rank_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: 3-rank layer-rotated (3, 3, 2) pattern across layer % 3 (matching unpadded
        # TP=3 attention group partitions: two 24-head ranks at size=3072, one 16-head rank
        # at size=2048 per layer). Every declaration appears on all 3 ranks across layers.
        l0 = request("layer0.attn", 2048 if rank == 2 else 3072)
        l1 = request("layer1.attn", 2048 if rank == 1 else 3072)
        l2 = request("layer2.attn", 2048 if rank == 0 else 3072)
        _set_plan_config(l0.plan, 1 if rank == 0 else (9 if rank == 1 else 7))
        _set_plan_config(l1.plan, 1 if rank == 0 else (8 if rank == 1 else 9))
        _set_plan_config(l2.plan, 2 if rank == 0 else 6)
        configs, changed = coordinator.reconcile_selections((l0, l1, l2))
        assert changed is True
        if rank == 0:
            assert configs == {}
        elif rank == 1:
            assert configs == {l0.plan: 1, l1.plan: 2, l2.plan: 1}
        else:
            assert configs == {l0.plan: 2, l1.plan: 1, l2.plan: 1}
        try:
            coordinator.agree_selections(_selection_entries((l0, l1, l2)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreement across 3-rank rotated cohorts")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((l0, l1, l2)) == ({}, False)
        coordinator.agree_selections(_selection_entries((l0, l1, l2)))

        # Case 2: 3-rank asymmetric uneven tail without rotation: ranks 0 and 1 carry size=32
        # while rank 2 carries rank-unique size=99. Preserves request-name reconciliation so
        # every rank adopts rank 0's config cleanly without leaving rank 2 unreconciled.
        tail = request("tail.stage", 32 if rank < 2 else 99)
        _set_plan_config(tail.plan, rank + 1)
        tail_configs, tail_changed = coordinator.reconcile_selections((tail,))
        assert tail_changed is True
        assert tail_configs == ({} if rank == 0 else {tail.plan: 1})
        for plan, cfg in tail_configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((tail,)) == ({}, False)
        coordinator.agree_selections(_selection_entries((tail,)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_handles_three_rank_rotated_and_asymmetric_catalogs(tmp_path):
    _run_gloo_workers(_gloo_reconcile_three_rank_worker, 3, tmp_path, "gloo_reconcile_three_rank_store")


def _gloo_agree_unequal_rotated_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: ranks 0 and 1 share rotated stage_a/stage_b while rank 2 omits both.
        # agree_selections must accept converged cohorts without falsely falling back.
        if rank < 2:
            req_a = request("stage_a", 32 if rank == 0 else 64)
            req_b = request("stage_b", 64 if rank == 0 else 32)
            _set_plan_config(req_a.plan, 1 if rank == 0 else 2)
            _set_plan_config(req_b.plan, 2 if rank == 0 else 1)
            reqs = (req_a, req_b)
        else:
            other = request("other", 99)
            _set_plan_config(other.plan, 3)
            reqs = (other,)
        assert coordinator.reconcile_selections(reqs) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs))

        # Case 2: rank 0 omits the rotated requests while ranks 1 and 2 disagree on both
        # cohorts. agree_selections must flag the mismatch on ranks 1 and 2 instead of
        # silently skipping because rank 0 lacks stage_a/stage_b.
        if rank == 0:
            other2 = request("other", 99)
            _set_plan_config(other2.plan, 3)
            reqs2 = (other2,)
        else:
            req_a2 = request("stage_a", 32 if rank == 1 else 64)
            req_b2 = request("stage_b", 64 if rank == 1 else 32)
            _set_plan_config(req_a2.plan, 1 if rank == 1 else 99)
            _set_plan_config(req_b2.plan, 2 if rank == 1 else 88)
            reqs2 = (req_a2, req_b2)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        if rank == 0:
            coordinator.agree_selections(_selection_entries(reqs2))
        else:
            try:
                coordinator.agree_selections(_selection_entries(reqs2))
            except RuntimeError as exc:
                assert "kernel selections differ across matching rank cohorts" in str(exc)
            else:
                raise AssertionError("agree_selections must not skip rotated cohorts when rank 0 omits them")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs2))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_agree_selections_handles_unequal_catalogs_with_rotated_cohorts(tmp_path):
    _run_gloo_workers(_gloo_agree_unequal_rotated_worker, 3, tmp_path, "gloo_agree_unequal_rotated_store")


def _gloo_agree_cohort_peers_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: non-divergent requests (layer0, layer1) supply common_decl entries for a
        # single divergent request (shared_slot). Before adopting reconciled configs,
        # agree_selections must compare shared_slot against layer0/layer1 and reject.
        layer0 = request("layer0", 32)
        layer1 = request("layer1", 64)
        shared_slot = request("shared_slot", 32 if rank == 0 else 64)
        _set_plan_config(layer0.plan, 1)
        _set_plan_config(layer1.plan, 2)
        _set_plan_config(shared_slot.plan, 10 if rank == 0 else 20)
        reqs1 = (layer0, layer1, shared_slot)
        configs1, changed1 = coordinator.reconcile_selections(reqs1)
        assert changed1 is True
        assert configs1 == ({shared_slot.plan: 1} if rank == 0 else {shared_slot.plan: 2})
        try:
            coordinator.agree_selections(_selection_entries(reqs1))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must validate shared_slot against non-divergent cohort peers")
        for plan, cfg in configs1.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs1) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs1))

        # Case 2: rank-unique peer request names (rank0_only, rank1_only) supply common_decl
        # entries for divergent stage_a. agree_selections must catch disagreement across the
        # cross-name cohort before adoption and pass after adoption.
        stage_a = request("stage_a", 32 if rank == 0 else 64)
        peer_only = request(f"rank{rank}_only", 64 if rank == 0 else 32)
        _set_plan_config(stage_a.plan, 1 if rank == 0 else 9)
        _set_plan_config(peer_only.plan, 2 if rank == 0 else 8)
        reqs2 = (stage_a, peer_only)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        assert configs2 == ({} if rank == 0 else {stage_a.plan: 2, peer_only.plan: 1})
        try:
            coordinator.agree_selections(_selection_entries(reqs2))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must validate stage_a against rank-unique cohort peers")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs2))

        # Case 3: an unrelated non-divergent common_name request that intentionally kept a
        # different chosen_name config than chosen_decl must not trigger a false cohort failure.
        rot_a = request("rot_a", 32 if rank == 0 else 64)
        rot_b = request("rot_b", 64 if rank == 0 else 32)
        pinned = request("pinned", 32)
        _set_plan_config(rot_a.plan, 10 if rank == 0 else 20)
        _set_plan_config(rot_b.plan, 20 if rank == 0 else 10)
        _set_plan_config(pinned.plan, 1)
        reqs3 = (rot_a, rot_b, pinned)
        assert coordinator.reconcile_selections(reqs3) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs3))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_agree_selections_validates_non_divergent_and_rank_unique_cohort_peers(tmp_path):
    _run_gloo_workers(_gloo_agree_cohort_peers_worker, 2, tmp_path, "gloo_agree_cohort_peers_store")


def _gloo_reconcile_composite_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from b12x.preparation import CompositePlan

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)

        def make_composite(name, base_size, cfg1, cfg4):
            child1 = request(f"{name}.v1", base_size, component_id="test.composite.child_a").plan
            child4 = request(f"{name}.v4", base_size + 4, component_id="test.composite.child_b").plan
            _set_plan_config(child1, cfg1)
            _set_plan_config(child4, cfg4)
            plan = CompositePlan(
                component_id="test.composite.parent",
                capacity_metadata={"bucket": base_size},
                variants={1: child1, 4: child4},
                _assemble=lambda items, device: items,
            )
            return plan.request(
                name=name,
                prepare_calls={1: lambda s: None, 4: lambda s: None},
            )

        def composite_entries(reqs):
            return [
                {
                    "name": req.name,
                    "component": req.plan.component_id,
                    "config": {
                        str(count): child.contract.config_payload(child.selection.config).to_dict()
                        for count, child in req.plan.variants.items()
                    },
                }
                for req in reqs
            ]

        comp_a = make_composite(
            "prefill.comp_a",
            32 if rank == 0 else 64,
            1 if rank == 0 else 9,
            2 if rank == 0 else 8,
        )
        comp_b = make_composite(
            "prefill.comp_b",
            64 if rank == 0 else 32,
            3 if rank == 0 else 7,
            4 if rank == 0 else 6,
        )
        configs, changed = coordinator.reconcile_selections((comp_a, comp_b))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            assert configs == {
                comp_a.plan.variants[1]: 3,
                comp_a.plan.variants[4]: 4,
                comp_b.plan.variants[1]: 1,
                comp_b.plan.variants[4]: 2,
            }
        try:
            coordinator.agree_selections(composite_entries((comp_a, comp_b)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed rotated composite cohorts")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((comp_a, comp_b)) == ({}, False)
        coordinator.agree_selections(composite_entries((comp_a, comp_b)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_keys_composite_cohorts_by_parent_component_id(tmp_path):
    _run_gloo_workers(_gloo_reconcile_composite_worker, 2, tmp_path, "gloo_reconcile_composite_store")


def _gloo_reconcile_asymmetric_composite_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from b12x.preparation import CompositePlan

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)

        def make_composite(name, spec, cfgs):
            variants = {}
            for idx, (count, size, child_comp) in enumerate(spec):
                child = request(f"{name}.v{count}", size, component_id=child_comp).plan
                _set_plan_config(child, cfgs[idx])
                variants[count] = child
            plan = CompositePlan(
                component_id="test.composite.parent",
                capacity_metadata={"spec": spec},
                variants=variants,
                _assemble=lambda items, device: items,
            )
            return plan.request(
                name=name,
                prepare_calls={count: (lambda s: None) for count in variants},
            )

        def composite_entries(reqs):
            return [
                {
                    "name": req.name,
                    "component": req.plan.component_id,
                    "config": {
                        str(count): child.contract.config_payload(child.selection.config).to_dict()
                        for count, child in req.plan.variants.items()
                    },
                }
                for req in reqs
            ]

        # Case 1: 3-rank rotated CompositePlans with asymmetric variant keys ({1, 4} vs {1})
        # and an earlier C1 request on rank 0 setting a different config (77) for majority-only
        # variant 4. Both comp_a and comp_b must classify as rotated and reconcile variant 4 to
        # chosen_decl (77) rather than chosen_name (10).
        c1_spec = ((1, 32, "test.child_a"), (4, 36, "test.child_b"))
        c2_spec = ((1, 64, "test.child_a"),)
        reqs1 = []
        if rank == 0:
            comp_0 = make_composite("prefill.comp_0", c1_spec, (1, 77))
            reqs1.append(comp_0)
        if rank < 2:
            comp_a = make_composite("prefill.comp_a", c1_spec, (1, 10))
            comp_b = make_composite("prefill.comp_b", c2_spec, (2,))
        else:
            comp_a = make_composite("prefill.comp_a", c2_spec, (9,))
            comp_b = make_composite("prefill.comp_b", c1_spec, (8, 10))
        reqs1.extend((comp_a, comp_b))

        configs1, changed1 = coordinator.reconcile_selections(tuple(reqs1))
        assert changed1 is True
        if rank < 2:
            assert configs1 == {comp_a.plan.variants[4]: 77}
        else:
            assert configs1 == {
                comp_a.plan.variants[1]: 2,
                comp_b.plan.variants[1]: 1,
                comp_b.plan.variants[4]: 77,
            }
        try:
            coordinator.agree_selections(composite_entries(reqs1))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed 3-rank asymmetric composite cohorts")
        for plan, cfg in configs1.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(tuple(reqs1)) == ({}, False)
        coordinator.agree_selections(composite_entries(reqs1))

        # Case 2: 3-rank rotated CompositePlans keeping the same variant key {1} with distinct
        # child component_ids ("test.child_a" vs "test.child_b"). Both comp_a and comp_b must
        # enter divergent_shared_requests and pass agree_selections once each cohort converges.
        d1_spec = ((1, 32, "test.child_a"),)
        d2_spec = ((1, 64, "test.child_b"),)
        if rank < 2:
            same_key_a = make_composite("prefill.same_key_a", d1_spec, (1 if rank == 0 else 5,))
            same_key_b = make_composite("prefill.same_key_b", d2_spec, (2 if rank == 0 else 6,))
        else:
            same_key_a = make_composite("prefill.same_key_a", d2_spec, (7,))
            same_key_b = make_composite("prefill.same_key_b", d1_spec, (8,))
        reqs2 = (same_key_a, same_key_b)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        if rank == 0:
            assert configs2 == {}
        elif rank == 1:
            assert configs2 == {
                same_key_a.plan.variants[1]: 1,
                same_key_b.plan.variants[1]: 2,
            }
        else:
            assert configs2 == {
                same_key_a.plan.variants[1]: 2,
                same_key_b.plan.variants[1]: 1,
            }
        try:
            coordinator.agree_selections(composite_entries(reqs2))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed distinct-child composite cohorts")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(composite_entries(reqs2))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_handles_three_rank_asymmetric_rotated_composites(tmp_path):
    _run_gloo_workers(
        _gloo_reconcile_asymmetric_composite_worker,
        3,
        tmp_path,
        "gloo_reconcile_asymmetric_composite_store",
    )


def _gloo_reconcile_cross_component_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # First reconcile rotated declarations for component "test.projection".
        req_a = request("prefill.stage_a", 32 if rank == 0 else 64)
        req_b = request("prefill.stage_b", 64 if rank == 0 else 32)
        _set_plan_config(req_a.plan, 1 if rank == 0 else 2)
        _set_plan_config(req_b.plan, 2 if rank == 0 else 1)
        _, changed = coordinator.reconcile_selections((req_a, req_b))
        assert changed is False
        # Passing the same request name with a DIFFERENT component must NOT inherit the rotated
        # cohort exemption and must still reject differing configs across ranks.
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a", "component": "other.component",
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("divergent cohorts must be keyed by (name, component)")
        # When only one rank reports a different component for the rotated request name,
        # both ranks must reject symmetrically rather than only one rank taking the cohort path.
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a",
                 "component": req_a.plan.component_id if rank == 0 else "other.component",
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("asymmetric component mismatch must fail on every rank")
        # Calling reconcile_selections again with non-rotated identical declarations must reset
        # prior cohort state so differing configs on the original component are rejected.
        same = request("prefill.stage_a", 32)
        _set_plan_config(same.plan, 1)
        _, changed_same = coordinator.reconcile_selections((same,))
        assert changed_same is False
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a", "component": same.plan.component_id,
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("reconcile_selections must reset prior _divergent_decl_cohorts")
        # If reconcile_selections raises due to conflicting targets on one aliased Plan object,
        # the coordinator must keep its reset empty cohort state rather than publishing partial cohorts.
        if rank == 0:
            r_x = request("conflict.x", 32)
            r_y = request("conflict.y", 32)
            _set_plan_config(r_x.plan, 1)
            _set_plan_config(r_y.plan, 2)
            conflict_reqs = (r_x, r_y)
        else:
            shared_plan = request("conflict.x", 32).plan
            _set_plan_config(shared_plan, 9)
            r_x = shared_plan.request(name="conflict.x", prepare_call=lambda s: None, benchmark_call=lambda s: None)
            r_y = shared_plan.request(name="conflict.y", prepare_call=lambda s: None, benchmark_call=lambda s: None)
            conflict_reqs = (r_x, r_y)
        rot_x = request("conflict.rot_a", 48 if rank == 0 else 64)
        rot_y = request("conflict.rot_b", 64 if rank == 0 else 48)
        _set_plan_config(rot_x.plan, 1 if rank == 0 else 2)
        _set_plan_config(rot_y.plan, 2 if rank == 0 else 1)
        if rank == 0:
            coordinator.reconcile_selections((*conflict_reqs, rot_x, rot_y))
        else:
            try:
                coordinator.reconcile_selections((*conflict_reqs, rot_x, rot_y))
            except ValueError as exc:
                assert "conflicting rank-shared configurations" in str(exc)
            else:
                raise AssertionError("aliased plan with conflicting rank-shared configs must raise ValueError")
            assert coordinator._divergent_decl_cohorts == {}
            assert coordinator._decl_key_members == {}
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_keys_divergent_cohorts_by_name_and_component(tmp_path):
    _run_gloo_workers(_gloo_reconcile_cross_component_worker, 2, tmp_path, "gloo_reconcile_cross_comp_store")
