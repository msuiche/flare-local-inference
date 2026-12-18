#!/usr/bin/env python3
"""Check bounded Helios ownership, accounting, and rank protocols against Rust."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading


MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent.parent
PRINT_LOCK = threading.Lock()
TEST = "scheduler::lifecycle_tests::"
RANK_TEST = "execution::threaded::protocol_tests::rank_coordinator_matches_model"
DISPATCH_RING_TEST = "execution::threaded::tests::dispatch_ring_matches_model_edges"
DISPATCH_RING_SUITE = "execution::threaded::tests::"
CHECKS = [("Lifecycle", TEST, "LIFECYCLE_EDGE ", 18),
          ("RankProtocol", RANK_TEST, "RANK_EDGE ", 15),
          ("DispatchRing", DISPATCH_RING_TEST, "DISPATCH_RING_EDGE ", 24),
          ("OffloadTransfer", "offload::transfer::lifecycle_tests::offload_transfers_match_model",
           "OFFLOAD_EDGE ", 16),
          ("CacheOwnership", "cache::lifecycle_tests::bounded_cache_ownership_matches_tla",
           "CACHE_OWNERSHIP_EDGE ", 29),
          ("Speculation", "scheduler::speculative_lifecycle_tests::scheduler_matches_speculative_accounting_model",
           "SPECULATION_EDGE ", 6),
          ("ResponseLifecycle", "server::runtime::phase_tests::response_lifecycle_tests::native_responses_match_lifecycle_model",
           "RESPONSE_EDGE ", 28),
          ("CheckpointReservation", "scheduler::checkpoint_lifecycle_tests::",
           "CHECKPOINT_RESERVATION_EDGE ", 16),
          ("AsyncTransfer", "async_transfer::lifecycle_tests::async_transfer_scheduler_matches_lifecycle_model",
           "ASYNC_TRANSFER_EDGE ", 23),
          ("CopyEngineGate", "offload::copy_gate::tests::copy_engine_gate_matches_model",
           "COPY_ENGINE_GATE_EDGE ", 14),
          ("KvMigration", "scheduler::kv_migration_lifecycle_tests::kv_migration_matches_model",
           "KV_MIGRATION_EDGE ", 11),
          ("ReclaimedPageMasking",
           "scheduler::reclaimed_masking_lifecycle_tests::reclaimed_page_masking_matches_model",
           "RECLAIMED_PAGE_MASKING_EDGE ", 10),
          ("DiffusionLifecycle",
           "scheduler::diffusion::lifecycle_tests::diffusion_scheduler_matches_lifecycle_model",
           "DIFFUSION_LIFECYCLE_EDGE ", 37),
          ("GrammarDelivery",
           "grammar_delivery::lifecycle_tests::grammar_delivery_matches_tla_model",
           "GRAMMAR_DELIVERY_EDGE ", 20)]
MODELS = [check[0] for check in CHECKS] + ["RankDispatch"]

OBSERVED_BRIDGES = {
    "DiffusionLifecycle": (
        "Mask(members) == (IF 0 \\in members THEN 1 ELSE 0)\n"
        "               + (IF 1 \\in members THEN 2 ELSE 0)\n"
        "QField(st, i, f) == IF i <= Len(st.queue) THEN st.queue[i][f] ELSE 0\n"
        "QMask(st, i) == IF i <= Len(st.queue) THEN Mask(st.queue[i].members) ELSE 0\n"
        "QStep(st, i, s) == IF i <= Len(st.queue) /\\ s \\in st.queue[i].members\n"
        "                   THEN st.queue[i].stepIndex[s] ELSE 0\n"
        "QGpuDone(st, i) == IF i <= Len(st.queue) /\\ st.queue[i].gpuDone THEN 1 ELSE 0\n"
        "Projection(st) == <<st.submitted, st.completed,\n"
        "                    st.phase[0], st.phase[1],\n"
        "                    st.generation[0], st.generation[1],\n"
        "                    st.lastUse[0], st.lastUse[1],\n"
        "                    st.stage[0], st.stage[1],\n"
        "                    st.completedSteps[0], st.completedSteps[1],\n"
        "                    st.scheduledSteps[0], st.scheduledSteps[1],\n"
        "                    st.totalSteps[0], st.totalSteps[1],\n"
        "                    st.frameOwner[0], st.frameOwner[1],\n"
        "                    st.rgbBufOwner, st.rgbBufFence, st.rgbBufGen,\n"
        "                    QField(st, 1, \"fence\"), QField(st, 1, \"kind\"), QMask(st, 1),\n"
        "                    QField(st, 1, \"barrier\"), QField(st, 1, \"frame\"),\n"
        "                    QStep(st, 1, 0), QStep(st, 1, 1), QGpuDone(st, 1),\n"
        "                    QField(st, 2, \"fence\"), QField(st, 2, \"kind\"), QMask(st, 2),\n"
        "                    QField(st, 2, \"barrier\"), QField(st, 2, \"frame\"),\n"
        "                    QStep(st, 2, 0), QStep(st, 2, 1), QGpuDone(st, 2)>>\n"
        "Decode(v) ==\n"
        "    LET gen == [s \\in Slots |-> v[5 + s]]\n"
        "        entry(base) ==\n"
        "            LET m == Members(v[base + 2])\n"
        "            IN [fence |-> v[base],\n"
        "                kind |-> v[base + 1],\n"
        "                members |-> m,\n"
        "                generation |-> [s \\in m |-> gen[s]],\n"
        "                barrier |-> v[base + 3],\n"
        "                frame |-> v[base + 4],\n"
        "                stepIndex |-> [s \\in m |-> IF s = 0 THEN v[base + 5] ELSE v[base + 6]],\n"
        "                gpuDone |-> (v[base + 7] = 1)]\n"
        "    IN [submitted |-> v[1], completed |-> v[2],\n"
        "        phase |-> [s \\in Slots |-> v[3 + s]],\n"
        "        generation |-> gen,\n"
        "        lastUse |-> [s \\in Slots |-> v[7 + s]],\n"
        "        stage |-> [s \\in Slots |-> v[9 + s]],\n"
        "        completedSteps |-> [s \\in Slots |-> v[11 + s]],\n"
        "        scheduledSteps |-> [s \\in Slots |-> v[13 + s]],\n"
        "        totalSteps |-> [s \\in Slots |-> v[15 + s]],\n"
        "        frameOwner |-> [p \\in FrameParities |-> v[17 + p]],\n"
        "        rgbBufOwner |-> v[19],\n"
        "        rgbBufFence |-> v[20],\n"
        "        rgbBufGen |-> v[21],\n"
        "        queue |-> IF v[22] = 0 THEN <<>>\n"
        "                  ELSE IF v[30] = 0 THEN <<entry(22)>>\n"
        "                  ELSE <<entry(22), entry(30)>>]\n"
        "ObservedSafe(st) ==\n"
        "    /\\ WellTyped(st)\n"
        "    /\\ OrderedCompletionsAt(st)\n"
        "    /\\ QueuedReferencesRetainOwnershipAt(st)\n"
        "    /\\ RetirementWaitsForCompletionAt(st)\n"
        "    /\\ FeedbackIsExclusiveAt(st)\n"
        "    /\\ FrameParityDisjointAt(st)\n"
        "    /\\ RgbBufferExclusiveAt(st)\n"
        "    /\\ NoSlotReuseBeforeDecodeCompleteAt(st)\n"
        "    /\\ ScheduledStepConsistencyAt(st)\n"
        "ObservedState(v) == Decode(v)\n"
        "AllowedEdge(edge) ==\n"
        "    LET before == Decode(edge[1])\n"
        "        action == edge[2]\n"
        "        after == Decode(edge[3])\n"
        "    IN /\\ Projection(before) = edge[1]\n"
        "       /\\ Projection(after) = edge[3]\n"
        "       /\\ ObservedSafe(before)\n"
        "       /\\ ObservedSafe(after)\n"
        "       /\\ CASE action[1] = 1 -> Admit(before, after, action[2], action[3])\n"
        "         [] action[1] = 2 -> CommitEncode(before, after, action[2])\n"
        "         [] action[1] = 3 -> CommitDenoise(before, after, action[2])\n"
        "         [] action[1] = 4 -> CommitDecode(before, after, action[2])\n"
        "         [] action[1] = 5 -> GpuProduce(before, after)\n"
        "         [] action[1] = 6 -> Complete(before, after)\n"
        "         [] action[1] = 7 -> Cancel(before, after, action[2])\n"
        "         [] action[1] = 8 -> UnconfirmedDrain(before, after)\n"
        "         [] action[1] = 9 -> ConfirmedDrain(before, after)\n"
        "         [] OTHER -> FALSE\n"
    ),
}


def emit(lines):
    if not lines:
        return
    with PRINT_LOCK:
        for line in lines:
            print(line, flush=True)


def run(command, *, cwd=ROOT, quiet=False):
    result = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=300)
    if not quiet or result.returncode != 0:
        lines = [line for line in result.stdout.splitlines()
                 if not any(line.startswith(check[2]) for check in CHECKS)]
        emit(lines)
    result.check_returncode()
    return result.stdout


def link_or_copy(src: Path, dst: Path):
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def build_test_binary(cargo):
    result = subprocess.run(cargo + ["--no-run", "--message-format=json"], cwd=ROOT,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    if result.stderr:
        emit(result.stderr.splitlines())
    result.check_returncode()
    executable = None
    for line in result.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (message.get("reason") == "compiler-artifact"
                and message.get("profile", {}).get("test")
                and message.get("executable")):
            executable = Path(message["executable"])
    if executable is None:
        raise RuntimeError("cargo test --no-run produced no helios test executable")
    return executable


def tla(value):
    if isinstance(value, list):
        return "<<" + ", ".join(map(tla, value)) + ">>"
    if type(value) is not int:
        raise ValueError(f"unexpected lifecycle value {value!r}")
    return str(value)


def parse_observations(output, module, prefix, width):
    edges = [json.loads(line.removeprefix(prefix))
             for line in output.splitlines() if line.startswith(prefix)]
    if not edges:
        raise RuntimeError(f"{module} test produced no transitions")
    for before, action, after in edges:
        if len(before) != width or len(action) != 3 or len(after) != width:
            raise ValueError(f"invalid {module} projection geometry")
    return edges


def run_observed_batch(batch_dir, module_tla, observed_cfg, chunk, java, jar, module, *, quiet=True):
    batch_dir.mkdir(parents=True, exist_ok=True)
    try:
        link_or_copy(module_tla, batch_dir / f"{module}.tla")
        cases = ",\n".join(tla(edge) for edge in chunk)
        bridge = OBSERVED_BRIDGES.get(module, "")
        (batch_dir / "Observed.tla").write_text(
            "---------------- MODULE Observed ----------------\n"
            f"EXTENDS {module}\nVARIABLE edgeIndex, observed, side\n"
            f"{bridge}"
            f"Edges == <<\n{cases}\n>>\n"
            "ObservedInit == /\\ edgeIndex = 1\n"
            "                /\\ observed = Edges[1]\n"
            "                /\\ side = 0\n"
            "                /\\ state = ObservedState(Edges[1][1])\n"
            "ObservedNext == IF side = 0\n"
            "                THEN /\\ side' = 1\n"
            "                     /\\ edgeIndex' = edgeIndex\n"
            "                     /\\ observed' = observed\n"
            "                     /\\ state' = ObservedState(observed[3])\n"
            "                ELSE IF edgeIndex < Len(Edges)\n"
            "                     THEN /\\ side' = 0\n"
            "                          /\\ edgeIndex' = edgeIndex + 1\n"
            "                          /\\ observed' = Edges[edgeIndex + 1]\n"
            "                          /\\ state' = ObservedState(Edges[edgeIndex + 1][1])\n"
            "                     ELSE UNCHANGED <<state, edgeIndex, observed, side>>\n"
            "Corresponds == AllowedEdge(observed)\n"
            "ObservedSpec == ObservedInit /\\ [][ObservedNext]_<<state, edgeIndex, observed, side>>\n"
            "=================================================\n"
        )
        (batch_dir / "Observed.cfg").write_text(observed_cfg)
        run(tlc(java, jar, batch_dir, "Observed", xmx="512m"), cwd=batch_dir, quiet=quiet)
    finally:
        shutil.rmtree(batch_dir, ignore_errors=True)


def check_observations(output, directory, java, jar, module, prefix, width, *, jobs=1):
    edges = parse_observations(output, module, prefix, width)
    cfg = (MODEL / f"{module}.cfg").read_text()
    if "SPECIFICATION Spec" not in cfg:
        raise RuntimeError(f"unexpected SPECIFICATION line in {module}.cfg")
    observed_cfg = (
        cfg.replace("SPECIFICATION Spec", "SPECIFICATION ObservedSpec", 1).rstrip()
        + "\nINVARIANT Corresponds\n"
    )
    module_tla = directory / f"{module}.tla"
    chunks = [edges[offset:offset + 2000] for offset in range(0, len(edges), 2000)]
    if jobs <= 1 or len(chunks) == 1:
        for batch_index, chunk in enumerate(chunks):
            run_observed_batch(
                directory / f"obs-{module}-{batch_index}",
                module_tla,
                observed_cfg,
                chunk,
                java,
                jar,
                module,
            )
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(
                    run_observed_batch,
                    directory / f"obs-{module}-{batch_index}",
                    module_tla,
                    observed_cfg,
                    chunk,
                    java,
                    jar,
                    module,
                )
                for batch_index, chunk in enumerate(chunks)
            ]
            for future in as_completed(futures):
                future.result()
    emit([f"Checked {len(edges)} observed Rust transitions against {module}.tla"])


def run_observed_checks(test_bin, directory, java, jar, jobs):
    def run_rust(check):
        module, test, prefix, width = check
        exact = ["--exact"] if test == TEST and not test.endswith("::") else []
        output = run([str(test_bin), test] + exact + ["--nocapture"])
        return module, parse_observations(output, module, prefix, width)

    collected = []
    with ThreadPoolExecutor(max_workers=min(jobs, len(CHECKS))) as pool:
        futures = [pool.submit(run_rust, check) for check in CHECKS]
        for future in futures:
            collected.append(future.result())

    batch_tasks = []
    edge_counts = {}
    for module, edges in collected:
        edge_counts[module] = len(edges)
        cfg = (MODEL / f"{module}.cfg").read_text()
        if "SPECIFICATION Spec" not in cfg:
            raise RuntimeError(f"unexpected SPECIFICATION line in {module}.cfg")
        observed_cfg = (
            cfg.replace("SPECIFICATION Spec", "SPECIFICATION ObservedSpec", 1).rstrip()
            + "\nINVARIANT Corresponds\n"
        )
        module_tla = directory / f"{module}.tla"
        for batch_index, offset in enumerate(range(0, len(edges), 2000)):
            batch_tasks.append((
                directory / f"obs-{module}-{batch_index}",
                module_tla,
                observed_cfg,
                edges[offset:offset + 2000],
                module,
            ))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                run_observed_batch,
                batch_dir,
                module_tla,
                observed_cfg,
                chunk,
                java,
                jar,
                module,
            )
            for batch_dir, module_tla, observed_cfg, chunk, module in batch_tasks
        ]
        for future in as_completed(futures):
            future.result()
    for module, count in edge_counts.items():
        emit([f"Checked {count} observed Rust transitions against {module}.tla"])


def tlc(java, jar, directory, module, config=None, *, xmx="1g"):
    config = config or f"{module}.cfg"
    stem = Path(config).stem
    tmp_dir = directory / f"tmp-{stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    return [java, "-XX:+UseParallelGC", f"-Xmx{xmx}", f"-Djava.io.tmpdir={tmp_dir}",
            "-cp", str(jar), "tlc2.TLC",
            "-workers", "1", "-metadir", str(directory / f"states-{stem}"),
            "-config", config, f"{module}.tla"]


def check_mutations(cargo, source, test, mutations):
    original = source.read_text()
    try:
        for name, needle, replacement, expected in mutations:
            if original.count(needle) != 1:
                raise RuntimeError(f"update the {name} mutation for {source}")
            source.write_text(original.replace(needle, replacement, 1))
            try:
                run(cargo + [test, "--"] + (["--exact"] if test == TEST and not test.endswith("::") else []))
            except subprocess.CalledProcessError as failure:
                if expected not in failure.output:
                    raise RuntimeError(f"{name} failed for an unexpected reason") from failure
                emit([f"Detected Rust mutation: {name}"])
            else:
                raise RuntimeError(f"lifecycle verification missed the {name} mutation")
            finally:
                source.write_text(original)
    finally:
        source.write_text(original)


def check_model_mutation(directory, java, jar, module, needle, replacement, invariant, index):
    mut_dir = directory / f"mut-{index}-{module}"
    mut_dir.mkdir(parents=True, exist_ok=True)
    try:
        original = (directory / f"{module}.tla").read_text()
        if original.count(needle) != 1:
            raise RuntimeError(f"update the {invariant} mutation for {module}")
        (mut_dir / f"{module}.tla").write_text(original.replace(needle, replacement, 1))
        link_or_copy(directory / f"{module}.cfg", mut_dir / f"{module}.cfg")
        try:
            run(tlc(java, jar, mut_dir, module), cwd=mut_dir, quiet=True)
        except subprocess.CalledProcessError as failure:
            if f"Invariant {invariant} is violated" not in failure.output:
                raise RuntimeError("model mutation failed for an unexpected reason") from failure
            emit([f"Detected TLA+ mutation: {invariant}"])
        else:
            raise RuntimeError(f"model missed {invariant} mutation")
    finally:
        shutil.rmtree(mut_dir, ignore_errors=True)


def main():
    default_jobs = min(os.cpu_count() or 1, 32)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java", help="Java 11 or later executable")
    parser.add_argument("--tlc-jar", required=True, type=Path,
                        help="path to the TLA+ tools 1.7.4 tla2tools.jar")
    parser.add_argument("--target-dir", type=Path,
                        help="Cargo build directory, isolated from other worktrees")
    parser.add_argument("--jobs", "-j", type=int, default=default_jobs,
                        help=f"parallel TLC and Rust test workers (default: {default_jobs})")
    parser.add_argument("--mutations", action="store_true",
                        help="temporarily break covered Rust guards and require detection; use an idle worktree")
    args = parser.parse_args()
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1")
    jar = args.tlc_jar.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="helios-lifecycle-") as scratch:
        directory = Path(scratch)
        for filename in [f"{module}.{suffix}" for module in MODELS
                         for suffix in ["tla", "cfg"]]:
            shutil.copyfile(MODEL / filename, directory / filename)
        shutil.copyfile(MODEL / "Speculation16.cfg", directory / "Speculation16.cfg")
        model_runs = [(module, None) for module in MODELS] + [("Speculation", "Speculation16.cfg")]
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(model_runs))) as pool:
            futures = [
                pool.submit(run, tlc(args.java, jar, directory, module, config), cwd=directory)
                for module, config in model_runs
            ]
            for future in as_completed(futures):
                future.result()
        cargo = ["cargo", "test", "--locked", "--manifest-path", "helios/Cargo.toml", "--lib",
                 "--features", "server"]
        if args.target_dir:
            cargo.extend(["--target-dir", str(args.target_dir.resolve())])
        test_bin = build_test_binary(cargo)
        run_observed_checks(test_bin, directory, args.java, jar, args.jobs)
        aux_tests = [
            "cache::lifecycle_tests::reclaimable_projection_matches_eviction_with_pins",
            "scheduler::speculative_lifecycle_tests::packed_two_lane_completions_validate_atomically_for_bounded_geometry",
            "scheduler::speculative_lifecycle_tests::terminal_noop_and_cancel_preserve_queued_speculative_storage",
            "scheduler::cache_memory::tests::all_two_snapshot_alias_layouts_preserve_page_ownership_and_reservation_budget",
            "scheduler::cache_memory::tests::retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt",
            "scheduler::cache_memory::tests::retain_snapshot_skips_in_flight_older_victim_and_evicts_only_reclaimable_row",
            "scheduler::cache_memory::tests::retain_snapshot_preserves_checkpoints_when_aliased_pages_are_held_by_live_kv",
            "execution::threaded::tests::poll_peer_acks_reports_peer_exit_even_when_all_acks_reached_target",
            "execution::threaded::tests::coordinate_step_aborts_before_commit_when_peer_exits_after_acks_or_during_local_validate",
            "server::runtime::phase_tests::unread_responses_finish_and_release_model_resources_but_retain_admission_capacity",
            "server::runtime::phase_tests::unread_response_keeps_its_budget_through_a_reasoning_continuation",
            "server::runtime::phase_tests::response_lifecycle_tests::terminal_stream_frames_retain_http_admission_after_native_retirement",
        ]
        def run_aux(test):
            output = run([str(test_bin), test, "--exact"])
            if "1 passed; 0 failed" not in output:
                raise RuntimeError(f"{test} did not execute successfully")
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(aux_tests))) as pool:
            futures = [pool.submit(run_aux, test) for test in aux_tests]
            for future in as_completed(futures):
                future.result()
        if args.mutations:
            model_mutations = [
                ("Lifecycle", "!.phase[slot] = IF waiting THEN Retiring ELSE Free",
                 "!.phase[slot] = Free", "QueuedReferencesRetainOwnership"),
                ("Lifecycle",
                 "       /\\ (\\E s \\in selected : before.grammar[s] = 1) => barrier = 1\n",
                 "", "GrammarRequiresFeedbackBarrier"),
                ("Lifecycle",
                 "ToggleGrammar(before, after, slot) ==\n"
                 "    /\\ before.phase[slot] = Live\n"
                 "    /\\ ~\\E i \\in 1..Len(before.queue) : slot \\in before.queue[i].members",
                 "ToggleGrammar(before, after, slot) ==\n"
                 "    /\\ before.phase[slot] = Live",
                 "GrammarRequiresFeedbackBarrier"),
                ("Lifecycle",
                 "       /\\ barrier = 0 \\/ Len(before.queue) = 0\n"
                 "          \\/ (prefill = 1 /\\ \\A i \\in 1..Len(before.queue) :\n"
                 "                 before.queue[i].prefill = 1 /\\ before.queue[i].barrier = 0)\n"
                 "          \\/ (prefill = 0 /\\ \\A i \\in 1..Len(before.queue) :\n"
                 "                 before.queue[i].barrier = 0 /\\ selected \\cap before.queue[i].members = {})",
                 "       /\\ TRUE",
                 "FeedbackIsExclusive"),
                ("Lifecycle",
                 "                 before.queue[i].barrier = 0 /\\ selected \\cap before.queue[i].members = {})",
                 "                 before.queue[i].barrier = 0)",
                 "FeedbackIsExclusive"),
                ("CopyEngineGate",
                 "PeerNeedsWait(st) ==\n    \\/ OffloadActive(st) > 0",
                 "PeerNeedsWait(st) ==\n    \\/ FALSE",
                 "MutualExclusion"),
                ("CopyEngineGate",
                 "            IF consumesWave THEN\n"
                 "                [st EXCEPT !.waveRemaining = @ - 1,\n"
                 "                           !.turn = IF st.waveRemaining = 1 THEN PeerTurn ELSE st.turn]",
                 "            IF consumesWave THEN\n"
                 "                [st EXCEPT !.waveRemaining = @ - 1]",
                 "OffloadWaveDrainable"),
                ("CopyEngineGate",
                 "        (st.turn = BackgroundTurn /\\ st.waveRemaining > 0)\n"
                 "        \\/ (st.peerWaiting > 0 /\\ ~(st.turn = UrgentTurn /\\ st.waveRemaining > 0))",
                 "        (st.turn = BackgroundTurn /\\ st.waveRemaining > 0)\n"
                 "        \\/ st.peerWaiting > 0",
                 "ProgressAvailable"),
                ("CopyEngineGate",
                 "OffloadWakeAndEnter(before, after, prio) ==\n"
                 "    /\\ ~before.poisoned",
                 "OffloadWakeAndEnter(before, after, prio) ==\n"
                 "    /\\ TRUE",
                 "UnconfirmedPeerExcludesOffload"),
                ("RankProtocol", "before.queue[i].ready = Peers",
                 "before.queue[i].ready # {}", "CommitRequiresEveryPeer"),
                ("RankProtocol", "Head(before.queue).done = Ranks",
                 "0 \\in Head(before.queue).done", "RemovalRequiresEveryRank"),
                ("RankProtocol",
                 "    /\\ barrier = 0 \\/ Len(before.queue) = 0\n"
                 "       \\/ (graph \\in {1, 2} /\\ \\A i \\in 1..Len(before.queue) :\n"
                 "              before.queue[i].graph = 1 /\\ before.queue[i].barrier = 0)\n"
                 "       \\/ (graph = 3 /\\ \\A i \\in 1..Len(before.queue) :\n"
                 "              before.queue[i].graph = 3 /\\ before.queue[i].barrier = 0)\n"
                 "       \\/ (graph = 5 /\\ \\A i \\in 1..Len(before.queue) :\n"
                 "              before.queue[i].graph \\in {0, 1} /\\ before.queue[i].barrier = 0)",
                 "    /\\ TRUE", "FeedbackIsExclusive"),
                ("RankProtocol",
                 "       \\/ (graph = 3 /\\ \\A i \\in 1..Len(before.queue) :",
                 "       \\/ (graph \\in {3, 4} /\\ \\A i \\in 1..Len(before.queue) :",
                 "FeedbackIsExclusive"),
                ("RankProtocol",
                 "    /\\ graph \\in {2, 4, 5} => barrier = 1",
                 "    /\\ graph \\in {2, 5} => barrier = 1",
                 "FeedbackIsExclusive"),
                ("RankDispatch", "!.failed = TRUE]", "!.failed = TRUE, !.released = TRUE]",
                 "FailureRetainsOwnership"),
                ("DiffusionLifecycle",
                 "waiting == before.lastUse[slot] > before.completed",
                 "waiting == FALSE",
                 "QueuedReferencesRetainOwnership"),
                ("DiffusionLifecycle",
                 "       /\\ \\A i \\in 1..Len(before.queue) : before.queue[i].barrier = 0",
                 "       /\\ TRUE",
                 "FeedbackIsExclusive"),
                ("DiffusionLifecycle",
                 "nextRgbBufOwner == IF isDecode THEN NoSlot ELSE before.rgbBufOwner",
                 "nextRgbBufOwner == before.rgbBufOwner",
                 "RgbBufferExclusive"),
                ("DiffusionLifecycle",
                 "       /\\ Len(before.queue) = 0\n"
                 "       /\\ before.frameOwner[parity] = 0\n"
                 "       /\\ before.phase[slot] = Live",
                 "       /\\ Len(before.queue) < 2\n"
                 "       /\\ before.frameOwner[parity] = 0\n"
                 "       /\\ before.phase[slot] = Live",
                 "FeedbackIsExclusive"),
                ("DispatchRing",
                 "    IF s.decisionEpoch >= e THEN (IF s.decisionCommit THEN \"Commit\" ELSE \"Cancel\")\n"
                 "    ELSE IF s.drain THEN \"Drain\"",
                 "    IF s.drain THEN \"Drain\"\n"
                 "    ELSE IF s.decisionEpoch >= e THEN (IF s.decisionCommit THEN \"Commit\" ELSE \"Cancel\")",
                 "NoStrandedCollective"),
                ("DispatchRing",
                 "PeerFinishDrain(before, after, p) ==\n"
                 "    /\\ before.peerPhase[p] = \"Draining\"\n"
                 "    /\\ before.peerInFlight[p] = {}",
                 "PeerFinishDrain(before, after, p) ==\n"
                 "    /\\ before.peerPhase[p] = \"Draining\"",
                 "NoAbandonedInFlightWork"),
                ("DispatchRing",
                 "CoordCommit(before, after) ==\n"
                 "    /\\ before.coordPhase = \"WaitingReady\"\n"
                 "    /\\ ~before.peerExited\n"
                 "    /\\ \\A p \\in Peers : before.peerAck[p] >= 2 * before.coordEpoch",
                 "CoordCommit(before, after) ==\n"
                 "    /\\ before.coordPhase = \"WaitingReady\"\n"
                 "    /\\ ~before.peerExited\n"
                 "    /\\ \\E p \\in Peers : before.peerAck[p] >= 2 * before.coordEpoch",
                 "CommitRequiresEveryPeer"),
                ("DispatchRing",
                 "        !.decisionEpoch = before.coordEpoch,\n"
                 "        !.decisionCommit = TRUE,\n"
                 "        !.coordPhase = \"LaunchingLocal\",",
                 "        !.decisionEpoch = before.decisionEpoch,\n"
                 "        !.decisionCommit = before.decisionCommit,\n"
                 "        !.coordPhase = \"LaunchingLocal\",",
                 "CommitBeforeLocalLaunch"),
                ("DispatchRing",
                 "CoordPublishMigration(before, after) ==\n"
                 "    /\\ before.coordPhase = \"Idle\"\n"
                 "    /\\ ~before.drain\n"
                 "    /\\ ~before.peerExited\n"
                 "    /\\ ~before.coordMigration",
                 "CoordPublishMigration(before, after) ==\n"
                 "    /\\ before.coordPhase = \"Idle\"\n"
                 "    /\\ ~before.drain\n"
                 "    /\\ ~before.peerExited",
                 "MigrationSerialized"),
                ("DispatchRing",
                 "    /\\ ~before.peerExited\n"
                 "    /\\ \\A p \\in Peers : before.peerMigAck[p] = before.migrationEpoch\n"
                 "    /\\ after = [before EXCEPT !.coordMigration = FALSE]",
                 "    /\\ ~before.peerExited\n"
                 "    /\\ after = [before EXCEPT !.coordMigration = FALSE]",
                 "MigrationSerialized"),
                ("DispatchRing",
                 "        !.peerMigAck[p] = before.peerMigration[p] - 1,\n"
                 "        !.peerExited = TRUE,\n"
                 "        !.undrainedMigration = TRUE,",
                 "        !.peerMigAck[p] = before.peerMigration[p] - 1,\n"
                 "        !.undrainedMigration = TRUE,",
                 "UndrainedMigrationStopsServing"),
                ("DispatchRing",
                 "    /\\ \\E p \\in Peers : before.peerMigAck[p] < before.migrationEpoch\n"
                 "    /\\ after = [before EXCEPT\n"
                 "        !.coordMigration = FALSE,\n"
                 "        !.drain = TRUE,\n"
                 "        !.coordPhase = \"Draining\"]",
                 "    /\\ \\E p \\in Peers : before.peerMigAck[p] < before.migrationEpoch\n"
                 "    /\\ after = [before EXCEPT !.coordMigration = FALSE]",
                 "MigrationSerialized"),
                ("DispatchRing",
                 "    /\\ before.peerInFlight[p] = {}\n"
                 "    /\\ ~PeerMigrating(before, p)\n",
                 "    /\\ before.peerInFlight[p] = {}\n",
                 "NoAbandonedInFlightWork"),
                ("ReclaimedPageMasking",
                 "    /\\ readExtent \\in 1..before.reqValid",
                 "    /\\ readExtent \\in ValidCounts",
                 "ReaderMaskingSafe"),
                ("ReclaimedPageMasking",
                 "CommitDemote(before, after) ==\n"
                 "    /\\ before.migDir = 1\n"
                 "    /\\ before.migDst \\in HostPages\n"
                 "    /\\ after = [before EXCEPT\n"
                 "           !.cpPage = before.migDst,\n"
                 "           !.freeMask = Mask(Bits(before.freeMask) \\cup {before.cpPage}),\n"
                 "           !.junkMask = Mask(Bits(before.junkMask) \\ {before.migDst}),",
                 "CommitDemote(before, after) ==\n"
                 "    /\\ before.migDir = 1\n"
                 "    /\\ before.migDst \\in HostPages\n"
                 "    /\\ after = [before EXCEPT\n"
                 "           !.cpPage = before.migDst,\n"
                 "           !.freeMask = Mask(Bits(before.freeMask) \\cup {before.cpPage}),\n"
                 "           !.junkMask = before.junkMask,",
                 "ReaderMaskingSafe"),
                ("ReclaimedPageMasking",
                 "CommitReuse(before, after, p, valid) ==\n"
                 "    /\\ before.reqPage = NonePage\n"
                 "    /\\ p \\in Bits(before.freeMask)",
                 "CommitReuse(before, after, p, valid) ==\n"
                 "    /\\ before.reqPage = NonePage\n"
                 "    /\\ p \\in Pages",
                 "PagePartition"),
                ("ReclaimedPageMasking",
                 "ReserveSnapshot(before, after, p) ==\n"
                 "    /\\ p \\in SnapPages\n"
                 "    /\\ p \\in Bits(before.freeMask)",
                 "ReserveSnapshot(before, after, p) ==\n"
                 "    /\\ p \\in SnapPages",
                 "PagePartition"),
                ("ReclaimedPageMasking",
                 "    /\\ dst \\in (Bits(before.freeMask) \\cap HostPages)",
                 "    /\\ dst \\in Bits(before.freeMask)",
                 "MigrationAndRestoreConsistency"),
                ("GrammarDelivery",
                 "    /\\ before.frameStage[p] = StageQueued\n"
                 "    /\\ EarlierFrameFinished(before, p)\n"
                 "    /\\ after = [before EXCEPT !.mailboxSeq = before.frameSeq[p],",
                 "    /\\ before.frameStage[p] = StageQueued\n"
                 "    /\\ after = [before EXCEPT !.mailboxSeq = before.frameSeq[p],",
                 "MailboxNoOverwriteWhileRead"),
                ("GrammarDelivery",
                 "    /\\ before.slotRegistered[s]\n"
                 "    /\\ seq <= before.completed\n"
                 "    /\\ after = IF ~before.slotError[s] /\\ seq > before.slotAppliedSeq[s]",
                 "    /\\ before.slotRegistered[s]\n"
                 "    /\\ seq <= before.submitted\n"
                 "    /\\ after = IF ~before.slotError[s] /\\ seq > before.slotAppliedSeq[s]",
                 "CommitSeqMonotonic"),
                ("CacheOwnership", "!.nodes[child][6] = Max(U(before, child), Max(U(before, n), R(before, n)))]",
                 "!.nodes[child][6] = U(before, child)]", "InheritedLastUse"),
                ("Speculation", "Advance(st, ceiling) == Min(ceiling, Geometry(st)[7])",
                 "Advance(st, ceiling) == ceiling", "PendingUsesPhysicalCapacity"),
                ("ResponseLifecycle", "rows[r].group = group /\\ Owned(rows[r])",
                 "rows[r].group = group /\\ rows[r].producer = 1", "AdmissionRetained"),
                ("CheckpointReservation", "before.rows[row].phase = Copying\n"
                 "    /\\ before.rows[row].fence <= before.completed",
                 "before.rows[row].phase = Copying", "OutstandingUseRetainsRow"),
                ("CheckpointReservation", "    /\\ IF row = 0 THEN after = before\n"
                 "       ELSE /\\ request \\notin before.deferred",
                 "    /\\ IF row = 0 THEN after = before\n"
                 "       ELSE /\\ TRUE", "DeferredHasNoReadyCapture"),
                ("AsyncTransfer",
                 "FinishDrainOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING\n"
                 "    /\\ before.inDemIo = 0 /\\ before.inBgIo = 0\n"
                 "    /\\ before.inDemDma = 0 /\\ before.inBgDma = 0\n"
                 "    /\\ before.inD2h = 0",
                 "FinishDrainOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING",
                 "StoppedHasZeroInflight"),
                ("AsyncTransfer",
                 "FinishPauseOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING\n"
                 "    /\\ before.inDemIo = 0 /\\ before.inBgIo = 0\n"
                 "    /\\ before.inDemDma = 0 /\\ before.inBgDma = 0\n"
                 "    /\\ before.inD2h = 0",
                 "FinishPauseOk(before, after) ==\n"
                 "    /\\ before.phase = DRAINING",
                 "IdleHasZeroInflight"),
                ("AsyncTransfer",
                 "    /\\ \\E isBg \\in BOOLEAN, hasBounce \\in 0..1 :\n"
                 "          /\\ (~isBg \\/ before.inBgDma < MaxBgDma)",
                 "    /\\ \\E isBg \\in BOOLEAN, hasBounce \\in 0..1 :\n"
                 "          /\\ TRUE",
                 "BoundedHardwareDepth"),
                ("AsyncTransfer",
                 "             !.bQDma = 0,\n"
                 "             !.bgBQDma = 0,\n"
                 "             !.freeBounce = @ + before.bQDma])",
                 "             !.bQDma = 0,\n"
                 "             !.bgBQDma = 0,\n"
                 "             !.freeBounce = @])",
                 "BounceSlotConservation"),
                ("AsyncTransfer",
                 "          /\\ (~isBg \\/ takeBounce = 0 \\/ (before.bgBInIo + before.bgBQDma + before.bgBInDma) < MaxBgBounce)",
                 "          /\\ TRUE",
                 "BgBounceBounded"),
                ("AsyncTransfer",
                 "MarkDmaFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedDma < before.inDemDma + before.inBgDma\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedDma = @ + 1,\n"
                 "                !.hwSignaledFaulted = @ + hwSignaled])",
                 "MarkDmaFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedDma < before.inDemDma + before.inBgDma\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedDma = @ + 1,\n"
                 "                !.hwSignaledFaulted = @ + hwSignaled,\n"
                 "                !.inDemDma = 0, !.inBgDma = 0])",
                 "FaultedDmaRetainsOwnership"),
                ("AsyncTransfer",
                 "FlushIo(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.unflushedIo > 0\n"
                 "    /\\ \\E flushed \\in 1..before.unflushedIo :\n"
                 "          after = WithRelease([before EXCEPT !.unflushedIo = @ - flushed])",
                 "FlushIo(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.unflushedIo > 0\n"
                 "    /\\ after = WithRelease([before EXCEPT !.unflushedIo = @ + 1])",
                 "UnflushedIoBounded"),
                ("AsyncTransfer",
                 "                !.faultedDma = @ - wasFaulted,\n"
                 "                !.hwSignaledFaulted = @ - wasHwSignaled])",
                 "                !.faultedDma = @ - wasFaulted,\n"
                 "                !.hwSignaledFaulted = @])",
                 "HwSignaledFaultedSafe"),
                ("AsyncTransfer",
                 "MarkD2hFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedD2h < before.inD2h\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedD2h = @ + 1,\n"
                 "                !.hwSignaledFaultedD2h = @ + hwSignaled])",
                 "MarkD2hFaulted(before, after) ==\n"
                 "    /\\ before.phase \\in {RUNNING, DRAINING}\n"
                 "    /\\ before.faultedD2h < before.inD2h\n"
                 "    /\\ \\E hwSignaled \\in 0..1 :\n"
                 "          after = WithRelease([before EXCEPT\n"
                 "                !.faultedD2h = @ + 1,\n"
                 "                !.hwSignaledFaultedD2h = @ + hwSignaled,\n"
                 "                !.inD2h = 0])",
                 "FaultedDmaRetainsOwnership"),
                ("KvMigration",
                 "    /\\ before.lastUse <= before.done\n    /\\ before.cpPage \\in DevicePages",
                 "    /\\ TRUE\n    /\\ before.cpPage \\in DevicePages",
                 "MigrationRequiresQuiescence"),
                ("KvMigration",
                 "CommitDemote(before, after) ==\n    /\\ before.migDir = 1\n    /\\ LET quiescent == before.cpPins = 1 /\\ before.lastUse <= before.done\n           unquiescent == before.cpPins # 1 \\/ before.lastUse > before.done\n       IN after = IF quiescent THEN [before EXCEPT",
                 "CommitDemote(before, after) ==\n    /\\ before.migDir = 1\n    /\\ LET quiescent == TRUE\n           unquiescent == before.cpPins # 1 \\/ before.lastUse > before.done\n       IN after = IF quiescent THEN [before EXCEPT",
                 "MigrationRequiresQuiescence"),
                ("KvMigration",
                 "              !.migDir = 1,\n              !.migSrc = before.cpPage,\n              !.migDst = dst,\n              !.cpPins = @ + 1,",
                 "              !.migDir = 1,\n              !.migSrc = before.cpPage,\n              !.migDst = dst,\n              !.cpPins = @,",
                 "MigrationHoldsPinAndTier"),
                ("KvMigration",
                 "    /\\ before.lastUse <= before.done\n    /\\ before.cpPage \\in HostPages",
                 "    /\\ TRUE\n    /\\ before.cpPage \\in HostPages",
                 "MigrationRequiresQuiescence"),
                ("KvMigration",
                 "CommitPromote(before, after) ==\n    /\\ before.migDir = 2\n    /\\ LET quiescent == before.cpPins = 1 /\\ before.lastUse <= before.done\n",
                 "CommitPromote(before, after) ==\n    /\\ before.migDir = 2\n    /\\ LET quiescent == TRUE\n",
                 "MigrationRequiresQuiescence"),
                ("KvMigration",
                 "              !.migDir = 2,\n              !.migSrc = before.cpPage,\n              !.migDst = dst,\n              !.cpPins = @ + 1,",
                 "              !.migDir = 2,\n              !.migSrc = before.cpPage,\n              !.migDst = dst,\n              !.cpPins = @,",
                 "MigrationHoldsPinAndTier"),
            ]
            with ThreadPoolExecutor(max_workers=min(args.jobs, len(model_mutations))) as pool:
                futures = [
                    pool.submit(
                        check_model_mutation,
                        directory,
                        args.java,
                        jar,
                        module,
                        needle,
                        replacement,
                        invariant,
                        index,
                    )
                    for index, (module, needle, replacement, invariant) in enumerate(model_mutations)
                ]
                for future in as_completed(futures):
                    future.result()
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", TEST, [
                ("premature retirement", "through: request.last_use,", "through: self.completed,",
                 "cancel released a slot referenced by queued work"),
                ("stale generation", "if record.generation != lane.request.generation as i64\n"
                 "                || record.submission_sequence != fence.0 as i64",
                 "if record.submission_sequence != fence.0 as i64",
                 "stale generation completion accepted"),
                ("unconfirmed drain", "if !shutdown.drained {", "if false {",
                 "unconfirmed drain accepted resource release"),
                ("grammar toggle with pending work",
                 "        if request.pending != 0 || phase_blocked {\n"
                 "            return Err(message.into());",
                 "        if phase_blocked {\n"
                 "            return Err(message.into());",
                 "set_grammar_constrained accepted a request with pending GPU work"),
                ("finish_for_park with pending work",
                 "        if request.pending != 0 || request.phase == RequestPhase::Inbound {",
                 "        if request.phase == RequestPhase::Inbound {",
                 "finish_for_park accepted a request with pending GPU work"),
                ("prefill tail chains behind decode",
                 ".is_some_and(|step| step.kind == GraphKind::Prefill && !sub.blocks_following)",
                 ".is_some_and(|_step| !sub.blocks_following)",
                 "prefill tail must require empty queue behind in-flight Decode"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/offload/copy_gate.rs",
                "offload::copy_gate::tests::try_enter_offload_batch_returns_none_without_blocking_or_burning_wave_tokens",
                [
                    ("try_enter_offload_batch ignores peer gate",
                     "    pub fn try_enter_offload_batch(\n"
                     "        &self,\n"
                     "        priority: OffloadPriority,\n"
                     "    ) -> Result<Option<OffloadBatchGuard<'_>>> {\n"
                     "        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());\n"
                     "        if inner.state.poisoned {\n"
                     "            return Err(Self::poisoned_error(&inner));\n"
                     "        }\n"
                     "        if inner.state.offload_must_wait(priority) {",
                     "    pub fn try_enter_offload_batch(\n"
                     "        &self,\n"
                     "        priority: OffloadPriority,\n"
                     "    ) -> Result<Option<OffloadBatchGuard<'_>>> {\n"
                     "        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());\n"
                     "        if inner.state.poisoned {\n"
                     "            return Err(Self::poisoned_error(&inner));\n"
                     "        }\n"
                     "        if false {",
                     "try_enter_offload_batch must return None while peer-copy graphs block entry"),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/execution/threaded/protocol.rs", RANK_TEST, [
                ("partial readiness", "frame.ready().iter().all(|ready| *ready)",
                 "frame.ready().iter().any(|ready| *ready)", "commit must wait for every peer readiness"),
                ("partial completion", "frame.completions().iter().all(Option::is_some)",
                 "frame.completions().iter().any(Option::is_some)",
                 "publish must wait for every rank completion at the queue front"),
                ("ignored dispatch failure", "send(peer)?;",
                 "let _ = send(peer);",
                 "partial commit dispatch must report disconnected peer"),
                ("parallel local submit before peer commit",
                 "    dispatch_commit(peers, send)?;\n    local_submit()",
                 "    local_submit()?;\n    dispatch_commit(peers, send)",
                 "parallel commit must be dispatched to every peer before local CUDA submission"),
                ("executor chains blocking prefill behind decode",
                 "    let can_chain = (kind.pipelines() && !blocks_following)\n"
                 "        || (allows_trailing_barrier_chain(kind) && pending_matches_predecessor);",
                 "    let can_chain = kind.pipelines()\n"
                 "        || (allows_trailing_barrier_chain(kind) && pending_matches_predecessor);",
                 "Decode must not chain a blocking Prefill or TerminalPrefill step"),
                ("trailing barrier ignores predecessor kind",
                 "        || (allows_trailing_barrier_chain(kind) && pending_matches_predecessor);",
                 "        || allows_trailing_barrier_chain(kind);",
                 "DiffusionDenoise must not chain a blocking Prefill step"),
                ("output_bindings graph chains behind denoise",
                 "    let requires_empty_queue = requires_empty_queue || !descriptor.output_bindings.is_empty();",
                 "    let requires_empty_queue = requires_empty_queue;",
                 "DiffusionDenoise must not chain an output_bindings graph"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded/protocol.rs",
                "execution::threaded::protocol_tests::rank_outputs_agree_only_when_every_all_rank_copy_is_identical", [
                ("differing all-rank output bytes agree",
                 "            || copy.bytes != output.bytes\n", "",
                 "output readback \"rgb\" differs between rank zero and the peer"),
                ("differing all-rank output layout agrees",
                 "            || copy.dtype != output.dtype\n"
                 "            || copy.shape != output.shape\n",
                 "            || false\n",
                 "output readback \"rgb\" differs between rank zero and the peer"),
                ("absent peer output copy agrees",
                 "    if peer.outputs.len() != all_rank_copies().count() {", "    if false {",
                 "peer output readback count differs from the graph bindings"),
                ("mismatched rank-zero outputs agree",
                 "    if root.outputs.len() != host_count\n", "    if false\n",
                 "rank-zero output readbacks differ from the graph bindings"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded/protocol.rs",
                "execution::threaded::protocol_tests::rank_outputs_agree_for_nvenc_video_only_video_audio_and_video_before_all_rank", [
                ("mismatched rank-zero video outputs agree",
                 "    if root.video_outputs.len() != video_bindings().count()\n", "    if false\n",
                 "rank-zero video outputs differ from the graph bindings"),
                ("peer video outputs agree",
                 "    if !peer.video_outputs.is_empty() {", "    if false {",
                 "peer reported video outputs for a rank-zero-only binding"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded/protocol.rs",
                "execution::threaded::protocol_tests::rank_output_digests_agree_only_when_length_and_blake2b_match", [
                ("differing peer output digest agrees",
                 "            || actual.digest != expected.digest\n", "",
                 "output readback \"rgb\" differs between rank zero and the peer"),
                ("differing peer output digest nbytes agrees",
                 "            || actual.nbytes != expected.nbytes\n", "",
                 "output readback \"audio\" differs between rank zero and the peer"),
                ("absent peer output digest agrees",
                 "    if peer_digests.len() != root_digests.len() {", "    if false {",
                 "peer output readback count differs from the graph bindings"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/manifest.rs", RANK_TEST, [
                ("output_bindings graph pipelines",
                 "        self.kind.pipelines() && self.output_bindings.is_empty()",
                 "        self.kind.pipelines()",
                 "graph with output_bindings must not pipeline"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded.rs", DISPATCH_RING_SUITE, [
                ("drain before commit decision",
                 "        let value = self.decision.0.load(Ordering::Acquire);\n"
                 "        if (value >> 1) >= epoch {\n"
                 "            return Some(if (value & 1) != 0 {\n"
                 "                DecisionEvent::Commit\n"
                 "            } else {\n"
                 "                DecisionEvent::Cancel\n"
                 "            });\n"
                 "        }\n"
                 "        if self.drain.0.load(Ordering::SeqCst) {",
                 "        if self.drain.0.load(Ordering::SeqCst) {\n"
                 "            return Some(DecisionEvent::Drain);\n"
                 "        }\n"
                 "        let value = self.decision.0.load(Ordering::Acquire);\n"
                 "        if (value >> 1) >= epoch {\n"
                 "            return Some(if (value & 1) != 0 {\n"
                 "                DecisionEvent::Commit\n"
                 "            } else {\n"
                 "                DecisionEvent::Cancel\n"
                 "            });\n"
                 "        }\n"
                 "        if false {",
                 "committed step must be observed before drain"),
                ("abandon in-flight work on drain",
                 "    while outstanding(state) != 0 {",
                 "    if outstanding(state) != 0 {\n"
                 "        return Err(invalid(\"rank drain arrived with outstanding frames\"));\n"
                 "    }\n"
                 "    while false {",
                 "surviving peer must drain in-flight work before closing"),
                ("partial dispatch-ring readiness",
                 "if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {",
                 "if (0..peer_count).any(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {",
                 "commit must wait for every peer readiness"),
                ("peer exit checked after peer acks",
                 "        if self.peer_exited() {\n"
                 "            return Some(Err(WaitPeersError::PeerExited));\n"
                 "        }\n"
                 "        if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {\n"
                 "            if self.peer_exited() {\n"
                 "                return Some(Err(WaitPeersError::PeerExited));\n"
                 "            }\n"
                 "            return Some(Ok(()));\n"
                 "        }",
                 "        if (0..peer_count).all(|index| self.peer_ack[index].0.load(Ordering::Acquire) >= target) {\n"
                 "            return Some(Ok(()));\n"
                 "        }",
                 "peer exit must fail readiness polling even when all peers already acked"),
                ("commit without re-checking peer exit",
                 "        Ok(Some(local_fence)) if local_fence == fence => {\n"
                 "            if ring.peer_exited() {\n"
                 "                ring.request_drain();\n"
                 "                return Err(on_peer_exit());\n"
                 "            }",
                 "        Ok(Some(local_fence)) if local_fence == fence => {",
                 "coordinate_step must re-check peer_exited before publishing Commit"),
                ("local submit before peer commit",
                 "            ring.commit(epoch);\n"
                 "            *next_epoch += 1;\n"
                 "            match local_submit(local) {\n"
                 "                Ok(Some(submitted)) if submitted == fence => Ok(Some(fence)),",
                 "            match local_submit(local) {\n"
                 "                Ok(Some(submitted)) if submitted == fence => {\n"
                 "                    ring.commit(epoch);\n"
                 "                    *next_epoch += 1;\n"
                 "                    Ok(Some(fence))\n"
                 "                }",
                 "peer commit must be published before local CUDA submission"),
            ])
            check_mutations(cargo, ROOT / "helios/src/execution/threaded.rs", "execution::threaded::coordinator_tests::", [
                ("closed poll poisons executor",
                 "    fn poll(&mut self) -> Result<Option<FrameCompletion>> {\n"
                 "        if let Some(error) = &self.poison {\n"
                 "            return Err(error.clone());\n"
                 "        }\n"
                 "        if self.shutdown.is_some() {\n"
                 "            return Err(invalid(\"rank executor is closed\"));\n"
                 "        }",
                 "    fn poll(&mut self) -> Result<Option<FrameCompletion>> {\n"
                 "        if let Some(error) = &self.poison {\n"
                 "            return Err(error.clone());\n"
                 "        }",
                 "poll() on a cleanly closed coordinator must not set poison"),
                ("drain_rank masks shutdown error",
                 "        return Err(shutdown\n"
                 "            .error\n"
                 "            .unwrap_or_else(|| invalid(\"rank streams did not drain\")));",
                 "        return Err(invalid(\"rank streams did not drain\"));",
                 "expected preserved drain error"),
                ("undrained peer migration keeps serving",
                 "        Err(error) if !outcome.drained => Some(error.clone()),",
                 "        Err(error) if !outcome.drained && false => Some(error.clone()),",
                 "peer kept serving after an undrained KV migration failure"),
                ("close drops drained migration error",
                 "                if shutdown.error.is_none() {\n"
                 "                    shutdown.error = migration_error;\n"
                 "                }",
                 "                let _ = migration_error;",
                 "close must report the drained KV migration error"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                "scheduler::checkpoints::tests::unconsumed_checkpoint_capture_refunds_reserved_copy_ns_on_complete",
                [
                    ("unconsumed checkpoint capture leaks copy_ns",
                     "            let release = self.request_mut(lane.request).ok().and_then(|request| {\n"
                     "                let capture = request.checkpoint_capture?;\n"
                     "                if capture.fence > fence {\n"
                     "                    return None;\n"
                     "                }\n"
                     "                request.checkpoint_capture = None;\n"
                     "                request.checkpoints.refund_copy(capture.copy_ns);\n"
                     "                Some(capture)\n"
                     "            });",
                     "            let release = self.request_mut(lane.request).ok().and_then(|request| {\n"
                     "                let capture = request.checkpoint_capture?;\n"
                     "                if capture.fence > fence {\n"
                     "                    return None;\n"
                     "                }\n"
                     "                request.checkpoint_capture = None;\n"
                     "                Some(capture)\n"
                     "            });",
                     "dropping an unconsumed checkpoint_capture must refund its reserved copy_ns"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                CHECKS[7][1],
                [
                    ("chained prefill completion drops future armed capture",
                     "                if capture.fence > fence {\n"
                     "                    return None;\n"
                     "                }",
                     "                if false {\n"
                     "                    return None;\n"
                     "                }",
                     "armed checkpoint capture must survive predecessor completion"),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/cache.rs", CHECKS[4][1], [
                ("lost inherited fence", "child.last_use = child.last_use.max(node.last_use).max(node.ready_after);",
                 "child.last_use = child.last_use;", "compaction lost inherited last-use fence"),
            ])
            check_mutations(cargo, ROOT / "helios/src/cache.rs", CHECKS[10][1], [
                ("remap_tail_pages ignores last_use quiescence",
                 "        if !node.ready || node.pins != 0 || node.last_use > self.completed {",
                 "        if !node.ready || node.pins != 0 {",
                 "remap_tail_pages accepted pinned or non-quiescent checkpoint"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", CHECKS[10][1], [
                ("unconfirmed abort returns destination page",
                 "        if drained {\n            self.release_unaliased_destinations(&plan.pairs);",
                 "        if true {\n            self.release_unaliased_destinations(&plan.pairs);",
                 "unconfirmed-drain abort must not return destination page to free_pages"),
                ("demotion leaves destination in free_pages",
                 "        self.cache.pin(checkpoint)?;\n        let count = destinations.len();\n        for &dst in &destinations {\n            self.remove_free_page(dst);\n        }\n        let pairs = sources\n            .into_iter()\n            .take(count)\n            .zip(destinations)\n            .collect();\n        Ok(Some(KvPageMigrationPlan {\n            checkpoint,\n            pairs,\n            required_fence,\n        }))\n    }\n    /// Completes a device-VRAM-to-host-VMM",
                 "        self.cache.pin(checkpoint)?;\n        let count = destinations.len();\n        for &dst in &destinations {\n            let _ = dst;\n        }\n        let pairs = sources\n            .into_iter()\n            .take(count)\n            .zip(destinations)\n            .collect();\n        Ok(Some(KvPageMigrationPlan {\n            checkpoint,\n            pairs,\n            required_fence,\n        }))\n    }\n    /// Completes a device-VRAM-to-host-VMM",
                 "reserved destination still in free_pages"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/server/runtime.rs",
                "server::runtime::phase_tests::async_kv_migration_promotes_and_proactively_demotes_under_continuous_active_load",
                [
                    ("proactive demotion ignores exhaustion",
                     "            || self.proactive_demotion_exhausted\n",
                     "",
                     "proactive demotion rescanned the prefix tree without worker progress"),
                    ("proactive demotion never records exhaustion",
                     "            self.proactive_demotion_exhausted = true;\n",
                     "",
                     "proactive demotion rescanned the prefix tree without worker progress"),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/cache.rs", CHECKS[7][1], [
                ("unbounded endpoint leaf eviction",
                 """                        let cost_ns = if role_preserving
                            || (node.child_count == 0
                                && node.role == RetentionRole::Endpoint
                                && node.parent.is_some())
                        {
                            0
                        } else {
                            self.age_discounted_protected_cost_ns(node, rank)
                        };""",
                 "                        let cost_ns = 0;",
                 "short terminal endpoint must not evict a larger protected anchor leaf"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler/checkpoints.rs", CHECKS[7][1], [
                ("deferred prefill terminal capture bypass",
                 "        if request.deferred_prefill {\n            return Ok(None);\n        }",
                 "        if false {\n            return Ok(None);\n        }",
                 "deferred prefill must refuse terminal capture"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", CHECKS[7][1], [
                ("deferred prefill small cut bypass",
                 "        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {\n"
                 "            return if request.deferred_prefill {\n"
                 "                GraphKind::TerminalPrefill\n"
                 "            } else {\n"
                 "                GraphKind::Prefill\n"
                 "            };\n"
                 "        }\n"
                 "        if needs_terminal {\n"
                 "            GraphKind::TerminalPrefill\n"
                 "        } else {\n"
                 "            GraphKind::Prefill\n"
                 "        }\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion_from(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        start: usize,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {\n"
                 "            return false;\n"
                 "        }\n"
                 "        let next_stop = cut\n"
                 "            .unwrap_or(request.prompt_tokens)\n"
                 "            .min(request.prefill_limit())\n"
                 "            .min(request.prompt_tokens);\n"
                 "        let remaining = next_stop.saturating_sub(start);\n"
                 "        if remaining == 0 {\n"
                 "            return false;\n"
                 "        }\n"
                 "        if request.deferred_prefill {\n"
                 "            let Some(&max_terminal) = self.terminal_prefill_catalog.last() else {\n"
                 "                return false;\n"
                 "            };\n"
                 "            return self.prefill_work_from(request, start, max_terminal, cut) >= remaining;\n"
                 "        }",
                 "        if self.terminal_prefill_catalog.binary_search(&capacity).is_err() {\n"
                 "            return GraphKind::Prefill;\n"
                 "        }\n"
                 "        if needs_terminal {\n"
                 "            GraphKind::TerminalPrefill\n"
                 "        } else {\n"
                 "            GraphKind::Prefill\n"
                 "        }\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        self.prefill_requires_terminal_completion_from(request, Self::prefill_cursor(request), cut)\n"
                 "    }\n\n"
                 "    pub(super) fn prefill_requires_terminal_completion_from(\n"
                 "        &self,\n"
                 "        request: &LiveRequest,\n"
                 "        start: usize,\n"
                 "        cut: Option<usize>,\n"
                 "    ) -> bool {\n"
                 "        if request.prompt_logprobs || self.terminal_prefill_catalog.is_empty() {\n"
                 "            return false;\n"
                 "        }\n"
                 "        let next_stop = cut\n"
                 "            .unwrap_or(request.prompt_tokens)\n"
                 "            .min(request.prefill_limit())\n"
                 "            .min(request.prompt_tokens);\n"
                 "        let remaining = next_stop.saturating_sub(start);\n"
                 "        if remaining == 0 {\n"
                 "            return false;\n"
                 "        }",
                 "deferred prefill must schedule TerminalPrefill before capturing a boundary checkpoint"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/cache_memory.rs",
                "scheduler::cache_memory::tests::retain_snapshot_preserves_in_flight_and_protected_checkpoints_on_early_finish_and_preempt",
                [
                    ("immediate=false retain_snapshot eviction loop",
                     "        let Some(quote) = self.quote_snapshots_with_budget(1, 0, rank, protected_token_budget)\n"
                     "        else {\n"
                     "            return Ok(None);\n"
                     "        };\n"
                     "        Ok(self\n"
                     "            .apply_fresh_snapshot_quote(&quote)?\n"
                     "            .first()\n"
                     "            .copied())",
                     "        loop {\n"
                     "            if let Some(id) = self.reserve_snapshot(0) {\n"
                     "                return Ok(Some(id));\n"
                     "            }\n"
                     "            let evicted = self.evict(EvictionTarget { pages: 0, snapshots: 1 });\n"
                     "            let update = self.cache.advance_completed(self.completed)?;\n"
                     "            self.apply_completion(update);\n"
                     "            if evicted.retired.is_empty() {\n"
                     "                return Ok(None);\n"
                     "            }\n"
                     "        }",
                     "in-flight checkpoints must not be evicted to retain a terminal snapshot"),
                ],
            )
            # Confirm Observed.tla + AllowedEdge reject a DispatchRing edge that trips a sticky safety flag.
            bad_edge = (
                "DISPATCH_RING_EDGE "
                "[[2, 1, 1, 0, 0, 0, 3, 1, 1, 3, 1, 2, 0, 0, 2, 2, 1, 0, 0, 1, 0, 1, 0, 0], "
                "[1, 3, 0], "
                "[3, 1, 1, 0, 0, 1, 3, 1, 1, 3, 1, 2, 0, 0, 2, 2, 1, 1, 0, 1, 0, 1, 0, 0]]\n"
            )
            try:
                check_observations(bad_edge, directory, args.java, jar, "DispatchRing", "DISPATCH_RING_EDGE ", 24)
            except subprocess.CalledProcessError as failure:
                if "Invariant SlotReuseSafe is violated" not in failure.output and "Invariant Corresponds is violated" not in failure.output:
                    raise RuntimeError("observed-edge safety check failed for an unexpected reason") from failure
                print("Detected observed-edge safety violation: DispatchRing SlotReuseSafe", flush=True)
            else:
                raise RuntimeError("Observed.tla / AllowedEdge missed DispatchRing SlotReuseSafe violation")
            check_mutations(cargo, ROOT / "helios/src/offload/transfer.rs", CHECKS[3][1], [
                ("premature transfer aggregation", "if pending.remaining > 0 {", "if pending.remaining > 1 {",
                 "accepted rank replies must retain pending ownership until the final reply"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/offload/copy_gate.rs",
                "offload::copy_gate::tests::sparse_urgent_restores_do_not_reset_background_peer_streak",
                [
                    ("urgent wave resets background peer streak",
                     "        self.urgent_peer_streak = 0;\n"
                     "        if bg_ready {",
                     "        self.urgent_peer_streak = 0;\n"
                     "        self.background_peer_streak = 0;\n"
                     "        if bg_ready {",
                     "arming UrgentOffload must not reset background_peer_streak"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/offload/copy_gate.rs",
                "offload::copy_gate::tests::sustained_urgent_restores_do_not_starve_background_or_emergency_unpin",
                [
                    ("background wave blocked by urgent waiters despite aging",
                     "            if bg_ready && bg_aged_out {\n"
                     "                self.arm_background_wave();",
                     "            if false {\n"
                     "                self.arm_background_wave();",
                     "background must earn a bounded wave under sustained urgent waiters"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/offload/copy_gate.rs",
                "execution::threaded::coordinator_tests::copy_engine_gate_poisons_on_post_commit_local_submit_failure_and_undrained_close",
                [
                    ("skip poison on post-commit submit error",
                     "                if poison_on_error(target) && (guard.is_some() || !self.guards.is_empty()) {\n"
                     "                    self.poison(error.to_string());\n"
                     "                }",
                     "                let _ = poison_on_error(target);",
                     "CopyEngineGate must be terminally poisoned before PeerGraphGuard drops on post-commit error"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/offload/copy_gate.rs",
                "execution::threaded::coordinator_tests::undrained_coordinator_close_poisons_copy_engine_gate_instead_of_clearing",
                [
                    ("clear leases without poisoning on undrained close",
                     "        if shutdown.drained {\n"
                     "            self.clear();\n"
                     "        } else {",
                     "        if true {\n"
                     "            self.clear();\n"
                     "        } else {",
                     "waiting offload must fail with poisoned error on undrained close"),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/server/runtime.rs", CHECKS[6][1], [
                ("unread response admission", "_capacity: Some(capacity.clone()),\n                admission: admitted,",
                 "_capacity: None,\n                admission: admitted,",
                 "retained output lost its admission reservation"),
                ("unfinished producer admission", "_capacity: Some(capacity.clone()),\n                arrival_ns:",
                 "_capacity: None,\n                arrival_ns:",
                 "retained output lost its admission reservation"),
                ("generation group admission", ".try_acquire_many_owned(count)",
                 ".try_acquire_many_owned(1)", "retained output lost its admission reservation"),
                ("undersized response queue", "async_mpsc::channel(event_capacity);",
                 "async_mpsc::channel(2);", "response queue must cover its complete output allowance"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/server/runtime.rs",
                "server::runtime::phase_tests::tml_frame_guard_preemption_coincident_with_one_shot_mask_does_not_crash_worker",
                [
                    (
                        "unguarded one-shot mask clear on preemption",
                        "                    let skip_clear = live.error_code.is_some()\n"
                        "                        || live.preempted()\n"
                        "                        || matches!(live.phase, RequestPhase::Finishing);",
                        "                    let skip_clear = false;",
                        "preempted one-shot mask request must not schedule a one-shot park",
                    ),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/scheduler.rs", CHECKS[5][1], [
                ("physical pending capacity", "lane.tokens.min(self.packed_token_capacity)", "lane.tokens",
                 "pending speculative advance must use physical capacity"),
                ("full lane reservation", "let pages = self.pages_through(request, through);",
                 "let pages = self.pages_through(request, lane.start_position + step.lane_advance_ceiling(lane) as u64);",
                 "queued lane must retain full target and draft page reservation"),
            ])
            check_mutations(cargo, ROOT / "helios/src/scheduler/checkpoints.rs", CHECKS[7][1], [
                ("dropped multi-chunk budgeted-anchor fallback",
                 "accounting.budgeted_anchor = Some((raw_anchor, request.prompt_tokens, chosen));",
                 "accounting.budgeted_anchor = None;",
                 "multi-chunk prefill must retain budgeted-anchor prompt-end fallback"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/checkpoints.rs",
                "scheduler::checkpoints::tests::defer_uneconomical_anchor_retains_deferred_prompt_end_across_multi_chunk_prefill",
                [
                    (
                        "dropped multi-chunk deferred-anchor latch",
                        "                } else if request.defer_uneconomical_anchor\n"
                        "                    && request.prefix_tokens != raw_anchor as u64\n"
                        "                    && let Some((latched_raw, latched_prompt, chosen)) =\n"
                        "                        accounting.budgeted_anchor\n"
                        "                    && latched_raw == raw_anchor\n"
                        "                    && latched_prompt == request.prompt_tokens\n"
                        "                {\n"
                        "                    (chosen, 0)\n",
                        "                } else if false {\n                    (raw_anchor, 0)\n",
                        "chunk after raw_anchor must preserve deferred anchor latch",
                    ),
                ],
            )
            check_mutations(cargo, ROOT / "helios/src/async_transfer/scheduler.rs", CHECKS[8][1], [
                ("unconfirmed async transfer drain",
                 "if stream_drained\n                    && self.inflight_io.is_empty()\n                    && self.inflight_dma.is_empty()\n                    && self.inflight_d2h.is_empty()\n                {\n                    self.state = ChannelState::Stopped;",
                 "if true\n                {\n                    self.state = ChannelState::Stopped;",
                 "unconfirmed drain must not complete into Stopped"),
                ("unconfirmed async transfer pause",
                 "if stream_drained\n                    && self.inflight_io.is_empty()\n                    && self.inflight_dma.is_empty()\n                    && self.inflight_d2h.is_empty()\n                {\n                    self.state = ChannelState::Idle;",
                 "if true\n                {\n                    self.state = ChannelState::Idle;",
                 "unconfirmed pause drain must not return to Idle"),
                ("exceeded background DMA cap",
                 "if prio.is_background() && (dem_active || bg_used >= self.max_bg_dma) {",
                 "if false {",
                 "background DMA depth exceeded cap"),
                ("ignored queued background bounce residency",
                 "let bg_bounce_used = self.bg_bounce_held();",
                 "let bg_bounce_used = self.bg_bounce_in_io();",
                 "background bounce residency exceeded cap"),
                ("leaked bounce slot on drain",
                 "if let Some(slot) = op.bounce_slot() {\n                            self.free_bounce_slots.push(slot);\n                        }",
                 "let _ = op.bounce_slot();",
                 "bounce slot conservation violated"),
                ("failed drain allowed memory release",
                 "matches!(self.state, ChannelState::Idle | ChannelState::Stopped)",
                 "matches!(self.state, ChannelState::Idle | ChannelState::Stopped | ChannelState::FailedDrain)",
                 "failed drain must retain pinned memory"),
                ("failed io signaled success cookie",
                 "                    signal_value: completion_error_sentinel(ErrorCode::IoFailure),",
                 "                    signal_value: op.signal_value,",
                 "failed transfer must signal error sentinel, not success value"),
                ("failed dma signaled success cookie",
                 "                completion_error_sentinel(ErrorCode::CudaFailure)\n            },\n            error: if ok {\n                ErrorCode::Ok\n            } else {\n                ErrorCode::CudaFailure\n            },\n            bytes_disk_to_host: 0,\n            bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },",
                 "                op.signal_value\n            },\n            error: if ok {\n                ErrorCode::Ok\n            } else {\n                ErrorCode::CudaFailure\n            },\n            bytes_disk_to_host: 0,\n            bytes_host_to_dev: if ok && !op.from_disk { op.nbytes } else { 0 },",
                 "failed transfer must signal error sentinel, not success value"),
                ("faulted dma freed bounce slot early",
                 "        let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;",
                 "        let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        if let Some(slot) = op.bounce_slot.take() { self.free_bounce_slots.push(slot); }",
                 "faulted DMA must retain inflight and bounce ownership"),
                ("unflushed io completed ok before flush",
                 "        if ok && !self.inflight_io[pos].flushed {\n            return None;\n        }",
                 "        if false && ok && !self.inflight_io[pos].flushed {\n            return None;\n        }",
                 "unflushed IO must not complete with ok=true before kernel submission"),
                ("hardware-signaled faulted dma clobbered completion slot",
                 "        let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        let completion_slot = if hardware_signaled {\n            None\n        } else {\n            op.completion_slot\n        };",
                 "        let op = self.inflight_dma.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        let completion_slot = op.completion_slot;",
                 "hardware-signaled faulted DMA must not overwrite live/reused completion slot"),
                ("inflight d2h allowed stopped drain",
                 "                if stream_drained\n                    && self.inflight_io.is_empty()\n                    && self.inflight_dma.is_empty()\n                    && self.inflight_d2h.is_empty()\n                {\n                    self.state = ChannelState::Stopped;",
                 "                if stream_drained\n                    && self.inflight_io.is_empty()\n                    && self.inflight_dma.is_empty()\n                {\n                    self.state = ChannelState::Stopped;",
                 "unconfirmed drain must not complete into Stopped"),
                ("hardware-signaled faulted d2h clobbered completion slot",
                 "        let op = self.inflight_d2h.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        let completion_slot = if hardware_signaled {\n            None\n        } else {\n            op.completion_slot\n        };",
                 "        let op = self.inflight_d2h.iter_mut().find(|op| op.op_id == op_id)?;\n        if op.faulted {\n            return None;\n        }\n        op.faulted = true;\n        op.hardware_signaled = hardware_signaled;\n        let completion_slot = op.completion_slot;",
                 "hardware-signaled faulted D2H must not overwrite live/reused completion slot"),
            ])
            check_mutations(
                cargo,
                ROOT / "helios/src/server/runtime.rs",
                "server::runtime::phase_tests::worker_complete_and_health_fail_active_request_on_faulted_async_transfer",
                [
                    ("worker complete skipped async transfer health check",
                     "        // Reject completions if an async weight-transfer channel faulted during or before replay\n"
                     "        // so outputs computed over stale or invalidated VRAM weights are never published.\n"
                     "        self.check_async_transfers()?;",
                     "        let _ = &self.metrics;",
                     "Worker::complete must fail when an async transfer channel faulted"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/execution/manifest.rs",
                "execution::parallel::socket_tests::peer_rank_async_transfer_fault_aborts_before_sending_complete",
                [
                    ("manifest skipped per-rank async transfer health check",
                     "    pub fn check_async_transfers(&self) -> Result<()> {\n"
                     "        if let Some(health) = &self.async_transfers {\n"
                     "            health.check()?;\n"
                     "        }\n"
                     "        Ok(())\n"
                     "    }",
                     "    pub fn check_async_transfers(&self) -> Result<()> {\n"
                     "        let _ = &self.async_transfers;\n"
                     "        Ok(())\n"
                     "    }",
                     "expected coordinator error, got completion"),
                ],
            )
            cargo_rc = ["cargo", "test", "--locked", "--manifest-path", "helios/Cargo.toml", "--lib",
                        "--features", "runtime-core,server"]
            if args.target_dir:
                cargo_rc.extend(["--target-dir", str(args.target_dir.resolve())])
            check_mutations(
                cargo_rc,
                ROOT / "helios/src/async_transfer/worker.rs",
                "async_transfer::worker::unit_tests::worker_main_cpu_tests::worker_main_fail_stop_drain_broadcasts_sentinels_for_queued_inflight_and_dma_ops",
                [
                    ("fail-stop drain skipped fatal sentinel broadcast",
                     "    if let Some(code) = latched_fatal_error() {\n"
                     "        let _ = broadcast_fatal_sentinel(code, &pending_d2h_events, &mut fatal_sentinel_broadcast);\n"
                     "    }",
                     "    if let Some(_code) = latched_fatal_error() {\n"
                     "        fatal_sentinel_broadcast = true;\n"
                     "    }",
                     "device completion slot"),
                ],
            )
            check_mutations(
                cargo_rc,
                ROOT / "helios/src/async_transfer/worker.rs",
                "async_transfer::worker::unit_tests::worker_main_cpu_tests::async_transfer_runtime_pause_and_resume_uses_finish_pause_without_stopped_glitch",
                [
                    ("worker pause fell back to finish_drain",
                     "    let pause = args.drain_mode.load(Ordering::Acquire) == DRAIN_PAUSE && !has_fatal_error();",
                     "    let pause = false;",
                     "Stopped"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/model/packing.rs",
                "model::tests::packed_prefill_contract_validation_and_multi_lane_packing",
                [
                    ("packed prefill image lane bypass",
                     "                if live.image_slot.is_some() {\n"
                     "                    return Err(\"packed prefill graph does not support image-conditioned lanes\".into());\n"
                     "                }",
                     "                if false {\n"
                     "                    return Err(\"packed prefill graph does not support image-conditioned lanes\".into());\n"
                     "                }",
                     "packed prefill must reject image-conditioned lanes"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/model/packing.rs",
                "model::tests::audio_encode_packing_rejects_scalar_packed_prefill_and_validates_prompt_data",
                [
                    ("packed prefill audio lane bypass",
                     "                if live.audio_slot.is_some() {\n"
                     "                    return Err(\"packed prefill graph does not support audio-conditioned lanes\".into());\n"
                     "                }",
                     "                if false {\n"
                     "                    return Err(\"packed prefill graph does not support audio-conditioned lanes\".into());\n"
                     "                }",
                     "packed prefill must reject audio-conditioned lanes"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                "scheduler::policy_tests::audio_encode_lifecycle_guards_ttft_and_packed_prefill_exclusion",
                [
                    ("assign_audio_input once-only guard bypass",
                     "        if request.last_use != Fence(0)\n"
                     "            || request.audio_encode_pending\n"
                     "            || request.audio_slot.is_some()\n"
                     "        {",
                     "        if false {",
                     "assign_audio_input must enforce its once-only guard"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/policy.rs",
                "scheduler::policy_tests::audio_encode_lifecycle_guards_ttft_and_packed_prefill_exclusion",
                [
                    ("following_kind audio_encode_pending guard bypass",
                     "                if r.audio_encode_pending && kind != GraphKind::AudioEncode {\n"
                     "                    return None;\n"
                     "                }",
                     "                if false {\n"
                     "                    return None;\n"
                     "                }",
                     "following_kind must withhold Prefill while audio_encode_pending is true"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/execution/transport.rs",
                "execution::tests::decode_records_scopes_nonzero_reserved_to_active_audio_lanes_and_validates_sample_bounds",
                [
                    ("validate_audio_output_samples upper bound bypass",
                     "        if count > max_samples {\n"
                     "            return Err(Error::execution(\n"
                     "                ExecutionError::Completion,\n"
                     "                \"audio output_samples exceeds declared AUDIO_PCM_F32 capacity\",\n"
                     "            ));\n"
                     "        }",
                     "        if false {\n"
                     "            return Err(Error::execution(\n"
                     "                ExecutionError::Completion,\n"
                     "                \"audio output_samples exceeds declared AUDIO_PCM_F32 capacity\",\n"
                     "            ));\n"
                     "        }",
                     "validate_audio_output_samples must enforce max_samples"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                "model::tests::packed_prefill_contract_validation_and_multi_lane_packing",
                [
                    ("packed prefill aggregate token cap bypass",
                     "                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))\n"
                     "                    .is_none_or(|sum| sum > self.packed_token_capacity)",
                     "                    .try_fold(0usize, |sum, lane| sum.checked_add(lane.tokens))\n"
                     "                    .is_none()",
                     "packed prefill must enforce aggregate packed token capacity"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                "scheduler::lifecycle_tests::packed_prefill_scheduler_matches_lifecycle_model",
                [
                    ("packed prefill non-terminal classification bypass",
                     "        if batch <= 1 {\n"
                     "            self.is_non_terminal_prefill(kind, capacity)\n"
                     "        } else {\n"
                     "            kind == GraphKind::Prefill\n"
                     "                && self\n"
                     "                    .packed_prefill_catalog\n"
                     "                    .binary_search_by_key(\n"
                     "                        &(GraphKind::TerminalPrefill as u8, batch, capacity, packed),\n"
                     "                        |&(k, b, w, p)| (k as u8, b, w, p),\n"
                     "                    )\n"
                     "                    .is_ok()\n"
                     "        }",
                     "        if batch <= 1 {\n"
                     "            self.is_non_terminal_prefill(kind, capacity)\n"
                     "        } else {\n"
                     "            false\n"
                     "        }",
                     "missing packed-prefill lifecycle coverage"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/checkpoints.rs",
                "scheduler::policy_tests::packed_prefill_multi_lane_checkpoint_captures_and_anchor_waiting",
                [
                    ("packed prefill cumulative snapshot pool advance bypass",
                     "                if let Some(committed) = committed_quote {\n"
                     "                    pool.apply_quote(&committed);\n"
                     "                }",
                     "                let _ = committed_quote;",
                     "packed prefill lanes must reserve disjoint snapshots without storage skips"),
                    ("packed prefill anchor wait_snapshots bypass",
                     "                    && self.pending_resources(self.decode_growth_pages(), plan.wait_snapshots)",
                     "                    && self.pending_resources(self.decode_growth_pages(), 1)",
                     "retiring only a KV page must not trigger anchor wait for a 2nd snapshot"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/cache_memory.rs",
                "scheduler::policy_tests::packed_prefill_multi_lane_checkpoint_captures_and_anchor_waiting",
                [
                    ("snapshot quote pool eviction advance bypass",
                     "        for &id in &quote.victims {\n"
                     "            let _ = self.cache.evict_checkpoint(id);\n"
                     "        }",
                     "        let _ = &quote.victims;",
                     "self.free_snapshots.remove(&id)"),
                    ("snapshot quote pool alias backing accounting bypass",
                     "                    if let Some(slot) = self.backing.get_mut(page as usize)\n"
                     "                        && *slot\n"
                     "                    {\n"
                     "                        *slot = false;\n"
                     "                        if (page as usize) < self.scheduler.writable_page_limit() {\n"
                     "                            self.available_pages -= 1;\n"
                     "                        }\n"
                     "                    }",
                     "                    let _ = page;",
                     "lane 1 must see lane 0's aliased backing consumption and cp1's retained refs under growth pressure 6"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/diffusion.rs",
                "scheduler::diffusion::lifecycle_tests::diffusion_scheduler_matches_lifecycle_model",
                [
                    ("diffusion out-of-order completion guard bypass",
                     "        if self.submissions.first_key_value().map(|(next, _)| *next) != Some(fence) {\n"
                     "            return Err(\"completion fence must match the oldest submitted step\".into());\n"
                     "        }",
                     "        if !self.submissions.contains_key(&fence) {\n"
                     "            return Err(\"completion fence must match the oldest submitted step\".into());\n"
                     "        }",
                     "out-of-order completion accepted"),
                    ("diffusion stale generation completion guard bypass",
                     "                || record.generation != lane.generation as i64\n"
                     "                || record.submission_sequence != fence.0 as i64",
                     "                || record.submission_sequence != fence.0 as i64",
                     "stale generation completion accepted"),
                    ("diffusion retirement last_use fence guard bypass",
                     "        let waiting = req.last_use > completed || rgb_owner_matches;",
                     "        let waiting = false;",
                     "queued lane lost slot ownership before completion"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/cache_memory.rs",
                "scheduler::reclaimed_masking_lifecycle_tests::reclaimed_page_masking_matches_model",
                [
                    ("released aliased page omitted from free_pages",
                     "                if *count == 0 {\n"
                     "                    self.stats.snapshot_backing_pages -= 1;\n"
                     "                    assert!(self.insert_free_page(PageId(page)));\n"
                     "                }",
                     "                if *count == 0 {\n"
                     "                    self.stats.snapshot_backing_pages -= 1;\n"
                     "                    let _ = page;\n"
                     "                }",
                     "released snapshot-aliased page must return directly to free_pages"),
                    ("reserved aliased page retained in free_pages",
                     "                self.remove_free_page(PageId(page));\n"
                     "                if self.page_snapshot_refs[page as usize] == 0 {",
                     "                let _ = page;\n"
                     "                if self.page_snapshot_refs[page as usize] == 0 {",
                     "snapshot-aliased page must be removed from free_pages"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler.rs",
                "scheduler::tests::pipelined_errored_prefill_drains_without_resurrection",
                [
                    ("pipelined errored completion resurrection bypass",
                     "                        let errored = record.status == 3 || request.error_code.is_some();",
                     "                        let errored = record.status == 3;",
                     "must not resurrect errored request"),
                ],
            )
            check_mutations(
                cargo,
                ROOT / "helios/src/scheduler/rounds.rs",
                "scheduler::policy_tests::pipelined_decode_and_speculative_error_drains_cleanly_without_forecast_pollution",
                [
                    ("draining errored speculative forecast pollution bypass",
                     "            if !matches!(record.status, 1 | 2)\n"
                     "                || vector.emitted_count == 0\n"
                     "                || !self.request(lane.request).is_ok_and(|r| r.error_code.is_none())\n"
                     "            {\n"
                     "                continue;\n"
                     "            }",
                     "            if !matches!(record.status, 1 | 2)\n"
                     "                || vector.emitted_count == 0\n"
                     "                || self.request(lane.request).is_err()\n"
                     "            {\n"
                     "                continue;\n"
                     "            }",
                     "draining errored speculative lane must not pollute forecast population"),
                ],
            )
            restored_bin = build_test_binary(cargo)
            run_observed_checks(restored_bin, directory, args.java, jar, args.jobs)


if __name__ == "__main__":
    main()
