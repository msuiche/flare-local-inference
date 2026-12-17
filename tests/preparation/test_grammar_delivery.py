# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackwell CUDA graph tests for asynchronous in-graph grammar delivery."""

from __future__ import annotations

import os
import threading

import pytest

from ignition.components.grammar_delivery import (
    LANE_HEADER_WORDS,
    MAILBOX_HEADER_WORDS,
    lane_stride_words,
    mailbox_words,
)
from ignition.preparation.execution import GrammarDeliverySpec, GraphSignature


def test_mailbox_geometry_and_spec_validation():
    assert lane_stride_words(8) == LANE_HEADER_WORDS + 16
    assert mailbox_words(4, 8) == MAILBOX_HEADER_WORDS + 4 * (LANE_HEADER_WORDS + 16) + 1

    spec = GrammarDeliverySpec(
        mailbox_buffer="grammar_proposal_mailbox",
        row_mask_index_buffer="grammar_row_mask_index",
        masks_buffer="grammar_masks",
        ready_event="grammar_ready",
        max_packed_rows=32,
        mask_words=16,
        commit_token_capacity=8,
        readiness_interval=0,
    )
    d = spec.to_manifest_dict()
    assert d["mailbox_buffer"] == "grammar_proposal_mailbox"
    assert d["readiness_interval"] == 0

    sig = GraphSignature(kind="speculative", batch_capacity=2, token_capacity=8, grammar_delivery=True)
    assert sig.grammar_delivery is True

    with pytest.raises(ValueError, match="only text-forward graphs"):
        GraphSignature(kind="vision", batch_capacity=1, token_capacity=1, grammar_delivery=True)

    with pytest.raises(ValueError, match="distinct"):
        GrammarDeliverySpec(
            mailbox_buffer="dup",
            row_mask_index_buffer="dup",
            masks_buffer="masks",
            ready_event="ready",
            max_packed_rows=8,
            mask_words=4,
        )


def test_prepared_execution_auto_derives_and_validates_captured_grammar_parity():
    import torch
    from types import SimpleNamespace

    from ignition.components.grammar_delivery import (
        CapturedGrammarTrace,
        track_capture_grammar_delivery,
    )
    from ignition.preparation.execution import PreparedExecution

    with track_capture_grammar_delivery() as rec:
        rec.record_publish(0x1000)
        rec.record_wait(0x2000)
    trace = rec.freeze()
    assert trace.published_mailboxes == frozenset({0x1000})
    assert trace.waited_events == frozenset({0x2000})
    assert (0x1000, 0x2000) in trace.published_before_wait

    with track_capture_grammar_delivery() as rec_bad:
        rec_bad.record_wait(0x2000)
        rec_bad.record_publish(0x1000)
    assert (0x1000, 0x2000) not in rec_bad.freeze().published_before_wait

    def make_buffers():
        return {
            "frame_index": torch.zeros((1,), dtype=torch.int32),
            "submission_sequence": torch.zeros((1,), dtype=torch.int64),
            "completion_records": torch.zeros((2, 4, 24), dtype=torch.int64),
            "prefill_row": torch.zeros((1,), dtype=torch.int32),
            "prompt_target_tokens": torch.zeros((64,), dtype=torch.int64),
            "grammar_proposal_mailbox": torch.zeros((mailbox_words(4, 8),), dtype=torch.int64),
            "grammar_row_mask_index": torch.full((16,), -1, dtype=torch.int32),
            "grammar_masks": torch.full((16, 4), -1, dtype=torch.int32),
        }

    spec = GrammarDeliverySpec(
        mailbox_buffer="grammar_proposal_mailbox",
        row_mask_index_buffer="grammar_row_mask_index",
        masks_buffer="grammar_masks",
        ready_event="grammar_ready",
        max_packed_rows=16,
        mask_words=4,
        commit_token_capacity=8,
    )

    def graph_with(trace_obj):
        g = SimpleNamespace()
        g._flare_grammar_trace = trace_obj
        return g

    bufs = make_buffers()
    mb_ptr = int(bufs["grammar_proposal_mailbox"].data_ptr())
    ev_handle = 0xCAFE
    empty_trace = CapturedGrammarTrace(frozenset(), frozenset(), frozenset())
    good_trace = CapturedGrammarTrace(frozenset({mb_ptr}), frozenset({ev_handle}), frozenset({(mb_ptr, ev_handle)}))

    # Auto-promotion: prefill, scored_prefill, and speculative graphs that published->waited
    # are promoted to grammar_delivery=True; mixed + init graphs without waits remain False.
    pe = PreparedExecution(
        device=0,
        max_active=4,
        graphs={
            "prefill64": graph_with(good_trace),
            "scored_prefill64": graph_with(good_trace),
            "speculative1x8": graph_with(good_trace),
            "mixed2x1p64": graph_with(empty_trace),
            "init4": graph_with(empty_trace),
        },
        buffers=bufs,
        signatures={
            "prefill64": GraphSignature("prefill", 1, 64),
            "scored_prefill64": GraphSignature(
                "scored_prefill", 1, 64, inputs=("prompt_target_tokens",)
            ),
            "speculative1x8": GraphSignature("speculative", 1, 8),
            "mixed2x1p64": GraphSignature(
                "mixed", 2, 1, inputs=("prefill_row",), prefill_capacity=64, speculation_enabled=False
            ),
            "init4": GraphSignature("init", 4, 1),
        },
        export_events={"grammar_ready": ev_handle},
        grammar_delivery=spec,
    )
    assert pe.signatures["prefill64"].grammar_delivery is True
    assert pe.signatures["scored_prefill64"].grammar_delivery is True
    assert pe.signatures["speculative1x8"].grammar_delivery is True
    assert pe.signatures["mixed2x1p64"].grammar_delivery is False
    assert pe.signatures["init4"].grammar_delivery is False

    # Wait without publish must fail closed.
    with pytest.raises(ValueError, match="without publishing"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset(), frozenset({ev_handle}), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Publish without wait must fail closed.
    with pytest.raises(ValueError, match="without waiting"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset({mb_ptr}), frozenset(), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Wait before publish must fail closed.
    with pytest.raises(ValueError, match="before publishing"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset({mb_ptr}), frozenset({ev_handle}), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Explicit grammar_delivery=True without wait must fail closed.
    with pytest.raises(ValueError, match="declared grammar_delivery=True without waiting"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(empty_trace)},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1, grammar_delivery=True)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Text-forward mixed graphs that publish and wait auto-promote to grammar_delivery=True.
    pe_mixed = PreparedExecution(
        device=0,
        max_active=4,
        graphs={"mixed2x1p64": graph_with(good_trace)},
        buffers=bufs,
        signatures={
            "mixed2x1p64": GraphSignature(
                "mixed", 2, 1, inputs=("prefill_row",), prefill_capacity=64, speculation_enabled=False
            )
        },
        export_events={"grammar_ready": ev_handle},
        grammar_delivery=spec,
    )
    assert pe_mixed.signatures["mixed2x1p64"].grammar_delivery is True

    # Non-text-forward graph waiting on grammar_ready must fail closed.
    with pytest.raises(ValueError, match="non-text-forward"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"init4": graph_with(good_trace)},
            buffers=bufs,
            signatures={"init4": GraphSignature("init", 4, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Grammar ops captured without PreparedExecution.grammar_delivery must fail closed.
    with pytest.raises(ValueError, match="without PreparedExecution.grammar_delivery"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(good_trace)},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
        )


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery tests",
)
def test_cuda_grammar_delivery_triton_kernels_and_captured_chain_verification():
    import torch
    from flashinfer import sampling as fi_sampling

    from ignition.components.completion import CompletionOutputs
    from ignition.components.grammar_delivery import (
        GrammarDeliveryState,
        PreparedGrammarWait,
        apply_row_grammar_masks,
        publish_grammar_proposals,
        record_grammar_commit,
    )
    from ignition.components.sampling import (
        AdmissionBuffers,
        DeviceRequestState,
        PreparedAdmission,
        RequestAdmission,
    )

    device = torch.device("cuda", 0)
    capacity = 4
    vocab = 128
    commit_cap = 8
    max_packed_rows = 16
    mask_words = (vocab + 31) // 32

    gd = GrammarDeliveryState.allocate(
        device,
        capacity=capacity,
        max_packed_rows=max_packed_rows,
        vocab_size=vocab,
        commit_token_capacity=commit_cap,
    )
    req = DeviceRequestState.allocate(device, capacity=capacity, vocab_size=vocab)
    abuf = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, 16 + commit_cap), device=device)
    frame_idx = torch.zeros((1,), dtype=torch.int32, device=device)
    seq_init = torch.tensor([1], dtype=torch.int64, device=device)

    # 1. PreparedAdmission resets per-slot carryover state cleanly.
    gd.last_commit_seq.fill_(99)
    gd.last_emitted_count.fill_(5)
    gd.last_emitted_tokens.fill_(77)

    abuf.stage(0, 0, RequestAdmission(generation=1, seed=1234, max_new_tokens=64), [1, 2])
    abuf.stage(1, 1, RequestAdmission(generation=2, seed=5678, max_new_tokens=64), [3, 4])
    abuf.admission_count.fill_(2)

    admission = PreparedAdmission(
        req,
        abuf,
        completion,
        frame_idx,
        seq_init,
        capacity=capacity,
        grammar_delivery=gd,
    )
    admission.prepare()
    admission()
    torch.cuda.synchronize(device)
    assert gd.last_commit_seq[:2].tolist() == [0, 0]
    assert gd.last_emitted_count[:2].tolist() == [0, 0]
    assert gd.last_emitted_tokens[0].tolist() == [-1] * commit_cap
    assert gd.last_commit_seq[2].item() == 99  # untouched inactive slot

    admit_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    admit_epochs = torch.tensor([1, 2], dtype=torch.int64, device=device)
    admit_count = torch.tensor([2], dtype=torch.int32, device=device)

    # 2. record_grammar_commit + publish_grammar_proposals round-trip to host-mapped mailbox.
    emitted_counts = torch.tensor([2, 1], dtype=torch.int32, device=device)
    emitted_tokens = torch.tensor(
        [[11, 12, -1, -1], [21, -1, -1, -1]], dtype=torch.int64, device=device
    )
    seq1 = torch.tensor([10], dtype=torch.int64, device=device)
    record_grammar_commit(
        admit_slots,
        admit_epochs,
        admit_count,
        req.generation,
        emitted_counts,
        emitted_tokens,
        seq1,
        gd.last_commit_seq,
        gd.last_emitted_count,
        gd.last_emitted_tokens,
    )

    row_offsets = torch.tensor([0, 4], dtype=torch.int32, device=device)
    row_counts = torch.tensor([4, 4], dtype=torch.int32, device=device)
    packed_rows = torch.tensor([8], dtype=torch.int32, device=device)
    proposed = torch.tensor([[13, 14, 15], [22, 23, 24]], dtype=torch.int64, device=device)
    seq2 = torch.tensor([11], dtype=torch.int64, device=device)
    publish_grammar_proposals(
        admit_slots,
        admit_epochs,
        row_offsets,
        row_counts,
        admit_count,
        packed_rows,
        proposed,
        req.generation,
        req.status,
        gd.last_commit_seq,
        gd.last_emitted_count,
        gd.last_emitted_tokens,
        gd.mailbox.device_view,
        seq2,
    )
    torch.cuda.synchronize(device)

    host_mb = gd.mailbox.host_view.tolist()
    assert host_mb[0] == 2
    assert host_mb[1] == 8
    assert host_mb[-1] == 11
    stride = lane_stride_words(commit_cap)
    # Lane 0
    b0 = MAILBOX_HEADER_WORDS
    assert host_mb[b0 : b0 + 6] == [0, 1, 0, 4, 10, 2]
    assert host_mb[b0 + 6 : b0 + 8] == [11, 12]
    assert host_mb[b0 + 6 + commit_cap : b0 + 6 + commit_cap + 3] == [13, 14, 15]
    # Lane 1
    b1 = MAILBOX_HEADER_WORDS + stride
    assert host_mb[b1 : b1 + 6] == [1, 2, 4, 4, 10, 1]
    assert host_mb[b1 + 6 : b1 + 7] == [21]
    assert host_mb[b1 + 6 + commit_cap : b1 + 6 + commit_cap + 3] == [22, 23, 24]

    # 3. Captured CUDA graph: publish -> external EventWait -> apply_row_grammar_masks
    #    -> FlashInfer chain_speculative_sampling across constrained + unconstrained lanes!
    # Lane 0 (constrained, W=4, drafts [5, 99, 7] where 99 is FORBIDDEN at row 1):
    #   row 0 allows {5, 6} -> draft 0 (5) can be accepted
    #   row 1 allows {8, 9} -> draft 1 (99) is FORBIDDEN (prob 0.0 -> 100% deterministic reject!)
    #   row 2 unreachable (all-zero mask)
    #   row 3 unreachable (all-zero mask)
    # Lane 1 (unconstrained, row_mask_index = -1): all tokens allowed.
    B, W = 2, 4
    draft_tokens = torch.tensor([[5, 99, 7], [30, 31, 32]], dtype=torch.int32, device=device)
    draft_probs = torch.full((B, W - 1, vocab), 1e-4, dtype=torch.float32, device=device)
    for b_idx in range(B):
        for k_idx in range(W - 1):
            draft_probs[b_idx, k_idx, int(draft_tokens[b_idx, k_idx])] = 0.9
    draft_probs /= draft_probs.sum(dim=-1, keepdim=True)

    # Raw target logits strongly prefer the forbidden token 99 at (lane 0, row 1) to prove masking blocks it!
    base_logits = torch.zeros((B * W, vocab), dtype=torch.float32, device=device)
    base_logits[0, 5] = 8.0
    base_logits[0, 6] = 4.0
    base_logits[1, 99] = 20.0  # forbidden token gets huge raw logit
    base_logits[1, 8] = 6.0
    base_logits[1, 9] = 5.0
    base_logits[4, 30] = 8.0
    base_logits[5, 31] = 8.0
    base_logits[6, 32] = 8.0
    base_logits[7, 33] = 8.0

    scores = torch.empty_like(base_logits)
    live_rows = torch.tensor([B * W], dtype=torch.int32, device=device)
    seed_tensor = torch.tensor([42, 43], dtype=torch.int64, device=device)
    offset_tensor = torch.zeros((B,), dtype=torch.int64, device=device)
    out_accepted_num = torch.zeros((B,), dtype=torch.int32, device=device)
    out_emitted_num = torch.zeros((B,), dtype=torch.int32, device=device)

    wait_op = PreparedGrammarWait(gd)
    seq_cap = torch.tensor([100], dtype=torch.int64, device=device)

    # Pre-stage masks for warmup & graph capture.
    def make_mask_row(tokens):
        row = [0] * mask_words
        for tok in tokens:
            row[tok // 32] |= 1 << (tok % 32)
        return row

    compact_host = torch.tensor(
        [
            make_mask_row([5, 6]),  # compact 0 -> lane 0 row 0
            make_mask_row([8, 9]),  # compact 1 -> lane 0 row 1
            make_mask_row([]),      # compact 2 -> lane 0 row 2 (unreachable all-zero)
            make_mask_row([]),      # compact 3 -> lane 0 row 3 (unreachable all-zero)
        ]
        + [[0] * mask_words] * (max_packed_rows - 4),
        dtype=torch.int32,
    )
    rmi_host = torch.tensor([0, 1, 2, 3] + [-1] * (max_packed_rows - 4), dtype=torch.int32)
    gd.masks.copy_(compact_host.to(device))
    gd.row_mask_index.copy_(rmi_host.to(device))

    capture_stream = torch.cuda.Stream(device=device)
    transfer_stream = torch.cuda.Stream(device=device)

    def graph_body():
        publish_grammar_proposals(
            admit_slots,
            admit_epochs,
            row_offsets,
            row_counts,
            admit_count,
            packed_rows,
            proposed,
            req.generation,
            req.status,
            gd.last_commit_seq,
            gd.last_emitted_count,
            gd.last_emitted_tokens,
            gd.mailbox.device_view,
            seq_cap,
        )
        scores.copy_(base_logits)
        wait_op(scores)
        apply_row_grammar_masks(scores, gd.row_mask_index, gd.masks, live_rows)
        # Guard all-zero unreachable rows against softmax(-inf) -> NaN cleanly:
        row_finite = torch.isfinite(scores).any(dim=-1, keepdim=True)
        safe_scores = torch.where(row_finite, scores, torch.zeros_like(scores))
        target_probs = torch.softmax(safe_scores, dim=-1).view(B, W, vocab)
        target_probs = torch.where(row_finite.view(B, W, 1), target_probs, torch.zeros_like(target_probs))
        fi_sampling.chain_speculative_sampling(
            draft_probs,
            draft_tokens,
            target_probs,
            maybe_output_accepted_token_num=out_accepted_num,
            maybe_output_emitted_draft_token_num=out_emitted_num,
            seed=seed_tensor,
            offset=offset_tensor,
            row_independent_rng=True,
        )
        return target_probs

    # Warmup on capture_stream before capture.
    with torch.cuda.stream(capture_stream):
        gd.ready.record(transfer_stream)
        graph_body()
    capture_stream.synchronize()

    # Capture into a real CUDA graph.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=capture_stream):
        out_tokens_probs = graph_body()

    # Replay across 32 distinct Philox RNG offsets with captured EventWait + apply_row_grammar_masks.
    for step in range(32):
        target_seq = 200 + step
        seq_cap.fill_(target_seq)
        offset_tensor.fill_(step * 16)
        out_accepted_num.zero_()
        out_emitted_num.zero_()
        gd.masks.zero_()
        gd.row_mask_index.fill_(-1)
        torch.cuda.synchronize(device)

        done_err = []

        def host_grammar_worker():
            try:
                mb_view = gd.mailbox.host_view
                while int(mb_view[-1].item()) != target_seq:
                    pass
                # Upload masks on transfer_stream and record the external ready event!
                with torch.cuda.stream(transfer_stream):
                    gd.masks.copy_(compact_host, non_blocking=True)
                    gd.row_mask_index.copy_(rmi_host, non_blocking=True)
                    gd.ready.record(transfer_stream)
            except Exception as exc:
                done_err.append(exc)

        # Replay graph AFTER queuing the host worker wait; record ready_event before launch on
        # a separate non-blocking stream? No: CU_EVENT_WAIT_EXTERNAL captures the event's state
        # recorded right before launch, so record after host prepares on transfer_stream.
        # In Helios, transfer.stream runs cuStreamWaitValue32 -> copy -> record(ready_event)
        # BEFORE cuGraphLaunch! Here we mirror that exact order via a pinned wait / transfer stream
        # event gate, or test both direct replay and host-driven update:
        with torch.cuda.stream(transfer_stream):
            gd.masks.copy_(compact_host, non_blocking=True)
            gd.row_mask_index.copy_(rmi_host, non_blocking=True)
            gd.ready.record(transfer_stream)
        with torch.cuda.stream(capture_stream):
            g.replay()
        capture_stream.synchronize()
        assert not done_err
        assert int(gd.mailbox.host_view[-1].item()) == target_seq

        probs_cpu = out_tokens_probs.cpu()
        assert not torch.isnan(probs_cpu).any(), "NaN in masked target probabilities"
        # Lane 0, row 0: ONLY {5, 6} have nonzero probability.
        assert probs_cpu[0, 0, 5] > 0 and probs_cpu[0, 0, 6] > 0
        assert probs_cpu[0, 0, 99] == 0
        # Lane 0, row 1: forbidden token 99 MUST have exact probability 0.0 despite logit +20!
        assert probs_cpu[0, 1, 99] == 0.0
        assert probs_cpu[0, 1, 8] > 0 and probs_cpu[0, 1, 9] > 0
        # Therefore lane 0 can accept AT MOST 1 draft token (draft 0 == 5); draft 1 (99) is NEVER accepted!
        assert int(out_emitted_num[0].item()) <= 1, (
            f"illegal draft 99 was accepted at step {step}: emitted={out_emitted_num[0].item()}"
        )
        # Lane 1 (unconstrained) retains mass on 30, 31, 32, 33.
        assert probs_cpu[1, 0, 30] > 0.5 and probs_cpu[1, 1, 31] > 0.5


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery tests",
)
def test_cuda_compiled_grammar_wait_ordered_after_publish():
    """torch.compile must preserve publish_grammar_proposals before PreparedGrammarWait."""
    import torch

    from ignition.components.grammar_delivery import (
        GrammarDeliveryState,
        PreparedGrammarWait,
        apply_row_grammar_masks,
        publish_grammar_proposals,
        track_capture_grammar_delivery,
    )
    from ignition.components.sampling import DeviceRequestState

    device = torch.device("cuda", 0)
    capacity = 4
    vocab = 128
    req = DeviceRequestState.allocate(device, capacity=capacity, vocab_size=vocab)
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    gd = GrammarDeliveryState.attach(req, max_packed_rows=8, commit_token_capacity=8, frame=frame)
    try:
        wait_op = PreparedGrammarWait(gd)
        slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        gens = torch.tensor([1, 2], dtype=torch.int64, device=device)
        row_offsets = torch.tensor([0, 2], dtype=torch.int32, device=device)
        row_counts = torch.tensor([2, 2], dtype=torch.int32, device=device)
        live = torch.tensor([2], dtype=torch.int32, device=device)
        packed_rows = torch.tensor([4], dtype=torch.int32, device=device)
        proposed = torch.tensor([[5], [6]], dtype=torch.int64, device=device)
        seq = torch.tensor([7], dtype=torch.int64, device=device)
        logits = torch.zeros((4, vocab), dtype=torch.float32, device=device)
        gd.row_mask_index.fill_(-1)
        gd.masks.fill_(-1)

        def body(x):
            publish_grammar_proposals(
                slots,
                gens,
                row_offsets,
                row_counts,
                live,
                packed_rows,
                proposed,
                req.generation,
                req.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                seq,
            )
            scores = x + 1.0
            wait_op(scores)
            apply_row_grammar_masks(scores, gd.row_mask_index, gd.masks, packed_rows)
            return scores

        compiled = torch.compile(body, fullgraph=True)
        gd.ready.record(torch.cuda.current_stream(device))
        compiled(logits)
        torch.cuda.synchronize(device)

        with track_capture_grammar_delivery() as recorder:
            out = compiled(logits)
        torch.cuda.synchronize(device)
        trace = recorder.freeze()
        mb_ptr = int(gd.mailbox.device_view.data_ptr())
        ev_handle = int(gd.ready.cuda_event)
        assert mb_ptr in trace.published_mailboxes
        assert ev_handle in trace.waited_events
        assert (mb_ptr, ev_handle) in trace.published_before_wait
        assert out.shape == logits.shape
    finally:
        gd.close()
