------------------------- MODULE GrammarDelivery -------------------------
EXTENDS Naturals, Sequences

CONSTANTS MaxSeq, MaxGen
VARIABLE state

Slots == {0, 1}
Parities == {0, 1}
Masks == 0..3

StageIdle == 0
StageQueued == 1
StagePublished == 2
StageReady == 3
StageEventDone == 4

BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1
Bit(mask, s) == IF s = 0 THEN (mask % 2) = 1 ELSE (mask \div 2) = 1
Other(p) == 1 - p

Initial == [
    submitted |-> 0,
    completed |-> 0,
    frameActive |-> [p \in Parities |-> FALSE],
    frameSeq |-> [p \in Parities |-> 0],
    frameStage |-> [p \in Parities |-> StageIdle],
    frameConstrained |-> [p \in Parities |-> FALSE],
    mailboxSeq |-> 0,
    slotRegistered |-> [s \in Slots |-> FALSE],
    slotGen |-> [s \in Slots |-> 0],
    slotAppliedSeq |-> [s \in Slots |-> 0],
    slotError |-> [s \in Slots |-> FALSE],
    cancelled |-> FALSE
]
Init == state = Initial

Max2(a, b) == IF a >= b THEN a ELSE b

LatestGpuDone(st) ==
    LET d0 == IF st.frameActive[0] /\ st.frameStage[0] = StageEventDone THEN st.frameSeq[0] ELSE 0
        d1 == IF st.frameActive[1] /\ st.frameStage[1] = StageEventDone THEN st.frameSeq[1] ELSE 0
    IN Max2(st.completed, Max2(d0, d1))

EarlierFrameFinished(st, p) ==
    LET q == Other(p)
    IN ~st.frameActive[q] \/ st.frameSeq[q] > st.frameSeq[p] \/ st.frameStage[q] = StageEventDone

Register(before, after, s) ==
    /\ s \in Slots
    /\ ~before.slotRegistered[s]
    /\ before.slotGen[s] < MaxGen
    /\ after = [before EXCEPT !.slotRegistered[s] = TRUE,
                              !.slotGen[s] = @ + 1,
                              !.slotAppliedSeq[s] = 0,
                              !.slotError[s] = FALSE]

Unregister(before, after, s) ==
    /\ s \in Slots
    /\ before.slotRegistered[s]
    /\ after = [before EXCEPT !.slotRegistered[s] = FALSE,
                              !.slotAppliedSeq[s] = 0,
                              !.slotError[s] = FALSE]

BeginFrame(before, after, constrained) ==
    /\ constrained \in BOOLEAN
    /\ ~before.cancelled
    /\ before.submitted < MaxSeq
    /\ LET seq == before.submitted + 1
           p == seq % 2
       IN /\ ~before.frameActive[p]
          /\ after = [before EXCEPT !.submitted = seq,
                                    !.frameActive[p] = TRUE,
                                    !.frameSeq[p] = seq,
                                    !.frameConstrained[p] = constrained,
                                    !.frameStage[p] = IF constrained THEN StageQueued ELSE StageReady]

GpuPublish(before, after, p) ==
    /\ p \in Parities
    /\ ~before.cancelled
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ before.frameStage[p] = StageQueued
    /\ EarlierFrameFinished(before, p)
    /\ after = [before EXCEPT !.mailboxSeq = before.frameSeq[p],
                              !.frameStage[p] = StagePublished]

WorkerEvaluate(before, after, p, carryMask, failMask) ==
    /\ p \in Parities
    /\ carryMask \in Masks
    /\ failMask \in Masks
    /\ ~before.cancelled
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ before.frameStage[p] = StagePublished
    /\ before.mailboxSeq = before.frameSeq[p]
    /\ \A s \in Slots :
        Bit(carryMask, s) =>
            /\ before.slotRegistered[s]
            /\ ~before.slotError[s]
            /\ before.frameSeq[p] > 1
            /\ before.frameSeq[p] - 1 > before.slotAppliedSeq[s]
            /\ before.frameSeq[p] - 1 <= LatestGpuDone(before)
    /\ \A s \in Slots :
        Bit(failMask, s) =>
            /\ before.slotRegistered[s]
            /\ ~before.slotError[s]
    /\ after = [before EXCEPT
            !.frameStage[p] = StageReady,
            !.slotAppliedSeq = [s \in Slots |->
                IF Bit(carryMask, s) THEN before.frameSeq[p] - 1 ELSE before.slotAppliedSeq[s]],
            !.slotError = [s \in Slots |->
                IF Bit(failMask, s) THEN TRUE ELSE before.slotError[s]]]

GpuEventComplete(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.frameStage[p] = StageReady
    /\ EarlierFrameFinished(before, p)
    /\ after = [before EXCEPT !.frameStage[p] = StageEventDone]

ConfirmCommit(before, after, s, seq) ==
    /\ s \in Slots
    /\ seq \in 1..MaxSeq
    /\ before.slotRegistered[s]
    /\ seq <= before.completed
    /\ after = IF ~before.slotError[s] /\ seq > before.slotAppliedSeq[s]
               THEN [before EXCEPT !.slotAppliedSeq[s] = seq]
               ELSE before

FinishFrame(before, after, p) ==
    /\ p \in Parities
    /\ before.frameActive[p]
    /\ before.frameStage[p] = StageEventDone
    /\ before.frameSeq[p] = before.completed + 1
    /\ after = [before EXCEPT !.completed = before.frameSeq[p],
                              !.frameActive[p] = FALSE,
                              !.frameSeq[p] = 0,
                              !.frameStage[p] = StageIdle,
                              !.frameConstrained[p] = FALSE]

Cancel(before, after) ==
    /\ ~before.cancelled
    /\ after = [before EXCEPT !.cancelled = TRUE]

CancelRelease(before, after, p) ==
    /\ p \in Parities
    /\ before.cancelled
    /\ before.frameActive[p]
    /\ before.frameConstrained[p]
    /\ before.frameStage[p] \in {StageQueued, StagePublished}
    /\ after = [before EXCEPT !.frameStage[p] = StageReady]

DrainedIdle(before, after) ==
    /\ ~before.frameActive[0]
    /\ ~before.frameActive[1]
    /\ after = before

Next == (\E s \in Slots : Register(state, state', s))
     \/ (\E s \in Slots : Unregister(state, state', s))
     \/ (\E c \in BOOLEAN : BeginFrame(state, state', c))
     \/ (\E p \in Parities : GpuPublish(state, state', p))
     \/ (\E p \in Parities, cm \in Masks, fm \in Masks : WorkerEvaluate(state, state', p, cm, fm))
     \/ (\E p \in Parities : GpuEventComplete(state, state', p))
     \/ (\E s \in Slots, seq \in 1..MaxSeq : ConfirmCommit(state, state', s, seq))
     \/ (\E p \in Parities : FinishFrame(state, state', p))
     \/ Cancel(state, state')
     \/ (\E p \in Parities : CancelRelease(state, state', p))
     \/ DrainedIdle(state, state')

WellTyped(st) ==
    /\ st.submitted \in 0..MaxSeq
    /\ st.completed \in 0..MaxSeq
    /\ st.completed <= st.submitted
    /\ st.submitted <= st.completed + 2
    /\ st.mailboxSeq \in 0..st.submitted
    /\ st.cancelled \in BOOLEAN
    /\ \A p \in Parities :
        /\ st.frameActive[p] \in BOOLEAN
        /\ st.frameSeq[p] \in 0..st.submitted
        /\ st.frameStage[p] \in StageIdle..StageEventDone
        /\ st.frameConstrained[p] \in BOOLEAN
        /\ st.frameActive[p] => (st.frameSeq[p] > st.completed
                                  /\ st.frameSeq[p] % 2 = p
                                  /\ st.frameStage[p] \in StageQueued..StageEventDone)
        /\ ~st.frameActive[p] => (st.frameSeq[p] = 0
                                   /\ st.frameStage[p] = StageIdle
                                   /\ ~st.frameConstrained[p])
    /\ \A s \in Slots :
        /\ st.slotRegistered[s] \in BOOLEAN
        /\ st.slotGen[s] \in 0..MaxGen
        /\ st.slotAppliedSeq[s] \in 0..st.submitted
        /\ st.slotError[s] \in BOOLEAN
        /\ st.slotRegistered[s] => st.slotGen[s] >= 1
        /\ ~st.slotRegistered[s] => (st.slotAppliedSeq[s] = 0 /\ ~st.slotError[s])

FrameParityDisjointAt(st) ==
    /\ (st.frameActive[0] /\ st.frameActive[1]) => st.frameSeq[0] # st.frameSeq[1]
    /\ \A seq \in (st.completed + 1)..st.submitted :
        st.frameActive[seq % 2] /\ st.frameSeq[seq % 2] = seq

MailboxNoOverwriteWhileReadAt(st) ==
    /\ ~(st.frameStage[0] = StagePublished /\ st.frameStage[1] = StagePublished)
    /\ \A p \in Parities :
        st.frameStage[p] = StagePublished => st.mailboxSeq = st.frameSeq[p]

UnconstrainedSkipsWorkerAt(st) ==
    \A p \in Parities :
        (st.frameActive[p] /\ ~st.frameConstrained[p]) =>
            st.frameStage[p] \in {StageReady, StageEventDone}

EventWaitRequiresReadyAt(st) ==
    \A p \in Parities :
        (st.frameActive[p] /\ st.frameStage[p] = StageEventDone) =>
            EarlierFrameFinished(st, p)

CommitSeqMonotonicAt(st) ==
    \A s \in Slots :
        st.slotRegistered[s] => st.slotAppliedSeq[s] <= LatestGpuDone(st)

CancellationDrainsCleanlyAt(st) ==
    st.cancelled =>
        \A p \in Parities :
            (st.frameActive[p] /\ st.frameStage[p] \in {StageQueued, StagePublished}) =>
                st.frameConstrained[p]

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ FrameParityDisjointAt(st)
    /\ MailboxNoOverwriteWhileReadAt(st)
    /\ UnconstrainedSkipsWorkerAt(st)
    /\ EventWaitRequiresReadyAt(st)
    /\ CommitSeqMonotonicAt(st)
    /\ CancellationDrainsCleanlyAt(st)

TypeOK == WellTyped(state)
FrameParityDisjoint == FrameParityDisjointAt(state)
MailboxNoOverwriteWhileRead == MailboxNoOverwriteWhileReadAt(state)
UnconstrainedSkipsWorker == UnconstrainedSkipsWorkerAt(state)
EventWaitRequiresReady == EventWaitRequiresReadyAt(state)
CommitSeqMonotonic == CommitSeqMonotonicAt(state)
CancellationDrainsCleanly == CancellationDrainsCleanlyAt(state)

Projection(st) == <<
    st.submitted,
    st.completed,
    BoolInt(st.frameActive[0]),
    BoolInt(st.frameActive[1]),
    st.frameSeq[0],
    st.frameSeq[1],
    st.frameStage[0],
    st.frameStage[1],
    BoolInt(st.frameConstrained[0]),
    BoolInt(st.frameConstrained[1]),
    st.mailboxSeq,
    BoolInt(st.slotRegistered[0]),
    BoolInt(st.slotRegistered[1]),
    st.slotGen[0],
    st.slotGen[1],
    st.slotAppliedSeq[0],
    st.slotAppliedSeq[1],
    BoolInt(st.slotError[0]),
    BoolInt(st.slotError[1]),
    BoolInt(st.cancelled)
>>

Decode(v) == [
    submitted |-> v[1],
    completed |-> v[2],
    frameActive |-> [p \in Parities |-> IntBool(v[3 + p])],
    frameSeq |-> [p \in Parities |-> v[5 + p]],
    frameStage |-> [p \in Parities |-> v[7 + p]],
    frameConstrained |-> [p \in Parities |-> IntBool(v[9 + p])],
    mailboxSeq |-> v[11],
    slotRegistered |-> [s \in Slots |-> IntBool(v[12 + s])],
    slotGen |-> [s \in Slots |-> v[14 + s]],
    slotAppliedSeq |-> [s \in Slots |-> v[16 + s]],
    slotError |-> [s \in Slots |-> IntBool(v[18 + s])],
    cancelled |-> IntBool(v[20])
]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> Register(before, after, action[2])
         [] action[1] = 2 -> Unregister(before, after, action[2])
         [] action[1] = 3 -> BeginFrame(before, after, IntBool(action[2]))
         [] action[1] = 4 -> GpuPublish(before, after, action[2])
         [] action[1] = 5 -> WorkerEvaluate(before, after, action[2], action[3] % 4, action[3] \div 4)
         [] action[1] = 6 -> GpuEventComplete(before, after, action[2])
         [] action[1] = 7 -> ConfirmCommit(before, after, action[2], action[3])
         [] action[1] = 8 -> FinishFrame(before, after, action[2])
         [] action[1] = 9 -> Cancel(before, after)
         [] action[1] = 10 -> CancelRelease(before, after, action[2])
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
