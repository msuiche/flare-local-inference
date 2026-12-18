-------------------------- MODULE DispatchRing --------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS PeerCount, MaxEpochs, MaxMigrations
VARIABLE state

Peers == 0..(PeerCount - 1)
Epochs == 1..MaxEpochs
CoordPhases == {"Idle", "WaitingReady", "WaitingCancel", "Draining", "LaunchingLocal"}
PeerPhases == {
    "WaitingStep", "ReadingPrepare", "WaitingDecision",
    "ReadingCommit", "Draining", "Closed", "Abandoned"
}

Initial == [
    prepareEpoch |-> 0,
    decisionEpoch |-> 0,
    decisionCommit |-> FALSE,
    drain |-> FALSE,
    peerExited |-> FALSE,
    coordPhase |-> "Idle",
    coordEpoch |-> 1,
    pending |-> {},
    committed |-> {},
    peerPhase |-> [p \in Peers |-> "WaitingStep"],
    peerEpoch |-> [p \in Peers |-> 1],
    peerAck |-> [p \in Peers |-> 0],
    peerInFlight |-> [p \in Peers |-> {}],
    slotWriteConflict |-> FALSE,
    strandedOnDrain |-> FALSE,
    abandonedInFlight |-> FALSE,
    localLaunchBeforeCommit |-> FALSE,
    migrationEpoch |-> 0,
    peerMigration |-> [p \in Peers |-> 1],
    peerMigAck |-> [p \in Peers |-> 0],
    coordMigration |-> FALSE,
    migrationWhileActive |-> FALSE,
    undrainedMigration |-> FALSE,
    stepAfterUndrainedMigration |-> FALSE
]

Init == state = Initial

PeerReadsSlot(s, p, slot) ==
    /\ s.peerPhase[p] \in {"ReadingPrepare", "ReadingCommit"}
    /\ (s.peerEpoch[p] % 2) = slot

\* A peer has started the published migration it observed and has not yet replied.
PeerMigrating(s, p) == s.peerMigAck[p] < s.peerMigration[p] - 1

DecisionEvent(s, e) ==
    IF s.decisionEpoch >= e THEN (IF s.decisionCommit THEN "Commit" ELSE "Cancel")
    ELSE IF s.drain THEN "Drain"
    ELSE "None"

CoordPrepare(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.drain
    /\ ~before.peerExited
    /\ before.coordEpoch <= MaxEpochs
    /\ Cardinality(before.pending) < 2
    /\ LET slot == before.coordEpoch % 2
           conflict == \E p \in Peers : PeerReadsSlot(before, p, slot)
       IN after = [before EXCEPT
           !.prepareEpoch = before.coordEpoch,
           !.coordPhase = "WaitingReady",
           !.slotWriteConflict = @ \/ conflict,
           !.stepAfterUndrainedMigration = @ \/ before.undrainedMigration]

PeerObserveStep(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingStep"
    /\ ~before.drain
    /\ before.prepareEpoch >= before.peerEpoch[p]
    /\ after = [before EXCEPT !.peerPhase[p] = "ReadingPrepare"]

PeerValidateOk(before, after, p) ==
    /\ before.peerPhase[p] = "ReadingPrepare"
    /\ after = [before EXCEPT
        !.peerPhase[p] = "WaitingDecision",
        !.peerAck[p] = 2 * before.peerEpoch[p]]

PeerValidateFail(before, after, p) ==
    /\ before.peerPhase[p] = "ReadingPrepare"
    /\ after = [before EXCEPT
        !.peerExited = TRUE,
        !.peerPhase[p] = IF before.peerInFlight[p] = {} THEN "Abandoned" ELSE "Draining"]

CoordCommit(before, after) ==
    /\ before.coordPhase = "WaitingReady"
    /\ ~before.peerExited
    /\ \A p \in Peers : before.peerAck[p] >= 2 * before.coordEpoch
    /\ after = [before EXCEPT
        !.decisionEpoch = before.coordEpoch,
        !.decisionCommit = TRUE,
        !.coordPhase = "LaunchingLocal",
        !.committed = @ \cup {before.coordEpoch}]

CoordLaunchLocal(before, after) ==
    /\ before.coordPhase = "LaunchingLocal"
    /\ ~before.drain
    /\ LET premature == (before.decisionEpoch < before.coordEpoch) \/ ~before.decisionCommit
       IN after = [before EXCEPT
           !.coordPhase = "Idle",
           !.coordEpoch = @ + 1,
           !.pending = @ \cup {before.coordEpoch},
           !.localLaunchBeforeCommit = @ \/ premature]

CoordLaunchLocalFail(before, after) ==
    /\ before.coordPhase = "LaunchingLocal"
    /\ ~before.drain
    /\ after = [before EXCEPT
        !.drain = TRUE,
        !.coordPhase = "Draining",
        !.coordEpoch = @ + 1]

CoordCancel(before, after) ==
    /\ before.coordPhase = "WaitingReady"
    /\ ~before.peerExited
    /\ \A p \in Peers : before.peerAck[p] >= 2 * before.coordEpoch
    /\ after = [before EXCEPT
        !.decisionEpoch = before.coordEpoch,
        !.decisionCommit = FALSE,
        !.coordPhase = "WaitingCancel"]

CoordCancelComplete(before, after) ==
    /\ before.coordPhase = "WaitingCancel"
    /\ ~before.peerExited
    /\ \A p \in Peers : before.peerAck[p] >= 2 * before.coordEpoch + 1
    /\ after = [before EXCEPT
        !.coordPhase = "Idle",
        !.coordEpoch = @ + 1]

CoordRequestDrain(before, after) ==
    /\ ~before.drain
    /\ \/ (before.coordPhase = "WaitingReady"
           /\ (before.peerExited \/ (\A p \in Peers : before.peerAck[p] >= 2 * before.coordEpoch)))
       \/ (before.coordPhase = "WaitingCancel" /\ before.peerExited)
       \/ (before.coordPhase = "Idle"
           /\ ((before.pending = {} /\ ~before.coordMigration) \/ before.peerExited))
    /\ after = [before EXCEPT
        !.drain = TRUE,
        !.coordPhase = "Draining"]

PeerObserveCommit(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingDecision"
    /\ DecisionEvent(before, before.peerEpoch[p]) = "Commit"
    /\ after = [before EXCEPT !.peerPhase[p] = "ReadingCommit"]

PeerObserveCancel(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingDecision"
    /\ DecisionEvent(before, before.peerEpoch[p]) = "Cancel"
    /\ after = [before EXCEPT
        !.peerAck[p] = 2 * before.peerEpoch[p] + 1,
        !.peerEpoch[p] = @ + 1,
        !.peerPhase[p] = "WaitingStep"]

PeerObserveDecisionDrain(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingDecision"
    /\ DecisionEvent(before, before.peerEpoch[p]) = "Drain"
    /\ after = [before EXCEPT
        !.peerPhase[p] = "Draining",
        !.strandedOnDrain = @ \/ (before.peerEpoch[p] \in before.committed)]

PeerSubmitCommitted(before, after, p) ==
    /\ before.peerPhase[p] = "ReadingCommit"
    /\ after = [before EXCEPT
        !.peerInFlight[p] = @ \cup {before.peerEpoch[p]},
        !.peerEpoch[p] = @ + 1,
        !.peerPhase[p] = "WaitingStep"]

PeerObserveStepDrain(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingStep"
    /\ before.drain
    /\ after = [before EXCEPT
        !.peerPhase[p] = "Draining",
        !.strandedOnDrain = @ \/ (before.peerEpoch[p] \in before.committed)]

PeerCompleteFrame(before, after, p, e) ==
    /\ before.peerPhase[p] \in {"WaitingStep", "ReadingPrepare", "WaitingDecision", "ReadingCommit", "Draining"}
    /\ e \in before.peerInFlight[p]
    /\ \A other \in before.peerInFlight[p] : e <= other
    /\ after = [before EXCEPT !.peerInFlight[p] = @ \ {e}]

PeerFinishDrain(before, after, p) ==
    /\ before.peerPhase[p] = "Draining"
    /\ before.peerInFlight[p] = {}
    /\ ~PeerMigrating(before, p)
    /\ after = [before EXCEPT
        !.peerPhase[p] = "Closed",
        !.abandonedInFlight = @ \/ (before.peerInFlight[p] # {})]

CoordRetireFront(before, after, e) ==
    /\ e \in before.pending
    /\ \A other \in before.pending : e <= other
    /\ \A p \in Peers : before.peerEpoch[p] > e /\ e \notin before.peerInFlight[p]
    /\ after = [before EXCEPT !.pending = @ \ {e}]

\* A migration is unacknowledged while any peer has not replied to the latest published job.
MigrationActive(s) ==
    \E p \in Peers : s.peerMigAck[p] < s.migrationEpoch

\* Rank zero publishes asynchronous KV migrations between steps, concurrently with in-flight
\* frames, but tracks at most one migration (InFlightThreadedMigration) at a time.
CoordPublishMigration(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ ~before.drain
    /\ ~before.peerExited
    /\ ~before.coordMigration
    /\ before.migrationEpoch < MaxMigrations
    /\ after = [before EXCEPT
        !.migrationEpoch = @ + 1,
        !.coordMigration = TRUE,
        !.migrationWhileActive = @ \/ MigrationActive(before)]

\* The peer starts the copy without blocking its loop and keeps handling steps while it runs.
PeerObserveMigration(before, after, p) ==
    /\ before.peerPhase[p] = "WaitingStep"
    /\ ~before.drain
    /\ before.prepareEpoch < before.peerEpoch[p]
    /\ before.migrationEpoch >= before.peerMigration[p]
    /\ after = [before EXCEPT !.peerMigration[p] = @ + 1]

\* The peer replies from its loop or, after drain, once its frames have drained. The reply covers
\* success and drained copy failure alike: a drained failure leaves the peer serving and is
\* reported to the scheduler without poisoning.
PeerFinishMigration(before, after, p) ==
    /\ PeerMigrating(before, p)
    /\ \/ before.peerPhase[p] = "WaitingStep"
       \/ (before.peerPhase[p] = "Draining" /\ before.peerInFlight[p] = {})
    /\ after = [before EXCEPT !.peerMigAck[p] = before.peerMigration[p] - 1]

\* A copy failure whose stream could not be drained replies and then exits the peer, which drains
\* its frames before abandoning.
PeerFailMigration(before, after, p) ==
    /\ PeerMigrating(before, p)
    /\ \/ before.peerPhase[p] = "WaitingStep"
       \/ (before.peerPhase[p] = "Draining" /\ before.peerInFlight[p] = {})
    /\ after = [before EXCEPT
        !.peerMigAck[p] = before.peerMigration[p] - 1,
        !.peerExited = TRUE,
        !.undrainedMigration = TRUE,
        !.peerPhase[p] = IF before.peerInFlight[p] = {} THEN "Abandoned" ELSE "Draining"]

\* Rank zero reports the migration outcome only after every peer replied.
CoordCompleteMigration(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ before.coordMigration
    /\ ~before.drain
    /\ ~before.peerExited
    /\ \A p \in Peers : before.peerMigAck[p] = before.migrationEpoch
    /\ after = [before EXCEPT !.coordMigration = FALSE]

\* A peer exit, or an undrained failure on any rank once every reply arrived, poisons rank zero,
\* which then drains surviving peers.
CoordFailMigration(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ before.coordMigration
    /\ ~before.drain
    /\ \/ before.peerExited
       \/ \A p \in Peers : before.peerMigAck[p] = before.migrationEpoch
    /\ after = [before EXCEPT
        !.coordMigration = FALSE,
        !.drain = TRUE,
        !.coordPhase = "Draining"]

\* Rank zero's migration response deadline expires while a peer has not replied and no peer has
\* exited. Rank zero poisons without waiting for the reply and drains the peers; a peer still
\* copying replies only after its frames drained, and closes only once its copy finished.
CoordMigrationTimeout(before, after) ==
    /\ before.coordPhase = "Idle"
    /\ before.coordMigration
    /\ ~before.drain
    /\ ~before.peerExited
    /\ \E p \in Peers : before.peerMigAck[p] < before.migrationEpoch
    /\ after = [before EXCEPT
        !.coordMigration = FALSE,
        !.drain = TRUE,
        !.coordPhase = "Draining"]

Next ==
    \/ CoordPrepare(state, state')
    \/ (\E p \in Peers : PeerObserveStep(state, state', p))
    \/ (\E p \in Peers : PeerValidateOk(state, state', p))
    \/ (\E p \in Peers : PeerValidateFail(state, state', p))
    \/ CoordCommit(state, state')
    \/ CoordLaunchLocal(state, state')
    \/ CoordLaunchLocalFail(state, state')
    \/ CoordCancel(state, state')
    \/ CoordCancelComplete(state, state')
    \/ CoordRequestDrain(state, state')
    \/ (\E p \in Peers : PeerObserveCommit(state, state', p))
    \/ (\E p \in Peers : PeerObserveCancel(state, state', p))
    \/ (\E p \in Peers : PeerObserveDecisionDrain(state, state', p))
    \/ (\E p \in Peers : PeerSubmitCommitted(state, state', p))
    \/ (\E p \in Peers : PeerObserveStepDrain(state, state', p))
    \/ (\E p \in Peers, e \in Epochs : PeerCompleteFrame(state, state', p, e))
    \/ (\E p \in Peers : PeerFinishDrain(state, state', p))
    \/ (\E e \in Epochs : CoordRetireFront(state, state', e))
    \/ CoordPublishMigration(state, state')
    \/ (\E p \in Peers : PeerObserveMigration(state, state', p))
    \/ (\E p \in Peers : PeerFinishMigration(state, state', p))
    \/ (\E p \in Peers : PeerFailMigration(state, state', p))
    \/ CoordCompleteMigration(state, state')
    \/ CoordFailMigration(state, state')
    \/ CoordMigrationTimeout(state, state')
    \/ UNCHANGED state

WellTyped(st) ==
    /\ st.prepareEpoch \in 0..MaxEpochs
    /\ st.decisionEpoch \in 0..MaxEpochs
    /\ st.decisionCommit \in BOOLEAN
    /\ st.drain \in BOOLEAN
    /\ st.peerExited \in BOOLEAN
    /\ st.coordPhase \in CoordPhases
    /\ st.coordEpoch \in 1..(MaxEpochs + 1)
    /\ st.pending \subseteq Epochs
    /\ st.committed \subseteq Epochs
    /\ st.peerPhase \in [Peers -> PeerPhases]
    /\ st.peerEpoch \in [Peers -> 1..(MaxEpochs + 1)]
    /\ st.peerAck \in [Peers -> 0..(2 * MaxEpochs + 1)]
    /\ st.peerInFlight \in [Peers -> SUBSET Epochs]
    /\ st.slotWriteConflict \in BOOLEAN
    /\ st.strandedOnDrain \in BOOLEAN
    /\ st.abandonedInFlight \in BOOLEAN
    /\ st.localLaunchBeforeCommit \in BOOLEAN
    /\ st.migrationEpoch \in 0..MaxMigrations
    /\ st.peerMigration \in [Peers -> 1..(MaxMigrations + 1)]
    /\ st.peerMigAck \in [Peers -> 0..MaxMigrations]
    /\ st.coordMigration \in BOOLEAN
    /\ st.migrationWhileActive \in BOOLEAN
    /\ st.undrainedMigration \in BOOLEAN
    /\ st.stepAfterUndrainedMigration \in BOOLEAN

CommitRequiresEveryPeerAt(st) ==
    \A e \in st.committed :
        \A p \in Peers :
            st.peerEpoch[p] > e \/ st.peerAck[p] >= 2 * e

CommitBeforeLocalLaunchAt(st) == ~st.localLaunchBeforeCommit

SlotReuseSafeAt(st) == ~st.slotWriteConflict

NoStrandedCollectiveAt(st) ==
    /\ ~st.strandedOnDrain
    /\ \A p \in Peers :
        st.peerPhase[p] \in {"Draining", "Closed", "Abandoned"} =>
            (\A e \in st.committed : st.peerEpoch[p] > e)

NoAbandonedInFlightWorkAt(st) ==
    /\ ~st.abandonedInFlight
    /\ \A p \in Peers :
        /\ st.peerPhase[p] \in {"Closed", "Abandoned"} => st.peerInFlight[p] = {}
        \* An abandoning peer detaches an in-flight copy and its pages stay reserved; only a
        \* clean close requires the migration reply first.
        /\ st.peerPhase[p] = "Closed" => ~PeerMigrating(st, p)

WindowAndOrderAt(st) ==
    /\ Cardinality(st.pending) <= 2
    /\ st.pending \subseteq st.committed
    /\ \A p \in Peers :
        /\ st.peerInFlight[p] \subseteq st.committed
        /\ \A e \in st.peerInFlight[p] : e < st.peerEpoch[p]

MigrationSerializedAt(st) ==
    /\ ~st.migrationWhileActive
    /\ \A p \in Peers :
        /\ st.peerMigration[p] <= st.migrationEpoch + 1
        /\ st.peerMigAck[p] <= st.migrationEpoch
        /\ st.peerMigAck[p] >= st.peerMigration[p] - 2
    /\ (~st.coordMigration /\ ~st.drain /\ ~st.peerExited) =>
        \A p \in Peers : st.peerMigAck[p] = st.migrationEpoch

UndrainedMigrationStopsServingAt(st) ==
    /\ ~st.stepAfterUndrainedMigration
    /\ st.undrainedMigration => st.peerExited

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ CommitRequiresEveryPeerAt(st)
    /\ CommitBeforeLocalLaunchAt(st)
    /\ SlotReuseSafeAt(st)
    /\ NoStrandedCollectiveAt(st)
    /\ NoAbandonedInFlightWorkAt(st)
    /\ WindowAndOrderAt(st)
    /\ MigrationSerializedAt(st)
    /\ UndrainedMigrationStopsServingAt(st)

TypeOK == WellTyped(state)
CommitRequiresEveryPeer == CommitRequiresEveryPeerAt(state)
CommitBeforeLocalLaunch == CommitBeforeLocalLaunchAt(state)
SlotReuseSafe == SlotReuseSafeAt(state)
NoStrandedCollective == NoStrandedCollectiveAt(state)
NoAbandonedInFlightWork == NoAbandonedInFlightWorkAt(state)
WindowAndOrder == WindowAndOrderAt(state)
MigrationSerialized == MigrationSerializedAt(state)
UndrainedMigrationStopsServing == UndrainedMigrationStopsServingAt(state)

Spec == Init /\ [][Next]_state

\* Projection encoding for Rust observed-edge conformance (PeerCount = 2, MaxEpochs = 3).
BoolInt(b) == IF b THEN 1 ELSE 0
IntBool(i) == i = 1

EncodeCoordPhase(phase) ==
    CASE phase = "Idle" -> 0
      [] phase = "WaitingReady" -> 1
      [] phase = "WaitingCancel" -> 2
      [] phase = "Draining" -> 3
      [] phase = "LaunchingLocal" -> 4

DecodeCoordPhase(code) ==
    CASE code = 0 -> "Idle"
      [] code = 1 -> "WaitingReady"
      [] code = 2 -> "WaitingCancel"
      [] code = 3 -> "Draining"
      [] code = 4 -> "LaunchingLocal"

EncodePeerPhase(phase) ==
    CASE phase = "WaitingStep" -> 0
      [] phase = "ReadingPrepare" -> 1
      [] phase = "WaitingDecision" -> 2
      [] phase = "ReadingCommit" -> 3
      [] phase = "Draining" -> 4
      [] phase = "Closed" -> 5
      [] phase = "Abandoned" -> 6

DecodePeerPhase(code) ==
    CASE code = 0 -> "WaitingStep"
      [] code = 1 -> "ReadingPrepare"
      [] code = 2 -> "WaitingDecision"
      [] code = 3 -> "ReadingCommit"
      [] code = 4 -> "Draining"
      [] code = 5 -> "Closed"
      [] code = 6 -> "Abandoned"

RECURSIVE EncodeMaskUpTo(_, _)
EncodeMaskUpTo(epochs, e) ==
    IF e = 0 THEN 0
    ELSE (IF e \in epochs THEN 2 ^ (e - 1) ELSE 0) + EncodeMaskUpTo(epochs, e - 1)

EncodeMask(epochs) == EncodeMaskUpTo(epochs, MaxEpochs)

DecodeMask(mask) == {e \in Epochs : (mask \div (2 ^ (e - 1))) % 2 = 1}

EncodeFlags(st) ==
    BoolInt(st.slotWriteConflict)
        + 2 * BoolInt(st.strandedOnDrain)
        + 4 * BoolInt(st.abandonedInFlight)
        + 8 * BoolInt(st.localLaunchBeforeCommit)
        + 16 * BoolInt(st.migrationWhileActive)
        + 32 * BoolInt(st.undrainedMigration)
        + 64 * BoolInt(st.stepAfterUndrainedMigration)

Projection(st) == <<
    st.prepareEpoch,
    st.decisionEpoch,
    BoolInt(st.decisionCommit),
    BoolInt(st.drain),
    BoolInt(st.peerExited),
    EncodeCoordPhase(st.coordPhase),
    st.coordEpoch,
    EncodeMask(st.pending),
    EncodeMask(st.committed),
    EncodePeerPhase(st.peerPhase[0]),
    st.peerEpoch[0],
    st.peerAck[0],
    EncodeMask(st.peerInFlight[0]),
    EncodePeerPhase(st.peerPhase[1]),
    st.peerEpoch[1],
    st.peerAck[1],
    EncodeMask(st.peerInFlight[1]),
    EncodeFlags(st),
    st.migrationEpoch,
    st.peerMigration[0],
    st.peerMigAck[0],
    st.peerMigration[1],
    st.peerMigAck[1],
    BoolInt(st.coordMigration)
>>

Decode(vec) == [
    prepareEpoch |-> vec[1],
    decisionEpoch |-> vec[2],
    decisionCommit |-> IntBool(vec[3]),
    drain |-> IntBool(vec[4]),
    peerExited |-> IntBool(vec[5]),
    coordPhase |-> DecodeCoordPhase(vec[6]),
    coordEpoch |-> vec[7],
    pending |-> DecodeMask(vec[8]),
    committed |-> DecodeMask(vec[9]),
    peerPhase |-> [p \in Peers |-> IF p = 0 THEN DecodePeerPhase(vec[10]) ELSE DecodePeerPhase(vec[14])],
    peerEpoch |-> [p \in Peers |-> IF p = 0 THEN vec[11] ELSE vec[15]],
    peerAck |-> [p \in Peers |-> IF p = 0 THEN vec[12] ELSE vec[16]],
    peerInFlight |-> [p \in Peers |-> IF p = 0 THEN DecodeMask(vec[13]) ELSE DecodeMask(vec[17])],
    slotWriteConflict |-> (vec[18] % 2) = 1,
    strandedOnDrain |-> ((vec[18] \div 2) % 2) = 1,
    abandonedInFlight |-> ((vec[18] \div 4) % 2) = 1,
    localLaunchBeforeCommit |-> ((vec[18] \div 8) % 2) = 1,
    migrationWhileActive |-> ((vec[18] \div 16) % 2) = 1,
    undrainedMigration |-> ((vec[18] \div 32) % 2) = 1,
    stepAfterUndrainedMigration |-> ((vec[18] \div 64) % 2) = 1,
    migrationEpoch |-> vec[19],
    peerMigration |-> [p \in Peers |-> IF p = 0 THEN vec[20] ELSE vec[22]],
    peerMigAck |-> [p \in Peers |-> IF p = 0 THEN vec[21] ELSE vec[23]],
    coordMigration |-> IntBool(vec[24])
]

ObservedState(vec) == Decode(vec)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> CoordPrepare(before, after)
            [] action[1] = 2 -> PeerObserveStep(before, after, action[2])
            [] action[1] = 3 -> PeerValidateOk(before, after, action[2])
            [] action[1] = 4 -> PeerValidateFail(before, after, action[2])
            [] action[1] = 5 -> CoordCommit(before, after)
            [] action[1] = 6 -> CoordCancel(before, after)
            [] action[1] = 7 -> CoordCancelComplete(before, after)
            [] action[1] = 8 -> CoordRequestDrain(before, after)
            [] action[1] = 9 -> PeerObserveCommit(before, after, action[2])
            [] action[1] = 10 -> PeerObserveCancel(before, after, action[2])
            [] action[1] = 11 -> PeerObserveDecisionDrain(before, after, action[2])
            [] action[1] = 12 -> PeerSubmitCommitted(before, after, action[2])
            [] action[1] = 13 -> PeerObserveStepDrain(before, after, action[2])
            [] action[1] = 14 -> PeerCompleteFrame(before, after, action[2], action[3])
            [] action[1] = 15 -> PeerFinishDrain(before, after, action[2])
            [] action[1] = 16 -> CoordRetireFront(before, after, action[2])
            [] action[1] = 17 -> CoordLaunchLocal(before, after)
            [] action[1] = 18 -> CoordLaunchLocalFail(before, after)
            [] action[1] = 19 -> CoordPublishMigration(before, after)
            [] action[1] = 20 -> PeerObserveMigration(before, after, action[2])
            [] action[1] = 21 -> PeerFinishMigration(before, after, action[2])
            [] action[1] = 22 -> PeerFailMigration(before, after, action[2])
            [] action[1] = 23 -> CoordCompleteMigration(before, after)
            [] action[1] = 24 -> CoordFailMigration(before, after)
            [] action[1] = 25 -> CoordMigrationTimeout(before, after)
            [] OTHER -> FALSE
=============================================================================
