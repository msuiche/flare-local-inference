---------------------------- MODULE Lifecycle ----------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MaxSubmissions, MaxGeneration
VARIABLE state

Slots == {0, 1}
Free == 0
Live == 1
Retiring == 2

Members(mask) == CASE mask = 1 -> {0}
                  [] mask = 2 -> {1}
                  [] mask = 3 -> Slots
Mask(members) == (IF 0 \in members THEN 1 ELSE 0)
                + (IF 1 \in members THEN 2 ELSE 0)

Initial == [submitted |-> 0, completed |-> 0,
            phase |-> [s \in Slots |-> Live],
            generation |-> [s \in Slots |-> 1],
            lastUse |-> [s \in Slots |-> 0],
            grammar |-> [s \in Slots |-> 0],
            queue |-> <<>>]
Init == state = Initial

Admit(before, after, slot) ==
    /\ before.phase[slot] = Free
    /\ before.generation[slot] < MaxGeneration
    /\ after = [before EXCEPT !.phase[slot] = Live,
                             !.generation[slot] = @ + 1,
                             !.grammar[slot] = 0]

Commit(before, after, mask, barrier, prefill) ==
    LET selected == Members(mask)
        fence == before.submitted + 1
        pending == [fence |-> fence, members |-> selected,
                    generation |-> [s \in selected |-> before.generation[s]],
                    barrier |-> barrier, prefill |-> prefill]
    IN /\ before.submitted < MaxSubmissions
       /\ Len(before.queue) < 2
       /\ \A s \in selected : before.phase[s] = Live
       /\ \A i \in 1..Len(before.queue) : before.queue[i].barrier = 0
       /\ (\E s \in selected : before.grammar[s] = 1) => barrier = 1
       /\ (\E s \in selected : before.grammar[s] = 1) => Len(before.queue) = 0
       /\ barrier = 0 \/ Len(before.queue) = 0
          \/ (prefill = 1 /\ \A i \in 1..Len(before.queue) :
                 before.queue[i].prefill = 1 /\ before.queue[i].barrier = 0)
          \/ (prefill = 0 /\ \A i \in 1..Len(before.queue) :
                 before.queue[i].barrier = 0 /\ selected \cap before.queue[i].members = {})
       /\ after = [before EXCEPT !.submitted = fence,
                      !.lastUse = [s \in Slots |->
                          IF s \in selected THEN fence ELSE before.lastUse[s]],
                      !.queue = Append(@, pending)]

Complete(before, after) ==
    /\ Len(before.queue) > 0
    /\ LET fence == Head(before.queue).fence
           released == {s \in Slots : before.phase[s] = Retiring
                                     /\ before.lastUse[s] <= fence}
       IN after = [before EXCEPT !.completed = fence,
                         !.queue = Tail(@),
                         !.phase = [s \in Slots |->
                             IF s \in released THEN Free ELSE before.phase[s]],
                         !.lastUse = [s \in Slots |->
                             IF s \in released THEN 0 ELSE before.lastUse[s]]]

Cancel(before, after, slot) ==
    /\ before.phase[slot] = Live
    /\ LET waiting == before.lastUse[slot] > before.completed
       IN after = [before EXCEPT !.phase[slot] = IF waiting THEN Retiring ELSE Free,
                                !.lastUse[slot] = IF waiting THEN @ ELSE 0,
                                !.grammar[slot] = 0]

FinishForPark(before, after, slot) ==
    /\ before.phase[slot] = Live
    /\ ~\E i \in 1..Len(before.queue) : slot \in before.queue[i].members
    /\ after = [before EXCEPT !.phase[slot] = Live]

ToggleGrammar(before, after, slot) ==
    /\ before.phase[slot] = Live
    /\ ~\E i \in 1..Len(before.queue) : slot \in before.queue[i].members
    /\ after = [before EXCEPT !.grammar[slot] = 1 - @]

UnconfirmedDrain(before, after) == after = before
ConfirmedDrain(before, after) ==
    after = [before EXCEPT !.completed = before.submitted, !.queue = <<>>,
                          !.phase = [s \in Slots |-> Free],
                          !.lastUse = [s \in Slots |-> 0],
                          !.grammar = [s \in Slots |-> 0]]

Next == (\E s \in Slots : Admit(state, state', s))
     \/ (\E mask \in 1..3, barrier \in 0..1, prefill \in 0..1 : Commit(state, state', mask, barrier, prefill))
     \/ Complete(state, state')
     \/ (\E s \in Slots : Cancel(state, state', s))
     \/ (\E s \in Slots : FinishForPark(state, state', s))
     \/ (\E s \in Slots : ToggleGrammar(state, state', s))
     \/ UnconfirmedDrain(state, state')
     \/ ConfirmedDrain(state, state')

WellTyped(st) ==
    /\ st.submitted \in 0..MaxSubmissions
    /\ st.completed \in 0..st.submitted
    /\ st.phase \in [Slots -> {Free, Live, Retiring}]
    /\ st.generation \in [Slots -> 1..MaxGeneration]
    /\ st.lastUse \in [Slots -> 0..st.submitted]
    /\ st.grammar \in [Slots -> {0, 1}]
    /\ Len(st.queue) <= 2
    /\ \A i \in 1..Len(st.queue) :
        /\ st.queue[i].barrier \in {0, 1}
        /\ st.queue[i].prefill \in {0, 1}

OrderedCompletionsAt(st) ==
    /\ \A i \in 1..Len(st.queue) :
        st.completed < st.queue[i].fence
        /\ st.queue[i].fence <= st.submitted
    /\ \A i \in 1..(Len(st.queue) - 1) :
        st.queue[i].fence < st.queue[i + 1].fence

QueuedReferencesRetainOwnershipAt(st) ==
    \A i \in 1..Len(st.queue) :
        \A s \in st.queue[i].members :
            /\ st.phase[s] # Free
            /\ st.generation[s] = st.queue[i].generation[s]
            /\ st.lastUse[s] >= st.queue[i].fence

RetirementWaitsForCompletionAt(st) ==
    \A s \in Slots : st.phase[s] = Retiring => st.lastUse[s] > st.completed

FeedbackIsExclusiveAt(st) ==
    \A i \in 1..Len(st.queue) :
        st.queue[i].barrier = 1 =>
            /\ i = Len(st.queue)
            /\ (i = 2 => st.queue[1].barrier = 0
                      /\ ((st.queue[1].prefill = 1 /\ st.queue[2].prefill = 1)
                          \/ (st.queue[2].prefill = 0
                              /\ st.queue[1].members \cap st.queue[2].members = {})))

GrammarRequiresFeedbackBarrierAt(st) ==
    /\ \A s \in Slots : st.grammar[s] = 1 => st.phase[s] = Live
    /\ \A i \in 1..Len(st.queue) :
        (\E s \in st.queue[i].members : st.grammar[s] = 1) =>
            /\ st.queue[i].barrier = 1
            /\ Len(st.queue) = 1

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ OrderedCompletionsAt(st)
    /\ QueuedReferencesRetainOwnershipAt(st)
    /\ RetirementWaitsForCompletionAt(st)
    /\ FeedbackIsExclusiveAt(st)
    /\ GrammarRequiresFeedbackBarrierAt(st)

TypeOK == WellTyped(state)
OrderedCompletions == OrderedCompletionsAt(state)
QueuedReferencesRetainOwnership == QueuedReferencesRetainOwnershipAt(state)
RetirementWaitsForCompletion == RetirementWaitsForCompletionAt(state)
FeedbackIsExclusive == FeedbackIsExclusiveAt(state)
GrammarRequiresFeedbackBarrier == GrammarRequiresFeedbackBarrierAt(state)

QueueFence(st, i) == IF i <= Len(st.queue) THEN st.queue[i].fence ELSE 0
QueueMask(st, i) == IF i <= Len(st.queue) THEN Mask(st.queue[i].members) ELSE 0
QueueBarrier(st, i) == IF i <= Len(st.queue) THEN st.queue[i].barrier ELSE 0
QueuePrefill(st, i) == IF i <= Len(st.queue) THEN st.queue[i].prefill ELSE 0

Projection(st) == <<st.submitted, st.completed, st.phase[0], st.phase[1],
                    st.generation[0], st.generation[1], st.lastUse[0], st.lastUse[1],
                    QueueFence(st, 1), QueueFence(st, 2),
                    QueueMask(st, 1), QueueMask(st, 2),
                    QueueBarrier(st, 1), QueueBarrier(st, 2),
                    st.grammar[0], st.grammar[1],
                    QueuePrefill(st, 1), QueuePrefill(st, 2)>>

Decode(v) ==
    LET generation == [s \in Slots |-> v[5 + s]]
        entry(i) == [fence |-> v[8 + i], members |-> Members(v[10 + i]),
                     generation |-> [s \in Members(v[10 + i]) |-> generation[s]],
                     barrier |-> v[12 + i], prefill |-> v[16 + i]]
    IN [submitted |-> v[1], completed |-> v[2],
        phase |-> [s \in Slots |-> v[3 + s]], generation |-> generation,
        lastUse |-> [s \in Slots |-> v[7 + s]],
        grammar |-> [s \in Slots |-> v[15 + s]],
        queue |-> IF v[9] = 0 THEN <<>>
                  ELSE IF v[10] = 0 THEN <<entry(1)>> ELSE <<entry(1), entry(2)>>]

ObservedState(v) == Decode(v)

AllowedEdge(edge) ==
    LET before == Decode(edge[1])
        action == edge[2]
        after == Decode(edge[3])
    IN /\ Projection(before) = edge[1]
       /\ Projection(after) = edge[3]
       /\ ObservedSafe(before)
       /\ ObservedSafe(after)
       /\ CASE action[1] = 1 -> Admit(before, after, action[2])
         [] action[1] = 2 -> Commit(before, after, action[2], action[3] % 2, action[3] \div 2)
         [] action[1] = 3 -> Complete(before, after)
         [] action[1] = 4 -> Cancel(before, after, action[2])
         [] action[1] = 5 -> UnconfirmedDrain(before, after)
         [] action[1] = 6 -> ConfirmedDrain(before, after)
         [] action[1] = 8 -> FinishForPark(before, after, action[2])
         [] action[1] = 9 -> ToggleGrammar(before, after, action[2])
         [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
