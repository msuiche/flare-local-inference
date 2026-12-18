--------------------- MODULE ReclaimedPageMasking ---------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets

VARIABLE state

\* Three physical KV pages: {0, 1} are device VRAM pages, {2} is a host VMM page.
\* Snapshot 0 aliases onto device page 1; snapshot 1 aliases onto host page 2.
\* Snapshots 2 and 3 have empty alias ranges (0..0) and back the quiescent
\* complete-page checkpoint `cp` initially resident on clean device page 0.
\*
\* Read-side masking invariant (Refs #116):
\* When `release_snapshot` drops the last snapshot reference on an aliased page,
\* the page returns directly to `free_pages` WITHOUT zeroing. Its physical bytes
\* may retain arbitrary non-FP8 bit patterns (`0x7F`/`0xFF`, modeled by `junkMask`)
\* across subsequent GPU request allocations, `HostStore::fetch` prefix restores,
\* and two-tier KV migrations. Complete-page writes and checkpoint migrations
\* (`cache.rs`; `KvMigrationWorker` on local and threaded executors,
\* `GraphExecutor::migrate_kv_pages` on multi-host `Parallel` executors)
\* overwrite all destination
\* `plane.unit_bytes`, clearing `junkMask` on the destination page, whereas
\* partial GPU allocations (`valid = 1`) and partial restores retain unwritten
\* junk bytes in slots at or past the valid token length.
\*
\* Correctness is enforced on the KV read side: every reader clamps token reads
\* to `[0, reqValid)` (`1` = partial page with unwritten tail, `2` = full page)
\* and replaces/predicates out-of-range V/scale/index operands with zero before
\* MMA or reduction, so unwritten junk tail bytes are never exposed.
Pages == {0, 1, 2}
DevicePages == {0, 1}
HostPages == {2}
SnapPages == {1, 2}
NonePage == 3
ValidCounts == {1, 2}

Bits(mask) == {p \in Pages : (mask \div (2 ^ p)) % 2 = 1}
Mask(ids) == (IF 0 \in ids THEN 1 ELSE 0)
           + (IF 1 \in ids THEN 2 ELSE 0)
           + (IF 2 \in ids THEN 4 ELSE 0)

\* Initial state:
\*   cpPage = 0 (clean complete-page checkpoint on device page 0)
\*   aliasedMask = 6 ({1, 2} held by snapshots 0 and 1)
\*   freeMask = 0, junkMask = 0
\*   reqPage = 3 (none), reqValid = 0, reqReadExtent = 0
\*   restorePage = 3 (none), migDir = 0 (none), migDst = 3 (none)
Initial == [
    cpPage |-> 0,
    aliasedMask |-> 6,
    freeMask |-> 0,
    junkMask |-> 0,
    reqPage |-> NonePage,
    reqValid |-> 0,
    reqReadExtent |-> 0,
    restorePage |-> NonePage,
    migDir |-> 0,
    migDst |-> NonePage
]
Init == state = Initial

\* Release an aliased snapshot: last ref drops to zero, returning the page directly
\* to `free_pages` with arbitrary snapshot row bytes (`junkMask`) left IN PLACE.
ReleaseSnapshot(before, after, p) ==
    /\ p \in SnapPages
    /\ p \in Bits(before.aliasedMask)
    /\ after = [before EXCEPT
           !.aliasedMask = Mask(Bits(before.aliasedMask) \ {p}),
           !.freeMask = Mask(Bits(before.freeMask) \cup {p}),
           !.junkMask = Mask(Bits(before.junkMask) \cup {p})]

\* Reserve an aliased snapshot over a currently free alias page (removes from free_pages).
ReserveSnapshot(before, after, p) ==
    /\ p \in SnapPages
    /\ p \in Bits(before.freeMask)
    /\ after = [before EXCEPT
           !.aliasedMask = Mask(Bits(before.aliasedMask) \cup {p}),
           !.freeMask = Mask(Bits(before.freeMask) \ {p})]

\* Normal GPU allocation via RequestScheduler::commit(): consumes a free page `p`
\* (which MAY carry arbitrary junk in `junkMask`, with NO zeroing) into an active
\* request's private page table with `valid \in {1, 2}` live tokens. Partial writes
\* (`valid = 1`) leave junk bytes in the unwritten tail untouched; full-page writes
\* (`valid = 2`) overwrite every slot of `p` and clear `p` from `junkMask`.
CommitReuse(before, after, p, valid) ==
    /\ before.reqPage = NonePage
    /\ p \in Bits(before.freeMask)
    /\ valid \in ValidCounts
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {p}),
           !.junkMask = IF valid = 2
                        THEN Mask(Bits(before.junkMask) \ {p})
                        ELSE before.junkMask,
           !.reqPage = p,
           !.reqValid = valid,
           !.reqReadExtent = 0]

\* Read-side masked KV access: records the observed read extent `readExtent` on
\* `reqPage`. Clamping `readExtent \in 1..before.reqValid` keeps reads strictly
\* within written tokens so junk tails (`p \in Bits(junkMask)` at `>= reqValid`)
\* are never exposed.
MaskedRead(before, after, readExtent) ==
    /\ before.reqPage \in Pages
    /\ readExtent \in 1..before.reqValid
    /\ after = [before EXCEPT !.reqReadExtent = readExtent]

\* Request finishes/cancels and returns its private page to free_pages.
\* Any unwritten tail junk remains in `junkMask` untouched.
FinishRequest(before, after) ==
    /\ before.reqPage \in Pages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.reqPage}),
           !.reqPage = NonePage,
           !.reqValid = 0,
           !.reqReadExtent = 0]

\* Host prefix restore (`HostStore::fetch`) reserves a free inbound page `p` directly
\* WITHOUT pre-zeroing, even when `p \in Bits(junkMask)`.
BeginHostRestore(before, after, p) ==
    /\ before.restorePage = NonePage
    /\ p \in Bits(before.freeMask)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {p}),
           !.restorePage = p]

\* Host prefix restore writes `valid \in {1, 2}` prefix tokens onto `restorePage`
\* (leaving unwritten tail junk in place if `valid = 1`, clearing `junkMask` on a
\* full-page overwrite `valid = 2`) and returns the page to `free_pages`.
FinishHostRestore(before, after, valid) ==
    /\ before.restorePage \in Pages
    /\ valid \in ValidCounts
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.restorePage}),
           !.junkMask = IF valid = 2
                        THEN Mask(Bits(before.junkMask) \ {before.restorePage})
                        ELSE before.junkMask,
           !.restorePage = NonePage]

\* Aborted host restore returns `restorePage` to `free_pages` with `junkMask` intact.
AbortHostRestore(before, after) ==
    /\ before.restorePage \in Pages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.restorePage}),
           !.restorePage = NonePage]

\* Two-tier device->host demotion reserves a free host destination page (may hold junk).
BeginDemote(before, after, dst) ==
    /\ before.migDir = 0
    /\ before.cpPage \in DevicePages
    /\ dst \in (Bits(before.freeMask) \cap HostPages)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
           !.migDir = 1,
           !.migDst = dst]

\* Complete-page demotion (`KvMigrationWorker` or `GraphExecutor::migrate_kv_pages`) copies full
\* `plane.unit_bytes` from `cpPage` onto `migDst` without pre-zeroing,
\* overwriting all destination bytes and clearing `migDst` from `junkMask`.
CommitDemote(before, after) ==
    /\ before.migDir = 1
    /\ before.migDst \in HostPages
    /\ after = [before EXCEPT
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.cpPage}),
           !.junkMask = Mask(Bits(before.junkMask) \ {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage]

\* Aborted demotion returns `dst` to `free_pages` with `junkMask` intact.
AbortDemote(before, after) ==
    /\ before.migDir = 1
    /\ before.migDst \in HostPages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage]

\* Two-tier host->device promotion reserves a free device destination page (may hold junk).
BeginPromote(before, after, dst) ==
    /\ before.migDir = 0
    /\ before.cpPage \in HostPages
    /\ dst \in (Bits(before.freeMask) \cap DevicePages)
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \ {dst}),
           !.migDir = 2,
           !.migDst = dst]

\* Complete-page promotion (`KvMigrationWorker` or `GraphExecutor::migrate_kv_pages`) copies full
\* `plane.unit_bytes` from `cpPage` onto `migDst` without pre-zeroing,
\* overwriting all destination bytes and clearing `migDst` from `junkMask`.
CommitPromote(before, after) ==
    /\ before.migDir = 2
    /\ before.migDst \in DevicePages
    /\ after = [before EXCEPT
           !.cpPage = before.migDst,
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.cpPage}),
           !.junkMask = Mask(Bits(before.junkMask) \ {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage]

\* Aborted promotion returns `dst` to `free_pages` with `junkMask` intact.
AbortPromote(before, after) ==
    /\ before.migDir = 2
    /\ before.migDst \in DevicePages
    /\ after = [before EXCEPT
           !.freeMask = Mask(Bits(before.freeMask) \cup {before.migDst}),
           !.migDir = 0,
           !.migDst = NonePage]

Step(before, after) ==
    (\E p \in SnapPages : ReleaseSnapshot(before, after, p) \/ ReserveSnapshot(before, after, p))
    \/ (\E p \in Pages, v \in ValidCounts : CommitReuse(before, after, p, v))
    \/ (\E r \in ValidCounts : MaskedRead(before, after, r))
    \/ FinishRequest(before, after)
    \/ (\E p \in Pages : BeginHostRestore(before, after, p))
    \/ (\E v \in ValidCounts : FinishHostRestore(before, after, v))
    \/ AbortHostRestore(before, after)
    \/ (\E dst \in Pages : BeginDemote(before, after, dst))
    \/ CommitDemote(before, after)
    \/ AbortDemote(before, after)
    \/ (\E dst \in Pages : BeginPromote(before, after, dst))
    \/ CommitPromote(before, after)
    \/ AbortPromote(before, after)
Next == Step(state, state')

WellTyped(st) ==
    /\ st.cpPage \in Pages
    /\ st.aliasedMask \in 0..7
    /\ st.freeMask \in 0..7
    /\ st.junkMask \in 0..7
    /\ st.reqPage \in 0..NonePage
    /\ st.reqValid \in 0..2
    /\ st.reqReadExtent \in 0..2
    /\ st.restorePage \in 0..NonePage
    /\ st.migDir \in 0..2
    /\ st.migDst \in 0..NonePage

ReqSet(st) == IF st.reqPage \in Pages THEN {st.reqPage} ELSE {}
RestoreSet(st) == IF st.restorePage \in Pages THEN {st.restorePage} ELSE {}
MigSet(st) == IF st.migDst \in Pages THEN {st.migDst} ELSE {}

PagePartitionAt(st) ==
    LET cp == {st.cpPage}
        aliased == Bits(st.aliasedMask)
        free == Bits(st.freeMask)
        req == ReqSet(st)
        res == RestoreSet(st)
        mig == MigSet(st)
    IN /\ aliased \subseteq SnapPages
       /\ cp \cap aliased = {}
       /\ cp \cap free = {}
       /\ cp \cap req = {}
       /\ cp \cap res = {}
       /\ cp \cap mig = {}
       /\ aliased \cap free = {}
       /\ aliased \cap req = {}
       /\ aliased \cap res = {}
       /\ aliased \cap mig = {}
       /\ free \cap req = {}
       /\ free \cap res = {}
       /\ free \cap mig = {}
       /\ req \cap res = {}
       /\ req \cap mig = {}
       /\ res \cap mig = {}
       /\ (cp \cup aliased \cup free \cup req \cup res \cup mig) = Pages

\* A read exposes unwritten junk tail bytes iff the active request page carries
\* residual junk (`p \in Bits(st.junkMask)`) and `reqReadExtent` exceeds `reqValid`.
JunkTailExposedAt(st) ==
    \E p \in Bits(st.junkMask) :
        st.reqPage = p /\ st.reqReadExtent > st.reqValid

\* Read-side masking safety (stated purely over state variables, independently of
\* transitions):
\* - Published complete-page checkpoints (`cpPage`) and full-page active requests
\*   (`reqValid = 2`) overwrite all page slots and carry no residual junk bit.
\* - Active request bounds and observed read extent are well-formed (`0` when idle,
\*   `<= reqValid` when active).
\* - No observed read on a junk-bearing page exposes unwritten tail bytes past
\*   `reqValid` (`~JunkTailExposedAt`).
ReaderMaskingSafeAt(st) ==
    /\ st.cpPage \notin Bits(st.junkMask)
    /\ (st.reqPage \in Pages <=> st.reqValid \in ValidCounts)
    /\ (st.reqPage = NonePage => (st.reqValid = 0 /\ st.reqReadExtent = 0))
    /\ (st.reqPage \in Pages /\ st.reqValid = 2 => st.reqPage \notin Bits(st.junkMask))
    /\ (st.reqPage \in Pages => st.reqReadExtent <= st.reqValid)
    /\ ~JunkTailExposedAt(st)

MigrationAndRestoreConsistencyAt(st) ==
    /\ (st.migDir = 0 <=> st.migDst = NonePage)
    /\ (st.migDir = 1 => st.cpPage \in DevicePages /\ st.migDst \in HostPages)
    /\ (st.migDir = 2 => st.cpPage \in HostPages /\ st.migDst \in DevicePages)

ObservedSafe(st) ==
    /\ WellTyped(st)
    /\ PagePartitionAt(st)
    /\ ReaderMaskingSafeAt(st)
    /\ MigrationAndRestoreConsistencyAt(st)

TypeOK == WellTyped(state)
PagePartition == PagePartitionAt(state)
ReaderMaskingSafe == ReaderMaskingSafeAt(state)
MigrationAndRestoreConsistency == MigrationAndRestoreConsistencyAt(state)

Projection(st) == <<st.cpPage, st.aliasedMask, st.freeMask, st.junkMask,
                    st.reqPage, st.reqValid, st.reqReadExtent,
                    st.restorePage, st.migDir, st.migDst>>
Decode(v) == [
    cpPage |-> v[1],
    aliasedMask |-> v[2],
    freeMask |-> v[3],
    junkMask |-> v[4],
    reqPage |-> v[5],
    reqValid |-> v[6],
    reqReadExtent |-> v[7],
    restorePage |-> v[8],
    migDir |-> v[9],
    migDst |-> v[10]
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
       /\ CASE action[1] = 1 -> ReleaseSnapshot(before, after, action[2])
            [] action[1] = 2 -> ReserveSnapshot(before, after, action[2])
            [] action[1] = 3 -> CommitReuse(before, after, action[2], action[3])
            [] action[1] = 4 -> MaskedRead(before, after, action[2])
            [] action[1] = 5 -> FinishRequest(before, after)
            [] action[1] = 6 -> BeginHostRestore(before, after, action[2])
            [] action[1] = 7 -> FinishHostRestore(before, after, action[2])
            [] action[1] = 8 -> AbortHostRestore(before, after)
            [] action[1] = 9 -> BeginDemote(before, after, action[2])
            [] action[1] = 10 -> CommitDemote(before, after)
            [] action[1] = 11 -> AbortDemote(before, after)
            [] action[1] = 12 -> BeginPromote(before, after, action[2])
            [] action[1] = 13 -> CommitPromote(before, after)
            [] action[1] = 14 -> AbortPromote(before, after)
            [] action[1] = 15 -> after = before
            [] OTHER -> FALSE

Spec == Init /\ [][Next]_state
=============================================================================
