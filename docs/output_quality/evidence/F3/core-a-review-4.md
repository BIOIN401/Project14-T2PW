# F3 core-A, review 4

**Verdict: APPROVE WITH SWITCH OFF.** Head reviewed: `ca41100d`.

The brief named `d4a86e05`. The branch moved during the review: `c372e12d` merged oq/train-1
`e5d86e16` and `ca41100d` changed two test pins. The source lines the branch adds are the same in
both merges, so what was found on `d4a86e05` holds for `ca41100d`. Each result below says which
head it was run on.

With `T2PW_SOURCE_ROUTER` off, nothing blocks the merge. The switch must not go on with a lookup
plug-in (core-B or outer) until B1 to B5 are fixed. P3 of review 3 is only half closed.

## Blocking before the switch goes on

None of these can happen on this branch alone, because nothing on it calls `write` with a real
answer.

**B1. A refused id is written back (P3, not closed).** `_refused_id` reads
`row["rejected_mapped_ids"]`. No code writes that key, and none of the 14 saved payloads has it.
Real refusals are in `row["mapping_meta"]["rejected_mapped_ids"]`, which
`pwml/compound_resolution.honoured_refused_ids` reads.
- Failing case: run the real OQ-18 `_drop` on CHEBI:15422, then `write` the same id. It goes back
  in, exactly as in the old code.
- Through the stages, a refused ChEBI id and a refused KEGG id both ended up in the payload, with
  the gap closed and counted as `online_database`.
- Of 25 refused ids in the saved payloads, 16 are accepted again. Examples: artemisinin
  dimethylallyl pyrophosphate C00235, biotin 7-keto-8-aminopelargonic acid C01092, chlorophyll
  Pchlide CHEBI:16673.
- The branch's own test passes because it uses the top-level key that no code writes.
- Fix: use `honoured_refused_ids(row)` and its normaliser, and test with the real `_drop`.

**B2. One bad gap undoes the others.** A lineage emptied by the real `_drop` makes `write` raise
`LineageError`. Core-B catches only `WriteRefused` and `SourceError`, so `_call_plugin` rolls back
the whole plug-in. In the probe two good answers were lost with the bad one.
Fix: turn it into `WriteRefused` inside `write`.

**B3. `write` accepts a second copy of a molecule.** It compares names only. All three were accepted:
- a new row "water" beside "H2O" with the same ChEBI 15377;
- a participant "water" on a step that already states "H2O";
- an id that another row already holds.

Fix: compare ids as well as names.

**B4. A guess counts as a verified source.** For tier 5, `_route` accepts any lower-case word:
`llm_guess`, `guess` and `the_model_said_so` all passed, and `sources_of` then reports
`verified: True`. Fix: accept only a rule that outer declares (`nad_nadp_partner`,
`hydrolase_water_balance`, `carboxy_lyase_co2_balance`), and none when outer is absent.

**B5. OQ-41 can turn a router step into a paper statement.** If a router step repeats a paper step
under another name, the second pass merges them. The paper step then carries the router step's
enzyme with no marker, and its lineage says "2 stated copies of one step". That is a false claim
about the paper. `consolidate_reactions` still does not skip steps with `source_route` or
`router_added`. Core-B's guards should stop such a copy; `write` does not.

## Review 3 points

| Point | Result | Case |
|---|---|---|
| P1 | closed | The old code refused `uniprot` and took `uniprot_id`, which the model does not read. The new code writes `uniprot`, the model reads Q9XYZ1, and `uniprot_id` is refused. |
| P2 | closed | Core-B `6264489b` with its sources silent and down, 4 study payloads: a second pass is the same 8 of 8. Report mode keeps every recorded row. |
| P3 | **not closed** | All-or-nothing writing works. Refused ids do not: see B1. |
| P4 | closed | After a real drop, `sources_of` goes from 1 to 0 and the tiers are empty. |
| P5 | closed | With the OQ-42 module on urea, 7 gaps are marked as handled by `compartment_gaps`. With that stage off they read `open_not_looked`. |

P1, P2 and P5 were run on `d4a86e05`. P3 was run on `ca41100d`.

## Stage merge

- Only `final_payload_stages.py` was merged by hand, and it is right. Order: ids, chebi_crosscheck,
  anchoring, consolidation, fill, report.
- All 8 combinations of anchoring, consolidation and router run in that order, with
  `T2PW_COMPARTMENT_GAPS` and `T2PW_EXTEND` set. The report section appears only with the router on.
- The branch removes no source line of train-1, so nothing of OQ-41, OQ-43, OQ-70, OQ-72 or F2 is lost.
- **OQ-42 is not in train-1 and not on this branch**, so there was nothing to lose.
  `T2PW_COMPARTMENT_GAPS` has no reader here. `T2PW_EXTEND` is read only in `vision/extend`.

## Switch off: no difference

`ca41100d` against train-1 `e5d86e16`, 14 saved pathways, sources read from equal exports, 0 crashes:

| Compared | Count | Differences |
|---|---|---|
| Payloads (4 switch settings) | 56 | 0 |
| SVG (auto style), SBML, SBGN, KGML | 28 each | 0 |
| PWML | 14 | 0 |
| Live entry, resolver accepts | 28 | 0 |
| Live entry, resolver refuses once | 28 | 0 |

The values 0, false, off, empty, no and 2 all behave as off (4 pathways).

## Switch on, no plug-in

- 56 of 56 payloads equal train-1 once the `source_router` section and the tier labels on
  database-added items are set aside. Drawings and exports are identical.
- A second pass changes nothing, 56 of 56. No stage errors, and no addition without a source.
- Labels: artemisinin 8, biotin 12, urea 41 with anchoring and 36 with everything on.

## Source names (item 5)

Not needed for this merge. Both must be fixed in core-A before outer is wired, because outer may
not edit the router.
- `_PLANNED` says `europe_pmc` and `named_rule`, but `_route` writes `paper` and `rule`. A search
  that ran therefore leaves a false `not_checked` row beside its answer. Use one name for each.
- Unchecked rule names: see B4.

## Should-fix

1. `find_unsourced` no longer matches F2, although its docstring says it does. It misses 11 of F2's
   16 unsourced steps in five pathways (urea 5 against 0, irinotecan_live 4 against 0,
   artemisinin 4 against 2). It counts enzyme quotes and does not ask that the quote name a main
   participant.
2. After the pre-freeze resolver refuses once, switch on keeps the final fill where switch off undoes
   it, whenever the other stages changed nothing. The result then equals train-1's accepted payload
   (14 of 14 with no other switch), so nothing is lost, but it is a difference to know about.
3. `markers_of` still lists `router_ids` after the id was dropped.
4. A planned row says `source_not_built` although the plug-in exists.
5. The next train-1 merge (`9ff9039a`, OQ-50) conflicts in `tests/test_oq_18_chebi_crosscheck.py`:
   the pin must list `resolve_states` and keep the router filter. The stages file merges by itself
   in the right order.

## Not checked

- The full suite, SMOKE, golden and equivalence runs. The worker owns them, and **the merge still
  needs them green on `ca41100d`**.
- The two pins failed when I ran them on `d4a86e05`. I read the fix in `ca41100d` but did not run it.
- Any live lookup; core-B and outer as code; SVG styles other than auto.
- OQ-42 with the final head, and OQ-50 with the router in a run (merge dry run only).

## Where the probes are

Scratch, not committed: `C:/t/vis-runs/scratch/oq/F3ca-rv4/` (about 250 MB). Logs:
`C:/t/vis-runs/logs/oq/F3ca-rv4-p1b.log`, `-p2.log`, `-p3.log`. The runs `-p1` and `-p1r` were
faulty and are not used here: the first crashed in my probe, and the second compared unequal trees.
