# OQ-40 (Sonnet, high effort): anchor every reaction to Rhea and complete it

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Then `docs/output_quality/PLAN.md` findings F1 to F3,
section 5 (design A) and section 9 (risks).
Worktree `C:/t/oq/OQ-40`, branch `oq/OQ-40-rhea-anchoring`, cut after OQ-02 is merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-40/`.

This is the most important task of the track. It is where cofactors and by-products come from, and what the
consolidation task (OQ-41) builds on. A wrong anchor puts false chemistry into the output with a database's
authority behind it. **When in doubt, do not anchor.**

## Defect

No delivered pathway shows a complete reaction. "pimelic acid => pimeloyl-CoA" has no ATP, CoA, AMP or diphosphate.
"SN-38 => SN-38G" has no UDP-glucuronate or UDP. "ornithine => putrescine" has no CO2. The papers do not state
these, the extraction prompt rightly forbids guessing them, and nothing after extraction adds them.

Decision D-OQ1 (PO, 2026-12-08): they may be added from a curated database record, labelled with source and
accession. An LLM never writes an equation.

## What exists to reuse

- `src/t2pw/clean_model/fill/sources.py`: `RHEA` and `rhea_by_ec` (about line 200). It already queries the Rhea REST
  service with `columns=rhea-id,equation,ec` and then throws the equation away. Also `chebi_compound` and
  `uniprot_entry` in the same file.
- `src/t2pw/clean_model/fill/cache.py` and `http.py`: a cached, throttled fetcher. Use it. With a warm cache the
  stage is offline and repeatable. `service/final_payload.py` shows how a fetcher with a time budget and a circuit
  breaker is built (`_live_fetcher`, `_cap_to_job_deadline`).
- `src/t2pw/vision/currency.py` and `src/t2pw/pipeline/cofactor_policy.py`: the lists that say which molecules are
  side molecules. Use them to tell a step's main substrate and product from its cofactors.
- `src/t2pw/service/final_payload_stages.py` (OQ-02): register your stage there. Do not add another hook.

## Step 1: look before you build (about 30 minutes)

Write a script that fetches three known reactions from Rhea and saves the raw responses under
`docs/output_quality/evidence/OQ-40/probe/`. Find out, from the real responses and not from this brief:

- which columns give the participants' ChEBI ids, in what order, and how the coefficient is written in `equation`;
- how to query by UniProt accession, by EC number, by ChEBI id, and by free text;
- how a generic record with class participants ("an alcohol", "RH") looks.

Then measure the hard part on real data: for the main substrate and product of each reaction in the four study
runs' `final_mapped.json`, how many have a ChEBI id at all, and how many of those ids appear in any Rhea reaction
as they stand. Rhea uses the charged form a molecule has at pH 7.3 (ATP(4-), the biotin anion); our ids are often
the neutral form. Report the two hit rates. That number decides how much of Step 2's family matching you need.

## Step 2: the stage

New module `src/t2pw/service/final_payload_reactions.py`, one entry `anchor_reactions(payload, ctx) -> report`.

For each reaction:

1. **Main participants** are its inputs and outputs that are not side molecules.
2. **Candidates** from Rhea, by whatever the reaction offers, in this order: the enzyme's UniProt accession; the
   enzyme's EC number; the ChEBI ids of a main substrate and a main product together; free text of the enzyme name
   with a main participant.
3. **A candidate anchors the reaction only if all of these hold:**
   - every main input matches a participant on one side and every main output matches a participant on the other;
   - the enzyme fits: the candidate came from the enzyme's own accession or EC, or the reaction's enzyme has no
     identifier and exactly one candidate satisfies the first condition;
   - no stated participant sits on the wrong side.
   "Matches" means the same molecule: the same ChEBI id; or ids joined by ChEBI's conjugate-acid, conjugate-base or
   tautomer relations; or the same name or synonym after normalising. Build this as one function,
   `same_molecule(a, b)`, with tests, because OQ-41 and the scorer will lean on it.
4. **More than one candidate left:** if `ctx["chat_fn"]` is present, ask the model to choose one of the listed
   candidates or "none", showing it the paper's evidence quote for the step. It chooses from the list; it writes
   nothing else. No `chat_fn`: not anchored, candidates recorded.
5. **On an anchor, write onto the reaction** a `completion` object: `source: "rhea"`, `rhea_id`, `ec`, the equation
   exactly as Rhea prints it, the orientation used (paper's substrate on the left), and for every participant of
   the equation its name, ChEBI id, coefficient and whether the paper stated it. Then add the participants the paper
   did not state to `inputs` and `outputs`.
   - A molecule already in the payload is reused (by `same_molecule`), never duplicated.
   - A new molecule becomes a compound row with Rhea's ChEBI name and id and a provenance entry that says
     database, Rhea, the accession. It is placed in the reaction's own state.
   - Nothing the paper stated is removed or renamed. A stated participant Rhea does not have is kept and listed
     under `completion.paper_only`.
   - Coefficients go in `completion`, not into `inputs`/`outputs`, which stay lists of names.
6. **Generic anchor.** If the only fitting record is an enzyme-class record with class placeholders, add only its
   concrete small molecules (those with a defined structure in ChEBI), set `source: "rhea_generic"`, and record the
   placeholders you did not add. Irinotecan is the test: esterase, glucuronosyltransferase, P450, glucuronidase.
7. **Balance.** For a specific (non-generic) anchor, check element balance with ChEBI formulas where every
   participant has one. Rhea records are balanced, so an imbalance means a molecule was matched wrongly: undo the
   anchor and record why.
8. **No anchor is a normal result.** The reaction is left exactly as it was, with
   `completion: {"source": "none", "reason": ..., "candidates": [...]}`.

Rules for the stage as a whole:

- No fetcher, an exhausted time budget or `ctx["offline"]` true: use cached answers only; with none, do nothing and
  say so. With an empty cache and no network the payload is byte-identical. This keeps the golden tests green.
- Idempotent: running it twice changes nothing the second time.
- Never raises; the seam restores the payload if it does, but do not rely on that.
- Direction: keep the paper's. Do not mark a reaction reversible because Rhea's master record is undirected.
- Transports are not anchored in this task.

## Hints from the planner's memory. Unverified. Check each against Rhea before relying on it

Expected enzyme classes: BioW 6.2.1.14, BioF 2.3.1.47, BioA 2.6.1.62, BioD 6.3.3.3, BioB 2.8.1.6; NAGS 2.3.1.1,
CPS1 6.3.4.16, OTC 2.1.3.3, ASS1 6.3.4.5, ASL 4.3.2.1, arginase 3.5.3.1, NOS 1.14.13.39, ODC 4.1.1.17, glutamine
synthetase 6.3.1.2; FPP synthase 2.5.1.10, amorphadiene synthase 4.2.3.24, CYP71AV1 1.14.14.114, DBR2 1.3.1.92;
carboxylesterase 3.1.1.1, UDP-glucuronosyltransferase 2.4.1.17, beta-glucuronidase 3.2.1.31.

## Check

- `tests/test_oq_40_*.py`, all offline, driven by a fake fetcher that replays responses you recorded into
  `tests/data/oq40/`: a specific anchor adds the right cofactors with coefficients; a wrong-side participant blocks
  the anchor; two candidates and no `chat_fn` gives no anchor; a generic record adds only concrete molecules; an
  imbalance undoes the anchor; offline with an empty cache changes nothing; idempotence; `same_molecule` on neutral
  and charged ids.
- Replay the four study runs through the seam (the kit `C:/t/vis-runs/oqkit/oq.sh` does this once OQ-00a lands;
  until then use your own script). Report per pathway: reactions, specifically anchored, generically anchored, not
  anchored with the reason for each, participants added, and the completion score against
  `docs/output_quality/reference/<slug>.json` when OQ-00b has delivered it. **Zero wrong additions** is the gate.
  A low anchor rate with zero wrong additions is acceptable and gets reported; any wrong addition is not.
- The replay fills the on-disk fetch cache. Say where it is. Do not commit it unless it is small and the orchestrator
  asks.

## Boundary

`src/t2pw/service/final_payload_reactions.py` (new), `src/t2pw/clean_model/fill/sources.py` (Rhea and ChEBI
functions), one registration line in `src/t2pw/service/final_payload_stages.py`, `tests/test_oq_40_*.py`,
`tests/data/oq40/`.

## Not yours

Merging duplicate steps and removing lumped or contradicting ones: OQ-41, which you will be given next. Showing the
additions in the drawing (OQ-60) and the SBML (OQ-70). They read the `completion` object, so write its shape down
exactly in your RESULT doc.
