# VIS-31: stoichiometry and direction in the served SBML

Branch `vis/vis31-stoich-direction` (from `vis/sbml-1203`, contains VIS-30). Code: `src/t2pw/clean_model/export/sbml.py` only.

## What changed

The exporter now counts, from what it actually wrote, how much direction and stoichiometry the paper stated, and
reports it in one place: a model annotation `t2pw:statedCounts` with attributes `reactions` (reactions plus transports),
`directionStated`, `speciesReferences` (reactant and product references, transports included) and `stoichiometryStated`,
plus one model notes line ("Direction stated for X of N reactions and transports; stoichiometry stated for Y of M
participant references. ..."). No value is chosen differently: no defaults, no evidence parsing, `reversible` values
unchanged. Test: `tests/test_vis31_stated_counts.py` (all-unstated gives 0/3 and 0/6 with no `stoichiometry=` anywhere;
one stated direction and one stated stoichiometry give 1/3 and 1/6).

## Investigation: is direction or stoichiometry stated anywhere upstream? (9 pathways)

Source: independent opus read, `C:/t/vis-runs/scratch/sm-s/verify31/ANSWER.md` (scripts and outputs beside it).

| Layer | Direction / reversible | Participant coefficient | Evidence |
|---|---|---|---|
| Stage-1 prompt and schema | not asked; no field (`llm/prompts/pwml_system.txt:313-335`, `pipeline/payload_models.py:355-367`) | not asked; participants are bare strings (reaction inputs/outputs `pwml_system.txt:316-317`; complex components `:282`). Schema accepts dict participants with `stoichiometry`/`coefficient` (`payload_models.py:327-342`) and any extra key (`:63-64`) | 0 keys in stage1 and merged payloads, all 9 |
| RAG prose extractor | asks `reversible` true only if stated, else false (`rag/extract.py:59-64`); missing becomes False (`:249`) | asks a coefficient only if stated (`extract.py:174-205`) | `reversible` 24 times, all False; one stoichiometry 3 (enterobactin "DHB molecules"), rejected `no_local_evidence_span` |
| RAG synthesize | `_reaction_row` never writes `reversible` (`rag/synthesize.py:1620-1666`; intent at `:1934-1940`) | keeps counts other than 1 (`:1608-1611`) | 2 admitted rows, both reversible False, no coefficient. lipid-a: 13 reversible=True candidates among the shown rows, all rejected (a lower bound: 2389 of 2589 report rows are not shown) |
| final_payload.json | 0 reaction/transport keys `direction`, `reversible` | 0 `stoichiometry`/`coefficient` on reactions or transports; 0 numeric-prefix participants | all 9. The only `stoichiometry` keys are on complex components, always 1 (code default: `mapping/map_ids.py:1206-1210` and others) |
| PWML / pwml_ir | `direction` is the IR default `>` everywhere (`pwml/ir.py:988-994`, read at `:2211`); writer Right | `1` default (`ir.py:1004`, `:1016-1017`); nil in coenzyme-a for 6 components (`ir.py:1751-1757`) | all 9 |
| Clean model | `reversible`/`direction` payload keys land in `Reaction.extras` (`clean_model/model.py:112-113`, `:385-387`) | participant `stoichiometry` relabelled "default" or "inferred", never "paper" (`model.py:163-164`) | nothing reaches label "paper" |
| SBML | placeholder `reversible="false"` plus `directionStated=false`; transports hard-coded (`export/sbml.py` `_direction`, `transport_el`) | attribute omitted, `t2pw:stoichiometry state="unstated"` (`_spref`) | see table below |

One stated count is lost upstream: chlorophyll "ALAD reaction" evidence says "two molecules of ALA are condensed ...",
but the payload has a bare string input and PWML writes 1.

## Before / after (the 9 served SBMLs, regenerated with the VIS-30 script on the committed tree)

"Reactions" = reactions plus transports. `reversible="true"` count, `directionStated=true` count and `stoichiometry=`
attribute count are 0 for every pathway, before and after.

| pathway | reactions | direction stated | stoich. refs | stoichiometry stated |
|---|---|---|---|---|
| menaquinone | 15 | 0 | 32 | 0 |
| enterobactin | 9 | 0 | 25 | 0 |
| lipid-a | 37 | 0 | 87 | 0 |
| ceramide-sphingolipid | 16 | 0 | 37 | 0 |
| chlorophyll | 21 | 0 | 46 | 0 |
| coenzyme-a | 14 | 0 | 31 | 0 |
| sour-taste | 7 | 0 | 14 | 0 |
| furochromone | 10 | 0 | 27 | 0 |
| ent-item6 | 10 | 0 | 26 | 0 |

The target "every reaction whose source states it has it in the SBML" holds vacuously: nothing is stated upstream, so
0 -> 0 everywhere. What is new is that the 0 is now countable in the file (`t2pw:statedCounts`, notes line).

libsbml `checkConsistency`: 0 errors on all 9; warnings equal the VIS-30 after numbers (26, 26, 68, 35, 71, 33, 20, 22, 29).
PWML, KGML and SBGN bytes are identical to the VIS-30 after files in all 9. Evidence: `docs/webserver/evidence/VIS-31/stats.json`,
`validate.json`.

## Open questions for the product owner

**Q1. How do we obtain stated direction and stoichiometry?** Today the answer for all 9 pathways is "nothing is stated".
- (a) Extend Stage 1 (prompt, `payload_models.py` field, normaliser). Biology path, every pathway. A prompt edit shifts all
  Stage-1 output (temperature 0 is not deterministic), and keys named `direction` or participant `stoichiometry` are read by
  the PWML builder (`pwml/ir.py:2211`, `:1016`), so PWML bytes would change (`Both`, counts of 2). Needs a live A/B over the
  corpus with repeats, SMOKE, gold readers, golden seams: days. Highest no-regression risk. Choosing key names the IR does not
  read avoids the PWML change but not the Stage-1 drift.
- (b) Keep the RAG extractor's `reversible` and coefficients through `rag/synthesize.py:1608-1666`. Small, biology path
  (`rag/`). `rag/extract.py:249` turns missing into False, so False is not "stated irreversible" unless that is fixed too.
  0 rows change in these 9 (2 admitted rows, both False; lipid-a's 13 True candidates were rejected). PWML unchanged if the
  key is `reversible` (the IR reads only `direction`): verify with an offline replay. Cost: small code plus rag tests plus
  SMOKE plus replay of the 9; a real yield test needs live RAG runs. Also makes the code match its own comment at
  `synthesize.py:1934-1940`.
- (c1) The clean model reads stated payload keys and labels them "paper" (`model.py:385-387`, `:163-164`, `sbml.py` transports).
  Not biology; hours. Required for (a) or (b) to reach SBML at all. Changes nothing today.
- (c2) Parse reversibility and counts from the verbatim evidence quotes in the clean model (no LLM). Not biology path. Would
  recover chlorophyll ALAD "two molecules of ALA" and nothing else in these 9 (0 of 114 reactions use reversibility words).
  Risk: a heuristic labelled "paper"; needs a precision check of the regex on corpus quotes.
- (d) Leave unstated (today, with the count line). No risk, no gain.
- Recommendation: (d) now, plus (c1) when (b) is taken. (b) is the cheapest honest source with no PWML change; do (a) only if
  the paper needs stated direction across the corpus and the A/B budget exists. (c2) only if the precision check passes and
  the label is "inferred", not "paper".

**Q2. When direction is unstated, write `reversible="false"` (today) or `"true"`?** `reversible` is required in L3V2, so a
value must be written. `false` matches the drawn arrow and PWML Right but asserts irreversibility to flux/constraint tools.
`true` is the weaker claim (does not forbid reverse flux) but contradicts the arrow and would make every reaction look
reversible. Either way `t2pw:directionStated=false` and the note stay. Cost to change (corrected after review):
`_direction` in `export/sbml.py` is also used by the KGML exporter (`export/kgml.py:202`, reaction type written at
`:178`), so KGML bytes would flip too unless KGML keeps its own default; transports are hard-coded `reversible=False`
(`export/sbml.py:642`) and need the same change; the placeholder texts (`export/sbml.py:598`, `:645`, `:743-744`) and the
comment at `kgml.py:172` must be reworded; tests in `tests/test_clean_model_sbml.py` and `tests/test_vis31_stated_counts.py`
update, and all served SBML (and KGML) files regenerate. No PWML effect (PWML is written by `pwml/`, which this does not
touch).

**Q3. Is a passage the RAG path retrieved from another paper "stated" (label "paper")?** Currently a `rag_retrieval`
lineage would be labelled "inferred" and never written. Calling it "paper" means SBML would assert another paper's direction
or coefficient for this pathway. Decides whether (b) can ever reach SBML.

**Q4. Complex component counts.** The `stoichiometry: 1` on complex components is a code default
(`map_ids.py:1206-1210`; the SQL at `:1192-1196` selects no count column). Does PathBank `protein_complex_proteins` hold a
count column? Needs a read-only DB query, not done here. If it does, these 1s are lost database values and could be written
as "db". `curation/audit_json_llm.py:603-661` reads counts from evidence ("2 subunits of X") and the clean model labels them
"inferred" (`model.py:164`); should those be "paper"?

## Dead ends and notes
- First queue attempt of the test job lost a lock race to my own regeneration job (BW_EXIT 95); queue.sh retried.
- No upstream source states direction or a participant coefficient in these 9 pathways, so no served value could be improved
  without a biology change (out of this track).

## Review

Opus review 1 (`C:/t/vis-runs/scratch/sm-s/review31/REVIEW.md`): APPROVE WITH NITS. Fixed here (docs): the Q2 cost
claim (KGML shares `_direction`; transports hard-coded), the `pwml_system.txt` line refs, and the lipid-a lower-bound note.
Not fixed (latent, no caller today): `_Exporter.cnt` is set in `__init__`, so calling `build()` twice on one exporter
doubles the counts (the existing `omissions` list behaves the same); the test has no Unknown-participant or no-cargo
transport case (the code skips both before counting).
