# Plan to 80%: jobs 28–32, final 32-row run (2026-12-19)

Code at `df3c1c44` on `slim/build-kdfkfd`, PathBank off, one bounded run
(`final28to32`, 4170 s, exit 0, 0 survivors). Raw output: `final28to32.out`.
Baseline is the post-job-26 run (`post26.out`, 2558 s).

## Totals

| run | found | % | extra steps | rows passing | agent calls |
|---|---|---|---|---|---|
| final32 (before job 26) | 96/292 | 33% | 223 | 15 | – |
| post26 | 119/292 | 41% | 255 | 17 | – |
| **final28to32** | **187/292** | **64%** | **300** | **25** | 354 |

Found rose by 68 steps; extras rose by 45. Extras per found step fell from 2.1 to 1.6.
Galactose (+11 extras), folate (+7) and omega3 (+6) account for half the new extras.

## Per row

omega3 is not like for like: its PMID changed from 25774650 to 32013225 between the runs (PO ruling 5).

| row | found before | found after | extra before | extra after | pass after | calls after |
|---|---|---|---|---|---|---|
| shikimate | 7/7 | 7/7 | 42 | 41 | yes | 16 |
| caffeine | 6/12 | 9/12 | 1 | 0 | yes | 9 |
| spermidine | 3/5 | 3/5 | 8 | 8 | yes | 10 |
| aba | 3/5 | 5/5 | 12 | 10 | yes | 12 |
| catecholamine | 4/4 | 4/4 | 3 | 4 | yes | 11 |
| carotenoid | 7/41 | 32/41 | 13 | 19 | yes | 10 |
| carnitine | 4/5 | 4/5 | 9 | 9 | yes | 17 |
| taurine | 6/9 | 7/9 | 4 | 4 | yes | 11 |
| histamine | 9/18 | 11/18 | 7 | 9 | yes | 17 |
| creatine | 3/3 | 3/3 | 3 | 3 | yes | 6 |
| urea | 5/9 | 5/9 | 7 | 7 | yes | 10 |
| heme | 10/21 | 11/21 | 4 | 6 | yes | 15 |
| glutathione | 8/12 | 9/12 | 14 | 15 | yes | 9 |
| folate | 1/15 | 6/15 | 15 | 22 | no | 12 |
| cysteine | 2/9 | 7/9 | 15 | 20 | yes | 10 |
| b6 | 2/12 | 6/12 | 5 | 6 | yes | 7 |
| omega3 | 1/13 | 4/13 | 8 | 14 | no | 19 |
| choline | 1/6 | 6/6 | 2 | 7 | yes | 4 |
| gibberellin | 5/6 | 6/6 | 3 | 2 | yes | 1 |
| kdo | 1/5 | 4/5 | 2 | 5 | yes | 9 |
| plastoquinol | 2/5 | 4/5 | 1 | 2 | yes | 8 |
| phaseic | 0/8 | 1/8 | 2 | 0 | no | 7 |
| pantothenate | 6/9 | 6/9 | 2 | 2 | yes | 10 |
| ketone | 5/6 | 5/6 | 17 | 17 | yes | 11 |
| thiamine | 4/4 | 4/4 | 16 | 17 | yes | 20 |
| phytanic | 1/4 | 1/4 | 0 | 0 | no | 20 |
| sulfate | 1/8 | 1/8 | 3 | 3 | no | 12 |
| pterin | 2/8 | 2/8 | 9 | 9 | no | 16 |
| farnesene | 2/6 | 4/6 | 0 | 0 | yes | 5 |
| galactose | 3/5 | 4/5 | 18 | 29 | yes | 12 |
| epoxysqualene | 1/5 | 2/5 | 2 | 2 | no | 6 |
| phylloquinol | 4/7 | 4/7 | 8 | 8 | yes | 12 |

## Miss causes, before and after

From `slim/tests/set/misses.py` (job 28, no AI calls). Per-row tables: `misses_post26.md`, `misses_final.md`.

| cause | post26 | final28to32 |
|---|---|---|
| in a database we never pulled | 113 | 63 |
| not in any text we read | 26 | 21 |
| other | 18 | 13 |
| PathBank splits it finer | 8 | 5 |
| scorer miss | 6 | 2 |
| id or name mismatch | 2 | 1 |
| **total missed** | **173** | **105** |

"Database never pulled" is still the biggest bucket, spread over 19 rows: heme 10, then
phaseic, histamine and folate 6 each. Only 8 sit in the five rows with no backbone hit
(spermidine, omega3, phytanic, sulfate, pterin); the other 55 are in rows where the backbone
ran but did not hold those steps.

## What each job changed

- **28** `tests/set/misses.py`: labels every missed gold step. Ordered the rest by size.
- **29** `lookup/backbone.py`, `lookup/plantcyc.py`: whole-pathway pull from KEGG map and module,
  Reactome, and AraCyc for Arabidopsis rows. Database steps keep the organism gene check; a
  class-map reaction needs a gene. Drawings above 40 steps show only stated and filled steps,
  with a note. **29b** `kegg_link._plan`: a connect step is turned and filled only when a stated
  step or two database signals say so; one signal leaves it possible in KEGG's direction.
  Control characters from PDFs become U+FFFD with a note.
- **30** no code change. Every abstract-only row is an input limit: paywall, publisher blocks the
  XML, or Europe PMC errors. Europe PMC was down about 2 hours, then intermittent. A 5-row live
  run matched post26 exactly. CORE stays off (no key).
- **31** `lookup/kegg_split.py`: splits a broad step when KEGG has the sub-steps and the
  middle compounds are named in the paper (strict rule). Scorer name folding for cis
  locants, primes, "-ic acid"/"-ate" and terpene stems.
- **32** `TESTSET_COVERAGE.md`: rows whose PMID covers a different part of the pathway.
  Gold unchanged; omega3 PMID swapped after its full text was confirmed reachable.

## PO rulings applied (2026-12-19)

1. PlantCyc kept. Terms note below.
2. Folate R00936 kept in the biosynthetic direction (held by a stated step).
3. Strict middle-compound rule (b6 is 6/12 with it).
4. Lookups for dashed-only elements kept; every database call stays.
5. b6 kept as a hard case; omega3 PMID swapped to 32013225 (Europe PMC full text, 33,704 chars).


## Open items for the PO

- **ERRORS A18**: folate R02287 is still filled backwards. Needs a direction rule.
- **cysteine R00220** is filled as pyruvate → serine (turned by connect). Biologically doubtful; worth a look.
- **Largest extras**: shikimate 41, galactose 29, folate 22, cysteine 20. Not yet read step by step.
- **Drawings above 40 steps** leave out the dashed steps (with a note) because the renderer's router is slow.
- **Run time** rose from 2558 s to 4170 s for 32 rows; the backbone lookups are the main new work per row.
- **PMN licence**: see below; asking curator@plantcyc.org would settle whether drawings and SBML count as modified copies.
- Still below 50%: folate, omega3, phaseic, phytanic, sulfate, pterin, epoxysqualene. Their misses split between "database never pulled" and "not in text" (`misses_final.md`).

## PlantCyc / AraCyc data terms (PO ruling 1, read 2026-12-19)

Source pages: https://plantcyc.org/downloads and https://www.plantcyc.org/downloads/license-agreement (dated 2 Nov 2015). https://plantcyc.org/about/policies returns 404.

- Licence: "General Terms and Conditions of Open Database License for the Plant Metabolic Network Databases". "The Databases may be used, royalty-free, for any and all purposes worldwide." Commercial users are explicitly included.
- Modified copies, or sites they can be obtained from, must clearly name the source databases, carry the copyright notices and author lists, and summarise the changes.
- Registration: the full databases need the online licence form (name, institution, "I Agree"). The tab-delimited dumps we read (ftp.plantcyc.org/pmn/Pathways/Data_dumps/PMN17_December2025/) carry no separate licence statement, and the page does not say whether they need registration. We assume the same licence covers them.
- Not stated: whether pathway drawings and SBML made from the data count as "modified copies". To be safe, the server should name AraCyc/PMN as the source of these steps (slim already cites the source on every step) and list the PMN copyright notice on an about page. If in doubt, ask curator@plantcyc.org.
- The licence names Carnegie Institution as the rights holder, while the site footer now credits NSF and Michigan State University, so the 2015 page may be out of date.

## Jobs 33 and 34, rerun on faee591d (2026-12-19)

Run `final33` (2375 s, exit 0, 0 survivors), raw output `final33.out`:
**188/292 (64%), 300 extra, 25 rows pass, 354 agent calls.** The only change from `final28to32` is heme
11/21 → 12/21 (R03197 promoted, extras unchanged). Calls per row are identical because the LLM reply
cache served the same answers, so this rerun measures the code change, not run-to-run variation.

- **Job 33** (`lookup/kegg_promote.py`, ERRORS A19/A20): of the 63 "database never pulled" misses,
  19 are KEGG reactions with no EC and no KO (no gene to check), 13 are in rows whose name finds no
  KEGG map, 11 sit in a different map from the pathway's, 3 are lumped in KEGG (phylloquinol), and 17
  are gene-backed steps kept possible. The promote rule fills one of those 17. Looser variants
  (one-sided chaining, maps picked from compounds) gained up to +12 found for +36 to +120 extras and
  were dropped. Opus review: changes requested (a blind reverse guard let folate R01224 through, plus
  reversible export and model-direction steps), then approved.
- **Job 34** (`JOB34_CORRECTNESS.md`): of 112 extras on shikimate, galactose, folate and cysteine,
  68 are wrong, 40 are real steps PathBank leaves out, 3 right, 1 awaiting ruling. 46 of the 68 are
  stated steps from papers with no organism or scope check; 18 come from KEGG map and connect code.
  Scorer false positives: galactose is really 3/5, folate 5/15.

Open for the PO: whether reactions with no EC/KO may be solid (19 misses); whether the backbone may
read maps outside the pathway's own (11); how to treat stated steps from other-organism or off-topic
papers (46 wrong extras).

## Jobs 35, 36, 37, rerun on f1020371 (2026-12-20)

Run `final36` (2142 s, exit 0, 0 survivors), raw output `final36.out`:
**187/292 (64%), 259 extra, 25 rows pass, 365 agent calls.** Against `final33` (188, 300, 25):

| row | found | extra |
|---|---|---|
| shikimate | 7/7 → 7/7 | 41 → 7 |
| galactose | 4/5 → 4/5 | 29 → 23 |
| pterin | 2/8 → 2/8 | 9 → 7 |
| plastoquinol | 4/5 → 4/5 | 2 → 1 |
| cysteine | 7/9 → 7/9 | 20 → 19 (R00220 dashed) |
| folate | 6/15 → 5/15 | 22 → 25 |

- **Job 35** (quoted-step organism check, `lookup/quote_org.py`, `quote_judge.py`, `quote_confirm.py`, ERRORS A21):
  43 quoted steps dashed live (shikimate 34, galactose 6, pterin 2, plastoquinol 1). **40 of job 34's 46 wrong
  quoted steps are caught** (all 34 shikimate, 6 galactose); the other 6 galactose steps name Arabidopsis, so the
  paper wins; they are wrong by pathway scope, not organism. No found gold step lost. Four Opus review rounds:
  test edit hid a defect, "unknown" read too widely, stage-order guard, a loose chain rule that confirmed
  glutamate → phenylpyruvate, substrate and RCLASS-pair rules. Known weakness: generic L-amino-acid oxidase
  reactions (R00357) let most amino acid → keto acid chains confirm.
- **Job 36** (PO rulings, `lookup/kegg_free.py`, `kegg_hold.py`, ERRORS A18, A22-A24): no-EC/no-KO reactions read
  strictly (listed in the organism map's KGML, or spontaneous with both sides on confirmed steps) promote nothing:
  KGML lists only gene-backed reactions, and the two spontaneous heme steps have side-branch products. The looser
  reading gave +5 found, +11 extras (about 7 wrong). Other-map steps: +1 found, +8 extras, reverted. R02287 now
  THF + FIGLU → 5-formimino-THF + Glu (the gold step there is R03189, still found). R00220 dashed by every path.
- **Folate 6 → 5** is the search loop (12 → 20 calls this run): it did not add the filled R00943
  (THF + formate + ATP → 10-formyl-THF) it added last run; the dashed KEGG copy is in both runs. The +3 extras are
  the two turned R02287 copies plus one search-loop step.
- **Job 37** (`JOB37_MISSING_VS_UNUSED.md`): of 104 misses, 46 not in anything fetched, 9 fetched but not extracted,
  34 extracted but kept dashed by a gate, 15 scorer or gold mismatches. Extras: about 99 wrong, 200 real.

## Job 38: why found is stuck at 187/292 (report only, 2026-12-20)

Full report: `JOB38_STUCK_AT_64.md`. Every miss, with its stage and cause: `job38_misses.csv`. The source run is final36. The baseline replay reproduces 187 found and 259 extras exactly, and every replay ended with 0 surviving processes.

The 105 misses, by stage:

| Stage | Misses |
|---|---|
| Not fetched | 45 |
| Listed in a pulled map but never made a step | 8 |
| Held `possible` by a check | 35 |
| Scorer or gold problem | 17 |
| In the fetched text but not extracted | 0–1 |

Job 37's "9 fetched but not extracted" turned out to be co-mentions in abbreviation lists and reagent lists, not stated steps.

An estimated 18% of the 259 extras are wrong (95% range 12–24%, from a hand-labelled sample of 109). By source the wrong rate is: KEGG link/connect 65%, paper quote 17%, KEGG backbone 14%, agent loop 5%.

Manager's reading:
- Scorer fixes S1, S2 and S4 correct matching only: names, GDP/GTP counted as currency, and a two-step chain through a private intermediate.
- Scorer fixes S3 and S5 change what the scorer counts as found:
  - S3 accepts a run step written in reverse when its cofactors are mirrored.
  - S5 lets one run step count for 2–3 gold steps; phylloquinol's GGPP → phytyl-PP would count as 3.

  Both change the measuring stick, so they are written down for Angad and not applied.

Proposed next jobs, not started:
- **Job 39, scorer:** S1, S2 and S4 in `tests/set/score.py`, plus tightening for the false "found" matches through a shared co-product (caffeine r32 via formaldehyde, plastoquinol r7 via IPP). Rescore final36 with no rerun and list every step that changes. One Sonnet coder, one Opus reviewer.
- **Job 40, search-loop evidence and agent grounding:** keep `common_sense` off KEGG steps that came back from a tool (`kegg_promote._plain`). Stop holding steps as `possible` once a tool returned them and `check_id` passed (`llm/agent_ground.py`). Replay: +4 found, +1 extra, 0 wrong. Recovers caffeine AFMU → AAMU and carotenoid R06950. One Sonnet coder, one Opus reviewer.
- **Job 41, three bugs:** the `calls it unclear` note in `llm/gap_papers.py` (histamine carnosine), heme r27 name-join collapse, and the KEGG merge that loses direction (b6 r12). About +3 found, 0 extras; only the gap-papers fix was replayed. One Sonnet coder, one Opus reviewer. It runs after job 40 if `kegg.py` clashes.
- **Rejected by the replay:**
  - one-sided promote: +12 found, +20 extras, about 16 wrong;
  - overriding the organism gene check: +5 found, +33 extras, about 20 wrong;
  - making KEGG module steps with no gene solid: +1 found, +7 extras, 5 wrong.

Questions for Angad:
- Scorer S3 and S5.
- Splitting b6 at a middle compound neither the pathway nor a paper names (+2 found, 0 extras; it contradicts the 2026-12-19 ruling).
- EC-less steps that touch the chain (+5 found, +8 extras, about 4 wrong).
- Retrieval of a second KEGG map, or a map found by name. Up to +20 found is estimated, not measured, and it needs a guard against hub reactions spilling in.
