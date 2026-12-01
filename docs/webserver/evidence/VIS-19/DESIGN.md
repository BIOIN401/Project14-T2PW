# VIS-19 design: match abbreviated compounds on their full name

Read-only design on `webserver/refactor` 9c559e30 (detached copy `C:/t/vis19-ro`, removed at the end). No repo edits, no DB
call, no network, no LLM, no pytest. PO ruling 3 (HANDOFF-2026-11-30): identity is decided by database ids; match on the
full name the text means, the display label may stay short. File:line refers to 9c559e30 under `src/t2pw/`.

Measurement inputs: the VIS-16 round-1 head replay (`C:/t/vis16-work/replay/c16head2`, `show/head2`; the PWML is
byte-identical to 9c559e30 because VIS-17 changed SBML only), the stored run dirs (`C:/t/ev-cm/runlist.json`, showcase
`spec.json` / `spec_item6.json`), and VIS-13's saved read-only PathBank SELECT (`C:/t/vis13-work/r1/all_compounds.json`).
Scripts and outputs are in this folder (`*.py`, `out/`). To re-run them, re-create the copy:
`git worktree add --detach C:/t/vis19-ro 9c559e30`.

## 1. Where a compound's full name exists before PathBank matching

| source | what it holds | available where `map_compound_row` runs? |
|---|---|---|
| Stage 1 output | compound rows carry only `name, class, confidence, provenance, provenance_lineage` (`out/` peek of `stage1_payload.json`). The prompt says verbatim, no normalisation (`llm/prompts/pwml_system.txt:72`). | the abbreviation only |
| Paper text | `pipeline/paper_lexicon.py:150` `abbreviation_pairs` (Schwartz-Hearst) and `PaperLexicon.long_form` (`:286`) already find "glucose (Glu)" pairs. Used only by the Stage-1 ensemble when N > 1 (`pipeline/pipeline.py:296-299`, `stage_one_ensemble.py:896-914`), and by the name gate's paper rung only when the run pooled (`mapping/map_ids.py:6308-6326`, `stage_one_ensemble.py:1124`). At N = 1 (the default) nothing expands. | **No.** It is in `state["final_payload_paper_text"]` (`service/pathway.py:262-265`, flag `T2PW_FINAL_PAYLOAD`), but `map_payload` (`mapping/map_ids.py:11968`) takes no text |
| Evidence quotes | reaction `evidence` strings (25 words max); `map_payload` collects them (`map_ids.py:12077`) but uses them for proteins only (`:12085`) | yes, unused for compounds |
| Stage 2 | the inference prompt already asks for `SAME_AS` interactions for "Glutathione (GSH)" equivalences (`llm/prompts/pwml_infer_system.txt:145-152`). 178 `SAME_AS` rows in the 106 `merged_payload.json` files; the normaliser folds them (`pipeline/process_normalizer.py:2459-2480`), so `final_mapped.json` keeps 1 | yes, sometimes, as a row `synonyms` entry |
| Audit / gap LLM | `audit_repair` / `gap_resolution` add `synonyms` (OSB gets "o-succinylbenzoate", DMK "demethylmenaquinone") before Stage 6 | yes, on the row; provenance is the LLM, not the paper |
| Enrichment | `mapping/enrich_entities.py:1403-1407` merges ChEBI / HMDB / KEGG synonyms, **looked up by the abbreviation** (DHB gives Treosulfan, MPT gives tetrahydromethanopterin) | circular, not evidence |
| Mapping candidates | PathBank rows returned for the abbreviation | circular |

The matcher itself reads one string: `map_payload` takes `compound["name"]` (`map_ids.py:12739`), passes it to
`_map_compound_with_strategy` (`:7691`, cache key on the name `:7709-7712`) and `PathBankDbResolver.map_compound_row`
(`:1833`): carried PathBank id first (`:1837-1841`), then external ids (`:1851-1866`), exact name or short name
(`:1868`, ambiguous on two ids `:1779-1788`, no ORDER BY `:1760-1766`), synonym (`:1874`), fuzzy (`:1879`).
`mapping_meta.query` records only `{"name": name}` (`:12799`). Other name routes: three `map_payload` callers
(`service/postpipeline.py:633` Stage-2 pass, `:1394` Stage 6, `service/rag_orchestration.py:770`) and the gap resolver
(`curation/gap_resolver.py:1822, 1864, 2206`). An id set by an early pass is carried, and Stage 6 trusts it first.

## 2. Measurement (stored 97-file corpus + 9 showcases; `measure.py`, `measure2.py`, `final_counts.py`)

106 files, 103 with paper text (none for corpus/150, corpus/151, ent-item6).
An exported compound is "abbreviation-labelled" when its mapping query is one token of up to 8 characters with 2+
capitals or a `Glu`-style shape, after a leading stereo / locant prefix (heuristic; PvdA/I/J, which were routed to protein,
and MgCl2 / FeII come through it too).

- **86 abbreviation records, 42 distinct labels** (plus 67 currency labels, ATP / NADH / NAD+ / SAM ..., which are PathBank
  names or synonyms already, and 16 "long name (ABBR)" labels, which carry the full name in the label).
- **Full name recoverable from independent data: 40 of 86 records (23 labels)**: paper Schwartz-Hearst 24, paper
  phrase right before "(ABBR)" that is a PathBank name / synonym 22, LLM full name on the row that the paper contains
  verbatim 13, evidence-quote Schwartz-Hearst 4 (overlapping). Enrichment (circular) 27. No independent full name:
  46 (CPH4, CTP, CoA-SH, DHB-AMP, DHNA-CoA, GDP, H2NTP, MPT-AMP, OSB-CoA, PRPP, UDP, UDP-Glc, UMP, apo-EntB, PvdA/I/J, MgCl2, FeII).
- Labels with a full name: 3PHP, 5-HT, CDG, DHB, DMAPP, DMK, GTP, Kdo, L-Glu, L-OPS, LPS, MK, MPT, ManNAc, Moco,
  Neu5Ac, OSB, PDEA, PMEA, SEPHCHC, SHCHC, cPMP, α-KG. Full table: `out/abbr_table.tsv`. Per-record source: `out/measure2.tsv`.
- Schwartz-Hearst misses chemical abbreviations whose letters are not in the long form (`demethylmenaquinone (DMK)`,
  `menaquinone (MK, vitamin K2)`, `N-acetylmannosamine (ManNAc)`, `3-deoxy-D-manno-oct-2-ulosonic acid (Kdo)`;
  `out/no_paper_long_context.txt`), and gives fragments (`MPT is initially adenylated yielding adenylated MPT`,
  `)-2-succinyl-5-...`, quotes: `ManNAc UDP-GlcNAc is epimerised to produce ...`). PDF spacing (`S -adenosyl`, `L- O -phosphoserine`) needs tidying before lookup.
- `Glu` and `ACP` occur in no stored corpus or showcase compound (`out/glucose_acp_in_corpus.txt`). Related: corpus/136 queries
  "glucose" and writes 104706, an id-less duplicate row, through the ambiguous fallback (an exact tie of 104706 / 113315 / 113409).

**Rule simulation** (`confirm_sim.py`, `out/confirm_sim.tsv`): the full name F decides. A written id W is kept when F
names it (the writer's `_same_compound_name` against W's name / short name / synonyms). If F does not name W, take
F's single exact / synonym row, or else write no id. With no W, F's single row is gained. Fragment guard on paper and
quotes. Results against the VIS-13 audit verdicts of W: **0 right lost**. Kept: 4 right, 3 unaudited (L-Glu 95,
DMAPP 874 x2), 2 doubtful (LPS 8387). Changed: wrong to likely right, MPT 282340 (5-Methyl-THMPT) to 1491
Molybdopterin x2; doubtful to doubtful, DMK 41675 (DMK-7) to 41547 (DMK-8) x2. Refused: L-OPS to Ampelopsin D and
DHB to Treosulfan (wrong); PMEA to Adefovir Dipivoxil (doubtful; the paper means phosphomonoethylamine). 9 gains, each needing an eye audit: cPMP 40076,
Moco 44506 x2, α-KG 134, SEPHCHC 40742, PDEA 57893, DMAPP 874, and DMAPP 104603 (a trailing-space duplicate
row of 874, which is the right compound but a poor row). Without the fragment guard on quotes, ManNAc 883 (right) is lost:
**the guard is required.** This simulation is offline. It is not the A/B of real code (section 4).

## 3. Glu and ACP traced (`probe.py`, `rows.py`, `writer_probe.py`, `out/probe.json`, `out/writer_probe.txt`)

**Glu in a glucose text.**
- Stage 1 writes "Glu" (verbatim) and nothing expands at N = 1.
- `map_compound_row("Glu")`: the exact short-name query returns 95 L-Glutamic acid and 395 β-D-Glucose, both with
  short name "Glu", so the result is `ambiguous_exact_name`.
- `pwml/ir.py:385` takes `candidates[0]`. With no ORDER BY, that is the DB order, probably 95 first.
- The writer keeps 95 (curated, and "Glu" is its synonym; `writer_probe`: "Glu -> 95, full name glucose" is **kept**).
  It refuses 395 (`wrong_short_name`, `pwml/writer.py:748`).
- So a glucose text gets L-glutamate's id or no id. Never glucose's.

Even the full name does not reach the right row today. "glucose" returns an exact-name tie of three id-less rows
(104706 'Glucose', 113315 'glucose', 113409 'Glucose ') and stops there. 77 D-Glucose (curated, HMDB0000122, C00031)
is reached only at the synonym step, which the tie stops (`map_ids.py:1868-1872`). Changes needed:
- (i) Find the full name "glucose" (paper pair or row synonym).
- (ii) Match it, and settle the exact-name tie in favour of the id-bearing row the name confirms
  (77 `_same_compound_name("glucose","D-Glucose")`=True; 395 False).
- (iii) Make the full name outrank the abbreviation, so 95 is refused when F = glucose.
  The writer cannot do (iii): 95 is a confirmed short name.

**ACP.** "ACP" is the short name of 104621 Acyl-carrier protein and 7738 Adenosyl cobinamide phosphate, neither curated.
- The exact tie gives `ambiguous`, and the writer refuses the tie shape (VIS-13 Q8; `writer_probe` REFUSED).
- The full name "acyl carrier protein" misses the exact and synonym steps: `_normalize_name` deletes the hyphen
  (`map_ids.py:64-66`), giving "acylcarrier protein" against "acyl carrier protein". So the result depends on the fuzzy step.
- Feeding the full name to the confirmation picks 104621 out of the tie: `_same_compound_name("acyl carrier protein",
  "Acyl-carrier protein")` = True.
- `writer_probe`: with the full name among the record's names, 104621 is kept in the tie shape and 7738 is refused.
- Needed: the full name in the record's compared names, plus candidate choice by the full name among the
  abbreviation's tied candidates.

## 4. Minimal design

**Order:** after VIS-18 merges. VIS-19 adds evidence and one precedence rule to VIS-18's single confirmation function.
It does not build a second matcher. No prompt change: Stage 2 already asks for `SAME_AS` pairs, and the paper pairs
are already computable. A prompt change would only reach the undefined abbreviations (46 records, mostly already right
or novel; the one wrong is OSB 1111 in 2 files, and the audit LLM already wrote "o-succinylbenzoate" on that row).

Files (in scope of PO ruling 3; `pipeline/paper_lexicon.py` is imported, not edited):
1. `mapping/map_ids.py`
   - `map_payload(..., paper_text=None)` builds one `PaperLexicon`. New helper `_compound_full_name(row, lexicon)`
     returns `(full, source)`, best first:
     - the paper Schwartz-Hearst pair: `long_form`, PDF hyphen spacing tidied, fragment guard (no clause verbs, not
       starting with ")", 6 words at most, not abbreviation-shaped);
     - the "long (ABBR)" label;
     - the paper phrase right before "(ABBR)" that is a PathBank name / synonym;
     - an LLM row synonym or `SAME_AS` partner that occurs verbatim in the paper and is not abbreviation-shaped
       (needed: SHCHC carries "SEPHCHC", a different compound);
     - (option) a quote pair.
   - In the compound loop (`:12737-12800`), for an abbreviation row with a full name:
     - (a) Resolve the full name. Fold hyphen to space for the exact / synonym keys of this query only. A tie is
       settled by VIS-18's confirmation with F.
     - (b) Check the abbreviation's result **and any carried id** (`:1837`, set by an earlier pass or the gap
       resolver) with F.
     - (c) Keep W when F confirms it. Else take (a)'s single confirmed row. Else write no id.
     - Record `mapping_meta.query = {"name": abbr, "full_name": F, "full_name_source": ...}`.
   - The row name (display) is unchanged.
   - No `paper_text` means today's behaviour exactly: the Streamlit app and the RAG round (open question 4).
2. `service/postpipeline.py` (plumbing, not biology): pass `paper_text=state.get("final_payload_paper_text")` at `:633`
   and `:1394`.
3. VIS-18's confirmation module (`pwml/`). Read `mapping_meta.query.full_name` as one of "our names". Precedence:
   when a paper-sourced F exists and does not confirm a candidate, the abbreviation's name / synonym / short-name
   agreement does not confirm it either. This is the PMEA-as-adefovir synonym and the Glu-95 case.
   `pwml/writer.py::_short_name_only_pathbank_match` (`:742-744`) and `compound_id_guards` (SBML, VIS-17) take it
   through that same function, so PWML and SBML cannot drift.
4. Tests: one focused file covering:
   - glucose text "glucose (Glu)" gives 77 and never 95 / 395 / 104706;
   - glutamate text "glutamate (Glu)" gives 95;
   - "acyl carrier protein (ACP)" gives 104621 in the tie shape;
   - "adenosylcobinamide phosphate (ACP)" gives 7738;
   - L-Glu with F "L-glutamate" keeps 95 (F's own exact match is a 3-row duplicate tie);
   - ManNAc with a fragment F keeps 883;
   - no paper text gives today's results;
   - SBML parity.

**Proof of 0 right lost.**
- (a) The existing replays (`replay97.py`, `show_replay.py`) start from `final_mapped.json` and never call
  `map_payload` (`replay97.py:57,84-87`). They would show VIS-19's mapping half as "no change". This is a false pass.
- (b) New "remap replay": `final_mapped.json` plus the paper text go through `map_payload(..., paper_text)`, then the
  same `run_pwml_export`. Run on base 9c559e30+VIS-18 and on head, against the live PathBank DB, read-only and queued.
  - Diff per compound. Classify every removed or changed id with the VIS-13 audit.
  - Eye-audit every gain: a wrong gain is also a regression.
  - Sanity check: the base remap equals the stored PWML ids.
- (c) Live runs, which are non-deterministic, so never compare two live runs.
  - Run 2 or 3 papers live on head: menaquinone (DMK / MK / OSB), molybdenum cofactor (MPT / cPMP / Moco, the
    corpus/11 paper), and serine (L-Glu / L-OPS / α-KG, corpus/17).
  - A pasted-text probe defines "glucose (Glu)" and "acyl carrier protein (ACP)".
  - The harness wraps `map_payload` to dump each pass's input and the paper text (harness only, like `timing7.py`).
  - Replay those same inputs on base and head, then diff as in (b).
- (d) suite2 on a clean tree.

## 5. Risks and open questions for the PO

1. **Which glucose row?** Is "glucose's PathBank row" 77 D-Glucose (curated, with ids)? Or is the id-less 104706
   'Glucose' acceptable (it wins an exact tie today: corpus/136)?
   - (a) 77: settle exact-name ties among id-less duplicates by the id-bearing row the name confirms.
     This touches every compound, not just abbreviations: about 1 day plus its own corpus A/B.
   - (b) Accept the tie winner. No extra work, but the Glu probe then writes an id-less row.
   - Recommend (a), as a separately measured step inside VIS-19.
2. **May a paper long form REFUSE an id?** The simulation refuses 2 wrong ids (DHB to Treosulfan, L-OPS to Ampelopsin D)
   and 1 doubtful one (PMEA to Adefovir), and loses 0 right. Its risk is a bad long form (fragments are guarded; ManNAc
   shows the guard is needed).
   - (a) Yes, from a paper Schwartz-Hearst pair only. Quotes / adjacency / LLM sources may confirm or add but never
     refuse. DHB corpus/60 then stays wrong, because its pair came from quotes: the paper defines DHB twice.
   - (b) Any guarded source refuses. Catches DHB too, at more fragment risk.
   - (c) Never refuse. VIS-19 only adds and changes. Leaves the 3 bad ids.
   - Recommend (a).
3. **LLM-proposed full names** (Stage-2 `SAME_AS`, audit synonyms; 13 records are paper-verbatim). They catch OSB, DMK,
   MK and Kdo, which Schwartz-Hearst misses. Risk: wrong pairings (SHCHC gets "SEPHCHC").
   - (a) Use them only if paper-verbatim, not abbreviation-shaped, and confirmed by a PathBank name.
   - (b) Do not use them.
   - Recommend (a): measured 0 right lost in the simulation (it uses the adjacency source, which is stricter).
4. **Paper text reaches mapping only on the server path** (`run_pathway`, flag on).
   - (a) Server only. Zero extra work; the Streamlit app keeps today's behaviour.
   - (b) Also pass the app's input text. About 2 hours plus app tests (`streamlit_app.py` touch needs a D-xxx).
   - (c) Also the RAG-round pass. That pass only feeds its own gates.
   - Recommend (a).
5. **Gains.** The full name adds ids where none was written (9 on the corpus, all plausible). One is a duplicate row
   (DMAPP 104603). Should a gain need the same eye audit as a change (cost: about 30 minutes per A/B), or ship on
   confirmation alone? Recommend: audit, under the no-regression rule.
6. **DMK 41675 (DMK-7) to 41547 (DMK-8).** Both are specific chain lengths, and the paper (*L. lactis*) says
   "demethylmenaquinone". Both are doubtful, so the swap is neutral.
   - (a) Accept.
   - (b) Keep W when both W and F's row are doubtful members of one class. Needs a class rule: about half a day.
   - Recommend (a).
7. **Undefined abbreviations** (46 records). A Stage-2 prompt nudge to always emit `SAME_AS` for abbreviations it
   expands would reach some. It is a prompt change: live A/B only, non-deterministic.
   - Recommend: not in VIS-19. Revisit if a wrong id from this class shows up (today: OSB 1111 in 2 files).
8. **Sequencing.** VIS-19 needs VIS-18's function. Either start after VIS-18 merges (recommended), or branch from
   `vis/accurate-fallback` and rebase.
