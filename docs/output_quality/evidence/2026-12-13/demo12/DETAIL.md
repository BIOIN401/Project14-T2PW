# DEMO12 detail (items 64-75, test build b82f6f68)

Method: PathBank match counted by me with synonyms and lumps (rule of CHECK9-ROOTCAUSE Q6 / FIX4-PATHBANK): a lumped step of ours counts as matched for each PathBank step it spans; "extra" = distinct steps not in PathBank; duplicates listed apart. Step lists from compare2.py on the demo12 SBML (scratch/diag/demo12/cmp-*.txt) plus final_mapped.json (scratch/diag/demo12/dump.txt). The helper's OURS/---- marks were NOT used for counts (they missed DAHP/EPSP/chorismate synonyms in shikimate).
Drawing source: all 6 passes have 200 on svg/html/sbml and an empty watcher note in demo12.log -> SERVER drawing. I did not open the job pages, and I judged readability from SVG text and size only, not from a rendered image.

## Passes

### 64 shikimate (Arabidopsis, PMID 38170905, PW012867, 7 PB steps)
- Paper used: "The shikimate pathway: gateway to metabolic diversity" (the requested PMID).
- Match 7 / missing 0 / extra 3 (anthranilate branch: chorismate+Gln->ADIC, ADIC->anthranilate+pyruvate, chorismate+NH3->ADIC; the first and third are the same step with two ammonia donors).
- Earlier (CHECK9 item 59): 7/0/3 but 5 of 7 steps lost their enzyme. Now all 10 rows carry an enzyme (DAHP synthase, DHQ synthase, DHQ dehydratase, shikimate dehydrogenase, shikimate kinase, EPSP synthase, chorismate synthase, anthranilate synthase x3). Same match, much better enzymes.
- Rhea: expansion added 0 steps ("no further supported content remained at the freeze seam"). Anchoring completed 2 steps (RHEA:21096 water on DHQ dehydratase; RHEA:13121 ATP/ADP/H+ on shikimate kinase); 4 "added from Rhea" marks in the drawing. Shikimate dehydrogenase got no completion (candidates_incomplete: Rhea answer stops at its 30-record limit), so the step has no NADPH/NADP; ADIC->anthranilate: ChEBI did not answer 33 look-ups.
- Drawing 2378x652, 10 steps R1-R10 with enzyme labels, legend. Sensible.

### 67 caffeine (human, PMID 22293536 "PharmGKB summary: caffeine pathway", PW000015, 12 PB steps)
- Match 6 / missing 6 / extra 0. Same as earlier (CHECK9 item 55: 6/6/0).
- Matched: caffeine->paraxanthine, ->theobromine, ->theophylline, ->1,3,7-trimethyluric acid, paraxanthine->1,7-DMU, paraxanthine->AFMU (only inside one lumped row "paraxanthine -> 1-methylxanthine + 1-methyluric acid + AFMU + 1,7-DMU"). Missing: paraxanthine->7-MX, theophylline->1-MX, 1-MX->1-MU, 7-MX->7-MU, theobromine->3,7-DMU, AFMU->AAMU.
- Rhea: 0 expanded, 0 anchored (72 Rhea records looked at, none fit the CYP steps). Expansion blocked: 7 requested-core anchors (CYP1A2, 2A6, 2E1, 2C8, 2C9, 3A4, ADORA2A) matched no admitted process. No "added from Rhea" marks.
- Bug: ADORA1/ADORA2A are modelled as INHIBITORS of the caffeine->paraxanthine step (final_mapped.json:8506, provenance inferred, evidence "antagonism of adenosine receptors"). That is caffeine's pharmacology, not regulation of its metabolism.
- Drawing 893x1152, CYP enzymes on steps, regulation links hidden by default.

### 68 spermidine/spermine (human, PMID 19603518 "Mammalian polyamine metabolism and function", PW000037, 5 PB steps)
- Match 4 / missing 1 (SAM synthase) / extra 6 distinct + 2 dup/bad rows.
- Earlier: CHECK9 item 56 4/1/5 (+1 dup); FIX4 item 63 4/1/4 on payload, 3/2 in SBML and drawing. Now the SAMDC step (SAM -> dcAdoMet) is back in SBML and drawing (4/1 in the output), N1-acetylspermidine is kept, ODC/SpdS/SpmS sit on their own steps. Extras grew from 4 to 6.
- Matched: ODC, SAMDC, spermidine synthase, spermine synthase.
- Extras: SMO spermine->spermidine (2 rows, one is the dup), APAO N1-acetylspermidine->putrescine, APAO N1-acetylspermine->spermidine, spermidine+O2->putrescine (labelled APAO, SMO would be the usual enzyme), SSAT acetylation as one lumped row (spermidine+spermine -> N1-acetylspermidine+N1-acetylspermine), pyruvate->Ala with SAMDC as enzyme (junk since check9, still there). Dup/bad: "SAM -> dcAdoMet + MTA" (second SAMDC row).
- Rhea: expansion 0 added. Anchoring completed 6 steps (ODC RHEA:22964, SpdS RHEA:12721, SpmS RHEA:19973, APAO RHEA:25800, SMO RHEA:25804, spermidine ox RHEA:25808); 32 "added from Rhea" marks in the SVG. Blocked: APAO, antizyme, antizyme inhibitor matched no admitted process; candidate processes withheld by strict admission (quarantined_broken_reference:2).
- Drawing 2392x1770, 12 steps + 1 transport (putrescine, SLC3A2, "location not stated"), 8 regulation links hidden by default. Largest and richest, also the messiest (R12 junk, duplicates).

### 70 histamine (name only, human)
- Paper the run used: PMC7820599, "GATA2 regulates mast cell identity and responsiveness to antigenic stimulation by promoting chromatin remodeling at super-enhancers". Not a histamine-synthesis paper; it states histidine -> histamine + CO2.
- Best human PathBank pathway: PW000043 Histidine Metabolism (17 steps; histamine synthesis is its HDC step). PathBank has no stand-alone histamine synthesis pathway in human (PW128692 "Histamine Neurological Sleep Pathway" is a physiology pathway).
- Match 1 / missing 16 / extra 0. The step has NO enzyme (HDC missing; GATA2 listed as "named by the paper, not assigned to a step").
- Rhea: anchoring completed the step (RHEA:20840, H+ and CO2); 0 expanded (GATA2 anchor matched no process; quarantined_unmapped_entity:1). 3 marks.
- Drawing 454x510, one step.

### 73 taurine (name only, human)
- Paper: PMC9137670, "Taurine Administration Counteracts Aging-Associated Impingement of Skeletal Muscle Regeneration..." (a taurine supplementation paper, not a synthesis paper).
- PathBank: PW000038 Taurine and Hypotaurine Metabolism (7 steps, human). One lumped step cysteine -> taurine. Lump-counted match 3 (cysteine->3-sulfinoalanine, ->cysteic acid, cysteic acid->taurine) / missing 4 / extra 0; strict 1:1 match 0. No enzyme (CDO1, CSAD absent).
- Rhea: nothing (no_candidate_record, "Rhea has no record with these molecules"); 0 marks. Drawing 433x374, one box.

### 74 carnitine (name only, human)
- Paper: PMC12768559, "Machine-learning-guided discovery of SLC25A45 as a mediator of mitochondrial methylated amino acid import and carnitine synthesis".
- PathBank: PW000016 Carnitine Synthesis (5 steps, human). Rows: deoxycarnitine (gamma-butyrobetaine) -> carnitine [BBOX1], trimethyllysine -> deoxycarnitine (lump, no enzyme), arginine + glycine -> guanidinoacetate + ornithine, plus 3 transports (trimethyllysine, ADMA, arginine via SLC25A45).
- Match 4 (BBOX1 step 1 + lump spans PB steps 2, 3, 4) / missing 1 (Lys -> TML methylation) / extra 1 (AGAT step, which is creatine synthesis; paper states it) + 3 transports (PB has 1, of TMAB, not matched).
- Rhea: AGAT step anchored (RHEA:13201, adds ornithine); deoxycarnitine->carnitine "direction_not_evidenced"; TML->deoxycarnitine no Rhea record. 0 expanded. 3 marks.
- Drawing 912x630, cytosol/mitochondria, T1-T3 transports.

## Fails

| item | root cause |
|---|---|
| 65 catecholamine (PMID 31390824) | Stage 1 listed one molecule twice ("2-ketoglutarate" and "alpha-ketoglutarate"; no SAME_AS between them, the two SAME_AS in merged_payload.json are L-DOPA and vitamin B6). Mapping gives both the database name "oxoglutaric acid", so the rename map has two sources for one target and `prefreeze_resolution.py:~864-870` raises AMBIGUOUS_RENAME_TARGET (compound twin fails closed by design, D-034 cl.1 / D-035 cl.7; the species twin was converted to a decline in C-082, the compound one was not). The run (post_pipeline) is discarded. Item 37 (same PMID, passed) had only "alpha-ketoglutarate". Verdict: OLDER guard, not F22 or F23: F22 is about missing ids; F23 only skips SAME_AS unions and no union existed here. Trigger is Stage-1 non-determinism; consequence is that one repeated spelling kills a whole run. |
| 66 abscisic acid (PMID 30463231) | `stage_contracts.py:320-324` (`validate_post_remap`, def at :238, has no `strict_db` argument) raises generated_wrapper_component_missing_external_identity for UGT71B7 (complex 15, component 0). Its UniProt Q9LSY5 (and Q9LSY4 for a second row) was withheld by identity admission ("identity_not_supported_by_source", i.e. the ID_REJECT flag), leaving the protein without an id. Run died after 1826 s with 12 reactions + 6 transports in hand. Verdict: F22 GAP interacting with ID_REJECT. F22 converted the missing-id refusals in the quarantine/web/batch gates, but this stage contract is unconditional (OQ-HANDOFF 12-13b item 2 already suspected "an id gate before F22's switch"). Items 8 and 38 (same PMID) passed; item 38's payload has no withheld identity. Not F23. |
| 69 serotonin and melatonin | Name search (`service/inputs.py:119`) returned no paper with open-access full text in 201 s; the message does not say why (skipped reasons are not surfaced). |
| 71 creatine | Paper PMC9782831 is a fisetin anticancer-activity review. Stage 0 returned multi_example_review, selected_example empty, extraction skipped after 8 s (failure_kind ambiguous_review_scope). Wrong paper chosen for the name. |
| 72 GABA shunt | Papers found: PMC10362065, a tumor-microenvironment/collagen paper (type I collagen, CD44, SDC1, ITGAV, SLC1A2/SLC1A3). Stage 0 saw no pathway; Stage 1 extracted 8 compounds (collagen, fibronectin, IL1B, TNF, TGFB1, CCL3-5), 12 proteins, 2 binding interactions, 0 reactions, 0 transports (boundary outcome ok); 8 interactions after merge. Wrong paper, nothing about GABA shunt. |
| 75 urea cycle | Papers found: PMC13578304 (induced hepatocytes, "iHeps"). Stage 0 saw pathway "urea cycle" and human; Stage 1 returned valid_json_zero_processes: one compound "urea cycle intermediates", 0 proteins, 0 reactions; merge added only an iHeps SAME_AS. Paper only mentions the urea cycle. |

For 72 and 75 the cause is the same as 71: name-mode paper selection took a paper that mentions the topic but does not describe the pathway; the three runs spent time and AI calls before saying so.

## Which runs to show
1. 64 shikimate: 7/7 PathBank steps, an enzyme on every step, Rhea marks, 10 steps in a readable 2378x652 drawing, paper is the requested review.
2. 68 spermidine/spermine: all 4 core steps right with their own enzymes, six Rhea-completed steps, regulation links, transport. Show with the caveat of the junk R12 and duplicate rows.
3. 67 caffeine: correct CYP-by-step picture, 6 of 12 PathBank steps, good enzyme labels. Caveat: ADORA inhibitor links (can be left hidden: they are off by default) and one lumped row.
4. 74 carnitine: short, correct BBOX1 step and a mitochondrial transport (SLC25A45), from a recent paper. Caveat: AGAT step belongs to creatine.
5. Optional: 70 histamine as an example of an honest one-step run with Rhea marks. Skip 73 (one box, no enzyme).

## New bugs
1. Stage-1 duplicate spellings of one compound end the whole run (AMBIGUOUS_RENAME_TARGET, prefreeze_resolution.py:~864): needs the same decline-and-keep-both treatment the species twin got, or a collapse when both map to the same database id.
2. `validate_post_remap` (stage_contracts.py:238, 320-324) still refuses an id-less generated wrapper protein; F22 missed it, and ID_REJECT now creates such proteins (66 lost 30 min).
3. Name-mode paper selection picks papers that only mention the topic (71 fisetin review, 72 collagen/tumor, 75 iHeps; 70 GATA2 mast-cell paper for histamine, 73 taurine supplementation for taurine synthesis).
4. Name-mode "no open-access full text" (69) gives no reason; skipped reasons are not shown.
5. Caffeine: ADORA1/ADORA2A (caffeine's targets) become inhibitors of caffeine -> paraxanthine (inferred by Stage 2).
6. Spermidine: pyruvate -> Ala with SAMDC as enzyme (still there since check9), duplicate "SAM -> dcAdoMet + MTA" row, spermidine -> putrescine labelled APAO, SAM synthase step missing.
7. Rhea completion stops at "candidates_incomplete" (30-record limit, ChEBI look-ups unanswered): shikimate dehydrogenase has no NADPH, ADIC->anthranilate no completion.
8. F19 expansion added 0 steps in all 6 passes (reasons: no further supported content, or requested-core anchors matched no admitted process: 7 in caffeine, 3 in spermidine, 1 in histamine). It was not exercised here.
9. Histamine and taurine runs have 1 step and no enzyme (HDC, CDO1/CSAD missing); thin for a demo.
