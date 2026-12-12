# F6 review 2: delta 72b32502..d100c8ff (code cd019cca)

**Verdict: CHANGES. One blocking finding (B2), made by the B1 fix.** B1 itself is closed. S1, S2, S4, S5, S7 closed; S3 and S6 closed with a note.

Method: source and test delta read in full. Two probes of my own on d100c8ff through the queue (`F6-rv2`, `F6-rv2b`; both exit 0, 0 survivors): the real app with the real child for both B1 payloads and all 15 runs of S5; all 125 distinct saved strict payloads x 4 scopes x both routes; a real server on port 8811 for S1. F6-f2b read from its log: 841 passed, 1 skipped.

## B2 (blocking): the new content check refuses supported pathways

`_refuse_content` (`vision/generate.py`) treats `enzyme_reference_not_found` as "a dangling reference". The PWML contract (`pwml/ir.py` 3537-3552) also raises that code when the enzyme IS in the payload but the step calls it a `protein_complex` and it is listed under `proteins`. That is a PathWhiz typing rule (the RESULT's own table puts its twin, `reaction_enzyme_must_be_protein_complex`, under PWML-only).

Of the 125 payloads, two supported ones are refused for it, in every scope:

| Run | Steps with support | svg + sbml at d100c8ff | With the check switched off |
|---|---|---|---|
| `runs_verify/2026-09-16_2152` PMC12983300 (verrucofortine; a **passed, released** run) | 3 of 3 | refused, "fails a content check (enzyme_reference_not_found)" | both made, checker 0 errors, self-check ok |
| `runs_smoke/2026-09-10_1135` PMC13438895 (MetF, MetE) | 2 of 4 | refused, same text | both made, checker 0 errors, self-check ok |

VftPS, MetF and MetE are all in `entities.proteins`. PMC12983300 still exports PWML, SBGN and KGML, so its user gets the undeliverable file and loses the drawing and the SBML. The reason given is also untrue.

Needed:
1. Refuse only when the enzyme's name is in no entity bucket, or drop the code from `CONTENT_GATE_CODES`. Test with PMC12983300 and PMC13438895: svg and sbml given, checker clean.
2. The same two routes, other direction: for PMC13438895 `_kept_pwml` keeps 1 unsupported step, so SBGN and KGML answer "No step of this pathway has support in the paper ... no drawing and no SBML file are made". Two steps have support, and once item 1 is fixed the sentence will stand beside the drawing. On `_kept_pwml` the text must speak of that file only.

## B1: closed

- PMC13474940: page, panel and 15 downloads (svg, sbml, sbgn, kgml, pwml x 3 scopes) give no file; the panel gives the plain reason. 
- PMC12071552: its saved run is refused earlier (`gate_lifecycle`), page says no drawing and no SBML; `_kept` refuses it too (0 of 2 supported) in all four scopes.
- Sweep: the support part of the check refused only payloads whose run has no supported step (PMC13474940, PMC12071552, PMC12180156 of 2026-08-21, and the `_kept_pwml` case above). No supported pathway was refused by it on the drawing route.

## "Unknown" support: honest, but the RESULT's reason is wrong

- Refusing nothing when the run recorded no lineage is the right reading ("we cannot tell" is not "unsupported"). It concerns 18 of the 125 payloads, all from runs up to 2026-08-04.
- RESULT section 7 says the 15 runs "carry no reaction lineage, so the support check reads unknown". Not so: all 15 carry lineage. 13 are judged and supported. The other two (PMC12180156, 08-28 and 09-01) hold 1 and 2 steps, none supported; the quarantine omits those steps (D-116) and only regulation links remain. Please correct the text.
- Those two get a drawing of 1 and 3 links and an SBML with 0 reactions. D-116 allows that, and the links are in the paper ("inhibiting the translation of ... ALAS2"), so not blocking.

## The 15 PWML-only runs: three checked by hand

| Run | Blocking gates | Against the paper text | Files |
|---|---|---|---|
| PMC13123502 (2026-09-10) | 4, all missing UniProt/DrugBank id (UGT91BP2, UGT703R1-R3) | all 5 steps stated (diosgenin to trillin by all four; pennogenin by R1-R3) | svg + sbml, 5 reactions, checker 0 errors, proteins marked |
| PMC4471609 (c121) | 8, all missing id (DmaW, EasA, C-H) | the steps match the ergot scheme in the text; 2 of 6 carry recorded support | svg + sbml, 6 reactions, 0 errors, marked |
| PMC12180156 (2026-08-28) | 1, ALAS2 missing id | the one link is stated; the ferrochelatase step was omitted, rightly | svg + sbml, 0 reactions, 0 errors, nothing marked |

PWML-only confirmed for all three. For all 15: svg and sbml 200 in paper, default and full; checker 0 errors; self-check ok.

## S1-S7

- **S1 closed.** 45 panels waiting on a held lock: `/help` 0.00 s (29 s before). 3 wait 30 s, the rest are told busy at once; the counter returns to 0.
- **S2 closed.** Cache version 6. **S4 closed** (a payload whose scopes differ, through the page). **S7 closed** by test and source; I did not open it in a browser.
- **S3 closed.** Hold-outs are exact: two names, one sentence. Both must go with OQ-78 and OQ-76c.
- **S5 closed.** See above.
- **S6 closed for the page:** with no payload, the result page says no drawing and no SBML in both cases. Left over: N1, N2.

## Should fix (not blocking)

- **N1.** PMC13474940's page is headed "No PathWhiz file; drawing and SBML below" above a panel that says none is made, and `postrun.py` counts such a run as finished in the email.
- **N2.** On another scope the busy text says "This page asks again by itself" but the retry hook is only on the default scope.
- **N3.** The flag "Some proteins have no UniProt or DrugBank identifier, or no species ... drawn and marked as such" is fixed text. In both PMC12180156 drawings nothing is marked (the ids were found since), and a missing species is never marked.
- **N4.** Steps omitted for lack of support are not named on the page, in the drawing or in the SBML omission list for the two PMC12180156 runs (not from F6, but F6 now shows these runs). D-116 says they are listed.
- **N5.** `_PWML_GATE` accepts every `generated_protein_complex_` code except the wrapper one, so "does not resolve to a declared protein" and "must include at least one protein component" would count as PWML-only. The codes are cut at 64 characters, so they cannot be told apart. No saved run has them.

## Not checked

A real browser, a live pipeline run, the 5-second retry in a browser, the suite, the email itself (source only), drawings by eye, and the other 12 runs of S5 against their papers.

## Last check: 7252ca15..8f3a893d (B2 fix). Verdict: APPROVE

- B2 closed. The 125-payload sweep (4 scopes, both routes) rerun on 8f3a893d: 0 supported payloads lose the drawing or the SBML. PMC12983300 and PMC13438895 give svg and sbml again.
- Still refused: PMC13474940, PMC12071552 and PMC12180156 (2026-08-21), and an enzyme in no entity bucket (typed protein, typed complex, or untyped). An untyped catalyst in `modifiers` alone is not caught; the gate treats it as a cofactor, as before.
- N1 and N2 closed by source. The email still counts a refused view as finished.
- Note, not blocking: for PMC13474940 the SBGN/KGML text from `generate()` ends "The drawing and the SBML file are made from the steps that do have support", which is untrue there. The web page does not show it (all six formats refused: the one marker carries the SBML's reason, `serve._child`); the command line does. Dropping that sentence fixes it. The `support` argument of `_refuse_content` is unused.
- Not checked: the page was not rerun on this head, nor the suite. The merge of oq/train-1 was not reviewed.
